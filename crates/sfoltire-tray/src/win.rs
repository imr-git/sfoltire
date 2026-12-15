//! Windows-only tray UI, process supervisor and shortcut installer.
//!
//! Everything here is compiled only for `cfg(windows)`; the pure helpers it
//! uses live in sibling modules and are tested on every OS.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIconBuilder};
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, SetLastError, ERROR_ALREADY_EXISTS, HANDLE, WAIT_FAILED,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::Shell::ShellExecuteW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MessageBoxW, MsgWaitForMultipleObjectsEx, PeekMessageW, TranslateMessage,
    MB_ICONERROR, MB_ICONINFORMATION, MB_OK, MSG, PM_REMOVE, QS_ALLINPUT, SW_SHOWNORMAL, WM_QUIT,
};

use crate::config::{load_bind_from_file, BindAddr};
use crate::health::{classify, Health, HealthReport};
use crate::icons::{badge_rgba, ICON_SIZE};
use crate::logging::{log_file, rotate_if_needed, MAX_LOG_BYTES};
use crate::shortcuts::{shortcut_paths, url_file_contents};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;

pub fn run() {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let bind = load_bind_from_file(&exe_dir.join(".env"));
    let appdata = appdata_dir();
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.iter().any(|a| a == "--install-shortcuts") {
        match install_shortcuts(&exe_dir, &appdata, bind.port) {
            Ok(()) => info_box("Start Menu shortcuts installed."),
            Err(e) => fatal(&e),
        }
        return;
    }
    if args.iter().any(|a| a == "--uninstall-shortcuts") {
        match uninstall_shortcuts(&appdata) {
            Ok(()) => info_box("Start Menu shortcuts removed."),
            Err(e) => fatal(&e),
        }
        return;
    }

    let Some(_singleton) = Singleton::acquire() else {
        // Another instance owns the tray: just surface the Web UI and leave.
        open_url(&bind.web_url());
        return;
    };

    if let Err(e) = run_tray(&exe_dir, &appdata, bind) {
        fatal(&e);
    }
}

fn run_tray(exe_dir: &Path, appdata: &Path, bind: BindAddr) -> Result<(), String> {
    let paths = shortcut_paths(appdata);

    let status_item = MenuItem::new("Status: Starting…", false, None);
    let open_item = MenuItem::new("Open Web UI", true, None);
    let start_item = MenuItem::new("Start Gateway", true, None);
    let stop_item = MenuItem::new("Stop Gateway", false, None);
    let doctor_item = MenuItem::new("Run Doctor", true, None);
    let logs_item = MenuItem::new("Open Logs Folder", true, None);
    let env_item = MenuItem::new("Edit .env", true, None);
    let install_item = MenuItem::new("Install Start Menu Shortcuts", true, None);
    let uninstall_item = MenuItem::new("Remove Start Menu Shortcuts", true, None);
    let startup_item = CheckMenuItem::new("Start with Windows", true, paths.startup.exists(), None);
    let quit_item = MenuItem::new("Quit", true, None);

    let menu = Menu::new();
    menu.append_items(&[
        &status_item,
        &open_item,
        &start_item,
        &stop_item,
        &doctor_item,
        &logs_item,
        &env_item,
        &PredefinedMenuItem::separator(),
        &install_item,
        &uninstall_item,
        &startup_item,
        &PredefinedMenuItem::separator(),
        &quit_item,
    ])
    .map_err(|e| format!("build menu: {e}"))?;

    // External mode: something already answers on the port (Docker/WSL2) or the
    // sibling gateway could not be spawned.
    let external = http_get(&bind, "/health").is_some();
    let mut supervisor = Supervisor::default();
    if !external {
        if let Err(e) = supervisor.start(exe_dir) {
            append_tray_log(&e);
        }
    }
    start_item.set_enabled(!external && !supervisor.running());
    stop_item.set_enabled(!external && supervisor.running());

    let tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("sfoltire")
        .with_icon(icon(Health::Amber))
        .build()
        .map_err(|e| format!("create tray icon: {e}"))?;

    let shared = Arc::new(Mutex::new(HealthReport::default()));
    spawn_health_thread(bind.clone(), Arc::clone(&shared));

    let ids = Ids {
        open: open_item.id().clone(),
        start: start_item.id().clone(),
        stop: stop_item.id().clone(),
        doctor: doctor_item.id().clone(),
        logs: logs_item.id().clone(),
        env: env_item.id().clone(),
        install: install_item.id().clone(),
        uninstall: uninstall_item.id().clone(),
        startup: startup_item.id().clone(),
        quit: quit_item.id().clone(),
    };
    let receiver = MenuEvent::receiver();
    let mut last_health: Option<Health> = None;
    let mut msg: MSG = unsafe { std::mem::zeroed() };

    loop {
        unsafe {
            let wait = MsgWaitForMultipleObjectsEx(0, std::ptr::null(), 250, QS_ALLINPUT, 0);
            if wait == WAIT_FAILED {
                break;
            }
            while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    supervisor.stop();
                    return Ok(());
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        while let Ok(event) = receiver.try_recv() {
            let id = event.id();
            if id == &ids.open {
                open_url(&bind.web_url());
            } else if id == &ids.start {
                if let Err(e) = supervisor.start(exe_dir) {
                    append_tray_log(&e);
                    error_box(&e);
                }
            } else if id == &ids.stop {
                supervisor.stop();
            } else if id == &ids.doctor {
                open_doctor_terminal(exe_dir);
            } else if id == &ids.logs {
                open_path(&logs_dir());
            } else if id == &ids.env {
                open_path(&exe_dir.join(".env"));
            } else if id == &ids.install {
                if let Err(e) = install_shortcuts(exe_dir, appdata, bind.port) {
                    error_box(&e);
                }
            } else if id == &ids.uninstall {
                if let Err(e) = uninstall_shortcuts(appdata) {
                    error_box(&e);
                }
            } else if id == &ids.startup {
                if startup_item.is_checked() {
                    if let Err(e) = create_lnk(
                        &paths.startup,
                        &exe_dir.join("sfoltire-tray.exe"),
                        None,
                        exe_dir,
                    ) {
                        error_box(&e);
                    }
                } else if paths.startup.exists() {
                    let _ = fs::remove_file(&paths.startup);
                }
            } else if id == &ids.quit {
                supervisor.stop();
                return Ok(());
            }
            start_item.set_enabled(!external && !supervisor.running());
            stop_item.set_enabled(!external && supervisor.running());
        }

        supervisor.reap();
        let running = supervisor.running();
        let want_start = !external && !running;
        let want_stop = !external && running;
        if start_item.is_enabled() != want_start {
            start_item.set_enabled(want_start);
        }
        if stop_item.is_enabled() != want_stop {
            stop_item.set_enabled(want_stop);
        }
        let report = shared.lock().map(|guard| guard.clone()).unwrap_or_default();
        if last_health != Some(report.health) {
            let _ = tray.set_icon(Some(icon(report.health)));
            let _ = tray.set_tooltip(Some(report.tooltip(external, bind.port)));
            status_item.set_text(format!(
                "Status: {}",
                report.status_label(external, bind.port)
            ));
            last_health = Some(report.health);
        }
    }
    supervisor.stop();
    Ok(())
}

struct Ids {
    open: MenuId,
    start: MenuId,
    stop: MenuId,
    doctor: MenuId,
    logs: MenuId,
    env: MenuId,
    install: MenuId,
    uninstall: MenuId,
    startup: MenuId,
    quit: MenuId,
}

fn icon(health: Health) -> Icon {
    Icon::from_rgba(badge_rgba(health), ICON_SIZE, ICON_SIZE).expect("built-in icon is valid")
}

fn spawn_health_thread(bind: BindAddr, shared: Arc<Mutex<HealthReport>>) {
    std::thread::spawn(move || loop {
        let report = match http_get(&bind, "/health") {
            Some((status, body)) => classify(Some(status), &body),
            None => classify(None, ""),
        };
        if let Ok(mut guard) = shared.lock() {
            *guard = report;
        }
        std::thread::sleep(Duration::from_secs(5));
    });
}

fn http_get(bind: &BindAddr, path: &str) -> Option<(u16, String)> {
    let host = bind.probe_host();
    let addr = (host, bind.port).to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(800)).ok()?;
    // /health probes embedder/upstream with a bounded budget; allow margin
    // so a degraded-but-answering gateway renders Amber instead of Red.
    stream.set_read_timeout(Some(Duration::from_secs(4))).ok()?;
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .ok()?;
    write!(
        stream,
        "GET {path} HTTP/1.0\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).ok()?;
    let status = buf
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    let body = buf.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    Some((status, body))
}

// ── child process + job object ─────────────────────────────────────────────

struct Job(HANDLE);

impl Job {
    fn new() -> Option<Self> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                std::ptr::addr_of!(info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self(job))
        }
    }

    fn assign(&self, child: &Child) -> bool {
        use std::os::windows::io::AsRawHandle;
        unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle().cast()) != 0 }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // KILL_ON_JOB_CLOSE: closing the last handle terminates the child tree.
        unsafe { CloseHandle(self.0) };
    }
}

#[derive(Default)]
struct Supervisor {
    job: Option<Job>,
    child: Option<Child>,
}

impl Supervisor {
    fn start(&mut self, exe_dir: &Path) -> Result<(), String> {
        if self.child.is_some() {
            return Ok(());
        }
        let gateway = exe_dir.join("sfoltire.exe");
        if !gateway.is_file() {
            return Err(format!(
                "sfoltire.exe not found next to the tray: {}",
                gateway.display()
            ));
        }
        let log = log_file(&local_appdata());
        if let Some(dir) = log.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        let _ = rotate_if_needed(&log, MAX_LOG_BYTES);
        let stdout = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
            .map_err(|e| format!("open {}: {e}", log.display()))?;
        let stderr = stdout
            .try_clone()
            .map_err(|e| format!("clone log handle: {e}"))?;
        let job = Job::new();
        let child = Command::new(&gateway)
            .arg("serve")
            .current_dir(exe_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr))
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", gateway.display()))?;
        if let Some(job) = &job {
            if !job.assign(&child) {
                append_tray_log("warning: could not attach gateway to the job object");
            }
        }
        self.job = job;
        self.child = Some(child);
        Ok(())
    }

    fn stop(&mut self) {
        // Closing the job first guarantees the whole child tree dies.
        self.job = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn reap(&mut self) {
        let exited = self
            .child
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(Some(_))));
        if exited {
            self.child = None;
            self.job = None;
        }
    }

    fn running(&self) -> bool {
        self.child.is_some()
    }
}

// ── single instance mutex ─────────────────────────────────────────────────

struct Singleton(HANDLE);

impl Singleton {
    fn acquire() -> Option<Self> {
        let name = wide("Local\\sfoltire-tray-singleton");
        unsafe {
            SetLastError(0);
            let handle = CreateMutexW(std::ptr::null(), 0, name.as_ptr());
            if handle.is_null() {
                return None;
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(handle);
                return None;
            }
            Some(Self(handle))
        }
    }
}

impl Drop for Singleton {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.0) };
    }
}

// ── shortcuts ─────────────────────────────────────────────────────────────

fn install_shortcuts(exe_dir: &Path, appdata: &Path, port: u16) -> Result<(), String> {
    let paths = shortcut_paths(appdata);
    fs::create_dir_all(&paths.folder)
        .map_err(|e| format!("create {}: {e}", paths.folder.display()))?;
    let tray_exe = exe_dir.join("sfoltire-tray.exe");
    create_lnk(&paths.tray, &tray_exe, None, exe_dir)?;
    let comspec = std::env::var_os("ComSpec")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Windows\\System32\\cmd.exe"));
    create_lnk(
        &paths.doctor,
        &comspec,
        // No inner quotes: the file name has no spaces, the shortcut's
        // working directory is the exe dir, and pre-quoting gets
        // double-escaped by Command argument quoting on the menu path.
        Some("/K sfoltire.exe doctor"),
        exe_dir,
    )?;
    fs::write(&paths.web_ui, url_file_contents(port))
        .map_err(|e| format!("write {}: {e}", paths.web_ui.display()))?;
    Ok(())
}

fn uninstall_shortcuts(appdata: &Path) -> Result<(), String> {
    let paths = shortcut_paths(appdata);
    if paths.folder.exists() {
        fs::remove_dir_all(&paths.folder)
            .map_err(|e| format!("remove {}: {e}", paths.folder.display()))?;
    }
    if paths.startup.exists() {
        fs::remove_file(&paths.startup)
            .map_err(|e| format!("remove {}: {e}", paths.startup.display()))?;
    }
    Ok(())
}

fn create_lnk(
    lnk: &Path,
    target: &Path,
    arguments: Option<&str>,
    working_dir: &Path,
) -> Result<(), String> {
    let mut link = mslnk::ShellLink::new(target)
        .map_err(|e| format!("create link for {}: {e}", target.display()))?;
    link.set_working_dir(Some(working_dir.to_string_lossy().into_owned()));
    if let Some(arguments) = arguments {
        link.set_arguments(Some(arguments.to_string()));
    }
    link.create_lnk(lnk)
        .map_err(|e| format!("write {}: {e}", lnk.display()))
}

// ── helpers ───────────────────────────────────────────────────────────────

fn wide(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}

fn appdata_dir() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn local_appdata() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn logs_dir() -> PathBuf {
    log_file(&local_appdata())
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn append_tray_log(message: &str) {
    let dir = logs_dir();
    let _ = fs::create_dir_all(&dir);
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("sfoltire-tray.log"))
    {
        let _ = writeln!(file, "{message}");
    }
}

fn open_url(url: &str) {
    let operation = wide("open");
    let file = wide(url);
    unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            operation.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        );
    }
}

fn open_path(path: &Path) {
    open_url(&path.to_string_lossy());
}

fn open_doctor_terminal(exe_dir: &Path) {
    let comspec = std::env::var_os("ComSpec")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Windows\\System32\\cmd.exe"));
    let _ = Command::new(comspec)
        .current_dir(exe_dir)
        // Separate args, no pre-quoting: Rust's Command quoting would
        // backslash-escape embedded quotes, which cmd.exe cannot parse
        // (""sfoltire.exe" doctor" -> "not recognized"). The exe sits in
        // the working directory and its name has no spaces.
        .args(["/K", "sfoltire.exe", "doctor"])
        .creation_flags(CREATE_NEW_CONSOLE)
        .spawn();
}

fn message_box(text: &str, icon: u32) {
    let text = wide(text);
    let caption = wide("sfoltire");
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            text.as_ptr(),
            caption.as_ptr(),
            MB_OK | icon,
        );
    }
}

fn error_box(text: &str) {
    append_tray_log(text);
    message_box(text, MB_ICONERROR);
}

fn info_box(text: &str) {
    message_box(text, MB_ICONINFORMATION);
}

fn fatal(text: &str) {
    error_box(text);
}
