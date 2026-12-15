//! Start Menu / Startup shortcut paths and the payloads the tray writes into
//! them.
//!
//! Creating the native `.lnk` files is a Windows-only concern handled in
//! `win.rs`; everything here is pure and testable on every OS.

use std::path::{Path, PathBuf};

/// Published uninstaller fetched by the Start Menu shortcut, so users never
/// have to locate `scripts/uninstall.ps1` in the repository themselves.
pub const UNINSTALL_SCRIPT_URL: &str =
    "https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/uninstall.ps1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortcutPaths {
    pub folder: PathBuf,
    pub tray: PathBuf,
    pub doctor: PathBuf,
    pub web_ui: PathBuf,
    pub uninstall: PathBuf,
    pub startup: PathBuf,
}

/// Build the expected paths under `%APPDATA%`.
pub fn shortcut_paths(appdata: &Path) -> ShortcutPaths {
    let programs = appdata
        .join("Microsoft")
        .join("Windows")
        .join("Start Menu")
        .join("Programs");
    let folder = programs.join("sfoltire");
    ShortcutPaths {
        tray: folder.join("sfoltire.lnk"),
        doctor: folder.join("sfoltire Doctor.lnk"),
        web_ui: folder.join("sfoltire Web UI.url"),
        uninstall: folder.join("Uninstall sfoltire.lnk"),
        startup: programs.join("Startup").join("sfoltire.lnk"),
        folder,
    }
}

/// Windows `.url` Internet Shortcut (CRLF, as Explorer expects).
pub fn url_file_contents(port: u16) -> String {
    format!("[InternetShortcut]\r\nURL=http://127.0.0.1:{port}\r\n")
}

/// `powershell.exe` under the Windows directory. Resolved from `%SystemRoot%`
/// so the shortcut keeps working when PowerShell is not on `PATH`.
pub fn powershell_path(system_root: &Path) -> PathBuf {
    system_root
        .join("System32")
        .join("WindowsPowerShell")
        .join("v1.0")
        .join("powershell.exe")
}

/// `--quiet`: console installers pass this so shortcut (un)install never
/// blocks on the modal confirmation box. Errors are logged instead.
pub fn wants_quiet(args: &[String]) -> bool {
    args.iter().any(|a| a == "--quiet")
}

/// Arguments for the uninstall shortcut: run the published uninstaller inside
/// the console window that PowerShell opens for itself.
pub fn uninstall_arguments() -> String {
    format!("-NoProfile -ExecutionPolicy Bypass -Command \"irm {UNINSTALL_SCRIPT_URL} | iex\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_file_uses_crlf_and_the_local_port() {
        assert_eq!(
            url_file_contents(8083),
            "[InternetShortcut]\r\nURL=http://127.0.0.1:8083\r\n"
        );
    }

    #[test]
    fn shortcuts_live_under_the_start_menu() {
        let paths = shortcut_paths(Path::new("C:/Profiles/x/AppData/Roaming"));
        assert_eq!(
            paths.tray,
            PathBuf::from("C:/Profiles/x/AppData/Roaming/Microsoft/Windows/Start Menu/Programs/sfoltire/sfoltire.lnk")
        );
        assert!(paths.doctor.ends_with("sfoltire Doctor.lnk"));
        assert!(paths.web_ui.ends_with("sfoltire Web UI.url"));
        assert!(paths.uninstall.ends_with("Uninstall sfoltire.lnk"));
        assert_eq!(paths.uninstall.parent(), Some(paths.folder.as_path()));
        assert_eq!(
            paths.startup,
            PathBuf::from("C:/Profiles/x/AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup/sfoltire.lnk")
        );
        assert_eq!(paths.folder, paths.tray.parent().unwrap());
    }

    #[test]
    fn powershell_lives_under_the_windows_directory() {
        assert_eq!(
            powershell_path(Path::new("C:/Windows")),
            PathBuf::from("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
        );
    }

    #[test]
    fn quiet_flag_is_detected_only_when_present() {
        let with_quiet: Vec<String> = ["--install-shortcuts", "--quiet"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(wants_quiet(&with_quiet));
        let without: Vec<String> = ["--uninstall-shortcuts"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(!wants_quiet(&without));
        assert!(!wants_quiet(&[]));
    }

    #[test]
    fn uninstall_shortcut_runs_the_published_script() {
        // The full command line the shortcut stores: target + arguments.
        let command_line = format!("powershell.exe {}", uninstall_arguments());
        assert!(command_line.starts_with("powershell.exe -NoProfile "));
        assert!(command_line.contains("-ExecutionPolicy Bypass"));
        assert!(command_line.contains(UNINSTALL_SCRIPT_URL));
        assert!(command_line.ends_with("| iex\""));
        assert_eq!(
            UNINSTALL_SCRIPT_URL,
            "https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/uninstall.ps1"
        );
    }
}
