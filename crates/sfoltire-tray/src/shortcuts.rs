//! Start Menu / Startup shortcut paths and the `.url` payload.
//!
//! Creating the native `.lnk` files is a Windows-only concern handled in
//! `win.rs`; everything here is pure and testable on every OS.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortcutPaths {
    pub folder: PathBuf,
    pub tray: PathBuf,
    pub doctor: PathBuf,
    pub web_ui: PathBuf,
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
        startup: programs.join("Startup").join("sfoltire.lnk"),
        folder,
    }
}

/// Windows `.url` Internet Shortcut (CRLF, as Explorer expects).
pub fn url_file_contents(port: u16) -> String {
    format!("[InternetShortcut]\r\nURL=http://127.0.0.1:{port}\r\n")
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
        assert_eq!(
            paths.startup,
            PathBuf::from("C:/Profiles/x/AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup/sfoltire.lnk")
        );
        assert_eq!(paths.folder, paths.tray.parent().unwrap());
    }
}
