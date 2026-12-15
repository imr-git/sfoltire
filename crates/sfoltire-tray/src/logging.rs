//! Log location and size-based rotation (pure enough to test on any OS).

use std::io;
use std::path::{Path, PathBuf};

/// Rotate once the gateway log grows past 5 MiB.
pub const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

#[cfg_attr(not(test), allow(dead_code))]
pub fn should_rotate(size: u64) -> bool {
    size > MAX_LOG_BYTES
}

/// `%LOCALAPPDATA%\sfoltire\logs\sfoltire.log`
pub fn log_file(local_appdata: &Path) -> PathBuf {
    local_appdata
        .join("sfoltire")
        .join("logs")
        .join("sfoltire.log")
}

/// `sfoltire.log` → `sfoltire.log.1`
pub fn backup_path(log: &Path) -> PathBuf {
    let mut name = log.file_name().unwrap_or_default().to_os_string();
    name.push(".1");
    log.with_file_name(name)
}

/// Rename `log` to `log.1` when it exceeds `max_bytes`. Returns whether it moved.
pub fn rotate_if_needed(log: &Path, max_bytes: u64) -> io::Result<bool> {
    let Ok(meta) = std::fs::metadata(log) else {
        return Ok(false);
    };
    if meta.len() <= max_bytes {
        return Ok(false);
    }
    let backup = backup_path(log);
    if backup.exists() {
        std::fs::remove_file(&backup)?;
    }
    std::fs::rename(log, backup)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "sfoltire-tray-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    #[test]
    fn threshold_is_strictly_greater_than_five_mib() {
        assert!(!should_rotate(MAX_LOG_BYTES));
        assert!(should_rotate(MAX_LOG_BYTES + 1));
    }

    #[test]
    fn paths_live_under_local_appdata() {
        let log = log_file(Path::new("C:/Profiles/x/AppData/Local"));
        assert!(log.ends_with("sfoltire/logs/sfoltire.log"));
        assert_eq!(
            backup_path(Path::new("C:/logs/sfoltire.log")),
            PathBuf::from("C:/logs/sfoltire.log.1")
        );
    }

    #[test]
    fn rotates_only_when_oversized() {
        let dir = scratch("rotate");
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("sfoltire.log");
        std::fs::write(&log, b"0123456789").unwrap();

        assert!(!rotate_if_needed(&log, 10).unwrap());
        assert!(log.exists());

        assert!(rotate_if_needed(&log, 5).unwrap());
        assert!(!log.exists());
        assert_eq!(std::fs::read(backup_path(&log)).unwrap(), b"0123456789");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
