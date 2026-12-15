//! Windows system-tray companion for sfoltire.
//!
//! The crate is intentionally excluded from the main workspace: only the
//! pure helper modules compile everywhere, while the tray UI, job-object
//! supervisor and `.lnk` creation are `cfg(windows)`.

#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
#![cfg_attr(not(any(windows, test)), allow(dead_code))]

mod config;
mod health;
mod icons;
mod logging;
mod managed;
mod shortcuts;

#[cfg(windows)]
mod win;

fn main() {
    #[cfg(windows)]
    win::run();

    #[cfg(not(windows))]
    eprintln!(
        "sfoltire-tray is a Windows-only companion (tray icon, shortcuts, gateway supervisor).\n\
         On this platform use `sfoltire doctor` instead."
    );
}
