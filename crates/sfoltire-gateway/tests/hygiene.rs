//! Repository hygiene.
//!
//! The repository is public: no absolute home paths, LAN addresses, API tokens
//! or real database passwords may be committed, and the embedded UI must never
//! assign untrusted text through `innerHTML`.
//!
//! Forbidden needles are assembled at runtime so this file does not match
//! itself when the scan runs.

use std::fs;
use std::path::{Path, PathBuf};

const MAX_SCAN_BYTES: u64 = 2 * 1024 * 1024;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

fn skip_dir(name: &str) -> bool {
    matches!(name, "target" | ".git" | "node_modules" | "assets")
}

fn skip_file(name: &str) -> bool {
    matches!(name, ".env" | ".env.local") || name.ends_with(".log") || name.ends_with(".bak")
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if !skip_dir(name) {
                    collect_files(&path, out);
                }
            }
        } else if meta.is_file() && meta.len() <= MAX_SCAN_BYTES {
            let ignored = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(skip_file);
            if !ignored {
                out.push(path);
            }
        }
    }
}

fn forbidden_needles() -> Vec<(&'static str, String)> {
    vec![
        ("absolute home path", ["", "home", ""].join("/")),
        ("LAN address", ["192", "168", ""].join(".")),
        ("HuggingFace token", ["h", "f", "_"].concat()),
        ("database password", ["cortex", "_gw"].concat()),
    ]
}

#[test]
fn tracked_files_carry_no_private_paths_or_secrets() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_files(&root, &mut files);
    assert!(!files.is_empty(), "no files found under {}", root.display());

    let needles = forbidden_needles();
    let mut violations = Vec::new();
    for path in &files {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        for (label, needle) in &needles {
            if text.contains(needle) {
                let line = text
                    .lines()
                    .position(|l| l.contains(needle))
                    .map(|i| i + 1)
                    .unwrap_or(0);
                let rel = path.strip_prefix(&root).unwrap_or(path);
                violations.push(format!("{}:{} ({label})", rel.display(), line));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "private data found in tracked files:\n{}",
        violations.join("\n")
    );
}

#[test]
fn ui_never_assigns_inner_html() {
    let app = Path::new(env!("CARGO_MANIFEST_DIR")).join("static/app.js");
    let source = fs::read_to_string(&app).expect("static/app.js");
    for banned in ["innerHTML", "insertAdjacentHTML", "outerHTML"] {
        assert!(
            !source.contains(banned),
            "static/app.js must not use {banned}"
        );
    }
}
