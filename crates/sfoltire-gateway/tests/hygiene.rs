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

fn skip_dir(root: &Path, path: &Path, name: &str) -> bool {
    // The git-ignored top-level `assets/` holds local scratch material; the
    // tracked `docs/assets/` (SVG/PNG) must still be scanned. `.atl/` is
    // local tooling state that ignores itself wholesale (`*` in its own
    // .gitignore) and can never be committed.
    matches!(name, "target" | ".git" | "node_modules" | ".atl")
        || (name == "assets" && path.parent() == Some(root))
}

/// Binary image formats are never scanned as text. Text assets (`.svg`, `.md`,
/// `.html`, `.js`, `.css`, ...) are still scanned.
fn is_binary_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp" | "ico"))
}

fn skip_file(name: &str) -> bool {
    matches!(name, ".env" | ".env.local") || name.ends_with(".log") || name.ends_with(".bak")
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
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
                if !skip_dir(root, &path, name) {
                    collect_files(root, &path, out);
                }
            }
        } else if meta.is_file() && meta.len() <= MAX_SCAN_BYTES {
            let ignored = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(skip_file);
            if !ignored && !is_binary_image(&path) {
                out.push(path);
            }
        }
    }
}

fn forbidden_needles() -> Vec<(&'static str, String, bool)> {
    vec![
        ("absolute home path", ["", "home", ""].join("/"), true),
        ("macOS home path", ["", "Users", ""].join("/"), true),
        ("LAN address", ["192", "168", ""].join("."), true),
        (
            "LAN hostname",
            ["j", "o", "n", "p", "c", "0", "1"].concat(),
            false,
        ),
        (
            "sudo credential",
            ["J", "o", "n", "i", "D", "i", "m", "o"].concat(),
            true,
        ),
        ("HuggingFace token", ["h", "f", "_"].concat(), true),
        ("GitHub token", ["g", "h", "p", "_"].concat(), true),
        (
            "OpenAI project token",
            ["s", "k", "-", "p", "r", "o", "j", "-"].concat(),
            true,
        ),
        ("AWS access key", ["A", "K", "I", "A"].concat(), true),
        ("database password", ["cortex", "_gw"].concat(), true),
    ]
}

fn collect_git_tracked(root: &Path) -> Vec<PathBuf> {
    let Ok(out) = std::process::Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    out.stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .filter_map(|s| std::str::from_utf8(s).ok())
        .map(|rel| root.join(rel))
        .filter(|p| !is_binary_image(p))
        .filter(|p| p.is_file() && fs::metadata(p).is_ok_and(|m| m.len() <= MAX_SCAN_BYTES))
        .collect()
}

#[test]
fn tracked_files_carry_no_private_paths_or_secrets() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_files(&root, &root, &mut files);
    let mut seen: std::collections::BTreeSet<PathBuf> = files.into_iter().collect();
    seen.extend(collect_git_tracked(&root));
    assert!(!seen.is_empty(), "no files found under {}", root.display());

    let needles = forbidden_needles();
    let mut violations = Vec::new();
    for path in &seen {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        let lower = text.to_ascii_lowercase();
        for (label, needle, case_sensitive) in &needles {
            let matched_line = if *case_sensitive {
                text.contains(needle)
                    .then(|| text.lines().position(|l| l.contains(needle)))
            } else {
                let nl = needle.to_ascii_lowercase();
                lower
                    .contains(&nl)
                    .then(|| lower.lines().position(|l| l.contains(&nl)))
            };
            if let Some(pos) = matched_line {
                let line = pos.map(|i| i + 1).unwrap_or(0);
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
