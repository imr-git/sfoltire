//! Pure-Rust structural fingerprinting and failure/pass classifiers for the
//! `failed_attempts` regression ledger (`[REGRESSION WARNING]`).
//!
//! Uses `sha2::Sha256` (zero new crates, zero OpenSSL):
//! 1. Full-file / full-code payloads: comment- and whitespace-stripped token
//!    stream hashed with `Sha256`.
//! 2. Partial diff / `Edit` / `Patch` payloads (`+/-` unified diff hunks or
//!    `old_string -> new_string` edits): `(normalized_path, -lines, +lines)`
//!    normalized and hashed with `Sha256`.

use sha2::{Digest, Sha256};

use crate::canonical::truncate_chars;
use crate::neardup::normalize_for_neardup;
use crate::refold::is_error_signal_line;

/// Normalize a file path for cross-turn comparison (strips leading `./` and
/// outer whitespace).
pub fn normalize_edit_path(path: Option<&str>) -> String {
    path.unwrap_or("")
        .trim()
        .trim_start_matches("./")
        .to_string()
}

/// Strip `// ...`, `# ...` (not `#!` or `#[`), and `/* ... */` comments and
/// collapse whitespace runs into single spaces so formatting/comment-only edits
/// produce identical structural fingerprints.
pub fn strip_comments_and_normalize_tokens(code: &str) -> String {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut cleaned = String::with_capacity(len);
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i < len {
        let b = bytes[i];
        if in_single {
            cleaned.push(b as char);
            if b == b'\\' && i + 1 < len {
                cleaned.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            cleaned.push(b as char);
            if b == b'\\' && i + 1 < len {
                cleaned.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }

        // Line comment `//`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            cleaned.push(' ');
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            cleaned.push(' ');
            continue;
        }
        // Python/Shell `#` line comment (preserve Rust attributes `#[` and shebang `#!`).
        if b == b'#' && (i + 1 >= len || !matches!(bytes[i + 1], b'[' | b'!')) {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            cleaned.push(' ');
            continue;
        }
        if b == b'\'' {
            // Only enter single-quoted literal mode if a closing `'` exists on
            // the same line (avoids Rust lifetimes like `'a` or `'static`
            // swallowing the rest of the file and disabling comment stripping).
            let mut k = i + 1;
            let mut has_close = false;
            while k < len && bytes[k] != b'\n' {
                if bytes[k] == b'\\' && k + 1 < len {
                    k += 2;
                    continue;
                }
                if bytes[k] == b'\'' {
                    has_close = true;
                    break;
                }
                k += 1;
            }
            if has_close {
                in_single = true;
            }
            cleaned.push('\'');
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = true;
            cleaned.push('"');
            i += 1;
            continue;
        }

        let ch = code[i..].chars().next().unwrap();
        cleaned.push(ch);
        i += ch.len_utf8();
    }

    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn looks_like_partial_diff(payload: &str) -> bool {
    let mut has_minus = false;
    let mut has_plus = false;
    for line in payload.lines() {
        if line.starts_with("--- ") || line.starts_with("+++ ") || line.starts_with("@@ ") {
            return true;
        }
        if line.starts_with('-') && !line.starts_with("--") {
            has_minus = true;
        } else if line.starts_with('+') && !line.starts_with("++") {
            has_plus = true;
        }
    }
    has_minus && has_plus
}

/// Two-level `Sha256` structural fingerprint (hex):
/// - Partial diff / patch payloads: hashes `(normalized_path, normalized -lines, normalized +lines)`.
/// - Full file / code payloads: hashes `(normalized_path, comment- and whitespace-stripped tokens)`.
pub fn structural_fingerprint(path: Option<&str>, payload: &str) -> String {
    let norm_path = normalize_edit_path(path);
    let mut hasher = Sha256::new();
    hasher.update(b"sfoltire:struct:v1\n");
    hasher.update(norm_path.as_bytes());
    hasher.update(b"\n");

    if looks_like_partial_diff(payload) {
        hasher.update(b"diff\n");
        let mut minus_lines = Vec::new();
        let mut plus_lines = Vec::new();
        for line in payload.lines() {
            if line.starts_with("--- ") || line.starts_with("+++ ") || line.starts_with("@@ ") {
                continue;
            }
            if let Some(rest) = line.strip_prefix('-') {
                let norm = strip_comments_and_normalize_tokens(rest);
                if !norm.is_empty() {
                    minus_lines.push(norm);
                }
            } else if let Some(rest) = line.strip_prefix('+') {
                let norm = strip_comments_and_normalize_tokens(rest);
                if !norm.is_empty() {
                    plus_lines.push(norm);
                }
            }
        }
        for l in minus_lines {
            hasher.update(b"-");
            hasher.update(l.as_bytes());
            hasher.update(b"\n");
        }
        for l in plus_lines {
            hasher.update(b"+");
            hasher.update(l.as_bytes());
            hasher.update(b"\n");
        }
    } else {
        hasher.update(b"full\n");
        let norm = strip_comments_and_normalize_tokens(payload);
        hasher.update(norm.as_bytes());
    }

    hex::encode(hasher.finalize())
}

/// Hash the normalized diagnostic/error signature of a failing test/compiler
/// output (`Sha256` hex).
pub fn error_signature_sha256(output: &str) -> String {
    let mut sig_lines: Vec<String> = output
        .lines()
        .filter(|l| is_error_signal_line(l))
        .take(8)
        .map(|l| {
            normalize_for_neardup(l)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|l| !l.is_empty())
        .collect();
    if sig_lines.is_empty() {
        sig_lines = output
            .lines()
            .rev()
            .filter(|l| !l.trim().is_empty())
            .take(4)
            .map(|l| {
                normalize_for_neardup(l)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
    }
    let mut hasher = Sha256::new();
    hasher.update(b"sfoltire:errsig:v1\n");
    for l in sig_lines {
        hasher.update(l.as_bytes());
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

/// Extract a compact error snippet (`<= max_chars`) from failing output.
pub fn compact_error_snippet(output: &str, max_chars: usize) -> String {
    let mut picked: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && is_error_signal_line(l))
        .take(3)
        .collect();
    if picked.is_empty() {
        picked = output
            .lines()
            .rev()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(2)
            .collect();
        picked.reverse();
    }
    let joined = picked.join(" | ");
    truncate_chars(&joined, max_chars).to_string()
}

/// Compact summary of the attempted edit (`<= max_chars`).
pub fn compact_diff_summary(path: Option<&str>, payload: &str, max_chars: usize) -> String {
    let p = normalize_edit_path(path);
    let first = payload
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("--- ") && !l.starts_with("+++ "))
        .unwrap_or("");
    let raw = if p.is_empty() {
        first.to_string()
    } else if first.is_empty() {
        p
    } else {
        format!("{p}: {first}")
    };
    truncate_chars(&raw, max_chars).to_string()
}

/// True when a shell command string invokes a test, lint, or build runner
/// (rather than exploratory read-only commands like `ls`, `git status`, `rg`, `cat`).
pub fn is_test_or_build_command(cmd: &str) -> bool {
    let low = cmd.trim().to_ascii_lowercase();
    if low.is_empty() {
        return false;
    }
    const RUNNERS: &[&str] = &[
        "cargo test",
        "cargo check",
        "cargo clippy",
        "cargo build",
        "pytest",
        "unittest",
        "npm test",
        "npm run test",
        "npm run build",
        "pnpm test",
        "yarn test",
        "vitest",
        "jest",
        "go test",
        "go build",
        "mvn test",
        "gradle test",
        "dotnet test",
        "rspec",
        "phpunit",
        "ctest",
        "tsc",
        "rustc",
        "check.sh",
        "make test",
        "make check",
    ];
    RUNNERS.iter().any(|r| low.contains(r))
}

fn parse_exit_code_line(line: &str) -> Option<i32> {
    let trimmed = line.trim().to_ascii_lowercase();
    for prefix in [
        "exit code:",
        "exited with code ",
        "exit status:",
        "command exited with code ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let num = rest
                .trim()
                .trim_end_matches('.')
                .split_whitespace()
                .next()?;
            if let Ok(code) = num.parse::<i32>() {
                return Some(code);
            }
        }
    }
    None
}

/// True when a test/build tool output indicates a failing run (`exit != 0` on
/// an exit-status line or concrete compiler/test failure diagnostics).
pub fn is_failing_test_output(output: &str) -> bool {
    // Check explicit exit-code lines first (immune to substrings inside assertion text).
    if let Some(code) = output.lines().rev().find_map(parse_exit_code_line) {
        if code != 0 {
            return true;
        }
    }
    let low = output.to_ascii_lowercase();
    if low.contains("test result: failed")
        || low.contains("could not compile")
        || low.contains("assertion failed")
        || low.contains("assertionerror")
        || low.contains("traceback (most recent call last)")
        || low.contains("panicked at ")
        || low.contains("error[e")
    {
        return true;
    }
    output
        .lines()
        .any(|l| l.trim_start().starts_with("FAILED ") || l.contains("... FAILED"))
}

/// True when a test/build tool output clearly indicates a passing run (`exit 0`
/// line or explicit test-runner ok summary with zero failure signals).
pub fn is_passing_test_output(output: &str) -> bool {
    if output.trim().is_empty() || is_failing_test_output(output) {
        return false;
    }
    if let Some(code) = output.lines().rev().find_map(parse_exit_code_line) {
        return code == 0;
    }
    let low = output.to_ascii_lowercase();
    low.contains("test result: ok.")
        || (low.contains(" passed") && !low.contains("0 passed") && !low.contains("failed"))
        || low.contains("all checks passed")
        || low.contains("finished `dev` profile")
        || low.contains("finished `test` profile")
        || low.contains("finished `release` profile")
}

/// Format compact `<tried_and_failed>` / `[REGRESSION WARNING]` note for `tail.step`.
pub fn format_regression_warning(path: &str, error_snippet: &str, prior_count: i64) -> String {
    let target = if path.trim().is_empty() {
        "this edit"
    } else {
        path.trim()
    };
    let snippet = truncate_chars(error_snippet.trim(), 160);
    format!(
        "<tried_and_failed>[REGRESSION WARNING: identical structural edit on {target} already failed ({prior_count}x): {snippet} — choose a different approach]</tried_and_failed>"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_code_fingerprint_ignores_comments_and_whitespace() {
        let a = "pub fn add(x: i32, y: i32) -> i32 {\n    // sum values\n    x + y\n}\n";
        let b = "pub fn add(x: i32, y: i32) -> i32 { /* different comment */ x + y }";
        let c = "pub fn add(x: i32, y: i32) -> i32 { x - y }";
        assert_eq!(
            structural_fingerprint(Some("./src/math.rs"), a),
            structural_fingerprint(Some("src/math.rs"), b)
        );
        assert_ne!(
            structural_fingerprint(Some("src/math.rs"), a),
            structural_fingerprint(Some("src/math.rs"), c)
        );
    }

    #[test]
    fn partial_diff_fingerprint_is_stable_across_hunk_line_numbers() {
        let diff1 = "@@ -10,3 +10,3 @@\n-    let x = a + 1;\n+    let x = a + 2;\n";
        let diff2 = "@@ -42,3 +42,3 @@\n-  let x = a + 1; // old\n+  let x = a + 2; // new\n";
        let diff3 = "@@ -42,3 +42,3 @@\n-  let x = a + 1;\n+  let x = a + 3;\n";
        assert_eq!(
            structural_fingerprint(Some("src/lib.rs"), diff1),
            structural_fingerprint(Some("./src/lib.rs"), diff2)
        );
        assert_ne!(
            structural_fingerprint(Some("src/lib.rs"), diff1),
            structural_fingerprint(Some("src/lib.rs"), diff3)
        );
    }

    #[test]
    fn test_output_classifiers_distinguish_fail_and_pass() {
        assert!(is_failing_test_output(
            "test auth::works ... FAILED\ntest result: FAILED. 0 passed; 1 failed"
        ));
        assert!(!is_passing_test_output(
            "test auth::works ... FAILED\ntest result: FAILED. 0 passed; 1 failed"
        ));
        assert!(is_passing_test_output(
            "test result: ok. 42 passed; 0 failed; 0 ignored"
        ));
        assert!(!is_failing_test_output(
            "test result: ok. 42 passed; 0 failed; 0 ignored"
        ));
    }
}
