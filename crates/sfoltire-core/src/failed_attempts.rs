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

fn supports_hash_line_comments(path: Option<&str>) -> bool {
    let Some(raw) = path.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let file_name = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let low_file = file_name.to_ascii_lowercase();
    if low_file == "makefile" || low_file == "dockerfile" || low_file.starts_with("dockerfile.") {
        return true;
    }
    let Some((_, ext)) = low_file.rsplit_once('.') else {
        return true;
    };
    !matches!(
        ext,
        "rs" | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "cc"
            | "cxx"
            | "cs"
            | "java"
            | "go"
            | "js"
            | "mjs"
            | "cjs"
            | "jsx"
            | "ts"
            | "tsx"
            | "css"
            | "scss"
            | "less"
            | "html"
            | "htm"
            | "sql"
            | "json"
    )
}

/// Detect a Rust raw string opening at `bytes[i]` (`r"..."`, `r#"..."#`,
/// `br"..."`, `br#"..."#`), returning `(prefix_len, num_hashes)` when matched.
fn detect_rust_raw_string(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let len = bytes.len();
    let r_pos = if bytes[i] == b'r' {
        if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
            return None;
        }
        i
    } else if bytes[i] == b'b' && i + 1 < len && bytes[i + 1] == b'r' {
        if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
            return None;
        }
        i + 1
    } else {
        return None;
    };

    let mut k = r_pos + 1;
    let mut hashes = 0usize;
    while k < len && bytes[k] == b'#' {
        hashes += 1;
        k += 1;
    }
    if k < len && bytes[k] == b'"' {
        Some((k + 1 - i, hashes))
    } else {
        None
    }
}

/// Strip `// ...`, `# ...` (for `#`-comment languages, preserving `#!`, `#[`,
/// Rust `r#"..."#` raw strings, and `r#ident`), and `/* ... */` comments, then
/// collapse whitespace runs into single spaces so formatting/comment-only edits
/// produce identical structural fingerprints.
pub fn strip_comments_and_normalize_tokens(code: &str) -> String {
    strip_comments_and_normalize_tokens_for_path(None, code)
}

/// Path-aware variant of [`strip_comments_and_normalize_tokens`].
pub fn strip_comments_and_normalize_tokens_for_path(path: Option<&str>, code: &str) -> String {
    let allow_hash_comments = supports_hash_line_comments(path);
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut cleaned = String::with_capacity(len);
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i < len {
        let b = bytes[i];
        if in_single {
            let ch = code[i..].chars().next().unwrap();
            cleaned.push(ch);
            if b == b'\\' && i + 1 < len {
                let next_ch = code[i + 1..].chars().next().unwrap();
                cleaned.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if b == b'\'' {
                in_single = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if in_double {
            let ch = code[i..].chars().next().unwrap();
            cleaned.push(ch);
            if b == b'\\' && i + 1 < len {
                let next_ch = code[i + 1..].chars().next().unwrap();
                cleaned.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += ch.len_utf8();
            continue;
        }

        // Rust raw string literal `r#"..."#` / `br#"..."#`: copy verbatim until
        // matching `"###` delimiter so `#"` never corrupts quote tracking.
        if let Some((open_len, hashes)) = detect_rust_raw_string(bytes, i) {
            let end_open = i + open_len;
            cleaned.push_str(&code[i..end_open]);
            i = end_open;
            while i < len {
                if bytes[i] == b'"'
                    && i + 1 + hashes <= len
                    && bytes[i + 1..i + 1 + hashes].iter().all(|&h| h == b'#')
                {
                    let close_end = i + 1 + hashes;
                    cleaned.push_str(&code[i..close_end]);
                    i = close_end;
                    break;
                }
                let ch = code[i..].chars().next().unwrap();
                cleaned.push(ch);
                i += ch.len_utf8();
            }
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
        // Python/Shell/TOML/YAML `#` line comment (preserve Rust attributes `#[`,
        // shebang `#!`, Rust raw identifiers `r#type`, and `#` in non-hash languages).
        let preceded_by_ident =
            i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if allow_hash_comments
            && b == b'#'
            && !preceded_by_ident
            && (i + 1 >= len || !matches!(bytes[i + 1], b'[' | b'!' | b'"'))
        {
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
/// - Hashes the lowercase file basename (so relative `src/calc.rs` and absolute
///   `/repo/src/calc.rs` produce the same structural hash, while DB lookup
///   verifies full segment-suffix path compatibility).
/// - Partial diff / patch payloads: hashes `(basename, normalized -lines, normalized +lines)`.
/// - Full file / code payloads: hashes `(basename, comment- and whitespace-stripped tokens)`.
pub fn structural_fingerprint(path: Option<&str>, payload: &str) -> String {
    let norm_path = normalize_edit_path(path);
    let basename = norm_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&norm_path)
        .to_ascii_lowercase();
    let mut hasher = Sha256::new();
    hasher.update(b"sfoltire:struct:v2\n");
    hasher.update(basename.as_bytes());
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
                let norm = strip_comments_and_normalize_tokens_for_path(path, rest);
                if !norm.is_empty() {
                    minus_lines.push(norm);
                }
            } else if let Some(rest) = line.strip_prefix('+') {
                let norm = strip_comments_and_normalize_tokens_for_path(path, rest);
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
        let norm = strip_comments_and_normalize_tokens_for_path(path, payload);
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
    let trimmed = line
        .trim()
        .trim_matches(|c: char| matches!(c, '[' | ']'))
        .to_ascii_lowercase();
    // `mini-swe-agent` / XML harness exit tag: `<returncode>1</returncode>`
    if let Some(start) = trimmed.find("<returncode>") {
        let after = &trimmed[start + "<returncode>".len()..];
        if let Some(end) = after.find("</returncode>") {
            if let Ok(code) = after[..end].trim().parse::<i32>() {
                return Some(code);
            }
        }
    }
    for prefix in [
        "exit code:",
        "exited with code ",
        "exit status:",
        "command exited with code ",
        "returncode:",
        "return code:",
        "process exited with status ",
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
        // mini-swe-agent `<returncode>` tags
        assert!(is_failing_test_output(
            "<output>some failure</output>\n<returncode>1</returncode>"
        ));
        assert!(is_passing_test_output(
            "<output>done</output>\n<returncode>0</returncode>"
        ));
    }

    #[test]
    fn rust_raw_strings_do_not_corrupt_comment_stripping() {
        let rs_a = "pub fn q() -> &'static str {\n    // leading comment\n    let sql = r#\"SELECT id FROM truth_facts WHERE tag = '#1'\"#;\n    // trailing comment A\n    sql\n}\n";
        let rs_b = "pub fn q() -> &'static str {\n    /* different comment */\n    let sql = r#\"SELECT id FROM truth_facts WHERE tag = '#1'\"#;\n    // trailing comment B\n    sql\n}\n";
        let rs_c = "pub fn q() -> &'static str {\n    let sql = r#\"SELECT id FROM truth_facts WHERE tag = '#2'\"#;\n    sql\n}\n";
        assert_eq!(
            structural_fingerprint(Some("src/db/truth.rs"), rs_a),
            structural_fingerprint(Some("src/db/truth.rs"), rs_b),
            "Rust raw string r#\"...\"# must not invert quote state and block trailing // stripping"
        );
        assert_ne!(
            structural_fingerprint(Some("src/db/truth.rs"), rs_a),
            structural_fingerprint(Some("src/db/truth.rs"), rs_c)
        );
    }
}
