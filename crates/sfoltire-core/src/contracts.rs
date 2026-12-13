//! Deterministic pre-flight guards for long agent trajectories.
//!
//! Large multi-turn edits degrade primarily through *probabilistic recall drift*
//! rather than lack of reasoning: after an earlier file or schema block scrolls
//! out of immediate attention (or is folded), an LLM may reconstruct `date_01`
//! where the schema defined `date_1`, emit literal `\n` escapes on a single line,
//! or leave an unclosed bracket/JSON object/HTML `<script>` tag.
//!
//! Every helper here is pure, synchronous Rust (`< 0.5 ms` per call) and returns
//! **zero output** when inputs are clean, injecting a compact tail warning only
//! when a deterministic violation is proven.

use std::collections::{BTreeMap, BTreeSet};

/// Deterministic structural syntax pre-flight check on a written/edited file payload.
///
/// Designed for **zero false positives**: checks only languages/structures where
/// our pure-Rust lexer is exact (`.json`, Python string+comment+bracket lexer,
/// double-escaped `\n` single-line corruption, and truncated HTML `<script>`/`<style>`).
pub fn check_code_syntax(path: Option<&str>, code: &str) -> Option<String> {
    if code.is_empty() {
        return None;
    }
    let label = path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("payload");
    let ext = label
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();

    // 1. Double-escaped newline corruption: an entire multi-statement code file
    //    emitted onto 1-2 lines containing literal `\n` sequences.
    if matches!(
        ext.as_str(),
        "py" | "rs" | "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "html" | "htm" | "sh" | "toml"
    ) {
        if let Some(msg) = check_escaped_newline_corruption(label, code) {
            return Some(msg);
        }
    }

    match ext.as_str() {
        "json" => match serde_json::from_str::<serde_json::Value>(code) {
            Ok(_) => None,
            Err(err) => Some(format!(
                "[syntax_guard ({label}): invalid JSON at L{}:C{} — {}]",
                err.line(),
                err.column(),
                err
            )),
        },
        "py" => check_python_delimiters(label, code),
        "html" | "htm" => check_html_blocks(label, code),
        _ => None,
    }
}

fn check_escaped_newline_corruption(label: &str, code: &str) -> Option<String> {
    if code.len() < 160 {
        return None;
    }
    let real_newlines = code.bytes().filter(|&b| b == b'\n').count();
    if real_newlines > 1 {
        return None;
    }
    let bytes = code.as_bytes();
    let mut literal_escaped_n = 0usize;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\\' && bytes[i + 1] == b'n' {
            literal_escaped_n += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    if literal_escaped_n >= 6 {
        return Some(format!(
            "[syntax_guard ({label}): payload has {real_newlines} real newline(s) but {literal_escaped_n} literal '\\n' sequences — check for double-escaped newlines]"
        ));
    }
    None
}

fn check_python_delimiters(label: &str, code: &str) -> Option<String> {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut stack: Vec<(u8, usize)> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Line comment `# ...`
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // String literals (`"""`, `'''`, `"`, `'`) with raw-prefix detection (`r`/`R`).
        if b == b'"' || b == b'\'' {
            let quote = b;
            let raw = is_python_raw_prefix(bytes, i);
            let triple = i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote;
            let open_line = line;
            if triple {
                i += 3;
                let mut closed = false;
                while i < len {
                    if bytes[i] == b'\n' {
                        line += 1;
                        i += 1;
                    } else if !raw && bytes[i] == b'\\' {
                        if i + 1 < len && bytes[i + 1] == b'\n' {
                            line += 1;
                        }
                        i = (i + 2).min(len);
                    } else if i + 2 < len
                        && bytes[i] == quote
                        && bytes[i + 1] == quote
                        && bytes[i + 2] == quote
                    {
                        i += 3;
                        closed = true;
                        break;
                    } else {
                        i += 1;
                    }
                }
                if !closed {
                    return Some(format!(
                        "[syntax_guard ({label}): unclosed triple-quoted string opened at L{open_line}]"
                    ));
                }
            } else {
                i += 1;
                let mut closed = false;
                while i < len {
                    if bytes[i] == b'\n' {
                        return Some(format!(
                            "[syntax_guard ({label}): unterminated string literal at L{open_line}]"
                        ));
                    } else if !raw && bytes[i] == b'\\' {
                        i += 1;
                        if i < len && bytes[i] == b'\r' {
                            i += 1;
                        }
                        if i < len && bytes[i] == b'\n' {
                            line += 1;
                        }
                        i = (i + 1).min(len);
                    } else if bytes[i] == quote {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        i += 1;
                    }
                }
                if !closed {
                    return Some(format!(
                        "[syntax_guard ({label}): unterminated string literal at L{open_line}]"
                    ));
                }
            }
            continue;
        }

        match b {
            b'(' | b'[' | b'{' => stack.push((b, line)),
            b')' | b']' | b'}' => {
                let expected = match b {
                    b')' => b'(',
                    b']' => b'[',
                    _ => b'{',
                };
                match stack.pop() {
                    Some((open, _)) if open == expected => {}
                    Some((open, open_line)) => {
                        return Some(format!(
                            "[syntax_guard ({label}): mismatched '{}' at L{line} (opened '{}' at L{open_line})]",
                            b as char, open as char
                        ));
                    }
                    None => {
                        return Some(format!(
                            "[syntax_guard ({label}): unexpected closing '{}' at L{line}]",
                            b as char
                        ));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    if let Some((open, open_line)) = stack.last().copied() {
        return Some(format!(
            "[syntax_guard ({label}): unclosed '{}' opened at L{open_line}]",
            open as char
        ));
    }
    None
}

fn is_python_raw_prefix(bytes: &[u8], quote_idx: usize) -> bool {
    if quote_idx == 0 {
        return false;
    }
    let mut start = quote_idx;
    while start > 0 && bytes[start - 1].is_ascii_alphabetic() && quote_idx - start < 3 {
        start -= 1;
    }
    if start == quote_idx {
        return false;
    }
    // Preceding byte must not be an identifier character.
    if start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
        return false;
    }
    let prefix = &bytes[start..quote_idx];
    prefix
        .iter()
        .all(|c| matches!(c.to_ascii_lowercase(), b'r' | b'f' | b'b' | b'u'))
        && prefix.iter().any(|c| c.eq_ignore_ascii_case(&b'r'))
}

fn check_html_blocks(label: &str, code: &str) -> Option<String> {
    if code.len() < 200 {
        return None;
    }
    let lower = code.to_ascii_lowercase();
    let script_opens = count_html_open_tags(&lower, "script");
    let script_closes = lower.matches("</script").count();
    if script_opens > script_closes {
        return Some(format!(
            "[syntax_guard ({label}): unclosed <script> tag ({script_opens} opened, {script_closes} closed) — file may be truncated]"
        ));
    }
    let style_opens = count_html_open_tags(&lower, "style");
    let style_closes = lower.matches("</style").count();
    if style_opens > style_closes {
        return Some(format!(
            "[syntax_guard ({label}): unclosed <style> tag ({style_opens} opened, {style_closes} closed)]"
        ));
    }
    None
}

fn count_html_open_tags(lower: &str, tag: &str) -> usize {
    let needle = format!("<{tag}");
    let bytes = lower.as_bytes();
    let mut count = 0usize;
    let mut start = 0usize;
    while let Some(pos) = lower[start..].find(&needle) {
        let after_idx = start + pos + needle.len();
        let valid_boundary = bytes
            .get(after_idx)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'>' || *b == b'/');
        if valid_boundary {
            // Ignore self-closing `<script src="..." />` tags.
            let close_gt = lower[after_idx..]
                .find('>')
                .map(|p| after_idx + p)
                .unwrap_or(lower.len());
            let self_closing = close_gt > after_idx && bytes.get(close_gt - 1) == Some(&b'/');
            if !self_closing {
                count += 1;
            }
        }
        start = after_idx;
    }
    count
}

/// Normalize a compound identifier (`date_01`, `date_1`, `totalPlaced`,
/// `total_placed`) to a canonical skeleton (`"date|1"`, `"total|placed"`).
///
/// Returns `None` for single-segment words (`"count"`, `"value"`, `"index"`) so
/// ordinary vocabulary never triggers drift checks.
pub fn identifier_skeleton(ident: &str) -> Option<String> {
    if ident.len() < 4 || ident.len() > 64 {
        return None;
    }
    let bytes = ident.as_bytes();
    if bytes[0].is_ascii_digit() {
        return None;
    }
    // Ignore ALL_CAPS constants without digits (often env vars compared against lowercase words).
    let has_lower = bytes.iter().any(|b| b.is_ascii_lowercase());
    let has_digit = bytes.iter().any(|b| b.is_ascii_digit());
    if !has_lower && !has_digit {
        return None;
    }

    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut prev_kind = 0u8; // 0 = sep, 1 = lower, 2 = upper, 3 = digit

    for &b in bytes {
        if b == b'_' {
            if !cur.is_empty() {
                parts.push(normalize_skeleton_part(&cur));
                cur.clear();
            }
            prev_kind = 0;
            continue;
        }
        if !b.is_ascii_alphanumeric() {
            return None;
        }
        let kind = if b.is_ascii_digit() {
            3
        } else if b.is_ascii_uppercase() {
            2
        } else {
            1
        };
        let split = (prev_kind == 1 && kind == 2)
            || (prev_kind == 3 && kind != 3)
            || (prev_kind != 0 && prev_kind != 3 && kind == 3);
        if split && !cur.is_empty() {
            parts.push(normalize_skeleton_part(&cur));
            cur.clear();
        }
        cur.push((b as char).to_ascii_lowercase());
        prev_kind = kind;
    }
    if !cur.is_empty() {
        parts.push(normalize_skeleton_part(&cur));
    }

    if parts.len() < 2 {
        return None;
    }
    // Require at least one alphabetic segment of length >= 3 so tiny loop tokens (`x_1`, `i0`) don't fire.
    if !parts
        .iter()
        .any(|p| p.len() >= 3 && p.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return None;
    }
    Some(parts.join("|"))
}

fn normalize_skeleton_part(part: &str) -> String {
    if part.bytes().all(|b| b.is_ascii_digit()) {
        let stripped = part.trim_start_matches('0');
        if stripped.is_empty() {
            "0".to_string()
        } else {
            stripped.to_string()
        }
    } else {
        part.to_string()
    }
}

/// Extract distinct compound identifiers (with their canonical skeletons) from text.
pub fn extract_compound_identifiers(text: &str) -> Vec<(String, String)> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<(String, String)> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            // Skip hexadecimal hashes (`mem:ab12...`, commit hashes) and URL paths.
            let prev = start.checked_sub(1).and_then(|p| bytes.get(p)).copied();
            if prev == Some(b':') || prev == Some(b'/') {
                continue;
            }
            let raw = &text[start..i];
            let trimmed = raw.trim_matches('_');
            if trimmed.len() >= 4
                && !is_hex_hash(trimmed)
                && seen.insert(trimmed.to_string())
                && out.len() < 512
            {
                if let Some(skel) = identifier_skeleton(trimmed) {
                    out.push((trimmed.to_string(), skel));
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn is_hex_hash(s: &str) -> bool {
    s.len() >= 8 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Detect compound identifier drift (`date_01` vs established `date_1`,
/// `voxel_count` vs established `voxelCount`) between earlier reference blocks
/// and a newly written/edited code payload.
///
/// Zero-false-positive rule: only flags a skeleton when `reference_texts` used
/// **exclusively one** spelling and `candidate_code` introduces a different spelling.
pub fn detect_identifier_drift(
    reference_texts: &[&str],
    candidate_code: &str,
    max_warnings: usize,
) -> Vec<String> {
    if reference_texts.is_empty() || candidate_code.is_empty() || max_warnings == 0 {
        return Vec::new();
    }
    let mut ref_by_skel: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for text in reference_texts {
        for (ident, skel) in extract_compound_identifiers(text) {
            ref_by_skel.entry(skel).or_default().insert(ident);
        }
    }
    if ref_by_skel.is_empty() {
        return Vec::new();
    }

    let mut warnings = Vec::new();
    let candidate_idents = extract_compound_identifiers(candidate_code);
    let candidate_set: BTreeSet<&str> =
        candidate_idents.iter().map(|(id, _)| id.as_str()).collect();

    for (cand_ident, skel) in &candidate_idents {
        let Some(established) = ref_by_skel.get(skel) else {
            continue;
        };
        if established.len() != 1 {
            continue;
        }
        let canon = established.iter().next().unwrap();
        if canon != cand_ident && !candidate_set.contains(canon.as_str()) {
            warnings.push(format!("'{cand_ident}' vs established '{canon}'"));
            if warnings.len() >= max_warnings {
                break;
            }
        }
    }
    warnings
}

/// Expand live deterministic runtime macros inside Blackboard `pin` prompt templates:
/// `{{now_utc}}`, `{{now_local}}`, `{{unix_ts}}`, `{{session_elapsed_s}}`,
/// `{{last_turn_gap_s}}`, and `{{project}}`.
pub fn expand_live_macros(
    template: &str,
    now_utc_iso: &str,
    now_local_iso: &str,
    unix_ts: i64,
    session_elapsed_s: i64,
    last_turn_gap_s: i64,
    project: &str,
) -> String {
    if !template.contains("{{") {
        return template.to_string();
    }
    template
        .replace("{{now_utc}}", now_utc_iso)
        .replace("{{now_local}}", now_local_iso)
        .replace("{{unix_ts}}", &unix_ts.to_string())
        .replace("{{session_elapsed_s}}", &session_elapsed_s.to_string())
        .replace("{{last_turn_gap_s}}", &last_turn_gap_s.to_string())
        .replace("{{project}}", project)
}

/// Collapse long horizontal box-drawing runs (`──────────`, `══════════`) down
/// to 4 characters for compact `folded_summary` previews without touching live
/// model output.
pub fn collapse_box_runs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if matches!(ch, '─' | '━' | '═') {
            let mut run = 1usize;
            while chars.peek() == Some(&ch) {
                chars.next();
                run += 1;
            }
            let emit = if run >= 6 { 4 } else { run };
            for _ in 0..emit {
                out.push(ch);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_invalid_json_and_accepts_valid_json() {
        assert!(check_code_syntax(Some("cfg.json"), r#"{"ok": [1, 2, 3]}"#).is_none());
        let err = check_code_syntax(Some("cfg.json"), r#"{"ok": [1, 2, ]}"#).unwrap();
        assert!(err.contains("syntax_guard (cfg.json)"));
        assert!(err.contains("invalid JSON"));
    }

    #[test]
    fn detects_python_bracket_and_string_errors_without_false_positives() {
        let valid_py = r##"
def parse_header(line: str) -> dict:
    """Ignore # and unbalanced {([ inside docstrings!"""
    raw_rx = r"\[(\d+)\{"  # comment with unclosed ( [ {
    return {"rx": raw_rx, "ok": True}
"##;
        assert!(check_code_syntax(Some("parser.py"), valid_py).is_none());

        let unclosed_py = "def broken():\n    items = [1, 2, (3, 4]\n    return items\n";
        let msg = check_code_syntax(Some("broken.py"), unclosed_py).unwrap();
        assert!(msg.contains("mismatched ']'"));

        let unclosed_str = "def broken():\n    s = \"forgot quote\n    return s\n";
        let msg2 = check_code_syntax(Some("str.py"), unclosed_str).unwrap();
        assert!(msg2.contains("unterminated string literal"));
    }

    #[test]
    fn detects_double_escaped_newline_corruption() {
        let corrupted = "import os\\nimport sys\\ndef run(a, b):\\n    x = a + b\\n    y = x * 2\\n    print(y)\\n    return {'x': x, 'y': y, 'cwd': os.getcwd(), 'argv': sys.argv}\\nif __name__ == '__main__':\\n    run(3, 4)";
        let msg = check_code_syntax(Some("tool.py"), corrupted).unwrap();
        assert!(msg.contains("double-escaped newlines"));
    }

    #[test]
    fn detects_truncated_html_script_tag() {
        let ok_html = format!(
            "<!doctype html><html><body><script>{}</script></body></html>",
            "const x = 1; ".repeat(25)
        );
        assert!(check_code_syntax(Some("index.html"), &ok_html).is_none());

        let truncated_html = format!(
            "<!doctype html><html><body><script>{}",
            "const voxel = new THREE.Mesh(); ".repeat(15)
        );
        let msg = check_code_syntax(Some("index.html"), &truncated_html).unwrap();
        assert!(msg.contains("unclosed <script>"));
    }

    #[test]
    fn catches_date_1_vs_date_01_and_case_drift_without_nagging_coexisting_names() {
        let folded_schema = r#"{"date_1": "2026-12-12", "total_placed": 200000, "shard_id": 7}"#;
        let drifted_edit = r#"const payload = { date_01: now, totalPlaced: count, shard_id: 7 };"#;
        let warnings = detect_identifier_drift(&[folded_schema], drifted_edit, 4);
        assert_eq!(warnings.len(), 2);
        assert!(warnings
            .iter()
            .any(|w| w.contains("'date_01' vs established 'date_1'")));
        assert!(warnings
            .iter()
            .any(|w| w.contains("'totalPlaced' vs established 'total_placed'")));

        // If both `total_placed` and `totalPlaced` already co-existed in history, never nag.
        let mixed_history = "total_placed = 10; window.totalPlaced = total_placed;";
        let clean = detect_identifier_drift(&[mixed_history], "window.totalPlaced = 20;", 4);
        assert!(clean.is_empty());
    }

    #[test]
    fn expands_live_macros_and_collapses_box_drawing_runs() {
        let out = expand_live_macros(
            "utc={{now_utc}} gap={{last_turn_gap_s}}s kb={{project}}",
            "2026-12-12T14:30:00Z",
            "2026-12-12T11:30:00-03:00",
            1_797_085_800,
            600,
            45,
            "demo2-snowglobe",
        );
        assert_eq!(out, "utc=2026-12-12T14:30:00Z gap=45s kb=demo2-snowglobe");

        let box_line = "┌──────────────────────────┬──────────────────┐";
        assert_eq!(collapse_box_runs(box_line), "┌────┬────┐");
    }
}
