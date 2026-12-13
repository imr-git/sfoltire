//! Deterministic terminal-log canonicaliser.
//!
//! The goal is *stable* output: the same terminal capture must always produce the
//! same canonical text, regardless of TTY width, spinner phase or how many times
//! `pip` repeated the same line. Stability matters because the canonical text is
//! hashed into a content-addressed `mem:` id and embedded into pgvector; a
//! flapping canonicaliser would create a new memory row for every retry.
//!
//! Pipeline (order matters):
//!   1. strip ANSI CSI / OSC escape sequences,
//!   2. apply backspaces and resolve carriage-return overwrites (progress bars),
//!   3. drop progress/noise lines, collapse identical runs, cap blank runs,
//!   4. trim trailing whitespace and optionally cap the number of lines.

use std::collections::HashMap;

use serde_json::Value;

#[derive(Debug, Clone)]
pub struct CanonicalOptions {
    /// Hard cap on output lines; `None` keeps everything.
    pub max_lines: Option<usize>,
    /// Replace runs of >= this many identical lines by one line + a counter.
    pub collapse_identical_runs: usize,
    /// Keep lines that carry the final percentage of a progress bar.
    pub keep_progress: bool,
}

impl Default for CanonicalOptions {
    fn default() -> Self {
        Self {
            max_lines: None,
            collapse_identical_runs: 3,
            keep_progress: false,
        }
    }
}

/// Canonicalise with default options.
pub fn canonicalize_terminal(input: &str) -> String {
    canonicalize_terminal_with(input, &CanonicalOptions::default())
}

pub fn canonicalize_terminal_with(input: &str, opts: &CanonicalOptions) -> String {
    let stripped = strip_ansi(input);
    let resolved = resolve_line_control(&stripped);

    // Split into logical lines; resolve \r already happened, so this is \n only.
    let mut kept: Vec<String> = Vec::new();
    let mut noise_nonblank = 0usize;

    for raw_line in resolved.split('\n') {
        let line = raw_line.trim_end();

        if is_progress_line(line) {
            if opts.keep_progress {
                kept.push(line.trim().to_string());
            } else {
                noise_nonblank += 1;
            }
            continue;
        }
        if is_noise_line(line) {
            noise_nonblank += 1;
            continue;
        }
        kept.push(line.to_string());
    }

    let mut collapsed = collapse_runs(&kept, opts.collapse_identical_runs);
    collapse_blank_lines(&mut collapsed);

    // Report how much noise was removed *once*, at the end, deterministically.
    if noise_nonblank > 0 {
        collapsed.push(format!("… ({noise_nonblank} progress/noise lines elided)"));
    }

    if let Some(max) = opts.max_lines {
        if collapsed.len() > max {
            let removed = collapsed.len() - max;
            collapsed.truncate(max);
            collapsed.push(format!("… ({removed} lines truncated)"));
        }
    }

    let mut out = collapsed.join("\n");
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// Strip ANSI escape sequences: CSI (`ESC [ ... final`), OSC (`ESC ] ... BEL|ST`)
/// and two-character ESC sequences. Implemented by hand: no regex backtracking,
/// no accidental swallowing of `[` in ordinary text.
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\0' {
            continue;
        }
        if c != '\x1b' {
            out.push(c);
            continue;
        }
        match chars.peek().copied() {
            // CSI: ESC [ params intermediates final-byte (0x40..=0x7e)
            Some('[') => {
                chars.next();
                for c in chars.by_ref() {
                    if ('\x40'..='\x7e').contains(&c) {
                        break;
                    }
                }
            }
            // OSC: ESC ] ... terminated by BEL or ST (ESC \)
            Some(']') => {
                chars.next();
                while let Some(c) = chars.next() {
                    if c == '\x07' {
                        break;
                    }
                    if c == '\x1b' {
                        if chars.peek() == Some(&'\\') {
                            chars.next();
                        }
                        break;
                    }
                }
            }
            // Charset designation: ESC ( X / ESC ) X
            Some('(') | Some(')') => {
                chars.next();
                chars.next();
            }
            // Any other two-character escape (e.g. ESC =, ESC >, ESC M).
            Some(_) => {
                chars.next();
            }
            None => {}
        }
    }
    out
}

/// Apply backspaces (`\x08` erases the previous character) and resolve `\r`
/// overwrites: progress bars redraw the same line, so the last non-empty
/// carriage-return segment of a physical line is the one that survives.
pub fn resolve_line_control(input: &str) -> String {
    let mut lines_out: Vec<String> = Vec::new();

    for physical in input.split('\n') {
        // Resolve backspaces first, keeping \r for the redraw split below.
        let mut buf: Vec<char> = Vec::with_capacity(physical.len());
        for c in physical.chars() {
            if c == '\x08' {
                buf.pop();
            } else {
                buf.push(c);
            }
        }
        let without_bs: String = buf.into_iter().collect();

        // A line may contain several \r-separated redraws. Keep the last
        // non-empty redraw; if all are empty, keep the empty line.
        let chosen = without_bs
            .split('\r')
            .rev()
            .find(|s| !s.trim().is_empty())
            .unwrap_or("");
        lines_out.push(chosen.to_string());
    }

    lines_out.join("\n")
}

/// Heuristic: is this a progress/transfer line that only encodes animation?
fn is_progress_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }

    // Block/bar glyphs around a percentage: `[██████ ] 42%`, `━━━━ 3%`
    let has_bar_glyph = t.chars().any(|c| {
        matches!(
            c,
            '█' | '▉'
                | '▊'
                | '▋'
                | '▌'
                | '▍'
                | '▎'
                | '▏'
                | '▓'
                | '▒'
                | '░'
                | '━'
                | '─'
                | '═'
                | '▰'
                | '▱'
        )
    });
    if has_bar_glyph {
        return true;
    }

    // `42%|` / `42% [02:13<00:01]` / ` 42%|███`
    let has_percent = t.contains('%');
    if has_percent {
        let bracket = t.contains('[') || t.contains('|') || t.contains('>');
        if bracket || t.contains('<') {
            return true;
        }
        // `Downloading foo 42%` (no brackets) is still a transfer line.
        let lower = t.to_ascii_lowercase();
        if lower.starts_with("downloading")
            || lower.starts_with("fetching")
            || lower.starts_with("installing")
            || lower.starts_with("resolving")
            || lower.starts_with("building")
        {
            return true;
        }
    }

    // Spinner-only lines: `⠋`, `|`, `/`, `-`, `\` with a trailing message that
    // also appears elsewhere are handled by run collapsing; bare spinners die:
    let mut chars = t.chars();
    if let (Some(first), Some(_)) = (chars.next(), chars.next()) {
        if matches!(
            first,
            '⠋' | '⠙'
                | '⠹'
                | '⠸'
                | '⠼'
                | '⠴'
                | '⠦'
                | '⠧'
                | '⠇'
                | '⠏'
                | '⣾'
                | '⣽'
                | '⣻'
                | '⢿'
                | '⡿'
                | '⣟'
                | '⣯'
                | '⣷'
        ) {
            return true;
        }
    }
    false
}

/// Lines that are pure package-manager noise.
fn is_noise_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    let lower = t.to_ascii_lowercase();

    if lower.starts_with("requirement already satisfied") {
        return true;
    }
    // pip download chatter without a percentage: "Downloading foo-1.0-py3-none-any.whl (12 kB)"
    if lower.starts_with("downloading ") && lower.contains(" (") && lower.ends_with("kb)") {
        return true;
    }
    if lower.starts_with("downloading ") && lower.ends_with("mb)") {
        return true;
    }
    false
}

/// Collapse runs of >= `min_run` identical lines into one line plus a marker.
fn collapse_runs(lines: &[String], min_run: usize) -> Vec<String> {
    if min_run == 0 {
        return lines.to_vec();
    }
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let mut j = i + 1;
        while j < lines.len() && lines[j] == lines[i] {
            j += 1;
        }
        let run = j - i;
        if run >= min_run && !lines[i].trim().is_empty() {
            out.push(format!("{}… (repeated {run} times)", lines[i]));
        } else {
            out.extend_from_slice(&lines[i..j]);
        }
        i = j;
    }
    out
}

/// Replace runs of blank lines by a single blank line, drop leading/trailing
/// blanks.
fn collapse_blank_lines(lines: &mut Vec<String>) {
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut prev_blank = true; // suppress leading blanks
    for line in lines.iter() {
        let blank = line.trim().is_empty();
        if blank {
            if prev_blank {
                continue;
            }
            out.push(String::new());
            prev_blank = true;
        } else {
            out.push(line.clone());
            prev_blank = false;
        }
    }
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    *lines = out;
}

/// Frequency map used by callers that want to report the noisiest repeated lines.
pub fn line_frequencies(input: &str) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for line in resolve_line_control(&strip_ansi(input)).split('\n') {
        *map.entry(line.trim_end().to_string()).or_insert(0) += 1;
    }
    map
}

/// Remove CJK Unified Ideographs (and compatibility ideographs) from a string.
///
/// The `-clean` model alias uses this on the *visible* answer only: when
/// reasoning is enabled the model sometimes leaks Hanzi from its training data
/// into the prose, and a rewrite of the reasoning would destroy the answer.
/// Pure code, so it is cheap and safe to call on every response.
/// Remove NUL (`\0`) bytes which PostgreSQL `TEXT` and `JSONB` columns reject.
pub fn strip_nul(input: &str) -> String {
    if !input.contains('\0') {
        return input.to_string();
    }
    input.replace('\0', "")
}

/// Recursively remove NUL (`\0`) bytes from JSON strings and object keys.
pub fn sanitize_json_nuls(value: &Value) -> Value {
    if !json_contains_nul(value) {
        return value.clone();
    }
    match value {
        Value::String(s) => Value::String(strip_nul(s)),
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_json_nuls).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(strip_nul(k), sanitize_json_nuls(v));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn json_contains_nul(value: &Value) -> bool {
    match value {
        Value::String(s) => s.contains('\0'),
        Value::Array(arr) => arr.iter().any(json_contains_nul),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| k.contains('\0') || json_contains_nul(v)),
        _ => false,
    }
}

/// Remove CJK Hanzi ideographs from prose outside markdown fenced (```` ``` ````)
/// and inline (`` ` ``) code spans so legitimate string literals in code survive.
pub fn strip_hanzi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let bytes = input.as_bytes();
    let mut in_fence = false;
    let mut fence_len = 0usize;
    let mut in_inline = false;
    let mut inline_len = 0usize;
    let mut dropped_hanzi = false;

    while i < bytes.len() {
        let rest = &input[i..];
        if !in_inline && rest.starts_with("```") {
            let run = rest.bytes().take_while(|&b| b == b'`').count();
            if !in_fence {
                in_fence = true;
                fence_len = run;
                out.push_str(&rest[..run]);
                i += run;
                continue;
            } else if run >= fence_len {
                in_fence = false;
                fence_len = 0;
                out.push_str(&rest[..run]);
                i += run;
                continue;
            }
        }
        if !in_fence && bytes[i] == b'`' {
            let run = rest.bytes().take_while(|&b| b == b'`').count();
            if !in_inline {
                in_inline = true;
                inline_len = run;
                out.push_str(&rest[..run]);
                i += run;
                continue;
            } else if run == inline_len {
                in_inline = false;
                inline_len = 0;
                out.push_str(&rest[..run]);
                i += run;
                continue;
            }
        }

        let ch = rest.chars().next().expect("valid utf-8");
        i += ch.len_utf8();
        if in_fence || in_inline {
            out.push(ch);
            continue;
        }
        if is_hanzi(ch) {
            dropped_hanzi = true;
            continue;
        }
        if dropped_hanzi {
            if ch == ' ' && out.ends_with(' ') {
                continue;
            }
            if ch == '\n' {
                while out.ends_with(' ') {
                    out.pop();
                }
            }
            dropped_hanzi = false;
        }
        out.push(ch);
    }

    out.trim().to_string()
}

pub fn is_hanzi(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F
    )
}

/// Replace a char sequence with `…` when it exceeds `max_chars`, without
/// splitting UTF-8. Used to keep embedding inputs under the model's token cap.
pub fn truncate_chars(input: &str, max_chars: usize) -> &str {
    match input.char_indices().nth(max_chars) {
        Some((idx, _)) => &input[..idx],
        None => input,
    }
}

/// Minimum array length before a JSON tool result is crushed.
pub const JSON_ARRAY_MIN_ELEMENTS: usize = 12;
/// Minimum character length before a JSON tool result is crushed.
pub const JSON_ARRAY_MIN_CHARS: usize = 2_000;

const ANOMALY_KEYS: &[&str] = &[
    "error",
    "errors",
    "failed",
    "failure",
    "exception",
    "panic",
    "stack",
    "stacktrace",
    "traceback",
    "denied",
    "timeout",
];

const ANOMALY_WORDS: &[&str] = &[
    "error",
    "failed",
    "failure",
    "exception",
    "panic",
    "denied",
    "timeout",
    "traceback",
];

/// Collapse a large JSON array of objects into a deterministic structural
/// summary. Returns `None` for anything that is not a big-enough array, so
/// callers can fall back to the extractive summary.
///
/// The exact `raw_content` is still stored in Postgres; this only replaces the
/// *live inline* text and the `folded_summary` column:
///
/// ```text
/// [json_array len=40 schema=[id,name,status] head={"id":1,…} anomalies={"id":7,"error":"boom"} tail={"id":40,…}]
/// ```
pub fn summarize_json_array(input: &str, budget: usize) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.len() < JSON_ARRAY_MIN_CHARS || !trimmed.starts_with('[') {
        return None;
    }
    let value: Value = serde_json::from_str(trimmed).ok()?;
    let array = value.as_array()?;
    if array.len() < JSON_ARRAY_MIN_ELEMENTS {
        return None;
    }
    let objects: Vec<&serde_json::Map<String, Value>> =
        array.iter().filter_map(Value::as_object).collect();
    if objects.len() * 4 < array.len() * 3 {
        return None;
    }

    let mut schema: Vec<String> = Vec::new();
    for object in &objects {
        for key in object.keys() {
            if !schema.iter().any(|seen| seen == key) {
                schema.push(key.clone());
            }
        }
    }
    const SCHEMA_CAP: usize = 10;
    let mut schema_text = schema
        .iter()
        .take(SCHEMA_CAP)
        .cloned()
        .collect::<Vec<_>>()
        .join(",");
    if schema.len() > SCHEMA_CAP {
        schema_text.push_str(", …");
    }

    let candidate_pks = detect_candidate_pk_keys(&objects, &schema);
    let detected = detect_json_anomalies(&objects);
    let anomalies: Vec<String> = detected
        .into_iter()
        .take(2)
        .map(|(index, obj, extra_keys)| anomaly_snippet(index, obj, &candidate_pks, &extra_keys))
        .collect();

    let snippet = |value: &Value| compact_json(value, 100);
    let head = snippet(&array[0]);
    let tail = snippet(&array[array.len() - 1]);

    let mut out = format!(
        "[json_array len={} schema=[{}] head={}",
        array.len(),
        schema_text,
        head
    );
    if !anomalies.is_empty() {
        out.push_str(&format!(" anomalies={}", anomalies.join(" | ")));
    }
    out.push_str(&format!(" tail={tail}]"));

    if out.len() > budget.max(200) {
        let mut cut = budget.max(200);
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push('…');
    }
    Some(out)
}

/// Statistically detect candidate primary-key columns in `O(N)` without
/// relying on English key names: any short scalar column present in >= 90% of
/// rows whose values are >= 98% distinct across the array (e.g. `case: 0..199`,
/// `seq`, `run_id`, `pedido_id`, `编号`) acts as a natural row identifier.
fn detect_candidate_pk_keys(
    objects: &[&serde_json::Map<String, Value>],
    schema: &[String],
) -> Vec<String> {
    let n = objects.len();
    if n < 4 {
        return Vec::new();
    }
    let mut pks = Vec::new();
    for key in schema {
        let mut present = 0usize;
        let mut distinct: std::collections::HashSet<String> =
            std::collections::HashSet::with_capacity(n);
        let mut valid_scalar = true;
        for obj in objects {
            let Some(val) = obj.get(key) else {
                continue;
            };
            match val {
                Value::Number(num) => {
                    // Floating-point metrics (latencies, ratios) can happen to
                    // be unique in small samples; integer/string keys are true
                    // row identifiers.
                    if num.as_i64().is_none() && num.as_u64().is_none() {
                        valid_scalar = false;
                        break;
                    }
                    present += 1;
                    distinct.insert(num.to_string());
                }
                Value::String(s) if !s.is_empty() && s.len() <= 48 => {
                    present += 1;
                    distinct.insert(s.clone());
                }
                _ => {
                    valid_scalar = false;
                    break;
                }
            }
        }
        if valid_scalar && present * 10 >= n * 9 && distinct.len() * 100 >= present * 98 {
            pks.push(key.clone());
            if pks.len() >= 2 {
                break;
            }
        }
    }
    pks
}

/// Detect anomalous objects in a homogeneous JSON object array using:
///   1. existing keyword/key-name anomaly signals,
///   2. numeric column outliers (high >= 3x median & above Tukey upper fence, or
///      isolated extreme low outliers when normal distribution stays well above 0),
///   3. minority categorical string values (< 10% of rows when a dominant value exists).
///
/// Results are ordered by signal strength descending (with original index as
/// tie-breaker) so multi-signal incidents like a degraded high-latency node
/// surface ahead of incidental single-field blips.
fn detect_json_anomalies<'a>(
    objects: &[&'a serde_json::Map<String, Value>],
) -> Vec<(usize, &'a serde_json::Map<String, Value>, Vec<String>)> {
    let n = objects.len();
    if n == 0 {
        return Vec::new();
    }

    let mut per_object_keys: Vec<Vec<String>> = vec![Vec::new(); n];
    let mut all_keys: Vec<String> = Vec::new();
    for obj in objects {
        for key in obj.keys() {
            if !all_keys.iter().any(|k| k == key) {
                all_keys.push(key.clone());
            }
        }
    }

    for key in &all_keys {
        // 1) Numeric column outliers.
        let mut nums: Vec<(usize, f64)> = Vec::new();
        for (idx, obj) in objects.iter().enumerate() {
            if let Some(v) = obj.get(key).and_then(Value::as_f64) {
                if v.is_finite() {
                    nums.push((idx, v));
                }
            }
        }
        if nums.len() >= 8 {
            let mut sorted: Vec<f64> = nums.iter().map(|&(_, v)| v).collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let m = sorted.len();
            let q1 = sorted[m / 4];
            let median = if m % 2 == 1 {
                sorted[m / 2]
            } else {
                0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
            };
            let q3 = sorted[(m * 3) / 4];
            let iqr = (q3 - q1).max(0.0);
            let p05 = sorted[m / 20];
            let upper_fence = q3 + 1.5 * iqr;
            let zero_spike_count = if q3 == 0.0 {
                sorted.iter().filter(|&&v| v > 0.0).count()
            } else {
                m
            };

            for &(idx, v) in &nums {
                let high_outlier = if median > 0.0 {
                    v >= 3.0 * median && v > upper_fence
                } else if q3 == 0.0 && iqr == 0.0 {
                    v > 0.0 && zero_spike_count * 10 < m
                } else {
                    iqr > 0.0 && v > q3 + 3.0 * iqr
                };
                // Extreme low outlier: positive distribution whose 5th
                // percentile stays well away from zero (>= 25% of Q1), yet
                // this row collapses below a third of p05 and a third of median.
                let low_outlier = median > 0.0
                    && q1 > 0.0
                    && p05 > 0.0
                    && p05 >= 0.25 * q1
                    && v >= 0.0
                    && v * 3.0 <= p05
                    && v * 3.0 <= median;

                if high_outlier || low_outlier {
                    per_object_keys[idx].push(key.clone());
                }
            }
        }

        // 2) Minority categorical values (< 10% when a dominant >= 50% value exists).
        let mut str_vals: Vec<(usize, &str)> = Vec::new();
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for (idx, obj) in objects.iter().enumerate() {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                str_vals.push((idx, s));
                *counts.entry(s).or_insert(0) += 1;
            }
        }
        let total_str = str_vals.len();
        if total_str >= 10 && counts.len() >= 2 {
            let max_count = counts.values().copied().max().unwrap_or(0);
            if max_count * 2 >= total_str {
                for (idx, s) in str_vals {
                    let c = counts.get(s).copied().unwrap_or(0);
                    if c * 10 < total_str && !per_object_keys[idx].iter().any(|k| k == key) {
                        per_object_keys[idx].push(key.clone());
                    }
                }
            }
        }
    }

    struct JsonAnomalyHit<'b> {
        score: usize,
        index: usize,
        object: &'b serde_json::Map<String, Value>,
        extra: Vec<String>,
    }

    let mut hits: Vec<JsonAnomalyHit<'a>> = Vec::new();
    for (idx, obj) in objects.iter().enumerate() {
        let keyword_hit = is_anomalous(obj);
        let extra = std::mem::take(&mut per_object_keys[idx]);
        if keyword_hit || !extra.is_empty() {
            let score = extra.len() + usize::from(keyword_hit);
            hits.push(JsonAnomalyHit {
                score,
                index: idx,
                object: obj,
                extra,
            });
        }
    }
    hits.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
    hits.into_iter()
        .map(|h| (h.index, h.object, h.extra))
        .collect()
}

/// One-line JSON for a summary snippet, capped without splitting UTF-8.
fn compact_json(value: &Value, max_chars: usize) -> String {
    let raw = serde_json::to_string(value).unwrap_or_else(|_| "null".to_string());
    if raw.len() <= max_chars {
        return raw;
    }
    let mut cut = max_chars;
    while cut > 0 && !raw.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut out = raw[..cut].to_string();
    out.push('…');
    out
}

fn anomaly_snippet(
    index: usize,
    object: &serde_json::Map<String, Value>,
    candidate_pks: &[String],
    extra_keys: &[String],
) -> String {
    // Preserve statistically detected primary-key columns first (language- and
    // schema-agnostic, e.g. `case`, `seq`, `pedido_id`, `编号`), followed by
    // common identifier/status fields and anomalous value columns.
    let mut picked = serde_json::Map::new();
    for key in candidate_pks {
        if let Some(value) = object.get(key) {
            picked.insert(key.clone(), value.clone());
        }
    }
    for key in [
        "id",
        "case",
        "index",
        "idx",
        "seq",
        "step",
        "name",
        "node",
        "host",
        "shard",
        "service",
        "path",
        "file",
        "file_path",
        "line",
        "code",
        "status",
        "level",
        "state",
    ] {
        if let Some(value) = object.get(key) {
            let short = value.as_str().map_or_else(
                || value.is_number() || value.is_boolean(),
                |s| s.len() <= 60,
            );
            if short {
                picked.insert(key.to_string(), value.clone());
            }
        }
    }
    for key in extra_keys {
        if let Some(value) = object.get(key) {
            let short = value.as_str().map_or_else(
                || value.is_number() || value.is_boolean(),
                |s| s.len() <= 60,
            );
            if short {
                picked.insert(key.clone(), value.clone());
            }
        }
    }
    for (key, value) in object {
        let key_hit = ANOMALY_KEYS
            .iter()
            .any(|needle| key.to_ascii_lowercase().contains(needle));
        let value_hit = value
            .as_str()
            .map(|text| {
                let lower = text.to_ascii_lowercase();
                ANOMALY_WORDS.iter().any(|needle| lower.contains(needle))
            })
            .unwrap_or(false);
        if key_hit || value_hit {
            picked.insert(key.clone(), value.clone());
        }
    }
    if picked.is_empty() {
        return format!(
            "@{index}:{}",
            compact_json(&Value::Object(object.clone()), 100)
        );
    }
    if candidate_pks.is_empty()
        && !["id", "case", "index", "idx", "seq", "step"]
            .iter()
            .any(|k| picked.contains_key(*k))
    {
        picked.insert("_idx".to_string(), Value::from(index));
    }
    compact_json(&Value::Object(picked), 160)
}

fn is_anomalous(object: &serde_json::Map<String, Value>) -> bool {
    for (key, value) in object {
        let key = key.to_ascii_lowercase();
        if ANOMALY_KEYS.iter().any(|needle| key.contains(needle)) {
            return true;
        }
        if let Some(text) = value.as_str() {
            let lower = text.to_ascii_lowercase();
            if ANOMALY_WORDS.iter().any(|needle| lower.contains(needle)) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_csi_and_osc() {
        let raw = "\x1b[31mred\x1b[0m \x1b]0;title\x07ok \x1b[1;32mgrn\x1b[m";
        assert_eq!(strip_ansi(raw), "red ok grn");
    }

    #[test]
    fn does_not_eat_brackets_in_prose() {
        assert_eq!(strip_ansi("array[0] and [done]"), "array[0] and [done]");
    }

    #[test]
    fn carriage_return_keeps_last_redraw() {
        let raw = "Downloading 10%\rDownloading 55%\rDownloading 100%";
        assert_eq!(resolve_line_control(raw), "Downloading 100%");
    }

    #[test]
    fn carriage_return_inside_a_line_keeps_last_non_empty() {
        // Some tools emit "prefix\r" then continue; the empty redraw is ignored.
        let raw = "step 1\r";
        assert_eq!(resolve_line_control(raw), "step 1");
    }

    #[test]
    fn backspace_applies() {
        assert_eq!(resolve_line_control("abc\x08\x08d"), "ad");
    }

    #[test]
    fn progress_bars_dropped() {
        let raw = "Compiling foo\n[████████████████████████] 100% 12.3s\nDone\n";
        let out = canonicalize_terminal(raw);
        assert!(out.contains("Compiling foo"));
        assert!(out.contains("Done"));
        assert!(!out.contains("100%"));
        assert!(out.contains("1 progress/noise lines elided"));
    }

    #[test]
    fn pip_spam_dropped() {
        let raw = "Requirement already satisfied: numpy in .venv\nRequirement already satisfied: httpx\nInstalling collected packages: foo\n";
        let out = canonicalize_terminal(raw);
        assert!(!out.contains("Requirement already satisfied"));
        assert!(out.contains("Installing collected packages: foo"));
        assert!(out.contains("2 progress/noise lines elided"));
    }

    #[test]
    fn identical_runs_collapse() {
        let raw =
            "warning: unused\nwarning: unused\nwarning: unused\nwarning: unused\nerror: boom\n";
        let out = canonicalize_terminal(raw);
        assert!(out.contains("warning: unused… (repeated 4 times)"));
        assert!(out.contains("error: boom"));
    }

    #[test]
    fn blank_runs_collapse_and_trailing_blanks_go() {
        let raw = "\n\na\n\n\n\nb\n\n\n";
        let out = canonicalize_terminal(raw);
        assert_eq!(out, "a\n\nb\n");
    }

    #[test]
    fn max_lines_truncates_with_marker() {
        let raw: String = (0..50).map(|i| format!("line {i}\n")).collect();
        let out = canonicalize_terminal_with(
            &raw,
            &CanonicalOptions {
                max_lines: Some(10),
                ..Default::default()
            },
        );
        assert_eq!(out.lines().count(), 11);
        assert!(out.contains("40 lines truncated"));
    }

    #[test]
    fn deterministic_capture_is_stable() {
        let raw =
            "\x1b[32m✔\x1b[0m built in 3.1s\n\n\n[===>   ] 42%\n\x1b[32m✔\x1b[0m built in 3.1s\n";
        let a = canonicalize_terminal(raw);
        let b = canonicalize_terminal(raw);
        assert_eq!(a, b);
        assert!(a.contains("built in 3.1s"));
    }

    #[test]
    fn empty_input_is_empty() {
        assert_eq!(canonicalize_terminal(""), "");
        assert_eq!(canonicalize_terminal("\n\n\n"), "");
    }

    #[test]
    fn keeps_meaningful_unicode() {
        let out = canonicalize_terminal("✓ 12 tests passed\n→ next\n");
        assert!(out.contains("✓ 12 tests passed"));
        assert!(out.contains("→ next"));
    }

    #[test]
    fn strip_hanzi_keeps_latin_and_code() {
        assert_eq!(strip_hanzi("build ok 构建完成"), "build ok");
        assert_eq!(strip_hanzi("λ → 函数"), "λ →");
        assert_eq!(strip_hanzi("  no hanzi  "), "no hanzi");
        assert!(!strip_hanzi("測試").contains('測'));
        assert_eq!(
            strip_hanzi("Prosa 测试 aquí `const k = \"编号\";` sigue"),
            "Prosa aquí `const k = \"编号\";` sigue"
        );
        let fenced = "Texto 中文\n```rust\nlet s = \"测试\";\n```\nFin 测试";
        assert_eq!(
            strip_hanzi(fenced),
            "Texto\n```rust\nlet s = \"测试\";\n```\nFin"
        );
    }

    #[test]
    fn strips_nul_bytes_in_strings_and_json() {
        assert_eq!(strip_nul("abc\0def\0"), "abcdef");
        assert_eq!(canonicalize_terminal("ok\0line\n"), "okline\n");
        let dirty = serde_json::json!({"k\0ey": ["a\0b", 42, {"nested": "x\0y"}]});
        let clean = sanitize_json_nuls(&dirty);
        assert_eq!(
            clean,
            serde_json::json!({"key": ["ab", 42, {"nested": "xy"}]})
        );
    }

    #[test]
    fn truncate_chars_respects_utf8_boundaries() {
        assert_eq!(truncate_chars("abc", 10), "abc");
        assert_eq!(truncate_chars("ééé", 2), "éé");
        assert_eq!(truncate_chars("aé", 1), "a");
        assert_eq!(truncate_chars("", 3), "");
    }

    fn big_array(len: usize) -> String {
        let rows: Vec<String> = (0..len)
            .map(|i| {
                let blob = "x".repeat(120);
                if i == 7 {
                    format!(r#"{{"id":{i},"name":"row {i}","blob":"{blob}","status":"failed","error":"boom"}}"#)
                } else {
                    format!(r#"{{"id":{i},"name":"row {i}","blob":"{blob}","status":"ok"}}"#)
                }
            })
            .collect();
        format!("[{}]", rows.join(","))
    }

    #[test]
    fn crushes_a_large_json_array_of_objects() {
        let raw = big_array(40);
        assert!(raw.len() > JSON_ARRAY_MIN_CHARS);
        let summary = summarize_json_array(&raw, 400).expect("array should be crushed");
        assert!(summary.starts_with("[json_array len=40"));
        assert!(summary.contains("schema=["));
        assert!(summary.contains("status"));
        assert!(summary.contains("head={\"blob\""));
        assert!(summary.contains("anomalies={"));
        assert!(summary.contains("\"error\":\"boom\""));
        assert!(summary.contains("tail={"));
        assert!(summary.len() <= 401);
    }

    #[test]
    fn leaves_small_or_non_object_arrays_alone() {
        assert!(summarize_json_array(&big_array(11), 400).is_none());
        let strings = format!(
            "[{}]",
            (0..20)
                .map(|i| format!("\"{}\"", "x".repeat(150) + &i.to_string()))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(summarize_json_array(&strings, 400).is_none());
        assert!(summarize_json_array("not json", 400).is_none());
    }

    #[test]
    fn json_array_summary_is_deterministic() {
        let raw = big_array(30);
        let a = summarize_json_array(&raw, 400).unwrap();
        let b = summarize_json_array(&raw, 400).unwrap();
        assert_eq!(a, b);
        assert!(a.contains("len=30"));
    }

    #[test]
    fn flags_numeric_outliers_and_minority_categories_without_error_keywords() {
        let rows: Vec<String> = (0..200)
            .map(|i| {
                if i == 142 {
                    r#"{"disk_free_mb":41,"latency_ms":9840,"node":"shard-7b","status":"degraded"}"#
                        .to_string()
                } else {
                    let latency = 20 + (i * 11) % 470;
                    let disk = 4000 + (i * 97) % 60000;
                    format!(
                        r#"{{"disk_free_mb":{disk},"latency_ms":{latency},"node":"shard-{i:03}","status":"healthy"}}"#
                    )
                }
            })
            .collect();
        let raw = format!("[{}]", rows.join(","));
        let summary = summarize_json_array(&raw, 400).expect("array should be crushed");
        assert!(summary.contains("anomalies="), "got {summary}");
        assert!(summary.contains("shard-7b"), "got {summary}");
        assert!(summary.contains("9840"), "got {summary}");
        assert!(summary.contains("41"), "got {summary}");
        assert!(summary.contains("degraded"), "got {summary}");
    }

    #[test]
    fn flags_numeric_outlier_even_when_all_statuses_match() {
        let rows: Vec<String> = (0..40)
            .map(|i| {
                let lat = if i == 19 { 9840 } else { 50 + (i % 20) * 5 };
                format!(
                    r#"{{"node":"n-{i:02}","latency_ms":{lat},"note":"{}","status":"ok"}}"#,
                    "a".repeat(50)
                )
            })
            .collect();
        let raw = format!("[{}]", rows.join(","));
        let summary = summarize_json_array(&raw, 400).expect("array should be crushed");
        assert!(summary.contains("anomalies="), "got {summary}");
        assert!(summary.contains("n-19"), "got {summary}");
        assert!(summary.contains("9840"), "got {summary}");
    }

    #[test]
    fn flags_minority_categorical_value_without_numeric_outlier() {
        let rows: Vec<String> = (0..40)
            .map(|i| {
                let tier = if i == 25 { "canary-broken" } else { "stable" };
                format!(r#"{{"id":{i},"tier":"{tier}","pad":"{}"}}"#, "p".repeat(60))
            })
            .collect();
        let raw = format!("[{}]", rows.join(","));
        let summary = summarize_json_array(&raw, 400).expect("array should be crushed");
        assert!(summary.contains("anomalies="), "got {summary}");
        assert!(summary.contains("canary-broken"), "got {summary}");
        assert!(!summary.contains("\"id\":0") || summary.contains("head={\"id\":0"));
    }

    #[test]
    fn preserves_arbitrary_primary_key_columns_like_case_or_multilingual_ids() {
        let rows: Vec<String> = (0..200)
            .map(|i| {
                let (node, status, lat) = if i == 142 {
                    ("shard-7b".to_string(), "degraded", 9840)
                } else {
                    (format!("shard-{:02}", i % 16), "healthy", 10 + (i % 70))
                };
                format!(
                    r#"{{"case":{i},"pedido_id":"P-{i:04}","node":"{node}","status":"{status}","latency_ms":{lat}}}"#
                )
            })
            .collect();
        let raw = format!("[{}]", rows.join(","));
        let summary = summarize_json_array(&raw, 400).expect("array should be crushed");
        assert!(summary.contains("\"case\":142"), "got {summary}");
        assert!(
            summary.contains("\"pedido_id\":\"P-0142\""),
            "got {summary}"
        );
        assert!(summary.contains("\"node\":\"shard-7b\""), "got {summary}");
        assert!(summary.contains("\"status\":\"degraded\""), "got {summary}");
        assert!(summary.contains("9840"), "got {summary}");
    }

    #[test]
    fn injects_row_index_when_array_has_no_unique_key_column() {
        let rows: Vec<String> = (0..50)
            .map(|i| {
                let (status, lat) = if i == 33 {
                    ("degraded", 9100)
                } else {
                    ("healthy", 25 + (i % 8))
                };
                format!(
                    r#"{{"group":"workers","status":"{status}","latency_ms":{lat},"pad":"{}"}}"#,
                    "z".repeat(45)
                )
            })
            .collect();
        let raw = format!("[{}]", rows.join(","));
        let summary = summarize_json_array(&raw, 400).expect("array should be crushed");
        assert!(summary.contains("\"_idx\":33"), "got {summary}");
        assert!(summary.contains("9100"), "got {summary}");
    }
}
