//! Tail-only Near-Duplicate Diff Collapse (pure Rust, zero external deps).
//!
//! Only newly admitted tail observations (`>= 1024` bytes) are compared against
//! live observations already present in the current epoch — historical prefix
//! observations are never rewritten retroactively.
//!
//! Algorithm:
//! 1. Normalize ANSI escapes, ISO-8601 / wall-clock timestamps, and hex
//!    addresses (`0x...`) in a single linear pass.
//! 2. Exact normalized match → `[IDENTICAL to mem:base (path=X); unchanged]`.
//! 3. Near-duplicate (`4-gram Jaccard >= 0.75` for same normalized path/cmd,
//!    or `>= 0.85` general) → bounded Myers `O(ND)` line diff (`<= 2000` lines,
//!    early-exit at `35%` edit distance); if unified diff is `< 35%` of the
//!    new payload length → `[DELTA vs mem:base (path=X):\n<unified diff>]`.

use std::collections::HashSet;

pub const MIN_NEARDUP_BYTES: usize = 1_024;
pub const MAX_DIFF_LINES: usize = 2_000;
pub const SAME_PATH_JACCARD_MIN: f64 = 0.75;
pub const GENERAL_JACCARD_MIN: f64 = 0.85;
pub const MAX_DIFF_RATIO_PCT: usize = 35;

#[derive(Debug, Clone, Copy)]
pub struct NearDupBase<'a> {
    pub mem_id: &'a str,
    pub path: Option<&'a str>,
    pub raw: &'a str,
}

#[derive(Debug, Clone, PartialEq)]
pub enum NearDupCollapse {
    Identical {
        base_mem_id: String,
        stub: String,
    },
    Delta {
        base_mem_id: String,
        stub: String,
        jaccard: f64,
    },
}

impl NearDupCollapse {
    pub fn base_mem_id(&self) -> &str {
        match self {
            Self::Identical { base_mem_id, .. } | Self::Delta { base_mem_id, .. } => base_mem_id,
        }
    }

    pub fn stub(&self) -> &str {
        match self {
            Self::Identical { stub, .. } | Self::Delta { stub, .. } => stub,
        }
    }
}

/// Normalize volatile tokens (ANSI escapes, timestamps, hex addresses) in one
/// linear pass so repeated test logs / file reads compare cleanly.
pub fn normalize_for_neardup(input: &str) -> String {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        // 1. ANSI CSI escape sequence: ESC '[' ... [A-Za-z]
        if bytes[i] == 0x1b && i + 1 < len && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j < len && (bytes[j].is_ascii_digit() || bytes[j] == b';' || bytes[j] == b'?') {
                j += 1;
            }
            if j < len && bytes[j].is_ascii_alphabetic() {
                i = j + 1;
                continue;
            }
        }

        // 2. ISO-8601 date-time: YYYY-MM-DD[T ]HH:MM:SS(.frac)?(Z|[+-]HH:MM)?
        if i + 19 <= len
            && is_4digits(&bytes[i..i + 4])
            && bytes[i + 4] == b'-'
            && is_2digits(&bytes[i + 5..i + 7])
            && bytes[i + 7] == b'-'
            && is_2digits(&bytes[i + 8..i + 10])
            && matches!(bytes[i + 10], b'T' | b't' | b' ')
            && is_2digits(&bytes[i + 11..i + 13])
            && bytes[i + 13] == b':'
            && is_2digits(&bytes[i + 14..i + 16])
            && bytes[i + 16] == b':'
            && is_2digits(&bytes[i + 17..i + 19])
        {
            let mut j = i + 19;
            if j < len && bytes[j] == b'.' {
                j += 1;
                while j < len && bytes[j].is_ascii_digit() {
                    j += 1;
                }
            }
            if j < len && matches!(bytes[j], b'Z' | b'z') {
                j += 1;
            } else if j + 6 <= len
                && matches!(bytes[j], b'+' | b'-')
                && is_2digits(&bytes[j + 1..j + 3])
                && bytes[j + 3] == b':'
                && is_2digits(&bytes[j + 4..j + 6])
            {
                j += 6;
            }
            out.push_str("<TS>");
            i = j;
            continue;
        }

        // 3. Standalone wall-clock time HH:MM:SS(.frac)?
        if i + 8 <= len
            && (i == 0 || !bytes[i - 1].is_ascii_digit())
            && is_2digits(&bytes[i..i + 2])
            && bytes[i + 2] == b':'
            && is_2digits(&bytes[i + 3..i + 5])
            && bytes[i + 5] == b':'
            && is_2digits(&bytes[i + 6..i + 8])
            && (i + 8 == len || !bytes[i + 8].is_ascii_digit())
        {
            let mut j = i + 8;
            if j < len && bytes[j] == b'.' {
                j += 1;
                while j < len && bytes[j].is_ascii_digit() {
                    j += 1;
                }
            }
            out.push_str("<TS>");
            i = j;
            continue;
        }

        // 4. Hex address/pointer: 0x[0-9a-fA-F]{4,}
        if i + 6 <= len
            && bytes[i] == b'0'
            && matches!(bytes[i + 1], b'x' | b'X')
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
            && bytes[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit)
        {
            let mut j = i + 6;
            while j < len && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            out.push_str("<HEX>");
            i = j;
            continue;
        }

        // Copy valid UTF-8 char.
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[inline]
fn is_2digits(b: &[u8]) -> bool {
    b.len() == 2 && b[0].is_ascii_digit() && b[1].is_ascii_digit()
}

#[inline]
fn is_4digits(b: &[u8]) -> bool {
    b.len() == 4
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit()
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn four_gram_hashes(norm: &str) -> HashSet<u64> {
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    let mut set = HashSet::new();
    if tokens.len() >= 4 {
        set.reserve(tokens.len() - 3);
        for w in tokens.windows(4) {
            let mut h: u64 = 0xcbf29ce484222325;
            for tok in w {
                for &b in tok.as_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                h ^= 0xff;
                h = h.wrapping_mul(0x100000001b3);
            }
            set.insert(h);
        }
    } else {
        let chars: Vec<char> = norm.chars().collect();
        if chars.len() >= 4 {
            for w in chars.windows(4) {
                let mut h: u64 = 0xcbf29ce484222325;
                for &c in w {
                    h ^= c as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                set.insert(h);
            }
        } else if !norm.is_empty() {
            set.insert(fnv1a_64(norm.as_bytes()));
        }
    }
    set
}

/// 4-gram Jaccard similarity over normalized text (`0.0..=1.0`).
pub fn four_gram_jaccard(a_norm: &str, b_norm: &str) -> f64 {
    let sa = four_gram_hashes(a_norm);
    let sb = four_gram_hashes(b_norm);
    if sa.is_empty() && sb.is_empty() {
        return 1.0;
    }
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count();
    let union = sa.len() + sb.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Bounded pure-Rust Myers `O(ND)` line diff (`<= MAX_DIFF_LINES` per side,
/// early-exit when edit distance exceeds `35%` of total lines or emitted
/// unified diff is `>= 35%` of `new_raw.len()`).
pub fn myers_unified_diff(old_raw: &str, new_raw: &str) -> Option<String> {
    let old_lines: Vec<&str> = old_raw.lines().collect();
    let new_lines: Vec<&str> = new_raw.lines().collect();
    let n = old_lines.len();
    let m = new_lines.len();
    if n == 0 || m == 0 || n > MAX_DIFF_LINES || m > MAX_DIFF_LINES {
        return None;
    }

    let old_h: Vec<u64> = old_lines
        .iter()
        .map(|l| fnv1a_64(normalize_for_neardup(l).as_bytes()))
        .collect();
    let new_h: Vec<u64> = new_lines
        .iter()
        .map(|l| fnv1a_64(normalize_for_neardup(l).as_bytes()))
        .collect();

    let max_d = (((n + m) as f64) * (MAX_DIFF_RATIO_PCT as f64 / 100.0))
        .ceil()
        .max(1.0) as usize;
    let max_d = max_d.min(n + m);
    let offset = max_d as isize;
    let v_len = 2 * max_d + 1;
    let mut v = vec![0isize; v_len];
    let mut trace: Vec<Vec<isize>> = Vec::with_capacity(max_d.min(256) + 1);

    let mut found_d = None;
    'outer: for d in 0..=max_d {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x = if k == -d_i
                || (k != d_i && v[(k - 1 + offset) as usize] < v[(k + 1 + offset) as usize])
            {
                v[(k + 1 + offset) as usize]
            } else {
                v[(k - 1 + offset) as usize] + 1
            };
            let mut y = x - k;
            while (x as usize) < n && (y as usize) < m && old_h[x as usize] == new_h[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if (x as usize) >= n && (y as usize) >= m {
                found_d = Some(d);
                break 'outer;
            }
            k += 2;
        }
    }

    let final_d = found_d?;
    if final_d == 0 {
        return Some(String::new());
    }

    // Backtrack Myers trace into edit operations.
    let mut ops: Vec<DiffOp> = Vec::with_capacity(n.max(m) + final_d);
    let mut x = n as isize;
    let mut y = m as isize;
    for d in (1..=final_d).rev() {
        let v_prev = &trace[d];
        let d_i = d as isize;
        let k = x - y;
        let prev_k = if k == -d_i
            || (k != d_i && v_prev[(k - 1 + offset) as usize] < v_prev[(k + 1 + offset) as usize])
        {
            k + 1
        } else {
            k - 1
        };
        let prev_x = v_prev[(prev_k + offset) as usize];
        let prev_y = prev_x - prev_k;

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            ops.push(DiffOp::Equal(x as usize, y as usize));
        }
        if x == prev_x {
            y -= 1;
            ops.push(DiffOp::Insert(y as usize));
        } else {
            x -= 1;
            ops.push(DiffOp::Delete(x as usize));
        }
    }
    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        ops.push(DiffOp::Equal(x as usize, y as usize));
    }
    ops.reverse();

    // Format compact unified hunks (1 line of context).
    let mut diff_out = String::new();
    let total_ops = ops.len();
    let mut i = 0usize;
    while i < total_ops {
        if matches!(ops[i], DiffOp::Equal(_, _)) {
            i += 1;
            continue;
        }
        let hunk_start = i.saturating_sub(1);
        let mut hunk_end = i;
        while hunk_end < total_ops {
            if !matches!(ops[hunk_end], DiffOp::Equal(_, _)) {
                hunk_end += 1;
                continue;
            }
            // Bridge tiny 1-2 line equal gaps inside the same hunk.
            let mut look = hunk_end;
            while look < total_ops && matches!(ops[look], DiffOp::Equal(_, _)) {
                look += 1;
            }
            if look < total_ops && look - hunk_end <= 2 {
                hunk_end = look;
            } else {
                hunk_end = (hunk_end + 1).min(total_ops);
                break;
            }
        }

        let (mut old_s, mut new_s) = (None, None);
        let (mut old_c, mut new_c) = (0usize, 0usize);
        for &op in &ops[hunk_start..hunk_end] {
            match op {
                DiffOp::Equal(oi, ni) => {
                    old_s.get_or_insert(oi + 1);
                    new_s.get_or_insert(ni + 1);
                    old_c += 1;
                    new_c += 1;
                }
                DiffOp::Delete(oi) => {
                    old_s.get_or_insert(oi + 1);
                    old_c += 1;
                }
                DiffOp::Insert(ni) => {
                    new_s.get_or_insert(ni + 1);
                    new_c += 1;
                }
            }
        }
        diff_out.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            old_s.unwrap_or(1),
            old_c,
            new_s.unwrap_or(1),
            new_c
        ));
        for &op in &ops[hunk_start..hunk_end] {
            match op {
                DiffOp::Equal(_, ni) => {
                    diff_out.push(' ');
                    diff_out.push_str(new_lines[ni]);
                    diff_out.push('\n');
                }
                DiffOp::Delete(oi) => {
                    diff_out.push('-');
                    diff_out.push_str(old_lines[oi]);
                    diff_out.push('\n');
                }
                DiffOp::Insert(ni) => {
                    diff_out.push('+');
                    diff_out.push_str(new_lines[ni]);
                    diff_out.push('\n');
                }
            }
        }
        i = hunk_end;
    }

    if diff_out.len().saturating_mul(100) < new_raw.len().saturating_mul(MAX_DIFF_RATIO_PCT) {
        Some(diff_out)
    } else {
        None
    }
}

fn normalized_path_key(path: Option<&str>) -> Option<String> {
    let raw = path?.trim().trim_start_matches("./");
    if raw.is_empty() {
        None
    } else {
        Some(raw.to_ascii_lowercase())
    }
}

fn format_path_label(path: Option<&str>) -> &str {
    path.map(str::trim)
        .filter(|p| !p.is_empty())
        .unwrap_or("tool")
}

/// Evaluate whether a newly admitted tail observation (`>= 1024` bytes)
/// collapses against any live base observation in the current epoch.
pub fn try_collapse_near_duplicate(
    new_raw: &str,
    new_path: Option<&str>,
    bases: &[NearDupBase<'_>],
) -> Option<NearDupCollapse> {
    if new_raw.len() < MIN_NEARDUP_BYTES || bases.is_empty() {
        return None;
    }
    let new_norm = normalize_for_neardup(new_raw);
    let new_path_key = normalized_path_key(new_path);
    let path_label = format_path_label(new_path);

    // Prefer most recent live base first.
    for base in bases.iter().rev() {
        if base.raw.len() < MIN_NEARDUP_BYTES {
            continue;
        }
        let base_norm = normalize_for_neardup(base.raw);
        if new_norm == base_norm {
            return Some(NearDupCollapse::Identical {
                base_mem_id: base.mem_id.to_string(),
                stub: format!(
                    "[IDENTICAL to {} (path={path_label}); unchanged]",
                    base.mem_id
                ),
            });
        }
        let same_path = match (&new_path_key, normalized_path_key(base.path)) {
            (Some(a), Some(b)) => a == &b,
            _ => false,
        };
        let threshold = if same_path {
            SAME_PATH_JACCARD_MIN
        } else {
            GENERAL_JACCARD_MIN
        };
        let jaccard = four_gram_jaccard(&new_norm, &base_norm);
        if jaccard < threshold {
            continue;
        }
        if let Some(diff) = myers_unified_diff(base.raw, new_raw) {
            if diff.is_empty() {
                return Some(NearDupCollapse::Identical {
                    base_mem_id: base.mem_id.to_string(),
                    stub: format!(
                        "[IDENTICAL to {} (path={path_label}); unchanged]",
                        base.mem_id
                    ),
                });
            }
            return Some(NearDupCollapse::Delta {
                base_mem_id: base.mem_id.to_string(),
                stub: format!(
                    "[DELTA vs {} (path={path_label}):\n{}]",
                    base.mem_id,
                    diff.trim_end()
                ),
                jaccard,
            });
        }
    }
    None
}

/// Deterministic stateless replay for a previously committed near-duplicate
/// collapse (`ndup:<occ_key>|<base_mem_id>`), reproducing the exact same bytes
/// on turns `t+1, t+2, ...`.
pub fn replay_near_duplicate_collapse(
    base_raw: &str,
    base_mem_id: &str,
    new_raw: &str,
    path: Option<&str>,
) -> Option<String> {
    let base = NearDupBase {
        mem_id: base_mem_id,
        path,
        raw: base_raw,
    };
    try_collapse_near_duplicate(new_raw, path, &[base]).map(|c| c.stub().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_strips_ansi_timestamps_and_hex_addresses() {
        let a = "\x1b[32m2026-12-19T12:00:01.123Z\x1b[0m ptr=0x7fff1234abcd ok at 12:00:01";
        let b = "\x1b[31m2026-12-19T12:05:59.999Z\x1b[0m ptr=0x7fffdeadbeef ok at 12:05:59";
        assert_eq!(normalize_for_neardup(a), normalize_for_neardup(b));
    }

    #[test]
    fn identical_and_delta_collapse_reproduce_deterministically() {
        let mut base = String::new();
        for i in 0..45 {
            base.push_str(&format!(
                "2026-12-19T10:00:{:02}Z INFO worker ptr=0x7f0000{:04x} processed record #{i:03} status=ok\n",
                i % 60,
                i
            ));
        }
        assert!(base.len() > MIN_NEARDUP_BYTES);

        // Identical after volatile normalization -> IDENTICAL stub.
        let mut same = String::new();
        for i in 0..45 {
            same.push_str(&format!(
                "2026-12-19T11:30:{:02}Z INFO worker ptr=0x8a0000{:04x} processed record #{i:03} status=ok\n",
                (i + 7) % 60,
                i + 99
            ));
        }
        let bases = [NearDupBase {
            mem_id: "mem:base1234",
            path: Some("logs/test.log"),
            raw: &base,
        }];
        let res = try_collapse_near_duplicate(&same, Some("logs/test.log"), &bases)
            .expect("should collapse identical");
        assert!(matches!(res, NearDupCollapse::Identical { .. }));
        assert_eq!(
            res.stub(),
            "[IDENTICAL to mem:base1234 (path=logs/test.log); unchanged]"
        );

        // Small edit (2 lines changed out of 45) -> DELTA stub < 35%.
        let delta_raw = same.replace(
            "processed record #020 status=ok",
            "processed record #020 status=FAILED_TIMEOUT",
        );
        let res_delta = try_collapse_near_duplicate(&delta_raw, Some("logs/test.log"), &bases)
            .expect("should collapse delta");
        assert!(matches!(res_delta, NearDupCollapse::Delta { .. }));
        assert!(res_delta.stub().starts_with("[DELTA vs mem:base1234"));
        assert!(res_delta.stub().contains("+2026-12-19"));
        assert!(res_delta.stub().contains("FAILED_TIMEOUT"));

        // Stateless replay reproduces byte-identical output.
        let replayed = replay_near_duplicate_collapse(
            &base,
            "mem:base1234",
            &delta_raw,
            Some("logs/test.log"),
        )
        .expect("replay");
        assert_eq!(replayed, res_delta.stub());
    }

    #[test]
    fn myers_early_exits_above_35_pct_or_over_2000_lines() {
        let old = (0..100)
            .map(|i| format!("old line {i}\n"))
            .collect::<String>();
        let new = (0..100)
            .map(|i| format!("completely different line {i}\n"))
            .collect::<String>();
        assert!(myers_unified_diff(&old, &new).is_none());

        let huge = "same line\n".repeat(MAX_DIFF_LINES + 5);
        assert!(myers_unified_diff(&huge, &huge).is_none());
    }
}
