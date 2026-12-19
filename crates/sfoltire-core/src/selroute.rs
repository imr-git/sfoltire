//! Deterministic sub-millisecond query router (`SelRoute`).
//!
//! Pure Rust ASCII/UTF-8 classifier (zero external crates, zero LLM calls,
//! `< 0.05 ms` per query) that dynamically modulates hybrid retrieval leg
//! weights `[fts, trgm, vector, ppr]` without ever hard-dropping vectors on
//! mixed code + natural-language or cross-lingual (ES/ZH) queries.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryRoute {
    /// 1–2 token exact identifier or error-code literal (e.g. `WAL_ENOSPC_77`, `E0502`).
    ExactLiteral,
    /// Path, AST, or symbol-heavy technical query (`.rs`, `::`, `fn `, `class `).
    AstSymbol,
    /// Conceptual or cross-lingual natural-language query (EN/ES/ZH prose).
    Conceptual,
    /// Global counting/aggregation phrasing (`how many times`, `count all`, `cuántas veces`, `多少次`).
    GlobalCount,
    /// Temporal / time-bounded phrasing (`before`, `after`, `when`, `yesterday`, `since`, `ayer`, `antes`, `después`, ISO `YYYY-MM-DD`).
    Temporal,
    /// Current/latest state query (`current`, `latest`, `updated`, `changed`, `actual`, `vigente`, `estado actual`).
    StateUpdate,
    /// Balanced mixed query (keeps caller/default weights).
    Mixed,
}

impl QueryRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactLiteral => "exact_literal",
            Self::AstSymbol => "ast_symbol",
            Self::Conceptual => "conceptual",
            Self::GlobalCount => "global_count",
            Self::Temporal => "temporal",
            Self::StateUpdate => "state_update",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    pub route: QueryRoute,
    /// Modulated `[fts, trgm, vector, ppr]` leg weights.
    pub weights: [f64; 4],
    /// Optional non-intrusive hint (e.g. pointing global-count queries toward
    /// `count_exact` or state-update queries toward `truth_query`).
    pub routing_hint: Option<&'static str>,
}

const GLOBAL_COUNT_HINT: &str =
    "Global count/aggregation query detected; prefer `count_exact` for lossless exact totals without top-k truncation.";

const STATE_UPDATE_HINT: &str =
    "State/recency query detected; prefer `truth_query` for authoritative current state before trusting older memory blocks.";

fn has_non_ascii(s: &str) -> bool {
    !s.is_ascii()
}

fn is_global_count_query(low: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "how many times",
        "how many ",
        "count all",
        "total number",
        "total count",
        "number of times",
        "cuántas veces",
        "cuantas veces",
        "cuántos ",
        "cuantos ",
        "contar todos",
        "contar todas",
        "cantidad total",
        "多少次",
        "一共多少",
        "总共有多少",
        "统计所有",
    ];
    PATTERNS.iter().any(|p| low.contains(p))
}

fn has_word_token(low: &str, targets: &[&str]) -> bool {
    low.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .any(|w| targets.contains(&w))
}

fn has_iso_date(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return false;
    }
    for i in 0..=bytes.len() - 10 {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let next_ok = i + 10 == bytes.len() || !bytes[i + 10].is_ascii_alphanumeric();
        if !prev_ok || !next_ok {
            continue;
        }
        let seg = &bytes[i..i + 10];
        if seg[4] == b'-'
            && seg[7] == b'-'
            && seg[0..4].iter().all(u8::is_ascii_digit)
            && seg[5..7].iter().all(u8::is_ascii_digit)
            && seg[8..10].iter().all(u8::is_ascii_digit)
        {
            let month = (seg[5] - b'0') * 10 + (seg[6] - b'0');
            let day = (seg[8] - b'0') * 10 + (seg[9] - b'0');
            if (1..=12).contains(&month) && (1..=31).contains(&day) {
                return true;
            }
        }
    }
    false
}

fn is_state_update_query(low: &str) -> bool {
    if low.contains("estado actual") || low.contains("最新") || low.contains("当前") {
        return true;
    }
    const WORDS: &[&str] = &[
        "current",
        "currently",
        "latest",
        "updated",
        "changed",
        "actual",
        "vigente",
        "actualizado",
        "actualizada",
    ];
    has_word_token(low, WORDS)
}

fn is_temporal_query(raw: &str, low: &str) -> bool {
    if has_iso_date(raw) {
        return true;
    }
    if low.contains("昨天")
        || low.contains("之前")
        || low.contains("之后")
        || low.contains("什么时候")
    {
        return true;
    }
    const WORDS: &[&str] = &[
        "before",
        "after",
        "when",
        "yesterday",
        "since",
        "ayer",
        "antes",
        "después",
        "despues",
        "cuándo",
        "cuando",
    ];
    has_word_token(low, WORDS)
}

fn is_code_like_token(tok: &str) -> bool {
    let t = tok.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '(' | ')' | ',' | ';'));
    if t.len() < 2 {
        return false;
    }
    // Error codes like E0502, ERR_404, HTTP_400, WAL_ENOSPC_77
    let has_upper = t.chars().any(|c| c.is_ascii_uppercase());
    let has_lower = t.chars().any(|c| c.is_ascii_lowercase());
    let has_digit = t.chars().any(|c| c.is_ascii_digit());
    let has_underscore = t.contains('_');
    let has_colon_sep = t.contains("::");

    if has_colon_sep || has_underscore {
        return true;
    }
    // Classic compiler error code: E0502, W0123, CS1061
    if has_upper && has_digit && !has_lower && t.len() <= 16 {
        return true;
    }
    // camelCase / PascalCase identifier (e.g. `EpochPolicy`, `hybridSearch`)
    if has_upper && has_lower && t.chars().skip(1).any(|c| c.is_ascii_uppercase()) {
        return true;
    }
    // Hex literal 0x...
    if (t.starts_with("0x") || t.starts_with("0X")) && t.len() >= 4 {
        return true;
    }
    false
}

fn has_file_extension_token(low: &str) -> bool {
    const EXTS: &[&str] = &[
        ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".sql", ".toml", ".yaml", ".yml",
        ".json", ".md", ".sh", ".ps1", ".html", ".css",
    ];
    for raw_tok in low.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '?' | '!'
            )
        });
        // Strip trailing line/anchor suffix like `server.rs:120` or `SKILL.md#L10`
        let base = tok
            .split([':', '#'])
            .next()
            .unwrap_or(tok)
            .trim_end_matches('.');
        for ext in EXTS {
            if let Some(stem) = base.strip_suffix(ext) {
                if !stem.is_empty()
                    && stem
                        .chars()
                        .last()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn has_real_path_slash(raw: &str) -> bool {
    const PROSE_SLASH_PAIRS: &[&str] = &[
        "i/o",
        "and/or",
        "yes/no",
        "true/false",
        "tcp/ip",
        "ci/cd",
        "ui/ux",
        "a/b",
        "read/write",
        "client/server",
        "input/output",
        "pass/fail",
        "on/off",
        "w/o",
        "n/a",
        "http/1.1",
        "http/2",
        "os/db",
    ];
    const COMMON_DIRS: &[&str] = &[
        "src",
        "crates",
        "lib",
        "app",
        "pkg",
        "cmd",
        "tests",
        "test",
        "scripts",
        "migrations",
        "docs",
        "config",
        "services",
        "internal",
        "proxy",
        "db",
        "core",
        "api",
        "web",
        "static",
        "bin",
        "include",
    ];

    for raw_tok in raw.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '?' | '!' | '.'
            )
        });
        if !tok.contains('/') {
            continue;
        }
        let low_tok = tok.to_ascii_lowercase();
        if low_tok.starts_with("http://") || low_tok.starts_with("https://") {
            continue;
        }
        if PROSE_SLASH_PAIRS.contains(&low_tok.as_str()) {
            continue;
        }
        if tok.starts_with("./") || tok.starts_with("../") {
            return true;
        }
        // Leading slash route or Unix path like `/v1/search` or `/etc/hosts`
        if let Some(rest) = tok.strip_prefix('/') {
            if rest.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                return true;
            }
        }
        let segs: Vec<&str> = tok.split('/').filter(|s| !s.is_empty()).collect();
        if segs.len() < 2 {
            continue;
        }
        // Ignore pure numeric dates or ratios like `2026/12/19` or `3/5`.
        if segs.iter().all(|s| s.chars().all(|c| c.is_ascii_digit())) {
            continue;
        }
        let all_valid_path_chars = segs.iter().all(|s| {
            s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':'))
        });
        if !all_valid_path_chars {
            continue;
        }
        if segs.len() >= 3 {
            return true;
        }
        // Exactly 2 segments `a/b`: require directory prefix, underscore/hyphen/dot,
        // so prose pairs like `model/judge` or `cost/latency` stay conceptual.
        let a_low = segs[0].to_ascii_lowercase();
        let b_low = segs[1].to_ascii_lowercase();
        if COMMON_DIRS.contains(&a_low.as_str())
            || b_low.contains('.')
            || a_low.contains('_')
            || b_low.contains('_')
            || a_low.contains('-')
            || b_low.contains('-')
        {
            return true;
        }
    }
    false
}

fn has_ast_or_path_markers(raw: &str, low: &str) -> bool {
    if has_file_extension_token(low) {
        return true;
    }
    if raw.contains("::") || raw.contains("->") || has_real_path_slash(raw) {
        return true;
    }
    const KW: &[&str] = &[
        "fn ",
        "pub fn ",
        "struct ",
        "impl ",
        "enum ",
        "trait ",
        "class ",
        "def ",
        "async fn ",
        "interface ",
    ];
    KW.iter().any(|k| low.contains(k))
}

fn scale_weights(base: [f64; 4], mult: [f64; 4]) -> [f64; 4] {
    [
        base[0] * mult[0],
        base[1] * mult[1],
        base[2] * mult[2],
        base[3] * mult[3],
    ]
}

/// Classify `query` and modulate `base_weights` (`[fts, trgm, vec, ppr]`).
pub fn route_query(query: &str, base_weights: [f64; 4]) -> RouteDecision {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return RouteDecision {
            route: QueryRoute::Mixed,
            weights: base_weights,
            routing_hint: None,
        };
    }

    let low = trimmed.to_lowercase();

    // 1. Global counting / aggregation phrasing.
    if is_global_count_query(&low) {
        return RouteDecision {
            route: QueryRoute::GlobalCount,
            weights: base_weights,
            routing_hint: Some(GLOBAL_COUNT_HINT),
        };
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let non_ascii = has_non_ascii(trimmed);
    let ast_markers = has_ast_or_path_markers(trimmed, &low);

    // 2. Pure 1–2 token exact identifier / error literal (ASCII only, no '?').
    if !non_ascii
        && !trimmed.contains('?')
        && tokens.len() <= 2
        && tokens.iter().any(|t| is_code_like_token(t))
    {
        return RouteDecision {
            route: QueryRoute::ExactLiteral,
            // Strongly boost lexical + trigram; downweight (never zero) vector.
            weights: scale_weights(base_weights, [1.6, 1.5, 0.35, 1.1]),
            routing_hint: None,
        };
    }

    // 3. Path / AST / symbol-heavy queries.
    if ast_markers {
        // Mixed code + non-ASCII / Spanish ASCII phrasing or long prose keeps
        // vector weight at 1.0x so cross-lingual B6 queries are never degraded.
        let has_es_ascii = [
            "donde ",
            "como ",
            "cual ",
            "porque ",
            "quien ",
            "cuando ",
            "para que ",
        ]
        .iter()
        .any(|w| low.contains(w));
        let mult = if non_ascii || has_es_ascii || tokens.len() >= 6 {
            [1.25, 1.0, 1.0, 1.35]
        } else {
            [1.35, 1.1, 0.85, 1.45]
        };
        return RouteDecision {
            route: QueryRoute::AstSymbol,
            weights: scale_weights(base_weights, mult),
            routing_hint: None,
        };
    }

    // 4. State-update / current-truth queries (prefer `truth_query`).
    if is_state_update_query(&low) {
        return RouteDecision {
            route: QueryRoute::StateUpdate,
            weights: scale_weights(base_weights, [1.15, 0.75, 1.25, 1.0]),
            routing_hint: Some(STATE_UPDATE_HINT),
        };
    }

    // 5. Temporal / time-bounded queries (`before`, `after`, `when`, `yesterday`,
    //    `since`, `ayer`, `antes`, `después`, ISO `YYYY-MM-DD`).
    if is_temporal_query(trimmed, &low) {
        return RouteDecision {
            route: QueryRoute::Temporal,
            weights: scale_weights(base_weights, [1.1, 0.7, 1.25, 0.9]),
            routing_hint: None,
        };
    }

    // 6. Conceptual / cross-lingual natural-language queries.
    if non_ascii || tokens.len() >= 4 || trimmed.contains('?') {
        return RouteDecision {
            route: QueryRoute::Conceptual,
            weights: scale_weights(base_weights, [1.0, 0.6, 1.35, 0.9]),
            routing_hint: None,
        };
    }

    RouteDecision {
        route: QueryRoute::Mixed,
        weights: base_weights,
        routing_hint: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: [f64; 4] = [1.0, 0.8, 1.0, 1.2];

    #[test]
    fn exact_literal_boosts_lexical_without_zeroing_vector() {
        for q in ["WAL_ENOSPC_77", "E0502", "compute_watermark_tokens"] {
            let d = route_query(q, BASE);
            assert_eq!(d.route, QueryRoute::ExactLiteral, "query={q}");
            assert!(d.weights[0] > BASE[0]);
            assert!(d.weights[1] > BASE[1]);
            assert!(d.weights[2] > 0.0 && d.weights[2] < BASE[2]);
            assert!(d.routing_hint.is_none());
        }
    }

    #[test]
    fn mixed_code_plus_spanish_or_chinese_preserves_full_vector_weight() {
        let es = route_query(
            "cómo funciona compute_watermark_tokens en crates/core/src/refold.rs",
            BASE,
        );
        assert_eq!(es.route, QueryRoute::AstSymbol);
        assert!(
            es.weights[2] >= BASE[2],
            "mixed ES+code must not penalize vector: {:?}",
            es.weights
        );
        assert!(es.weights[3] > BASE[3]);

        let zh = route_query("如何检测推理流中的重复循环包括中文字符", BASE);
        assert_eq!(zh.route, QueryRoute::Conceptual);
        assert!(zh.weights[2] > BASE[2]);
    }

    #[test]
    fn ast_path_and_conceptual_and_global_count_routes_classify_cleanly() {
        let ast = route_query("fn validate_project_slug in proxy/routing.rs", BASE);
        assert_eq!(ast.route, QueryRoute::AstSymbol);
        assert!(ast.weights[0] > BASE[0]);
        assert!(ast.weights[3] > BASE[3]);

        let conc = route_query("Which character lives near the central bank?", BASE);
        assert_eq!(conc.route, QueryRoute::Conceptual);
        assert!(conc.weights[2] > BASE[2]);

        for q in [
            "how many times did cargo test fail?",
            "cuántas veces ocurrió el error timeout",
            "这个错误一共发生了多少次",
        ] {
            let gc = route_query(q, BASE);
            assert_eq!(gc.route, QueryRoute::GlobalCount, "query={q}");
            let hint = gc.routing_hint.expect("global_count must include hint");
            assert!(hint.contains("`count_exact`"), "hint={hint}");
            assert!(!hint.contains("sfoltire_count_exact"), "hint={hint}");
        }
    }

    #[test]
    fn temporal_and_state_update_routes_classify_cleanly() {
        for q in [
            "what happened before the deploy?",
            "errors after 2026-12-19",
            "when did the cache expire yesterday?",
            "changes since last sprint",
            "qué falló ayer después del reinicio",
            "eventos antes de 2026-01-15",
        ] {
            let d = route_query(q, BASE);
            assert_eq!(d.route, QueryRoute::Temporal, "query={q}");
            assert!(d.weights[2] > BASE[2]);
            assert!(d.routing_hint.is_none());
        }

        for q in [
            "what is the current postgres port?",
            "latest benchmark latency",
            "was the schema updated?",
            "what changed in the retry policy?",
            "cuál es el estado actual del despliegue",
            "configuración vigente del embedder",
        ] {
            let d = route_query(q, BASE);
            assert_eq!(d.route, QueryRoute::StateUpdate, "query={q}");
            assert!(d.weights[2] > BASE[2]);
            let hint = d.routing_hint.expect("state_update must include hint");
            assert!(hint.contains("`truth_query`"), "hint={hint}");
        }
    }

    #[test]
    fn prose_slashes_and_dotted_names_stay_conceptual() {
        for q in [
            "How does I/O and TCP/IP throughput behave on 2026/12/19?",
            "What did Dr.Sharma decide about read/write and/or yes/no policies?",
            "Explain CI/CD pass/fail rules for client/server setups",
        ] {
            let d = route_query(q, BASE);
            assert_eq!(
                d.route,
                QueryRoute::Conceptual,
                "prose slash/dot query falsely routed to AST: {q} -> {d:?}"
            );
            assert!(d.weights[2] > BASE[2]);
        }
    }
}
