//! Hybrid retrieval: `tsvector` + `pg_trgm` + `pgvector` + Personalized PageRank,
//! fused with weighted Reciprocal Rank Fusion.
//!
//! Design notes
//!
//! * All four candidate queries run inside one transaction so `SET LOCAL`
//!   (`hnsw.iterative_scan`, `hnsw.ef_search`, `pg_trgm.similarity_threshold`)
//!   applies and HNSW filtering does not silently lose neighbours.
//! * `hnsw.iterative_scan = relaxed_order` is pgvector ≥ 0.8: with a selective
//!   `WHERE`, the index keeps scanning until it has enough *matching* rows
//!   instead of returning fewer results.
//! * Scores are never mixed directly. Each list is fused by rank (RRF), which
//!   keeps cosine, BM25, trigram and PageRank on their own scales.
//! * PPR is seeded with the *rank* contribution of the three lexical/semantic
//!   lists, and its output is a fourth ranking. That is what pulls in blocks
//!   that share no words with the query but sit next to the right code.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use pgvector::HalfVector;
use regex::Regex;
use serde::Serialize;
use sqlx::{Acquire, FromRow, PgPool};

use sfoltire_core::fusion::{dbsf_fuse, WeightedRanking};
use sfoltire_core::graph::{personalized_pagerank, CodeGraph, PprConfig};

use crate::db::models::{Candidate, MemoryBlock, SearchHit, Signals, TruthFact};
use crate::error::GatewayError;

/// Shared default for `exclude_session_folds` across MCP `search_hybrid`,
/// REST `/v1/search`, and `SearchParams::default()`.
///
/// With `false`, `read`/`tool`/`bash`/`prose`/`folded` session blocks stay
/// searchable while `think` scratchpads remain omitted unless `source_kinds`
/// explicitly requests `"think"`.
pub const DEFAULT_EXCLUDE_SESSION_FOLDS: bool = false;

#[derive(Debug, Clone)]
pub struct SearchParams {
    pub project: String,
    pub query: String,
    pub top_k: usize,
    pub candidate_limit: usize,
    pub source_kinds: Option<Vec<String>>,
    pub path_prefix: Option<String>,
    /// RRF weights for `[fts, trigram, vector, ppr]`.
    pub weights: [f64; 4],
    pub rrf_k: f64,
    pub hnsw_ef_search: i32,
    pub trgm_threshold: f32,
    pub include_ppr: bool,
    /// When true, strictly omit ephemeral session scratchpad folds (`think`,
    /// pathless `bash`/`tool`/`folded`, or blocks stamped with `session_id`)
    /// from search results.
    pub exclude_session_folds: bool,
    /// CSLS hubness penalty weight (`0.0` disables hubness scaling).
    pub csls_lambda: f64,
    /// When true (default), `SelRoute` dynamically modulates `weights` by query
    /// class (`exact_literal`, `ast_symbol`, `conceptual`, `global_count`,
    /// `temporal`, `state_update`, `mixed`).
    pub use_selroute: bool,
    /// Optional agentic expansion terms (max 8 clean non-empty terms), run as
    /// an explicit disjunctive FTS leg (`0.80x`) separate from primary `AND`.
    pub expand_terms: Vec<String>,
    /// Optional validated regex pattern run as a deterministic lexical arm
    /// under `SET LOCAL statement_timeout = '2000ms'`.
    pub regex: Option<String>,
    /// Optional lower-bound timestamp (`created_at >= since`) applied across
    /// FTS, trigram, HNSW (`JOIN memory_blocks`), and hydration.
    pub since: Option<DateTime<Utc>>,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            project: "default".to_string(),
            query: String::new(),
            top_k: 10,
            candidate_limit: 200,
            source_kinds: None,
            path_prefix: None,
            weights: [1.0, 0.8, 1.0, 1.2],
            rrf_k: 60.0,
            hnsw_ef_search: 100,
            trgm_threshold: 0.15,
            include_ppr: true,
            exclude_session_folds: DEFAULT_EXCLUDE_SESSION_FOLDS,
            csls_lambda: crate::csls::DEFAULT_CSLS_LAMBDA,
            use_selroute: true,
            expand_terms: Vec::new(),
            regex: None,
            since: None,
        }
    }
}

/// Maximum number of agentic `expand_terms` accepted per search request.
pub const MAX_EXPAND_TERMS: usize = 8;

/// Weight multiplier for the explicit agentic `expand_terms` disjunctive FTS arm
/// (separate from primary conjunctive `AND` at `1.0x` so `Suite B6` R@1 is never
/// degraded).
const EXPAND_TERMS_FTS_WEIGHT_FACTOR: f64 = 0.80;

/// Parse an ISO-8601 date (`YYYY-MM-DD`) or RFC3339 timestamp into `DateTime<Utc>`.
pub fn parse_since_timestamp(raw: &str) -> Result<DateTime<Utc>, GatewayError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::bad_request(
            "`since` timestamp must not be empty",
        ));
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        if let Some(naive_dt) = date.and_hms_opt(0, 0, 0) {
            return Ok(naive_dt.and_utc());
        }
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"] {
        if let Ok(naive_dt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Ok(naive_dt.and_utc());
        }
    }
    Err(GatewayError::bad_request(format!(
        "invalid `since` timestamp '{trimmed}'; expected ISO-8601 date (YYYY-MM-DD) or RFC3339 timestamp"
    )))
}

fn clean_expand_terms(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for term in raw {
        let trimmed = term.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            out.push(trimmed.to_string());
            if out.len() >= MAX_EXPAND_TERMS {
                break;
            }
        }
    }
    out
}

/// Sub-chunk vector candidate returned by the 2-stage HNSW CTE (`RN <= 2`
/// per `block_id`), carrying both raw cosine similarity and CSLS-adjusted score
/// plus the chunk's file-absolute line span.
#[derive(Debug, Clone, FromRow)]
pub(crate) struct VectorChunkCandidate {
    pub(crate) mem_id: String,
    #[allow(dead_code)]
    pub(crate) chunk_idx: i16,
    pub(crate) line_start: i32,
    pub(crate) line_end: i32,
    pub(crate) raw_cos: f64,
    pub(crate) csls_score: f64,
}

/// RRF/DBSF weight multiplier applied to disjunctive `OR`-`tsquery` fallback hits
/// when conjunctive `AND` FTS returns fewer than `top_k` results on natural
/// language queries with `>= 3` content-bearing terms.
const DISJUNCTIVE_FTS_WEIGHT_FACTOR: f64 = 0.45;

/// Compute the inner HNSW sub-chunk over-fetch limit before CSLS rescoring and
/// `RN <= 2` per-block pooling. Floor of `200` ensures deep needles (#62–#87)
/// enter the CSLS rescue window.
pub(crate) fn compute_chunk_limit(top_k: usize, cand: usize) -> usize {
    cand.saturating_mul(4)
        .max(top_k.saturating_mul(16))
        .clamp(200, 1000)
}

/// Compute `hnsw.ef_search` for the 2-stage CTE scan: `LEAST(1000, GREATEST(200, cfg, chunk_limit))`.
pub(crate) fn compute_effective_ef_search(cfg_ef_search: i32, chunk_limit: usize) -> i32 {
    cfg_ef_search
        .max(200)
        .max(chunk_limit.min(1000) as i32)
        .min(1000)
}

/// Result of collapsing an `RN <= 2` multi-chunk vector pool into per-block
/// candidates for hybrid fusion, preserving each block's winning chunk span
/// and raw cosine similarity.
pub(crate) struct CollapsedVectorPool {
    pub(crate) candidates: Vec<Candidate>,
    pub(crate) spans: HashMap<String, (i32, i32)>,
    pub(crate) raw_cos_by_id: HashMap<String, f64>,
}

/// Collapse an `RN <= 2` multi-chunk vector pool into per-block candidates
/// (preserving the highest-scoring chunk's `(line_start, line_end)` span and
/// raw cosine similarity for telemetry). Kept separate from SQL so Commit 8's
/// QPP-gated listwise reranker can rescore the raw `RN <= 2` pool right before
/// final per-block collapse.
pub(crate) fn collapse_vector_pool(
    pool: &[VectorChunkCandidate],
    limit: usize,
) -> CollapsedVectorPool {
    let mut seen: HashSet<&str> = HashSet::with_capacity(pool.len().min(limit));
    let mut candidates = Vec::with_capacity(pool.len().min(limit));
    let mut spans: HashMap<String, (i32, i32)> = HashMap::with_capacity(pool.len().min(limit));
    let mut raw_cos_by_id: HashMap<String, f64> = HashMap::with_capacity(pool.len().min(limit));

    for vc in pool {
        if candidates.len() >= limit {
            break;
        }
        if seen.insert(vc.mem_id.as_str()) {
            spans.insert(vc.mem_id.clone(), (vc.line_start, vc.line_end));
            raw_cos_by_id.insert(vc.mem_id.clone(), vc.raw_cos);
            candidates.push(Candidate {
                mem_id: vc.mem_id.clone(),
                score: vc.csls_score,
            });
        }
    }
    CollapsedVectorPool {
        candidates,
        spans,
        raw_cos_by_id,
    }
}

/// One ranked list plus the raw scores, so signals can be reported per hit.
struct RankedList {
    candidates: Vec<Candidate>,
    weight: f64,
    signal: SignalKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignalKind {
    Fts,
    Trgm,
    Vector,
    Ppr,
}

impl SignalKind {
    fn set(self, signals: &mut Signals, value: f64) {
        match self {
            SignalKind::Fts => signals.fts = Some(value),
            SignalKind::Trgm => signals.trgm = Some(value),
            SignalKind::Vector => signals.vector = Some(value),
            SignalKind::Ppr => signals.ppr = Some(value),
        }
    }
}

/// Per-leg wall-clock timings for one search. Milliseconds, wall clock.
///
/// `query_embed_ms` is filled by `Gateway::search_timed` (the embedder call
/// happens before this function); the rest are measured here.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SearchTimings {
    pub query_embed_ms: f64,
    pub fts_ms: f64,
    pub trgm_ms: f64,
    pub vector_ms: f64,
    pub ppr_ms: f64,
    pub hydrate_ms: f64,
    pub total_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_hint: Option<String>,
}

pub async fn hybrid_search(
    pool: &PgPool,
    params: &SearchParams,
    query_vector: Option<&HalfVector>,
) -> Result<Vec<SearchHit>, GatewayError> {
    Ok(hybrid_search_timed(pool, params, query_vector).await?.0)
}

pub async fn hybrid_search_timed(
    pool: &PgPool,
    params: &SearchParams,
    query_vector: Option<&HalfVector>,
) -> Result<(Vec<SearchHit>, SearchTimings), GatewayError> {
    let (hits, _facts, timings) = hybrid_search_with_truth(pool, params, query_vector).await?;
    Ok((hits, timings))
}

pub async fn hybrid_search_with_truth(
    pool: &PgPool,
    params: &SearchParams,
    query_vector: Option<&HalfVector>,
) -> Result<(Vec<SearchHit>, Vec<TruthFact>, SearchTimings), GatewayError> {
    let started = Instant::now();
    let mut timings = SearchTimings::default();
    let clean_expand = clean_expand_terms(&params.expand_terms);
    let validated_regex = match params.regex.as_deref() {
        Some(raw) => Some(
            sfoltire_core::regex_guard::validate_and_translate_regex(raw)
                .map_err(|e| GatewayError::bad_request(e.to_string()))?,
        ),
        None => None,
    };
    if params.query.trim().is_empty()
        && query_vector.is_none()
        && validated_regex.is_none()
        && clean_expand.is_empty()
    {
        timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
        return Ok((Vec::new(), Vec::new(), timings));
    }
    let top_k = params.top_k.clamp(1, 100);
    let cand = params.candidate_limit.clamp(top_k.max(20), 1000);
    let chunk_limit = compute_chunk_limit(top_k, cand);
    let effective_ef_search = compute_effective_ef_search(params.hnsw_ef_search, chunk_limit);

    let mut tx = pool.begin().await?;
    {
        let conn = tx.acquire().await?;
        // Safe: numeric values are computed integers, never interpolated from user text.
        sqlx::query(&format!(
            "SET LOCAL hnsw.ef_search = {}",
            effective_ef_search
        ))
        .execute(&mut *conn)
        .await?;
        sqlx::query("SET LOCAL hnsw.iterative_scan = relaxed_order")
            .execute(&mut *conn)
            .await?;
        // Bound parameters + `%` / `<=>` operators: a generic plan cannot
        // estimate trigram selectivity from `$2`, so after a few executions
        // Postgres switches to a generic plan and degrades to a heap scan.
        // Custom plans cost ~1 ms of planning and keep GIN/HNSW honest.
        sqlx::query("SET LOCAL plan_cache_mode = force_custom_plan")
            .execute(&mut *conn)
            .await?;
        // The default 4.0 assumes spinning disks. On local NVMe/SATA SSD a
        // random page is ~1x sequential, and the trigram leg needs the planner
        // to prefer a GIN bitmap over a multi-thousand-row heap scan (measured
        // 20 ms -> 0.6 ms at 5k blocks). Same reasoning already applies to the
        // HNSW index scans below.
        sqlx::query("SET LOCAL random_page_cost = 1.1")
            .execute(&mut *conn)
            .await?;
        // A NaN/infinite threshold would make `SET LOCAL` fail and take the
        // whole search down, so fall back to the default instead.
        let similarity_threshold = if params.trgm_threshold.is_finite() {
            params.trgm_threshold.clamp(0.01, 0.99)
        } else {
            0.15
        };
        sqlx::query(&format!(
            "SET LOCAL pg_trgm.similarity_threshold = {}",
            similarity_threshold
        ))
        .execute(&mut *conn)
        .await?;
        if validated_regex.is_some() {
            sqlx::query("SET LOCAL statement_timeout = '2000ms'")
                .execute(&mut *conn)
                .await?;
        }
    }

    let kinds = params.source_kinds.clone();
    let prefix = match &params.path_prefix {
        Some(p) if !p.is_empty() => Some(escape_like_prefix(p)),
        _ => None,
    };
    let query_text = params.query.trim();
    let effective_weights = if params.use_selroute && !query_text.is_empty() {
        let decision = sfoltire_core::selroute::route_query(query_text, params.weights);
        timings.route = Some(decision.route.as_str().to_string());
        timings.routing_hint = decision.routing_hint.map(str::to_string);
        decision.weights
    } else {
        params.weights
    };

    let mut lists: Vec<RankedList> = Vec::new();
    let mut winning_chunk_spans: HashMap<String, (i32, i32)> = HashMap::new();
    let mut raw_vector_cos_by_id: HashMap<String, f64> = HashMap::new();

    // 1. Full-text (dual GIN: stemmed 'english' + unstemmed/multilingual 'simple' over path+symbol+body).
    if !query_text.is_empty() {
        let leg = Instant::now();
        let rows = sqlx::query_as::<_, Candidate>(
            r#"
            SELECT mem_id,
                   GREATEST(
                       COALESCE(ts_rank_cd(fts, plainto_tsquery('english', $2)), 0.0),
                       COALESCE(ts_rank_cd(fts_simple, plainto_tsquery('simple', $2)), 0.0)
                   )::float8 AS score
            FROM memory_blocks
            WHERE ($1 = '*' OR project = $1)
              AND (
                    fts @@ plainto_tsquery('english', $2)
                 OR fts_simple @@ plainto_tsquery('simple', $2)
              )
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::text IS NULL OR path LIKE $4 || '%' ESCAPE '\')
              AND ($5::timestamptz IS NULL OR created_at >= $5)
            ORDER BY score DESC, mem_id
            LIMIT $6
            "#,
        )
        .bind(&params.project)
        .bind(query_text)
        .bind(&kinds)
        .bind(&prefix)
        .bind(params.since)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await?;

        // Disjunctive OR-tsquery fallback (0.45x weight) only when conjunctive
        // AND returned fewer than `top_k` hits and the query carries >= 3
        // content-bearing terms (stopwords removed). Helps natural-language
        // paraphrases where 1-2 extra words break `plainto_tsquery` AND.
        let mut disjunctive_rows: Vec<Candidate> = Vec::new();
        if rows.len() < top_k {
            let mut sig_terms = crate::service::extract_query_terms_filtered(query_text);
            sig_terms.truncate(12);
            if sig_terms.len() >= 3 {
                let conj_ids: HashSet<&str> = rows.iter().map(|c| c.mem_id.as_str()).collect();
                let or_rows = sqlx::query_as::<_, Candidate>(
                    r#"
                    WITH q AS (
                        SELECT
                            NULLIF(
                                (
                                    SELECT string_agg('(' || tq::text || ')', ' | ')
                                    FROM unnest($2::text[]) AS t(term)
                                    CROSS JOIN LATERAL plainto_tsquery('english', t.term) AS tq
                                    WHERE tq <> ''::tsquery
                                ),
                                ''
                            )::tsquery AS q_en,
                            NULLIF(
                                (
                                    SELECT string_agg('(' || tq::text || ')', ' | ')
                                    FROM unnest($2::text[]) AS t(term)
                                    CROSS JOIN LATERAL plainto_tsquery('simple', t.term) AS tq
                                    WHERE tq <> ''::tsquery
                                ),
                                ''
                            )::tsquery AS q_simple
                    )
                    SELECT mb.mem_id,
                           GREATEST(
                               CASE WHEN q.q_en IS NOT NULL THEN COALESCE(ts_rank_cd(mb.fts, q.q_en), 0.0) ELSE 0.0 END,
                               CASE WHEN q.q_simple IS NOT NULL THEN COALESCE(ts_rank_cd(mb.fts_simple, q.q_simple), 0.0) ELSE 0.0 END
                           )::float8 AS score
                    FROM memory_blocks mb, q
                    WHERE ($1 = '*' OR mb.project = $1)
                      AND (
                            (q.q_en IS NOT NULL AND mb.fts @@ q.q_en)
                         OR (q.q_simple IS NOT NULL AND mb.fts_simple @@ q.q_simple)
                      )
                      AND ($3::text[] IS NULL OR mb.source_kind = ANY($3))
                      AND ($4::text IS NULL OR mb.path LIKE $4 || '%' ESCAPE '\')
                      AND ($5::timestamptz IS NULL OR mb.created_at >= $5)
                    ORDER BY score DESC, mb.mem_id
                    LIMIT $6
                    "#,
                )
                .bind(&params.project)
                .bind(&sig_terms)
                .bind(&kinds)
                .bind(&prefix)
                .bind(params.since)
                .bind(cand as i64)
                .fetch_all(&mut *tx)
                .await?;
                disjunctive_rows = or_rows
                    .into_iter()
                    .filter(|c| !conj_ids.contains(c.mem_id.as_str()))
                    .collect();
            }
        }

        timings.fts_ms += leg.elapsed().as_secs_f64() * 1000.0;
        lists.push(RankedList {
            candidates: rows,
            weight: effective_weights[0],
            signal: SignalKind::Fts,
        });
        if !disjunctive_rows.is_empty() {
            lists.push(RankedList {
                candidates: disjunctive_rows,
                weight: effective_weights[0] * DISJUNCTIVE_FTS_WEIGHT_FACTOR,
                signal: SignalKind::Fts,
            });
        }

        // 2. Trigram fuzzy match (GIN gin_trgm_ops), tolerant to typos.
        //
        // Scope is deliberate: `path` and `symbol` only. A trigram index scan
        // over `raw_content` is lossy (one shared trigram makes a 1-8 KB block
        // a candidate) so every block in the project gets its similarity
        // recomputed in the heap recheck. Measured at 5k synthetic blocks:
        // 468 ms for the content version vs 0.05 ms for the identifier
        // version. Content is covered by `fts` and `embedding`; trigram exists
        // for the case those two cannot serve: a misspelled identifier.
        let leg = Instant::now();
        let rows = sqlx::query_as::<_, Candidate>(
            r#"
            SELECT mem_id,
                   GREATEST(
                       similarity(path, $2),
                       similarity(symbol, $2)
                   )::float8 AS score
            FROM memory_blocks
            WHERE ($1 = '*' OR project = $1)
              AND (path % $2 OR symbol % $2)
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::text IS NULL OR path LIKE $4 || '%' ESCAPE '\')
              AND ($5::timestamptz IS NULL OR created_at >= $5)
            ORDER BY score DESC, mem_id
            LIMIT $6
            "#,
        )
        .bind(&params.project)
        .bind(query_text)
        .bind(&kinds)
        .bind(&prefix)
        .bind(params.since)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await?;
        timings.trgm_ms = leg.elapsed().as_secs_f64() * 1000.0;
        lists.push(RankedList {
            candidates: rows,
            weight: effective_weights[1],
            signal: SignalKind::Trgm,
        });
    }

    // 1b. Explicit agentic `expand_terms` disjunctive FTS arm (0.80x weight,
    //     kept separate from primary conjunctive `AND` so literal R@1 is untouched).
    if !clean_expand.is_empty() {
        let leg = Instant::now();
        let expand_rows = sqlx::query_as::<_, Candidate>(
            r#"
            WITH q AS (
                SELECT
                    NULLIF(
                        (
                            SELECT string_agg('(' || tq::text || ')', ' | ')
                            FROM unnest($2::text[]) AS t(term)
                            CROSS JOIN LATERAL plainto_tsquery('english', t.term) AS tq
                            WHERE tq <> ''::tsquery
                        ),
                        ''
                    )::tsquery AS q_en,
                    NULLIF(
                        (
                            SELECT string_agg('(' || tq::text || ')', ' | ')
                            FROM unnest($2::text[]) AS t(term)
                            CROSS JOIN LATERAL plainto_tsquery('simple', t.term) AS tq
                            WHERE tq <> ''::tsquery
                        ),
                        ''
                    )::tsquery AS q_simple
            )
            SELECT mb.mem_id,
                   GREATEST(
                       CASE WHEN q.q_en IS NOT NULL THEN COALESCE(ts_rank_cd(mb.fts, q.q_en), 0.0) ELSE 0.0 END,
                       CASE WHEN q.q_simple IS NOT NULL THEN COALESCE(ts_rank_cd(mb.fts_simple, q.q_simple), 0.0) ELSE 0.0 END
                   )::float8 AS score
            FROM memory_blocks mb, q
            WHERE ($1 = '*' OR mb.project = $1)
              AND (
                    (q.q_en IS NOT NULL AND mb.fts @@ q.q_en)
                 OR (q.q_simple IS NOT NULL AND mb.fts_simple @@ q.q_simple)
              )
              AND ($3::text[] IS NULL OR mb.source_kind = ANY($3))
              AND ($4::text IS NULL OR mb.path LIKE $4 || '%' ESCAPE '\')
              AND ($5::timestamptz IS NULL OR mb.created_at >= $5)
            ORDER BY score DESC, mb.mem_id
            LIMIT $6
            "#,
        )
        .bind(&params.project)
        .bind(&clean_expand)
        .bind(&kinds)
        .bind(&prefix)
        .bind(params.since)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await?;
        timings.fts_ms += leg.elapsed().as_secs_f64() * 1000.0;
        if !expand_rows.is_empty() {
            let expand_w = if effective_weights[0] > 0.0 {
                effective_weights[0] * EXPAND_TERMS_FTS_WEIGHT_FACTOR
            } else {
                EXPAND_TERMS_FTS_WEIGHT_FACTOR
            };
            lists.push(RankedList {
                candidates: expand_rows,
                weight: expand_w,
                signal: SignalKind::Fts,
            });
        }
    }

    // 1c. Deterministic regex lexical arm (validated & translated `\b -> \y`,
    //     guarded by `SET LOCAL statement_timeout = '2000ms'`).
    if let Some(ref re) = validated_regex {
        let leg = Instant::now();
        let regex_rows = sqlx::query_as::<_, Candidate>(
            r#"
            SELECT mem_id, 1.0::float8 AS score
            FROM memory_blocks
            WHERE ($1 = '*' OR project = $1)
              AND (raw_content ~ $2 OR path ~ $2 OR symbol ~ $2)
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::text IS NULL OR path LIKE $4 || '%' ESCAPE '\')
              AND ($5::timestamptz IS NULL OR created_at >= $5)
            ORDER BY priority DESC, created_at DESC, mem_id
            LIMIT $6
            "#,
        )
        .bind(&params.project)
        .bind(&re.pg_pattern)
        .bind(&kinds)
        .bind(&prefix)
        .bind(params.since)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await
        .map_err(|err| {
            if let sqlx::Error::Database(ref db_err) = err {
                if db_err.code().as_deref() == Some("2201B") {
                    return GatewayError::bad_request(format!(
                        "invalid regex: {}",
                        db_err.message()
                    ));
                }
            }
            GatewayError::Db(err)
        })?;
        timings.fts_ms += leg.elapsed().as_secs_f64() * 1000.0;
        if !regex_rows.is_empty() {
            let regex_w = if effective_weights[0] > 0.0 {
                effective_weights[0]
            } else {
                1.0
            };
            lists.push(RankedList {
                candidates: regex_rows,
                weight: regex_w,
                signal: SignalKind::Fts,
            });
        }
    }

    // 3. Semantic (2-stage CTE HNSW + CSLS hubness + `RN <= 2` multi-chunk pool
    //    over `memory_block_chunks`).
    //
    // Two explicit `OR`-free SQL branches keep PostgreSQL on `Index Scan using
    // idx_memory_block_chunks_embedding`:
    //   - Global (`project == "*"`): omits any `WHERE c.project` predicate.
    //   - Project-scoped (`project != "*"`): direct `WHERE c.project = $1`.
    // Never `WHERE ($1 = '*' OR c.project = $1)` (breaks HNSW index selection).
    if let Some(qv) = query_vector {
        let leg = Instant::now();
        let is_global = params.project == "*";
        let has_block_filter = kinds.is_some() || prefix.is_some() || params.since.is_some();
        let csls_lambda = if params.csls_lambda.is_finite() {
            params
                .csls_lambda
                .clamp(crate::csls::MIN_CSLS_LAMBDA, crate::csls::MAX_CSLS_LAMBDA)
        } else {
            crate::csls::DEFAULT_CSLS_LAMBDA
        };
        let pool_limit = (cand.saturating_mul(2)).min(2000) as i64;

        let vec_pool: Vec<VectorChunkCandidate> = match (is_global, has_block_filter) {
            (true, false) => {
                sqlx::query_as::<_, VectorChunkCandidate>(
                    r#"
                    WITH top_chunks AS MATERIALIZED (
                        SELECT c.block_id,
                               c.chunk_idx,
                               c.line_start,
                               c.line_end,
                               (c.embedding <=> $1::halfvec)::float8 AS dist,
                               COALESCE(c.hub_baseline, 0.0)::float8 AS hub_baseline
                        FROM memory_block_chunks c
                        ORDER BY c.embedding <=> $1::halfvec ASC
                        LIMIT $2
                    ),
                    scored_chunks AS (
                        SELECT block_id AS mem_id,
                               chunk_idx,
                               line_start,
                               line_end,
                               (1.0 - dist)::float8 AS raw_cos,
                               ((1.0 - dist) - $3::float8 * hub_baseline)::float8 AS csls_score,
                               ROW_NUMBER() OVER (
                                   PARTITION BY block_id
                                   ORDER BY ((1.0 - dist) - $3::float8 * hub_baseline) DESC, chunk_idx ASC
                               ) AS rn
                        FROM top_chunks
                    )
                    SELECT mem_id, chunk_idx, line_start, line_end, raw_cos, csls_score
                    FROM scored_chunks
                    WHERE rn <= 2
                    ORDER BY csls_score DESC, mem_id ASC, chunk_idx ASC
                    LIMIT $4
                    "#,
                )
                .bind(qv)
                .bind(chunk_limit as i64)
                .bind(csls_lambda)
                .bind(pool_limit)
                .fetch_all(&mut *tx)
                .await?
            }
            (false, false) => {
                sqlx::query_as::<_, VectorChunkCandidate>(
                    r#"
                    WITH top_chunks AS MATERIALIZED (
                        SELECT c.block_id,
                               c.chunk_idx,
                               c.line_start,
                               c.line_end,
                               (c.embedding <=> $2::halfvec)::float8 AS dist,
                               COALESCE(c.hub_baseline, 0.0)::float8 AS hub_baseline
                        FROM memory_block_chunks c
                        WHERE c.project = $1
                        ORDER BY c.embedding <=> $2::halfvec ASC
                        LIMIT $3
                    ),
                    scored_chunks AS (
                        SELECT block_id AS mem_id,
                               chunk_idx,
                               line_start,
                               line_end,
                               (1.0 - dist)::float8 AS raw_cos,
                               ((1.0 - dist) - $4::float8 * hub_baseline)::float8 AS csls_score,
                               ROW_NUMBER() OVER (
                                   PARTITION BY block_id
                                   ORDER BY ((1.0 - dist) - $4::float8 * hub_baseline) DESC, chunk_idx ASC
                               ) AS rn
                        FROM top_chunks
                    )
                    SELECT mem_id, chunk_idx, line_start, line_end, raw_cos, csls_score
                    FROM scored_chunks
                    WHERE rn <= 2
                    ORDER BY csls_score DESC, mem_id ASC, chunk_idx ASC
                    LIMIT $5
                    "#,
                )
                .bind(&params.project)
                .bind(qv)
                .bind(chunk_limit as i64)
                .bind(csls_lambda)
                .bind(pool_limit)
                .fetch_all(&mut *tx)
                .await?
            }
            (true, true) => {
                sqlx::query_as::<_, VectorChunkCandidate>(
                    r#"
                    WITH top_chunks AS MATERIALIZED (
                        SELECT c.block_id,
                               c.chunk_idx,
                               c.line_start,
                               c.line_end,
                               (c.embedding <=> $1::halfvec)::float8 AS dist,
                               COALESCE(c.hub_baseline, 0.0)::float8 AS hub_baseline
                        FROM memory_block_chunks c
                        JOIN memory_blocks mb ON mb.mem_id = c.block_id
                        WHERE ($2::text[] IS NULL OR mb.source_kind = ANY($2))
                          AND ($3::text IS NULL OR mb.path LIKE $3 || '%' ESCAPE '\')
                          AND ($4::timestamptz IS NULL OR mb.created_at >= $4)
                        ORDER BY c.embedding <=> $1::halfvec ASC
                        LIMIT $5
                    ),
                    scored_chunks AS (
                        SELECT block_id AS mem_id,
                               chunk_idx,
                               line_start,
                               line_end,
                               (1.0 - dist)::float8 AS raw_cos,
                               ((1.0 - dist) - $6::float8 * hub_baseline)::float8 AS csls_score,
                               ROW_NUMBER() OVER (
                                   PARTITION BY block_id
                                   ORDER BY ((1.0 - dist) - $6::float8 * hub_baseline) DESC, chunk_idx ASC
                               ) AS rn
                        FROM top_chunks
                    )
                    SELECT mem_id, chunk_idx, line_start, line_end, raw_cos, csls_score
                    FROM scored_chunks
                    WHERE rn <= 2
                    ORDER BY csls_score DESC, mem_id ASC, chunk_idx ASC
                    LIMIT $7
                    "#,
                )
                .bind(qv)
                .bind(&kinds)
                .bind(&prefix)
                .bind(params.since)
                .bind(chunk_limit as i64)
                .bind(csls_lambda)
                .bind(pool_limit)
                .fetch_all(&mut *tx)
                .await?
            }
            (false, true) => {
                sqlx::query_as::<_, VectorChunkCandidate>(
                    r#"
                    WITH top_chunks AS MATERIALIZED (
                        SELECT c.block_id,
                               c.chunk_idx,
                               c.line_start,
                               c.line_end,
                               (c.embedding <=> $2::halfvec)::float8 AS dist,
                               COALESCE(c.hub_baseline, 0.0)::float8 AS hub_baseline
                        FROM memory_block_chunks c
                        JOIN memory_blocks mb ON mb.mem_id = c.block_id
                        WHERE c.project = $1
                          AND ($3::text[] IS NULL OR mb.source_kind = ANY($3))
                          AND ($4::text IS NULL OR mb.path LIKE $4 || '%' ESCAPE '\')
                          AND ($5::timestamptz IS NULL OR mb.created_at >= $5)
                        ORDER BY c.embedding <=> $2::halfvec ASC
                        LIMIT $6
                    ),
                    scored_chunks AS (
                        SELECT block_id AS mem_id,
                               chunk_idx,
                               line_start,
                               line_end,
                               (1.0 - dist)::float8 AS raw_cos,
                               ((1.0 - dist) - $7::float8 * hub_baseline)::float8 AS csls_score,
                               ROW_NUMBER() OVER (
                                   PARTITION BY block_id
                                   ORDER BY ((1.0 - dist) - $7::float8 * hub_baseline) DESC, chunk_idx ASC
                               ) AS rn
                        FROM top_chunks
                    )
                    SELECT mem_id, chunk_idx, line_start, line_end, raw_cos, csls_score
                    FROM scored_chunks
                    WHERE rn <= 2
                    ORDER BY csls_score DESC, mem_id ASC, chunk_idx ASC
                    LIMIT $8
                    "#,
                )
                .bind(&params.project)
                .bind(qv)
                .bind(&kinds)
                .bind(&prefix)
                .bind(params.since)
                .bind(chunk_limit as i64)
                .bind(csls_lambda)
                .bind(pool_limit)
                .fetch_all(&mut *tx)
                .await?
            }
        };

        timings.vector_ms = leg.elapsed().as_secs_f64() * 1000.0;
        let collapsed = collapse_vector_pool(&vec_pool, cand);
        winning_chunk_spans = collapsed.spans;
        raw_vector_cos_by_id = collapsed.raw_cos_by_id;
        lists.push(RankedList {
            candidates: collapsed.candidates,
            weight: effective_weights[2],
            signal: SignalKind::Vector,
        });
    }

    // 4. Personalized PageRank over tree-sitter edges, seeded by the rankings
    //    above. Runs in Rust (pure, unit-tested) rather than SQL: the graph is
    //    small enough that a single query + power iteration beats recursive SQL.
    if params.include_ppr && !lists.is_empty() {
        let leg = Instant::now();
        let edges = sqlx::query_as::<_, (String, String, f32)>(
            "SELECT src_mem_id, dst_mem_id, weight FROM code_edges WHERE ($1 = '*' OR project = $1)",
        )
        .bind(&params.project)
        .fetch_all(&mut *tx)
        .await?;

        if !edges.is_empty() {
            let mut graph = CodeGraph::from_edges(
                edges
                    .into_iter()
                    .map(|(s, d, w)| (s, d, w as f64))
                    .collect::<Vec<_>>(),
            );
            let mut seed_weights: HashMap<String, f64> = HashMap::new();
            for list in &lists {
                if list.weight <= 0.0 {
                    continue;
                }
                for (rank, c) in list.candidates.iter().take(100).enumerate() {
                    let w = list.weight / (params.rrf_k.max(0.0) + rank as f64 + 1.0);
                    *seed_weights.entry(c.mem_id.clone()).or_insert(0.0) += w;
                    graph.add_node(&c.mem_id);
                }
            }
            let seeds: Vec<(usize, f64)> = seed_weights
                .iter()
                .filter_map(|(id, w)| graph.index_of(id).map(|i| (i, *w)))
                .collect();

            let scores = personalized_pagerank(&graph, &seeds, &PprConfig::default());
            let mut ranked: Vec<(String, f64)> = graph
                .nodes()
                .iter()
                .enumerate()
                .map(|(i, id)| (id.clone(), scores[i]))
                .filter(|(_, s)| *s > 0.0)
                .collect();
            ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let rows: Vec<Candidate> = ranked
                .into_iter()
                .take(cand)
                .map(|(mem_id, score)| Candidate { mem_id, score })
                .collect();
            lists.push(RankedList {
                candidates: rows,
                weight: effective_weights[3],
                signal: SignalKind::Ppr,
            });
        }
        timings.ppr_ms = leg.elapsed().as_secs_f64() * 1000.0;
    }

    tx.commit().await?;

    // ── fuse (Dynamic DBSF: μ ± 3σ with active-leg weight renormalization) ──
    let rankings: Vec<WeightedRanking> = lists
        .iter()
        .map(|l| WeightedRanking {
            weight: l.weight,
            ranking: l
                .candidates
                .iter()
                .map(|c| (c.mem_id.clone(), c.score))
                .collect(),
        })
        .collect();

    let fused = dbsf_fuse(&rankings);
    if fused.is_empty() {
        let project_facts = load_project_truth_facts(pool, &params.project).await?;
        let active_facts = matching_active_truth_facts(&project_facts, query_text, &[]);
        timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
        return Ok((Vec::new(), active_facts, timings));
    }

    // ── hydrate ─────────────────────────────────────────────────────────────
    // Ask for extra rows: PPR can surface a filtered kind, and stale/superseded
    // truth filtering may demote stale blocks below fresh ones.
    let want = (top_k.saturating_mul(4)).max(top_k + 20);
    let ids: Vec<String> = fused.iter().take(want).map(|h| h.id.clone()).collect();

    let sql = "SELECT mem_id, project, source_kind, path, symbol, line_start, line_end, \
         raw_content, folded_summary, content_sha256, embedding, priority, session_id, created_at \
         FROM memory_blocks WHERE mem_id = ANY($1)";
    let leg = Instant::now();
    let blocks = sqlx::query_as::<_, MemoryBlock>(sql)
        .bind(&ids)
        .fetch_all(pool)
        .await?;
    let project_facts = load_project_truth_facts(pool, &params.project).await?;
    let indexed_paths: HashSet<String> = sqlx::query_scalar::<_, String>(
        "SELECT path FROM indexed_files WHERE ($1 = '*' OR project = $1)",
    )
    .bind(&params.project)
    .fetch_all(pool)
    .await
    .unwrap_or_default()
    .into_iter()
    .collect();
    let has_code_index = !indexed_paths.is_empty();
    let explicit_kind_filter = params.source_kinds.as_ref().is_some_and(|k| !k.is_empty());
    timings.hydrate_ms = leg.elapsed().as_secs_f64() * 1000.0;
    let by_id: HashMap<String, MemoryBlock> =
        blocks.into_iter().map(|b| (b.mem_id.clone(), b)).collect();

    let mut signals_by_id: HashMap<String, Signals> = HashMap::new();
    for list in &lists {
        for c in &list.candidates {
            let sig = signals_by_id.entry(c.mem_id.clone()).or_default();
            let reported = if list.signal == SignalKind::Vector {
                raw_vector_cos_by_id
                    .get(&c.mem_id)
                    .copied()
                    .unwrap_or(c.score)
            } else {
                c.score
            };
            list.signal.set(sig, reported);
        }
    }

    let mut candidates = Vec::with_capacity(want);
    for hit in fused {
        let Some(block) = by_id.get(&hit.id) else {
            continue;
        };
        if let Some(allowed) = &params.source_kinds {
            if !allowed.iter().any(|k| k == &block.source_kind) {
                continue;
            }
        }
        if let Some(prefix) = &params.path_prefix {
            if !prefix.is_empty() && !block.path.starts_with(prefix) {
                continue;
            }
        }
        if let Some(since_ts) = params.since {
            if block.created_at < since_ts {
                continue;
            }
        }
        let explicitly_wants_think = params
            .source_kinds
            .as_ref()
            .is_some_and(|kinds| kinds.iter().any(|k| k == "think"));
        if block.source_kind == "think" && !explicitly_wants_think {
            continue;
        }
        let is_ephemeral_session_fold = block.session_id.is_some()
            || block.source_kind == "think"
            || (block.path.is_empty()
                && matches!(
                    block.source_kind.as_str(),
                    "bash" | "tool" | "folded" | "prose"
                ))
            || (has_code_index
                && block.source_kind == "read"
                && block.symbol.is_empty()
                && !block.path.is_empty()
                && indexed_paths.contains(&block.path)
                && block.mem_id
                    != sfoltire_core::FoldedBlock::file_mem_id(&block.project, &block.path));
        if params.exclude_session_folds && is_ephemeral_session_fold {
            continue;
        }

        let mut signals = signals_by_id.remove(&hit.id).unwrap_or_default();
        signals.rrf = hit.score;

        let mut score = hit.score;
        // Prevent agent reasoning monologues and folded chat tool scratchpads
        // from outranking canonical indexed source files unless `source_kinds`
        // explicitly asks for them.
        if !explicit_kind_filter {
            if block.source_kind == "think" {
                score *= 0.42;
            } else if has_code_index && is_ephemeral_session_fold {
                score *= 0.58;
            }
        }
        let winning_span = winning_chunk_spans.get(&block.mem_id).copied();
        let mut excerpt = make_excerpt(
            block,
            &params.query,
            &clean_expand,
            validated_regex.as_ref().map(|r| &r.compiled),
            700,
            winning_span,
        );
        let mut folded_summary = block.folded_summary.clone();
        let mut truth_status = None;
        let mut truth_note = None;

        if let Some((status, note)) = evaluate_block_truth(block, &project_facts) {
            if status != "VERIFIED_TRUE" {
                score *= 0.15;
                excerpt = format!("[SUPERSEDED / STALE] {note}\n{excerpt}");
                folded_summary = format!("[SUPERSEDED / STALE] {folded_summary}");
            }
            truth_status = Some(status);
            truth_note = Some(note);
        }

        candidates.push(SearchHit {
            mem_id: block.mem_id.clone(),
            project: block.project.clone(),
            source_kind: block.source_kind.clone(),
            path: block.path.clone(),
            symbol: block.symbol.clone(),
            line_start: block.line_start,
            line_end: block.line_end,
            chunk_line_start: winning_span.map(|(s, _)| s),
            chunk_line_end: winning_span.map(|(_, e)| e),
            folded_summary,
            excerpt,
            priority: block.priority,
            score,
            signals,
            truth_status,
            truth_note,
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.mem_id.cmp(&b.mem_id))
    });
    candidates.truncate(top_k);
    let active_facts = matching_active_truth_facts(&project_facts, query_text, &candidates);

    timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok((candidates, active_facts, timings))
}

async fn load_project_truth_facts(
    pool: &PgPool,
    project: &str,
) -> Result<Vec<TruthFact>, GatewayError> {
    let rows = sqlx::query_as::<_, TruthFact>(
        r#"
        SELECT id, project, subject, predicate, value_json, truth_status,
               supersedes_id, depends_on_paths, evidence_type, evidence_ref,
               author_agent, author_model, session_id, confidence,
               valid_from, invalidated_at, created_at
        FROM truth_facts
        WHERE ($1 = '*' OR project = $1)
        ORDER BY (invalidated_at IS NULL AND truth_status IN ('VERIFIED_TRUE', 'FALSIFIED')) DESC,
                 created_at DESC,
                 id DESC
        LIMIT 1000
        "#,
    )
    .bind(project)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

fn paths_match(block_path: &str, dep_path: &str) -> bool {
    if block_path.is_empty() || dep_path.is_empty() {
        return false;
    }
    let a = block_path.trim_start_matches("./");
    let b = dep_path.trim_start_matches("./");
    a == b || a.ends_with(&format!("/{b}")) || b.ends_with(&format!("/{a}"))
}

fn compact_json_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        _ => v.to_string(),
    }
}

fn scalar_needles(v: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    match v {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_ascii_lowercase());
            }
        }
        serde_json::Value::Number(n) => {
            out.push(n.to_string().to_ascii_lowercase());
        }
        serde_json::Value::Object(map) => {
            for val in map.values() {
                out.extend(scalar_needles(val));
            }
        }
        serde_json::Value::Array(arr) => {
            for val in arr {
                out.extend(scalar_needles(val));
            }
        }
        _ => {}
    }
    out
}

fn block_mentions_value(block: &MemoryBlock, v: &serde_json::Value) -> bool {
    let needles = scalar_needles(v);
    if needles.is_empty() {
        return false;
    }
    let hay = format!("{}\n{}", block.folded_summary, block.raw_content).to_ascii_lowercase();
    needles.iter().any(|needle| {
        if needle.len() <= 2 && needle.chars().all(|c| c.is_ascii_digit()) {
            // Avoid substring hits like "1" inside "100".
            hay.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| tok == needle)
        } else {
            hay.contains(needle)
        }
    })
}

fn fact_ties_to_block(fact: &TruthFact, block: &MemoryBlock) -> bool {
    if !fact.evidence_ref.is_empty() && fact.evidence_ref == block.mem_id {
        return true;
    }
    if paths_match(&block.path, &fact.subject) {
        return true;
    }
    fact.depends_on_paths
        .as_ref()
        .is_some_and(|paths| paths.iter().any(|p| paths_match(&block.path, p)))
}

fn evaluate_block_truth(block: &MemoryBlock, facts: &[TruthFact]) -> Option<(String, String)> {
    let active_by_key: HashMap<(&str, &str), &TruthFact> = facts
        .iter()
        .filter(|f| f.truth_status == "VERIFIED_TRUE" && f.invalidated_at.is_none())
        .map(|f| ((f.subject.as_str(), f.predicate.as_str()), f))
        .collect();

    for fact in facts {
        let is_invalid = matches!(
            fact.truth_status.as_str(),
            "SUPERSEDED" | "STALE" | "FALSIFIED"
        ) || fact.invalidated_at.is_some();
        if !is_invalid {
            continue;
        }
        if !fact_ties_to_block(fact, block) {
            continue;
        }
        let replacement = active_by_key.get(&(fact.subject.as_str(), fact.predicate.as_str()));
        let direct_evidence = !fact.evidence_ref.is_empty() && fact.evidence_ref == block.mem_id;
        let mentions_old = block_mentions_value(block, &fact.value_json);
        let mentions_new =
            replacement.is_some_and(|rep| block_mentions_value(block, &rep.value_json));
        let older_than_invalidation = fact
            .invalidated_at
            .or(Some(fact.created_at))
            .is_some_and(|inv| block.created_at <= inv);

        let is_stale_hit = if fact.truth_status == "SUPERSEDED" {
            direct_evidence
                || (mentions_old && !mentions_new)
                || (older_than_invalidation && !mentions_new)
        } else {
            // STALE or FALSIFIED
            direct_evidence || !mentions_new || older_than_invalidation
        };
        if is_stale_hit {
            let note = match replacement {
                Some(rep) => format!(
                    "{} {}: {} superseded by {}",
                    fact.subject,
                    fact.predicate,
                    compact_json_value(&fact.value_json),
                    compact_json_value(&rep.value_json)
                ),
                None => format!(
                    "{} {}={} ({})",
                    fact.subject,
                    fact.predicate,
                    compact_json_value(&fact.value_json),
                    fact.truth_status
                ),
            };
            return Some((fact.truth_status.clone(), note));
        }
    }

    for fact in facts {
        if fact.truth_status == "VERIFIED_TRUE"
            && fact.invalidated_at.is_none()
            && fact_ties_to_block(fact, block)
        {
            return Some((
                "VERIFIED_TRUE".to_string(),
                format!(
                    "{} {}={}",
                    fact.subject,
                    fact.predicate,
                    compact_json_value(&fact.value_json)
                ),
            ));
        }
    }

    None
}

fn matching_active_truth_facts(
    facts: &[TruthFact],
    query: &str,
    hits: &[SearchHit],
) -> Vec<TruthFact> {
    let query_tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.' && c != '/')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| s.chars().count() >= 3)
        .collect();
    let hit_paths: HashSet<&str> = hits
        .iter()
        .map(|h| h.path.as_str())
        .filter(|p| !p.is_empty())
        .collect();
    let hit_ids: HashSet<&str> = hits.iter().map(|h| h.mem_id.as_str()).collect();
    let hit_subjects: HashSet<&str> = hits
        .iter()
        .filter_map(|h| h.truth_note.as_deref())
        .filter_map(|note| note.split_whitespace().next())
        .collect();

    facts
        .iter()
        .filter(|f| f.truth_status == "VERIFIED_TRUE" && f.invalidated_at.is_none())
        .filter(|f| {
            if hit_subjects.contains(f.subject.as_str()) {
                return true;
            }
            if !f.evidence_ref.is_empty() && hit_ids.contains(f.evidence_ref.as_str()) {
                return true;
            }
            if hit_paths.iter().any(|hp| {
                paths_match(hp, &f.subject)
                    || f.depends_on_paths
                        .as_ref()
                        .is_some_and(|deps| deps.iter().any(|d| paths_match(hp, d)))
            }) {
                return true;
            }
            if query_tokens.is_empty() {
                return false;
            }
            let hay = format!(
                "{} {} {} {}",
                f.subject,
                f.predicate,
                compact_json_value(&f.value_json),
                f.depends_on_paths
                    .as_ref()
                    .map(|d| d.join(" "))
                    .unwrap_or_default()
            )
            .to_lowercase();
            query_tokens.iter().any(|tok| hay.contains(tok))
        })
        .cloned()
        .collect()
}

/// Fast lexical + pin lookup of active truth facts for tail injection on
/// `/v1/chat/completions`. Returns:
///   1. Live `VERIFIED_TRUE` facts whose `predicate` starts with `pin`, `live`,
///      or `override` (always-on live context / watchdog fields for the project),
///   2. Live `VERIFIED_TRUE` or `FALSIFIED` facts lexically matching `query`.
pub async fn matching_tail_truth_facts(
    pool: &PgPool,
    project: &str,
    query: &str,
    limit: usize,
) -> Result<Vec<TruthFact>, GatewayError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let facts = load_project_truth_facts(pool, project).await?;
    if facts.is_empty() {
        return Ok(Vec::new());
    }
    let query_tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.' && c != '/')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| s.chars().count() >= 3)
        .collect();

    let mut out: Vec<TruthFact> = Vec::new();
    for f in &facts {
        if f.invalidated_at.is_some() {
            continue;
        }
        let pred_low = f.predicate.to_ascii_lowercase();
        let is_live_pin = f.truth_status == "VERIFIED_TRUE"
            && (pred_low == "pin"
                || pred_low.starts_with("pin:")
                || pred_low.starts_with("pin_")
                || pred_low.starts_with("live")
                || pred_low.starts_with("override"));
        if is_live_pin {
            out.push(f.clone());
            if out.len() >= limit {
                return Ok(out);
            }
        }
    }

    if query_tokens.is_empty() {
        return Ok(out);
    }

    for f in &facts {
        if f.invalidated_at.is_some()
            || !matches!(f.truth_status.as_str(), "VERIFIED_TRUE" | "FALSIFIED")
            || out.iter().any(|picked| picked.id == f.id)
        {
            continue;
        }
        let hay = format!(
            "{} {} {} {}",
            f.subject,
            f.predicate,
            compact_json_value(&f.value_json),
            f.depends_on_paths
                .as_ref()
                .map(|d| d.join(" "))
                .unwrap_or_default()
        )
        .to_lowercase();
        if query_tokens.iter().any(|tok| hay.contains(tok)) {
            out.push(f.clone());
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

/// Escape LIKE metacharacters so a caller's literal path prefix cannot turn
/// into a wildcard. Pairs with `ESCAPE '\'` in the candidate queries above.
fn escape_like_prefix(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn make_excerpt(
    block: &MemoryBlock,
    query: &str,
    expand_terms: &[String],
    compiled_regex: Option<&Regex>,
    max_chars: usize,
    winning_span: Option<(i32, i32)>,
) -> String {
    // Prefer the real content: a filename-shaped summary tells the caller
    // nothing about the match, while a span- and query-aware snippet locates exact lines.
    let source = if block.raw_content.trim().is_empty() {
        &block.folded_summary
    } else {
        &block.raw_content
    };
    let mut rel_span = if block.raw_content.trim().is_empty() {
        None
    } else {
        winning_span.map(|(ls, le)| {
            let base = block.line_start.max(1);
            let r_start = (ls - base + 1).max(1) as usize;
            let r_end = (le - base + 1).max(r_start as i32) as usize;
            (r_start, r_end)
        })
    };

    // Combine query + expand_terms so `extract_relevant_snippet_with_span`
    // scores lines containing expanded terms (e.g. "Kiasma" in TAIL when
    // `query` is "Helsinki").
    let effective_query = if expand_terms.is_empty() {
        query.to_string()
    } else if query.trim().is_empty() {
        expand_terms.join(" ")
    } else {
        format!("{} {}", query.trim(), expand_terms.join(" "))
    };

    // Prevent snippet starvation in TAIL when `winning_span` is `None` or does
    // not match `regex` / `expand_terms`: anchor `rel_span` directly on the
    // first line matching `regex` or `expand_terms`.
    if !expand_terms.is_empty() || compiled_regex.is_some() {
        let lines: Vec<&str> = source.lines().collect();
        let expand_low: Vec<String> = expand_terms.iter().map(|t| t.to_lowercase()).collect();
        let span_has_match = rel_span.is_some_and(|(rs, re)| {
            let s0 = rs.saturating_sub(1).min(lines.len());
            let e0 = re.min(lines.len());
            lines[s0..e0].iter().any(|line| {
                if let Some(rx) = compiled_regex {
                    return rx.is_match(line);
                }
                let low = line.to_lowercase();
                expand_low.iter().any(|t| low.contains(t.as_str()))
            })
        });
        if !span_has_match {
            let regex_line = compiled_regex.and_then(|rx| {
                lines
                    .iter()
                    .position(|line| rx.is_match(line))
                    .map(|idx| idx + 1)
            });
            let expand_line = regex_line.or_else(|| {
                lines
                    .iter()
                    .position(|line| {
                        let low = line.to_lowercase();
                        expand_low.iter().any(|t| low.contains(t.as_str()))
                    })
                    .map(|idx| idx + 1)
            });
            if let Some(ln) = expand_line {
                rel_span = Some((ln, ln));
            }
        }
    }

    if (!effective_query.trim().is_empty() || rel_span.is_some())
        && source.chars().count() > max_chars
    {
        let targeted = crate::service::extract_relevant_snippet_with_span(
            source,
            &effective_query,
            max_chars,
            rel_span,
        );
        if !targeted.trim().is_empty() {
            return targeted;
        }
    }
    let mut out = String::with_capacity(max_chars.min(source.len()));
    let mut chars_so_far = 0usize;
    for line in source.lines() {
        if chars_so_far >= max_chars {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
            chars_so_far += 1;
        }
        out.push_str(line);
        chars_so_far += line.chars().count();
    }
    if chars_so_far > max_chars {
        return format!("{}…", sfoltire_core::truncate_chars(&out, max_chars));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{compute_chunk_limit, compute_effective_ef_search, escape_like_prefix};

    #[test]
    fn like_prefix_escapes_wildcards_and_backslashes() {
        assert_eq!(
            escape_like_prefix("crates/100%_done\\x"),
            "crates/100\\%\\_done\\\\x"
        );
        assert_eq!(escape_like_prefix("src/lib.rs"), "src/lib.rs");
    }

    #[test]
    fn chunk_limit_and_ef_search_respect_bounds() {
        assert_eq!(compute_chunk_limit(1, 20), 200);
        assert_eq!(compute_chunk_limit(10, 200), 800);
        assert_eq!(compute_chunk_limit(50, 500), 1000);
        assert_eq!(compute_chunk_limit(63, 63), 1000);
        assert_eq!(compute_chunk_limit(100, 1000), 1000);
        assert_eq!(compute_effective_ef_search(40, 200), 200);
        assert_eq!(compute_effective_ef_search(250, 200), 250);
        assert_eq!(compute_effective_ef_search(1500, 800), 1000);
    }
}
