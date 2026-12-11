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

use std::collections::HashMap;
use std::time::Instant;

use pgvector::HalfVector;
use serde::Serialize;
use sqlx::{Acquire, PgPool};

use sfoltire_core::fusion::{rrf_fuse, WeightedRanking};
use sfoltire_core::graph::{personalized_pagerank, CodeGraph, PprConfig};

use crate::db::models::{Candidate, MemoryBlock, SearchHit, Signals};
use crate::error::GatewayError;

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
        }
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
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct SearchTimings {
    pub query_embed_ms: f64,
    pub fts_ms: f64,
    pub trgm_ms: f64,
    pub vector_ms: f64,
    pub ppr_ms: f64,
    pub hydrate_ms: f64,
    pub total_ms: f64,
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
    let started = Instant::now();
    let mut timings = SearchTimings::default();
    if params.query.trim().is_empty() && query_vector.is_none() {
        timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
        return Ok((Vec::new(), timings));
    }
    let top_k = params.top_k.clamp(1, 100);
    let cand = params.candidate_limit.clamp(top_k.max(20), 1000);

    let mut tx = pool.begin().await?;
    {
        let conn = tx.acquire().await?;
        // Safe: numeric values are parsed, not interpolated from user text.
        sqlx::query(&format!(
            "SET LOCAL hnsw.ef_search = {}",
            params.hnsw_ef_search.clamp(1, 10_000)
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
    }

    let kinds = params.source_kinds.clone();
    let prefix = match &params.path_prefix {
        Some(p) if !p.is_empty() => Some(escape_like_prefix(p)),
        _ => None,
    };
    let query_text = params.query.trim();

    let mut lists: Vec<RankedList> = Vec::new();

    // 1. Full-text (tsvector GIN).
    if !query_text.is_empty() {
        let leg = Instant::now();
        let rows = sqlx::query_as::<_, Candidate>(
            r#"
            SELECT mem_id,
                   ts_rank_cd(fts, plainto_tsquery('english', $2))::float8 AS score
            FROM memory_blocks
            WHERE project = $1
              AND fts @@ plainto_tsquery('english', $2)
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::text IS NULL OR path LIKE $4 || '%' ESCAPE '\')
            ORDER BY score DESC, mem_id
            LIMIT $5
            "#,
        )
        .bind(&params.project)
        .bind(query_text)
        .bind(&kinds)
        .bind(&prefix)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await?;
        timings.fts_ms = leg.elapsed().as_secs_f64() * 1000.0;
        lists.push(RankedList {
            candidates: rows,
            weight: params.weights[0],
            signal: SignalKind::Fts,
        });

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
            WHERE project = $1
              AND (path % $2 OR symbol % $2)
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::text IS NULL OR path LIKE $4 || '%' ESCAPE '\')
            ORDER BY score DESC, mem_id
            LIMIT $5
            "#,
        )
        .bind(&params.project)
        .bind(query_text)
        .bind(&kinds)
        .bind(&prefix)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await?;
        timings.trgm_ms = leg.elapsed().as_secs_f64() * 1000.0;
        lists.push(RankedList {
            candidates: rows,
            weight: params.weights[1],
            signal: SignalKind::Trgm,
        });
    }

    // 3. Semantic (HNSW halfvec cosine).
    if let Some(qv) = query_vector {
        let leg = Instant::now();
        let rows = sqlx::query_as::<_, Candidate>(
            r#"
            SELECT mem_id, (1 - (embedding <=> $2::halfvec))::float8 AS score
            FROM memory_blocks
            WHERE project = $1
              AND embedding IS NOT NULL
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::text IS NULL OR path LIKE $4 || '%' ESCAPE '\')
            ORDER BY embedding <=> $2::halfvec
            LIMIT $5
            "#,
        )
        .bind(&params.project)
        .bind(qv)
        .bind(&kinds)
        .bind(&prefix)
        .bind(cand as i64)
        .fetch_all(&mut *tx)
        .await?;
        timings.vector_ms = leg.elapsed().as_secs_f64() * 1000.0;
        lists.push(RankedList {
            candidates: rows,
            weight: params.weights[2],
            signal: SignalKind::Vector,
        });
    }

    // 4. Personalized PageRank over tree-sitter edges, seeded by the rankings
    //    above. Runs in Rust (pure, unit-tested) rather than SQL: the graph is
    //    small enough that a single query + power iteration beats recursive SQL.
    if params.include_ppr && !lists.is_empty() {
        let leg = Instant::now();
        let edges = sqlx::query_as::<_, (String, String, f32)>(
            "SELECT src_mem_id, dst_mem_id, weight FROM code_edges WHERE project = $1",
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
                weight: params.weights[3],
                signal: SignalKind::Ppr,
            });
        }
        timings.ppr_ms = leg.elapsed().as_secs_f64() * 1000.0;
    }

    tx.commit().await?;

    // ── fuse ────────────────────────────────────────────────────────────────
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

    let fused = rrf_fuse(&rankings, params.rrf_k);
    if fused.is_empty() {
        timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
        return Ok((Vec::new(), timings));
    }

    // ── hydrate ─────────────────────────────────────────────────────────────
    // Ask for a few extra rows: PPR can surface a kind that the caller filtered
    // out of the other lists, and we drop those after hydration.
    let want = (top_k.saturating_mul(3)).max(top_k + 10);
    let ids: Vec<String> = fused.iter().take(want).map(|h| h.id.clone()).collect();

    let sql = "SELECT mem_id, project, source_kind, path, symbol, line_start, line_end, \
         raw_content, folded_summary, content_sha256, embedding, priority, created_at \
         FROM memory_blocks WHERE mem_id = ANY($1)";
    let leg = Instant::now();
    let blocks = sqlx::query_as::<_, MemoryBlock>(sql)
        .bind(&ids)
        .fetch_all(pool)
        .await?;
    timings.hydrate_ms = leg.elapsed().as_secs_f64() * 1000.0;
    let by_id: HashMap<String, MemoryBlock> =
        blocks.into_iter().map(|b| (b.mem_id.clone(), b)).collect();

    let mut signals_by_id: HashMap<String, Signals> = HashMap::new();
    for list in &lists {
        for c in &list.candidates {
            let sig = signals_by_id.entry(c.mem_id.clone()).or_default();
            list.signal.set(sig, c.score);
        }
    }

    let mut hits = Vec::with_capacity(top_k);
    for hit in fused {
        if hits.len() >= top_k {
            break;
        }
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
        let mut signals = signals_by_id.remove(&hit.id).unwrap_or_default();
        signals.rrf = hit.score;

        hits.push(SearchHit {
            mem_id: block.mem_id.clone(),
            project: block.project.clone(),
            source_kind: block.source_kind.clone(),
            path: block.path.clone(),
            symbol: block.symbol.clone(),
            line_start: block.line_start,
            line_end: block.line_end,
            folded_summary: block.folded_summary.clone(),
            excerpt: make_excerpt(block, 700),
            priority: block.priority,
            score: hit.score,
            signals,
        });
    }

    timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok((hits, timings))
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

fn make_excerpt(block: &MemoryBlock, max_chars: usize) -> String {
    // Prefer the real content: a filename-shaped summary tells the caller
    // nothing about the match, while a bounded snippet of the block does.
    let source = if block.raw_content.trim().is_empty() {
        &block.folded_summary
    } else {
        &block.raw_content
    };
    let mut out = String::with_capacity(max_chars.min(source.len()));
    for line in source.lines() {
        if out.len() >= max_chars {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }
    if out.chars().count() > max_chars {
        let mut cut = max_chars;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::escape_like_prefix;

    #[test]
    fn like_prefix_escapes_wildcards_and_backslashes() {
        assert_eq!(
            escape_like_prefix("crates/100%_done\\x"),
            "crates/100\\%\\_done\\\\x"
        );
        assert_eq!(escape_like_prefix("src/lib.rs"), "src/lib.rs");
    }
}
