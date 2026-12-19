//! Synthetic retrieval benchmark.
//!
//! `sfoltire-gateway bench` fills a dedicated project namespace with random code-like
//! blocks (and deterministic pseudo-embeddings, so the CPU embedder is not on the
//! critical path) and measures each retrieval leg independently plus the fused
//! query. Reporting P50/P95 instead of a single timing avoids the classic
//! "first query includes index warm-up" lie.

use std::collections::BTreeMap;
use std::time::Instant;

use pgvector::HalfVector;
use serde::Serialize;
use sqlx::PgPool;

use sfoltire_core::FoldedBlock;

use crate::db::models::NewMemoryBlock;
use crate::db::search::{hybrid_search, SearchParams};
use crate::db::store;
use crate::error::GatewayError;
use crate::Gateway;

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub project: String,
    pub rows: usize,
    pub iterations: usize,
    pub top_k: usize,
    pub keep_data: bool,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            project: "bench".to_string(),
            rows: 5_000,
            iterations: 50,
            top_k: 10,
            keep_data: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Latency {
    pub samples: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub project: String,
    pub rows: usize,
    pub edges: usize,
    pub iterations: usize,
    pub top_k: usize,
    pub embedding_dim: usize,
    pub leg_latency: BTreeMap<String, Latency>,
}

pub async fn run(gateway: &Gateway, opts: &BenchOptions) -> Result<BenchReport, GatewayError> {
    let pool = &gateway.pool;
    let project = &opts.project;
    let rows = opts.rows.clamp(100, 200_000);
    let iterations = opts.iterations.clamp(5, 500);
    let top_k = opts.top_k.clamp(1, 100);

    store::clear_project(pool, project).await?;
    // Without this the scan reads the previous run's dead tuples: the heap
    // doubles in size while the live row count stays flat, and the measured
    // legs (which scan or bitmap-scan the heap) report a false slowdown.
    sqlx::query("VACUUM (ANALYZE) memory_blocks")
        .execute(pool)
        .await?;

    let mut rng = XorShift::new(0xC0FF_EE12_3456_789A ^ rows as u64);
    let paths: Vec<String> = (0..40)
        .map(|i| format!("crates/mod{}/src/file_{i}.rs", i % 7))
        .collect();
    let kinds = ["read", "bash", "think", "prose", "tool", "folded"];

    let mut blocks: Vec<NewMemoryBlock> = Vec::with_capacity(rows);
    for i in 0..rows {
        let path = &paths[i % paths.len()];
        let body = synthetic_body(&mut rng, 12 + (i % 20));
        let mem_id = FoldedBlock::mem_id_for_salted(&body, project);
        let kind = kinds[i % kinds.len()];
        blocks.push(NewMemoryBlock {
            mem_id,
            project: project.clone(),
            source_kind: kind.to_string(),
            path: path.clone(),
            symbol: format!("item_{}", i % 500),
            line_start: (i % 900) as i32 + 1,
            line_end: (i % 900) as i32 + 25,
            raw_content: body.clone(),
            folded_summary: format!("{kind} block {i}"),
            content_sha256: hex::decode(FoldedBlock::content_hash(&body)).unwrap_or_default(),
            embedding: Some(random_halfvec(&mut rng, gateway.config().embed_dim)),
            priority: 0.5,
            session_id: None,
        });
    }
    for chunk in blocks.chunks(400) {
        store::upsert_memory_blocks(pool, chunk).await?;
    }

    // A sparse graph over the first 1/4 of the rows keeps PPR realistic without
    // making the power iteration quadratic.
    let graph_nodes: Vec<&str> = blocks
        .iter()
        .take(rows / 4)
        .map(|b| b.mem_id.as_str())
        .collect();
    // Edge kind is part of the uniqueness key: two out-edges from the same node
    // can land on the same destination, and calling them both `call` would make
    // the upsert touch a row twice in one statement.
    let mut edges = Vec::new();
    for i in 0..graph_nodes.len() {
        let src = graph_nodes[i];
        let dst = graph_nodes[(i * 7 + 3) % graph_nodes.len()];
        edges.push((src.to_string(), dst.to_string(), "call", 1.0f32));
        let dst = graph_nodes[(i * 13 + 11) % graph_nodes.len()];
        edges.push((src.to_string(), dst.to_string(), "import", 1.5f32));
    }
    for chunk in edges.chunks(500) {
        store::insert_edges(
            pool,
            &chunk
                .iter()
                .map(|(s, d, kind, w)| crate::db::models::NewCodeEdge {
                    project: project.clone(),
                    src_mem_id: s.clone(),
                    dst_mem_id: d.clone(),
                    edge_kind: (*kind).to_string(),
                    weight: *w,
                })
                .collect::<Vec<_>>(),
        )
        .await?;
    }

    let query_text = "embedding index refresh handler";
    let query_vec = random_halfvec(&mut rng, gateway.config().embed_dim);

    let mut leg_latency = BTreeMap::new();
    leg_latency.insert(
        "fts".to_string(),
        measure(iterations, || async {
            fts_query(pool, project, query_text, top_k as i64).await
        })
        .await?,
    );
    leg_latency.insert(
        "trigram".to_string(),
        measure(iterations, || async {
            trgm_query(pool, project, query_text, top_k as i64).await
        })
        .await?,
    );
    leg_latency.insert(
        "vector_hnsw".to_string(),
        measure(iterations, || async {
            vector_query(pool, project, &query_vec, None, top_k as i64).await
        })
        .await?,
    );
    leg_latency.insert(
        "vector_hnsw_filtered".to_string(),
        measure(iterations, || async {
            vector_query(pool, project, &query_vec, Some("read"), top_k as i64).await
        })
        .await?,
    );
    leg_latency.insert(
        "hybrid_4way".to_string(),
        measure(iterations, || async {
            let params = SearchParams {
                project: project.clone(),
                query: query_text.to_string(),
                top_k,
                candidate_limit: gateway.config().candidate_limit.max(top_k * 10),
                source_kinds: None,
                path_prefix: None,
                weights: gateway.config().weights,
                rrf_k: gateway.config().rrf_k,
                hnsw_ef_search: gateway.config().hnsw_ef_search,
                trgm_threshold: gateway.config().trgm_threshold,
                include_ppr: true,
                exclude_session_folds: crate::db::search::DEFAULT_EXCLUDE_SESSION_FOLDS,
                csls_lambda: gateway.config().csls_lambda,
                use_selroute: true,
                ..SearchParams::default()
            };
            hybrid_search(pool, &params, Some(&query_vec))
                .await
                .map(|h| h.len())
        })
        .await?,
    );

    let edge_count = store::count_edges(pool, project).await? as usize;

    if !opts.keep_data {
        store::clear_project(pool, project).await?;
        // Without this the scan reads the previous run's dead tuples: the heap
        // doubles in size while the live row count stays flat, and the measured
        // legs (which scan or bitmap-scan the heap) report a false slowdown.
        sqlx::query("VACUUM (ANALYZE) memory_blocks")
            .execute(pool)
            .await?;
    }

    Ok(BenchReport {
        project: project.clone(),
        rows,
        edges: edge_count,
        iterations,
        top_k,
        embedding_dim: gateway.config().embed_dim,
        leg_latency,
    })
}

async fn measure<F, Fut>(iterations: usize, mut op: F) -> Result<Latency, GatewayError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<usize, GatewayError>>,
{
    // Warm-up: first call pays for plan cache + index pages.
    op().await?;
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        op().await?;
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(latency(samples))
}

fn latency(mut samples: Vec<f64>) -> Latency {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    let pick = |p: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        let idx = ((n - 1) as f64 * p).round() as usize;
        samples[idx.min(n - 1)]
    };
    let mean = samples.iter().sum::<f64>() / n.max(1) as f64;
    Latency {
        samples: n,
        mean_ms: round3(mean),
        p50_ms: round3(pick(0.50)),
        p95_ms: round3(pick(0.95)),
        min_ms: round3(samples.first().copied().unwrap_or(0.0)),
        max_ms: round3(samples.last().copied().unwrap_or(0.0)),
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

async fn fts_query(
    pool: &PgPool,
    project: &str,
    query: &str,
    limit: i64,
) -> Result<usize, GatewayError> {
    let rows = sqlx::query_scalar::<_, String>(
        r#"
        SELECT mem_id FROM memory_blocks
        WHERE project = $1
          AND (
                fts @@ plainto_tsquery('english', $2)
             OR fts_simple @@ plainto_tsquery('simple', $2)
          )
        ORDER BY GREATEST(
            COALESCE(ts_rank_cd(fts, plainto_tsquery('english', $2)), 0.0),
            COALESCE(ts_rank_cd(fts_simple, plainto_tsquery('simple', $2)), 0.0)
        ) DESC
        LIMIT $3
        "#,
    )
    .bind(project)
    .bind(query)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows.len())
}

async fn trgm_query(
    pool: &PgPool,
    project: &str,
    query: &str,
    limit: i64,
) -> Result<usize, GatewayError> {
    let mut tx = pool.begin().await?;
    sqlx::query("SET LOCAL pg_trgm.similarity_threshold = 0.15")
        .execute(&mut *tx)
        .await?;
    sqlx::query("SET LOCAL plan_cache_mode = force_custom_plan")
        .execute(&mut *tx)
        .await?;
    sqlx::query("SET LOCAL random_page_cost = 1.1")
        .execute(&mut *tx)
        .await?;
    let rows = sqlx::query_scalar::<_, String>(
        r#"
        SELECT mem_id FROM memory_blocks
        WHERE project = $1
          AND (path % $2 OR symbol % $2)
        ORDER BY GREATEST(similarity(path, $2), similarity(symbol, $2)) DESC
        LIMIT $3
        "#,
    )
    .bind(project)
    .bind(query)
    .bind(limit)
    .fetch_all(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(rows.len())
}

async fn vector_query(
    pool: &PgPool,
    project: &str,
    query: &HalfVector,
    kind: Option<&str>,
    limit: i64,
) -> Result<usize, GatewayError> {
    let mut tx = pool.begin().await?;
    sqlx::query("SET LOCAL hnsw.iterative_scan = relaxed_order")
        .execute(&mut *tx)
        .await?;
    let rows = sqlx::query_scalar::<_, String>(
        r#"
        SELECT mem_id FROM memory_blocks
        WHERE project = $1
          AND embedding IS NOT NULL
          AND ($3::text IS NULL OR source_kind = $3)
        ORDER BY embedding <=> $2::halfvec
        LIMIT $4
        "#,
    )
    .bind(project)
    .bind(query)
    .bind(kind)
    .bind(limit)
    .fetch_all(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(rows.len())
}

// ── deterministic pseudo-random data ───────────────────────────────────────

struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn f32_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn random_halfvec(rng: &mut XorShift, dim: usize) -> HalfVector {
    let values: Vec<f32> = (0..dim.max(1))
        .map(|_| rng.f32_unit() * 2.0 - 1.0)
        .collect();
    crate::embed::to_storage_halfvec(&values).0
}

const WORDS: &[&str] = &[
    "embedding",
    "index",
    "refresh",
    "handler",
    "vector",
    "query",
    "memory",
    "block",
    "session",
    "truth",
    "fact",
    "project",
    "gateway",
    "proxy",
    "stream",
    "token",
    "context",
    "prune",
    "fold",
    "deloop",
    "graph",
    "pagerank",
    "fusion",
    "rank",
    "sql",
    "postgres",
    "column",
    "schema",
    "migration",
    "worker",
    "channel",
    "batch",
    "async",
    "await",
    "struct",
    "trait",
    "impl",
    "module",
    "crate",
    "function",
    "returns",
    "error",
    "result",
    "option",
    "vector_dim",
    "payload",
    "request",
    "response",
];

fn synthetic_body(rng: &mut XorShift, lines: usize) -> String {
    let mut out = String::with_capacity(lines * 64);
    for i in 0..lines {
        out.push_str("fn ");
        out.push_str(WORDS[rng.below(WORDS.len())]);
        out.push('_');
        out.push_str(WORDS[rng.below(WORDS.len())]);
        out.push_str("() { // ");
        for _ in 0..4 {
            out.push_str(WORDS[rng.below(WORDS.len())]);
            out.push(' ');
        }
        out.push_str(&format!("line {i}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_percentiles_are_sane() {
        let report = latency(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(report.samples, 5);
        assert_eq!(report.p50_ms, 3.0);
        assert_eq!(report.p95_ms, 5.0);
        assert_eq!(report.min_ms, 1.0);
        assert_eq!(report.max_ms, 5.0);
    }

    #[test]
    fn synthetic_bodies_are_deterministic() {
        let mut a = XorShift::new(7);
        let mut b = XorShift::new(7);
        assert_eq!(synthetic_body(&mut a, 3), synthetic_body(&mut b, 3));
    }
}
