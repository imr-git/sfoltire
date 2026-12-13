//! Read-only introspection used by the HTTP API and the embedded UI.
//!
//! Everything here is a plain `SELECT`: no temporary tables, no writes. That is
//! what lets `POST /v1/diagnostics` and `GET /v1/activity` exercise the live
//! database alongside the embedder and the upstream without side effects.

use chrono::{DateTime, Utc};
use pgvector::HalfVector;
use serde::Serialize;
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::db::models::TruthFact;
use crate::error::GatewayError;

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct ProjectSummary {
    pub project: String,
    pub title: String,
    pub description: String,
    pub source_kind: String,
    pub root_path: String,
    pub updated_at: Option<DateTime<Utc>>,
    pub blocks: i64,
    pub embeddings: i64,
    pub edges: i64,
    pub truth_facts: i64,
    pub sessions: i64,
}

/// Distinct project names with metadata and per-project counters.
pub async fn list_projects(pool: &PgPool) -> Result<Vec<ProjectSummary>, GatewayError> {
    let rows = sqlx::query_as::<_, ProjectSummary>(
        r#"
        SELECT names.project,
               COALESCE(p.title, names.project)    AS title,
               COALESCE(p.description, '')         AS description,
               COALESCE(p.source_kind, 'mixed')    AS source_kind,
               COALESCE(p.root_path, '')           AS root_path,
               p.updated_at                        AS updated_at,
               COALESCE(m.blocks, 0)::bigint       AS blocks,
               COALESCE(m.embeddings, 0)::bigint   AS embeddings,
               COALESCE(e.edges, 0)::bigint        AS edges,
               COALESCE(t.truth_facts, 0)::bigint  AS truth_facts,
               COALESCE(s.sessions, 0)::bigint     AS sessions
        FROM (
            SELECT project FROM projects
            UNION
            SELECT project FROM memory_blocks
            UNION
            SELECT project FROM sessions
            UNION
            SELECT project FROM truth_facts
            UNION
            SELECT project FROM indexed_files
        ) AS names(project)
        LEFT JOIN projects AS p ON p.project = names.project
        LEFT JOIN (
            SELECT project,
                   COUNT(*) AS blocks,
                   COUNT(*) FILTER (WHERE embedding IS NOT NULL) AS embeddings
            FROM memory_blocks
            GROUP BY project
        ) AS m ON m.project = names.project
        LEFT JOIN (
            SELECT project, COUNT(*) AS edges FROM code_edges GROUP BY project
        ) AS e ON e.project = names.project
        LEFT JOIN (
            SELECT project, COUNT(*) AS truth_facts FROM truth_facts GROUP BY project
        ) AS t ON t.project = names.project
        LEFT JOIN (
            SELECT project, COUNT(*) AS sessions FROM sessions GROUP BY project
        ) AS s ON s.project = names.project
        ORDER BY names.project
        "#,
    )
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct SessionSummary {
    pub id: Uuid,
    pub project: String,
    pub model: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_activity: DateTime<Utc>,
    pub message_count: i64,
    pub total_prompt_tokens: i64,
    pub total_cached_tokens: i64,
    pub cache_hit_pct: f64,
    pub avg_ttft_ms: Option<f64>,
    pub avg_tok_s: Option<f64>,
    /// Unique `mem_id` blocks folded in this session (deduplicated across turns).
    pub folded_count: i64,
    /// Unique characters saved across distinct `mem_id` blocks in this session.
    pub saved_chars: i64,
    /// Unique original characters across distinct `mem_id` blocks in this session.
    pub original_chars: i64,
    /// Cumulative characters omitted across all HTTP turns of this session.
    pub cumulative_saved_chars: i64,
    /// Block-level compression percentage (`100 * saved_chars / original_chars`).
    pub block_saved_pct: f64,
    /// Effective prompt-token reduction percentage across the session's turns.
    pub saved_pct: f64,
}

/// Recent sessions, newest activity first, with deduplicated per-`mem_id`
/// folding metrics (`folded_count`, `saved_chars`, `block_saved_pct`) alongside
/// multi-turn prefill reduction (`cumulative_saved_chars`, `saved_pct`).
pub async fn list_sessions(
    pool: &PgPool,
    project: Option<&str>,
    limit: i64,
) -> Result<Vec<SessionSummary>, GatewayError> {
    let rows = sqlx::query_as::<_, SessionSummary>(
        r#"
        WITH target_sessions AS (
            SELECT s.id,
                   s.project,
                   s.model,
                   s.created_at,
                   s.updated_at,
                   GREATEST(s.updated_at, COALESCE(MAX(m.created_at), s.updated_at))
                       AS last_activity,
                   COUNT(m.id)::bigint AS message_count,
                   COALESCE(SUM(m.prompt_tokens), 0)::bigint AS total_prompt_tokens,
                   COALESCE(SUM(m.cached_tokens), 0)::bigint AS total_cached_tokens,
                   COALESCE(
                       100.0 * SUM(m.cached_tokens) / NULLIF(SUM(m.prompt_tokens), 0),
                       0
                   )::float8 AS cache_hit_pct,
                   AVG(m.ttft_ms)::float8 AS avg_ttft_ms,
                   AVG(m.tok_s)::float8   AS avg_tok_s
            FROM sessions s
            LEFT JOIN messages m ON m.session_id = s.id
            WHERE ($1::text IS NULL OR s.project = $1)
            GROUP BY s.id
            ORDER BY last_activity DESC, s.id
            LIMIT $2
        ),
        fold_elems AS (
            SELECT m.session_id,
                   COALESCE(elem->>'mem_id', m.id::text) AS mem_id,
                   COALESCE(
                       (elem->>'saved_chars')::bigint,
                       (elem->>'original_chars')::bigint,
                       0
                   ) AS saved_c,
                   COALESCE(
                       (elem->>'original_chars')::bigint,
                       (elem->>'saved_chars')::bigint,
                       0
                   ) AS orig_c
            FROM messages m
            JOIN target_sessions ts ON ts.id = m.session_id
            CROSS JOIN LATERAL jsonb_array_elements(
                CASE WHEN jsonb_typeof(m.folded_blocks) = 'array'
                     THEN m.folded_blocks
                     ELSE '[]'::jsonb END
            ) AS elem
        ),
        cum_folds AS (
            SELECT session_id,
                   COALESCE(SUM(saved_c), 0)::bigint AS cumulative_saved_chars
            FROM fold_elems
            GROUP BY session_id
        ),
        dedup_per_mem AS (
            SELECT session_id,
                   mem_id,
                   MAX(saved_c)::bigint AS max_saved,
                   MAX(orig_c)::bigint  AS max_orig
            FROM fold_elems
            GROUP BY session_id, mem_id
        ),
        unique_folds AS (
            SELECT session_id,
                   COUNT(*)::bigint AS folded_count,
                   COALESCE(SUM(max_saved), 0)::bigint AS saved_chars,
                   COALESCE(SUM(max_orig), 0)::bigint  AS original_chars
            FROM dedup_per_mem
            GROUP BY session_id
        )
        SELECT ts.id,
               ts.project,
               ts.model,
               ts.created_at,
               ts.updated_at,
               ts.last_activity,
               ts.message_count,
               ts.total_prompt_tokens,
               ts.total_cached_tokens,
               ts.cache_hit_pct,
               ts.avg_ttft_ms,
               ts.avg_tok_s,
               COALESCE(uf.folded_count, 0)::bigint AS folded_count,
               COALESCE(uf.saved_chars, 0)::bigint AS saved_chars,
               COALESCE(uf.original_chars, 0)::bigint AS original_chars,
               COALESCE(cf.cumulative_saved_chars, 0)::bigint AS cumulative_saved_chars,
               COALESCE(
                   100.0 * uf.saved_chars::float8 / NULLIF(uf.original_chars::float8, 0.0),
                   0.0
               )::float8 AS block_saved_pct,
               CASE
                   WHEN ts.total_prompt_tokens > 0 AND COALESCE(cf.cumulative_saved_chars, 0) > 0 THEN
                       (100.0 * (cf.cumulative_saved_chars::float8 / 3.5)
                        / NULLIF(ts.total_prompt_tokens::float8 + (cf.cumulative_saved_chars::float8 / 3.5), 0.0))::float8
                   ELSE
                       COALESCE(
                           100.0 * uf.saved_chars::float8 / NULLIF(uf.original_chars::float8, 0.0),
                           0.0
                       )::float8
               END AS saved_pct
        FROM target_sessions ts
        LEFT JOIN unique_folds uf ON uf.session_id = ts.id
        LEFT JOIN cum_folds cf ON cf.session_id = ts.id
        ORDER BY ts.last_activity DESC, ts.id
        "#,
    )
    .bind(project)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct BlockSummary {
    pub mem_id: String,
    pub source_kind: String,
    pub path: String,
    pub symbol: String,
    pub line_start: i32,
    pub line_end: i32,
    pub folded_summary: String,
    pub char_len: i64,
    pub has_embedding: bool,
    pub embedding_dim: Option<i16>,
    pub priority: f32,
    pub created_at: DateTime<Utc>,
}

/// Recent memory block metadata, without the (potentially large) body.
pub async fn list_blocks(
    pool: &PgPool,
    project: &str,
    kind: Option<&str>,
    limit: i64,
) -> Result<Vec<BlockSummary>, GatewayError> {
    let rows = sqlx::query_as::<_, BlockSummary>(
        r#"
        SELECT mem_id, source_kind, path, symbol, line_start, line_end,
               folded_summary, char_length(raw_content)::bigint AS char_len,
               (embedding IS NOT NULL) AS has_embedding,
               embedding_dim,
               priority, created_at
        FROM memory_blocks
        WHERE project = $1
          AND ($2::text IS NULL OR source_kind = $2)
        ORDER BY created_at DESC, mem_id
        LIMIT $3
        "#,
    )
    .bind(project)
    .bind(kind)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Full truth ledger, optionally narrowed by subject and/or status.
pub async fn list_truth(
    pool: &PgPool,
    project: &str,
    subject: Option<&str>,
    statuses: Option<&[String]>,
    limit: i64,
) -> Result<Vec<TruthFact>, GatewayError> {
    let rows = sqlx::query_as::<_, TruthFact>(
        r#"
        SELECT id, project, subject, predicate, value_json, truth_status,
               supersedes_id, depends_on_paths, evidence_type, evidence_ref,
               author_agent, author_model, session_id, confidence,
               valid_from, invalidated_at, created_at
        FROM truth_facts
        WHERE project = $1
          AND ($2::text IS NULL OR subject = $2)
          AND ($3::text[] IS NULL OR truth_status = ANY($3))
        ORDER BY created_at DESC, id DESC
        LIMIT $4
        "#,
    )
    .bind(project)
    .bind(subject)
    .bind(statuses)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

pub async fn pending_embeddings(pool: &PgPool, project: &str) -> Result<i64, GatewayError> {
    let count = sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM memory_blocks WHERE project = $1 AND embedding IS NULL",
    )
    .bind(project)
    .fetch_one(pool)
    .await?;
    Ok(count)
}

pub async fn pending_embeddings_global(pool: &PgPool) -> Result<i64, GatewayError> {
    let count =
        sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM memory_blocks WHERE embedding IS NULL")
            .fetch_one(pool)
            .await?;
    Ok(count)
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct ProjectEmbeddingQueue {
    pub project: String,
    pub total_blocks: i64,
    pub embedded_blocks: i64,
    pub pending_blocks: i64,
    pub native_1024_blocks: i64,
    pub legacy_dim_blocks: i64,
}

pub async fn embedding_queues_by_project(
    pool: &PgPool,
) -> Result<Vec<ProjectEmbeddingQueue>, GatewayError> {
    let rows = sqlx::query_as::<_, ProjectEmbeddingQueue>(
        r#"
        SELECT project,
               COUNT(*)::bigint AS total_blocks,
               COUNT(*) FILTER (WHERE embedding IS NOT NULL)::bigint AS embedded_blocks,
               COUNT(*) FILTER (WHERE embedding IS NULL)::bigint AS pending_blocks,
               COUNT(*) FILTER (WHERE embedding IS NOT NULL AND COALESCE(embedding_dim, 512) >= 1024)::bigint
                   AS native_1024_blocks,
               COUNT(*) FILTER (WHERE embedding IS NOT NULL AND COALESCE(embedding_dim, 512) < 1024)::bigint
                   AS legacy_dim_blocks
        FROM memory_blocks
        GROUP BY project
        ORDER BY pending_blocks DESC, total_blocks DESC, project ASC
        "#,
    )
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

#[derive(Debug, Clone, Default, Serialize, FromRow)]
pub struct DbLiveActivity {
    pub messages_last_60s: i64,
    pub blocks_last_60s: i64,
    pub facts_last_60s: i64,
    pub active_pg_queries: i64,
    pub total_pg_connections: i64,
    pub last_write_at: Option<DateTime<Utc>>,
    pub last_write_project: Option<String>,
    pub last_write_agent: Option<String>,
}

/// Detect cross-process writes (`sfoltire mcp` in Pi/OpenCode/Hermes, CLI
/// `sfoltire index`, or external ingestion scripts) in the last 60 seconds.
pub async fn cross_process_db_activity(pool: &PgPool) -> Result<DbLiveActivity, GatewayError> {
    let row = sqlx::query_as::<_, DbLiveActivity>(
        r#"
        WITH recent_msg AS (
            SELECT m.created_at AS at, s.project AS project, ''::text AS agent
            FROM messages m
            JOIN sessions s ON s.id = m.session_id
            WHERE m.created_at >= now() - interval '60 seconds'
        ),
        recent_blk AS (
            SELECT created_at AS at, project, ''::text AS agent
            FROM memory_blocks
            WHERE created_at >= now() - interval '60 seconds'
        ),
        recent_fct AS (
            SELECT created_at AS at, project, COALESCE(author_agent, '') AS agent
            FROM truth_facts
            WHERE created_at >= now() - interval '60 seconds'
        ),
        all_recent AS (
            SELECT at, project, agent FROM recent_msg
            UNION ALL
            SELECT at, project, agent FROM recent_blk
            UNION ALL
            SELECT at, project, agent FROM recent_fct
        ),
        latest AS (
            SELECT at, project, NULLIF(agent, '') AS agent
            FROM all_recent
            ORDER BY at DESC
            LIMIT 1
        )
        SELECT (SELECT COUNT(*)::bigint FROM recent_msg) AS messages_last_60s,
               (SELECT COUNT(*)::bigint FROM recent_blk) AS blocks_last_60s,
               (SELECT COUNT(*)::bigint FROM recent_fct) AS facts_last_60s,
               (SELECT COUNT(*)::bigint FROM pg_stat_activity
                WHERE datname = current_database()
                  AND state = 'active'
                  AND pid <> pg_backend_pid()
                  AND query NOT LIKE '%pg_stat_activity%'
                  AND query NOT LIKE '%pg_database_size%'
                  AND query NOT LIKE '%embedding_dim%'
                  AND query NOT LIKE '%embedding IS NULL%') AS active_pg_queries,
               (SELECT COUNT(*)::bigint FROM pg_stat_activity
                WHERE datname = current_database()) AS total_pg_connections,
               (SELECT at FROM latest) AS last_write_at,
               (SELECT project FROM latest) AS last_write_project,
               (SELECT agent FROM latest) AS last_write_agent
        "#,
    )
    .fetch_one(pool)
    .await?;
    Ok(row)
}

pub async fn db_size_bytes(pool: &PgPool) -> Result<i64, GatewayError> {
    let size = sqlx::query_scalar::<_, i64>("SELECT pg_database_size(current_database())")
        .fetch_one(pool)
        .await?;
    Ok(size)
}

pub async fn server_version(pool: &PgPool) -> Result<String, GatewayError> {
    let version = sqlx::query_scalar::<_, String>("SELECT current_setting('server_version')::text")
        .fetch_one(pool)
        .await?;
    Ok(version)
}

pub async fn pgvector_version(pool: &PgPool) -> Result<Option<String>, GatewayError> {
    let version = sqlx::query_scalar::<_, String>(
        "SELECT extversion::text FROM pg_extension WHERE extname = 'vector'",
    )
    .fetch_optional(pool)
    .await?;
    Ok(version)
}

/// Non-destructive HNSW probe: read-only nearest-neighbour scan over whichever
/// rows happen to carry an embedding. Returns how many rows the index produced.
pub async fn hnsw_probe(
    pool: &PgPool,
    project: &str,
    probe: &HalfVector,
    k: i64,
) -> Result<i64, GatewayError> {
    let rows = sqlx::query_scalar::<_, i64>(
        r#"
        SELECT COUNT(*) FROM (
            SELECT mem_id
            FROM memory_blocks
            WHERE project = $1 AND embedding IS NOT NULL
            ORDER BY embedding <=> $2::halfvec
            LIMIT $3
        ) AS neighbours
        "#,
    )
    .bind(project)
    .bind(probe)
    .bind(k)
    .fetch_one(pool)
    .await?;
    Ok(rows)
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct EdgeKindCount {
    pub edge_kind: String,
    pub count: i64,
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct GraphHubNode {
    pub mem_id: String,
    pub source_kind: String,
    pub path: String,
    pub symbol: String,
    pub degree: i64,
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct GraphSampleEdge {
    pub src_mem_id: String,
    pub src_label: String,
    pub edge_kind: String,
    pub dst_mem_id: String,
    pub dst_label: String,
    pub weight: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectGraphOverview {
    pub project: String,
    pub total_edges: i64,
    pub by_kind: Vec<EdgeKindCount>,
    pub top_nodes: Vec<GraphHubNode>,
    pub sample_edges: Vec<GraphSampleEdge>,
}

/// Inspect a project's `code_edges` topology (AST call/import/define edges +
/// document/chat `doc_*` narrative & cross-reference edges).
pub async fn project_graph_overview(
    pool: &PgPool,
    project: &str,
) -> Result<ProjectGraphOverview, GatewayError> {
    let by_kind = sqlx::query_as::<_, EdgeKindCount>(
        r#"
        SELECT edge_kind, COUNT(*)::bigint AS count
        FROM code_edges
        WHERE ($1 = '*' OR project = $1)
        GROUP BY edge_kind
        ORDER BY count DESC, edge_kind ASC
        "#,
    )
    .bind(project)
    .fetch_all(pool)
    .await?;

    let total_edges: i64 = by_kind.iter().map(|r| r.count).sum();

    let top_nodes = sqlx::query_as::<_, GraphHubNode>(
        r#"
        WITH deg AS (
            SELECT mem_id, COUNT(*)::bigint AS degree
            FROM (
                SELECT src_mem_id AS mem_id FROM code_edges WHERE ($1 = '*' OR project = $1)
                UNION ALL
                SELECT dst_mem_id AS mem_id FROM code_edges WHERE ($1 = '*' OR project = $1)
            ) u
            GROUP BY mem_id
            ORDER BY degree DESC, mem_id ASC
            LIMIT 25
        )
        SELECT d.mem_id,
               COALESCE(mb.source_kind, '') AS source_kind,
               COALESCE(mb.path, '') AS path,
               COALESCE(mb.symbol, '') AS symbol,
               d.degree
        FROM deg d
        LEFT JOIN memory_blocks mb ON mb.mem_id = d.mem_id
        ORDER BY d.degree DESC, d.mem_id ASC
        "#,
    )
    .bind(project)
    .fetch_all(pool)
    .await?;

    let sample_edges = sqlx::query_as::<_, GraphSampleEdge>(
        r#"
        SELECT e.src_mem_id,
               COALESCE(
                   NULLIF(CASE WHEN s.symbol <> '' THEN s.path || '::' || s.symbol ELSE s.path END, ''),
                   left(e.src_mem_id, 14)
               ) AS src_label,
               e.edge_kind,
               e.dst_mem_id,
               COALESCE(
                   NULLIF(CASE WHEN d.symbol <> '' THEN d.path || '::' || d.symbol ELSE d.path END, ''),
                   left(e.dst_mem_id, 14)
               ) AS dst_label,
               e.weight
        FROM code_edges e
        LEFT JOIN memory_blocks s ON s.mem_id = e.src_mem_id
        LEFT JOIN memory_blocks d ON d.mem_id = e.dst_mem_id
        WHERE ($1 = '*' OR e.project = $1)
        ORDER BY e.weight DESC, e.edge_kind ASC, e.src_mem_id ASC
        LIMIT 50
        "#,
    )
    .bind(project)
    .fetch_all(pool)
    .await?;

    Ok(ProjectGraphOverview {
        project: project.to_string(),
        total_edges,
        by_kind,
        top_nodes,
        sample_edges,
    })
}
