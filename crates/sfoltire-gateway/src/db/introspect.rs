//! Read-only introspection used by the HTTP API and the embedded UI.
//!
//! Everything here is a plain `SELECT`: no temporary tables, no writes. That is
//! what lets `POST /v1/diagnostics` exercise the live database alongside the
//! embedder and the upstream without side effects.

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
    pub blocks: i64,
    pub embeddings: i64,
    pub edges: i64,
    pub truth_facts: i64,
}

/// Distinct project names with per-project counters.
pub async fn list_projects(pool: &PgPool) -> Result<Vec<ProjectSummary>, GatewayError> {
    let rows = sqlx::query_as::<_, ProjectSummary>(
        r#"
        SELECT names.project,
               COALESCE(m.blocks, 0)::bigint      AS blocks,
               COALESCE(m.embeddings, 0)::bigint  AS embeddings,
               COALESCE(e.edges, 0)::bigint       AS edges,
               COALESCE(t.truth_facts, 0)::bigint AS truth_facts
        FROM (
            SELECT project FROM memory_blocks
            UNION
            SELECT project FROM sessions
            UNION
            SELECT project FROM truth_facts
            UNION
            SELECT project FROM indexed_files
        ) AS names(project)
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
    pub folded_count: i64,
    pub saved_chars: i64,
}

/// Recent sessions, newest activity first, with telemetry rolled up from
/// `messages`. `saved_chars` prefers the exact figure written by current
/// versions (`saved_chars` in each folded record) and falls back to
/// `original_chars` for rows persisted by older builds.
pub async fn list_sessions(
    pool: &PgPool,
    project: Option<&str>,
    limit: i64,
) -> Result<Vec<SessionSummary>, GatewayError> {
    let rows = sqlx::query_as::<_, SessionSummary>(
        r#"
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
               AVG(m.tok_s)::float8   AS avg_tok_s,
               COALESCE(SUM(
                   CASE WHEN jsonb_typeof(m.folded_blocks) = 'array'
                        THEN jsonb_array_length(m.folded_blocks)
                        ELSE 0 END
               ), 0)::bigint AS folded_count,
               COALESCE(SUM(
                   COALESCE((
                       SELECT SUM(COALESCE(
                                  (elem->>'saved_chars')::bigint,
                                  (elem->>'original_chars')::bigint,
                                  0))
                       FROM jsonb_array_elements(
                           CASE WHEN jsonb_typeof(m.folded_blocks) = 'array'
                                THEN m.folded_blocks
                                ELSE '[]'::jsonb END
                       ) AS elem
                   ), 0)
               ), 0)::bigint AS saved_chars
        FROM sessions s
        LEFT JOIN messages m ON m.session_id = s.id
        WHERE ($1::text IS NULL OR s.project = $1)
        GROUP BY s.id
        ORDER BY last_activity DESC, s.id
        LIMIT $2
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
