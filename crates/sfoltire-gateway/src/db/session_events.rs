//! Session event ledger (`migrations/006_session_events.sql`) for:
//! - Best-effort write-time telemetry across proxy turns and MCP calls
//!   (`tool_call`, `tool_error`, `file_edit`, `fact_conflict`, `mcp_search`,
//!   `mcp_recall`, `fold`)
//! - Deterministic O(1) session doom-loop detection (`>= 3` `tool_error`
//!   events with identical `(tool_name, target_ref, error_sig)`)
//! - Exact event counting (`count_exact` `mode = "events"`) and soft page-fault
//!   tracking (`mcp_recall` with `block_id`).

use sqlx::PgPool;
use uuid::Uuid;

use crate::error::GatewayError;

pub const DOOM_LOOP_MIN_REPEATS: i64 = 3;

#[derive(Debug, Clone)]
pub struct NewSessionEvent<'a> {
    pub project: &'a str,
    pub session_id: Option<Uuid>,
    pub turn_idx: Option<i32>,
    pub block_id: &'a str,
    pub event_kind: &'a str,
    pub tool_name: &'a str,
    pub target_ref: &'a str,
    pub error_sig: &'a str,
    pub outcome: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoomLoopMatch {
    pub tool_name: String,
    pub target_ref: String,
    pub error_sig: String,
    pub count: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedPathHistory {
    pub target_ref: String,
    pub latest_block_id: String,
    pub fold_count: i64,
}

/// Return file paths folded by `session_id` within the last 45 minutes so the
/// proxy can detect inter-turn re-read soft page-faults (`Read` on an already
/// folded file), elevate `l_work`, pin the re-read file inline, and emit a
/// loop-breaking pointer to its existing `mem:<id>`.
pub async fn recent_folded_paths(
    pool: &PgPool,
    project: &str,
    session_id: Uuid,
) -> Result<Vec<FoldedPathHistory>, GatewayError> {
    let rows: Vec<(String, String, i64)> = sqlx::query_as(
        r#"
        SELECT target_ref,
               (ARRAY_AGG(block_id ORDER BY event_id DESC))[1] AS latest_block_id,
               COUNT(*)::bigint AS fold_count
        FROM session_events
        WHERE project = $1
          AND session_id = $2
          AND event_kind = 'fold'
          AND target_ref <> ''
          AND block_id <> ''
          AND created_at >= NOW() - INTERVAL '45 minutes'
        GROUP BY target_ref
        ORDER BY MAX(event_id) DESC
        LIMIT 32
        "#,
    )
    .bind(project)
    .bind(session_id)
    .fetch_all(pool)
    .await?;

    Ok(rows
        .into_iter()
        .map(
            |(target_ref, latest_block_id, fold_count)| FoldedPathHistory {
                target_ref,
                latest_block_id,
                fold_count,
            },
        )
        .collect())
}

pub async fn record_event(pool: &PgPool, ev: &NewSessionEvent<'_>) -> Result<i64, GatewayError> {
    let target_ref = sfoltire_core::truncate_chars(ev.target_ref, 512);
    let error_sig = sfoltire_core::truncate_chars(ev.error_sig, 256);
    let outcome = sfoltire_core::truncate_chars(ev.outcome, 512);

    let id = sqlx::query_scalar::<_, i64>(
        r#"
        INSERT INTO session_events
            (project, session_id, turn_idx, block_id, event_kind, tool_name, target_ref, error_sig, outcome)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
        RETURNING event_id
        "#,
    )
    .bind(ev.project)
    .bind(ev.session_id)
    .bind(ev.turn_idx)
    .bind(ev.block_id)
    .bind(ev.event_kind)
    .bind(ev.tool_name)
    .bind(target_ref)
    .bind(error_sig)
    .bind(outcome)
    .fetch_one(pool)
    .await?;
    Ok(id)
}

/// Write-time best-effort event recorder: logs `tracing::warn!` on DB failure
/// and never aborts the calling proxy turn or MCP tool invocation.
pub async fn record_event_best_effort(pool: &PgPool, ev: &NewSessionEvent<'_>) {
    if let Err(e) = record_event(pool, ev).await {
        tracing::warn!(
            error = %e,
            project = ev.project,
            event_kind = ev.event_kind,
            tool_name = ev.tool_name,
            "failed to record session_event (best-effort)"
        );
    }
}

/// Deterministic doom-loop detector: returns the strongest offending
/// `(tool_name, target_ref, error_sig)` tuple when the session has accumulated
/// `>= 3` `tool_error` events with that exact signature.
pub async fn detect_session_doom_loop(
    pool: &PgPool,
    project: &str,
    session_id: Uuid,
) -> Result<Option<DoomLoopMatch>, GatewayError> {
    let row: Option<(String, String, String, i64)> = sqlx::query_as(
        r#"
        SELECT tool_name,
               target_ref,
               error_sig,
               COUNT(*)::bigint AS cnt
        FROM session_events
        WHERE project = $1
          AND session_id = $2
          AND event_kind = 'tool_error'
          AND (tool_name <> '' OR target_ref <> '' OR error_sig <> '')
        GROUP BY tool_name, target_ref, error_sig
        HAVING COUNT(*) >= $3
        ORDER BY cnt DESC, MAX(event_id) DESC
        LIMIT 1
        "#,
    )
    .bind(project)
    .bind(session_id)
    .bind(DOOM_LOOP_MIN_REPEATS)
    .fetch_optional(pool)
    .await?;

    Ok(
        row.map(|(tool_name, target_ref, error_sig, count)| DoomLoopMatch {
            tool_name,
            target_ref,
            error_sig,
            count,
        }),
    )
}

/// Count recent *soft page-fault* events (`event_kind = 'mcp_recall'`) in the
/// last 15 minutes (and strictly after the penultimate `fold` event of this
/// session, when one exists) touching any block folded by this session.
///
/// Matching `block_id = ANY($3)` covers DeLoop blocks whose `memory_blocks.session_id`
/// is `NULL` or belongs to an earlier session.
pub async fn count_recent_soft_page_faults(
    pool: &PgPool,
    project: &str,
    session_id: Uuid,
    session_folded_ids: &[String],
) -> Result<usize, GatewayError> {
    let raw_ids: Vec<String> = session_folded_ids
        .iter()
        .filter_map(|id| {
            if id.starts_with("cot:") || id.starts_with("ndup:") || id.starts_with("ep:") {
                return None;
            }
            let base = id.split('#').next().unwrap_or(id).trim();
            (!base.is_empty()).then(|| base.to_string())
        })
        .collect();

    let count = sqlx::query_scalar::<_, i64>(
        r#"
        WITH fold_batches AS (
            SELECT date_trunc('second', created_at) AS batch_ts,
                   MAX(event_id) AS max_event_id
            FROM session_events
            WHERE project = $1
              AND session_id = $2
              AND event_kind = 'fold'
              AND outcome NOT IN ('FoldedAtAdmission', 'FoldedNearDup')
            GROUP BY date_trunc('second', created_at)
            ORDER BY batch_ts DESC, max_event_id DESC
        ),
        penultimate_fold AS (
            SELECT max_event_id AS event_id
            FROM fold_batches
            OFFSET 1 LIMIT 1
        )
        SELECT COUNT(*)::bigint
        FROM session_events e
        WHERE e.project = $1
          AND e.event_kind = 'mcp_recall'
          AND e.block_id <> ''
          AND e.created_at >= NOW() - INTERVAL '15 minutes'
          AND (
              NOT EXISTS (SELECT 1 FROM penultimate_fold)
              OR e.event_id > (SELECT event_id FROM penultimate_fold)
          )
          AND (
              e.block_id = ANY($3)
              OR (
                  e.session_id = $2
                  AND EXISTS (
                      SELECT 1
                      FROM session_events f
                      WHERE f.project = $1
                        AND f.session_id = $2
                        AND f.event_kind = 'fold'
                        AND f.block_id = e.block_id
                  )
              )
          )
        "#,
    )
    .bind(project)
    .bind(session_id)
    .bind(&raw_ids)
    .fetch_one(pool)
    .await?;

    Ok(count.max(0) as usize)
}
