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
