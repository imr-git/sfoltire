-- Session event ledger for deterministic doom-loop detection, exact event
-- counting, and cross-transport (stdio MCP <-> HTTP proxy) soft page-faults.
-- Target: PostgreSQL 17
--
-- Applied by `sfoltire migrate` (sqlx) and by `#[sqlx::test]`, each of which
-- wraps the migration in its own transaction — hence no explicit BEGIN/COMMIT.

CREATE TABLE IF NOT EXISTS session_events (
    event_id   BIGSERIAL PRIMARY KEY,
    project    TEXT NOT NULL DEFAULT '',
    session_id UUID REFERENCES sessions(id) ON DELETE SET NULL,
    turn_idx   INTEGER,
    block_id   TEXT NOT NULL DEFAULT '',
    event_kind TEXT NOT NULL CHECK (
        event_kind IN (
            'tool_call',
            'tool_error',
            'file_edit',
            'fact_conflict',
            'mcp_search',
            'mcp_recall',
            'fold'
        )
    ),
    tool_name  TEXT NOT NULL DEFAULT '',
    target_ref TEXT NOT NULL DEFAULT '',
    error_sig  TEXT NOT NULL DEFAULT '',
    outcome    TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_session_events_project_kind_created
    ON session_events (project, event_kind, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_session_events_session_kind_created
    ON session_events (project, session_id, event_kind, created_at DESC);
