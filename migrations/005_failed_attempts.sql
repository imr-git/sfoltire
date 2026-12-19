-- Failed edit/test attempt ledger for deterministic [REGRESSION WARNING] notes.
-- Target: PostgreSQL 17
--
-- Applied by `sfoltire migrate` (sqlx) and by `#[sqlx::test]`, each of which
-- wraps the migration in its own transaction — hence no explicit BEGIN/COMMIT.

CREATE TABLE IF NOT EXISTS failed_attempts (
    id               BIGSERIAL PRIMARY KEY,
    project          TEXT NOT NULL DEFAULT '',
    session_id       UUID REFERENCES sessions(id) ON DELETE SET NULL,
    path             TEXT NOT NULL DEFAULT '',
    struct_sha256    TEXT NOT NULL,
    error_sig_sha256 TEXT NOT NULL DEFAULT '',
    diff_summary     TEXT NOT NULL DEFAULT '',
    error_snippet    TEXT NOT NULL DEFAULT '',
    resolved_at      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_failed_attempts_lookup
    ON failed_attempts (project, struct_sha256, resolved_at);

CREATE INDEX IF NOT EXISTS idx_failed_attempts_path
    ON failed_attempts (project, path, created_at DESC);
