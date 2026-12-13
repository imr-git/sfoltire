-- cortex-gateway · Stage 3 schema
-- Multi-KB metadata table (`projects`) and per-session monotonic folded ids.

CREATE TABLE IF NOT EXISTS projects (
    project     TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT 'mixed',
    root_path   TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE sessions
    ADD COLUMN IF NOT EXISTS folded_mem_ids TEXT[] NOT NULL DEFAULT '{}';
