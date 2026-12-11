-- cortex-gateway · Stage 2 schema
-- Per-file index state: lets `index` and `watch` skip files whose mtime and
-- content hash did not change. `memory_blocks` stays content-addressed for chat
-- (DeLoop) but code blocks use stable ids (`project, path, name, ordinal`), so
-- editing a function does not delete the edges that point at it.

CREATE TABLE IF NOT EXISTS indexed_files (
    project        TEXT NOT NULL,
    path           TEXT NOT NULL,
    content_sha256 BYTEA NOT NULL,
    mtime_ns       BIGINT NOT NULL,
    size_bytes     BIGINT NOT NULL,
    indexed_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project, path)
);

CREATE INDEX IF NOT EXISTS idx_indexed_files_project
    ON indexed_files (project, indexed_at DESC);

-- Incremental reindex deletes the blocks of one path and re-upserts the rest of
-- the file, so this is the hot lookup: blocks of a single file in a project.
CREATE INDEX IF NOT EXISTS idx_memory_project_path_id
    ON memory_blocks (project, path, mem_id);
