-- Persistent cache for LOTUS-style bounded semantic map predicates (`count_semantic`).
-- Target: PostgreSQL 17 + pgvector 0.8+
--
-- Applied by `sfoltire migrate` (sqlx) and by `#[sqlx::test]`, each of which
-- wraps the migration in its own transaction — hence no explicit BEGIN/COMMIT.

CREATE TABLE IF NOT EXISTS semantic_map_cache (
    chunk_sha256     TEXT NOT NULL,
    predicate_sha256 TEXT NOT NULL,
    map_model        TEXT NOT NULL,
    matched          BOOLEAN NOT NULL,
    reason_short     TEXT NOT NULL DEFAULT '',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (chunk_sha256, predicate_sha256, map_model)
);

CREATE INDEX IF NOT EXISTS idx_semantic_map_cache_created_at
    ON semantic_map_cache (created_at);
