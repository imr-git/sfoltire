-- LZ4 TOAST compression for large text columns + CSLS hubness baseline +
-- per-vector-space query bank cache.
-- Target: PostgreSQL 17 + pgvector 0.8+
--
-- Applied by `sfoltire migrate` (sqlx) and by `#[sqlx::test]`, each of which
-- wraps the migration in its own transaction — hence no explicit BEGIN/COMMIT.

ALTER TABLE memory_blocks ALTER COLUMN raw_content SET COMPRESSION lz4;
ALTER TABLE messages ALTER COLUMN raw_content SET COMPRESSION lz4;

ALTER TABLE memory_block_chunks
    ADD COLUMN IF NOT EXISTS hub_baseline REAL;

CREATE INDEX IF NOT EXISTS idx_memory_block_chunks_hub_null
    ON memory_block_chunks (block_id, chunk_idx)
    WHERE hub_baseline IS NULL;

CREATE TABLE IF NOT EXISTS embed_query_bank (
    space_signature TEXT NOT NULL,
    query_idx       SMALLINT NOT NULL CHECK (query_idx >= 0),
    embedding       halfvec(1024) NOT NULL,
    PRIMARY KEY (space_signature, query_idx)
);
