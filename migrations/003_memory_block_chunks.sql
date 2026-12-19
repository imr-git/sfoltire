-- Sub-chunk vector index (Small-to-Big retrieval) for memory_blocks.
-- Target: PostgreSQL 17 + pgvector 0.8+
--
-- Applied by `sfoltire migrate` (sqlx) and by `#[sqlx::test]`, each of which
-- wraps the migration in its own transaction — hence no explicit BEGIN/COMMIT.

CREATE TABLE IF NOT EXISTS memory_block_chunks (
    block_id         TEXT NOT NULL REFERENCES memory_blocks(mem_id) ON DELETE CASCADE,
    project          TEXT NOT NULL DEFAULT '',
    chunk_idx        SMALLINT NOT NULL CHECK (chunk_idx >= 0),
    line_start       INTEGER NOT NULL DEFAULT 1,
    line_end         INTEGER NOT NULL DEFAULT 1,
    chunk_chars      INTEGER NOT NULL DEFAULT 0,
    is_legacy_single BOOLEAN NOT NULL DEFAULT FALSE,
    embedding        halfvec(1024) NOT NULL,
    embedding_dim    SMALLINT NOT NULL DEFAULT 1024,
    PRIMARY KEY (block_id, chunk_idx)
);

CREATE INDEX IF NOT EXISTS idx_memory_block_chunks_project
    ON memory_block_chunks (project);

CREATE INDEX IF NOT EXISTS idx_memory_block_chunks_legacy
    ON memory_block_chunks (project, block_id)
    WHERE is_legacy_single;

CREATE INDEX IF NOT EXISTS idx_memory_block_chunks_embedding
    ON memory_block_chunks USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 32, ef_construction = 200);

-- Zero-downtime seed: mirror existing single-vector blocks into chunk 0 so
-- vector retrieval stays uninterrupted before background backfill runs.
-- AST symbol blocks in 601..=1200 chars already fit in one code chunk, so
-- `is_legacy_single` only flags symbol-less blocks >600 chars or any block >1200 chars.
INSERT INTO memory_block_chunks
    (block_id, project, chunk_idx, line_start, line_end, chunk_chars,
     is_legacy_single, embedding, embedding_dim)
SELECT mem_id,
       project,
       0::smallint,
       GREATEST(line_start, 1),
       GREATEST(line_end, line_start, 1),
       LEAST(char_length(raw_content), 1600),
       (char_length(raw_content) > 600 AND (symbol = '' OR char_length(raw_content) > 1200)),
       embedding,
       COALESCE(embedding_dim, 1024::smallint)
FROM memory_blocks
WHERE embedding IS NOT NULL
ON CONFLICT (block_id, chunk_idx) DO NOTHING;
