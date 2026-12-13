-- Stage 5: native 1024d halfvec storage (cosine-invariant zero-padding migration),
-- document/chat graph edge kinds for 4-leg PPR on non-code KBs, and persistent
-- hot-reloadable gateway_settings for LAN/Windows/UI configuration.

DROP INDEX IF EXISTS idx_memory_embedding;

ALTER TABLE memory_blocks
    ADD COLUMN IF NOT EXISTS embedding_dim SMALLINT;

UPDATE memory_blocks
SET embedding_dim = vector_dims(embedding)::smallint
WHERE embedding IS NOT NULL AND embedding_dim IS NULL;

ALTER TABLE memory_blocks
    ALTER COLUMN embedding TYPE halfvec(1024)
    USING CASE
        WHEN embedding IS NULL THEN NULL
        WHEN vector_dims(embedding) = 1024 THEN embedding::halfvec(1024)
        WHEN vector_dims(embedding) < 1024 THEN (
            rtrim(embedding::text, ']') || repeat(',0', 1024 - vector_dims(embedding)) || ']'
        )::halfvec(1024)
        ELSE (
            '[' || array_to_string((string_to_array(trim(both '[]' from embedding::text), ','))[1:1024], ',') || ']'
        )::halfvec(1024)
    END;

CREATE INDEX IF NOT EXISTS idx_memory_embedding
    ON memory_blocks USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 32, ef_construction = 200);

-- Allow narrative/reference edges on non-code KBs (chats, docs, transcripts)
-- alongside AST edges so 4-leg Personalized PageRank works across all corpora.
ALTER TABLE code_edges DROP CONSTRAINT IF EXISTS code_edges_edge_kind_check;
ALTER TABLE code_edges
    ADD CONSTRAINT code_edges_edge_kind_check
    CHECK (edge_kind IN (
        'import', 'call', 'inherit', 'define', 'use',
        'doc_next', 'doc_prev', 'doc_ref', 'doc_section'
    ));

-- Persistent runtime overrides editable from the Web UI Settings modal.
CREATE TABLE IF NOT EXISTS gateway_settings (
    key         TEXT PRIMARY KEY,
    value_json  JSONB NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
