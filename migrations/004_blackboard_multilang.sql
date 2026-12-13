-- cortex-gateway · Stage 4 schema
-- 1. Session token-calibration & prefix-cache warmth telemetry (`CARTA` / hysteresis).
-- 2. Multi-agent Blackboard provenance on `truth_facts` (`author_agent`, `author_model`, `session_id`, `confidence`).
-- 3. Multilingual & identifier-preserving `'simple'` FTS vector alongside `'english'`.

ALTER TABLE sessions
    ADD COLUMN IF NOT EXISTS last_prompt_chars  INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS last_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS last_cached_tokens INTEGER NOT NULL DEFAULT 0;

ALTER TABLE truth_facts
    ADD COLUMN IF NOT EXISTS author_agent TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS author_model TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS session_id   UUID REFERENCES sessions(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS confidence   REAL NOT NULL DEFAULT 1.0;

CREATE INDEX IF NOT EXISTS idx_truth_author
    ON truth_facts (project, author_agent, created_at DESC);

ALTER TABLE memory_blocks
    ADD COLUMN IF NOT EXISTS fts_simple TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'simple',
            coalesce(path, '') || ' ' || coalesce(symbol, '') || ' ' || coalesce(raw_content, '')
        )
    ) STORED;

CREATE INDEX IF NOT EXISTS idx_memory_fts_simple
    ON memory_blocks USING GIN (fts_simple);
