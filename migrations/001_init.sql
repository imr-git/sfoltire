-- cortex-gateway · Stage 1 schema
-- Target: PostgreSQL 17 + pgvector 0.8 + pg_trgm 1.6
--
-- Applied by `cortex-gateway migrate` (sqlx) and by `#[sqlx::test]`, each of
-- which wraps the migration in its own transaction — hence no explicit
-- BEGIN/COMMIT here.
--
-- Extensions are expected to exist already (installed into `template1` so that
-- throw-away test databases inherit them). The IF NOT EXISTS statements make
-- the file self-sufficient on a superuser-owned database.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ── sessions ───────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS sessions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project     TEXT NOT NULL DEFAULT '',
    model       TEXT NOT NULL DEFAULT 'qwen4',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_active   BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE INDEX IF NOT EXISTS idx_sessions_project
    ON sessions (project, created_at DESC);

-- ── messages (raw history + telemetry) ────────────────────────────────────

CREATE TABLE IF NOT EXISTS messages (
    id              BIGSERIAL PRIMARY KEY,
    session_id      UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('system','user','assistant','tool')),
    raw_content     TEXT NOT NULL,
    reasoning       TEXT,
    prompt_tokens   INTEGER,
    cached_tokens   INTEGER,
    ttft_ms         INTEGER,
    tok_s           REAL,
    folded_blocks   JSONB,
    pruned          BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_messages_session
    ON messages (session_id, created_at);

-- ── memory_blocks (episodic memory + hybrid retrieval) ────────────────────

CREATE TABLE IF NOT EXISTS memory_blocks (
    mem_id          TEXT PRIMARY KEY,
    project         TEXT NOT NULL DEFAULT '',
    source_kind     TEXT NOT NULL
                    CHECK (source_kind IN ('read','bash','think','prose','tool','folded')),
    path            TEXT NOT NULL DEFAULT '',
    symbol          TEXT NOT NULL DEFAULT '',
    line_start      INTEGER NOT NULL DEFAULT 0,
    line_end        INTEGER NOT NULL DEFAULT 0,
    raw_content     TEXT NOT NULL,
    folded_summary  TEXT NOT NULL DEFAULT '',
    content_sha256  BYTEA NOT NULL,
    fts             TSVECTOR GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(raw_content, ''))
                    ) STORED,
    embedding       halfvec(512),
    priority        REAL NOT NULL DEFAULT 0.0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_memory_fts
    ON memory_blocks USING GIN (fts);

-- Trigram indexes cover the *identifier* columns, not `raw_content`. A GIN
-- trigram scan over a 1-8 KB block is lossy (any shared trigram matches), so
-- the heap recheck re-computes similarity over every candidate row: measured
-- 470-670 ms for 5k blocks, versus 0.05 ms once the query is selective over
-- short fields. Block bodies are already searched by `fts` (words) and
-- `embedding` (semantics); fuzzy matching is for paths and symbols.
CREATE INDEX IF NOT EXISTS idx_memory_trgm_path
    ON memory_blocks USING GIN (path gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_memory_trgm_symbol
    ON memory_blocks USING GIN (symbol gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_memory_project_path
    ON memory_blocks (project, path);
CREATE INDEX IF NOT EXISTS idx_memory_project_kind
    ON memory_blocks (project, source_kind);

CREATE INDEX IF NOT EXISTS idx_memory_embedding
    ON memory_blocks USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 32, ef_construction = 200);

-- ── code_edges (tree-sitter dependency graph → Personalized PageRank) ─────

CREATE TABLE IF NOT EXISTS code_edges (
    id          BIGSERIAL PRIMARY KEY,
    project     TEXT NOT NULL DEFAULT '',
    src_mem_id  TEXT NOT NULL REFERENCES memory_blocks(mem_id) ON DELETE CASCADE,
    dst_mem_id  TEXT NOT NULL REFERENCES memory_blocks(mem_id) ON DELETE CASCADE,
    edge_kind   TEXT NOT NULL DEFAULT 'import'
                CHECK (edge_kind IN ('import','call','inherit','define','use')),
    weight      REAL NOT NULL DEFAULT 1.0,
    UNIQUE (project, src_mem_id, dst_mem_id, edge_kind)
);

CREATE INDEX IF NOT EXISTS idx_code_edges_src ON code_edges (src_mem_id);
CREATE INDEX IF NOT EXISTS idx_code_edges_dst ON code_edges (dst_mem_id);
CREATE INDEX IF NOT EXISTS idx_code_edges_project ON code_edges (project);

-- ── truth_facts (bi-temporal epistemic ledger) ────────────────────────────

CREATE TABLE IF NOT EXISTS truth_facts (
    id               BIGSERIAL PRIMARY KEY,
    project          TEXT NOT NULL DEFAULT '',
    subject          TEXT NOT NULL,
    predicate        TEXT NOT NULL,
    value_json       JSONB NOT NULL,
    truth_status     TEXT NOT NULL DEFAULT 'CLAIMED'
                     CHECK (truth_status IN
                        ('VERIFIED_TRUE','FALSIFIED','SUPERSEDED','CLAIMED','STALE')),
    supersedes_id    BIGINT REFERENCES truth_facts(id),
    depends_on_paths TEXT[],
    evidence_type    TEXT NOT NULL DEFAULT 'manual',
    evidence_ref     TEXT NOT NULL DEFAULT '',
    valid_from       TIMESTAMPTZ NOT NULL DEFAULT now(),
    invalidated_at   TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- At most one live VERIFIED_TRUE per (project, subject, predicate).
CREATE UNIQUE INDEX IF NOT EXISTS idx_truth_active
    ON truth_facts (project, subject, predicate)
    WHERE invalidated_at IS NULL AND truth_status = 'VERIFIED_TRUE';

CREATE INDEX IF NOT EXISTS idx_truth_lookup
    ON truth_facts (project, subject, predicate);
CREATE INDEX IF NOT EXISTS idx_truth_status
    ON truth_facts (project, truth_status);
CREATE INDEX IF NOT EXISTS idx_truth_supersedes
    ON truth_facts (supersedes_id);
CREATE INDEX IF NOT EXISTS idx_truth_depends_paths
    ON truth_facts USING GIN (depends_on_paths);
