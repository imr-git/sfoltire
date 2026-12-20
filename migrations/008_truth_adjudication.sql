-- Truth Ledger v2: Epistemic Adjudication, Topic Clustering, Witness Gating,
-- and Blind Dual-Pass Swap Dossiers.
-- Strictly additive migration (IF NOT EXISTS, no DROP, no explicit BEGIN/COMMIT).

-- ── truth_topic_clusters ───────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS truth_topic_clusters (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project         TEXT NOT NULL,
    canonical_label TEXT NOT NULL,
    centroid        halfvec(1024),
    csls_rk         REAL NOT NULL DEFAULT 0.0,
    member_count    INTEGER NOT NULL DEFAULT 1,
    trgm_tokens     TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_truth_topic_clusters_project
    ON truth_topic_clusters (project);

CREATE INDEX IF NOT EXISTS idx_truth_topic_clusters_centroid
    ON truth_topic_clusters USING hnsw (centroid halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE centroid IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_truth_topic_clusters_trgm
    ON truth_topic_clusters USING GIN (trgm_tokens gin_trgm_ops);

-- ── truth_facts additive v2 columns ────────────────────────────────────────

ALTER TABLE truth_facts
    ADD COLUMN IF NOT EXISTS proposition_text TEXT,
    ADD COLUMN IF NOT EXISTS predicate_base TEXT,
    ADD COLUMN IF NOT EXISTS polarity TEXT NOT NULL DEFAULT 'AFFIRMS'
        CHECK (polarity IN ('AFFIRMS', 'DENIES')),
    ADD COLUMN IF NOT EXISTS scope_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS evidence_tier SMALLINT NOT NULL DEFAULT 0
        CHECK (evidence_tier BETWEEN 0 AND 3),
    ADD COLUMN IF NOT EXISTS adjudication_state TEXT NOT NULL DEFAULT 'CLAIMED'
        CHECK (adjudication_state IN (
            'VERIFIED_TRUE',
            'FALSIFIED',
            'SUPERSEDED',
            'CLAIMED',
            'STALE',
            'CONTESTED',
            'CONSENSUS_SUPPORTED'
        )),
    ADD COLUMN IF NOT EXISTS topic_cluster_id BIGINT
        REFERENCES truth_topic_clusters(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS falsifier_text TEXT,
    ADD COLUMN IF NOT EXISTS crux_cmd TEXT,
    ADD COLUMN IF NOT EXISTS author_family TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS embedding halfvec(1024),
    ADD COLUMN IF NOT EXISTS negation_embedding halfvec(1024),
    ADD COLUMN IF NOT EXISTS csls_rk REAL NOT NULL DEFAULT 0.0,
    ADD COLUMN IF NOT EXISTS trgm_tokens TEXT NOT NULL DEFAULT '';

-- Idempotent backfill for legacy v1 rows.
UPDATE truth_facts
SET adjudication_state = truth_status,
    evidence_tier = CASE
        WHEN truth_status IN ('VERIFIED_TRUE', 'FALSIFIED') THEN 2
        ELSE 0
    END,
    predicate_base = COALESCE(predicate_base, predicate),
    proposition_text = COALESCE(
        proposition_text,
        subject || ' ' || predicate || ' = ' || value_json::text
    )
WHERE proposition_text IS NULL;

CREATE INDEX IF NOT EXISTS idx_truth_facts_cluster_state
    ON truth_facts (project, topic_cluster_id, adjudication_state)
    WHERE invalidated_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_truth_facts_embedding
    ON truth_facts USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE invalidated_at IS NULL AND embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_truth_facts_trgm
    ON truth_facts USING GIN (trgm_tokens gin_trgm_ops)
    WHERE invalidated_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_truth_facts_scope
    ON truth_facts USING GIN (scope_json jsonb_path_ops)
    WHERE invalidated_at IS NULL;

-- ── truth_witnesses ────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS truth_witnesses (
    id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project          TEXT NOT NULL,
    fact_id          BIGINT NOT NULL REFERENCES truth_facts(id) ON DELETE CASCADE,
    witness_kind     TEXT NOT NULL
        CHECK (witness_kind IN (
            'EXEC_REPO_ORACLE',
            'EXEC_AGENT_SYNTH',
            'QUERY_EXACT',
            'AST_SPAN_SHA256',
            'CRUX_VERIFIER',
            'HUMAN_SIGNED'
        )),
    granted_tier     SMALLINT NOT NULL CHECK (granted_tier BETWEEN 1 AND 3),
    source_event_id  BIGINT,
    memory_block_id  TEXT,
    file_path        TEXT,
    span_start_line  INTEGER,
    span_end_line    INTEGER,
    content_sha256   TEXT NOT NULL DEFAULT '',
    exit_code        INTEGER,
    verified_by_rust BOOLEAN NOT NULL DEFAULT FALSE,
    verified_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    invalidated_at   TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_truth_witnesses_fact
    ON truth_witnesses (project, fact_id)
    WHERE invalidated_at IS NULL;

-- ── truth_edges ────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS truth_edges (
    id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project          TEXT NOT NULL,
    src_fact_id      BIGINT NOT NULL REFERENCES truth_facts(id) ON DELETE CASCADE,
    dst_fact_id      BIGINT NOT NULL REFERENCES truth_facts(id) ON DELETE CASCADE,
    edge_kind        TEXT NOT NULL
        CHECK (edge_kind IN (
            'DEPENDS_ON',
            'SUPPORTS',
            'ATTACKS',
            'QUALIFIES_SCOPE',
            'SUPERSEDES'
        )),
    detector_kind    TEXT NOT NULL
        CHECK (detector_kind IN (
            'LEGACY_BACKFILL',
            'EXPLICIT_MCP',
            'RULE_POLARITY',
            'CLASH_HYDE',
            'CRUX_WITNESS'
        )),
    detector_score   REAL NOT NULL DEFAULT 1.0,
    scope_compatible BOOLEAN NOT NULL DEFAULT TRUE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    invalidated_at   TIMESTAMPTZ,
    CONSTRAINT chk_no_self_edge CHECK (src_fact_id <> dst_fact_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_truth_edges_active_unique
    ON truth_edges (project, src_fact_id, dst_fact_id, edge_kind)
    WHERE invalidated_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_truth_edges_src
    ON truth_edges (project, src_fact_id, edge_kind)
    WHERE invalidated_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_truth_edges_dst
    ON truth_edges (project, dst_fact_id, edge_kind)
    WHERE invalidated_at IS NULL;

-- Idempotent backfill of legacy `evidence_ref = 'fact:<id>'` dependencies.
INSERT INTO truth_edges (
    project, src_fact_id, dst_fact_id, edge_kind, detector_kind, detector_score, scope_compatible
)
SELECT
    f.project,
    src.id,
    f.id,
    'DEPENDS_ON',
    'LEGACY_BACKFILL',
    1.0,
    TRUE
FROM truth_facts f
JOIN truth_facts src
  ON src.id = substring(f.evidence_ref FROM '^fact:([0-9]+)$')::bigint
 AND src.project = f.project
WHERE f.evidence_ref ~ '^fact:[0-9]+$'
  AND f.id <> src.id
ON CONFLICT DO NOTHING;

-- ── truth_adjudications ────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS truth_adjudications (
    id                   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project              TEXT NOT NULL,
    topic_cluster_id     BIGINT NOT NULL REFERENCES truth_topic_clusters(id) ON DELETE CASCADE,
    dossier_token        TEXT NOT NULL UNIQUE,
    candidate_fact_ids   BIGINT[] NOT NULL,
    slot_mapping_json    JSONB NOT NULL,
    dossier_sha256       TEXT NOT NULL,
    judge_family         TEXT NOT NULL DEFAULT '',
    judge_model          TEXT NOT NULL DEFAULT '',
    pass1_winner_fact_id BIGINT,
    pass2_winner_fact_id BIGINT,
    swap_consistent      BOOLEAN,
    proposed_crux_cmd    TEXT,
    resolved_witness_id  BIGINT REFERENCES truth_witnesses(id) ON DELETE SET NULL,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at          TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_truth_adjudications_cluster
    ON truth_adjudications (project, topic_cluster_id, created_at DESC);
