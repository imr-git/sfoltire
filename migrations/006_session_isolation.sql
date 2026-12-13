-- 3-tier knowledge scoping inside a single PostgreSQL database:
--   1. Global ("*" project wildcard queries across all non-ephemeral KBs)
--   2. Project / Knowledge Base (`memory_blocks.project`)
--   3. Session episodic isolation (`memory_blocks.session_id` stamps ReFold
--      chat/tool scratchpads so one conversation never leaks into another).

ALTER TABLE memory_blocks
    ADD COLUMN IF NOT EXISTS session_id UUID REFERENCES sessions(id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_memory_blocks_project_session
    ON memory_blocks (project, session_id);

-- Backfill existing chat-folded blocks with their originating session_id while
-- leaving canonical indexed files and document KBs untouched (session_id IS NULL).
WITH session_folds AS (
    SELECT DISTINCT ON (elem->>'mem_id')
           elem->>'mem_id' AS mem_id,
           m.session_id
    FROM messages m
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE WHEN jsonb_typeof(m.folded_blocks) = 'array'
             THEN m.folded_blocks
             ELSE '[]'::jsonb END
    ) AS elem
    WHERE elem->>'mem_id' IS NOT NULL
    ORDER BY elem->>'mem_id', m.created_at ASC
)
UPDATE memory_blocks mb
SET session_id = sf.session_id
FROM session_folds sf
WHERE mb.mem_id = sf.mem_id
  AND mb.session_id IS NULL
  AND NOT EXISTS (
      SELECT 1 FROM indexed_files inf
      WHERE inf.project = mb.project AND inf.path = mb.path
  );
