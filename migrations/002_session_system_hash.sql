-- Separate automatic sessions by the normalized system prompt so stateless
-- auxiliary requests (approval judges, title generators) do not land in the
-- main coding session. Existing rows keep NULL and remain matched together.
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS system_prompt_hash TEXT;

-- Collapse duplicate hash-keyed sessions created by older builds (or races)
-- before enforcing one active session per hash. NULL is deliberately excluded:
-- legacy sessions predate the hash and several may legitimately be active.
WITH ranked AS (
    SELECT id,
           ROW_NUMBER() OVER (
               PARTITION BY project, system_prompt_hash
               ORDER BY updated_at DESC, created_at DESC, id
           ) AS rn
    FROM sessions
    WHERE is_active AND system_prompt_hash IS NOT NULL
)
UPDATE sessions s
SET is_active = FALSE, updated_at = now()
FROM ranked r
WHERE s.id = r.id AND r.rn > 1;

DROP INDEX IF EXISTS idx_sessions_project_system_hash;
CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_project_system_hash_active
    ON sessions (project, system_prompt_hash)
    WHERE is_active AND system_prompt_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_sessions_project_system_hash
    ON sessions (project, system_prompt_hash, updated_at DESC);
