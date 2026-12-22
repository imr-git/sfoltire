-- Truth Ledger v2.1: Auditability, Downgrade Persistence, Soft-Revocation
-- Provenance, and Witness Entailment Metadata.
-- Strictly additive migration (IF NOT EXISTS, no DROP, no explicit BEGIN/COMMIT).

ALTER TABLE truth_facts
    ADD COLUMN IF NOT EXISTS downgrade_reason TEXT,
    ADD COLUMN IF NOT EXISTS revoked_by TEXT,
    ADD COLUMN IF NOT EXISTS revoked_reason TEXT;

ALTER TABLE truth_witnesses
    ADD COLUMN IF NOT EXISTS entailment_claim TEXT,
    ADD COLUMN IF NOT EXISTS asserted_by_agent TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS asserted_by_family TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS verified_excerpt TEXT;
