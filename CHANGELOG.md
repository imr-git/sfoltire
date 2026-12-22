# Changelog

All notable changes to `sfoltire` are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and adheres to [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-22

Major release focused on lossless long-horizon compression on a single consumer GPU, deterministic epistemic adjudication, exhaustive counting, multi-upstream routing, and protocol breadth.

### Retrieval & Hubness — Small-to-Big Chunks + CSLS

- Hierarchical **Small-to-Big** indexing (`memory_block_chunks`, migration `003_memory_block_chunks.sql`): small retrieval chunks with parent `memory_blocks` expansion, tracked by `/health` `embedding_pending_blocks` and per-project `embedding_queues` counters.
- **CSLS** (Cross-domain Similarity Local Scaling) over `halfvec(1024)` embeddings (`hub_baseline`) to penalize hubness.
- **4-leg Hybrid RAG** (`db/search.rs`): `FTS (english + simple)` + `pg_trgm` + `halfvec(1024)` cosine + Personalized PageRank, fused with dynamic **DBSF** (`dbsf_fuse`, μ ± 3σ) plus optional 2-hop expansion (`expand_terms`), `regex`, and `since` filtering.
- Embedder query bank (`embed_query_bank`, migration `004_lz4_and_csls.sql`) and `LZ4` message compression (`raw_content`).
- `Harrier-0.6B` `1024d` CPU ONNX embedder profile (`InstructQueryOnly`) in the multi-arch (`amd64`/`arm64`) Docker embedder image.

### Dynamic EOQ `EpochPolicy` & Lossless Episodic Rollup

- Unified closed-form EOQ `EpochPolicy` (`crates/sfoltire-core/src/epoch.rs`): dynamic `eff_reserve = reserve_output.min(max_ctx / 3)`, empirical `mean_turn_tokens`, and post-sweep irreducible floor `L_floor = E_live - S_reclaimable` drive a dynamic sweep threshold `H_dyn` (no fixed magic band), scaling from `16K` to `1M` windows and quantization quanta.
- **KV-prefix preservation** below the active watermark (`preserve_prefix_below_watermark`), historical CoT pruning synchronized with calibrated token estimation, and monotonic `is_folded_stub` guards against re-folding `[folded:...]` stubs.
- **Lossless Episodic Rollup**: consolidated sweeps emit collidable-safe `[sfoltire_archive: offloaded ...; NOT compacted, recall_memory]` tombstones (prefix-compatible with legacy `[epoch_tombstone:`), while near-duplicate turns collapse into `[DELTA vs mem:...]` / `[IDENTICAL to mem:...]` stubs.
- **AST-Distance Eviction** (`ast_eviction.rs`): active-frontier detection from Path/File/Read/ToolCall signals, `min_keep = 1` on unclosed `Read` blocks, and **soft page-fault** re-read detection (`[sfoltire_reread: ...]`) that pins reread paths and raises work pressure.

### Failed-Attempts Ledger & Anti-Loop

- `failed_attempts` ledger (migration `005_failed_attempts.sql`) feeding recent failed test/command attempts back into context planning to break repeated agent loops.
- `session_events` (migration `006_session_events.sql`) and inter-turn loop detection; `loop_break` can terminate runaway reasoning streams without synthesizing false `finish_reason: "stop"` (uses `"length"` on truncation).

### Truth Ledger v2.1, Witness Gating & Blind Dual-Pass

- **Witness-gated `VERIFIED_TRUE`**: `report_fact` requires a deterministic Rust-verified witness (`mem:<id>[#Lx-Ly|#json:/ptr=val]`, `code:<id>[#Lx-Ly]`, `file:<path>[#Lx-Ly|#json:/ptr=val]`, `event:<id>`, `count_exact:<mode>[@scope]:<pattern>:<N>`); unverified claims degrade to `CLAIMED` and never overwrite `VERIFIED_TRUE`.
- Migration `008_truth_adjudication.sql`: full-sentence propositions with `scope_json`, `halfvec(1024)` topic-cluster embeddings (`truth_topic_clusters`), `CONTESTED`/`CONSENSUS_SUPPORTED` states, bipolar argument edges (`ATTACKS`, `SUPPORTS`, `QUALIFIES_SCOPE`, `DEPENDS_ON`), and cross-family blind dossiers/verdicts via `truth_adjudicate`.
- Migration `009_truth_audit_and_explainability.sql`: fail-closed span validation, `dry_run` preflight, canonical `file:` resolution and JSON Pointer selectors, audited soft revocation (`revoked_by`, `revoked_reason`, `downgrade_reason`), confidence caps by evidence tier (`T0..T3`), and witness excerpts with `content_sha256` + `entailment_claim`.
- **Explainable Blackboard Web UI**: live-refreshing Truth tab with master-detail drawer (`GET /v1/truth/{id}/detail`) showing proposition, scope, witness SHA-256 excerpts, argument graph, and adjudication history (zero `innerHTML`, `es`/`en`/`zh` parity).

### Exhaustive Counting — OOLONG `count_exact` & `count_semantic`

- `count_exact` SQL/scoped counting witness for deterministic aggregation across session blocks or canonical corpus.
- `count_semantic` two-pass map-reduce estimator using the embedder and SQL cache (`007_semantic_map_cache.sql`), always labeled `SEMANTIC_ESTIMATE` with `estimated_count`, `evaluated_chunks`, `cache_hits`, `unverified_above_cap`, and never overwriting `VERIFIED_TRUE`.

### Multi-Upstream, Protocol Translators & Streamable HTTP MCP

- Named multi-upstream routing: `/u/<alias>/v1`, composable `/p/<slug>/u/<alias>/v1`, and `X-Sfoltire-Upstream` header; API keys stay in env (`SFOLTIRE_UPSTREAM_<ALIAS>_API_KEY`) or request headers, never persisted.
- Native protocol translators `/v1/messages` (Anthropic, for Claude Code) and `/v1/responses` (OpenAI Responses, for Codex CLI), streaming and non-streaming, preserving `tools`, `thinking`/`redacted_thinking`, and `stop_reason`.
- Streamable HTTP MCP endpoint `POST /mcp` (and `/p/<slug>/mcp`) embedded in the Axum process with Bearer auth support, alongside the stdio MCP server.
- `sfoltire integrate` detects Gentle Shell and configures HTTP MCP URLs; optional `reasoning_effort` normalization.

### Gateway, Web UI, Maintenance & Packaging

- Web UI: consistent `SAVED (%)`, activity time-window selector, resizable persisted columns, safe dynamically bounded panel heights, independent sessions detail scroll, and unified brand emblem across favicon, sidebar, and Windows tray.
- Also fixes a race condition in the async embed worker (`db/store.rs`, `embed.rs`): deleted or orphaned block IDs are filtered out (`filter_existing_block_pairs` + `INNER JOIN memory_blocks`) instead of aborting the whole batch on a foreign-key violation.
- `sfoltire gc --older-than <duration>` for orphaned sessions, old `session_events`, ephemeral blocks, and `VACUUM (ANALYZE)`.
- `sfoltire doctor` read-only readiness check (masked credentials) and `sfoltire init` interactive topology wizard.
- Windows portable/WSL2 installer helpers, Linux/macOS installers with SHA-256 verification, update flow, and Node 24-compatible CI workflows.
- Zero OpenSSL (`rustls` throughout), public-repo hygiene tests, and cross-platform release builds.

### Benchmarks & Documentation (`v0.2.0` dossier)

- Verified benchmark raw outputs stored locally under `assets/Papers/BENCH-V020-RAW/` (benchmark tables in `docs/index.html`, `docs/assets/benchmarks-hero.svg`, and the four READMEs are generated strictly from those JSON files).
- Quad-lingual READMEs (`English`, `Español`, `Português`, `简体中文`) and refreshed clean showcase screenshots (`docs/assets/ui-dark.png`, `docs/assets/ui-light.png`).

### Licensing

- **Project license migration: Apache-2.0 → AGPL-3.0-only.** The full `LICENSE` text, `Cargo.toml` manifests, the README badges/ecosystem table, and the benchmark hero graphic now declare AGPL-3.0-only. Earlier releases (`v0.1.x`) remain Apache-2.0; no code was relicensed retroactively.

## [0.1.7] - Previous release

- Baseline local OpenAI-compatible Context Gateway, ReFold, 4-layer architecture, initial Truth Ledger, installer/tray tooling, and Docker stack.
