# AGENTS.md — sfoltire

**sfoltire** is a 100% offline Rust OpenAI-compatible Context Gateway, Episodic
Memory (`PostgreSQL 17 + pgvector`), and Epistemic Truth Ledger for long agentic
coding sessions on local hardware.

## Architecture Map
- `crates/sfoltire-core`: Pure folding (`refold`), lexical/semantic loop helpers,
  and adapters. Keep free of DB/HTTP I/O where practical so logic stays unit-testable.
- `crates/sfoltire-gateway`: Axum HTTP proxy (`proxy/server.rs`, `proxy/sse.rs`),
  PostgreSQL 17 + 4-leg hybrid search (`db/`), `tree-sitter` indexing, MCP stdio
  server (`mcp_server.rs`), CLI onboarding (`onboarding.rs`, `integrate.rs`), and
  embedded vanilla Web UI (`static/index.html`, `static/app.js`, `static/styles.css`).
- `crates/sfoltire-tray`: Windows-only system tray companion kept strictly in root
  `[workspace] exclude` so Docker/Linux builds remain 100% headless with zero GUI deps.
- `migrations/` + `docker/init.sql`: Numbered SQL migrations and Postgres extensions.
- `skills/sfoltire/SKILL.md`: Single source of truth embedded via `include_str!`
  (must stay copied in `Dockerfile`).
- `scripts/`: Cross-platform installers/uninstallers (`install.ps1`, `uninstall.ps1`,
  `install.sh`, `uninstall.sh`) and CI helpers (`ci-fetch-pg17.ps1`, `ci-pgvector-smoke.ps1`).

## Non-Negotiable Invariants (REJECT on violation)
1. **Public repo & hygiene:** Never commit secrets, credentials, real LAN IPs, or
   local home paths. Use obvious placeholders (`CHANGE_ME`, `your-project`).
2. **Zero OpenSSL:** Keep `rustls` across the entire workspace; never introduce
   `openssl` / `native-tls` dependencies.
3. **Web UI XSS floor:** Zero `.innerHTML`, `.outerHTML`, `insertAdjacentHTML`,
   or `document.write` in `crates/sfoltire-gateway/static/` (enforced by `hygiene`).
   Keep vanilla HTML/CSS/JS with zero external CDNs and maintain `es`/`en`/`zh` i18n parity.
4. **Transport & streaming integrity:** Never mutate `response_format`, `tools`, or
   GBNF grammar parameters in Layer 1. Never synthesize `finish_reason: "stop"` on
   abnormal truncation or upstream errors (use `"length"` for truncation or an SSE
   error event on 4xx/5xx). Never poison `sessions.last_prompt_tokens` with synthetic
   estimates.
5. **Epistemic & KV-cache invariants:** `CLAIMED` or unverified data must never
   overwrite `VERIFIED_TRUE` in `db/truth.rs`. Respect `preserve_prefix_below_watermark`
   and avoid mutating prefixes below the active watermark.
6. **Migrations & tray isolation:** Never edit an applied SQL migration—append a new
   numbered file using `IF NOT EXISTS` and no explicit `BEGIN`/`COMMIT`. Never `DROP`
   tables/columns without explicit human approval. Keep `crates/sfoltire-tray` excluded
   from the main workspace.
7. **Evidence over memory:** Never alter `docs/index.html` benchmark numbers without
   a verified run. Do not modify `.env` or user harness configs without `.bak` backups.

## Required Verification Before Claiming Done
Run every check applicable to your diff (mirrors `.github/workflows/ci.yml`):
```bash
cargo fmt --all -- --check
cargo fmt --manifest-path crates/sfoltire-tray/Cargo.toml -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --test hygiene
cargo test --workspace -- --test-threads=4   # requires PostgreSQL 17 + pgvector
```
- If touching `static/app.js`: also run `node --check crates/sfoltire-gateway/static/app.js`
  and verify `es`/`en`/`zh` i18n key parity.
- If touching `crates/sfoltire-tray`: run `cargo test --manifest-path crates/sfoltire-tray/Cargo.toml`
  and Windows cross-clippy (`--target x86_64-pc-windows-gnu --all-targets -- -D warnings`).
- If touching `scripts/*.sh` or `scripts/*.ps1`: run `bash -n` / `shellcheck` or PowerShell
  parser + `scripts/tests/*`, and never weaken SHA-256 verification.
- If touching `README.md`: keep `README.es.md` and `README.zh.md` aligned for user-facing changes.

## Style & Non-Rules (PREFER, do not mass-refactor)
- Prefer `?` with `GatewayError` (`thiserror` in gateway) and `tracing::*` macros in
  **new** code; do **not** mass-rewrite existing `.unwrap()` calls or add doc comments
  to unrelated legacy items.
- Prefer pure, synchronous helpers over growing `async` god-functions (see
  `prune_chat_request_session` extraction plan) and validate inputs on MCP tools and
  HTTP settings endpoints (`PUT`/`POST /v1/settings`).
- Keep tool-specific reviewer formats (e.g. GGA `STATUS: PASSED/FAILED`) in a separate
  `REVIEW.md` file if/when GGA is adopted—not in this file.
