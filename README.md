# sfoltire

A local, OpenAI-compatible **Context Gateway**, **4-Leg Hybrid RAG**, and **Bi-Temporal Truth Ledger** built in Rust + PostgreSQL 17 (`pgvector`).

`sfoltire` keeps long autonomous coding and multimodal agent sessions alive on single consumer GPUs (e.g. RTX 3090 24 GB VRAM) where KV-cache limits (`106K–131K` tokens) and quadratic prefill latency otherwise trigger `HTTP 400 context_length_exceeded` crashes.

> **Interactive Trilingual Benchmark Dossier (ES / EN / 中文 · Dark / Light):** open [`docs/index.html`](docs/index.html) (GitHub Pages ready, zero external CDNs).

---

## 4-Layer Architecture (No Proxy Duplication with Pydantic / Zod)

| Layer | Responsibility | Where it lives |
| --- | --- | --- |
| **1. Transport & Constrained Decoding** | Byte-for-byte OpenAI HTTP/SSE passthrough. Leaves `response_format` (`json_schema`), `tools`, GBNF grammars, and decoding hints intact. | `proxy/server.rs`, `proxy/sse.rs` |
| **2. Stateful ReFold & Memory** | High-watermark error-prioritized folding (`ReFold`), historical CoT pruning gated by `preserve_prefix_below_watermark`, 4K image normalization & short-video keyframing, and 4-leg RRF + Personalized PageRank recall. | `sfoltire-core/{canonical,refold}.rs`, `media.rs`, `db/search.rs` |
| **3. App Schema Validation** | Canonical strict key/type contracts live in the client app (`Pydantic`, `Zod`, `Valibot`, `Serde`) so the proxy never injects silent 4xx rejections. | User application code (outside the gateway) |
| **4. Execution & Epistemic Truth** | Runnable unit tests, incremental `tree-sitter` syntax diagnostics, and a bi-temporal PostgreSQL truth ledger (`VERIFIED_TRUE` / `FALSIFIED` / `CLAIMED` / `STALE`) overriding stale context. | `treesitter.rs`, `db/truth.rs`, `contracts.rs` |

---

## Measured Benchmark Highlights (RTX 3090 24 GB VRAM)

Verified on real hardware across **Qwen4-35B-A3B** (TabbyAPI EXL3, `131,072` ctx) and **Qwen3.8-27B** (`llama.cpp` Q4_K_M, `106,496` ctx) alongside **Harrier 0.6B (`1024d` CPU ONNX)** and **PostgreSQL 17.12**. Full tables, raw prompts, and assertions live in [`docs/index.html`](docs/index.html).

### Context Overflow & Long-Horizon Code Compression

| Suite | Direct Proxy | Headroom `0.46.0` | **sfoltire** |
| --- | --- | --- | --- |
| **B5 True Overflow (`185K+ > 131K`)** | `0/8` (`HTTP 400` at Turn 3, `185K`) | `0/8` (`HTTP 400` at Turn 3, `177K`) | **`8/8 PASS`** (`41.4K–42.5K` peak across 4 turns) |
| **B2 Multi-Module Code (`~65K` + WAL + JSON)** | `96.4K–98.9K` peak (`31s–111s`) | `0/8` on Qwen3.8 `off` | **`29.8K–32.4K` peak** (`-66.8%` to `-69.8%`, `8/8` on `low`/`xhigh`, up to `3.9x` faster) |
| **B4 Real Autonomous Agent (`Pi 1.10.0`)** | `9/9` (`81.8%–87.2%` KV cache) | — | **`9/9`** (`8/8 unittest` + `EP-8841`; **`83.7%` KV cache hit** on Qwen4 `xhigh` with `preserve_prefix_below_watermark=true`, peak `-20.1%` on Qwen4 `low`) |
| **B3 Media (4K PNG + 3s MP4) & Grammar** | MP4 `HTTP 422` on TabbyAPI | MP4 `HTTP 422` | **MP4 rescued `HTTP 200` (`1,131` tok, `<=3` frames `<=4s`)**; 4K PNG `-83.6%` prompt tok; Pydantic strict `PASS` |

### 4-Leg Hybrid Search Ablation (B6) & Epistemic Truth Verifier (B7)

| Benchmark | Isolated Baselines | **sfoltire Full Stack** |
| --- | --- | --- |
| **B6 Ablation (`290` blocks, `25` hard queries)** | `fts_only` `R@1 0.200` · `trgm_only` `0.440` · `vector_only` `0.320` | **`hybrid_4leg_ppr`: `R@1 0.760`, `R@5 0.880`, `MRR 0.813`** (`7.68 ms` P50, `5/5` truth demotion) |
| **B6 5,000-Row Synthetic Scale (`2,500` edges)** | `fts` `54.857 ms` · `trgm` `13.090 ms` · `hnsw` `11.961 ms` | **`hybrid_4way`: `78.396 ms` P50 / `80.263 ms` P95** (`3.016 ms` filtered HNSW) |
| **B7 Stale-Context Contradiction (LLM JSON)** | Direct `0/4` · Headroom `0/4` (obeys stale read) | **`sfoltire 4/4`** (ledger overrides stale read); `24` concurrent writers `146 ms`, `4`-hop recursive `STALE`, `CLAIMED` isolation & live-pin retention `515+` rows `PASS` |

---

## Universal Self-Healing Embedder (`SFOLTIRE_EMBED_MODEL=auto`)

`embed.rs` decouples the gateway from hardcoded embedding checkpoints or quantizations:

- **Auto-Discovery & Strict Fallback:** With `SFOLTIRE_EMBED_MODEL=auto` (or on HTTP `404`), `sfoltire` queries `/health` and `/v1/models`, pins `resolved_model`, and retries strict OpenAI HTTP `400`/`422` servers without custom extension fields while applying query instructions client-side.
- **4 Instruction Families:** Automatically selects between `instruct-query-only` (Harrier, Qwen3-Embedding, GTE-Qwen, E5-Mistral), `nomic-asymmetric`, `e5-asymmetric`, and `symmetric` (BGE, MiniLM, Jina, Snowflake, OpenAI).
- **Quantization-Invariant Space Tracking:** `embed_space_signature` strips repo namespaces and quantization tags (`-onnx`, `-gguf`, `-q4_k_m`, `-int8`, `-fp16`, `-bf16`). Changing quantization preserves cached vectors; changing checkpoints or dimensions invalidates stale vectors and triggers background re-embedding. Smaller embeddings (`384/512/768d`) are L2-normalized and zero-padded to `halfvec(1024)` with exact cosine invariance.

---

## Layout

```text
migrations/001_init.sql          Consolidated schema (PG17 + pgvector halfvec(1024) + fts/fts_simple)
crates/sfoltire-core/            Pure Rust domain logic (zero I/O, 106 unit tests)
  adapters.rs                    ReasoningAdapter: qwen | deepseek | generic
  canonical.rs                   ANSI/progress/NUL normaliser, JSON structural crush, strip_hanzi
  contracts.rs                   Deterministic syntax/drift checks & live clock macros
  fusion.rs                      Weighted Reciprocal Rank Fusion (RRF)
  graph.rs                       Personalized PageRank over code_edges (power iteration)
  refold.rs                      Error-prioritized ReFold, k=3 per kind, strides, adaptive valve, hysteresis
  semantic.rs                    Cosine similarity, paragraph segmentation, MMR, loop detection
  types.rs                       Canonical types (FoldedBlock, BlockKind, UsageReport)
crates/sfoltire-gateway/         Pure-Rust TLS (rustls, zero OpenSSL) gateway + DB + indexer + MCP + UI
  db/{store,search,truth,models,introspect}.rs
  proxy/{server,sse,rescue,loop_break,thinking}.rs
  embed.rs                       Universal self-healing OpenAI-compatible embedding client
  indexer.rs  treesitter.rs      Incremental per-file AST/doc indexing & passive syntax diagnostics
  media.rs                       4K image downscaling + bounded short-video keyframe extraction
  watch.rs                       notify + 300 ms debounce multi-root watcher
  mcp_server.rs                  MCP stdio server (8 tools)
  web.rs  static/{index.html,styles.css,app.js}   Zero-CDN embedded Web UI
  bench.rs  config.rs  settings.rs  activity.rs  service.rs  error.rs  main.rs
docs/index.html                  Single-file trilingual RTX 3090 benchmark dossier
```

---

## Setup

### Option A — Cross-Platform Docker Compose (Linux / Windows / macOS)

`docker-compose.yml` uses bridge networking with `host.docker.internal:host-gateway` (no Linux-only `network_mode: host`) and compiles cleanly with `rustls` (zero OpenSSL system dependencies):

```bash
cp .env.example .env
docker compose up --build      # PostgreSQL 17 (pgvector) on :5434 + sfoltire on :8083
```

### Option B — Native Host Build

Expects PostgreSQL 17 with `vector` and `pg_trgm` installed in both the target database and `template1` (so `#[sqlx::test]` throw-away DBs inherit both extensions):

```bash
export DATABASE_URL='postgres://sfoltire:CHANGE_ME@127.0.0.1:5433/sfoltire'
export SFOLTIRE_UPSTREAM='http://127.0.0.1:8080/v1'
export SFOLTIRE_EMBED_URL='http://127.0.0.1:8082'
export SFOLTIRE_EMBED_MODEL='auto'

cargo build --release --workspace
./target/release/sfoltire migrate
./target/release/sfoltire serve --watch . --project myproject
```

---

## HTTP API & CLI

### CLI Subcommands

```text
sfoltire serve    [--bind 127.0.0.1:8083] [--no-migrate] [--watch DIR[:PROJECT]]...
sfoltire migrate
sfoltire index    <root> [--project P] [--no-embed] [--prune] [--force]
sfoltire watch    <root> [--project P] [--no-embed] [--debounce-ms 300] [--no-initial]
sfoltire mcp
sfoltire query    <text> [--project P] [--top-k N] [--kinds a,b] [--path-prefix P] [--json] [--no-ppr]
sfoltire bench    [--rows 5000] [--iterations 50] [--top-k 10] [--keep] [--json]
sfoltire hygiene  [--json] [--strict]
```

### HTTP Endpoints (`127.0.0.1:8083`)

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/`, `/styles.css`, `/app.js`, `/favicon.ico` | Embedded zero-CDN Web UI |
| `GET` | `/health` | DB, active embedder metadata (`resolved_model`, `model_family`, `space_signature`), upstream ceiling, flags |
| `GET` | `/v1/models` | Upstream `/models` proxy |
| `POST` | `/v1/chat/completions` | OpenAI-compatible proxy (`ReFold`, KV prefix preservation, rescue, loop break, SSE tee) |
| `GET` / `POST` / `DELETE` | `/v1/projects`, `/v1/projects/{project}` | Multi-KB project registration, activation, and deletion |
| `POST` | `/v1/projects/{project}/reembed`, `/v1/projects/{project}/graph` | Background re-embedding & dependency graph rebuild (`GET` inspects graph) |
| `GET` / `POST` / `DELETE` | `/v1/sessions`, `/v1/sessions/clear`, `/v1/sessions/{id}`, `/v1/sessions/{id}/messages` | Session lifecycle, metrics & turn history |
| `GET` / `DELETE` | `/v1/blocks`, `/v1/blocks/{mem_id}` | Episodic block browser & deletion |
| `POST` | `/v1/search`, `/v1/inspect` | 4-leg hybrid retrieval (`fts`, `trgm`, `vector`, `ppr`) & AST code inspection |
| `GET` | `/v1/memory/{mem_id}` | Expand a folded `mem:...` block |
| `GET` / `POST` / `DELETE` | `/v1/truth`, `/v1/truth/{id}`, `/v1/blackboard` | Epistemic truth ledger queries, assertions, and multi-agent stats |
| `GET` / `POST` | `/v1/settings`, `/v1/settings/test`, `/v1/activity`, `/v1/diagnostics`, `/v1/index`, `/v1/db/reset` | Live configuration, connectivity tests, live health diagnostics, HTTP indexing, DB reset |

### Optional Bearer Authentication (`LAN`)

Loopback access (`127.0.0.1`) runs without auth by default. Set `SFOLTIRE_API_TOKEN` (or alias `SFOLTIRE_API_KEY`) to enforce `Authorization: Bearer <token>` on all API and proxy routes while keeping `/health` and the static UI shell readable (the Web UI prompts once on `401`). When binding to a non-loopback address without a token configured, `sfoltire serve` logs an explicit startup warning.

---

## MCP Server (`8` Tools)

Run `sfoltire mcp` (stdio JSON-RPC) and attach it to any MCP-compatible coding agent (`Pi`, `opencode`, etc.):

| Tool | Role |
| --- | --- |
| `recall_memory` | Surgical or batch expansion of folded `mem:...` stubs (`grep`, line ranges, `max_chars`) |
| `search_hybrid` | 4-leg retrieval (`FTS english+simple` + `trigram` + `halfvec(1024)` + `PPR`) with truth-status annotations |
| `list_projects` | List indexed Knowledge Bases and block/embedding/fact counts |
| `upsert_project` | Create/activate a project KB from workspace files (`index_root`) or inline documents |
| `truth_query` | Query live `VERIFIED_TRUE`/`FALSIFIED` facts, `STALE` alerts, and history |
| `report_fact` | Record `CLAIMED` (never overwrites `VERIFIED_TRUE`), `VERIFIED_TRUE` (atomic supersede), or `FALSIFIED` |
| `blackboard_stats` | Inspect multi-agent blackboard activity by agent/model |
| `code_inspect` | Full AST symbol reconstruction (`symbol`), call/import graph (`neighbors`), file `outline` + `tree-sitter` diagnostics, and `similar` |

---

## Key Environment Variables

See [`.env.example`](.env.example) for the starter template. Commonly tuned flags:

- `DATABASE_URL`, `SFOLTIRE_BIND`, `SFOLTIRE_API_TOKEN` / `SFOLTIRE_API_KEY`, `SFOLTIRE_PROJECT`
- `SFOLTIRE_UPSTREAM`, `SFOLTIRE_UPSTREAM_MAX_CTX`, `SFOLTIRE_THINKING_TOGGLE_MODE` (`auto|tabby|llamacpp|openai_effort|ollama|none`)
- `SFOLTIRE_EMBED_URL`, `SFOLTIRE_EMBED_MODEL` (`auto`), `SFOLTIRE_EMBED_DIM` (`1024`), `SFOLTIRE_EMBED_DISABLED`
- `SFOLTIRE_PRESERVE_PREFIX_BELOW_WATERMARK` (`true`), `SFOLTIRE_REFOLD_ACTIVATE_PCT` (`0.45`), `SFOLTIRE_REFOLD_KEEP` (`3`), `SFOLTIRE_REFOLD_STRIDE` (`3`)
- `SFOLTIRE_LENGTH_RESCUE` (`true`), `SFOLTIRE_LENGTH_RESCUE_MAX_TOKENS` (`1600`), `SFOLTIRE_LOOP_BREAK` (`false`, enable for long streaming reasoning guards)
- `SFOLTIRE_MAX_IMAGE_EDGE` (`1536`), `SFOLTIRE_MAX_VIDEO_TOKENS` (`3600`), `SFOLTIRE_KEEP_RECENT_VISUALS` (`6`)
- `SFOLTIRE_WATCH`, `SFOLTIRE_INDEX_ALLOWLIST`, `SFOLTIRE_CLEAN_ALIAS`, `SFOLTIRE_HANZI_BAN`

---

## Tests & Hygiene

```bash
export DATABASE_URL='postgres://sfoltire:CHANGE_ME@127.0.0.1:5433/sfoltire'
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=8
```

```text
106 passed  sfoltire-core (unit, no DB)
 58 passed  sfoltire-gateway lib (unit)
 52 passed  sfoltire-gateway tests/gateway.rs (#[sqlx::test] against PostgreSQL 17)
  2 passed  sfoltire-gateway tests/hygiene.rs (zero secrets/home paths/LAN IPs/innerHTML)
  5 passed  sfoltire-gateway tests/rescue.rs
```

---

## Known Limitations

- **Single-process embedding queue:** background embedding jobs stay in-memory inside the `serve` process; multi-replica deployments require an external queue.
- **1024d PostgreSQL ceiling:** `halfvec(1024)` transparently pads smaller vectors (`384/512/768d`) and truncates >1024d models; models wider than `1024d` without truncation require updating the column type.
- **Standalone `watch` CLI takes one root:** `sfoltire serve --watch` supports multiple `DIR:PROJECT` specs, whereas `sfoltire watch <root>` tracks one root.
- **`tail_truth` matching scope:** global cross-lingual pins fire unconditionally via `pin:*`/`live_*`/`override_*` predicates, while unpinned facts rely on UTF-8 lexical overlap with the active user turn.
- **Single static bearer token:** suitable for loopback and trusted LAN access, not multi-tenant RBAC.
