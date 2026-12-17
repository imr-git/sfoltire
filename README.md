**English** | [Español](README.es.md) | [中文](README.zh.md)

# sfoltire

[![CI](https://github.com/jonidimo/sfoltire/actions/workflows/ci.yml/badge.svg)](https://github.com/jonidimo/sfoltire/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/jonidimo/sfoltire)](https://github.com/jonidimo/sfoltire/releases) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) ![rustls, zero OpenSSL](https://img.shields.io/badge/Rust-rustls%20%C2%B7%20zero--OpenSSL-orange?logo=rust) [![Benchmark Dossier](https://img.shields.io/badge/Benchmark%20Dossier-interactive-blue)](https://jonidimo.github.io/sfoltire/)

A local, OpenAI-compatible **Context Gateway**, **4-Leg Hybrid RAG** and **Bi-Temporal Truth Ledger** built in Rust + PostgreSQL 17 (`pgvector`). It keeps long autonomous coding and multimodal agent sessions alive on a single consumer GPU (e.g. RTX 3090, 24 GB) where KV-cache limits (`106K–131K` tokens) otherwise end in `HTTP 400 context_length_exceeded`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ui-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/ui-light.png">
    <img alt="sfoltire web UI" src="docs/assets/ui-light.png" width="900">
  </picture>
</p>

## Headline Benchmarks

Measured on an RTX 3090 (24 GB) with Qwen4-35B-A3B (TabbyAPI EXL3, 131K ctx) and Qwen3.8-27B (llama.cpp, 106K ctx). Numbers come straight from the dossier.

<p align="center"><img src="docs/assets/benchmarks-hero.svg" alt="B5 overflow 8/8 vs 0/8, B2 peak 29.8K vs 98.9K, B7 4/4 vs 0/4" width="900"></p>

| Suite | Direct | Headroom | **sfoltire** |
| --- | --- | --- | --- |
| **B5** True overflow (185K raw > 131K) | `0/8` (HTTP 400) | `0/8` (HTTP 400) | **`8/8`** (41.4K peak) |
| **B2** Peak context (~65K Python code) | `98.9K` | `97.8K` | **`29.8K`** (-69.8%) |
| **B1** Sum tokens (deterministic code + fuzz + JSON, Qwen4) | `59.1K–66.5K` sum (`23.3K–26.5K` peak, `8/8`) | `39.3K–49.3K` sum (`-25.9%` to `-33.5%`, `14.9K–19.0K` peak, **`0/8 FAIL`** on `xhigh`) | **`4.0K–8.0K` sum** (`-87.7%` to `-93.8%`, `1.4K–3.6K` peak, `8/8` on low/xhigh and Qwen4 off) |
| **B4** Real agent (Pi 1.10.0, `n=1`) | `9/9` | — | **`9/9`** (8/8 unittest + `EP-8841`) |
| **B6** Hybrid search | FTS `R@1 0.20` | — | **`R@1 0.20 → 0.76` / MRR `0.813`** |
| **B7** Stale-context contradiction | `0/4` | `0/4` | **`4/4`** |

### 👉 [**Open the interactive benchmark dossier**](https://jonidimo.github.io/sfoltire/) — trilingual, dark/light, zero external CDNs

## Quickstart (installer, Docker, or native binary)

**Windows 10 / 11 / LTSC (PowerShell)** - the installer detects Docker/WSL, PostgreSQL, local LLM ports and coding harnesses, verifies the release SHA-256, and offers a numbered menu (**[1] Full Native Install** — portable PostgreSQL 17 + pgvector under `%LOCALAPPDATA%\Programs\sfoltire`, no Docker and no Administrator rights; **[2] Full Docker Stack**; native binary + tray only, harness integration, local embedder picker, install-missing-tools, the WSL2 + Docker Engine helper on builds that cannot run Docker Desktop, and **[u] Uninstall**). Every menu and prompt accepts `b` to go back:

```powershell
irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.ps1 | iex
```

Inspect first if you prefer:

```powershell
irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.ps1 -OutFile install.ps1
notepad install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

**Linux / macOS** - same menu (Docker stack first, then the native binary in `~/.local/bin`, harness integration):

```bash
curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.sh | bash
# inspect first:
curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.sh -o install.sh
less install.sh && bash install.sh
```

**Full Native mode (zero Docker, zero admin).** On Windows run the installer from a normal, non-elevated PowerShell (`initdb.exe` refuses Administrator tokens) and choose `[1]`: it downloads SHA-256-verified release binaries plus the pinned EDB PostgreSQL 17.12 portable zip, extracts pgvector built by our own release workflow (never a third-party `vector.dll`), initializes a cluster in `%LOCALAPPDATA%\sfoltire\pgdata` with `--encoding=UTF8 --locale=C` and a randomly generated password (re-running never wipes existing data or the `.env` password), optionally configures a local `llama-server` embedder, runs `sfoltire migrate`, installs Start Menu shortcuts and launches the tray — which then supervises the portable PostgreSQL and embedder and stops PostgreSQL only via `pg_ctl stop -m fast`. On Linux/macOS the native path installs PostgreSQL 17 + pgvector through the PGDG apt repository (Debian/Ubuntu) or Homebrew for PostgreSQL with pgvector v0.8.7 built from source against it (macOS; the Homebrew pgvector formula only targets newer PostgreSQL majors).

**Uninstall (1 command).** Windows: menu `[u]` in `install.ps1`, the Start Menu **Uninstall sfoltire** shortcut, or `irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/uninstall.ps1 | iex` (`-Purge` also deletes user data). Linux/macOS: menu `[u]`, or `curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/uninstall.sh | bash` (`--purge` deletes `~/.sfoltire`). Both stop only the processes sfoltire itself started, run `sfoltire integrate --uninstall --all`, remove shortcuts and PATH entries, and keep user data unless you confirm `[y/N]` (default No) or pass `-Purge`/`--purge`.

**Docker Compose (any OS)**

```bash
git clone https://github.com/jonidimo/sfoltire.git
cd sfoltire
cp .env.example .env   # set SFOLTIRE_UPSTREAM to your local LLM
docker compose up -d
```

**PowerShell (Windows, Docker Desktop)**

```powershell
git clone https://github.com/jonidimo/sfoltire.git
cd sfoltire
Copy-Item .env.example .env
docker compose up -d
```

Then open `http://localhost:8083` (Web UI) and point your coding agent (`pi`, `opencode`, Hermes, ...) to `http://localhost:8083/v1`. The first boot downloads ~2.3 GB of `bge-m3` weights (cached in a Docker volume).

> [!IMPORTANT]
> **Windows + Docker Desktop host connectivity.** For `host.docker.internal` to reach your local LLM, enable **"Serve on Local Network"** in LM Studio, or run `llama-server` / TabbyAPI with `--host 0.0.0.0`, and allow the app on **private networks** in Windows Firewall.
>
> **Thin laptop?** Run the LLM on another machine: `SFOLTIRE_UPSTREAM=http://<LAN-LLM-IP>:8080/v1`.

**Native binaries:** `.exe` (Windows), Linux and macOS archives are published in [GitHub Releases](https://github.com/jonidimo/sfoltire/releases). Run Postgres + embedder with `docker compose up -d postgres embedder`, then `sfoltire migrate && sfoltire serve`.

```text
 Cline · Roo Code · OpenCode · Pi · MinAgent · Cherry Studio · Open WebUI
        └──► sfoltire :8083  (context gateway · RAG · ReFold · blackboard)
                └──► Ollama · LM Studio · llama.cpp · TabbyAPI (:8080 / :1234 / :11434)
        point every client's OpenAI base URL at http://127.0.0.1:8083/v1
```

> **OpenCode + Ollama:** keep OpenCode's native `ollama` provider untouched and add a separate `sfoltire` provider whose `baseURL` is `http://127.0.0.1:8083/v1`; overriding `ollama`'s own `baseURL` breaks `/api/tags` discovery (`UnsupportedPackageError`). Existing sessions must run `/models` once to pick the new provider.
>
> **Ollama returns HTTP 400 for long chats:** its OpenAI facade defaults to 4096 tokens whatever the model window, so start `ollama serve` with `OLLAMA_CONTEXT_LENGTH=32768` (or your real window); sfoltire reads the live value from `/api/ps`.

## How sfoltire Compares to the Ecosystem

| Layer | Examples | How it works | Relationship |
| --- | --- | --- | --- |
| CLI output filter | `RTK` | Filters command stdout before it reaches the agent | Complementary |
| MCP plugins | `Context Mode`, `LeanCTX` | Agent-side tools/hooks the agent must opt into | Different layer |
| Transparent HTTP gateway | `Headroom` | Zero-plugin OpenAI-compatible proxy | Same layer |
| Transparent HTTP gateway | **`sfoltire`** | Same proxy model, tuned for single 24 GB local GPUs: KV-prefix preservation below the watermark, local media rescue, PostgreSQL 17 epistemic blackboard | — |

## Honest Limitations & v0.2 Roadmap

- **Top-K, not global counting:** hybrid search returns the most relevant chunks; exhaustive counting/aggregation (SQL / map-reduce tools) is planned for v0.2.
- **Anti-loop event ledger** to detect and break agent loops.
- **External benchmarks:** `LongMemEval`, `NoLiMa`, `RULER`.
- **Optional audio folding.**
- Requires PostgreSQL 17 + `pgvector` and an OpenAI-compatible embedding endpoint. The `B4` result is a single run (`n=1`).

---

# Full reference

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

| Suite | Direct Proxy | Headroom `0.46.0` (`--mode cache`) | **sfoltire** |
| --- | --- | --- | --- |
| **B5 True Overflow (`185K+ > 131K`)** | `0/8` (`HTTP 400` at Turn 3, `185K`) | `0/8` (`HTTP 400` at Turn 3, `177K`) | **`8/8 PASS`** (`41.4K–42.5K` peak across 4 turns) |
| **B2 Multi-Module Code (`~65K` + WAL + JSON)** | `96.4K–98.9K` peak (`31s–111s`) | `0.0%` tok reduction on Qwen3.8 (`--mode cache` passthrough); `0/8` on Qwen4 B1 `xhigh` (`0/8` across all 3 arms on Qwen3.8 `off`) | **`29.8K–32.4K` peak** (`-66.8%` to `-69.8%`, `8 ReFolds / 0 LLM compactions` audited on Qwen4 `off`, `8/8` on `low`/`xhigh`, up to `3.9x` faster) |
| **B4 Real Autonomous Agent (`Pi 1.10.0`, `n=1`)** | `9/9` (`81.8%` KV Qwen4 `low`, `83.6%` `xhigh`) | — | **`9/9`** (`8/8 unittest` + `EP-8841`; Qwen4 `xhigh`: **`83.7%` KV cache**, `+4.5%` sum, `+22.9%` peak, `23.99s`; Qwen4 `low`: `55.2%` KV, `+5.1%` sum, **`-20.1%` peak**, `16.29s`; pre-flag Qwen3.8: `12.0%`–`60.9%` KV, `-0.2%` to `-15.3%` sum) |
| **B3 Media (4K PNG + 3s MP4) & Grammar** | MP4 `HTTP 422` on TabbyAPI; `2,692` tok Qwen3.8 | MP4 `HTTP 422` on TabbyAPI (`--no-cache` Qwen4 re-run: `1.473s` grammar, `6.058s` 4K PNG) | **MP4 rescued `HTTP 200` (`1,131` tok, `<=3` frames `<=4s`)**; Qwen3.8 MP4 `3,211` tok (`+19.3%` frame-normalization trade-off); 4K PNG `-83.6%` Qwen4; Pydantic strict `PASS` |

### 4-Leg Hybrid Search Ablation (B6) & Epistemic Truth Verifier (B7)

| Benchmark | Isolated / Baseline Arms | **sfoltire Full Stack** |
| --- | --- | --- |
| **B6 Ablation (`290` blocks, `25` hard queries, warm-cache parity)** | SQL `EXPLAIN ANALYZE`: `fts_only` `R@1 0.200` (`0.18 ms`) · `trgm_only` `0.440` (`1.33 ms`) · `vector_only` `0.320` (`0.63 ms` SQL; `1.59 ms` warm / `189.11 ms` cold +embed); `hybrid_3leg_noppr` `R@1 0.760`, `R@5 0.880`, `MRR 0.807` (`6.18 ms` warm E2E) | **`hybrid_4leg_ppr`: `R@1 0.760`, `R@5 0.880`, `MRR 0.813`** (`6.14 ms` warm E2E P50 / `~5.18 ms` est. SQL+GW; `5/5` truth demotion; PPR marginal gain `+0.006` MRR, `0.000` Δ R@1/R@5, `Graph 2-Hop 0.40@5` / `MRR 0.167`; standalone embed `188.48 ms` cold / `0.96 ms` warm P50) |
| **B6 5,000-Row Synthetic Scale (`2,500` edges)** | `fts` `54.857 ms` · `trgm` `13.090 ms` · `hnsw` `11.961 ms` | **`hybrid_4way`: `78.396 ms` P50 / `80.263 ms` P95** (`3.016 ms` filtered HNSW) |
| **B7 Stale-Context Contradiction & Probes (`T1–T6b`)** | Direct `0/4` · Headroom `0/4` (obeys stale read) | **`sfoltire 4/4` LLM contradiction**; `T1–T5 PASS` (`24` concurrent writers, `CLAIMED` isolation, `FALSIFIED` tombstone, `4`-hop recursive `STALE`, English UTF-8 `tail_truth` overlap); **`T6a PASS`** (live-first `LIMIT 1000` + `+30` pin tokens alongside client `system` prompt after `515+` superseded rows); **`T6b PARTIAL (low PASS / off FAIL)`** (Qwen4 `low` outputs `"Ed25519"`, `off` refuses `"Ed25519"` as encryption and answers `"UNKNOWN"`, identical on direct `:8080`) |

> **Baseline Disclosure & Research Grounding:** `Headroom 0.46.0` ran on `:8084` with default proxy flags (`--mode cache`, `Optimization: ENABLED`, `Caching: ENABLED`, `Code-Aware: ENABLED`, `Memory: DISABLED`), explaining `0.0%` token reduction on B2 Qwen3.8 (`--mode cache` freezes prior plain-text turns) and was re-run with `--no-cache` for B3 Qwen4 (`Qwen3.8` B3 kept default caching). Design grounded in *LocAgent* (ACL 2025), *RepoGraph* (ICLR 2025, `+32.8% average relative improvement`), *CodexGraph* (NAACL 2025), and *The Complexity Trap* (DL4C Workshop @ NeurIPS 2025, JetBrains Research).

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
  integrate.rs                   Harness auto-detection + MCP/Agent Skill merge (JSON/JSONC)
scripts/install.sh               Interactive Linux/macOS installer (binary, Docker, harnesses)
scripts/install.ps1              Interactive Windows 10/11 LTSC installer (+ WSL2 helper)
scripts/uninstall.sh             Linux/macOS uninstaller (--purge removes ~/.sfoltire data)
scripts/uninstall.ps1            Windows uninstaller (-Purge removes LOCALAPPDATA data)
docs/index.html                  Single-file trilingual RTX 3090 benchmark dossier
```

---

## Setup

### Option A — Cross-Platform Docker Compose (Linux / Windows / macOS)

`docker-compose.yml` uses bridge networking with `host.docker.internal:host-gateway` (no Linux-only `network_mode: host`) and compiles cleanly with `rustls` (zero OpenSSL system dependencies):

```bash
cp .env.example .env
docker compose up --build      # PostgreSQL (:5433) + embedder (:8082) + sfoltire (:8083)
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

### Option C — Windows without Docker (Windows 10/11 LTSC / native `.exe`)

Docker Desktop now requires Windows 10 22H2 (build 19045) or Windows 11 23H2+, so on **Windows 10 LTSC 2021** (`21H2`, build `19044`) the installer stops with *"We've detected that you have an incompatible version of Windows"*. LTSC 2021 has no 22H2 feature update. You can still run everything natively:

1. Download `sfoltire-windows-x86_64.zip` from [Releases](https://github.com/jonidimo/sfoltire/releases) and unzip it, e.g. to `C:\sfoltire`.
2. Copy `.env.example` to `.env` next to `sfoltire.exe`. It is loaded automatically at startup (real environment variables always win); `DATABASE_URL` is the only value that must point somewhere real.
3. Provide PostgreSQL 17 with `pgvector` + `pg_trgm` (pick one):
   - **Server on your LAN (no local install):** `DATABASE_URL=postgres://<user>:<password>@<LAN-IP>:5433/sfoltire`
   - **Native PostgreSQL 17 on Windows:** run the EDB installer, then build `pgvector` with the Visual Studio C++ tools and `nmake` (`set PGROOT=C:\Program Files\PostgreSQL\17`, `nmake /F Makefile.win`, `nmake /F Makefile.win install`). The migrations create the extensions, so the database user needs permission to `CREATE EXTENSION`, or run `CREATE EXTENSION vector; CREATE EXTENSION pg_trgm;` once as the `postgres` superuser in the target database **and** in `template1`.
4. Point the two OpenAI-compatible endpoints at your servers (local or LAN):
   - `SFOLTIRE_UPSTREAM=http://127.0.0.1:8080/v1` (llama.cpp, LM Studio, Ollama, TabbyAPI, ...)
   - `SFOLTIRE_EMBED_URL=http://127.0.0.1:8082` (for example `llama-server --embedding`) or `SFOLTIRE_EMBED_DISABLED=true` to start without the vector leg.
   - `host.docker.internal` does not exist without Docker: use `127.0.0.1` or the machine's LAN IP.
5. Run it from PowerShell (double-clicking the `.exe` now prints the commands and waits for Enter instead of closing instantly):

   ```powershell
   .\sfoltire.exe migrate
   .\sfoltire.exe serve
   ```

6. Open `http://127.0.0.1:8083`.
7. Optional: double-click **`sfoltire-tray.exe`** for silent background mode. It shows a live tray status icon (green = online + DB OK, amber = starting/degraded, red = stopped), supervises `sfoltire.exe serve` without leaving orphan processes, and its right-click menu offers `Open Web UI`, `Run Doctor`, logs/`.env`, Start Menu shortcut install/remove and a **Start with Windows** toggle.

`ffmpeg` on `PATH` is only needed for video inputs. If PostgreSQL, the LLM or the embedder live on another machine, point all three URLs at that host and open ports `5433`, `8080` and `8082` in its firewall.

### Option D — Prebuilt Docker image (fastest)

`docker compose up -d` pulls `ghcr.io/jonidimo/sfoltire:latest` (published on every `v*` release) instead of compiling Rust on your machine. To build from this checkout instead, comment `image:` and uncomment `build: .` in `docker-compose.yml`.

### First-run setup: `sfoltire doctor` and `sfoltire init`

```bash
sfoltire doctor   # read-only: DB + pgvector/pg_trgm, embedder, upstream, docker/ffmpeg
sfoltire init     # interactive wizard, writes .env (TTY only)
```

`doctor` exits `0` when ready, `1` with warnings (for example a missing `ffmpeg` or an optional embedder), and `2` when PostgreSQL is unreachable. It never prints passwords: the database URL is masked.

`init` detects local Postgres, embedder and LLM ports, then offers four topologies:

| # | Topology | What runs where |
| --- | --- | --- |
| 1 | All-in-One Local | Postgres + embedder + LLM on this machine |
| 2 | Local Memory + LAN LLM | local Postgres + embedder, LLM on the LAN |
| 3 | Thin LAN Client | Postgres + embedder + LLM all on a LAN host (zero-install client) |
| 4 | Minimal / No-Embedder | local Postgres + LLM, `SFOLTIRE_EMBED_DISABLED=true` |

Topology 3 is the zero-install path: a laptop can use a server on the LAN without installing PostgreSQL, an embedder or a model locally. `init` refuses to run without a TTY; `serve` and `mcp` never prompt.

### Connect your coding harness: `sfoltire integrate`

```bash
sfoltire integrate                          # numbered menu of detected harnesses
sfoltire integrate --all                     # every detected harness
sfoltire integrate --harness opencode --dry-run
sfoltire integrate --uninstall               # remove only the sfoltire entries
```

It detects OpenCode, Claude Code, Pi, Hermes, Antigravity, Cursor, LM Studio and a project-local MinAgent (`.minagent/mcp.json`) in their standard config directories, installs the portable Agent Skill at `~/.agents/skills/sfoltire/SKILL.md` for pi/opencode (the same `skills/sfoltire/SKILL.md` shipped in this repo, embedded in the binary; `--no-skill` skips it), and merges the `sfoltire` MCP server (`sfoltire mcp`, with `cwd` pinned to the binary directory) into each harness config without clobbering other providers or MCP servers. Every modified file is backed up to `<file>.bak` first; the edit is surgical — only the `sfoltire` entry is added or refreshed, so comments, unrelated keys, formatting and any extra fields already inside that entry (`environment`, `timeout`, ...) are preserved. For Pi it prints the `http://127.0.0.1:8083/v1` provider snippet (plus the `sfoltire query` CLI fallback). For OpenCode it prints a copy-ready `sfoltire` provider block for that same URL and warns not to touch the native `ollama` provider. For Hermes it prints a non-destructive YAML snippet that routes it through sfoltire and raises/disables Hermes' internal compaction so the two compressors do not fight. `--dry-run` previews, `--uninstall` removes only the sfoltire entries, and it never prompts when stdin is not a TTY.

> **Windows 10/11 LTSC + Docker:** Docker Desktop does not install on LTSC 2021. Use WSL2 with Docker Engine inside the distro (run `docker compose up -d` from the mounted repo), or the native `.exe` path above. `scripts/install.ps1` option `[6]` (only shown on builds that cannot run Docker Desktop: Windows 10 before 22H2, Windows 11 before 23H2) automates the WSL2 + Ubuntu 24.04 + Docker Engine setup.

---

## HTTP API & CLI

### CLI Subcommands

```text
sfoltire serve    [--bind 127.0.0.1:8083] [--no-migrate] [--watch DIR[:PROJECT]]...
sfoltire migrate
sfoltire doctor
sfoltire init     [--force]
sfoltire integrate [--all] [--dry-run] [--uninstall] [--harness NAME] [--no-skill]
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
- `SFOLTIRE_STREAM_IDLE_TIMEOUT_SECS` (`120`, `0` = disabled): per-chunk SSE idle watchdog; a stalled upstream is closed with a synthetic `finish_reason: "length"`.
- `SFOLTIRE_LOOP_MAX_REASONING_CHARS` (`32000`, `0` = unlimited): runaway-reasoning ceiling when `loop_break` is enabled; falls back to the pure-Rust lexical detector on same-host Ollama/LM Studio setups.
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
 63 passed  sfoltire-gateway lib (unit)
 54 passed  sfoltire-gateway tests/gateway.rs (#[sqlx::test] against PostgreSQL 17)
  2 passed  sfoltire-gateway tests/hygiene.rs (zero secrets/home paths/LAN IPs/innerHTML)
  5 passed  sfoltire-gateway tests/rescue.rs
```

---

## Detailed v0.1 Limitations

- **No exhaustive global counting / aggregation (`v0.1 → v0.2`):** Top-K hybrid search retrieves the most relevant chunks (`k`) rather than scanning/counting every row across an entire workspace or dataset; dedicated SQL aggregation / map-reduce tools are planned for `v0.2`.
- **PostgreSQL 17 + `pgvector` + embedding endpoint required (`v0.1`):** episodic memory, bi-temporal truth tracking, and 4-leg hybrid search require PostgreSQL 17 (`vector`, `pg_trgm`) and an OpenAI-compatible embedding server.
- **Single-process embedding queue:** background embedding jobs stay in-memory inside the `serve` process; multi-replica deployments require an external queue.
- **1024d PostgreSQL ceiling:** `halfvec(1024)` transparently pads smaller vectors (`384/512/768d`) and truncates >1024d models; models wider than `1024d` without truncation require updating the column type.
- **Standalone `watch` CLI takes one root:** `sfoltire serve --watch` supports multiple `DIR:PROJECT` specs, whereas `sfoltire watch <root>` tracks one root.
- **`tail_truth` matching scope:** global cross-lingual pins fire unconditionally via `pin:*`/`live_*`/`override_*` predicates, while unpinned facts rely on UTF-8 lexical overlap with the active user turn.
- **Single static bearer token:** suitable for loopback and trusted LAN access, not multi-tenant RBAC.

