# sfoltire

A context gateway and episodic memory daemon for local agents. It is an
OpenAI-compatible proxy that forwards traffic to TabbyAPI without modifying it,
stores the conversation in PostgreSQL, and makes it available again through
hybrid search, a code graph, and a ledger of facts.

It runs next to the existing stack:

| Service | Port | Role |
| --- | --- | --- |
| TabbyAPI (Qwen4-35B) | `8080` | untouched, the gateway only acts as a client |
| Harrier CPU embeddings ([evorepair-studio](https://github.com/jonidimo/evorepair-studio)) | `8082` | untouched, the gateway only acts as a client |
| **sfoltire** | **`8083`** | this project |
| PostgreSQL 17 cluster `sfoltire` | `5433` | separate cluster, the system one on `5432` is not touched |

No GPU or VRAM is used: embeddings come from the CPU service that was already
there.

---

## What happens in one run

1. A client talks to `127.0.0.1:8083` as if it were TabbyAPI.
2. The gateway rewrites `messages` before forwarding: the newest `k=3` blocks of
   each kind (`think`, `tool`, `bash`, ...) stay inline, the rest are folded
   into a one-line stub and their full content goes to `memory_blocks`.
3. The model response is forwarded byte by byte (SSE included, no
   re-serialisation) while an async tee accumulates the stream to extract
   `usage`, TTFT, and tok/s, and to persist the turn.
4. Folded and answered content stays searchable through four legs at once, and
   the agent can expand any stub by its `mem_id`.

---

## Layout

```
migrations/001_init.sql          base schema (PG17 + pgvector 0.8)
migrations/002_incremental.sql   indexed_files + lookup (project, path, mem_id)
crates/sfoltire-core/            pure domain, no I/O: 70 tests
  canonical.rs                   deterministic normaliser + strip_hanzi
  refold.rs                      ReFold k=3, milestone stride, adaptive valve
  semantic.rs                    cosine, segmenter, MMR, loop detector
  adapters.rs                    ReasoningAdapter: qwen | deepseek | generic
  graph.rs                       personalised PageRank over code_edges
  fusion.rs                      weighted RRF
  types.rs                       FoldedBlock, BlockKind, UsageReport
crates/sfoltire-gateway/         everything that touches disk/network/DB
  db/{store,search,truth,models,introspect}.rs
                                 queries; introspect backs the read API/UI
  indexer.rs  treesitter.rs      incremental per-file indexing -> blocks + edges
  watch.rs                       notify + 300 ms debounce, multi-root specs
  proxy/{server,sse,rescue,loop_break}.rs
                                 axum, SSE passthrough, length rescue, loop break
  service.rs                     Gateway: prune_chat_request, record_*, search
  web.rs  static/{index.html,styles.css,app.js}
                                 embedded zero-CDN UI
  mcp_server.rs                  MCP server over stdio (4 tools)
  bench.rs                       synthetic per-leg benchmark
  main.rs                        CLI
```

`sfoltire-core` depends on neither `sqlx` nor `axum`, so it can be tested
without a database.

---

## Setup

The cluster and extensions already exist on this machine. From scratch:

```bash
# separate cluster on 5433; the system one on 5432 is untouched
sudo -u postgres /usr/lib/postgresql/17/bin/initdb -D /var/lib/postgresql/17/sfoltire
sudo -u postgres /usr/lib/postgresql/17/bin/pg_ctl -D /var/lib/postgresql/17/sfoltire \
    -o "-p 5433 -k /tmp" start
sudo -u postgres psql -p 5433 -c "CREATE ROLE sfoltire LOGIN PASSWORD 'CHANGE_ME'"
sudo -u postgres psql -p 5433 -c "CREATE DATABASE sfoltire OWNER sfoltire"

# extensions also go into template1 so the ephemeral #[sqlx::test] databases
# inherit them (the sfoltire role is not a superuser)
for db in sfoltire template1; do
  sudo -u postgres psql -p 5433 -d $db -c "CREATE EXTENSION vector; CREATE EXTENSION pg_trgm;"
done

export DATABASE_URL='postgres://sfoltire:CHANGE_ME@127.0.0.1:5433/sfoltire'
cargo build --release --workspace
./target/release/sfoltire migrate
```

For containers, `docker compose up --build` brings up pgvector/pg17 plus the
gateway (see [Docker and CI](#docker-and-ci)).

Normal use:

```bash
# index the repo without embeddings (blocks + call/import graph)
./target/release/sfoltire index . --project sfoltire --prune --no-embed

# with embeddings from the CPU service on :8082 (512 dims)
./target/release/sfoltire index . --project sfoltire --prune

# reindex while you edit: one full scan, then inotify with a 300 ms debounce
./target/release/sfoltire watch . --project sfoltire

# or keep the watcher running next to the proxy
# (SFOLTIRE_PROJECT is the process default; without it the watcher writes to "default")
SFOLTIRE_PROJECT=sfoltire ./target/release/sfoltire serve --watch .  # 127.0.0.1:8083

# start the gateway alone
./target/release/sfoltire serve          # 127.0.0.1:8083

# point any OpenAI-compatible client at it
curl http://127.0.0.1:8083/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'x-sfoltire-project: sfoltire' \
  -d '{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hello"}]}'
```

---

## HTTP (`127.0.0.1:8083`)

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | embedded zero-CDN UI (sessions, search, truth, live self-check) |
| `GET` | `/health` | DB, embedder, upstream model, pending embeddings, DB size, active flags, watch roots |
| `GET` | `/v1/projects` | projects with block/embedding/edge/fact counters |
| `GET` | `/v1/models` | proxy to TabbyAPI |
| `POST` | `/v1/chat/completions` | proxy + ReFold + telemetry (streaming and non-streaming) |
| `POST` | `/v1/sessions` | create an explicit session |
| `GET` | `/v1/sessions?project=&limit=30` | sessions with message/token/cache/fold aggregates |
| `GET` | `/v1/sessions/{uuid}/messages?limit=100` | raw history with telemetry |
| `GET` | `/v1/blocks?project=&kind=&limit=50` | memory block metadata (no body) |
| `POST` | `/v1/search` | hybrid search (4 legs) |
| `GET` | `/v1/memory/{mem_id}` | expand a DeLoop stub |
| `GET` | `/v1/truth?subject=...&predicate=...` | current fact + history |
| `GET` | `/v1/truth?project=&status=&limit=100` | truth ledger listing (no subject) |
| `POST` | `/v1/truth` | report a fact |
| `POST` | `/v1/diagnostics` | non-destructive live check of PG17+pgvector, Harrier, TabbyAPI and one real search |
| `POST` | `/v1/index` | index a tree over HTTP |

Search:

```bash
curl -s http://127.0.0.1:8083/v1/search -H 'content-type: application/json' -d '{
  "query": "personalized pagerank code edges",
  "project": "sfoltire",
  "top_k": 5,
  "source_kinds": ["read","prose","think"],
  "path_prefix": "crates/",
  "include_ppr": true
}'
```

Every hit carries `score` (RRF) and `signals.fts/trgm/vector/ppr`, which shows
**why** it appeared, not only that it did.

Facts:

```bash
curl -s http://127.0.0.1:8083/v1/truth -H 'content-type: application/json' -d '{
  "subject": "crates/sfoltire-core/src/graph.rs",
  "predicate": "implements",
  "value": {"what": "personalized pagerank"},
  "truth_status": "VERIFIED_TRUE",
  "depends_on_paths": ["crates/sfoltire-core/src/graph.rs"],
  "evidence_ref": "cargo test graph"
}'
```

### Embedded UI

`GET /` serves a self-contained UI (`include_str!`, no CDN, no external fonts):

- status bar: project selector, TabbyAPI model, Harrier + pending embeddings,
  PostgreSQL + database size, watcher roots, active flags, dark/light toggle;
- **sessions & ReFold**: recent sessions with token/cache/fold aggregates, the
  full message list, folded stubs that expand through `/v1/memory/{mem_id}`,
  and a blocks browser with one-click "Re-index Project";
- **hybrid search**: RRF score plus per-signal bars and the raw block;
- **truth ledger**: status/subject filters and a "Report Fact" form;
- **Run Live Self-Check**: `POST /v1/diagnostics`, showing PG17 + pgvector HNSW
  latency, Harrier latency/dimension/L2 norm, the TabbyAPI model, and one real
  search broken down by `fts/trgm/vector/ppr` milliseconds.

The page polls without F5: polling is self-scheduled (no overlapping requests),
pauses while the tab is hidden, backs off when the gateway is unreachable, skips
re-rendering unchanged tables, and refreshes an executed search only when it is
older than 90 s. Background polls never flash the progress bar.

Every untrusted string (`raw_content`, reasoning, paths, symbols, evidence) is
rendered with `textContent`/DOM builders; a test enforces that `app.js` contains
no HTML-string sink.

### Optional bearer token

By default the gateway trusts loopback. Set `SFOLTIRE_API_TOKEN` to require
`Authorization: Bearer <token>` on every route except `/health` and the static
shell (`/`, `/styles.css`, `/app.js`, `/favicon.ico`). The UI prompts for the
token on the first `401` and stores it in `localStorage`.

---

## Schema

`migrations/001_init.sql`. No `BEGIN/COMMIT`: sqlx wraps it, and so does
`#[sqlx::test]`.

**`sessions`**: `id uuid`, `project`, `model`, `is_active`.

**`messages`**: raw history and per-turn telemetry: `raw_content`, `reasoning`
(kept apart from visible content), `prompt_tokens`, `cached_tokens`, `ttft_ms`,
`tok_s`, `folded_blocks jsonb` (what was folded and into which `mem_id`),
`pruned`.

**`memory_blocks`**: the memory itself

| column | detail |
| --- | --- |
| `mem_id text PK` | chat: content-addressed (16 hex, salted per project); code: stable over `(project, path, symbol, ordinal)` |
| `source_kind` | `read, bash, think, prose, tool, folded` |
| `raw_content` | the full block, never truncated |
| `folded_summary` | one-line summary (what the model saw) |
| `content_sha256 bytea` | dedupe and integrity |
| `fts tsvector` | `GENERATED ALWAYS AS to_tsvector('english', raw_content) STORED` |
| `embedding halfvec(512)` | 512 dims (the embedder returns 1024; 512 are requested) |
| `priority real` | floor that survives re-upserts |

Indexes: GIN on `fts`; trigram GIN on `path` and `symbol`; HNSW
`halfvec_cosine_ops` with `m=32, ef_construction=200`; `(project, path)`,
`(project, source_kind)`.

**`indexed_files`**: per-file state: `(project, path)` PK, `content_sha256`,
`mtime_ns`, `size_bytes`, `indexed_at`. It lets `index` and `watch` skip a file
whose `mtime` and size did not change, and detect files that disappeared from
disk.

**`code_edges`**: tree-sitter graph `(project, src, dst, edge_kind, weight)`
with a `UNIQUE` constraint on the triple and
`edge_kind in {import, call, inherit, define, use}`. `ON DELETE CASCADE` from
`memory_blocks`.

**`truth_facts`**: bi-temporal ledger: `subject`, `predicate`, `value_json`,
`truth_status`, `supersedes_id`, `depends_on_paths text[]`, `evidence_*`,
`valid_from`, `invalidated_at`. Partial unique index:

```sql
UNIQUE (project, subject, predicate)
WHERE invalidated_at IS NULL AND truth_status = 'VERIFIED_TRUE'
```

That turns "one current fact" into a database guarantee instead of a code
convention.

---

## ReFold and DeLoop

`messages` are rewritten before forwarding. Each block is classified by kind
(`read`, `bash`, `think`, `prose`, `tool`): `tool` blocks are matched by
`tool_call_id` against the previous turn's `tool_calls[].function.name`, and any
`reasoning_content`/`reasoning` the client sends back is a `think` block. Per
kind, counting from the end, the newest `keep_recent=3` stay intact and the rest
are replaced by

```
[folded:bash 412L 18234C -> mem:3f9a1c07b2d4e655]
| fn resolve_module(path: &str) -> Option<&str>
| "provider": { "base_url": "http://127.0.0.1:8082" }
```

while the full content is inserted **synchronously** into `memory_blocks`
(embeddings go to a bounded queue; if it is full they are dropped, but the
`mem_id` remains valid and the block is still reachable through FTS).

The `k=3` is per kind, not global: three `bash` dumps do not evict the file
reads the model still needs.

Before folding, `canonical.rs` strips what adds no information and breaks
context: ANSI, `\r` from progress bars, backspaces, identical line runs, pip's
`Requirement already satisfied: ...`. It is deterministic: the same input always
produces the same output and the same `mem_id`, so re-indexing does not
duplicate anything.

Code symbols, JSON/YAML, error lines, and diffs are preserved.

Stage 2 adds three refinements:

- **Milestones (`SFOLTIRE_REFOLD_STRIDE`, default 3).** Folding on every
  request moves the prompt prefix and invalidates TabbyAPI's prefix cache. The
  gateway counts foldable blocks per kind and only advances in multiples of
  `stride`; blocks below the milestone are marked `PendingMilestone`. `1`
  reproduces the old behaviour (fold every turn).
- **Adaptive valve (`SFOLTIRE_REFOLD_PENDING_MAX_CHARS`, default 24000).** The
  milestone trade-off breaks down when a single turn produces a giant tool or
  test dump: two pending blocks of 200 KB would sit inline until the next
  milestone. The planner sums the characters that the milestone would leave
  pending and, if the batch exceeds the budget, folds it on the current turn
  with reason `FoldedByPressure`. Protected blocks do not count toward the
  budget because the query guard is keeping them inline on purpose. `0` disables
  batching entirely.
- **Query guard (`SFOLTIRE_REFOLD_QUERY_GUARD`).** A `read` block the user is
  asking about is not folded even when old. It is protected when it shares at
  least `min(len(query_terms), query_guard_min_terms)` significant terms and the
  overlap fraction exceeds `query_guard_min_overlap`, so the file the agent needs
  stays raw.
- **Structural query guard (`SFOLTIRE_REFOLD_QUERY_GUARD_GRAPH`, default on).**
  The lexical guard only sees words. When the message names `src/parser.rs`, the
  gateway also resolves the tool-result paths of recent `read` calls and protects
  any block one hop away in `code_edges` (imports/calls, both directions), so the
  module `parser.rs` imports stays raw too. It only runs when the message looks
  like it contains a path or a source-file extension.
- **JSON tool results.** A `tool`/`bash` block that is a JSON array of at least
  12 objects and 2000 characters is summarised structurally instead of by its
  first 400 characters: `[json_array len=40 schema=[…] head=… anomalies=… tail=…]`.
  Anomalous rows (keys or values mentioning `error`, `failed`, `panic`, …) are
  kept explicitly. The exact text still lives in `raw_content`.

### Incremental indexing

`sfoltire watch <root>` performs one full scan and then listens to `inotify`
through `notify`. Events are grouped until 300 ms of silence (2 s at most) and
processed per file:

1. if `size` and `mtime_ns` match `indexed_files`, the file is not read or
   parsed;
2. if the content changed, it is re-parsed, only its blocks and outgoing edges
   are replaced, and `indexed_files` is updated in the same transaction;
3. if the file no longer exists, its blocks and edges are deleted and `STALE` is
   propagated to the facts that depended on that path.

Code blocks use stable ids (`project, path, symbol, ordinal`), so editing a
function does not invalidate the edges that point at it. Symbols longer than
about 400 tokens are split into overlapping sub-chunks (1600 characters, 260 of
overlap) so the 512-token CPU embedder does not truncate the tail.

### Length rescue

When the upstream returns `finish_reason == "length"` with empty `content` and
the whole budget spent on `reasoning_content`, the gateway compresses that
partial reasoning into a short plan, rebuilds the prompt prefix, and asks for a
final answer with that plan as prefill. It fixes `content`, `finish_reason`, and
`usage`. It is best-effort: if any step fails, the original response is left
untouched. It can be turned off with `SFOLTIRE_LENGTH_RESCUE=false`.

Three transports are tried in order, so the same feature works beyond TabbyAPI:

1. TabbyAPI/ExLlamaV3: `/v1/token/encode` + `/v1/token/decode`, then
   `/v1/completions`;
2. llama.cpp/llama-server: `/apply-template` + root-level `/tokenize` +
   `/detokenize`, then `/v1/completions`;
3. any OpenAI-compatible server (Ollama, LM Studio, vLLM, cloud APIs): a plain
   `/v1/chat/completions` turn that carries the plan.

`SFOLTIRE_THINKING_TOGGLE_MODE`
(`auto|tabby|llamacpp|openai_effort|ollama|none`, default `auto`) decides how
rescue and loop-break ask for a turn without reasoning: TabbyAPI reads
`enable_thinking:false`, llama-server reads
`chat_template_kwargs.enable_thinking:false`, vLLM/OpenAI read
`reasoning_effort:"none"`, Ollama reads `think:false`, and `none` sends
neither. `auto` probes `/props` to recognise llama-server, detects Ollama (port
11434) and LM Studio (port 1234), and assumes TabbyAPI otherwise. A strict
server that rejects unknown fields accepts the whole request untouched with
`none`.

### `-clean` alias

`model: "qwen4-clean"` never reaches the upstream: the suffix is stripped before
the session is created and before forwarding. With reasoning off, the token ids
from `SFOLTIRE_HANZI_BAN` are sent as `banned_tokens` so the model cannot emit
Hanzi. With reasoning on, the prompt is untouched and only the visible `content`
is cleaned with `strip_hanzi` on the way back, because rewriting the reasoning
would break the response being formed. The id file is external and
machine-specific: `/path/to/hanzi_ban_ids.json`.

### Semantic loop break (opt-in)

With `SFOLTIRE_LOOP_BREAK=true`, the stream is still forwarded byte by byte
while a tracker segments `reasoning_content` into paragraphs and embeds them on
`:8082`. If two consecutive paragraphs exceed `SFOLTIRE_LOOP_BREAK_COSINE`
(0.90) after `SFOLTIRE_LOOP_BREAK_MIN_TOKENS` (1200) reasoning tokens, the model
is going in circles:

1. the upstream stream is cancelled;
2. MMR picks the `SFOLTIRE_LOOP_BREAK_KEEP` paragraphs most relevant to the
   question and drops paraphrases (`DUP_THRESHOLD = 0.92`), keeping the original
   order;
3. a new answer is requested with `enable_thinking=false`, prefixed by the
   distilled plan, and streamed to the same client.

The client keeps the aborted reasoning and receives a real answer instead of a
hang. If `:8082` does not respond, the tracker stops embedding and the stream
continues as a passthrough: a dead embedding service never breaks a stream.

---

## Hybrid search

Four ranked lists, fused with weighted RRF (`k=60`, default weights
`[fts 1.0, trgm 0.8, vector 1.0, ppr 1.2]`):

1. **Full text**: `ts_rank_cd(fts, plainto_tsquery('english', $q))`.
2. **Trigram**: `similarity()` over `path` and `symbol`, tolerant to typos in
   identifiers. It deliberately does **not** touch `raw_content`: a trigram GIN
   over 1 to 8 KB bodies is lossy (any shared trigram makes the row a candidate)
   and the recheck recomputes `similarity` over all of them; measured at 470 to
   670 ms with 5k blocks against 5.7 ms scoped to identifiers. Bodies are
   already covered by FTS (words) and vectors (meaning).
3. **Vector**: HNSW cosine over `halfvec(512)` with
   `hnsw.iterative_scan = relaxed_order` so project/kind filters do not return
   fewer than `top_k`.
4. **PPR**: real personalised PageRank over `code_edges`: seeds are the `mem_id`
   values the other lists already produced, with teleport back to the seed, and
   it propagates through the call/import graph. `graph.rs` implements it with
   power iteration, no recursion.

The search transaction pins two settings that the planner would otherwise ruin:

```sql
SET LOCAL plan_cache_mode = force_custom_plan;  -- the generic plan cannot see $2
SET LOCAL random_page_cost = 1.1;               -- NVMe, not a spinning disk
```

Without them, after a few executions Postgres switches to a generic plan and the
trigram leg falls back to a seq scan: 0.6 ms becomes 21 ms.

---

## Truth and dependencies

- `CLAIMED` is a hypothesis: it never displaces a verified truth.
- `VERIFIED_TRUE` on an already verified `(subject, predicate)` **supersedes**:
  the previous row becomes `SUPERSEDED` with `invalidated_at`, and the new row
  points at it with `supersedes_id`. History is never overwritten.
- `FALSIFIED` retires the current fact and leaves a tombstone.
- `SUPERSEDED` and `STALE` are **derived** states: reporting them over the API
  is rejected.
- `propagate_stale` marks `STALE` in cascade following `depends_on_paths` and
  `evidence_ref = 'fact:<id>'` references: if the file backing a fact changes,
  everything that depended on it stops being trustworthy without anyone editing
  it.

---

## MCP

```bash
sfoltire mcp   # stdio
```

opencode config:

```json
{
  "mcp": {
    "sfoltire": {
      "type": "local",
      "command": ["/path/to/sfoltire/target/release/sfoltire", "mcp"],
      "environment": {
        "DATABASE_URL": "postgres://sfoltire:CHANGE_ME@127.0.0.1:5433/sfoltire",
        "SFOLTIRE_PROJECT": "sfoltire"
      },
      "enabled": true
    }
  }
}
```

| Tool | Use |
| --- | --- |
| `search_hybrid` | the normal path: `query` + `project`/`top_k`/`source_kinds`/`path_prefix`/`include_ppr` |
| `recall_memory` | expand a `mem:xxxxxxxxxxxxxxxx` stub that stayed folded |
| `truth_query` | current fact + history for a `subject` |
| `report_fact` | record `CLAIMED` / `VERIFIED_TRUE` / `FALSIFIED` |

Proxy stubs and `search_hybrid` results share the same `mem_id` format, so the
agent can jump from "I see a hole" to "I read the hole".

---

## CLI

```
sfoltire serve    [--bind 127.0.0.1:8083] [--no-migrate] [--watch DIR[:PROJECT]]...
sfoltire migrate
sfoltire index    <root> [--project P] [--no-embed] [--prune]
sfoltire watch    <root> [--project P] [--no-embed] [--debounce-ms 300] [--no-initial]
sfoltire query    <text> [--project P] [--top-k N] [--kinds a,b] [--path-prefix P] [--json] [--no-ppr]
sfoltire mcp
sfoltire bench    [--rows 5000] [--iterations 50] [--top-k 10] [--keep] [--json]
```

`--watch` is repeatable and each entry may carry a `DIR:PROJECT` suffix, so one
process can follow several repositories, each in its own namespace. The same
list can come from `SFOLTIRE_WATCH` (comma-separated):

```bash
sfoltire serve --watch ~/src/sfoltire:sfoltire --watch ~/src/evorepair:evorepair
# equivalent
SFOLTIRE_WATCH="$HOME/src/sfoltire:sfoltire,$HOME/src/evorepair:evorepair" sfoltire serve
```

Environment variables: `DATABASE_URL`, `SFOLTIRE_BIND`, `SFOLTIRE_UPSTREAM`,
`SFOLTIRE_EMBED_URL`, `SFOLTIRE_EMBED_MODEL`, `SFOLTIRE_EMBED_DIM`,
`SFOLTIRE_EMBED_DISABLED`, `SFOLTIRE_REASONING_ADAPTER` (`qwen|deepseek|generic`),
`SFOLTIRE_PROJECT`, `SFOLTIRE_WATCH`, `SFOLTIRE_API_TOKEN`, `SFOLTIRE_TOP_K`,
`SFOLTIRE_RRF_K`, `SFOLTIRE_STRIP_REASONING`, `SFOLTIRE_REFOLD_KEEP`,
`SFOLTIRE_REFOLD_MAX_CHARS`, `SFOLTIRE_REFOLD_MAX_THINK_CHARS`,
`SFOLTIRE_REFOLD_STRIDE`, `SFOLTIRE_REFOLD_PENDING_MAX_CHARS`,
`SFOLTIRE_REFOLD_QUERY_GUARD`, `SFOLTIRE_REFOLD_QUERY_GUARD_GRAPH`,
`SFOLTIRE_CLEAN_ALIAS`, `SFOLTIRE_HANZI_BAN`, `SFOLTIRE_INDEX_ALLOWLIST`,
`SFOLTIRE_THINKING_TOGGLE_MODE`, `SFOLTIRE_LENGTH_RESCUE`,
`SFOLTIRE_LENGTH_RESCUE_MAX_TOKENS`,
`SFOLTIRE_LOOP_BREAK`, `SFOLTIRE_LOOP_BREAK_COSINE`,
`SFOLTIRE_LOOP_BREAK_MIN_TOKENS`, `SFOLTIRE_LOOP_BREAK_LAMBDA`,
`SFOLTIRE_LOOP_BREAK_KEEP`, `SFOLTIRE_LOOP_BREAK_MAX_TOKENS`, `SFOLTIRE_LOG`.

---

## Docker and CI

`.env.example` lists every variable; copy it to `.env` (gitignored) or export
them directly.

```bash
docker compose up --build      # pgvector/pg17 on :5434 + sfoltire on :8083
```

The compose file uses Linux `network_mode: host` so the container can reach the
host's TabbyAPI (`:8080`) and Harrier (`:8082`); the comments explain the
`host.docker.internal` alternative for Docker Desktop. The image is a
multi-stage `rust:1-bookworm` build; `sqlx::migrate!` embeds the migration
files, so `SQLX_OFFLINE=true` compiles with no database.

CI (`.github/workflows/ci.yml`) runs `cargo fmt --check`, `clippy -D warnings`
and `cargo test --workspace` against a `pgvector/pgvector:pg17` service, with
`vector` and `pg_trgm` installed in `template1` for the `#[sqlx::test]`
databases.

---

## Measured numbers

Machine: Ryzen 9 5950X, PostgreSQL 17.12, 26 MB release binary.

**Synthetic benchmark**, 5000 blocks, 2500 edges, 50 iterations, `top_k=10`,
warmup discarded (`bench --rows 5000 --iterations 50 --json`):

| leg | p50 | p95 |
| --- | --- | --- |
| `fts` | 22.38 ms | 23.63 ms |
| `trigram` (path+symbol) | **5.22 ms** | 5.51 ms |
| `vector_hnsw` | 0.80 ms | 0.93 ms |
| `vector_hnsw_filtered` | 1.01 ms | 1.26 ms |
| `hybrid_4way` | **32.59 ms** | 36.22 ms |

The hybrid is dominated by FTS because the synthetic corpus contains one word
that matches thousands of rows; the other legs add little. The benchmark clears
the project and runs `VACUUM (ANALYZE)` before inserting: without that it
measures dead tuples from the previous run and reports up to 20x too much.

**Real repo indexing** (`index . --prune`): 30 files, 575 symbols, 746 blocks,
1894 edges, 746 embeddings in **198 s** (the CPU service on `:8082` dominates,
not parsing; `--no-embed` takes a fraction of that).

**Incremental indexing** of one modified file (31 blocks, 72 edges): **46 to
57 ms** through the watcher (including the 300 ms debounce) and **0.20 s** from
the CLI without embeddings; **0.80 s** when it also re-embeds the 31 blocks. An
`index` run with no changes finishes in **0.04 s** because `indexed_files` stops
it before reading.

**On the real repo** (746 blocks, 1894 edges): `POST /v1/search` with `top_k=10`
answers in **10.4 ms average, 15 ms max**, PPR graph included.

**RSS of `serve --watch`** (`VmRSS`), release build: about 3.5 MB right after
startup, **26 to 31 MB** with the repo indexed and after a few searches (connection
pool, warm HNSW, watcher). No GPU.

---

## Tests

```bash
export DATABASE_URL='postgres://sfoltire:CHANGE_ME@127.0.0.1:5433/sfoltire'
cargo test --workspace
```

```
70 passed  sfoltire-core (unit, no DB)
34 passed  sfoltire-gateway lib
19 passed  sfoltire-gateway tests/gateway.rs  #[sqlx::test]
 2 passed  sfoltire-gateway tests/hygiene.rs
```

The 19 integration tests run against real Postgres and cover: sessions and
telemetry, memory/embedding upsert and idempotency, supersede/falsify/recursive
STALE, four-way hybrid search, folding and idempotent DeLoop, per-kind
classification with `k=3` and folding of forwarded reasoning, tree-sitter
indexing (with duplicate-edge dedupe), incremental indexing with skip and
deletion, the real `notify` watcher, byte-for-byte SSE proxying, length rescue,
the `-clean` alias in both modes, loop break with MMR distillation (upstream
and embeddings mocked with `wiremock`), the read endpoints
(`/v1/projects`, `/v1/sessions`, `/v1/blocks`, ledger `/v1/truth`), health and
diagnostics read-only guarantees (row counts before/after), and the optional
bearer token. `hygiene.rs` also fails the build if a tracked file contains a
home path, LAN address, HF token or the old database password, or if `app.js`
grows an HTML-string sink.

`cargo clippy --workspace --all-targets` is clean.

---

## Known limitations (Stage 2)

- Single instance: the embedding queue lives in the process.
- `serve --watch` follows several roots (each with its own project), but the
  standalone `watch` subcommand still takes one root.
- `halfvec(512)` is fixed in the schema: changing the embedding model requires a
  migration.
- `STALE` propagation follows paths and `fact:<id>`, not content.
- Authentication is a single static bearer token: enough for loopback and a
  shared LAN, not for multi-tenant deployments.
