---
name: sfoltire
description: Use sfoltire MCP for folded-context surgical/batch recall (`mem:id`), 4-leg hybrid RAG (`search_hybrid`), AST code inspection (`code_inspect`), and multi-agent Blackboard truth tracking (`CLAIMED`/`VERIFIED_TRUE`/`FALSIFIED`/`STALE`).
---

# sfoltire Protocol

## 1. DeLoop & Surgical/Batch Recall (`recall_memory`)
- Never re-read a file via `read`/`cat` when `[folded:<kind> ... -> mem:<id>]` is in context.
- Trust preserved symbol/anomaly lines in the stub first. Call `recall_memory` **only** for omitted details:
  - `mem_id` is always a string (`"mem:..."` or comma-separated `"mem:a,mem:b,mem:c"`), never an array.
  - Surgical filter: `recall_memory({ mem_id: "mem:...", grep: "CycleSentinel" })` (±2 lines) or `{ mem_id, line_start: 120, line_end: 160 }`.
  - Batch recall (1 round-trip): `recall_memory({ mem_id: "mem:a,mem:b,mem:c", max_chars: 1200 })`.
  - Full raw block: omit `grep`, line range, and `max_chars` only when exact content is needed.
- Inspect any tail `[recall_hint: ... -> mem:<id>]` before searching elsewhere.

## 2. 4-Leg Hybrid RAG (`list_projects`, `upsert_project`, `search_hybrid`)
- Call `list_projects()` once if the target Knowledge Base (`project`) is unknown.
- To create/isolate a new KB (workspace or docs), call `upsert_project({ project: "slug", title: "...", root_path: "/abs/dir", index_root: true, activate: false })` (or pass `documents: [{ title, content }]`). Keep `activate: false` (default) so parallel sessions are not hijacked: pass `project: "slug"` explicitly in MCP calls and use `/p/<slug>/v1` (or `X-Sfoltire-Project: <slug>`) for HTTP clients. Pass `activate: true` only when the user explicitly asks to switch the global default KB.
- Run `search_hybrid({ query, project, top_k: 6, source_kinds, path_prefix })` (FTS `english`+`simple` + trigrams + dense vectors + graph PPR). Pass `project: "*"` for global cross-KB search; pass `exclude_session_folds: false` to include folded chat history (`think`/`tool`/`bash`/`read`).
- Agentic filters on `search_hybrid`: `expand_terms: ["..."]` (up to 8 synonym/2-hop FTS terms), `regex: "..."` (validated linear-time regex, works even with empty `query`), and `since: "YYYY-MM-DD"` (RFC3339/ISO-8601 time floor across all legs).
- For lossless full-corpus counts without `top_k` truncation, call `count_exact({ mode: "literal"|"regex"|"events"|"symbols", pattern, project, scope, since })` (`scope`: `canonical_corpus`|`session_blocks` or `ast_symbols`|`code_edges`|`indexed_files`; returns `VERIFIED_TRUE` exact totals + distribution + sample evidence).
- For semantic/meaning-based counts over chunks, call `count_semantic({ predicate, project, path_prefix, source_kinds, tau_low, max_llm_calls })` (CSLS pre-filter + cached micro-batch verification; always tagged `SEMANTIC_ESTIMATE`).
- Hits marked `STALE`, `SUPERSEDED`, or `FALSIFIED` are outdated; rely on `truth_facts` returned alongside hits or re-verify on disk.

## 3. Multi-Agent Blackboard & Truth Ledger v2 (`truth_query`, `report_fact`, `truth_adjudicate`, `blackboard_stats`)
- **Read first:** Call `truth_query({ project, status: "VERIFIED_TRUE" })` (or `status: "CONTESTED"` / `{ subject: "entity_or_path" }`; pass `full: true` only when full large JSON values are needed in list mode) before assuming ports, flags, schemas, or invariants.
  - Tail `[truth_ledger (...)]` notes override older turns.
  - If `current` is absent and `stale_fact` exists, a dependent file changed on disk: re-verify.
- **Write discipline (`report_fact`):**
  - Defaults to `truth_status: "CLAIMED"` (`Tier 0`). Requesting `"VERIFIED_TRUE"` without a Rust-verified `evidence_ref` (`mem:<id>`, `event:<id>`, `count_exact:...`, or verified `fact:<id>`) is automatically downgraded to `CLAIMED` (except `subject: "pin:*"`).
  - Live tail pin / watchdog datum -> `subject: "pin:<key>"`, `predicate: "pin"` or `"live_<name>"` with `"VERIFIED_TRUE"` (0% prefix-cache invalidation).
- **Multi-AI Epistemic Adjudication (`truth_adjudicate`):**
  - `op: "propose"` -> cluster proposition (`polarity`, `scope`, `citations`, `falsifier`, `crux_cmd`), auto-detecting `CONTESTED` clashes.
  - `op: "challenge"` -> `REFUTES` | `QUALIFIES_SCOPE` | `SUPPORTS` against `fact_id`.
  - `op: "dossier"` -> emits anonymized dual-pass swap `blind_dossier` (zero author metadata).
  - `op: "verdict"` -> independent cross-family judge submits `pass1_choice` + `pass2_choice` (`swap_consistent` -> `CONSENSUS_SUPPORTED`, Tier 1).
  - `op: "witness"` -> attaches Rust-verified `mem:<id>` / `event:<id>` / `count_exact:...` (`Tier 3` -> `VERIFIED_TRUE`, falsifying incompatible lower-tier claims).
- **Audit parallel work:** `blackboard_stats({ project })`.

## 4. OpenCode Code Mode (plain objects)

OpenCode's Code Mode exposes tools under `tools.<server>.<tool>` and resolves
each call directly to the tool's result (a plain JavaScript object). Do **not**
unwrap `content[0].text` there:
```js
// OpenCode Code Mode: results are already objects.
const [ledger, hits] = await Promise.all([
  tools.sfoltire.truth_query({ project: "sfoltire" }),
  tools.sfoltire.search_hybrid({ query: "CycleSentinel", top_k: 5 }),
]);
return { ledger, hits };
```

**Pi `codemode` note:** Pi exposes the same tools as `mcp__sfoltire__*` and
wraps every result in MCP content, so parse the first text block and return a JSON string:
```js
const parse = (r) => JSON.parse(r.content[0].text);
const [ledger, hits] = await Promise.all([
  mcp__sfoltire__truth_query({ project: "sfoltire" }).then(parse),
  mcp__sfoltire__search_hybrid({ query: "CycleSentinel", top_k: 5 }).then(parse),
]);
return JSON.stringify({ ledger, hits });
```

## 5. AST Code Inspection (`code_inspect`)
- Use `code_inspect` instead of chunked `recall_memory` or grep loops on indexed repos:
  - `code_inspect({ action: "symbol", target: "fn_or_mem_id", path })` -> full untruncated source stitched from file line span.
  - `code_inspect({ action: "neighbors", target, depth: 1|2, direction: "out"|"in"|"both" })` -> `call`/`inherit` graph + `imports` (no `define` hub noise).
  - `code_inspect({ action: "outline", path })` -> ordered file symbols + passive `tree-sitter` `syntax_errors`.
  - `code_inspect({ action: "similar", target, top_k: 8 })` -> nearest semantic code neighbors.
