---
name: sfoltire
description: Use sfoltire MCP for folded-context surgical/batch recall (`mem:id`), 4-leg hybrid RAG (`search_hybrid`), AST code inspection (`code_inspect`), and multi-agent Blackboard Truth Ledger v2.1 adjudication (`dry_run`/`propose`/`challenge`/`dossier`/`verdict`/`witness`).
---

# sfoltire Protocol

## 1. DeLoop & Surgical/Batch Recall (`recall_memory`)
- Never re-read a file via `read`/`cat` when `[folded:<kind> ... -> mem:<id>]` is in context.
- Trust preserved symbol/anomaly lines in the stub first. Call `recall_memory` **only** for omitted details:
  - `mem_id` is always a string (`"mem:..."` or comma-separated `"mem:a,mem:b,mem:c"`), never an array.
  - Surgical filter: `recall_memory({ mem_id: "mem:...", grep: "CycleSentinel" })` (±2 lines) or `{ mem_id, line_start: 120, line_end: 160 }`.
  - Batch recall (1 round-trip): `recall_memory({ mem_id: "mem:a,mem:b,mem:c", max_chars: 1200 })`.
  - Omit `grep`, line range, and `max_chars` only when exact full raw content is needed.
- Inspect any tail `[recall_hint: ... -> mem:<id>]` before searching elsewhere.

## 2. 4-Leg Hybrid RAG (`list_projects`, `upsert_project`, `search_hybrid`)
- Call `list_projects()` once if the target Knowledge Base (`project`) is unknown.
- Create/isolate a KB via `upsert_project({ project: "slug", title: "...", root_path: "/abs/path/to/repo", index_root: true, activate: false })` (or pass `documents: [{ title, content }]`). Keep `activate: false` (default) so parallel sessions stay isolated; pass `project: "slug"` explicitly in MCP calls and use `/p/<slug>/v1` (or `X-Sfoltire-Project: <slug>`) for HTTP clients.
- `search_hybrid({ query, project, top_k: 6, source_kinds, path_prefix })` fuses FTS (`english`+`simple`), trigrams, dense vectors, and graph PPR. Use `project: "*"` for cross-KB search; pass `exclude_session_folds: false` to include folded chat history (`think`/`tool`/`bash`/`read`).
- Filters: `expand_terms: ["..."]` (up to 8 synonym/2-hop FTS terms), `regex: "..."` (linear-time regex, works with empty `query`), `since: "YYYY-MM-DD"` (RFC3339/ISO-8601 floor).
- Lossless counts (no `top_k` cap): `count_exact({ mode: "literal"|"regex"|"events"|"symbols", pattern, project, scope, since })` (`scope`: `canonical_corpus`|`session_blocks`, or `ast_symbols`|`code_edges`|`indexed_files` for `symbols`). Returns `VERIFIED_TRUE` exact counts + distribution + sample evidence.
- Meaning-based counts: `count_semantic({ predicate, project, path_prefix, source_kinds, tau_low, max_llm_calls })` (CSLS pre-filter + cached micro-batches; always tagged `SEMANTIC_ESTIMATE`).
- Hits tagged `STALE`, `SUPERSEDED`, or `FALSIFIED` are outdated; trust attached `truth_facts` or re-verify on disk.

## 3. Truth Ledger v2.1 & Multi-Agent Adjudication
### Rule A — Atomic Propositions
- Never bundle a verifiable observation (numeric metric, config flag, code span) and an unverified causal hypothesis in one fact.
- Split them into atomic facts: Fact A (observable metric/span -> `Tier 3 VERIFIED_TRUE`), Fact B (causal hypothesis -> `Tier 0 CLAIMED`).

### Rule B — Exact Deterministic Witness Formats (Prose NEVER Verifies)
- Free-text `evidence_ref` on `report_fact` is **always** downgraded to `CLAIMED` (`Tier 0`, `confidence <= 0.50`, exact reason saved in `downgrade_reason`). Only these exact formats grant `Tier 3 VERIFIED_TRUE` (except `subject: "pin:*"` live tail pins):
  - `mem:<id>` or `mem:<id>#L10-L25` or `mem:<id>#json:/path/to/key=expected`
  - `code:<id>` or `code:<id>#L10-L25`
  - `file:<indexed_path_or_unique_suffix>` (supports `#L10-L25` and `#json:/ptr=expected`; fails closed if ambiguous)
  - `event:<event_id>` (non-error `session_events.event_id`)
  - `count_exact:<literal|regex|symbols|events>[@canonical_corpus|@session_blocks]:<pattern>:<expected_int>`
  - `fact:<verified_tier3_fact_id>` (`report_fact` derivation only; cannot supersede active Tier 2/3 truth)
- Line spans (`#Lx-Ly`) are **fail-closed**: out-of-bounds spans reject with the block's actual `L<base>-L<end>` bounds instead of hashing the whole block.

### Rule C — Mandatory 4-Step Verification Workflow
1. **Read first:** `truth_query({ project, subject })` (or `status: "VERIFIED_TRUE"` / `"CONTESTED"`; `full: true` only when full JSON values are needed in list mode). Note: `current` is the **highest active epistemic tier** (`VERIFIED_TRUE > FALSIFIED > CONSENSUS_SUPPORTED > CLAIMED`), **not** the latest write; inspect `contested` and `scope_qualifications`. If `current` is absent and `stale_fact` exists, a dependent file changed on disk: re-verify.
2. **Locate exact evidence:** Find `mem:<id>` + line bounds (`L<start>-L<end>`), JSON pointer (`/a/b`), or `count_exact` (explicitly choosing `scope: "canonical_corpus"` vs `"session_blocks"`).
3. **Preflight before writing (zero DB writes):**
   ```json
   { "op": "dry_run", "project": "your-project", "witness_ref": "mem:<id>#L10-L25", "citations": ["mem:<id>#L10-L25"] }
   ```
   If `dry_run.valid == false`, inspect `dry_run.error` and `available_line_range` and fix the selector before committing.
4. **Commit:** Call `truth_adjudicate({ op: "propose", project, subject, predicate, proposition, polarity, scope, citations, falsifier, crux_cmd, author_agent, author_model })` followed by `truth_adjudicate({ op: "witness", project, fact_id, witness_ref, entailment_claim, author_agent, author_model })` — or `report_fact` with the `dry_run`-verified `evidence_ref`.
- Live tail pin / watchdog datum: `report_fact` with `subject: "pin:<key>"`, `predicate: "pin"` or `"live_<name>"`, `truth_status: "VERIFIED_TRUE"` (0% KV-cache invalidation).

### Rule D — `QUALIFIES_SCOPE` vs `REFUTES` & Cross-Family Judges
- `op: "challenge"` with `stance: "QUALIFIES_SCOPE"` narrows ATMS `scope` **without** attacking the target (target stays `CLAIMED`/`VERIFIED_TRUE` inside its original scope). Use `stance: "REFUTES"` to contest a claim (`CONTESTED`).
- `op: "dossier"` emits an anonymized dual-pass swap `blind_dossier` (zero author metadata).
- `op: "verdict"` (`Tier 1 CONSENSUS_SUPPORTED`) strictly requires a **different model family** (`judge_model` family != author family, e.g., a `qwen` author cannot judge `qwen`; route another family via `/u/<alias>/v1` or attach a `Tier 3` deterministic `witness`, which works from ANY model family).
- Audit parallel multi-agent work with `blackboard_stats({ project })`.

## 4. OpenCode Code Mode vs Pi `codemode`
OpenCode exposes `tools.<server>.<tool>` and resolves directly to a plain JS object (do **not** unwrap `content[0].text`):
```js
const [ledger, hits] = await Promise.all([
  tools.sfoltire.truth_query({ project: "your-project" }),
  tools.sfoltire.search_hybrid({ query: "CycleSentinel", top_k: 5 }),
]);
return { ledger, hits };
```
Pi exposes `mcp__sfoltire__*` wrapped in MCP content; parse `content[0].text` and return a JSON string:
```js
const parse = (r) => JSON.parse(r.content[0].text);
const [ledger, hits] = await Promise.all([
  mcp__sfoltire__truth_query({ project: "your-project" }).then(parse),
  mcp__sfoltire__search_hybrid({ query: "CycleSentinel", top_k: 5 }).then(parse),
]);
return JSON.stringify({ ledger, hits });
```

## 5. AST Code Inspection (`code_inspect`)
- Prefer `code_inspect` over chunked `recall_memory` or grep loops on indexed repos:
  - `code_inspect({ action: "symbol", target: "fn_or_mem_id", path })` -> full untruncated source stitched from file line span.
  - `code_inspect({ action: "neighbors", target, depth: 1|2, direction: "out"|"in"|"both" })` -> `call`/`inherit` graph + `imports`.
  - `code_inspect({ action: "outline", path })` -> ordered file symbols + passive `tree-sitter` `syntax_errors`.
  - `code_inspect({ action: "similar", target, top_k: 8 })` -> nearest semantic code neighbors.

## 6. Cloud & Multi-Upstream Routing (`/u/<alias>/v1`)
- MCP alone only exposes tools; routing chat completions through `sfoltire` unlocks `ReFold`, `EpochPolicy` prompt-cache savings, Live Pins, and full *Sessions* logging for cloud models too.
- Configure `SFOLTIRE_UPSTREAMS` (+ optional `SFOLTIRE_UPSTREAM_<ALIAS>_API_KEY=CHANGE_ME`; client `Authorization` headers also pass through in-memory without touching PostgreSQL).
- Point clients at `http://127.0.0.1:8083/u/<alias>/v1` or project-scoped `http://127.0.0.1:8083/p/<slug>/u/<alias>/v1` (or send header `X-Sfoltire-Upstream: <alias>`).
