# Plan Maestro de Ingeniería — `sfoltire v0.2.0`

## Contexto e Invariantes
- **Stack objetivo:** Gateway Rust (`rustls`, cero OpenSSL) + `PostgreSQL 17` + `pgvector 0.8.7` (`halfvec(1024)`) + `pg_trgm 1.6` + `tree-sitter` + MCP (`stdio` y HTTP) + Web UI vanilla.
- **KB viva de referencia:** proyecto `sfoltire` con **~2.6K–3.3K bloques (conteo vivo)** para validación de planes HNSW a escala real. Ningún test debe acoplarse a un conteo vivo fijo; cada test construye sus propios fixtures deterministas.
- **Invariantes obligatorias (`AGENTS.md`):**
  1. Higiene de repositorio público: cero rutas privadas del sistema anfitrión, cero IPs LAN y cero credenciales (`cargo test --test hygiene`).
  2. Cero OpenSSL en todo el workspace (`rustls` exclusivo).
  3. Web UI sin CDNs ni `.innerHTML` / `.outerHTML` / `insertAdjacentHTML` / `document.write`, con paridad i18n `es`/`en`/`zh`.
  4. Integridad de Capa 1 (transporte/SSE): jamás mutar `tools`, `response_format` ni gramáticas GBNF; jamás sintetizar `finish_reason: "stop"` ante truncamientos o errores; jamás contaminar `sessions.last_prompt_tokens` con estimados.
  5. Invariante epistémica y de prefijo KV: `CLAIMED` y `SEMANTIC_ESTIMATE` nunca sobrescriben `VERIFIED_TRUE`; preservar monotonicidad de `sessions.folded_mem_ids` y `preserve_prefix_below_watermark`.
  6. Migraciones SQL estrictamente aditivas (`003_...`, `IF NOT EXISTS`, sin `BEGIN`/`COMMIT`, sin `DROP`); `crates/sfoltire-tray` aislado en `[workspace] exclude`.
  7. Rigor forense: no alterar cifras de benchmarks en `docs/index.html` sin corrida real verificada.
  8. Verificación completa por commit (`scripts/check.sh` + tray + `--release` ante migraciones SQL): `cargo fmt` (workspace + tray), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --test hygiene`, `cargo test --workspace -- --test-threads=4`, `node --check crates/sfoltire-gateway/static/app.js`, `cargo test --manifest-path crates/sfoltire-tray/Cargo.toml` y `cargo build --release --workspace`.

---

## Hito 1 — Sub-Chunk Vector Indexing, Aislamiento por Proyecto y Refactor Base (Commits 1–6 + Cierre) — **100% CERRADO**

1. - [x] **Commit 1 (`4a8cf35`)** — **Ruteo por proyecto `/p/<slug>/v1` y `activate: false` por defecto**
   - Middleware pre-routing `rewrite_project_prefix` montado por fuera del `Router` interno (preservando `Path<String>` escalar, `query` y auth Bearer previo), validación estricta `validate_project_slug` sobre bytes crudos, `ensure_project_row` en sesiones, `X-Sfoltire-Project` + `/p/<slug>/v1` en endpoints `/v1/*` y `/health?project=<slug>`, `#kb-activate-now` desmarcado por defecto y actualización de `SKILL.md`.

2. - [x] **Commit 2 (`1de347d`)** — **Migración `003_memory_block_chunks.sql`, chunker híbrido Small-to-Big y backfill por batches**
   - Tabla `memory_block_chunks(block_id, project, chunk_idx, line_start, line_end, chunk_chars, is_legacy_single, embedding halfvec(1024), embedding_dim)` + índice HNSW (`m = 32, ef_construction = 200`) + seed zero-downtime marcando `is_legacy_single = (char_length(raw_content) > 600 AND (symbol = '' OR char_length(raw_content) > 1200))`.
   - Chunker híbrido Small-to-Big: código con `tree-sitter` (`<= 1200` chars, evitando duplicar símbolos en `file_mem_id` cuando el archivo ya emitió bloques con `symbol != ''` y sub-chunqueando completo si el AST dio `0` símbolos); prosa/logs/tool en ventanas con overlap y cortes UTF-8 seguros con prefijo `{path}\n{symbol}\n`; tope determinista `MAX_CHUNKS_PER_BLOCK = 32` (`4` cabeza + `4` cola + prioridad `is_error_signal_line` + stride uniforme).
   - `memory_blocks.embedding` mantenido como shim de centroide L2-normalizado de compatibilidad; `upsert_memory_blocks` idempotente (`IS DISTINCT FROM` sobre `content_sha256`); reemplazo transaccional `DELETE` + `INSERT UNNEST`; invalidación atómica en `sync_embed_space_signature`; limpieza explícita en `clear_project`, `delete_project_cascade` y `reset_all_tables`; backfill reanudable en batches HTTP (`16–32` bloques por lote vía `embed_documents`) respetando `embed_defer_secs`.

3. - [x] **Commit 3 (`32e7794`)** — **Retrieval HNSW max-chunk en CTE de 2 etapas y snippets guiados por span**
   - CTE de 2 etapas sobre `memory_block_chunks` sin `DISTINCT ON` dentro del scan HNSW interno, con `SET LOCAL hnsw.ef_search` y `SET LOCAL hnsw.iterative_scan = relaxed_order`.
   - **Dos ramas SQL explícitas sin `OR`** para preservar el `Index Scan` HNSW:
     - *Rama global (`project == "*"`):* consulta sin predicado `WHERE c.project`, escaneando el índice HNSW directamente.
     - *Rama acotada a proyecto (`project != "*"`):* consulta con `WHERE c.project = $1` directo (jamás `WHERE ($1 = '*' OR c.project = $1)`).
   - Fallback FTS disyuntivo (`0.45x`) para consultas naturales multi-término parafraseadas + `extract_relevant_snippet_with_span` guiado por `(line_start, line_end)` del sub-chunk ganador y filtro de stopwords.

4. - [x] **Commit 4 (`8e8aed5`)** — **Calibración de Rama B por familia, default MCP `exclude_session_folds: false` y bypass `recall_memory`**
   - Umbrales de sesión por `EmbedModelFamily` (`InstructQueryOnly`: `0.46` con `n >= 4` + `sim >= median + 0.06`, `0.48` con `n < 4`; `Asymmetric`: `0.52`/`0.54`; `Symmetric`: `0.58`), override `SFOLTIRE_SEMANTIC_RECALL_MIN_SIM` y `tracing::debug!`.
   - Constante compartida `DEFAULT_EXCLUDE_SESSION_FOLDS = false` unificando MCP y REST en `search_hybrid` (excluyendo solo `think` salvo pedido explícito), exposición del span ganador (`chunk_line_start`, `chunk_line_end`) en MCP `search_hybrid`, test de paridad MCP ↔ REST y bypass explícito de ReFold sobre salidas de `recall_memory`.

5. - [x] **Commit 5 (`57d40f7`)** — **Watermarks relativos al prefijo fijo, extracción de `prune_chat_request_session` y persist-before-mutate**
   - `compute_watermark_tokens(max_ctx, reserve_output, fixed_prefix, pct)` aplicado tanto a `activate_pct` como a `target_low_pct` (contabilizando `system` + `tools` en solo lectura).
   - Extracción modular (`PruneContext`, `TailNotes`, `PrunePlan`), CoT aplanado, *persist-before-mutate* sin clonar `body["messages"]`, y piso `< 8K` bajo watermark cuando `has_recall_tool == false` respetando `committed_mem_ids`.

6. - [x] **Commit 6 (`8e53334`)** — **Build release, backfill vivo, `EXPLAIN (ANALYZE, BUFFERS)` HNSW y Gate Falsable**
   - Compilación `cargo build --release --workspace` + migración `003_memory_block_chunks.sql` aplicada en vivo + backfill completo (`legacy_pending = 0`, `null_pending = 0`, `14,145` sub-chunks, `2773s`, `0` errores).
   - `EXPLAIN (ANALYZE, BUFFERS)` sobre la KB viva confirmando `Index Scan using idx_memory_block_chunks_embedding` en ambas ramas `OR`-free (`ef_search = 200`, `iterative_scan = relaxed_order`): **project-scoped `8.083 ms`** (`shared hit=6786`) y **global `3.420 ms`** (`shared hit=6748`).
   - Gate Falsable `test4-needle v2` en `TAIL` intacto vía `/p/bench_test4_v2/v1` (`activate: false`, `exclude_session_folds: false`, `admission_crush_chars = 4000`, `folded = 91/91`, `1,261` chunks, cleanup verificado en `0` filas):
     - *End-to-end (`cp A` ~76K raw + `cp B` ~218K raw a 35.8K prompt):* **`literal 2/2`, `nolima 6/6`, `overflow400 = False`**.
     - *Criterio B (paráfrasis en `TAIL`):* **PASS** — **`#1 / #1 / #1`**.
     - *Criterio A (NoLiMa 1-hop puro sin solape léxico en `TAIL`):* **`#31 / #62 / #87`** (`fts = None`) — motivando mitigación de hubness `CSLS` + expansión agéntica `expand_terms` en Hito 2.

7. - [x] **Micro-commit de cierre Hito 1 (`17f59ad`)** — **Fix de inanición de span por línea larga, `SFOLTIRE_CHUNK_TARGET_CHARS` y guardrails (`scripts/check.sh`, `.github/CODEOWNERS`)**
   - `extract_relevant_snippet_with_span` prioriza líneas con match dentro del span ganador y acota líneas largas sin match (`max_chars / 2` con `…`, UTF-8 safe), recorriendo empates (`fts == 0`) desde la cola hacia el inicio.
   - `SFOLTIRE_CHUNK_TARGET_CHARS` (default `800`, rango `300..=1400`, overlap `~18%` tope `160c`) reduce `bench_test4_v2` de `1,261` a **`937` chunks** (**−26.5%**), confirmando **`#1 / #1 / #1`** y **`needle_truncated = False` en las 3** en Criterio B.
   - Guardrails agregados: `scripts/check.sh` y `.github/CODEOWNERS`.

---

## Hito 2 — Mitigación de Hubness, Política de Épocas, Compresión Lossless, Ledger de Intentos/Eventos y Conteo Global (Commits 7–13)

### Bloque 2A — Retrieval Calibrado, Políticas de Época y Memoria Negativa (Completado)

8. - [x] **Commit 7 (`c2de8e4`)** — **Migración `004_lz4_and_csls.sql`, skip stubs `media/image/*`, `CSLS` en registro de query, pool `RN <= 2` y fusión `DBSF` dinámica**
   - `migrations/004_lz4_and_csls.sql` (aplicada y verificada en vivo): compresión `LZ4` en `memory_blocks.raw_content` y `messages.raw_content`; `memory_block_chunks.hub_baseline REAL`; `embed_query_bank (space_signature, query_idx, embedding halfvec(1024))`.
   - Skip de vectorización en stubs vacíos `media/image/*` (~130 chars sin texto/OCR real).
   - `CSLS` hubness en Rust puro (`128` queries mixtas embeddeadas por el camino de *query* con prefijo `InstructQueryOnly`, `hub_baseline` = media top-10 coseno, `SFOLTIRE_CSLS_LAMBDA` default `0.70`, `0` re-embedding de chunks).
   - Búsqueda vectorial (`db/search.rs`): ramas `OR`-free con `chunk_limit >= 200`, `ef_search >= 200`, `ROW_NUMBER() OVER (PARTITION BY block_id ORDER BY csls_score DESC, chunk_idx ASC) <= 2` y fusión `DBSF` dinámica con renormalización de brazos activos.

9. - [x] **Commit 8 (`f018275`)** — **`EpochPolicy`, monotonicidad de CoT por época, Tail-Only *Near-Duplicate Diff Collapse* y *Episodic Turn Rollup***
   - `EpochPolicy` puro en `sfoltire-core` (`BackendKind`: `LocalExl3` `256`, `LocalLlamaGdn` `2048`, `LocalSglang` `1`, `Anthropic`/`OpenAi`/`DeepSeek` `1024`; EOQ Stride aditivo sobre `s0_eff` y `l_min = s0_eff + l_work`) + reparación de `prune_ephemeral_cot` (`cot:<sha16>` monotónico por barrido) + tombstones `<= 48 tok` en `tail.step`.
   - Tail-Only *Near-Duplicate Diff Collapse*: admisión solo en cola (`>= 1024` bytes) con replay monotónico `ndup:<occ_key>|<base_mem_id>`, normalización ANSI/ISO-8601/hex, `4-gram Jaccard >= 0.75` (mismo path/cmd) o `>= 0.85` (general) + Myers diff puro en Rust (`<= 2000` líneas, `< 35%`), `raw_content` íntegro en PG (*persist-before-mutate*).
   - *Episodic Turn Rollup*: al superar `max(H*, 75% avail_ctx)` sin bloques grandes pendientes de plegar, empaqueta lotes de `16` turnos históricos completos tras `turns[0]` en bloques episódicos (`source_kind = 'folded'`, `path = 'episode/turns-AAAA-BBBB'`, replay `ep:<mem_id>`, *persist-before-mutate*) manteniendo alternancia `(user, assistant)`.

10. - [x] **Commit 9 (`38497e9` + micro-commit correctivo `2329007`)** — **Endurecimiento bi-temporal `invalidated_at IS NULL`, ledger `failed_attempts` y router `SelRoute`**
    - Filtro `invalidated_at IS NULL` por defecto en `introspect::list_truth`, `truth::truth_query`, `GET /v1/truth` y MCP `truth_query` (`include_revoked: false` default salvo filtro explícito `status=SUPERSEDED`; resolución forward `superseded_by` en batch con etiqueta `[REVOKED <ts> | superseded_by=<id|none>]`; auto-`propagate_stale` al observar `Edit`/`Write`/`Patch` exitosos en proxy).
    - `migrations/005_failed_attempts.sql` + huella estructural `Sha256` de 2 niveles en `sfoltire-core::failed_attempts` (tokens normalizados conscientes de raw-strings Rust y lenguaje, o fallback diff `(basename, -lines, +lines)`), matching por sufijo de segmento, resolución multi-archivo por turno en `exit 0` (incluyendo `<returncode>`), e inyección anclada `<tried_and_failed>[REGRESSION WARNING: ...]` en `tail.step`.
    - Router determinista `SelRoute` (`< 0.05 ms`, validación estricta de bordes de extensión y segmentos de path) modulando `[fts, trgm, vec, ppr]` sin degradar queries mixtas ES/ZH+código.

### Bloque 2B — Búsqueda Agéntica 2-Hop, Conteo Exacto/Semántico, Evicción por Distancia AST y Gate Hito 2

11. - [x] **Commit 10** — **Búsqueda agéntica (`expand_terms` / `regex` / `since`), clases `SelRoute` restantes, `006_session_events.sql` y `count_exact` (`VERIFIED_TRUE`)**
    - **Extensión de `SelRoute` (`crates/sfoltire-core/src/selroute.rs`):** añadir clases `Temporal` (`before`/`after`/`when`/`yesterday`/`ayer`/`antes`/`después`/fechas ISO) y `StateUpdate` (`current`/`latest`/`updated`/`changed`/`actual`/`vigente` con `routing_hint` hacia `truth_query`), y alinear `GLOBAL_COUNT_HINT` al nombre real de la tool MCP `count_exact`.
    - **Parámetros agénticos en `search_hybrid` (MCP, conservando intactos los 8 nombres existentes) y `POST /v1/search` (REST):**
      - `expand_terms: Option<Vec<String>>` (`<= 8` términos no vacíos): ejecutar como brazo FTS disyuntivo explícito (`~0.80x` de peso, separado del brazo conjuntivo `AND` primario a `1.0x` para no degradar `R@1` en queries literales de `B6`), **y propagar `expand_terms` (y spans de `regex`) hacia `make_excerpt` / `extract_relevant_snippet_with_span`** para que agujas en `TAIL` (`> 5.5K` chars) con `winning_span == None` nunca sufran truncamiento a `L1`.
      - `regex: Option<String>`: validador puro en Rust (`regex::RegexBuilder` con `size_limit(1 << 20)`, largo `<= 256` chars, rechazo HTTP `400` / error MCP claro ante backreferences `\1..\9`, lookarounds `(?=`/`(?!`/`(?<=`/`(?<!` y cuantificadores `{m,n}` con `n > 100`, más traducción segura de `\b` PCRE → `\y` POSIX ARE fuera de `[...]`), ejecutado con `SET LOCAL statement_timeout = '2000ms'` como brazo léxico determinista (y habilitando búsqueda cuando `query` está vacío y `regex` presente).
      - `since: Option<String>` (RFC3339 / ISO-8601 `TIMESTAMPTZ` validado con error `400` si es inválido): aplicado en **todos** los brazos candidatos (`FTS`, `trgm` y forzando la rama `JOIN memory_blocks mb` con `mb.created_at >= $since` en el CTE HNSW de `memory_block_chunks` antes del `LIMIT`, además de hidratación).
      - Actualizar `skills/sfoltire/SKILL.md` documentando `expand_terms`, `regex`, `since` y `count_exact` en formato ultracompacto.
    - **Migración `migrations/006_session_events.sql` + Ledger `session_events` (anti-loop `O(1)` y puente `stdio` ↔ HTTP):**
      - Aditiva (`IF NOT EXISTS`, sin `BEGIN`/`COMMIT`), usando **`session_id UUID REFERENCES sessions(id) ON DELETE SET NULL`** (nunca `TEXT`), `event_kind` en `('tool_call','tool_error','file_edit','fact_conflict','mcp_search','mcp_recall','fold')`, `turn_idx`, `block_id`, `tool_name`, `target_ref`, `error_sig`, `outcome`, `created_at`, índices `(project, event_kind, created_at DESC)` y `(project, session_id, event_kind, created_at DESC)`.
      - Escritura *best-effort* no-fatal (`tracing::warn!`) desde proxy y `mcp_server.rs` (registrando `mcp_search` y `mcp_recall` incluso bajo `stdio` / `codemode`); limpieza en `clear_project`, `delete_project_cascade` y `reset_all_tables`; detector determinista de *doom loops* (`>= 3` fallos con igual `(tool_name, target_ref, error_sig)` en la sesión).
    - **Conteo global exacto `count_exact` (MCP tool `count_exact` con las 4 `ToolAnnotations` booleanas + REST `POST /v1/count`, sin `LIMIT K`):**
      - `SET LOCAL statement_timeout = '2000ms'`; modos `literal`, `regex` (con el mismo sanitizador anti-ReDoS), `events` (`COUNT(*)` + `GROUP BY` sobre `session_events`) y `symbols` (`COUNT(*)` / `GROUP BY` sobre símbolos AST e `indexed_files` / `code_edges`).
      - **Invariante anti-doble-conteo (obligatoria para `source: "VERIFIED_TRUE"`):** en `scope = "canonical_corpus"` (default), excluir sub-bloques hijos AST (`NOT (mem_id LIKE 'code:%' AND source_kind = 'read' AND symbol <> '')`) que duplican el bloque `code:` de archivo completo (`symbol = ''`), y deduplicar líneas en la franja de overlap (`260c`) de documentos `code:` `prose` multi-chunk por `(path, abs_line_no)`. Soportar `scope = "session_blocks"` (bloques `mem:%` / `session_id`) e informar explícitamente `counted_scope`, `exact_count`, `matched_blocks`, `distribution` y `sample_evidence` (`<= 5` líneas/spans).

12. - [x] **Commit 11** — **`AST-Distance Eviction Priority` (`d_AST` en `code_edges`), Sub-Task Boundary FSM y *soft page-fault***
    - **Puente `RefoldInput` → `code_edges` (`d_AST`):** construir el *Active Frontier* (archivos editados desde el último borde de subtarea + paths/símbolos del último stack trace/error activo + paths/símbolos nombrados en el turno actual del usuario), resolverlos a nodos `code:...` en `memory_blocks`, ejecutar BFS bidireccional de `3` saltos sobre **`code_edges`** (priorizando `call`/`import`/`inherit`/`use`/`define`) y entregar un `AstDistanceMap` puro a `sfoltire-core::refold` (cero SQL/IO en `sfoltire-core`).
    - **Prioridad de evicción y Sub-Task Boundary FSM:** detectar transiciones `edit -> test/build exit 0`, `git commit`/`git checkout`/`git switch` y ramas exploratorias muertas (`d_AST >= 3`); emitir tombstones lógicos append-only (`<= 48` tok) entre barridos y priorizar el plegado físico de bloques `d_AST >= 3` / subtareas cerradas únicamente durante **Epoch Sweeps** (respetando `committed_mem_ids` y `preserve_prefix_below_watermark`).
    - **Controlador de *soft page-fault*:** consultar `session_events` (`event_kind = 'mcp_recall'`) sobre bloques plegados en la época inmediata anterior (compatible con `stdio` MCP y `codemode`) para elevar dinámicamente `l_work_tokens` dentro de los topes de `EpochPolicy` (con decaimiento gradual tras épocas sin fallos de página).

13. - [x] **Commit 12** — **`count_semantic` (Cascada estilo LOTUS acotada con caché persistente)**
    - Migración aditiva `migrations/007_semantic_map_cache.sql`: caché `(chunk_sha256, predicate_sha256, map_model) -> matched BOOLEAN, reason_short TEXT, created_at` (limpiada en `reset_all_tables`).
    - MCP tool `count_semantic` (con las 4 `ToolAnnotations` booleanas; total MCP `10` tools ultracompactas) + REST `POST /v1/count/semantic`:
      - Filtro vectorial/CSLS sobre `memory_block_chunks` deduplicando sub-chunks de símbolos AST hijos frente a archivos completos: `csls_score < tau_low` → descarte determinista (`0` llamadas GPU).
      - Candidatos `>= tau_low` ordenados por `csls_score DESC` y evaluados en **micro-batches** (`4–6` chunks por prompt, `depth = 1`, tope `max_items <= 16` llamadas LLM por invocación, `max_tokens <= 96`, salida JSON estricta `{"matches":[...]}`) verificando también el tramo alto para evitar falsos positivos por negación (`"NO hace X"`), y reutilizando **`ThinkingToggleMode`** de `config.rs` (nunca flags hardcodeados incompatibles entre backends).
      - Protección de KV cache en 1 GPU: `concurrency = 1` por defecto cuando comparte `upstream_url` con el chat principal (evitando expulsar páginas KV de `131K`), habilitando `concurrency = 2..4` solo cuando `SFOLTIRE_MAP_UPSTREAM` apunta a un endpoint dedicado.
      - Respuesta siempre etiquetada **`source: "SEMANTIC_ESTIMATE"`** con `estimated_count`, `evaluated_chunks`, `cache_hits` y `unverified_above_cap` (jamás sobrescribe `VERIFIED_TRUE`).

14. - [x] **Commit 13** — **Gate Falsable de Hito 2**
    - Backup previo fuera del repo (`pg_dump -Fc`) → compilación `--release` → aplicar migraciones pendientes (`005_failed_attempts`, `006_session_events`, `007_semantic_map_cache`) en la instancia viva y verificar `0` errores.
    - Corridas falsables aisladas vía `/p/<bench_slug>/v1` (`activate: false`, espera `legacy_pending == 0 && null_pending == 0`, cleanup verificado al cierre):
      1. `test4-needle v1` (chat puro `> 140K` tokens crudos en ventana `131K`): `0` HTTP 400, primer turno pinneado + cola reciente intactos, aguja histórica recuperable desde bloques `episode/turns-*`.
      2. `test4-needle v2` (`TAIL` + `CSLS` + validación 2-hop con `expand_terms`).
      3. `RULER (cwe + fwe)`, `OOLONG` (`count_exact` + `count_semantic`) y `LongMemEval` (actualización de estado + multi-sesión).
      4. Auditoría bi-temporal (`0.0%` de hechos revocados en `truth_query` / `GET /v1/truth` por defecto) y auditoría de estabilidad de `cached_tokens` (`>= 95%` prefix-hit en turnos intra-época).

---

## Hito 3 — Multi-Upstream, MCP Streamable HTTP, `Truth Ledger v2` (Adjudicación Multi-IA) y Traductores de Protocolo (Commits 14–18)

15. - [x] **Commit 14** — **Multi-Upstream Routing (`/u/<alias>/v1` composable con `/p/<slug>/v1`) y Passthrough Cloud/Local**
    - Tabla de upstreams nombrados (`SFOLTIRE_UPSTREAMS` / settings JSON) + ruteo composable `/u/<alias>/v1`, `/p/<slug>/u/<alias>/v1` y header `X-Sfoltire-Upstream: <alias>` para operar modelos locales (`Qwen4`, `Gemma 4`, `Ollama`) y APIs cloud (`DeepSeek`, `OpenRouter`, `OpenAI`, `Anthropic`) en paralelo sobre la misma base PostgreSQL.
    - Passthrough seguro de `Authorization` / `SFOLTIRE_UPSTREAM_<ALIAS>_API_KEY` (jamás persistido en `messages`, `sessions` ni logs) y aislamiento de telemetría de sesión (`EpochPolicy`, `last_prompt_tokens`, `last_cached_tokens`) al cambiar `(upstream_alias, model)`.

16. - [x] **Commit 15** — **`POST /mcp` Streamable HTTP integrado en `sfoltire serve` (`:8083/mcp` y `/p/<slug>/mcp`)**
    - Endpoint JSON-RPC / Streamable HTTP MCP servido directamente por el proceso Axum principal (cero OpenSSL, reutilizando `SfoltireMcp` y auth Bearer cuando `SFOLTIRE_API_TOKEN` está activo).
    - Ruteo `/p/<slug>/mcp` para aislamiento automático por proyecto sin `stdio` ni `mcpo`, y visibilidad unificada en vivo de llamadas MCP en `Gateway.activity` y Web UI.

17. - [x] **Commit 16** — **`Truth Ledger v2`: Adjudicación Epistémica Multi-IA, Clustering de Proposiciones y Evidencia Verificable** *(precedido por Deep Research dedicado)*
    - *Pre-requisito de diseño:* ejecutar y auditar Deep Research específico sobre *Truth Maintenance Systems* (`JTMS`/`ATMS`), marcos de argumentación bipolar/abstracta (`Dung`), *Blinded Multi-LLM Debate / Scalable Oversight* y verificación asistida por testigos deterministas para evitar voto mayoritario correlacionado y *canonical-key drift*.
    - Migración aditiva `008_truth_adjudication.sql` + módulo puro en `sfoltire-core`: soporte explícito para proposiciones de oración completa (`claim_text`, `scope_json`/supuestos, embedding `halfvec(1024)` para clustering semántico anti-drift de `(subject, predicate)`), estado explícito de disputa (`CONTESTED` / `DISPUTED` visible en `truth_query` cuando coexisten `CLAIMED` incompatibles de distintos modelos/agentes), jerarquía estricta de evidencia (*Execution/SQL/AST Witness* > *Span primario verificado* > *Crítica ciega cross-familia* > *Claim aislado*), cambio de default en `report_fact` para exigir `evidence_ref` verificable antes de otorgar `VERIFIED_TRUE` (degradando claims sin testigo a `CLAIMED`), y protocolo de evaluación ciega (`blind_review` ocultando `author_model` para eliminar sesgo de autoridad/auto-preferencia).

18. - [x] **Commit 17** — **Traductores nativos `/v1/messages` (Anthropic) y `/v1/responses` (OpenAI Responses)**
    - Adaptadores streaming y no-streaming en Capa 1 hacia el pipeline unificado `ReFold` + `EpochPolicy` + `Blackboard`, permitiendo conectar **Claude Code** y **Codex CLI** directamente contra `sfoltire` (incluyendo `/p/<slug>/v1/messages` y `/p/<slug>/v1/responses`) respetando la integridad de `tools`, bloques `thinking`/`redacted_thinking` y `stop_reason`.

19. - [x] **Commit 18** — **Harnesses & Adapters (`sfoltire integrate` y normalización de `reasoning_effort`)**
    - Autodetección de Gentle Shell (`~/.gentle-shell/agent/` resuelto vía `IntegrateContext.home`) y soporte de URL HTTP MCP (`:8083/mcp`) en `sfoltire integrate`; respeto dinámico de `SFOLTIRE_BIND` al generar snippets (en lugar de `LOCAL_URL` fijo); normalización opcional de `reasoning_effort` (`medium -> low/high`) según capacidades del upstream.

---

## Hito 4 — Docker Multi-Arch Liviano, Web UI, Mantenimiento, Hardening EOQ/Epistémico y Release `v0.2.0` (Commits 19–25)

20. - [x] **Commit 19** — **Embedder Docker liviano multi-arch y resiliencia de autodetección**
    - Evaluar y empaquetar perfil liviano multi-arch (`amd64` + `arm64`, Harrier-0.6B cuantizado ~373 MB vs `~2.3 GB` de `bge-m3` en TEI) verificando paridad de prefijos `InstructQueryOnly` (`1024d`) e invalidación limpia vía `sync_embed_space_signature`; mostrar nombre real del contenedor en el modal *Connect Clients* y cubrir fallback `/info` con tests `wiremock`.

21. - [x] **Commit 20** — **Correcciones Web UI, observabilidad y endurecimiento de `/health`**
    - Fórmula consistente de `SAVED (%)` y sincronización del badge `⚡` con compactaciones reales; selector temporal de vista (`1h · 6h · 24h · 7d · All`) desacoplado de `Limpiar`; columnas `<th>` redimensionables persistidas en `localStorage` (cero `.innerHTML`, paridad `es`/`en`/`zh`); ocultar `watch_roots` sensibles en `/health` no autenticado cuando `SFOLTIRE_API_TOKEN` está configurado.

22. - [x] **Commit 21** — **Mantenimiento (`sfoltire gc`), Instaladores y CI**
    - Subcomando `sfoltire gc --older-than 30d` (limpieza segura de sesiones huérfanas, `session_events` antiguos y bloques efímeros no referenciados + `VACUUM (ANALYZE)`); enmascarado de credenciales en `sfoltire init`; flujo `Update sfoltire` + verificación estricta `SHA-256` en descargas de `install.ps1` / `install.sh`; auditoría de workflows GitHub Actions para compatibilidad total con runners Node 24.

23. - [x] **Commit 22 (`21c11ad`)** — **Web UI: Tope dinámico de altura persistida en `#messages` y scroll independiente en `.sessions-detail`**
    - Acotar valores sobredimensionados de `#messages` en `localStorage` (`sfoltire.panelHeights` > `max(960px, 1.15 * innerHeight)`) limpiando automáticamente alturas corruptas, y fijar `.sessions-detail .scrollbox` con `clamp(460px, calc(100vh - 210px), 760px)` + `overflow-y: auto` + `resize: vertical` (`align-items: start` en `.sessions-split`), manteniendo cero `.innerHTML` y validación `node --check`.

24. - [x] **Commit 23 (`eba0668`)** — **Unificación Matemática `EpochPolicy` EOQ sobre Piso Irreducible (`L_floor`), Frontera Activa de Tools y Anti-Bucle Inter-Turno**
    - **Modelo cerrado EOQ dinámico sin constantes mágicas (`crates/sfoltire-core/src/epoch.rs` + `refold.rs` + `service.rs`):**
      - Unificar `eff_reserve = reserve_output.min(max_ctx / 3)` en `EpochPolicy::compute` para que clientes con `max_tokens` alto (ej. `32,768`) nunca colapsen `c_safe` a `0` en ventanas menores (`32K`–`64K`), manteniendo identidad exacta cuando `reserve_output <= max_ctx / 3`.
      - Derivar `mean_turn_tokens` ($d_{\text{turn}}$) dinámicamente de la densidad real de tokens por turno de la sesión (en lugar de `1_024` fijo) y evaluar el umbral de barrido dinámico $H_{\text{dyn}}$ sobre el **piso post-barrido irreducible real** $L_{\text{floor}} = E_{\text{live}} - S_{\text{reclaimable}}$ (donde $S_{\text{reclaimable}} = S_{\text{refold}} + S_{\text{cot}}$):
        $$H_{\text{dyn}} = \min\!\left(C_{\text{emergency}},\; \max\!\big(H_{\text{activate}},\; L_{\text{floor}} + \Delta_{\text{req}}\big)\right)$$
        con $\Delta_{\text{req}} = \text{align}_q\!\big(\min(\Delta^*_{\text{EOQ}}(L_{\text{eff}}, d_{\text{turn}}),\; \text{band},\; \text{headroom}/2)\big)$. Garantiza continuidad exacta en $H_{\text{activate}}$ cuando $L_{\text{floor}} \le L_{\text{low}}$ y elimina el *thrashing* turno a turno cuando un compactador externo (`gentle-pi` / `OpenCode`) o diálogo largo deja $L_{\text{floor}} \ge H_{\text{activate}}$, escalando automáticamente en cualquier ventana (`16K`..`1M`) y quantum (`256` EXL3, `2048` GDN `llama.cpp`, `1024` Cloud, `1` SGLang).
      - Sincronizar `prune_active_epoch_cot` con la misma estimación calibrada `chars_per_token_x100` y el mismo borde de barrido de época (conservando íntegros los últimos `keep_recent.max(2)` CoTs sin doble truncamiento inter-turno).
    - **Monotonicidad e inmunidad de stubs (`is_folded_stub`):** impedir en `plan_refold_session` (`refold.rs`) y `plan_text_refold` (`service.rs`) que stubs existentes (`[folded:...`, `[DELTA vs mem:...`, `[IDENTICAL to mem:...`) entren a `by_kind` o se re-plieguen.
    - **Frontera Activa Señal #4 + `tail_horizon` medido en observaciones plegables (`ast_eviction.rs` + `refold.rs`):** incorporar paths referenciados en las últimas llamadas `tool_calls` del asistente posteriores al último `SubtaskBoundary` dentro del *Active Frontier* (`d_AST = 0`), medir `tail_horizon` en bloques elegibles para plegado (no mensajes cortos `UnderBudget`) y proteger `min_keep = 1` en `BlockKind::Read` no cerrados.
    - **Preservación de código ejecutable en `assistant.tool_calls` (`Slot::ToolArg`):** no plegar argumentos recientes ni claves ejecutables (`code`, `script`, `command`, `cmd`, `query`, `pattern`, `regex`) salvo desborde extremo antiguo, evitando imitación few-shot de `[folded:...]` en `codemode`.
    - **Tombstone sin colisión semántica y detector *soft page-fault* de re-lectura (`epoch.rs`, `session_events.rs`, `service.rs`):** reemplazar `[epoch_tombstone: compacted ...]` por `[sfoltire_archive: offloaded ...; NOT compacted, recall_memory]` emitido únicamente en barridos consolidados (conservando compatibilidad de prefijo con `[epoch_tombstone:` en el parser de sufijos), y contabilizar re-lecturas de archivos ya plegados (`recent_folded_paths`) como *soft page-faults* que elevan `l_work`, pinnean el archivo en la frontera activa e inyectan `[sfoltire_reread: ...]` (`<= 40` tok) en `tail.step` ante re-lecturas repetidas.

25. - [x] **Commit 24** — **Hardening `Truth Ledger v2.1` (Fallo Cerrado de Spans, `dry_run`, JSON Pointer, Baja Auditada), Inspector Visual en Vivo de Pizarra Web UI y Protocolo `SKILL.md` / Multi-Upstream Cloud**
    - **Migración aditiva `migrations/009_truth_audit_and_explainability.sql` (`IF NOT EXISTS`, sin `BEGIN`/`COMMIT`, sin `DROP`):**
      - Añadir a `truth_facts`: `downgrade_reason TEXT`, `revoked_by TEXT`, `revoked_reason TEXT` para persistir motivos de degradación `VERIFIED_TRUE -> CLAIMED` y auditoría bi-temporal de bajas sin evaporación silenciosa de filas.
      - Añadir a `truth_witnesses`: `entailment_claim TEXT`, `asserted_by_agent TEXT NOT NULL DEFAULT ''`, `asserted_by_family TEXT NOT NULL DEFAULT ''`, `verified_excerpt TEXT` (acotado `<= 1200` chars) para distinguir explícitamente *"el span existe con este SHA-256"* de *"quién afirma que ese span implica la proposición"*.
    - **Integridad determinista de testigos y citas (`crates/sfoltire-gateway/src/db/truth.rs` + `store.rs`):**
      - Corregir bug SQL en `probe_witness_ref` para `event:<event_id>` (`WHERE project = $1 AND event_id = $2`, no `id = $2`).
      - **Fallo cerrado en spans (`slice_lines_for_span` + `validate_citations`):** rechazar con `400 Bad Request` cualquier cita `mem:<id>#Lx-Ly` / `code:<id>#Lx-Ly` cuyo rango `[Lx, Ly]` caiga fuera de `[line_start, line_end]` del bloque (jamás volver a hashear el bloque completo en silencio cuando el span no intersecta).
      - **Resolución canónica de `file:<path>[#Lx-Ly]` y selector JSON Pointer (`#json:/ptr`):** resolver rutas relativas/absolutas por coincidencia exacta o sufijo único no ambiguo (`ends_with_segments`; error explícito si coincide con `> 1` archivos), soportar rangos `#Lx-Ly` sobre `file:` y soportar aserciones JSON Pointer deterministas (`mem:<id>#json:/a/b=expected` y `file:<path>#json:/a/b=expected`) más `scope` explícito en `count_exact:<mode>[@session_blocks|@canonical_corpus]:<pattern>:<expected>`.
      - **Preflight `truth_adjudicate(op = "dry_run")`:** validar en seco `witness_ref` y `citations` sin insertar filas, devolviendo `valid`, `resolved_kind`, `granted_tier`, `resolved_path_or_block`, `line_bounds`, `excerpt_preview`, `content_sha256` y diagnóstico accionable si falla.
      - **Baja lógica auditada (`DELETE /v1/truth/{id}`):** reemplazar `DELETE FROM truth_facts` duro por revocación bi-temporal auditada (`invalidated_at = NOW()`, `truth_status = 'SUPERSEDED'`, `adjudication_state = 'SUPERSEDED'`, `revoked_by`, `revoked_reason`), exigiendo `?force=true` para retirar hechos `VERIFIED_TRUE` `Tier >= 2` (reservando borrado físico solo a `clear_project` / `delete_project_cascade` / `reset_all_tables` / `gc`).
      - **Calibración epistémica y métricas reales:** topear `confidence` según `evidence_tier` (`Tier 0 <= 0.50`, `Tier 1 <= 0.80`, `Tier 2 <= 0.90`, `Tier 3 <= 1.0`), exponer conteo/lista de `QUALIFIES_SCOPE` entrantes en `truth_query` (aclarando que `current` es el hecho vigente de mayor jerarquía epistémica `VERIFIED_TRUE > FALSIFIED > CONSENSUS_SUPPORTED > CLAIMED`), y corregir `blackboard_stats` (`cross_agent_resolutions`, `contested`, `consensus_supported`, `distinct_agents`/`distinct_models` incluyendo autores de `truth_edges`, `truth_witnesses` y `truth_adjudications`).
    - **Inspector Visual Explicable y Auto-Refresh en Vivo de Pizarra Web UI (`static/index.html`, `static/app.js`, `static/styles.css`, `GET /v1/truth/{id}/detail`):**
      - Nuevo endpoint `GET /v1/truth/{id}/detail` devolviendo el expediente completo de un hecho: proposición completa, `polarity`, `scope_json`, `value_json` íntegro, `falsifier_text`, `crux_cmd`, `downgrade_reason`, `revoked_by`/`revoked_reason`, testigos `truth_witnesses` (con `verified_excerpt`, `content_sha256` y `entailment_claim`), aristas entrantes/salientes `truth_edges` (`ATTACKS`, `SUPPORTS`, `QUALIFIES_SCOPE`, `DEPENDS_ON`) con las proposiciones vecinas del `topic_cluster_id`, e historial `truth_adjudications` (dossiers y veredictos dual-pass).
      - Panel/drawer maestro-detalle en `#tab-truth` al hacer clic en cualquier fila (cero `.innerHTML`, paridad estricta `es`/`en`/`zh`): muestra claramente **Qué postula** (`proposition_text` + `polarity` + `scope`), **Estado y Nivel de Evidencia** (`T0..T3` + `CONTESTED` / `QUALIFIED` / `downgrade_reason`), **Por qué se verificó o refutó** (citas verificadas con SHA-256, aristas de refutación/alcance y veredictos de jueces cross-family), más filtro `include_revoked` en la tabla, desglose de `CONTESTED` / `CONSENSUS` en las tarjetas KPI y polling ágil (`<= 2.5s`) cuando `#tab-truth` está activa (detectando escrituras MCP `stdio` al instante).
      - Añadir pestaña/guía **Cloud Multi-Upstream (`/u/<alias>/v1`)** en el modal *Conectar clientes* para enrutar proveedores cloud de `OpenCode` / `Pi` / `Claude Code` a través de `sfoltire` (activando `ReFold` + `EpochPolicy` + persistencia de sesiones sobre modelos en la nube).
    - **Actualización exhaustiva de `skills/sfoltire/SKILL.md` (embebido con `include_str!`):**
      - Documentar con ejemplos exactos los formatos deterministas de `witness_ref`, la regla de **atomicidad de proposiciones** (separar datos numéricos/spans verificables de hipótesis causales), el uso obligatorio de `op: "dry_run"` antes de `witness`/`report_fact(VERIFIED_TRUE)`, la semántica de `QUALIFIES_SCOPE` vs `REFUTES`, la regla de independencia cross-family en `dossier -> verdict`, y el ruteo `/u/<alias>/v1` para agentes cloud, sincronizando copias instaladas vía `sfoltire integrate`.

26. - [x] **Commit 25 (`e5f53b6`)** — **Benchmarks Finales, Identidad Visual, Documentación Cuatrilingüe y Release `v0.2.0` (Local; push/tag en Prompt 3)**
    - Corridas finales verificadas sobre el binario endurecido (`Qwen4` re-validación `B2`/`B4` + `RULER 32K` + `LongMemEval`, batería completa `Qwen3.8-27B` incluyendo `B1/B2/B3/B5`, `Pi B4 n=3`, `NoLiMa v2` y `RULER 32K`, más sonda `T9` de fallo cerrado de spans / `dry_run` / JSON Pointer) vía `/p/<bench_slug>/v1` con `activate: false`, verificando `0` KBs `bench_*` residuales en `:5433/cortex` y restauración de `TabbyAPI qwen4` (`max_ctx: 131072`).
    - Ícono coherente (`web.rs`, `index.html`, `sfoltire-tray/src/icons.rs`), capturas limpias `docs/assets/ui-dark.png` / `ui-light.png` sobre KB sintética `showcase-app` (eliminada tras capturar, cero rutas privadas o IPs LAN), `docs/assets/benchmarks-hero.svg`, `CHANGELOG.md`, los **4 `README`s sincronizados** (`README.md`, `README.es.md`, `README.pt-BR.md`, `README.zh.md` destacando cero configuración manual de BD + PG17 vs SQLite) y `docs/index.html` generado desde los JSON verificados.
    - Bump `0.1.7 -> 0.2.0` en `Cargo.toml` y `crates/sfoltire-tray/Cargo.toml` con ambos `Cargo.lock` actualizados, fix race FK en `db/store.rs` / `embed.rs`, fix `clippy::type_complexity` en `sfoltire-tray/src/icons.rs`, verificados `fmt`, `clippy -D warnings` (workspace + cross Windows tray), `hygiene`, `node --check`, `509` tests en verde (`149 + 190 + 122 + 2 + 5 + 41`), builds `--release --locked` (gateway + tray), y gateway `:8083` operando en `version: "0.2.0"`. *(Push a `origin/main`, tag `v0.2.0` y `release.yml` reservados para Prompt 3.)*

27. - [x] **Commit 26 (`1340a39`)** — **Charts editoriales de benchmark, dossier cuatrilingüe, tabla de ecosistema y contexto Docker slim**
    - Gráficos SVG editoriales (`docs/assets/benchmarks-hero.svg`, `docs/assets/benchmarks-retrieval-counting.svg`), dossier interactivo `docs/index.html` con i18n `es`/`en`/`pt`/`zh` (paridad `20` claves `eco_*` x `4` locales) y tabla de ecosistema de context gateways; `.dockerignore` slim.

28. - [x] **Commit 27 (`ee2a094`)** — **Auditoría adversarial factual de READMEs y dossier (JD-A-001..008)**
    - Corrección de la fila `HOL Guard + CIGAR` (app de escritorio gratuita, runtime local open source, hook CIGAR opcional `Apache-2.0`, planes cloud sin tope de tokens declarado; eliminada la capa de tope inexistente `1M tokens/mes` y la descripción de proxy de compresión cloud) en los `4` READMEs y `docs/index.html`.
    - Divulgación de que el brazo `Headroom B5 Qwen3.8` es passthrough (resultados idénticos al brazo directo) y de que `T6b_chat_e2e_recall` es parcial (sonda v0.1).
    - Precisión de capas del comparador `Headroom` (`B1/B2/B3/B5`), `LeanCTX` (`~78 tools / 5` entradas), `RTK` (`Apache-2.0 (CLI) + BUSL-1.1 (engine)`) y fila directa `NoLiMa v2` corregida a `184K` crudos.
    - **JD-A-003 (`B7` contexto obsoleto) quedó deliberadamente como referencia v0.1** (la nota ya lo aclara); la evidencia cruda v0.2.0 se resolverá en la corrida de evidencia `CIGAR` en máquina limpia, no antes del tag.

29. - [x] **Commit 28 (`978a978`)** — **Migración de licencia del proyecto `Apache-2.0 -> AGPL-3.0-only`**
    - `LICENSE` reemplazada por el texto AGPL-3.0 verbatim (byte-idéntico a `/usr/share/common-licenses/AGPL-3.0`, SHA-256 `0d96a4ff…79abcb0`), `license = "AGPL-3.0-only"` en `Cargo.toml` (workspace) y `crates/sfoltire-tray/Cargo.toml` (`core`/`gateway` heredan vía `license.workspace = true`), badges de los `4` READMEs, fila `sfoltire` de la tabla de ecosistema en los `4` READMEs y `eco_sfoltire_lic` en los `4` locales de `docs/index.html`, pie de `docs/assets/benchmarks-hero.svg` y nota de migración en `CHANGELOG.md` (`v0.1.x` permanece `Apache-2.0`; sin re-licenciar retroactivamente).
    - Licencias de terceros en la tabla de ecosistema (`Headroom`, `HOL Guard`/`CIGAR`, `LeanCTX`, `RTK`) **intactas**. Lockfiles sin cambios (`--locked` limpio).
    - Verificación local completa en verde: `cargo fmt --all -- --check` (workspace + tray), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --locked --workspace --all-targets`, `cargo check --locked --manifest-path crates/sfoltire-tray/Cargo.toml --all-targets`, `cargo test --test hygiene` (`2` passed), `node --check static/app.js`, paridad i18n `es`/`en`/`pt`/`zh` (146 claves por locale) y `reportData` JSON válido + SVG parseable.

---

## Backlog `v0.3.0` (Pospuesto deliberadamente para no complejizar `v0.2.0`)
- **`FastCDC + Zstd Dict` (`STORAGE EXTERNAL`):** innecesario a escala actual (~200 MB con `LZ4` nativo en PG 17); retomar solo para corpus multi-GB.
- **Worker `anchor_text` opt-in en ventana idle GPU (`>= 180s`, `SFOLTIRE_ANCHOR_ENRICH=false`) y Reranker Listwise QPP-gated:** pospuestos para preservar 100% del KV cache de `131K` en setups de 1 sola GPU (`24 GB VRAM`).
- **PPR dual estilo `HippoRAG 2` en CSR Rust, plegado opcional de Audio/Video por `SHA-256` y modo `/setup` web sin PostgreSQL inicial.**
