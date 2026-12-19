# Plan Maestro de Ingeniería — `sfoltire v0.2.0`

## Contexto e Invariantes
- **Stack objetivo:** Gateway Rust (`rustls`, cero OpenSSL) + `PostgreSQL 17` + `pgvector 0.8.7` (`halfvec(1024)`) + `pg_trgm 1.6` + `tree-sitter` + MCP + Web UI vanilla.
- **KB viva de referencia:** proyecto `sfoltire` con **~2.6K bloques (conteo vivo)** para validación de planes HNSW a escala real. Ningún test debe acoplarse a un conteo vivo fijo; cada test construye sus propios fixtures deterministas.
- **Invariantes obligatorias (`AGENTS.md`):**
  1. Higiene de repositorio público: cero rutas privadas del sistema anfitrión, cero IPs LAN y cero credenciales (`cargo test --test hygiene`).
  2. Cero OpenSSL en todo el workspace (`rustls` exclusivo).
  3. Web UI sin CDNs ni `.innerHTML` / `.outerHTML` / `insertAdjacentHTML` / `document.write`, con paridad i18n `es`/`en`/`zh`.
  4. Integridad de Capa 1 (transporte/SSE): jamás mutar `tools`, `response_format` ni gramáticas GBNF; jamás sintetizar `finish_reason: "stop"` ante truncamientos o errores; jamás contaminar `sessions.last_prompt_tokens` con estimados.
  5. Invariante epistémica y de prefijo KV: `CLAIMED` y `SEMANTIC_ESTIMATE` nunca sobrescriben `VERIFIED_TRUE`; preservar monotonicidad de `sessions.folded_mem_ids` y `preserve_prefix_below_watermark`.
  6. Migraciones SQL estrictamente aditivas (`003_...`, `IF NOT EXISTS`, sin `BEGIN`/`COMMIT`, sin `DROP`); `crates/sfoltire-tray` aislado en `[workspace] exclude`.
  7. Rigor forense: no alterar cifras de benchmarks en `docs/index.html` sin corrida real verificada.
  8. Verificación completa por commit: `cargo fmt` (workspace + tray), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --test hygiene`, `cargo test --workspace -- --test-threads=4`, `node --check crates/sfoltire-gateway/static/app.js` y `cargo build --release --workspace` ante migraciones SQL.

---

## Hito 1 — Sub-Chunk Vector Indexing, Aislamiento por Proyecto y Refactor Base (Commits 1–6 + Cierre) — **100% CERRADO**

1. - [x] **Commit 1 (`4a8cf35`)** — **Ruteo por proyecto `/p/<slug>/v1` y `activate: false` por defecto**
   - Middleware pre-routing `rewrite_project_prefix` montado por fuera del `Router` interno (preservando `Path<String>` escalar, `query` y auth Bearer previo), validación estricta `validate_project_slug` sobre bytes crudos, `ensure_project_row` en sesiones, `X-Sfoltire-Project` + `/p/<slug>/v1` en endpoints `/v1/*` y `/health?project=<slug>`, `#kb-activate-now` desmarcado por defecto y actualización de `SKILL.md`.

2. - [x] **Commit 2** — **Migración `003_memory_block_chunks.sql`, chunker híbrido Small-to-Big y backfill por batches**
   - Tabla `memory_block_chunks(block_id, project, chunk_idx, line_start, line_end, chunk_chars, is_legacy_single, embedding halfvec(1024), embedding_dim)` + índice HNSW (`m = 32, ef_construction = 200`) + seed zero-downtime marcando `is_legacy_single = (char_length(raw_content) > 600 AND (symbol = '' OR char_length(raw_content) > 1200))`.
   - Chunker híbrido Small-to-Big: código con `tree-sitter` (`<= 1200` chars, evitando duplicar símbolos en `file_mem_id` cuando el archivo ya emitió bloques con `symbol != ''` y sub-chunqueando completo si el AST dio `0` símbolos); prosa/logs/tool en ventanas `450–600` chars (~20% overlap, cortes en `\n\n` → `\n` → oración → espacio → límite UTF-8 válido) con prefijo `{path}\n{symbol}\n`; tope determinista `MAX_CHUNKS_PER_BLOCK = 32` (`4` cabeza + `4` cola + prioridad `is_error_signal_line` + stride uniforme).
   - `memory_blocks.embedding` mantenido como shim de centroide L2-normalizado de compatibilidad; `upsert_memory_blocks` idempotente (`IS DISTINCT FROM` sobre `content_sha256`); reemplazo transaccional `DELETE` + `INSERT UNNEST`; invalidación atómica en `sync_embed_space_signature`; limpieza explícita en `clear_project`, `delete_project_cascade` y `reset_all_tables`; backfill reanudable en batches HTTP (`16–32` bloques por lote vía `embed_documents`) respetando `embed_defer_secs`.

3. - [x] **Commit 3** — **Retrieval HNSW max-chunk en CTE de 2 etapas y snippets guiados por span**
   - CTE de 2 etapas sobre `memory_block_chunks` sin `DISTINCT ON` dentro del scan HNSW interno (`ORDER BY c.embedding <=> $2::halfvec ASC LIMIT $chunk_limit` → `DISTINCT ON (block_id)` → `ORDER BY score DESC LIMIT $cand`), con `chunk_limit = (cand * 4).max(top_k * 16).clamp(64, 1000)`, `SET LOCAL hnsw.ef_search = LEAST(1000, GREATEST(64, cfg.hnsw_ef_search, chunk_limit))` y `SET LOCAL hnsw.iterative_scan = relaxed_order`.
   - **Dos ramas SQL explícitas sin `OR`** para preservar el `Index Scan` HNSW:
     - *Rama global (`project == "*"`):* consulta sin predicado `WHERE c.project`, escaneando el índice HNSW directamente.
     - *Rama acotada a proyecto (`project != "*"`):* consulta con `WHERE c.project = $1` directo (jamás `WHERE ($1 = '*' OR c.project = $1)`).
   - Fallback FTS disyuntivo para consultas naturales multi-término parafraseadas + `extract_relevant_snippet_with_span` guiado por `(line_start, line_end)` del sub-chunk ganador y filtro de stopwords.

4. - [x] **Commit 4** — **Calibración de Rama B por familia, default MCP `exclude_session_folds: false` y bypass `recall_memory`**
   - Umbrales de sesión por `EmbedModelFamily` (`InstructQueryOnly`: `0.46` con `n >= 4` + `sim >= median + 0.06`, `0.48` con `n < 4`; `Asymmetric`: `0.52`/`0.54`; `Symmetric`: `0.58`), override `SFOLTIRE_SEMANTIC_RECALL_MIN_SIM` y `tracing::debug!`.
   - Constante compartida `DEFAULT_EXCLUDE_SESSION_FOLDS = false` para unificar MCP y REST en `search_hybrid` (excluyendo solo `think` salvo pedido explícito), exposición del span ganador (`chunk_line_start`/`chunk_line_end` o `line_start`/`line_end`) en la respuesta MCP `search_hybrid`, test de regresión garantizando paridad de defaults entre MCP y REST, y bypass explícito de ReFold sobre salidas de `recall_memory`.

5. - [x] **Commit 5** — **Watermarks relativos al prefijo fijo, extracción de `prune_chat_request_session` y persist-before-mutate**
   - `compute_watermark_tokens(max_ctx, reserve_output, fixed_prefix, pct)` aplicado tanto a `activate_pct` como a `target_low_pct` (contabilizando `system` + `tools` en solo lectura).
   - Extracción modular (`PruneContext`, `TailNotes`, `PrunePlan`), CoT aplanado, *persist-before-mutate* sin clonar `body["messages"]`, y piso `< 8K` bajo watermark cuando `has_recall_tool == false` respetando `committed_mem_ids`.

6. - [x] **Commit 6** — **Build release, backfill vivo, `EXPLAIN (ANALYZE, BUFFERS)` HNSW y Gate Falsable**
   - Compilación `cargo build --release --workspace` + migración `003_memory_block_chunks.sql` aplicada en vivo + backfill completo (`legacy_pending = 0`, `null_pending = 0`, `14,145` sub-chunks, `2773s`, `0` errores).
   - `EXPLAIN (ANALYZE, BUFFERS)` sobre la KB viva confirmando `Index Scan using idx_memory_block_chunks_embedding` en ambas ramas `OR`-free (`ef_search = 200`, `iterative_scan = relaxed_order`): **project-scoped `8.083 ms`** (`shared hit=6786`) y **global `3.420 ms`** (`shared hit=6748`).
   - Gate Falsable `test4-needle v2` en `TAIL` intacto vía `/p/bench_test4_v2/v1` (`activate: false`, `exclude_session_folds: false`, `admission_crush_chars = 4000`, `folded = 91/91`, `1,261` chunks, `legacy=0/null=0`, `/health` global intacto en `sfoltire` y cleanup verificado en `0` filas):
     - *End-to-end (`cp A` ~76K raw + `cp B` ~218K raw a 35.8K prompt):* **`literal 2/2`, `nolima 6/6`, `overflow400 = False`**.
     - *Criterio B (paráfrasis en `TAIL`):* **PASS** — **`#1 / #1 / #1`** (`T15` `#50 → #1` `vec=0.5976`, `T16` `#35 → #1` `vec=0.5622`, `T17` `#1` `vec=0.6675` con `needle_truncated = False`).
     - *Criterio A (NoLiMa 1-hop puro sin solape léxico en `TAIL`):* **NO alcanzó Top-3** (`T15` `#31` `vec=0.5131`, `T16` `#62` `vec=0.5064`, `T17` `#87` `vec=0.4686`, `fts = None`) — falsación útil: con Harrier 0.6B sobre 1,261 sub-chunks narrativos, el efecto *max-of-chunks* en distractores con múltiples nombres (`vec=0.544–0.576`) supera el salto geográfico implícito 1-hop; además en `chapter_003` (`L32-L35`) una única línea-párrafo `L32` (>600 chars) consumió el presupuesto del snippet antes de `L35` (`needle_truncated = True` en `T15`/`T16`, mientras `T17` `L37-L40` dio `needle_truncated = False`). Quedan ambos puntos registrados para ajuste dirigido.

7. - [x] **Micro-commit de cierre Hito 1** — **Fix de inanición de span por línea larga, `SFOLTIRE_CHUNK_TARGET_CHARS` y guardrails (`scripts/check.sh`, `.github/CODEOWNERS`)**
   - `extract_relevant_snippet_with_span` prioriza líneas con match dentro del span ganador y acota líneas largas sin match (`max_chars / 2` con `…`, UTF-8 safe), recorriendo empates (`fts == 0`) desde la cola hacia el inicio para descartar primero el overlap inicial.
   - `SFOLTIRE_CHUNK_TARGET_CHARS` (default `800`, rango `300..=1400`, overlap `~18%` tope `160c`) reduce `bench_test4_v2` de `1,261` chunks (`91` bloques, `13.86/bloque`) a **`937` chunks** (`92` bloques, `10.18/bloque`, **−26.5%**) sin invalidar los `14K` chunks ya generados.
   - Re-corrida verificada del Gate `test4-needle v2` (`TAIL`, `/p/bench_test4_v2/v1`, `activate: false`, `legacy=0/null=0`, cleanup verificado en `0` filas):
     - *Criterio B (paráfrasis en `TAIL`):* **`#1 / #1 / #1`** y **`needle_truncated = False` en las 3** (`T15` `L32-L35` `vec=0.5912`, `T16` `L32-L35` `vec=0.5523`, `T17` `L35-L40` `vec=0.6245`).
     - *Criterio A (`T15` `fts = None`):* `chapter_003` ahora selecciona el span real `L32-L35` con `needle_truncated = False` (`T15` `#34`, `T16` `#67`, `T17` `#85`).
   - Guardrails agregados: `scripts/check.sh` y `.github/CODEOWNERS`.

---

## Hito 2 — Recuperación de Alta Precisión, Compresión de Chats Puros, Conteo Exacto y Semantic Map-Reduce (Commits 7–13)

### Bloque 2A — Mitigación de Hubness (CSLS), Pool Multi-Chunk, Reranking Selectivo y Enriquecimiento Opt-in (Commits 7–9)

8. - [x] **Commit 7** — **Migración `004_lz4_and_csls.sql`, skip stubs `media/image/*`, `CSLS` en registro de query, pool `RN <= 2` y fusión `DBSF` dinámica**
   - `migrations/004_lz4_and_csls.sql` (aditiva, `IF NOT EXISTS`, sin `BEGIN`/`COMMIT`): compresión `LZ4` en `memory_blocks.raw_content` y `messages.raw_content`; columna `memory_block_chunks.hub_baseline REAL` (nullable); tabla caché `embed_query_bank (space_signature TEXT, query_idx SMALLINT, embedding halfvec(1024))` con limpieza coordinada en `sync_embed_space_signature` y `reset_all_tables`.
   - Skip de vectorización en stubs vacíos `media/image/*` (~130 chars sin descripción/OCR real), preservando vectorización si el bloque trae texto/OCR real.
   - `CSLS` hubness en Rust puro (0 BLAS externo, 0 re-embedding de los `~14K` chunks): banco estático de `~128` queries mixtas embeddeadas 1 sola vez usando el **camino de query** (con prefijo `Instruct: ...\nQuery: ` para `InstructQueryOnly`) y cacheadas en `embed_query_bank`; `hub_baseline` = media de las top-10 similitudes coseno contra el banco; cálculo al vuelo en `replace_block_chunks_and_centroids` + backfill CPU puro para `hub_baseline IS NULL`; `SFOLTIRE_CSLS_LAMBDA` (`f64`, default `0.70`, rango `0.0..=1.2`).
   - Búsqueda vectorial (`db/search.rs`): dos ramas SQL explícitas sin `OR`, `chunk_limit >= 200`, `ef_search = LEAST(1000, GREATEST(200, cfg.hnsw_ef_search, chunk_limit))`, `hnsw.iterative_scan = relaxed_order`, `csls_score = (1.0 - dist) - lambda * coalesce(hub_baseline, 0.0)`, pool multi-chunk `ROW_NUMBER() OVER (PARTITION BY block_id ORDER BY csls_score DESC, chunk_idx ASC) <= 2` (colapso final por `block_id` al construir `SearchHit`, listo para Commit 8), y fusión `DBSF` dinámica que pone peso `0.0` a brazos con `0` hits renormalizando los activos.

9. - [ ] **Commit 8** — **Reranking listwise QPP-gated sobre Top-20/25 crudos**
   - Disparo condicional por Query Performance Prediction (QPP) sobre el pool `RN <= 2` antes del colapso final por `block_id`, midiendo explícitamente impacto en TTFT del turno siguiente (evitando expulsar el KV cache del chat padre en 1 GPU).

10. - [ ] **Commit 9** — **Enriquecimiento de anclas opt-in (`SFOLTIRE_ANCHOR_ENRICH=false`)**
    - Generación en background de `anchor_text` repitiendo sujeto/símbolo original solo cuando `SFOLTIRE_ANCHOR_ENRICH=true` y la ventana idle del upstream es `>= 180s`.

### Bloque 2B — Compresión de Chats Puros, Ledger de Eventos, Conteo Exacto y Semantic Map-Reduce (Commits 10–13)

11. - [ ] **Commit 10** — ***Near-Duplicate Collapse* + *Episodic Turn Rollup***
    - Colapso determinista de párrafos/bloques casi duplicados (`>= 200` chars, `content_sha256` + 4-gram Jaccard → `[same as mem:xxxx]`) y empaquetado episódico de turnos antiguos de chat puro al superar `> 75%` sin bloques grandes plegables, preservando siempre `raw_content` intacto en DB.

12. - [ ] **Commit 11** — **Ledger `session_events` + `sfoltire_count_exact`**
    - Tabla `session_events` poblada en write-time (`tool_call`, `error_sig`, `file_edit`, `fact_conflict`) y tool HTTP + MCP `sfoltire_count_exact` (`COUNT(*)`, `GROUP BY`, `regexp_matches` sin `LIMIT K`) etiquetado `VERIFIED_TRUE`.

13. - [ ] **Commit 12** — **`sfoltire_count_semantic` (Semantic Map-Reduce)**
    - Default `filtered` (umbral coseno sobre chunks, sin `LIMIT 10`) y modo `exhaustive`; prefijo corto compartido, `enable_thinking: false`, `json_schema` estricto, concurrencia `1–2`, caché persistente en Postgres `(content_sha256, predicate_hash, map_model)`, siempre etiquetado `SEMANTIC_ESTIMATE`.

14. - [ ] **Commit 13** — **Gate Hito 2**
    - Verificación falsable integral: `test4-needle v1` (chat puro `> 140K` sin HTTP 400), `test4-needle v2` (`TAIL` + paráfrasis + CSLS/rerank), `RULER (cwe+fwe)`, `OOLONG` y `LongMemEval` frente al baseline `v0.1.7`.

---

## Hitos Posteriores de `v0.2.0` (Resumen)
- **Hito 3 — Multi-Upstream, `POST /mcp` HTTP y protocolos:** ruteo `/u/<alias>/v1`, passthrough de credenciales cloud, `POST /mcp` Streamable HTTP con observabilidad unificada en Web UI, `/v1/messages` (Anthropic) y `/v1/responses` (OpenAI), más mejoras en `sfoltire integrate`.
- **Hito 4 — Docker liviano, Web UI/UX, mantenimiento y release:** evaluación de embedder liviano multi-arch, corrección de `SAVED (%)` y filtros/columnas en Web UI, `sfoltire gc`, plegado opcional de audio/video, endurecimiento de instaladores/CI y actualización final verificada de `docs/index.html`.
