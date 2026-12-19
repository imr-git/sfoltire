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

## Hito 1 — Sub-Chunk Vector Indexing, Aislamiento por Proyecto y Refactor Base (Commits 1–6)

1. - [x] **Commit 1 (`4a8cf35`)** — **Ruteo por proyecto `/p/<slug>/v1` y `activate: false` por defecto**
   - Middleware pre-routing `rewrite_project_prefix` montado por fuera del `Router` interno (preservando `Path<String>` escalar, `query` y auth Bearer previo), validación estricta `validate_project_slug` sobre bytes crudos, `ensure_project_row` en sesiones, `X-Sfoltire-Project` + `/p/<slug>/v1` en endpoints `/v1/*` y `/health?project=<slug>`, `#kb-activate-now` desmarcado por defecto y actualización de `SKILL.md`.

2. - [x] **Commit 2** — **Migración `003_memory_block_chunks.sql`, chunker híbrido Small-to-Big y backfill por batches**
   - Tabla `memory_block_chunks(block_id, project, chunk_idx, line_start, line_end, chunk_chars, is_legacy_single, embedding halfvec(1024), embedding_dim)` + índice HNSW (`m = 32, ef_construction = 200`) + seed zero-downtime marcando `is_legacy_single = (char_length(raw_content) > 600 AND (symbol = '' OR char_length(raw_content) > 1200))`.
   - Chunker híbrido Small-to-Big: código con `tree-sitter` (`<= 1200` chars, evitando duplicar símbolos en `file_mem_id` cuando el archivo ya emitió bloques con `symbol != ''` y sub-chunqueando completo si el AST dio `0` símbolos); prosa/logs/tool en ventanas `450–600` chars (~20% overlap, cortes en `\n\n` → `\n` → oración → espacio → límite UTF-8 válido) con prefijo `{path}\n{symbol}\n`; tope determinista `MAX_CHUNKS_PER_BLOCK = 32` (`4` cabeza + `4` cola + prioridad `is_error_signal_line` + stride uniforme).
   - `memory_blocks.embedding` mantenido como shim de centroide L2-normalizado de compatibilidad; `upsert_memory_blocks` idempotente (`IS DISTINCT FROM` sobre `content_sha256`); reemplazo transaccional `DELETE` + `INSERT UNNEST`; invalidación atómica en `sync_embed_space_signature`; limpieza explícita en `clear_project`, `delete_project_cascade` y `reset_all_tables`; backfill reanudable en batches HTTP (`16–32` bloques por lote vía `embed_documents`) respetando `embed_defer_secs`.

3. - [x] **Commit 3** — **Retrieval HNSW max-chunk en CTE de 2 etapas y snippets guiados por span**
   - CTE de 2 etapas sobre `memory_block_chunks` sin `DISTINCT ON` dentro del scan HNSW interno (`ORDER BY c.embedding <=> $2::halfvec ASC LIMIT $chunk_limit` → `DISTINCT ON (block_id)` → `ORDER BY score DESC LIMIT $cand`), con `chunk_limit = (cand * 4).clamp((top_k * 16).max(64), 1000)`, `SET LOCAL hnsw.ef_search = LEAST(1000, GREATEST(64, cfg.hnsw_ef_search, chunk_limit))` y `SET LOCAL hnsw.iterative_scan = relaxed_order`.
   - **Dos ramas SQL explícitas sin `OR`** para preservar el `Index Scan` HNSW:
     - *Rama global (`project == "*"`):* consulta sin predicado `WHERE c.project`, escaneando el índice HNSW directamente.
     - *Rama acotada a proyecto (`project != "*"`):* consulta con `WHERE c.project = $1` directo (jamás `WHERE ($1 = '*' OR c.project = $1)`).
   - Fallback FTS disyuntivo para consultas naturales multi-término parafraseadas + `extract_relevant_snippet_with_span` guiado por `(line_start, line_end)` del sub-chunk ganador y filtro de stopwords.

4. - [ ] **Commit 4** — **Calibración de Rama B por familia, default MCP `exclude_session_folds: false` y bypass `recall_memory`**
   - Umbrales de sesión por `EmbedModelFamily` (`InstructQueryOnly`: `0.46` con `n >= 4` + `sim >= median + 0.06`, `0.48` con `n < 4`; `Asymmetric`: `0.52`/`0.54`; `Symmetric`: `0.58`), override `SFOLTIRE_SEMANTIC_RECALL_MIN_SIM` y `tracing::debug!`.
   - Constante compartida `DEFAULT_EXCLUDE_SESSION_FOLDS = false` para unificar MCP y REST en `search_hybrid` (excluyendo solo `think` salvo pedido explícito), exposición del span ganador (`chunk_line_start`/`chunk_line_end` o `line_start`/`line_end`) en la respuesta MCP `search_hybrid`, test de regresión garantizando paridad de defaults entre MCP y REST, y bypass explícito de ReFold sobre salidas de `recall_memory`.

5. - [ ] **Commit 5** — **Watermarks relativos al prefijo fijo, extracción de `prune_chat_request_session` y persist-before-mutate**
   - `compute_watermark_tokens(max_ctx, reserve_output, fixed_prefix, pct)` aplicado tanto a `activate_pct` como a `target_low_pct` (contabilizando `system` + `tools` en solo lectura).
   - Extracción modular (`PruneContext`, `TailNotes`, `PrunePlan`), CoT aplanado, *persist-before-mutate* sin clonar `body["messages"]`, y piso `< 8K` bajo watermark cuando `has_recall_tool == false` respetando `committed_mem_ids`.

6. - [ ] **Commit 6** — **Build release, backfill vivo, `EXPLAIN (ANALYZE, BUFFERS)` HNSW y Gate Falsable**
   - Compilación `cargo build --release --workspace`, backfill completo sobre la KB viva (`~2.6K bloques`), verificación `EXPLAIN (ANALYZE, BUFFERS)` confirmando `Index Scan using idx_memory_block_chunks_embedding`, y corrida del Gate Falsable vía `/p/bench_test4_v2/v1` (`activate: false`):
     - *Criterio A:* agujas NoLiMa no literales en `TAIL` ascienden a **Top-3 (`#1–#3`)** con párrafo íntegro en snippet (`needle_truncated == False`).
     - *Criterio B:* consultas parafraseadas por aguja ascienden a **Top-10** (objetivo Top-3).

---

## Hitos Posteriores de `v0.2.0` (Resumen)
- **Hito 2 — Compresión de chats puros, conteo exacto y Semantic Map-Reduce:** compresión `LZ4` en columnas `TEXT`, *Near-Duplicate Collapse*, *Episodic Turn Rollup*, tabla `session_events`, `sfoltire_count_exact` (`VERIFIED_TRUE`) y `sfoltire_count_semantic` (`SEMANTIC_ESTIMATE` con caché en Postgres).
- **Hito 3 — Multi-Upstream, `POST /mcp` HTTP y protocolos:** ruteo `/u/<alias>/v1`, passthrough de credenciales cloud, `POST /mcp` Streamable HTTP con observabilidad unificada en Web UI, `/v1/messages` (Anthropic) y `/v1/responses` (OpenAI), más mejoras en `sfoltire integrate`.
- **Hito 4 — Docker liviano, Web UI/UX, mantenimiento y release:** evaluación de embedder liviano multi-arch, corrección de `SAVED (%)` y filtros/columnas en Web UI, `sfoltire gc`, plegado opcional de audio/video, endurecimiento de instaladores/CI y actualización final verificada de `docs/index.html`.
