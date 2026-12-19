//! Reproducible CSLS lambda ablation probe (`0.70` vs `0.35` vs `0.0`) over a
//! B6-style mixed corpus (code + identifier typos + cross-lingual ES/ZH +
//! generic hub distractors) using real Harrier `:8082` embeddings on an
//! ephemeral `#[sqlx::test]` database.
//!
//! Run manually when a local embedder is live:
//! ```bash
//! DATABASE_URL="postgres://..." cargo test --test csls_probe -- --ignored --nocapture
//! ```

use sfoltire_core::FoldedBlock;
use sfoltire_gateway::config::Config;
use sfoltire_gateway::csls::ensure_query_bank;
use sfoltire_gateway::db::models::NewMemoryBlock;
use sfoltire_gateway::db::{search, store};
use sfoltire_gateway::embed::{
    encode_jobs_with_client_and_bank, to_storage_halfvec, EmbedClient, EmbedJob,
};
use sqlx::PgPool;

fn make_block(
    project: &str,
    id: &str,
    kind: &str,
    path: &str,
    symbol: &str,
    content: &str,
) -> NewMemoryBlock {
    NewMemoryBlock {
        mem_id: id.to_string(),
        project: project.to_string(),
        source_kind: kind.to_string(),
        path: path.to_string(),
        symbol: symbol.to_string(),
        line_start: 1,
        line_end: content.lines().count().max(1) as i32,
        raw_content: content.to_string(),
        folded_summary: format!("{kind} {path} {symbol}"),
        content_sha256: hex::decode(FoldedBlock::content_hash(content)).unwrap_or_default(),
        embedding: None,
        priority: 1.0,
        session_id: None,
    }
}

#[sqlx::test(migrations = "../../migrations")]
#[ignore = "requires live local Harrier embedder on :8082"]
async fn csls_lambda_ablation_b6_style_corpus(pool: PgPool) {
    let cfg = Config {
        embed_url: std::env::var("SFOLTIRE_EMBED_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8082/v1".to_string()),
        embed_model: std::env::var("SFOLTIRE_EMBED_MODEL")
            .unwrap_or_else(|_| "microsoft/harrier-oss-v1-0.6b".to_string()),
        embed_dim: 1024,
        embed_batch: 32,
        ..Config::default()
    };
    let client = EmbedClient::from_config(&cfg).expect("embed client");
    assert!(
        client.ping().await,
        "local embedder at {} must be reachable for csls_probe",
        cfg.embed_url
    );

    let bank = ensure_query_bank(&pool, &client)
        .await
        .expect("ensure_query_bank")
        .expect("resolved query bank");
    assert_eq!(bank.len(), 128);

    let proj = "csls-b6-probe";
    let docs: Vec<(&str, &str, &str, &str, &str)> = vec![
        (
            "mem:auth_bearer",
            "read",
            "crates/gateway/src/proxy/auth.rs",
            "validate_bearer_token",
            "pub fn validate_bearer_token(header: Option<&str>, expected: &str) -> bool {\n    let Some(raw) = header else { return false; };\n    let Some(tok) = raw.strip_prefix(\"Bearer \") else { return false; };\n    constant_time_eq(tok.as_bytes(), expected.as_bytes())\n}\n",
        ),
        (
            "mem:sse_framing",
            "read",
            "crates/gateway/src/proxy/stream.rs",
            "frame_sse_keepalive",
            "/// Emits `: ping\\n\\n` SSE comments while waiting for slow prefill headers,\n/// and buffers incomplete lines so `[DONE]` and `finish_reason` are never split.\npub fn frame_sse_keepalive(buf: &mut Vec<u8>, chunk: &[u8]) -> Vec<String> {\n    buf.extend_from_slice(chunk);\n    drain_complete_sse_lines(buf)\n}\n",
        ),
        (
            "mem:refold_watermarks",
            "read",
            "crates/core/src/refold.rs",
            "compute_watermark_tokens",
            "/// Computes high and low compaction watermarks relative to the immutable\n/// fixed prefix (system prompt + tool schemas) clamped to 75% of available ctx.\npub fn compute_watermark_tokens(max_ctx: usize, reserve: usize, fixed: usize, pct: f32) -> usize {\n    let avail = max_ctx.saturating_sub(reserve);\n    let clamped = fixed.min(avail * 3 / 4);\n    clamped + ((avail.saturating_sub(clamped) as f64) * pct as f64).round() as usize\n}\n",
        ),
        (
            "mem:truth_invalidation",
            "read",
            "crates/gateway/src/db/truth.rs",
            "propagate_stale_facts",
            "/// Marks live VERIFIED_TRUE blackboard facts as STALE whenever a file\n/// listed in `depends_on_paths` is modified by an Edit or Write tool.\npub async fn propagate_stale_facts(pool: &PgPool, project: &str, path: &str) -> Result<u64, Error> {\n    sqlx::query(\"UPDATE truth_facts SET truth_status = 'STALE' WHERE project = $1 AND $2 = ANY(depends_on_paths)\")\n}\n",
        ),
        (
            "mem:hnsw_search",
            "read",
            "crates/gateway/src/db/search.rs",
            "compute_effective_ef_search",
            "/// Configures PostgreSQL pgvector HNSW runtime parameters inside a transaction:\n/// SET LOCAL hnsw.ef_search and SET LOCAL hnsw.iterative_scan = relaxed_order.\npub fn compute_effective_ef_search(cfg_ef_search: i32, chunk_limit: usize) -> i32 {\n    cfg_ef_search.max(200).max(chunk_limit.min(1000) as i32).min(1000)\n}\n",
        ),
        (
            "mem:slug_guard",
            "read",
            "crates/gateway/src/proxy/routing.rs",
            "validate_project_slug",
            "/// Rejects directory traversal (`..`, `.`), encoded slashes (`%2f`, `%5c`),\n/// and control bytes in `/p/<slug>/v1` before Axum route matching.\npub fn validate_project_slug(raw: &str) -> Result<String, StatusCode> {\n    if raw.is_empty() || raw == \".\" || raw == \"..\" || raw.contains(\"..\") { return Err(StatusCode::BAD_REQUEST); }\n    Ok(raw.to_string())\n}\n",
        ),
        (
            "mem:chunk_cap",
            "read",
            "crates/gateway/src/chunking.rs",
            "cap_raw_chunks",
            "/// Enforces MAX_CHUNKS_PER_BLOCK = 32 on huge logs by retaining 4 head chunks,\n/// 4 tail chunks, high-priority error signal lines, and uniform middle stride.\npub fn cap_raw_chunks(source: &str, spans: Vec<Span>) -> Vec<Span> {\n    select_head_tail_errors_and_stride(source, spans, 32)\n}\n",
        ),
        (
            "mem:loop_detector",
            "read",
            "crates/core/src/deloop.rs",
            "detect_reasoning_loop",
            "/// Detects repetitive reasoning loops using sliding-window n-gram overlap\n/// including CJK character n-grams, aborting runaway streams cleanly.\npub fn detect_reasoning_loop(text: &str, window: usize) -> bool {\n    ngram_repetition_ratio(text, window) > 0.65\n}\n",
        ),
        (
            "mem:embed_space",
            "read",
            "crates/gateway/src/embed.rs",
            "embed_space_signature",
            "/// Strips quantization suffixes (-int8, -q4_k_m, -fp16, -onnx, -gguf) so\n/// switching quantization preserves stored vectors while switching models invalidates them.\npub fn embed_space_signature(model_id: &str) -> String {\n    normalize_model_family_signature(model_id)\n}\n",
        ),
        (
            "mem:ollama_ctx",
            "read",
            "crates/gateway/src/service.rs",
            "probe_ollama_ps_context",
            "/// Queries Ollama `/api/ps` to read the loaded model's real `context_length`\n/// instead of assuming a hardcoded 131K window.\npub async fn probe_ollama_ps_context(url: &str) -> Option<usize> {\n    fetch_ps_context_length(url).await\n}\n",
        ),
        (
            "mem:pg_lz4",
            "read",
            "migrations/004_lz4_and_csls.sql",
            "",
            "-- Enables lossless PostgreSQL LZ4 TOAST compression on large text columns\n-- (`memory_blocks.raw_content` and `messages.raw_content`) and stores CSLS hub baselines.\nALTER TABLE memory_blocks ALTER COLUMN raw_content SET COMPRESSION lz4;\n",
        ),
        (
            "mem:mcp_defaults",
            "read",
            "crates/gateway/src/mcp_server.rs",
            "search_hybrid_tool",
            "/// Exposes `search_hybrid` over stdio MCP with `exclude_session_folds = false`\n/// by default and returns winning `chunk_line_start` / `chunk_line_end` spans.\npub async fn search_hybrid_tool(args: SearchArgs) -> ToolResult {\n    run_hybrid_search(args).await\n}\n",
        ),
        // Generic / hub-like distractors (architectural summaries mentioning many terms).
        (
            "mem:hub_overview_1",
            "prose",
            "docs/overview.md",
            "",
            "The system architecture combines a local HTTP proxy server, database storage, configuration management, streaming responses, error handling, indexing pipelines, search queries, and background workers for general application workflows and developer productivity.",
        ),
        (
            "mem:hub_overview_2",
            "prose",
            "docs/faq.md",
            "",
            "Frequently asked questions about configuring the service, running tests, managing projects, debugging issues, checking health endpoints, tuning performance, and connecting external clients in local or containerized environments.",
        ),
        (
            "mem:hub_overview_3",
            "prose",
            "docs/changelog_notes.md",
            "",
            "General release notes covering bug fixes, refactoring improvements, database updates, search enhancements, streaming stability, authentication checks, and documentation updates across multiple modules and components.",
        ),
        (
            "mem:hub_overview_4",
            "prose",
            "docs/troubleshooting.md",
            "",
            "Troubleshooting guide: verify service ports, check logs for connection errors or timeouts, validate configuration environment variables, confirm database migrations completed, and restart the background daemon if needed.",
        ),
    ];

    let blocks: Vec<NewMemoryBlock> = docs
        .iter()
        .map(|(id, kind, path, sym, content)| make_block(proj, id, kind, path, sym, content))
        .collect();
    store::upsert_memory_blocks(&pool, &blocks)
        .await
        .expect("upsert");

    let jobs: Vec<EmbedJob> = blocks.iter().map(EmbedJob::from_new_block).collect();
    let encoded = encode_jobs_with_client_and_bank(&client, &jobs, Some(bank.as_ref()))
        .await
        .expect("encode with bank");
    store::replace_block_chunks_and_centroids(&pool, &encoded)
        .await
        .expect("store chunks");

    let null_hubs: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM memory_block_chunks WHERE project = $1 AND hub_baseline IS NULL",
    )
    .bind(proj)
    .fetch_one(&pool)
    .await
    .expect("count null hubs");
    assert_eq!(
        null_hubs, 0,
        "all chunks must have hub_baseline IS NOT NULL"
    );

    let queries: Vec<(&str, &str, &str)> = vec![
        // Code / architecture EN
        (
            "en-code",
            "constant time bearer token validation",
            "mem:auth_bearer",
        ),
        (
            "en-code",
            "how are SSE keepalive comments sent during slow prefill",
            "mem:sse_framing",
        ),
        (
            "en-code",
            "relative compaction watermark clamped to 75 percent of fixed prefix",
            "mem:refold_watermarks",
        ),
        (
            "en-code",
            "reject directory traversal and encoded slashes in project slug",
            "mem:slug_guard",
        ),
        // Identifier typos
        ("typo", "compute_efectiv_ef_serch", "mem:hnsw_search"),
        ("typo", "validat_projct_slg", "mem:slug_guard"),
        ("typo", "embed_spce_signatur", "mem:embed_space"),
        // Cross-lingual ES
        (
            "es-xling",
            "cómo se marcan como obsoletos los hechos verificados cuando se edita un archivo",
            "mem:truth_invalidation",
        ),
        (
            "es-xling",
            "cómo limita el chunker los logs gigantes a 32 fragmentos conservando errores",
            "mem:chunk_cap",
        ),
        (
            "es-xling",
            "cómo detecta la ventana real de contexto en Ollama consultando ps",
            "mem:ollama_ctx",
        ),
        // Cross-lingual ZH
        (
            "zh-xling",
            "如何检测推理流中的重复循环包括中文字符",
            "mem:loop_detector",
        ),
        ("zh-xling", "PostgreSQL大文本列的LZ4压缩配置", "mem:pg_lz4"),
    ];

    // Pre-embed all queries once through the query register.
    let mut query_vecs = Vec::with_capacity(queries.len());
    for (_, q, _) in &queries {
        let v = client.embed_query(q).await.expect("embed query");
        query_vecs.push(to_storage_halfvec(&v).0);
    }

    for (mode_name, weights) in [
        ("HYBRID [1.0, 0.8, 1.0, 1.2]", [1.0, 0.8, 1.0, 1.2]),
        ("VECTOR-ONLY [0, 0, 1.0, 0]", [0.0, 0.0, 1.0, 0.0]),
    ] {
        eprintln!("\n=== {mode_name} (n={}) ===", queries.len());
        for lambda in [0.0f64, 0.35, 0.70] {
            let mut r1 = 0usize;
            let mut mrr = 0.0f64;
            let mut misses = Vec::new();
            for ((cat, q, expected), qv) in queries.iter().zip(query_vecs.iter()) {
                let hits = search::hybrid_search(
                    &pool,
                    &search::SearchParams {
                        project: proj.to_string(),
                        query: if weights[0] > 0.0 {
                            (*q).to_string()
                        } else {
                            String::new()
                        },
                        top_k: 10,
                        weights,
                        include_ppr: false,
                        csls_lambda: lambda,
                        ..Default::default()
                    },
                    Some(qv),
                )
                .await
                .expect("search");
                let rank = hits
                    .iter()
                    .position(|h| h.mem_id == *expected)
                    .map(|i| i + 1);
                if rank == Some(1) {
                    r1 += 1;
                } else {
                    misses.push(format!("{cat}:{expected}=#{rank:?}"));
                }
                if let Some(r) = rank {
                    mrr += 1.0 / r as f64;
                }
            }
            let r1_pct = (r1 as f64 / queries.len() as f64) * 100.0;
            let mrr_avg = mrr / queries.len() as f64;
            eprintln!(
                "lambda={lambda:.2} -> R@1={r1}/{} ({r1_pct:.1}%), MRR={mrr_avg:.4}, non-top1={misses:?}",
                queries.len()
            );
        }
    }
}
