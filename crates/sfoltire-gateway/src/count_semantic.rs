//! LOTUS-style bounded semantic counting (`count_semantic` MCP tool &
//! `POST /v1/count/semantic` REST).
//!
//! Pipeline:
//! 1. Embed `predicate` via the active query-register embedder.
//! 2. Retrieve candidate chunks from `memory_block_chunks` using HNSW + CSLS
//!    (`csls_score = cos(q, c) - lambda * hub_baseline`), excluding child AST
//!    symbol blocks (`NOT (mem_id LIKE 'code:%' AND source_kind = 'read' AND symbol <> '')`)
//!    so code files are never double-counted.
//! 3. Deterministically discard chunks with `csls_score < tau_low` (`0` GPU calls).
//! 4. Batch-lookup persistent `semantic_map_cache` keyed by
//!    `(chunk_sha256, predicate_sha256, map_model)`.
//! 5. Evaluate cache misses (ordered by `csls_score DESC`, including the high
//!    band so negations like `"does NOT perform X"` are rejected) in compact
//!    micro-batches (`4–6` chunks per prompt, `depth = 1`, hard-capped at
//!    `<= 16` LLM calls, `temperature = 0.0`, `apply_thinking_off`).
//!    - Single-GPU KV-cache protection: runs strictly sequentially
//!      (`concurrency = 1`) when sharing `upstream_url` with main chat; enables
//!      bounded parallelism (`concurrency = 3`) only when `SFOLTIRE_MAP_UPSTREAM`
//!      points to a dedicated endpoint.
//! 6. Persist verified results to `semantic_map_cache` and return a response
//!    unconditionally tagged `source: "SEMANTIC_ESTIMATE"` (never `"VERIFIED_TRUE"`,
//!    never writes to `truth_facts`).

use std::collections::HashMap;
use std::time::Duration;

use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sqlx::{Acquire, PgPool};

use crate::config::Config;
use crate::embed::{to_storage_halfvec, EmbedClient};
use crate::error::GatewayError;

pub const SEMANTIC_ESTIMATE_SOURCE: &str = "SEMANTIC_ESTIMATE";
pub const DEFAULT_TAU_LOW: f64 = 0.20;
pub const DEFAULT_MAX_LLM_CALLS: usize = 16;
pub const HARD_MAX_LLM_CALLS: usize = 16;
pub const MICRO_BATCH_SIZE: usize = 5;
pub const MAX_MATCHED_EVIDENCE: usize = 10;
pub const MAP_MAX_TOKENS: u32 = 160;
const MAX_CANDIDATE_SCAN: i64 = 512;
const MAX_CHUNK_CHARS_FOR_PROMPT: usize = 1_400;
const DEDICATED_MAP_CONCURRENCY: usize = 3;
const MAP_MODEL_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MAP_CALL_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CountSemanticRequest {
    #[serde(default)]
    pub project: Option<String>,
    /// Natural-language semantic predicate to evaluate against corpus chunks.
    pub predicate: String,
    #[serde(default)]
    pub path_prefix: Option<String>,
    #[serde(default)]
    pub source_kinds: Option<Vec<String>>,
    /// CSLS lower threshold below which chunks are deterministically discarded
    /// with 0 LLM calls (default `0.20`).
    #[serde(default)]
    pub tau_low: Option<f64>,
    /// Maximum LLM micro-batch calls per invocation (default `16`, hard-cap `16`).
    #[serde(default)]
    pub max_llm_calls: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountSemanticEvidence {
    pub mem_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub path: String,
    pub line_start: i32,
    pub line_end: i32,
    pub csls_score: f64,
    pub reason_short: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountSemanticResponse {
    pub project: String,
    pub predicate: String,
    pub source: String,
    pub estimated_count: i64,
    pub candidate_chunks: usize,
    pub evaluated_chunks: usize,
    pub cache_hits: usize,
    pub llm_calls: usize,
    pub unverified_above_cap: usize,
    pub matched_evidence: Vec<CountSemanticEvidence>,
}

#[derive(Debug, Clone, sqlx::FromRow)]
struct CandidateChunkRow {
    mem_id: String,
    chunk_idx: i16,
    path: String,
    block_line_start: i32,
    chunk_line_start: i32,
    chunk_line_end: i32,
    raw_content: String,
    raw_cos: f64,
    hub_baseline: f64,
}

#[derive(Debug, Clone)]
struct PreparedCandidate {
    mem_id: String,
    path: String,
    line_start: i32,
    line_end: i32,
    csls_score: f64,
    chunk_text: String,
    chunk_sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
struct MapBatchOutput {
    matches: Vec<MapBatchItem>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct MapBatchItem {
    idx: usize,
    matched: bool,
    #[serde(default)]
    reason: String,
}

#[derive(Debug, Clone)]
struct CachedVerdict {
    matched: bool,
    reason_short: String,
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

fn escape_like_prefix(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Slice the chunk's line span out of `raw_content` relative to `block_line_start`.
fn extract_chunk_text(
    raw_content: &str,
    block_line_start: i32,
    chunk_line_start: i32,
    chunk_line_end: i32,
) -> String {
    let lines: Vec<&str> = raw_content.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let base = block_line_start.max(1);
    let start_idx = chunk_line_start.saturating_sub(base).max(0) as usize;
    let end_idx = chunk_line_end.saturating_sub(base).max(0) as usize;
    let slice = if start_idx < lines.len() {
        let clamped_end = end_idx.min(lines.len() - 1).max(start_idx);
        lines[start_idx..=clamped_end].join("\n")
    } else {
        raw_content.to_string()
    };
    sfoltire_core::truncate_chars(&slice, MAX_CHUNK_CHARS_FOR_PROMPT).to_string()
}

/// Resolve concurrency for map micro-batches:
/// - `1` (strictly sequential) when sharing `upstream_url` with main chat (protects 1-GPU KV cache).
/// - `DEDICATED_MAP_CONCURRENCY` (`3`, in `2..=4`) only when `SFOLTIRE_MAP_UPSTREAM` is distinct.
pub fn resolve_map_concurrency(cfg: &Config) -> usize {
    if cfg.map_uses_dedicated_upstream() {
        DEDICATED_MAP_CONCURRENCY
    } else {
        1
    }
}

async fn resolve_map_model(http: &reqwest::Client, cfg: &Config) -> String {
    if let Some(ref explicit) = cfg.map_model {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let base = cfg
        .map_upstream_url
        .as_deref()
        .unwrap_or(&cfg.upstream_url)
        .trim_end_matches('/');
    let url = format!("{base}/models");
    if let Ok(Ok(resp)) = tokio::time::timeout(MAP_MODEL_PROBE_TIMEOUT, http.get(&url).send()).await
    {
        if resp.status().is_success() {
            if let Ok(json) = resp.json::<Value>().await {
                if let Some(id) = json
                    .get("data")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|m| m.get("id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return id.to_string();
                }
            }
        }
    }
    "default".to_string()
}

/// Parse strict `{"matches":[{"idx":0,"matched":true,"reason":"..."}]}` output,
/// tolerating optional markdown code fences or surrounding prose.
pub(crate) fn parse_map_batch_response(raw: &str) -> Result<Vec<MapBatchItem>, GatewayError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::Upstream {
            status: 502,
            body: "count_semantic map LLM returned empty content".to_string(),
        });
    }

    let unfenced = strip_markdown_fences(trimmed);
    if let Ok(parsed) = serde_json::from_str::<MapBatchOutput>(unfenced) {
        return Ok(parsed.matches);
    }

    if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if end > start {
            if let Ok(parsed) = serde_json::from_str::<MapBatchOutput>(&unfenced[start..=end]) {
                return Ok(parsed.matches);
            }
        }
    }

    Err(GatewayError::Upstream {
        status: 502,
        body: format!(
            "count_semantic map LLM returned invalid JSON: {}",
            sfoltire_core::truncate_chars(trimmed, 240)
        ),
    })
}

fn strip_markdown_fences(text: &str) -> &str {
    let s = text.trim();
    if let Some(rest) = s.strip_prefix("```") {
        let after_lang = rest.find('\n').map(|i| &rest[i + 1..]).unwrap_or(rest);
        if let Some(body) = after_lang.strip_suffix("```") {
            return body.trim();
        }
        return after_lang.trim();
    }
    s
}

async fn fetch_candidate_chunks(
    pool: &PgPool,
    project: &str,
    qv: &pgvector::HalfVector,
    source_kinds: Option<&[String]>,
    prefix: Option<&str>,
    csls_lambda: f64,
    tau_low: f64,
) -> Result<Vec<PreparedCandidate>, GatewayError> {
    let mut tx = pool.begin().await?;
    {
        let conn = tx.acquire().await?;
        sqlx::query("SET LOCAL statement_timeout = '2000ms'")
            .execute(&mut *conn)
            .await?;
        sqlx::query("SET LOCAL hnsw.ef_search = 100")
            .execute(&mut *conn)
            .await?;
        sqlx::query("SET LOCAL hnsw.iterative_scan = relaxed_order")
            .execute(&mut *conn)
            .await?;
    }

    let is_global = project == "*";
    let kinds_vec: Option<Vec<String>> = source_kinds.map(|s| s.to_vec());

    // Two explicit SQL branches without `OR` on `c.project` so PostgreSQL
    // preserves the HNSW Index Scan, while deduplicating child AST symbol blocks
    // (`NOT (mb.mem_id LIKE 'code:%' AND mb.source_kind = 'read' AND mb.symbol <> '')`).
    let rows: Vec<CandidateChunkRow> = if is_global {
        sqlx::query_as::<_, CandidateChunkRow>(
            r#"
            SELECT c.block_id AS mem_id,
                   c.chunk_idx,
                   mb.path,
                   mb.line_start AS block_line_start,
                   c.line_start AS chunk_line_start,
                   c.line_end AS chunk_line_end,
                   mb.raw_content,
                   (1.0 - (c.embedding <=> $1::halfvec)::float8) AS raw_cos,
                   COALESCE(c.hub_baseline, 0.0)::float8 AS hub_baseline
            FROM memory_block_chunks c
            JOIN memory_blocks mb ON mb.mem_id = c.block_id
            WHERE NOT (mb.mem_id LIKE 'code:%' AND mb.source_kind = 'read' AND mb.symbol <> '')
              AND ($2::text[] IS NULL OR mb.source_kind = ANY($2))
              AND ($3::text IS NULL OR mb.path LIKE $3 || '%' ESCAPE '\')
            ORDER BY c.embedding <=> $1::halfvec ASC
            LIMIT $4
            "#,
        )
        .bind(qv)
        .bind(&kinds_vec)
        .bind(prefix)
        .bind(MAX_CANDIDATE_SCAN)
        .fetch_all(&mut *tx)
        .await?
    } else {
        sqlx::query_as::<_, CandidateChunkRow>(
            r#"
            SELECT c.block_id AS mem_id,
                   c.chunk_idx,
                   mb.path,
                   mb.line_start AS block_line_start,
                   c.line_start AS chunk_line_start,
                   c.line_end AS chunk_line_end,
                   mb.raw_content,
                   (1.0 - (c.embedding <=> $2::halfvec)::float8) AS raw_cos,
                   COALESCE(c.hub_baseline, 0.0)::float8 AS hub_baseline
            FROM memory_block_chunks c
            JOIN memory_blocks mb ON mb.mem_id = c.block_id
            WHERE c.project = $1
              AND NOT (mb.mem_id LIKE 'code:%' AND mb.source_kind = 'read' AND mb.symbol <> '')
              AND ($3::text[] IS NULL OR mb.source_kind = ANY($3))
              AND ($4::text IS NULL OR mb.path LIKE $4 || '%' ESCAPE '\')
            ORDER BY c.embedding <=> $2::halfvec ASC
            LIMIT $5
            "#,
        )
        .bind(project)
        .bind(qv)
        .bind(&kinds_vec)
        .bind(prefix)
        .bind(MAX_CANDIDATE_SCAN)
        .fetch_all(&mut *tx)
        .await?
    };

    tx.commit().await?;

    let mut candidates: Vec<(PreparedCandidate, i16)> = Vec::new();
    for row in rows {
        let csls_score = row.raw_cos - csls_lambda * row.hub_baseline;
        if !csls_score.is_finite() || csls_score < tau_low {
            continue;
        }
        let chunk_text = extract_chunk_text(
            &row.raw_content,
            row.block_line_start,
            row.chunk_line_start,
            row.chunk_line_end,
        );
        let chunk_sha256 = sha256_hex(&chunk_text);
        candidates.push((
            PreparedCandidate {
                mem_id: row.mem_id,
                path: row.path,
                line_start: row.chunk_line_start,
                line_end: row.chunk_line_end,
                csls_score,
                chunk_text,
                chunk_sha256,
            },
            row.chunk_idx,
        ));
    }

    let mut candidates = dedup_nested_ast_candidates(candidates);

    candidates.sort_by(|a, b| {
        b.0.csls_score
            .total_cmp(&a.0.csls_score)
            .then_with(|| a.0.mem_id.cmp(&b.0.mem_id))
            .then_with(|| a.1.cmp(&b.1))
    });

    Ok(candidates.into_iter().map(|(c, _)| c).collect())
}

/// Drop redundant outer AST container chunks (e.g. `impl Foo`, `class Bar`,
/// `mod tests`) when a more specific nested candidate span from a distinct
/// `mem_id` on the same non-empty `path` already passed `tau_low`.
fn dedup_nested_ast_candidates(
    candidates: Vec<(PreparedCandidate, i16)>,
) -> Vec<(PreparedCandidate, i16)> {
    let keep: Vec<bool> = (0..candidates.len())
        .map(|i| {
            let a = &candidates[i].0;
            if a.path.is_empty() {
                return true;
            }
            let is_redundant_container = candidates.iter().enumerate().any(|(j, (b, _))| {
                if i == j || b.path != a.path || b.mem_id == a.mem_id {
                    return false;
                }
                let covers = a.line_start <= b.line_start && a.line_end >= b.line_end;
                let strictly_wider = a.line_start < b.line_start || a.line_end > b.line_end;
                covers && strictly_wider
            });
            !is_redundant_container
        })
        .collect();
    candidates
        .into_iter()
        .zip(keep)
        .filter_map(|(c, k)| k.then_some(c))
        .collect()
}

async fn lookup_semantic_cache(
    pool: &PgPool,
    predicate_sha256: &str,
    map_model: &str,
    chunk_hashes: &[String],
) -> Result<HashMap<String, CachedVerdict>, GatewayError> {
    if chunk_hashes.is_empty() {
        return Ok(HashMap::new());
    }
    let rows: Vec<(String, bool, String)> = sqlx::query_as(
        r#"
        SELECT chunk_sha256, matched, reason_short
        FROM semantic_map_cache
        WHERE predicate_sha256 = $1
          AND map_model = $2
          AND chunk_sha256 = ANY($3)
        "#,
    )
    .bind(predicate_sha256)
    .bind(map_model)
    .bind(chunk_hashes)
    .fetch_all(pool)
    .await?;

    let mut out = HashMap::with_capacity(rows.len());
    for (hash, matched, reason_short) in rows {
        out.insert(
            hash,
            CachedVerdict {
                matched,
                reason_short,
            },
        );
    }
    Ok(out)
}

async fn persist_semantic_cache(
    pool: &PgPool,
    predicate_sha256: &str,
    map_model: &str,
    entries: &[(String, bool, String)],
) -> Result<(), GatewayError> {
    if entries.is_empty() {
        return Ok(());
    }
    // Deduplicate by chunk_sha256 so ON CONFLICT DO UPDATE never hits the same
    // key twice in one UNNEST statement.
    let mut dedup: HashMap<&str, (bool, &str)> = HashMap::with_capacity(entries.len());
    for (hash, matched, reason) in entries {
        dedup.insert(hash.as_str(), (*matched, reason.as_str()));
    }
    let hashes: Vec<String> = dedup.keys().map(|k| (*k).to_string()).collect();
    let matched_flags: Vec<bool> = hashes.iter().map(|k| dedup[k.as_str()].0).collect();
    let reasons: Vec<String> = hashes
        .iter()
        .map(|k| sfoltire_core::truncate_chars(dedup[k.as_str()].1, 160).to_string())
        .collect();

    sqlx::query(
        r#"
        INSERT INTO semantic_map_cache
            (chunk_sha256, predicate_sha256, map_model, matched, reason_short)
        SELECT h, $1, $2, m, r
        FROM UNNEST($3::text[], $4::bool[], $5::text[]) AS t(h, m, r)
        ON CONFLICT (chunk_sha256, predicate_sha256, map_model)
        DO UPDATE SET
            matched = EXCLUDED.matched,
            reason_short = EXCLUDED.reason_short,
            created_at = NOW()
        "#,
    )
    .bind(predicate_sha256)
    .bind(map_model)
    .bind(&hashes)
    .bind(&matched_flags)
    .bind(&reasons)
    .execute(pool)
    .await?;
    Ok(())
}

async fn evaluate_micro_batch(
    http: &reqwest::Client,
    cfg: &Config,
    map_model: &str,
    predicate: &str,
    batch: &[PreparedCandidate],
) -> Result<Vec<MapBatchItem>, GatewayError> {
    let mut user_prompt = format!("Predicate: {predicate}\n\nChunks:\n");
    for (idx, c) in batch.iter().enumerate() {
        let loc = if c.path.is_empty() {
            c.mem_id.clone()
        } else {
            format!("{} L{}-L{}", c.path, c.line_start, c.line_end)
        };
        user_prompt.push_str(&format!("[{idx}] ({loc}):\n{}\n\n", c.chunk_text));
    }

    let mut body = json!({
        "model": map_model,
        "stream": false,
        "temperature": 0.0,
        "max_tokens": MAP_MAX_TOKENS,
        "messages": [
            {
                "role": "system",
                "content": "You are a strict semantic predicate verifier. For each numbered chunk [idx], decide whether the chunk genuinely satisfies the predicate. Reject explicit negations (e.g. 'does NOT do X', 'never uses X') and unrelated mentions. Return ONLY compact valid JSON: {\"matches\":[{\"idx\":0,\"matched\":true,\"reason\":\"<=6 words\"}]}"
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    });

    let thinking_cfg = cfg.map_thinking_config();
    crate::proxy::thinking::apply_thinking_off(&thinking_cfg, &mut body);

    let url = cfg.map_chat_completions_url();
    let resp = tokio::time::timeout(MAP_CALL_TIMEOUT, http.post(&url).json(&body).send())
        .await
        .map_err(|_| GatewayError::Upstream {
            status: 504,
            body: "count_semantic map LLM request timed out".to_string(),
        })??;

    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(GatewayError::Upstream {
            status,
            body: err_body,
        });
    }

    let payload: Value = resp.json().await.map_err(|e| GatewayError::Upstream {
        status: 502,
        body: format!("count_semantic map LLM response was not JSON: {e}"),
    })?;

    let content = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");

    parse_map_batch_response(content)
}

pub async fn execute_count_semantic(
    pool: &PgPool,
    http: &reqwest::Client,
    cfg: &Config,
    embed: Option<&EmbedClient>,
    project: &str,
    req: &CountSemanticRequest,
) -> Result<CountSemanticResponse, GatewayError> {
    let predicate = req.predicate.trim();
    if predicate.is_empty() {
        return Err(GatewayError::bad_request(
            "`predicate` is required and must be non-empty for count_semantic",
        ));
    }

    let tau_low = match req.tau_low {
        Some(v) if !v.is_finite() => {
            return Err(GatewayError::bad_request(
                "`tau_low` must be a finite number",
            ));
        }
        Some(v) => v.clamp(-1.0, 1.0),
        None => DEFAULT_TAU_LOW,
    };

    let max_llm_calls = req
        .max_llm_calls
        .unwrap_or(DEFAULT_MAX_LLM_CALLS)
        .min(HARD_MAX_LLM_CALLS);

    let embedder = embed.ok_or_else(|| {
        GatewayError::Embed(
            "embedder is disabled; count_semantic requires an active embedder".to_string(),
        )
    })?;

    let qvec = embedder.embed_query_general(predicate).await?;
    let (qv, _dim) = to_storage_halfvec(&qvec);

    let csls_lambda = if cfg.csls_lambda.is_finite() {
        cfg.csls_lambda
            .clamp(crate::csls::MIN_CSLS_LAMBDA, crate::csls::MAX_CSLS_LAMBDA)
    } else {
        crate::csls::DEFAULT_CSLS_LAMBDA
    };

    let prefix = req
        .path_prefix
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(escape_like_prefix);

    let source_kinds: Option<Vec<String>> = req.source_kinds.as_ref().and_then(|v| {
        let cleaned: Vec<String> = v
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        (!cleaned.is_empty()).then_some(cleaned)
    });

    let candidates = fetch_candidate_chunks(
        pool,
        project,
        &qv,
        source_kinds.as_deref(),
        prefix.as_deref(),
        csls_lambda,
        tau_low,
    )
    .await?;

    let candidate_chunks = candidates.len();
    if candidate_chunks == 0 {
        return Ok(CountSemanticResponse {
            project: project.to_string(),
            predicate: predicate.to_string(),
            source: SEMANTIC_ESTIMATE_SOURCE.to_string(),
            estimated_count: 0,
            candidate_chunks: 0,
            evaluated_chunks: 0,
            cache_hits: 0,
            llm_calls: 0,
            unverified_above_cap: 0,
            matched_evidence: Vec::new(),
        });
    }

    let predicate_sha256 = sha256_hex(predicate);
    let map_model = resolve_map_model(http, cfg).await;

    let unique_hashes: Vec<String> = {
        let mut seen = std::collections::HashSet::with_capacity(candidates.len());
        candidates
            .iter()
            .filter(|c| seen.insert(c.chunk_sha256.clone()))
            .map(|c| c.chunk_sha256.clone())
            .collect()
    };

    let cached_map =
        lookup_semantic_cache(pool, &predicate_sha256, &map_model, &unique_hashes).await?;

    let mut cache_hits = 0usize;
    let mut evaluated_chunks = 0usize;
    let mut estimated_count = 0i64;
    let mut matched_evidence: Vec<CountSemanticEvidence> = Vec::new();
    let mut misses: Vec<PreparedCandidate> = Vec::new();

    for cand in candidates {
        if let Some(verdict) = cached_map.get(&cand.chunk_sha256) {
            cache_hits += 1;
            evaluated_chunks += 1;
            if verdict.matched {
                estimated_count += 1;
                matched_evidence.push(CountSemanticEvidence {
                    mem_id: cand.mem_id,
                    path: cand.path,
                    line_start: cand.line_start,
                    line_end: cand.line_end,
                    csls_score: cand.csls_score,
                    reason_short: verdict.reason_short.clone(),
                });
            }
        } else {
            misses.push(cand);
        }
    }

    let max_eval_chunks = max_llm_calls.saturating_mul(MICRO_BATCH_SIZE);
    let mut unverified_above_cap = misses.len().saturating_sub(max_eval_chunks);
    misses.truncate(max_eval_chunks);

    let batches: Vec<Vec<PreparedCandidate>> = misses
        .chunks(MICRO_BATCH_SIZE)
        .map(|slice| slice.to_vec())
        .collect();

    let concurrency = resolve_map_concurrency(cfg);
    let mut llm_calls = 0usize;
    type BatchEvalOutcome = (
        Vec<PreparedCandidate>,
        Result<Vec<MapBatchItem>, GatewayError>,
    );
    let mut batch_results: Vec<BatchEvalOutcome> = Vec::with_capacity(batches.len());

    if concurrency <= 1 {
        for batch in batches {
            llm_calls += 1;
            let res = evaluate_micro_batch(http, cfg, &map_model, predicate, &batch).await;
            let failed = res.is_err();
            batch_results.push((batch, res));
            if failed {
                break;
            }
        }
    } else {
        llm_calls = batches.len();
        let predicate_owned = predicate.to_string();
        let map_model_owned = map_model.clone();
        batch_results = stream::iter(batches.into_iter().map(|batch| {
            let pred = predicate_owned.clone();
            let model = map_model_owned.clone();
            async move {
                let res = evaluate_micro_batch(http, cfg, &model, &pred, &batch).await;
                (batch, res)
            }
        }))
        .buffer_unordered(concurrency)
        .collect()
        .await;
    }

    let mut to_persist: Vec<(String, bool, String)> = Vec::new();
    let mut first_err: Option<GatewayError> = None;

    for (batch, res) in batch_results {
        match res {
            Ok(items) => {
                let mut by_idx: HashMap<usize, MapBatchItem> = HashMap::with_capacity(items.len());
                for item in items {
                    by_idx.insert(item.idx, item);
                }
                for (idx, cand) in batch.into_iter().enumerate() {
                    if let Some(verdict) = by_idx.remove(&idx) {
                        let reason =
                            sfoltire_core::truncate_chars(verdict.reason.trim(), 160).to_string();
                        evaluated_chunks += 1;
                        to_persist.push((cand.chunk_sha256, verdict.matched, reason.clone()));
                        if verdict.matched {
                            estimated_count += 1;
                            matched_evidence.push(CountSemanticEvidence {
                                mem_id: cand.mem_id,
                                path: cand.path,
                                line_start: cand.line_start,
                                line_end: cand.line_end,
                                csls_score: cand.csls_score,
                                reason_short: reason,
                            });
                        }
                    } else {
                        unverified_above_cap += 1;
                    }
                }
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }

    if !to_persist.is_empty() {
        persist_semantic_cache(pool, &predicate_sha256, &map_model, &to_persist).await?;
    }
    if let Some(err) = first_err {
        return Err(err);
    }

    matched_evidence.sort_by(|a, b| {
        b.csls_score
            .total_cmp(&a.csls_score)
            .then_with(|| a.mem_id.cmp(&b.mem_id))
            .then_with(|| a.line_start.cmp(&b.line_start))
    });
    matched_evidence.truncate(MAX_MATCHED_EVIDENCE);

    Ok(CountSemanticResponse {
        project: project.to_string(),
        predicate: predicate.to_string(),
        source: SEMANTIC_ESTIMATE_SOURCE.to_string(),
        estimated_count,
        candidate_chunks,
        evaluated_chunks,
        cache_hits,
        llm_calls,
        unverified_above_cap,
        matched_evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_fenced_map_batch_json() {
        let plain = r#"{"matches":[{"idx":0,"matched":true,"reason":"encrypts payload"},{"idx":1,"matched":false,"reason":"explicit negation"}]}"#;
        let items = parse_map_batch_response(plain).expect("plain json");
        assert_eq!(items.len(), 2);
        assert!(items[0].matched);
        assert!(!items[1].matched);

        let fenced =
            "```json\n{\"matches\":[{\"idx\":0,\"matched\":false,\"reason\":\"no\"}]}\n```";
        let items2 = parse_map_batch_response(fenced).expect("fenced json");
        assert_eq!(items2.len(), 1);
        assert!(!items2[0].matched);

        let wrapped = "Here is the result:\n{\"matches\":[{\"idx\":2,\"matched\":true,\"reason\":\"ok\"}]}\nDone.";
        let items3 = parse_map_batch_response(wrapped).expect("wrapped json");
        assert_eq!(items3.len(), 1);
        assert_eq!(items3[0].idx, 2);
        assert!(items3[0].matched);
    }

    #[test]
    fn concurrency_is_sequential_when_sharing_upstream_and_parallel_when_dedicated() {
        let mut cfg = Config::default();
        assert_eq!(resolve_map_concurrency(&cfg), 1);

        cfg.map_upstream_url = Some(cfg.upstream_url.clone());
        assert_eq!(resolve_map_concurrency(&cfg), 1);

        cfg.map_upstream_url = Some("http://127.0.0.1:11434/v1".to_string());
        assert_eq!(resolve_map_concurrency(&cfg), DEDICATED_MAP_CONCURRENCY);
    }
}
