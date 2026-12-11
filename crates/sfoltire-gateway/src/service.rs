//! High-level operations shared by the HTTP proxy and the MCP server.
//!
//! Nothing in this module touches axum or rmcp: both front-ends are thin adapters
//! over `Gateway`, which keeps behaviour identical whether a call arrives as
//! `POST /v1/search` or as the `search_hybrid` MCP tool.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pgvector::HalfVector;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sfoltire_core::adapters::{ReasoningAdapter, ReasoningStyle};
use sfoltire_core::refold::{
    plan_refold_linked, FoldReason, QueryLinks, RefoldConfig, RefoldInput,
};
use sfoltire_core::BlockKind;
use sqlx::PgPool;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::config::{Config, ThinkingToggleMode};
use crate::db::models::*;
use crate::db::{search, store, truth};
use crate::embed::{spawn_embed_worker, EmbedClient, EmbedJob};
use crate::error::GatewayError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub source_kinds: Option<Vec<String>>,
    #[serde(default)]
    pub path_prefix: Option<String>,
    #[serde(default = "default_true")]
    pub include_ppr: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldedRecord {
    pub mem_id: String,
    pub kind: String,
    pub path: String,
    pub symbol: String,
    pub line_start: i32,
    pub line_end: i32,
    pub reason: String,
    pub original_chars: usize,
    /// Characters removed from the request by the stub (original length minus
    /// replacement length). Persisted so session aggregates do not have to
    /// reconstruct the stub.
    #[serde(default)]
    pub saved_chars: usize,
}

/// One filesystem root followed by the running process, paired with the project
/// namespace it writes to. Reported in `GET /health` so the UI can show (and
/// re-index) every root without guessing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchRoot {
    pub project: String,
    pub root: String,
}

/// Where a folded input lives in the request body: a piece of `content` or a
/// top-level string field (`reasoning_content` / `reasoning`).
#[derive(Debug, Clone)]
enum Slot {
    Content(usize, usize),
    Field(usize, &'static str),
}

/// Map a tool name to the kind of block it produces. Only a heuristic, but the
/// alternative is treating a 2k-line `bash` dump and a 40-line file read as the
/// same kind, which makes `keep_recent` evict by arrival order instead of by
/// what the model actually needs in context.
fn tool_kind(name: &str) -> BlockKind {
    let n = name.to_ascii_lowercase();
    if ["bash", "shell", "exec", "command", "terminal"]
        .iter()
        .any(|k| n.contains(k))
    {
        BlockKind::Bash
    } else if ["read", "view", "cat", "open"]
        .iter()
        .any(|k| n.contains(k))
    {
        BlockKind::Read
    } else {
        BlockKind::Tool
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PruneOutcome {
    pub folded: Vec<FoldedRecord>,
    pub saved_chars: usize,
    pub kept_large_blocks: usize,
}

#[derive(Debug, Clone, Default)]
pub struct UsageReport {
    pub prompt_tokens: Option<i32>,
    pub cached_tokens: Option<i32>,
    pub completion_tokens: Option<i32>,
    pub ttft_ms: Option<i32>,
    pub tok_s: Option<f32>,
}

type UpstreamModelCache = Arc<std::sync::Mutex<Option<(Instant, Option<String>)>>>;
type EmbedPingCache = Arc<std::sync::Mutex<Option<(Instant, bool)>>>;

#[derive(Clone)]
pub struct Gateway {
    pub pool: PgPool,
    pub http: reqwest::Client,
    pub embed: Option<EmbedClient>,
    pub cfg: Arc<Config>,
    pub adapter: Arc<dyn ReasoningAdapter>,
    pub(crate) embed_tx: Option<mpsc::Sender<EmbedJob>>,
    /// Roots followed by `serve --watch`, registered at startup.
    pub watch_roots: Arc<std::sync::RwLock<Vec<WatchRoot>>>,
    /// Short-lived cache for the upstream model name. `/health` is polled by the
    /// UI; without this every poll would poke TabbyAPI.
    pub(crate) upstream_model_cache: UpstreamModelCache,
    /// Same idea for the embedder reachability probe.
    pub(crate) embed_ping_cache: EmbedPingCache,
}

/// llama-server exposes `/props` with `build_info` and a `.gguf` model path;
/// TabbyAPI's `/props` has neither. Resolve `Auto` only when the upstream is
/// actually llama.cpp, so a TabbyAPI on the same `:8080` keeps its spelling.
async fn detect_upstream_flavor(
    http: &reqwest::Client,
    cfg: &Config,
) -> Option<ThinkingToggleMode> {
    let url = format!("{}/props", cfg.upstream_root());
    let response = http
        .get(url)
        .timeout(Duration::from_millis(1500))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let props: Value = response.json().await.ok()?;
    let gguf = props
        .get("model_path")
        .and_then(|p| p.as_str())
        .is_some_and(|path| path.ends_with(".gguf"));
    (props.get("build_info").is_some() || gguf).then_some(ThinkingToggleMode::LlamaCpp)
}

impl Gateway {
    pub async fn connect(cfg: Config) -> Result<Self, GatewayError> {
        let mut cfg = cfg;
        let pool = store::connect(&cfg.database_url, cfg.max_conns).await?;
        let embed = if cfg.embed_enabled {
            Some(EmbedClient::from_config(&cfg)?)
        } else {
            None
        };
        let embed_tx = embed
            .as_ref()
            .map(|client| spawn_embed_worker(pool.clone(), client.clone(), 512));
        let http = reqwest::Client::builder()
            .timeout(cfg.request_timeout)
            .build()?;
        if cfg.thinking_toggle_mode == ThinkingToggleMode::Auto {
            if let Some(mode) = detect_upstream_flavor(&http, &cfg).await {
                cfg.thinking_toggle_mode = mode;
            }
        }
        let adapter = sfoltire_core::adapters::resolve_adapter(&cfg.reasoning_adapter);

        Ok(Self {
            pool,
            http,
            embed,
            cfg: Arc::new(cfg),
            adapter: Arc::from(adapter),
            embed_tx,
            watch_roots: Arc::new(std::sync::RwLock::new(Vec::new())),
            upstream_model_cache: Arc::new(std::sync::Mutex::new(None)),
            embed_ping_cache: Arc::new(std::sync::Mutex::new(None)),
        })
    }

    pub fn for_tests(cfg: Config, pool: PgPool) -> Self {
        let adapter = sfoltire_core::adapters::resolve_adapter(&cfg.reasoning_adapter);
        // The embedder is a plain HTTP client, so building it here is enough to
        // exercise the streaming loop breaker against a wiremock server; no
        // worker is spawned and nothing is sent unless a test enables it.
        let embed = cfg
            .embed_enabled
            .then(|| crate::embed::EmbedClient::from_config(&cfg).ok())
            .flatten();
        Self {
            pool,
            http: reqwest::Client::new(),
            embed,
            cfg: Arc::new(cfg),
            adapter: Arc::from(adapter),
            embed_tx: None,
            watch_roots: Arc::new(std::sync::RwLock::new(Vec::new())),
            upstream_model_cache: Arc::new(std::sync::Mutex::new(None)),
            embed_ping_cache: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    pub fn register_watch_root(&self, project: impl Into<String>, root: impl Into<String>) {
        let project = project.into();
        let root = root.into();
        let mut roots = self
            .watch_roots
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !roots.iter().any(|w| w.project == project && w.root == root) {
            roots.push(WatchRoot { project, root });
        }
    }

    pub fn watch_roots(&self) -> Vec<WatchRoot> {
        self.watch_roots
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn refold_config(&self, project: &str) -> RefoldConfig {
        self.cfg.refold_for_project(project)
    }

    /// Files structurally adjacent to the ones the user named, used by the
    /// graph-aware query guard. Cheap fast path: unless the message looks like
    /// it contains a path, no database query runs.
    async fn query_links(&self, project: &str, query: &str) -> Result<QueryLinks, GatewayError> {
        if !mentions_code_path(query) {
            return Ok(QueryLinks::default());
        }
        let lower = query.to_ascii_lowercase();
        let paths = store::project_paths(&self.pool, project).await?;
        let seeds: Vec<String> = paths
            .into_iter()
            .filter(|path| path_is_referenced(path, &lower))
            .collect();
        if seeds.is_empty() {
            return Ok(QueryLinks::default());
        }
        let mut linked = seeds.clone();
        linked.extend(store::connected_paths(&self.pool, project, &seeds).await?);
        Ok(QueryLinks {
            paths: linked.into_iter().collect(),
        })
    }

    // ── retrieval ───────────────────────────────────────────────────────────

    pub async fn search(&self, req: SearchRequest) -> Result<Vec<SearchHit>, GatewayError> {
        Ok(self.search_timed(req).await?.0)
    }

    /// Same as [`Gateway::search`], but also returns per-leg timings for the
    /// live diagnostics endpoint.
    pub async fn search_timed(
        &self,
        req: SearchRequest,
    ) -> Result<(Vec<SearchHit>, search::SearchTimings), GatewayError> {
        let project = req
            .project
            .clone()
            .unwrap_or_else(|| self.cfg.project.clone());
        let top_k = req.top_k.unwrap_or(self.cfg.top_k).clamp(1, 100);

        let mut timings = search::SearchTimings::default();
        let leg = Instant::now();
        let query_vector = match (&self.embed, req.query.is_empty()) {
            (Some(client), false) => match client.embed_query(&req.query).await {
                Ok(v) => Some(HalfVector::from_f32_slice(&v)),
                Err(e) => {
                    // Semantic recall is an enhancement; never fail the whole
                    // query because the CPU embedder is down.
                    tracing::warn!(error = %e, "query embedding failed; using lexical legs only");
                    None
                }
            },
            _ => None,
        };
        timings.query_embed_ms = leg.elapsed().as_secs_f64() * 1000.0;

        let params = search::SearchParams {
            project,
            query: req.query.clone(),
            top_k,
            candidate_limit: self.cfg.candidate_limit.max(top_k * 10),
            source_kinds: req.source_kinds,
            path_prefix: req.path_prefix,
            weights: self.cfg.weights,
            rrf_k: self.cfg.rrf_k,
            hnsw_ef_search: self.cfg.hnsw_ef_search,
            trgm_threshold: self.cfg.trgm_threshold,
            include_ppr: req.include_ppr,
        };
        let (hits, mut leg_timings) =
            search::hybrid_search_timed(&self.pool, &params, query_vector.as_ref()).await?;
        leg_timings.query_embed_ms = timings.query_embed_ms;
        Ok((hits, leg_timings))
    }

    pub async fn recall(&self, mem_id: &str) -> Result<Option<MemoryBlock>, GatewayError> {
        store::get_memory_block(&self.pool, mem_id).await
    }

    pub async fn truth(
        &self,
        project: Option<String>,
        subject: &str,
        predicate: Option<&str>,
    ) -> Result<TruthAnswer, GatewayError> {
        let project = project.unwrap_or_else(|| self.cfg.project.clone());
        truth::truth_query(&self.pool, &project, subject, predicate).await
    }

    pub async fn report_fact(&self, fact: NewFact) -> Result<TruthFact, GatewayError> {
        truth::report_fact(&self.pool, fact).await
    }

    // ── request pruning (ReFold k=3 / DeLoop) ───────────────────────────────

    /// Fold oversized history blocks out of `messages`, persist them as memory
    /// blocks, and return a report. The insertion is a single batched statement
    /// (sub-millisecond); embeddings are queued to the background worker, so the
    /// request path never waits on the CPU embedder.
    pub async fn prune_chat_request(
        &self,
        body: &mut Value,
        project: &str,
    ) -> Result<PruneOutcome, GatewayError> {
        self.prune_chat_request_guarded(body, project, None).await
    }

    /// Query-aware variant: the latest user message protects blocks it is
    /// asking about from being folded (a `read` the user explicitly references
    /// is exactly the one that must stay verbatim).
    pub async fn prune_chat_request_guarded(
        &self,
        body: &mut Value,
        project: &str,
        query: Option<&str>,
    ) -> Result<PruneOutcome, GatewayError> {
        let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
            return Ok(PruneOutcome::default());
        };

        let cfg = self.refold_config(project);
        let mut inputs: Vec<RefoldInput> = Vec::new();
        let mut slots: Vec<Slot> = Vec::new();
        // tool_call_id -> tool name. A `tool` message only carries the id, so
        // without this every tool result is the same kind and `keep_recent = 3`
        // keeps three *total* outputs: three `bash` calls would evict every
        // file read from the live window.
        let mut tool_names: HashMap<String, String> = HashMap::new();
        // tool_call_id -> path from the assistant's arguments. Tool results do
        // not carry the file they read; without this the graph guard has no
        // structural anchor for an old read block.
        let mut tool_paths: HashMap<String, String> = HashMap::new();

        for (mi, message) in messages.iter().enumerate() {
            let role = message.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if role == "system" {
                continue;
            }

            if role == "assistant" {
                if let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) {
                    for call in calls {
                        if let (Some(id), Some(name)) = (
                            call.get("id").and_then(|v| v.as_str()),
                            call.pointer("/function/name").and_then(|v| v.as_str()),
                        ) {
                            tool_names.insert(id.to_string(), name.to_string());
                            if let Some(arguments) = call
                                .pointer("/function/arguments")
                                .and_then(|v| v.as_str())
                                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                            {
                                if let Some(path) = ["path", "file_path", "file", "filename"]
                                    .iter()
                                    .find_map(|key| arguments.get(*key).and_then(|v| v.as_str()))
                                {
                                    tool_paths.insert(id.to_string(), path.to_string());
                                }
                            }
                        }
                    }
                }
                // Reasoning replayed by the client (DeepSeek `reasoning_content`,
                // some clients `reasoning`). It is folded like any other large
                // block, but on its own field: the visible answer never changes.
                for field in ["reasoning_content", "reasoning"] {
                    if let Some(text) = message.get(field).and_then(|t| t.as_str()) {
                        if !text.is_empty() {
                            slots.push(Slot::Field(mi, field));
                            inputs.push(RefoldInput {
                                kind: BlockKind::Think,
                                content: text.to_string(),
                                path: None,
                                symbol: None,
                                line_start: None,
                                line_end: None,
                            });
                        }
                    }
                }
            }

            let kind = match role {
                "tool" => {
                    let name = message
                        .get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .and_then(|id| tool_names.get(id))
                        .map(String::as_str)
                        .unwrap_or("");
                    tool_kind(name)
                }
                _ => BlockKind::Prose,
            };

            let tool_path = if role == "tool" {
                message
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .and_then(|id| tool_paths.get(id))
                    .cloned()
            } else {
                None
            };

            match message.get("content") {
                Some(Value::String(s)) => {
                    slots.push(Slot::Content(mi, usize::MAX));
                    inputs.push(RefoldInput {
                        kind,
                        content: s.clone(),
                        path: tool_path.clone(),
                        symbol: None,
                        line_start: None,
                        line_end: None,
                    });
                }
                Some(Value::Array(parts)) => {
                    for (pi, part) in parts.iter().enumerate() {
                        if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                            slots.push(Slot::Content(mi, pi));
                            inputs.push(RefoldInput {
                                kind,
                                content: text.to_string(),
                                path: tool_path.clone(),
                                symbol: None,
                                line_start: None,
                                line_end: None,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        let links = match query {
            Some(text) if cfg.query_guard && cfg.query_guard_graph => {
                self.query_links(project, text).await?
            }
            _ => QueryLinks::default(),
        };
        let decisions = plan_refold_linked(
            &inputs,
            &cfg,
            query.filter(|q| !q.trim().is_empty()),
            &links,
        );
        let mut outcome = PruneOutcome::default();
        let mut new_blocks: Vec<NewMemoryBlock> = Vec::new();

        for (slot_pos, decision) in decisions.iter().enumerate() {
            if decision.reason == FoldReason::KeptRecent {
                outcome.kept_large_blocks += 1;
            }
            let Some(replacement) = &decision.replacement else {
                continue;
            };
            let slot = slots[slot_pos].clone();
            let input_idx = slot_pos;
            let original_chars = inputs[input_idx].content.len();
            match slot {
                Slot::Content(mi, pi) => {
                    if let Some(message) = messages.get_mut(mi) {
                        if pi == usize::MAX {
                            message["content"] = Value::String(replacement.clone());
                        } else if let Some(parts) =
                            message.get_mut("content").and_then(|c| c.as_array_mut())
                        {
                            if let Some(part) = parts.get_mut(pi) {
                                part["text"] = Value::String(replacement.clone());
                            }
                        }
                    }
                }
                Slot::Field(mi, field) => {
                    if let Some(message) = messages.get_mut(mi) {
                        message[field] = Value::String(replacement.clone());
                    }
                }
            }
            let saved_chars = original_chars.saturating_sub(replacement.len());
            outcome.saved_chars += saved_chars;

            if let Some(block) = &decision.block {
                new_blocks.push(NewMemoryBlock::from_folded(block, project));
                outcome.folded.push(FoldedRecord {
                    mem_id: block.mem_id.clone(),
                    kind: block.kind.as_str().to_string(),
                    path: block.path.clone(),
                    symbol: block.symbol.clone(),
                    line_start: block.line_start,
                    line_end: block.line_end,
                    reason: format!("{:?}", decision.reason),
                    original_chars,
                    saved_chars,
                });
            } else if decision.reason == FoldReason::FoldedDuplicate {
                // Extract the id from the duplicate stub, for the record.
                if let Some(id) = extract_mem_id(replacement) {
                    outcome.folded.push(FoldedRecord {
                        mem_id: id,
                        kind: inputs[input_idx].kind.as_str().to_string(),
                        path: String::new(),
                        symbol: String::new(),
                        line_start: 0,
                        line_end: 0,
                        reason: "FoldedDuplicate".to_string(),
                        original_chars,
                        saved_chars,
                    });
                }
            }
        }

        if !new_blocks.is_empty() {
            store::upsert_memory_blocks(&self.pool, &new_blocks).await?;
            if let Some(tx) = &self.embed_tx {
                for block in &new_blocks {
                    let job = EmbedJob {
                        mem_id: block.mem_id.clone(),
                        text: block.text_for_embedding(),
                    };
                    if tx.try_send(job).is_err() {
                        tracing::warn!("embedding queue full; block stored without vector");
                    }
                }
            }
        }

        Ok(outcome)
    }

    // ── message recording ───────────────────────────────────────────────────

    pub async fn record_user_turn(
        &self,
        session_id: Uuid,
        content: &str,
        outcome: &PruneOutcome,
    ) -> Result<(), GatewayError> {
        let folded = if outcome.folded.is_empty() {
            None
        } else {
            Some(serde_json::to_value(&outcome.folded)?)
        };
        // An agent that answers with tool calls sends the same user message
        // once per HTTP request. Keep one row while no substantive assistant
        // answer has closed the turn; the later requests may add new folds, so
        // merge those into the existing row.
        if let Some(previous) = store::last_user_turn(&self.pool, session_id).await? {
            if previous.content == content && !previous.answered {
                if folded.is_some() {
                    store::update_message_folds(&self.pool, previous.id, folded.as_ref(), true)
                        .await?;
                }
                store::touch_session(&self.pool, session_id).await?;
                return Ok(());
            }
        }
        let msg = NewMessage {
            session_id,
            role: "user".to_string(),
            raw_content: content.to_string(),
            folded_blocks: folded,
            pruned: !outcome.folded.is_empty(),
            ..Default::default()
        };
        store::insert_message(&self.pool, &msg).await?;
        store::touch_session(&self.pool, session_id).await?;
        Ok(())
    }

    pub async fn record_assistant_turn(
        &self,
        session_id: Uuid,
        content: &str,
        reasoning: Option<&str>,
        usage: &UsageReport,
    ) -> Result<(), GatewayError> {
        let msg = NewMessage {
            session_id,
            role: "assistant".to_string(),
            raw_content: content.to_string(),
            reasoning: reasoning.map(str::to_string),
            prompt_tokens: usage.prompt_tokens,
            cached_tokens: usage.cached_tokens,
            ttft_ms: usage.ttft_ms,
            tok_s: usage.tok_s,
            ..Default::default()
        };
        store::insert_message(&self.pool, &msg).await?;
        store::touch_session(&self.pool, session_id).await?;
        Ok(())
    }

    pub async fn ensure_session(
        &self,
        project: &str,
        model: &str,
    ) -> Result<Session, GatewayError> {
        store::ensure_session(&self.pool, project, model).await
    }

    pub async fn session(&self, id: Uuid) -> Result<Option<Session>, GatewayError> {
        store::get_session(&self.pool, id).await
    }
}

fn extract_mem_id(stub: &str) -> Option<String> {
    let start = stub.find("mem:")?;
    let rest = &stub[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_hexdigit() || c == ':'))
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

// ── response helpers ────────────────────────────────────────────────────────

/// Parse token telemetry from an OpenAI-compatible (TabbyAPI) response body.
///
/// Handles three shapes:
///   * `usage.prompt_tokens` / `usage.completion_tokens` (OpenAI),
///   * `usage.prompt_tokens_details.cached_tokens` (prefix cache hits),
///   * `timings.*` (exllamav2: `predicted_per_second`, `time_to_first_token`).
pub fn usage_from_json(body: &Value) -> UsageReport {
    let mut report = UsageReport::default();

    if let Some(usage) = body.get("usage") {
        report.prompt_tokens = usage
            .get("prompt_tokens")
            .and_then(|v| v.as_i64())
            .map(|v| v as i32);
        report.completion_tokens = usage
            .get("completion_tokens")
            .and_then(|v| v.as_i64())
            .map(|v| v as i32);
        report.cached_tokens = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_i64())
            .map(|v| v as i32)
            .or_else(|| {
                usage
                    .get("cache_read_input_tokens")
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32)
            });
    }

    if let Some(timings) = body.get("timings") {
        if let Some(ttft) = timings.get("time_to_first_token").and_then(|v| v.as_f64()) {
            report.ttft_ms = Some((ttft * 1000.0).round() as i32);
        }
        if let Some(tps) = timings.get("predicted_per_second").and_then(|v| v.as_f64()) {
            report.tok_s = Some(tps as f32);
        }
        if report.prompt_tokens.is_none() {
            report.prompt_tokens = timings
                .get("prompt_n")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32);
        }
        if report.completion_tokens.is_none() {
            report.completion_tokens = timings
                .get("predicted_n")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32);
        }
    }

    if let Some(ttft) = body.get("ttft_ms").and_then(|v| v.as_f64()) {
        report.ttft_ms = Some(ttft.round() as i32);
    }

    report
}

/// Extract the assistant message from a non-streaming response.
///
/// Returns the text to store (including reasoning: raw history is preserved) and
/// the reasoning found, if any. When `strip` is true the JSON is also mutated to
/// remove the reasoning field/tags so the caller can forward a clean body.
pub fn extract_assistant_message(
    body: &mut Value,
    adapter: &dyn ReasoningAdapter,
    strip: bool,
) -> (String, Option<String>) {
    let Some(message) = body
        .get_mut("choices")
        .and_then(|c| c.get_mut(0))
        .and_then(|c| c.get_mut("message"))
    else {
        return (String::new(), None);
    };

    let original_text = message
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or_default()
        .to_string();

    if strip {
        let extracted = adapter.extract_json(message);
        if let Some(extracted) = extracted {
            return (original_text, extracted.reasoning.filter(|r| !r.is_empty()));
        }
        return (original_text, None);
    }

    // Non-destructive path: inspect a clone, store the original content.
    let mut probe = message.clone();
    let extracted = adapter.extract_json(&mut probe);
    let reasoning = extracted.and_then(|e| {
        if e.style == ReasoningStyle::None {
            None
        } else {
            e.reasoning.filter(|r| !r.is_empty())
        }
    });
    (original_text, reasoning)
}

pub fn elapsed_tokens_per_second(completion_tokens: Option<i32>, elapsed: Duration) -> Option<f32> {
    let tokens = completion_tokens?;
    let secs = elapsed.as_secs_f32();
    if secs <= 0.0 {
        return None;
    }
    Some(tokens as f32 / secs)
}

const CODE_EXTENSIONS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "go", "java", "kt", "c", "h", "cpp", "hpp", "cs", "rb",
    "php", "swift", "scala", "sql", "toml", "json", "yaml", "yml", "md", "sh", "css", "html",
    "vue", "svelte", "lua", "zig",
];

/// Does the message plausibly name a source file? Keeps the graph lookup off
/// the hot path for ordinary chat messages.
fn mentions_code_path(query: &str) -> bool {
    query
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '.' | '/' | '_' | '-')))
        .any(|token| {
            token.contains('/')
                || token.rsplit_once('.').is_some_and(|(_, ext)| {
                    CODE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
                })
        })
}

fn path_is_referenced(path: &str, lower_query: &str) -> bool {
    if path.len() > 3 && lower_query.contains(&path.to_ascii_lowercase()) {
        return true;
    }
    let base = path.rsplit('/').next().unwrap_or(path);
    base.len() >= 5 && contains_word(lower_query, &base.to_ascii_lowercase())
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let before = haystack[..abs].chars().next_back();
        let after = haystack[abs + needle.len()..].chars().next();
        let boundary = |c: Option<char>| {
            c.is_none_or(|c| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '/')))
        };
        if boundary(before) && boundary(after) {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Persist a fact and mark dependent facts stale in one call: the indexer uses
/// this when a re-indexed file changes verified knowledge.
pub async fn report_and_propagate(
    gateway: &Gateway,
    fact: NewFact,
    changed_paths: &[String],
) -> Result<(TruthFact, Vec<i64>), GatewayError> {
    let fact = gateway.report_fact(fact).await?;
    let stale = truth::propagate_stale(&gateway.pool, &fact.project, changed_paths).await?;
    Ok((fact, stale))
}
