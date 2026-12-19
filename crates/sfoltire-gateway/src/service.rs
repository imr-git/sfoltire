//! High-level operations shared by the HTTP proxy and the MCP server.
//!
//! Nothing in this module touches axum or rmcp: both front-ends are thin adapters
//! over `Gateway`, which keeps behaviour identical whether a call arrives as
//! `POST /v1/search` or as the `search_hybrid` MCP tool.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sfoltire_core::adapters::{ReasoningAdapter, ReasoningStyle};
use sfoltire_core::refold::{
    plan_refold_session, FoldReason, QueryLinks, RefoldConfig, RefoldInput, RefoldSessionOptions,
};
use sfoltire_core::BlockKind;
use sha2::{Digest, Sha256};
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
    /// Strictly omit ephemeral session scratchpad folds (`think`, pathless tool output).
    #[serde(default = "default_exclude_session_folds")]
    pub exclude_session_folds: bool,
}

fn default_true() -> bool {
    true
}

fn default_exclude_session_folds() -> bool {
    crate::db::search::DEFAULT_EXCLUDE_SESSION_FOLDS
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

/// Where a folded input lives in the request body: a piece of `content`, a
/// top-level string field (`reasoning_content` / `reasoning`), or a large
/// string value inside `assistant.tool_calls[call_idx].function.arguments[key]`
/// (such as `write` / `edit` / `bash` heredoc payloads, preserving valid JSON
/// `dict` structure for strict Jinja chat templates).
#[derive(Debug, Clone)]
enum Slot {
    Content(usize, usize),
    ToolArg {
        msg_idx: usize,
        call_idx: usize,
        key: String,
        was_json_string: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertDocumentInput {
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertProjectInput {
    pub project: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub source_kind: Option<String>,
    #[serde(default)]
    pub root_path: Option<String>,
    #[serde(default)]
    pub index_root: bool,
    #[serde(default)]
    pub documents: Vec<UpsertDocumentInput>,
    #[serde(default = "default_true")]
    pub embed: bool,
    #[serde(default)]
    pub async_embed: Option<bool>,
    /// When `true`, also switches the cross-process default active KB in
    /// `gateway_settings` so `/v1/chat/completions` and MCP tools default to it.
    #[serde(default)]
    pub activate: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpsertProjectOutcome {
    pub project: ProjectRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexed: Option<crate::indexer::IndexReport>,
    pub ingested_blocks: usize,
    pub doc_edges: usize,
    pub embedded: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub async_job_id: Option<u64>,
    pub activated: bool,
}

fn tool_arg_kind(name: &str) -> BlockKind {
    let n = name.to_ascii_lowercase();
    if ["write", "edit", "create", "patch", "replace", "save"]
        .iter()
        .any(|k| n.contains(k))
    {
        BlockKind::Read
    } else {
        tool_kind(name)
    }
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
    /// `prompt_tokens` was derived from a character estimate because the
    /// upstream omitted streaming usage. Persisted on the message row, but it
    /// must not overwrite `sessions.last_prompt_tokens`.
    pub estimated: bool,
}

type UpstreamModelCache = Arc<std::sync::Mutex<Option<(Instant, Option<String>)>>>;
type UpstreamCtxCache = Arc<std::sync::Mutex<Option<(Instant, Option<usize>)>>>;
type EmbedPingCache = Arc<std::sync::Mutex<Option<(Instant, bool)>>>;
type EmbedTelemetryCache =
    Arc<std::sync::Mutex<Option<(Instant, crate::embed::EmbedderTelemetry)>>>;
type SharedProjectCache = Arc<std::sync::Mutex<Option<(Instant, Option<String>)>>>;
type ProjectRootsCache = Arc<std::sync::Mutex<Option<(Instant, Vec<(String, String)>)>>>;

const UPSTREAM_CTX_TTL: Duration = Duration::from_secs(60);
/// A probe that found no upstream context window (`None`) is cached only briefly:
/// after an Ollama cold start the model loads within seconds, and a 60s negative
/// cache would pin the fallback window for the whole first minute.
const UPSTREAM_CTX_NEGATIVE_TTL: Duration = Duration::from_secs(3);
const EMBED_TELEMETRY_TTL: Duration = Duration::from_millis(2000);
const SHARED_PROJECT_TTL: Duration = Duration::from_millis(1500);
const PROJECT_ROOTS_TTL: Duration = Duration::from_millis(2000);

#[derive(Clone)]
pub struct Gateway {
    pub pool: PgPool,
    pub http: reqwest::Client,
    /// Hot-swappable runtime configuration (Settings UI / `POST /v1/settings`).
    pub(crate) runtime: Arc<std::sync::RwLock<Arc<Config>>>,
    /// Hot-swappable embedder client (rebuilt when URL/model/dim change).
    embed_slot: Arc<std::sync::RwLock<Option<EmbedClient>>>,
    pub adapter: Arc<dyn ReasoningAdapter>,
    pub(crate) embed_tx: Option<mpsc::Sender<EmbedJob>>,
    /// Roots followed by `serve --watch`, registered at startup.
    pub watch_roots: Arc<std::sync::RwLock<Vec<WatchRoot>>>,
    /// Short-lived cache for the upstream model name.
    pub(crate) upstream_model_cache: UpstreamModelCache,
    /// Short-lived cache for the upstream context ceiling (`max_seq_len` / `n_ctx`).
    pub(crate) upstream_ctx_cache: UpstreamCtxCache,
    /// Same idea for the embedder reachability probe.
    pub(crate) embed_ping_cache: EmbedPingCache,
    pub(crate) embed_telemetry_cache: EmbedTelemetryCache,
    /// Cross-process active project cache (`gateway_settings` sync between `serve` & `mcp`).
    pub(crate) shared_project_cache: SharedProjectCache,
    /// Longest-prefix KB `root_path` cache for automatic workspace routing.
    pub(crate) project_roots_cache: ProjectRootsCache,
    /// Live in-process activity (proxy streams, index/ingest/re-embed jobs).
    pub activity: crate::activity::ActivityRegistry,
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
    fn assemble(
        cfg: Config,
        pool: PgPool,
        http: reqwest::Client,
        embed: Option<EmbedClient>,
        spawn_worker: bool,
    ) -> Self {
        let adapter = sfoltire_core::adapters::resolve_adapter(&cfg.reasoning_adapter);
        let embed_slot = Arc::new(std::sync::RwLock::new(embed));
        let activity = crate::activity::ActivityRegistry::new();
        let runtime = Arc::new(std::sync::RwLock::new(Arc::new(cfg)));
        let embed_tx = spawn_worker.then(|| {
            spawn_embed_worker(
                pool.clone(),
                embed_slot.clone(),
                2048,
                activity.clone(),
                runtime.clone(),
            )
        });
        Self {
            pool,
            http,
            runtime,
            embed_slot,
            adapter: Arc::from(adapter),
            embed_tx,
            watch_roots: Arc::new(std::sync::RwLock::new(Vec::new())),
            upstream_model_cache: Arc::new(std::sync::Mutex::new(None)),
            upstream_ctx_cache: Arc::new(std::sync::Mutex::new(None)),
            embed_ping_cache: Arc::new(std::sync::Mutex::new(None)),
            embed_telemetry_cache: Arc::new(std::sync::Mutex::new(None)),
            shared_project_cache: Arc::new(std::sync::Mutex::new(None)),
            project_roots_cache: Arc::new(std::sync::Mutex::new(None)),
            activity,
        }
    }

    pub async fn connect(cfg: Config) -> Result<Self, GatewayError> {
        let mut cfg = cfg;
        let pool = store::connect(&cfg.database_url, cfg.max_conns).await?;
        // Persisted Settings-UI overrides win over env defaults.
        if let Ok(saved) = store::load_gateway_settings(&pool).await {
            crate::settings::apply_overrides(&mut cfg, &saved);
        }
        let embed = if cfg.embed_enabled {
            Some(EmbedClient::from_config(&cfg)?)
        } else {
            None
        };
        let http = reqwest::Client::builder()
            .timeout(cfg.request_timeout)
            .build()?;
        if cfg.thinking_toggle_mode == ThinkingToggleMode::Auto {
            if let Some(mode) = detect_upstream_flavor(&http, &cfg).await {
                cfg.thinking_toggle_mode = mode;
            }
        }
        Ok(Self::assemble(cfg, pool, http, embed, true))
    }

    /// Lightweight constructor for `sfoltire mcp` stdio workers: opens a small
    /// Postgres pool (`mcp_max_conns`, default 2) without spawning an idle
    /// background embedding worker or blocking startup on upstream `/props`.
    pub async fn connect_mcp(cfg: Config) -> Result<Self, GatewayError> {
        let mut cfg = cfg;
        let pool = store::connect(&cfg.database_url, cfg.mcp_max_conns.max(1)).await?;
        if let Ok(saved) = store::load_gateway_settings(&pool).await {
            crate::settings::apply_overrides(&mut cfg, &saved);
        }
        let embed = if cfg.embed_enabled {
            Some(EmbedClient::from_config(&cfg)?)
        } else {
            None
        };
        let http = reqwest::Client::builder()
            .timeout(cfg.request_timeout)
            .build()?;
        Ok(Self::assemble(cfg, pool, http, embed, false))
    }

    pub fn for_tests(cfg: Config, pool: PgPool) -> Self {
        // The embedder is a plain HTTP client, so building it here is enough to
        // exercise the streaming loop breaker against a wiremock server; no
        // worker is spawned and nothing is sent unless a test enables it.
        let embed = cfg
            .embed_enabled
            .then(|| crate::embed::EmbedClient::from_config(&cfg).ok())
            .flatten();
        Self::assemble(cfg, pool, reqwest::Client::new(), embed, false)
    }

    /// Current runtime configuration snapshot (cheap `Arc` clone).
    pub fn config(&self) -> Arc<Config> {
        self.runtime
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Current embedder client, if enabled.
    pub fn embed_client(&self) -> Option<EmbedClient> {
        self.embed_slot
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Atomically swap the runtime configuration (hot reload from Settings),
    /// rebuilding the embedder client and invalidating upstream caches.
    pub fn apply_config(&self, new_cfg: Config) -> Result<(), GatewayError> {
        let embed = if new_cfg.embed_enabled {
            Some(EmbedClient::from_config(&new_cfg)?)
        } else {
            None
        };
        *self.embed_slot.write().unwrap_or_else(|p| p.into_inner()) = embed;
        *self.runtime.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(new_cfg);
        if let Ok(mut g) = self.upstream_model_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.upstream_ctx_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.embed_ping_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.embed_telemetry_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.shared_project_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.project_roots_cache.lock() {
            *g = None;
        }
        Ok(())
    }

    pub fn invalidate_project_caches(&self) {
        if let Ok(mut g) = self.shared_project_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.project_roots_cache.lock() {
            *g = None;
        }
    }

    /// Cross-process default Knowledge Base: reads `gateway_settings["runtime"]["project"]`
    /// (cached for 1.5 s) so `sfoltire mcp` (`upsert_project(..., activate=true)`)
    /// and the `:8083` Web UI / HTTP proxy stay synchronized automatically.
    pub async fn active_default_project(&self) -> String {
        if let Ok(guard) = self.shared_project_cache.lock() {
            if let Some((at, ref cached)) = *guard {
                if at.elapsed() < SHARED_PROJECT_TTL {
                    if let Some(p) = cached {
                        return p.clone();
                    }
                    return self.config().project.clone();
                }
            }
        }
        let db_proj = store::load_gateway_settings(&self.pool)
            .await
            .ok()
            .and_then(|m| {
                m.get("runtime")
                    .and_then(|v| v.get("project"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });
        if let Some(ref p) = db_proj {
            if self.config().project != *p {
                let mut next = (*self.config()).clone();
                next.project = p.clone();
                *self.runtime.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
            }
        }
        if let Ok(mut guard) = self.shared_project_cache.lock() {
            *guard = Some((Instant::now(), db_proj.clone()));
        }
        db_proj.unwrap_or_else(|| self.config().project.clone())
    }

    /// Resolve the Knowledge Base for an incoming `/v1/chat/completions` turn:
    ///   1. Explicit `x-sfoltire-project` header,
    ///   2. Longest-prefix KB `root_path` matching recent file paths in `messages`
    ///      (so a sub-project like `.../sfoltire/assets/demo1` isolates itself
    ///      automatically from an enclosing parent repo `.../sfoltire`),
    ///   3. Cross-process `active_default_project()`.
    pub async fn resolve_request_project(
        &self,
        explicit: Option<&str>,
        messages: Option<&[Value]>,
    ) -> (String, bool) {
        if let Some(exp) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return (exp.to_string(), true);
        }
        let fallback = self.active_default_project().await;
        if let Some(msgs) = messages {
            let roots = self.cached_project_roots().await;
            if !roots.is_empty() {
                if let Some(matched) = match_workspace_project(msgs, &roots, &fallback) {
                    return (matched, true);
                }
            }
        }
        (fallback, false)
    }

    async fn cached_project_roots(&self) -> Vec<(String, String)> {
        if let Ok(guard) = self.project_roots_cache.lock() {
            if let Some((at, ref cached)) = *guard {
                if at.elapsed() < PROJECT_ROOTS_TTL {
                    return cached.clone();
                }
            }
        }
        let roots = store::project_roots(&self.pool).await.unwrap_or_default();
        if let Ok(mut guard) = self.project_roots_cache.lock() {
            *guard = Some((Instant::now(), roots.clone()));
        }
        roots
    }

    /// Shared KB creation / folder indexing / raw-document ingestion pipeline
    /// invoked by both `POST /v1/projects` and the `upsert_project` MCP tool.
    pub async fn upsert_project_kb<F>(
        &self,
        body: UpsertProjectInput,
        check_root_allowed: F,
    ) -> Result<UpsertProjectOutcome, GatewayError>
    where
        F: FnOnce(&str) -> Result<(), GatewayError>,
    {
        let project = body.project.trim().to_string();
        if project.is_empty() || project.len() > 128 {
            return Err(GatewayError::bad_request(
                "project slug must be between 1 and 128 characters",
            ));
        }
        let title = body
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&project)
            .to_string();
        let description = body.description.unwrap_or_default().trim().to_string();
        let source_kind = body
            .source_kind
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("mixed")
            .to_string();
        let root_path = body.root_path.unwrap_or_default().trim().to_string();

        if body.index_root && !root_path.is_empty() {
            check_root_allowed(&root_path)?;
        }

        let saved = store::upsert_project(
            &self.pool,
            &project,
            &title,
            &description,
            &source_kind,
            &root_path,
        )
        .await?;
        self.invalidate_project_caches();

        let indexed = if body.index_root && !root_path.is_empty() {
            let mut req = crate::indexer::IndexRequest::new(&root_path, &project);
            req.embed = body.embed;
            req.include_docs = source_kind != "code";
            Some(crate::indexer::index_project(self, &req).await?)
        } else {
            None
        };

        let mut ingested_blocks = 0usize;
        let mut doc_edges = 0usize;
        let mut embedded_docs = 0usize;
        let mut async_job_id: Option<u64> = None;

        if !body.documents.is_empty() {
            let mut doc_blocks: Vec<NewMemoryBlock> = Vec::new();
            for doc in &body.documents {
                let content = doc.content.trim();
                if content.is_empty() {
                    continue;
                }
                let doc_title = doc.title.trim();
                let path = doc
                    .path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(if doc_title.is_empty() {
                        "notes/doc.md"
                    } else {
                        doc_title
                    })
                    .to_string();
                let chunks = crate::indexer::split_chunks(content, 1_600, 260);
                let total_chunks = chunks.len();
                for (idx, range) in chunks.iter().enumerate() {
                    let chunk_text = &content[range.clone()];
                    let bytes = content.as_bytes();
                    let line_start = 1 + bytes[..range.start.min(bytes.len())]
                        .iter()
                        .filter(|&&b| b == b'\n')
                        .count();
                    let line_end = 1 + bytes[..range.end.saturating_sub(1).min(bytes.len())]
                        .iter()
                        .filter(|&&b| b == b'\n')
                        .count();
                    let symbol = if doc_title.is_empty() {
                        if total_chunks > 1 {
                            format!("doc#{}", idx + 1)
                        } else {
                            String::new()
                        }
                    } else if total_chunks > 1 {
                        format!("{doc_title}#{}", idx + 1)
                    } else {
                        doc_title.to_string()
                    };
                    let first_line = chunk_text
                        .lines()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("")
                        .trim();
                    let summary_head = sfoltire_core::truncate_chars(first_line, 120);
                    let summary = if total_chunks > 1 {
                        format!(
                            "{} [chunk {}/{}] ({} chars): {}",
                            path,
                            idx + 1,
                            total_chunks,
                            chunk_text.len(),
                            summary_head
                        )
                    } else {
                        format!("{} ({} chars): {}", path, chunk_text.len(), summary_head)
                    };
                    let mem_id =
                        sfoltire_core::FoldedBlock::mem_id_for_salted(chunk_text, &project);
                    let sha = hex::decode(sfoltire_core::FoldedBlock::content_hash(chunk_text))
                        .unwrap_or_default();
                    doc_blocks.push(NewMemoryBlock {
                        mem_id,
                        project: project.clone(),
                        source_kind: BlockKind::Prose.as_str().to_string(),
                        path: path.clone(),
                        symbol,
                        line_start: line_start as i32,
                        line_end: line_end.max(line_start) as i32,
                        raw_content: chunk_text.to_string(),
                        folded_summary: summary,
                        content_sha256: sha,
                        embedding: None,
                        priority: 0.9,
                        session_id: None,
                    });
                }
            }
            if !doc_blocks.is_empty() {
                ingested_blocks = doc_blocks.len();
                store::upsert_memory_blocks(&self.pool, &doc_blocks).await?;
                doc_edges = crate::indexer::rebuild_document_edges(&self.pool, &project)
                    .await
                    .unwrap_or(0);
                let run_async = body
                    .async_embed
                    .unwrap_or(doc_blocks.len() > 64 && self.embed_tx.is_some());
                if body.embed {
                    if run_async {
                        async_job_id = Some(crate::indexer::spawn_reembed_job(
                            self.clone(),
                            Some(project.clone()),
                            false,
                        ));
                    } else {
                        let jid = self.activity.start_job(
                            &project,
                            "ingest_docs",
                            "embedding",
                            doc_blocks.len(),
                        );
                        embedded_docs =
                            crate::indexer::embed_sync_with_job(self, &doc_blocks, Some(jid)).await;
                        self.activity.finish_job(
                            jid,
                            true,
                            embedded_docs,
                            Some(format!(
                                "{ingested_blocks} blocks, {doc_edges} edges, {embedded_docs} embedded"
                            )),
                        );
                    }
                }
            }
        }

        let mut activated = false;
        if body.activate {
            let patch = crate::settings::SettingsPatch {
                project: Some(project.clone()),
                ..Default::default()
            };
            let _ = crate::settings::persist_and_apply(self, patch).await?;
            self.invalidate_project_caches();
            activated = true;
        }

        Ok(UpsertProjectOutcome {
            project: saved,
            indexed,
            ingested_blocks,
            doc_edges,
            embedded: embedded_docs,
            async_job_id,
            activated,
        })
    }

    /// Enforce `SFOLTIRE_INDEX_ALLOWLIST` / `serve --watch` boundaries for any
    /// filesystem indexing root (used by `POST /v1/index`, `POST /v1/projects`,
    /// and the `upsert_project` MCP tool).
    pub fn ensure_index_root_allowed(&self, root: &str) -> Result<(), GatewayError> {
        let cfg = self.config();
        let allowed: Vec<std::path::PathBuf> = if cfg.index_allowlist.is_empty() {
            self.watch_roots()
                .iter()
                .map(|w| std::path::PathBuf::from(&w.root))
                .collect()
        } else {
            cfg.index_allowlist.clone()
        };
        if allowed.is_empty() {
            return Ok(());
        }
        let candidate = std::fs::canonicalize(root).map_err(|error| {
            GatewayError::bad_request(format!("index root {root:?} is not accessible: {error}"))
        })?;
        for permit in allowed {
            if let Ok(permit) = std::fs::canonicalize(&permit) {
                if candidate.starts_with(&permit) {
                    return Ok(());
                }
            }
        }
        Err(GatewayError::bad_request(format!(
            "index root {root:?} is outside SFOLTIRE_INDEX_ALLOWLIST / watched roots"
        )))
    }

    /// Live or 2s-cached embedder `/health` telemetry (CPU RSS, threads, ONNX
    /// runtime, cache stats, and gateway counters).
    /// Reconcile the live embedder's vector-space signature against Postgres so
    /// switching embedding model families automatically invalidates incompatible
    /// vectors and queues a clean background re-embed.
    pub async fn reconcile_embed_space(&self) -> Result<u64, GatewayError> {
        if self.embed_client().is_none() {
            return Ok(0);
        }
        let tel = self.embed_telemetry(true).await;
        if !tel.ok {
            return Ok(0);
        }
        let sig = tel
            .space_signature
            .clone()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .unwrap_or_default();
        if sig.is_empty() {
            return Ok(0);
        }
        let invalidated = store::sync_embed_space_signature(&self.pool, &sig).await?;
        if invalidated > 0 {
            let _ = crate::indexer::spawn_reembed_job(self.clone(), None, true);
        } else if store::has_blocks_needing_chunk_backfill(&self.pool)
            .await
            .unwrap_or(false)
        {
            let _ = crate::indexer::spawn_reembed_job(self.clone(), None, false);
        }
        Ok(invalidated)
    }

    pub async fn embed_telemetry(&self, force_live: bool) -> crate::embed::EmbedderTelemetry {
        let cfg = self.config();
        let Some(client) = self.embed_client() else {
            return crate::embed::EmbedderTelemetry {
                ok: false,
                url: cfg.embed_url.clone(),
                requested_dim: cfg.embed_dim,
                storage_dim: crate::embed::PG_EMBED_DIM,
                ..Default::default()
            };
        };
        if !force_live {
            if let Ok(guard) = self.embed_telemetry_cache.lock() {
                if let Some((at, cached)) = guard.as_ref() {
                    if at.elapsed() < EMBED_TELEMETRY_TTL {
                        let mut snap = cached.clone();
                        snap.gateway_embedded_total = client.embedded_total();
                        snap.gateway_inflight_batches = client.inflight_batches();
                        return snap;
                    }
                }
            }
        }
        let fresh = client.probe_telemetry().await;
        if let Ok(mut guard) = self.embed_telemetry_cache.lock() {
            *guard = Some((Instant::now(), fresh.clone()));
        }
        if let Ok(mut ping_guard) = self.embed_ping_cache.lock() {
            *ping_guard = Some((Instant::now(), fresh.ok));
        }
        fresh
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
        self.config().refold_for_project(project)
    }

    /// Detect the upstream context ceiling (`max_seq_len` / `n_ctx` / `context_length`),
    /// cached with a 60s TTL for a detected window and a short 3s negative TTL
    /// for a missed probe. Explicit `SFOLTIRE_UPSTREAM_MAX_CTX` overrides probing.
    pub async fn upstream_max_ctx(&self) -> Option<usize> {
        if let Some(configured) = self.config().upstream_max_ctx {
            return (configured > 0).then_some(configured);
        }
        if let Ok(guard) = self.upstream_ctx_cache.lock() {
            if let Some((at, value)) = guard.as_ref() {
                if at.elapsed() < upstream_ctx_cache_ttl(value) {
                    return *value;
                }
            }
        }
        let value = fetch_upstream_max_ctx(self).await;
        if let Ok(mut guard) = self.upstream_ctx_cache.lock() {
            *guard = Some((Instant::now(), value));
        }
        value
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
        let (hits, _facts, timings) = self.search_full(req).await?;
        Ok((hits, timings))
    }

    /// Hybrid retrieval plus matching active `VERIFIED_TRUE` truth facts and per-leg timings.
    pub async fn search_full(
        &self,
        req: SearchRequest,
    ) -> Result<(Vec<SearchHit>, Vec<TruthFact>, search::SearchTimings), GatewayError> {
        let project = match req.project.clone() {
            Some(p) if !p.trim().is_empty() => p,
            _ => self.active_default_project().await,
        };
        let top_k = req.top_k.unwrap_or(self.config().top_k).clamp(1, 100);

        let leg = Instant::now();
        let query_vector = match (&self.embed_client(), req.query.is_empty()) {
            (Some(client), false) => match client.embed_query(&req.query).await {
                Ok(v) => Some(crate::embed::to_storage_halfvec(&v).0),
                Err(e) => {
                    // Semantic recall is an enhancement; never fail the whole
                    // query because the CPU embedder is down.
                    tracing::warn!(error = %e, "query embedding failed; using lexical legs only");
                    None
                }
            },
            _ => None,
        };
        let query_embed_ms = leg.elapsed().as_secs_f64() * 1000.0;

        let params = search::SearchParams {
            project,
            query: req.query.clone(),
            top_k,
            candidate_limit: self.config().candidate_limit.max(top_k * 10),
            source_kinds: req.source_kinds,
            path_prefix: req.path_prefix,
            weights: self.config().weights,
            rrf_k: self.config().rrf_k,
            hnsw_ef_search: self.config().hnsw_ef_search,
            trgm_threshold: self.config().trgm_threshold,
            include_ppr: req.include_ppr,
            exclude_session_folds: req.exclude_session_folds,
        };
        self.activity.record_search();
        let (hits, facts, mut leg_timings) =
            search::hybrid_search_with_truth(&self.pool, &params, query_vector.as_ref()).await?;
        leg_timings.query_embed_ms = query_embed_ms;
        Ok((hits, facts, leg_timings))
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
        let project = match project {
            Some(p) if !p.trim().is_empty() => p,
            _ => self.active_default_project().await,
        };
        truth::truth_query(&self.pool, &project, subject, predicate).await
    }

    pub async fn report_fact(&self, fact: NewFact) -> Result<TruthFact, GatewayError> {
        truth::report_fact(&self.pool, fact).await
    }

    pub async fn blackboard_stats(
        &self,
        project: Option<String>,
    ) -> Result<crate::db::models::BlackboardStats, GatewayError> {
        let project = match project {
            Some(p) if !p.trim().is_empty() => p,
            _ => self.active_default_project().await,
        };
        truth::blackboard_stats(&self.pool, &project).await
    }

    /// Unified AST/Graph/Similarity code inspection (`symbol`, `neighbors`,
    /// `outline`, `similar`) shared by `POST /v1/inspect`, MCP `code_inspect`,
    /// and the interactive Web UI Graph Inspector.
    pub async fn code_inspect(
        &self,
        req: crate::db::introspect::CodeInspectRequest,
    ) -> Result<crate::db::introspect::CodeInspectResponse, GatewayError> {
        use crate::db::introspect;
        let project = match req
            .project
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(p) => p.to_string(),
            None => self.active_default_project().await,
        };
        let target = req.target.as_deref();
        let path = req.path.as_deref();
        match req.action.trim().to_ascii_lowercase().as_str() {
            "symbol" => {
                introspect::inspect_symbol_source(
                    &self.pool,
                    &project,
                    target,
                    path,
                    req.max_chars.unwrap_or(12_000),
                )
                .await
            }
            "outline" => {
                introspect::inspect_file_outline(
                    &self.pool,
                    &project,
                    target,
                    path,
                    req.top_k.unwrap_or(100),
                )
                .await
            }
            "neighbors" => {
                introspect::inspect_neighbors(
                    &self.pool,
                    &project,
                    target,
                    path,
                    req.depth.unwrap_or(1),
                    req.direction.as_deref().unwrap_or("both"),
                    req.top_k.unwrap_or(20),
                )
                .await
            }
            "similar" => {
                let node = introspect::resolve_inspect_target(&self.pool, &project, target, path)
                    .await?
                    .ok_or_else(|| GatewayError::NotFound("target node not found".into()))?;
                let (stored_vec, raw_content) =
                    introspect::fetch_symbol_embedding_or_raw(&self.pool, &node.mem_id).await?;
                let vec = match stored_vec {
                    Some(v) => v,
                    None => {
                        let client = self.embed_client().ok_or_else(|| {
                            GatewayError::bad_request(
                                "target block has no stored embedding and embedder is disabled",
                            )
                        })?;
                        let snippet = sfoltire_core::truncate_chars(
                            &raw_content,
                            crate::db::models::EMBED_TEXT_MAX_CHARS,
                        )
                        .to_string();
                        let mut embs = client.embed_documents(&[snippet]).await?;
                        let raw_vec = embs.pop().ok_or_else(|| {
                            GatewayError::Embed("empty embedding response".into())
                        })?;
                        crate::embed::to_storage_halfvec(&raw_vec).0
                    }
                };
                let base_sym = node
                    .symbol
                    .split('#')
                    .next()
                    .unwrap_or(&node.symbol)
                    .to_string();
                let similar = introspect::find_similar_symbols(
                    &self.pool,
                    &project,
                    &node.mem_id,
                    &node.path,
                    &base_sym,
                    &vec,
                    req.top_k.unwrap_or(8),
                )
                .await?;
                Ok(introspect::CodeInspectResponse {
                    action: "similar".to_string(),
                    project: node.project.clone(),
                    target: Some(node),
                    code: None,
                    line_count: None,
                    truncated: None,
                    syntax_errors: Vec::new(),
                    symbols: Vec::new(),
                    neighbors: Vec::new(),
                    imports: Vec::new(),
                    similar,
                })
            }
            other => Err(GatewayError::bad_request(format!(
                "unknown inspect action `{other}` (expected symbol|neighbors|outline|similar)"
            ))),
        }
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
        self.prune_chat_request_session(body, project, query, None)
            .await
    }

    /// Session-aware ReFold planner: preserves already-committed folded prefix
    /// blocks monotonically (`sessions.folded_mem_ids`), applies dynamic `max_ctx`
    /// high-watermark gating (`activate_pct`), and pre-prefill admission crushing
    /// (`admission_crush_chars`) for oversized noisy logs / JSON arrays.
    pub async fn prune_chat_request_session(
        &self,
        body: &mut Value,
        project: &str,
        query: Option<&str>,
        session: Option<&Session>,
    ) -> Result<PruneOutcome, GatewayError> {
        let reserve_output_tokens = body
            .get("max_tokens")
            .or_else(|| body.get("max_completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let has_recall_tool = body_has_recall_tool(body);
        let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
            return Ok(PruneOutcome::default());
        };

        let last_role = messages
            .last()
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            .unwrap_or("")
            .to_string();
        let last_is_tool_step = !messages.is_empty()
            && (last_role == "tool"
                || is_synthetic_tool_user_message(messages, messages.len() - 1));
        let last_is_real_user = !messages.is_empty()
            && last_role == "user"
            && !is_synthetic_tool_user_message(messages, messages.len() - 1);
        let active_cfg = self.config();
        let mut cfg = active_cfg.refold_for_project(project);
        cfg.max_ctx_tokens = self.upstream_max_ctx().await.unwrap_or(0);

        // Two-Phase Anti-Collapse Ephemeral CoT Pruning:
        //   1. Synthetic tool-result `user` wrappers (e.g. `Attached image(s) from tool result:`)
        //      never advance `last_real_user_idx`, preserving active CoT and the user prefix.
        //   2. Always preserve up to the 2 newest non-empty CoT turns across the conversation tail:
        //      active-loop sub-steps (`mi > last_real_user_idx`) stay up to 12,000 chars (2,400 if
        //      larger); pre-query historical anchors (`mi < last_real_user_idx`) when fewer than 2
        //      active CoT steps exist stay collapsed <= 1,600 chars so Qwen4 never sees 100%
        //      `<think></think>` empty tags (which induces P(</think> | <think>) -> 1.0 collapse).
        //   3. All older CoT blocks strip completely to 0 tokens without polluting `memory_blocks`.
        const MAX_ACTIVE_STEP_THINK_CHARS: usize = 12_000;
        const MAX_ANCHOR_THINK_CHARS: usize = 1_600;
        let last_real_user_idx = (0..messages.len()).rev().find(|&i| {
            messages[i].get("role").and_then(|r| r.as_str()) == Some("user")
                && !is_synthetic_tool_user_message(messages, i)
        });
        let all_cot_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                m.get("role").and_then(|r| r.as_str()) == Some("assistant")
                    && (["reasoning_content", "reasoning"].iter().any(|f| {
                        m.get(*f)
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| !s.trim().is_empty())
                    }) || m
                        .get("content")
                        .and_then(|c| c.as_str())
                        .is_some_and(|s| self.adapter.extract(s).style != ReasoningStyle::None))
            })
            .map(|(mi, _)| mi)
            .collect();
        let pre_est_tokens = estimate_messages_prompt_chars(messages) / 3;
        let watermark_tokens = if cfg.max_ctx_tokens > 0 && cfg.activate_pct > 0.0 {
            ((cfg.max_ctx_tokens as f32) * cfg.activate_pct).round() as usize
        } else {
            0
        };
        let no_committed_folds = session.is_none_or(|s| s.folded_mem_ids.is_empty());
        let preserve_prefix = active_cfg.preserve_prefix_below_watermark
            && !active_cfg.strip_reasoning
            && cfg.max_ctx_tokens > 0
            && cfg.activate_pct > 0.0
            && pre_est_tokens < watermark_tokens
            && no_committed_folds;

        let tail_cot_keep: HashSet<usize> = if active_cfg.strip_reasoning {
            HashSet::new()
        } else if preserve_prefix {
            all_cot_indices.iter().copied().collect()
        } else {
            all_cot_indices.iter().rev().take(2).copied().collect()
        };

        let mut pre_pruned_reasoning_chars = 0usize;
        for (mi, msg) in messages.iter_mut().enumerate() {
            if msg.get("role").and_then(|r| r.as_str()) != Some("assistant") {
                continue;
            }
            let keep_tail_cot = tail_cot_keep.contains(&mi);
            let is_active_step = last_real_user_idx.is_none_or(|lu| mi > lu);
            let Some(map) = msg.as_object_mut() else {
                continue;
            };

            if !keep_tail_cot {
                for field in ["reasoning_content", "reasoning"] {
                    if let Some(removed) = map.remove(field) {
                        if let Some(s) = removed.as_str() {
                            pre_pruned_reasoning_chars += s.len();
                        }
                    }
                }
                let has_tools = map
                    .get("tool_calls")
                    .and_then(|c| c.as_array())
                    .is_some_and(|a| !a.is_empty());
                if let Some(raw_content) = map
                    .get("content")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                {
                    let ex = self.adapter.extract(&raw_content);
                    if ex.style != ReasoningStyle::None {
                        let new_body = if !ex.body.trim().is_empty() || has_tools {
                            ex.body
                        } else {
                            sfoltire_core::adapters::collapse_reasoning(
                                ex.reasoning.as_deref().unwrap_or(""),
                                240,
                            )
                        };
                        pre_pruned_reasoning_chars +=
                            raw_content.len().saturating_sub(new_body.len());
                        map.insert("content".to_string(), Value::String(new_body));
                    }
                }
            } else {
                if preserve_prefix {
                    continue;
                }
                let (threshold, collapse_target) = if is_active_step {
                    (MAX_ACTIVE_STEP_THINK_CHARS, 2_400)
                } else {
                    (MAX_ANCHOR_THINK_CHARS, MAX_ANCHOR_THINK_CHARS)
                };
                for field in ["reasoning_content", "reasoning"] {
                    if let Some(text) = map.get(field).and_then(|v| v.as_str()).map(str::to_string)
                    {
                        if text.len() > threshold {
                            let collapsed =
                                sfoltire_core::adapters::collapse_reasoning(&text, collapse_target);
                            pre_pruned_reasoning_chars +=
                                text.len().saturating_sub(collapsed.len());
                            map.insert(field.to_string(), Value::String(collapsed));
                        }
                    }
                }
                if let Some(raw_content) = map
                    .get("content")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                {
                    let ex = self.adapter.extract(&raw_content);
                    if ex.style == ReasoningStyle::InlineTags {
                        if let Some(ref r) = ex.reasoning {
                            if r.len() > threshold {
                                let collapsed =
                                    sfoltire_core::adapters::collapse_reasoning(r, collapse_target);
                                let next_content = if ex.body.trim().is_empty() {
                                    format!("<think>{collapsed}</think>")
                                } else {
                                    format!("<think>{collapsed}</think>\n{}", ex.body)
                                };
                                pre_pruned_reasoning_chars +=
                                    raw_content.len().saturating_sub(next_content.len());
                                map.insert("content".to_string(), Value::String(next_content));
                            }
                        }
                    }
                }
            }
        }

        // Monotonic Historical Visual Folding (Phase 6.5):
        //   Keep the newest `keep_recent_visuals` image/keyframe parts raw (and never fold
        //   images inside `last_real_user_idx`), while monotonically folding older historical
        //   `data:image/` attachments into compact `[folded:image mime WxH (~N vision tok) sha256=... -> mem:...]`
        //   stubs persisted as metadata-only rows (`source_kind="folded"`, path=`media/<mime>`).
        let (
            pre_pruned_visual_chars,
            visual_folded_records,
            visual_new_blocks,
            visual_newly_committed,
        ) = fold_historical_visual_parts(
            messages,
            project,
            session,
            active_cfg.keep_recent_visuals,
            &cfg,
            last_real_user_idx,
        );

        // Multimodal-aware char estimate so 1.5 MB base64 screenshots/video do not
        // masquerade as ~400K text tokens and falsely trigger the 45% ReFold watermark.
        let total_messages_chars = estimate_messages_prompt_chars(messages);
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
                    for (ci, call) in calls.iter().enumerate() {
                        let Some(name) = call.pointer("/function/name").and_then(|v| v.as_str())
                        else {
                            continue;
                        };
                        let id_opt = call.get("id").and_then(|v| v.as_str());
                        if let Some(id) = id_opt {
                            tool_names.insert(id.to_string(), name.to_string());
                        }

                        let (parsed_args, was_json_string) =
                            match call.pointer("/function/arguments") {
                                Some(Value::String(raw)) => (
                                    serde_json::from_str::<Value>(raw)
                                        .ok()
                                        .and_then(|v| v.as_object().cloned()),
                                    true,
                                ),
                                Some(Value::Object(map)) => (Some(map.clone()), false),
                                _ => (None, false),
                            };

                        if let Some(arguments) = parsed_args {
                            let call_path = ["path", "file_path", "file", "filename"]
                                .iter()
                                .find_map(|key| {
                                    arguments
                                        .get(*key)
                                        .and_then(|v| v.as_str())
                                        .map(str::to_string)
                                });
                            if let (Some(id), Some(ref path)) = (id_opt, &call_path) {
                                tool_paths.insert(id.to_string(), path.clone());
                            }

                            // Large `write` / `edit` / `bash` tool_call payloads in
                            // assistant history used to sit unfolded until context
                            // overflowed at 113K+. Fold oversized string fields
                            // while preserving the JSON dict structure for Jinja!
                            let arg_kind = tool_arg_kind(name);
                            let budget = arg_kind.inline_budget(&cfg);
                            let mut keys: Vec<&String> = arguments.keys().collect();
                            keys.sort();
                            for key in keys {
                                if matches!(
                                    key.as_str(),
                                    "id" | "path"
                                        | "file_path"
                                        | "file"
                                        | "filename"
                                        | "mode"
                                        | "encoding"
                                        | "cwd"
                                        | "workdir"
                                ) {
                                    continue;
                                }
                                if let Some(text) = arguments.get(key).and_then(|v| v.as_str()) {
                                    if text.len() > budget || text.starts_with("[folded:") {
                                        slots.push(Slot::ToolArg {
                                            msg_idx: mi,
                                            call_idx: ci,
                                            key: key.clone(),
                                            was_json_string,
                                        });
                                        inputs.push(RefoldInput {
                                            kind: arg_kind,
                                            content: text.to_string(),
                                            path: call_path.clone(),
                                            symbol: None,
                                            line_start: None,
                                            line_end: None,
                                        });
                                    }
                                }
                            }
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
                        .or_else(|| message.get("name").and_then(|v| v.as_str()))
                        .unwrap_or("");
                    // Explicit ReFold bypass on `recall_memory` responses (and
                    // namespaced MCP variants) to prevent an infinite recall ->
                    // re-fold loop and duplicate `mem:*` rows in `memory_blocks`.
                    // Generic wrappers like `codemode` are NOT exempted.
                    if is_recall_memory_tool_name(name) {
                        continue;
                    }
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

        let total_input_chars: usize = inputs.iter().map(|i| i.content.len()).sum();
        let base_prompt_chars = total_messages_chars.saturating_sub(total_input_chars);
        let committed_mem_ids: HashSet<String> = session
            .map(|s| s.folded_mem_ids.iter().cloned().collect())
            .unwrap_or_default();

        let links = match query {
            Some(text) if cfg.query_guard && cfg.query_guard_graph => {
                self.query_links(project, text).await?
            }
            _ => QueryLinks::default(),
        };
        let chars_per_token_x100 = session
            .and_then(|s| {
                if s.last_prompt_chars > 400 && s.last_prompt_tokens > 100 {
                    Some(
                        ((s.last_prompt_chars as usize).saturating_mul(100)
                            / (s.last_prompt_tokens as usize))
                            .clamp(140, 550),
                    )
                } else {
                    None
                }
            })
            .unwrap_or(0);
        let cold_cache = session.is_some_and(|s| {
            s.last_prompt_tokens > 4_096
                && s.last_cached_tokens == 0
                && (chrono::Utc::now() - s.updated_at).num_seconds() > 300
        });
        let session_opts = RefoldSessionOptions {
            query: query.filter(|q| !q.trim().is_empty()),
            links: &links,
            committed_mem_ids: &committed_mem_ids,
            base_prompt_chars,
            chars_per_token_x100,
            reserve_output_tokens,
            cold_cache,
        };
        let input_occ_keys = compute_occurrence_keys(&inputs, &cfg);
        let decisions = plan_refold_session(&inputs, &cfg, &session_opts);
        let mut outcome = PruneOutcome {
            saved_chars: pre_pruned_reasoning_chars + pre_pruned_visual_chars,
            folded: visual_folded_records,
            ..Default::default()
        };
        let mut new_blocks: Vec<NewMemoryBlock> = visual_new_blocks;
        let mut newly_committed: Vec<String> = visual_newly_committed;
        struct AutoRecallTarget {
            mem_id: String,
            inline_raw: Option<String>,
            chunk_span: Option<(i32, i32)>,
        }
        let mut recall_hints: Vec<String> = Vec::new();
        let mut auto_recall_targets: Vec<AutoRecallTarget> = Vec::new();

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

                Slot::ToolArg {
                    msg_idx,
                    call_idx,
                    key,
                    was_json_string,
                } => {
                    if let Some(call) = messages
                        .get_mut(msg_idx)
                        .and_then(|m| m.get_mut("tool_calls"))
                        .and_then(|c| c.as_array_mut())
                        .and_then(|calls| calls.get_mut(call_idx))
                    {
                        if let Some(func) = call.get_mut("function") {
                            let mut map_opt = match func.get("arguments") {
                                Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                                    .ok()
                                    .and_then(|v| v.as_object().cloned()),
                                Some(Value::Object(m)) => Some(m.clone()),
                                _ => None,
                            };
                            if let Some(ref mut map) = map_opt {
                                map.insert(key, Value::String(replacement.clone()));
                                if was_json_string {
                                    if let Ok(serialized) = serde_json::to_string(map) {
                                        func["arguments"] = Value::String(serialized);
                                    }
                                } else {
                                    func["arguments"] = Value::Object(map.clone());
                                }
                            }
                        }
                    }
                }
            }
            let saved_chars = original_chars.saturating_sub(replacement.len());
            outcome.saved_chars += saved_chars;

            if let Some(block) = &decision.block {
                let commit_key = input_occ_keys
                    .get(input_idx)
                    .and_then(|k| k.clone())
                    .unwrap_or_else(|| block.mem_id.clone());
                if !committed_mem_ids.contains(&commit_key)
                    && !newly_committed.contains(&commit_key)
                {
                    newly_committed.push(commit_key);
                }
                if decision.query_matched && recall_hints.len() < 3 {
                    let tool_suffix = if has_recall_tool {
                        " (call recall_memory if full detail is needed)"
                    } else {
                        ""
                    };
                    let hint = if block.path.is_empty() {
                        format!(
                            "[recall_hint: relevant {} block -> {}{tool_suffix}]",
                            block.kind.as_str(),
                            block.mem_id
                        )
                    } else {
                        format!(
                            "[recall_hint: relevant {} ({}) -> {}{tool_suffix}]",
                            block.kind.as_str(),
                            block.path,
                            block.mem_id
                        )
                    };
                    if !recall_hints.contains(&hint) {
                        recall_hints.push(hint);
                    }
                    if !has_recall_tool
                        && self.config().tail_recall_chars > 0
                        && auto_recall_targets.len() < 2
                        && !auto_recall_targets.iter().any(|t| t.mem_id == block.mem_id)
                    {
                        auto_recall_targets.push(AutoRecallTarget {
                            mem_id: block.mem_id.clone(),
                            inline_raw: Some(block.raw_content.clone()),
                            chunk_span: None,
                        });
                    }
                }
                let mut nb = NewMemoryBlock::from_folded(block, project);
                nb.session_id = session.map(|s| s.id);
                new_blocks.push(nb);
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
            } else if matches!(
                decision.reason,
                FoldReason::FoldedDuplicate | FoldReason::FoldedMonotonic
            ) {
                if let Some(id) = extract_mem_id(replacement) {
                    let commit_key = input_occ_keys
                        .get(input_idx)
                        .and_then(|k| k.clone())
                        .unwrap_or_else(|| id.clone());
                    if !committed_mem_ids.contains(&commit_key)
                        && !newly_committed.contains(&commit_key)
                    {
                        newly_committed.push(commit_key);
                    }
                    if decision.query_matched && recall_hints.len() < 3 {
                        let tool_suffix = if has_recall_tool {
                            " (call recall_memory if full detail is needed)"
                        } else {
                            ""
                        };
                        let hint = format!(
                            "[recall_hint: relevant folded {} block -> {}{tool_suffix}]",
                            inputs[input_idx].kind.as_str(),
                            id
                        );
                        if !recall_hints.contains(&hint) {
                            recall_hints.push(hint);
                        }
                        if !has_recall_tool
                            && self.config().tail_recall_chars > 0
                            && auto_recall_targets.len() < 2
                            && !auto_recall_targets.iter().any(|t| t.mem_id == id)
                        {
                            auto_recall_targets.push(AutoRecallTarget {
                                mem_id: id.clone(),
                                inline_raw: None,
                                chunk_span: None,
                            });
                        }
                    }
                    outcome.folded.push(FoldedRecord {
                        mem_id: id,
                        kind: inputs[input_idx].kind.as_str().to_string(),
                        path: inputs[input_idx].path.clone().unwrap_or_default(),
                        symbol: String::new(),
                        line_start: 0,
                        line_end: 0,
                        reason: format!("{:?}", decision.reason),
                        original_chars,
                        saved_chars,
                    });
                }
            }
        }

        let query_text = query.unwrap_or("").trim();
        let raw_session_mem_ids = raw_mem_ids_from_committed(&committed_mem_ids, &newly_committed);
        let mut user_tail_notes: Vec<String> = Vec::new();
        let mut step_tail_notes: Vec<String> = Vec::new();

        // 1. Live Blackboard Truth Ledger + Clock/Session Macros (`tail_truth`).
        //    Static facts attach to the latest `user` turn (preserving 100% prefix
        //    KV cache across tool-loop sub-steps); facts using `{{...}}` clock
        //    macros expand dynamically at the tail (`step_tail_notes`) when inside
        //    a tool loop so ticking timestamps never invalidate prefix KV cache.
        if active_cfg.tail_truth {
            match search::matching_tail_truth_facts(&self.pool, project, query_text, 4).await {
                Ok(facts) => {
                    let now_utc = chrono::Utc::now();
                    let now_local = chrono::Local::now();
                    let now_utc_str = now_utc.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                    let now_local_str =
                        now_local.to_rfc3339_opts(chrono::SecondsFormat::Secs, false);
                    let unix_ts = now_utc.timestamp();
                    let session_elapsed_s = session
                        .map(|s| (now_utc - s.created_at).num_seconds().max(0))
                        .unwrap_or(0);
                    let last_turn_gap_s = session
                        .map(|s| (now_utc - s.updated_at).num_seconds().max(0))
                        .unwrap_or(0);
                    let mut static_truth_notes = Vec::new();

                    for fact in facts {
                        let raw_val = match &fact.value_json {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        let has_macro = raw_val.contains("{{");
                        let rendered = if has_macro {
                            sfoltire_core::expand_live_macros(
                                &raw_val,
                                &now_utc_str,
                                &now_local_str,
                                unix_ts,
                                session_elapsed_s,
                                last_turn_gap_s,
                                project,
                            )
                        } else {
                            raw_val
                        };
                        let val = sfoltire_core::truncate_chars(&rendered, 180);
                        let note = format!(
                            "[truth_ledger ({}): {}.{} = {}]",
                            fact.truth_status, fact.subject, fact.predicate, val
                        );
                        if has_macro && last_is_tool_step {
                            step_tail_notes.push(note);
                        } else {
                            static_truth_notes.push(note);
                        }
                    }

                    if !static_truth_notes.is_empty() {
                        user_tail_notes.push("Authoritative truth_ledger:".to_string());
                        user_tail_notes.extend(static_truth_notes);
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, project, "tail_truth lookup failed");
                }
            }
        }

        // 2. Harrier Cross-Lingual Semantic Recall over this session's folded blocks
        //    (when lexical query-guard didn't already surface a recall_hint on a user turn).
        if active_cfg.contract_guard
            && last_is_real_user
            && recall_hints.is_empty()
            && !raw_session_mem_ids.is_empty()
            && !query_text.is_empty()
        {
            if let Some(client) = self.embed_client() {
                if let Ok(Ok(vec)) = tokio::time::timeout(
                    Duration::from_millis(450),
                    client.embed_query_general(query_text),
                )
                .await
                {
                    let (qvec, _) = crate::embed::to_storage_halfvec(&vec);
                    let family = crate::embed::EmbedModelFamily::from_model_id(
                        &client.resolved_model_name(),
                    );
                    if let Ok(raw_matches) = store::semantic_match_session_blocks(
                        &self.pool,
                        &raw_session_mem_ids,
                        &qvec,
                    )
                    .await
                    {
                        let matches = filter_session_semantic_matches(
                            raw_matches,
                            family,
                            active_cfg.semantic_recall_min_sim,
                            2,
                        );
                        for m in matches {
                            let tool_suffix = if has_recall_tool {
                                "; call recall_memory if full detail is needed"
                            } else {
                                ""
                            };
                            let hint = if m.path.is_empty() {
                                format!(
                                    "[semantic_recall_hint: relevant folded block -> {} (sim={:.2}{tool_suffix})]",
                                    m.mem_id, m.sim
                                )
                            } else {
                                format!(
                                    "[semantic_recall_hint: relevant folded ({}) -> {} (sim={:.2}{tool_suffix})]",
                                    m.path, m.mem_id, m.sim
                                )
                            };
                            if !recall_hints.contains(&hint) {
                                recall_hints.push(hint);
                            }
                            if !has_recall_tool
                                && active_cfg.tail_recall_chars > 0
                                && auto_recall_targets.len() < 2
                                && !auto_recall_targets.iter().any(|t| t.mem_id == m.mem_id)
                            {
                                auto_recall_targets.push(AutoRecallTarget {
                                    mem_id: m.mem_id,
                                    inline_raw: None,
                                    chunk_span: Some((m.chunk_line_start, m.chunk_line_end)),
                                });
                            }
                        }
                    }
                }
            }
        }

        user_tail_notes.extend(recall_hints);

        if active_cfg.syntax_alerts && last_is_real_user {
            if let Ok(alert_files) = store::project_syntax_alerts(&self.pool, project, 3).await {
                for (path, errs) in alert_files {
                    if let Some(arr) = errs.as_array() {
                        if let Some(first) = arr.first() {
                            let line = first.get("line").and_then(|v| v.as_u64()).unwrap_or(1);
                            let col = first.get("col").and_then(|v| v.as_u64()).unwrap_or(1);
                            let msg = first
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("syntax error");
                            let extra = if arr.len() > 1 {
                                format!(" (+{} more)", arr.len() - 1)
                            } else {
                                String::new()
                            };
                            user_tail_notes.push(format!(
                                "[syntax_alert: {path}:{line}:{col} — {msg}{extra}]"
                            ));
                        }
                    }
                }
            }
        }

        if !auto_recall_targets.is_empty()
            && !query_text.is_empty()
            && active_cfg.tail_recall_chars > 0
        {
            let effective_budget = if !has_recall_tool {
                active_cfg.tail_recall_chars.max(6_000)
            } else {
                active_cfg.tail_recall_chars
            };
            let per_block = (effective_budget / auto_recall_targets.len().max(1)).max(400);
            for AutoRecallTarget {
                mem_id,
                inline_raw,
                chunk_span,
            } in auto_recall_targets
            {
                let raw_and_base = match inline_raw {
                    Some(raw) => Some((raw, 1i32)),
                    None => store::get_memory_block(&self.pool, &mem_id)
                        .await
                        .ok()
                        .flatten()
                        .map(|b| (b.raw_content, b.line_start.max(1))),
                };
                if let Some((raw, base_line)) = raw_and_base {
                    let rel_span = chunk_span.map(|(ls, le)| {
                        let r_start = (ls - base_line + 1).max(1) as usize;
                        let r_end = (le - base_line + 1).max(r_start as i32) as usize;
                        (r_start, r_end)
                    });
                    let excerpt =
                        extract_relevant_snippet_with_span(&raw, query_text, per_block, rel_span);
                    if !excerpt.is_empty() {
                        user_tail_notes.push(format!("[auto_recall {mem_id}]:\n{excerpt}"));
                    }
                }
            }
        }

        // 3. Deterministic Pre-Flight Syntax & Identifier-Drift Guards (sub-millisecond,
        //    zero false positives, appended only to the trailing tool message so prior
        //    prefix KV cache remains 100% untouched).
        if active_cfg.contract_guard && last_is_tool_step {
            let edits = latest_edit_payloads(messages);
            if !edits.is_empty() {
                for (path_opt, payload) in &edits {
                    if let Some(syntax_warn) =
                        sfoltire_core::check_code_syntax(path_opt.as_deref(), payload)
                    {
                        step_tail_notes.push(syntax_warn);
                    }
                }
                let db_refs = if raw_session_mem_ids.is_empty() {
                    Vec::new()
                } else {
                    store::raw_contents_for_mem_ids(&self.pool, &raw_session_mem_ids, 10)
                        .await
                        .unwrap_or_default()
                };
                let mut ref_slices: Vec<&str> =
                    Vec::with_capacity(new_blocks.len() + db_refs.len());
                for b in &new_blocks {
                    ref_slices.push(&b.raw_content);
                }
                for r in &db_refs {
                    ref_slices.push(r);
                }
                if !ref_slices.is_empty() {
                    for (_, payload) in &edits {
                        let drifts =
                            sfoltire_core::detect_identifier_drift(&ref_slices, payload, 3);
                        if !drifts.is_empty() {
                            step_tail_notes.push(format!(
                                "[contract_guard: possible identifier drift in latest edit ({}) — verify exact field names]",
                                drifts.join("; ")
                            ));
                        }
                    }
                }
            }
        }

        let small_budget = small_window_tail_budget(cfg.max_ctx_tokens);
        cap_all_tail_notes(&mut user_tail_notes, &mut step_tail_notes, small_budget);

        if !user_tail_notes.is_empty() {
            append_recall_tail_hints(messages, &user_tail_notes);
        }
        if !step_tail_notes.is_empty() {
            append_notes_to_last_message(messages, &step_tail_notes);
        }

        if !new_blocks.is_empty() {
            store::upsert_memory_blocks(&self.pool, &new_blocks).await?;
            if let Some(tx) = &self.embed_tx {
                for block in &new_blocks {
                    let job = EmbedJob::from_new_block(block);
                    if tx.try_send(job).is_err() {
                        tracing::warn!("embedding queue full; block stored without vector");
                    }
                }
            }
        }
        if let Some(sess) = session {
            if !newly_committed.is_empty() {
                store::append_session_folded_ids(&self.pool, sess.id, &newly_committed).await?;
            }
            let final_chars = estimate_messages_prompt_chars(messages);
            let _ =
                store::update_session_prompt_chars(&self.pool, sess.id, final_chars as i32).await;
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
        self.record_user_turn_step(session_id, content, outcome, false)
            .await
    }

    /// Record (or deduplicate) the current user turn. During multi-step tool-call
    /// loops (`is_tool_continuation = true`), clients replay the same leading
    /// user prompt alongside intermediate blank/tool_call assistant messages;
    /// keeping `previous.content == content` on one row and merging newly
    /// folded blocks by `mem_id` eliminates repetitive `user` turn spam in the UI.
    pub async fn record_user_turn_step(
        &self,
        session_id: Uuid,
        content: &str,
        outcome: &PruneOutcome,
        is_tool_continuation: bool,
    ) -> Result<(), GatewayError> {
        if let Some(previous) = store::last_user_turn(&self.pool, session_id).await? {
            if previous.content == content && (is_tool_continuation || !previous.answered) {
                let merged = merge_folded_records(previous.folded_blocks.as_ref(), &outcome.folded);
                if merged.is_some() {
                    store::update_message_folds(&self.pool, previous.id, merged.as_ref(), true)
                        .await?;
                }
                store::touch_session(&self.pool, session_id).await?;
                return Ok(());
            }
        }
        let folded = if outcome.folded.is_empty() {
            None
        } else {
            Some(serde_json::to_value(&outcome.folded)?)
        };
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
        // A character-estimated prompt must not become the session's live
        // context size: the next turn would report a fabricated delta.
        let session_prompt_tokens = if usage.estimated {
            None
        } else {
            usage.prompt_tokens
        };
        store::update_session_token_telemetry(
            &self.pool,
            session_id,
            session_prompt_tokens,
            usage.cached_tokens,
        )
        .await?;
        Ok(())
    }

    pub async fn ensure_session(
        &self,
        project: &str,
        model: &str,
    ) -> Result<Session, GatewayError> {
        store::ensure_session(&self.pool, project, model).await
    }

    /// Automatic-session variant keyed by the normalized system prompt. A
    /// stateless harness asking for approval/title JSON must not land in the
    /// main coding session just because it omitted an explicit session id.
    pub async fn ensure_session_with_hash(
        &self,
        project: &str,
        model: &str,
        system_hash: Option<&str>,
    ) -> Result<Session, GatewayError> {
        store::ensure_session_with_hash(&self.pool, project, model, system_hash).await
    }

    /// Resolve a client-provided session id (Pi `x-session-id`, OpenCode
    /// `x-sfoltire-session`), creating the row on first use.
    pub async fn ensure_session_with_id(
        &self,
        id: Uuid,
        project: &str,
        model: &str,
    ) -> Result<Session, GatewayError> {
        store::ensure_session_by_id(&self.pool, id, project, model).await
    }

    pub async fn session(&self, id: Uuid) -> Result<Option<Session>, GatewayError> {
        store::get_session(&self.pool, id).await
    }
}

/// Detect synthetic `role == "user"` wrappers injected by agent harnesses to carry
/// multimodal tool outputs (e.g. `Attached image(s) from tool result:`, `<tool_response>`).
pub fn is_synthetic_tool_user_message(messages: &[Value], idx: usize) -> bool {
    let Some(msg) = messages.get(idx) else {
        return false;
    };
    if msg.get("role").and_then(|r| r.as_str()) != Some("user") {
        return false;
    }
    let mut text_buf = String::new();
    let mut has_media = false;
    match msg.get("content") {
        Some(Value::String(s)) => text_buf.push_str(s),
        Some(Value::Array(parts)) => {
            for part in parts {
                let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(
                    ptype,
                    "image_url" | "image" | "video_url" | "video" | "input_audio" | "audio"
                ) || part.get("image_url").is_some()
                    || part.get("video_url").is_some()
                {
                    has_media = true;
                }
                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    if !text_buf.is_empty() {
                        text_buf.push('\n');
                    }
                    text_buf.push_str(t);
                }
            }
        }
        _ => {}
    }
    let trimmed = text_buf.trim();
    if trimmed.starts_with("Attached image(s) from tool result")
        || trimmed.starts_with("Attached file(s) from tool result")
        || trimmed.starts_with("[tool_result")
        || (trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>"))
    {
        return true;
    }
    if trimmed.is_empty() && has_media && idx > 0 {
        let prev = &messages[idx - 1];
        let prev_role = prev.get("role").and_then(|r| r.as_str());
        if prev_role == Some("tool") {
            return true;
        }
        if prev_role == Some("assistant")
            && prev
                .get("tool_calls")
                .and_then(|c| c.as_array())
                .is_some_and(|a| !a.is_empty())
        {
            return true;
        }
    }
    false
}

fn append_recall_tail_hints(messages: &mut [Value], hints: &[String]) {
    if hints.is_empty() {
        return;
    }
    let suffix = format!("\n\n{}", hints.join("\n"));
    let target_real = (0..messages.len()).rev().find(|&i| {
        messages[i].get("role").and_then(|r| r.as_str()) == Some("user")
            && !is_synthetic_tool_user_message(messages, i)
    });
    if let Some(idx) = target_real {
        if append_suffix_to_message(&mut messages[idx], &suffix) {
            return;
        }
    }
    for msg in messages.iter_mut().rev() {
        if msg.get("role").and_then(|r| r.as_str()) != Some("user") {
            continue;
        }
        if append_suffix_to_message(msg, &suffix) {
            return;
        }
    }
}

fn append_notes_to_last_message(messages: &mut [Value], notes: &[String]) {
    if notes.is_empty() {
        return;
    }
    let suffix = format!("\n\n{}", notes.join("\n"));
    if let Some(last) = messages.last_mut() {
        let _ = append_suffix_to_message(last, &suffix);
    }
}

fn append_suffix_to_message(msg: &mut Value, suffix: &str) -> bool {
    let has_marker = |s: &str| {
        s.contains("[recall_hint:")
            || s.contains("[semantic_recall_hint:")
            || s.contains("[truth_ledger (")
            || s.contains("[auto_recall ")
            || s.contains("[syntax_guard (")
            || s.contains("[contract_guard:")
            || s.contains("[syntax_alert:")
    };
    match msg.get_mut("content") {
        Some(Value::String(s)) => {
            if !has_marker(s) {
                s.push_str(suffix);
            }
            true
        }
        Some(Value::Array(parts)) => {
            for part in parts.iter_mut().rev() {
                if let Some(text) = part
                    .get("text")
                    .and_then(|t| t.as_str())
                    .map(str::to_string)
                {
                    if !has_marker(&text) {
                        part["text"] = Value::String(format!("{text}{suffix}"));
                    }
                    return true;
                }
            }
            parts.push(serde_json::json!({
                "type": "text",
                "text": suffix.trim_start_matches('\n'),
            }));
            true
        }
        _ => false,
    }
}

/// Multimodal-aware character budget estimator for `messages`.
///
/// A single base64 PNG/MP4/WAV attachment serializes to 500 KB–50 MB of JSON
/// text even though Qwen4-VL / Qwen2-Omni tokenizes an image to ~1–2K tokens.
/// Counting raw base64 bytes as prompt text chars would falsely trigger the 45%
/// ReFold high-watermark on turn 1.
pub fn estimate_messages_prompt_chars(messages: &[Value]) -> usize {
    messages.iter().map(estimate_json_chars).sum::<usize>() + 2
}

/// Deterministic short hash of the normalized `system` messages in a request.
/// `None` means "no system prompt" and matches legacy rows whose column is NULL.
///
/// Personas are stable only if volatile scaffolding is removed first: the
/// harness embeds `<env>Today's date: …</env>`, clocks and cwd into the system
/// prompt, which would otherwise isolate a new session on every single run.
pub fn system_prompt_hash(messages: &[Value]) -> Option<String> {
    fn text_of(content: &Value) -> String {
        match content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }
    let mut parts: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .filter_map(|m| m.get("content"))
        .map(text_of)
        .map(|s| scrub_volatile_prompt(&s))
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return None;
    }
    parts.sort();
    let digest = Sha256::digest(parts.join("\n").as_bytes());
    Some(hex::encode(&digest[..16]))
}

/// Strip the harness scaffolding that changes on every run: `<env>…</env>`
/// blocks, ISO dates, clock times. The result is whitespace-normalized and
/// truncated to the persona-bearing prefix (512 chars per system message) so a
/// volatile tail cannot fork the session.
fn scrub_volatile_prompt(text: &str) -> String {
    let mut without_env = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<env>") {
        without_env.push_str(&rest[..start]);
        match rest[start..].find("</env>") {
            Some(end) => rest = &rest[start + end + "</env>".len()..],
            None => {
                rest = "";
                break;
            }
        }
    }
    without_env.push_str(rest);

    let chars: Vec<char> = without_env.chars().collect();
    let mut out = String::with_capacity(without_env.len());
    let mut pending_space = false;
    let mut i = 0usize;
    while i < chars.len() {
        let iso_date = i + 10 <= chars.len()
            && chars[i..i + 4].iter().all(|c| c.is_ascii_digit())
            && chars[i + 4] == '-'
            && chars[i + 5..i + 7].iter().all(|c| c.is_ascii_digit())
            && chars[i + 7] == '-'
            && chars[i + 8..i + 10].iter().all(|c| c.is_ascii_digit());
        if iso_date {
            push_sep(&mut out, &mut pending_space);
            out.push_str("<date>");
            i += 10;
            continue;
        }
        let clock = i + 5 <= chars.len()
            && chars[i..i + 2].iter().all(|c| c.is_ascii_digit())
            && chars[i + 2] == ':'
            && chars[i + 3..i + 5].iter().all(|c| c.is_ascii_digit());
        if clock {
            push_sep(&mut out, &mut pending_space);
            out.push_str("<time>");
            i += 5;
            continue;
        }
        let ch = chars[i];
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
        } else {
            push_sep(&mut out, &mut pending_space);
            out.push(ch);
        }
        i += 1;
    }
    out.chars().take(512).collect()
}

fn push_sep(out: &mut String, pending_space: &mut bool) {
    if *pending_space {
        out.push(' ');
        *pending_space = false;
    }
}

/// On 8K–16K models, non-pinned recall/alerts must not eat ~40% of the window.
fn small_window_tail_budget(max_ctx_tokens: usize) -> Option<usize> {
    (max_ctx_tokens > 0 && max_ctx_tokens <= 24_576)
        .then(|| (max_ctx_tokens / 10).saturating_mul(3).max(240))
}

fn cap_tail_notes(notes: &mut Vec<String>, budget: usize) -> usize {
    let mut used = 0usize;
    notes.retain(|note| {
        // Truth-ledger facts are authoritative context; dropping them changes
        // what the model believes, so they are never charged or evicted.
        if is_truth_ledger_note(note) {
            return true;
        }
        let chars = note.chars().count();
        if used.saturating_add(chars) <= budget {
            used += chars;
            true
        } else {
            false
        }
    });
    used
}

fn is_truth_ledger_note(note: &str) -> bool {
    note.contains("[truth_ledger") || note.contains("Authoritative truth_ledger:")
}

/// Both tail surfaces share one small-window budget: recall hints and step
/// notes compete for the same 10% of an 8K–24K context, not 10% each.
fn cap_all_tail_notes(user: &mut Vec<String>, step: &mut Vec<String>, budget: Option<usize>) {
    let Some(budget) = budget else {
        return;
    };
    let used = cap_tail_notes(user, budget);
    cap_tail_notes(step, budget.saturating_sub(used));
}

fn estimate_json_chars(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(b) => {
            if *b {
                4
            } else {
                5
            }
        }
        Value::Number(n) => n.to_string().len(),
        Value::String(s) => {
            let head = &s.as_bytes()[..s.len().min(96)];
            if head.starts_with(b"data:") && head.windows(8).any(|w| w == b";base64,") {
                crate::media::estimate_data_url_vision_tokens(s).saturating_mul(3)
            } else {
                s.len() + 2
            }
        }
        Value::Array(items) => items.iter().map(estimate_json_chars).sum::<usize>() + 2,
        Value::Object(map) => {
            let looks_like_media = map.contains_key("format")
                || map
                    .get("type")
                    .and_then(|v| v.as_str())
                    .is_some_and(|t| matches!(t, "input_audio" | "image" | "video" | "audio"));
            let mut sum = 2usize;
            for (k, v) in map {
                sum += k.len() + 4;
                if looks_like_media && k == "data" {
                    if let Value::String(raw) = v {
                        if raw.len() > 4_096 && !raw.contains(' ') {
                            sum += 4_800;
                            continue;
                        }
                    }
                }
                sum += estimate_json_chars(v);
            }
            sum
        }
    }
}

/// Longest-prefix matcher over `projects.root_path` so sessions touching files
/// inside a nested workspace folder (e.g. `.../sfoltire/assets/demo1`) bind to
/// that KB automatically without manual headers.
pub fn match_workspace_project(
    messages: &[Value],
    roots: &[(String, String)],
    fallback: &str,
) -> Option<String> {
    if roots.is_empty() {
        return None;
    }
    let mut candidates: Vec<String> = Vec::new();
    for msg in messages.iter().rev().take(12) {
        if let Some(calls) = msg.get("tool_calls").and_then(|c| c.as_array()) {
            for call in calls.iter().rev() {
                let args = match call.pointer("/function/arguments") {
                    Some(Value::String(raw)) => serde_json::from_str::<Value>(raw).ok(),
                    Some(v @ Value::Object(_)) => Some(v.clone()),
                    _ => None,
                };
                let Some(obj) = args.as_ref().and_then(|v| v.as_object()) else {
                    continue;
                };
                for key in ["path", "file_path", "file", "filename", "cwd", "workdir"] {
                    if let Some(p) = obj.get(key).and_then(|v| v.as_str()) {
                        let trimmed = p.trim();
                        if trimmed.starts_with('/')
                            || (trimmed.len() > 2 && trimmed.as_bytes()[1] == b':')
                        {
                            candidates.push(trimmed.to_string());
                        }
                    }
                }
                if let Some(cmd) = obj.get("command").and_then(|v| v.as_str()) {
                    for tok in cmd.split_whitespace().take(16) {
                        let t = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | ';' | ')'));
                        if (t.starts_with('/') || (t.len() > 2 && t.as_bytes()[1] == b':'))
                            && t.len() > 3
                        {
                            candidates.push(t.to_string());
                        }
                    }
                }
            }
        }
    }
    for cand in &candidates {
        for (project, root) in roots {
            let clean_root = root.trim_end_matches(['/', '\\']);
            if clean_root.is_empty() {
                continue;
            }
            if cand == clean_root
                || cand.starts_with(&format!("{clean_root}/"))
                || cand.starts_with(&format!("{clean_root}\\"))
            {
                if project != fallback {
                    return Some(project.clone());
                }
                return None;
            }
        }
    }
    None
}

struct VisualSlot {
    mi: usize,
    pi: usize,
    mime: String,
    width: u32,
    height: u32,
    vision_tokens: usize,
    sha256_bytes: Vec<u8>,
    sha256_hex: String,
    mem_id: String,
    commit_key: String,
    caption: String,
}

fn neighbor_visual_caption(parts: &[Value], pi: usize) -> String {
    if pi > 0 {
        if let Some(t) = parts[pi - 1].get("text").and_then(Value::as_str) {
            let trimmed = t.trim();
            if !trimmed.is_empty() && !trimmed.starts_with("[folded:") {
                return sfoltire_core::truncate_chars(trimmed, 200).to_string();
            }
        }
    }
    String::new()
}

fn fold_historical_visual_parts(
    messages: &mut [Value],
    project: &str,
    session: Option<&Session>,
    keep_recent_visuals: usize,
    cfg: &RefoldConfig,
    last_real_user_idx: Option<usize>,
) -> (usize, Vec<FoldedRecord>, Vec<NewMemoryBlock>, Vec<String>) {
    if keep_recent_visuals == 0 {
        return (0, Vec::new(), Vec::new(), Vec::new());
    }
    use sha2::{Digest, Sha256};

    let committed_mem_ids: HashSet<String> = session
        .map(|s| s.folded_mem_ids.iter().cloned().collect())
        .unwrap_or_default();

    let mut slots: Vec<VisualSlot> = Vec::new();
    let mut occ_counts: HashMap<String, usize> = HashMap::new();
    for (mi, msg) in messages.iter().enumerate() {
        if msg.get("role").and_then(|r| r.as_str()) == Some("system") {
            continue;
        }
        let Some(parts) = msg.get("content").and_then(|c| c.as_array()) else {
            continue;
        };
        for (pi, part) in parts.iter().enumerate() {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let Some(url) = part.pointer("/image_url/url").and_then(Value::as_str) else {
                continue;
            };
            if !url.starts_with("data:image/") {
                continue;
            }
            let info = crate::media::inspect_data_url_image(url);
            let (width, height, mime) = match info {
                Some(i) => (i.width, i.height, i.mime.to_string()),
                None => (0, 0, "image/*".to_string()),
            };
            let vision_tokens = if width > 0 && height > 0 {
                crate::media::estimate_qwen_vision_tokens(width, height)
            } else {
                crate::media::estimate_data_url_vision_tokens(url)
            };
            let digest = Sha256::digest(url.as_bytes());
            let sha256_bytes = digest.to_vec();
            let sha256_hex = hex::encode(&sha256_bytes);
            let mem_id = sfoltire_core::FoldedBlock::mem_id_for_salted(
                &format!("media:{sha256_hex}"),
                project,
            );
            let occ = *occ_counts.get(&mem_id).unwrap_or(&0);
            occ_counts.insert(mem_id.clone(), occ + 1);
            let commit_key = sfoltire_core::refold::committed_occurrence_key(&mem_id, occ);
            slots.push(VisualSlot {
                mi,
                pi,
                mime,
                width,
                height,
                vision_tokens,
                sha256_bytes,
                sha256_hex,
                mem_id,
                commit_key,
                caption: neighbor_visual_caption(parts, pi),
            });
        }
    }

    if slots.is_empty() {
        return (0, Vec::new(), Vec::new(), Vec::new());
    }

    let eligible_indices: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter(|(_, s)| last_real_user_idx.is_none_or(|lu| s.mi != lu))
        .map(|(i, _)| i)
        .collect();
    let protected_tail: HashSet<usize> = eligible_indices
        .iter()
        .rev()
        .take(keep_recent_visuals)
        .copied()
        .collect();

    let total_visual_tokens: usize = slots.iter().map(|s| s.vision_tokens).sum();
    let visual_ceiling = if cfg.max_ctx_tokens > 0 {
        (cfg.max_ctx_tokens / 6).max(3_600)
    } else {
        6_000
    };
    let est_prompt_tokens = estimate_messages_prompt_chars(messages) / 3;
    let watermark_hit = cfg.max_ctx_tokens > 0
        && cfg.activate_pct > 0.0
        && (est_prompt_tokens as f32) >= (cfg.max_ctx_tokens as f32) * cfg.activate_pct;
    let fold_epoch_open = eligible_indices.len() > keep_recent_visuals
        && (total_visual_tokens > visual_ceiling
            || eligible_indices.len() >= keep_recent_visuals + cfg.stride.max(2)
            || watermark_hit);

    let mut saved_total = 0usize;
    let mut records = Vec::new();
    let mut new_blocks = Vec::new();
    let mut newly_committed = Vec::new();

    for (idx, slot) in slots.iter().enumerate() {
        if last_real_user_idx == Some(slot.mi) {
            continue;
        }
        let already_committed = committed_mem_ids.contains(&slot.commit_key);
        if !already_committed && (!fold_epoch_open || protected_tail.contains(&idx)) {
            continue;
        }
        let dims_label = if slot.width > 0 && slot.height > 0 {
            format!("{}x{}", slot.width, slot.height)
        } else {
            "unknown".to_string()
        };
        let stub = format!(
            "[folded:image {} {} (~{} vision tok) sha256={} -> {}]",
            slot.mime,
            dims_label,
            slot.vision_tokens,
            &slot.sha256_hex[..12],
            slot.mem_id
        );
        if let Some(parts) = messages
            .get_mut(slot.mi)
            .and_then(|m| m.get_mut("content"))
            .and_then(|c| c.as_array_mut())
        {
            if let Some(part) = parts.get_mut(slot.pi) {
                *part = serde_json::json!({
                    "type": "text",
                    "text": stub,
                });
            }
        }
        let orig_equiv_chars = slot.vision_tokens.saturating_mul(3);
        let saved = orig_equiv_chars.saturating_sub(stub.len());
        saved_total += saved;

        let reason = if already_committed {
            "FoldedMonotonic"
        } else {
            "FoldedHistory"
        };
        records.push(FoldedRecord {
            mem_id: slot.mem_id.clone(),
            kind: "media".to_string(),
            path: format!("media/{}", slot.mime),
            symbol: dims_label.clone(),
            line_start: 0,
            line_end: 0,
            reason: reason.to_string(),
            original_chars: orig_equiv_chars,
            saved_chars: saved,
        });

        if !already_committed && !newly_committed.contains(&slot.commit_key) {
            newly_committed.push(slot.commit_key.clone());
            let meta_raw = if slot.caption.is_empty() {
                format!(
                    "media attachment {} ({}, ~{} vision tokens, sha256={})",
                    slot.mime, dims_label, slot.vision_tokens, slot.sha256_hex
                )
            } else {
                format!(
                    "media attachment {} ({}, ~{} vision tokens, sha256={})\ncontext: {}",
                    slot.mime, dims_label, slot.vision_tokens, slot.sha256_hex, slot.caption
                )
            };
            new_blocks.push(NewMemoryBlock {
                mem_id: slot.mem_id.clone(),
                project: project.to_string(),
                source_kind: "folded".to_string(),
                path: format!("media/{}", slot.mime),
                symbol: dims_label,
                line_start: 0,
                line_end: 0,
                raw_content: meta_raw,
                folded_summary: format!(
                    "{} {} (~{} vision tok)",
                    slot.mime,
                    if slot.width > 0 {
                        format!("{}x{}", slot.width, slot.height)
                    } else {
                        "image".to_string()
                    },
                    slot.vision_tokens
                ),
                content_sha256: slot.sha256_bytes.clone(),
                embedding: None,
                priority: 0.25,
                session_id: session.map(|s| s.id),
            });
        }
    }

    (saved_total, records, new_blocks, newly_committed)
}

fn raw_mem_ids_from_committed(committed: &HashSet<String>, extra: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for key in committed.iter().chain(extra.iter()) {
        let raw = key.split('#').next().unwrap_or(key).trim();
        if raw.starts_with("mem:") && seen.insert(raw.to_string()) {
            out.push(raw.to_string());
        }
    }
    out
}

/// Extract `(path, written_code_or_patch)` from the most recent assistant
/// `write`/`edit`/`create`/`patch` tool calls right before trailing `tool`
/// outputs so deterministic syntax & identifier-drift checks can flag errors early.
fn latest_edit_payloads(messages: &[Value]) -> Vec<(Option<String>, String)> {
    let Some(last_assistant) = messages
        .iter()
        .rev()
        .skip_while(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"))
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
    else {
        return Vec::new();
    };
    let Some(calls) = last_assistant.get("tool_calls").and_then(|c| c.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for call in calls {
        let name = call
            .pointer("/function/name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !["write", "edit", "create", "patch", "replace", "save"]
            .iter()
            .any(|k| name.contains(k))
        {
            continue;
        }
        let args = match call.pointer("/function/arguments") {
            Some(Value::String(raw)) => serde_json::from_str::<Value>(raw).ok(),
            Some(v @ Value::Object(_)) => Some(v.clone()),
            _ => None,
        };
        let Some(map) = args.as_ref().and_then(|v| v.as_object()) else {
            continue;
        };
        let path = ["path", "file_path", "file", "filename"]
            .iter()
            .find_map(|k| map.get(*k).and_then(|v| v.as_str()))
            .map(str::to_string);
        for field in ["content", "newText", "new_text", "new_str", "code", "text"] {
            if let Some(payload) = map.get(field).and_then(|v| v.as_str()) {
                if !payload.trim().is_empty() && !payload.starts_with("[folded:") {
                    out.push((path.clone(), payload.to_string()));
                }
            }
        }
    }
    out
}

/// Merge newly folded records into an existing user turn's `folded_blocks`,
/// deduplicating by `mem_id` so multi-step tool loops never bloat or double-count.
pub fn merge_folded_records(existing: Option<&Value>, incoming: &[FoldedRecord]) -> Option<Value> {
    if incoming.is_empty() {
        return existing.cloned();
    }
    let mut merged: Vec<FoldedRecord> = existing
        .and_then(|v| serde_json::from_value::<Vec<FoldedRecord>>(v.clone()).ok())
        .unwrap_or_default();
    let mut idx_by_id: HashMap<String, usize> = merged
        .iter()
        .enumerate()
        .map(|(i, rec)| (rec.mem_id.clone(), i))
        .collect();
    for rec in incoming {
        if let Some(&pos) = idx_by_id.get(&rec.mem_id) {
            let cur = &mut merged[pos];
            cur.saved_chars = cur.saved_chars.max(rec.saved_chars);
            cur.original_chars = cur.original_chars.max(rec.original_chars);
            if cur.path.is_empty() && !rec.path.is_empty() {
                cur.path = rec.path.clone();
            }
        } else {
            idx_by_id.insert(rec.mem_id.clone(), merged.len());
            merged.push(rec.clone());
        }
    }
    serde_json::to_value(merged).ok()
}

/// Returns true when `name` refers to `recall_memory` or one of its namespaced
/// MCP variants (`mcp__sfoltire__recall_memory`, `sfoltire_recall_memory`,
/// `sfoltire-recall-memory`, `sfoltire.recall_memory`, etc.). Generic wrappers
/// like `codemode` intentionally return `false`.
pub(crate) fn is_recall_memory_tool_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "recall_memory" || lower == "recall-memory" {
        return true;
    }
    for sep in ["__", "_", "-", ".", "/", ":"] {
        if lower.ends_with(&format!("{sep}recall_memory"))
            || lower.ends_with(&format!("{sep}recall-memory"))
        {
            return true;
        }
    }
    false
}

/// Calibrate Rama B session semantic recall over distinct collapsed `block_id`
/// matches (`max-chunk` already collapsed per block by SQL).
///
/// Thresholds by `EmbedModelFamily`:
/// * `InstructQueryOnly`: `0.46` with `n >= 4` + `sim >= median + 0.06`, else `0.48` (`n < 4`).
/// * `NomicAsymmetric` / `E5Asymmetric`: `0.52` with `n >= 4` + `sim >= median + 0.06`, else `0.54` (`n < 4`).
/// * `Symmetric`: `0.58`.
/// * Explicit `override_min_sim` (`SFOLTIRE_SEMANTIC_RECALL_MIN_SIM`): overrides the family gate directly.
pub(crate) fn filter_session_semantic_matches(
    candidates: Vec<store::SessionSemanticMatch>,
    family: crate::embed::EmbedModelFamily,
    override_min_sim: Option<f64>,
    limit: usize,
) -> Vec<store::SessionSemanticMatch> {
    let session_blocks = candidates.len();
    if session_blocks == 0 || limit == 0 {
        tracing::debug!(
            session_blocks,
            top1 = 0.0f64,
            median = 0.0f64,
            min_floor = override_min_sim.unwrap_or(0.0),
            accepted = 0usize,
            family = family.as_str(),
            "session semantic recall gate evaluated"
        );
        return Vec::new();
    }

    let mut sims: Vec<f64> = candidates.iter().map(|c| c.sim).collect();
    sims.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if session_blocks % 2 == 1 {
        sims[session_blocks / 2]
    } else {
        (sims[session_blocks / 2 - 1] + sims[session_blocks / 2]) / 2.0
    };
    let top1 = candidates[0].sim;

    let (min_floor, require_margin) = if let Some(ov) = override_min_sim.filter(|v| v.is_finite()) {
        (ov.clamp(0.0, 1.0), false)
    } else {
        match family {
            crate::embed::EmbedModelFamily::InstructQueryOnly => {
                if session_blocks >= 4 {
                    (0.46, true)
                } else {
                    (0.48, false)
                }
            }
            crate::embed::EmbedModelFamily::NomicAsymmetric
            | crate::embed::EmbedModelFamily::E5Asymmetric => {
                if session_blocks >= 4 {
                    (0.52, true)
                } else {
                    (0.54, false)
                }
            }
            crate::embed::EmbedModelFamily::Symmetric => (0.58, false),
        }
    };

    const RELATIVE_MARGIN: f64 = 0.06;
    let accepted: Vec<store::SessionSemanticMatch> = candidates
        .into_iter()
        .filter(|c| c.sim >= min_floor && (!require_margin || c.sim >= median + RELATIVE_MARGIN))
        .take(limit)
        .collect();

    tracing::debug!(
        session_blocks,
        top1,
        median,
        min_floor,
        accepted = accepted.len(),
        family = family.as_str(),
        "session semantic recall gate evaluated"
    );
    accepted
}

fn body_has_recall_tool(body: &Value) -> bool {
    let Some(tools) = body.get("tools").and_then(|t| t.as_array()) else {
        return false;
    };
    tools.iter().any(|tool| {
        let name = tool
            .pointer("/function/name")
            .and_then(|v| v.as_str())
            .or_else(|| tool.get("name").and_then(|v| v.as_str()))
            .unwrap_or("");
        name.contains("recall_memory")
    })
}

fn compute_occurrence_keys(
    inputs: &[RefoldInput],
    cfg: &sfoltire_core::refold::RefoldConfig,
) -> Vec<Option<String>> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(inputs.len());
    for inp in inputs {
        if inp.content.starts_with("[folded:") {
            out.push(None);
            continue;
        }
        let budget = inp.kind.inline_budget(cfg);
        let admission_eligible = cfg.admission_crush_chars > 0
            && inp.content.len() > cfg.admission_crush_chars
            && (inp.kind == BlockKind::Bash
                || (inp.kind == BlockKind::Tool && inp.content.trim_start().starts_with('[')));
        if !admission_eligible && inp.content.len() <= budget {
            out.push(None);
            continue;
        }
        let canonical = sfoltire_core::canonical::canonicalize_terminal(&inp.content);
        let mem_id = sfoltire_core::FoldedBlock::mem_id_for_salted(&canonical, &cfg.salt);
        let occ = *counts.get(&mem_id).unwrap_or(&0);
        counts.insert(mem_id.clone(), occ + 1);
        out.push(Some(sfoltire_core::refold::committed_occurrence_key(
            &mem_id, occ,
        )));
    }
    out
}

fn is_cjk_char(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF)
}

fn is_query_stopword(term: &str) -> bool {
    matches!(
        term,
        // English high-frequency functional stopwords (>= 3 chars)
        "the" | "and" | "for" | "are" | "but" | "not" | "you" | "all" | "can" | "had"
            | "her" | "was" | "one" | "our" | "out" | "has" | "his" | "how" | "its"
            | "may" | "now" | "see" | "she" | "two" | "way" | "who" | "did" | "him"
            | "old" | "too" | "any" | "been" | "from" | "have" | "into" | "more"
            | "most" | "much" | "must" | "only" | "over" | "said" | "same" | "some"
            | "such" | "than" | "that" | "them" | "then" | "they" | "this" | "very"
            | "what" | "when" | "will" | "with" | "does" | "were" | "your" | "about"
            | "after" | "again" | "being" | "could" | "every" | "first" | "other"
            | "shall" | "since" | "still" | "their" | "there" | "these" | "thing"
            | "think" | "those" | "under" | "where" | "which" | "while" | "would"
            | "should" | "through" | "between" | "because" | "before" | "during"
            | "without"
            // Spanish high-frequency functional stopwords (>= 3 chars)
            | "que" | "los" | "las" | "del" | "por" | "con" | "una" | "uno" | "unos"
            | "unas" | "para" | "como" | "cómo" | "pero" | "más" | "mas" | "este"
            | "esta" | "está" | "esto" | "estos" | "estas" | "ese" | "esa" | "eso"
            | "esos" | "esas" | "son" | "fue" | "era" | "ser" | "hay" | "sin"
            | "sobre" | "entre" | "desde" | "hasta" | "donde" | "dónde" | "cuando"
            | "cuándo" | "quien" | "quién" | "cual" | "cuál" | "cuales" | "cuáles"
            | "todo" | "toda" | "todos" | "todas" | "otro" | "otra" | "otros"
            | "otras" | "muy" | "también" | "tambien" | "porque" | "solo" | "sólo"
            | "tiene" | "tienen" | "hacer" | "puede" | "pueden" | "había" | "habia"
            | "están" | "estan"
    )
}

fn extract_raw_query_terms_utf8(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for part in query.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let low = part.trim().to_lowercase();
        if low.is_empty() {
            continue;
        }
        let has_cjk = low.chars().any(is_cjk_char);
        if has_cjk {
            let chars: Vec<char> = low.chars().filter(|c| is_cjk_char(*c)).collect();
            if chars.len() >= 2 {
                for win in chars.windows(2) {
                    let bg: String = win.iter().collect();
                    if seen.insert(bg.clone()) {
                        out.push(bg);
                    }
                }
            } else if seen.insert(low.clone()) {
                out.push(low);
            }
        } else if low.chars().count() >= 3 && seen.insert(low.clone()) {
            out.push(low);
        }
    }
    out
}

/// Extract significant query terms with EN/ES stopwords removed (no fallback).
/// Used by disjunctive FTS fallback to require `>= 3` content-bearing terms.
pub(crate) fn extract_query_terms_filtered(query: &str) -> Vec<String> {
    extract_raw_query_terms_utf8(query)
        .into_iter()
        .filter(|t| !is_query_stopword(t))
        .collect()
}

fn extract_query_terms_utf8(query: &str) -> Vec<String> {
    let raw = extract_raw_query_terms_utf8(query);
    let filtered: Vec<String> = raw
        .iter()
        .filter(|t| !is_query_stopword(t))
        .cloned()
        .collect();
    if filtered.is_empty() {
        raw
    } else {
        filtered
    }
}

#[cfg(test)]
pub(crate) fn extract_relevant_snippet(raw: &str, query: &str, max_chars: usize) -> String {
    extract_relevant_snippet_with_span(raw, query, max_chars, None)
}

/// Extract a query- and span-aware snippet from `raw` within `max_chars`.
///
/// When `preferred_span` (`Some((line_start_1based, line_end_1based))` relative
/// to `raw`) is provided from a winning vector sub-chunk, those lines (and their
/// `±1` neighbours when budget permits) are reserved FIRST so non-literal vector
/// hits (`fts_score == 0`) still surface the exact needle paragraph instead of
/// falling back to the head of the file.
pub(crate) fn extract_relevant_snippet_with_span(
    raw: &str,
    query: &str,
    max_chars: usize,
    preferred_span: Option<(usize, usize)>,
) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let tokens = extract_query_terms_utf8(query);
    let lines: Vec<&str> = raw.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let lowered: Vec<String> = lines.iter().map(|l| l.to_lowercase()).collect();
    let df: Vec<usize> = tokens
        .iter()
        .map(|tok| lowered.iter().filter(|l| l.contains(tok.as_str())).count())
        .collect();

    let mut scored: Vec<(f64, usize)> = Vec::new();
    for (idx, low) in lowered.iter().enumerate() {
        let mut score = 0.0f64;
        for (ti, tok) in tokens.iter().enumerate() {
            if low.contains(tok.as_str()) {
                score += 10.0 / (1.0 + (df[ti] as f64) * 0.25);
            }
        }
        if sfoltire_core::is_error_signal_line(low.trim_start()) {
            score += 6.0;
        } else {
            let lt = low.trim_start();
            if lt.starts_with("pub fn ")
                || lt.starts_with("fn ")
                || lt.starts_with("def ")
                || lt.starts_with("class ")
                || lt.starts_with("struct ")
            {
                score += 1.2;
            }
        }
        if score > 0.0 {
            scored.push((score, idx));
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    if scored.is_empty() && preferred_span.is_none() {
        return sfoltire_core::truncate_chars(raw.trim(), max_chars).to_string();
    }

    // Reserve budget for the winning sub-chunk span FIRST (if present), then
    // highest-scoring lexical centers, so noisy early lines never crowd out a
    // deep needle or FATAL line when `max_chars` is tight.
    let mut selected_lines: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut used_chars = 0usize;

    let try_insert_line = |k: usize,
                           force_if_empty: bool,
                           selected: &mut std::collections::BTreeSet<usize>,
                           used: &mut usize|
     -> bool {
        if k >= lines.len() || selected.contains(&k) {
            return false;
        }
        let line = lines[k].trim_end();
        if line.trim().is_empty() {
            return false;
        }
        let flen = format!("L{}: {}", k + 1, line).chars().count() + 1;
        if (!selected.is_empty() || !force_if_empty) && *used + flen > max_chars {
            return false;
        }
        selected.insert(k);
        *used += flen;
        true
    };

    if let Some((win_start, win_end)) = preferred_span {
        let s0 = win_start
            .saturating_sub(1)
            .min(lines.len().saturating_sub(1));
        let e0 = win_end
            .saturating_sub(1)
            .min(lines.len().saturating_sub(1))
            .max(s0);
        for k in s0..=e0 {
            try_insert_line(k, true, &mut selected_lines, &mut used_chars);
        }
        if s0 > 0 {
            try_insert_line(s0 - 1, false, &mut selected_lines, &mut used_chars);
        }
        if e0 + 1 < lines.len() {
            try_insert_line(e0 + 1, false, &mut selected_lines, &mut used_chars);
        }
    }

    if !lines[0].trim().is_empty() && lines[0].chars().count() <= 120 {
        let h_len = format!("L1: {}", lines[0].trim_end()).chars().count();
        if h_len + 1 < max_chars / 3 {
            try_insert_line(0, false, &mut selected_lines, &mut used_chars);
        }
    }

    for &(_, idx) in scored.iter().take(5) {
        if used_chars >= max_chars {
            break;
        }
        // Add the exact hit line first, then its immediate +/-1 context lines.
        let offsets = [0isize, -1, 1, -2, 2];
        for off in offsets {
            let k_isize = idx as isize + off;
            if k_isize < 0 || k_isize >= lines.len() as isize {
                continue;
            }
            try_insert_line(k_isize as usize, true, &mut selected_lines, &mut used_chars);
        }
    }

    if selected_lines.is_empty() {
        return sfoltire_core::truncate_chars(raw.trim(), max_chars).to_string();
    }

    let mut out = String::new();
    let mut out_chars = 0usize;
    for idx in selected_lines {
        let line = lines[idx].trim_end();
        if line.trim().is_empty() {
            continue;
        }
        let formatted = format!("L{}: {}", idx + 1, line);
        let fchars = formatted.chars().count();
        if !out.is_empty() && out_chars + fchars + 1 > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
            out_chars += 1;
        }
        let slice = sfoltire_core::truncate_chars(&formatted, max_chars.saturating_sub(out_chars));
        out.push_str(slice);
        out_chars += slice.chars().count();
        if out_chars >= max_chars {
            break;
        }
    }
    out
}

async fn fetch_upstream_max_ctx(gw: &Gateway) -> Option<usize> {
    let timeout = Duration::from_millis(1500);
    // 1. TabbyAPI `/v1/model` -> `parameters.max_seq_len`
    if let Ok(resp) = gw
        .http
        .get(format!("{}/model", gw.config().upstream_url))
        .timeout(timeout)
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                if let Some(ctx) = extract_runtime_ctx_from_json(&val) {
                    return Some(ctx);
                }
            }
        }
    }
    // 2. llama.cpp `/props` -> `default_generation_settings.n_ctx`
    if let Ok(resp) = gw
        .http
        .get(format!("{}/props", gw.config().upstream_root()))
        .timeout(timeout)
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                if let Some(ctx) = extract_runtime_ctx_from_json(&val) {
                    return Some(ctx);
                }
            }
        }
    }
    // 3. LM Studio `/api/v0/models` (`loaded_context_length`). Ollama's OpenAI
    //    facade never reports the runtime window, so `/api/ps` is handled after
    //    the `/v1/models` scan below.
    if let Ok(resp) = gw
        .http
        .get(format!("{}/api/v0/models", gw.config().upstream_root()))
        .timeout(timeout)
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                for arr_key in ["data", "models"] {
                    if let Some(arr) = val.get(arr_key).and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(ctx) = extract_runtime_ctx_from_json(item) {
                                return Some(ctx);
                            }
                        }
                    }
                }
            }
        }
    }
    // 4. OpenAI-compatible / vLLM / Tabby `/v1/models` — scan all entries for a loaded runtime ctx
    //    before ever falling back to `meta.n_ctx_train` (which can be 1M on unloaded models).
    let mut model_name: Option<String> = None;
    let mut train_fallback: Option<usize> = None;
    if let Ok(resp) = gw
        .http
        .get(format!("{}/models", gw.config().upstream_url))
        .timeout(timeout)
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<Value>().await {
                if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
                    for entry in arr {
                        if model_name.is_none() {
                            model_name = entry
                                .get("id")
                                .and_then(|v| v.as_str())
                                .or_else(|| entry.get("model").and_then(|v| v.as_str()))
                                .map(str::to_string);
                        }
                        if let Some(ctx) = extract_runtime_ctx_from_json(entry) {
                            return Some(ctx);
                        }
                        if train_fallback.is_none() {
                            train_fallback = entry
                                .pointer("/meta/n_ctx_train")
                                .and_then(|c| c.as_u64())
                                .filter(|n| *n > 0)
                                .map(|n| n as usize);
                        }
                    }
                }
            }
        }
    }
    // 5. Ollama `/api/ps` — loaded runtime window (`context_length`). Only runs
    //    when `/v1/models` above did not expose a max_context/n_ctx and no
    //    explicit override is configured (`upstream_max_ctx` returns early).
    let active_model = gw
        .upstream_model_cache
        .lock()
        .ok()
        .and_then(|guard| guard.as_ref().and_then(|(_, model)| model.clone()));
    if let Some(ctx) = fetch_ollama_ps_context(
        &gw.http,
        &gw.config().upstream_root(),
        active_model.as_deref(),
    )
    .await
    {
        return Some(ctx);
    }
    // 6. Ollama `/api/show`
    if let Some(name) = model_name {
        if let Ok(resp) = gw
            .http
            .post(format!("{}/api/show", gw.config().upstream_root()))
            .json(&serde_json::json!({ "name": name }))
            .timeout(timeout)
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(ctx) = extract_runtime_ctx_from_json(&val) {
                        return Some(ctx);
                    }
                    if let Some(info) = val.get("model_info").and_then(|v| v.as_object()) {
                        for (k, v) in info {
                            if k.ends_with(".context_length") {
                                if let Some(n) = v.as_u64().filter(|n| *n > 0) {
                                    return Some(n as usize);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    train_fallback
}

fn ollama_loaded_model_name(entry: &Value) -> Option<&str> {
    entry
        .get("name")
        .or_else(|| entry.get("model"))
        .or_else(|| entry.get("id"))
        .and_then(Value::as_str)
}

/// Cache lifetime for one upstream context-window probe result: a detected
/// window lives the full `UPSTREAM_CTX_TTL`; a missed probe (`None`) only the
/// short negative TTL, so a cold-starting Ollama model is picked up quickly.
fn upstream_ctx_cache_ttl(value: &Option<usize>) -> Duration {
    if value.is_some() {
        UPSTREAM_CTX_TTL
    } else {
        UPSTREAM_CTX_NEGATIVE_TTL
    }
}

/// Read the runtime context window from Ollama's native `GET /api/ps`.
///
/// `/v1/models` on `:11434/v1` does not expose a window, so without this the
/// gateway assumes 131K (watermark ~59K) and Ollama returns HTTP 400 long
/// before ReFold fires. Prefer the active/loaded chat model and ignore loaded
/// embedding models when it is not the active one.
async fn fetch_ollama_ps_context(
    http: &reqwest::Client,
    origin: &str,
    active_model: Option<&str>,
) -> Option<usize> {
    let resp = http
        .get(format!("{origin}/api/ps"))
        .timeout(Duration::from_millis(1500))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val = resp.json::<Value>().await.ok()?;
    let models = val
        .get("models")
        .or_else(|| val.get("data"))
        .and_then(Value::as_array)?;
    let entry_name = ollama_loaded_model_name;
    let matches_active = |entry: &Value| {
        let Some(active) = active_model else {
            return false;
        };
        entry_name(entry).is_some_and(|name| {
            name.eq_ignore_ascii_case(active)
                || name.starts_with(active)
                || active.starts_with(name)
        })
    };
    if let Some(ctx) = models
        .iter()
        .find(|entry| matches_active(entry))
        .and_then(extract_runtime_ctx_from_json)
    {
        return Some(ctx);
    }
    models
        .iter()
        .filter(|entry| {
            entry_name(entry).is_none_or(|name| !crate::embed::looks_like_embedding_model(name))
        })
        .find_map(extract_runtime_ctx_from_json)
}

fn extract_runtime_ctx_from_json(val: &Value) -> Option<usize> {
    let candidates = [
        val.pointer("/parameters/max_seq_len"),
        val.pointer("/default_generation_settings/n_ctx"),
        val.get("loaded_context_length"),
        val.get("max_seq_len"),
        val.get("n_ctx"),
        val.pointer("/meta/n_ctx"),
        val.get("max_model_len"),
        val.get("context_length"),
    ];
    for c in candidates.into_iter().flatten() {
        if let Some(n) = c.as_u64().filter(|n| *n > 0) {
            return Some(n as usize);
        }
    }
    None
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

    let mut original_text = message
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or_default()
        .to_string();
    if original_text.trim().is_empty() {
        if let Some(arr) = message.get("tool_calls").and_then(|v| v.as_array()) {
            let pairs: Vec<(String, String)> = arr
                .iter()
                .map(|tc| {
                    let name = tc
                        .pointer("/function/name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = match tc.pointer("/function/arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) if !other.is_null() => other.to_string(),
                        _ => String::new(),
                    };
                    (name, args)
                })
                .collect();
            let preview = crate::proxy::sse::format_tool_calls_preview(&pairs);
            if !preview.is_empty() {
                original_text = preview;
            }
        }
    }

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
        let step = haystack[abs..].chars().next().map_or(1, char::len_utf8);
        start = abs + step;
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use sqlx::PgPool;

    use super::{estimate_messages_prompt_chars, Config, Gateway};

    #[tokio::test]
    async fn ollama_ps_reports_loaded_context_and_skips_embedding_models() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/ps"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    {
                        "name": "nomic-embed-text:latest",
                        "model": "nomic-embed-text:latest",
                        "context_length": 2048
                    },
                    {
                        "name": "qwen3.5:4b",
                        "model": "qwen3.5:4b",
                        "context_length": 32768
                    }
                ]
            })))
            .mount(&server)
            .await;

        let http = reqwest::Client::new();
        assert_eq!(
            super::fetch_ollama_ps_context(&http, &server.uri(), Some("qwen3.5:4b")).await,
            Some(32768)
        );
        assert_eq!(
            super::fetch_ollama_ps_context(&http, &server.uri(), None).await,
            Some(32768),
            "without an active model the first non-embedding entry must win"
        );
    }

    #[tokio::test]
    async fn ollama_ps_embedding_only_payload_returns_none_not_2048() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/ps"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    {
                        "name": "nomic-embed-text:latest",
                        "model": "nomic-embed-text:latest",
                        "context_length": 2048
                    }
                ]
            })))
            .mount(&server)
            .await;

        let http = reqwest::Client::new();
        assert_eq!(
            super::fetch_ollama_ps_context(&http, &server.uri(), Some("qwen3.5:4b")).await,
            None,
            "an embedding-only /api/ps must not re-admit nomic-embed-text as the chat window"
        );
        assert_eq!(
            super::fetch_ollama_ps_context(&http, &server.uri(), None).await,
            None
        );
    }

    /// Counting responder so a cache test can tell a re-probe from a cache hit.
    struct CountingProbe {
        hits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        response: wiremock::ResponseTemplate,
    }

    impl wiremock::Respond for CountingProbe {
        fn respond(&self, _req: &wiremock::Request) -> wiremock::ResponseTemplate {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.response.clone()
        }
    }

    fn lazy_pool() -> PgPool {
        sqlx::postgres::PgPoolOptions::new()
            .connect_lazy("postgres://nobody@127.0.0.1:1/nope")
            .expect("lazy pool builds without connecting")
    }

    /// Cold-start pin for `SFOLTIRE_UPSTREAM_MAX_CTX=0` (auto-detect): an
    /// explicit 0 means "probe later", never a hardcoded window. While the
    /// window is unknown (`max_ctx_tokens = 0`, `watermark_tokens = 0`,
    /// `preserve_prefix = false`), turn 1 must be untouched and early CoT
    /// must survive (capped only past the size thresholds), not be stripped.
    #[tokio::test]
    async fn cold_start_unknown_max_ctx_keeps_early_cot_instead_of_stripping() {
        let mut cfg = Config {
            upstream_max_ctx: Some(0),
            ..Config::default()
        };
        // Hermetic unit test: the CoT pruning under audit runs unconditionally,
        // while these guards only append notes via DB/upstream calls.
        cfg.tail_truth = false;
        cfg.contract_guard = false;
        cfg.syntax_alerts = false;
        let gw = Gateway::for_tests(cfg, lazy_pool());
        assert_eq!(
            gw.upstream_max_ctx().await,
            None,
            "explicit 0 must mean auto-detect (probe), never a hardcoded window"
        );

        // Turn 1: no assistant/CoT messages yet -> pruning must be a no-op.
        let mut turn1 = serde_json::json!({ "model": "qwen4", "messages": [
            { "role": "system", "content": "Be concise." },
            { "role": "user", "content": "Turn 1 question" }
        ]});
        let before = turn1.to_string();
        gw.prune_chat_request_session(&mut turn1, "cold-start", None, None)
            .await
            .unwrap();
        assert_eq!(
            turn1.to_string(),
            before,
            "turn 1 with no CoT yet must not be altered while max_ctx is unknown"
        );

        // Early turns with CoT while the window is unknown: the newest CoT
        // must be preserved verbatim (small CoT is under every threshold),
        // never stripped, and the visible answer kept.
        let mut body = serde_json::json!({ "model": "qwen4", "messages": [
            { "role": "system", "content": "Be concise." },
            { "role": "user", "content": "Turn 1 question" },
            {
                "role": "assistant",
                "reasoning_content": "Early CoT while the upstream window is unknown.",
                "content": "First answer"
            },
            { "role": "user", "content": "Turn 2 question" }
        ]});
        gw.prune_chat_request_session(&mut body, "cold-start", None, None)
            .await
            .unwrap();
        let out = body["messages"].as_array().unwrap();
        assert_eq!(
            out[2]["reasoning_content"].as_str(),
            Some("Early CoT while the upstream window is unknown."),
            "early CoT must be preserved while max_ctx is unknown"
        );
        assert_eq!(out[2]["content"].as_str(), Some("First answer"));
    }

    #[tokio::test]
    async fn upstream_ctx_negative_cache_expires_after_short_ttl_while_positive_stays() {
        use wiremock::matchers::{method, path};
        use wiremock::MockServer;
        use wiremock::ResponseTemplate;

        // Deterministic half of the contract: the TTL picked per cache shape.
        assert_eq!(super::upstream_ctx_cache_ttl(&None), Duration::from_secs(3));
        assert_eq!(
            super::upstream_ctx_cache_ttl(&Some(32768)),
            Duration::from_secs(60)
        );

        // Negative cache: a missed probe is re-probed once the 3s TTL lapses.
        let neg_hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let neg_server = MockServer::start().await;
        wiremock::Mock::given(method("GET"))
            .and(path("/v1/model"))
            .respond_with(CountingProbe {
                hits: neg_hits.clone(),
                response: ResponseTemplate::new(404),
            })
            .mount(&neg_server)
            .await;
        let cfg = Config {
            upstream_url: format!("{}/v1", neg_server.uri()),
            ..Config::default()
        };
        let gw = Gateway::for_tests(cfg, lazy_pool());
        assert_eq!(gw.upstream_max_ctx().await, None);
        assert_eq!(neg_hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        tokio::time::sleep(Duration::from_millis(1_000)).await;
        assert_eq!(
            gw.upstream_max_ctx().await,
            None,
            "negative cache must hold under 3s"
        );
        assert_eq!(neg_hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        tokio::time::sleep(Duration::from_millis(2_300)).await;
        assert_eq!(gw.upstream_max_ctx().await, None);
        assert_eq!(
            neg_hits.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the None entry must re-probe after the 3s negative TTL"
        );

        // Positive cache: a detected window survives well past 3s (60s TTL).
        let pos_hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pos_server = MockServer::start().await;
        wiremock::Mock::given(method("GET"))
            .and(path("/v1/model"))
            .respond_with(CountingProbe {
                hits: pos_hits.clone(),
                response: ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "qwen3.5:4b",
                    "parameters": { "max_seq_len": 32768 }
                })),
            })
            .mount(&pos_server)
            .await;
        let cfg = Config {
            upstream_url: format!("{}/v1", pos_server.uri()),
            ..Config::default()
        };
        let gw = Gateway::for_tests(cfg, lazy_pool());
        assert_eq!(gw.upstream_max_ctx().await, Some(32768));
        tokio::time::sleep(Duration::from_millis(3_500)).await;
        assert_eq!(gw.upstream_max_ctx().await, Some(32768));
        assert_eq!(
            pos_hits.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a Some(ctx) entry must stay cached past the 3s negative TTL"
        );
    }

    #[test]
    fn extract_relevant_snippet_surfaces_deep_fatal_lines_and_cjk_crosslingual() {
        let mut lines = vec!["=== WAL AUDIT LOG ===".to_string()];
        for i in 1..=200 {
            if i == 142 {
                lines.push(
                    "2026-12-13T04:14:50Z FATAL err_code=WAL_ENOSPC_77 msg=\"No space left\""
                        .to_string(),
                );
            } else {
                lines.push(format!(
                    "2026-12-13 DEBUG wal_seg=0000{i:03} status=COMMITTED"
                ));
            }
        }
        let raw = lines.join("\n");
        let snip = super::extract_relevant_snippet(
            &raw,
            "disco lleno sin espacio al guardar el WAL clínico",
            500,
        );
        assert!(
            snip.contains("WAL_ENOSPC_77"),
            "missing WAL_ENOSPC_77 in excerpt: {snip}"
        );

        let cjk_doc = "INFO ok line\n".repeat(40)
            + "ERR: 磁盘空间不足 triggered\n"
            + &"INFO ok line\n".repeat(40);
        let cjk_snip = super::extract_relevant_snippet(&cjk_doc, "请检查磁盘空间不足错误", 400);
        assert!(
            cjk_snip.contains("磁盘空间不足"),
            "missing CJK match: {cjk_snip}"
        );
    }

    #[test]
    fn extract_query_terms_filters_en_es_stopwords_with_raw_fallback() {
        let terms = super::extract_query_terms_utf8(
            "Which character was in the Frankfurt para los datos donde esta Yuki?",
        );
        assert!(!terms.iter().any(|t| t == "which"));
        assert!(!terms.iter().any(|t| t == "the"));
        assert!(!terms.iter().any(|t| t == "was"));
        assert!(!terms.iter().any(|t| t == "para"));
        assert!(!terms.iter().any(|t| t == "donde"));
        assert!(terms.iter().any(|t| t == "frankfurt"));
        assert!(terms.iter().any(|t| t == "yuki"));

        let only_stops = super::extract_query_terms_utf8("which was the");
        assert_eq!(only_stops, vec!["which", "was", "the"]);
        assert!(super::extract_query_terms_filtered("which was the").is_empty());
    }

    #[test]
    fn extract_relevant_snippet_with_span_reserves_tail_span_when_fts_is_zero() {
        let mut lines = Vec::new();
        for i in 1..=90 {
            lines.push(format!(
                "Paragraph {i:02}: which was the routine historical chronicle note with ordinary details."
            ));
        }
        lines.push(
            "Actually, Yuki lives next to the European Central Bank in a quiet riverside flat."
                .to_string(),
        );
        lines.push("Final closing line of the long chapter archive.".to_string());
        let raw = lines.join("\n");
        assert!(raw.chars().count() > 5_500);

        let snip = super::extract_relevant_snippet_with_span(
            &raw,
            "Which character was in the Frankfurt?",
            700,
            Some((91, 92)),
        );
        assert!(
            snip.contains("Yuki lives next to the European Central Bank"),
            "tail span must survive stopwords and fts==0: {snip}"
        );
    }

    #[test]
    fn recall_memory_tool_name_matches_variants_and_excludes_codemode() {
        for matched in [
            "recall_memory",
            "recall-memory",
            "mcp__sfoltire__recall_memory",
            "sfoltire_recall_memory",
            "sfoltire-recall-memory",
            "sfoltire.recall_memory",
            "SFOLTIRE:RECALL_MEMORY",
        ] {
            assert!(
                super::is_recall_memory_tool_name(matched),
                "expected recall_memory match for {matched}"
            );
        }
        for excluded in [
            "",
            "codemode",
            "bash",
            "read_file",
            "search_hybrid",
            "recall",
        ] {
            assert!(
                !super::is_recall_memory_tool_name(excluded),
                "must NOT exempt {excluded}"
            );
        }
    }

    #[test]
    fn session_semantic_gate_calibrates_by_family_median_and_override() {
        use crate::db::store::SessionSemanticMatch;
        use crate::embed::EmbedModelFamily;

        let mk = |id: &str, sim: f64| SessionSemanticMatch {
            mem_id: id.to_string(),
            path: format!("{id}.txt"),
            sim,
            chunk_line_start: 10,
            chunk_line_end: 20,
        };

        // InstructQueryOnly with n >= 4: 0.46 floor + median + 0.06 margin.
        let spike = vec![
            mk("m1", 0.50),
            mk("m2", 0.35),
            mk("m3", 0.34),
            mk("m4", 0.33),
            mk("m5", 0.32),
        ];
        let kept = super::filter_session_semantic_matches(
            spike,
            EmbedModelFamily::InstructQueryOnly,
            None,
            2,
        );
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].mem_id, "m1");

        // Flat noise above 0.46 fails median + 0.06 margin when n >= 4.
        let flat = vec![
            mk("m1", 0.49),
            mk("m2", 0.48),
            mk("m3", 0.47),
            mk("m4", 0.46),
            mk("m5", 0.45),
        ];
        assert!(super::filter_session_semantic_matches(
            flat,
            EmbedModelFamily::InstructQueryOnly,
            None,
            2,
        )
        .is_empty());

        // InstructQueryOnly with n < 4 uses 0.48 floor without margin.
        assert!(super::filter_session_semantic_matches(
            vec![mk("m1", 0.47), mk("m2", 0.30), mk("m3", 0.25)],
            EmbedModelFamily::InstructQueryOnly,
            None,
            2,
        )
        .is_empty());
        assert_eq!(
            super::filter_session_semantic_matches(
                vec![mk("m1", 0.49), mk("m2", 0.30), mk("m3", 0.25)],
                EmbedModelFamily::InstructQueryOnly,
                None,
                2,
            )
            .len(),
            1
        );

        // Asymmetric (0.52 / 0.54) and Symmetric (0.58).
        assert_eq!(
            super::filter_session_semantic_matches(
                vec![
                    mk("m1", 0.53),
                    mk("m2", 0.38),
                    mk("m3", 0.37),
                    mk("m4", 0.36),
                ],
                EmbedModelFamily::NomicAsymmetric,
                None,
                2,
            )
            .len(),
            1
        );
        assert!(super::filter_session_semantic_matches(
            vec![mk("m1", 0.56), mk("m2", 0.30)],
            EmbedModelFamily::Symmetric,
            None,
            2,
        )
        .is_empty());

        // Explicit SFOLTIRE_SEMANTIC_RECALL_MIN_SIM override wins directly.
        assert_eq!(
            super::filter_session_semantic_matches(
                vec![mk("m1", 0.42), mk("m2", 0.41)],
                EmbedModelFamily::Symmetric,
                Some(0.41),
                2,
            )
            .len(),
            2
        );
    }

    #[test]
    fn estimate_json_chars_never_panics_on_multibyte_boundary_96() {
        // Place '¿' (2 bytes) at bytes 95..97 and '•' (3 bytes) at bytes 95..98.
        let s_inverted_q = format!("{}¿qué pasó?", "a".repeat(95));
        assert_eq!(s_inverted_q.as_bytes()[95], 0xC2);
        let s_bullet = format!("{}• punto de prueba", "b".repeat(95));
        assert_eq!(s_bullet.as_bytes()[95], 0xE2);
        let s_fake_data_uri = format!("data:{}¿más texto", "x".repeat(90));
        assert_eq!(s_fake_data_uri.as_bytes()[95], 0xC2);

        let msgs = vec![
            serde_json::json!({ "role": "system", "content": s_inverted_q }),
            serde_json::json!({ "role": "user", "content": s_bullet }),
            serde_json::json!({ "role": "user", "content": s_fake_data_uri }),
            serde_json::json!({
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } },
                    { "type": "video_url", "video_url": { "url": "data:video/mp4;base64,BBBB" } }
                ]
            }),
        ];
        let total = estimate_messages_prompt_chars(&msgs);
        // Unknown-header image (~920 tok * 3 = 2760c) + video (~3600 tok * 3 = 10800c) + headers
        assert!(
            (13_500..20_000).contains(&total),
            "unexpected Qwen4 multimodal estimate: {total}"
        );
        // Valid 1920x1080 PNG header scales accurately to 2042 * 3 = 6126 chars.
        let mut png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        png.extend_from_slice(&1920u32.to_be_bytes());
        png.extend_from_slice(&1080u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0]);
        let png_uri = format!(
            "data:image/png;base64,{}",
            crate::media::encode_base64(&png)
        );
        assert_eq!(
            super::estimate_json_chars(&serde_json::Value::String(png_uri)),
            2_042 * 3
        );
    }

    #[test]
    fn system_prompt_hash_separates_approval_from_coding_prompts() {
        use serde_json::json;
        let approval = json!([
            {"role": "system", "content": "You are a 2.5K Auto-Approval Judge. Reply with JSON."},
            {"role": "user", "content": "approve?"}
        ]);
        let coding = json!([
            {"role": "system", "content": "You are a senior Rust engineer."},
            {"role": "user", "content": "fix the bug"}
        ]);
        let a = super::system_prompt_hash(approval.as_array().unwrap());
        let b = super::system_prompt_hash(coding.as_array().unwrap());
        assert!(a.is_some() && b.is_some());
        assert_ne!(a, b);
        assert_eq!(a, super::system_prompt_hash(approval.as_array().unwrap()));
        assert_eq!(
            super::system_prompt_hash(&[json!({"role": "user", "content": "hi"})]),
            None
        );
    }

    #[test]
    fn system_prompt_hash_ignores_volatile_env_dates_and_clocks() {
        use serde_json::json;
        let day_one = json!([{
            "role": "system",
            "content": "You are OpenCode.\n<env>Today's date: 2026-12-16\nTime: 09:41\ncwd: /tmp/a</env>\nBe terse."
        }]);
        let day_two = json!([{
            "role": "system",
            "content": "You are OpenCode.\n<env>Today's date: 2026-12-17\nTime: 18:03\ncwd: /tmp/b</env>\nBe terse."
        }]);
        assert_eq!(
            super::system_prompt_hash(day_one.as_array().unwrap()),
            super::system_prompt_hash(day_two.as_array().unwrap())
        );

        // Inline dates and clocks outside <env> are scrubbed too.
        let inline_a = json!([{"role": "system", "content": "Persona. Now 2026-12-16 09:41."}]);
        let inline_b = json!([{"role": "system", "content": "Persona. Now 2026-12-17 18:03."}]);
        assert_eq!(
            super::system_prompt_hash(inline_a.as_array().unwrap()),
            super::system_prompt_hash(inline_b.as_array().unwrap())
        );

        // Volatility beyond the persona-bearing 512 chars must not fork it.
        let prefix = "Senior Rust engineer. ".repeat(30);
        let tail_a =
            json!([{"role": "system", "content": format!("{prefix}run 2026-12-16T09:41")}]);
        let tail_b =
            json!([{"role": "system", "content": format!("{prefix}run 2027-01-02T22:10")}]);
        assert_eq!(
            super::system_prompt_hash(tail_a.as_array().unwrap()),
            super::system_prompt_hash(tail_b.as_array().unwrap())
        );
    }

    #[test]
    fn small_window_tail_notes_are_capped_but_truth_ledger_survives() {
        assert_eq!(super::small_window_tail_budget(8_192), Some(2_457));
        assert_eq!(super::small_window_tail_budget(24_576), Some(7_371));
        assert_eq!(super::small_window_tail_budget(32_768), None);
        assert_eq!(super::small_window_tail_budget(0), None);

        let ledger = "[truth_ledger (VERIFIED_TRUE): auth.rs:88 — token TTL is 15 min]".to_string();
        let authoritative =
            "Authoritative truth_ledger: the migration must run before the server boots"
                .to_string();
        let mut user = vec![ledger.clone(), "u".repeat(1_000)];
        let mut step = vec![authoritative.clone(), "s".repeat(400), "t".repeat(1_000)];
        super::cap_all_tail_notes(&mut user, &mut step, Some(1_500));
        assert_eq!(user, vec![ledger, "u".repeat(1_000)]);
        // The user surface already spent 1,000 chars of the shared budget, so
        // only the 500 remaining are available to step notes.
        assert_eq!(step.len(), 2);
        assert_eq!(step[0], authoritative);
        assert_eq!(step[1], "s".repeat(400));
    }
}
