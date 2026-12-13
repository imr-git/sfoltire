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
    #[serde(default)]
    pub exclude_session_folds: bool,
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

/// Where a folded input lives in the request body: a piece of `content`, a
/// top-level string field (`reasoning_content` / `reasoning`), or a large
/// string value inside `assistant.tool_calls[call_idx].function.arguments[key]`
/// (such as `write` / `edit` / `bash` heredoc payloads, preserving valid JSON
/// `dict` structure for strict Jinja chat templates).
#[derive(Debug, Clone)]
enum Slot {
    Content(usize, usize),
    Field(usize, &'static str),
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
}

type UpstreamModelCache = Arc<std::sync::Mutex<Option<(Instant, Option<String>)>>>;
type UpstreamCtxCache = Arc<std::sync::Mutex<Option<(Instant, Option<usize>)>>>;
type EmbedPingCache = Arc<std::sync::Mutex<Option<(Instant, bool)>>>;
type EmbedTelemetryCache =
    Arc<std::sync::Mutex<Option<(Instant, crate::embed::EmbedderTelemetry)>>>;
type SharedProjectCache = Arc<std::sync::Mutex<Option<(Instant, Option<String>)>>>;
type ProjectRootsCache = Arc<std::sync::Mutex<Option<(Instant, Vec<(String, String)>)>>>;

const UPSTREAM_CTX_TTL: Duration = Duration::from_secs(60);
const EMBED_TELEMETRY_TTL: Duration = Duration::from_millis(2000);
const SHARED_PROJECT_TTL: Duration = Duration::from_millis(1500);
const PROJECT_ROOTS_TTL: Duration = Duration::from_millis(2000);

#[derive(Clone)]
pub struct Gateway {
    pub pool: PgPool,
    pub http: reqwest::Client,
    /// Hot-swappable runtime configuration (Settings UI / `POST /v1/settings`).
    runtime: Arc<std::sync::RwLock<Arc<Config>>>,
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
        let embed_tx =
            spawn_worker.then(|| spawn_embed_worker(pool.clone(), embed_slot.clone(), 2048));
        Self {
            pool,
            http,
            runtime: Arc::new(std::sync::RwLock::new(Arc::new(cfg))),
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
            activity: crate::activity::ActivityRegistry::new(),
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
    /// cached with a 60s TTL. Explicit `SFOLTIRE_UPSTREAM_MAX_CTX` overrides probing.
    pub async fn upstream_max_ctx(&self) -> Option<usize> {
        if let Some(configured) = self.config().upstream_max_ctx {
            return (configured > 0).then_some(configured);
        }
        if let Ok(guard) = self.upstream_ctx_cache.lock() {
            if let Some((at, value)) = guard.as_ref() {
                if at.elapsed() < UPSTREAM_CTX_TTL {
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
        let active_cfg = self.config();
        let mut cfg = active_cfg.refold_for_project(project);
        cfg.max_ctx_tokens = self.upstream_max_ctx().await.unwrap_or(0);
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
        let mut outcome = PruneOutcome::default();
        let mut new_blocks: Vec<NewMemoryBlock> = Vec::new();
        let mut newly_committed: Vec<String> = Vec::new();
        let mut recall_hints: Vec<String> = Vec::new();
        let mut auto_recall_targets: Vec<(String, Option<String>)> = Vec::new();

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
                    let hint = if block.path.is_empty() {
                        format!(
                            "[recall_hint: relevant {} block -> {} (call recall_memory if full detail is needed)]",
                            block.kind.as_str(),
                            block.mem_id
                        )
                    } else {
                        format!(
                            "[recall_hint: relevant {} ({}) -> {} (call recall_memory if full detail is needed)]",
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
                        && !auto_recall_targets
                            .iter()
                            .any(|(id, _)| id == &block.mem_id)
                    {
                        auto_recall_targets
                            .push((block.mem_id.clone(), Some(block.raw_content.clone())));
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
                        let hint = format!(
                            "[recall_hint: relevant folded {} block -> {} (call recall_memory if full detail is needed)]",
                            inputs[input_idx].kind.as_str(),
                            id
                        );
                        if !recall_hints.contains(&hint) {
                            recall_hints.push(hint);
                        }
                        if !has_recall_tool
                            && self.config().tail_recall_chars > 0
                            && auto_recall_targets.len() < 2
                            && !auto_recall_targets
                                .iter()
                                .any(|(seen_id, _)| seen_id == &id)
                        {
                            auto_recall_targets.push((id.clone(), None));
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
            if let Ok(facts) =
                search::matching_tail_truth_facts(&self.pool, project, query_text, 4).await
            {
                let now_utc = chrono::Utc::now();
                let now_local = chrono::Local::now();
                let now_utc_str = now_utc.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                let now_local_str = now_local.to_rfc3339_opts(chrono::SecondsFormat::Secs, false);
                let unix_ts = now_utc.timestamp();
                let session_elapsed_s = session
                    .map(|s| (now_utc - s.created_at).num_seconds().max(0))
                    .unwrap_or(0);
                let last_turn_gap_s = session
                    .map(|s| (now_utc - s.updated_at).num_seconds().max(0))
                    .unwrap_or(0);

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
                    if has_macro && last_role == "tool" {
                        step_tail_notes.push(note);
                    } else {
                        user_tail_notes.push(note);
                    }
                }
            }
        }

        // 2. Harrier Cross-Lingual Semantic Recall over this session's folded blocks
        //    (when lexical query-guard didn't already surface a recall_hint on a user turn).
        if active_cfg.contract_guard
            && last_role == "user"
            && recall_hints.is_empty()
            && !raw_session_mem_ids.is_empty()
            && !query_text.is_empty()
        {
            if let Some(client) = self.embed_client() {
                if let Ok(Ok(vec)) =
                    tokio::time::timeout(Duration::from_millis(450), client.embed_query(query_text))
                        .await
                {
                    let (qvec, _) = crate::embed::to_storage_halfvec(&vec);
                    if let Ok(matches) = store::semantic_match_session_blocks(
                        &self.pool,
                        &raw_session_mem_ids,
                        &qvec,
                        0.58,
                        2,
                    )
                    .await
                    {
                        for (mem_id, path, sim) in matches {
                            let hint = if path.is_empty() {
                                format!(
                                    "[semantic_recall_hint: relevant folded block -> {mem_id} (sim={sim:.2}; call recall_memory if full detail is needed)]"
                                )
                            } else {
                                format!(
                                    "[semantic_recall_hint: relevant folded ({path}) -> {mem_id} (sim={sim:.2}; call recall_memory if full detail is needed)]"
                                )
                            };
                            if !recall_hints.contains(&hint) {
                                recall_hints.push(hint);
                            }
                            if !has_recall_tool
                                && active_cfg.tail_recall_chars > 0
                                && auto_recall_targets.len() < 2
                                && !auto_recall_targets.iter().any(|(id, _)| id == &mem_id)
                            {
                                auto_recall_targets.push((mem_id, None));
                            }
                        }
                    }
                }
            }
        }

        user_tail_notes.extend(recall_hints);

        if !auto_recall_targets.is_empty()
            && !query_text.is_empty()
            && active_cfg.tail_recall_chars > 0
        {
            let per_block =
                (active_cfg.tail_recall_chars / auto_recall_targets.len().max(1)).max(200);
            for (mem_id, inline_raw) in auto_recall_targets {
                let raw_opt = match inline_raw {
                    Some(raw) => Some(raw),
                    None => store::get_memory_block(&self.pool, &mem_id)
                        .await
                        .ok()
                        .flatten()
                        .map(|b| b.raw_content),
                };
                if let Some(raw) = raw_opt {
                    let excerpt = extract_relevant_snippet(&raw, query_text, per_block);
                    if !excerpt.is_empty() {
                        user_tail_notes.push(format!("[auto_recall {mem_id}]:\n{excerpt}"));
                    }
                }
            }
        }

        // 3. Deterministic Pre-Flight Syntax & Identifier-Drift Guards (sub-millisecond,
        //    zero false positives, appended only to the trailing tool message so prior
        //    prefix KV cache remains 100% untouched).
        if active_cfg.contract_guard && last_role == "tool" {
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
        store::update_session_token_telemetry(
            &self.pool,
            session_id,
            usage.prompt_tokens,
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

fn append_recall_tail_hints(messages: &mut [Value], hints: &[String]) {
    if hints.is_empty() {
        return;
    }
    let suffix = format!("\n\n{}", hints.join("\n"));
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
                if head.starts_with(b"data:video/") {
                    16_000
                } else {
                    4_800
                }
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

fn extract_relevant_snippet(raw: &str, query: &str, max_chars: usize) -> String {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.chars().count() >= 3)
        .collect();
    let lines: Vec<&str> = raw.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let mut scored: Vec<(usize, usize)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let low = line.to_ascii_lowercase();
        let hits = tokens.iter().filter(|t| low.contains(t.as_str())).count();
        if hits > 0 {
            scored.push((hits, idx));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for &(_, idx) in scored.iter().take(6) {
        if idx > 0 {
            chosen.insert(idx - 1);
        }
        chosen.insert(idx);
        if idx + 1 < lines.len() {
            chosen.insert(idx + 1);
        }
    }
    let mut out = String::new();
    if chosen.is_empty() {
        return sfoltire_core::truncate_chars(raw.trim(), max_chars).to_string();
    }
    for idx in chosen {
        let line = lines[idx].trim_end();
        if line.trim().is_empty() {
            continue;
        }
        let formatted = format!("L{}: {}", idx + 1, line);
        if !out.is_empty() && out.len() + formatted.len() + 1 > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(sfoltire_core::truncate_chars(&formatted, max_chars));
        if out.len() >= max_chars {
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
    // 3. LM Studio `/api/v0/models` (`loaded_context_length`) or Ollama `/api/ps` (`context_length`)
    for path in ["/api/v0/models", "/api/ps"] {
        if let Ok(resp) = gw
            .http
            .get(format!("{}{path}", gw.config().upstream_root()))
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
    // 5. Ollama `/api/show`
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
    use super::estimate_messages_prompt_chars;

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
        assert!(total > 20_800, "unexpected estimate: {total}");
    }
}
