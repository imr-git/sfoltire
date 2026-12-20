use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use sfoltire_core::RefoldConfig;

use crate::error::GatewayError;

/// How to ask the upstream to stop emitting reasoning for one request.
///
/// Every OpenAI-compatible server spells this differently, and a strict server
/// answers 400 when it sees an unknown field. `Auto` resolves from the upstream
/// port (Ollama 11434, LM Studio 1234, everything else TabbyAPI/llama.cpp).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingToggleMode {
    Auto,
    /// TabbyAPI / ExLlamaV3: `enable_thinking: false` and `reasoning_effort`.
    Tabby,
    /// llama.cpp / llama-server: `chat_template_kwargs.enable_thinking`.
    LlamaCpp,
    /// vLLM / OpenAI: `reasoning_effort: "none"`.
    OpenAiEffort,
    /// Ollama: `think: false` (plus the effort hint it understands).
    Ollama,
    /// Send nothing; leave whatever the caller set.
    None,
}

impl ThinkingToggleMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "tabby" | "tabbyapi" | "exllama" => Some(Self::Tabby),
            "llamacpp" | "llama.cpp" | "llama-server" | "llama_server" => Some(Self::LlamaCpp),
            "openai_effort" | "openai" | "effort" | "vllm" => Some(Self::OpenAiEffort),
            "ollama" => Some(Self::Ollama),
            "none" | "off" => Some(Self::None),
            _ => None,
        }
    }
}

/// Runtime configuration, sourced from the environment only.
///
/// Everything has a working default for this machine (`:8083` gateway, TabbyAPI
/// on `:8080`, Harrier embeddings on `:8082`) so `sfoltire-gateway serve` works
/// with no arguments and no `.env` file.
#[derive(Debug, Clone)]
pub struct Config {
    pub bind: SocketAddr,
    pub database_url: String,
    /// When set, every route except `/health` and the static UI shell requires
    /// `Authorization: Bearer <token>`. Off by default for loopback use.
    pub api_token: Option<String>,
    /// When non-empty, `POST /v1/index` only accepts roots under these paths.
    /// When empty, the roots registered by `serve --watch` are used instead;
    /// when there are none either, the request is allowed (loopback default).
    pub index_allowlist: Vec<PathBuf>,
    /// How to disable thinking for rescue/loop-break requests.
    pub thinking_toggle_mode: ThinkingToggleMode,
    /// OpenAI-compatible base URL *including* `/v1`.
    pub upstream_url: String,
    /// Optional explicit upstream context ceiling override (`n_ctx` / `max_seq_len`).
    /// When `None`, the gateway probes the upstream (`/v1/model`, `/props`, `/v1/models`).
    pub upstream_max_ctx: Option<usize>,
    /// Optional dedicated OpenAI-compatible upstream URL (including `/v1`) for
    /// `count_semantic` map micro-batches (`SFOLTIRE_MAP_UPSTREAM`). When unset
    /// or equal to `upstream_url`, `count_semantic` runs strictly sequentially
    /// (`concurrency = 1`) to protect the main GPU KV cache.
    pub map_upstream_url: Option<String>,
    /// Optional explicit model name for `count_semantic` map micro-batches
    /// (`SFOLTIRE_MAP_MODEL`).
    pub map_model: Option<String>,
    /// Embedding service base URL *including* `/v1`.
    pub embed_url: String,
    pub embed_model: String,
    pub embed_dim: usize,
    pub embed_batch: usize,
    pub embed_enabled: bool,
    /// `qwen` | `deepseek` | `generic`.
    pub reasoning_adapter: String,
    pub project: String,
    pub refold: RefoldConfig,
    pub rrf_k: f64,
    /// RRF weights for `[fts, trigram, vector, ppr]`.
    pub weights: [f64; 4],
    pub top_k: usize,
    pub candidate_limit: usize,
    pub strip_reasoning: bool,
    pub request_timeout: Duration,
    pub max_conns: u32,
    pub mcp_max_conns: u32,
    pub hnsw_ef_search: i32,
    pub trgm_threshold: f32,
    /// Inject matching live `VERIFIED_TRUE`/`FALSIFIED` facts and `pin`/`live_*`
    /// fields at the tail of `/v1/chat/completions` without mutating prefix cache.
    pub tail_truth: bool,
    /// Keep assistant reasoning_content untouched below the ReFold watermark so KV cache prefixes stay byte-identical.
    pub preserve_prefix_below_watermark: bool,
    /// Bounded character budget for automatic tail snippet recall when a client
    /// has no MCP `recall_memory` tool registered (`0` disables auto-recall).
    pub tail_recall_chars: usize,
    /// Strip the `-clean` suffix from a model alias and, depending on whether
    /// reasoning is enabled, ban Hanzi tokens upstream or remove them from the
    /// visible answer.
    pub clean_alias: bool,
    /// JSON array of token ids banned when `-clean` is used with reasoning off.
    pub hanzi_ban_path: Option<std::path::PathBuf>,
    pub hanzi_ban_ids: Vec<u32>,
    /// Recover a blank `finish_reason == "length"` reply by compressing the
    /// partial reasoning and re-prefilling a short final answer.
    pub length_rescue: bool,
    pub length_rescue_max_tokens: u32,
    /// Abort a reasoning stream that is circling and synthesise the answer.
    pub loop_break: bool,
    pub loop_break_cosine: f32,
    pub loop_break_min_tokens: usize,
    pub loop_break_lambda: f32,
    pub loop_break_keep: usize,
    pub loop_break_max_tokens: u32,
    /// Runaway-reasoning ceiling (chars) while `loop_break` is enabled; `0` is
    /// unlimited. Prevents small models in `thinking=high` from spinning for
    /// minutes without emitting an answer.
    pub loop_max_reasoning_chars: usize,
    /// Per-chunk idle timeout for supervised SSE streams; `0` disables it. A
    /// stalled upstream otherwise leaves the client in `phase: streaming`.
    pub stream_idle_timeout_secs: u64,
    /// How long a streamed chat request waits for the upstream's response
    /// headers before opening the SSE body and sending keepalive comments.
    /// Also the keepalive comment interval. Milliseconds so tests can exercise
    /// the slow-prefill path without waiting 15 seconds.
    pub sse_keepalive_ms: u64,
    /// Defer background embedding while an LLM request is active, up to this
    /// many seconds (`0` disables). Only applies when the embedder shares a
    /// host:port with the upstream (one Ollama/LM Studio process).
    pub embed_defer_secs: u64,
    /// UI language preference (`auto` | `es` | `en` | `zh`), persisted via Settings.
    pub ui_lang: String,
    /// UI timestamp format (`24h` | `iso` | `us`), persisted via Settings.
    pub date_format: String,
    /// Maximum HTTP request body size in MiB (default 512 MiB, configurable up
    /// to 4096 MiB) so large multimodal images, videos, and KB uploads never hit
    /// `413 Payload Too Large` (prefer `file:///abs/path` for multi-GB videos).
    pub max_body_mb: usize,
    /// Run pure-Rust deterministic pre-flight syntax & identifier-drift guards
    /// (`date_1` vs `date_01`, invalid JSON/Python/HTML, escaped newlines) and
    /// cross-lingual semantic session recall hints at the prompt tail.
    pub contract_guard: bool,
    /// Inject passive tree-sitter `[syntax_alert: ...]` hints on user turns
    /// when indexed workspace files contain syntax errors.
    pub syntax_alerts: bool,
    /// Number of newest historical images/keyframes kept raw in live context before
    /// monotonically folding older visuals into deterministic stubs (`0` disables).
    pub keep_recent_visuals: usize,
    /// Hard per-video Qwen4-VL vision-token ceiling when transcoding `video_url` inputs.
    pub max_video_tokens: usize,
    /// Maximum pixel edge (`width` or `height`) for incoming `data:image/...` parts
    /// (`0` disables downscaling; non-zero downscales 4K/oversized captures deterministically).
    pub max_image_edge: u32,
    /// Optional explicit cosine similarity floor overriding the embedder-family
    /// calibrated gate for Rama B session semantic recall (`SFOLTIRE_SEMANTIC_RECALL_MIN_SIM`).
    pub semantic_recall_min_sim: Option<f64>,
    /// Target Unicode character length for prose/log/tool sub-chunks
    /// (`SFOLTIRE_CHUNK_TARGET_CHARS`, default `800`, clamped to `300..=1400`).
    pub chunk_target_chars: usize,
    /// CSLS hubness penalty weight (`SFOLTIRE_CSLS_LAMBDA`, default `0.70`,
    /// clamped to `0.0..=1.2`; `0.0` disables hubness scaling).
    pub csls_lambda: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8083".parse().expect("valid default bind addr"),
            database_url: "postgres://sfoltire:CHANGE_ME@127.0.0.1:5433/sfoltire".to_string(),
            api_token: None,
            index_allowlist: Vec::new(),
            thinking_toggle_mode: ThinkingToggleMode::Auto,
            upstream_url: "http://127.0.0.1:8080/v1".to_string(),
            upstream_max_ctx: None,
            map_upstream_url: None,
            map_model: None,
            embed_url: "http://127.0.0.1:8082/v1".to_string(),
            embed_model: "microsoft/harrier-oss-v1-0.6b".to_string(),
            embed_dim: 1024,
            embed_batch: 32,
            embed_enabled: true,
            reasoning_adapter: "qwen".to_string(),
            project: "default".to_string(),
            refold: RefoldConfig::default(),
            rrf_k: 60.0,
            weights: [1.0, 0.8, 1.0, 1.2],
            top_k: 10,
            candidate_limit: 200,
            strip_reasoning: false,
            request_timeout: Duration::from_secs(600),
            max_conns: 16,
            mcp_max_conns: 2,
            hnsw_ef_search: 100,
            trgm_threshold: 0.15,
            tail_truth: true,
            preserve_prefix_below_watermark: true,
            tail_recall_chars: 1_200,
            clean_alias: true,
            hanzi_ban_path: None,
            hanzi_ban_ids: Vec::new(),
            length_rescue: true,
            length_rescue_max_tokens: 1_600,
            loop_break: false,
            loop_break_cosine: 0.90,
            loop_break_min_tokens: 1_200,
            loop_break_lambda: 0.7,
            loop_break_keep: 6,
            loop_break_max_tokens: 1_600,
            loop_max_reasoning_chars: 96_000,
            stream_idle_timeout_secs: 120,
            sse_keepalive_ms: 15_000,
            embed_defer_secs: 60,
            ui_lang: "es".to_string(),
            date_format: "24h".to_string(),
            max_body_mb: 512,
            contract_guard: true,
            syntax_alerts: true,
            keep_recent_visuals: 6,
            max_video_tokens: 3_600,
            max_image_edge: 1_536,
            semantic_recall_min_sim: None,
            chunk_target_chars: crate::chunking::DEFAULT_PROSE_CHUNK_TARGET_CHARS,
            csls_lambda: crate::csls::DEFAULT_CSLS_LAMBDA,
        }
    }
}

impl Config {
    pub fn from_env() -> Result<Self, GatewayError> {
        let mut cfg = Self::default();

        if let Ok(v) = std::env::var("SFOLTIRE_BIND") {
            cfg.bind = v
                .parse()
                .map_err(|e| GatewayError::Config(format!("SFOLTIRE_BIND={v:?}: {e}")))?;
        }
        if let Ok(v) = std::env::var("DATABASE_URL") {
            cfg.database_url = v;
        }
        let api_tok_env = std::env::var("SFOLTIRE_API_TOKEN").ok();
        let api_key_env = std::env::var("SFOLTIRE_API_KEY").ok();
        cfg.api_token = resolve_api_token_values(api_tok_env.as_deref(), api_key_env.as_deref());
        if let Ok(v) = std::env::var("SFOLTIRE_INDEX_ALLOWLIST") {
            cfg.index_allowlist = split_allowlist_paths(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_MCP_MAX_CONNS") {
            cfg.mcp_max_conns = parse_env::<u32>("SFOLTIRE_MCP_MAX_CONNS", &v)?.clamp(1, 32);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_THINKING_TOGGLE_MODE") {
            cfg.thinking_toggle_mode = ThinkingToggleMode::parse(&v).ok_or_else(|| {
                GatewayError::Config(format!(
                    "SFOLTIRE_THINKING_TOGGLE_MODE={v:?}: expected auto|tabby|openai_effort|ollama|none"
                ))
            })?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_UPSTREAM") {
            cfg.upstream_url = normalize_v1_base_url(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_UPSTREAM_MAX_CTX") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.upstream_max_ctx = Some(parse_env("SFOLTIRE_UPSTREAM_MAX_CTX", trimmed)?);
            }
        }
        if let Ok(v) = std::env::var("SFOLTIRE_MAP_UPSTREAM") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.map_upstream_url = Some(normalize_v1_base_url(trimmed));
            }
        }
        if let Ok(v) = std::env::var("SFOLTIRE_MAP_MODEL") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.map_model = Some(trimmed.to_string());
            }
        }
        if let Ok(v) = std::env::var("SFOLTIRE_EMBED_URL") {
            cfg.embed_url = normalize_v1_base_url(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_EMBED_MODEL") {
            cfg.embed_model = v;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_EMBED_DIM") {
            cfg.embed_dim = parse_env("SFOLTIRE_EMBED_DIM", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_EMBED_DISABLED") {
            cfg.embed_enabled = !truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REASONING_ADAPTER") {
            cfg.reasoning_adapter = v;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_PROJECT") {
            cfg.project = v;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_TOP_K") {
            cfg.top_k = parse_env("SFOLTIRE_TOP_K", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_RRF_K") {
            cfg.rrf_k = parse_env("SFOLTIRE_RRF_K", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_STRIP_REASONING") {
            cfg.strip_reasoning = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_KEEP") {
            cfg.refold.keep_recent = parse_env("SFOLTIRE_REFOLD_KEEP", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_MAX_CHARS") {
            cfg.refold.max_inline_chars = parse_env("SFOLTIRE_REFOLD_MAX_CHARS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_MAX_THINK_CHARS") {
            cfg.refold.max_think_chars = parse_env("SFOLTIRE_REFOLD_MAX_THINK_CHARS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_STRIDE") {
            cfg.refold.stride = parse_env::<usize>("SFOLTIRE_REFOLD_STRIDE", &v)?.max(1);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_PENDING_MAX_CHARS") {
            cfg.refold.pending_max_chars = parse_env("SFOLTIRE_REFOLD_PENDING_MAX_CHARS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_QUERY_GUARD") {
            cfg.refold.query_guard = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_QUERY_GUARD_GRAPH") {
            cfg.refold.query_guard_graph = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_COORDINATED_EPOCH") {
            cfg.refold.coordinated_epoch = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_ACTIVATE_PCT") {
            cfg.refold.activate_pct =
                parse_env::<f32>("SFOLTIRE_REFOLD_ACTIVATE_PCT", &v)?.clamp(0.0, 1.0);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_REFOLD_LOW_PCT") {
            cfg.refold.target_low_pct =
                parse_env::<f32>("SFOLTIRE_REFOLD_LOW_PCT", &v)?.clamp(0.0, 1.0);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_ADMISSION_CRUSH_CHARS") {
            cfg.refold.admission_crush_chars = parse_env("SFOLTIRE_ADMISSION_CRUSH_CHARS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_TAIL_TRUTH") {
            cfg.tail_truth = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_PRESERVE_PREFIX_BELOW_WATERMARK") {
            cfg.preserve_prefix_below_watermark = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_TAIL_RECALL_CHARS") {
            cfg.tail_recall_chars = parse_env("SFOLTIRE_TAIL_RECALL_CHARS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_CLEAN_ALIAS") {
            cfg.clean_alias = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_HANZI_BAN") {
            let path = std::path::PathBuf::from(v);
            let raw = std::fs::read_to_string(&path).map_err(|e| {
                GatewayError::Config(format!("SFOLTIRE_HANZI_BAN {}: {e}", path.display()))
            })?;
            cfg.hanzi_ban_ids = serde_json::from_str::<Vec<u32>>(&raw).map_err(|e| {
                GatewayError::Config(format!("SFOLTIRE_HANZI_BAN {}: {e}", path.display()))
            })?;
            cfg.hanzi_ban_path = Some(path);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LENGTH_RESCUE") {
            cfg.length_rescue = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LENGTH_RESCUE_MAX_TOKENS") {
            cfg.length_rescue_max_tokens = parse_env("SFOLTIRE_LENGTH_RESCUE_MAX_TOKENS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_BREAK") {
            cfg.loop_break = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_BREAK_COSINE") {
            cfg.loop_break_cosine =
                parse_env::<f32>("SFOLTIRE_LOOP_BREAK_COSINE", &v)?.clamp(-1.0, 1.0);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_BREAK_MIN_TOKENS") {
            cfg.loop_break_min_tokens = parse_env("SFOLTIRE_LOOP_BREAK_MIN_TOKENS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_BREAK_LAMBDA") {
            cfg.loop_break_lambda =
                parse_env::<f32>("SFOLTIRE_LOOP_BREAK_LAMBDA", &v)?.clamp(0.0, 1.0);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_BREAK_KEEP") {
            cfg.loop_break_keep = parse_env::<usize>("SFOLTIRE_LOOP_BREAK_KEEP", &v)?.max(1);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_BREAK_MAX_TOKENS") {
            cfg.loop_break_max_tokens = parse_env("SFOLTIRE_LOOP_BREAK_MAX_TOKENS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOOP_MAX_REASONING_CHARS") {
            cfg.loop_max_reasoning_chars = parse_env("SFOLTIRE_LOOP_MAX_REASONING_CHARS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_STREAM_IDLE_TIMEOUT_SECS") {
            cfg.stream_idle_timeout_secs = parse_env("SFOLTIRE_STREAM_IDLE_TIMEOUT_SECS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_SSE_KEEPALIVE_SECS") {
            cfg.sse_keepalive_ms =
                parse_env::<u64>("SFOLTIRE_SSE_KEEPALIVE_SECS", &v)?.saturating_mul(1_000);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_SSE_KEEPALIVE_MS") {
            cfg.sse_keepalive_ms = parse_env("SFOLTIRE_SSE_KEEPALIVE_MS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_EMBED_DEFER_SECS") {
            cfg.embed_defer_secs = parse_env("SFOLTIRE_EMBED_DEFER_SECS", &v)?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_MAX_BODY_MB") {
            cfg.max_body_mb = parse_env::<usize>("SFOLTIRE_MAX_BODY_MB", &v)?.clamp(2, 4096);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_CONTRACT_GUARD") {
            cfg.contract_guard = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_SYNTAX_ALERTS") {
            cfg.syntax_alerts = truthy(&v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_KEEP_RECENT_VISUALS") {
            cfg.keep_recent_visuals =
                parse_env::<usize>("SFOLTIRE_KEEP_RECENT_VISUALS", &v)?.min(64);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_MAX_VIDEO_TOKENS") {
            cfg.max_video_tokens =
                parse_env::<usize>("SFOLTIRE_MAX_VIDEO_TOKENS", &v)?.clamp(300, 32_768);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_MAX_IMAGE_EDGE") {
            let edge = parse_env::<u32>("SFOLTIRE_MAX_IMAGE_EDGE", &v)?;
            cfg.max_image_edge = if edge == 0 { 0 } else { edge.clamp(256, 4096) };
        }
        if let Ok(v) = std::env::var("SFOLTIRE_SEMANTIC_RECALL_MIN_SIM") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                let parsed = parse_env::<f64>("SFOLTIRE_SEMANTIC_RECALL_MIN_SIM", trimmed)?;
                if parsed.is_finite() {
                    cfg.semantic_recall_min_sim = Some(parsed.clamp(0.0, 1.0));
                }
            }
        }
        if let Ok(v) = std::env::var("SFOLTIRE_CHUNK_TARGET_CHARS") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.chunk_target_chars =
                    parse_env::<usize>("SFOLTIRE_CHUNK_TARGET_CHARS", trimmed)?.clamp(
                        crate::chunking::MIN_PROSE_CHUNK_TARGET_CHARS,
                        crate::chunking::MAX_PROSE_CHUNK_TARGET_CHARS,
                    );
            }
        }
        if let Ok(v) = std::env::var("SFOLTIRE_CSLS_LAMBDA") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                let parsed = parse_env::<f64>("SFOLTIRE_CSLS_LAMBDA", trimmed)?;
                if parsed.is_finite() {
                    cfg.csls_lambda =
                        parsed.clamp(crate::csls::MIN_CSLS_LAMBDA, crate::csls::MAX_CSLS_LAMBDA);
                }
            }
        }
        if let Ok(v) = std::env::var("SFOLTIRE_LOG") {
            // handled by main via tracing-subscriber; kept for completeness
            let _ = v;
        }
        crate::settings::clamp_hysteresis(&mut cfg);
        Ok(cfg)
    }

    /// Config with the project namespace used to salt `mem_id`s.
    pub fn refold_for_project(&self, project: &str) -> RefoldConfig {
        let mut r = self.refold.clone();
        r.salt = project.to_string();
        r
    }

    /// Resolve `auto` from the upstream port; explicit modes pass through.
    pub fn thinking_mode(&self) -> ThinkingToggleMode {
        match self.thinking_toggle_mode {
            ThinkingToggleMode::Auto => match reqwest::Url::parse(&self.upstream_url)
                .ok()
                .and_then(|url| url.port_or_known_default())
            {
                Some(11434) => ThinkingToggleMode::Ollama,
                Some(1234) => ThinkingToggleMode::OpenAiEffort,
                _ => ThinkingToggleMode::Tabby,
            },
            mode => mode,
        }
    }

    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.upstream_url)
    }

    pub fn map_chat_completions_url(&self) -> String {
        let base = self
            .map_upstream_url
            .as_deref()
            .unwrap_or(&self.upstream_url);
        format!("{}/chat/completions", base.trim_end_matches('/'))
    }

    /// True only when `SFOLTIRE_MAP_UPSTREAM` points to an endpoint distinct
    /// from the primary chat `upstream_url`.
    pub fn map_uses_dedicated_upstream(&self) -> bool {
        match self.map_upstream_url.as_deref() {
            Some(dedicated) => !dedicated
                .trim_end_matches('/')
                .eq_ignore_ascii_case(self.upstream_url.trim_end_matches('/')),
            None => false,
        }
    }

    /// Config view whose `upstream_url` matches the map endpoint so
    /// `ThinkingToggleMode::Auto` resolves against the map server's port.
    pub fn map_thinking_config(&self) -> Config {
        let mut cloned = self.clone();
        if let Some(ref dedicated) = self.map_upstream_url {
            cloned.upstream_url = dedicated.clone();
        }
        cloned
    }

    /// Base URL without the trailing `/v1`, for llama.cpp's root-level
    /// `/tokenize` and `/detokenize`.
    pub fn upstream_root(&self) -> String {
        self.upstream_url
            .strip_suffix("/v1")
            .unwrap_or(&self.upstream_url)
            .trim_end_matches('/')
            .to_string()
    }

    pub fn embeddings_url(&self) -> String {
        format!("{}/embeddings", normalize_v1_base_url(&self.embed_url))
    }

    pub fn embed_root(&self) -> String {
        let base = normalize_v1_base_url(&self.embed_url);
        base.strip_suffix("/v1")
            .unwrap_or(&base)
            .trim_end_matches('/')
            .to_string()
    }
}

/// Normalize an OpenAI-compatible base URL so both `http://host:8082` and
/// `http://host:8082/v1` (or accidental `/v1/embeddings` suffixes pasted in UI)
/// resolve cleanly to `<origin>/v1` (while preserving custom subpaths like
/// `/api/v1` or `/openai/v1`).
pub fn normalize_v1_base_url(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches('/').to_string();
    for suffix in ["/chat/completions", "/embeddings", "/models"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim_end_matches('/').to_string();
        }
    }
    if let Ok(parsed) = reqwest::Url::parse(&s) {
        if parsed.path().is_empty() || parsed.path() == "/" {
            return format!("{s}/v1");
        }
    }
    s
}

/// Whether two OpenAI-compatible base URLs share the same normalized
/// `host:port`. `localhost`, `127.0.0.1` and `[::1]` are treated as the same
/// loopback host. When the embedder and the streaming LLM share one server
/// (single-server Ollama / LM Studio), mid-stream embedding calls contend
/// directly with generation and must be skipped in favour of the lexical
/// Tier-1 detector.
pub fn same_host_port(a: &str, b: &str) -> bool {
    fn normalized(url: &str) -> Option<(String, u16)> {
        let parsed = reqwest::Url::parse(url.trim()).ok()?;
        let host = parsed.host_str()?;
        let host = match host {
            "localhost" | "0.0.0.0" => "127.0.0.1",
            "::" | "[::]" | "::1" | "[::1]" => "127.0.0.1",
            other => other,
        }
        .to_ascii_lowercase();
        let port = parsed.port_or_known_default()?;
        Some((host, port))
    }
    match (normalized(a), normalized(b)) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

fn resolve_api_token_values(primary: Option<&str>, alias: Option<&str>) -> Option<String> {
    [primary, alias]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_env<T: std::str::FromStr>(name: &str, raw: &str) -> Result<T, GatewayError>
where
    T::Err: std::fmt::Display,
{
    raw.trim()
        .parse()
        .map_err(|e| GatewayError::Config(format!("{name}={raw:?}: {e}")))
}

pub fn truthy(v: &str) -> bool {
    matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Split `SFOLTIRE_INDEX_ALLOWLIST` on `,`, `;`, or Unix `:` while preserving
/// Windows drive prefixes (`C:\...` or `C:/...`).
pub fn split_allowlist_paths(raw: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let is_sep = if b == b',' || b == b';' {
            true
        } else if b == b':' {
            let seg_len = i - start;
            let is_win_drive = seg_len == 1
                && bytes[start].is_ascii_alphabetic()
                && bytes
                    .get(i + 1)
                    .is_some_and(|&next| next == b'\\' || next == b'/');
            !is_win_drive
        } else {
            false
        };
        if is_sep {
            let piece = raw[start..i].trim();
            if !piece.is_empty() {
                out.push(PathBuf::from(piece));
            }
            start = i + 1;
        }
        i += 1;
    }
    let tail = raw[start..].trim();
    if !tail.is_empty() {
        out.push(PathBuf::from(tail));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_api_token_prefers_primary_and_falls_back_to_api_key_alias() {
        assert_eq!(
            resolve_api_token_values(Some("  tok-1  "), Some("key-2")),
            Some("tok-1".to_string())
        );
        assert_eq!(
            resolve_api_token_values(Some("   "), Some("  key-2  ")),
            Some("key-2".to_string())
        );
        assert_eq!(resolve_api_token_values(None, Some("   ")), None);
    }

    #[test]
    fn same_host_port_treats_loopback_aliases_as_identical() {
        assert!(same_host_port(
            "http://localhost:11434/v1",
            "http://127.0.0.1:11434/v1"
        ));
        assert!(same_host_port(
            "http://[::1]:11434/v1",
            "http://localhost:11434/v1"
        ));
        assert!(same_host_port(
            "http://LOCALHOST:1234/v1",
            "http://127.0.0.1:1234"
        ));
        assert!(!same_host_port(
            "http://localhost:11434/v1",
            "http://localhost:11435/v1"
        ));
        assert!(!same_host_port(
            "http://example.com:11434/v1",
            "http://127.0.0.1:11434/v1"
        ));
        assert!(same_host_port(
            "http://0.0.0.0:11434/v1",
            "http://localhost:11434/v1"
        ));
        assert!(same_host_port(
            "http://[::]:11434/v1",
            "http://127.0.0.1:11434/v1"
        ));
        assert!(!same_host_port("not a url", "http://127.0.0.1:11434/v1"));
    }
}
