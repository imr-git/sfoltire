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
    pub hnsw_ef_search: i32,
    pub trgm_threshold: f32,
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
            embed_url: "http://127.0.0.1:8082/v1".to_string(),
            embed_model: "microsoft/harrier-oss-v1-0.6b".to_string(),
            embed_dim: 512,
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
            hnsw_ef_search: 100,
            trgm_threshold: 0.15,
            clean_alias: true,
            hanzi_ban_path: None,
            hanzi_ban_ids: Vec::new(),
            length_rescue: true,
            length_rescue_max_tokens: 600,
            loop_break: false,
            loop_break_cosine: 0.90,
            loop_break_min_tokens: 1_200,
            loop_break_lambda: 0.7,
            loop_break_keep: 6,
            loop_break_max_tokens: 1_600,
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
        if let Ok(v) = std::env::var("SFOLTIRE_API_TOKEN") {
            let v = v.trim().to_string();
            cfg.api_token = (!v.is_empty()).then_some(v);
        }
        if let Ok(v) = std::env::var("SFOLTIRE_INDEX_ALLOWLIST") {
            cfg.index_allowlist = v
                .split([',', ':'])
                .map(str::trim)
                .filter(|path| !path.is_empty())
                .map(PathBuf::from)
                .collect();
        }
        if let Ok(v) = std::env::var("SFOLTIRE_THINKING_TOGGLE_MODE") {
            cfg.thinking_toggle_mode = ThinkingToggleMode::parse(&v).ok_or_else(|| {
                GatewayError::Config(format!(
                    "SFOLTIRE_THINKING_TOGGLE_MODE={v:?}: expected auto|tabby|openai_effort|ollama|none"
                ))
            })?;
        }
        if let Ok(v) = std::env::var("SFOLTIRE_UPSTREAM") {
            cfg.upstream_url = v.trim_end_matches('/').to_string();
        }
        if let Ok(v) = std::env::var("SFOLTIRE_EMBED_URL") {
            cfg.embed_url = v.trim_end_matches('/').to_string();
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
        if let Ok(v) = std::env::var("SFOLTIRE_LOG") {
            // handled by main via tracing-subscriber; kept for completeness
            let _ = v;
        }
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
        format!("{}/embeddings", self.embed_url)
    }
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
