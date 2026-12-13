//! CPU/GPU embedding client + universal 1024d cosine-invariant storage +
//! asynchronous backfill worker + live embedder `/health` telemetry.
//!
//! Storage geometry (`PG_EMBED_DIM = 1024`):
//! * Native 1024d models (Harrier-OSS-0.6B, Qwen3-Embedding-0.6B, BGE-M3) store
//!   100% of their L2 energy with zero CPU inference overhead over 512d slicing.
//! * Smaller models (e.g. 384d MiniLM, 512d legacy, 768d `nomic-embed-text`) are
//!   L2-normalised first and zero-padded to 1024d, preserving exact cosine
//!   similarity: `<[u, 0], [v, 0]> / (||[u, 0]|| ||[v, 0]||) == <u, v> / (||u|| ||v||)`.
//! * Larger models (>1024d) are sliced to 1024d and L2-renormalised.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use pgvector::HalfVector;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::PgPool;
use tokio::sync::mpsc;

use crate::config::{normalize_v1_base_url, Config};
use crate::db::store;
use crate::error::GatewayError;

/// Canonical PostgreSQL `halfvec(1024)` column width.
pub const PG_EMBED_DIM: usize = 1024;

/// Normalize any non-empty vector to a unit-norm `HalfVector` of width
/// `PG_EMBED_DIM` (`1024`), returning `(halfvec, raw_source_dim)`.
pub fn to_storage_halfvec(raw: &[f32]) -> (HalfVector, i16) {
    let raw_dim = raw.len().min(i16::MAX as usize) as i16;
    let mut out = vec![0.0f32; PG_EMBED_DIM];
    if raw.is_empty() {
        return (HalfVector::from_f32_slice(&out), 0);
    }

    let copy_len = raw.len().min(PG_EMBED_DIM);
    out[..copy_len].copy_from_slice(&raw[..copy_len]);
    let norm = out[..copy_len].iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 && norm.is_finite() {
        for x in &mut out[..copy_len] {
            *x /= norm;
        }
    }
    (HalfVector::from_f32_slice(&out), raw_dim)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmbedderTelemetry {
    pub ok: bool,
    pub url: String,
    pub requested_dim: usize,
    pub storage_dim: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rss_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_dim: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uptime_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_entries: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_hits: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_memory_hits: Option<u64>,
    pub gateway_embedded_total: u64,
    pub gateway_inflight_batches: u64,
}

#[derive(Default)]
struct ClientCounters {
    embedded_total: AtomicU64,
    inflight_batches: AtomicU64,
}

#[derive(Clone)]
pub struct EmbedClient {
    http: reqwest::Client,
    url: String,
    root_url: String,
    model: String,
    dim: usize,
    batch: usize,
    counters: Arc<ClientCounters>,
}

impl EmbedClient {
    pub fn from_config(cfg: &Config) -> Result<Self, GatewayError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        let base_v1 = normalize_v1_base_url(&cfg.embed_url);
        let root_url = base_v1
            .strip_suffix("/v1")
            .unwrap_or(&base_v1)
            .trim_end_matches('/')
            .to_string();
        Ok(Self {
            http,
            url: format!("{base_v1}/embeddings"),
            root_url,
            model: cfg.embed_model.clone(),
            dim: cfg.embed_dim.max(1),
            batch: cfg.embed_batch.max(1),
            counters: Arc::new(ClientCounters::default()),
        })
    }

    pub fn dimension(&self) -> usize {
        self.dim
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn embedded_total(&self) -> u64 {
        self.counters.embedded_total.load(Ordering::Relaxed)
    }

    pub fn inflight_batches(&self) -> u64 {
        self.counters.inflight_batches.load(Ordering::Relaxed)
    }

    /// Embed a batch, preserving input order and chunking by the service's
    /// configured max batch size.
    pub async fn embed(
        &self,
        inputs: &[String],
        input_type: &str,
    ) -> Result<Vec<Vec<f32>>, GatewayError> {
        let mut out = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(self.batch.max(1)) {
            let mut vectors = self.embed_chunk(chunk, input_type).await?;
            out.append(&mut vectors);
        }
        Ok(out)
    }

    pub async fn embed_query(&self, text: &str) -> Result<Vec<f32>, GatewayError> {
        let mut v = self.embed(&[text.to_string()], "query").await?;
        v.pop()
            .ok_or_else(|| GatewayError::Embed("empty embedding response".into()))
    }

    pub async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, GatewayError> {
        self.embed(texts, "document").await
    }

    async fn embed_chunk(
        &self,
        inputs: &[String],
        input_type: &str,
    ) -> Result<Vec<Vec<f32>>, GatewayError> {
        struct InflightGuard<'a>(&'a AtomicU64);
        impl Drop for InflightGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        self.counters
            .inflight_batches
            .fetch_add(1, Ordering::Relaxed);
        let _guard = InflightGuard(&self.counters.inflight_batches);

        let body = serde_json::json!({
            "model": self.model,
            "input": inputs,
            "dimensions": self.dim,
            "encoding_format": "float",
            "input_type": input_type,
        });

        let mut last_err: Option<String> = None;
        for attempt in 0..3u32 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(150 * (1 << attempt))).await;
            }
            let response = match self.http.post(&self.url).json(&body).send().await {
                Ok(r) => r,
                Err(e) => {
                    last_err = Some(format!("request failed: {e}"));
                    continue;
                }
            };
            let status = response.status();
            if status.is_server_error() {
                last_err = Some(format!("status {status}"));
                continue;
            }
            let payload: Value = response.json().await?;
            if !status.is_success() {
                return Err(GatewayError::Embed(format!(
                    "embedding service returned {status}: {payload}"
                )));
            }
            let parsed = parse_embeddings(&payload)?;
            self.counters
                .embedded_total
                .fetch_add(parsed.len() as u64, Ordering::Relaxed);
            return Ok(parsed);
        }
        Err(GatewayError::Embed(
            last_err.unwrap_or_else(|| "embedding request failed".into()),
        ))
    }

    /// Cheap readiness probe (no model inference).
    pub async fn ping(&self) -> bool {
        self.probe_telemetry().await.ok
    }

    /// Rich embedder telemetry probe: queries `<root>/health` first (capturing
    /// Harrier ONNX CPU RSS, threads, device, native dimension, and cache stats)
    /// and falls back to OpenAI-compatible `<base>/models`.
    pub async fn probe_telemetry(&self) -> EmbedderTelemetry {
        let mut tel = EmbedderTelemetry {
            ok: false,
            url: self.url.clone(),
            requested_dim: self.dim,
            storage_dim: PG_EMBED_DIM,
            model: Some(self.model.clone()),
            gateway_embedded_total: self.embedded_total(),
            gateway_inflight_batches: self.inflight_batches(),
            ..Default::default()
        };

        let health_url = format!("{}/health", self.root_url);
        if let Ok(resp) = self
            .http
            .get(&health_url)
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            if resp.status().is_success() {
                tel.ok = true;
                if let Ok(v) = resp.json::<Value>().await {
                    if let Some(m) = v.get("model").and_then(Value::as_str) {
                        tel.model = Some(m.to_string());
                    }
                    tel.runtime = v.get("runtime").and_then(Value::as_str).map(str::to_string);
                    tel.device = v.get("device").and_then(Value::as_str).map(str::to_string);
                    tel.threads = v.get("threads").and_then(Value::as_u64).map(|n| n as u32);
                    tel.rss_mb = v.get("rss_mb").and_then(Value::as_f64);
                    tel.native_dim = v
                        .get("dimensions")
                        .or_else(|| v.get("dim"))
                        .and_then(Value::as_u64)
                        .map(|n| n as usize);
                    tel.max_tokens = v
                        .get("max_tokens")
                        .and_then(Value::as_u64)
                        .map(|n| n as usize);
                    tel.uptime_seconds = v.get("uptime_seconds").and_then(Value::as_f64);
                    if let Some(cache) = v.get("cache").and_then(Value::as_object) {
                        tel.cache_entries = cache.get("entries").and_then(Value::as_u64);
                        tel.cache_hits = cache.get("hits").and_then(Value::as_u64);
                        tel.cache_memory_hits = cache.get("memory_hits").and_then(Value::as_u64);
                    }
                }
                return tel;
            }
        }

        let models_url = format!("{}/models", self.url.trim_end_matches("/embeddings"));
        if let Ok(resp) = self
            .http
            .get(&models_url)
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            if resp.status().is_success() {
                tel.ok = true;
                if let Ok(v) = resp.json::<Value>().await {
                    if let Some(first_id) = v
                        .get("data")
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(|m| m.get("id"))
                        .and_then(Value::as_str)
                    {
                        tel.model = Some(first_id.to_string());
                    }
                }
            }
        }
        tel
    }
}

fn parse_embeddings(payload: &Value) -> Result<Vec<Vec<f32>>, GatewayError> {
    let data = payload
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| GatewayError::Embed(format!("missing data array: {payload}")))?;

    let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
    let mut expected_len: Option<usize> = None;
    for (fallback, item) in data.iter().enumerate() {
        let index = item
            .get("index")
            .and_then(|i| i.as_u64())
            .map(|i| i as usize)
            .unwrap_or(fallback);
        let embedding = item
            .get("embedding")
            .and_then(|e| e.as_array())
            .ok_or_else(|| GatewayError::Embed("missing embedding array".into()))?;
        if embedding.is_empty() {
            return Err(GatewayError::Embed("empty embedding vector".into()));
        }
        let mut v = Vec::with_capacity(embedding.len());
        for x in embedding {
            v.push(
                x.as_f64()
                    .ok_or_else(|| GatewayError::Embed("non-numeric embedding value".into()))?
                    as f32,
            );
        }
        if let Some(exp) = expected_len {
            if v.len() != exp {
                return Err(GatewayError::Embed(format!(
                    "inconsistent batch embedding dims: {} vs {exp}",
                    v.len()
                )));
            }
        } else {
            expected_len = Some(v.len());
        }
        indexed.push((index, v));
    }
    indexed.sort_by_key(|(i, _)| *i);
    Ok(indexed.into_iter().map(|(_, v)| v).collect())
}

// ── async backfill ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct EmbedJob {
    pub mem_id: String,
    pub text: String,
}

/// Spawn the background embedder. Returns the bounded sender: `try_send` never
/// blocks the request path, and a full queue drops work (the block stays
/// lexically searchable, and a later `reindex --embed` or backfill fills it in).
pub fn spawn_embed_worker(
    pool: PgPool,
    client: Arc<std::sync::RwLock<Option<EmbedClient>>>,
    capacity: usize,
) -> mpsc::Sender<EmbedJob> {
    let (tx, rx) = mpsc::channel::<EmbedJob>(capacity);
    tokio::spawn(async move {
        embed_worker_loop(pool, client, rx).await;
    });
    tx
}

async fn embed_worker_loop(
    pool: PgPool,
    client_slot: Arc<std::sync::RwLock<Option<EmbedClient>>>,
    mut rx: mpsc::Receiver<EmbedJob>,
) {
    let batch_size = 16;
    while let Some(first) = rx.recv().await {
        let mut jobs = vec![first];
        while jobs.len() < batch_size {
            match rx.try_recv() {
                Ok(job) => jobs.push(job),
                Err(_) => break,
            }
        }
        let active_client = client_slot.read().ok().and_then(|g| g.clone());
        let Some(client) = active_client else {
            continue;
        };
        if let Err(e) = embed_batch(&pool, &client, &jobs).await {
            tracing::warn!(error = %e, count = jobs.len(), "embedding batch failed; retrying once");
            tokio::time::sleep(Duration::from_millis(400)).await;
            if let Err(e) = embed_batch(&pool, &client, &jobs).await {
                tracing::warn!(error = %e, count = jobs.len(), "embedding batch dropped");
            }
        }
    }
    tracing::debug!("embed worker stopped");
}

pub async fn embed_batch(
    pool: &PgPool,
    client: &EmbedClient,
    jobs: &[EmbedJob],
) -> Result<(), GatewayError> {
    let texts: Vec<String> = jobs.iter().map(|j| j.text.clone()).collect();
    let vectors = client.embed_documents(&texts).await?;
    for (job, vector) in jobs.iter().zip(vectors.iter()) {
        let (hv, raw_dim) = to_storage_halfvec(vector);
        if let Err(e) = store::set_embedding_with_dim(pool, &job.mem_id, &hv, raw_dim).await {
            tracing::warn!(mem_id = %job.mem_id, error = %e, "failed to store embedding");
        }
    }
    tracing::debug!(count = jobs.len(), "embedded memory blocks");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_padding_preserves_exact_cosine_similarity() {
        let a = vec![0.6f32, 0.8, -0.5, 0.2];
        let b = vec![-0.3f32, 0.9, 0.1, 0.4];
        let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cos_orig: f32 =
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>() / (norm_a * norm_b);

        let (ha, dim_a) = to_storage_halfvec(&a);
        let (hb, dim_b) = to_storage_halfvec(&b);
        assert_eq!(dim_a, 4);
        assert_eq!(dim_b, 4);
        assert_eq!(ha.as_slice().len(), PG_EMBED_DIM);
        assert_eq!(hb.as_slice().len(), PG_EMBED_DIM);

        let dot_padded: f32 = ha
            .as_slice()
            .iter()
            .zip(hb.as_slice().iter())
            .map(|(x, y)| x.to_f32() * y.to_f32())
            .sum();
        assert!(
            (dot_padded - cos_orig).abs() < 2e-3,
            "padded cosine {dot_padded} != original {cos_orig}"
        );
    }
}
