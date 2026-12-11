//! CPU embedding client + asynchronous backfill worker.
//!
//! The embedding service (`:8082`, Harrier ONNX on CPU) is the slowest part of
//! writing a memory block: ~30–60 ms for a single text, more under load. Folding
//! therefore never embeds inline. Pruned blocks are inserted with
//! `embedding = NULL` immediately and handed to a bounded channel; a worker
//! batches them and fills the column in the background. Search skips rows without
//! embeddings for the vector leg but still sees them through FTS, trigram and
//! PageRank.

use std::time::Duration;

use pgvector::HalfVector;
use serde_json::Value;
use sqlx::PgPool;
use tokio::sync::mpsc;

use crate::config::Config;
use crate::db::store;
use crate::error::GatewayError;

#[derive(Clone)]
pub struct EmbedClient {
    http: reqwest::Client,
    url: String,
    model: String,
    dim: usize,
    batch: usize,
}

impl EmbedClient {
    pub fn from_config(cfg: &Config) -> Result<Self, GatewayError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        Ok(Self {
            http,
            url: cfg.embeddings_url(),
            model: cfg.embed_model.clone(),
            dim: cfg.embed_dim,
            batch: cfg.embed_batch.max(1),
        })
    }

    pub fn dimension(&self) -> usize {
        self.dim
    }

    /// Embed a batch, preserving input order and chunking by the service's
    /// advertised max batch size.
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
            return parse_embeddings(&payload, self.dim);
        }
        Err(GatewayError::Embed(
            last_err.unwrap_or_else(|| "embedding request failed".into()),
        ))
    }

    /// Cheap readiness probe (no model inference).
    pub async fn ping(&self) -> bool {
        let url = self.url.trim_end_matches("/embeddings").to_string() + "/models";
        match self
            .http
            .get(url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }
}

fn parse_embeddings(payload: &Value, dim: usize) -> Result<Vec<Vec<f32>>, GatewayError> {
    let data = payload
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| GatewayError::Embed(format!("missing data array: {payload}")))?;

    let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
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
        let mut v = Vec::with_capacity(embedding.len());
        for x in embedding {
            v.push(
                x.as_f64()
                    .ok_or_else(|| GatewayError::Embed("non-numeric embedding value".into()))?
                    as f32,
            );
        }
        if v.len() != dim {
            return Err(GatewayError::Embed(format!(
                "embedding has {} dims, expected {dim}",
                v.len()
            )));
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
/// lexically searchable, and a later `reindex --embed` fills it in).
pub fn spawn_embed_worker(
    pool: PgPool,
    client: EmbedClient,
    capacity: usize,
) -> mpsc::Sender<EmbedJob> {
    let (tx, rx) = mpsc::channel::<EmbedJob>(capacity);
    tokio::spawn(async move {
        embed_worker_loop(pool, client, rx).await;
    });
    tx
}

async fn embed_worker_loop(pool: PgPool, client: EmbedClient, mut rx: mpsc::Receiver<EmbedJob>) {
    let batch_size = 16;
    while let Some(first) = rx.recv().await {
        let mut jobs = vec![first];
        while jobs.len() < batch_size {
            match rx.try_recv() {
                Ok(job) => jobs.push(job),
                Err(_) => break,
            }
        }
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

async fn embed_batch(
    pool: &PgPool,
    client: &EmbedClient,
    jobs: &[EmbedJob],
) -> Result<(), GatewayError> {
    let texts: Vec<String> = jobs.iter().map(|j| j.text.clone()).collect();
    let vectors = client.embed_documents(&texts).await?;
    for (job, vector) in jobs.iter().zip(vectors.iter()) {
        let hv = HalfVector::from_f32_slice(vector);
        if let Err(e) = store::set_embedding(pool, &job.mem_id, &hv).await {
            tracing::warn!(mem_id = %job.mem_id, error = %e, "failed to store embedding");
        }
    }
    tracing::debug!(count = jobs.len(), "embedded memory blocks");
    Ok(())
}
