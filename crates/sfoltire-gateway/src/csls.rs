//! Cross-domain Similarity Local Scaling (CSLS) hubness mitigation in pure Rust.
//!
//! High-dimensional dense encoders (especially compact 0.6B models over
//! sub-chunks) exhibit hubness: generic narrative or boilerplate chunks sit
//! closer to arbitrary queries than specific target passages.
//!
//! For each vector space (`space_signature`), we embed a fixed 128-query
//! reference bank **once** through the *query* register (preserving model-family
//! query instructions such as `Instruct: ...\nQuery: ` for `InstructQueryOnly`,
//! never as documents) and cache those 128 vectors in `embed_query_bank`.
//!
//! A chunk's hubness baseline `hub_baseline(c)` is the mean of its top-10
//! cosine similarities against the query bank. At search time:
//!
//! ```text
//! csls_score(q, c) = cos(q, c) - lambda * hub_baseline(c)
//! ```
//!
//! Computing `hub_baseline` for 14K chunks is pure CPU dot-product math (~1–2 s
//! total, zero external BLAS, zero re-embedding of stored chunks).

use std::sync::{Arc, OnceLock};

use pgvector::HalfVector;
use sqlx::PgPool;
use tokio::sync::Mutex;

use crate::db::store;
use crate::embed::{to_storage_halfvec, EmbedClient, PG_EMBED_DIM};
use crate::error::GatewayError;

/// Default CSLS hubness penalty weight (`SFOLTIRE_CSLS_LAMBDA`).
pub const DEFAULT_CSLS_LAMBDA: f64 = 0.70;
pub const MIN_CSLS_LAMBDA: f64 = 0.0;
pub const MAX_CSLS_LAMBDA: f64 = 1.2;

/// Number of top query-bank similarities averaged into `hub_baseline`.
pub const CSLS_TOP_K: usize = 10;

/// Mixed-register static reference query bank (128 queries):
/// - Code search, symbols, and architecture (EN/ES)
/// - Debugging, errors, stack traces, and logs (EN/ES)
/// - Databases, indexing, deployment, and configuration (EN/ES)
/// - Conversational QA, entities, facts, and multi-hop associations (EN/ES)
pub const CSLS_QUERY_BANK: [&str; 128] = [
    // ── Code, symbols & architecture (32) ────────────────────────────────────
    "How is authentication token validation implemented?",
    "Where is the HTTP router configured and middleware attached?",
    "Find the function that parses JSON request bodies and handles errors",
    "How does the database connection pool manage transactions?",
    "Show the main entry point and CLI argument parsing",
    "Where are configuration defaults and environment variables loaded?",
    "How does streaming SSE framing handle chunk boundaries and keepalives?",
    "Find the retry and backoff logic for upstream HTTP calls",
    "How are file paths validated against directory traversal?",
    "Where is the background worker queue spawned and drained?",
    "How does tree-sitter extract function and struct definitions?",
    "Find the caching layer and TTL expiration policy",
    "How are concurrent requests synchronized with locks or channels?",
    "Where are database schema migrations executed at startup?",
    "How does text chunking split long documents with overlap?",
    "Find the serialization and deserialization structs for API responses",
    "How is rate limiting or request throttling enforced?",
    "Where are metrics, latency timings, and health checks computed?",
    "How does the tokenizer estimate prompt token counts?",
    "Find the graph traversal or PageRank scoring implementation",
    "How are duplicate entries detected and deduplicated?",
    "Where is graceful shutdown and signal handling implemented?",
    "How does the test harness spin up isolated fixtures?",
    "Find the HTML or UI rendering logic and event listeners",
    "Dónde se valida el token de autenticación en el servidor HTTP?",
    "Cómo se construye el pool de conexiones y las transacciones SQL?",
    "Qué módulo maneja el parseo de argumentos y la configuración inicial?",
    "Cómo se divide un archivo largo en fragmentos con solapamiento?",
    "Dónde se registra la telemetría y el estado de salud del servicio?",
    "Cómo funciona el reintento con backoff ante fallos del upstream?",
    "Dónde se definen los tipos de error y su mapeo a códigos HTTP?",
    "Cómo se sincroniza el estado compartido entre tareas asíncronas?",
    // ── Debugging, errors & logs (24) ────────────────────────────────────────
    "Why did the request fail with HTTP 400 context length exceeded?",
    "Connection refused or timeout while calling upstream server",
    "Database query deadlock or lock wait timeout exceeded",
    "Null pointer or panic unwrap on missing optional field",
    "Invalid UTF-8 byte boundary slice panic in string truncation",
    "Out of memory OOM killed during batch processing",
    "Foreign key constraint violation when inserting a new session",
    "JSON deserialization error missing required field in payload",
    "Permission denied reading or writing file in workspace",
    "TLS certificate verification failure on HTTPS request",
    "Index scan falling back to sequential scan in query plan",
    "Stream interrupted prematurely without finish reason stop",
    "Infinite loop or repeated tool call detected in agent trace",
    "Syntax error reported in parsed source file",
    "Mismatch between expected and returned embedding vector dimensions",
    "Slow query latency spike during concurrent indexing",
    "Por qué falla la consulta con error de sintaxis o timeout?",
    "Error de conexión rechazada al iniciar el servicio local",
    "Fallo al aplicar la migración de base de datos al arrancar",
    "Por qué se corta el stream SSE antes de terminar la respuesta?",
    "Error de memoria insuficiente al procesar lotes grandes",
    "Cómo diagnosticar un cuello de botella de CPU o latencia alta?",
    "Fallo en test de integración por condición de carrera",
    "Por qué devuelve resultados vacíos una búsqueda híbrida?",
    // ── Infrastructure, DB, Ops & Config (24) ────────────────────────────────
    "How to configure PostgreSQL HNSW index parameters and ef_search?",
    "Docker Compose setup with persistent volumes and healthchecks",
    "Environment variable to override the upstream model endpoint",
    "How to run unit tests and clippy lints in CI?",
    "Backup and restore procedure for the PostgreSQL database",
    "How to enable or disable background embedding generation?",
    "Configuring reverse proxy headers and CORS policy",
    "How to inspect table bloat and TOAST compression settings?",
    "Running the binary as a systemd service or background daemon",
    "How to rotate API keys and restrict bind addresses?",
    "Setting up watch directories for incremental file indexing",
    "How to tune batch size and concurrency for CPU inference?",
    "Cross-compiling release binaries for Linux, macOS, and Windows",
    "Troubleshooting port conflicts on local loopback services",
    "How to verify vector extension version and index usage?",
    "Managing disk usage and garbage collection of old sessions",
    "Cómo configurar las variables de entorno para el proxy local?",
    "Cómo respaldar y restaurar la base de datos antes de migrar?",
    "Cómo verificar el plan de ejecución con EXPLAIN ANALYZE?",
    "Cómo compilar el binario en modo release con todas las pruebas?",
    "Cómo configurar el contenedor Docker para usar pocos recursos?",
    "Cómo limpiar proyectos viejos y liberar espacio en disco?",
    "Cómo conectar un cliente externo al servidor MCP?",
    "Cómo medir el tiempo al primer token y el throughput?",
    // ── Conversational QA, entities, facts & associations (48) ───────────────
    "Who is the main character living in the coastal town?",
    "Which person traveled to the capital city last winter?",
    "What city is associated with the central bank headquarters?",
    "Where did the author spend their childhood summers?",
    "Which colleague proposed the new architecture during the meeting?",
    "When was the contract signed and what was the deadline?",
    "What book or novel did the speaker recommend reading?",
    "Which restaurant or cafe did they visit after the conference?",
    "What musical instrument does the protagonist play?",
    "Which university or research institute published the study?",
    "What medical condition or allergy was mentioned in the notes?",
    "Which train station or airport did the traveler depart from?",
    "What color and model is the vehicle described in the story?",
    "Who received the award for the best scientific paper?",
    "What language did the family speak at home?",
    "Which mountain range or river borders the village?",
    "What hobby or sport does the neighbor practice on weekends?",
    "Which company acquired the startup in the third quarter?",
    "What recipe or dish was prepared for the anniversary dinner?",
    "Who was responsible for approving the budget changes?",
    "What happened immediately after the power outage began?",
    "Which historical event is referenced in the opening chapter?",
    "What software tool or editor does the developer prefer?",
    "Where were the spare keys and emergency documents stored?",
    "Which pet animal accompanied the family on the road trip?",
    "What decision was made about relocating the office?",
    "Who sent the letter warning about the upcoming storm?",
    "Which museum or landmark did the tourists photograph?",
    "What price or salary figure was agreed upon in the email?",
    "Which flight number or hotel reservation was confirmed?",
    "What password policy or security rule applies to the account?",
    "Who won the chess tournament at the community center?",
    "Quién propuso el cambio de diseño en la reunión de equipo?",
    "En qué ciudad vive el protagonista y cerca de qué edificio?",
    "Cuándo vencía el plazo acordado para entregar el informe?",
    "Qué libro o artículo mencionó durante la conversación?",
    "Dónde se guardaron los documentos originales del proyecto?",
    "Cuál fue el motivo principal de la cancelación del viaje?",
    "Qué restaurante eligieron para celebrar el aniversario?",
    "Quién quedó a cargo de revisar la versión final?",
    "Qué instrumento musical tocaba en su juventud?",
    "En qué universidad estudió y qué carrera eligió?",
    "Cuál es la preferencia del usuario respecto al formato de salida?",
    "Qué evento ocurrió justo antes de que cambiaran de residencia?",
    "Qué empresa fabricó el equipo mencionado en el reporte?",
    "Con quién se reunió el martes por la tarde?",
    "Qué diagnóstico o recomendación médica recibió?",
    "Cuál era el presupuesto total aprobado para la campaña?",
];

/// Cached unit-norm query bank for one embedding vector space.
#[derive(Debug, Clone)]
pub struct QueryBank {
    space_signature: String,
    /// Each entry has length `PG_EMBED_DIM` (`1024`) and unit L2 norm.
    vectors: Vec<Vec<f32>>,
}

impl QueryBank {
    pub fn from_halfvecs(space_signature: String, hvs: &[HalfVector]) -> Self {
        let vectors = hvs
            .iter()
            .map(|hv| {
                let mut v = vec![0.0f32; PG_EMBED_DIM];
                let slice = hv.as_slice();
                let n = slice.len().min(PG_EMBED_DIM);
                for (dst, src) in v[..n].iter_mut().zip(slice[..n].iter()) {
                    *dst = src.to_f32();
                }
                v
            })
            .collect();
        Self {
            space_signature,
            vectors,
        }
    }

    pub fn space_signature(&self) -> &str {
        &self.space_signature
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Mean of the top-`CSLS_TOP_K` cosine similarities between a unit-norm
    /// chunk vector (`PG_EMBED_DIM`) and the query bank. Zero heap allocations.
    pub fn hub_baseline(&self, unit_chunk: &[f32]) -> f32 {
        if self.vectors.is_empty() || unit_chunk.is_empty() {
            return 0.0;
        }
        let k = CSLS_TOP_K.min(self.vectors.len());
        let mut top = [f32::NEG_INFINITY; CSLS_TOP_K];
        let mut min_idx = 0usize;
        let mut min_val = f32::NEG_INFINITY;

        for q in &self.vectors {
            let dot = dot_product(unit_chunk, q);
            if dot > min_val {
                top[min_idx] = dot;
                min_idx = 0;
                min_val = top[0];
                for (i, &val) in top[..k].iter().enumerate().skip(1) {
                    if val < min_val {
                        min_val = val;
                        min_idx = i;
                    }
                }
            }
        }

        let mut sum = 0.0f32;
        let mut count = 0usize;
        for &val in &top[..k] {
            if val.is_finite() {
                sum += val;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    }

    /// Convenience wrapper for a stored `HalfVector` (converts on the stack).
    pub fn hub_baseline_halfvec(&self, hv: &HalfVector) -> f32 {
        let mut buf = [0.0f32; PG_EMBED_DIM];
        let slice = hv.as_slice();
        let n = slice.len().min(PG_EMBED_DIM);
        for (dst, src) in buf[..n].iter_mut().zip(slice[..n].iter()) {
            *dst = src.to_f32();
        }
        self.hub_baseline(&buf[..n])
    }
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Ensure the 128-query CSLS reference bank exists in `embed_query_bank` for
/// the active embedder's `space_signature`, embedding it **once** through the
/// query register (`EmbedClient::embed_queries`) if not yet cached.
pub async fn ensure_query_bank(
    pool: &PgPool,
    client: &EmbedClient,
) -> Result<Option<Arc<QueryBank>>, GatewayError> {
    static INIT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = INIT_LOCK.get_or_init(|| Mutex::new(())).lock().await;

    let mut sig = client.space_signature();
    if sig.is_empty() || sig.eq_ignore_ascii_case("auto") {
        let tel = client.probe_telemetry().await;
        if let Some(s) = tel.space_signature {
            sig = s;
        }
    }
    if sig.is_empty() || sig.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }

    let cached = store::load_embed_query_bank(pool, &sig).await?;
    if cached.len() == CSLS_QUERY_BANK.len() {
        return Ok(Some(Arc::new(QueryBank::from_halfvecs(sig, &cached))));
    }

    let queries: Vec<String> = CSLS_QUERY_BANK.iter().map(|s| (*s).to_string()).collect();
    let raw_vectors = client.embed_queries(&queries).await?;
    if raw_vectors.len() != queries.len() {
        return Err(GatewayError::Embed(format!(
            "CSLS query bank count mismatch: sent {}, received {}",
            queries.len(),
            raw_vectors.len()
        )));
    }
    let hvs: Vec<HalfVector> = raw_vectors
        .iter()
        .map(|v| to_storage_halfvec(v).0)
        .collect();
    store::save_embed_query_bank(pool, &sig, &hvs).await?;
    tracing::info!(
        space_signature = %sig,
        queries = hvs.len(),
        "cached CSLS query-register reference bank in PostgreSQL"
    );
    Ok(Some(Arc::new(QueryBank::from_halfvecs(sig, &hvs))))
}

/// Pure-CPU backfill of `memory_block_chunks.hub_baseline` for existing rows
/// where `hub_baseline IS NULL`. Reads stored vectors from Postgres in batches
/// and computes top-10 cosine averages without calling the embedder.
pub async fn backfill_missing_hub_baselines(
    pool: &PgPool,
    bank: Arc<QueryBank>,
) -> Result<usize, GatewayError> {
    if bank.is_empty() {
        return Ok(0);
    }
    const BATCH_SIZE: i64 = 1_000;
    let mut total_updated = 0usize;

    loop {
        let pending = store::fetch_chunks_missing_hub_baseline(pool, BATCH_SIZE).await?;
        if pending.is_empty() {
            break;
        }
        let bank_ref = Arc::clone(&bank);
        let updates = tokio::task::spawn_blocking(move || {
            pending
                .into_iter()
                .map(|(block_id, chunk_idx, hv)| {
                    let hub = bank_ref.hub_baseline_halfvec(&hv);
                    (block_id, chunk_idx, hub)
                })
                .collect::<Vec<(String, i16, f32)>>()
        })
        .await
        .map_err(|e| GatewayError::Embed(format!("hub_baseline worker panicked: {e}")))?;

        let updated = store::update_chunk_hub_baselines(pool, &updates).await? as usize;
        total_updated += updated;
        if updates.len() < BATCH_SIZE as usize || updated == 0 {
            break;
        }
    }
    Ok(total_updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn query_bank_has_128_unique_non_empty_entries() {
        assert_eq!(CSLS_QUERY_BANK.len(), 128);
        let mut seen = HashSet::new();
        for q in CSLS_QUERY_BANK {
            let trimmed = q.trim();
            assert!(!trimmed.is_empty(), "empty query in CSLS_QUERY_BANK");
            assert!(
                seen.insert(trimmed),
                "duplicate query in CSLS_QUERY_BANK: {trimmed}"
            );
        }
    }

    #[test]
    fn hub_baseline_penalizes_hub_more_than_specific_vector() {
        // Construct 20 unit queries concentrated around axis 0 (+ small noise on other axes).
        let mut hvs = Vec::new();
        for i in 0..20usize {
            let mut v = vec![0.0f32; PG_EMBED_DIM];
            v[0] = 0.9;
            v[1 + (i % 10)] = 0.43589;
            hvs.push(to_storage_halfvec(&v).0);
        }
        let bank = QueryBank::from_halfvecs("test-space".to_string(), &hvs);

        // A hub chunk aligned with axis 0 matches all queries strongly.
        let mut hub_vec = vec![0.0f32; PG_EMBED_DIM];
        hub_vec[0] = 1.0;
        let hub_hv = to_storage_halfvec(&hub_vec).0;

        // A specific chunk orthogonal to axis 0 has ~0 hubness.
        let mut spec_vec = vec![0.0f32; PG_EMBED_DIM];
        spec_vec[500] = 1.0;
        let spec_hv = to_storage_halfvec(&spec_vec).0;

        let hub_score = bank.hub_baseline_halfvec(&hub_hv);
        let spec_score = bank.hub_baseline_halfvec(&spec_hv);
        assert!(
            hub_score > 0.85,
            "expected hub vector baseline > 0.85, got {hub_score}"
        );
        assert!(
            spec_score.abs() < 1e-4,
            "expected specific orthogonal vector baseline ~0, got {spec_score}"
        );

        // Verify halfvec helper matches f32 slice helper.
        let mut hub_f32 = vec![0.0f32; PG_EMBED_DIM];
        hub_f32[0] = 1.0;
        assert!((hub_score - bank.hub_baseline(&hub_f32)).abs() < 1e-3);
    }
}
