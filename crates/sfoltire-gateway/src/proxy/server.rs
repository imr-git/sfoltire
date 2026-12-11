//! axum HTTP surface.
//!
//! Two kinds of endpoints:
//!
//! * **proxy** — `/v1/chat/completions`, `/v1/models`: OpenAI-compatible
//!   pass-through with ReFold pruning on the way in and SSE telemetry on the way
//!   out. Everything else in the JSON body (temperature, tools, stream_options…)
//!   is forwarded untouched; only `messages` is rewritten.
//! * **memory** — `/v1/search`, `/v1/memory/{id}`, `/v1/truth`, `/v1/index`,
//!   `/v1/sessions`…: the same operations the MCP tools expose, over HTTP so the
//!   system can be exercised and benchmarked without an MCP client.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use pgvector::HalfVector;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use sfoltire_core::{strip_hanzi, SemanticLoop};

use crate::db::introspect;
use crate::db::models::{NewFact, TruthAnswer};
use crate::error::GatewayError;
use crate::proxy::loop_break::{distill, ReasoningTracker};
use crate::proxy::rescue::rescue_blank_length;
use crate::proxy::sse::SseTelemetry;
use crate::service::{SearchRequest, UsageReport};
use crate::web;
use crate::Gateway;

pub fn router(gateway: Gateway) -> Router {
    let token = gateway
        .cfg
        .api_token
        .clone()
        .filter(|token| !token.trim().is_empty());

    let mut app = Router::new()
        .route("/", get(web::index))
        .route("/index.html", get(web::index))
        .route("/styles.css", get(web::styles))
        .route("/app.js", get(web::app_js))
        .route("/favicon.ico", get(web::favicon))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/projects", get(list_projects))
        .route("/v1/sessions", get(list_sessions).post(create_session))
        .route("/v1/sessions/clear", post(clear_sessions))
        .route("/v1/sessions/{id}", delete(delete_session))
        .route("/v1/sessions/{id}/messages", get(session_messages))
        .route("/v1/blocks", get(list_blocks))
        .route("/v1/blocks/{mem_id}", delete(delete_block))
        .route("/v1/diagnostics", post(diagnostics))
        .route("/v1/search", post(search))
        .route("/v1/memory/{mem_id}", get(recall))
        .route("/v1/truth", get(truth_get).post(truth_report))
        .route("/v1/index", post(index_project))
        .layer(TraceLayer::new_for_http())
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        );

    if let Some(token) = token {
        app = app.layer(middleware::from_fn_with_state(token, require_token));
    }

    app.with_state(gateway)
}

/// Routes that stay reachable without the bearer token: liveness and the static
/// shell. The shell is public so the browser can load `app.js` and prompt.
fn public_path(path: &str) -> bool {
    matches!(
        path,
        "/" | "/index.html" | "/styles.css" | "/app.js" | "/favicon.ico" | "/health"
    )
}

async fn require_token(State(token): State<String>, request: Request, next: Next) -> Response {
    if request.method() == Method::OPTIONS || public_path(request.uri().path()) {
        return next.run(request).await;
    }
    let authorized = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(|value| value.trim() == token)
        .unwrap_or(false);
    if authorized {
        return next.run(request).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({
            "error": {
                "type": "sfoltire_gateway_error",
                "message": "missing or invalid bearer token",
            }
        })),
    )
        .into_response()
}

// ── health / models ─────────────────────────────────────────────────────────

async fn health(State(gw): State<Gateway>) -> Response {
    let db_ok = sqlx::query_scalar::<_, i32>("SELECT 1")
        .fetch_one(&gw.pool)
        .await
        .is_ok();
    let project = gw.cfg.project.clone();
    let blocks = crate::db::store::count_memory_blocks(&gw.pool, &project)
        .await
        .unwrap_or(-1);
    let embeddings = crate::db::store::count_embeddings(&gw.pool, &project)
        .await
        .unwrap_or(-1);
    let edges = crate::db::store::count_edges(&gw.pool, &project)
        .await
        .unwrap_or(-1);

    let (pending, db_size, upstream_model, embed_ok) = tokio::join!(
        introspect::pending_embeddings(&gw.pool, &project),
        introspect::db_size_bytes(&gw.pool),
        cached_upstream_model(&gw),
        cached_embed_ok(&gw),
    );
    let pending = pending.unwrap_or(-1);
    let db_size = db_size.unwrap_or(-1);

    let status = if db_ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "status": if db_ok { "ok" } else { "degraded" },
            "version": env!("CARGO_PKG_VERSION"),
            "db": {
                "ok": db_ok,
                "url_port": 5433,
                "size_bytes": db_size,
            },
            "upstream": {
                "url": gw.cfg.upstream_url,
                "proxied": true,
                "model": upstream_model,
            },
            "upstream_model": upstream_model,
            "embedding": {
                "ok": embed_ok,
                "enabled": gw.embed.is_some(),
                "url": gw.cfg.embed_url,
                "dim": gw.cfg.embed_dim,
            },
            "embedding_pending_blocks": pending,
            "db_size_bytes": db_size,
            "reasoning_adapter": gw.adapter.name(),
            "project": gw.cfg.project,
            "memory": { "blocks": blocks, "embeddings": embeddings, "edges": edges },
            "active_flags": {
                "refold_stride": gw.cfg.refold.stride,
                "pending_max_chars": gw.cfg.refold.pending_max_chars,
                "query_guard": gw.cfg.refold.query_guard,
                "query_guard_graph": gw.cfg.refold.query_guard_graph,
                "coordinated_epoch": gw.cfg.refold.coordinated_epoch,
                "loop_break": gw.cfg.loop_break,
                "length_rescue": gw.cfg.length_rescue,
                "clean_alias": gw.cfg.clean_alias,
                "watch_roots": gw.watch_roots(),
            },
        })),
    )
        .into_response()
}

/// Ask the upstream which model is loaded. TabbyAPI answers `/v1/model`;
/// `/v1/models` is the OpenAI-compatible fallback. A slow or missing upstream
/// must not delay health beyond ~1.5 s.
async fn fetch_upstream_model(gw: &Gateway) -> Option<String> {
    let timeout = Duration::from_millis(1500);
    if let Ok(response) = gw
        .http
        .get(format!("{}/model", gw.cfg.upstream_url))
        .timeout(timeout)
        .send()
        .await
    {
        if response.status().is_success() {
            if let Ok(value) = response.json::<Value>().await {
                if let Some(model) = model_from_value(&value) {
                    return Some(model);
                }
            }
        }
    }

    let response = gw
        .http
        .get(format!("{}/models", gw.cfg.upstream_url))
        .timeout(timeout)
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let value: Value = response.json().await.ok()?;
    value
        .get("data")
        .and_then(|data| data.as_array())
        .and_then(|rows| rows.first())
        .and_then(model_from_value)
}

fn model_from_value(value: &Value) -> Option<String> {
    value
        .get("id")
        .and_then(|v| v.as_str())
        .or_else(|| value.get("model_name").and_then(|v| v.as_str()))
        .or_else(|| value.get("model").and_then(|v| v.as_str()))
        .map(str::to_string)
}

/// Health is polled continuously by the UI, so upstream metadata and embedder
/// reachability are cached. Diagnostics bypass these and always probe live.
const UPSTREAM_MODEL_TTL: Duration = Duration::from_secs(60);
const EMBED_PING_TTL: Duration = Duration::from_secs(20);

async fn cached_upstream_model(gw: &Gateway) -> Option<String> {
    if let Ok(guard) = gw.upstream_model_cache.lock() {
        if let Some((at, value)) = guard.as_ref() {
            if at.elapsed() < UPSTREAM_MODEL_TTL {
                return value.clone();
            }
        }
    }
    let value = fetch_upstream_model(gw).await;
    if let Ok(mut guard) = gw.upstream_model_cache.lock() {
        *guard = Some((Instant::now(), value.clone()));
    }
    value
}

async fn cached_embed_ok(gw: &Gateway) -> bool {
    if let Ok(guard) = gw.embed_ping_cache.lock() {
        if let Some((at, ok)) = guard.as_ref() {
            if at.elapsed() < EMBED_PING_TTL {
                return *ok;
            }
        }
    }
    let ok = match &gw.embed {
        Some(client) => client.ping().await,
        None => false,
    };
    if let Ok(mut guard) = gw.embed_ping_cache.lock() {
        *guard = Some((Instant::now(), ok));
    }
    ok
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

/// Non-destructive four-subsystem check: read-only SQL + HNSW probe, one
/// embedding, one upstream metadata call, one hybrid search. Nothing is
/// written, so `truth_facts` and `memory_blocks` are untouched.
async fn diagnostics(State(gw): State<Gateway>) -> Response {
    let (postgres, harrier, tabby, search) = tokio::join!(
        postgres_diagnostics(&gw),
        harrier_diagnostics(&gw),
        tabby_diagnostics(&gw),
        search_diagnostics(&gw),
    );
    let ok = postgres.0 && harrier.0 && tabby.0 && search.0;
    let status = if ok {
        "ok"
    } else if postgres.0 {
        "degraded"
    } else {
        "down"
    };
    Json(json!({
        "status": status,
        "ok": ok,
        "postgres": postgres.1,
        "harrier": harrier.1,
        "tabby": tabby.1,
        "search": search.1,
    }))
    .into_response()
}

async fn postgres_diagnostics(gw: &Gateway) -> (bool, Value) {
    let version = introspect::server_version(&gw.pool).await;
    let pgvector = introspect::pgvector_version(&gw.pool)
        .await
        .unwrap_or_default();

    let mut probe = vec![0f32; gw.cfg.embed_dim.max(1)];
    if let Some(first) = probe.first_mut() {
        *first = 1.0;
    }
    let probe = HalfVector::from_f32_slice(&probe);
    let leg = Instant::now();
    let rows = introspect::hnsw_probe(&gw.pool, &gw.cfg.project, &probe, 5).await;
    let hnsw_ms = round2(leg.elapsed().as_secs_f64() * 1000.0);

    match (version, rows) {
        (Ok(version), Ok(rows)) => (
            true,
            json!({
                "ok": true,
                "version": version,
                "pgvector": pgvector,
                "hnsw_ms": hnsw_ms,
                "hnsw_rows": rows,
            }),
        ),
        (version, rows) => {
            let error = version
                .err()
                .map(|e| e.to_string())
                .or_else(|| rows.err().map(|e| e.to_string()))
                .unwrap_or_else(|| "unknown error".to_string());
            (false, json!({"ok": false, "error": error}))
        }
    }
}

async fn harrier_diagnostics(gw: &Gateway) -> (bool, Value) {
    let Some(client) = &gw.embed else {
        return (
            false,
            json!({"ok": false, "enabled": false, "error": "embedding disabled"}),
        );
    };
    let started = Instant::now();
    match client.embed_query("sfoltire live diagnostics probe").await {
        Ok(vector) => {
            let latency = round2(started.elapsed().as_secs_f64() * 1000.0);
            let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt() as f64;
            let dim = vector.len();
            let ok = dim == gw.cfg.embed_dim && (norm - 1.0).abs() < 0.1;
            (
                ok,
                json!({
                    "ok": ok,
                    "enabled": true,
                    "dim": dim,
                    "expected_dim": gw.cfg.embed_dim,
                    "l2_norm": round4(norm),
                    "latency_ms": latency,
                }),
            )
        }
        Err(error) => (
            false,
            json!({"ok": false, "enabled": true, "error": error.to_string()}),
        ),
    }
}

async fn tabby_diagnostics(gw: &Gateway) -> (bool, Value) {
    let started = Instant::now();
    match fetch_upstream_model(gw).await {
        Some(model) => {
            let latency = round2(started.elapsed().as_secs_f64() * 1000.0);
            (
                true,
                json!({"ok": true, "model": model, "latency_ms": latency}),
            )
        }
        None => (
            false,
            json!({"ok": false, "error": "upstream /v1/model unreachable"}),
        ),
    }
}

async fn search_diagnostics(gw: &Gateway) -> (bool, Value) {
    let request = SearchRequest {
        query: "context gateway episodic memory".to_string(),
        project: Some(gw.cfg.project.clone()),
        top_k: Some(5),
        source_kinds: None,
        path_prefix: None,
        include_ppr: true,
    };
    match gw.search_timed(request).await {
        Ok((hits, timings)) => (
            true,
            json!({
                "ok": true,
                "hits": hits.len(),
                "total_ms": round2(timings.total_ms),
                "query_embed_ms": round2(timings.query_embed_ms),
                "fts_ms": round2(timings.fts_ms),
                "trgm_ms": round2(timings.trgm_ms),
                "vector_ms": round2(timings.vector_ms),
                "ppr_ms": round2(timings.ppr_ms),
                "hydrate_ms": round2(timings.hydrate_ms),
            }),
        ),
        Err(error) => (false, json!({"ok": false, "error": error.to_string()})),
    }
}

async fn list_models(State(gw): State<Gateway>) -> Result<Response, GatewayError> {
    let response = gw
        .http
        .get(format!("{}/models", gw.cfg.upstream_url))
        .send()
        .await?;
    forward_json(response).await
}

async fn forward_json(response: reqwest::Response) -> Result<Response, GatewayError> {
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(GatewayError::Upstream {
            status: status.as_u16(),
            body,
        });
    }
    let value: Value = response.json().await?;
    Ok(Json(value).into_response())
}

// ── sessions ────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct CreateSessionBody {
    project: Option<String>,
    model: Option<String>,
}

async fn create_session(
    State(gw): State<Gateway>,
    Json(body): Json<CreateSessionBody>,
) -> Result<Response, GatewayError> {
    let project = body.project.unwrap_or_else(|| gw.cfg.project.clone());
    let model = body.model.unwrap_or_else(|| "qwen4".to_string());
    let session = crate::db::store::create_session(&gw.pool, &project, &model).await?;
    Ok((StatusCode::CREATED, Json(session)).into_response())
}

async fn session_messages(
    State(gw): State<Gateway>,
    Path(id): Path<String>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<Response, GatewayError> {
    let id =
        Uuid::parse_str(&id).map_err(|_| GatewayError::bad_request("session id must be a uuid"))?;
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(100)
        .clamp(1, 1000);
    let messages = crate::db::store::messages_for_session(&gw.pool, id, limit).await?;
    Ok(Json(json!({ "session_id": id, "messages": messages })).into_response())
}

async fn delete_session(
    State(gw): State<Gateway>,
    Path(id): Path<String>,
) -> Result<Response, GatewayError> {
    let id =
        Uuid::parse_str(&id).map_err(|_| GatewayError::bad_request("session id must be a uuid"))?;
    if crate::db::store::delete_session(&gw.pool, id).await? {
        Ok(Json(json!({ "deleted": true, "session_id": id })).into_response())
    } else {
        Err(GatewayError::NotFound(format!("session {id}")))
    }
}

#[derive(Debug, Deserialize)]
struct ClearSessionsBody {
    project: Option<String>,
    /// Delete sessions whose last activity is older than this many days.
    older_than_days: Option<i64>,
    /// Only delete sessions that never recorded a message.
    #[serde(default)]
    empty_only: bool,
    /// Ignore age and delete every session in the project (requires `true`).
    #[serde(default)]
    all: bool,
}

async fn clear_sessions(
    State(gw): State<Gateway>,
    Json(body): Json<ClearSessionsBody>,
) -> Result<Response, GatewayError> {
    let project = body.project.unwrap_or_else(|| gw.cfg.project.clone());
    let older_than_days = if body.all {
        0
    } else {
        body.older_than_days.unwrap_or(7).clamp(1, 36_500)
    };
    let deleted = crate::db::store::clear_sessions(
        &gw.pool,
        Some(&project),
        older_than_days,
        body.empty_only,
    )
    .await?;
    tracing::info!(
        project = %project,
        deleted,
        older_than_days,
        empty_only = body.empty_only,
        "cleared sessions"
    );
    Ok(Json(json!({
        "deleted": deleted,
        "project": project,
        "older_than_days": older_than_days,
        "empty_only": body.empty_only,
    }))
    .into_response())
}

async fn list_sessions(
    State(gw): State<Gateway>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<Response, GatewayError> {
    let project = params.get("project").map(String::as_str);
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(30)
        .clamp(1, 200);
    let sessions = introspect::list_sessions(&gw.pool, project, limit).await?;
    Ok(Json(json!({ "sessions": sessions })).into_response())
}

async fn list_projects(State(gw): State<Gateway>) -> Result<Response, GatewayError> {
    let projects = introspect::list_projects(&gw.pool).await?;
    Ok(Json(json!({ "projects": projects })).into_response())
}

async fn list_blocks(
    State(gw): State<Gateway>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<Response, GatewayError> {
    let project = params
        .get("project")
        .map(String::as_str)
        .unwrap_or(&gw.cfg.project);
    let kind = params.get("kind").map(String::as_str);
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(50)
        .clamp(1, 500);
    let blocks = introspect::list_blocks(&gw.pool, project, kind, limit).await?;
    Ok(Json(json!({ "blocks": blocks })).into_response())
}

async fn delete_block(
    State(gw): State<Gateway>,
    Path(mem_id): Path<String>,
) -> Result<Response, GatewayError> {
    if crate::db::store::delete_memory_block(&gw.pool, &mem_id).await? {
        Ok(Json(json!({ "deleted": true, "mem_id": mem_id })).into_response())
    } else {
        Err(GatewayError::NotFound(format!("block {mem_id}")))
    }
}

// ── chat proxy ──────────────────────────────────────────────────────────────

async fn chat_completions(
    State(gw): State<Gateway>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<Response, GatewayError> {
    let project = header(&headers, "x-sfoltire-project").unwrap_or_else(|| gw.cfg.project.clone());
    let mut model = body
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("qwen4")
        .to_string();
    if body.get("messages").and_then(|m| m.as_array()).is_none() {
        return Err(GatewayError::bad_request("messages must be an array"));
    }

    // `-clean` is a per-request alias, never a real upstream model: strip it
    // before the session and the forwarded body see it. With reasoning off the
    // ban is applied upstream (banned_tokens); with reasoning on only the
    // visible answer is cleaned, because rewriting the reasoning would destroy
    // the answer that is still being formed.
    let mut clean = false;
    if gw.cfg.clean_alias {
        if let Some(stripped) = model.strip_suffix("-clean") {
            clean = true;
            model = stripped.to_string();
            body["model"] = json!(model);
        }
    }
    let reasoning_off = reasoning_off(&body);
    if clean && reasoning_off && !gw.cfg.hanzi_ban_ids.is_empty() {
        body["banned_tokens"] = json!(gw.cfg.hanzi_ban_ids);
    }

    let session =
        match header(&headers, "x-sfoltire-session").and_then(|s| Uuid::parse_str(&s).ok()) {
            Some(id) => gw
                .session(id)
                .await?
                .ok_or_else(|| GatewayError::NotFound(format!("session {id}")))?,
            None => gw.ensure_session(&project, &model).await?,
        };

    // The query comes first: the guard must know what the user is asking before
    // it decides which old blocks may be folded.
    let user_text = last_user_text(&body);
    let prune = gw
        .prune_chat_request_guarded(&mut body, &project, Some(&user_text))
        .await?;
    gw.record_user_turn(session.id, &user_text, &prune).await?;
    if !prune.folded.is_empty() {
        tracing::info!(
            session = %session.id,
            folded = prune.folded.len(),
            saved_chars = prune.saved_chars,
            "refold pruned history"
        );
    }

    let upstream = gw
        .http
        .post(gw.cfg.chat_completions_url())
        .json(&body)
        .send()
        .await?;
    let status = upstream.status();
    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if !status.is_success() {
        let text = upstream.text().await.unwrap_or_default();
        return Err(GatewayError::Upstream {
            status: status.as_u16(),
            body: text,
        });
    }

    if stream {
        stream_response(gw, upstream, session.id, body, user_text).await
    } else {
        let mut value: Value = upstream.json().await?;
        if gw.cfg.length_rescue {
            rescue_blank_length(&gw, &body, &mut value).await;
        }
        if clean && !reasoning_off {
            strip_hanzi_from_choices(&mut value);
        }
        let (content, reasoning) = crate::service::extract_assistant_message(
            &mut value,
            gw.adapter.as_ref(),
            gw.cfg.strip_reasoning,
        );
        let usage = crate::service::usage_from_json(&value);
        if let Err(e) = gw
            .record_assistant_turn(session.id, &content, reasoning.as_deref(), &usage)
            .await
        {
            tracing::warn!(error = %e, "failed to persist assistant turn");
        }
        Ok(Json(value).into_response())
    }
}

fn reasoning_off(body: &Value) -> bool {
    if body.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
        return true;
    }
    if body
        .pointer("/chat_template_kwargs/enable_thinking")
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return true;
    }
    matches!(
        body.get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off") | Some("none")
    )
}

fn strip_hanzi_from_choices(value: &mut Value) {
    let Some(choices) = value.get_mut("choices").and_then(|c| c.as_array_mut()) else {
        return;
    };
    for choice in choices {
        let Some(content) = choice
            .get_mut("message")
            .and_then(|m| m.get_mut("content"))
            .and_then(|c| c.as_str())
            .map(str::to_string)
        else {
            continue;
        };
        choice["message"]["content"] = Value::String(strip_hanzi(&content));
    }
}

async fn stream_response(
    gw: Gateway,
    upstream: reqwest::Response,
    session_id: Uuid,
    request: Value,
    user_text: String,
) -> Result<Response, GatewayError> {
    let content_type = content_type(&upstream);

    // The loop breaker needs to inspect reasoning as it arrives; the plain path
    // stays a pure byte-for-byte tee with telemetry on the side.
    if gw.cfg.loop_break && gw.embed.is_some() {
        return stream_with_loop_break(gw, upstream, session_id, request, user_text).await;
    }

    let (tx, mut rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);
    let gateway = gw.clone();
    tokio::spawn(async move {
        let mut telemetry = SseTelemetry::new();
        while let Some(chunk) = rx.recv().await {
            telemetry.feed(&chunk);
        }
        record_stream(gateway, session_id, telemetry).await;
    });

    let body = Body::from_stream(upstream.bytes_stream().map(move |item| {
        item.inspect(|chunk| {
            let _ = tx.try_send(chunk.clone());
        })
        .map_err(std::io::Error::other)
    }));

    sse_response(content_type, body)
}

/// Streaming semantic loop break.
///
/// Bytes are forwarded as they arrive. In parallel the task segments reasoning
/// paragraphs and embeds them; when two consecutive paragraphs are ~90% similar
/// the upstream stream is dropped, the paragraphs are MMR-distilled and a new
/// request (thinking disabled) is streamed to the same client. The client keeps
/// the aborted reasoning and receives a real answer instead of a hang.
async fn stream_with_loop_break(
    gw: Gateway,
    upstream: reqwest::Response,
    session_id: Uuid,
    request: Value,
    user_text: String,
) -> Result<Response, GatewayError> {
    let content_type = content_type(&upstream);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);
    tokio::spawn(async move {
        let cfg = gw.cfg.clone();
        let embed = gw.embed.clone();
        let mut telemetry = SseTelemetry::new();
        let mut tracker = ReasoningTracker::new(900);
        let mut detector = SemanticLoop::new(cfg.loop_break_cosine);
        let mut embeddings: Vec<Option<Vec<f32>>> = Vec::new();
        let mut failures = 0u32;
        let mut triggered = false;
        let mut client_gone = false;
        let mut stream = upstream.bytes_stream();

        loop {
            let chunk = tokio::select! {
                biased;
                _ = tx.closed() => {
                    client_gone = true;
                    break;
                }
                item = stream.next() => {
                    let Some(item) = item else { break; };
                    let Ok(chunk) = item else { break; };
                    chunk
                }
            };
            telemetry.feed(&chunk);

            // Once visible content starts, or the embedder has failed twice,
            // the detector can no longer fire: stop accumulating reasoning so a
            // long answer does not grow the tracker without bound.
            if !tracker.saw_content() && failures < 2 {
                let paragraphs = tracker.feed(&chunk);
                if let Some(embedder) = &embed {
                    for paragraph in paragraphs {
                        match tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            embedder.embed_documents(std::slice::from_ref(&paragraph)),
                        )
                        .await
                        {
                            Ok(Ok(mut vectors)) => {
                                failures = 0;
                                let embedding = vectors.pop().filter(|v| !v.is_empty());
                                if let Some(vector) = &embedding {
                                    if tracker.think_tokens() >= cfg.loop_break_min_tokens
                                        && detector.push(vector.clone())
                                    {
                                        triggered = true;
                                    }
                                }
                                embeddings.push(embedding);
                            }
                            Ok(Err(error)) => {
                                failures += 1;
                                embeddings.push(None);
                                tracing::warn!(%error, "loop break: embedding failed");
                            }
                            Err(_) => {
                                failures += 1;
                                embeddings.push(None);
                                tracing::warn!("loop break: embedding timed out");
                            }
                        }
                    }
                }
            }

            if !send_or_closed(&tx, chunk).await {
                client_gone = true;
                break;
            }
            if telemetry.saw_done() || triggered {
                break;
            }
        }

        if triggered && !client_gone && !telemetry.saw_done() && !tx.is_closed() {
            match distill_triggered(&mut tracker, &mut embeddings, &embed, &user_text, &cfg).await {
                Some(plan) => {
                    tracing::info!(
                        session = %session_id,
                        similarity = ?detector.last_similarity(),
                        think_tokens = tracker.think_tokens(),
                        plan_chars = plan.len(),
                        "semantic loop detected; synthesising the final answer"
                    );
                    // The aborted stream may have left a partial line behind;
                    // the continuation must start on a clean boundary.
                    telemetry.reset_line_buffer();
                    match continue_after_loop(
                        &gw,
                        &request,
                        &plan,
                        &tx,
                        &mut telemetry,
                        cfg.loop_break_max_tokens,
                    )
                    .await
                    {
                        Ok(()) if telemetry.saw_done() => {}
                        Ok(()) => {
                            tracing::warn!("loop break continuation ended without [DONE]");
                            let _ = tx
                                .send(bytes::Bytes::from_static(b"data: [DONE]\n\n"))
                                .await;
                        }
                        Err(error) => {
                            tracing::warn!(%error, "loop break continuation failed");
                            let _ = tx
                                .send(bytes::Bytes::from_static(b"data: [DONE]\n\n"))
                                .await;
                        }
                    }
                }
                None => {
                    tracing::warn!("loop break triggered but distillation was empty");
                    let _ = tx
                        .send(bytes::Bytes::from_static(b"data: [DONE]\n\n"))
                        .await;
                }
            }
        }

        record_stream(gw, session_id, telemetry).await;
    });

    let body = Body::from_stream(
        futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx)).map(Ok::<_, std::io::Error>),
    );
    sse_response(content_type, body)
}

async fn distill_triggered(
    tracker: &mut ReasoningTracker,
    embeddings: &mut Vec<Option<Vec<f32>>>,
    embed: &Option<crate::embed::EmbedClient>,
    user_text: &str,
    cfg: &crate::config::Config,
) -> Option<String> {
    tracker.flush();
    embeddings.resize(tracker.paragraphs().len(), None);

    if let (Some(index), Some(embedder)) = (embeddings.len().checked_sub(1), embed) {
        if embeddings[index].is_none() {
            if let Some(tail) = tracker.paragraphs().get(index) {
                if let Ok(Ok(mut vectors)) = tokio::time::timeout(
                    std::time::Duration::from_secs(2),
                    embedder.embed_documents(std::slice::from_ref(tail)),
                )
                .await
                {
                    embeddings[index] = vectors.pop().filter(|v| !v.is_empty());
                }
            }
        }
    }

    let query = match (embed, user_text.trim().is_empty()) {
        (Some(embedder), false) => {
            match tokio::time::timeout(
                std::time::Duration::from_secs(2),
                embedder.embed_query(user_text),
            )
            .await
            {
                Ok(Ok(vector)) => Some(vector),
                _ => None,
            }
        }
        _ => None,
    };

    let text = distill(
        query.as_deref(),
        tracker.paragraphs(),
        embeddings,
        cfg.loop_break_keep,
        cfg.loop_break_lambda,
    );
    (!text.trim().is_empty()).then_some(text)
}

/// Ask for the conclusion with thinking disabled, prefixed by the distilled
/// plan, and forward that stream to the same client.
async fn continue_after_loop(
    gw: &Gateway,
    request: &Value,
    plan: &str,
    tx: &tokio::sync::mpsc::Sender<bytes::Bytes>,
    telemetry: &mut SseTelemetry,
    max_tokens: u32,
) -> Result<(), GatewayError> {
    let mut next = request.clone();
    next["stream"] = json!(true);
    crate::proxy::thinking::apply_thinking_off(&gw.cfg, &mut next);
    next["max_tokens"] = json!(max_tokens);
    if let Some(messages) = next.get_mut("messages").and_then(|m| m.as_array_mut()) {
        messages.push(json!({ "role": "assistant", "content": plan }));
        messages.push(json!({
            "role": "user",
            "content": "Continue from the analysis above. Reply with the final answer                         (or the next tool call) directly, without repeating your reasoning."
        }));
    }

    let response = gw
        .http
        .post(gw.cfg.chat_completions_url())
        .json(&next)
        .send()
        .await?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(GatewayError::Upstream {
            status: status.as_u16(),
            body,
        });
    }
    let mut stream = response.bytes_stream();
    loop {
        let chunk = tokio::select! {
            biased;
            _ = tx.closed() => break,
            item = stream.next() => {
                let Some(item) = item else { break; };
                let Ok(chunk) = item else { break; };
                chunk
            }
        };
        telemetry.feed(&chunk);
        let done = telemetry.saw_done();
        if !send_or_closed(tx, chunk).await {
            break;
        }
        if done {
            break;
        }
    }
    Ok(())
}

/// Forward one chunk unless the client is already gone.
///
/// Racing the send against `closed()` matters when the channel is full: a
/// disconnected client must abort the upstream generation immediately instead
/// of waiting for backpressure to drain into a receiver that no longer exists.
async fn send_or_closed(tx: &tokio::sync::mpsc::Sender<bytes::Bytes>, chunk: bytes::Bytes) -> bool {
    tokio::select! {
        biased;
        _ = tx.closed() => false,
        result = tx.send(chunk) => result.is_ok(),
    }
}

async fn record_stream(gateway: Gateway, session_id: Uuid, telemetry: SseTelemetry) {
    let summary = telemetry.finish();
    if summary.content.is_empty() && summary.reasoning.is_empty() && !summary.saw_done {
        tracing::debug!(session = %session_id, "stream ended without content");
    }
    if let Err(e) = gateway
        .record_assistant_turn(
            session_id,
            &summary.content,
            Some(summary.reasoning.as_str()).filter(|r| !r.is_empty()),
            &summary.usage,
        )
        .await
    {
        tracing::warn!(error = %e, "failed to persist streamed assistant turn");
    }
}

fn content_type(upstream: &reqwest::Response) -> String {
    upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("text/event-stream; charset=utf-8")
        .to_string()
}

fn sse_response(content_type: String, body: Body) -> Result<Response, GatewayError> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(body)
        .map_err(|e| GatewayError::Config(format!("failed to build SSE response: {e}")))
}

fn last_user_text(body: &Value) -> String {
    let Some(messages) = body.get("messages").and_then(|m| m.as_array()) else {
        return String::new();
    };
    for message in messages.iter().rev() {
        if message.get("role").and_then(|r| r.as_str()) != Some("user") {
            continue;
        }
        match message.get("content") {
            Some(Value::String(s)) => return s.clone(),
            Some(Value::Array(parts)) => {
                return parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n");
            }
            _ => {}
        }
    }
    String::new()
}

fn header(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

// ── memory API ──────────────────────────────────────────────────────────────

async fn search(
    State(gw): State<Gateway>,
    Json(req): Json<SearchRequest>,
) -> Result<Response, GatewayError> {
    let hits = gw.search(req).await?;
    Ok(Json(json!({ "hits": hits, "count": hits.len() })).into_response())
}

async fn recall(
    State(gw): State<Gateway>,
    Path(mem_id): Path<String>,
) -> Result<Response, GatewayError> {
    match gw.recall(&mem_id).await? {
        Some(block) => Ok(Json(block).into_response()),
        None => Err(GatewayError::NotFound(format!("memory block {mem_id}"))),
    }
}

#[derive(Debug, Deserialize)]
struct TruthQuery {
    subject: Option<String>,
    predicate: Option<String>,
    project: Option<String>,
    status: Option<String>,
    limit: Option<i64>,
}

async fn truth_get(
    State(gw): State<Gateway>,
    Query(q): Query<TruthQuery>,
) -> Result<Response, GatewayError> {
    // Subject-scoped lookups keep the original `TruthAnswer` contract; a bare
    // ledger listing (what the UI needs) returns the rows themselves.
    if let Some(subject) = q.subject.as_deref() {
        let answer: TruthAnswer = gw.truth(q.project, subject, q.predicate.as_deref()).await?;
        return Ok(Json(answer).into_response());
    }

    let project = q.project.unwrap_or_else(|| gw.cfg.project.clone());
    let limit = q.limit.unwrap_or(100).clamp(1, 500);
    let statuses = q.status.map(|status| {
        status
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>()
    });
    let facts =
        introspect::list_truth(&gw.pool, &project, None, statuses.as_deref(), limit).await?;
    Ok(Json(json!({ "project": project, "facts": facts })).into_response())
}

#[derive(Debug, Deserialize)]
struct ReportFactBody {
    subject: String,
    predicate: String,
    value: Value,
    project: Option<String>,
    truth_status: Option<String>,
    #[serde(default)]
    depends_on_paths: Vec<String>,
    evidence_type: Option<String>,
    evidence_ref: Option<String>,
}

async fn truth_report(
    State(gw): State<Gateway>,
    Json(body): Json<ReportFactBody>,
) -> Result<Response, GatewayError> {
    let fact = NewFact {
        project: body.project.unwrap_or_else(|| gw.cfg.project.clone()),
        subject: body.subject,
        predicate: body.predicate,
        value_json: body.value,
        truth_status: body.truth_status.unwrap_or_else(|| "CLAIMED".to_string()),
        depends_on_paths: body.depends_on_paths,
        evidence_type: body.evidence_type.unwrap_or_else(|| "manual".to_string()),
        evidence_ref: body.evidence_ref.unwrap_or_default(),
    };
    let stored = gw.report_fact(fact).await?;
    Ok((StatusCode::CREATED, Json(stored)).into_response())
}

#[derive(Debug, Deserialize)]
struct IndexBody {
    root: String,
    project: Option<String>,
    #[serde(default)]
    embed: bool,
    #[serde(default)]
    prune: bool,
}

#[derive(Debug, Serialize)]
struct IndexResponse {
    files: usize,
    symbols: usize,
    blocks: usize,
    edges: usize,
    embedded: usize,
    skipped: usize,
    bytes: u64,
    elapsed_ms: u128,
}

/// `POST /v1/index` must not turn a bearer token into read access to the whole
/// filesystem. Configured allowlist wins; otherwise the roots registered by
/// `serve --watch` are the boundary. With neither, keep the loopback default.
fn ensure_index_allowed(gw: &Gateway, root: &str) -> Result<(), GatewayError> {
    let allowed: Vec<std::path::PathBuf> = if gw.cfg.index_allowlist.is_empty() {
        gw.watch_roots()
            .iter()
            .map(|w| std::path::PathBuf::from(&w.root))
            .collect()
    } else {
        gw.cfg.index_allowlist.clone()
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

async fn index_project(
    State(gw): State<Gateway>,
    Json(body): Json<IndexBody>,
) -> Result<Response, GatewayError> {
    let project = body.project.unwrap_or_else(|| gw.cfg.project.clone());
    ensure_index_allowed(&gw, &body.root)?;
    let mut req = crate::indexer::IndexRequest::new(body.root, project);
    req.embed = body.embed;
    req.prune = body.prune;
    let report = crate::indexer::index_project(&gw, &req).await?;
    Ok(Json(IndexResponse {
        files: report.files,
        symbols: report.symbols,
        blocks: report.blocks,
        edges: report.edges,
        embedded: report.embedded,
        skipped: report.skipped,
        bytes: report.bytes,
        elapsed_ms: report.elapsed_ms,
    })
    .into_response())
}

#[allow(dead_code)]
fn empty_usage() -> UsageReport {
    UsageReport::default()
}
