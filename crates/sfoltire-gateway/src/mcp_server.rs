//! MCP server (stdio) exposing the memory system to agent runtimes.
//!
//! Four tools, each a thin wrapper over the same `Gateway` calls the HTTP API
//! uses:
//!
//! | tool | purpose |
//! |---|---|
//! | `recall_memory` | fetch a folded block verbatim by `mem_id` |
//! | `search_hybrid` | four-way hybrid retrieval with per-signal scores |
//! | `truth_query` | current belief + history from the epistemic ledger |
//! | `report_fact` | verify/falsify/claim a fact |
//!
//! Run it with `sfoltire-gateway mcp`; it speaks JSON-RPC over stdin/stdout and
//! logs to stderr only, which is the transport contract MCP clients expect.

use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{ServerCapabilities, ServerConfig};
use rmcp::{schemars, tool, tool_handler, tool_router, ErrorData, Json, ServerHandler};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::db::models::{NewFact, SearchHit, TruthFact};
use crate::service::SearchRequest;
use crate::Gateway;

#[derive(Clone)]
pub struct SfoltireMcp {
    gateway: Gateway,
    #[allow(dead_code)]
    tool_router: ToolRouter<Self>,
}

impl SfoltireMcp {
    pub fn new(gateway: Gateway) -> Self {
        Self {
            gateway,
            tool_router: Self::tool_router(),
        }
    }
}

fn internal(e: crate::GatewayError) -> ErrorData {
    ErrorData::internal_error(e.to_string(), None)
}

// ── tool inputs ─────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct RecallInput {
    #[schemars(
        description = "memory id, e.g. mem:1a2b3c4d5e6f7a8b (as returned by search_hybrid)"
    )]
    pub mem_id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SearchInput {
    #[schemars(description = "natural-language or code query")]
    pub query: String,
    #[schemars(description = "project namespace; defaults to the gateway's configured project")]
    pub project: Option<String>,
    #[schemars(description = "maximum hits (1-100, default 10)")]
    pub top_k: Option<usize>,
    #[schemars(description = "restrict to memory kinds: read, bash, think, prose, tool, folded")]
    pub source_kinds: Option<Vec<String>>,
    #[schemars(description = "restrict to paths starting with this prefix")]
    pub path_prefix: Option<String>,
    #[schemars(description = "include Personalized PageRank over the code graph (default true)")]
    pub include_ppr: Option<bool>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct TruthQueryInput {
    #[schemars(description = "subject, usually a path, symbol or entity name")]
    pub subject: String,
    #[schemars(description = "predicate; omit to return every predicate for the subject")]
    pub predicate: Option<String>,
    pub project: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ReportFactInput {
    pub subject: String,
    pub predicate: String,
    #[schemars(description = "arbitrary JSON value the fact asserts")]
    pub value: Value,
    pub project: Option<String>,
    #[schemars(description = "VERIFIED_TRUE (default), FALSIFIED or CLAIMED")]
    pub truth_status: Option<String>,
    #[schemars(description = "paths this fact depends on; changing them marks it STALE")]
    pub depends_on_paths: Option<Vec<String>>,
    pub evidence_type: Option<String>,
    pub evidence_ref: Option<String>,
}

// ── tool outputs ────────────────────────────────────────────────────────────

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct RecalledBlock {
    pub mem_id: String,
    pub project: String,
    pub source_kind: String,
    pub path: String,
    pub symbol: String,
    pub line_start: i32,
    pub line_end: i32,
    pub folded_summary: String,
    pub raw_content: String,
    pub priority: f32,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Hit {
    pub mem_id: String,
    pub project: String,
    pub source_kind: String,
    pub path: String,
    pub symbol: String,
    pub line_start: i32,
    pub line_end: i32,
    pub folded_summary: String,
    pub excerpt: String,
    pub score: f64,
    pub signals: SignalsOut,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct SignalsOut {
    pub fts: Option<f64>,
    pub trgm: Option<f64>,
    pub vector: Option<f64>,
    pub ppr: Option<f64>,
    pub rrf: f64,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct SearchOutput {
    pub query: String,
    pub project: String,
    pub count: usize,
    pub hits: Vec<Hit>,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Fact {
    pub id: i64,
    pub project: String,
    pub subject: String,
    pub predicate: String,
    pub value: Value,
    pub truth_status: String,
    pub supersedes_id: Option<i64>,
    pub depends_on_paths: Option<Vec<String>>,
    pub evidence_type: String,
    pub evidence_ref: String,
    pub valid_from: String,
    pub invalidated_at: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct TruthOutput {
    pub project: String,
    pub subject: String,
    pub current: Option<Fact>,
    pub history: Vec<Fact>,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct ReportOutput {
    pub fact: Fact,
}

impl From<SearchHit> for Hit {
    fn from(hit: SearchHit) -> Self {
        Self {
            mem_id: hit.mem_id,
            project: hit.project,
            source_kind: hit.source_kind,
            path: hit.path,
            symbol: hit.symbol,
            line_start: hit.line_start,
            line_end: hit.line_end,
            folded_summary: hit.folded_summary,
            excerpt: hit.excerpt,
            score: hit.score,
            signals: SignalsOut {
                fts: hit.signals.fts,
                trgm: hit.signals.trgm,
                vector: hit.signals.vector,
                ppr: hit.signals.ppr,
                rrf: hit.signals.rrf,
            },
        }
    }
}

impl From<TruthFact> for Fact {
    fn from(f: TruthFact) -> Self {
        Self {
            id: f.id,
            project: f.project,
            subject: f.subject,
            predicate: f.predicate,
            value: f.value_json,
            truth_status: f.truth_status,
            supersedes_id: f.supersedes_id,
            depends_on_paths: f.depends_on_paths,
            evidence_type: f.evidence_type,
            evidence_ref: f.evidence_ref,
            valid_from: f.valid_from.to_rfc3339(),
            invalidated_at: f.invalidated_at.map(|d| d.to_rfc3339()),
            created_at: f.created_at.to_rfc3339(),
        }
    }
}

// ── tools ───────────────────────────────────────────────────────────────────

#[tool_router]
impl SfoltireMcp {
    #[tool(
        description = "Fetch a folded memory block by its mem_id, byte-for-byte. Use it when a context stub says `[folded:... -> mem:xxxxxxxxxxxxxxxx]` and the raw content matters again."
    )]
    async fn recall_memory(
        &self,
        Parameters(input): Parameters<RecallInput>,
    ) -> Result<Json<RecalledBlock>, ErrorData> {
        let block = self
            .gateway
            .recall(&input.mem_id)
            .await
            .map_err(internal)?
            .ok_or_else(|| {
                ErrorData::internal_error(format!("memory block {} not found", input.mem_id), None)
            })?;
        Ok(Json(RecalledBlock {
            mem_id: block.mem_id,
            project: block.project,
            source_kind: block.source_kind,
            path: block.path,
            symbol: block.symbol,
            line_start: block.line_start,
            line_end: block.line_end,
            folded_summary: block.folded_summary,
            raw_content: block.raw_content,
            priority: block.priority,
        }))
    }

    #[tool(
        description = "Hybrid memory search: PostgreSQL full-text + pg_trgm fuzzy + pgvector semantic + Personalized PageRank over the tree-sitter code graph, fused with reciprocal rank fusion. Returns excerpts with per-signal scores so you can see why a block matched."
    )]
    async fn search_hybrid(
        &self,
        Parameters(input): Parameters<SearchInput>,
    ) -> Result<Json<SearchOutput>, ErrorData> {
        let project = input
            .project
            .clone()
            .unwrap_or_else(|| self.gateway.cfg.project.clone());
        let hits = self
            .gateway
            .search(SearchRequest {
                query: input.query.clone(),
                project: Some(project.clone()),
                top_k: input.top_k,
                source_kinds: input.source_kinds,
                path_prefix: input.path_prefix,
                include_ppr: input.include_ppr.unwrap_or(true),
            })
            .await
            .map_err(internal)?;
        Ok(Json(SearchOutput {
            query: input.query,
            project,
            count: hits.len(),
            hits: hits.into_iter().map(Hit::from).collect(),
        }))
    }

    #[tool(
        description = "Read the bi-temporal epistemic ledger: the current verified belief for a subject (optionally one predicate) plus full superseded/falsified history."
    )]
    async fn truth_query(
        &self,
        Parameters(input): Parameters<TruthQueryInput>,
    ) -> Result<Json<TruthOutput>, ErrorData> {
        let project = input
            .project
            .clone()
            .unwrap_or_else(|| self.gateway.cfg.project.clone());
        let answer = self
            .gateway
            .truth(
                Some(project.clone()),
                &input.subject,
                input.predicate.as_deref(),
            )
            .await
            .map_err(internal)?;
        Ok(Json(TruthOutput {
            project,
            subject: input.subject,
            current: answer.current.map(Fact::from),
            history: answer.history.into_iter().map(Fact::from).collect(),
        }))
    }

    #[tool(
        description = "Assert knowledge in the epistemic ledger. VERIFIED_TRUE supersedes the previous verified value for the same subject+predicate, FALSIFIED retires it with a tombstone, CLAIMED stores a hypothesis that never touches verified truth. Facts with depends_on_paths are marked STALE automatically when those files change."
    )]
    async fn report_fact(
        &self,
        Parameters(input): Parameters<ReportFactInput>,
    ) -> Result<Json<ReportOutput>, ErrorData> {
        let project = input
            .project
            .clone()
            .unwrap_or_else(|| self.gateway.cfg.project.clone());
        let fact = NewFact {
            project,
            subject: input.subject,
            predicate: input.predicate,
            value_json: input.value,
            truth_status: input
                .truth_status
                .unwrap_or_else(|| "VERIFIED_TRUE".to_string()),
            depends_on_paths: input.depends_on_paths.unwrap_or_default(),
            evidence_type: input.evidence_type.unwrap_or_else(|| "manual".to_string()),
            evidence_ref: input.evidence_ref.unwrap_or_default(),
        };
        let stored = self.gateway.report_fact(fact).await.map_err(internal)?;
        Ok(Json(ReportOutput {
            fact: Fact::from(stored),
        }))
    }
}

#[tool_handler]
impl ServerHandler for SfoltireMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Cortex Gateway episodic memory. Use search_hybrid to find code and past \
                 context; recall_memory to expand a `[folded: ... -> mem:xxxxxxxxxxxxxxxx]` stub; \
                 truth_query/report_fact for durable, bi-temporal facts.",
        )
    }
}
