//! Exact full-corpus counting (`count_exact` MCP tool & `POST /v1/count` REST)
//! with zero `LIMIT K` truncation and strict anti-double-count invariants
//! (`source: "VERIFIED_TRUE"`).
//!
//! Anti-double-count invariants (`scope = "canonical_corpus"`):
//! 1. Indexed code files have 1 full-file block (`mem_id LIKE 'code:%'`,
//!    `source_kind = 'read'`, `symbol = ''`) plus N child AST symbol blocks
//!    (`symbol <> ''`). We exclude child AST blocks so every occurrence in a
//!    code file is counted exactly once.
//! 2. Indexed multi-chunk prose documents (`mem_id LIKE 'code:%'`,
//!    `source_kind = 'prose'`) have ~260-char overlap between adjacent chunks.
//!    We deduplicate scanned lines by `(path, abs_line_no)` so lines in the
//!    overlap band are never counted twice.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use sqlx::{Acquire, PgPool};
use uuid::Uuid;

use crate::db::search::parse_since_timestamp;
use crate::error::GatewayError;

pub const MAX_SAMPLE_EVIDENCE: usize = 5;
const MAX_DISTRIBUTION_BUCKETS: usize = 50;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CountExactRequest {
    #[serde(default)]
    pub project: Option<String>,
    /// Counting mode: `"literal"` | `"regex"` | `"events"` | `"symbols"`.
    pub mode: String,
    /// Literal token or regex pattern (required for `"literal"` / `"regex"`,
    /// optional substring filter for `"events"` / `"symbols"`).
    #[serde(default)]
    pub pattern: Option<String>,
    /// Scope for `"literal"` / `"regex"`: `"canonical_corpus"` (default) or `"session_blocks"`.
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub session_id: Option<Uuid>,
    #[serde(default)]
    pub source_kinds: Option<Vec<String>>,
    #[serde(default)]
    pub path_prefix: Option<String>,
    /// Optional ISO-8601 date (`YYYY-MM-DD`) or RFC3339 lower bound.
    #[serde(default)]
    pub since: Option<String>,
    /// Optional `session_events.event_kind` filter for `"events"` mode.
    #[serde(default)]
    pub event_kind: Option<String>,
    /// Case sensitivity for `"literal"` mode (default `false`).
    #[serde(default)]
    pub case_sensitive: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CountBucket {
    pub key: String,
    pub count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CountEvidence {
    pub mem_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub path: String,
    pub line: i32,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountExactResponse {
    pub project: String,
    pub mode: String,
    pub counted_scope: String,
    pub exact_count: i64,
    pub matched_blocks: i64,
    pub source: String,
    pub distribution: Vec<CountBucket>,
    pub sample_evidence: Vec<CountEvidence>,
}

fn escape_like_prefix(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub async fn execute_count_exact(
    pool: &PgPool,
    project: &str,
    req: &CountExactRequest,
) -> Result<CountExactResponse, GatewayError> {
    let mode = req.mode.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "literal" | "regex" | "events" | "symbols") {
        return Err(GatewayError::bad_request(format!(
            "invalid count mode '{}'; expected one of: literal, regex, events, symbols",
            req.mode
        )));
    }

    let raw_scope = req
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let scope = if mode == "symbols" {
        match raw_scope {
            None | Some("ast_symbols") => "ast_symbols",
            Some("code_edges") => "code_edges",
            Some("indexed_files") => "indexed_files",
            Some(other) => {
                return Err(GatewayError::bad_request(format!(
                    "invalid symbols scope '{other}'; expected 'ast_symbols', 'code_edges', or 'indexed_files'"
                )));
            }
        }
    } else {
        match raw_scope {
            None | Some("canonical_corpus") => "canonical_corpus",
            Some("session_blocks") => "session_blocks",
            Some(other) => {
                return Err(GatewayError::bad_request(format!(
                    "invalid scope '{other}'; expected 'canonical_corpus' or 'session_blocks'"
                )));
            }
        }
    };

    let since_ts = match req.since.as_deref() {
        Some(raw) => Some(parse_since_timestamp(raw)?),
        None => None,
    };

    let prefix = req
        .path_prefix
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(escape_like_prefix);

    let mut tx = pool.begin().await?;
    {
        let conn = tx.acquire().await?;
        sqlx::query("SET LOCAL statement_timeout = '2000ms'")
            .execute(&mut *conn)
            .await?;
    }

    let resp = match mode.as_str() {
        "literal" | "regex" => {
            count_text_blocks(
                &mut tx,
                project,
                &mode,
                scope,
                req,
                prefix.as_deref(),
                since_ts,
            )
            .await?
        }
        "events" => count_session_events(&mut tx, project, req, since_ts).await?,
        "symbols" => match scope {
            "ast_symbols" => {
                count_ast_symbols(&mut tx, project, req, prefix.as_deref(), since_ts).await?
            }
            "code_edges" => count_code_edges(&mut tx, project, req, prefix.as_deref()).await?,
            "indexed_files" => {
                count_indexed_files(&mut tx, project, req, prefix.as_deref(), since_ts).await?
            }
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };

    tx.commit().await?;
    Ok(resp)
}

async fn count_text_blocks(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    project: &str,
    mode: &str,
    scope: &str,
    req: &CountExactRequest,
    prefix: Option<&str>,
    since_ts: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<CountExactResponse, GatewayError> {
    let raw_pattern = req
        .pattern
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            GatewayError::bad_request(format!("`pattern` is required for `{mode}` count mode"))
        })?;

    let validated_regex = if mode == "regex" {
        Some(
            sfoltire_core::regex_guard::validate_and_translate_regex(raw_pattern)
                .map_err(|e| GatewayError::bad_request(e.to_string()))?,
        )
    } else {
        None
    };

    let case_sensitive = req.case_sensitive.unwrap_or(false);
    let wants_think = req
        .source_kinds
        .as_ref()
        .is_some_and(|kinds| kinds.iter().any(|k| k == "think"));

    // Fetch all matching candidate blocks with NO `LIMIT K`.
    // In `canonical_corpus`, strictly require `session_id IS NULL` (excluding
    // ephemeral session-folded `read` copies) and exclude child AST symbol
    // blocks (`source_kind = 'read' AND symbol <> ''`) so indexed files are
    // never double-counted against their full-file block.
    let rows: Vec<(String, String, String, String, String, i32, String)> = if mode == "regex" {
        let pg_pat = &validated_regex.as_ref().expect("validated").pg_pattern;
        sqlx::query_as(
            r#"
            SELECT project, mem_id, source_kind, path, symbol, line_start, raw_content
            FROM memory_blocks
            WHERE ($1 = '*' OR project = $1)
              AND raw_content ~ $2
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::boolean OR source_kind <> 'think')
              AND ($5::text IS NULL OR path LIKE $5 || '%' ESCAPE '\')
              AND ($6::timestamptz IS NULL OR created_at >= $6)
              AND (
                    ($7 = 'canonical_corpus'
                     AND session_id IS NULL
                     AND NOT (source_kind = 'read' AND symbol <> ''))
                 OR ($7 = 'session_blocks'
                     AND (
                           ($8::uuid IS NOT NULL AND session_id = $8)
                        OR ($8::uuid IS NULL AND (session_id IS NOT NULL OR (path = '' AND mem_id LIKE 'mem:%')))
                     ))
              )
            ORDER BY project ASC, path ASC, line_start ASC, mem_id ASC
            "#,
        )
        .bind(project)
        .bind(pg_pat)
        .bind(&req.source_kinds)
        .bind(wants_think)
        .bind(prefix)
        .bind(since_ts)
        .bind(scope)
        .bind(req.session_id)
        .fetch_all(&mut **tx)
        .await
        .map_err(map_pg_regex_error)?
    } else if case_sensitive {
        sqlx::query_as(
            r#"
            SELECT project, mem_id, source_kind, path, symbol, line_start, raw_content
            FROM memory_blocks
            WHERE ($1 = '*' OR project = $1)
              AND strpos(raw_content, $2) > 0
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::boolean OR source_kind <> 'think')
              AND ($5::text IS NULL OR path LIKE $5 || '%' ESCAPE '\')
              AND ($6::timestamptz IS NULL OR created_at >= $6)
              AND (
                    ($7 = 'canonical_corpus'
                     AND session_id IS NULL
                     AND NOT (source_kind = 'read' AND symbol <> ''))
                 OR ($7 = 'session_blocks'
                     AND (
                           ($8::uuid IS NOT NULL AND session_id = $8)
                        OR ($8::uuid IS NULL AND (session_id IS NOT NULL OR (path = '' AND mem_id LIKE 'mem:%')))
                     ))
              )
            ORDER BY project ASC, path ASC, line_start ASC, mem_id ASC
            "#,
        )
        .bind(project)
        .bind(raw_pattern)
        .bind(&req.source_kinds)
        .bind(wants_think)
        .bind(prefix)
        .bind(since_ts)
        .bind(scope)
        .bind(req.session_id)
        .fetch_all(&mut **tx)
        .await?
    } else {
        sqlx::query_as(
            r#"
            SELECT project, mem_id, source_kind, path, symbol, line_start, raw_content
            FROM memory_blocks
            WHERE ($1 = '*' OR project = $1)
              AND strpos(lower(raw_content), lower($2)) > 0
              AND ($3::text[] IS NULL OR source_kind = ANY($3))
              AND ($4::boolean OR source_kind <> 'think')
              AND ($5::text IS NULL OR path LIKE $5 || '%' ESCAPE '\')
              AND ($6::timestamptz IS NULL OR created_at >= $6)
              AND (
                    ($7 = 'canonical_corpus'
                     AND session_id IS NULL
                     AND NOT (source_kind = 'read' AND symbol <> ''))
                 OR ($7 = 'session_blocks'
                     AND (
                           ($8::uuid IS NOT NULL AND session_id = $8)
                        OR ($8::uuid IS NULL AND (session_id IS NOT NULL OR (path = '' AND mem_id LIKE 'mem:%')))
                     ))
              )
            ORDER BY project ASC, path ASC, line_start ASC, mem_id ASC
            "#,
        )
        .bind(project)
        .bind(raw_pattern)
        .bind(&req.source_kinds)
        .bind(wants_think)
        .bind(prefix)
        .bind(since_ts)
        .bind(scope)
        .bind(req.session_id)
        .fetch_all(&mut **tx)
        .await?
    };

    let needle_low = raw_pattern.to_lowercase();
    let is_multiline_literal = validated_regex.is_none() && raw_pattern.contains('\n');
    let mut exact_count = 0i64;
    let mut matched_blocks = 0i64;
    let mut dist: HashMap<String, i64> = HashMap::new();
    let mut sample_evidence: Vec<CountEvidence> = Vec::with_capacity(MAX_SAMPLE_EVIDENCE);
    // Deduplicate identical overlapping lines across multi-chunk indexed `prose`
    // documents by `(project, path, abs_line_no, line_text)` so cross-project
    // `project = "*"` paths never collide and mid-line splits never drop text.
    let mut seen_doc_lines: HashSet<(String, String, i32, String)> = HashSet::new();

    for (row_project, mem_id, source_kind, path, _symbol, line_start, raw_content) in rows {
        let is_indexed_prose =
            scope == "canonical_corpus" && source_kind == "prose" && !path.is_empty();
        let base_line = line_start.max(1);
        let mut block_hits = 0i64;

        if is_multiline_literal {
            let hits = if case_sensitive {
                raw_content.matches(raw_pattern).count()
            } else {
                raw_content.to_lowercase().matches(&needle_low).count()
            };
            if hits > 0 {
                block_hits = hits as i64;
                if sample_evidence.len() < MAX_SAMPLE_EVIDENCE {
                    sample_evidence.push(CountEvidence {
                        mem_id: mem_id.clone(),
                        path: path.clone(),
                        line: base_line,
                        snippet: sfoltire_core::truncate_chars(raw_content.trim(), 160).to_string(),
                    });
                }
            }
        } else {
            for (idx, line) in raw_content.lines().enumerate() {
                let abs_line = base_line + idx as i32;
                if is_indexed_prose
                    && !seen_doc_lines.insert((
                        row_project.clone(),
                        path.clone(),
                        abs_line,
                        line.to_string(),
                    ))
                {
                    continue;
                }
                let line_hits = if let Some(ref re) = validated_regex {
                    re.compiled.find_iter(line).count()
                } else if case_sensitive {
                    line.matches(raw_pattern).count()
                } else {
                    line.to_lowercase().matches(&needle_low).count()
                };
                if line_hits > 0 {
                    block_hits += line_hits as i64;
                    if sample_evidence.len() < MAX_SAMPLE_EVIDENCE {
                        sample_evidence.push(CountEvidence {
                            mem_id: mem_id.clone(),
                            path: path.clone(),
                            line: abs_line,
                            snippet: sfoltire_core::truncate_chars(line.trim(), 160).to_string(),
                        });
                    }
                }
            }
        }

        if block_hits > 0 {
            exact_count += block_hits;
            matched_blocks += 1;
            let bucket_key = if !path.is_empty() { path } else { source_kind };
            *dist.entry(bucket_key).or_insert(0) += block_hits;
        }
    }

    let distribution = sorted_distribution(dist);
    Ok(CountExactResponse {
        project: project.to_string(),
        mode: mode.to_string(),
        counted_scope: scope.to_string(),
        exact_count,
        matched_blocks,
        source: "VERIFIED_TRUE".to_string(),
        distribution,
        sample_evidence,
    })
}

async fn count_session_events(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    project: &str,
    req: &CountExactRequest,
    since_ts: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<CountExactResponse, GatewayError> {
    let event_kind = req
        .event_kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let pattern = req
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let buckets: Vec<(String, i64)> = sqlx::query_as(
        r#"
        SELECT CASE
                   WHEN $3::text IS NULL THEN event_kind
                   ELSE COALESCE(NULLIF(tool_name, ''), event_kind)
               END AS bucket_key,
               COUNT(*)::bigint AS cnt
        FROM session_events
        WHERE ($1 = '*' OR project = $1)
          AND ($2::uuid IS NULL OR session_id = $2)
          AND ($3::text IS NULL OR event_kind = $3)
          AND ($4::timestamptz IS NULL OR created_at >= $4)
          AND (
                $5::text IS NULL
             OR strpos(
                    lower(tool_name || ' ' || target_ref || ' ' || error_sig || ' ' || outcome),
                    lower($5)
                ) > 0
          )
        GROUP BY bucket_key
        ORDER BY cnt DESC, bucket_key ASC
        "#,
    )
    .bind(project)
    .bind(req.session_id)
    .bind(event_kind)
    .bind(since_ts)
    .bind(pattern)
    .fetch_all(&mut **tx)
    .await?;

    let exact_count: i64 = buckets.iter().map(|(_, c)| *c).sum();

    let matched_blocks: i64 = sqlx::query_scalar(
        r#"
        SELECT COUNT(DISTINCT NULLIF(block_id, ''))::bigint
        FROM session_events
        WHERE ($1 = '*' OR project = $1)
          AND ($2::uuid IS NULL OR session_id = $2)
          AND ($3::text IS NULL OR event_kind = $3)
          AND ($4::timestamptz IS NULL OR created_at >= $4)
          AND (
                $5::text IS NULL
             OR strpos(
                    lower(tool_name || ' ' || target_ref || ' ' || error_sig || ' ' || outcome),
                    lower($5)
                ) > 0
          )
        "#,
    )
    .bind(project)
    .bind(req.session_id)
    .bind(event_kind)
    .bind(since_ts)
    .bind(pattern)
    .fetch_one(&mut **tx)
    .await?;

    let samples: Vec<(String, String, Option<i32>, String, String, String)> = sqlx::query_as(
        r#"
        SELECT block_id, target_ref, turn_idx, event_kind, tool_name, outcome
        FROM session_events
        WHERE ($1 = '*' OR project = $1)
          AND ($2::uuid IS NULL OR session_id = $2)
          AND ($3::text IS NULL OR event_kind = $3)
          AND ($4::timestamptz IS NULL OR created_at >= $4)
          AND (
                $5::text IS NULL
             OR strpos(
                    lower(tool_name || ' ' || target_ref || ' ' || error_sig || ' ' || outcome),
                    lower($5)
                ) > 0
          )
        ORDER BY created_at DESC, event_id DESC
        LIMIT $6
        "#,
    )
    .bind(project)
    .bind(req.session_id)
    .bind(event_kind)
    .bind(since_ts)
    .bind(pattern)
    .bind(MAX_SAMPLE_EVIDENCE as i64)
    .fetch_all(&mut **tx)
    .await?;

    let distribution = buckets
        .into_iter()
        .take(MAX_DISTRIBUTION_BUCKETS)
        .map(|(key, count)| CountBucket { key, count })
        .collect();

    let sample_evidence = samples
        .into_iter()
        .map(
            |(block_id, target_ref, turn_idx, kind, tool_name, outcome)| {
                let raw_snip = if outcome.is_empty() {
                    format!("[{kind}] {tool_name}")
                } else {
                    format!("[{kind}] {tool_name}: {outcome}")
                };
                CountEvidence {
                    mem_id: block_id,
                    path: target_ref,
                    line: turn_idx.unwrap_or(0),
                    snippet: sfoltire_core::truncate_chars(&raw_snip, 160).to_string(),
                }
            },
        )
        .collect();

    Ok(CountExactResponse {
        project: project.to_string(),
        mode: "events".to_string(),
        counted_scope: "session_events".to_string(),
        exact_count,
        matched_blocks,
        source: "VERIFIED_TRUE".to_string(),
        distribution,
        sample_evidence,
    })
}

async fn count_ast_symbols(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    project: &str,
    req: &CountExactRequest,
    prefix: Option<&str>,
    since_ts: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<CountExactResponse, GatewayError> {
    let pattern = req
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let buckets: Vec<(String, i64)> = sqlx::query_as(
        r#"
        SELECT path, COUNT(*)::bigint AS cnt
        FROM memory_blocks
        WHERE ($1 = '*' OR project = $1)
          AND (session_id IS NULL OR mem_id LIKE 'code:%')
          AND source_kind = 'read'
          AND symbol <> ''
          AND symbol NOT LIKE '%#%'
          AND ($2::text IS NULL OR path LIKE $2 || '%' ESCAPE '\')
          AND ($3::timestamptz IS NULL OR created_at >= $3)
          AND ($4::text IS NULL OR strpos(lower(symbol || ' ' || path), lower($4)) > 0)
        GROUP BY path
        ORDER BY cnt DESC, path ASC
        "#,
    )
    .bind(project)
    .bind(prefix)
    .bind(since_ts)
    .bind(pattern)
    .fetch_all(&mut **tx)
    .await?;

    let exact_count: i64 = buckets.iter().map(|(_, c)| *c).sum();

    let samples: Vec<(String, String, i32, String)> = sqlx::query_as(
        r#"
        SELECT mem_id, path, line_start, symbol
        FROM memory_blocks
        WHERE ($1 = '*' OR project = $1)
          AND (session_id IS NULL OR mem_id LIKE 'code:%')
          AND source_kind = 'read'
          AND symbol <> ''
          AND symbol NOT LIKE '%#%'
          AND ($2::text IS NULL OR path LIKE $2 || '%' ESCAPE '\')
          AND ($3::timestamptz IS NULL OR created_at >= $3)
          AND ($4::text IS NULL OR strpos(lower(symbol || ' ' || path), lower($4)) > 0)
        ORDER BY path ASC, line_start ASC, mem_id ASC
        LIMIT $5
        "#,
    )
    .bind(project)
    .bind(prefix)
    .bind(since_ts)
    .bind(pattern)
    .bind(MAX_SAMPLE_EVIDENCE as i64)
    .fetch_all(&mut **tx)
    .await?;

    let distribution = buckets
        .into_iter()
        .take(MAX_DISTRIBUTION_BUCKETS)
        .map(|(key, count)| CountBucket { key, count })
        .collect();

    let sample_evidence = samples
        .into_iter()
        .map(|(mem_id, path, line_start, symbol)| CountEvidence {
            mem_id,
            path,
            line: line_start,
            snippet: sfoltire_core::truncate_chars(&symbol, 160).to_string(),
        })
        .collect();

    Ok(CountExactResponse {
        project: project.to_string(),
        mode: "symbols".to_string(),
        counted_scope: "ast_symbols".to_string(),
        exact_count,
        matched_blocks: exact_count,
        source: "VERIFIED_TRUE".to_string(),
        distribution,
        sample_evidence,
    })
}

async fn count_code_edges(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    project: &str,
    req: &CountExactRequest,
    prefix: Option<&str>,
) -> Result<CountExactResponse, GatewayError> {
    let pattern = req
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let buckets: Vec<(String, i64)> = sqlx::query_as(
        r#"
        SELECT e.edge_kind, COUNT(*)::bigint AS cnt
        FROM code_edges e
        JOIN memory_blocks src ON src.mem_id = e.src_mem_id
        JOIN memory_blocks dst ON dst.mem_id = e.dst_mem_id
        WHERE ($1 = '*' OR e.project = $1)
          AND ($2::text IS NULL OR src.path LIKE $2 || '%' ESCAPE '\' OR dst.path LIKE $2 || '%' ESCAPE '\')
          AND ($3::text IS NULL OR strpos(lower(e.edge_kind || ' ' || src.path || ' ' || src.symbol || ' ' || dst.path || ' ' || dst.symbol), lower($3)) > 0)
        GROUP BY e.edge_kind
        ORDER BY cnt DESC, e.edge_kind ASC
        "#,
    )
    .bind(project)
    .bind(prefix)
    .bind(pattern)
    .fetch_all(&mut **tx)
    .await?;

    let exact_count: i64 = buckets.iter().map(|(_, c)| *c).sum();

    let matched_blocks: i64 = sqlx::query_scalar(
        r#"
        SELECT COUNT(DISTINCT e.src_mem_id)::bigint
        FROM code_edges e
        JOIN memory_blocks src ON src.mem_id = e.src_mem_id
        JOIN memory_blocks dst ON dst.mem_id = e.dst_mem_id
        WHERE ($1 = '*' OR e.project = $1)
          AND ($2::text IS NULL OR src.path LIKE $2 || '%' ESCAPE '\' OR dst.path LIKE $2 || '%' ESCAPE '\')
          AND ($3::text IS NULL OR strpos(lower(e.edge_kind || ' ' || src.path || ' ' || src.symbol || ' ' || dst.path || ' ' || dst.symbol), lower($3)) > 0)
        "#,
    )
    .bind(project)
    .bind(prefix)
    .bind(pattern)
    .fetch_one(&mut **tx)
    .await?;

    let samples: Vec<(String, String, i32, String, String, String, String)> = sqlx::query_as(
        r#"
        SELECT e.src_mem_id, src.path, src.line_start, e.edge_kind, src.symbol, dst.path, dst.symbol
        FROM code_edges e
        JOIN memory_blocks src ON src.mem_id = e.src_mem_id
        JOIN memory_blocks dst ON dst.mem_id = e.dst_mem_id
        WHERE ($1 = '*' OR e.project = $1)
          AND ($2::text IS NULL OR src.path LIKE $2 || '%' ESCAPE '\' OR dst.path LIKE $2 || '%' ESCAPE '\')
          AND ($3::text IS NULL OR strpos(lower(e.edge_kind || ' ' || src.path || ' ' || src.symbol || ' ' || dst.path || ' ' || dst.symbol), lower($3)) > 0)
        ORDER BY e.edge_kind ASC, src.path ASC, e.id ASC
        LIMIT $4
        "#,
    )
    .bind(project)
    .bind(prefix)
    .bind(pattern)
    .bind(MAX_SAMPLE_EVIDENCE as i64)
    .fetch_all(&mut **tx)
    .await?;

    let distribution = buckets
        .into_iter()
        .take(MAX_DISTRIBUTION_BUCKETS)
        .map(|(key, count)| CountBucket { key, count })
        .collect();

    let sample_evidence = samples
        .into_iter()
        .map(
            |(src_mem_id, src_path, src_line, edge_kind, src_sym, dst_path, dst_sym)| {
                let src_label = if src_sym.is_empty() {
                    src_path.as_str()
                } else {
                    src_sym.as_str()
                };
                let dst_label = if dst_sym.is_empty() {
                    dst_path.as_str()
                } else {
                    dst_sym.as_str()
                };
                let raw_snip = format!("[{edge_kind}] {src_label} -> {dst_label}");
                CountEvidence {
                    mem_id: src_mem_id,
                    path: src_path,
                    line: src_line,
                    snippet: sfoltire_core::truncate_chars(&raw_snip, 160).to_string(),
                }
            },
        )
        .collect();

    Ok(CountExactResponse {
        project: project.to_string(),
        mode: "symbols".to_string(),
        counted_scope: "code_edges".to_string(),
        exact_count,
        matched_blocks,
        source: "VERIFIED_TRUE".to_string(),
        distribution,
        sample_evidence,
    })
}

fn lang_from_indexed_path(path: &str) -> String {
    let p = std::path::Path::new(path);
    if let Some(lang) = crate::treesitter::Language::from_path(p) {
        return lang.as_str().to_string();
    }
    match p
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("md" | "markdown") => "markdown".to_string(),
        Some("yml" | "yaml") => "yaml".to_string(),
        Some("sh" | "bash") => "shell".to_string(),
        Some("ps1") => "powershell".to_string(),
        Some(ext) if !ext.is_empty() => ext.to_string(),
        _ => "unknown".to_string(),
    }
}

async fn count_indexed_files(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    project: &str,
    req: &CountExactRequest,
    prefix: Option<&str>,
    since_ts: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<CountExactResponse, GatewayError> {
    let pattern = req
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let rows: Vec<(String, i32)> = sqlx::query_as(
        r#"
        SELECT path, line_count
        FROM indexed_files
        WHERE ($1 = '*' OR project = $1)
          AND ($2::text IS NULL OR path LIKE $2 || '%' ESCAPE '\')
          AND ($3::timestamptz IS NULL OR indexed_at >= $3)
          AND ($4::text IS NULL OR strpos(lower(path), lower($4)) > 0)
        ORDER BY path ASC
        "#,
    )
    .bind(project)
    .bind(prefix)
    .bind(since_ts)
    .bind(pattern)
    .fetch_all(&mut **tx)
    .await?;

    let exact_count = rows.len() as i64;
    let mut dist: HashMap<String, i64> = HashMap::new();
    let mut sample_evidence = Vec::with_capacity(MAX_SAMPLE_EVIDENCE);

    for (path, line_count) in rows {
        let lang = lang_from_indexed_path(&path);
        *dist.entry(lang.clone()).or_insert(0) += 1;
        if sample_evidence.len() < MAX_SAMPLE_EVIDENCE {
            let raw_snip = format!("{lang} ({line_count} lines)");
            sample_evidence.push(CountEvidence {
                mem_id: format!("indexed:{path}"),
                path,
                line: line_count,
                snippet: sfoltire_core::truncate_chars(&raw_snip, 160).to_string(),
            });
        }
    }

    Ok(CountExactResponse {
        project: project.to_string(),
        mode: "symbols".to_string(),
        counted_scope: "indexed_files".to_string(),
        exact_count,
        matched_blocks: exact_count,
        source: "VERIFIED_TRUE".to_string(),
        distribution: sorted_distribution(dist),
        sample_evidence,
    })
}

fn map_pg_regex_error(err: sqlx::Error) -> GatewayError {
    if let sqlx::Error::Database(ref db_err) = err {
        if db_err.code().as_deref() == Some("2201B") {
            return GatewayError::bad_request(format!("invalid regex: {}", db_err.message()));
        }
    }
    GatewayError::Db(err)
}

fn sorted_distribution(dist: HashMap<String, i64>) -> Vec<CountBucket> {
    let mut pairs: Vec<(String, i64)> = dist.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
        .into_iter()
        .take(MAX_DISTRIBUTION_BUCKETS)
        .map(|(key, count)| CountBucket { key, count })
        .collect()
}
