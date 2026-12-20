//! Persistence and proxy observation hooks for the `failed_attempts` ledger
//! (`migrations/005_failed_attempts.sql`) plus automatic `truth::propagate_stale`
//! on successful `Edit`/`Write`/`Patch` tool results.

use std::collections::{HashMap, HashSet};

use serde_json::Value;
use sfoltire_core::failed_attempts::{
    compact_diff_summary, compact_error_snippet, error_signature_sha256, format_regression_warning,
    is_failing_test_output, is_passing_test_output, is_test_or_build_command, normalize_edit_path,
    structural_fingerprint,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::db::truth;
use crate::error::GatewayError;

#[derive(Debug, Clone)]
pub struct NewFailedAttempt<'a> {
    pub project: &'a str,
    pub session_id: Option<Uuid>,
    pub path: &'a str,
    pub struct_sha256: &'a str,
    pub error_sig_sha256: &'a str,
    pub diff_summary: &'a str,
    pub error_snippet: &'a str,
}

#[derive(Debug, Clone)]
pub struct UnresolvedAttemptMatch {
    pub path: String,
    pub error_snippet: String,
    pub count: i64,
}

pub async fn record_failed_attempt(
    pool: &PgPool,
    entry: &NewFailedAttempt<'_>,
) -> Result<i64, GatewayError> {
    // Deduplicate identical unresolved `(project, session_id, path, struct_sha256, error_sig_sha256)`
    // entries so HTTP retries never insert duplicate rows while distinct paths with
    // identical basenames stay isolated.
    if let Some(existing_id) = sqlx::query_scalar::<_, i64>(
        r#"
        SELECT id
        FROM failed_attempts
        WHERE project = $1
          AND session_id IS NOT DISTINCT FROM $2
          AND path = $3
          AND struct_sha256 = $4
          AND error_sig_sha256 = $5
          AND resolved_at IS NULL
        ORDER BY id DESC
        LIMIT 1
        "#,
    )
    .bind(entry.project)
    .bind(entry.session_id)
    .bind(entry.path)
    .bind(entry.struct_sha256)
    .bind(entry.error_sig_sha256)
    .fetch_optional(pool)
    .await?
    {
        return Ok(existing_id);
    }

    let id = sqlx::query_scalar::<_, i64>(
        r#"
        INSERT INTO failed_attempts
            (project, session_id, path, struct_sha256, error_sig_sha256, diff_summary, error_snippet)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        RETURNING id
        "#,
    )
    .bind(entry.project)
    .bind(entry.session_id)
    .bind(entry.path)
    .bind(entry.struct_sha256)
    .bind(entry.error_sig_sha256)
    .bind(entry.diff_summary)
    .bind(entry.error_snippet)
    .fetch_one(pool)
    .await?;
    Ok(id)
}

pub async fn resolve_failed_attempts_for_paths(
    pool: &PgPool,
    project: &str,
    paths: &[String],
) -> Result<u64, GatewayError> {
    let clean_paths: Vec<String> = paths
        .iter()
        .map(|p| normalize_edit_path(Some(p.as_str())))
        .filter(|p| !p.is_empty())
        .collect();
    if clean_paths.is_empty() {
        return Ok(0);
    }
    let res = sqlx::query(
        r#"
        UPDATE failed_attempts fa
        SET resolved_at = now()
        WHERE fa.project = $1
          AND fa.resolved_at IS NULL
          AND fa.path <> ''
          AND (
                fa.path = ANY($2::text[])
             OR EXISTS (
                    SELECT 1
                    FROM unnest($2::text[]) AS cp(p)
                    WHERE cp.p <> ''
                      AND (
                            fa.path = cp.p
                         OR right(fa.path, length(cp.p) + 1) = '/' || cp.p
                         OR right(cp.p, length(fa.path) + 1) = '/' || fa.path
                      )
                )
          )
        "#,
    )
    .bind(project)
    .bind(&clean_paths)
    .execute(pool)
    .await?;
    Ok(res.rows_affected())
}

pub async fn find_unresolved_attempt(
    pool: &PgPool,
    project: &str,
    path: &str,
    struct_sha256: &str,
) -> Result<Option<UnresolvedAttemptMatch>, GatewayError> {
    let clean_path = normalize_edit_path(Some(path));
    let row: Option<(String, String, i64)> = sqlx::query_as(
        r#"
        SELECT fa.path,
               fa.error_snippet,
               COUNT(*) OVER ()::bigint AS cnt
        FROM failed_attempts fa
        WHERE fa.project = $1
          AND fa.struct_sha256 = $2
          AND fa.resolved_at IS NULL
          AND (
                $3::text = ''
             OR fa.path = ''
             OR fa.path = $3
             OR right(fa.path, length($3) + 1) = '/' || $3
             OR right($3, length(fa.path) + 1) = '/' || fa.path
          )
        ORDER BY fa.created_at DESC, fa.id DESC
        LIMIT 1
        "#,
    )
    .bind(project)
    .bind(struct_sha256)
    .bind(&clean_path)
    .fetch_optional(pool)
    .await?;
    Ok(
        row.map(|(path, error_snippet, count)| UnresolvedAttemptMatch {
            path,
            error_snippet,
            count,
        }),
    )
}

/// Distinct file paths with unresolved `failed_attempts` in this session,
/// used to seed the Active Frontier for `d_AST` eviction protection.
pub async fn unresolved_attempt_paths(
    pool: &PgPool,
    project: &str,
    session_id: Uuid,
) -> Result<Vec<String>, GatewayError> {
    let paths = sqlx::query_scalar::<_, String>(
        r#"
        SELECT DISTINCT path
        FROM failed_attempts
        WHERE project = $1
          AND session_id = $2
          AND resolved_at IS NULL
          AND path <> ''
        ORDER BY path
        LIMIT 32
        "#,
    )
    .bind(project)
    .bind(session_id)
    .fetch_all(pool)
    .await?;
    Ok(paths)
}

#[derive(Debug, Clone)]
struct EditCallInfo {
    call_id: Option<String>,
    path: String,
    payload: String,
    fingerprint: String,
}

fn is_edit_tool_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    low.contains("edit")
        || low.contains("write")
        || low.contains("patch")
        || low.contains("replace")
        || low.contains("create_file")
        || low.contains("update_file")
}

fn is_test_or_exec_tool_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    low.contains("bash")
        || low.contains("shell")
        || low.contains("exec")
        || low.contains("run")
        || low.contains("test")
        || low.contains("terminal")
        || low.contains("cmd")
}

fn tool_msg_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn looks_like_edit_error(content: &str) -> bool {
    let low = content.trim().to_ascii_lowercase();
    low.starts_with("error:")
        || low.starts_with("failed:")
        || low.contains("permission denied")
        || low.contains("no such file")
        || low.contains("not found")
        || low.contains("patch failed")
        || low.contains("could not apply")
        || low.contains("exit code: 1")
}

fn extract_edit_calls_from_assistant(msg: &Value) -> Vec<EditCallInfo> {
    let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for call in calls {
        let Some(name) = call.pointer("/function/name").and_then(Value::as_str) else {
            continue;
        };
        if !is_edit_tool_name(name) {
            continue;
        }
        let call_id = call.get("id").and_then(Value::as_str).map(str::to_string);
        let args = match call.pointer("/function/arguments") {
            Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                .ok()
                .and_then(|v| v.as_object().cloned()),
            Some(Value::Object(map)) => Some(map.clone()),
            _ => None,
        };
        let Some(map) = args else {
            continue;
        };
        let path_raw = ["path", "file_path", "file", "filename", "target_file"]
            .iter()
            .find_map(|k| map.get(*k).and_then(Value::as_str));
        let path = normalize_edit_path(path_raw);

        let payload = if let (Some(old_s), Some(new_s)) = (
            map.get("old_string")
                .or_else(|| map.get("old_str"))
                .or_else(|| map.get("target"))
                .and_then(Value::as_str),
            map.get("new_string")
                .or_else(|| map.get("new_str"))
                .or_else(|| map.get("replacement"))
                .and_then(Value::as_str),
        ) {
            let mut diff = String::new();
            for l in old_s.lines() {
                diff.push('-');
                diff.push_str(l);
                diff.push('\n');
            }
            for l in new_s.lines() {
                diff.push('+');
                diff.push_str(l);
                diff.push('\n');
            }
            diff
        } else if let Some(body) = ["content", "patch", "diff", "code", "text"]
            .iter()
            .find_map(|k| map.get(*k).and_then(Value::as_str))
        {
            body.to_string()
        } else {
            continue;
        };
        if payload.trim().is_empty() {
            continue;
        }
        let fingerprint =
            structural_fingerprint((!path.is_empty()).then_some(path.as_str()), &payload);
        out.push(EditCallInfo {
            call_id,
            path,
            payload,
            fingerprint,
        });
    }
    out
}

/// Inspect the trailing tool/edit window of `messages`:
/// 1. Propagate `STALE` in `truth_facts` for any file path modified by a
///    successful trailing `Edit`/`Write`/`Patch` tool result (non-fatal).
/// 2. Record unresolved `failed_attempts` when a trailing test/build tool
///    output fails (`exit != 0`) right after an edit.
/// 3. Mark matching `failed_attempts` resolved (`resolved_at = now()`) when a
///    trailing test/build command succeeds (`exit 0`).
/// 4. Emit compact `<tried_and_failed>[REGRESSION WARNING: ...]</tried_and_failed>`
///    notes (for `tail.step`) when a newly proposed edit matches an unresolved
///    `failed_attempts` row.
pub async fn observe_proxy_edit_and_test_outcomes(
    pool: &PgPool,
    project: &str,
    session_id: Option<Uuid>,
    messages: &[Value],
) -> Vec<String> {
    let mut warnings = Vec::new();
    if messages.is_empty() {
        return warnings;
    }

    // Only observe active tool-response steps (including synthetic `user`
    // tool-response wrappers used by harnesses like `mini-swe-agent`): once a
    // real `user` turn follows, the previous tool wave was already observed.
    let last_idx = messages.len() - 1;
    let last_role = messages[last_idx].get("role").and_then(Value::as_str);
    let last_is_tool_wave = last_role == Some("tool")
        || crate::service::is_synthetic_tool_user_message(messages, last_idx);
    if !last_is_tool_wave {
        return warnings;
    }

    // Locate the trailing tool-call wave (last assistant message with tool_calls
    // plus any immediately following tool / synthetic-tool messages).
    let Some(last_asst_idx) = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
    else {
        return warnings;
    };

    let mut trailing_tools: HashMap<String, String> = HashMap::new();
    let mut unnamed_tool_outputs: Vec<String> = Vec::new();
    for (offset, m) in messages[last_asst_idx + 1..].iter().enumerate() {
        let idx = last_asst_idx + 1 + offset;
        let role = m.get("role").and_then(Value::as_str);
        if role == Some("tool") {
            let text = tool_msg_text(m);
            if let Some(id) = m.get("tool_call_id").and_then(Value::as_str) {
                trailing_tools.insert(id.to_string(), text);
            } else if !text.is_empty() {
                unnamed_tool_outputs.push(text);
            }
        } else if crate::service::is_synthetic_tool_user_message(messages, idx) {
            let text = tool_msg_text(m);
            if !text.is_empty() {
                unnamed_tool_outputs.push(text);
            }
        }
    }

    let latest_edits = extract_edit_calls_from_assistant(&messages[last_asst_idx]);

    // 1. Propagate STALE on successful Edit/Write/Patch results + check for
    //    previously failed identical structural edits (`[REGRESSION WARNING]`).
    let mut succeeded_paths: Vec<String> = Vec::new();
    let mut seen_warn_fp: HashSet<String> = HashSet::new();
    for edit in &latest_edits {
        let tool_out = edit
            .call_id
            .as_deref()
            .and_then(|id| trailing_tools.get(id));
        if let Some(out) = tool_out {
            if !looks_like_edit_error(out)
                && !edit.path.is_empty()
                && !succeeded_paths.contains(&edit.path)
            {
                succeeded_paths.push(edit.path.clone());
            }
        }
        // Check if this proposed/applied edit matches an unresolved failed attempt.
        let warn_key = format!("{}|{}", edit.path, edit.fingerprint);
        if seen_warn_fp.insert(warn_key) {
            match find_unresolved_attempt(pool, project, &edit.path, &edit.fingerprint).await {
                Ok(Some(hit)) => {
                    warnings.push(format_regression_warning(
                        if edit.path.is_empty() {
                            &hit.path
                        } else {
                            &edit.path
                        },
                        &hit.error_snippet,
                        hit.count,
                    ));
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "failed_attempts lookup failed (non-fatal)");
                }
            }
        }
    }

    if !succeeded_paths.is_empty() {
        for p in &succeeded_paths {
            crate::db::session_events::record_event_best_effort(
                pool,
                &crate::db::session_events::NewSessionEvent {
                    project,
                    session_id,
                    turn_idx: Some(last_asst_idx as i32),
                    block_id: "",
                    event_kind: "file_edit",
                    tool_name: "edit",
                    target_ref: p,
                    error_sig: "",
                    outcome: "ok",
                },
            )
            .await;
        }
        if let Err(e) = truth::propagate_stale(pool, project, &succeeded_paths).await {
            tracing::warn!(
                error = %e,
                project,
                paths = ?succeeded_paths,
                "auto propagate_stale after proxy Edit/Write failed (non-fatal)"
            );
        }
    }

    // 2 & 3. Check if the trailing tool wave ran a real test/build command.
    let mut test_failed_output: Option<(String, String, String)> = None;
    let mut test_passed = false;
    if let Some(calls) = messages[last_asst_idx]
        .get("tool_calls")
        .and_then(Value::as_array)
    {
        for call in calls {
            let Some(name) = call.pointer("/function/name").and_then(Value::as_str) else {
                continue;
            };
            if !is_test_or_exec_tool_name(name) {
                continue;
            }
            let cmd_str = match call.pointer("/function/arguments") {
                Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                    .ok()
                    .and_then(|v| {
                        ["cmd", "command", "CommandLine", "script"]
                            .iter()
                            .find_map(|k| v.get(*k).and_then(Value::as_str).map(str::to_string))
                    })
                    .unwrap_or_default(),
                Some(Value::Object(map)) => ["cmd", "command", "CommandLine", "script"]
                    .iter()
                    .find_map(|k| map.get(*k).and_then(Value::as_str).map(str::to_string))
                    .unwrap_or_default(),
                _ => String::new(),
            };
            let explicit_test_tool = name.to_ascii_lowercase().contains("test");
            // Require a recognized test/build runner command on generic shell/exec tools;
            // skip read-only / exploratory commands (`ls`, `rg`, `git status`, `cat`)
            // and unparsed empty command strings on generic exec tools.
            if cmd_str.is_empty() {
                if !explicit_test_tool {
                    continue;
                }
            } else if !is_test_or_build_command(&cmd_str) {
                continue;
            }
            let out_opt = call
                .get("id")
                .and_then(Value::as_str)
                .and_then(|cid| trailing_tools.get(cid))
                .or_else(|| unnamed_tool_outputs.first());
            let Some(out) = out_opt else {
                continue;
            };
            if is_failing_test_output(out) {
                test_failed_output = Some((name.to_string(), cmd_str.clone(), out.clone()));
            } else if is_passing_test_output(out) {
                test_passed = true;
            }
        }
    }

    if test_failed_output.is_none() && !test_passed {
        return warnings;
    }

    // Walk backward within the current real `user` turn (ignoring synthetic
    // tool-user wrappers):
    // - `latest_edit_wave` captures only the nearest preceding edit wave (blamed on failure).
    // - `all_turn_edit_paths` collects every edited path in this user turn so a
    //   multi-step fix (`edit a.rs -> edit b.rs -> cargo test exit 0`) resolves both!
    let mut all_turn_edit_paths: Vec<String> = latest_edits
        .iter()
        .map(|e| e.path.clone())
        .filter(|p| !p.is_empty())
        .collect();
    let mut latest_edit_wave = latest_edits;

    for (idx, m) in messages[..last_asst_idx].iter().enumerate().rev() {
        match m.get("role").and_then(Value::as_str) {
            Some("user") if !crate::service::is_synthetic_tool_user_message(messages, idx) => break,
            Some("assistant") => {
                let found = extract_edit_calls_from_assistant(m);
                if !found.is_empty() {
                    for e in &found {
                        if !e.path.is_empty() && !all_turn_edit_paths.contains(&e.path) {
                            all_turn_edit_paths.push(e.path.clone());
                        }
                    }
                    if latest_edit_wave.is_empty() {
                        latest_edit_wave = found;
                    }
                }
            }
            _ => {}
        }
    }

    if let Some((fail_tool, fail_cmd, fail_out)) = test_failed_output {
        let err_sig = error_signature_sha256(&fail_out);
        let err_snip = compact_error_snippet(&fail_out, 220);
        crate::db::session_events::record_event_best_effort(
            pool,
            &crate::db::session_events::NewSessionEvent {
                project,
                session_id,
                turn_idx: Some(last_asst_idx as i32),
                block_id: "",
                event_kind: "tool_error",
                tool_name: &fail_tool,
                target_ref: &fail_cmd,
                error_sig: &err_sig,
                outcome: &err_snip,
            },
        )
        .await;
        for edit in &latest_edit_wave {
            let diff_sum = compact_diff_summary(
                (!edit.path.is_empty()).then_some(edit.path.as_str()),
                &edit.payload,
                200,
            );
            let entry = NewFailedAttempt {
                project,
                session_id,
                path: &edit.path,
                struct_sha256: &edit.fingerprint,
                error_sig_sha256: &err_sig,
                diff_summary: &diff_sum,
                error_snippet: &err_snip,
            };
            if let Err(e) = record_failed_attempt(pool, &entry).await {
                tracing::warn!(error = %e, "failed to record failed_attempt (non-fatal)");
            }
        }
    } else if test_passed && !all_turn_edit_paths.is_empty() {
        if let Err(e) = resolve_failed_attempts_for_paths(pool, project, &all_turn_edit_paths).await
        {
            tracing::warn!(error = %e, "failed to resolve failed_attempts (non-fatal)");
        }
    }

    warnings
}
