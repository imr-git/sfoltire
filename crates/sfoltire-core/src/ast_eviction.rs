//! Pure-Rust AST-distance eviction priority, Sub-Task Boundary FSM, and
//! soft page-fault `l_work` scaling.
//!
//! Zero DB, zero HTTP, zero I/O: the gateway resolves `code_edges` into an
//! [`AstDistanceMap`] and counts `mcp_recall` page faults in PostgreSQL, then
//! hands pure values to this module and [`crate::refold::plan_refold_session`].

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::canonical::truncate_chars;
use crate::failed_attempts::{
    is_failing_test_output, is_passing_test_output, is_test_or_build_command,
};
use crate::refold::ends_with_segments;
use crate::types::BlockKind;

/// Maximum AST hop distance tracked in [`AstDistanceMap`]. Any path beyond this
/// radius (or unlinked) maps to `None` and is treated as an exploratory dead
/// branch during epoch sweeps.
pub const MAX_TRACKED_AST_HOPS: u8 = 3;

/// Normalize a file path for cross-turn and cross-platform matching
/// (forward slashes, trimmed whitespace, no leading `./`).
pub fn normalize_ast_path(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string()
}

/// True when `path` matches any entry in `set` on whole path-segment suffixes
/// (tolerant of absolute tool paths vs project-relative indexed paths).
pub fn path_matches_set(path: &str, set: &HashSet<String>) -> bool {
    let norm = normalize_ast_path(path);
    if norm.is_empty() || set.is_empty() {
        return false;
    }
    if set.contains(&norm) {
        return true;
    }
    set.iter()
        .any(|entry| ends_with_segments(&norm, entry) || ends_with_segments(entry, &norm))
}

/// Maps project-relative file paths to their minimum hop distance `0..=3` from
/// the current *Active Frontier* in `code_edges`.
///
/// `None` represents distance `>= 4` or an unlinked/exploratory dead branch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AstDistanceMap {
    distances: HashMap<String, u8>,
}

impl AstDistanceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.distances.is_empty()
    }

    pub fn len(&self) -> usize {
        self.distances.len()
    }

    /// Record a hop distance for `path`. Distances `> 3` are ignored (`None`
    /// represents `>= 4`), and smaller distances always win (`min`).
    pub fn insert(&mut self, path: impl AsRef<str>, distance: u8) {
        if distance > MAX_TRACKED_AST_HOPS {
            return;
        }
        let norm = normalize_ast_path(path.as_ref());
        if norm.is_empty() {
            return;
        }
        self.distances
            .entry(norm)
            .and_modify(|d| {
                if distance < *d {
                    *d = distance;
                }
            })
            .or_insert(distance);
    }

    /// Return the minimum AST hop distance (`0..=3`) for `path`, matching on
    /// whole path-segment suffixes so absolute paths (`/repo/src/a.rs`) match
    /// project-relative entries (`src/a.rs`).
    pub fn distance_for(&self, path: &str) -> Option<u8> {
        let norm = normalize_ast_path(path);
        if norm.is_empty() || self.distances.is_empty() {
            return None;
        }
        if let Some(&d) = self.distances.get(&norm) {
            return Some(d);
        }
        let mut best: Option<u8> = None;
        for (k, &d) in &self.distances {
            if ends_with_segments(&norm, k) || ends_with_segments(k, &norm) {
                best = Some(best.map_or(d, |cur| cur.min(d)));
                if best == Some(0) {
                    break;
                }
            }
        }
        best
    }

    /// True when `path` is unlinked (`None`) or at hop distance `>= 3` from the
    /// Active Frontier (exploratory dead branch).
    pub fn is_dead_branch(&self, path: Option<&str>) -> bool {
        let Some(p) = path.map(str::trim).filter(|s| !s.is_empty()) else {
            return true;
        };
        match self.distance_for(p) {
            Some(d) => d >= MAX_TRACKED_AST_HOPS,
            None => true,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, u8)> {
        self.distances.iter().map(|(k, &v)| (k.as_str(), v))
    }
}

/// True when a `read` block is an exploratory dead branch (`d_AST >= 3` or
/// unlinked) relative to a non-empty [`AstDistanceMap`].
pub fn is_exploratory_dead_branch(
    kind: BlockKind,
    path: Option<&str>,
    ast_distances: &AstDistanceMap,
) -> bool {
    kind == BlockKind::Read && !ast_distances.is_empty() && ast_distances.is_dead_branch(path)
}

/// Logical sub-task transition detected by the Sub-Task Boundary FSM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubtaskBoundary {
    /// One or more `Edit`/`Write`/`Patch` operations on `paths` followed by a
    /// passing test or build command (`exit 0`).
    EditTestPass {
        paths: Vec<String>,
        boundary_msg_idx: usize,
    },
    /// A `git commit`, `git checkout`, or `git switch` command that exited `0`.
    GitTransition {
        command: String,
        paths: Vec<String>,
        boundary_msg_idx: usize,
    },
}

impl SubtaskBoundary {
    pub fn boundary_msg_idx(&self) -> usize {
        match self {
            Self::EditTestPass {
                boundary_msg_idx, ..
            }
            | Self::GitTransition {
                boundary_msg_idx, ..
            } => *boundary_msg_idx,
        }
    }
}

/// Full pure analysis of a conversation's sub-task transitions and active
/// working frontier.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubtaskAnalysis {
    /// Most recent sub-task boundary detected in the message history.
    pub latest_boundary: Option<SubtaskBoundary>,
    /// File paths belonging to completed sub-tasks (eligible for highest
    /// eviction priority during the next Epoch Sweep). Re-editing a path
    /// removes it from `closed_paths`.
    pub closed_paths: HashSet<String>,
    /// File paths edited AFTER the latest boundary (part of the Active Frontier).
    pub active_edited_paths: Vec<String>,
    /// File paths mentioned in failing test/build/error outputs AFTER the
    /// latest boundary (part of the Active Frontier).
    pub active_error_paths: Vec<String>,
}

fn is_edit_tool_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "edit"
            | "edit_file"
            | "write"
            | "write_file"
            | "create_file"
            | "patch"
            | "apply_patch"
            | "str_replace"
            | "str_replace_editor"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "write_to_file"
    ) || low.ends_with("_edit")
        || low.ends_with("_write")
        || low.ends_with("_patch")
}

fn is_shell_tool_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "bash"
            | "shell"
            | "sh"
            | "zsh"
            | "run_command"
            | "run_shell"
            | "run_shell_command"
            | "execute"
            | "exec"
            | "terminal"
            | "cmd"
    ) || low.contains("bash")
        || low.contains("shell")
}

/// True when a shell command performs a git commit or branch switch transition.
pub fn is_git_transition_command(cmd: &str) -> bool {
    let low = cmd.trim().to_ascii_lowercase();
    if low.is_empty() || low.contains("--dry-run") || low.contains("--help") {
        return false;
    }
    // Split chained shell segments (`&&`, `;`, `||`) and inspect each command.
    for seg in low.split([';', '&', '|']) {
        let mut tokens = seg.split_whitespace();
        while let Some(tok) = tokens.next() {
            // Skip env assignments (`FOO=bar`) or `timeout`/`sudo` wrappers.
            if tok.contains('=') || matches!(tok, "sudo" | "env" | "command") {
                continue;
            }
            if tok == "git" {
                // Skip leading git flags like `-C <dir>` or `--no-pager`.
                while let Some(sub) = tokens.next() {
                    if sub == "-c" || sub == "--git-dir" || sub == "--work-tree" {
                        let _ = tokens.next();
                        continue;
                    }
                    if sub.starts_with('-') {
                        continue;
                    }
                    if matches!(sub, "commit" | "checkout" | "switch") {
                        return true;
                    }
                    break;
                }
            }
            break;
        }
    }
    false
}

fn is_shell_exit_zero(output: &str) -> bool {
    if is_failing_test_output(output) {
        return false;
    }
    if is_passing_test_output(output) {
        return true;
    }
    let low = output.to_ascii_lowercase();
    if low.contains("fatal:")
        || low.contains("error:")
        || low.contains("nothing to commit")
        || low.contains("did not match any file")
    {
        return false;
    }
    // Common successful git output signals when exit code is not printed.
    low.contains("switched to branch")
        || low.contains("switched to a new branch")
        || low.contains("already on ")
        || low.contains("files changed")
        || low.contains("file changed")
        || low.contains("insertions(+)")
        || low.contains("deletions(-)")
        || low.contains("create mode ")
        || low.contains("head is now at ")
}

fn message_text(msg: &Value) -> String {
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

fn parse_tool_arguments(call: &Value) -> Option<serde_json::Map<String, Value>> {
    match call.pointer("/function/arguments") {
        Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
            .ok()
            .and_then(|v| v.as_object().cloned()),
        Some(Value::Object(map)) => Some(map.clone()),
        _ => None,
    }
}

fn extract_edit_paths_from_args(args: &serde_json::Map<String, Value>) -> Vec<String> {
    let mut paths = Vec::new();
    for key in ["path", "file_path", "file", "filename", "target_file"] {
        if let Some(p) = args.get(key).and_then(Value::as_str) {
            let norm = normalize_ast_path(p);
            if !norm.is_empty() && !paths.contains(&norm) {
                paths.push(norm);
            }
        }
    }
    if let Some(patch) = args
        .get("patch")
        .or_else(|| args.get("input"))
        .or_else(|| args.get("diff"))
        .and_then(Value::as_str)
    {
        for line in patch.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed
                .strip_prefix("*** Update File:")
                .or_else(|| trimmed.strip_prefix("*** Add File:"))
                .or_else(|| trimmed.strip_prefix("+++ b/"))
            {
                let norm = normalize_ast_path(rest);
                if !norm.is_empty() && norm != "/dev/null" && !paths.contains(&norm) {
                    paths.push(norm);
                }
            }
        }
    }
    paths
}

fn extract_shell_command_from_args(args: &serde_json::Map<String, Value>) -> Option<String> {
    for key in ["command", "cmd", "script", "input"] {
        if let Some(s) = args.get(key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Extract plausible project file paths from free text (stack traces, compiler
/// diagnostics, or user queries) while ignoring URLs and bare flags.
pub fn extract_paths_from_text(text: &str) -> Vec<String> {
    const EXTS: &[&str] = &[
        ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".java", ".kt", ".c",
        ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".sql", ".toml", ".yaml",
        ".yml", ".json", ".md", ".sh", ".ps1", ".html", ".css", ".scss",
    ];
    let mut out = Vec::new();
    for raw_tok in text.split_whitespace() {
        if raw_tok.contains("://") {
            continue;
        }
        let cleaned = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '<' | '>'
            )
        });
        if cleaned.is_empty() {
            continue;
        }
        // Strip trailing `:line` / `:line:col` suffixes (e.g. `src/lib.rs:42:5`).
        let without_line = cleaned.split(':').next().unwrap_or(cleaned);
        let low = without_line.to_ascii_lowercase();
        if EXTS.iter().any(|ext| low.ends_with(ext)) {
            let norm = normalize_ast_path(without_line);
            if norm.len() >= 3 && !out.contains(&norm) {
                out.push(norm);
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
enum PendingToolKind {
    Edit(Vec<String>),
    Shell(String),
}

/// Analyze `messages` with the Sub-Task Boundary FSM to detect completed
/// sub-tasks (`Edit -> Test exit 0`, `git commit/checkout/switch exit 0`),
/// closed file paths, and the active post-boundary working frontier.
pub fn analyze_subtasks(messages: &[Value]) -> SubtaskAnalysis {
    let mut analysis = SubtaskAnalysis::default();
    let mut tool_calls: HashMap<String, PendingToolKind> = HashMap::new();
    let mut pending_edits: Vec<String> = Vec::new();

    let push_unique = |vec: &mut Vec<String>, p: String| {
        if !p.is_empty() && !vec.contains(&p) {
            vec.push(p);
        }
    };

    for (mi, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    let Some(name) = call.pointer("/function/name").and_then(Value::as_str) else {
                        continue;
                    };
                    let id_opt = call.get("id").and_then(Value::as_str);
                    let Some(args) = parse_tool_arguments(call) else {
                        continue;
                    };
                    if is_edit_tool_name(name) {
                        let paths = extract_edit_paths_from_args(&args);
                        if !paths.is_empty() {
                            if let Some(id) = id_opt {
                                tool_calls.insert(id.to_string(), PendingToolKind::Edit(paths));
                            } else {
                                for p in paths {
                                    analysis.closed_paths.remove(&p);
                                    push_unique(&mut pending_edits, p);
                                }
                            }
                        }
                    } else if is_shell_tool_name(name) {
                        if let Some(cmd) = extract_shell_command_from_args(&args) {
                            if let Some(id) = id_opt {
                                tool_calls.insert(id.to_string(), PendingToolKind::Shell(cmd));
                            }
                        }
                    }
                }
            }
            continue;
        }

        if role == "tool" {
            let output = message_text(msg);
            let call_id = msg.get("tool_call_id").and_then(Value::as_str);
            let kind_opt = call_id.and_then(|id| tool_calls.get(id)).cloned();

            match kind_opt {
                Some(PendingToolKind::Edit(paths)) => {
                    if !is_failing_test_output(&output) {
                        for p in paths {
                            analysis.closed_paths.remove(&p);
                            push_unique(&mut pending_edits, p);
                        }
                    }
                }
                Some(PendingToolKind::Shell(cmd)) => {
                    if is_git_transition_command(&cmd) && is_shell_exit_zero(&output) {
                        let closed = std::mem::take(&mut pending_edits);
                        for p in &closed {
                            analysis.closed_paths.insert(p.clone());
                        }
                        analysis.active_error_paths.clear();
                        analysis.latest_boundary = Some(SubtaskBoundary::GitTransition {
                            command: truncate_chars(&cmd, 64).to_string(),
                            paths: closed,
                            boundary_msg_idx: mi,
                        });
                    } else if is_test_or_build_command(&cmd) {
                        if !pending_edits.is_empty() && is_passing_test_output(&output) {
                            let closed = std::mem::take(&mut pending_edits);
                            for p in &closed {
                                analysis.closed_paths.insert(p.clone());
                            }
                            analysis.active_error_paths.clear();
                            analysis.latest_boundary = Some(SubtaskBoundary::EditTestPass {
                                paths: closed,
                                boundary_msg_idx: mi,
                            });
                        } else if is_failing_test_output(&output) {
                            for p in extract_paths_from_text(&output) {
                                push_unique(&mut analysis.active_error_paths, p);
                            }
                        }
                    } else if is_failing_test_output(&output) {
                        for p in extract_paths_from_text(&output) {
                            push_unique(&mut analysis.active_error_paths, p);
                        }
                    }
                }
                None => {
                    // Fallback when a harness omits `tool_call_id` matching:
                    // still capture error paths from failing tool outputs.
                    if is_failing_test_output(&output) {
                        for p in extract_paths_from_text(&output) {
                            push_unique(&mut analysis.active_error_paths, p);
                        }
                    }
                }
            }
        }
    }

    analysis.active_edited_paths = pending_edits;
    analysis
}

/// Detect the latest logical sub-task boundary in `messages`.
pub fn detect_subtask_boundary(messages: &[Value]) -> Option<SubtaskBoundary> {
    analyze_subtasks(messages).latest_boundary
}

/// Extract normalized file paths referenced by the last `max_assistant_turns`
/// assistant messages containing `tool_calls` (strictly after `after_msg_idx`
/// when a sub-task boundary closed earlier work).
///
/// Implements Pillar 2 Active Frontier Signal #4 ("files referenced by recent
/// assistant tool calls") so actively inspected files (`read`, `grep`, `sed`,
/// `code_inspect`) are protected at `d_AST = 0` before any edit occurs.
pub fn extract_recent_tool_call_paths(
    messages: &[Value],
    max_assistant_turns: usize,
    after_msg_idx: Option<usize>,
) -> Vec<String> {
    if max_assistant_turns == 0 {
        return Vec::new();
    }
    let min_idx = after_msg_idx.map_or(0, |idx| idx.saturating_add(1));
    let mut out = Vec::new();
    let mut seen_turns = 0usize;

    for (mi, msg) in messages.iter().enumerate().rev() {
        if mi < min_idx {
            break;
        }
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };
        if calls.is_empty() {
            continue;
        }
        seen_turns += 1;
        for call in calls {
            let Some(args) = parse_tool_arguments(call) else {
                continue;
            };
            for p in extract_edit_paths_from_args(&args) {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
            if let Some(cmd) = extract_shell_command_from_args(&args) {
                for p in extract_paths_from_text(&cmd) {
                    if !out.contains(&p) {
                        out.push(p);
                    }
                }
            }
        }
        if seen_turns >= max_assistant_turns {
            break;
        }
    }
    out
}

/// Format a compact, append-only logical tombstone (`<= 48` tokens, `<= 160`
/// chars) for emission in `tail.step` between sweeps (never mutating the KV
/// prefix).
pub fn format_subtask_tombstone(boundary: &SubtaskBoundary) -> String {
    let raw = match boundary {
        SubtaskBoundary::EditTestPass { paths, .. } => {
            let preview: Vec<&str> = paths.iter().take(2).map(String::as_str).collect();
            let more = paths.len().saturating_sub(preview.len());
            let target = if preview.is_empty() {
                "edits".to_string()
            } else if more > 0 {
                format!("{} (+{more})", preview.join(", "))
            } else {
                preview.join(", ")
            };
            format!("[subtask_closed: tests passed for {target}; queued for next epoch sweep]")
        }
        SubtaskBoundary::GitTransition { command, paths, .. } => {
            let one_line: String = command.split_whitespace().collect::<Vec<_>>().join(" ");
            let cmd_short = truncate_chars(&one_line, 36);
            if paths.is_empty() {
                format!("[subtask_closed: {cmd_short}; prior context queued for next epoch sweep]")
            } else {
                format!(
                    "[subtask_closed: {cmd_short} ({} files); queued for next epoch sweep]",
                    paths.len()
                )
            }
        }
    };
    if raw.chars().count() <= 160 {
        raw
    } else {
        format!("{}…]", truncate_chars(&raw, 158))
    }
}

/// Scale `l_work` dynamically in response to recent *soft page-faults*
/// (`mcp_recall` on recently folded blocks): `+25%` per fault up to `4` faults
/// (`2.0x` ceiling), returning `1.0x` when `soft_faults == 0`.
///
/// The returned value is always subsequently clamped by `EpochPolicy::compute`.
pub fn compute_l_work_with_page_faults(base_l_work: usize, soft_faults: usize) -> usize {
    if base_l_work == 0 || soft_faults == 0 {
        return base_l_work;
    }
    let capped = soft_faults.min(4);
    base_l_work.saturating_mul(4 + capped) / 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epoch::{BackendKind, EpochPolicy};
    use crate::semantic::estimate_tokens;
    use serde_json::json;

    #[test]
    fn ast_distance_map_keeps_min_distance_and_matches_segment_suffixes() {
        let mut map = AstDistanceMap::new();
        map.insert("./src/auth/jwt.rs", 2);
        map.insert("src/auth/jwt.rs", 1);
        map.insert("src/main.rs", 0);
        map.insert("src/util/log.rs", 3);
        map.insert("src/far/unused.rs", 4); // ignored (>= 4)

        assert_eq!(map.distance_for("src/auth/jwt.rs"), Some(1));
        assert_eq!(map.distance_for("/workspace/repo/src/auth/jwt.rs"), Some(1));
        assert_eq!(map.distance_for("src/main.rs"), Some(0));
        assert_eq!(map.distance_for("src/util/log.rs"), Some(3));
        assert_eq!(map.distance_for("src/far/unused.rs"), None);
        assert_eq!(map.distance_for("src/not_jwt.rs"), None);

        assert!(!map.is_dead_branch(Some("src/main.rs")));
        assert!(!map.is_dead_branch(Some("src/auth/jwt.rs")));
        assert!(map.is_dead_branch(Some("src/util/log.rs")));
        assert!(map.is_dead_branch(Some("src/far/unused.rs")));
        assert!(is_exploratory_dead_branch(
            BlockKind::Read,
            Some("src/util/log.rs"),
            &map
        ));
        assert!(!is_exploratory_dead_branch(
            BlockKind::Read,
            Some("src/auth/jwt.rs"),
            &map
        ));
    }

    #[test]
    fn fsm_detects_edit_then_test_pass_including_returncode_xml_and_emits_compact_tombstone() {
        let messages = vec![
            json!({"role": "user", "content": "Fix parser bug in src/parser.rs"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": "{\"path\": \"./src/parser.rs\", \"content\": \"fn parse() {}\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "Updated src/parser.rs"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{\"command\": \"cargo test -p parser\"}"}
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "<output>running 4 tests</output>\n<returncode>0</returncode>"
            }),
        ];

        let analysis = analyze_subtasks(&messages);
        let boundary = analysis
            .latest_boundary
            .expect("expected EditTestPass boundary");
        assert_eq!(
            boundary,
            SubtaskBoundary::EditTestPass {
                paths: vec!["src/parser.rs".to_string()],
                boundary_msg_idx: 4,
            }
        );
        assert!(analysis.closed_paths.contains("src/parser.rs"));
        assert!(analysis.active_edited_paths.is_empty());

        let tombstone = format_subtask_tombstone(&boundary);
        assert!(tombstone.starts_with("[subtask_closed:"));
        assert!(tombstone.ends_with(']'));
        assert!(
            estimate_tokens(&tombstone) <= 48,
            "tombstone exceeded 48 tokens: {} ({tombstone})",
            estimate_tokens(&tombstone)
        );
    }

    #[test]
    fn fsm_detects_git_commit_transition_and_reopens_re_edited_file() {
        let messages = vec![
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": "{\"file_path\": \"src/a.rs\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "run_command", "arguments": "{\"command\": \"git commit -m 'feat: a'\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": "[main 1234567] feat: a\n 1 file changed, 10 insertions(+)"}),
        ];

        let boundary = detect_subtask_boundary(&messages).expect("expected GitTransition");
        assert!(matches!(boundary, SubtaskBoundary::GitTransition { .. }));
        let tombstone = format_subtask_tombstone(&boundary);
        assert!(tombstone.starts_with("[subtask_closed:"));
        assert!(estimate_tokens(&tombstone) <= 48);

        // Re-editing `src/a.rs` in a later turn removes it from `closed_paths`.
        let mut extended = messages;
        extended.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c3",
                "type": "function",
                "function": {"name": "edit_file", "arguments": "{\"path\": \"src/a.rs\"}"}
            }]
        }));
        extended.push(json!({"role": "tool", "tool_call_id": "c3", "content": "ok"}));
        let analysis = analyze_subtasks(&extended);
        assert!(!analysis.closed_paths.contains("src/a.rs"));
        assert_eq!(analysis.active_edited_paths, vec!["src/a.rs".to_string()]);
    }

    #[test]
    fn compute_l_work_with_page_faults_scales_and_respects_epoch_policy_ceiling() {
        assert_eq!(compute_l_work_with_page_faults(8_000, 0), 8_000);
        assert_eq!(compute_l_work_with_page_faults(8_000, 1), 10_000);
        assert_eq!(compute_l_work_with_page_faults(8_000, 2), 12_000);
        assert_eq!(compute_l_work_with_page_faults(8_000, 3), 14_000);
        assert_eq!(compute_l_work_with_page_faults(8_000, 4), 16_000);
        assert_eq!(compute_l_work_with_page_faults(8_000, 99), 16_000);

        // Even when scaled `l_work` is huge, `EpochPolicy::compute` clamps it
        // cleanly within `s0_eff < l_min <= h_star <= c_safe`.
        let scaled = compute_l_work_with_page_faults(20_000, 4);
        let policy =
            EpochPolicy::compute(BackendKind::LocalExl3, 32_768, 4_096, 4_000, scaled, 800);
        assert!(policy.s0_eff < policy.l_min);
        assert!(policy.l_min <= policy.h_star);
        assert!(policy.h_star <= policy.c_safe);
    }
}
