//! ReFold + DeLoop.
//!
//! **ReFold k=3** keeps the most recent *k* oversized blocks of each kind in the
//! live context. Anything older is canonicalised, hashed, persisted as a
//! `memory_blocks` row (done by the gateway, asynchronously) and replaced in the
//! prompt by a one-line **DeLoop** stub:
//!
//! ```text
//! [folded:tool 412L 18234C -> mem:1a2b3c4d]
//! │ fn resolve_adapter(kind: &str) -> Box<dyn ReasoningAdapter>
//! │ "provider": { "base_url": "http://127.0.0.1:8082" }
//! ```
//!
//! The stub preserves code/JSON symbol lines so the model keeps structural
//! knowledge, and the explicit `-> mem:id` tells it the content is already seen
//! (and retrievable via `recall_memory`), which is what stops the re-read loop.
//! Folding is idempotent because ids are content-addressed over the *canonical*
//! text: repeated identical output collapses into the same block (`DeLoop`).

use crate::canonical::canonicalize_terminal;
use crate::types::{BlockKind, FoldedBlock};

#[derive(Debug, Clone)]
pub struct RefoldConfig {
    /// Number of most-recent oversized blocks kept verbatim, per kind.
    pub keep_recent: usize,
    /// Inline budget (characters) for tool/bash/read/prose blocks.
    pub max_inline_chars: usize,
    /// Inline budget for reasoning blocks (cheaper to fold).
    pub max_think_chars: usize,
    /// Maximum preserved symbol lines per folded block.
    pub symbol_budget_lines: usize,
    /// Character budget for the extractive summary.
    pub summary_chars: usize,
    /// Namespace salt mixed into `mem_id` so two projects that fold identical
    /// text do not fight over the same row. Empty in unit tests.
    pub salt: String,
    /// Milestone batching: folding boundaries advance every `stride` foldable
    /// blocks of a kind instead of on every request. `1` folds immediately;
    /// `3` leaves up to two blocks pending so the prompt prefix (and TabbyAPI's
    /// prefix cache) stays stable for a few turns longer.
    pub stride: usize,
    /// Adaptive valve. Summed characters of the blocks that `stride` is leaving
    /// inline (`PendingMilestone`). When the batch exceeds this budget the
    /// milestone is skipped and the pending blocks fold on the current turn, so
    /// a huge tool/test dump cannot pile up between milestones. `0` disables
    /// batching entirely (equivalent to `stride = 1`).
    pub pending_max_chars: usize,
    /// Never fold a block that lexically overlaps the latest user message.
    pub query_guard: bool,
    /// Minimum fraction of the query's significant terms a block must contain
    /// to be protected by the query guard.
    pub query_guard_min_overlap: f32,
    /// Minimum number of shared significant terms (bounded by query length).
    pub query_guard_min_terms: usize,
    /// Also protect a block whose file path is one hop away in `code_edges`
    /// from a file the user named in the latest message.
    pub query_guard_graph: bool,
    /// Coordinated Epoch Flushing: whenever ANY kind triggers a fold on a turn
    /// (by `stride` or `pending_max_chars`), also flush all currently
    /// `PendingMilestone` blocks across other kinds in the same turn so the
    /// prefix cache pays one consolidated re-prefill instead of multiple
    /// cascading invalidations 1-2 turns later.
    pub coordinated_epoch: bool,
}

impl Default for RefoldConfig {
    fn default() -> Self {
        Self {
            keep_recent: 3,
            max_inline_chars: 3_000,
            max_think_chars: 1_200,
            symbol_budget_lines: 20,
            summary_chars: 400,
            salt: String::new(),
            stride: 3,
            pending_max_chars: 24_000,
            query_guard: true,
            query_guard_min_overlap: 0.34,
            query_guard_min_terms: 2,
            query_guard_graph: true,
            coordinated_epoch: true,
        }
    }
}

/// Structural context for the query guard: relative paths that are connected to
/// the files the user named, resolved by the gateway from `code_edges`.
#[derive(Debug, Clone, Default)]
pub struct QueryLinks {
    pub paths: std::collections::HashSet<String>,
}

impl QueryLinks {
    fn protects(&self, input: &RefoldInput) -> bool {
        let path = input.path.as_deref().unwrap_or("").trim_start_matches("./");
        if path.is_empty() {
            return false;
        }
        // Indexer paths are project-relative; tool-call paths are often
        // absolute. Match either direction on whole path segments.
        self.paths
            .iter()
            .any(|linked| ends_with_segments(path, linked) || ends_with_segments(linked, path))
    }
}

fn ends_with_segments(path: &str, suffix: &str) -> bool {
    let suffix = suffix.trim_start_matches("./");
    if suffix.is_empty() {
        return false;
    }
    if path == suffix {
        return true;
    }
    path.len() > suffix.len()
        && path.ends_with(suffix)
        && path.as_bytes()[path.len() - suffix.len() - 1] == b'/'
}

#[derive(Debug, Clone)]
pub struct RefoldInput {
    pub kind: BlockKind,
    pub content: String,
    pub path: Option<String>,
    pub symbol: Option<String>,
    pub line_start: Option<i32>,
    pub line_end: Option<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FoldReason {
    /// Too small to matter.
    UnderBudget,
    /// Oversized but within the newest `k` of its kind.
    KeptRecent,
    /// Oversized, beyond `keep_recent`, but still waiting for the next
    /// `stride` milestone before its whole batch is folded.
    PendingMilestone,
    /// Folded ahead of its milestone because the pending batch passed the
    /// adaptive valve budget.
    FoldedByPressure,
    /// Pending milestone in another kind flushed together with a fold triggered
    /// on this turn to consolidate KV-cache prefix invalidation.
    FoldedByEpoch,
    /// Oversized and old enough to fold, but the user is asking about it.
    ProtectedByQuery,
    /// Folded into a new memory block.
    Folded,
    /// Folded, but the canonical content already has a block; the stub points at it.
    FoldedDuplicate,
}

#[derive(Debug, Clone)]
pub struct FoldingDecision {
    pub original_index: usize,
    pub reason: FoldReason,
    /// Text to use in the live context. `None` means "keep the original".
    pub replacement: Option<String>,
    /// Block to persist. `None` for under-budget/kept/duplicate decisions.
    pub block: Option<FoldedBlock>,
}

impl FoldingDecision {
    pub fn is_folded(&self) -> bool {
        matches!(
            self.reason,
            FoldReason::Folded
                | FoldReason::FoldedDuplicate
                | FoldReason::FoldedByPressure
                | FoldReason::FoldedByEpoch
        )
    }
}

/// Decide, for every input block, whether to keep it or fold it.
///
/// Kept decisions are computed newest→oldest so the most recent `k` oversized
/// blocks per kind survive. Folding then advances in `stride` milestones, and a
/// block that lexically overlaps the active query is protected from folding.
/// Returned decisions are in input order.
pub fn plan_refold(inputs: &[RefoldInput], cfg: &RefoldConfig) -> Vec<FoldingDecision> {
    plan_refold_guarded(inputs, cfg, None)
}

/// Query-aware variant used by the proxy: `query` is the latest user message.
pub fn plan_refold_guarded(
    inputs: &[RefoldInput],
    cfg: &RefoldConfig,
    query: Option<&str>,
) -> Vec<FoldingDecision> {
    plan_refold_linked(inputs, cfg, query, &QueryLinks::default())
}

/// Query-aware variant that also receives structurally connected paths. A block
/// whose `path` is one hop from a file named in the query is protected even
/// without lexical overlap: the user asked about `a.rs`, and `b.rs` is the
/// module `a.rs` imports.
pub fn plan_refold_linked(
    inputs: &[RefoldInput],
    cfg: &RefoldConfig,
    query: Option<&str>,
    links: &QueryLinks,
) -> Vec<FoldingDecision> {
    let mut decisions: Vec<Option<FoldingDecision>> = vec![None; inputs.len()];
    let mut by_kind: [Vec<usize>; 6] = Default::default();

    for (idx, input) in inputs.iter().enumerate() {
        let budget = input.kind.inline_budget(cfg);
        if input.content.len() <= budget {
            decisions[idx] = Some(FoldingDecision {
                original_index: idx,
                reason: FoldReason::UnderBudget,
                replacement: None,
                block: None,
            });
        } else {
            by_kind[kind_slot(input.kind)].push(idx);
        }
    }

    let query_terms = query.map(significant_terms).unwrap_or_default();
    let graph_guard = cfg.query_guard && cfg.query_guard_graph;
    let protected = |input: &RefoldInput| {
        cfg.query_guard
            && (query_protects(&input.content, &query_terms, cfg)
                || (graph_guard && links.protects(input)))
    };
    let stride = cfg.stride.max(1);
    let keep = cfg.keep_recent;
    let mut seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut kind_folded = [false; 6];

    for (slot, indices) in by_kind.iter().enumerate() {
        let total = indices.len();
        let keep_count = total.min(keep);
        let foldable = &indices[..total - keep_count];

        // Milestone batching: fold in whole `stride` groups, oldest first. The
        // newest `foldable.len() % stride` blocks normally wait for the next
        // milestone, which keeps the prompt prefix stable across turns.
        let milestone = foldable.len() / stride * stride;

        // Adaptive valve: measure what the milestone would leave inline. The
        // query guard is applied first, because a protected block is staying
        // inline on purpose and must not inflate the pressure reading.
        let pending_chars: usize = foldable[milestone..]
            .iter()
            .filter(|&&idx| !protected(&inputs[idx]))
            .map(|&idx| inputs[idx].content.len())
            .sum();
        let fold_count = if pending_chars > cfg.pending_max_chars {
            foldable.len()
        } else {
            milestone
        };

        for (pos, &idx) in foldable.iter().enumerate() {
            if pos >= fold_count {
                let reason = if protected(&inputs[idx]) {
                    FoldReason::ProtectedByQuery
                } else {
                    FoldReason::PendingMilestone
                };
                decisions[idx] = Some(FoldingDecision {
                    original_index: idx,
                    reason,
                    replacement: None,
                    block: None,
                });
                continue;
            }
            if protected(&inputs[idx]) {
                decisions[idx] = Some(FoldingDecision {
                    original_index: idx,
                    reason: FoldReason::ProtectedByQuery,
                    replacement: None,
                    block: None,
                });
                continue;
            }
            let mut decision = fold_decision(idx, inputs, cfg, &mut seen);
            // Positions past the regular milestone only got here because the
            // valve tripped; report that so callers can log the emergency path.
            if pos >= milestone && decision.reason == FoldReason::Folded {
                decision.reason = FoldReason::FoldedByPressure;
            }
            if decision.is_folded() {
                kind_folded[slot] = true;
            }
            decisions[idx] = Some(decision);
        }

        for &idx in &indices[total - keep_count..] {
            decisions[idx] = Some(FoldingDecision {
                original_index: idx,
                reason: FoldReason::KeptRecent,
                replacement: None,
                block: None,
            });
        }
    }

    // Coordinated Epoch Flushing: if any kind triggered a fold on this turn,
    // flush currently PendingMilestone blocks across other kinds too so all
    // pending folds share one prefix invalidation instead of cascading across
    // the next 1-2 turns. KeptRecent and ProtectedByQuery are untouched.
    if cfg.coordinated_epoch && kind_folded.iter().any(|&f| f) {
        for slot in decisions.iter_mut() {
            let Some(existing) = slot.as_ref() else {
                continue;
            };
            if existing.reason != FoldReason::PendingMilestone {
                continue;
            }
            let idx = existing.original_index;
            if kind_folded[kind_slot(inputs[idx].kind)] {
                continue;
            }
            let mut flushed = fold_decision(idx, inputs, cfg, &mut seen);
            if flushed.reason == FoldReason::Folded {
                flushed.reason = FoldReason::FoldedByEpoch;
            }
            *slot = Some(flushed);
        }
    }

    decisions
        .into_iter()
        .enumerate()
        .map(|(i, d)| {
            d.unwrap_or(FoldingDecision {
                original_index: i,
                reason: FoldReason::UnderBudget,
                replacement: None,
                block: None,
            })
        })
        .collect()
}

fn fold_decision(
    idx: usize,
    inputs: &[RefoldInput],
    cfg: &RefoldConfig,
    seen: &mut std::collections::HashMap<String, String>,
) -> FoldingDecision {
    let input = &inputs[idx];
    // Fold. Canonicalise first: ids must be stable across TTY/ANSI noise.
    let canonical = canonicalize_terminal(&input.content);
    let mem_id = FoldedBlock::mem_id_for_salted(&canonical, &cfg.salt);
    let line_count = FoldedBlock::line_count(&canonical);
    let line_start = input.line_start.unwrap_or(1);
    let line_end = input
        .line_end
        .unwrap_or_else(|| line_start.saturating_add(line_count).saturating_sub(1));

    if let Some(existing_mem_id) = seen.get(&mem_id) {
        return FoldingDecision {
            original_index: idx,
            reason: FoldReason::FoldedDuplicate,
            replacement: Some(format!(
                "[folded:dup {}L -> {}]",
                line_count, existing_mem_id
            )),
            block: None,
        };
    }

    // A huge JSON array from a tool/bash call has almost no prose to summarise:
    // keep its structure (length, schema, head/tail, anomalies) instead of the
    // first 400 characters, which would all belong to element #1, and surface
    // that compact summary inside the inline stub so the LLM sees anomalies
    // without needing an extra recall_memory call.
    let (summary, kept_symbols) = match input.kind {
        BlockKind::Tool | BlockKind::Bash => {
            if let Some(json_summary) =
                crate::canonical::summarize_json_array(&canonical, cfg.summary_chars)
            {
                let syms = if cfg.symbol_budget_lines > 0 {
                    vec![format!("│ {json_summary}")]
                } else {
                    Vec::new()
                };
                (json_summary, syms)
            } else {
                (
                    extract_summary(&canonical, cfg.summary_chars),
                    extract_symbols(&canonical, cfg.symbol_budget_lines),
                )
            }
        }
        _ => (
            extract_summary(&canonical, cfg.summary_chars),
            extract_symbols(&canonical, cfg.symbol_budget_lines),
        ),
    };
    let block = FoldedBlock {
        mem_id: mem_id.clone(),
        kind: input.kind,
        path: input.path.clone().unwrap_or_default(),
        symbol: input.symbol.clone().unwrap_or_default(),
        line_start,
        line_end,
        summary,
        kept_symbols,
        content_sha256: FoldedBlock::content_hash(&canonical),
        raw_content: canonical,
    };
    let replacement = block.stub();
    seen.insert(mem_id, replacement.clone());
    FoldingDecision {
        original_index: idx,
        reason: FoldReason::Folded,
        replacement: Some(replacement),
        block: Some(block),
    }
}

/// Significant query terms: lowercased words of 3+ characters, minus English
/// glue words and ubiquitous code vocabulary. Used only by the query guard.
pub fn significant_terms(text: &str) -> std::collections::HashSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "this", "that", "from", "into", "you", "your", "please",
        "fix", "add", "make", "use", "using", "code", "file", "line", "src", "error", "errors",
        "now", "hay", "que", "los", "las", "con", "por", "para", "una", "del", "como", "este",
    ];
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| !STOP.contains(&w.as_str()))
        .collect()
}

fn query_protects(
    content: &str,
    query_terms: &std::collections::HashSet<String>,
    cfg: &RefoldConfig,
) -> bool {
    if query_terms.is_empty() {
        return false;
    }
    let block_terms = significant_terms(content);
    let shared = query_terms.intersection(&block_terms).count();
    let needed = cfg.query_guard_min_terms.min(query_terms.len()).max(1);
    shared >= needed && (shared as f32 / query_terms.len() as f32) >= cfg.query_guard_min_overlap
}

fn kind_slot(kind: BlockKind) -> usize {
    match kind {
        BlockKind::Read => 0,
        BlockKind::Bash => 1,
        BlockKind::Think => 2,
        BlockKind::Prose => 3,
        BlockKind::Tool => 4,
        BlockKind::Folded => 5,
    }
}

/// Extract the first meaningful lines up to `budget` characters.
pub fn extract_summary(canonical: &str, budget: usize) -> String {
    let mut out = String::new();
    for line in canonical.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
        if out.len() >= budget {
            break;
        }
    }
    if out.len() > budget {
        let mut cut = budget;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push('…');
    }
    out
}

/// Keep structure-bearing lines: definitions, JSON keys, imports, errors.
pub fn extract_symbols(canonical: &str, budget_lines: usize) -> Vec<String> {
    if budget_lines > 0 {
        if let Some(json_summary) = crate::canonical::summarize_json_array(canonical, 400) {
            return vec![format!("│ {json_summary}")];
        }
    }
    let mut kept: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut extra_skipped = 0usize;

    for line in canonical.lines() {
        let t = line.trim_end();
        if t.trim().is_empty() {
            continue;
        }
        if !is_symbol_line(t) {
            continue;
        }
        let normalized = t.trim().to_string();
        // Deduplicate identical symbol lines (very common in repeated test output).
        if !seen.insert(normalized.clone()) {
            continue;
        }
        if kept.len() >= budget_lines {
            extra_skipped += 1;
            continue;
        }
        // Cap absurdly long lines (minified JSON) but keep their head.
        let mut line = if normalized.len() > 200 {
            let mut cut = 200;
            while cut > 0 && !normalized.is_char_boundary(cut) {
                cut -= 1;
            }
            format!("{} …", &normalized[..cut])
        } else {
            normalized
        };
        if line.len() > 1 && !line.starts_with('│') {
            line = format!("│ {line}");
        }
        kept.push(line);
    }

    if extra_skipped > 0 {
        kept.push(format!("│ … (+{extra_skipped} more symbols)"));
    }
    kept
}

fn is_symbol_line(line: &str) -> bool {
    let t = line.trim_start();

    // Code definitions across languages, including Rust attrs/visibility.
    const KEYWORDS: &[&str] = &[
        "fn ",
        "pub fn",
        "pub(crate) fn",
        "async fn",
        "pub async fn",
        "def ",
        "class ",
        "struct ",
        "enum ",
        "impl ",
        "trait ",
        "interface ",
        "type ",
        "const ",
        "static ",
        "function ",
        "export ",
        "import ",
        "from ",
        "use ",
        "mod ",
        "let ",
        "var ",
        "package ",
        "namespace ",
        "SELECT ",
        "select ",
        "CREATE TABLE",
        "create table",
        "ALTER TABLE",
    ];
    for kw in KEYWORDS {
        if t.starts_with(kw) {
            return true;
        }
    }

    // A JSON/YAML key at the start of a line: `"key":` / `key: value`.
    if let Some(after_quote) = t.strip_prefix('"') {
        if let Some(colon) = after_quote.find('"') {
            let rest = &after_quote[colon + 1..];
            if rest.trim_start().starts_with(':') {
                return true;
            }
        }
    }

    // Structural closers with a comment, and arrow functions.
    if t.starts_with('}') && t.contains("//") {
        return true;
    }
    if t.contains("=>") && t.ends_with('{') {
        return true;
    }

    // Errors are the highest-value lines in a terminal capture.
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("error")
        || lower.starts_with("fatal")
        || lower.starts_with("panic")
        || lower.starts_with("traceback")
        || lower.starts_with("failed")
        || lower.starts_with("✗")
        || lower.starts_with("error[")
    {
        return true;
    }

    // Git/diff hunk headers.
    if t.starts_with("+++") || t.starts_with("---") || t.starts_with("@@ ") {
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn big(kind: BlockKind, tag: &str) -> RefoldInput {
        RefoldInput {
            kind,
            content: format!("{tag}\n{}", "x".repeat(4000)),
            path: Some(format!("src/{tag}.rs")),
            symbol: Some(tag.to_string()),
            line_start: Some(10),
            line_end: Some(80),
        }
    }

    #[test]
    fn keeps_three_most_recent_per_kind() {
        let cfg = RefoldConfig::default();
        let inputs: Vec<RefoldInput> = (0..8)
            .map(|i| big(BlockKind::Tool, &format!("b{i}")))
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        // 8 oversized blocks: keep the newest 3, fold 3 (one full stride of the
        // 5 foldable), leave 2 pending for the next milestone.
        for d in plan.iter().take(3) {
            assert_eq!(d.reason, FoldReason::Folded);
        }
        assert_eq!(plan[3].reason, FoldReason::PendingMilestone);
        assert_eq!(plan[4].reason, FoldReason::PendingMilestone);
        for d in plan.iter().skip(5) {
            assert_eq!(d.reason, FoldReason::KeptRecent);
        }
        assert!(plan[0]
            .replacement
            .as_ref()
            .unwrap()
            .starts_with("[folded:tool "));
        assert!(plan[0].block.is_some());
    }

    #[test]
    fn stride_one_folds_every_eligible_block() {
        let cfg = RefoldConfig {
            stride: 1,
            ..Default::default()
        };
        let inputs: Vec<RefoldInput> = (0..5)
            .map(|i| big(BlockKind::Bash, &format!("s{i}")))
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        assert_eq!(plan[0].reason, FoldReason::Folded);
        assert_eq!(plan[1].reason, FoldReason::Folded);
        assert!(plan
            .iter()
            .skip(2)
            .all(|d| d.reason == FoldReason::KeptRecent));
    }

    #[test]
    fn stride_three_leaves_the_remainder_pending() {
        let cfg = RefoldConfig {
            keep_recent: 0,
            stride: 3,
            pending_max_chars: 24_000,
            ..Default::default()
        };
        let inputs: Vec<RefoldInput> = (0..8)
            .map(|i| big(BlockKind::Tool, &format!("p{i}")))
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        // 8 foldable, stride 3: 6 fold now, 2 wait for the next milestone.
        assert!(plan[..6].iter().all(|d| d.reason == FoldReason::Folded));
        assert!(plan[6..]
            .iter()
            .all(|d| d.reason == FoldReason::PendingMilestone));
    }

    #[test]
    fn adaptive_valve_folds_pending_blocks_over_the_budget() {
        let cfg = RefoldConfig {
            keep_recent: 0,
            stride: 3,
            pending_max_chars: 24_000,
            ..Default::default()
        };
        let inputs: Vec<RefoldInput> = (0..5)
            .map(|i| RefoldInput {
                content: format!("v{i}\n{}", "y".repeat(15_000)),
                ..big(BlockKind::Bash, &format!("v{i}"))
            })
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        // Milestone is 3, but the 2 pending blocks add up to 30k chars, so the
        // valve folds them on this turn instead of waiting three more prompts.
        assert_eq!(plan[0].reason, FoldReason::Folded);
        assert_eq!(plan[2].reason, FoldReason::Folded);
        assert_eq!(plan[3].reason, FoldReason::FoldedByPressure);
        assert_eq!(plan[4].reason, FoldReason::FoldedByPressure);
        assert!(plan[4].block.is_some());
        assert!(plan[4]
            .replacement
            .as_ref()
            .unwrap()
            .starts_with("[folded:bash "));
    }

    #[test]
    fn adaptive_valve_stays_closed_below_the_budget() {
        let cfg = RefoldConfig {
            keep_recent: 0,
            stride: 3,
            pending_max_chars: 10_000,
            ..Default::default()
        };
        let inputs: Vec<RefoldInput> = (0..5)
            .map(|i| RefoldInput {
                content: format!("s{i}\n{}", "y".repeat(3_000)),
                ..big(BlockKind::Bash, &format!("s{i}"))
            })
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        // Two pending blocks of ~3k chars stay under the 10k valve.
        assert_eq!(plan[3].reason, FoldReason::PendingMilestone);
        assert_eq!(plan[4].reason, FoldReason::PendingMilestone);
    }

    #[test]
    fn query_guard_protects_the_block_the_user_is_asking_about() {
        let cfg = RefoldConfig {
            stride: 1,
            ..Default::default()
        };
        let mut blocker = big(BlockKind::Read, "parser");
        blocker.content = format!(
            "fn parse_adapter_registry() {{\n{}\n}}",
            "let registry = load_adapters();\n".repeat(300)
        );
        let mut unrelated = big(BlockKind::Read, "css");
        unrelated.content = format!("body {{\n{}\n}}", "color: red;\n".repeat(500));
        let inputs = vec![
            blocker,
            unrelated,
            big(BlockKind::Read, "n1"),
            big(BlockKind::Read, "n2"),
            big(BlockKind::Read, "n3"),
        ];
        let plan = plan_refold_guarded(
            &inputs,
            &cfg,
            Some("parse_adapter_registry load_adapters registry override"),
        );
        assert_eq!(plan[0].reason, FoldReason::ProtectedByQuery);
        assert_eq!(plan[1].reason, FoldReason::Folded);
        assert_eq!(plan[0].replacement, None);
    }

    #[test]
    fn query_guard_is_off_when_the_query_is_empty() {
        let cfg = RefoldConfig {
            stride: 1,
            ..Default::default()
        };
        let inputs: Vec<RefoldInput> = (0..4)
            .map(|i| big(BlockKind::Tool, &format!("q{i}")))
            .collect();
        let plan = plan_refold_guarded(&inputs, &cfg, Some("   "));
        assert_eq!(plan[0].reason, FoldReason::Folded);
    }

    #[test]
    fn graph_link_protects_a_structurally_connected_file() {
        let cfg = RefoldConfig {
            stride: 1,
            ..Default::default()
        };
        let mut linked = big(BlockKind::Read, "transform.rs");
        linked.path = Some("src/transform.rs".to_string());
        linked.content = format!("fn transform() {{\n{}\n}}", "let x = 1;\n".repeat(400));
        let inputs = vec![
            linked,
            big(BlockKind::Read, "n1"),
            big(BlockKind::Read, "n2"),
            big(BlockKind::Read, "n3"),
            big(BlockKind::Read, "n4"),
            big(BlockKind::Read, "n5"),
            big(BlockKind::Read, "n6"),
            big(BlockKind::Read, "n7"),
        ];
        let links = QueryLinks {
            paths: ["src/transform.rs".to_string()].into_iter().collect(),
        };
        // The query names the caller (`src/parser.rs`), not `transform.rs`.
        let plan = plan_refold_linked(&inputs, &cfg, Some("fix src/parser.rs"), &links);
        assert_eq!(plan[0].reason, FoldReason::ProtectedByQuery);
        assert!(plan[1..5].iter().all(|d| d.reason == FoldReason::Folded));
    }

    #[test]
    fn graph_guard_can_be_disabled() {
        let cfg = RefoldConfig {
            stride: 1,
            query_guard_graph: false,
            ..Default::default()
        };
        let mut linked = big(BlockKind::Read, "transform.rs");
        linked.path = Some("src/transform.rs".to_string());
        linked.content = format!("fn transform() {{\n{}\n}}", "let x = 1;\n".repeat(400));
        let inputs = vec![
            linked,
            big(BlockKind::Read, "n1"),
            big(BlockKind::Read, "n2"),
            big(BlockKind::Read, "n3"),
        ];
        let links = QueryLinks {
            paths: ["src/transform.rs".to_string()].into_iter().collect(),
        };
        let plan = plan_refold_linked(&inputs, &cfg, Some("fix src/parser.rs"), &links);
        assert_eq!(plan[0].reason, FoldReason::Folded);
    }

    #[test]
    fn query_links_match_absolute_and_relative_paths() {
        let links = QueryLinks {
            paths: ["src/transform.rs".to_string()].into_iter().collect(),
        };
        let mut input = big(BlockKind::Read, "x");
        input.path = Some("/srv/project/src/transform.rs".to_string());
        assert!(links.protects(&input));
        input.path = Some("src/transform.rs".to_string());
        assert!(links.protects(&input));
        input.path = Some("src/transformer.rs".to_string());
        assert!(!links.protects(&input));
    }

    #[test]
    fn json_tool_result_gets_a_structural_summary() {
        let rows: Vec<String> = (0..40)
            .map(|i| {
                format!(
                    r#"{{"id":{i},"name":"row {i}","blob":"{}","status":"ok"}}"#,
                    "x".repeat(120)
                )
            })
            .collect();
        let cfg = RefoldConfig {
            stride: 1,
            ..Default::default()
        };
        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Bash,
                content: format!("[{}]", rows.join(",")),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            big(BlockKind::Bash, "n1"),
            big(BlockKind::Bash, "n2"),
            big(BlockKind::Bash, "n3"),
            big(BlockKind::Bash, "n4"),
            big(BlockKind::Bash, "n5"),
            big(BlockKind::Bash, "n6"),
            big(BlockKind::Bash, "n7"),
        ];
        let plan = plan_refold(&inputs, &cfg);
        let block = plan[0].block.as_ref().expect("block should be folded");
        assert!(block.summary.starts_with("[json_array len=40"));
        assert!(block.raw_content.starts_with('['));
    }

    #[test]
    fn small_blocks_are_never_folded() {
        let cfg = RefoldConfig::default();
        let inputs: Vec<RefoldInput> = (0..10)
            .map(|i| RefoldInput {
                kind: BlockKind::Tool,
                content: format!("tiny {i}"),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            })
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        assert!(plan.iter().all(|d| d.reason == FoldReason::UnderBudget));
        assert!(plan.iter().all(|d| d.replacement.is_none()));
    }

    #[test]
    fn identical_old_blocks_collapse_to_one_memory_id() {
        let cfg = RefoldConfig::default();
        let mut inputs: Vec<RefoldInput> = (0..4)
            .map(|i| big(BlockKind::Tool, &format!("t{i}")))
            .collect();
        // Two old, identical blocks (same canonical content) after the recent 3.
        let dup = RefoldInput {
            kind: BlockKind::Tool,
            content: format!("duplicate\n{}", "y".repeat(5000)),
            path: None,
            symbol: None,
            line_start: None,
            line_end: None,
        };
        inputs.insert(0, dup.clone());
        inputs.insert(0, dup);
        let plan = plan_refold(&inputs, &cfg);
        // Oldest duplicate owns the block and the next one becomes a stub
        // pointing at the same id (DeLoop collapses repeated output).
        assert_eq!(plan[0].reason, FoldReason::Folded);
        assert_eq!(plan[1].reason, FoldReason::FoldedDuplicate);
        let id1 = plan[1].replacement.clone().unwrap();
        let id0 = plan[0].block.as_ref().unwrap().mem_id.clone();
        assert!(id1.contains(&id0));
        assert!(plan[1].block.is_none());
    }

    #[test]
    fn think_budget_triggers_before_tool_budget() {
        let cfg = RefoldConfig::default();
        let content = "z".repeat(1_500);
        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Think,
                content: content.clone(),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Tool,
                content,
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
        ];
        let plan = plan_refold(&inputs, &cfg);
        assert_eq!(plan[0].reason, FoldReason::KeptRecent); // 1500 > 1200, newest of kind
        assert_eq!(plan[1].reason, FoldReason::UnderBudget); // 1500 < 3000 tool budget
    }

    #[test]
    fn stub_is_one_line_plus_preserved_symbols() {
        let cfg = RefoldConfig::default();
        let mut content = String::new();
        for i in 0..4 {
            content.push_str(&format!("[tool{i}]\n"));
            content.push_str(&format!("fn handler_{i}() {{\n"));
            content.push_str(&"body\n".repeat(600));
        }
        let inputs: Vec<RefoldInput> = (0..8)
            .map(|i| RefoldInput {
                kind: BlockKind::Bash,
                content: content.clone() + &format!("tail{i}"),
                path: Some("src/lib.rs".into()),
                symbol: None,
                line_start: None,
                line_end: None,
            })
            .collect();
        let plan = plan_refold(&inputs, &cfg);
        let stub = plan[0].replacement.as_ref().unwrap();
        let first = stub.lines().next().unwrap();
        assert!(first.starts_with("[folded:bash "));
        assert!(first.contains("-> mem:"));
        assert!(stub.contains("│ fn handler_0() {"));
    }

    #[test]
    fn json_and_error_lines_survive_folding() {
        let text = format!(
            "{{\n  \"provider\": \"qwen\",\n  \"base_url\": \"http://x\"\n}}\nerror[E0425]: cannot find value `x`\n{}",
            "noise\n".repeat(800)
        );
        let syms = extract_symbols(&text, 20);
        assert!(syms.iter().any(|s| s.contains("\"provider\"")));
        assert!(syms.iter().any(|s| s.contains("\"base_url\"")));
        assert!(syms.iter().any(|s| s.contains("error[E0425]")));
    }

    #[test]
    fn symbol_budget_reports_overflow() {
        let text: String = (0..50).map(|i| format!("fn f{i}() {{}}\n")).collect();
        let syms = extract_symbols(&text, 5);
        assert_eq!(syms.len(), 6);
        assert!(syms.last().unwrap().contains("+45 more symbols"));
    }

    #[test]
    fn decisions_preserve_input_order_and_ranges() {
        let cfg = RefoldConfig::default();
        let mut inputs = vec![
            big(BlockKind::Read, "old"),
            RefoldInput {
                kind: BlockKind::Read,
                content: "small".into(),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
        ];
        for i in 0..6 {
            inputs.push(big(BlockKind::Read, &format!("n{i}")));
        }
        let plan = plan_refold(&inputs, &cfg);
        for (i, decision) in plan.iter().enumerate() {
            assert_eq!(decision.original_index, i);
        }
        // 7 oversized reads: newest 3 kept, 4 foldable → one stride of 3 folded.
        assert_eq!(plan[0].reason, FoldReason::Folded);
        assert_eq!(plan[2].reason, FoldReason::Folded);
        assert_eq!(plan[3].reason, FoldReason::Folded);
        assert_eq!(plan[4].reason, FoldReason::PendingMilestone);
        let block = plan[0].block.as_ref().unwrap();
        assert_eq!(block.line_start, 10);
        assert_eq!(block.line_end, 80);
    }

    #[test]
    fn summary_is_bounded() {
        let text = "line one\nline two\nline three\n";
        let s = extract_summary(text, 10);
        assert!(s.chars().count() <= 11, "got {s:?}");
        assert!(s.starts_with("line"));
        assert!(s.ends_with('…'));
    }

    #[test]
    fn extract_symbols_respects_utf8_boundaries() {
        // "let " + one ASCII byte puts byte offset 200 in the middle of a
        // two-byte char: slicing at 200 verbatim would panic.
        let line = format!("let x{}", "áéíóúñ".repeat(40));
        assert!(line.len() > 200);
        assert!(
            !line.is_char_boundary(200),
            "test fixture must straddle 200"
        );

        let kept = extract_symbols(&line, 10);
        assert_eq!(kept.len(), 1);
        assert!(kept[0].starts_with("│ let x"));
        assert!(kept[0].ends_with('…'));
        assert!(kept[0].len() <= "│ ".len() + 200 + " …".len());
    }

    #[test]
    fn json_array_index_142_outlier_survives_in_summary_and_inline_stub() {
        let rows: Vec<String> = (0..200)
            .map(|i| {
                if i == 142 {
                    r#"{"disk_free_mb":41,"latency_ms":9840,"node":"shard-7b","status":"degraded"}"#
                        .to_string()
                } else {
                    let latency = 20 + (i * 11) % 470;
                    let disk = 4000 + (i * 97) % 60000;
                    format!(
                        r#"{{"disk_free_mb":{disk},"latency_ms":{latency},"node":"shard-{i:03}","status":"healthy"}}"#
                    )
                }
            })
            .collect();
        let cfg = RefoldConfig {
            stride: 1,
            ..Default::default()
        };
        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Bash,
                content: format!("[{}]", rows.join(",")),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            big(BlockKind::Bash, "n1"),
            big(BlockKind::Bash, "n2"),
            big(BlockKind::Bash, "n3"),
        ];
        let plan = plan_refold(&inputs, &cfg);
        assert_eq!(plan[0].reason, FoldReason::Folded);
        let block = plan[0].block.as_ref().expect("block should be folded");
        let stub = plan[0].replacement.as_ref().expect("stub should exist");

        for text in [&block.summary, stub] {
            assert!(text.contains("anomalies="), "missing anomalies in {text}");
            assert!(text.contains("shard-7b"), "missing shard-7b in {text}");
            assert!(text.contains("9840"), "missing 9840 in {text}");
            assert!(text.contains("41"), "missing 41 in {text}");
            assert!(text.contains("degraded"), "missing degraded in {text}");
        }
        assert!(stub.starts_with("[folded:bash "));
        assert!(stub.contains("│ [json_array len=200"));
    }

    #[test]
    fn coordinated_epoch_flushes_pending_milestones_across_other_kinds() {
        let cfg = RefoldConfig {
            keep_recent: 2,
            stride: 3,
            pending_max_chars: 50_000,
            coordinated_epoch: true,
            ..Default::default()
        };
        // Think has 5 oversized blocks: newest 2 KeptRecent, 3 foldable -> folds by stride=3.
        // Bash has 4 oversized blocks: newest 2 KeptRecent, 2 foldable -> normally PendingMilestone.
        // Read has 3 oversized blocks: newest 2 KeptRecent, 1 foldable -> normally PendingMilestone.
        let inputs = vec![
            big(BlockKind::Bash, "bash0"), // 0 -> PendingMilestone -> FoldedByEpoch
            big(BlockKind::Read, "read0"), // 1 -> PendingMilestone -> FoldedByEpoch
            big(BlockKind::Think, "t0"),   // 2 -> Folded (stride=3)
            big(BlockKind::Bash, "bash1"), // 3 -> PendingMilestone -> FoldedByEpoch
            big(BlockKind::Think, "t1"),   // 4 -> Folded (stride=3)
            big(BlockKind::Think, "t2"),   // 5 -> Folded (stride=3)
            big(BlockKind::Bash, "bash2"), // 6 -> KeptRecent
            big(BlockKind::Read, "read1"), // 7 -> KeptRecent
            big(BlockKind::Think, "t3"),   // 8 -> KeptRecent
            big(BlockKind::Bash, "bash3"), // 9 -> KeptRecent
            big(BlockKind::Read, "read2"), // 10 -> KeptRecent
            big(BlockKind::Think, "t4"),   // 11 -> KeptRecent
        ];
        let plan = plan_refold(&inputs, &cfg);
        assert_eq!(plan[0].reason, FoldReason::FoldedByEpoch);
        assert_eq!(plan[1].reason, FoldReason::FoldedByEpoch);
        assert_eq!(plan[2].reason, FoldReason::Folded);
        assert_eq!(plan[3].reason, FoldReason::FoldedByEpoch);
        assert_eq!(plan[4].reason, FoldReason::Folded);
        assert_eq!(plan[5].reason, FoldReason::Folded);
        // keep_recent must never be bypassed.
        for decision in &plan[6..12] {
            assert_eq!(decision.reason, FoldReason::KeptRecent);
            assert!(decision.replacement.is_none());
        }
        // Every epoch-flushed block retains its full FoldedBlock and inline stub for recall.
        assert!(plan[0].block.is_some());
        assert!(plan[1].block.is_some());
        assert!(plan[3].block.is_some());
    }

    #[test]
    fn coordinated_epoch_respects_query_guard_and_disabled_flag() {
        let mut protected_read = big(BlockKind::Read, "guard_target");
        protected_read.content = format!(
            "fn _require_queue_headroom() {{\n{}\n}}",
            "let headroom = statvfs_free_mb();\n".repeat(300)
        );
        let inputs = vec![
            protected_read,                // 0 -> ProtectedByQuery (must stay inline!)
            big(BlockKind::Bash, "bash0"), // 1 -> PendingMilestone -> FoldedByEpoch when enabled
            big(BlockKind::Think, "t0"),   // 2 -> Folded
            big(BlockKind::Think, "t1"),   // 3 -> Folded
            big(BlockKind::Think, "t2"),   // 4 -> Folded
            big(BlockKind::Read, "r1"),    // 5 -> KeptRecent
            big(BlockKind::Read, "r2"),    // 6 -> KeptRecent
            big(BlockKind::Read, "r3"),    // 7 -> KeptRecent
            big(BlockKind::Bash, "bash1"), // 8 -> KeptRecent
            big(BlockKind::Bash, "bash2"), // 9 -> KeptRecent
            big(BlockKind::Bash, "bash3"), // 10 -> KeptRecent
            big(BlockKind::Think, "t3"),   // 11 -> KeptRecent
            big(BlockKind::Think, "t4"),   // 12 -> KeptRecent
            big(BlockKind::Think, "t5"),   // 13 -> KeptRecent
        ];

        let cfg_on = RefoldConfig {
            coordinated_epoch: true,
            ..Default::default()
        };
        let plan_on = plan_refold_guarded(
            &inputs,
            &cfg_on,
            Some("Check _require_queue_headroom statvfs_free_mb"),
        );
        assert_eq!(plan_on[0].reason, FoldReason::ProtectedByQuery);
        assert!(plan_on[0].replacement.is_none());
        assert_eq!(plan_on[1].reason, FoldReason::FoldedByEpoch);

        let cfg_off = RefoldConfig {
            coordinated_epoch: false,
            ..Default::default()
        };
        let plan_off = plan_refold_guarded(
            &inputs,
            &cfg_off,
            Some("Check _require_queue_headroom statvfs_free_mb"),
        );
        assert_eq!(plan_off[0].reason, FoldReason::ProtectedByQuery);
        assert_eq!(plan_off[1].reason, FoldReason::PendingMilestone);
        assert!(plan_off[1].replacement.is_none());
    }

    #[test]
    fn coordinated_epoch_does_nothing_when_no_kind_triggers_a_fold() {
        let cfg = RefoldConfig {
            keep_recent: 1,
            stride: 3,
            pending_max_chars: 50_000,
            coordinated_epoch: true,
            ..Default::default()
        };
        // Each kind has only 2 foldable blocks (< stride 3, under pending_max_chars).
        let inputs = vec![
            big(BlockKind::Bash, "b0"),
            big(BlockKind::Bash, "b1"),
            big(BlockKind::Bash, "b2"),
            big(BlockKind::Think, "t0"),
            big(BlockKind::Think, "t1"),
            big(BlockKind::Think, "t2"),
        ];
        let plan = plan_refold(&inputs, &cfg);
        assert_eq!(plan[0].reason, FoldReason::PendingMilestone);
        assert_eq!(plan[1].reason, FoldReason::PendingMilestone);
        assert_eq!(plan[2].reason, FoldReason::KeptRecent);
        assert_eq!(plan[3].reason, FoldReason::PendingMilestone);
        assert_eq!(plan[4].reason, FoldReason::PendingMilestone);
        assert_eq!(plan[5].reason, FoldReason::KeptRecent);
    }
}
