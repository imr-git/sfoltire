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
    /// Detected or configured upstream context window (tokens). `0` disables the
    /// high-watermark check (always fold when eligible).
    pub max_ctx_tokens: usize,
    /// High-watermark fraction of available context (e.g. `0.45`–`0.55`) before
    /// mid-history `think`/`read`/`prose` blocks are compacted. `0.0` folds from turn 1.
    pub activate_pct: f32,
    /// Lower hysteresis target fraction (e.g. `0.25`): once a compaction epoch
    /// triggers at `activate_pct`, flush milestones and compact ancient sparse
    /// blocks together so live tokens drop well below `activate_pct`, keeping
    /// the prefix 100% append-only for many subsequent turns.
    pub target_low_pct: f32,
    /// Pre-prefill admission crushing threshold (characters) for noisy `bash`
    /// logs and large JSON arrays. `0` disables admission crushing.
    pub admission_crush_chars: usize,
    /// Maximum size (chars) for keeping the latest substantial `BlockKind::Prose`
    /// working-state reply inline past `tail_horizon` (`0` disables the floor).
    pub prose_floor_max_chars: usize,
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
            max_ctx_tokens: 0,
            activate_pct: 0.45,
            target_low_pct: 0.25,
            admission_crush_chars: 4_000,
            prose_floor_max_chars: 16_000,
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

pub(crate) fn ends_with_segments(path: &str, suffix: &str) -> bool {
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
    /// Noisy `bash` or JSON array output crushed at admission before entering
    /// the upstream KV cache.
    FoldedAtAdmission,
    /// Previously folded in this session; kept folded monotonically so the
    /// upstream prompt prefix never shifts in the middle.
    FoldedMonotonic,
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
    /// True when an already-folded monotonic/admission block also matched the
    /// latest query, so the gateway can surface a tail recall hint without
    /// breaking prefix monotonicity.
    pub query_matched: bool,
}

impl FoldingDecision {
    pub fn is_folded(&self) -> bool {
        matches!(
            self.reason,
            FoldReason::Folded
                | FoldReason::FoldedDuplicate
                | FoldReason::FoldedByPressure
                | FoldReason::FoldedByEpoch
                | FoldReason::FoldedAtAdmission
                | FoldReason::FoldedMonotonic
        )
    }
}

#[derive(Debug, Clone)]
pub struct RefoldSessionOptions<'a> {
    pub query: Option<&'a str>,
    pub links: &'a QueryLinks,
    pub committed_mem_ids: &'a std::collections::HashSet<String>,
    pub base_prompt_chars: usize,
    /// Calibrated `chars_per_token * 100` from previous turns of this session
    /// (e.g. `420` for 4.20 chars/tok on Python/Rust, `180` for CJK). `0` uses
    /// the conservative default (`355`).
    pub chars_per_token_x100: usize,
    /// Requested output generation budget (`max_tokens`), subtracted from
    /// `max_ctx_tokens` (capped at 1/3 of `max_ctx_tokens`) so compaction fires
    /// before `prompt + max_tokens` overflows the upstream context ceiling.
    pub reserve_output_tokens: usize,
    /// `CARTA` cold-prefix hook: true when the upstream prefix cache for this
    /// session is known to be cold/evicted, allowing free compaction above
    /// `target_low_pct` without paying extra cache-invalidation penalty.
    pub cold_cache: bool,
    /// Estimated tokens in the immutable fixed prefix (`system`/`developer`
    /// messages + `tools` definitions), read-only. Used to compute both
    /// `activate_pct` and `target_low_pct` relative to remaining headroom.
    pub fixed_prefix_tokens: usize,
    /// True when the active request exposes a `recall_memory` tool. When false
    /// and below watermark, newly admitted blocks use a `>= 8_000` char floor
    /// so compact tool outputs stay inline without requiring MCP recall.
    pub has_recall_tool: bool,
    /// Optional pure AST hop-distance map (`0..=3`, `None` = `>= 4` / dead
    /// branch) from the current Active Frontier in `code_edges`.
    pub ast_distances: Option<&'a crate::ast_eviction::AstDistanceMap>,
    /// Optional set of file paths belonging to closed sub-tasks (`Edit -> Test
    /// exit 0` or `git commit/checkout/switch exit 0`), queued for highest
    /// eviction priority on the next Epoch Sweep.
    pub closed_subtask_paths: Option<&'a std::collections::HashSet<String>>,
    /// Upstream backend class for closed-form EOQ dynamic sweep alignment.
    pub epoch_backend: Option<crate::epoch::BackendKind>,
    /// Additional tokens (e.g. uncommitted prior-turn CoTs) reclaimable on the
    /// same coordinated Epoch Sweep.
    pub extra_reclaimable_tokens: usize,
    /// File paths currently pinned inline due to an inter-turn soft page-fault
    /// re-read (`Read` after prior session fold).
    pub pinned_paths: Option<&'a std::collections::HashSet<String>>,
}

impl<'a> RefoldSessionOptions<'a> {
    pub fn basic(
        query: Option<&'a str>,
        links: &'a QueryLinks,
        committed_mem_ids: &'a std::collections::HashSet<String>,
        base_prompt_chars: usize,
    ) -> Self {
        Self {
            query,
            links,
            committed_mem_ids,
            base_prompt_chars,
            chars_per_token_x100: 0,
            reserve_output_tokens: 0,
            cold_cache: false,
            fixed_prefix_tokens: 0,
            has_recall_tool: true,
            ast_distances: None,
            closed_subtask_paths: None,
            epoch_backend: None,
            extra_reclaimable_tokens: 0,
            pinned_paths: None,
        }
    }
}

/// True when `text` is already a compact gateway stub (`[folded:...`,
/// `[DELTA vs mem:...`, `[IDENTICAL to mem:...`) and must never be re-folded.
pub fn is_folded_stub(text: &str) -> bool {
    let trimmed = text.trim_start();
    trimmed.starts_with("[folded:")
        || trimmed.starts_with("[DELTA vs mem:")
        || trimmed.starts_with("[IDENTICAL to mem:")
}

/// Compute a token watermark (`activate_pct` or `target_low_pct`) relative to
/// the immutable fixed prefix (`system`/`developer` + `tools`), capping the
/// fixed prefix at `75%` of `avail_ctx` so tight context windows (`16K`) stay
/// well-ordered (`low_target <= watermark <= avail_ctx`) and heavy harnesses
/// (`33.8K` fixed in `64K`) keep both watermarks reachable above the prefix.
pub fn compute_watermark_tokens(
    max_ctx: usize,
    reserve_output: usize,
    fixed_prefix_tokens: usize,
    pct: f32,
) -> usize {
    if max_ctx == 0 || !pct.is_finite() || pct <= 0.0 {
        return 0;
    }
    let reserve = reserve_output.min(max_ctx / 3);
    let avail_ctx = max_ctx.saturating_sub(reserve).max(1);
    let clamped_fixed = fixed_prefix_tokens.min(avail_ctx.saturating_mul(3) / 4);
    let remaining = avail_ctx.saturating_sub(clamped_fixed);
    let offset = ((remaining as f64) * (pct.clamp(0.0, 1.0) as f64)).round() as usize;
    clamped_fixed.saturating_add(offset).min(avail_ctx)
}

/// Format a per-occurrence commitment key so folding the 1st occurrence of a
/// repeated message never prematurely folds an unfolded 2nd occurrence later in
/// the conversation. Occurrence `0` stays bare `mem:...` for DB compatibility.
pub fn committed_occurrence_key(mem_id: &str, occurrence: usize) -> String {
    if occurrence == 0 {
        mem_id.to_string()
    } else {
        format!("{mem_id}#{occurrence}")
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
    let empty_committed = std::collections::HashSet::new();
    plan_refold_session(
        inputs,
        cfg,
        &RefoldSessionOptions::basic(query, links, &empty_committed, 0),
    )
}

/// Session-aware ReFold planner:
/// 1. Pre-prefill admission crushing for noisy `bash` logs & large JSON arrays,
/// 2. Strict monotonic preservation of `committed_mem_ids` (occurrence-aware),
/// 3. Calibrated high/low-watermark hysteresis (`activate_pct` -> `target_low_pct`)
///    with optional cold-prefix opportunistic compaction (`CARTA`),
/// 4. Chronological horizon cleanup for ancient sparse blocks + milestone flushing.
pub fn plan_refold_session(
    inputs: &[RefoldInput],
    cfg: &RefoldConfig,
    opts: &RefoldSessionOptions<'_>,
) -> Vec<FoldingDecision> {
    let mut decisions: Vec<Option<FoldingDecision>> = vec![None; inputs.len()];
    let mut by_kind: [Vec<usize>; 6] = Default::default();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut occurrence_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();

    let query_terms = opts.query.map(significant_terms).unwrap_or_default();
    let graph_guard = cfg.query_guard && cfg.query_guard_graph;
    let is_pinned_reread = |input: &RefoldInput| -> bool {
        opts.pinned_paths.is_some_and(|pins| {
            !pins.is_empty()
                && input
                    .path
                    .as_deref()
                    .is_some_and(|p| crate::ast_eviction::path_matches_set(p, pins))
        })
    };
    let protected = |input: &RefoldInput| {
        is_pinned_reread(input)
            || (cfg.query_guard
                && (query_protects(&input.content, &query_terms, cfg)
                    || (graph_guard && opts.links.protects(input))))
    };

    let cpt_x100 = if opts.chars_per_token_x100 > 0 {
        opts.chars_per_token_x100.clamp(120, 600)
    } else {
        355
    };
    let watermark = compute_watermark_tokens(
        cfg.max_ctx_tokens,
        opts.reserve_output_tokens,
        opts.fixed_prefix_tokens,
        cfg.activate_pct,
    );
    let low_target = compute_watermark_tokens(
        cfg.max_ctx_tokens,
        opts.reserve_output_tokens,
        opts.fixed_prefix_tokens,
        cfg.target_low_pct,
    );
    let pre_total_chars: usize =
        opts.base_prompt_chars + inputs.iter().map(|i| i.content.len()).sum::<usize>();
    let pre_est_tokens = (pre_total_chars.saturating_mul(100)).div_ceil(cpt_x100);
    let below_watermark_now =
        cfg.max_ctx_tokens > 0 && cfg.activate_pct > 0.0 && pre_est_tokens <= watermark;
    let effective_admission_chars = if cfg.admission_crush_chars == 0 {
        0
    } else if !opts.has_recall_tool && below_watermark_now {
        cfg.admission_crush_chars.max(8_000)
    } else {
        cfg.admission_crush_chars
    };

    let mut oversized_rank = vec![0usize; inputs.len()];
    let mut total_oversized = 0usize;

    for (idx, input) in inputs.iter().enumerate() {
        oversized_rank[idx] = total_oversized;
        if is_folded_stub(&input.content) {
            decisions[idx] = Some(FoldingDecision {
                original_index: idx,
                reason: FoldReason::UnderBudget,
                replacement: None,
                block: None,
                query_matched: false,
            });
            continue;
        }
        let budget = input.kind.inline_budget(cfg);
        let admission_kind_ok = input.kind == BlockKind::Bash
            || (input.kind == BlockKind::Tool
                && input.content.trim_start().starts_with('[')
                && crate::canonical::summarize_json_array(
                    &canonicalize_terminal(&input.content),
                    cfg.summary_chars,
                )
                .is_some());

        let could_ever_fold = input.content.len() > budget
            || (cfg.admission_crush_chars > 0
                && input.content.len() > cfg.admission_crush_chars
                && admission_kind_ok);

        if !could_ever_fold {
            decisions[idx] = Some(FoldingDecision {
                original_index: idx,
                reason: FoldReason::UnderBudget,
                replacement: None,
                block: None,
                query_matched: false,
            });
            continue;
        }
        total_oversized += 1;
        oversized_rank[idx] = total_oversized;

        let canonical = canonicalize_terminal(&input.content);
        let mem_id = FoldedBlock::mem_id_for_salted(&canonical, &cfg.salt);
        let occ = *occurrence_counts.get(&mem_id).unwrap_or(&0);
        occurrence_counts.insert(mem_id.clone(), occ + 1);
        let occ_key = committed_occurrence_key(&mem_id, occ);

        // 1. Evaluate `committed_mem_ids` (`FoldedMonotonic`) FIRST so already-
        //    committed prefix blocks never unfold even when `!has_recall_tool`
        //    raises the new-block admission floor below watermark.
        if !opts.committed_mem_ids.is_empty() && opts.committed_mem_ids.contains(&occ_key) {
            let mut decision = fold_decision(idx, inputs, cfg, &mut seen, false);
            if decision.reason == FoldReason::Folded {
                decision.reason = FoldReason::FoldedMonotonic;
            }
            decision.query_matched = protected(input);
            decisions[idx] = Some(decision);
            continue;
        }

        // 2. Admission crushing for oversized noisy `bash` logs & JSON arrays
        //    (respecting the `< 8K` floor below watermark when `!has_recall_tool`).
        if effective_admission_chars > 0
            && input.content.len() > effective_admission_chars
            && admission_kind_ok
        {
            let mut decision = fold_decision(idx, inputs, cfg, &mut seen, true);
            if decision.reason == FoldReason::Folded {
                decision.reason = FoldReason::FoldedAtAdmission;
            }
            decision.query_matched = protected(input);
            decisions[idx] = Some(decision);
            continue;
        }

        if input.content.len() <= budget {
            decisions[idx] = Some(FoldingDecision {
                original_index: idx,
                reason: FoldReason::UnderBudget,
                replacement: None,
                block: None,
                query_matched: false,
            });
            continue;
        }

        by_kind[kind_slot(input.kind)].push(idx);
    }

    // High/low-watermark + closed-form EOQ dynamic floor gating:
    // Estimate live prompt tokens after admission crushing + monotonic folds
    // using calibrated `chars_per_token_x100` (falling back to 3.55 chars/tok),
    // and decompose `est_tokens = l_floor_tokens + total_reclaimable` so an
    // external compaction baseline (`l_floor >= watermark`) accumulates an
    // EOQ-sized reclaimable batch instead of thrashing the KV prefix every turn.
    let horizon_oversized = (cfg.keep_recent.max(1) * 4).max(8);
    let mut watermark_compaction_epoch = false;
    if cfg.max_ctx_tokens > 0 && cfg.activate_pct > 0.0 {
        let live_chars: usize = opts.base_prompt_chars
            + inputs
                .iter()
                .enumerate()
                .map(|(i, inp)| {
                    decisions[i]
                        .as_ref()
                        .and_then(|d| d.replacement.as_ref())
                        .map_or(inp.content.len(), String::len)
                })
                .sum::<usize>();
        let est_tokens = (live_chars.saturating_mul(100)).div_ceil(cpt_x100);
        let cold_opportunistic = opts.cold_cache && low_target > 0 && est_tokens > low_target;

        let mut reclaimable_chars = 0usize;
        for (slot, indices) in by_kind.iter().enumerate() {
            let total = indices.len();
            if total == 0 {
                continue;
            }
            let mut keep_est = total.min(cfg.keep_recent);
            let keep_single_floor = (slot == kind_slot(BlockKind::Prose)
                && cfg.prose_floor_max_chars > 0
                && inputs[indices[total - 1]].content.len() <= cfg.prose_floor_max_chars)
                || (slot == kind_slot(BlockKind::Read)
                    && total_oversized.saturating_sub(oversized_rank[indices[total - 1]])
                        < (cfg.keep_recent.max(1) * 8).max(24));
            let min_k = if keep_single_floor {
                1.min(cfg.keep_recent)
            } else {
                0
            };
            if cfg.target_low_pct > 0.0 {
                while keep_est > min_k
                    && total_oversized.saturating_sub(oversized_rank[indices[total - keep_est]])
                        >= horizon_oversized
                {
                    keep_est -= 1;
                }
            }
            for &idx in &indices[..total - keep_est] {
                if !protected(&inputs[idx]) {
                    reclaimable_chars += inputs[idx].content.len().saturating_sub(96);
                }
            }
        }
        let reclaimable_refold_tokens = (reclaimable_chars.saturating_mul(100)) / cpt_x100;
        let total_reclaimable =
            reclaimable_refold_tokens.saturating_add(opts.extra_reclaimable_tokens);
        let l_floor_tokens = est_tokens.saturating_sub(total_reclaimable);
        let est_turns = (inputs.len() / 2).max(1);
        let d_turn = (est_tokens.saturating_sub(opts.fixed_prefix_tokens) / est_turns).max(256);
        let backend = opts
            .epoch_backend
            .unwrap_or(crate::epoch::BackendKind::LocalExl3);
        let base_l_work = low_target
            .saturating_sub(opts.fixed_prefix_tokens)
            .max(1_024);
        let epoch_policy = crate::epoch::EpochPolicy::compute(
            backend,
            cfg.max_ctx_tokens,
            opts.reserve_output_tokens,
            opts.fixed_prefix_tokens,
            base_l_work,
            d_turn,
        );
        let h_dyn =
            epoch_policy.dynamic_sweep_threshold(watermark, low_target, l_floor_tokens, d_turn);

        if est_tokens <= h_dyn && !cold_opportunistic {
            for indices in &by_kind {
                for &idx in indices {
                    decisions[idx] = Some(FoldingDecision {
                        original_index: idx,
                        reason: FoldReason::KeptRecent,
                        replacement: None,
                        block: None,
                        query_matched: false,
                    });
                }
            }
            return finalize_decisions(decisions);
        }
        watermark_compaction_epoch = true;
    }

    // During a high-watermark compaction epoch, flush all eligible blocks in one
    // batch (`stride = 1`) and do not leave ancient sparse-kind blocks (e.g. an
    // old Turn 2 `prose` reply sitting ahead of 30 folded `read` blocks) inline
    // inside the compacted prefix where they would fold out-of-order later and
    // wipe hybrid GDN/KV checkpoints.
    let stride = if watermark_compaction_epoch && cfg.target_low_pct > 0.0 {
        1
    } else {
        cfg.stride.max(1)
    };
    let keep = cfg.keep_recent;
    let check_tail_horizon = watermark_compaction_epoch && cfg.target_low_pct > 0.0;
    let mut kind_folded = [false; 6];

    let has_ast_distances = opts.ast_distances.is_some_and(|m| !m.is_empty());
    let has_closed_paths = opts.closed_subtask_paths.is_some_and(|s| !s.is_empty());
    let has_ast_priority = has_ast_distances || has_closed_paths;
    let eviction_rank = |input: &RefoldInput| -> u8 {
        if let Some(p) = input
            .path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(closed) = opts.closed_subtask_paths {
                if !closed.is_empty() && crate::ast_eviction::path_matches_set(p, closed) {
                    return 0;
                }
            }
            if let Some(dist_map) = opts.ast_distances {
                if !dist_map.is_empty() {
                    return match dist_map.distance_for(p) {
                        Some(0) => 4, // Active Frontier — maximum protection
                        Some(1) => 3,
                        Some(2) => 2,
                        Some(_) | None => 1, // d_AST >= 3 or unlinked dead branch
                    };
                }
            }
            return 2;
        }
        // Blocks without a file path (e.g. prose/bash without path) stay below
        // closed sub-tasks and dead branches when AST distances are active,
        // preserving deterministic chronological FIFO among themselves.
        if has_ast_distances {
            1
        } else {
            2
        }
    };

    for (slot, indices) in by_kind.iter().enumerate() {
        let total = indices.len();
        let mut keep_count = total.min(keep);
        let ordered: Vec<usize> = if has_ast_priority && total > 1 {
            let mut v = indices.clone();
            // Lower `eviction_rank` is evicted first; ties preserve oldest-first FIFO.
            v.sort_by_key(|&idx| (eviction_rank(&inputs[idx]), idx));
            v
        } else {
            indices.clone()
        };
        // Working-state preservation: keep at least the latest substantial `Prose`
        // assistant deliverable inline past `tail_horizon` unless it exceeds
        // `prose_floor_max_chars`, and preserve at least the latest active non-closed
        // `Read` across multi-tool turns so bursts of `bash`/chat slots never drop
        // `Read` `keep_count` to 0 two turns after reading a file.
        let preserve_latest_floor = total > 0
            && ((slot == kind_slot(BlockKind::Prose)
                && cfg.prose_floor_max_chars > 0
                && inputs[ordered[total - 1]].content.len() <= cfg.prose_floor_max_chars)
                || (slot == kind_slot(BlockKind::Read)
                    && (!has_ast_priority || eviction_rank(&inputs[ordered[total - 1]]) > 0)
                    && total_oversized.saturating_sub(oversized_rank[ordered[total - 1]])
                        < (keep.max(1) * 8).max(24)));
        let min_keep = if preserve_latest_floor {
            1.min(keep)
        } else {
            0
        };
        if check_tail_horizon {
            while keep_count > min_keep
                && total_oversized.saturating_sub(oversized_rank[ordered[total - keep_count]])
                    >= horizon_oversized
                && (!has_ast_priority || eviction_rank(&inputs[ordered[total - keep_count]]) <= 2)
            {
                keep_count -= 1;
            }
        }
        let foldable = &ordered[..total - keep_count];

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
                    query_matched: false,
                });
                continue;
            }
            if protected(&inputs[idx]) {
                decisions[idx] = Some(FoldingDecision {
                    original_index: idx,
                    reason: FoldReason::ProtectedByQuery,
                    replacement: None,
                    block: None,
                    query_matched: false,
                });
                continue;
            }
            let mut decision = fold_decision(idx, inputs, cfg, &mut seen, false);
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

        for &idx in &ordered[total - keep_count..] {
            decisions[idx] = Some(FoldingDecision {
                original_index: idx,
                reason: FoldReason::KeptRecent,
                replacement: None,
                block: None,
                query_matched: false,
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
            let mut flushed = fold_decision(idx, inputs, cfg, &mut seen, false);
            if flushed.reason == FoldReason::Folded {
                flushed.reason = FoldReason::FoldedByEpoch;
            }
            *slot = Some(flushed);
        }
    }

    finalize_decisions(decisions)
}

fn finalize_decisions(decisions: Vec<Option<FoldingDecision>>) -> Vec<FoldingDecision> {
    decisions
        .into_iter()
        .enumerate()
        .map(|(i, d)| {
            d.unwrap_or(FoldingDecision {
                original_index: i,
                reason: FoldReason::UnderBudget,
                replacement: None,
                block: None,
                query_matched: false,
            })
        })
        .collect()
}

fn fold_decision(
    idx: usize,
    inputs: &[RefoldInput],
    cfg: &RefoldConfig,
    seen: &mut std::collections::HashSet<String>,
    admission: bool,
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

    if seen.contains(&mem_id) {
        return FoldingDecision {
            original_index: idx,
            reason: FoldReason::FoldedDuplicate,
            replacement: Some(format!("[folded:dup {}L -> {}]", line_count, mem_id)),
            block: None,
            query_matched: false,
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
            } else if admission && input.kind == BlockKind::Bash {
                (
                    extract_summary(&canonical, cfg.summary_chars),
                    extract_bash_log_highlights(&canonical, cfg.symbol_budget_lines),
                )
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
    seen.insert(mem_id);
    FoldingDecision {
        original_index: idx,
        reason: FoldReason::Folded,
        replacement: Some(replacement),
        block: Some(block),
        query_matched: false,
    }
}

/// For noisy `bash` logs crushed at admission, keep 1-based line numbers on
/// head lines, any error/anomaly lines anywhere in the log, and tail lines so
/// root-cause lines (e.g. `L290: ... ERROR ... No space left on device`) stay
/// directly visible without needing a `recall_memory` round-trip.
fn extract_bash_log_highlights(canonical: &str, budget_lines: usize) -> Vec<String> {
    if budget_lines == 0 {
        return Vec::new();
    }
    let lines: Vec<(usize, &str)> = canonical
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim_end()))
        .filter(|(_, l)| !l.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut picked_idx: Vec<usize> = Vec::new();
    let push_unique = |pos: usize, out: &mut Vec<usize>| {
        if !out.contains(&pos) {
            out.push(pos);
        }
    };

    // Head (first 3 non-empty lines)
    for pos in 0..lines.len().min(3) {
        push_unique(pos, &mut picked_idx);
    }

    // Error / anomaly / code-symbol lines in the middle
    let tail_start = lines.len().saturating_sub(3);
    let mid_cap = budget_lines.saturating_sub(6).max(4);
    let mut mid_added = 0usize;
    let mut extra_errors = 0usize;
    for (pos, &(_, line)) in lines.iter().enumerate() {
        if pos < 3 || pos >= tail_start {
            continue;
        }
        if is_log_anomaly_line(line) || is_symbol_line(line) {
            if mid_added < mid_cap && picked_idx.len() + 3 < budget_lines {
                push_unique(pos, &mut picked_idx);
                mid_added += 1;
            } else {
                extra_errors += 1;
            }
        }
    }

    // Tail (last 3 non-empty lines)
    for pos in tail_start..lines.len() {
        if picked_idx.len() < budget_lines {
            push_unique(pos, &mut picked_idx);
        }
    }
    picked_idx.sort_unstable();

    let mut out: Vec<String> = picked_idx
        .into_iter()
        .map(|pos| {
            let (lineno, text) = lines[pos];
            let trimmed = text.trim();
            let capped = cap_line(trimmed, 190);
            format!("│ L{lineno}: {capped}")
        })
        .collect();

    if extra_errors > 0 {
        out.push(format!("│ … (+{extra_errors} more log/symbol lines)"));
    }
    out
}

fn cap_line(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut cut = max_bytes;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{} …", &text[..cut])
}

fn is_log_anomaly_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    const NEEDLES: &[&str] = &[
        "error",
        "fatal",
        "panic",
        "traceback",
        "exception",
        "failed",
        "enospc",
        "no space left",
        "oom",
        "killed",
        "status=signal",
        "degraded",
        "✗",
    ];
    if NEEDLES.iter().any(|n| lower.contains(n)) {
        return true;
    }
    if let Some(pos) = lower.find("exit=") {
        let after = &lower[pos + 5..];
        let code: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !code.is_empty() && code != "0" {
            return true;
        }
    }
    false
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

/// Extract the first meaningful lines up to `budget` characters, collapsing an
/// oversized leading module docstring (`"""..."""` / `'''...'''`) to its title
/// line so boilerplate headers do not hide the module's actual constants/types.
pub fn extract_summary(canonical: &str, budget: usize) -> String {
    let mut out = String::new();
    let trimmed_start = canonical.trim_start();
    let body = if budget >= 80
        && (trimmed_start.starts_with("\"\"\"") || trimmed_start.starts_with("'''"))
    {
        let quote = &trimmed_start[..3];
        let after_open = &trimmed_start[3..];
        if let Some(close_rel) = after_open.find(quote) {
            if close_rel > budget / 3 && close_rel <= 1_600 {
                let first_line = trimmed_start.lines().next().unwrap_or("");
                if !first_line.trim().is_empty() {
                    out.push_str(first_line.trim_end());
                }
                &after_open[close_rel + 3..]
            } else {
                canonical
            }
        } else {
            canonical
        }
    } else {
        canonical
    };

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip pure ASCII/Unicode table border lines (`┌────┬────┐`, `+----+----+`)
        // in summaries so `budget` captures table headers/cells rather than borders.
        if trimmed.chars().count() >= 6
            && trimmed.chars().all(|c| {
                matches!(
                    c,
                    '─' | '━'
                        | '═'
                        | '┌'
                        | '┐'
                        | '└'
                        | '┘'
                        | '├'
                        | '┤'
                        | '┬'
                        | '┴'
                        | '┼'
                        | '│'
                        | '+'
                        | '-'
                        | '='
                        | ' '
                )
            })
        {
            continue;
        }
        let compact_line = crate::contracts::collapse_box_runs(line);
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&compact_line);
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
///
/// Error-signal lines (`FAIL`, `FATAL`, `ERROR`, `ENOSPC`, tracebacks) are
/// prioritized so leading `import` / `def` declarations never evict buried
/// runtime failures when `budget_lines` is tight.
pub fn extract_symbols(canonical: &str, budget_lines: usize) -> Vec<String> {
    if budget_lines > 0 {
        if let Some(json_summary) = crate::canonical::summarize_json_array(canonical, 400) {
            return vec![format!("│ {json_summary}")];
        }
    }
    if budget_lines == 0 {
        return Vec::new();
    }

    struct Cand {
        formatted: String,
        is_err: bool,
    }

    let mut cands: Vec<Cand> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for line in canonical.lines() {
        let t = line.trim_end();
        if t.trim().is_empty() || !is_symbol_line(t) {
            continue;
        }
        let normalized = t.trim().to_string();
        if !seen.insert(normalized.clone()) {
            continue;
        }
        let is_err = is_error_signal_line(&normalized.to_ascii_lowercase());
        let mut formatted = if normalized.len() > 200 {
            let mut cut = 200;
            while cut > 0 && !normalized.is_char_boundary(cut) {
                cut -= 1;
            }
            format!("{} …", &normalized[..cut])
        } else {
            normalized
        };
        if formatted.len() > 1 && !formatted.starts_with('│') {
            formatted = format!("│ {formatted}");
        }
        cands.push(Cand { formatted, is_err });
    }

    if cands.len() <= budget_lines {
        return cands.into_iter().map(|c| c.formatted).collect();
    }

    let err_quota = (budget_lines / 2).max(4).min(budget_lines);
    let mut picked_flags = vec![false; cands.len()];
    let mut picked_count = 0usize;

    for (pos, c) in cands.iter().enumerate() {
        if picked_count >= err_quota {
            break;
        }
        if c.is_err {
            picked_flags[pos] = true;
            picked_count += 1;
        }
    }
    for (pos, _) in cands.iter().enumerate() {
        if picked_count >= budget_lines {
            break;
        }
        if !picked_flags[pos] {
            picked_flags[pos] = true;
            picked_count += 1;
        }
    }

    let extra_skipped = cands.len().saturating_sub(picked_count);
    let mut kept: Vec<String> = cands
        .into_iter()
        .enumerate()
        .filter_map(|(pos, c)| picked_flags[pos].then_some(c.formatted))
        .collect();
    if extra_skipped > 0 {
        kept.push(format!("│ … (+{extra_skipped} more symbols)"));
    }
    kept
}

/// Return true if a lowercased line carries a runtime failure/crash signal.
pub fn is_error_signal_line(lower: &str) -> bool {
    if lower.contains("0 failed") || lower.contains("0 errors") {
        return false;
    }
    lower.starts_with("error")
        || lower.starts_with("fatal")
        || lower.starts_with("panic")
        || lower.starts_with("traceback")
        || lower.starts_with("failed")
        || lower.starts_with("fail ")
        || lower.starts_with("fail:")
        || lower.starts_with("fail\t")
        || lower.starts_with("✗")
        || lower.starts_with("error[")
        || lower.contains(" fatal ")
        || lower.contains("[fatal]")
        || lower.contains(" error:")
        || lower.contains("[error]")
        || lower.contains(" failed")
        || lower.contains(" fail ")
        || lower.contains("assertionerror")
        || lower.contains("enospc")
        || lower.contains("exception:")
        || lower.contains("panicked at")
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
    if is_error_signal_line(&lower) {
        return true;
    }

    // Git/diff hunk headers.
    if t.starts_with("+++") || t.starts_with("---") || t.starts_with("@@ ") {
        return true;
    }

    // Decorators / attributes (`@dataclass`, `#[derive(...)]`).
    if (t.starts_with('@') && t.len() > 2 && t.as_bytes()[1].is_ascii_alphabetic())
        || t.starts_with("#[")
    {
        return true;
    }

    // Module/class UPPER_SNAKE_CASE constants (`BATCH_SIZE = 258`, `MAX_LEN: int = 8`).
    if is_upper_constant_assignment(t) {
        return true;
    }

    // Explicit contract/invariant/safety annotations inside methods or structs.
    if lower.contains("# invariant")
        || lower.contains("# contract")
        || lower.contains("contract invariant")
        || lower.contains("// invariant")
        || lower.contains("// contract")
        || lower.contains("// safety:")
    {
        return true;
    }

    false
}

fn is_upper_constant_assignment(t: &str) -> bool {
    let ident_end = t
        .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
        .unwrap_or(0);
    if ident_end < 3 || !t.as_bytes()[0].is_ascii_uppercase() {
        return false;
    }
    let ident = &t[..ident_end];
    if !ident.chars().any(|c| c.is_ascii_uppercase()) {
        return false;
    }
    let rest = t[ident_end..].trim_start();
    if let Some(after_eq) = rest.strip_prefix('=') {
        return !after_eq.starts_with('=');
    }
    if let Some(after_colon) = rest.strip_prefix(':') {
        return after_colon.contains('=');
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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
        let cfg = RefoldConfig {
            admission_crush_chars: 0,
            ..Default::default()
        };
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
    fn extract_symbols_preserves_fail_case_and_timestamped_fatal_lines() {
        let mut lines = Vec::new();
        for i in 1..=200 {
            if i == 147 {
                lines.push("FAIL CASE #147 edges=[('n7','n7')] expected=CycleError".to_string());
            } else if i == 190 {
                lines.push(
                    "2026-12-13T04:14:50Z FATAL shard=/mnt/wal err_code=WAL_ENOSPC_77".to_string(),
                );
            } else {
                lines.push(format!("PASS case_{i:03} ok"));
            }
        }
        let joined = lines.join("\n");
        let syms = extract_symbols(&joined, 20).join("\n");
        assert!(
            syms.contains("FAIL CASE #147"),
            "missing FAIL CASE #147 in: {syms}"
        );
        assert!(
            syms.contains("WAL_ENOSPC_77"),
            "missing WAL_ENOSPC_77 in: {syms}"
        );
    }

    #[test]
    fn extract_symbols_never_evicts_errors_behind_definitions() {
        let mut lines = Vec::new();
        for i in 1..=25 {
            lines.push(format!("def helper_{i}(x): return x + {i}"));
        }
        lines.push("FAIL CASE #147 self-loop cycle missing".to_string());
        lines.push("2026-12-13T04:14:50Z FATAL err_code=WAL_ENOSPC_77".to_string());
        let joined = lines.join("\n");
        let syms = extract_symbols(&joined, 8).join("\n");
        assert!(syms.contains("FAIL CASE #147"), "error evicted: {syms}");
        assert!(syms.contains("WAL_ENOSPC_77"), "fatal evicted: {syms}");
        assert!(
            syms.contains("def helper_1"),
            "expected leading def too: {syms}"
        );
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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
            admission_crush_chars: 0,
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

    #[test]
    fn admission_crushing_crushes_noisy_bash_and_json_while_keeping_read_and_think() {
        let mut log_lines = Vec::new();
        for i in 1..=400 {
            if i == 290 {
                log_lines.push(
                    r#"03:41:52.418Z ERROR w7 shard=shard-7b msg="flush failed" exc="OSError: [Errno 28] No space left on device""#
                        .to_string(),
                );
            } else {
                log_lines.push(format!(
                    "03:14:{:02}.000Z INFO w1 batch flushed seg={}",
                    i % 60,
                    i
                ));
            }
        }
        let log_content = log_lines.join("\n");
        let rows: Vec<String> = (0..200)
            .map(|i| {
                if i == 142 {
                    r#"{"disk_free_mb":41,"latency_ms":9840,"node":"shard-7b","status":"degraded"}"#
                        .to_string()
                } else {
                    format!(
                        r#"{{"disk_free_mb":{},"latency_ms":{},"node":"shard-{i:03}","status":"healthy"}}"#,
                        4000 + i * 10,
                        20 + i
                    )
                }
            })
            .collect();
        let json_content = format!("[{}]", rows.join(","));

        let cfg = RefoldConfig {
            max_ctx_tokens: 131_072,
            activate_pct: 0.45,
            admission_crush_chars: 4_000,
            ..Default::default()
        };
        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Bash,
                content: log_content,
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Tool,
                content: json_content,
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            big(BlockKind::Read, "limiter"),
            big(BlockKind::Think, "thought0"),
        ];
        let plan = plan_refold(&inputs, &cfg);
        // Even on Turn 1 well below 45% watermark, noisy bash + json_array crush at admission.
        assert_eq!(plan[0].reason, FoldReason::FoldedAtAdmission);
        let log_stub = plan[0].replacement.as_ref().unwrap();
        assert!(log_stub.contains("L290:"), "stub: {log_stub}");
        assert!(
            log_stub.contains("No space left on device"),
            "stub: {log_stub}"
        );
        assert!(log_stub.contains("L1:"), "stub: {log_stub}");
        assert!(log_stub.contains("L400:"), "stub: {log_stub}");

        assert_eq!(plan[1].reason, FoldReason::FoldedAtAdmission);
        let json_stub = plan[1].replacement.as_ref().unwrap();
        assert!(json_stub.contains("shard-7b"), "stub: {json_stub}");
        assert!(json_stub.contains("9840"), "stub: {json_stub}");

        // Clean read & think stay untouched!
        assert_eq!(plan[2].reason, FoldReason::KeptRecent);
        assert!(plan[2].replacement.is_none());
        assert_eq!(plan[3].reason, FoldReason::KeptRecent);
        assert!(plan[3].replacement.is_none());
    }

    #[test]
    fn high_watermark_gates_mid_history_folding_until_activate_pct() {
        let cfg = RefoldConfig {
            keep_recent: 1,
            stride: 1,
            max_ctx_tokens: 20_000,
            activate_pct: 0.45, // 9,000 tokens -> ~27,000 chars
            admission_crush_chars: 4_000,
            ..Default::default()
        };
        // 3 Think blocks of 4000 chars each = 12,000 chars (~4,000 tokens <= 9,000)
        let small_history: Vec<RefoldInput> = (0..3)
            .map(|i| big(BlockKind::Think, &format!("t{i}")))
            .collect();
        let plan_under = plan_refold(&small_history, &cfg);
        assert!(plan_under.iter().all(|d| d.replacement.is_none()));

        // 8 Think blocks of 4000 chars each = 32,000 chars (~10,667 tokens > 9,000)
        let over_history: Vec<RefoldInput> = (0..8)
            .map(|i| big(BlockKind::Think, &format!("t{i}")))
            .collect();
        let plan_over = plan_refold(&over_history, &cfg);
        assert!(plan_over[..7]
            .iter()
            .all(|d| d.reason == FoldReason::Folded));
        assert_eq!(plan_over[7].reason, FoldReason::KeptRecent);
    }

    #[test]
    fn monotonic_prefix_folding_never_unfolds_committed_blocks() {
        let cfg = RefoldConfig {
            keep_recent: 3,
            stride: 1,
            max_ctx_tokens: 100_000,
            activate_pct: 0.45,
            ..Default::default()
        };
        let mut target = big(BlockKind::Read, "limiter");
        target.content = format!(
            "fn _require_queue_headroom() {{\n{}\n}}",
            "let headroom = statvfs_free_mb();\n".repeat(300)
        );
        let canonical = canonicalize_terminal(&target.content);
        let target_mem_id = FoldedBlock::mem_id_for_salted(&canonical, &cfg.salt);

        let mut committed = std::collections::HashSet::new();
        committed.insert(target_mem_id);

        let inputs = vec![target, big(BlockKind::Read, "newest")];
        let links = QueryLinks::default();
        let plan = plan_refold_session(
            &inputs,
            &cfg,
            &RefoldSessionOptions::basic(
                Some("_require_queue_headroom statvfs_free_mb"),
                &links,
                &committed,
                0,
            ),
        );
        // Even though prompt is tiny (well under 45%) and query matches target,
        // the committed block stays FoldedMonotonic and flags query_matched!
        assert_eq!(plan[0].reason, FoldReason::FoldedMonotonic);
        assert!(plan[0].replacement.is_some());
        assert!(plan[0].query_matched);
        assert_eq!(plan[1].reason, FoldReason::KeptRecent);
    }

    #[test]
    fn duplicate_stub_is_well_formed_and_occurrence_commitment_spares_second_copy() {
        let cfg = RefoldConfig {
            keep_recent: 1,
            stride: 1,
            max_ctx_tokens: 100_000,
            activate_pct: 0.45,
            ..Default::default()
        };
        let repeated = RefoldInput {
            kind: BlockKind::Prose,
            content: format!("identical prose reply\n{}", "p".repeat(3_600)),
            path: None,
            symbol: None,
            line_start: None,
            line_end: None,
        };
        let canonical = canonicalize_terminal(&repeated.content);
        let mem_id = FoldedBlock::mem_id_for_salted(&canonical, &cfg.salt);

        // Only the 1st occurrence (occurrence 0 -> bare mem_id) was committed on Turn N-1.
        let mut committed = std::collections::HashSet::new();
        committed.insert(committed_occurrence_key(&mem_id, 0));

        let inputs = vec![repeated.clone(), repeated];
        let links = QueryLinks::default();
        let plan = plan_refold_session(
            &inputs,
            &cfg,
            &RefoldSessionOptions::basic(None, &links, &committed, 0),
        );
        assert_eq!(plan[0].reason, FoldReason::FoldedMonotonic);
        // 2nd copy is at the tail below high-watermark: must NOT be folded early!
        assert_eq!(plan[1].reason, FoldReason::KeptRecent);
        assert!(plan[1].replacement.is_none());

        // When both copies DO fold, the 2nd stub is single-line `[folded:dup NL -> mem:...]`.
        let mut both_committed = committed;
        both_committed.insert(committed_occurrence_key(&mem_id, 1));
        let plan_both = plan_refold_session(
            &inputs,
            &cfg,
            &RefoldSessionOptions::basic(None, &links, &both_committed, 0),
        );
        assert_eq!(plan_both[1].reason, FoldReason::FoldedDuplicate);
        let dup_stub = plan_both[1].replacement.as_ref().unwrap();
        assert_eq!(dup_stub.lines().count(), 1, "dup stub: {dup_stub}");
        assert!(
            dup_stub.ends_with(&format!("-> {mem_id}]")),
            "dup stub: {dup_stub}"
        );
    }

    #[test]
    fn extracts_constants_invariants_and_skips_docstring_boilerplate() {
        let module = format!(
            "\"\"\"Repository module pkg/graph/sentinel.py.\n\n\
             This module is part of the graph planner package. {}\n\"\"\"\n\n\
             from __future__ import annotations\n\
             LOG_PREFIX = \"graph.sentinel\"\n\
             BATCH_SIZE = 258\n\n\
             class CycleSentinel:\n\
             \x20   def __init__(self, start: str) -> None:\n\
             \x20       self.tag = \"zz-4417\"  # contract invariant, do not change\n",
            "Boilerplate text repeated across every synthetic file. ".repeat(6)
        );
        let summary = extract_summary(&module, 400);
        assert!(
            summary.contains("sentinel.py"),
            "summary lost header: {summary}"
        );
        assert!(
            summary.contains("BATCH_SIZE = 258"),
            "summary wasted on boilerplate: {summary}"
        );

        let symbols = extract_symbols(&module, 20).join("\n");
        assert!(symbols.contains("BATCH_SIZE = 258"), "symbols: {symbols}");
        assert!(symbols.contains("zz-4417"), "symbols: {symbols}");
    }

    #[test]
    fn hysteresis_epoch_compacts_ancient_sparse_prose_and_freezes_next_turns() {
        let cfg = RefoldConfig {
            keep_recent: 2,
            stride: 3,
            max_ctx_tokens: 40_000,
            activate_pct: 0.50,
            target_low_pct: 0.25,
            query_guard: false,
            prose_floor_max_chars: 0,
            ..Default::default()
        };
        // Turn 1..12: 1 ancient prose block at index 0 followed by 11 read blocks (~7,000 chars each).
        // With calibrated 4.00 chars/tok (`chars_per_token_x100 = 400`), 12 * 7,000 = 84,000 chars
        // = 21,000 tokens > 20,000 high-watermark -> triggers consolidated compaction epoch!
        let mut inputs = Vec::new();
        let mut prose0 = big(BlockKind::Prose, "ancient_prose");
        prose0.content = format!("ancient reply\n{}", "a".repeat(7_000));
        inputs.push(prose0);
        for i in 0..11 {
            let mut r = big(BlockKind::Read, &format!("mod_{i:02}"));
            r.content = format!("def f_{i}():\n{}", "    pass\n".repeat(780));
            inputs.push(r);
        }

        let empty = std::collections::HashSet::new();
        let links = QueryLinks::default();
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 400,
            ..RefoldSessionOptions::basic(None, &links, &empty, 0)
        };
        let epoch_plan = plan_refold_session(&inputs, &cfg, &opts);
        // Ancient sparse prose at index 0 MUST fold in the same epoch (no hole left behind!),
        // milestone stragglers flush (`stride = 1`), and only the tail `keep_recent = 2` stay raw.
        assert!(epoch_plan[0].is_folded(), "ancient prose left unfolded!");
        assert!(epoch_plan[1..10].iter().all(|d| d.is_folded()));
        assert_eq!(epoch_plan[10].reason, FoldReason::KeptRecent);
        assert_eq!(epoch_plan[11].reason, FoldReason::KeptRecent);

        // Commit those folded blocks and add 2 new ~7,000-char read blocks on the next turn:
        // Live tokens are now ~7,500 (< 20,000 watermark) -> ZERO new mid-history folds!
        let mut committed = std::collections::HashSet::new();
        for d in &epoch_plan {
            if let Some(b) = &d.block {
                committed.insert(b.mem_id.clone());
            }
        }
        for i in 11..13 {
            let mut r = big(BlockKind::Read, &format!("mod_{i:02}"));
            r.content = format!("def f_{i}():\n{}", "    pass\n".repeat(780));
            inputs.push(r);
        }
        let next_opts = RefoldSessionOptions {
            committed_mem_ids: &committed,
            ..opts
        };
        let next_plan = plan_refold_session(&inputs, &cfg, &next_opts);
        assert!(next_plan[..10]
            .iter()
            .all(|d| d.reason == FoldReason::FoldedMonotonic));
        assert!(next_plan[10..]
            .iter()
            .all(|d| d.reason == FoldReason::KeptRecent));
    }

    #[test]
    fn prose_floor_keeps_latest_working_state_inline_past_tail_horizon() {
        let cfg = RefoldConfig {
            keep_recent: 2,
            stride: 3,
            max_ctx_tokens: 40_000,
            activate_pct: 0.45,
            target_low_pct: 0.25,
            query_guard: false,
            ..Default::default()
        };
        let mut inputs = Vec::new();
        let mut older_prose = big(BlockKind::Prose, "older_cp1");
        older_prose.content = format!("older cp1\n{}", "x".repeat(4_800));
        inputs.push(older_prose);

        let mut latest_prose = big(BlockKind::Prose, "latest_cp2");
        latest_prose.content = format!("latest cp2 graph_topo\n{}", "y".repeat(5_200));
        inputs.push(latest_prose);

        for i in 0..20 {
            let mut r = big(BlockKind::Read, &format!("mod_{i:02}"));
            r.content = format!("def mod_{i}():\n{}", "    return 1\n".repeat(450));
            inputs.push(r);
        }

        let empty = std::collections::HashSet::new();
        let links = QueryLinks::default();
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 400,
            ..RefoldSessionOptions::basic(None, &links, &empty, 0)
        };
        let plan = plan_refold_session(&inputs, &cfg, &opts);
        assert!(plan[0].is_folded(), "older prose before latest should fold");
        assert_eq!(
            plan[1].reason,
            FoldReason::KeptRecent,
            "latest working-state prose must stay inline past tail_horizon"
        );
    }

    #[test]
    fn monstrous_prose_exceeding_floor_cap_still_folds_past_horizon() {
        let cfg = RefoldConfig {
            keep_recent: 2,
            stride: 1,
            max_ctx_tokens: 40_000,
            activate_pct: 0.45,
            target_low_pct: 0.25,
            query_guard: false,
            prose_floor_max_chars: 16_000,
            ..Default::default()
        };
        let mut inputs = Vec::new();
        let mut huge_prose = big(BlockKind::Prose, "huge_prose");
        huge_prose.content = format!("huge\n{}", "z".repeat(25_000));
        inputs.push(huge_prose);
        for i in 0..16 {
            let mut r = big(BlockKind::Read, &format!("mod_{i:02}"));
            r.content = format!("def m_{i}():\n{}", "    pass\n".repeat(450));
            inputs.push(r);
        }

        let empty = std::collections::HashSet::new();
        let links = QueryLinks::default();
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 400,
            ..RefoldSessionOptions::basic(None, &links, &empty, 0)
        };
        let plan = plan_refold_session(&inputs, &cfg, &opts);
        assert!(
            plan[0].is_folded(),
            "prose exceeding prose_floor_max_chars must fold under pressure"
        );
    }

    #[test]
    fn compute_watermark_tokens_handles_normal_heavy_prefix_and_tight_windows() {
        // (a) 131K normal session with small fixed prefix (1.5K).
        let wm_131k = compute_watermark_tokens(131_072, 4_096, 1_500, 0.45);
        let lo_131k = compute_watermark_tokens(131_072, 4_096, 1_500, 0.25);
        assert!(lo_131k > 1_500 && lo_131k < wm_131k && wm_131k < 131_072);

        // (b) Gentle Shell 64K with 33.8K fixed prefix: both watermarks sit > 33.8K.
        let wm_64k = compute_watermark_tokens(65_536, 4_096, 33_800, 0.45);
        let lo_64k = compute_watermark_tokens(65_536, 4_096, 33_800, 0.25);
        assert!(
            wm_64k > 33_800,
            "64K high watermark must sit above 33.8K fixed prefix, got {wm_64k}"
        );
        assert!(
            lo_64k > 33_800,
            "64K low target must sit above 33.8K fixed prefix, got {lo_64k}"
        );
        assert!(
            lo_64k < wm_64k,
            "low_target ({lo_64k}) must stay strictly below watermark ({wm_64k})"
        );

        // (c) 16K Ollama with 33.8K fixed prefix: clamped at 75% of avail_ctx, low <= high.
        let avail_16k = 16_384 - 2_048;
        let clamped_75 = avail_16k * 3 / 4;
        let wm_16k = compute_watermark_tokens(16_384, 2_048, 33_800, 0.45);
        let lo_16k = compute_watermark_tokens(16_384, 2_048, 33_800, 0.25);
        assert!(lo_16k >= clamped_75);
        assert!(lo_16k <= wm_16k && wm_16k <= avail_16k);

        // Zero ctx or zero pct returns 0.
        assert_eq!(compute_watermark_tokens(0, 0, 1_000, 0.45), 0);
        assert_eq!(compute_watermark_tokens(65_536, 0, 33_800, 0.0), 0);
    }

    #[test]
    fn toolless_admission_floor_protects_under_8k_below_watermark_without_unfolding_committed() {
        let cfg = RefoldConfig {
            keep_recent: 2,
            stride: 1,
            max_ctx_tokens: 131_072,
            activate_pct: 0.45,
            target_low_pct: 0.25,
            admission_crush_chars: 4_000,
            query_guard: false,
            ..Default::default()
        };
        let committed_bash = format!("old bash log\n{}", "a".repeat(5_500));
        let fresh_small_bash = format!("fresh 5.5K bash log\n{}", "b".repeat(5_500));
        let fresh_huge_bash = format!("fresh 9K bash log\n{}", "c".repeat(9_000));

        let committed_id =
            FoldedBlock::mem_id_for_salted(&canonicalize_terminal(&committed_bash), &cfg.salt);
        let mut committed = std::collections::HashSet::new();
        committed.insert(committed_id);

        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Bash,
                content: committed_bash,
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Bash,
                content: fresh_small_bash,
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Bash,
                content: fresh_huge_bash,
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
        ];
        let links = QueryLinks::default();
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 355,
            has_recall_tool: false,
            ..RefoldSessionOptions::basic(None, &links, &committed, 0)
        };
        let plan = plan_refold_session(&inputs, &cfg, &opts);
        assert_eq!(
            plan[0].reason,
            FoldReason::FoldedMonotonic,
            "already-committed 5.5K block must stay FoldedMonotonic"
        );
        assert_eq!(
            plan[1].reason,
            FoldReason::KeptRecent,
            "fresh 5.5K block (<8K) below watermark without recall_memory must stay inline"
        );
        assert_eq!(
            plan[2].reason,
            FoldReason::FoldedAtAdmission,
            "fresh 9K block (>8K) must still crush at admission"
        );
    }

    #[test]
    fn ast_distance_and_closed_subtask_evict_before_active_frontier_preserving_invariants() {
        let cfg = RefoldConfig {
            keep_recent: 2,
            stride: 1,
            max_inline_chars: 100,
            query_guard: true,
            query_guard_min_overlap: 0.34,
            query_guard_min_terms: 1,
            max_ctx_tokens: 0,
            ..Default::default()
        };
        let mk_read = |path: &str, body: &str| RefoldInput {
            kind: BlockKind::Read,
            content: format!("// {path}\n{body}\n{}", "let x = 1;\n".repeat(30)),
            path: Some(path.to_string()),
            symbol: None,
            line_start: None,
            line_end: None,
        };

        // Order in conversation (oldest -> newest):
        // 0: already committed monotonic block (d_AST = 0, must stay FoldedMonotonic!)
        // 1: d_AST = 0 (Active Frontier — old chronologically, must be KEPT!)
        // 2: d_AST = 1 (1 hop — old chronologically, must be KEPT!)
        // 3: d_AST = 3 (exploratory dead branch, newer — must FOLD!)
        // 4: closed subtask path (newest — must FOLD!)
        // 5: unlinked dead branch, but matches user query — must stay ProtectedByQuery!
        let inputs = vec![
            mk_read("src/committed.rs", "fn committed_fn() {}"),
            mk_read("src/frontier.rs", "fn active_frontier() {}"),
            mk_read("src/hop1.rs", "fn direct_dep() {}"),
            mk_read("src/hop3.rs", "fn far_branch() {}"),
            mk_read("src/closed_task.rs", "fn finished_subtask() {}"),
            mk_read("src/unlinked_queried.rs", "fn special_token_validator() {}"),
        ];

        let committed_canonical = canonicalize_terminal(&inputs[0].content);
        let committed_id = FoldedBlock::mem_id_for_salted(&committed_canonical, &cfg.salt);
        let mut committed = std::collections::HashSet::new();
        committed.insert(committed_id);

        let mut ast = crate::ast_eviction::AstDistanceMap::new();
        ast.insert("src/committed.rs", 0);
        ast.insert("src/frontier.rs", 0);
        ast.insert("src/hop1.rs", 1);
        ast.insert("src/hop3.rs", 3);
        ast.insert("src/closed_task.rs", 1);

        let mut closed = std::collections::HashSet::new();
        closed.insert("src/closed_task.rs".to_string());

        let links = QueryLinks::default();
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 355,
            ast_distances: Some(&ast),
            closed_subtask_paths: Some(&closed),
            ..RefoldSessionOptions::basic(
                Some("explain special_token_validator"),
                &links,
                &committed,
                0,
            )
        };

        let decisions = plan_refold_session(&inputs, &cfg, &opts);
        assert_eq!(
            decisions[0].reason,
            FoldReason::FoldedMonotonic,
            "committed block must NEVER unfold even at d_AST=0"
        );
        assert_eq!(
            decisions[1].reason,
            FoldReason::KeptRecent,
            "d_AST=0 Active Frontier must survive ahead of newer dead/closed blocks"
        );
        assert_eq!(
            decisions[2].reason,
            FoldReason::KeptRecent,
            "d_AST=1 neighbor must survive ahead of newer dead/closed blocks"
        );
        assert!(
            decisions[3].is_folded(),
            "d_AST=3 exploratory dead branch must evict first: {:?}",
            decisions[3].reason
        );
        assert!(
            decisions[4].is_folded(),
            "closed_subtask_paths block must evict first even if newest: {:?}",
            decisions[4].reason
        );
        assert_eq!(
            decisions[5].reason,
            FoldReason::ProtectedByQuery,
            "ProtectedByQuery must still protect queried dead branch"
        );
    }

    #[test]
    fn closed_subtask_does_not_force_physical_fold_below_watermark() {
        let cfg = RefoldConfig {
            keep_recent: 1,
            stride: 1,
            max_inline_chars: 100,
            max_ctx_tokens: 100_000,
            activate_pct: 0.45,
            target_low_pct: 0.25,
            query_guard: false,
            ..Default::default()
        };
        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Read,
                content: format!("// closed\n{}", "let a = 1;\n".repeat(40)),
                path: Some("src/done.rs".to_string()),
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Read,
                content: format!("// active\n{}", "let b = 2;\n".repeat(40)),
                path: Some("src/active.rs".to_string()),
                symbol: None,
                line_start: None,
                line_end: None,
            },
        ];
        let mut closed = std::collections::HashSet::new();
        closed.insert("src/done.rs".to_string());
        let mut ast = crate::ast_eviction::AstDistanceMap::new();
        ast.insert("src/active.rs", 0);

        let empty = std::collections::HashSet::new();
        let links = QueryLinks::default();
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 355,
            ast_distances: Some(&ast),
            closed_subtask_paths: Some(&closed),
            ..RefoldSessionOptions::basic(None, &links, &empty, 0)
        };
        let decisions = plan_refold_session(&inputs, &cfg, &opts);
        assert!(
            decisions.iter().all(|d| !d.is_folded()),
            "below watermark, closed sub-task must NOT trigger a physical mid-epoch fold"
        );
    }

    #[test]
    fn already_folded_stubs_never_double_fold_even_with_stride_one() {
        let cfg = RefoldConfig {
            keep_recent: 0,
            stride: 1,
            max_inline_chars: 20,
            query_guard: false,
            ..Default::default()
        };
        let inputs = vec![
            RefoldInput {
                kind: BlockKind::Tool,
                content: "[folded:tool 82L 5465C -> mem:7727c6d9f8000088]".to_string(),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Bash,
                content: "[DELTA vs mem:0123456789abcdef | +1/-1 lines]".to_string(),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
            RefoldInput {
                kind: BlockKind::Read,
                content: "[IDENTICAL to mem:fedcba9876543210]".to_string(),
                path: None,
                symbol: None,
                line_start: None,
                line_end: None,
            },
        ];
        let decisions = plan_refold(&inputs, &cfg);
        for (i, d) in decisions.iter().enumerate() {
            assert!(
                !d.is_folded() && d.replacement.is_none() && d.block.is_none(),
                "stub #{i} must never be re-folded: {d:?}"
            );
        }
    }

    #[test]
    fn post_compaction_high_floor_freezes_prefix_until_eoq_reclaim_accumulates() {
        // Reproduce gentle-pi + Qwen4 post-compaction state:
        // max_ctx = 131,072, reserve_output = 32,768 -> c_safe = 98,304.
        // Fixed prefix = 26,000 tokens; unfoldable compaction summary + chat = ~32,000 tokens
        // -> l_floor ~ 58,000 tokens (already near/above 45% watermark = 58,537).
        let cfg = RefoldConfig {
            keep_recent: 3,
            stride: 3,
            max_ctx_tokens: 131_072,
            activate_pct: 0.45,
            target_low_pct: 0.25,
            query_guard: false,
            admission_crush_chars: 0,
            ..Default::default()
        };
        let empty = std::collections::HashSet::new();
        let links = QueryLinks::default();

        // 4 fresh reads of truth.rs (~6,000 chars = ~1,500 tokens each) + 12 short chat/bash inputs.
        let mut inputs = Vec::new();
        for i in 0..4 {
            inputs.push(RefoldInput {
                kind: BlockKind::Read,
                content: format!(
                    "// truth.rs slice {i}\n{}",
                    "pub fn check() {}\n".repeat(320)
                ),
                path: Some("src/db/truth.rs".to_string()),
                symbol: None,
                line_start: None,
                line_end: None,
            });
            for j in 0..3 {
                inputs.push(RefoldInput {
                    kind: BlockKind::Prose,
                    content: format!("short turn {i}.{j}"),
                    path: None,
                    symbol: None,
                    line_start: None,
                    line_end: None,
                });
            }
        }

        // Base prompt chars = 224,000 (~56,000 tokens including fixed prefix) -> live ~62,000 > 58,537 watermark,
        // but reclaimable is only 1 slice (~1,500 tokens << ~14,336 EOQ batch).
        let opts = RefoldSessionOptions {
            chars_per_token_x100: 400,
            reserve_output_tokens: 32_768,
            fixed_prefix_tokens: 26_000,
            epoch_backend: Some(crate::epoch::BackendKind::LocalExl3),
            ..RefoldSessionOptions::basic(None, &links, &empty, 224_000)
        };
        let plan_frozen = plan_refold_session(&inputs, &cfg, &opts);
        assert!(
            plan_frozen.iter().all(|d| !d.is_folded()),
            "must NOT thrash KV prefix for 1.5K reclaimable tokens above post-compaction floor"
        );

        // Once >= 15K reclaimable tokens (~12 older slices) accumulate (~76K live tokens),
        // the dynamic EOQ sweep opens cleanly and folds older reads while keeping the latest 3!
        for i in 4..15 {
            inputs.push(RefoldInput {
                kind: BlockKind::Read,
                content: format!(
                    "// truth.rs slice {i}\n{}",
                    "pub fn check() {}\n".repeat(320)
                ),
                path: Some("src/db/truth.rs".to_string()),
                symbol: None,
                line_start: None,
                line_end: None,
            });
        }
        let plan_swept = plan_refold_session(&inputs, &cfg, &opts);
        let folded_reads = plan_swept
            .iter()
            .enumerate()
            .filter(|(idx, d)| inputs[*idx].kind == BlockKind::Read && d.is_folded())
            .count();
        let kept_reads = plan_swept
            .iter()
            .enumerate()
            .filter(|(idx, d)| {
                inputs[*idx].kind == BlockKind::Read && d.reason == FoldReason::KeptRecent
            })
            .count();
        assert_eq!(
            folded_reads, 12,
            "expected 12 older reads swept in one EOQ batch"
        );
        assert_eq!(
            kept_reads, 3,
            "latest keep_recent=3 reads must remain inline"
        );
    }
}
