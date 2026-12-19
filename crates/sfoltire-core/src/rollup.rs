//! Pure-chat Episodic Turn Rollup (deterministic, lossless, KV-prefix-safe).
//!
//! When a long pure-dialogue session (short ~1.8K-char turns with no large
//! foldable tool/file blocks) crosses `max(H*, 75% avail_ctx)`, ReFold alone
//! leaves all turns `UnderBudget` until the upstream returns HTTP 400.
//!
//! Episodic Turn Rollup:
//! * Pins the initial system prefix AND the first complete dialogue turn
//!   (`turns[0]`: `user_0 + assistant_0`, typically the task spec).
//! * Keeps the newest `KEEP_RECENT_TURNS` (8; 2 in overflow emergency) intact.
//! * Groups intermediate complete turns into fixed deterministic batches of
//!   `EPISODE_BATCH_TURNS` (16 complete turns, never splitting an
//!   `assistant(tool_calls) <-> tool` chain).
//! * Replaces each rolled-up batch with a valid `(user_stub, assistant_ack)`
//!   pair so Jinja role alternation (`user -> assistant -> user`) remains
//!   strictly valid, while persisting the complete lossless transcript in
//!   `memory_blocks` (`source_kind = "folded"`, `path = "episode/turns-AAAA-BBBB"`).
//! * Commits `ep:<mem_id>` into `sessions.folded_mem_ids` so subsequent turns
//!   replay already-committed episode batches deterministically byte-for-byte.

use std::collections::HashSet;

use serde_json::Value;

use crate::canonical::truncate_chars;
use crate::types::FoldedBlock;

/// Fixed deterministic batch size (complete dialogue turns per episode).
pub const EPISODE_BATCH_TURNS: usize = 16;
/// Default number of newest turns preserved verbatim at the tail.
pub const KEEP_RECENT_TURNS: usize = 8;
/// Emergency floor for newest turns only when prompt would otherwise exceed `c_safe`.
pub const MIN_KEEP_RECENT_TURNS: usize = 2;

#[derive(Debug, Clone)]
pub struct TurnRange {
    pub turn_idx: usize,
    pub msg_start: usize,
    pub msg_end: usize,
    pub complete: bool,
    pub chars: usize,
}

#[derive(Debug, Clone)]
pub struct EpisodeBatchPlan {
    /// 1-based inclusive turn numbers (e.g. `1..=16`).
    pub start_turn: usize,
    pub end_turn: usize,
    /// Half-open message index range `[msg_start, msg_end)` in `messages`.
    pub msg_start: usize,
    pub msg_end: usize,
    pub mem_id: String,
    pub commit_key: String,
    pub path: String,
    pub raw_content: String,
    pub content_sha256_hex: String,
    pub summary: String,
    pub user_stub: String,
    pub assistant_ack: String,
    pub is_monotonic: bool,
    pub saved_chars: usize,
}

fn msg_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn msg_chars(m: &Value) -> usize {
    msg_text(m).chars().count()
        + m.get("tool_calls")
            .map_or(0, |tc| tc.to_string().chars().count())
}

fn is_complete_turn_end(msg: &Value) -> bool {
    if msg.get("role").and_then(Value::as_str) != Some("assistant") {
        return false;
    }
    // An assistant message with unresolved tool_calls is mid-chain, not a complete turn end.
    !msg.get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
}

/// Segment `messages` (skipping leading `system`/`developer` messages) into
/// dialogue turns starting at each `user` message without ever splitting an
/// `assistant(tool_calls) <-> tool` chain.
pub fn segment_dialogue_turns(messages: &[Value]) -> Vec<TurnRange> {
    let mut start = 0usize;
    while start < messages.len()
        && matches!(
            messages[start].get("role").and_then(Value::as_str),
            Some("system" | "developer")
        )
    {
        start += 1;
    }

    let mut turns = Vec::new();
    let mut i = start;
    while i < messages.len() {
        let role = messages[i]
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("");
        if role != "user" {
            i += 1;
            continue;
        }
        let msg_start = i;
        let mut j = i + 1;
        while j < messages.len() {
            let r = messages[j]
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("");
            if r == "user" {
                break;
            }
            j += 1;
        }
        let msg_end = j;
        let complete = msg_end > msg_start + 1 && is_complete_turn_end(&messages[msg_end - 1]);
        let chars: usize = messages[msg_start..msg_end].iter().map(msg_chars).sum();
        let turn_idx = turns.len();
        turns.push(TurnRange {
            turn_idx,
            msg_start,
            msg_end,
            complete,
            chars,
        });
        i = msg_end;
    }
    turns
}

fn build_episode_batch(
    messages: &[Value],
    batch_turns: &[TurnRange],
    project: &str,
    committed_mem_ids: &HashSet<String>,
) -> EpisodeBatchPlan {
    let start_turn = batch_turns.first().map_or(1, |t| t.turn_idx + 1);
    let end_turn = batch_turns.last().map_or(start_turn, |t| t.turn_idx + 1);
    let msg_start = batch_turns.first().map_or(0, |t| t.msg_start);
    let msg_end = batch_turns.last().map_or(msg_start, |t| t.msg_end);

    let mut raw_content = String::new();
    let mut preview_lines = Vec::new();
    let mut orig_chars = 0usize;

    for t in batch_turns {
        let t_num = t.turn_idx + 1;
        orig_chars += t.chars;
        for m in &messages[t.msg_start..t.msg_end] {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("unknown");
            let text = msg_text(m);
            raw_content.push_str(&format!("[turn {t_num:04} {role}]\n{text}\n\n"));
            if role == "user" && preview_lines.len() < 4 {
                let first_line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
                if !first_line.is_empty() {
                    preview_lines.push(format!(
                        "- T{t_num:04}: {}",
                        truncate_chars(first_line.trim(), 90)
                    ));
                }
            }
        }
    }

    let mem_id = FoldedBlock::mem_id_for_salted(&raw_content, project);
    let content_sha256_hex = FoldedBlock::content_hash(&raw_content);
    let commit_key = format!("ep:{mem_id}");
    let is_monotonic = committed_mem_ids.contains(&commit_key);
    let path = format!("episode/turns-{start_turn:04}-{end_turn:04}");
    let turn_count = batch_turns.len();
    let summary = format!(
        "Episodic rollup of turns {start_turn:04}-{end_turn:04} ({turn_count} turns, {orig_chars} chars)"
    );
    let preview = if preview_lines.is_empty() {
        String::new()
    } else {
        format!("\n{}", preview_lines.join("\n"))
    };
    let user_stub = format!(
        "[folded:episode turns {start_turn:04}-{end_turn:04} ({turn_count} turns, {orig_chars}C) -> {mem_id}]{preview}"
    );
    let assistant_ack = format!(
        "Noted. Earlier dialogue turns {start_turn:04}-{end_turn:04} are archived under {mem_id} (use recall_memory if exact details are needed)."
    );
    let stub_chars = user_stub.chars().count() + assistant_ack.chars().count();
    let saved_chars = orig_chars.saturating_sub(stub_chars);

    EpisodeBatchPlan {
        start_turn,
        end_turn,
        msg_start,
        msg_end,
        mem_id,
        commit_key,
        path,
        raw_content,
        content_sha256_hex,
        summary,
        user_stub,
        assistant_ack,
        is_monotonic,
        saved_chars,
    }
}

/// Plan deterministic episodic turn rollups for pure-chat sessions.
///
/// Always replays already-committed `ep:<mem_id>` batches first (preserving KV
/// prefix monotonicity), and only rolls up additional fixed 16-turn batches
/// when `current_tokens` after monotonic replay still exceeds `trigger_tokens`.
#[allow(clippy::too_many_arguments)]
pub fn plan_episodic_rollup(
    messages: &[Value],
    project: &str,
    committed_mem_ids: &HashSet<String>,
    current_tokens: usize,
    trigger_tokens: usize,
    target_low_tokens: usize,
    c_safe_tokens: usize,
    chars_per_token_x100: usize,
) -> Vec<EpisodeBatchPlan> {
    let turns = segment_dialogue_turns(messages);
    // Need at least turns[0] (pinned) + 1 full batch + MIN_KEEP_RECENT_TURNS.
    if turns.len() < 1 + EPISODE_BATCH_TURNS + MIN_KEEP_RECENT_TURNS {
        return Vec::new();
    }
    let cpt = chars_per_token_x100.clamp(150, 600);
    let chars_to_tokens = |c: usize| (c.saturating_mul(100)) / cpt;

    // Candidate fixed batches start at turns[1] (turns[0] is always pinned).
    let max_end_normal = turns.len().saturating_sub(KEEP_RECENT_TURNS);
    let max_end_emergency = turns.len().saturating_sub(MIN_KEEP_RECENT_TURNS);

    let mut all_batches: Vec<(EpisodeBatchPlan, bool)> = Vec::new();
    let mut cursor = 1usize;
    while cursor + EPISODE_BATCH_TURNS <= max_end_emergency {
        let slice = &turns[cursor..cursor + EPISODE_BATCH_TURNS];
        if !slice.iter().all(|t| t.complete) {
            break;
        }
        let within_normal = cursor + EPISODE_BATCH_TURNS <= max_end_normal;
        let batch = build_episode_batch(messages, slice, project, committed_mem_ids);
        all_batches.push((batch, within_normal));
        cursor += EPISODE_BATCH_TURNS;
    }

    if all_batches.is_empty() {
        return Vec::new();
    }

    let mut chosen = Vec::new();
    let mut est_tokens = current_tokens;

    // Phase A: Monotonic replay of already-committed episode batches.
    for (batch, _) in &all_batches {
        if batch.is_monotonic {
            est_tokens = est_tokens.saturating_sub(chars_to_tokens(batch.saved_chars));
            chosen.push(batch.clone());
        }
    }

    // Phase B: Roll up new fixed batches only when still above `trigger_tokens`.
    if trigger_tokens > 0 && est_tokens > trigger_tokens {
        let stop_at = target_low_tokens.min(trigger_tokens);
        // First pass: normal batches (preserving KEEP_RECENT_TURNS = 8).
        for (batch, within_normal) in &all_batches {
            if batch.is_monotonic || !within_normal {
                continue;
            }
            if est_tokens <= stop_at {
                break;
            }
            est_tokens = est_tokens.saturating_sub(chars_to_tokens(batch.saved_chars));
            chosen.push(batch.clone());
        }
        // Second pass (emergency only): if still over c_safe, dip down to MIN_KEEP_RECENT_TURNS = 2.
        if c_safe_tokens > 0 && est_tokens > c_safe_tokens {
            for (batch, within_normal) in &all_batches {
                if batch.is_monotonic || *within_normal {
                    continue;
                }
                if est_tokens <= c_safe_tokens {
                    break;
                }
                est_tokens = est_tokens.saturating_sub(chars_to_tokens(batch.saved_chars));
                chosen.push(batch.clone());
            }
        }
    }

    chosen.sort_by_key(|b| b.msg_start);
    chosen
}

/// Apply chosen `EpisodeBatchPlan`s to `messages` in descending index order so
/// earlier indices remain valid, replacing each batch with a valid
/// `(user_stub, assistant_ack)` message pair.
pub fn apply_episodic_rollup_plans(messages: &mut Vec<Value>, plans: &[EpisodeBatchPlan]) {
    let mut ordered: Vec<&EpisodeBatchPlan> = plans.iter().collect();
    ordered.sort_by_key(|a| std::cmp::Reverse(a.msg_start));
    for plan in ordered {
        if plan.msg_start >= plan.msg_end || plan.msg_end > messages.len() {
            continue;
        }
        let pair = [
            serde_json::json!({
                "role": "user",
                "content": plan.user_stub,
            }),
            serde_json::json!({
                "role": "assistant",
                "content": plan.assistant_ack,
            }),
        ];
        messages.splice(plan.msg_start..plan.msg_end, pair);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pure_chat_messages(turns: usize, chars_per_turn: usize) -> Vec<Value> {
        let mut msgs = vec![serde_json::json!({
            "role": "system",
            "content": "You are a helpful assistant."
        })];
        let pad_len = chars_per_turn / 2;
        for t in 0..turns {
            let u_body = format!(
                "Turn {t:04} user spec detail: {}",
                "alpha ".repeat((pad_len / 6).max(1))
            );
            let a_body = format!(
                "Turn {t:04} assistant answer: {}",
                "beta ".repeat((pad_len / 6).max(1))
            );
            msgs.push(serde_json::json!({ "role": "user", "content": u_body }));
            msgs.push(serde_json::json!({ "role": "assistant", "content": a_body }));
        }
        msgs.push(serde_json::json!({
            "role": "user",
            "content": "Final question about turn 0000 and turn 0010?"
        }));
        msgs
    }

    #[test]
    fn pure_chat_300_turns_survives_131k_with_valid_role_alternation_and_prefix_stability() {
        let max_ctx = 131_072usize;
        let reserve = 4_096usize;
        let c_safe = max_ctx - reserve;
        let trigger = (c_safe * 75) / 100;
        let target_low = (c_safe * 35) / 100;

        let mut committed: HashSet<String> = HashSet::new();
        let mut sweep_turns = 0usize;
        let mut stable_turns = 0usize;
        let mut last_folded_prefix: Vec<String> = Vec::new();

        for total_turns in 1..=350usize {
            let mut msgs = pure_chat_messages(total_turns, 1_800);
            let raw_chars: usize = msgs.iter().map(msg_chars).sum();
            let current_tokens = (raw_chars * 100) / 355;

            let plans = plan_episodic_rollup(
                &msgs,
                "proj-chat",
                &committed,
                current_tokens,
                trigger,
                target_low,
                c_safe,
                355,
            );
            let had_new = plans.iter().any(|p| !p.is_monotonic);
            for p in &plans {
                committed.insert(p.commit_key.clone());
            }
            apply_episodic_rollup_plans(&mut msgs, &plans);

            if had_new {
                sweep_turns += 1;
            } else {
                stable_turns += 1;
            }

            // 1. Live prompt never overflows 131K window.
            let final_chars: usize = msgs.iter().map(msg_chars).sum();
            let final_tokens = (final_chars * 100) / 355;
            assert!(
                final_tokens <= c_safe,
                "turn {total_turns}: overflow {final_tokens} > {c_safe}"
            );

            // 2. Strict Jinja role alternation: system -> (user -> assistant)* -> user.
            assert_eq!(msgs[0]["role"], "system");
            for (idx, m) in msgs.iter().enumerate().skip(1) {
                let expected = if idx % 2 == 1 { "user" } else { "assistant" };
                assert_eq!(
                    m["role"].as_str().unwrap(),
                    expected,
                    "role alternation broken at msg {idx} on turn {total_turns}"
                );
            }

            // 3. First complete turn (spec) is always pinned intact.
            assert!(msgs[1]["content"]
                .as_str()
                .unwrap()
                .starts_with("Turn 0000 user spec detail:"));
            assert!(msgs[2]["content"]
                .as_str()
                .unwrap()
                .starts_with("Turn 0000 assistant answer:"));

            // 4. Already-committed episode stubs stay byte-identical across turns.
            let current_folded_prefix: Vec<String> = msgs
                .iter()
                .filter_map(|m| m["content"].as_str())
                .filter(|s| s.starts_with("[folded:episode "))
                .map(str::to_string)
                .collect();
            assert!(
                current_folded_prefix.starts_with(&last_folded_prefix),
                "episode prefix mutated retroactively on turn {total_turns}"
            );
            last_folded_prefix = current_folded_prefix;
        }

        // Raw 350 turns * 1800 chars = 630K chars (~177K tokens > 140K!), yet 0 overflows.
        assert!(
            sweep_turns >= 2,
            "expected episodic sweeps, got {sweep_turns}"
        );
        let stability = stable_turns as f64 / 350.0;
        assert!(
            stability >= 0.95,
            "expected >= 95% prefix hit stability, got {:.2}% ({sweep_turns} sweeps)",
            stability * 100.0
        );
    }
}
