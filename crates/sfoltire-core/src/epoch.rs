//! Backend-aware KV-cache Epoch Policy (`EpochPolicy`).
//!
//! Models prefix-cache invalidation as an Economic Order Quantity (EOQ) problem:
//! sweeping too frequently pays repeated re-prefill cost (`w_mult * l_min`),
//! while waiting too long increases per-turn attention read cost (`r_mult`) or
//! risks overflowing `c_safe = max_ctx - reserve_output`.
//!
//! All thresholds are computed additively on top of the clamped immutable
//! prefix `s0_eff = s0_tokens.min(c_safe * 3 / 4)` so heavy harnesses (e.g.
//! 33.8K fixed prefix on a 64K window or 16K Ollama) always satisfy
//! `s0_eff < l_min <= h_star <= c_safe` without ever mutating `tools` or
//! padding `system`.

use crate::canonical::truncate_chars;

/// Upstream serving engine / cloud prompt-cache backend class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Local TabbyAPI / ExLlamaV3 (256-token paged KV blocks).
    LocalExl3,
    /// Local llama.cpp / Ollama / GDN hybrid checkpointing (2048-token quantum).
    LocalLlamaGdn,
    /// Local SGLang RadixAttention (token-level prefix tree, quantum = 1).
    LocalSglang,
    /// Anthropic Messages prompt caching (1024-token quantum, 1.25x write / 0.10x read).
    Anthropic,
    /// OpenAI prompt caching (1024-token quantum, 1.0x write / 0.50x read).
    OpenAi,
    /// DeepSeek context caching (1024-token quantum, 1.0x write / 0.10x read).
    DeepSeek,
}

impl BackendKind {
    /// KV-cache page / prompt-cache alignment quantum in tokens.
    pub fn align_quantum(self) -> usize {
        match self {
            Self::LocalExl3 => 256,
            Self::LocalLlamaGdn => 2048,
            Self::LocalSglang => 1,
            Self::Anthropic | Self::OpenAi | Self::DeepSeek => 1024,
        }
    }

    /// Relative `(write_multiplier, read_multiplier)` for EOQ stride sizing.
    pub fn cost_multipliers(self) -> (f64, f64) {
        match self {
            Self::LocalExl3 => (1.0, 0.08),
            Self::LocalLlamaGdn => (1.0, 0.12),
            Self::LocalSglang => (1.0, 0.08),
            Self::Anthropic => (1.25, 0.10),
            Self::OpenAi => (1.0, 0.50),
            Self::DeepSeek => (1.0, 0.10),
        }
    }

    /// Infer backend kind from upstream base URL and optional toggle mode hint.
    pub fn infer_from_upstream(upstream_url: &str, mode_hint: &str) -> Self {
        let url_low = upstream_url.to_ascii_lowercase();
        let hint_low = mode_hint.to_ascii_lowercase();
        if url_low.contains("anthropic.com") {
            Self::Anthropic
        } else if url_low.contains("deepseek.com") {
            Self::DeepSeek
        } else if url_low.contains("openai.com") {
            Self::OpenAi
        } else if url_low.contains("sglang") || hint_low.contains("sglang") {
            Self::LocalSglang
        } else if url_low.contains(":11434")
            || url_low.contains("ollama")
            || hint_low.contains("ollama")
            || hint_low.contains("llama")
        {
            Self::LocalLlamaGdn
        } else {
            Self::LocalExl3
        }
    }
}

/// Closed-form EOQ epoch compaction thresholds for a single request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochPolicy {
    pub backend: BackendKind,
    pub align_quantum: usize,
    pub c_safe: usize,
    pub s0_eff: usize,
    pub l_work: usize,
    pub l_min: usize,
    pub stride_tokens: usize,
    pub h_star: usize,
}

impl EpochPolicy {
    /// Compute closed-form EOQ epoch bounds:
    /// - `c_safe = max_ctx.saturating_sub(reserve_output)`
    /// - `s0_eff = s0_tokens.min(c_safe * 3 / 4)`
    /// - `l_min = s0_eff + l_work_eff` (clamped so `s0_eff < l_min <= c_safe`)
    /// - `delta_eoq = sqrt(2 * (w_mult / r_mult) * l_min * mean_turn_tokens)`
    /// - `h_star = min(c_safe, align(l_min + delta_eoq, align_quantum))`
    ///
    /// Guarantees `s0_eff < l_min <= h_star <= c_safe` whenever `c_safe > s0_eff`.
    pub fn compute(
        backend: BackendKind,
        max_ctx: usize,
        reserve_output: usize,
        s0_tokens: usize,
        l_work_tokens: usize,
        mean_turn_tokens: usize,
    ) -> Self {
        let align_quantum = backend.align_quantum().max(1);
        let c_safe = max_ctx.saturating_sub(reserve_output);
        if c_safe == 0 {
            return Self {
                backend,
                align_quantum,
                c_safe: 0,
                s0_eff: 0,
                l_work: 0,
                l_min: 0,
                stride_tokens: 0,
                h_star: 0,
            };
        }

        let s0_eff = s0_tokens.min((c_safe * 3) / 4);
        let remaining = c_safe.saturating_sub(s0_eff);
        if remaining == 0 {
            return Self {
                backend,
                align_quantum,
                c_safe,
                s0_eff,
                l_work: 0,
                l_min: c_safe,
                stride_tokens: 0,
                h_star: c_safe,
            };
        }

        // Keep at least 1 token above `s0_eff` and reserve room for a positive
        // stride when `remaining >= 2`.
        let max_work = if remaining >= 2 {
            (remaining / 2).max(1)
        } else {
            1
        };
        let l_work = l_work_tokens.clamp(1, max_work);
        let l_min = (s0_eff + l_work).min(c_safe);
        let max_stride = c_safe.saturating_sub(l_min);

        let (w_mult, r_mult) = backend.cost_multipliers();
        let d_turn = mean_turn_tokens.max(128) as f64;
        let ratio = (w_mult / r_mult.max(1e-6)).max(1.0);
        let raw_eoq = (2.0 * ratio * (l_min.max(1) as f64) * d_turn)
            .sqrt()
            .round() as usize;

        // Align stride to backend quantum while staying strictly within [0, max_stride].
        let clamped_eoq = raw_eoq.min(max_stride);
        let aligned_stride = if align_quantum <= 1 || max_stride < align_quantum {
            clamped_eoq
        } else {
            let down = (clamped_eoq / align_quantum) * align_quantum;
            let up = down.saturating_add(align_quantum);
            if up <= max_stride && up.saturating_sub(clamped_eoq) < clamped_eoq.saturating_sub(down)
            {
                up
            } else if down > 0 {
                down
            } else {
                align_quantum.min(max_stride)
            }
        };

        let h_star = (l_min + aligned_stride).min(c_safe);
        let stride_tokens = h_star.saturating_sub(l_min);

        Self {
            backend,
            align_quantum,
            c_safe,
            s0_eff,
            l_work,
            l_min,
            stride_tokens,
            h_star,
        }
    }

    /// True when the active prompt has reached the high-watermark `h_star`
    /// and a consolidated epoch sweep should run.
    pub fn should_sweep(&self, current_tokens: usize) -> bool {
        self.c_safe > 0 && current_tokens >= self.h_star
    }

    /// Format a compact tombstone note (`<= 48` tokens, `<= 160` chars) for
    /// emission exclusively in `tail.step` (never mutating the KV prefix).
    pub fn format_tombstone(folded_count: usize, saved_chars: usize, mem_ids: &[String]) -> String {
        let preview_ids: Vec<&str> = mem_ids.iter().take(3).map(String::as_str).collect();
        let more = mem_ids.len().saturating_sub(preview_ids.len());
        let id_list = if preview_ids.is_empty() {
            "none".to_string()
        } else if more > 0 {
            format!("{} (+{more})", preview_ids.join(", "))
        } else {
            preview_ids.join(", ")
        };
        let kb = (saved_chars as f64) / 1000.0;
        let raw = format!(
            "[epoch_tombstone: compacted {folded_count} blocks (~{kb:.1}K chars) -> {id_list}; recall_memory available]"
        );
        // Hard cap at 160 chars (~<= 48 tokens even on dense punctuation).
        if raw.chars().count() <= 160 {
            raw
        } else {
            format!("{}…]", truncate_chars(&raw, 158))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic::estimate_tokens;

    #[test]
    fn all_backend_kinds_respect_quantum_and_ordering_invariants() {
        let cases = [
            (BackendKind::LocalExl3, 256),
            (BackendKind::LocalLlamaGdn, 2048),
            (BackendKind::LocalSglang, 1),
            (BackendKind::Anthropic, 1024),
            (BackendKind::OpenAi, 1024),
            (BackendKind::DeepSeek, 1024),
        ];
        for (kind, expected_q) in cases {
            assert_eq!(kind.align_quantum(), expected_q);
            let p = EpochPolicy::compute(kind, 131_072, 4_096, 4_000, 12_000, 900);
            assert_eq!(p.c_safe, 126_976);
            assert_eq!(p.s0_eff, 4_000);
            assert!(
                p.s0_eff < p.l_min && p.l_min <= p.h_star && p.h_star <= p.c_safe,
                "ordering violated for {kind:?}: {p:?}"
            );
            if expected_q > 1 && p.stride_tokens > 0 && p.h_star < p.c_safe {
                assert_eq!(
                    p.stride_tokens % expected_q,
                    0,
                    "stride {} not aligned to quantum {} for {kind:?}",
                    p.stride_tokens,
                    expected_q
                );
            }
        }
    }

    #[test]
    fn gentle_shell_64k_and_ollama_16k_preserve_strict_invariants() {
        // Gentle Shell: 33.8K fixed prefix on 64K window (4K output reserve).
        let gs = EpochPolicy::compute(BackendKind::LocalExl3, 65_536, 4_096, 33_800, 8_000, 800);
        assert_eq!(gs.c_safe, 61_440);
        assert_eq!(gs.s0_eff, 33_800);
        assert!(gs.s0_eff < gs.l_min, "gs={gs:?}");
        assert!(gs.l_min < gs.h_star, "gs={gs:?}");
        assert!(gs.h_star <= gs.c_safe, "gs={gs:?}");

        // 16K Ollama with 33.8K fixed prefix -> clamped to 75% of c_safe.
        let ol = EpochPolicy::compute(
            BackendKind::LocalLlamaGdn,
            16_384,
            2_048,
            33_800,
            4_000,
            600,
        );
        assert_eq!(ol.c_safe, 14_336);
        assert_eq!(ol.s0_eff, (14_336 * 3) / 4);
        assert!(ol.s0_eff < ol.l_min, "ol={ol:?}");
        assert!(ol.l_min <= ol.h_star, "ol={ol:?}");
        assert!(ol.h_star <= ol.c_safe, "ol={ol:?}");
    }

    #[test]
    fn simulation_250_turns_achieves_95_pct_prefix_stability_and_zero_overflows() {
        let policy =
            EpochPolicy::compute(BackendKind::LocalExl3, 131_072, 4_096, 6_000, 14_000, 1_000);
        let mut live_tokens = policy.s0_eff;
        let mut sweeps = 0usize;
        let mut stable_turns = 0usize;

        for turn in 0..250usize {
            let turn_delta = 850 + (turn % 5) * 75; // ~1,000 tokens/turn
            live_tokens += turn_delta;
            if policy.should_sweep(live_tokens) {
                sweeps += 1;
                // Epoch sweep compacts live context back down to l_min.
                live_tokens = policy.l_min;
            } else {
                stable_turns += 1;
            }
            assert!(
                live_tokens <= policy.c_safe,
                "overflow on turn {turn}: {live_tokens} > {}",
                policy.c_safe
            );
        }

        // Must enter Epochs 2, 3+ (>= 3 sweeps) while maintaining >= 95% prefix stability.
        assert!(sweeps >= 3, "expected multi-epoch sweeps, got {sweeps}");
        let stability = stable_turns as f64 / 250.0;
        assert!(
            stability >= 0.95,
            "expected >= 95% prefix stability, got {:.2}% ({sweeps} sweeps)",
            stability * 100.0
        );
    }

    #[test]
    fn tombstone_stays_within_48_tokens() {
        let ids: Vec<String> = (0..10).map(|i| format!("mem:abcdef{i:02}")).collect();
        let note = EpochPolicy::format_tombstone(10, 48_500, &ids);
        assert!(note.starts_with("[epoch_tombstone:"));
        assert!(
            estimate_tokens(&note) <= 48,
            "tombstone exceeded 48 tokens: {} ({note})",
            estimate_tokens(&note)
        );
    }
}
