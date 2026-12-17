//! Semantic utilities for the streaming loop breaker.
//!
//! Everything here is pure and allocation-light so it can be unit tested without
//! an embedding service: cosine similarity, paragraph segmentation, MMR selection,
//! the two-consecutive-step "semantic circling" test, and a zero-dependency
//! lexical/shingle fallback that never needs the network.
//!
//! The gateway owns the async part (calling the embedder); this module only
//! decides *what* to ask and *which* steps survive distillation.

use std::collections::{HashSet, VecDeque};

/// Cosine similarity, clamped to `[-1, 1]`. A zero vector has similarity 0 with
/// everything, which keeps the caller from treating a failed embedding as a
/// perfect match.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        dot += a[i] as f64 * b[i] as f64;
        na += a[i] as f64 * a[i] as f64;
        nb += b[i] as f64 * b[i] as f64;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32
}

/// Rough token count for reasoning text: ~4 characters per token. Only used to
/// gate the loop breaker, so the estimate does not need to be exact.
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

/// Sliding detector for semantic circling.
///
/// Feed it one embedding per complete reasoning paragraph. It reports a trigger
/// when two consecutive paragraph vectors exceed `threshold`, which is what a
/// model does when it rephrases the same dead end instead of advancing.
#[derive(Debug, Clone)]
pub struct SemanticLoop {
    threshold: f32,
    previous: Option<Vec<f32>>,
    last_similarity: Option<f32>,
    triggered: bool,
}

impl SemanticLoop {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold: threshold.clamp(-1.0, 1.0),
            previous: None,
            last_similarity: None,
            triggered: false,
        }
    }

    /// Returns `true` exactly once, on the step that closes the loop.
    pub fn push(&mut self, embedding: Vec<f32>) -> bool {
        if self.triggered {
            return false;
        }
        let Some(previous) = self.previous.as_ref() else {
            self.previous = Some(embedding);
            return false;
        };
        let similarity = cosine(previous, &embedding);
        self.last_similarity = Some(similarity);
        self.previous = Some(embedding);
        if similarity >= self.threshold {
            self.triggered = true;
            return true;
        }
        false
    }

    pub fn triggered(&self) -> bool {
        self.triggered
    }

    pub fn last_similarity(&self) -> Option<f32> {
        self.last_similarity
    }
}

/// Tier-1 loop detector: rolling 4-gram Jaccard plus exact normalized repetition.
///
/// This is the zero-network fallback for small-model/CPU setups where an
/// embedding call contends with the streaming LLM (or times out twice and
/// permanently blinds `SemanticLoop`). Feeding one paragraph costs well under
/// 0.1 ms, uses no I/O and never times out, so it can run on every stream even
/// when `embed_url` and `upstream_url` share the same `host:port`.
pub struct LexicalLoop {
    jaccard_threshold: f32,
    repeat_threshold: usize,
    recent: VecDeque<(String, HashSet<u64>)>,
    last_similarity: Option<f32>,
    triggered: bool,
}

impl Default for LexicalLoop {
    fn default() -> Self {
        Self::new(0.72)
    }
}

impl LexicalLoop {
    /// `jaccard_threshold` is clamped to `[0, 1]`; exact-phrase repetition needs
    /// `>= 3` identical normalized paragraphs by default.
    pub fn new(jaccard_threshold: f32) -> Self {
        Self {
            jaccard_threshold: jaccard_threshold.clamp(0.0, 1.0),
            repeat_threshold: 3,
            recent: VecDeque::with_capacity(8),
            last_similarity: None,
            triggered: false,
        }
    }

    /// Feed one complete reasoning paragraph. Returns `true` exactly once, on
    /// the step that closes the loop.
    pub fn push(&mut self, paragraph: &str) -> bool {
        if self.triggered {
            return false;
        }
        let words = normalized_words(paragraph);
        let normalized = words.join(" ");
        if normalized.is_empty() {
            return false;
        }

        let exact = 1 + self
            .recent
            .iter()
            .filter(|(seen, _)| seen == &normalized)
            .count();
        if exact >= self.repeat_threshold {
            self.triggered = true;
            return true;
        }

        let grams = four_grams(&words);
        let mut best = 0.0f32;
        for (_, previous) in &self.recent {
            if grams.is_empty() || previous.is_empty() {
                continue;
            }
            let intersection = grams.intersection(previous).count();
            let union = grams.len() + previous.len() - intersection;
            if union > 0 {
                best = best.max(intersection as f32 / union as f32);
            }
        }
        self.last_similarity = Some(best);
        if best >= self.jaccard_threshold {
            self.triggered = true;
            return true;
        }

        if self.recent.len() == 8 {
            self.recent.pop_front();
        }
        self.recent.push_back((normalized, grams));
        false
    }

    pub fn triggered(&self) -> bool {
        self.triggered
    }

    pub fn last_similarity(&self) -> Option<f32> {
        self.last_similarity
    }
}

/// CJK ideographs, kana, hangul and half-width kana carry meaning per character
/// and usually arrive without spaces, so they must be tokenized individually or
/// a whole Chinese paragraph collapses into a single word with zero 4-grams.
fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{3040}'..='\u{309F}'
            | '\u{30A0}'..='\u{30FF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{FF66}'..='\u{FF9F}'
    )
}

fn normalized_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut latin = String::new();
    for ch in text.chars() {
        if is_cjk_char(ch) {
            if !latin.is_empty() {
                words.push(std::mem::take(&mut latin).to_lowercase());
            }
            words.push(ch.to_lowercase().to_string());
        } else if ch.is_alphanumeric() {
            latin.push(ch);
        } else if !latin.is_empty() {
            words.push(std::mem::take(&mut latin).to_lowercase());
        }
    }
    if !latin.is_empty() {
        words.push(latin.to_lowercase());
    }
    words
}

fn four_grams(words: &[String]) -> HashSet<u64> {
    let mut grams = HashSet::with_capacity(words.len().saturating_sub(3));
    for window in words.windows(4) {
        let mut buf = String::new();
        for (idx, word) in window.iter().enumerate() {
            if idx > 0 {
                buf.push(' ');
            }
            buf.push_str(word);
        }
        grams.insert(fnv1a(buf.as_bytes()));
    }
    grams
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Stateful paragraph segmenter.
///
/// Reasoning arrives as token deltas, so a paragraph boundary can land in the
/// middle of a chunk. Complete paragraphs are emitted as soon as a blank line is
/// seen; a very long paragraph without blank lines is cut at `target_chars`.
#[derive(Debug, Clone)]
pub struct Segmenter {
    buffer: String,
    target_chars: usize,
}

impl Segmenter {
    pub fn new(target_chars: usize) -> Self {
        Self {
            buffer: String::new(),
            target_chars: target_chars.max(120),
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        self.buffer.push_str(text);
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find("\n\n") {
            let segment = self.buffer[..pos].trim().to_string();
            self.buffer.drain(..pos + 2);
            if !segment.is_empty() {
                out.push(segment);
            }
        }
        // No blank line in sight: cut a long paragraph so it is not held forever.
        while self.buffer.chars().count() >= self.target_chars * 2 {
            let mut cut = 0usize;
            let mut seen = 0usize;
            for (idx, ch) in self.buffer.char_indices() {
                seen += 1;
                if seen >= self.target_chars {
                    cut = idx + ch.len_utf8();
                    break;
                }
            }
            if cut == 0 {
                break;
            }
            let segment = self.buffer[..cut].trim().to_string();
            self.buffer.drain(..cut);
            if !segment.is_empty() {
                out.push(segment);
            }
        }
        out
    }

    /// Flush the trailing partial paragraph (used when the stream ends or the
    /// loop breaker fires).
    pub fn flush(&mut self) -> Option<String> {
        let tail = std::mem::take(&mut self.buffer);
        let tail = tail.trim().to_string();
        (!tail.is_empty()).then_some(tail)
    }

    pub fn pending_chars(&self) -> usize {
        self.buffer.chars().count()
    }
}

/// Maximal Marginal Relevance: pick `k` candidates that are relevant to `query`
/// but not to each other. Returns indices in selection order.
///
/// `lambda = 1.0` is pure relevance; `0.0` is pure diversity. The gateway uses
/// 0.7 and additionally drops candidates whose similarity to an already
/// selected step exceeds `DUP_THRESHOLD`, so a paraphrase never displaces a
/// genuinely new step.
pub const DUP_THRESHOLD: f64 = 0.92;

pub fn mmr_select(query: &[f32], candidates: &[Vec<f32>], k: usize, lambda: f32) -> Vec<usize> {
    if candidates.is_empty() || k == 0 {
        return Vec::new();
    }
    let lambda = lambda.clamp(0.0, 1.0) as f64;
    let relevance: Vec<f32> = candidates.iter().map(|c| cosine(query, c)).collect();
    let mut selected: Vec<usize> = Vec::with_capacity(k.min(candidates.len()));
    let mut remaining: Vec<usize> = (0..candidates.len()).collect();

    while selected.len() < k.min(candidates.len()) && !remaining.is_empty() {
        let mut best: Option<(usize, f64)> = None;
        for &idx in &remaining {
            let redundancy = selected
                .iter()
                .map(|&s| cosine(&candidates[idx], &candidates[s]) as f64)
                .fold(0.0f64, f64::max);
            // A step that is nearly identical to one already selected adds no
            // information: skip it instead of letting raw relevance win.
            if !selected.is_empty() && redundancy >= DUP_THRESHOLD {
                continue;
            }
            let score = lambda * relevance[idx] as f64 - (1.0 - lambda) * redundancy;
            if best.is_none_or(|(_, best_score)| score > best_score + 1e-9) {
                best = Some((idx, score));
            }
        }
        // Everything left is a paraphrase of something selected: this is the
        // circling case, where keeping the best duplicate still beats an empty
        // plan.
        if best.is_none() {
            for &idx in &remaining {
                let redundancy = selected
                    .iter()
                    .map(|&s| cosine(&candidates[idx], &candidates[s]) as f64)
                    .fold(0.0f64, f64::max);
                let score = lambda * relevance[idx] as f64 - (1.0 - lambda) * redundancy;
                if best.is_none_or(|(_, best_score)| score > best_score + 1e-9) {
                    best = Some((idx, score));
                }
            }
        }
        let Some((idx, _)) = best else {
            break;
        };
        selected.push(idx);
        remaining.retain(|&r| r != idx);
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(x: f32, y: f32) -> Vec<f32> {
        vec![x, y]
    }

    #[test]
    fn cosine_handles_zero_and_opposite_vectors() {
        assert_eq!(cosine(&[], &[]), 0.0);
        assert_eq!(cosine(&[0.0, 0.0], &unit(1.0, 0.0)), 0.0);
        assert!((cosine(&unit(1.0, 0.0), &unit(0.0, 1.0))).abs() < 1e-6);
        assert!((cosine(&unit(1.0, 0.0), &unit(-1.0, 0.0)) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn loops_only_on_two_consecutive_similar_steps() {
        let mut loop_ = SemanticLoop::new(0.90);
        assert!(!loop_.push(unit(1.0, 0.0)));
        assert!(!loop_.push(unit(0.0, 1.0)));
        assert!(!loop_.push(unit(1.0, 0.0)));
        assert!(loop_.push(unit(1.0, 0.01)));
        assert!(loop_.triggered());
        // Exactly once.
        assert!(!loop_.push(unit(1.0, 0.01)));
    }

    #[test]
    fn segmenter_emits_complete_paragraphs_and_flushes_tail() {
        let mut s = Segmenter::new(200);
        assert!(s.push("first step").is_empty());
        let out = s.push(" done.\n\nsecond para");
        assert_eq!(out, vec!["first step done."]);
        assert_eq!(s.flush().as_deref(), Some("second para"));
        assert_eq!(s.pending_chars(), 0);
    }

    #[test]
    fn segmenter_cuts_paragraphs_without_blank_lines() {
        let mut s = Segmenter::new(120);
        let text = "x".repeat(500);
        let out = s.push(&text);
        assert!(!out.is_empty());
        assert!(out.iter().all(|p| p.chars().count() <= 130));
        let tail = s.flush().unwrap();
        assert!(tail.len() <= 240);
    }

    #[test]
    fn segmenter_split_does_not_break_utf8() {
        let mut s = Segmenter::new(5);
        let out = s.push(&"é".repeat(30));
        for part in out.iter().chain(s.flush().iter()) {
            assert!(part.is_char_boundary(0));
            assert!(!part.is_empty());
        }
    }

    #[test]
    fn mmr_keeps_relevant_and_drops_paraphrases() {
        let query = unit(1.0, 0.0);
        let candidates = vec![
            unit(0.99, 0.01), // relevant
            unit(0.98, 0.02), // paraphrase of the first
            unit(0.0, 1.0),   // irrelevant but unique
            unit(0.10, 0.99), // irrelevant
        ];
        let picked = mmr_select(&query, &candidates, 2, 0.7);
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[0], 0);
        // Second must not be the near-duplicate #1.
        assert_ne!(picked[1], 1, "picked {picked:?}");
    }

    #[test]
    fn mmr_is_bounded_by_candidate_count() {
        let picked = mmr_select(&unit(1.0, 0.0), &[unit(1.0, 0.0)], 10, 0.7);
        assert_eq!(picked, vec![0]);
        assert!(mmr_select(&unit(1.0, 0.0), &[], 3, 0.7).is_empty());
    }

    #[test]
    fn estimate_tokens_is_character_based_and_nonzero_for_text() {
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn lexical_loop_catches_repeated_paraphrases_without_any_embedder() {
        let mut detector = LexicalLoop::new(0.72);
        assert!(!detector.push("read the error log and check the stale schema"));
        assert!(!detector.push("write a completely different plan for the fix"));
        assert!(detector.push("read the error log and check the stale schema!"));
        assert!(detector.triggered());
        assert!(detector.last_similarity().is_some_and(|s| s >= 0.72));
        // Sticky: never fires twice.
        assert!(!detector.push("read the error log and check the stale schema"));
    }

    #[test]
    fn lexical_loop_catches_three_exact_repeats_even_with_short_paragraphs() {
        let mut detector = LexicalLoop::new(0.99);
        assert!(!detector.push("same dead end"));
        assert!(!detector.push("SAME dead end."));
        assert!(detector.push("same  dead end"));
        assert!(detector.triggered());
    }

    #[test]
    fn lexical_loop_catches_repetitive_cjk_reasoning() {
        let mut detector = LexicalLoop::new(0.72);
        let first = "分析这个日志文件并检查数据库模式是否过期";
        let unrelated = "重新编译整个项目然后运行所有测试确认结果";
        assert!(!detector.push(first));
        assert!(!detector.push(unrelated));
        assert!(detector.push(&format!("{first}，再次确认")));
        assert!(detector.triggered());
        assert!(detector.last_similarity().is_some_and(|s| s >= 0.72));
    }

    #[test]
    fn lexical_loop_ignores_distinct_cjk_paragraphs() {
        let mut detector = LexicalLoop::new(0.72);
        assert!(!detector.push("分析日志并检查模式"));
        assert!(!detector.push("重新编译并运行测试"));
        assert!(!detector.push("导出报告然后通知用户"));
        assert!(!detector.triggered());
    }

    #[test]
    fn lexical_loop_ignores_distinct_paragraphs_and_empty_input() {
        let mut detector = LexicalLoop::new(0.72);
        assert!(!detector.push(""));
        assert!(!detector.push("the first approach inspects the log"));
        assert!(!detector.push("a second approach rewrites the schema"));
        assert!(!detector.push("finally the migration rebuilds the index"));
        assert!(!detector.triggered());
    }
}
