//! Semantic utilities for the streaming loop breaker.
//!
//! Everything here is pure and allocation-light so it can be unit tested without
//! an embedding service: cosine similarity, paragraph segmentation, MMR selection
//! and the two-consecutive-step "semantic circling" test.
//!
//! The gateway owns the async part (calling `:8082`); this module only decides
//! *what* to ask and *which* steps survive distillation.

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
}
