//! Detection and extractive distillation for the streaming semantic loop break.
//!
//! A reasoning model that is stuck keeps restating the same paragraph with
//! slightly different words. The stream is tee'd through `ReasoningTracker`,
//! which segments complete paragraphs and embeds each one; two consecutive
//! paragraph embeddings above `SFOLTIRE_LOOP_BREAK_COSINE` (0.90) mean the model
//! is circling and will not reach an answer on its own.
//!
//! Distillation is extractive and *ordered*: MMR picks the paragraphs that are
//! most relevant to the user's question while dropping paraphrases, and the
//! survivors are re-joined in their original order so the plan still reads as a
//! chain of reasoning. The gateway then asks for the final answer with thinking
//! disabled, keeping the aborted reasoning already sent to the client.

use serde_json::Value;

use sfoltire_core::{estimate_tokens, mmr_select, Segmenter};

/// Parse SSE chunks and accumulate reasoning/visible content.
///
/// This walks the same wire format as `SseTelemetry` but is deliberately
/// independent: the telemetry parser answers "what was said", this one answers
/// "when did a paragraph end", and coupling them would make both harder to test.
#[derive(Debug)]
pub struct ReasoningTracker {
    segmenter: Segmenter,
    line_buffer: Vec<u8>,
    reasoning: String,
    paragraphs: Vec<String>,
    saw_content: bool,
}

impl ReasoningTracker {
    pub fn new(segment_chars: usize) -> Self {
        Self {
            segmenter: Segmenter::new(segment_chars),
            line_buffer: Vec::new(),
            reasoning: String::new(),
            paragraphs: Vec::new(),
            saw_content: false,
        }
    }

    /// Feed one raw SSE chunk; returns paragraphs completed by this chunk.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        self.line_buffer.extend_from_slice(chunk);
        let mut completed = Vec::new();
        let mut consumed = 0usize;
        while let Some(pos) = self.line_buffer[consumed..]
            .iter()
            .position(|b| *b == b'\n')
        {
            let end = consumed + pos;
            let line = self.line_buffer[consumed..end].to_vec();
            self.handle_line(&line, &mut completed);
            consumed = end + 1;
        }
        if consumed > 0 {
            self.line_buffer.drain(..consumed);
        }

        // A stream with no newlines would grow this buffer without bound.
        if self.line_buffer.len() > 1 << 20 {
            let tail = std::mem::take(&mut self.line_buffer);
            self.handle_line(&tail, &mut completed);
        }
        completed
    }

    /// Flush the partial paragraph at end of stream or at trigger time.
    pub fn flush(&mut self) -> Option<String> {
        let tail = self.segmenter.flush();
        if let Some(text) = &tail {
            self.paragraphs.push(text.clone());
        }
        tail
    }

    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    pub fn paragraphs(&self) -> &[String] {
        &self.paragraphs
    }

    pub fn think_tokens(&self) -> usize {
        estimate_tokens(&self.reasoning)
    }

    pub fn saw_content(&self) -> bool {
        self.saw_content
    }

    fn handle_line(&mut self, raw: &[u8], completed: &mut Vec<String>) {
        let line = String::from_utf8_lossy(raw);
        let line = line.trim_end_matches('\r').trim();
        if line.is_empty() {
            return;
        }
        let payload = line.strip_prefix("data:").map(str::trim).unwrap_or(line);
        if payload == "[DONE]" {
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        let Some(choice) = value.get("choices").and_then(|c| c.get(0)) else {
            return;
        };
        let source = choice
            .get("delta")
            .or_else(|| choice.get("message"))
            .unwrap_or(choice);
        if source
            .get("content")
            .and_then(|c| c.as_str())
            .is_some_and(|c| !c.trim().is_empty())
        {
            self.saw_content = true;
        }
        for field in ["reasoning_content", "reasoning"] {
            if let Some(text) = source.get(field).and_then(|c| c.as_str()) {
                if text.is_empty() {
                    continue;
                }
                self.reasoning.push_str(text);
                let mut finished = self.segmenter.push(text);
                for paragraph in finished.drain(..) {
                    self.paragraphs.push(paragraph.clone());
                    completed.push(paragraph);
                }
            }
        }
    }
}

/// Extractive MMR distillation of reasoning paragraphs.
///
/// `embeddings[i]` belongs to `paragraphs[i]`; a `None` embedding means the
/// paragraph is still usable as text but cannot take part in diversity
/// selection. When nothing can be embedded, the tail is returned unchanged
/// (graceful degradation, never an empty plan).
pub fn distill(
    query_embedding: Option<&[f32]>,
    paragraphs: &[String],
    embeddings: &[Option<Vec<f32>>],
    keep: usize,
    lambda: f32,
) -> String {
    if paragraphs.is_empty() {
        return String::new();
    }
    let keep = keep.max(1);

    let usable: Vec<usize> = embeddings
        .iter()
        .enumerate()
        .filter(|(i, e)| e.is_some() && paragraphs.get(*i).is_some())
        .map(|(i, _)| i)
        .collect();

    let selected: Vec<usize> = match query_embedding {
        Some(query) if !usable.is_empty() => {
            let candidates: Vec<Vec<f32>> = usable
                .iter()
                .map(|&i| embeddings[i].clone().unwrap_or_default())
                .collect();
            mmr_select(query, &candidates, keep, lambda)
                .into_iter()
                .map(|pos| usable[pos])
                .collect()
        }
        _ => usable.to_vec(),
    };

    let mut selected = selected;
    selected.sort_unstable();
    selected.dedup();
    // Pure-relevance MMR can return fewer than `keep`; fill from the tail so the
    // model always gets a usable plan.
    if selected.len() < keep {
        for idx in (0..paragraphs.len()).rev() {
            if selected.len() >= keep {
                break;
            }
            if !selected.contains(&idx) {
                selected.push(idx);
            }
        }
        selected.sort_unstable();
    }

    let text = selected
        .into_iter()
        .map(|i| paragraphs[i].trim())
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    sfoltire_core::truncate_chars(&text, 3_200).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sse(delta: &str) -> Vec<u8> {
        format!("data: {{\"choices\":[{{\"delta\":{delta}}}]}}\n").into_bytes()
    }

    #[test]
    fn tracker_collects_reasoning_paragraphs_across_chunks() {
        let mut tracker = ReasoningTracker::new(200);
        assert!(tracker
            .feed(&sse(r#"{"reasoning_content":"step one"}"#))
            .is_empty());
        let done = tracker.feed(&sse(r#"{"reasoning_content":" more\n\nstep two"}"#));
        assert_eq!(done, vec!["step one more"]);
        assert_eq!(tracker.reasoning(), "step one more\n\nstep two");
        assert_eq!(tracker.flush().as_deref(), Some("step two"));
        assert_eq!(tracker.paragraphs(), &["step one more", "step two"][..]);
    }

    #[test]
    fn tracker_marks_visible_content_and_ignores_usage_chunks() {
        let mut tracker = ReasoningTracker::new(200);
        tracker.feed(&sse(r#"{"reasoning_content":"thinking"}"#));
        tracker.feed(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}],\"usage\":{\"completion_tokens\":5}}\n",
        );
        assert!(tracker.saw_content());
        assert_eq!(tracker.reasoning(), "thinking");
    }

    #[test]
    fn tracker_tolerates_lines_split_between_chunks() {
        let mut tracker = ReasoningTracker::new(200);
        tracker.feed(b"data: {\"choices\":[{\"delta\":{\"reasoning_c");
        tracker.feed(b"ontent\":\"abc\\n\\n\"}}]}\n");
        assert_eq!(tracker.paragraphs(), &["abc"][..]);
    }

    #[test]
    fn distill_prefers_relevant_over_paraphrase_and_keeps_order() {
        let paragraphs = vec![
            "read the error log".to_string(),
            "read the error log again".to_string(),
            "database schema is stale".to_string(),
            "unrelated css".to_string(),
        ];
        let embeddings = vec![
            Some(vec![1.0, 0.0]),
            Some(vec![0.99, 0.01]),
            Some(vec![0.7, 0.7]),
            Some(vec![0.0, 1.0]),
        ];
        let text = distill(Some(&[1.0, 0.0]), &paragraphs, &embeddings, 2, 0.5);
        assert!(text.contains("read the error log"));
        assert!(text.contains("database schema is stale"));
        assert!(!text.contains("again"));
        // Original order, not selection order.
        assert!(text.find("read the error").unwrap() < text.find("database").unwrap());
    }

    #[test]
    fn tracker_drops_oversized_line_without_newlines() {
        let mut tracker = ReasoningTracker::new(900);
        let chunk = vec![b'x'; (1 << 20) + 16];
        assert!(tracker.feed(&chunk).is_empty());
        assert!(tracker.line_buffer.len() < 1 << 20);
    }

    #[test]
    fn distill_without_embeddings_falls_back_to_the_tail() {
        let paragraphs = (0..6).map(|i| format!("p{i}")).collect::<Vec<_>>();
        let embeddings = vec![None; 6];
        let text = distill(None, &paragraphs, &embeddings, 2, 0.7);
        assert_eq!(text, "p4\n\np5");
    }

    #[test]
    fn distill_never_returns_more_than_requested_and_handles_empty() {
        let paragraphs = vec!["only".to_string()];
        assert_eq!(distill(None, &paragraphs, &[None], 6, 0.7), "only");
        assert_eq!(distill(None, &[], &[], 6, 0.7), "");
    }
}
