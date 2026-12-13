//! SSE tee + telemetry parsing.
//!
//! The response body is forwarded byte-for-byte to the client. A clone of every
//! chunk goes to a bounded channel consumed by a telemetry task; if the client
//! disconnects, the sender is dropped and the task flushes what it has, so even
//! aborted streams leave a usable message row.

use std::time::Instant;

use serde_json::{json, Value};

use crate::service::{elapsed_tokens_per_second, usage_from_json, UsageReport};

#[derive(Debug, Default)]
pub struct SseTelemetry {
    started: Option<Instant>,
    first_token_at: Option<Instant>,
    buffer: Vec<u8>,
    content: String,
    reasoning: String,
    usage: Option<Value>,
    timings: Option<Value>,
    saw_tool_calls: bool,
    finish_reason: Option<String>,
    saw_done: bool,
    bytes: usize,
    chunks: usize,
}

#[derive(Debug, Clone)]
pub struct SseSummary {
    pub content: String,
    pub reasoning: String,
    pub usage: UsageReport,
    pub saw_done: bool,
    pub bytes: usize,
    pub chunks: usize,
}

impl SseTelemetry {
    pub fn new() -> Self {
        Self {
            started: Some(Instant::now()),
            ..Default::default()
        }
    }

    pub fn feed(&mut self, chunk: &[u8]) {
        if self.started.is_none() {
            self.started = Some(Instant::now());
        }
        self.bytes += chunk.len();
        self.chunks += 1;
        self.buffer.extend_from_slice(chunk);

        // Consume complete lines; keep the trailing partial line buffered.
        let mut consumed = 0usize;
        while let Some(pos) = self.buffer[consumed..].iter().position(|b| *b == b'\n') {
            let end = consumed + pos;
            let line = self.buffer[consumed..end].to_vec();
            self.handle_line(&line);
            consumed = end + 1;
        }
        if consumed > 0 {
            self.buffer.drain(..consumed);
        }

        // Guard against a pathological stream with no newlines.
        if self.buffer.len() > 1 << 20 {
            let tail = std::mem::take(&mut self.buffer);
            self.handle_line(&tail);
        }
    }

    /// Whether the stream already forwarded its `[DONE]` sentinel.
    pub fn saw_done(&self) -> bool {
        self.saw_done
    }

    /// Drop any partial line so a second upstream stream does not get spliced
    /// onto the tail of the aborted one.
    pub fn reset_line_buffer(&mut self) {
        self.buffer.clear();
    }

    pub fn has_visible_or_tool_output(&self) -> bool {
        !self.content.trim().is_empty() || self.saw_tool_calls
    }

    pub fn reasoning_text(&self) -> &str {
        &self.reasoning
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.finish_reason.as_deref()
    }

    pub fn clear_finish_for_continuation(&mut self) {
        self.saw_done = false;
        self.finish_reason = None;
        self.buffer.clear();
    }

    fn handle_line(&mut self, raw: &[u8]) {
        let line = String::from_utf8_lossy(raw);
        let line = line.trim_end_matches('\r').trim();
        if line.is_empty() {
            return;
        }
        let payload = line.strip_prefix("data:").map(str::trim).unwrap_or(line);
        if payload == "[DONE]" {
            self.saw_done = true;
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return;
        };

        if let Some(usage) = value.get("usage") {
            if !usage.is_null() {
                match self.usage.take() {
                    None => self.usage = Some(usage.clone()),
                    Some(mut previous) => {
                        accumulate_usage(&mut previous, usage);
                        self.usage = Some(previous);
                    }
                }
            }
        }
        if let Some(timings) = value.get("timings") {
            if !timings.is_null() {
                self.timings = Some(timings.clone());
            }
        }

        let Some(choices) = value.get("choices").and_then(|c| c.as_array()) else {
            return;
        };
        for choice in choices {
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                self.finish_reason = Some(fr.to_string());
            }
            let source = choice
                .get("delta")
                .or_else(|| choice.get("message"))
                .unwrap_or(choice);
            if let Some(text) = source.get("content").and_then(|c| c.as_str()) {
                if !text.is_empty() {
                    self.mark_first_token();
                    self.content.push_str(text);
                }
            }
            if source
                .get("tool_calls")
                .and_then(|t| t.as_array())
                .is_some_and(|arr| !arr.is_empty())
            {
                self.mark_first_token();
                self.saw_tool_calls = true;
            }
            for field in ["reasoning_content", "reasoning"] {
                if let Some(text) = source.get(field).and_then(|c| c.as_str()) {
                    if !text.is_empty() {
                        self.mark_first_token();
                        self.reasoning.push_str(text);
                    }
                }
            }
        }
    }

    fn mark_first_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    pub fn finish(mut self) -> SseSummary {
        if !self.buffer.is_empty() {
            let tail = std::mem::take(&mut self.buffer);
            self.handle_line(&tail);
        }

        let mut combined = serde_json::Map::new();
        if let Some(usage) = self.usage.take() {
            combined.insert("usage".into(), usage);
        }
        if let Some(timings) = self.timings.take() {
            combined.insert("timings".into(), timings);
        }
        let mut usage = usage_from_json(&Value::Object(combined));

        if let (Some(started), Some(first)) = (self.started, self.first_token_at) {
            usage.ttft_ms = Some(first.duration_since(started).as_millis() as i32);
            if usage.tok_s.is_none() {
                usage.tok_s = elapsed_tokens_per_second(usage.completion_tokens, first.elapsed());
            }
        }

        SseSummary {
            content: self.content,
            reasoning: self.reasoning,
            usage,
            saw_done: self.saw_done,
            bytes: self.bytes,
            chunks: self.chunks,
        }
    }
}

/// Merge a second upstream stream's `usage` onto the first one.
///
/// The loop-break path may consume tokens from two generations: the aborted
/// reasoning stream and the continuation. Completion counters add up, prompt
/// counters keep the larger value (same conversation, longer prompt), and any
/// field the first stream did not report is copied over.
fn accumulate_usage(into: &mut Value, next: &Value) {
    use serde_json::map::Entry;

    let (Some(into_map), Some(next_map)) = (into.as_object(), next.as_object()) else {
        return;
    };
    let mut merged = into_map.clone();
    for (key, value) in next_map {
        match merged.entry(key.clone()) {
            Entry::Vacant(slot) => {
                slot.insert(value.clone());
            }
            Entry::Occupied(mut slot) => match key.as_str() {
                "completion_tokens" | "total_tokens" => {
                    let a = slot.get().as_i64().unwrap_or(0);
                    let b = value.as_i64().unwrap_or(0);
                    *slot.get_mut() = json!(a + b);
                }
                "prompt_tokens" => {
                    let a = slot.get().as_i64().unwrap_or(0);
                    let b = value.as_i64().unwrap_or(0);
                    *slot.get_mut() = json!(a.max(b));
                }
                _ => merge_object(slot.get_mut(), value),
            },
        }
    }
    *into = Value::Object(merged);
}

fn merge_object(slot: &mut Value, value: &Value) {
    use serde_json::map::Entry;

    if slot.is_null() {
        *slot = value.clone();
        return;
    }
    let (Some(map), Some(other)) = (slot.as_object_mut(), value.as_object()) else {
        return;
    };
    for (key, value) in other {
        match map.entry(key.clone()) {
            Entry::Vacant(slot) => {
                slot.insert(value.clone());
            }
            Entry::Occupied(mut slot) => {
                if slot.get().is_null() {
                    *slot.get_mut() = value.clone();
                } else if key == "cached_tokens" {
                    let a = slot.get().as_i64().unwrap_or(0);
                    let b = value.as_i64().unwrap_or(0);
                    *slot.get_mut() = json!(a.max(b));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_content_split_across_chunks() {
        let mut tel = SseTelemetry::new();
        let a = br#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#;
        let mut first = a.to_vec();
        first.push(b'\n');
        tel.feed(&first);
        tel.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n");
        tel.feed(b"data: [DONE]\n");
        let summary = tel.finish();
        assert_eq!(summary.content, "Hello");
        assert!(summary.saw_done);
        assert!(summary.usage.ttft_ms.is_some());
    }

    #[test]
    fn parses_reasoning_and_usage() {
        let mut tel = SseTelemetry::new();
        tel.feed(b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n");
        tel.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":12,\"prompt_tokens_details\":{\"cached_tokens\":64}},\"timings\":{\"predicted_per_second\":44.5}}\n");
        let summary = tel.finish();
        assert_eq!(summary.reasoning, "think");
        assert_eq!(summary.content, "answer");
        assert_eq!(summary.usage.prompt_tokens, Some(120));
        assert_eq!(summary.usage.cached_tokens, Some(64));
        assert_eq!(summary.usage.completion_tokens, Some(12));
        assert!((summary.usage.tok_s.unwrap() - 44.5).abs() < 0.01);
    }

    #[test]
    fn keeps_partial_json_line_for_next_chunk() {
        let mut tel = SseTelemetry::new();
        tel.feed(b"data: {\"choices\":[{\"delta\":");
        tel.feed(b"{\"content\":\"x\"}}]}\n");
        let summary = tel.finish();
        assert_eq!(summary.content, "x");
    }

    #[test]
    fn ignores_comments_and_invalid_lines() {
        let mut tel = SseTelemetry::new();
        tel.feed(b": keep-alive\n\nnot json\n");
        let summary = tel.finish();
        assert_eq!(summary.content, "");
        assert!(!summary.saw_done);
    }

    #[test]
    fn crlf_lines_are_accepted() {
        let mut tel = SseTelemetry::new();
        tel.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\r\n");
        let summary = tel.finish();
        assert_eq!(summary.content, "ok");
    }

    #[test]
    fn accumulates_usage_across_two_streams() {
        let mut tel = SseTelemetry::new();
        tel.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10,\"total_tokens\":110}}\n");
        tel.feed(b"data: {\"partial\":");
        tel.reset_line_buffer();
        tel.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}],\"usage\":{\"prompt_tokens\":400,\"completion_tokens\":7,\"total_tokens\":407}}\n");
        assert!(!tel.saw_done());
        let summary = tel.finish();
        assert_eq!(summary.content, "ab");
        assert_eq!(summary.usage.prompt_tokens, Some(400));
        assert_eq!(summary.usage.completion_tokens, Some(17));
    }
}
