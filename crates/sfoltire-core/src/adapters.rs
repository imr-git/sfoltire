//! Model-agnostic reasoning extraction.
//!
//! Different providers expose chain-of-thought differently:
//!
//! | provider | mechanism |
//! |---|---|
//! | Qwen 3 | `<think>…</think>` inline tags |
//! | Qwen / R1 style | `Thinking Process:` prose prefix in text |
//! | DeepSeek | JSON field `reasoning_content` next to `content` |
//!
//! The gateway only needs three operations: *detect*, *strip*, *collapse*. The
//! trait is tiny on purpose so a new provider is a ~15-line addition, and the
//! registry (`resolve_adapter`) is driven by configuration, not `match` arms in
//! the request path.

use serde_json::Value as JsonValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningStyle {
    /// No reasoning observed.
    None,
    /// `<think>`-style inline tags.
    InlineTags,
    /// `reasoning_content`-style JSON sibling field.
    JsonField,
    /// `Thinking Process:`-style prose prefix.
    ProsePrefix,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extracted {
    /// Reasoning text, if any.
    pub reasoning: Option<String>,
    /// Content with reasoning removed (never empty if input was non-empty and
    /// the reasoning was *only* part of it).
    pub body: String,
    pub style: ReasoningStyle,
}

impl Extracted {
    fn none(input: &str) -> Self {
        Self {
            reasoning: None,
            body: input.to_string(),
            style: ReasoningStyle::None,
        }
    }
}

pub trait ReasoningAdapter: Send + Sync {
    /// Stable identifier used in config (`reasoning_adapter = "qwen"`).
    fn name(&self) -> &'static str;

    /// Inline `(open, close)` markers, tried in order.
    fn inline_tags(&self) -> &'static [(&'static str, &'static str)];

    /// JSON sibling fields that carry reasoning (e.g. `reasoning_content`).
    fn json_fields(&self) -> &'static [&'static str];

    /// Prose prefixes that open a reasoning block that runs to the first blank
    /// line or the first answer marker (e.g. `Thinking Process:`).
    fn prose_prefixes(&self) -> &'static [&'static str] {
        &[]
    }

    /// Extract reasoning from a plain-text content string.
    fn extract(&self, content: &str) -> Extracted {
        if content.is_empty() {
            return Extracted::none(content);
        }

        for (open, close) in self.inline_tags() {
            if let Some(extracted) = extract_tagged(content, open, close) {
                return extracted;
            }
        }
        for prefix in self.prose_prefixes() {
            if let Some(extracted) = extract_prefixed(content, prefix) {
                return extracted;
            }
        }
        Extracted::none(content)
    }

    /// Extract reasoning from an OpenAI-style JSON message object.
    ///
    /// Looks for `self.json_fields()` directly on `message`, then falls back to
    /// inline tags inside `message.content`. Mutates the object: the reasoning
    /// field is removed and tags are stripped from content.
    fn extract_json(&self, message: &mut JsonValue) -> Option<Extracted> {
        if let JsonValue::Object(map) = message {
            for field in self.json_fields() {
                if let Some(value) = map.remove(*field) {
                    if let Some(text) = value.as_str() {
                        let mut extracted =
                            self.extract(map.get("content").and_then(|v| v.as_str()).unwrap_or(""));
                        extracted.reasoning = Some(text.to_string());
                        extracted.style = ReasoningStyle::JsonField;
                        let body = extracted.body.clone();
                        map.insert("content".into(), JsonValue::String(body));
                        return Some(extracted);
                    }
                }
            }
        }

        let content = message.get("content").and_then(|v| v.as_str())?;
        let extracted = self.extract(content);
        if extracted.style == ReasoningStyle::None {
            return None;
        }
        if let JsonValue::Object(map) = message {
            map.insert("content".into(), JsonValue::String(extracted.body.clone()));
        }
        Some(extracted)
    }
}

/// Extract one or more consecutive *leading* `open … close` regions.
///
/// Only matches when the trimmed content starts with `open` so code blocks or
/// prose later in the message mentioning `<think>` literally are never stripped.
/// An unclosed leading tag swallows the rest of the content (truncated stream).
fn extract_tagged(content: &str, open: &str, close: &str) -> Option<Extracted> {
    let mut rest = content.trim_start();
    if !rest.starts_with(open) {
        return None;
    }

    let mut reasoning_parts: Vec<&str> = Vec::new();
    while let Some(after_open) = rest.strip_prefix(open) {
        match after_open.find(close) {
            Some(rel) => {
                let piece = after_open[..rel].trim();
                if !piece.is_empty() {
                    reasoning_parts.push(piece);
                }
                rest = after_open[rel + close.len()..].trim_start();
            }
            None => {
                let piece = after_open.trim();
                if !piece.is_empty() {
                    reasoning_parts.push(piece);
                }
                rest = "";
                break;
            }
        }
    }

    Some(Extracted {
        reasoning: Some(reasoning_parts.join("\n\n")),
        body: rest.to_string(),
        style: ReasoningStyle::InlineTags,
    })
}

/// `Thinking Process:\n…` up to a blank line or an answer marker.
fn extract_prefixed(content: &str, prefix: &str) -> Option<Extracted> {
    let trimmed = content.trim_start();
    let rest = trimmed.strip_prefix(prefix)?;
    // The prefix may be followed by its own newline: don't treat that as the
    // blank line that ends reasoning.
    let rest = rest.trim_start_matches([' ', '\t', '\r', '\n']);
    let lines: Vec<&str> = rest.lines().collect();

    let mut reasoning_lines = Vec::new();
    let mut body_lines = Vec::new();
    let mut in_reasoning = true;
    for line in lines {
        if in_reasoning {
            let is_blank = line.trim().is_empty();
            let is_answer_marker = {
                let t = line.trim_start();
                t.starts_with("Answer:")
                    || t.starts_with("Final answer:")
                    || t.starts_with("**Answer")
            };
            if is_blank || is_answer_marker {
                in_reasoning = false;
                if !is_blank {
                    body_lines.push(line);
                }
                continue;
            }
            reasoning_lines.push(line);
        } else {
            body_lines.push(line);
        }
    }

    Some(Extracted {
        reasoning: Some(reasoning_lines.join("\n").trim().to_string()),
        body: body_lines.join("\n").trim().to_string(),
        style: ReasoningStyle::ProsePrefix,
    })
}

// ── Concrete adapters ──────────────────────────────────────────────────────

pub struct QwenAdapter;

impl ReasoningAdapter for QwenAdapter {
    fn name(&self) -> &'static str {
        "qwen"
    }
    fn inline_tags(&self) -> &'static [(&'static str, &'static str)] {
        &[
            ("<think>", "</think>"),
            ("<thinking>", "</thinking>"),
            ("<|begin_of_thought|>", "<|end_of_thought|>"),
        ]
    }
    fn json_fields(&self) -> &'static [&'static str] {
        &["reasoning_content", "reasoning"]
    }
    fn prose_prefixes(&self) -> &'static [&'static str] {
        &["Thinking Process:", "Here's my thinking process:"]
    }
}

pub struct DeepSeekAdapter;

impl ReasoningAdapter for DeepSeekAdapter {
    fn name(&self) -> &'static str {
        "deepseek"
    }
    fn inline_tags(&self) -> &'static [(&'static str, &'static str)] {
        &[("<think>", "</think>"), ("<thought>", "</thought>")]
    }
    fn json_fields(&self) -> &'static [&'static str] {
        &["reasoning_content", "reasoning"]
    }
}

pub struct GenericAdapter;

impl ReasoningAdapter for GenericAdapter {
    fn name(&self) -> &'static str {
        "generic"
    }
    fn inline_tags(&self) -> &'static [(&'static str, &'static str)] {
        &[("<think>", "</think>")]
    }
    fn json_fields(&self) -> &'static [&'static str] {
        &["reasoning_content"]
    }
}

/// Resolve an adapter from configuration. Unknown names fall back to `generic`
/// instead of failing startup: losing reasoning extraction must never take the
/// gateway down.
pub fn resolve_adapter(name: &str) -> Box<dyn ReasoningAdapter> {
    match name.to_ascii_lowercase().as_str() {
        "qwen" | "qwen3" | "qwen4" => Box::new(QwenAdapter),
        "deepseek" | "deepseek-r1" | "r1" => Box::new(DeepSeekAdapter),
        _ => Box::new(GenericAdapter),
    }
}

/// Collapse reasoning to a bounded, single-paragraph digest.
pub fn collapse_reasoning(reasoning: &str, max_chars: usize) -> String {
    let mut flat = String::with_capacity(reasoning.len());
    let mut prev_space = false;
    for c in reasoning.chars() {
        if c.is_whitespace() {
            if !prev_space {
                flat.push(' ');
            }
            prev_space = true;
        } else {
            flat.push(c);
            prev_space = false;
        }
    }
    let flat = flat.trim();
    if flat.len() <= max_chars {
        return flat.to_string();
    }
    let mut cut = max_chars;
    while cut > 0 && !flat.is_char_boundary(cut) {
        cut -= 1;
    }
    // Prefer ending at a sentence boundary inside the budget.
    if let Some(dot) = flat[..cut].rfind(". ") {
        if dot > max_chars / 2 {
            return format!("{}…", flat[..=dot].trim_end_matches(' '));
        }
    }
    format!("{}…", flat[..cut].trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_inline_tag_roundtrip() {
        let a = QwenAdapter;
        let got =
            a.extract("<thinking>Thinking about 5 + 7\n okay</thinking>\n\nThe answer is 12.");
        assert_eq!(got.style, ReasoningStyle::InlineTags);
        assert_eq!(
            got.reasoning.as_deref(),
            Some("Thinking about 5 + 7\n okay")
        );
        assert_eq!(got.body, "The answer is 12.");
    }

    #[test]
    fn qwen_think_tag_extracts_reasoning_and_preserves_code() {
        let a = QwenAdapter;
        let got = a.extract("<think>step 1\nstep 2</think>\n\nfn main() {}");
        assert_eq!(got.style, ReasoningStyle::InlineTags);
        assert_eq!(got.reasoning.as_deref(), Some("step 1\nstep 2"));
        assert_eq!(got.body, "fn main() {}");
    }

    #[test]
    fn unclosed_leading_think_swallows_rest() {
        let a = QwenAdapter;
        let got = a.extract("before </think>after");
        assert!(got.reasoning.is_none());

        let got = a.extract("<think>partial chain of thought...");
        assert_eq!(got.style, ReasoningStyle::InlineTags);
        assert_eq!(
            got.reasoning.as_deref(),
            Some("partial chain of thought...")
        );
        assert_eq!(got.body, "");
    }

    #[test]
    fn consecutive_leading_think_tags_are_extracted_together() {
        let a = QwenAdapter;
        let got = a.extract("<think>r1</think>\n<think>r2</think>\nvisible answer");
        assert_eq!(got.reasoning.as_deref(), Some("r1\n\nr2"));
        assert_eq!(got.body, "visible answer");
    }

    #[test]
    fn inline_think_literal_in_code_is_not_stripped() {
        let a = QwenAdapter;
        let code = "let tag = \"<think>...</think>\";\nfn ok() {}";
        let got = a.extract(code);
        assert_eq!(got.style, ReasoningStyle::None);
        assert!(got.reasoning.is_none());
        assert_eq!(got.body, code);
    }

    #[test]
    fn leading_think_preserves_later_think_in_code_fence() {
        let a = QwenAdapter;
        let raw = "<think>thought</think>\n```rust\nlet t = \"<think></think>\";\n```";
        let got = a.extract(raw);
        assert_eq!(got.style, ReasoningStyle::InlineTags);
        assert_eq!(got.reasoning.as_deref(), Some("thought"));
        assert_eq!(got.body, "```rust\nlet t = \"<think></think>\";\n```");
    }

    #[test]
    fn no_reasoning_is_passthrough() {
        let got = QwenAdapter.extract("plain answer");
        assert_eq!(got.style, ReasoningStyle::None);
        assert_eq!(got.body, "plain answer");
    }

    #[test]
    fn json_field_is_removed_and_body_kept() {
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": "final answer",
            "reasoning_content": "step by step"
        });
        let got = QwenAdapter.extract_json(&mut msg).unwrap();
        assert_eq!(got.style, ReasoningStyle::JsonField);
        assert_eq!(got.reasoning.as_deref(), Some("step by step"));
        assert!(msg.get("reasoning_content").is_none());
        assert_eq!(msg["content"], "final answer");
    }

    #[test]
    fn json_field_with_tagged_content_strips_both() {
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": "<think>inner</think> kept",
            "reasoning_content": "field reasoning"
        });
        let got = QwenAdapter.extract_json(&mut msg).unwrap();
        assert_eq!(got.reasoning.as_deref(), Some("field reasoning"));
        assert_eq!(msg["content"], "kept");
    }

    #[test]
    fn json_without_reasoning_returns_none() {
        let mut msg = serde_json::json!({"role":"assistant","content":"plain"});
        assert!(QwenAdapter.extract_json(&mut msg).is_none());
    }

    #[test]
    fn prose_prefix_extracts_until_blank_line() {
        let a = QwenAdapter;
        let raw = "Thinking Process:\nstep 1\nstep 2\n\nAnswer: 42";
        let got = a.extract(raw);
        assert_eq!(got.style, ReasoningStyle::ProsePrefix);
        assert_eq!(got.reasoning.as_deref(), Some("step 1\nstep 2"));
        assert!(got.body.contains("Answer: 42"));
    }

    #[test]
    fn registry_is_config_driven_and_safe() {
        assert_eq!(resolve_adapter("qwen").name(), "qwen");
        assert_eq!(resolve_adapter("DeepSeek-R1").name(), "deepseek");
        assert_eq!(resolve_adapter("nope").name(), "generic");
    }

    #[test]
    fn collapse_bounds_and_prefers_sentence() {
        let text = "one. two. three. four. five. six. seven. eight. nine. ten.";
        let out = collapse_reasoning(text, 20);
        assert!(out.len() <= 21);
        assert!(out.ends_with('…'));
        let flat = collapse_reasoning("a\n\n  b\tc", 100);
        assert_eq!(flat, "a b c");
    }
}
