//! Native Anthropic Messages API (`/v1/messages` and `/v1/messages/count_tokens`)
//! protocol translator for Layer 1.
//!
//! Translates Anthropic Messages requests into OpenAI Chat Completions, runs the
//! unified Layer 1 pipeline (`ReFold` + `EpochPolicy` + `d_AST` + `Blackboard` +
//! `length_rescue` + `loop_break` + session persistence), and translates both
//! non-streaming JSON and streaming SSE responses back to Anthropic format.

use axum::body::Body;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::config::ThinkingToggleMode;
use crate::error::GatewayError;
use crate::proxy::server::{
    execute_chat_non_streaming, execute_chat_stream_channel, prepare_chat_request,
    resolve_request_upstream, sse_response, ExecutedChatJson, ScopedProject, ScopedUpstream,
};
use crate::proxy::thinking::apply_thinking_off_mode;
use crate::Gateway;

/// Stateful streaming splitter that separates inline `<think>...</think>` blocks
/// inside `delta.content` into `(is_thinking, text)` segments, handling partial
/// tags split across arbitrary SSE chunk boundaries.
#[derive(Debug, Default)]
pub(crate) struct ThinkTagSplitter {
    in_think: bool,
    pending: String,
}

impl ThinkTagSplitter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push(&mut self, chunk: &str) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        self.pending.push_str(chunk);

        loop {
            let tag = if self.in_think { "</think>" } else { "<think>" };
            if let Some(pos) = self.pending.find(tag) {
                if pos > 0 {
                    let seg = self.pending[..pos].to_string();
                    out.push((self.in_think, seg));
                }
                self.pending.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                continue;
            }

            // Hold back any suffix that could be a prefix of `tag`.
            let hold = trailing_tag_prefix_len(&self.pending, tag);
            let emit_len = self.pending.len().saturating_sub(hold);
            if emit_len > 0 {
                let seg = self.pending[..emit_len].to_string();
                self.pending.drain(..emit_len);
                out.push((self.in_think, seg));
            }
            break;
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<(bool, String)> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let seg = std::mem::take(&mut self.pending);
        vec![(self.in_think, seg)]
    }
}

fn trailing_tag_prefix_len(s: &str, tag: &str) -> usize {
    let max_check = s.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = s.len() - len;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return len;
        }
    }
    0
}

/// Split inline `<think>...</think>` tags from a complete non-streaming string.
pub(crate) fn split_inline_think_tags(raw: &str) -> (String, String) {
    let mut splitter = ThinkTagSplitter::new();
    let mut thinking = String::new();
    let mut visible = String::new();
    for (is_think, seg) in splitter.push(raw).into_iter().chain(splitter.finish()) {
        if is_think {
            thinking.push_str(&seg);
        } else {
            visible.push_str(&seg);
        }
    }
    (thinking, visible)
}

/// Strict OpenAI `finish_reason` -> Anthropic `stop_reason` mapping.
///
/// Invariant (`AGENTS.md` #4): `"length"` MUST map to `"max_tokens"`, never
/// `"end_turn"`. Missing/unknown finish reasons never fabricate `"end_turn"`.
pub(crate) fn map_stop_reason(finish_reason: Option<&str>, has_tool_use: bool) -> &'static str {
    match finish_reason {
        Some("length") | None => "max_tokens",
        Some("tool_calls") | Some("function_call") => "tool_use",
        Some("stop") if has_tool_use => "tool_use",
        Some("stop") => "end_turn",
        Some("content_filter") => "refusal",
        _ => "max_tokens",
    }
}

fn extract_anthropic_system(system: Option<&Value>) -> Option<String> {
    let val = system?;
    match val {
        Value::String(s) => {
            if s.is_empty() {
                None
            } else {
                Some(s.clone())
            }
        }
        Value::Array(blocks) => {
            let mut parts = Vec::new();
            for block in blocks {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        parts.push(text);
                    }
                } else if let Some(s) = block.as_str() {
                    if !s.is_empty() {
                        parts.push(s);
                    }
                }
            }
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n\n"))
            }
        }
        _ => None,
    }
}

fn flatten_tool_result_content(
    content: Option<&Value>,
    is_error: bool,
    extracted_images: &mut Vec<Value>,
) -> String {
    let raw = match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => {
            let mut parts = Vec::new();
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("image") {
                    if let Some(img) = anthropic_image_block_to_openai(block) {
                        extracted_images.push(img);
                    }
                    parts.push("[attached image]".to_string());
                } else if let Some(text) = block.get("text").and_then(Value::as_str) {
                    parts.push(text.to_string());
                } else if let Some(s) = block.as_str() {
                    parts.push(s.to_string());
                } else {
                    parts.push(block.to_string());
                }
            }
            parts.join("\n")
        }
        Some(other) => other.to_string(),
    };
    if is_error {
        if raw.is_empty() {
            "[error] tool execution failed".to_string()
        } else if raw.starts_with("[error]") {
            raw
        } else {
            format!("[error] {raw}")
        }
    } else {
        raw
    }
}

fn anthropic_image_block_to_openai(block: &Value) -> Option<Value> {
    let source = block.get("source")?;
    let source_type = source.get("type").and_then(Value::as_str).unwrap_or("");
    let url = match source_type {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            let data = source.get("data").and_then(Value::as_str)?;
            format!("data:{media_type};base64,{data}")
        }
        "url" => source.get("url").and_then(Value::as_str)?.to_string(),
        _ => return None,
    };
    Some(json!({
        "type": "image_url",
        "image_url": { "url": url }
    }))
}

/// Translate an Anthropic `/v1/messages` request body into an OpenAI Chat
/// Completions request body without mutating any tool `input_schema`.
///
/// Also extracts an optional UUID from `metadata.user_id` for session affinity.
pub fn translate_anthropic_request(
    req: &Value,
    thinking_mode: ThinkingToggleMode,
) -> Result<(Value, Option<Uuid>), GatewayError> {
    let req_obj = req
        .as_object()
        .ok_or_else(|| GatewayError::bad_request("request body must be a JSON object"))?;

    let raw_messages = req_obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| GatewayError::bad_request("messages must be an array"))?;

    let session_uuid = req_obj
        .get("metadata")
        .and_then(|m| m.get("user_id"))
        .and_then(Value::as_str)
        .and_then(|s| Uuid::parse_str(s.trim()).ok());

    let mut out_messages: Vec<Value> = Vec::new();
    if let Some(sys) = extract_anthropic_system(req_obj.get("system")) {
        out_messages.push(json!({
            "role": "system",
            "content": sys,
        }));
    }

    for msg in raw_messages {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .trim();
        let content = msg.get("content");

        match role {
            "assistant" => {
                match content {
                    Some(Value::String(s)) => {
                        out_messages.push(json!({
                            "role": "assistant",
                            "content": s,
                        }));
                    }
                    Some(Value::Array(blocks)) => {
                        let mut text_parts: Vec<String> = Vec::new();
                        let mut reasoning_parts: Vec<String> = Vec::new();
                        let mut tool_calls: Vec<Value> = Vec::new();

                        for block in blocks {
                            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                            match btype {
                                "thinking" => {
                                    if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                                        if !t.is_empty() {
                                            reasoning_parts.push(t.to_string());
                                        }
                                    }
                                }
                                "redacted_thinking" => {
                                    // Tolerated silently without injecting garbage into content.
                                }
                                "text" => {
                                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                                        text_parts.push(t.to_string());
                                    }
                                }
                                "tool_use" => {
                                    let id = block
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .map(str::to_string)
                                        .unwrap_or_else(|| format!("call_{}", tool_calls.len()));
                                    let name = block
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let input =
                                        block.get("input").cloned().unwrap_or_else(|| json!({}));
                                    let args = serde_json::to_string(&input)
                                        .unwrap_or_else(|_| "{}".to_string());
                                    tool_calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": args,
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }

                        // Always emit a valid string `content` ("" if no text)
                        // for strict Jinja templates (Qwen4/Qwen3.8).
                        let mut assistant_obj = Map::new();
                        assistant_obj.insert("role".to_string(), json!("assistant"));
                        assistant_obj.insert("content".to_string(), json!(text_parts.join("")));
                        if !reasoning_parts.is_empty() {
                            assistant_obj.insert(
                                "reasoning_content".to_string(),
                                json!(reasoning_parts.join("\n")),
                            );
                        }
                        if !tool_calls.is_empty() {
                            assistant_obj
                                .insert("tool_calls".to_string(), Value::Array(tool_calls));
                        }
                        out_messages.push(Value::Object(assistant_obj));
                    }
                    _ => {
                        out_messages.push(json!({
                            "role": "assistant",
                            "content": "",
                        }));
                    }
                }
            }
            "user" => {
                match content {
                    Some(Value::String(s)) => {
                        out_messages.push(json!({
                            "role": "user",
                            "content": s,
                        }));
                    }
                    Some(Value::Array(blocks)) => {
                        let mut tool_msgs: Vec<Value> = Vec::new();
                        let mut user_parts: Vec<Value> = Vec::new();
                        let mut all_text = true;
                        let mut text_accum: Vec<String> = Vec::new();

                        for block in blocks {
                            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                            match btype {
                                "tool_result" => {
                                    let tool_use_id = block
                                        .get("tool_use_id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let is_error = block
                                        .get("is_error")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false);
                                    let mut tool_images = Vec::new();
                                    let result_text = flatten_tool_result_content(
                                        block.get("content"),
                                        is_error,
                                        &mut tool_images,
                                    );
                                    if !tool_images.is_empty() {
                                        all_text = false;
                                        user_parts.extend(tool_images);
                                    }
                                    tool_msgs.push(json!({
                                        "role": "tool",
                                        "tool_call_id": tool_use_id,
                                        "content": result_text,
                                    }));
                                }
                                "text" => {
                                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                                        text_accum.push(t.to_string());
                                        user_parts.push(json!({
                                            "type": "text",
                                            "text": t,
                                        }));
                                    }
                                }
                                "image" => {
                                    if let Some(img) = anthropic_image_block_to_openai(block) {
                                        all_text = false;
                                        user_parts.push(img);
                                    }
                                }
                                _ => {}
                            }
                        }

                        // Emit all `role: "tool"` messages IMMEDIATELY after
                        // the preceding `assistant(tool_calls)` message.
                        out_messages.extend(tool_msgs);

                        if !user_parts.is_empty() {
                            if all_text {
                                out_messages.push(json!({
                                    "role": "user",
                                    "content": text_accum.join("\n"),
                                }));
                            } else {
                                out_messages.push(json!({
                                    "role": "user",
                                    "content": user_parts,
                                }));
                            }
                        }
                    }
                    _ => {
                        out_messages.push(json!({
                            "role": "user",
                            "content": "",
                        }));
                    }
                }
            }
            "system" | "developer" => {
                if let Some(s) = extract_anthropic_system(content) {
                    out_messages.push(json!({
                        "role": "system",
                        "content": s,
                    }));
                }
            }
            other => {
                out_messages.push(json!({
                    "role": other,
                    "content": content.cloned().unwrap_or_else(|| json!("")),
                }));
            }
        }
    }

    let mut chat_body = Map::new();
    if let Some(model) = req_obj.get("model") {
        chat_body.insert("model".to_string(), model.clone());
    }
    chat_body.insert("messages".to_string(), Value::Array(out_messages));

    let stream = req_obj
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    chat_body.insert("stream".to_string(), json!(stream));
    if stream {
        chat_body.insert(
            "stream_options".to_string(),
            json!({ "include_usage": true }),
        );
    }

    if let Some(max_tokens) = req_obj.get("max_tokens") {
        chat_body.insert("max_tokens".to_string(), max_tokens.clone());
    }
    if let Some(temp) = req_obj.get("temperature") {
        chat_body.insert("temperature".to_string(), temp.clone());
    }
    if let Some(top_p) = req_obj.get("top_p") {
        chat_body.insert("top_p".to_string(), top_p.clone());
    }
    if let Some(stop_seqs) = req_obj.get("stop_sequences") {
        chat_body.insert("stop".to_string(), stop_seqs.clone());
    }

    // Tools: preserve `input_schema` untouched (`AGENTS.md` #4).
    if let Some(tools) = req_obj.get("tools").and_then(Value::as_array) {
        let mut oai_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            if let Some(name) = tool.get("name").and_then(Value::as_str) {
                let mut func = Map::new();
                func.insert("name".to_string(), json!(name));
                if let Some(desc) = tool.get("description") {
                    func.insert("description".to_string(), desc.clone());
                }
                if let Some(schema) = tool.get("input_schema") {
                    func.insert("parameters".to_string(), schema.clone());
                }
                oai_tools.push(json!({
                    "type": "function",
                    "function": Value::Object(func),
                }));
            } else {
                oai_tools.push(tool.clone());
            }
        }
        if !oai_tools.is_empty() {
            chat_body.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }

    // Tool choice + disable_parallel_tool_use
    if let Some(tc) = req_obj.get("tool_choice").and_then(Value::as_object) {
        if tc.get("disable_parallel_tool_use").and_then(Value::as_bool) == Some(true) {
            chat_body.insert("parallel_tool_calls".to_string(), json!(false));
        }
        match tc.get("type").and_then(Value::as_str) {
            Some("auto") => {
                chat_body.insert("tool_choice".to_string(), json!("auto"));
            }
            Some("any") => {
                chat_body.insert("tool_choice".to_string(), json!("required"));
            }
            Some("none") => {
                chat_body.insert("tool_choice".to_string(), json!("none"));
            }
            Some("tool") => {
                if let Some(name) = tc.get("name").and_then(Value::as_str) {
                    chat_body.insert(
                        "tool_choice".to_string(),
                        json!({
                            "type": "function",
                            "function": { "name": name }
                        }),
                    );
                }
            }
            _ => {}
        }
    }

    let mut body_val = Value::Object(chat_body);

    // Thinking toggle
    if let Some(thinking) = req_obj.get("thinking").and_then(Value::as_object) {
        if thinking.get("type").and_then(Value::as_str) == Some("disabled") {
            apply_thinking_off_mode(thinking_mode, &mut body_val);
        }
    }

    Ok((body_val, session_uuid))
}

/// Translate a non-streaming OpenAI Chat Completions response into an Anthropic
/// Messages response object (`type: "message"`).
pub(crate) fn translate_openai_to_anthropic_json(executed: &ExecutedChatJson) -> Value {
    let value = &executed.value;
    let choice = value.pointer("/choices/0");
    let message = choice.and_then(|c| c.get("message"));
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str);

    let raw_content = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let explicit_reasoning = message
        .and_then(|m| {
            m.get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");

    let (inline_think, visible_text) = split_inline_think_tags(raw_content);
    let combined_reasoning = if !explicit_reasoning.is_empty() {
        explicit_reasoning.to_string()
    } else if !inline_think.is_empty() {
        inline_think
    } else {
        executed.reasoning.clone().unwrap_or_default()
    };

    let mut content_blocks: Vec<Value> = Vec::new();
    if !combined_reasoning.is_empty() {
        content_blocks.push(json!({
            "type": "thinking",
            "thinking": combined_reasoning,
            "signature": "sfoltire-thinking",
        }));
    }

    let tool_calls = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array);
    let has_tool_use = tool_calls.is_some_and(|a| !a.is_empty());

    if !visible_text.is_empty() || (content_blocks.is_empty() && !has_tool_use) {
        content_blocks.push(json!({
            "type": "text",
            "text": visible_text,
        }));
    }

    if let Some(calls) = tool_calls {
        for (idx, tc) in calls.iter().enumerate() {
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("toolu_{idx}"));
            let name = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let raw_args = match tc.pointer("/function/arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) if !other.is_null() => other.to_string(),
                _ => "{}".to_string(),
            };
            let input_obj = match serde_json::from_str::<Value>(&raw_args) {
                Ok(Value::Object(map)) => Value::Object(map),
                _ => json!({ "_raw": raw_args }),
            };
            content_blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input_obj,
            }));
        }
    }

    let stop_reason = map_stop_reason(finish_reason, has_tool_use);

    let prompt_tokens = executed.usage.prompt_tokens.unwrap_or(0).max(0) as u64;
    let cached_tokens = executed.usage.cached_tokens.unwrap_or(0).max(0) as u64;
    let output_tokens = executed.usage.completion_tokens.unwrap_or(0).max(0) as u64;
    let input_tokens = prompt_tokens.saturating_sub(cached_tokens);

    let msg_id = value
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.starts_with("msg_") {
                s.to_string()
            } else {
                format!("msg_{s}")
            }
        })
        .unwrap_or_else(|| format!("msg_{}", Uuid::new_v4().simple()));

    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": executed.served_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached_tokens,
            "output_tokens": output_tokens,
        }
    })
}

fn format_anthropic_sse(event: &str, data: &Value) -> bytes::Bytes {
    bytes::Bytes::from(format!("event: {event}\ndata: {data}\n\n"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveAnthropicBlock {
    Thinking(usize),
    Text(usize),
    ToolUse { block_idx: usize, tool_idx: usize },
}

/// Pure stateful translator from OpenAI SSE frames to Anthropic SSE events.
pub(crate) struct AnthropicSseTranslator {
    msg_id: String,
    model: String,
    started: bool,
    errored: bool,
    finished: bool,
    active: Option<ActiveAnthropicBlock>,
    next_block_index: usize,
    saw_tool_use: bool,
    finish_reason: Option<String>,
    prompt_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    splitter: ThinkTagSplitter,
    line_buf: Vec<u8>,
}

impl AnthropicSseTranslator {
    pub(crate) fn new(model: String) -> Self {
        Self {
            msg_id: format!("msg_{}", Uuid::new_v4().simple()),
            model,
            started: false,
            errored: false,
            finished: false,
            active: None,
            next_block_index: 0,
            saw_tool_use: false,
            finish_reason: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: 0,
            splitter: ThinkTagSplitter::new(),
            line_buf: Vec::new(),
        }
    }

    fn ensure_started(&mut self, out: &mut Vec<bytes::Bytes>) {
        if self.started {
            return;
        }
        self.started = true;
        out.push(format_anthropic_sse(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 0,
                    }
                }
            }),
        ));
    }

    fn close_active(&mut self, out: &mut Vec<bytes::Bytes>) {
        let Some(active) = self.active.take() else {
            return;
        };
        match active {
            ActiveAnthropicBlock::Thinking(idx) => {
                out.push(format_anthropic_sse(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "signature_delta",
                            "signature": "sfoltire-thinking",
                        }
                    }),
                ));
                out.push(format_anthropic_sse(
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": idx,
                    }),
                ));
            }
            ActiveAnthropicBlock::Text(idx)
            | ActiveAnthropicBlock::ToolUse { block_idx: idx, .. } => {
                out.push(format_anthropic_sse(
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": idx,
                    }),
                ));
            }
        }
    }

    fn emit_thinking(&mut self, text: &str, out: &mut Vec<bytes::Bytes>) {
        if text.is_empty() {
            return;
        }
        self.ensure_started(out);
        let idx = match self.active {
            Some(ActiveAnthropicBlock::Thinking(i)) => i,
            _ => {
                self.close_active(out);
                let i = self.next_block_index;
                self.next_block_index += 1;
                self.active = Some(ActiveAnthropicBlock::Thinking(i));
                out.push(format_anthropic_sse(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {
                            "type": "thinking",
                            "thinking": "",
                        }
                    }),
                ));
                i
            }
        };
        out.push(format_anthropic_sse(
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": text,
                }
            }),
        ));
    }

    fn emit_text(&mut self, text: &str, out: &mut Vec<bytes::Bytes>) {
        if text.is_empty() {
            return;
        }
        self.ensure_started(out);
        let idx = match self.active {
            Some(ActiveAnthropicBlock::Text(i)) => i,
            _ => {
                self.close_active(out);
                let i = self.next_block_index;
                self.next_block_index += 1;
                self.active = Some(ActiveAnthropicBlock::Text(i));
                out.push(format_anthropic_sse(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {
                            "type": "text",
                            "text": "",
                        }
                    }),
                ));
                i
            }
        };
        out.push(format_anthropic_sse(
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "text_delta",
                    "text": text,
                }
            }),
        ));
    }

    fn emit_tool_call_delta(&mut self, tc: &Value, out: &mut Vec<bytes::Bytes>) {
        self.ensure_started(out);
        self.saw_tool_use = true;
        let tool_idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
        let id_opt = tc
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let name_opt = tc
            .pointer("/function/name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let args_opt = tc
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());

        let block_idx = match self.active {
            Some(ActiveAnthropicBlock::ToolUse {
                block_idx,
                tool_idx: cur,
            }) if cur == tool_idx => block_idx,
            _ => {
                self.close_active(out);
                let i = self.next_block_index;
                self.next_block_index += 1;
                self.active = Some(ActiveAnthropicBlock::ToolUse {
                    block_idx: i,
                    tool_idx,
                });
                let id = id_opt
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("toolu_{tool_idx}"));
                let name = name_opt.unwrap_or("");
                out.push(format_anthropic_sse(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {},
                        }
                    }),
                ));
                i
            }
        };

        if let Some(partial) = args_opt {
            out.push(format_anthropic_sse(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": partial,
                    }
                }),
            ));
        }
    }

    pub(crate) fn feed(&mut self, bytes: &[u8]) -> Vec<bytes::Bytes> {
        if self.errored || self.finished {
            return Vec::new();
        }
        self.line_buf.extend_from_slice(bytes);
        let mut out = Vec::new();

        while let Some(pos) = self.line_buf.iter().position(|&b| b == b'\n') {
            let raw_line: Vec<u8> = self.line_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&raw_line);
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with(':') {
                out.push(bytes::Bytes::from_static(b": ping\n\n"));
                continue;
            }
            let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if payload == "[DONE]" {
                self.finalize(&mut out);
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
                continue;
            };

            // Upstream error event -> Anthropic `event: error`, never `end_turn`.
            if let Some(err) = chunk.get("error").filter(|v| !v.is_null()) {
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream error");
                self.errored = true;
                out.push(format_anthropic_sse(
                    "error",
                    &json!({
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": msg,
                        }
                    }),
                ));
                break;
            }

            if !self.started {
                if let Some(m) = chunk
                    .get("model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.model = m.to_string();
                }
                if let Some(id) = chunk
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.msg_id = if id.starts_with("msg_") {
                        id.to_string()
                    } else {
                        format!("msg_{id}")
                    };
                }
            }

            if let Some(usage) = chunk.get("usage") {
                if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                    self.prompt_tokens = p;
                }
                if let Some(c) = usage.get("completion_tokens").and_then(Value::as_u64) {
                    self.output_tokens = c;
                }
                if let Some(cached) = usage
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .and_then(Value::as_u64)
                    .or_else(|| usage.get("cache_read_input_tokens").and_then(Value::as_u64))
                {
                    self.cached_tokens = cached;
                }
            }

            if let Some(choice) = chunk.pointer("/choices/0") {
                if let Some(delta) = choice.get("delta") {
                    if let Some(rc) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        self.emit_thinking(rc, &mut out);
                    }
                    if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        for (is_think, seg) in self.splitter.push(content) {
                            if is_think {
                                self.emit_thinking(&seg, &mut out);
                            } else {
                                self.emit_text(&seg, &mut out);
                            }
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        // Flush any buffered think tag text before starting tool_use.
                        for (is_think, seg) in self.splitter.finish() {
                            if is_think {
                                self.emit_thinking(&seg, &mut out);
                            } else {
                                self.emit_text(&seg, &mut out);
                            }
                        }
                        for tc in tcs {
                            self.emit_tool_call_delta(tc, &mut out);
                        }
                    }
                }
                if let Some(fr) = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.finish_reason = Some(fr.to_string());
                }
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<bytes::Bytes> {
        let mut out = Vec::new();
        if !self.errored && !self.finished && !self.line_buf.is_empty() {
            out.extend(self.feed(b"\n"));
        }
        if !self.errored && !self.finished {
            self.finalize(&mut out);
        }
        out
    }

    fn finalize(&mut self, out: &mut Vec<bytes::Bytes>) {
        if self.errored || self.finished {
            return;
        }
        self.finished = true;
        for (is_think, seg) in self.splitter.finish() {
            if is_think {
                self.emit_thinking(&seg, out);
            } else {
                self.emit_text(&seg, out);
            }
        }
        self.ensure_started(out);
        self.close_active(out);

        let stop_reason = map_stop_reason(self.finish_reason.as_deref(), self.saw_tool_use);
        let input_tokens = self.prompt_tokens.saturating_sub(self.cached_tokens);
        out.push(format_anthropic_sse(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": Value::Null,
                },
                "usage": {
                    "input_tokens": input_tokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": self.cached_tokens,
                    "output_tokens": self.output_tokens,
                }
            }),
        ));
        out.push(format_anthropic_sse(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
    }
}

/// `POST /v1/messages` (also reachable under `/p/<slug>/v1/messages`,
/// `/u/<alias>/v1/messages`, and composable combinations).
pub async fn messages(
    State(gw): State<Gateway>,
    headers: HeaderMap,
    scoped: Option<Extension<ScopedProject>>,
    scoped_upstream: Option<Extension<ScopedUpstream>>,
    Json(req): Json<Value>,
) -> Result<Response, GatewayError> {
    let resolved_upstream = resolve_request_upstream(&gw, &headers, scoped_upstream.as_ref())?;
    let (chat_body, session_uuid) =
        translate_anthropic_request(&req, resolved_upstream.thinking_mode)?;
    let prepared = prepare_chat_request(
        &gw,
        &headers,
        scoped.as_ref(),
        resolved_upstream,
        chat_body,
        session_uuid,
    )
    .await?;

    if prepared.stream {
        let fallback_model = prepared.model.clone();
        let (_ct, mut oai_rx) = execute_chat_stream_channel(gw, prepared).await?;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);
        tokio::spawn(async move {
            let mut translator = AnthropicSseTranslator::new(fallback_model);
            while let Some(chunk) = oai_rx.recv().await {
                for ev in translator.feed(&chunk) {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
            }
            for ev in translator.finish() {
                if tx.send(ev).await.is_err() {
                    return;
                }
            }
        });
        let body = Body::from_stream(
            futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx)).map(Ok::<_, std::io::Error>),
        );
        return sse_response("text/event-stream; charset=utf-8".to_string(), body);
    }

    let executed = execute_chat_non_streaming(&gw, prepared).await?;
    Ok(Json(translate_openai_to_anthropic_json(&executed)).into_response())
}

/// `POST /v1/messages/count_tokens` — deterministic offline token estimate.
pub async fn count_tokens(
    State(gw): State<Gateway>,
    headers: HeaderMap,
    scoped_upstream: Option<Extension<ScopedUpstream>>,
    Json(req): Json<Value>,
) -> Result<Response, GatewayError> {
    let resolved_upstream = resolve_request_upstream(&gw, &headers, scoped_upstream.as_ref())?;
    let (chat_body, _) = translate_anthropic_request(&req, resolved_upstream.thinking_mode)?;
    let msg_chars = chat_body
        .get("messages")
        .and_then(Value::as_array)
        .map(|m| crate::service::estimate_messages_prompt_chars(m))
        .unwrap_or(0);
    let tool_chars = chat_body
        .get("tools")
        .map(|t| serde_json::to_string(t).map(|s| s.len()).unwrap_or(0))
        .unwrap_or(0);
    let estimated = (msg_chars + tool_chars) / 3;
    Ok(Json(json!({ "input_tokens": estimated })).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::UsageReport;

    #[test]
    fn translates_system_tools_tool_choice_and_mixed_tool_results_in_strict_jinja_order() {
        let schema = json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "limit": { "type": "integer", "minimum": 1 }
            },
            "required": ["path"],
            "additionalProperties": false
        });
        let req = json!({
            "model": "claude-sonnet-4",
            "max_tokens": 1024,
            "system": [
                {"type": "text", "text": "System line 1."},
                {"type": "text", "text": "System line 2."}
            ],
            "thinking": { "type": "disabled" },
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": schema
            }],
            "tool_choice": {
                "type": "any",
                "disable_parallel_tool_use": true
            },
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Let me inspect."},
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.rs"}},
                        {"type": "tool_use", "id": "toolu_2", "name": "read_file", "input": {"path": "b.rs"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Now summarize both files."},
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "contents of a"},
                        {"type": "tool_result", "tool_use_id": "toolu_2", "content": [{"type": "text", "text": "contents of b"}]}
                    ]
                }
            ]
        });

        let (oai, _) = translate_anthropic_request(&req, ThinkingToggleMode::Tabby).unwrap();
        assert_eq!(oai["enable_thinking"], false);
        assert_eq!(oai["tool_choice"], "required");
        assert_eq!(oai["parallel_tool_calls"], false);
        assert_eq!(oai["tools"][0]["function"]["parameters"], schema);

        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "System line 1.\n\nSystem line 2.");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"], "");
        assert_eq!(msgs[1]["reasoning_content"], "Let me inspect.");
        assert_eq!(msgs[1]["tool_calls"].as_array().unwrap().len(), 2);
        // Both tool_results MUST immediately follow assistant(tool_calls) before user text!
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "toolu_1");
        assert_eq!(msgs[2]["content"], "contents of a");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "toolu_2");
        assert_eq!(msgs[3]["content"], "contents of b");
        assert_eq!(msgs[4]["role"], "user");
        assert_eq!(msgs[4]["content"], "Now summarize both files.");
    }

    #[test]
    fn maps_cached_usage_and_length_truncation_strictly() {
        let executed = ExecutedChatJson {
            value: json!({
                "id": "chatcmpl-123",
                "model": "qwen4",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "deep thought",
                        "content": "partial answer",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": "{\"path\":\"src/lib.rs"
                            }
                        }]
                    },
                    "finish_reason": "length"
                }]
            }),
            served_model: "qwen4".to_string(),
            reasoning: Some("deep thought".to_string()),
            usage: UsageReport {
                prompt_tokens: Some(1000),
                cached_tokens: Some(800),
                completion_tokens: Some(120),
                ..UsageReport::default()
            },
        };

        let resp = translate_openai_to_anthropic_json(&executed);
        assert_eq!(resp["type"], "message");
        assert_eq!(resp["stop_reason"], "max_tokens");
        assert_eq!(resp["usage"]["input_tokens"], 200);
        assert_eq!(resp["usage"]["cache_read_input_tokens"], 800);
        assert_eq!(resp["usage"]["cache_creation_input_tokens"], 0);
        assert_eq!(resp["usage"]["output_tokens"], 120);
        assert_eq!(resp["content"][0]["type"], "thinking");
        assert_eq!(resp["content"][0]["signature"], "sfoltire-thinking");
        assert_eq!(resp["content"][1]["type"], "text");
        assert_eq!(resp["content"][2]["type"], "tool_use");
        assert_eq!(
            resp["content"][2]["input"]["_raw"],
            "{\"path\":\"src/lib.rs"
        );
    }

    #[test]
    fn streaming_splits_inline_think_tags_and_preserves_length_stop_reason() {
        let mut tr = AnthropicSseTranslator::new("qwen4".to_string());
        let wire = concat!(
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"choices\":[{\"delta\":{\"content\":\"nk>plan</thi\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"choices\":[{\"delta\":{\"content\":\"nk>hello\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":400}}}\n\n",
            "data: [DONE]\n\n"
        );
        let mut all = tr.feed(wire.as_bytes());
        all.extend(tr.finish());
        let joined: String = all
            .into_iter()
            .map(|b| String::from_utf8(b.to_vec()).unwrap())
            .collect();
        assert!(joined.contains("event: message_start"));
        assert!(joined.contains("\"thinking\":\"plan\""));
        assert!(joined.contains("\"type\":\"thinking_delta\""));
        assert!(joined.contains("\"signature\":\"sfoltire-thinking\""));
        assert!(joined.contains("\"type\":\"signature_delta\""));
        assert!(joined.contains("\"text\":\"hello\""));
        assert!(joined.contains("\"type\":\"text_delta\""));
        assert!(joined.contains("\"stop_reason\":\"max_tokens\""));
        assert!(!joined.contains("\"stop_reason\":\"end_turn\""));
        assert!(joined.contains("\"input_tokens\":100"));
        assert!(joined.contains("\"cache_read_input_tokens\":400"));
        assert!(joined.contains("event: message_stop"));
    }

    #[test]
    fn streaming_upstream_error_emits_anthropic_error_never_end_turn() {
        let mut tr = AnthropicSseTranslator::new("qwen4".to_string());
        let wire = "data: {\"error\":{\"message\":\"upstream boom\"}}\n\ndata: [DONE]\n\n";
        let mut all = tr.feed(wire.as_bytes());
        all.extend(tr.finish());
        let joined: String = all
            .into_iter()
            .map(|b| String::from_utf8(b.to_vec()).unwrap())
            .collect();
        assert!(joined.contains("event: error"));
        assert!(joined.contains("\"type\":\"api_error\""));
        assert!(joined.contains("upstream boom"));
        assert!(!joined.contains("end_turn"));
        assert!(!joined.contains("message_stop"));
    }

    #[test]
    fn tool_result_extracts_base64_image_into_following_user_message() {
        let fake_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let req = json!({
            "model": "claude-sonnet-4",
            "max_tokens": 256,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_img", "name": "screenshot", "input": {}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_img",
                            "content": [
                                {"type": "text", "text": "Captured viewport."},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": fake_b64
                                    }
                                }
                            ]
                        }
                    ]
                }
            ]
        });

        let (oai, _) = translate_anthropic_request(&req, ThinkingToggleMode::Tabby).unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "assistant");
        assert_eq!(msgs[1]["role"], "tool");
        assert_eq!(msgs[1]["tool_call_id"], "toolu_img");
        let tool_text = msgs[1]["content"].as_str().unwrap();
        assert!(tool_text.contains("Captured viewport."));
        assert!(tool_text.contains("[attached image]"));
        assert!(!tool_text.contains(fake_b64));
        assert!(!tool_text.contains("\"base64\""));

        assert_eq!(msgs[2]["role"], "user");
        let parts = msgs[2]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(
            parts[0]["image_url"]["url"],
            format!("data:image/png;base64,{fake_b64}")
        );
    }
}
