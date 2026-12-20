//! Native OpenAI Responses API (`/v1/responses`) protocol translator for Layer 1.
//!
//! Enables Codex CLI and other Responses-native clients to connect directly to
//! `sfoltire` (including `/p/<slug>/v1/responses`, `/u/<alias>/v1/responses`, and
//! composable combinations) while routing through the unified Layer 1 pipeline
//! (`ReFold` + `EpochPolicy` + `d_AST` + `Blackboard` + `length_rescue` +
//! `loop_break` + session persistence).

use std::time::{SystemTime, UNIX_EPOCH};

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
use crate::proxy::anthropic::{split_inline_think_tags, ThinkTagSplitter};
use crate::proxy::server::{
    execute_chat_non_streaming, execute_chat_stream_channel, explicit_route_project,
    prepare_chat_request, resolve_request_upstream, sse_response, ExecutedChatJson, ScopedProject,
    ScopedUpstream,
};
use crate::proxy::thinking::apply_thinking_off_mode;
use crate::service::ResponsesLruCache;
use crate::Gateway;

const MAX_RESPONSES_LRU_ENTRIES: usize = 256;

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn cache_get(
    cache: &ResponsesLruCache,
    project: &str,
    upstream_alias: &str,
    response_id: &str,
    allow_any_project: bool,
) -> Option<Vec<Value>> {
    let mut guard = cache.lock().ok()?;
    let idx = guard
        .iter()
        .position(|((p, u, r), _)| p == project && u == upstream_alias && r == response_id)
        .or_else(|| {
            if allow_any_project {
                guard
                    .iter()
                    .position(|((_, u, r), _)| u == upstream_alias && r == response_id)
            } else {
                None
            }
        })?;
    let entry = guard.remove(idx)?;
    let msgs = entry.1.clone();
    guard.push_back(entry);
    Some(msgs)
}

fn cache_put(
    cache: &ResponsesLruCache,
    project: &str,
    upstream_alias: &str,
    response_id: &str,
    messages: Vec<Value>,
) {
    let Ok(mut guard) = cache.lock() else {
        return;
    };
    let key = (
        project.to_string(),
        upstream_alias.to_string(),
        response_id.to_string(),
    );
    if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
        guard.remove(pos);
    }
    guard.push_back((key, messages));
    while guard.len() > MAX_RESPONSES_LRU_ENTRIES {
        guard.pop_front();
    }
}

#[derive(Default)]
struct PendingAssistant {
    text_parts: Vec<String>,
    reasoning_parts: Vec<String>,
    tool_calls: Vec<Value>,
}

impl PendingAssistant {
    fn into_message(self) -> Value {
        let mut obj = Map::new();
        obj.insert("role".to_string(), json!("assistant"));
        obj.insert("content".to_string(), json!(self.text_parts.join("")));
        if !self.reasoning_parts.is_empty() {
            obj.insert(
                "reasoning_content".to_string(),
                json!(self.reasoning_parts.join("\n")),
            );
        }
        if !self.tool_calls.is_empty() {
            obj.insert("tool_calls".to_string(), Value::Array(self.tool_calls));
        }
        Value::Object(obj)
    }
}

fn flush_pending_assistant(pending: &mut Option<PendingAssistant>, out: &mut Vec<Value>) {
    if let Some(pa) = pending.take() {
        out.push(pa.into_message());
    }
}

fn extract_reasoning_summary(item: &Value) -> Option<String> {
    if let Some(summary) = item.get("summary").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for s in summary {
            if let Some(t) = s.get("text").and_then(Value::as_str) {
                if !t.is_empty() {
                    parts.push(t);
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    if let Some(t) = item
        .get("text")
        .or_else(|| item.get("content"))
        .and_then(Value::as_str)
    {
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

fn normalize_content_parts(content: Option<&Value>) -> (Value, Option<String>) {
    match content {
        None | Some(Value::Null) => (json!(""), Some(String::new())),
        Some(Value::String(s)) => (json!(s), Some(s.clone())),
        Some(Value::Array(parts)) => {
            let mut oai_parts = Vec::new();
            let mut text_accum = Vec::new();
            let mut all_text = true;

            for part in parts {
                if let Some(s) = part.as_str() {
                    text_accum.push(s.to_string());
                    oai_parts.push(json!({ "type": "text", "text": s }));
                    continue;
                }
                let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "input_text" | "output_text" | "text" => {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            text_accum.push(t.to_string());
                            oai_parts.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    "input_image" => {
                        let url = part
                            .get("image_url")
                            .and_then(|v| {
                                v.as_str().or_else(|| v.get("url").and_then(Value::as_str))
                            })
                            .or_else(|| part.get("url").and_then(Value::as_str));
                        if let Some(u) = url {
                            all_text = false;
                            oai_parts.push(json!({
                                "type": "image_url",
                                "image_url": { "url": u }
                            }));
                        }
                    }
                    "image_url" => {
                        all_text = false;
                        oai_parts.push(part.clone());
                    }
                    _ => {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            text_accum.push(t.to_string());
                            oai_parts.push(json!({ "type": "text", "text": t }));
                        }
                    }
                }
            }

            if all_text {
                let joined = text_accum.join("\n");
                (json!(joined), Some(joined))
            } else {
                (Value::Array(oai_parts), None)
            }
        }
        Some(other) => {
            let s = other.to_string();
            (json!(s), Some(s))
        }
    }
}

/// Translate an OpenAI Responses `/v1/responses` request into an OpenAI Chat
/// Completions request body without mutating `tools` or `text.format` schemas.
pub fn translate_responses_request(
    req: &Value,
    thinking_mode: ThinkingToggleMode,
    prior_messages: Option<&[Value]>,
) -> Result<Value, GatewayError> {
    let req_obj = req
        .as_object()
        .ok_or_else(|| GatewayError::bad_request("request body must be a JSON object"))?;

    let mut out_messages: Vec<Value> = Vec::new();

    let instructions = req_obj
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());

    if let Some(inst) = instructions {
        out_messages.push(json!({
            "role": "system",
            "content": inst,
        }));
    }

    if let Some(prior) = prior_messages {
        for msg in prior {
            let is_sys = msg.get("role").and_then(Value::as_str) == Some("system");
            if is_sys && instructions.is_some() {
                continue;
            }
            out_messages.push(msg.clone());
        }
    }

    if let Some(input) = req_obj.get("input") {
        match input {
            Value::String(s) => {
                out_messages.push(json!({
                    "role": "user",
                    "content": s,
                }));
            }
            Value::Array(items) => {
                let mut pending_assistant: Option<PendingAssistant> = None;

                for item in items {
                    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                    match item_type {
                        "reasoning" => {
                            if let Some(summary) = extract_reasoning_summary(item) {
                                pending_assistant
                                    .get_or_insert_with(PendingAssistant::default)
                                    .reasoning_parts
                                    .push(summary);
                            }
                        }
                        "function_call" => {
                            let pa =
                                pending_assistant.get_or_insert_with(PendingAssistant::default);
                            let call_id = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("call_{}", pa.tool_calls.len()));
                            let name = item
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let arguments = match item.get("arguments") {
                                Some(Value::String(s)) => s.clone(),
                                Some(other) if !other.is_null() => other.to_string(),
                                _ => "{}".to_string(),
                            };
                            pa.tool_calls.push(json!({
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments,
                                }
                            }));
                        }
                        "function_call_output" => {
                            flush_pending_assistant(&mut pending_assistant, &mut out_messages);
                            let call_id = item
                                .get("call_id")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let output = match item.get("output") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Null) | None => String::new(),
                                Some(other) => other.to_string(),
                            };
                            out_messages.push(json!({
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": output,
                            }));
                        }
                        _ => {
                            let raw_role = item
                                .get("role")
                                .and_then(Value::as_str)
                                .unwrap_or("user")
                                .trim();
                            // Normalize `developer` -> `system` for local Jinja templates.
                            let role = if raw_role == "developer" {
                                "system"
                            } else {
                                raw_role
                            };
                            let (content_val, text_only) =
                                normalize_content_parts(item.get("content"));
                            if role == "assistant" {
                                if let Some(text) = text_only {
                                    let pa = pending_assistant
                                        .get_or_insert_with(PendingAssistant::default);
                                    if !text.is_empty() {
                                        pa.text_parts.push(text);
                                    }
                                    continue;
                                }
                            }
                            flush_pending_assistant(&mut pending_assistant, &mut out_messages);
                            out_messages.push(json!({
                                "role": role,
                                "content": content_val,
                            }));
                        }
                    }
                }
                flush_pending_assistant(&mut pending_assistant, &mut out_messages);
            }
            _ => {
                return Err(GatewayError::bad_request(
                    "input must be a string or an array of items",
                ));
            }
        }
    }

    if out_messages.is_empty() {
        return Err(GatewayError::bad_request(
            "responses request requires non-empty `input` or valid `previous_response_id`",
        ));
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

    if let Some(max_out) = req_obj
        .get("max_output_tokens")
        .or_else(|| req_obj.get("max_tokens"))
    {
        chat_body.insert("max_tokens".to_string(), max_out.clone());
    }
    if let Some(temp) = req_obj.get("temperature") {
        chat_body.insert("temperature".to_string(), temp.clone());
    }
    if let Some(top_p) = req_obj.get("top_p") {
        chat_body.insert("top_p".to_string(), top_p.clone());
    }
    if let Some(ptc) = req_obj.get("parallel_tool_calls") {
        chat_body.insert("parallel_tool_calls".to_string(), ptc.clone());
    }

    // `text.format` -> `response_format` preserving schema untouched (`AGENTS.md` #4).
    if let Some(fmt) = req.pointer("/text/format").and_then(Value::as_object) {
        match fmt.get("type").and_then(Value::as_str) {
            Some("json_object") => {
                chat_body.insert(
                    "response_format".to_string(),
                    json!({ "type": "json_object" }),
                );
            }
            Some("json_schema") => {
                if fmt.contains_key("json_schema") {
                    chat_body.insert("response_format".to_string(), Value::Object(fmt.clone()));
                } else {
                    let mut js = Map::new();
                    for key in ["name", "description", "schema", "strict"] {
                        if let Some(v) = fmt.get(key) {
                            js.insert(key.to_string(), v.clone());
                        }
                    }
                    chat_body.insert(
                        "response_format".to_string(),
                        json!({
                            "type": "json_schema",
                            "json_schema": Value::Object(js),
                        }),
                    );
                }
            }
            _ => {}
        }
    }

    // `tools`: accept both flat Responses format and nested Chat Completions format
    // without mutating `parameters` (`AGENTS.md` #4).
    if let Some(tools) = req_obj.get("tools").and_then(Value::as_array) {
        let mut oai_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            if tool.get("type").and_then(Value::as_str) == Some("function")
                && tool.get("function").is_none()
            {
                let mut func = Map::new();
                for key in ["name", "description", "parameters", "strict"] {
                    if let Some(v) = tool.get(key) {
                        func.insert(key.to_string(), v.clone());
                    }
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

    // `tool_choice`: normalize flat `{"type":"function","name":N}` to nested format.
    if let Some(tc) = req_obj.get("tool_choice") {
        if tc.get("type").and_then(Value::as_str) == Some("function")
            && tc.get("function").is_none()
        {
            if let Some(name) = tc.get("name").and_then(Value::as_str) {
                chat_body.insert(
                    "tool_choice".to_string(),
                    json!({
                        "type": "function",
                        "function": { "name": name }
                    }),
                );
            }
        } else {
            chat_body.insert("tool_choice".to_string(), tc.clone());
        }
    }

    let mut body_val = Value::Object(chat_body);

    // `reasoning.effort`
    if let Some(effort) = req
        .pointer("/reasoning/effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if effort.eq_ignore_ascii_case("none") {
            apply_thinking_off_mode(thinking_mode, &mut body_val);
        } else {
            body_val["reasoning_effort"] = json!(effort);
        }
    }

    Ok(body_val)
}

fn map_responses_status(finish_reason: Option<&str>) -> (&'static str, Value) {
    match finish_reason {
        Some("stop") | Some("tool_calls") | Some("function_call") => ("completed", Value::Null),
        Some("length") => ("incomplete", json!({ "reason": "max_output_tokens" })),
        Some("content_filter") => ("incomplete", json!({ "reason": "content_filter" })),
        _ => ("incomplete", json!({ "reason": "max_output_tokens" })),
    }
}

fn build_assistant_history_msg(
    visible_text: &str,
    reasoning: &str,
    tool_calls: &[(String, String, String)],
) -> Value {
    let mut obj = Map::new();
    obj.insert("role".to_string(), json!("assistant"));
    obj.insert("content".to_string(), json!(visible_text));
    if !reasoning.is_empty() {
        obj.insert("reasoning_content".to_string(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        let tcs: Vec<Value> = tool_calls
            .iter()
            .map(|(call_id, name, args)| {
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args,
                    }
                })
            })
            .collect();
        obj.insert("tool_calls".to_string(), Value::Array(tcs));
    }
    Value::Object(obj)
}

/// Translate a non-streaming OpenAI Chat Completions response into an OpenAI
/// Responses object (`object: "response"`). Returns `(response_json, resp_id, assistant_msg)`.
pub(crate) fn translate_openai_to_responses_json(
    executed: &ExecutedChatJson,
) -> (Value, String, Value) {
    let value = &executed.value;
    let choice = value.pointer("/choices/0");
    let message = choice.and_then(|c| c.get("message"));
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str);

    let (status, incomplete_details) = map_responses_status(finish_reason);
    let item_status = if status == "completed" {
        "completed"
    } else {
        "incomplete"
    };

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

    let short = Uuid::new_v4().simple().to_string();
    let resp_id = format!("resp_{short}");
    let mut output_items: Vec<Value> = Vec::new();

    if !combined_reasoning.is_empty() {
        output_items.push(json!({
            "id": format!("rs_{short}"),
            "type": "reasoning",
            "status": item_status,
            "summary": [{
                "type": "summary_text",
                "text": combined_reasoning,
            }],
        }));
    }

    let tool_calls_raw = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array);
    let has_tools = tool_calls_raw.is_some_and(|a| !a.is_empty());

    if !visible_text.is_empty() || (output_items.is_empty() && !has_tools) {
        output_items.push(json!({
            "id": format!("msg_{short}"),
            "type": "message",
            "status": item_status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": visible_text,
                "annotations": [],
            }],
        }));
    }

    let mut history_tcs: Vec<(String, String, String)> = Vec::new();
    if let Some(calls) = tool_calls_raw {
        for (idx, tc) in calls.iter().enumerate() {
            let call_id = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{short}_{idx}"));
            let name = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let arguments = match tc.pointer("/function/arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) if !other.is_null() => other.to_string(),
                _ => "{}".to_string(),
            };
            output_items.push(json!({
                "id": format!("fc_{short}_{idx}"),
                "type": "function_call",
                "status": item_status,
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            }));
            history_tcs.push((call_id, name, arguments));
        }
    }

    let input_tokens = executed.usage.prompt_tokens.unwrap_or(0).max(0) as u64;
    let cached_tokens = executed.usage.cached_tokens.unwrap_or(0).max(0) as u64;
    let output_tokens = executed.usage.completion_tokens.unwrap_or(0).max(0) as u64;
    let reasoning_tokens = value
        .pointer("/usage/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let response_obj = json!({
        "id": resp_id,
        "object": "response",
        "created_at": now_unix_secs(),
        "status": status,
        "incomplete_details": incomplete_details,
        "model": executed.served_model,
        "output": output_items,
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
            },
            "output_tokens": output_tokens,
            "output_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
            "total_tokens": input_tokens.saturating_add(output_tokens),
        }
    });

    let assistant_msg =
        build_assistant_history_msg(&visible_text, &combined_reasoning, &history_tcs);
    (response_obj, resp_id, assistant_msg)
}

#[derive(Debug)]
enum ActiveResponseItem {
    Reasoning {
        output_index: usize,
        item_id: String,
        text: String,
    },
    Message {
        output_index: usize,
        item_id: String,
        text: String,
    },
    FunctionCall {
        output_index: usize,
        tool_idx: usize,
        item_id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

/// Pure stateful translator from OpenAI SSE frames to OpenAI Responses SSE events.
pub(crate) struct ResponsesSseTranslator {
    resp_id: String,
    short: String,
    created_at: u64,
    model: String,
    seq: u64,
    started: bool,
    errored: bool,
    finished: bool,
    next_output_index: usize,
    active: Option<ActiveResponseItem>,
    completed_items: Vec<Value>,
    all_reasoning: String,
    all_text: String,
    all_tool_calls: Vec<(String, String, String)>,
    finish_reason: Option<String>,
    prompt_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
    splitter: ThinkTagSplitter,
    line_buf: Vec<u8>,
}

impl ResponsesSseTranslator {
    pub(crate) fn new(model: String) -> Self {
        let short = Uuid::new_v4().simple().to_string();
        Self {
            resp_id: format!("resp_{short}"),
            short,
            created_at: now_unix_secs(),
            model,
            seq: 0,
            started: false,
            errored: false,
            finished: false,
            next_output_index: 0,
            active: None,
            completed_items: Vec::new(),
            all_reasoning: String::new(),
            all_text: String::new(),
            all_tool_calls: Vec::new(),
            finish_reason: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            splitter: ThinkTagSplitter::new(),
            line_buf: Vec::new(),
        }
    }

    pub(crate) fn response_id(&self) -> &str {
        &self.resp_id
    }

    pub(crate) fn build_history_message(&self) -> Value {
        build_assistant_history_msg(&self.all_text, &self.all_reasoning, &self.all_tool_calls)
    }

    fn emit(&mut self, event_type: &str, mut payload: Value, out: &mut Vec<bytes::Bytes>) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("type".to_string(), json!(event_type));
            obj.insert("sequence_number".to_string(), json!(self.seq));
        }
        self.seq += 1;
        out.push(bytes::Bytes::from(format!(
            "event: {event_type}\ndata: {payload}\n\n"
        )));
    }

    fn response_shell(&self, status: &str, incomplete_details: Value, output: Vec<Value>) -> Value {
        json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "incomplete_details": incomplete_details,
            "model": self.model,
            "output": output,
            "usage": {
                "input_tokens": self.prompt_tokens,
                "input_tokens_details": {
                    "cached_tokens": self.cached_tokens,
                },
                "output_tokens": self.output_tokens,
                "output_tokens_details": {
                    "reasoning_tokens": self.reasoning_tokens,
                },
                "total_tokens": self.prompt_tokens.saturating_add(self.output_tokens),
            }
        })
    }

    fn ensure_started(&mut self, out: &mut Vec<bytes::Bytes>) {
        if self.started {
            return;
        }
        self.started = true;
        let created = self.response_shell("in_progress", Value::Null, Vec::new());
        self.emit("response.created", json!({ "response": created }), out);
        let in_prog = self.response_shell("in_progress", Value::Null, Vec::new());
        self.emit("response.in_progress", json!({ "response": in_prog }), out);
    }

    fn close_active(&mut self, item_status: &str, out: &mut Vec<bytes::Bytes>) {
        let Some(active) = self.active.take() else {
            return;
        };
        match active {
            ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                self.all_reasoning.push_str(&text);
                self.emit(
                    "response.reasoning_summary_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text,
                    }),
                    out,
                );
                self.emit(
                    "response.reasoning_summary_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "part": { "type": "summary_text", "text": text },
                    }),
                    out,
                );
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": item_status,
                    "summary": [{ "type": "summary_text", "text": text }],
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    out,
                );
                self.completed_items.push(item);
            }
            ActiveResponseItem::Message {
                output_index,
                item_id,
                text,
            } => {
                self.all_text.push_str(&text);
                self.emit(
                    "response.output_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                    out,
                );
                self.emit(
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": { "type": "output_text", "text": text, "annotations": [] },
                    }),
                    out,
                );
                let item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": item_status,
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": text, "annotations": [] }],
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    out,
                );
                self.completed_items.push(item);
            }
            ActiveResponseItem::FunctionCall {
                output_index,
                item_id,
                call_id,
                name,
                arguments,
                ..
            } => {
                self.all_tool_calls
                    .push((call_id.clone(), name.clone(), arguments.clone()));
                self.emit(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": arguments,
                    }),
                    out,
                );
                let item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": item_status,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    out,
                );
                self.completed_items.push(item);
            }
        }
    }

    fn emit_reasoning(&mut self, delta: &str, out: &mut Vec<bytes::Bytes>) {
        if delta.is_empty() {
            return;
        }
        self.ensure_started(out);
        if !matches!(self.active, Some(ActiveResponseItem::Reasoning { .. })) {
            self.close_active("completed", out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("rs_{}_{}", self.short, output_index);
            self.emit(
                "response.output_item.added",
                json!({
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                    }
                }),
                out,
            );
            self.emit(
                "response.reasoning_summary_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": "" },
                }),
                out,
            );
            self.active = Some(ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                text: String::new(),
            });
        }
        let (output_index, item_id) = match self.active.as_mut() {
            Some(ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                text,
            }) => {
                text.push_str(delta);
                (*output_index, item_id.clone())
            }
            _ => return,
        };
        self.emit(
            "response.reasoning_summary_text.delta",
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "summary_index": 0,
                "delta": delta,
            }),
            out,
        );
    }

    fn emit_text(&mut self, delta: &str, out: &mut Vec<bytes::Bytes>) {
        if delta.is_empty() {
            return;
        }
        self.ensure_started(out);
        if !matches!(self.active, Some(ActiveResponseItem::Message { .. })) {
            self.close_active("completed", out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("msg_{}_{}", self.short, output_index);
            self.emit(
                "response.output_item.added",
                json!({
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                }),
                out,
            );
            self.emit(
                "response.content_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "", "annotations": [] },
                }),
                out,
            );
            self.active = Some(ActiveResponseItem::Message {
                output_index,
                item_id,
                text: String::new(),
            });
        }
        let (output_index, item_id) = match self.active.as_mut() {
            Some(ActiveResponseItem::Message {
                output_index,
                item_id,
                text,
            }) => {
                text.push_str(delta);
                (*output_index, item_id.clone())
            }
            _ => return,
        };
        self.emit(
            "response.output_text.delta",
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta,
            }),
            out,
        );
    }

    fn emit_tool_call_delta(&mut self, tc: &Value, out: &mut Vec<bytes::Bytes>) {
        self.ensure_started(out);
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

        let same_active = matches!(
            self.active,
            Some(ActiveResponseItem::FunctionCall { tool_idx: cur, .. }) if cur == tool_idx
        );
        if !same_active {
            self.close_active("completed", out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("fc_{}_{}", self.short, output_index);
            let call_id = id_opt
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{}_{}", self.short, tool_idx));
            let name = name_opt.unwrap_or("").to_string();
            self.emit(
                "response.output_item.added",
                json!({
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": name,
                        "arguments": "",
                    }
                }),
                out,
            );
            self.active = Some(ActiveResponseItem::FunctionCall {
                output_index,
                tool_idx,
                item_id,
                call_id,
                name,
                arguments: String::new(),
            });
        }

        if let Some(args_delta) = args_opt {
            let (output_index, item_id) = match self.active.as_mut() {
                Some(ActiveResponseItem::FunctionCall {
                    output_index,
                    item_id,
                    arguments,
                    ..
                }) => {
                    arguments.push_str(args_delta);
                    (*output_index, item_id.clone())
                }
                _ => return,
            };
            self.emit(
                "response.function_call_arguments.delta",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "delta": args_delta,
                }),
                out,
            );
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

            if let Some(err) = chunk.get("error").filter(|v| !v.is_null()) {
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream error");
                self.ensure_started(&mut out);
                self.errored = true;
                let mut failed =
                    self.response_shell("failed", Value::Null, self.completed_items.clone());
                failed["error"] = json!({
                    "code": "upstream_error",
                    "message": msg,
                });
                self.emit("response.failed", json!({ "response": failed }), &mut out);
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
                if let Some(rt) = usage
                    .pointer("/completion_tokens_details/reasoning_tokens")
                    .and_then(Value::as_u64)
                {
                    self.reasoning_tokens = rt;
                }
            }

            if let Some(choice) = chunk.pointer("/choices/0") {
                if let Some(delta) = choice.get("delta") {
                    if let Some(rc) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        self.emit_reasoning(rc, &mut out);
                    }
                    if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        for (is_think, seg) in self.splitter.push(content) {
                            if is_think {
                                self.emit_reasoning(&seg, &mut out);
                            } else {
                                self.emit_text(&seg, &mut out);
                            }
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        for (is_think, seg) in self.splitter.finish() {
                            if is_think {
                                self.emit_reasoning(&seg, &mut out);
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
                self.emit_reasoning(&seg, out);
            } else {
                self.emit_text(&seg, out);
            }
        }
        self.ensure_started(out);

        let (status, incomplete_details) = map_responses_status(self.finish_reason.as_deref());
        let item_status = if status == "completed" {
            "completed"
        } else {
            "incomplete"
        };
        self.close_active(item_status, out);

        let final_resp =
            self.response_shell(status, incomplete_details, self.completed_items.clone());
        let terminal_event = if status == "completed" {
            "response.completed"
        } else {
            "response.incomplete"
        };
        self.emit(terminal_event, json!({ "response": final_resp }), out);
    }
}

/// `POST /v1/responses` (also reachable under `/p/<slug>/v1/responses`,
/// `/u/<alias>/v1/responses`, and composable combinations).
pub async fn responses(
    State(gw): State<Gateway>,
    headers: HeaderMap,
    scoped: Option<Extension<ScopedProject>>,
    scoped_upstream: Option<Extension<ScopedUpstream>>,
    Json(req): Json<Value>,
) -> Result<Response, GatewayError> {
    let resolved_upstream = resolve_request_upstream(&gw, &headers, scoped_upstream.as_ref())?;
    let explicit_project = explicit_route_project(&headers, scoped.as_ref())?;
    let (resolved_project, _) = gw
        .resolve_request_project(explicit_project.as_deref(), None)
        .await;

    let prior_messages = if let Some(prev_id) = req
        .get("previous_response_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let found = cache_get(
            &gw.responses_cache,
            &resolved_project,
            &resolved_upstream.alias,
            prev_id,
            explicit_project.is_none(),
        )
        .ok_or_else(|| {
            GatewayError::NotFound(format!(
                "previous_response_id '{prev_id}' not found in cache"
            ))
        })?;
        Some(found)
    } else {
        None
    };

    let should_store = req.get("store").and_then(Value::as_bool) != Some(false);
    let chat_body = translate_responses_request(
        &req,
        resolved_upstream.thinking_mode,
        prior_messages.as_deref(),
    )?;

    // Snapshot the full unpruned conversation input so `previous_response_id`
    // retains complete logical turns (Layer 1 ReFold still prunes what goes upstream).
    let base_history: Vec<Value> = chat_body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let prepared = prepare_chat_request(
        &gw,
        &headers,
        scoped.as_ref(),
        resolved_upstream,
        chat_body,
        None,
    )
    .await?;

    let cache_project = prepared.project.clone();
    let cache_alias = prepared.resolved_upstream.alias.clone();

    if prepared.stream {
        let fallback_model = prepared.model.clone();
        let cache = gw.responses_cache.clone();
        let (_ct, mut oai_rx) = execute_chat_stream_channel(gw, prepared).await?;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);
        tokio::spawn(async move {
            let mut translator = ResponsesSseTranslator::new(fallback_model);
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
            if should_store && !translator.errored {
                let mut full = base_history;
                full.push(translator.build_history_message());
                cache_put(
                    &cache,
                    &cache_project,
                    &cache_alias,
                    translator.response_id(),
                    full,
                );
            }
        });
        let body = Body::from_stream(
            futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx)).map(Ok::<_, std::io::Error>),
        );
        return sse_response("text/event-stream; charset=utf-8".to_string(), body);
    }

    let executed = execute_chat_non_streaming(&gw, prepared).await?;
    let (resp_json, resp_id, assistant_msg) = translate_openai_to_responses_json(&executed);
    if should_store {
        let mut full = base_history;
        full.push(assistant_msg);
        cache_put(
            &gw.responses_cache,
            &cache_project,
            &cache_alias,
            &resp_id,
            full,
        );
    }
    Ok(Json(resp_json).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::UsageReport;

    #[test]
    fn coalesces_multiple_function_calls_and_normalizes_developer_and_schemas() {
        let tool_schema = json!({
            "type": "object",
            "properties": { "cmd": { "type": "string" } },
            "required": ["cmd"],
            "additionalProperties": false
        });
        let text_schema = json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"]
        });

        let req = json!({
            "model": "qwen4",
            "instructions": "Be concise.",
            "max_output_tokens": 512,
            "reasoning": { "effort": "none" },
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "verdict",
                    "schema": text_schema,
                    "strict": true
                }
            },
            "tools": [{
                "type": "function",
                "name": "run_cmd",
                "description": "Execute command",
                "parameters": tool_schema,
                "strict": true
            }],
            "tool_choice": { "type": "function", "name": "run_cmd" },
            "input": [
                { "role": "developer", "content": "Follow repo rules." },
                { "role": "user", "content": [{ "type": "input_text", "text": "Check status" }] },
                { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "Need two checks" }] },
                { "role": "assistant", "content": [{ "type": "output_text", "text": "Running tools." }] },
                { "type": "function_call", "call_id": "fc_1", "name": "run_cmd", "arguments": "{\"cmd\":\"git status\"}" },
                { "type": "function_call", "call_id": "fc_2", "name": "run_cmd", "arguments": "{\"cmd\":\"git diff\"}" },
                { "type": "function_call_output", "call_id": "fc_1", "output": "clean" },
                { "type": "function_call_output", "call_id": "fc_2", "output": "" }
            ]
        });

        let oai = translate_responses_request(&req, ThinkingToggleMode::Tabby, None).unwrap();
        assert_eq!(oai["enable_thinking"], false);
        assert_eq!(oai["max_tokens"], 512);
        assert_eq!(oai["tools"][0]["function"]["parameters"], tool_schema);
        assert_eq!(oai["response_format"]["json_schema"]["schema"], text_schema);
        assert_eq!(oai["tool_choice"]["function"]["name"], "run_cmd");

        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 6);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "Be concise.");
        // `developer` normalized to `system`
        assert_eq!(msgs[1]["role"], "system");
        assert_eq!(msgs[1]["content"], "Follow repo rules.");
        assert_eq!(msgs[2]["role"], "user");
        // Reasoning + assistant text + BOTH function_calls coalesced into ONE assistant message!
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(msgs[3]["content"], "Running tools.");
        assert_eq!(msgs[3]["reasoning_content"], "Need two checks");
        assert_eq!(msgs[3]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "fc_1");
        assert_eq!(msgs[5]["role"], "tool");
        assert_eq!(msgs[5]["tool_call_id"], "fc_2");
    }

    #[test]
    fn non_streaming_length_truncation_is_incomplete_never_completed() {
        let executed = ExecutedChatJson {
            value: json!({
                "id": "chatcmpl-9",
                "model": "qwen4",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "cut off mid sentence"
                    },
                    "finish_reason": "length"
                }],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 50,
                    "prompt_tokens_details": { "cached_tokens": 200 },
                    "completion_tokens_details": { "reasoning_tokens": 12 }
                }
            }),
            served_model: "qwen4".to_string(),
            reasoning: None,
            usage: UsageReport {
                prompt_tokens: Some(300),
                cached_tokens: Some(200),
                completion_tokens: Some(50),
                ..UsageReport::default()
            },
        };
        let (resp, _, _) = translate_openai_to_responses_json(&executed);
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["status"], "incomplete");
        assert_eq!(resp["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(resp["usage"]["input_tokens"], 300);
        assert_eq!(resp["usage"]["input_tokens_details"]["cached_tokens"], 200);
        assert_eq!(resp["usage"]["output_tokens"], 50);
        assert_eq!(
            resp["usage"]["output_tokens_details"]["reasoning_tokens"],
            12
        );
        assert_eq!(resp["usage"]["total_tokens"], 350);
    }

    #[test]
    fn streaming_emits_monotonic_sequence_and_response_incomplete_on_length() {
        let mut tr = ResponsesSseTranslator::new("qwen4".to_string());
        let wire = concat!(
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"choices\":[{\"delta\":{\"content\":\"<think>abc</think>hi\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"qwen4\",\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let mut all = tr.feed(wire.as_bytes());
        all.extend(tr.finish());
        let joined: String = all
            .iter()
            .map(|b| String::from_utf8(b.to_vec()).unwrap())
            .collect();
        assert!(joined.contains("event: response.created"));
        assert!(joined.contains("event: response.in_progress"));
        assert!(joined.contains("event: response.reasoning_summary_text.delta"));
        assert!(joined.contains("event: response.output_text.delta"));
        assert!(joined.contains("event: response.incomplete"));
        assert!(!joined.contains("event: response.completed"));

        // Verify strictly monotonic sequence_number starting at 0
        let mut expected = 0u64;
        for chunk in &all {
            let s = String::from_utf8(chunk.to_vec()).unwrap();
            for line in s.lines() {
                if let Some(data) = line.strip_prefix("data: ") {
                    let v: Value = serde_json::from_str(data).unwrap();
                    assert_eq!(v["sequence_number"].as_u64(), Some(expected));
                    expected += 1;
                }
            }
        }
        assert!(expected >= 10);
    }
}
