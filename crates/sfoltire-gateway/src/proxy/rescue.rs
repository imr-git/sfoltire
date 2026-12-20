//! Emergency recovery for blank `finish_reason == "length"` replies.
//!
//! Long reasoning models occasionally spend the whole completion budget inside
//! `reasoning_content` and return no visible content at all. The client would
//! show an empty answer. Instead of asking the user to retry (which burns the
//! same budget again), the partial reasoning is compressed into a short plan and
//! used as an assistant prefill so the model only has to emit the conclusion.
//!
//! This is a best-effort repair: every step can fail, and failure leaves the
//! original response untouched.

use serde_json::{json, Value};

use crate::config::ResolvedUpstream;
use crate::error::GatewayError;
use crate::Gateway;

/// Whether a response is the specific failure this module repairs.
///
/// Returns the partial reasoning when the first choice finished by length with
/// no visible content.
pub fn blank_length_reasoning(data: &Value) -> Option<&str> {
    let choice = data.get("choices")?.get(0)?;
    if choice.get("finish_reason").and_then(|r| r.as_str()) != Some("length") {
        return None;
    }
    let message = choice.get("message")?;
    let content = message
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("");
    if !content.trim().is_empty() {
        return None;
    }
    let reasoning = ["reasoning_content", "reasoning"]
        .iter()
        .filter_map(|field| message.get(*field).and_then(|r| r.as_str()))
        .find(|r| !r.trim().is_empty())
        .unwrap_or("");
    (!reasoning.trim().is_empty()).then_some(reasoning)
}

/// Repair `data` in place using the default upstream. Returns `true` when content was recovered.
pub async fn rescue_blank_length(gw: &Gateway, body: &Value, data: &mut Value) -> bool {
    let default_upstream = ResolvedUpstream::default_from_config(&gw.config());
    rescue_blank_length_for_upstream(gw, &default_upstream, body, data).await
}

/// Repair `data` in place against a specific resolved upstream. Returns `true` when content was recovered.
pub async fn rescue_blank_length_for_upstream(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    body: &Value,
    data: &mut Value,
) -> bool {
    let Some(partial) = blank_length_reasoning(data) else {
        return false;
    };
    let partial = partial.to_string();
    let model = body
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();

    let plan = match plan_from_reasoning(gw, upstream, &model, &partial).await {
        Ok(plan) if !plan.is_empty() => plan,
        Ok(_) => return false,
        Err(error) => {
            tracing::warn!(%error, "length rescue: could not compress reasoning");
            return false;
        }
    };
    let messages = body.get("messages").cloned().unwrap_or_else(|| json!([]));

    // Tier 1 (TabbyAPI) and tier 2 (llama.cpp): rebuild the prompt prefix with
    // whichever tokenizer the server exposes, then prefill a completion.
    let recovered = match prompt_prefix(gw, upstream, &messages).await {
        Ok(prefix) => completion_prefill(gw, upstream, &model, &prefix, &plan).await,
        Err(error) => {
            tracing::debug!(%error, "length rescue: no tokenizer endpoint, using chat");
            None
        }
    };

    // Tier 3: universal chat-completions fallback. Ollama, LM Studio and any
    // other OpenAI-compatible server get rescue without tokenizer endpoints.
    let recovered = match recovered {
        Some(text) => Some(text),
        None => chat_fallback(gw, upstream, &model, &messages, &plan).await,
    };
    let Some((text, extra_tokens)) = recovered else {
        return false;
    };

    install_recovered(data, &text, extra_tokens);
    gw.activity.record_rescue();
    tracing::info!(
        model = %model,
        recovered_chars = text.len(),
        "length rescue recovered a blank answer"
    );
    true
}

fn install_recovered(data: &mut Value, text: &str, extra_tokens: i64) {
    let Some(choice) = data.get_mut("choices").and_then(|c| c.get_mut(0)) else {
        return;
    };
    choice["message"]["content"] = Value::String(text.to_string());
    choice["finish_reason"] = Value::String("stop".to_string());
    if let Some(usage) = data.get_mut("usage") {
        let current = usage
            .get("completion_tokens")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        usage["completion_tokens"] = json!(current + extra_tokens);
    }
}

/// Prefill a `/completions` request from the rebuilt prefix plus the plan.
async fn completion_prefill(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    model: &str,
    prefix: &str,
    plan: &str,
) -> Option<(String, i64)> {
    let cfg = gw.config();
    let prompt = format!("{prefix}{plan}\n\n");
    let response = upstream
        .apply_auth(gw.http.post(format!("{}/completions", upstream.base_url)))
        .json(&json!({
            "model": model,
            "prompt": prompt,
            "max_tokens": cfg.length_rescue_max_tokens,
            "temperature": 0.4,
            "top_p": 0.9,
            "top_k": 20,
            "presence_penalty": 0.0,
        }))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        tracing::warn!(status = %response.status(), "length rescue: completion rejected");
        return None;
    }
    let completion: Value = response.json().await.ok()?;
    let text = completion
        .pointer("/choices/0/text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if text.is_empty() {
        return None;
    }
    let extra = completion
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    Some((text, extra))
}

/// Universal fallback for servers without tokenizer endpoints (Ollama, LM
/// Studio, vLLM without `/tokenize`): a normal chat turn that carries the plan.
async fn chat_fallback(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    model: &str,
    messages: &Value,
    plan: &str,
) -> Option<(String, i64)> {
    let mut next_messages = messages.clone();
    let array = next_messages.as_array_mut()?;
    array.push(json!({
        "role": "user",
        "content": format!(
            "Your previous answer ran out of budget after the reasoning. \
             Plan to conclude:\n{plan}\n\nWrite the final answer now, without \
             repeating the plan or the reasoning."
        )
    }));
    let cfg = gw.config();
    let mut body = json!({
        "model": model,
        "messages": next_messages,
        "max_tokens": cfg.length_rescue_max_tokens,
        "temperature": 0.4,
        "top_p": 0.9,
    });
    crate::proxy::thinking::apply_thinking_off_mode(upstream.thinking_mode, &mut body);
    let response = upstream
        .apply_auth(gw.http.post(upstream.chat_completions_url()))
        .json(&body)
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        tracing::warn!(status = %response.status(), "length rescue: chat fallback rejected");
        return None;
    }
    let value: Value = response.json().await.ok()?;
    let text = value
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if text.is_empty() {
        return None;
    }
    let extra = value
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    Some((text, extra))
}

/// Compress partial reasoning for streaming `length_rescue`, falling back to
/// the trailing tail of `partial` if upstream summarization fails so the client
/// still receives a continuation answer.
pub async fn compress_reasoning_for_stream(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    model: &str,
    partial: &str,
) -> String {
    match plan_from_reasoning(gw, upstream, model, partial).await {
        Ok(plan) if !plan.trim().is_empty() => plan,
        _ => {
            let total = partial.chars().count();
            let skip = total.saturating_sub(2_400);
            let tail: String = partial.chars().skip(skip).collect();
            format!("Partial reasoning before token limit (conclude directly from this):\n{tail}")
        }
    }
}

async fn plan_from_reasoning(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    model: &str,
    partial: &str,
) -> Result<String, GatewayError> {
    let excerpt: String = partial.chars().take(6_000).collect();
    let mut body = json!({
        "model": model,
        "messages": [{
            "role": "user",
            "content": format!(
                "Compress this partial reasoning into a short plan (max 120 tokens) \
                 with the final answer already decided. Reply with the plan only:\n{excerpt}"
            )
        }],
        "max_tokens": 160,
        "temperature": 0.2,
    });
    crate::proxy::thinking::apply_thinking_off_mode(upstream.thinking_mode, &mut body);
    let response = upstream
        .apply_auth(gw.http.post(upstream.chat_completions_url()))
        .json(&body)
        .send()
        .await?;
    if !response.status().is_success() {
        return Err(GatewayError::Upstream {
            status: response.status().as_u16(),
            body: response.text().await.unwrap_or_default(),
        });
    }
    let value: Value = response.json().await?;
    Ok(value
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .trim()
        .to_string())
}

/// Rebuild the prompt prefix with whichever tokenizer API the upstream exposes.
///
/// Tier 1 is TabbyAPI (`/v1/token/encode` + `/v1/token/decode`, `text` field);
/// tier 2 is llama.cpp (`/tokenize` + `/detokenize` at the server root,
/// `content` field). Both round-trip the messages through the tokenizer so the
/// prefill matches the model's byte-level handling.
async fn prompt_prefix(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    messages: &Value,
) -> Result<String, GatewayError> {
    if let Ok(prefix) = tabby_prefix(gw, upstream, messages).await {
        return Ok(prefix);
    }
    llama_prefix(gw, upstream, messages).await
}

async fn tabby_prefix(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    messages: &Value,
) -> Result<String, GatewayError> {
    let encoded = upstream
        .apply_auth(gw.http.post(format!("{}/token/encode", upstream.base_url)))
        .json(&json!({
            "text": messages,
            "add_bos_token": true,
            "encode_special_tokens": true,
        }))
        .send()
        .await?;
    if !encoded.status().is_success() {
        return Err(GatewayError::Upstream {
            status: encoded.status().as_u16(),
            body: encoded.text().await.unwrap_or_default(),
        });
    }
    let tokens = encoded
        .json::<Value>()
        .await?
        .get("tokens")
        .cloned()
        .ok_or_else(|| GatewayError::Upstream {
            status: 200,
            body: "token/encode response has no tokens".to_string(),
        })?;
    let decoded = upstream
        .apply_auth(gw.http.post(format!("{}/token/decode", upstream.base_url)))
        .json(&json!({ "tokens": tokens, "decode_special_tokens": true }))
        .send()
        .await?;
    if !decoded.status().is_success() {
        return Err(GatewayError::Upstream {
            status: decoded.status().as_u16(),
            body: decoded.text().await.unwrap_or_default(),
        });
    }
    let text = decoded
        .json::<Value>()
        .await?
        .get("text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    Ok(ensure_assistant_header(text))
}

async fn llama_prefix(
    gw: &Gateway,
    upstream: &ResolvedUpstream,
    messages: &Value,
) -> Result<String, GatewayError> {
    let root = upstream.upstream_root();
    // `/tokenize` takes a plain string, not a message array: apply the model's
    // chat template first, then round-trip that exact prompt through the
    // tokenizer so the prefill matches the server's byte-level handling.
    let templated = upstream
        .apply_auth(gw.http.post(format!("{root}/apply-template")))
        .json(&json!({ "messages": messages }))
        .send()
        .await?;
    if !templated.status().is_success() {
        return Err(GatewayError::Upstream {
            status: templated.status().as_u16(),
            body: templated.text().await.unwrap_or_default(),
        });
    }
    let prompt = templated
        .json::<Value>()
        .await?
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();
    if prompt.is_empty() {
        return Err(GatewayError::Upstream {
            status: 200,
            body: "/apply-template response has no prompt".to_string(),
        });
    }
    let encoded = upstream
        .apply_auth(gw.http.post(format!("{root}/tokenize")))
        .json(&json!({ "content": prompt, "add_special": true }))
        .send()
        .await?;
    if !encoded.status().is_success() {
        return Err(GatewayError::Upstream {
            status: encoded.status().as_u16(),
            body: encoded.text().await.unwrap_or_default(),
        });
    }
    let tokens = encoded
        .json::<Value>()
        .await?
        .get("tokens")
        .cloned()
        .ok_or_else(|| GatewayError::Upstream {
            status: 200,
            body: "/tokenize response has no tokens".to_string(),
        })?;
    let decoded = upstream
        .apply_auth(gw.http.post(format!("{root}/detokenize")))
        .json(&json!({ "tokens": tokens }))
        .send()
        .await?;
    if !decoded.status().is_success() {
        return Err(GatewayError::Upstream {
            status: decoded.status().as_u16(),
            body: decoded.text().await.unwrap_or_default(),
        });
    }
    let text = decoded
        .json::<Value>()
        .await?
        .get("content")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    Ok(ensure_assistant_header(text))
}

/// Both tiers hand back the templated transcript. TabbyAPI stops after the
/// final `<|im_end|>` and llama.cpp may too on older builds, so add the Qwen
/// generation prompt only when it is missing.
fn ensure_assistant_header(mut text: String) -> String {
    let trimmed = text.trim_end();
    if trimmed.ends_with("<|im_start|>assistant")
        || trimmed.ends_with("<|start_header_id|>assistant<|end_header_id|>")
    {
        if !text.ends_with('\n') {
            text.push('\n');
        }
        return text;
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str("<|im_start|>assistant\n");
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(content: &str, reasoning: &str, finish: &str) -> Value {
        json!({
            "choices": [{
                "message": { "content": content, "reasoning_content": reasoning },
                "finish_reason": finish,
            }],
            "usage": { "completion_tokens": 4096 },
        })
    }

    #[test]
    fn detects_only_blank_length_replies_with_reasoning() {
        assert!(blank_length_reasoning(&response("", "thinking", "length")).is_some());
        assert!(blank_length_reasoning(&response("", "thinking", "stop")).is_none());
        assert!(blank_length_reasoning(&response("answer", "thinking", "length")).is_none());
        assert!(blank_length_reasoning(&response("  ", "", "length")).is_none());
        assert!(blank_length_reasoning(&json!({})).is_none());
    }

    #[test]
    fn accepts_the_reasoning_alias() {
        let mut value = response("", "", "length");
        value["choices"][0]["message"]["reasoning"] = json!("alias");
        assert_eq!(blank_length_reasoning(&value), Some("alias"));
    }
}
