//! One place that asks the upstream to stop reasoning.
//!
//! TabbyAPI reads `enable_thinking`, llama.cpp reads `chat_template_kwargs`,
//! vLLM/OpenAI read `reasoning_effort`, Ollama reads `think`, and a strict
//! server rejects the fields it does not know. Length rescue and loop break
//! share this helper so both obey `SFOLTIRE_THINKING_TOGGLE_MODE` and never
//! diverge.

use serde_json::{json, Value};

use crate::config::{Config, ReasoningEffortMap, ThinkingToggleMode};

/// Patch a chat-completions body so the next turn emits no reasoning.
pub fn apply_thinking_off(cfg: &Config, body: &mut Value) {
    apply_thinking_off_mode(cfg.thinking_mode(), body);
}

pub fn apply_thinking_off_mode(mode: ThinkingToggleMode, body: &mut Value) {
    match mode {
        ThinkingToggleMode::Tabby => {
            body["enable_thinking"] = json!(false);
            body["reasoning_effort"] = json!("off");
            if let Some(kw) = body
                .get_mut("chat_template_kwargs")
                .and_then(Value::as_object_mut)
            {
                kw.insert("enable_thinking".to_string(), json!(false));
                kw.insert("reasoning_effort".to_string(), json!("off"));
            }
        }
        ThinkingToggleMode::LlamaCpp => {
            // Qwen templates on llama-server only honour the flag inside
            // `chat_template_kwargs`; `reasoning_effort` at the root is
            // silently discarded, so send both and let each build pick.
            if let Some(kw) = body
                .get_mut("chat_template_kwargs")
                .and_then(Value::as_object_mut)
            {
                kw.insert("enable_thinking".to_string(), json!(false));
                kw.remove("reasoning_effort");
            } else {
                body["chat_template_kwargs"] = json!({ "enable_thinking": false });
            }
            body["reasoning_effort"] = json!("none");
        }
        ThinkingToggleMode::OpenAiEffort => {
            body["reasoning_effort"] = json!("none");
        }
        ThinkingToggleMode::Ollama => {
            body["think"] = json!(false);
            body["reasoning_effort"] = json!("none");
        }
        ThinkingToggleMode::None => {}
        // `thinking_mode()` resolves Auto; reaching here would be a bug, but
        // doing nothing is safer than sending a field the server may reject.
        ThinkingToggleMode::Auto => {}
    }
}

fn is_off_effort(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "off" | "none")
}

fn map_effort_value(policy: ReasoningEffortMap, raw: &str) -> Option<&'static str> {
    let lower = raw.trim().to_ascii_lowercase();
    match policy {
        ReasoningEffortMap::Passthrough | ReasoningEffortMap::Strip => None,
        ReasoningEffortMap::MediumToLow => match lower.as_str() {
            "medium" | "minimal" => Some("low"),
            "xhigh" | "max" => Some("high"),
            _ => None,
        },
        ReasoningEffortMap::MediumToHigh => match lower.as_str() {
            "medium" | "xhigh" | "max" => Some("high"),
            "minimal" => Some("low"),
            _ => None,
        },
    }
}

/// Normalize `reasoning_effort` (at both root and `chat_template_kwargs`)
/// according to the upstream's configured [`ReasoningEffortMap`].
///
/// With [`ReasoningEffortMap::Passthrough`] (the default), this is a strict no-op.
pub fn normalize_reasoning_effort(
    thinking_mode: ThinkingToggleMode,
    policy: ReasoningEffortMap,
    body: &mut Value,
) {
    if policy == ReasoningEffortMap::Passthrough {
        return;
    }

    let root_off = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(is_off_effort);
    let kw_off = body
        .pointer("/chat_template_kwargs/reasoning_effort")
        .and_then(Value::as_str)
        .is_some_and(is_off_effort);

    if root_off || kw_off {
        apply_thinking_off_mode(thinking_mode, body);
    }

    match policy {
        ReasoningEffortMap::Passthrough => {}
        ReasoningEffortMap::Strip => {
            if thinking_mode != ThinkingToggleMode::OpenAiEffort {
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("reasoning_effort");
                }
                if let Some(kw) = body
                    .get_mut("chat_template_kwargs")
                    .and_then(Value::as_object_mut)
                {
                    kw.remove("reasoning_effort");
                }
            }
        }
        ReasoningEffortMap::MediumToLow | ReasoningEffortMap::MediumToHigh => {
            if !root_off {
                if let Some(mapped) = body
                    .get("reasoning_effort")
                    .and_then(Value::as_str)
                    .and_then(|v| map_effort_value(policy, v))
                {
                    body["reasoning_effort"] = json!(mapped);
                }
            }
            if !kw_off {
                if let Some(mapped) = body
                    .pointer("/chat_template_kwargs/reasoning_effort")
                    .and_then(Value::as_str)
                    .and_then(|v| map_effort_value(policy, v))
                {
                    if let Some(kw) = body
                        .get_mut("chat_template_kwargs")
                        .and_then(Value::as_object_mut)
                    {
                        kw.insert("reasoning_effort".to_string(), json!(mapped));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(mode: ThinkingToggleMode) -> Config {
        Config {
            thinking_toggle_mode: mode,
            ..Config::default()
        }
    }

    #[test]
    fn tabby_sets_enable_thinking() {
        let mut body = json!({});
        apply_thinking_off(&config(ThinkingToggleMode::Tabby), &mut body);
        assert_eq!(body["enable_thinking"], false);
        assert_eq!(body["reasoning_effort"], "off");
    }

    #[test]
    fn openai_effort_only_sets_the_effort_hint() {
        let mut body = json!({});
        apply_thinking_off(&config(ThinkingToggleMode::OpenAiEffort), &mut body);
        assert_eq!(body["reasoning_effort"], "none");
        assert!(body.get("enable_thinking").is_none());
    }

    #[test]
    fn ollama_sets_think() {
        let mut body = json!({});
        apply_thinking_off(&config(ThinkingToggleMode::Ollama), &mut body);
        assert_eq!(body["think"], false);
    }

    #[test]
    fn llamacpp_sets_the_template_kwarg() {
        let mut body = json!({});
        apply_thinking_off(&config(ThinkingToggleMode::LlamaCpp), &mut body);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert!(body.get("enable_thinking").is_none());
    }

    #[test]
    fn none_leaves_the_body_alone() {
        let mut body = json!({ "enable_thinking": true });
        apply_thinking_off(&config(ThinkingToggleMode::None), &mut body);
        assert_eq!(body["enable_thinking"], true);
    }

    #[test]
    fn parses_llamacpp_aliases() {
        for alias in ["llamacpp", "llama.cpp", "llama-server", "llama_server"] {
            assert_eq!(
                ThinkingToggleMode::parse(alias),
                Some(ThinkingToggleMode::LlamaCpp)
            );
        }
        assert_eq!(
            ThinkingToggleMode::parse("vllm"),
            Some(ThinkingToggleMode::OpenAiEffort)
        );
    }

    #[test]
    fn auto_detects_ollama_and_lm_studio_ports() {
        let mut ollama = Config {
            thinking_toggle_mode: ThinkingToggleMode::Auto,
            upstream_url: "http://127.0.0.1:11434/v1".to_string(),
            ..Config::default()
        };
        assert_eq!(ollama.thinking_mode(), ThinkingToggleMode::Ollama);
        ollama.upstream_url = "http://127.0.0.1:1234/v1".to_string();
        assert_eq!(ollama.thinking_mode(), ThinkingToggleMode::OpenAiEffort);
        ollama.upstream_url = "http://127.0.0.1:8080/v1".to_string();
        assert_eq!(ollama.thinking_mode(), ThinkingToggleMode::Tabby);
    }

    #[test]
    fn normalize_reasoning_effort_passthrough_is_strict_noop() {
        let original = json!({
            "reasoning_effort": "medium",
            "chat_template_kwargs": { "reasoning_effort": "xhigh" }
        });
        let mut body = original.clone();
        normalize_reasoning_effort(
            ThinkingToggleMode::Tabby,
            ReasoningEffortMap::Passthrough,
            &mut body,
        );
        assert_eq!(body, original);
    }

    #[test]
    fn normalize_reasoning_effort_medium_to_low_and_high_cover_root_and_kwargs() {
        let mut low = json!({
            "reasoning_effort": "medium",
            "chat_template_kwargs": { "reasoning_effort": "max" }
        });
        normalize_reasoning_effort(
            ThinkingToggleMode::Tabby,
            ReasoningEffortMap::MediumToLow,
            &mut low,
        );
        assert_eq!(low["reasoning_effort"], "low");
        assert_eq!(low["chat_template_kwargs"]["reasoning_effort"], "high");

        let mut high = json!({
            "reasoning_effort": "medium",
            "chat_template_kwargs": { "reasoning_effort": "minimal" }
        });
        normalize_reasoning_effort(
            ThinkingToggleMode::Tabby,
            ReasoningEffortMap::MediumToHigh,
            &mut high,
        );
        assert_eq!(high["reasoning_effort"], "high");
        assert_eq!(high["chat_template_kwargs"]["reasoning_effort"], "low");

        // Off/none delegates to apply_thinking_off_mode.
        let mut off_body = json!({ "reasoning_effort": "none" });
        normalize_reasoning_effort(
            ThinkingToggleMode::Tabby,
            ReasoningEffortMap::MediumToLow,
            &mut off_body,
        );
        assert_eq!(off_body["enable_thinking"], false);
        assert_eq!(off_body["reasoning_effort"], "off");
    }

    #[test]
    fn normalize_reasoning_effort_strip_removes_effort_for_non_openai_backends() {
        let mut tabby = json!({
            "reasoning_effort": "medium",
            "chat_template_kwargs": { "reasoning_effort": "medium", "foo": 1 }
        });
        normalize_reasoning_effort(
            ThinkingToggleMode::Tabby,
            ReasoningEffortMap::Strip,
            &mut tabby,
        );
        assert!(tabby.get("reasoning_effort").is_none());
        assert!(tabby["chat_template_kwargs"]
            .get("reasoning_effort")
            .is_none());
        assert_eq!(tabby["chat_template_kwargs"]["foo"], 1);

        let mut tabby_off = json!({ "reasoning_effort": "off" });
        normalize_reasoning_effort(
            ThinkingToggleMode::Tabby,
            ReasoningEffortMap::Strip,
            &mut tabby_off,
        );
        assert_eq!(tabby_off["enable_thinking"], false);
        assert!(tabby_off.get("reasoning_effort").is_none());

        let mut oai_off = json!({ "reasoning_effort": "off" });
        normalize_reasoning_effort(
            ThinkingToggleMode::OpenAiEffort,
            ReasoningEffortMap::Strip,
            &mut oai_off,
        );
        assert_eq!(oai_off["reasoning_effort"], "none");
    }
}
