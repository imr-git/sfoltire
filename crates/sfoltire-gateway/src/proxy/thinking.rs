//! One place that asks the upstream to stop reasoning.
//!
//! TabbyAPI reads `enable_thinking`, llama.cpp reads `chat_template_kwargs`,
//! vLLM/OpenAI read `reasoning_effort`, Ollama reads `think`, and a strict
//! server rejects the fields it does not know. Length rescue and loop break
//! share this helper so both obey `SFOLTIRE_THINKING_TOGGLE_MODE` and never
//! diverge.

use serde_json::{json, Value};

use crate::config::{Config, ThinkingToggleMode};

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
}
