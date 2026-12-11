//! Wiremock coverage for the three length-rescue transports.
//!
//! Each test mounts only the endpoints a given backend exposes and asserts that
//! a blank `finish_reason == "length"` reply is repaired without touching a
//! database or a real model.

use serde_json::{json, Value};
use sfoltire_gateway::config::ThinkingToggleMode;
use sfoltire_gateway::{Config, Gateway};
use sqlx::postgres::PgPoolOptions;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn gateway(upstream: String, mode: ThinkingToggleMode) -> Gateway {
    let cfg = Config {
        upstream_url: upstream,
        thinking_toggle_mode: mode,
        embed_enabled: false,
        ..Config::default()
    };
    let pool = PgPoolOptions::new()
        .connect_lazy("postgres://nobody:nobody@127.0.0.1:5433/none")
        .expect("lazy pool");
    Gateway::for_tests(cfg, pool)
}

fn blank_length() -> Value {
    json!({
        "choices": [{
            "message": { "content": "", "reasoning_content": "partial reasoning" },
            "finish_reason": "length",
        }],
        "usage": { "completion_tokens": 4096 },
    })
}

fn request() -> Value {
    json!({
        "model": "qwen4",
        "messages": [{ "role": "user", "content": "hi" }],
    })
}

async fn mount_chat(server: &MockServer, answer: &str) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "message": { "content": answer } }],
        })))
        .mount(server)
        .await;
}

async fn chat_bodies(server: &MockServer) -> Vec<Value> {
    server
        .received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|request| request.url.path() == "/v1/chat/completions")
        .map(|request| serde_json::from_slice(&request.body).expect("json body"))
        .collect()
}

#[tokio::test]
async fn tabby_encoder_prefills_the_completion() {
    let server = MockServer::start().await;
    mount_chat(&server, "plan").await;
    Mock::given(method("POST"))
        .and(path("/v1/token/encode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "tokens": [1, 2] })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/token/decode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "text": "<|im_start|>user\nhi<|im_end|>\n",
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "text": "tabby answer" }],
            "usage": { "completion_tokens": 5 },
        })))
        .mount(&server)
        .await;

    let gw = gateway(format!("{}/v1", server.uri()), ThinkingToggleMode::Tabby);
    let mut data = blank_length();
    assert!(sfoltire_gateway::proxy::rescue::rescue_blank_length(&gw, &request(), &mut data).await);
    assert_eq!(data["choices"][0]["message"]["content"], "tabby answer");
    assert_eq!(data["choices"][0]["finish_reason"], "stop");
    assert_eq!(data["usage"]["completion_tokens"], 4101);
}

#[tokio::test]
async fn llamacpp_template_and_tokenizer_prefill_the_completion() {
    let server = MockServer::start().await;
    mount_chat(&server, "plan").await;
    Mock::given(method("POST"))
        .and(path("/v1/token/encode"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/apply-template"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "prompt": "<|im_start|>user\nhi<|im_end|>\n",
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/tokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "tokens": [1] })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/detokenize"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "content": "<|im_start|>user\nhi<|im_end|>\n",
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "text": "llama answer" }],
            "usage": { "completion_tokens": 3 },
        })))
        .mount(&server)
        .await;

    let gw = gateway(format!("{}/v1", server.uri()), ThinkingToggleMode::LlamaCpp);
    let mut data = blank_length();
    assert!(sfoltire_gateway::proxy::rescue::rescue_blank_length(&gw, &request(), &mut data).await);
    assert_eq!(data["choices"][0]["message"]["content"], "llama answer");
}

#[tokio::test]
async fn chat_fallback_works_without_any_tokenizer() {
    let server = MockServer::start().await;
    mount_chat(&server, "fallback answer").await;
    for endpoint in ["/v1/token/encode", "/apply-template", "/v1/completions"] {
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
    }

    let gw = gateway(format!("{}/v1", server.uri()), ThinkingToggleMode::None);
    let mut data = blank_length();
    assert!(sfoltire_gateway::proxy::rescue::rescue_blank_length(&gw, &request(), &mut data).await);
    assert_eq!(data["choices"][0]["message"]["content"], "fallback answer");
}

#[tokio::test]
async fn llamacpp_fallback_disables_reasoning_in_chat_template_kwargs() {
    let server = MockServer::start().await;
    mount_chat(&server, "fallback answer").await;
    for endpoint in ["/v1/token/encode", "/apply-template", "/v1/completions"] {
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
    }

    let gw = gateway(format!("{}/v1", server.uri()), ThinkingToggleMode::LlamaCpp);
    let mut data = blank_length();
    assert!(sfoltire_gateway::proxy::rescue::rescue_blank_length(&gw, &request(), &mut data).await);

    let bodies = chat_bodies(&server).await;
    assert!(!bodies.is_empty());
    for body in bodies {
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(body["reasoning_effort"], "none");
    }
}

#[tokio::test]
async fn tabby_fallback_uses_enable_thinking() {
    let server = MockServer::start().await;
    mount_chat(&server, "fallback answer").await;
    for endpoint in ["/v1/token/encode", "/apply-template", "/v1/completions"] {
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
    }

    let gw = gateway(format!("{}/v1", server.uri()), ThinkingToggleMode::Tabby);
    let mut data = blank_length();
    assert!(sfoltire_gateway::proxy::rescue::rescue_blank_length(&gw, &request(), &mut data).await);

    for body in chat_bodies(&server).await {
        assert_eq!(body["enable_thinking"], false);
        assert_eq!(body["reasoning_effort"], "off");
    }
}
