//! Embedded, zero-CDN web UI.
//!
//! The shell is four `include_str!` constants: no build step, no network fetch,
//! no external fonts. `app.js` renders every untrusted string with
//! `textContent` (the hygiene test asserts the file never contains `innerHTML`).

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};

const INDEX: &str = include_str!("../static/index.html");
const STYLES: &str = include_str!("../static/styles.css");
const APP: &str = include_str!("../static/app.js");

/// The same embedded Agent Skill `integrate` installs, served for download.
const SKILL: &str = crate::integrate::SKILL_MD;

const FAVICON: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#0f1720"/><path d="M18 40c4 5 9 7 14 7 7 0 12-3 12-8 0-4-3-6-10-8-6-2-8-3-8-6 0-3 3-4 7-4s7 1 10 4l4-6c-4-4-9-5-14-5-8 0-14 4-14 11 0 6 4 9 12 11 5 1 6 2 6 4 0 2-2 3-5 3-3 0-7-1-10-4z" fill="#5eead4"/></svg>"##;

fn asset(body: &'static str, content_type: &'static str) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(header::REFERRER_POLICY, "no-referrer")
        .header(
            header::CONTENT_SECURITY_POLICY,
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; \
             script-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'",
        )
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub async fn index() -> Response {
    asset(INDEX, "text/html; charset=utf-8")
}

pub async fn styles() -> Response {
    asset(STYLES, "text/css; charset=utf-8")
}

pub async fn app_js() -> Response {
    asset(APP, "text/javascript; charset=utf-8")
}

pub async fn skill_md() -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/markdown; charset=utf-8")
        .header(
            header::CONTENT_DISPOSITION,
            "attachment; filename=\"SKILL.md\"",
        )
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(Body::from(SKILL))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub async fn favicon() -> Response {
    asset(FAVICON, "image/svg+xml")
}
