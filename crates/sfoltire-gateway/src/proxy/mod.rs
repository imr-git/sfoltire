//! HTTP front-end: axum router, native protocol translators, and the SSE tee.

pub mod anthropic;
pub mod loop_break;
pub mod rescue;
pub mod responses;
pub mod server;
pub mod sse;
pub mod thinking;

pub use server::router;
