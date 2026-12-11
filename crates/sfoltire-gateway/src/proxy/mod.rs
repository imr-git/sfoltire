//! HTTP front-end: axum router and the SSE tee.

pub mod loop_break;
pub mod rescue;
pub mod server;
pub mod sse;
pub mod thinking;

pub use server::router;
