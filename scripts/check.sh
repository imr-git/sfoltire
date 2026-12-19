#!/usr/bin/env bash
# Local verification harness matching AGENTS.md CI gates.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/6] cargo fmt --all -- --check"
cargo fmt --all -- --check

echo "==> [2/6] cargo fmt (sfoltire-tray) -- --check"
cargo fmt --manifest-path crates/sfoltire-tray/Cargo.toml -- --check

echo "==> [3/6] cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [4/6] cargo test --test hygiene"
cargo test --test hygiene

echo "==> [5/6] node --check crates/sfoltire-gateway/static/app.js"
node --check crates/sfoltire-gateway/static/app.js

if [[ -n "${DATABASE_URL:-}" ]]; then
    echo "==> [6/6] cargo test --workspace -- --test-threads=4"
    cargo test --workspace -- --test-threads=4
else
    echo "==> [6/6] SKIPPED cargo test --workspace (set DATABASE_URL to run PostgreSQL integration tests)"
fi

echo "==> All checks passed."
