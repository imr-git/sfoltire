//! PostgreSQL-backed integration tests.
//!
//! Every test gets an isolated database created by `#[sqlx::test]`, with
//! `migrations/001_init.sql` applied and `vector` + `pg_trgm` inherited from
//! `template1`. Nothing is mocked: the real schema, real HNSW index and real
//! trigram GIN index are exercised.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use pgvector::HalfVector;
use sfoltire_core::FoldedBlock;
use sfoltire_gateway::config::Config;
use sfoltire_gateway::db::models::*;
use sfoltire_gateway::db::{search, store, truth};
use sfoltire_gateway::service::SearchRequest;
use sfoltire_gateway::Gateway;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn gateway(pool: PgPool) -> Gateway {
    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        candidate_limit: 100,
        // Milestone batching is covered by sfoltire-core unit tests; these tests
        // assert the fold outcome right after the request, so fold every time.
        refold: sfoltire_core::RefoldConfig {
            stride: 1,
            ..Default::default()
        },
        ..Config::default()
    };
    Gateway::for_tests(cfg, pool)
}

/// Deterministic unit vector: SHA-256 expanded to `dim` bytes, centred on 0.
fn vector_for(text: &str) -> HalfVector {
    let mut values = Vec::with_capacity(512);
    let mut counter = 0u32;
    while values.len() < 512 {
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        hasher.update(counter.to_le_bytes());
        for byte in hasher.finalize() {
            values.push((byte as f32 - 127.5) / 127.5);
        }
        counter += 1;
    }
    values.truncate(512);
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in &mut values {
        *v /= norm;
    }
    HalfVector::from_f32_slice(&values)
}

#[allow(clippy::too_many_arguments)]
fn block(
    project: &str,
    kind: &str,
    path: &str,
    symbol: &str,
    content: &str,
    embedding: Option<HalfVector>,
) -> NewMemoryBlock {
    NewMemoryBlock {
        mem_id: FoldedBlock::mem_id_for_salted(content, project),
        project: project.to_string(),
        source_kind: kind.to_string(),
        path: path.to_string(),
        symbol: symbol.to_string(),
        line_start: 1,
        line_end: content.lines().count().max(1) as i32,
        raw_content: content.to_string(),
        folded_summary: format!("{kind} {symbol}"),
        content_sha256: hex::decode(FoldedBlock::content_hash(content)).unwrap_or_default(),
        embedding,
        priority: 1.0,
    }
}

// ── sessions + messages ─────────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn sessions_and_message_telemetry(pool: PgPool) {
    let gw = gateway(pool.clone());
    let session = gw.ensure_session("test", "qwen4").await.unwrap();
    assert_eq!(session.project, "test");

    // ensure_session is idempotent per project+model.
    let again = gw.ensure_session("test", "qwen4").await.unwrap();
    assert_eq!(session.id, again.id);

    let folded = serde_json::json!([{ "mem_id": "mem:deadbeef", "kind": "tool" }]);
    let user = NewMessage {
        session_id: session.id,
        role: "user".to_string(),
        raw_content: "expand the pruned tool output".to_string(),
        folded_blocks: Some(folded.clone()),
        pruned: true,
        ..Default::default()
    };
    store::insert_message(&pool, &user).await.unwrap();

    let assistant = NewMessage {
        session_id: session.id,
        role: "assistant".to_string(),
        raw_content: "the answer".to_string(),
        reasoning: Some("the reasoning".to_string()),
        prompt_tokens: Some(1200),
        cached_tokens: Some(1024),
        ttft_ms: Some(180),
        tok_s: Some(44.5),
        ..Default::default()
    };
    store::insert_message(&pool, &assistant).await.unwrap();

    let messages = store::messages_for_session(&pool, session.id, 10)
        .await
        .unwrap();
    assert_eq!(messages.len(), 2);
    // newest first
    assert_eq!(messages[0].role, "assistant");
    assert_eq!(messages[0].reasoning.as_deref(), Some("the reasoning"));
    assert_eq!(messages[0].prompt_tokens, Some(1200));
    assert_eq!(messages[0].cached_tokens, Some(1024));
    assert_eq!(messages[0].ttft_ms, Some(180));
    assert!((messages[0].tok_s.unwrap() - 44.5).abs() < 1e-4);
    assert_eq!(messages[1].role, "user");
    assert!(messages[1].pruned);
    assert_eq!(messages[1].folded_blocks.as_ref(), Some(&folded));
}

// ── memory blocks ───────────────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn memory_blocks_upsert_embedding_and_project_isolation(pool: PgPool) {
    let original = block(
        "test",
        "read",
        "src/lib.rs",
        "main",
        "fn main() { println!(\"hi\"); }",
        None,
    );
    store::upsert_memory_blocks(&pool, std::slice::from_ref(&original))
        .await
        .unwrap();

    // Re-upserting the same content-addressed id must update, not duplicate.
    let mut updated = original.clone();
    updated.folded_summary = "updated summary".to_string();
    updated.priority = 9.0;
    store::upsert_memory_blocks(&pool, &[updated])
        .await
        .unwrap();
    assert_eq!(store::count_memory_blocks(&pool, "test").await.unwrap(), 1);
    let stored_block = store::get_memory_block(&pool, &original.mem_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored_block.folded_summary, "updated summary");
    assert_eq!(stored_block.priority, 9.0);
    assert!(stored_block.embedding.is_none());

    // The same raw content under another project salts to a different id.
    let other = block("other", "read", "src/lib.rs", "main", "fn main() {}", None);
    assert_ne!(other.mem_id, original.mem_id);

    let hv = vector_for("fn main");
    store::set_embedding(&pool, &original.mem_id, &hv)
        .await
        .unwrap();
    assert_eq!(store::count_embeddings(&pool, "test").await.unwrap(), 1);

    let stored_block = store::get_memory_block(&pool, &original.mem_id)
        .await
        .unwrap()
        .unwrap();
    let stored = stored_block.embedding.expect("embedding set");
    let original_vec = hv.as_slice();
    let stored_vec = stored.as_slice();
    assert_eq!(original_vec.len(), stored_vec.len());
    for (a, b) in original_vec.iter().zip(stored_vec.iter()) {
        assert!(
            (a.to_f32() - b.to_f32()).abs() < 1e-3,
            "halfvec roundtrip drifted"
        );
    }
}

// ── truth ledger ────────────────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn truth_ledger_supersedes_falsifies_and_stales(pool: PgPool) {
    let gw = gateway(pool.clone());
    let project = "test";

    // CLAIMED never touches verified truth.
    let claimed = NewFact::claimed(project, "src/a.rs", "exports", serde_json::json!("old"));
    gw.report_fact(claimed).await.unwrap();

    let mut first = NewFact::claimed(
        project,
        "src/a.rs",
        "exports",
        serde_json::json!("safe_write"),
    );
    first.truth_status = "VERIFIED_TRUE".to_string();
    first.depends_on_paths = vec!["src/a.rs".to_string()];
    first.evidence_type = "test".to_string();
    let first = gw.report_fact(first).await.unwrap();
    assert_eq!(first.truth_status, "VERIFIED_TRUE");

    // Same value re-verified: idempotent, same row.
    let again = gw
        .report_fact(NewFact {
            project: project.to_string(),
            subject: first.subject.clone(),
            predicate: first.predicate.clone(),
            value_json: first.value_json.clone(),
            truth_status: "VERIFIED_TRUE".to_string(),
            depends_on_paths: vec!["src/a.rs".to_string()],
            evidence_type: "test".to_string(),
            evidence_ref: "recheck".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(again.id, first.id);
    assert_eq!(again.evidence_ref, "recheck");

    // A new verified value supersedes the previous one.
    let second = gw
        .report_fact(NewFact {
            project: project.to_string(),
            subject: "src/a.rs".to_string(),
            predicate: "exports".to_string(),
            value_json: serde_json::json!("async_write"),
            truth_status: "VERIFIED_TRUE".to_string(),
            depends_on_paths: vec!["src/a.rs".to_string()],
            evidence_type: "test".to_string(),
            evidence_ref: "commit:abc".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(second.supersedes_id, Some(first.id));

    let answer = gw.truth(None, "src/a.rs", Some("exports")).await.unwrap();
    let current = answer.current.expect("current belief");
    assert_eq!(current.id, second.id);
    assert_eq!(current.value_json, serde_json::json!("async_write"));
    assert!(answer
        .history
        .iter()
        .any(|f| f.id == first.id && f.truth_status == "SUPERSEDED" && f.invalidated_at.is_some()));

    // Live partial index: only one VERIFIED_TRUE may be valid at a time.
    let live: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM truth_facts WHERE project = $1 AND subject = 'src/a.rs' \
         AND truth_status = 'VERIFIED_TRUE' AND invalidated_at IS NULL",
    )
    .bind(project)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(live, 1);

    // STALE propagation: a fact anchored to a changed path, plus one that
    // references it through `evidence_ref`, both go stale recursively.
    let mut dependent = NewFact::claimed(
        project,
        "src/b.rs",
        "calls",
        serde_json::json!("async_write"),
    );
    dependent.truth_status = "VERIFIED_TRUE".to_string();
    dependent.evidence_type = "test".to_string();
    dependent.evidence_ref = format!("fact:{}", second.id);
    let dependent = gw.report_fact(dependent).await.unwrap();

    let staled = truth::propagate_stale(&pool, project, &["src/a.rs".to_string()])
        .await
        .unwrap();
    let staled: HashSet<i64> = staled.into_iter().collect();
    assert!(staled.contains(&second.id), "seed fact not staled");
    assert!(staled.contains(&dependent.id), "dependent fact not staled");

    let answer = gw.truth(None, "src/a.rs", Some("exports")).await.unwrap();
    assert!(answer.current.is_none(), "stale fact must not be current");
    assert!(answer
        .history
        .iter()
        .any(|f| f.id == second.id && f.truth_status == "STALE"));

    // FALSIFIED retires the live belief and leaves a tombstone.
    let falsified = gw
        .report_fact(NewFact {
            project: project.to_string(),
            subject: "src/c.rs".to_string(),
            predicate: "is_async".to_string(),
            value_json: serde_json::json!(true),
            truth_status: "VERIFIED_TRUE".to_string(),
            depends_on_paths: Vec::new(),
            evidence_type: "test".to_string(),
            evidence_ref: String::new(),
        })
        .await
        .unwrap();
    let tombstone = gw
        .report_fact(NewFact {
            project: project.to_string(),
            subject: "src/c.rs".to_string(),
            predicate: "is_async".to_string(),
            value_json: serde_json::json!(false),
            truth_status: "FALSIFIED".to_string(),
            depends_on_paths: Vec::new(),
            evidence_type: "test".to_string(),
            evidence_ref: "investigation".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(tombstone.supersedes_id, Some(falsified.id));
    let answer = gw.truth(None, "src/c.rs", Some("is_async")).await.unwrap();
    assert_eq!(answer.current.unwrap().truth_status, "FALSIFIED");

    // Derived states cannot be reported directly.
    let mut err = NewFact::claimed(project, "x", "y", serde_json::json!(1));
    err.truth_status = "SUPERSEDED".to_string();
    assert!(gw.report_fact(err).await.is_err());
}

// ── hybrid retrieval ────────────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn hybrid_search_fuses_four_signals_and_filters(pool: PgPool) {
    let project = "test";

    let rows = vec![
        block(
            project,
            "read",
            "src/storage/embedding.rs",
            "refresh_index",
            "fn refresh_index() { embedding_refresh(); }",
            Some(vector_for("refresh embedding index")),
        ),
        block(
            project,
            "prose",
            "docs/embedding.md",
            "",
            "The embedding index refresh path rebuilds the vector index.",
            Some(vector_for("documentation about embeddings")),
        ),
        block(
            project,
            "bash",
            "src/storage/embedding.rs",
            "",
            "error: cannot refresh embedding index (E0432)",
            None,
        ),
        block(
            project,
            "think",
            "src/storage/embedding.rs",
            "",
            "unrelated reasoning about handlers",
            Some(vector_for("completely different topic")),
        ),
    ];
    store::upsert_memory_blocks(&pool, &rows).await.unwrap();

    // A block with no lexical overlap with the query, reachable only through
    // the code graph (PageRank leg).
    let neighbour = block(
        project,
        "read",
        "src/storage/hnsw.rs",
        "build_hnsw",
        "fn build_hnsw() { /* graph wiring */ }",
        None,
    );
    store::upsert_memory_blocks(&pool, std::slice::from_ref(&neighbour))
        .await
        .unwrap();
    store::insert_edges(
        &pool,
        &[
            NewCodeEdge {
                project: project.to_string(),
                src_mem_id: rows[0].mem_id.clone(),
                dst_mem_id: neighbour.mem_id.clone(),
                edge_kind: "call".to_string(),
                weight: 3.0,
            },
            NewCodeEdge {
                project: project.to_string(),
                src_mem_id: neighbour.mem_id.clone(),
                dst_mem_id: rows[0].mem_id.clone(),
                edge_kind: "define".to_string(),
                weight: 1.0,
            },
        ],
    )
    .await
    .unwrap();

    // Full hybrid query with the vector generated exactly like an embedder would.
    let params = search::SearchParams {
        project: project.to_string(),
        query: "refresh embedding index".to_string(),
        top_k: 10,
        candidate_limit: 100,
        ..Default::default()
    };
    let hits = search::hybrid_search(&pool, &params, Some(&vector_for("refresh embedding index")))
        .await
        .unwrap();
    assert!(!hits.is_empty());
    let ids: Vec<&str> = hits.iter().map(|h| h.mem_id.as_str()).collect();
    assert!(ids.contains(&rows[0].mem_id.as_str()), "fts+vector miss");
    assert!(ids.contains(&rows[1].mem_id.as_str()), "prose leg miss");

    let symbol_hit = hits
        .iter()
        .find(|h| h.mem_id == rows[0].mem_id)
        .expect("symbol block missing");
    assert!(symbol_hit.signals.vector.is_some());
    let prose_hit = hits
        .iter()
        .find(|h| h.mem_id == rows[1].mem_id)
        .expect("prose block missing");
    assert!(prose_hit.signals.fts.is_some());
    assert!(prose_hit.signals.trgm.is_some());

    // The PageRank leg surfaces the graph neighbour, with no shared words.
    let neighbour_hit = hits.iter().find(|h| h.mem_id == neighbour.mem_id);
    assert!(neighbour_hit.is_some(), "ppr neighbour missing: {ids:?}");
    let signals = &neighbour_hit.unwrap().signals;
    assert!(signals.ppr.unwrap_or(0.0) > 0.0);
    assert!(signals.fts.is_none(), "should not match lexically");

    // Kind filter.
    let params = search::SearchParams {
        project: project.to_string(),
        query: "embedding".to_string(),
        top_k: 10,
        candidate_limit: 100,
        source_kinds: Some(vec!["prose".to_string()]),
        ..Default::default()
    };
    let hits = search::hybrid_search(&pool, &params, None).await.unwrap();
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.source_kind == "prose"));

    // Path prefix filter.
    let params = search::SearchParams {
        project: project.to_string(),
        query: "embedding".to_string(),
        top_k: 10,
        candidate_limit: 100,
        path_prefix: Some("docs/".to_string()),
        ..Default::default()
    };
    let hits = search::hybrid_search(&pool, &params, None).await.unwrap();
    assert!(hits.iter().all(|h| h.path.starts_with("docs/")));

    // Project isolation: another namespace sees nothing.
    let params = search::SearchParams {
        project: "other".to_string(),
        query: "embedding".to_string(),
        top_k: 10,
        ..Default::default()
    };
    let hits = search::hybrid_search(&pool, &params, None).await.unwrap();
    assert!(hits.is_empty());
}

#[sqlx::test(migrations = "../../migrations")]
async fn hybrid_search_via_gateway_hydrates_excerpts(pool: PgPool) {
    let gw = gateway(pool.clone());
    let content =
        "fn parse_request(body: &[u8]) -> Result<Value, Error> { serde_json::from_slice(body) }";
    store::upsert_memory_blocks(
        &pool,
        &[block(
            "test",
            "read",
            "src/http.rs",
            "parse_request",
            content,
            None,
        )],
    )
    .await
    .unwrap();

    let hits = gw
        .search(SearchRequest {
            query: "parse request json".to_string(),
            project: Some("test".to_string()),
            top_k: Some(5),
            source_kinds: None,
            path_prefix: None,
            include_ppr: true,
        })
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].symbol, "parse_request");
    assert!(hits[0].excerpt.contains("serde_json::from_slice"));
    assert_eq!(hits[0].line_start, 1);
}

// ── ReFold pruning → memory ─────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn pruning_folds_history_into_memory_without_blocking(pool: PgPool) {
    let gw = gateway(pool.clone());
    let session = gw.ensure_session("test", "qwen4").await.unwrap();

    // k = 3 per kind: the three newest oversized tool outputs stay inline and
    // the fourth (oldest) is folded. Distinct content per block keeps ids apart.
    let big = |tag: &str| -> String {
        (0..200)
            .map(|i| format!("{tag}: downloading crate {i} ... Requirement already satisfied\n"))
            .collect()
    };
    let (a, b, c, d) = (big("A"), big("B"), big("C"), big("D"));
    for text in [&a, &b, &c, &d] {
        assert!(text.len() > 3000);
    }

    let mut body = serde_json::json!({
        "model": "qwen4",
        "messages": [
            { "role": "system", "content": "you are a coding agent" },
            { "role": "user", "content": "fix the build" },
            { "role": "tool", "content": a, "tool_call_id": "call_a" },
            { "role": "tool", "content": b, "tool_call_id": "call_b" },
            { "role": "tool", "content": c, "tool_call_id": "call_c" },
            { "role": "tool", "content": d, "tool_call_id": "call_d" },
            { "role": "user", "content": "thanks" }
        ]
    });

    let outcome = gw.prune_chat_request(&mut body, "test").await.unwrap();
    assert_eq!(outcome.folded.len(), 1, "{:?}", outcome.folded);
    assert_eq!(outcome.kept_large_blocks, 3);
    assert!(outcome.saved_chars > 0);
    let record = &outcome.folded[0];
    assert!(record.mem_id.starts_with("mem:"));
    assert_eq!(record.kind, "tool");

    let rewritten = body["messages"][2]["content"].as_str().unwrap();
    assert!(rewritten.contains("[folded:tool"), "{rewritten}");
    assert!(rewritten.contains(&record.mem_id), "{rewritten}");
    assert!(rewritten.len() < 400, "stub too large: {}", rewritten.len());
    // The three recent tool blocks are untouched.
    assert_eq!(
        body["messages"][3]["content"].as_str().unwrap().len(),
        b.len()
    );

    // Persisted and recallable, even though the embed worker is disabled here.
    let stored = gw.recall(&record.mem_id).await.unwrap().expect("block");
    // `raw_content` is the canonical form (ANSI/progress/duplicate lines
    // removed), not the byte-identical input.
    assert!(stored.raw_content.contains("A: downloading crate"));
    assert!(stored.raw_content.len() > 3000);
    assert_eq!(stored.source_kind, "tool");
    assert!(stored.embedding.is_none());

    gw.record_user_turn(session.id, "thanks", &outcome)
        .await
        .unwrap();
    let messages = store::messages_for_session(&pool, session.id, 10)
        .await
        .unwrap();
    assert_eq!(messages.len(), 1);
    assert!(messages[0].pruned);
    assert!(messages[0].folded_blocks.is_some());

    // Folding the same content again is idempotent: same mem_id, one row,
    // and the stub points at the already-stored block (DeLoop).
    let mut body2 = serde_json::json!({
        "messages": [
            { "role": "user", "content": "fix the build" },
            { "role": "tool", "content": a, "tool_call_id": "call_a" },
            { "role": "tool", "content": b, "tool_call_id": "call_b" },
            { "role": "tool", "content": c, "tool_call_id": "call_c" },
            { "role": "tool", "content": d, "tool_call_id": "call_d" }
        ]
    });
    let outcome2 = gw.prune_chat_request(&mut body2, "test").await.unwrap();
    assert_eq!(outcome2.folded.len(), 1);
    assert_eq!(outcome2.folded[0].mem_id, record.mem_id);
    assert_eq!(store::count_memory_blocks(&pool, "test").await.unwrap(), 1);
}

#[sqlx::test(migrations = "../../migrations")]
async fn pruning_classifies_tools_and_folds_replayed_reasoning(pool: PgPool) {
    let gw = gateway(pool.clone());
    let big = |tag: &str| -> String {
        (0..200)
            .map(|i| format!("{tag}: step {i} of the build\n"))
            .collect()
    };
    // Four `bash` outputs and four `read` outputs, oldest first. With one shared
    // `tool` kind the second group would evict the first; classification keeps
    // three of *each* and folds exactly the two oldest.
    let bash: Vec<String> = (0..4).map(|i| big(&format!("bash{i}"))).collect();
    let read: Vec<String> = (0..4).map(|i| big(&format!("read{i}"))).collect();

    let mut calls: Vec<serde_json::Value> = Vec::new();
    for (i, name) in bash
        .iter()
        .map(|_| "bash")
        .chain(read.iter().map(|_| "read"))
        .enumerate()
    {
        calls.push(serde_json::json!({
            "id": format!("call_{i}"),
            "type": "function",
            "function": { "name": name, "arguments": "{}" }
        }));
    }

    let mut messages = vec![
        serde_json::json!({ "role": "user", "content": "index the repo" }),
        serde_json::json!({ "role": "assistant", "content": "", "tool_calls": calls }),
    ];
    for (i, text) in bash.iter().chain(read.iter()).enumerate() {
        messages.push(serde_json::json!({
            "role": "tool",
            "content": text,
            "tool_call_id": format!("call_{i}")
        }));
    }
    // Four replayed reasoning blocks: the three newest survive, the oldest is
    // folded into a `think` block while `content` stays untouched.
    for i in 0..4 {
        messages.push(serde_json::json!({
            "role": "assistant",
            "content": format!("answer {i}"),
            "reasoning_content": big(&format!("think{i}"))
        }));
    }

    let mut body = serde_json::json!({ "messages": messages });
    let outcome = gw.prune_chat_request(&mut body, "test").await.unwrap();

    let mut kinds: Vec<&str> = outcome.folded.iter().map(|r| r.kind.as_str()).collect();
    kinds.sort();
    assert_eq!(kinds, vec!["bash", "read", "think"], "{:?}", outcome.folded);
    assert_eq!(outcome.kept_large_blocks, 9);

    // The two oldest tool outputs are stubs, the three newest of each kind are
    // byte-identical to the input.
    assert!(body["messages"][2]["content"]
        .as_str()
        .unwrap()
        .contains("[folded:bash"));
    assert!(body["messages"][6]["content"]
        .as_str()
        .unwrap()
        .contains("[folded:read"));
    for idx in 3..6 {
        assert_eq!(
            body["messages"][idx]["content"].as_str().unwrap(),
            bash[idx - 2]
        );
    }
    for idx in 7..10 {
        assert_eq!(
            body["messages"][idx]["content"].as_str().unwrap(),
            read[idx - 6]
        );
    }

    // Reasoning is folded into `reasoning_content`; the visible answer survives.
    let folded_think = outcome
        .folded
        .iter()
        .find(|r| r.kind == "think")
        .expect("think block");
    assert!(body["messages"][10]["reasoning_content"]
        .as_str()
        .unwrap()
        .contains(&folded_think.mem_id));
    assert_eq!(body["messages"][10]["content"], "answer 0");
    assert_eq!(body["messages"][11]["content"], "answer 1");

    let stored = gw
        .recall(&folded_think.mem_id)
        .await
        .unwrap()
        .expect("block");
    assert_eq!(stored.source_kind, "think");
    assert!(stored.raw_content.contains("think0: step 0"));
}

// ── tree-sitter indexer ────────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn indexer_builds_blocks_edges_and_searchable_symbols(pool: PgPool) {
    let gw = gateway(pool.clone());
    let root = std::path::PathBuf::from("/tmp/opencode/sfoltire-index-test");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("src")).unwrap();
    // `entry` calls `helper` twice on purpose: the two calls collapse to one
    // `(src, dst, "call")` edge. Without deduplication the batch insert hits
    // "ON CONFLICT DO UPDATE cannot affect row a second time" and the whole
    // index fails (this is what broke `index` on the real repo).
    std::fs::write(
        root.join("src/lib.rs"),
        "pub mod util;\n\npub fn entry() {\n    util::helper();\n    util::helper();\n}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/util.rs"),
        "pub fn helper() -> u32 {\n    let value = compute_offset(3);\n    value + 1\n}\n\nfn compute_offset(x: u32) -> u32 {\n    x * 2\n}\n",
    )
    .unwrap();

    let mut req = sfoltire_gateway::indexer::IndexRequest::new(&root, "test");
    req.embed = false;
    req.prune = true;
    let report = sfoltire_gateway::indexer::index_project(&gw, &req)
        .await
        .unwrap();
    assert_eq!(report.files, 2, "{report:?}");
    assert!(report.symbols >= 3, "{report:?}");
    assert!(report.edges >= 3, "{report:?}");
    assert_eq!(
        store::count_edges(&pool, "test").await.unwrap(),
        report.edges as i64
    );
    let edges = store::edges_for_project(&pool, "test").await.unwrap();
    let mut keys: Vec<_> = edges
        .iter()
        .map(|e| {
            (
                e.src_mem_id.clone(),
                e.dst_mem_id.clone(),
                e.edge_kind.clone(),
            )
        })
        .collect();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), edges.len(), "duplicate edges in code_edges");

    // Re-indexing the same tree must be idempotent and must not abort on the
    // existing rows (ON CONFLICT against a table that already has them).
    let again = sfoltire_gateway::indexer::index_project(&gw, &req)
        .await
        .unwrap();
    assert_eq!(again.blocks, report.blocks, "{again:?}");
    assert_eq!(
        store::count_edges(&pool, "test").await.unwrap(),
        report.edges as i64
    );

    let hits = gw
        .search(SearchRequest {
            query: "compute offset".to_string(),
            project: Some("test".to_string()),
            top_k: Some(5),
            source_kinds: None,
            path_prefix: None,
            include_ppr: true,
        })
        .await
        .unwrap();
    assert!(
        hits.iter()
            .any(|h| h.path.ends_with("util.rs") && h.symbol.contains("compute_offset")),
        "{hits:?}"
    );
}

// ── HTTP proxy ──────────────────────────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn proxy_passes_sse_through_and_records_telemetry(pool: PgPool) {
    let mock = MockServer::start().await;
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":321,\"completion_tokens\":2},",
        "\"timings\":{\"predicted_per_second\":55.5}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        upstream_url: format!("{}/v1", mock.uri()),
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = sfoltire_gateway::proxy::router(gw.clone());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen4",
            "stream": true,
            "messages": [
                { "role": "user", "content": "hello" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = response.text().await.unwrap();
    assert_eq!(body, sse, "byte-for-byte passthrough broken");

    // The telemetry task persists after the stream ends; poll briefly.
    type Row = (String, Option<i32>, Option<i32>, Option<f32>);
    let mut recorded = None;
    for _ in 0..40 {
        let row: Option<Row> = sqlx::query_as(
            "SELECT raw_content, prompt_tokens, cached_tokens, tok_s FROM messages \
             WHERE role = 'assistant' ORDER BY id DESC LIMIT 1",
        )
        .fetch_optional(&pool)
        .await
        .unwrap();
        if let Some(row) = row {
            recorded = Some(row);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let (content, prompt_tokens, _cached, tok_s) = recorded.expect("assistant turn not recorded");
    assert_eq!(content, "Hello");
    assert_eq!(prompt_tokens, Some(321));
    assert!((tok_s.unwrap() - 55.5).abs() < 0.01);

    // And the user turn was recorded too, with the session created on the fly.
    let user_count: i64 = sqlx::query_scalar("SELECT count(*) FROM messages WHERE role = 'user'")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(user_count, 1);

    let health = reqwest::get(format!("http://{addr}/health")).await.unwrap();
    assert_eq!(health.status(), 200);
}

#[sqlx::test(migrations = "../../migrations")]
async fn proxy_non_streaming_keeps_response_and_strips_nothing(pool: PgPool) {
    let mock = MockServer::start().await;
    let upstream = serde_json::json!({
        "id": "chatcmpl-1",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "final answer",
                "reasoning_content": "internal chain"
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "prompt_tokens_details": { "cached_tokens": 6 }
        }
    });
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(upstream))
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        upstream_url: format!("{}/v1", mock.uri()),
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = sfoltire_gateway::proxy::router(gw.clone());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen4",
            "messages": [{ "role": "user", "content": "question" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    // strip_reasoning defaults to false: the client sees the upstream body.
    assert_eq!(
        body["choices"][0]["message"]["reasoning_content"],
        "internal chain"
    );
    assert_eq!(body["choices"][0]["message"]["content"], "final answer");

    let (content, reasoning, cached): (String, Option<String>, Option<i32>) = sqlx::query_as(
        "SELECT raw_content, reasoning, cached_tokens FROM messages \
         WHERE role = 'assistant' ORDER BY id DESC LIMIT 1",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(content, "final answer");
    assert_eq!(reasoning.as_deref(), Some("internal chain"));
    assert_eq!(cached, Some(6));
}

// ── Stage 2: incremental indexing ───────────────────────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn indexer_is_incremental_and_propagates_deletions(pool: PgPool) {
    let gw = gateway(pool.clone());
    let root = std::path::PathBuf::from("/tmp/opencode/sfoltire-incremental-test");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/a.rs"), "pub fn alpha() -> u32 { 1 }\n").unwrap();
    std::fs::write(root.join("src/b.rs"), "pub fn beta() -> u32 { 2 }\n").unwrap();

    let mut req = sfoltire_gateway::indexer::IndexRequest::new(&root, "test");
    req.embed = false;
    req.prune = true;
    let first = sfoltire_gateway::indexer::index_project(&gw, &req)
        .await
        .unwrap();
    assert_eq!(first.files, 2, "{first:?}");
    assert_eq!(first.unchanged, 0, "{first:?}");

    req.prune = false;
    let second = sfoltire_gateway::indexer::index_project(&gw, &req)
        .await
        .unwrap();
    assert_eq!(second.files, 0, "{second:?}");
    assert_eq!(second.unchanged, 2, "{second:?}");
    assert_eq!(second.blocks, 0, "{second:?}");

    // Change one file: only that file is parsed and persisted.
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(
        root.join("src/a.rs"),
        "pub fn alpha() -> u32 { 1 }\n\npub fn gamma() -> u32 { 3 }\n",
    )
    .unwrap();
    let third = sfoltire_gateway::indexer::index_project(&gw, &req)
        .await
        .unwrap();
    assert_eq!(third.files, 1, "{third:?}");
    assert_eq!(third.unchanged, 1, "{third:?}");
    assert_eq!(third.deleted, 0, "{third:?}");

    // Delete a file: its blocks, edges and indexed_files row disappear.
    std::fs::remove_file(root.join("src/b.rs")).unwrap();
    let fourth = sfoltire_gateway::indexer::index_project(&gw, &req)
        .await
        .unwrap();
    assert_eq!(fourth.deleted, 1, "{fourth:?}");
    assert_eq!(fourth.files, 0, "{fourth:?}");
    assert_eq!(
        store::project_paths(&pool, "test").await.unwrap(),
        vec!["src/a.rs".to_string()]
    );
    let beta_left: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM memory_blocks WHERE project = 'test' AND path = 'src/b.rs'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(beta_left, 0, "deleted file left blocks behind");

    let _ = std::fs::remove_dir_all(&root);
}

#[sqlx::test(migrations = "../../migrations")]
async fn watcher_reindexes_a_file_after_it_changes(pool: PgPool) {
    let gw = gateway(pool.clone());
    let root = std::path::PathBuf::from("/tmp/opencode/sfoltire-watch-test");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("src")).unwrap();

    let mut opts = sfoltire_gateway::watch::WatchOptions::new(root.clone(), "test");
    opts.debounce = Duration::from_millis(100);
    opts.embed = false;
    let task = tokio::spawn({
        let gw = gw.clone();
        async move { sfoltire_gateway::watch::follow(gw, opts).await }
    });
    // Give inotify a moment to register before the write happens.
    tokio::time::sleep(Duration::from_millis(400)).await;

    std::fs::write(
        root.join("src/watched.rs"),
        "pub fn watched_entry() -> u32 { 42 }\n",
    )
    .unwrap();

    let mut found = false;
    for _ in 0..100 {
        let rows = store::project_paths(&pool, "test").await.unwrap();
        if rows.iter().any(|p| p == "src/watched.rs") {
            found = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    task.abort();
    let _ = std::fs::remove_dir_all(&root);
    assert!(found, "watcher did not index src/watched.rs");
}

// ── Stage 2: length rescue + clean alias ────────────────────────────────────

struct RescueUpstream;

impl Respond for RescueUpstream {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap_or_default();
        // `/v1/completions` prefill: the repaired answer.
        if body.get("prompt").is_some() {
            return ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{ "text": " recovered answer ", "finish_reason": "stop" }],
                "usage": { "completion_tokens": 20 }
            }));
        }
        // The rescue's plan compression call (thinking disabled).
        if body.get("max_tokens").and_then(|v| v.as_u64()) == Some(160) {
            return ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{ "message": { "content": "plan: conclude with recovered answer" } }]
            }));
        }
        // First attempt: all budget spent inside reasoning, blank answer.
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "chatcmpl-length",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "partial chain of thought"
                },
                "finish_reason": "length"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 4096 }
        }))
    }
}

#[sqlx::test(migrations = "../../migrations")]
async fn length_rescue_recovers_a_blank_reply(pool: PgPool) {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(RescueUpstream)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/completions"))
        .respond_with(RescueUpstream)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/token/encode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "tokens": [1, 2, 3]
        })))
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/token/decode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "text": "<|im_start|>user question<|im_end|>\n<|im_start|>assistant\n"
        })))
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        upstream_url: format!("{}/v1", mock.uri()),
        length_rescue: true,
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, sfoltire_gateway::proxy::router(gw))
            .await
            .unwrap();
    });

    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen4",
            "messages": [{ "role": "user", "content": "question" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "recovered answer");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["completion_tokens"], 4116);
}

#[sqlx::test(migrations = "../../migrations")]
async fn clean_alias_strips_hanzi_only_when_reasoning_is_visible(pool: PgPool) {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "build ok 构建完成",
                    "reasoning_content": "thinking"
                },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })))
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        upstream_url: format!("{}/v1", mock.uri()),
        hanzi_ban_ids: vec![11, 22],
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, sfoltire_gateway::proxy::router(gw))
            .await
            .unwrap();
    });

    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen4-clean",
            "enable_thinking": true,
            "messages": [{ "role": "user", "content": "question" }]
        }))
        .send()
        .await
        .unwrap();
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "build ok");

    let requests = mock.received_requests().await.expect("requests");
    let forwarded: serde_json::Value =
        serde_json::from_slice(&requests.last().unwrap().body).unwrap();
    assert_eq!(forwarded["model"], "qwen4", "alias not stripped upstream");
    assert!(
        forwarded.get("banned_tokens").is_none(),
        "reasoning-on requests must not ban tokens: {forwarded}"
    );
}

#[sqlx::test(migrations = "../../migrations")]
async fn clean_alias_bans_hanzi_upstream_when_reasoning_is_off(pool: PgPool) {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": { "role": "assistant", "content": "clean answer" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })))
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        upstream_url: format!("{}/v1", mock.uri()),
        hanzi_ban_ids: vec![11, 22],
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, sfoltire_gateway::proxy::router(gw))
            .await
            .unwrap();
    });

    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen4-clean",
            "enable_thinking": false,
            "messages": [{ "role": "user", "content": "question" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);

    let requests = mock.received_requests().await.expect("requests");
    let forwarded: serde_json::Value =
        serde_json::from_slice(&requests.last().unwrap().body).unwrap();
    assert_eq!(forwarded["model"], "qwen4");
    assert_eq!(forwarded["banned_tokens"], serde_json::json!([11, 22]));
}

// ── Stage 2: streaming semantic loop break ─────────────────────────────────

struct LoopEmbeddings;

impl Respond for LoopEmbeddings {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap_or_default();
        let inputs = body
            .get("input")
            .and_then(|i| i.as_array())
            .map(|a| a.len())
            .unwrap_or(1);
        let data: Vec<serde_json::Value> = (0..inputs)
            .map(|index| {
                serde_json::json!({
                    "index": index,
                    "embedding": [1.0, 0.0, 0.0, 0.0]
                })
            })
            .collect();
        ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": data }))
    }
}

struct LoopingUpstream {
    calls: Arc<AtomicUsize>,
}

impl Respond for LoopingUpstream {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step one: read the log and check the schema.\\n\\n\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step one: read the log and check the schema.\\n\\n\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step one: read the log and check the schema.\\n\\n\"}}]}\n\n",
            );
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
        } else {
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"final answer\"}}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
                "data: [DONE]\n\n"
            );
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
        }
    }
}

#[sqlx::test(migrations = "../../migrations")]
async fn streaming_loop_break_distills_reasoning_and_answers(pool: PgPool) {
    let calls = Arc::new(AtomicUsize::new(0));
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(LoopingUpstream {
            calls: calls.clone(),
        })
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(LoopEmbeddings)
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: true,
        embed_url: format!("{}/v1", mock.uri()),
        embed_dim: 4,
        upstream_url: format!("{}/v1", mock.uri()),
        loop_break: true,
        loop_break_cosine: 0.90,
        loop_break_min_tokens: 1,
        loop_break_keep: 2,
        loop_break_max_tokens: 100,
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, sfoltire_gateway::proxy::router(gw))
            .await
            .unwrap();
    });

    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "qwen4",
            "stream": true,
            "messages": [{ "role": "user", "content": "why is the schema stale?" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = response.text().await.unwrap();
    assert!(
        body.contains("final answer"),
        "client got no answer: {body}"
    );
    assert!(
        body.contains("read the log"),
        "aborted reasoning was not preserved: {body}"
    );

    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "loop break must issue exactly one continuation request"
    );
    let requests = mock.received_requests().await.expect("requests");
    let chat: Vec<serde_json::Value> = requests
        .iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .map(|r| serde_json::from_slice(&r.body).unwrap())
        .collect();
    let continuation = chat.last().unwrap();
    assert_eq!(continuation["enable_thinking"], false);
    let messages = continuation["messages"].as_array().unwrap();
    assert!(
        messages.iter().any(|m| m["role"] == "assistant"
            && m["content"]
                .as_str()
                .is_some_and(|c| c.contains("read the log"))),
        "distilled plan missing from the continuation: {continuation}"
    );
}

// ── read API, health, diagnostics, token ───────────────────────────────────

async fn spawn_router(gw: Gateway) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, sfoltire_gateway::proxy::router(gw))
            .await
            .unwrap();
    });
    format!("http://{addr}")
}

#[sqlx::test(migrations = "../../migrations")]
async fn read_endpoints_expose_projects_sessions_blocks_and_ledger(pool: PgPool) {
    let gw = gateway(pool.clone());
    let session = store::create_session(&pool, "test", "qwen4").await.unwrap();
    store::insert_message(
        &pool,
        &NewMessage {
            session_id: session.id,
            role: "user".to_string(),
            raw_content: "hello".to_string(),
            prompt_tokens: Some(100),
            cached_tokens: Some(40),
            ttft_ms: Some(12),
            tok_s: Some(50.0),
            folded_blocks: Some(serde_json::json!([{
                "mem_id": "m1",
                "kind": "read",
                "path": "src/lib.rs",
                "symbol": "main",
                "line_start": 1,
                "line_end": 1,
                "reason": "Milestone",
                "original_chars": 80,
                "saved_chars": 25
            }])),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    store::upsert_memory_blocks(
        &pool,
        &[block(
            "test",
            "read",
            "src/lib.rs",
            "main",
            "fn main() {}",
            None,
        )],
    )
    .await
    .unwrap();
    gw.report_fact(NewFact {
        project: "test".to_string(),
        subject: "src/lib.rs".to_string(),
        predicate: "implements".to_string(),
        value_json: serde_json::json!({"ok": true}),
        truth_status: "VERIFIED_TRUE".to_string(),
        depends_on_paths: vec!["src/lib.rs".to_string()],
        evidence_type: "test".to_string(),
        evidence_ref: "unit".to_string(),
    })
    .await
    .unwrap();

    let base = spawn_router(gw).await;
    let http = reqwest::Client::new();

    let projects: serde_json::Value = http
        .get(format!("{base}/v1/projects"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let entry = projects["projects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["project"] == "test")
        .expect("project listed");
    assert_eq!(entry["blocks"], 1);
    assert_eq!(entry["truth_facts"], 1);

    let sessions: serde_json::Value = http
        .get(format!("{base}/v1/sessions?project=test&limit=5"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let row = &sessions["sessions"][0];
    assert_eq!(row["message_count"], 1);
    assert_eq!(row["folded_count"], 1);
    assert_eq!(row["saved_chars"], 25);
    assert!((row["cache_hit_pct"].as_f64().unwrap() - 40.0).abs() < 1e-6);

    let blocks: serde_json::Value = http
        .get(format!("{base}/v1/blocks?project=test"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(blocks["blocks"][0]["source_kind"], "read");
    assert_eq!(blocks["blocks"][0]["has_embedding"], false);

    let ledger: serde_json::Value = http
        .get(format!("{base}/v1/truth?project=test&limit=10"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ledger["facts"].as_array().unwrap().len(), 1);
    assert_eq!(ledger["facts"][0]["predicate"], "implements");

    let answer: serde_json::Value = http
        .get(format!("{base}/v1/truth?subject=src/lib.rs&project=test"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(answer["current"]["predicate"], "implements");
}

#[sqlx::test(migrations = "../../migrations")]
async fn health_and_diagnostics_report_live_state_without_writing(pool: PgPool) {
    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/model"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "test-model"
        })))
        .mount(&mock)
        .await;

    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        upstream_url: format!("{}/v1", mock.uri()),
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());
    gw.register_watch_root("test", "/tmp/root-a");
    gw.register_watch_root("docs", "/tmp/root-b");
    store::upsert_memory_blocks(
        &pool,
        &[block("test", "prose", "notes.md", "", "text", None)],
    )
    .await
    .unwrap();

    let count = |sql: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, i64>(sql)
                .fetch_one(&pool)
                .await
                .unwrap()
        }
    };
    let before_blocks = count("SELECT COUNT(*) FROM memory_blocks").await;
    let before_facts = count("SELECT COUNT(*) FROM truth_facts").await;

    let base = spawn_router(gw).await;
    let http = reqwest::Client::new();

    let health: serde_json::Value = http
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["upstream_model"], "test-model");
    assert_eq!(health["embedding_pending_blocks"], 1);
    assert!(health["db_size_bytes"].as_i64().unwrap() > 0);
    assert_eq!(
        health["active_flags"]["watch_roots"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(health["active_flags"].get("refold_stride").is_some());

    let diag: serde_json::Value = http
        .post(format!("{base}/v1/diagnostics"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(diag["postgres"]["ok"].as_bool().unwrap());
    assert_eq!(diag["harrier"]["enabled"], false);
    assert_eq!(diag["tabby"]["model"], "test-model");
    assert!(diag["search"]["total_ms"].is_number());

    let after_blocks = count("SELECT COUNT(*) FROM memory_blocks").await;
    let after_facts = count("SELECT COUNT(*) FROM truth_facts").await;
    assert_eq!(
        before_blocks, after_blocks,
        "diagnostics wrote memory blocks"
    );
    assert_eq!(before_facts, after_facts, "diagnostics wrote truth facts");
}

#[sqlx::test(migrations = "../../migrations")]
async fn api_token_guards_data_routes_but_not_health_or_shell(pool: PgPool) {
    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        api_token: Some("test-token".to_string()),
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool);
    let base = spawn_router(gw).await;
    let http = reqwest::Client::new();

    assert_eq!(
        http.get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        http.get(format!("{base}/")).send().await.unwrap().status(),
        200
    );
    assert_eq!(
        http.get(format!("{base}/v1/projects"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        http.get(format!("{base}/v1/projects"))
            .bearer_auth("test-token")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        http.get(format!("{base}/v1/projects"))
            .bearer_auth("wrong-token")
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
}

// ── session cleanup, dedup, allowlist, graph links ─────────────────────────

#[sqlx::test(migrations = "../../migrations")]
async fn user_turns_are_deduplicated_until_answered(pool: PgPool) {
    let gw = gateway(pool.clone());
    let session = gw.ensure_session("test", "qwen4").await.unwrap();
    let empty = sfoltire_gateway::service::PruneOutcome::default();

    // An agent answers with a tool call: three HTTP round-trips, same prompt.
    for _ in 0..3 {
        gw.record_user_turn(session.id, "read the parser", &empty)
            .await
            .unwrap();
    }
    let rows = store::messages_for_session(&pool, session.id, 100)
        .await
        .unwrap();
    assert_eq!(rows.iter().filter(|m| m.role == "user").count(), 1);

    gw.record_assistant_turn(
        session.id,
        "the answer",
        None,
        &sfoltire_gateway::service::UsageReport::default(),
    )
    .await
    .unwrap();
    // A new turn with the same wording after the answer is a real new turn.
    gw.record_user_turn(session.id, "read the parser", &empty)
        .await
        .unwrap();
    let rows = store::messages_for_session(&pool, session.id, 100)
        .await
        .unwrap();
    assert_eq!(rows.iter().filter(|m| m.role == "user").count(), 2);
}

#[sqlx::test(migrations = "../../migrations")]
async fn delete_and_clear_session_endpoints(pool: PgPool) {
    let gw = gateway(pool.clone());
    let doomed = store::create_session(&pool, "test", "qwen4").await.unwrap();
    let old = store::create_session(&pool, "test", "qwen4").await.unwrap();
    let fresh = store::create_session(&pool, "test", "qwen4").await.unwrap();
    for session in [&doomed, &old, &fresh] {
        store::insert_message(
            &pool,
            &NewMessage {
                session_id: session.id,
                role: "user".to_string(),
                raw_content: "hello".to_string(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    }
    sqlx::query("UPDATE sessions SET updated_at = now() - interval '10 days' WHERE id = $1")
        .bind(old.id)
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "UPDATE messages SET created_at = now() - interval '10 days' WHERE session_id = $1",
    )
    .bind(old.id)
    .execute(&pool)
    .await
    .unwrap();

    let base = spawn_router(gw).await;
    let http = reqwest::Client::new();

    let response: serde_json::Value = http
        .delete(format!("{base}/v1/sessions/{}", doomed.id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(response["deleted"], true);
    assert!(store::get_session(&pool, doomed.id)
        .await
        .unwrap()
        .is_none());

    let response: serde_json::Value = http
        .post(format!("{base}/v1/sessions/clear"))
        .json(&serde_json::json!({ "project": "test", "older_than_days": 7 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(response["deleted"], 1);
    assert!(store::get_session(&pool, old.id).await.unwrap().is_none());
    assert!(store::get_session(&pool, fresh.id).await.unwrap().is_some());
}

#[sqlx::test(migrations = "../../migrations")]
async fn index_endpoint_refuses_roots_outside_the_allowlist(pool: PgPool) {
    let dir = std::env::temp_dir().join(format!("sfoltire-allow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config {
        project: "test".to_string(),
        embed_enabled: false,
        index_allowlist: vec![dir.clone()],
        ..Config::default()
    };
    let gw = Gateway::for_tests(cfg, pool.clone());
    let base = spawn_router(gw).await;
    let http = reqwest::Client::new();

    let outside = http
        .post(format!("{base}/v1/index"))
        .json(&serde_json::json!({ "root": "/", "project": "test" }))
        .send()
        .await
        .unwrap();
    assert_eq!(outside.status(), 400);

    let inside = http
        .post(format!("{base}/v1/index"))
        .json(&serde_json::json!({
            "root": dir.to_string_lossy(),
            "project": "test"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(inside.status(), 200);
    let _ = std::fs::remove_dir_all(&dir);
}

#[sqlx::test(migrations = "../../migrations")]
async fn connected_paths_walk_code_edges_both_directions(pool: PgPool) {
    let gw = gateway(pool.clone());
    let a = block(
        "test",
        "read",
        "src/parser.rs",
        "parse",
        "fn parse() {}",
        None,
    );
    let b = block(
        "test",
        "read",
        "src/transform.rs",
        "transform",
        "fn transform() {}",
        None,
    );
    let c = block(
        "test",
        "read",
        "src/unrelated.rs",
        "other",
        "fn other() {}",
        None,
    );
    let (a_id, b_id, c_id) = (a.mem_id.clone(), b.mem_id.clone(), c.mem_id.clone());
    store::upsert_memory_blocks(&pool, &[a, b, c])
        .await
        .unwrap();
    store::insert_edges(
        &pool,
        &[NewCodeEdge {
            project: "test".to_string(),
            src_mem_id: a_id.clone(),
            dst_mem_id: b_id.clone(),
            edge_kind: "import".to_string(),
            weight: 1.0,
        }],
    )
    .await
    .unwrap();

    let mut links = store::connected_paths(&pool, "test", &["src/parser.rs".to_string()])
        .await
        .unwrap();
    links.sort();
    assert_eq!(links, vec!["src/transform.rs".to_string()]);
    assert!(!links.contains(&"src/unrelated.rs".to_string()));
    let _ = (c_id, gw);
}

#[sqlx::test(migrations = "../../migrations")]
async fn delete_block_endpoint_removes_block_and_reports_not_found(pool: PgPool) {
    let gw = gateway(pool.clone());
    let sample = block(
        "test",
        "tool",
        "tool/output",
        "",
        "sample raw content for deletion",
        None,
    );
    let mem_id = sample.mem_id.clone();
    store::upsert_memory_blocks(&pool, &[sample]).await.unwrap();

    let base = spawn_router(gw).await;
    let http = reqwest::Client::new();

    let list: serde_json::Value = http
        .get(format!("{base}/v1/blocks?project=test"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let listed = list["blocks"].as_array().unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["mem_id"], mem_id);
    assert_eq!(
        listed[0]["char_len"],
        "sample raw content for deletion".len() as i64
    );

    let first = http
        .delete(format!("{base}/v1/blocks/{mem_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(first.status(), 200);
    let body: serde_json::Value = first.json().await.unwrap();
    assert_eq!(body["deleted"], true);
    assert_eq!(body["mem_id"], mem_id);

    let second = http
        .delete(format!("{base}/v1/blocks/{mem_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(second.status(), 404);
    assert!(store::get_memory_block(&pool, &mem_id)
        .await
        .unwrap()
        .is_none());
}
