//! Project indexer: files + symbols → `memory_blocks`, imports/calls →
//! `code_edges`, optionally embedded through the CPU service.
//!
//! Stage 2 adds two properties that the first pass did not have:
//!
//! * **incremental** — `indexed_files` remembers `(sha256, mtime, size)` per
//!   path, so a re-index only touches files whose contents actually changed and
//!   removes blocks/edges of deleted ones;
//! * **stable identity** — code blocks are keyed by `(project, path, name,
//!   ordinal)` instead of a content hash, so editing a function keeps the edges
//!   that point at it. Chat blocks stay content-addressed for DeLoop.
//!
//! Large symbols are split into overlapping sub-chunks before they reach the
//! embedding service, whose input cap is 512 tokens: without this the tail of a
//! 2k-line function would never be searchable by vector.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use ignore::WalkBuilder;
use sfoltire_core::{BlockKind, FoldedBlock};

use crate::db::models::{NewCodeEdge, NewMemoryBlock};
use crate::db::{store, truth};
use crate::error::GatewayError;
use crate::service::Gateway;
use crate::treesitter::{self, Language};

#[derive(Debug, Clone)]
pub struct IndexRequest {
    pub root: PathBuf,
    pub project: String,
    pub max_file_bytes: u64,
    pub embed: bool,
    /// Delete existing blocks (and cascading edges) for the project first.
    pub prune: bool,
    /// Re-read every file even when mtime and hash match.
    pub force: bool,
    /// Queue embeddings to the background worker instead of waiting (watcher).
    pub queue_embeddings: bool,
    /// Maximum characters per symbol chunk (~400 tokens of code).
    pub chunk_chars: usize,
    /// Characters repeated at the start of the next chunk so a split expression
    /// is still visible to the embedder.
    pub chunk_overlap: usize,
}

impl IndexRequest {
    pub fn new(root: impl Into<PathBuf>, project: impl Into<String>) -> Self {
        Self {
            root: root.into(),
            project: project.into(),
            max_file_bytes: 512 * 1024,
            embed: true,
            prune: false,
            force: false,
            queue_embeddings: false,
            chunk_chars: 1_600,
            chunk_overlap: 260,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IndexReport {
    pub files: usize,
    pub symbols: usize,
    pub blocks: usize,
    pub edges: usize,
    pub embedded: usize,
    pub skipped: usize,
    pub unchanged: usize,
    pub deleted: usize,
    pub stale_facts: usize,
    pub bytes: u64,
    pub elapsed_ms: u128,
}

const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    "site-packages",
    ".next",
    "coverage",
];

#[derive(Debug, Clone)]
struct SymbolIndex {
    name: String,
    mem_id: String,
    start_line: usize,
    end_line: usize,
}

struct ParsedUnit {
    path: String,
    mem_id: String,
    language: Language,
    symbols: Vec<SymbolIndex>,
    calls: Vec<treesitter::ParsedCall>,
    imports: Vec<treesitter::ParsedImport>,
    blocks: Vec<NewMemoryBlock>,
    content_sha256: Vec<u8>,
    mtime_ns: i64,
    size_bytes: i64,
}

/// Global resolver state: symbol name → (path, mem_id), and known file paths.
#[derive(Default)]
struct EdgeContext {
    symbols: HashMap<String, Vec<(String, String)>>,
    paths: Vec<String>,
}

// ── full / incremental project index ───────────────────────────────────────

pub async fn index_project(
    gateway: &Gateway,
    req: &IndexRequest,
) -> Result<IndexReport, GatewayError> {
    let started = Instant::now();
    let root = req.root.canonicalize().unwrap_or_else(|_| req.root.clone());
    if !root.is_dir() {
        return Err(GatewayError::bad_request(format!(
            "index root is not a directory: {}",
            root.display()
        )));
    }

    if req.prune {
        store::clear_project(&gateway.pool, &req.project).await?;
        tracing::info!(project = %req.project, "pruned project memory");
    }

    let known = if req.prune {
        Vec::new()
    } else {
        store::indexed_files(&gateway.pool, &req.project).await?
    };
    let mut states: HashMap<String, store::IndexedFile> =
        known.into_iter().map(|f| (f.path.clone(), f)).collect();
    let old_paths: HashSet<String> = states.keys().cloned().collect();

    let mut report = IndexReport::default();
    let mut units: Vec<ParsedUnit> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut changed_paths: Vec<String> = Vec::new();

    let walker = WalkBuilder::new(&root)
        .hidden(true)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(true)
        .filter_entry(|entry| {
            if entry.file_type().is_some_and(|t| t.is_dir()) {
                if let Some(name) = entry.file_name().to_str() {
                    if SKIP_DIRS.contains(&name) {
                        return false;
                    }
                }
            }
            true
        })
        .build();

    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                tracing::debug!(error = %e, "walk error");
                report.skipped += 1;
                continue;
            }
        };
        let path = entry.path();
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let Some(language) = Language::from_path(path) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            report.skipped += 1;
            continue;
        };
        if meta.len() > req.max_file_bytes {
            report.skipped += 1;
            continue;
        }
        let rel = rel_path(&root, path);
        seen_paths.insert(rel.clone());
        let mtime_ns = mtime_ns(&meta);

        // Fast path: size + mtime unchanged, no read, no hash, no parse.
        if !req.force {
            if let Some(state) = states.get(&rel) {
                if state.size_bytes == meta.len() as i64 && state.mtime_ns == mtime_ns {
                    report.unchanged += 1;
                    continue;
                }
            }
        }

        let Ok(bytes) = std::fs::read(path) else {
            report.skipped += 1;
            continue;
        };
        let hash = FoldedBlock::content_hash(&String::from_utf8_lossy(&bytes));
        let hash_bytes = hex::decode(&hash).unwrap_or_default();

        // Contents identical but mtime changed (touch, checkout): refresh the
        // index state without re-parsing or touching memory.
        if !req.force {
            if let Some(state) = states.get(&rel) {
                if state.content_sha256 == hash_bytes {
                    store::upsert_indexed_file(
                        &gateway.pool,
                        &req.project,
                        &rel,
                        &hash_bytes,
                        mtime_ns,
                        meta.len() as i64,
                    )
                    .await?;
                    report.unchanged += 1;
                    continue;
                }
            }
        }

        let Ok(source) = String::from_utf8(bytes) else {
            report.skipped += 1;
            continue;
        };
        report.bytes += source.len() as u64;
        let unit = parse_unit(
            &rel,
            &source,
            language,
            &req.project,
            mtime_ns,
            meta.len() as i64,
            req,
        );
        report.files += 1;
        report.symbols += unit.symbols.len();
        report.blocks += unit.blocks.len();
        changed_paths.push(rel.clone());
        units.push(unit);
        states.remove(&rel);

        if report.files % 25 == 0 {
            tracing::info!(files = report.files, blocks = report.blocks, "indexing…");
        }
    }

    // Files that vanished from disk since the last index.
    let mut deleted_paths: Vec<String> = Vec::new();
    for path in old_paths.difference(&seen_paths) {
        if states.contains_key(path) {
            store::delete_file(&gateway.pool, &req.project, path).await?;
            deleted_paths.push(path.clone());
            report.deleted += 1;
        }
    }

    let mut ctx = EdgeContext {
        paths: seen_paths.iter().cloned().collect(),
        ..Default::default()
    };
    // Unchanged files keep their symbol rows; re-parsed paths are replaced.
    if !req.prune {
        for (path, symbol, mem_id, _, _) in store::symbol_rows(&gateway.pool, &req.project).await? {
            if !units.iter().any(|u| u.path == path) {
                ctx.symbols.entry(symbol).or_default().push((path, mem_id));
            }
        }
    }
    for unit in &units {
        for symbol in &unit.symbols {
            ctx.symbols
                .entry(symbol.name.clone())
                .or_default()
                .push((unit.path.clone(), symbol.mem_id.clone()));
        }
    }

    // Two phases: every file's blocks must exist before any edge points at
    // them. A single interleaved pass violates `code_edges_dst_mem_id_fkey`
    // whenever a file imports a module that sorts later in the walk.
    let mut blocks: Vec<NewMemoryBlock> = Vec::new();
    for unit in &units {
        blocks.extend(persist_unit_blocks(gateway, req, unit).await?);
    }
    for unit in &units {
        report.edges += persist_unit_edges(gateway, req, unit, &ctx).await?;
    }

    if req.embed {
        report.embedded = if req.queue_embeddings {
            queue_embeddings(gateway, &blocks)
        } else {
            embed_sync(gateway, &blocks).await
        };
    }

    report.stale_facts = propagate(
        root.as_path(),
        gateway,
        &req.project,
        &changed_paths,
        &deleted_paths,
    )
    .await?;

    report.elapsed_ms = started.elapsed().as_millis();
    Ok(report)
}

/// Incrementally re-index one file (used by `watch`). Returns a report whose
/// `files` is 0 when the file was unchanged or could not be parsed.
pub async fn index_file(
    gateway: &Gateway,
    req: &IndexRequest,
    path: &Path,
) -> Result<IndexReport, GatewayError> {
    let started = Instant::now();
    let root = req.root.canonicalize().unwrap_or_else(|_| req.root.clone());
    let rel = rel_path(&root, path);
    let mut report = IndexReport::default();

    if !path.is_file() {
        return remove_file(gateway, req, path).await;
    }
    let Some(language) = Language::from_path(path) else {
        return Ok(report);
    };
    let Ok(meta) = std::fs::metadata(path) else {
        return Ok(report);
    };
    if meta.len() > req.max_file_bytes {
        report.skipped = 1;
        return Ok(report);
    }
    let Ok(bytes) = std::fs::read(path) else {
        report.skipped = 1;
        return Ok(report);
    };
    let Ok(source) = String::from_utf8(bytes) else {
        report.skipped = 1;
        return Ok(report);
    };
    let hash_bytes = hex::decode(FoldedBlock::content_hash(&source)).unwrap_or_default();
    let mtime_ns = mtime_ns(&meta);

    if !req.force {
        let states = store::indexed_files(&gateway.pool, &req.project).await?;
        if let Some(state) = states.iter().find(|s| s.path == rel) {
            if state.content_sha256 == hash_bytes && state.mtime_ns == mtime_ns {
                report.unchanged = 1;
                return Ok(report);
            }
        }
    }

    let unit = parse_unit(
        &rel,
        &source,
        language,
        &req.project,
        mtime_ns,
        meta.len() as i64,
        req,
    );
    report.files = 1;
    report.symbols = unit.symbols.len();
    report.blocks = unit.blocks.len();
    report.bytes = source.len() as u64;

    // Resolver state: DB symbols for every other file, fresh symbols for this
    // one. Re-reads are avoided; a newly added cross-file symbol is picked up
    // the next time its caller's file changes.
    let mut ctx = EdgeContext {
        paths: store::project_paths(&gateway.pool, &req.project)
            .await?
            .into_iter()
            .collect(),
        ..Default::default()
    };
    if !ctx.paths.iter().any(|p| p == &rel) {
        ctx.paths.push(rel.clone());
    }
    for (path, symbol, mem_id, _, _) in store::symbol_rows(&gateway.pool, &req.project).await? {
        if path != rel {
            ctx.symbols.entry(symbol).or_default().push((path, mem_id));
        }
    }
    for symbol in &unit.symbols {
        ctx.symbols
            .entry(symbol.name.clone())
            .or_default()
            .push((rel.clone(), symbol.mem_id.clone()));
    }

    let blocks = persist_unit_blocks(gateway, req, &unit).await?;
    report.edges = persist_unit_edges(gateway, req, &unit, &ctx).await?;
    if req.embed {
        report.embedded = if req.queue_embeddings {
            queue_embeddings(gateway, &blocks)
        } else {
            embed_sync(gateway, &blocks).await
        };
    }
    report.stale_facts = propagate(root.as_path(), gateway, &req.project, &[rel], &[]).await?;
    report.elapsed_ms = started.elapsed().as_millis();
    Ok(report)
}

pub async fn remove_file(
    gateway: &Gateway,
    req: &IndexRequest,
    path: &Path,
) -> Result<IndexReport, GatewayError> {
    let root = req.root.canonicalize().unwrap_or_else(|_| req.root.clone());
    let rel = rel_path(&root, path);
    let removed = store::delete_file(&gateway.pool, &req.project, &rel).await?;
    let stale = propagate(root.as_path(), gateway, &req.project, &[], &[rel]).await?;
    Ok(IndexReport {
        deleted: usize::from(removed > 0),
        stale_facts: stale,
        ..Default::default()
    })
}

// ── parsing + chunking ─────────────────────────────────────────────────────

fn parse_unit(
    rel: &str,
    source: &str,
    language: Language,
    project: &str,
    mtime_ns: i64,
    size_bytes: i64,
    req: &IndexRequest,
) -> ParsedUnit {
    let parsed = treesitter::parse(language, source);
    let file_id = FoldedBlock::file_mem_id(project, rel);
    let total_lines = source.lines().count().max(1);
    let mut blocks = Vec::new();

    blocks.push(NewMemoryBlock {
        mem_id: file_id.clone(),
        project: project.to_string(),
        source_kind: BlockKind::Read.as_str().to_string(),
        path: rel.to_string(),
        symbol: String::new(),
        line_start: 1,
        line_end: total_lines as i32,
        raw_content: source.to_string(),
        folded_summary: format!("{} ({} lines, {})", rel, total_lines, language.as_str()),
        content_sha256: hex::decode(FoldedBlock::content_hash(source)).unwrap_or_default(),
        embedding: None,
        priority: 0.4,
    });

    let mut symbols = Vec::new();
    let mut ordinals: HashMap<String, usize> = HashMap::new();
    for symbol in &parsed.symbols {
        let start = symbol.start_byte.min(source.len());
        let end = symbol.end_byte.min(source.len());
        if start >= end {
            continue;
        }
        let content = &source[start..end];
        if content.trim().is_empty() || content.len() > req.max_file_bytes as usize {
            continue;
        }
        let ordinal = *ordinals.entry(symbol.name.clone()).or_insert(0);
        *ordinals.get_mut(&symbol.name).unwrap() += 1;
        let main_id = FoldedBlock::symbol_mem_id(project, rel, &symbol.name, ordinal);
        let chunks = split_chunks(content, req.chunk_chars.max(400), req.chunk_overlap);
        let chunk_total = chunks.len();

        for (chunk_idx, range) in chunks.iter().enumerate() {
            let mem_id = if chunk_idx == 0 {
                main_id.clone()
            } else {
                FoldedBlock::symbol_chunk_mem_id(project, rel, &symbol.name, ordinal, chunk_idx)
            };
            let body = &content[range.start..range.end];
            let line_start = symbol.start_line + line_at(content, range.start) - 1;
            let line_end = symbol.start_line + line_at(content, range.end.saturating_sub(1)) - 1;
            let suffix = if chunk_total > 1 {
                format!(" [chunk {}/{}]", chunk_idx + 1, chunk_total)
            } else {
                String::new()
            };
            blocks.push(NewMemoryBlock {
                mem_id,
                project: project.to_string(),
                source_kind: BlockKind::Read.as_str().to_string(),
                path: rel.to_string(),
                symbol: if chunk_idx == 0 {
                    symbol.name.clone()
                } else {
                    format!("{}#{}", symbol.name, chunk_idx + 1)
                },
                line_start: line_start as i32,
                line_end: line_end as i32,
                raw_content: body.to_string(),
                folded_summary: format!(
                    "{} {}{} — {}:{}-{}",
                    symbol.kind, symbol.name, suffix, rel, line_start, line_end
                ),
                content_sha256: hex::decode(FoldedBlock::content_hash(body)).unwrap_or_default(),
                embedding: None,
                priority: if chunk_idx == 0 { 1.0 } else { 0.8 },
            });
        }

        symbols.push(SymbolIndex {
            name: symbol.name.clone(),
            mem_id: main_id,
            start_line: symbol.start_line,
            end_line: symbol.end_line,
        });
    }

    ParsedUnit {
        path: rel.to_string(),
        mem_id: file_id,
        language,
        symbols,
        calls: parsed.calls,
        imports: parsed.imports,
        blocks,
        content_sha256: hex::decode(FoldedBlock::content_hash(source)).unwrap_or_default(),
        mtime_ns,
        size_bytes,
    }
}

/// Split a symbol body into overlapping chunks, preferring line boundaries.
/// Returns byte ranges that always fall on UTF-8 boundaries and never overlap
/// themselves (the next chunk starts before the previous end).
fn split_chunks(s: &str, max_chars: usize, overlap_chars: usize) -> Vec<std::ops::Range<usize>> {
    let max_bytes = max_chars.max(400);
    if s.len() <= max_bytes {
        return std::iter::once(0..s.len()).collect();
    }
    let overlap = overlap_chars.min(max_bytes / 2);
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < s.len() {
        let mut end = (start + max_bytes).min(s.len());
        while end > start && !s.is_char_boundary(end) {
            end -= 1;
        }
        // Prefer the last newline in the final quarter so we do not split a line.
        if end < s.len() {
            let floor = start + max_bytes * 3 / 4;
            if let Some(pos) = s[start..end].rfind('\n') {
                if start + pos > floor {
                    end = start + pos + 1;
                }
            }
        }
        ranges.push(start..end);
        if end >= s.len() {
            break;
        }
        let mut next = end.saturating_sub(overlap);
        while next < s.len() && !s.is_char_boundary(next) {
            next += 1;
        }
        if next <= start {
            next = end;
        }
        start = next;
    }
    ranges
}

fn line_at(s: &str, byte: usize) -> usize {
    1 + s[..byte.min(s.len())]
        .bytes()
        .filter(|b| *b == b'\n')
        .count()
}

// ── persistence + edges ────────────────────────────────────────────────────

async fn persist_unit_blocks(
    gateway: &Gateway,
    req: &IndexRequest,
    unit: &ParsedUnit,
) -> Result<Vec<NewMemoryBlock>, GatewayError> {
    let keep: Vec<String> = unit.blocks.iter().map(|b| b.mem_id.clone()).collect();

    let mut tx = gateway.pool.begin().await?;
    store::delete_blocks_except(&mut *tx, &req.project, &unit.path, &keep).await?;
    for chunk in unit.blocks.chunks(200) {
        store::upsert_memory_blocks(&mut *tx, chunk).await?;
    }
    tx.commit().await?;

    Ok(unit.blocks.clone())
}

async fn persist_unit_edges(
    gateway: &Gateway,
    req: &IndexRequest,
    unit: &ParsedUnit,
    ctx: &EdgeContext,
) -> Result<usize, GatewayError> {
    let edges = build_edges(req, unit, ctx);

    let mut tx = gateway.pool.begin().await?;
    store::delete_outgoing_edges(&mut *tx, &req.project, &unit.path).await?;
    for chunk in edges.chunks(500) {
        store::insert_edges(&mut *tx, chunk).await?;
    }
    // `indexed_files` is committed only after the edges: a crash between the
    // two phases must leave the file looking unindexed so the next run reparses
    // it instead of skipping it with a dangling graph.
    store::upsert_indexed_file(
        &mut *tx,
        &req.project,
        &unit.path,
        &unit.content_sha256,
        unit.mtime_ns,
        unit.size_bytes,
    )
    .await?;
    tx.commit().await?;

    Ok(edges.len())
}

fn build_edges(req: &IndexRequest, unit: &ParsedUnit, ctx: &EdgeContext) -> Vec<NewCodeEdge> {
    let mut edges: Vec<NewCodeEdge> = Vec::new();
    let mut index: HashMap<(String, String, String), usize> = HashMap::new();
    let mut push = |src: &str, dst: &str, kind: &str, weight: f32| {
        if src == dst {
            return;
        }
        let key = (src.to_string(), dst.to_string(), kind.to_string());
        if let Some(&i) = index.get(&key) {
            edges[i].weight = edges[i].weight.max(weight);
            return;
        }
        index.insert(key, edges.len());
        edges.push(NewCodeEdge {
            project: req.project.clone(),
            src_mem_id: src.to_string(),
            dst_mem_id: dst.to_string(),
            edge_kind: kind.to_string(),
            weight,
        });
    };

    for symbol in &unit.symbols {
        push(&unit.mem_id, &symbol.mem_id, "define", 2.0);
        push(&symbol.mem_id, &unit.mem_id, "define", 1.0);
    }

    for import in &unit.imports {
        if let Some(target) =
            treesitter::resolve_module(&unit.path, &import.module, &ctx.paths, unit.language)
        {
            let target_id = FoldedBlock::file_mem_id(&req.project, &target);
            push(&unit.mem_id, &target_id, "import", 1.5);
        }
    }

    for call in &unit.calls {
        let caller = unit
            .symbols
            .iter()
            .filter(|s| s.start_line <= call.line && call.line <= s.end_line)
            .min_by_key(|s| s.end_line.saturating_sub(s.start_line))
            .or_else(|| unit.symbols.first());
        let Some(caller) = caller else {
            continue;
        };
        let target = ctx.symbols.get(&call.callee).and_then(|candidates| {
            candidates
                .iter()
                .find(|(path, _)| *path == unit.path)
                .or_else(|| candidates.first())
        });
        if let Some((_, target_id)) = target {
            push(&caller.mem_id, target_id, "call", 2.0);
        }
    }

    edges
}

// ── embeddings ─────────────────────────────────────────────────────────────

fn queue_embeddings(gateway: &Gateway, blocks: &[NewMemoryBlock]) -> usize {
    let Some(tx) = &gateway.embed_tx else {
        return 0;
    };
    let mut queued = 0;
    for block in blocks {
        let job = crate::embed::EmbedJob {
            mem_id: block.mem_id.clone(),
            text: block.text_for_embedding(),
        };
        if tx.try_send(job).is_ok() {
            queued += 1;
        }
    }
    queued
}

async fn embed_sync(gateway: &Gateway, blocks: &[NewMemoryBlock]) -> usize {
    let Some(client) = &gateway.embed else {
        return 0;
    };
    let texts: Vec<(String, String)> = blocks
        .iter()
        .map(|b| (b.mem_id.clone(), b.text_for_embedding()))
        .collect();
    let mut embedded = 0;
    for chunk in texts.chunks(32) {
        let inputs: Vec<String> = chunk.iter().map(|(_, t)| t.clone()).collect();
        match client.embed_documents(&inputs).await {
            Ok(vectors) => {
                for ((mem_id, _), vector) in chunk.iter().zip(vectors.iter()) {
                    let hv = pgvector::HalfVector::from_f32_slice(vector);
                    if let Err(e) = store::set_embedding(&gateway.pool, mem_id, &hv).await {
                        tracing::warn!(error = %e, mem_id = %mem_id, "failed to store embedding");
                    } else {
                        embedded += 1;
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "embedding batch failed during index");
                break;
            }
        }
    }
    embedded
}

// ── helpers ────────────────────────────────────────────────────────────────

async fn propagate(
    root: &Path,
    gateway: &Gateway,
    project: &str,
    changed: &[String],
    deleted: &[String],
) -> Result<usize, GatewayError> {
    if changed.is_empty() && deleted.is_empty() {
        return Ok(0);
    }
    // Facts may store paths relative (`src/lib.rs`) or anchored to the root.
    // Both spellings are handed to the ledger so either convention matches.
    let mut paths: Vec<String> = Vec::new();
    for rel in changed.iter().chain(deleted.iter()) {
        paths.push(rel.clone());
        paths.push(root.join(rel).to_string_lossy().to_string());
    }
    paths.sort();
    paths.dedup();
    let ids = truth::propagate_stale(&gateway.pool, project, &paths).await?;
    if !ids.is_empty() {
        tracing::info!(
            project,
            facts = ids.len(),
            files = changed.len() + deleted.len(),
            "marked facts STALE after reindex"
        );
    }
    Ok(ids.len())
}

fn rel_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Path filter shared by the full walker and the watcher: recognised language,
/// and no skipped directory anywhere in the path (a deleted file no longer has
/// walker metadata, so the component check has to happen here).
pub(crate) fn is_source_path(path: &Path) -> bool {
    if path.components().any(|component| {
        component
            .as_os_str()
            .to_str()
            .is_some_and(|name| SKIP_DIRS.contains(&name))
    }) {
        return false;
    }
    Language::from_path(path).is_some()
}

fn mtime_ns(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_symbols_are_one_chunk() {
        let ranges = split_chunks("fn main() {}", 1_600, 260);
        assert_eq!(ranges, vec![0..12]);
    }

    #[test]
    fn long_symbols_are_split_with_overlap_and_stay_inside_the_input() {
        let mut source = String::from("fn huge() {\n");
        for i in 0..600 {
            source.push_str(&format!("    let value_{i} = compute({i}) + {i};\n"));
        }
        source.push_str("}\n");
        let ranges = split_chunks(&source, 1_600, 260);
        assert!(ranges.len() > 1, "expected chunking, got {ranges:?}");
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges.last().unwrap().end, source.len());
        for window in ranges.windows(2) {
            assert!(window[1].start < window[0].end, "chunks must overlap");
            assert!(window[1].start >= window[0].start);
        }
        for range in &ranges {
            assert!(range.end > range.start);
            assert!(range.end - range.start <= 1_600);
            assert!(source.is_char_boundary(range.start));
            assert!(source.is_char_boundary(range.end));
            assert!(!source[range.clone()].trim().is_empty());
        }
    }

    #[test]
    fn chunking_never_splits_a_utf8_codepoint() {
        let source = "é".repeat(2_000);
        for range in split_chunks(&source, 1_600, 260) {
            assert!(source.is_char_boundary(range.start));
            assert!(source.is_char_boundary(range.end));
        }
    }

    #[test]
    fn oversized_symbols_get_chunk_ids_and_line_ranges() {
        let mut source = String::from("pub fn big() {\n");
        for i in 0..400 {
            source.push_str(&format!("    let x_{i} = {i};\n"));
        }
        source.push_str("}\n");
        let req = IndexRequest::new("/tmp", "proj");
        let unit = parse_unit(
            "src/big.rs",
            &source,
            Language::Rust,
            "proj",
            1,
            source.len() as i64,
            &req,
        );
        let chunks: Vec<_> = unit
            .blocks
            .iter()
            .filter(|b| b.symbol.starts_with("big#") || b.symbol == "big")
            .collect();
        assert!(chunks.len() > 1, "expected >1 chunk, got {}", chunks.len());
        let main = chunks.iter().find(|b| b.symbol == "big").unwrap();
        assert_eq!(
            main.mem_id,
            FoldedBlock::symbol_mem_id("proj", "src/big.rs", "big", 0)
        );
        let mut ids: HashSet<String> = HashSet::new();
        for (i, chunk) in chunks.iter().enumerate() {
            assert!(
                ids.insert(chunk.mem_id.clone()),
                "duplicate chunk id at {i}"
            );
            assert!(chunk.line_start >= 1);
            assert!(chunk.line_end >= chunk.line_start);
        }
        // Chunk 0 is the edge target; continuations use their own ids.
        assert!(chunks.iter().skip(1).all(|b| b.symbol.contains('#')));
    }
}
