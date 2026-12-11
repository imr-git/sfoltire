//! Filesystem watcher: incremental reindex with debouncing.
//!
//! `notify` delivers one event per write syscall, and editors save a file with
//! several (`write`, `chmod`, `rename`). Reindexing on every event would parse
//! and embed the same file three times. Events are therefore collected until
//! the filesystem is quiet for `debounce` (300 ms), with a hard cap so a
//! continuously-written directory still makes progress.
//!
//! Only source files recognised by tree-sitter are touched; the same directory
//! skip-list as the full indexer applies. A path that no longer exists is
//! routed to `indexer::remove_file`, which also propagates `STALE` to any truth
//! fact that depended on it.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use notify::{EventKind, RecursiveMode, Watcher};

use crate::error::GatewayError;
use crate::indexer::{self, IndexRequest};
use crate::service::Gateway;

/// Maximum time events are coalesced before the batch is processed anyway.
const MAX_BATCH: Duration = Duration::from_secs(2);

pub struct WatchOptions {
    pub root: PathBuf,
    pub project: String,
    pub debounce: Duration,
    /// Embed new chunks through `:8082` (queued, never blocking the event loop).
    pub embed: bool,
}

impl WatchOptions {
    pub fn new(root: impl Into<PathBuf>, project: impl Into<String>) -> Self {
        Self {
            root: root.into(),
            project: project.into(),
            debounce: Duration::from_millis(300),
            embed: true,
        }
    }
}

/// One `--watch` value after parsing: `DIR` or `DIR:PROJECT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchTarget {
    pub root: PathBuf,
    pub project: String,
}

/// Parse a `--watch` / `SFOLTIRE_WATCH` entry.
///
/// A trailing `:project` suffix is honoured only when it looks like a project
/// namespace (letters, digits, `_`, `-`, `.`), so ordinary paths that happen to
/// contain a colon keep working. Everything else falls back to the process
/// default project.
pub fn parse_target(spec: &str, default_project: &str) -> WatchTarget {
    let spec = spec.trim();
    if let Some((root, project)) = spec.rsplit_once(':') {
        let looks_like_project = !project.is_empty()
            && project
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
        if !root.is_empty() && looks_like_project {
            return WatchTarget {
                root: PathBuf::from(root),
                project: project.to_string(),
            };
        }
    }
    WatchTarget {
        root: PathBuf::from(spec),
        project: default_project.to_string(),
    }
}

/// Index everything once, then follow the filesystem forever.
///
/// The initial pass is what makes the watcher useful after a restart: it picks
/// up files edited while the process was down and removes rows for files that
/// disappeared, instead of trusting a stale `indexed_files` table.
pub async fn run(gateway: Gateway, opts: WatchOptions) -> Result<(), GatewayError> {
    let mut req = IndexRequest::new(opts.root.clone(), opts.project.clone());
    req.embed = opts.embed;
    req.queue_embeddings = opts.embed;
    let report = indexer::index_project(&gateway, &req).await?;
    tracing::info!(
        project = %opts.project,
        files = report.files,
        unchanged = report.unchanged,
        deleted = report.deleted,
        blocks = report.blocks,
        edges = report.edges,
        ms = report.elapsed_ms,
        "initial watch index complete"
    );
    follow(gateway, opts).await
}

/// Watch without an initial scan (used by `serve --watch` when the caller has
/// already indexed).
pub async fn follow(gateway: Gateway, opts: WatchOptions) -> Result<(), GatewayError> {
    let root = opts
        .root
        .canonicalize()
        .unwrap_or_else(|_| opts.root.clone());
    if !root.is_dir() {
        return Err(GatewayError::bad_request(format!(
            "watch root is not a directory: {}",
            root.display()
        )));
    }

    let (raw_tx, mut raw_rx) = tokio::sync::mpsc::unbounded_channel::<PathBuf>();
    let mut watcher =
        notify::recommended_watcher(move |result: notify::Result<notify::Event>| match result {
            Ok(event) => {
                if !matches!(
                    event.kind,
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
                ) {
                    return;
                }
                for path in event.paths {
                    // Cheapest filter first: every editor writes lockfiles,
                    // swap files and build artifacts that would otherwise cost
                    // a wakeup, a debounce and a stat per event.
                    if indexer::is_source_path(&path) {
                        let _ = raw_tx.send(path);
                    }
                }
            }
            Err(error) => tracing::warn!(%error, "watch event error"),
        })
        .map_err(|e| GatewayError::Config(format!("cannot create filesystem watcher: {e}")))?;
    watcher
        .watch(&root, RecursiveMode::Recursive)
        .map_err(|e| GatewayError::Config(format!("cannot watch {}: {e}", root.display())))?;

    let mut req = IndexRequest::new(root.clone(), opts.project.clone());
    req.embed = opts.embed;
    req.queue_embeddings = opts.embed;

    tracing::info!(
        project = %opts.project,
        root = %root.display(),
        debounce_ms = opts.debounce.as_millis(),
        "watching for changes"
    );

    while let Some(first) = raw_rx.recv().await {
        let mut pending: BTreeSet<PathBuf> = BTreeSet::new();
        pending.insert(first);
        let deadline = Instant::now() + MAX_BATCH;
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let wait = opts.debounce.min(deadline - now);
            match tokio::time::timeout(wait, raw_rx.recv()).await {
                Ok(Some(path)) => {
                    pending.insert(path);
                }
                Ok(None) => return Ok(()),
                Err(_) => break,
            }
        }

        let started = Instant::now();
        let mut changed = 0usize;
        let mut deleted = 0usize;
        let mut stale = 0usize;
        for path in pending {
            if !indexer::is_source_path(&path) {
                continue;
            }
            let result = if path.is_file() {
                indexer::index_file(&gateway, &req, &path).await
            } else {
                indexer::remove_file(&gateway, &req, &path).await
            };
            match result {
                Ok(report) => {
                    changed += report.files;
                    deleted += report.deleted;
                    stale += report.stale_facts;
                }
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "incremental reindex failed")
                }
            }
        }
        if changed + deleted > 0 {
            tracing::info!(
                project = %opts.project,
                changed,
                deleted,
                stale_facts = stale,
                ms = started.elapsed().as_millis(),
                "incremental reindex"
            );
        }
    }
    Ok(())
}

/// Test seam: the filter that decides which event paths reach the indexer.
pub fn accepts(path: &Path) -> bool {
    indexer::is_source_path(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_build_directories_and_unknown_extensions() {
        assert!(accepts(Path::new("/repo/src/lib.rs")));
        assert!(accepts(Path::new("/repo/web/app.tsx")));
        assert!(!accepts(Path::new("/repo/target/debug/lib.rs")));
        assert!(!accepts(Path::new("/repo/node_modules/pkg/index.js")));
        assert!(!accepts(Path::new("/repo/README.md")));
        assert!(!accepts(Path::new("/repo/.git/config")));
    }

    #[test]
    fn watch_specs_support_project_suffixes_and_plain_paths() {
        let named = parse_target("/srv/repo:evorepair", "sfoltire");
        assert_eq!(named.root, PathBuf::from("/srv/repo"));
        assert_eq!(named.project, "evorepair");

        let plain = parse_target("/srv/repo", "sfoltire");
        assert_eq!(plain.root, PathBuf::from("/srv/repo"));
        assert_eq!(plain.project, "sfoltire");

        // A colon that is not a project suffix stays part of the path.
        let weird = parse_target("/srv/a:b/c", "sfoltire");
        assert_eq!(weird.root, PathBuf::from("/srv/a:b/c"));
        assert_eq!(weird.project, "sfoltire");
    }
}
