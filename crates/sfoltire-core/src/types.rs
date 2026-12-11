use serde::{Deserialize, Serialize};

/// What produced a memory block. Mirrors the `memory_blocks.source_kind` CHECK
/// constraint in `migrations/001_init.sql`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockKind {
    Read,
    Bash,
    Think,
    Prose,
    Tool,
    Folded,
}

impl BlockKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Bash => "bash",
            Self::Think => "think",
            Self::Prose => "prose",
            Self::Tool => "tool",
            Self::Folded => "folded",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "read" => Self::Read,
            "bash" => Self::Bash,
            "think" => Self::Think,
            "prose" => Self::Prose,
            "tool" => Self::Tool,
            "folded" => Self::Folded,
            _ => return None,
        })
    }

    /// How many characters a block of this kind may occupy in the live context
    /// before ReFold considers folding it.
    pub fn inline_budget(self, cfg: &crate::refold::RefoldConfig) -> usize {
        match self {
            Self::Tool | Self::Bash => cfg.max_inline_chars,
            Self::Read => cfg.max_inline_chars,
            Self::Think => cfg.max_think_chars,
            Self::Prose | Self::Folded => cfg.max_inline_chars,
        }
    }
}

/// Width of the content address, in hex characters (64 bits).
pub const MEM_ID_HEX_LEN: usize = 16;

/// A block that has been folded out of the live context.
///
/// `mem_id` is content-addressed (`mem:` + first 16 hex chars of SHA-256 over the
/// raw content), which makes folding idempotent: folding the same terminal output
/// twice yields the same id and therefore the same `memory_blocks` row.
///
/// 64 bits, not 32: a 32-bit namespace starts colliding around 77k blocks (the
/// birthday bound), and a collision would silently merge two unrelated blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldedBlock {
    pub mem_id: String,
    pub kind: BlockKind,
    pub path: String,
    pub symbol: String,
    pub line_start: i32,
    pub line_end: i32,
    pub raw_content: String,
    /// Canonicalised extractive summary (first lines, ANSI/progress stripped).
    pub summary: String,
    /// Characters preserved verbatim because they carry symbols (code/JSON).
    pub kept_symbols: Vec<String>,
    /// SHA-256 of `raw_content`, lowercase hex.
    pub content_sha256: String,
}

impl FoldedBlock {
    /// The one-line DeLoop stub that replaces the block in the live context.
    ///
    /// Shape: `[folded:tool 412L 18234C -> mem:1a2b3c4d5e6f7a8b]` followed by the
    /// preserved symbol lines (if any) inside a fenced block so the model can
    /// still reason about structure without re-reading everything.
    pub fn stub(&self) -> String {
        let mut out = format!(
            "[folded:{} {}L {}C -> {}]",
            self.kind.as_str(),
            Self::line_count(&self.raw_content),
            self.raw_content.len(),
            self.mem_id,
        );
        for line in &self.kept_symbols {
            out.push('\n');
            out.push_str(line);
        }
        out
    }

    pub fn content_hash(raw: &str) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(raw.as_bytes());
        hex::encode(h.finalize())
    }

    pub fn mem_id_for(raw: &str) -> String {
        Self::mem_id_for_salted(raw, "")
    }

    /// Content-addressed id, salted by project namespace.
    pub fn mem_id_for_salted(raw: &str, salt: &str) -> String {
        if salt.is_empty() {
            let hash = Self::content_hash(raw);
            return format!("mem:{}", &hash[..MEM_ID_HEX_LEN]);
        }
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(salt.as_bytes());
        h.update([0u8]);
        h.update(raw.as_bytes());
        let hash = hex::encode(h.finalize());
        format!("mem:{}", &hash[..MEM_ID_HEX_LEN])
    }

    pub fn line_count(raw: &str) -> i32 {
        if raw.is_empty() {
            0
        } else {
            raw.lines().count() as i32
        }
    }

    /// Identity of an indexed file: stable across edits of its contents.
    ///
    /// Chat blocks are content-addressed (folding the same output twice must
    /// yield the same id), but code blocks must not be: if editing a function
    /// changed its `mem_id`, every `code_edges` row pointing at it would be
    /// deleted by the foreign key on the next incremental reindex, and the
    /// caller would not be re-read. Identity is `(project, path)`.
    pub fn file_mem_id(project: &str, path: &str) -> String {
        Self::code_id(project, path, "file", "", 0, 0)
    }

    /// Identity of a symbol inside a file: `(project, path, name, ordinal)`.
    ///
    /// The ordinal disambiguates repeated names in one file (two `new()`
    /// methods in different `impl` blocks). Line numbers are deliberately not
    /// part of it: they move on every unrelated edit.
    pub fn symbol_mem_id(project: &str, path: &str, name: &str, ordinal: usize) -> String {
        Self::symbol_chunk_mem_id(project, path, name, ordinal, 0)
    }

    /// Identity of one sub-chunk of a large symbol. Chunk 0 is the symbol's
    /// canonical id (the target of `code_edges`); 1..n are retrieval-only
    /// continuations.
    pub fn symbol_chunk_mem_id(
        project: &str,
        path: &str,
        name: &str,
        ordinal: usize,
        chunk: usize,
    ) -> String {
        Self::code_id(project, path, "symbol", name, ordinal, chunk)
    }

    fn code_id(
        project: &str,
        path: &str,
        tag: &str,
        name: &str,
        ordinal: usize,
        chunk: usize,
    ) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(project.as_bytes());
        h.update([0u8]);
        h.update(path.as_bytes());
        h.update([0u8]);
        h.update(tag.as_bytes());
        h.update([0u8]);
        h.update(name.as_bytes());
        h.update([0u8]);
        h.update((ordinal as u64).to_le_bytes());
        h.update((chunk as u64).to_le_bytes());
        let hash = hex::encode(h.finalize());
        format!("mem:{}", &hash[..MEM_ID_HEX_LEN])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_ids_are_wide_enough_to_scale() {
        // 32-bit ids collide with ~95% probability at 5k blocks (birthday
        // bound); the bench exposed exactly that. 64-bit ids must not.
        let mut ids = std::collections::HashSet::new();
        for i in 0..20_000 {
            let id = FoldedBlock::mem_id_for(&format!("block body {i}"));
            assert_eq!(id.len(), 4 + MEM_ID_HEX_LEN);
            assert!(ids.insert(id), "collision at row {i}");
        }
    }

    #[test]
    fn code_ids_survive_body_edits_and_are_scoped_by_path() {
        // Identity must not depend on the body: an edit keeps incoming edges.
        let before = FoldedBlock::symbol_mem_id("p", "src/a.rs", "run", 0);
        let after = FoldedBlock::symbol_mem_id("p", "src/a.rs", "run", 0);
        assert_eq!(before, after);
        assert_ne!(
            before,
            FoldedBlock::symbol_mem_id("p", "src/b.rs", "run", 0)
        );
        assert_ne!(
            before,
            FoldedBlock::symbol_mem_id("p", "src/a.rs", "run", 1)
        );
        assert_ne!(
            FoldedBlock::file_mem_id("p", "src/a.rs"),
            FoldedBlock::file_mem_id("q", "src/a.rs")
        );
        // File and symbol namespaces never collide, even for an empty name.
        assert_ne!(
            FoldedBlock::file_mem_id("p", "src/a.rs"),
            FoldedBlock::symbol_mem_id("p", "src/a.rs", "", 0)
        );
        assert_eq!(before.len(), 4 + MEM_ID_HEX_LEN);
        // Chunks have their own ids but share the symbol's namespace.
        assert_ne!(
            FoldedBlock::symbol_chunk_mem_id("p", "src/a.rs", "run", 0, 1),
            FoldedBlock::symbol_chunk_mem_id("p", "src/a.rs", "run", 0, 2)
        );
        assert_eq!(
            FoldedBlock::symbol_chunk_mem_id("p", "src/a.rs", "run", 0, 0),
            before
        );
    }

    #[test]
    fn mem_ids_are_salted_per_project() {
        let raw = "fn main() {}";
        assert_ne!(
            FoldedBlock::mem_id_for_salted(raw, "alpha"),
            FoldedBlock::mem_id_for_salted(raw, "beta")
        );
        assert_eq!(
            FoldedBlock::mem_id_for_salted(raw, "alpha"),
            FoldedBlock::mem_id_for_salted(raw, "alpha")
        );
    }
}
