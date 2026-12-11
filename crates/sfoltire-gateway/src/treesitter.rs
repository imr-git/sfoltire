//! tree-sitter extraction: symbols, imports and calls per file.
//!
//! We deliberately avoid compiled `.scm` queries: walking the tree with the node
//! API is version-tolerant across grammar crates, needs no `build.rs`, and lets
//! us slice exact byte ranges for `memory_blocks.raw_content`.
//!
//! Extracted data feeds two things:
//!   * one `memory_blocks` row per file and per symbol → searchable memory,
//!   * `code_edges` (file→file imports, symbol→symbol calls, file↔symbol
//!     definitions) → the graph behind Personalized PageRank.

use std::path::Path;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Rust,
    Python,
    TypeScript,
    Tsx,
    JavaScript,
}

impl Language {
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()? {
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "js" | "mjs" | "cjs" | "jsx" => Some(Self::JavaScript),
            _ => None,
        }
    }

    fn ts_language(self) -> tree_sitter::Language {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Self::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::TypeScript => "typescript",
            Self::Tsx => "tsx",
            Self::JavaScript => "javascript",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSymbol {
    pub name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    pub start_byte: usize,
    pub end_byte: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedImport {
    pub module: String,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCall {
    pub callee: String,
    pub line: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedFile {
    pub symbols: Vec<ParsedSymbol>,
    pub imports: Vec<ParsedImport>,
    pub calls: Vec<ParsedCall>,
}

pub fn parse(language: Language, source: &str) -> ParsedFile {
    let mut parser = tree_sitter::Parser::new();
    let ts_language = language.ts_language();
    if parser.set_language(&ts_language).is_err() {
        return ParsedFile::default();
    }
    let Some(tree) = parser.parse(source, None) else {
        return ParsedFile::default();
    };
    let mut out = ParsedFile::default();
    walk(tree.root_node(), source.as_bytes(), language, &mut out, 0);
    out
}

fn walk(
    node: tree_sitter::Node,
    source: &[u8],
    language: Language,
    out: &mut ParsedFile,
    depth: usize,
) {
    if depth > 200 {
        return;
    }
    match node.kind() {
        "use_declaration" | "import_statement" | "import_from_statement" | "export_statement" => {
            collect_imports(node, source, language, out);
        }
        "call_expression" | "new_expression" | "macro_invocation" | "call" => {
            if let Some(callee) = call_name(node, source) {
                out.calls.push(ParsedCall {
                    callee,
                    line: node.start_position().row + 1,
                });
            }
        }
        _ => {}
    }

    if let Some((kind, name)) = symbol_of(node, source, language) {
        out.symbols.push(ParsedSymbol {
            name,
            kind,
            start_line: node.start_position().row + 1,
            end_line: node.end_position().row + 1,
            start_byte: node.start_byte(),
            end_byte: node.end_byte(),
        });
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        walk(child, source, language, out, depth + 1);
    }
}

fn text<'a>(node: tree_sitter::Node, source: &'a [u8]) -> Option<&'a str> {
    node.utf8_text(source).ok()
}

fn symbol_of(
    node: tree_sitter::Node,
    source: &[u8],
    language: Language,
) -> Option<(String, String)> {
    let kind = node.kind();
    let kind_str = match kind {
        "function_item" | "function_definition" | "function_declaration" => "function",
        "struct_item" => "struct",
        "enum_item" | "enum_declaration" => "enum",
        "trait_item" => "trait",
        "impl_item" => "impl",
        "mod_item" => "module",
        "type_item" | "type_alias_declaration" => "type",
        "const_item" => "const",
        "static_item" => "static",
        "macro_definition" => "macro",
        "union_item" => "union",
        "class_definition" | "class_declaration" | "abstract_class_declaration" => "class",
        "method_definition" => "method",
        "interface_declaration" => "interface",
        "lexical_declaration" | "variable_declaration" => {
            return arrow_function_symbol(node, source);
        }
        _ => return None,
    };

    let name_node = node
        .child_by_field_name("name")
        .or_else(|| {
            if kind == "impl_item" {
                node.child_by_field_name("type")
            } else {
                None
            }
        })
        .or_else(|| {
            // Python's tree-sitter grammar exposes `name` for defs and classes;
            // for anything else fall back to the first identifier child.
            let mut cursor = node.walk();
            let found = node.children(&mut cursor).find(|c| {
                matches!(
                    c.kind(),
                    "identifier" | "type_identifier" | "field_identifier"
                )
            });
            found
        })?;
    let name = text(name_node, source)?;
    if name.is_empty() {
        return None;
    }
    let _ = language;
    Some((kind_str.to_string(), name.to_string()))
}

/// `const handler = () => {...}` / `const handler = function() {...}`
fn arrow_function_symbol(node: tree_sitter::Node, source: &[u8]) -> Option<(String, String)> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() != "variable_declarator" {
            continue;
        }
        let value = child.child_by_field_name("value")?;
        if !matches!(
            value.kind(),
            "arrow_function" | "function_expression" | "function"
        ) {
            continue;
        }
        let name = child.child_by_field_name("name")?;
        return Some(("function".to_string(), text(name, source)?.to_string()));
    }
    None
}

fn call_name(node: tree_sitter::Node, source: &[u8]) -> Option<String> {
    let func = node
        .child_by_field_name("function")
        .or_else(|| node.child_by_field_name("constructor"))
        .or_else(|| node.child_by_field_name("macro"))?;
    let raw = text(func, source)?;
    let cleaned = raw
        .trim()
        .trim_end_matches('!')
        .split("::<")
        .next()
        .unwrap_or(raw)
        .trim_end_matches('!');
    let last = cleaned
        .rsplit("::")
        .next()
        .unwrap_or(cleaned)
        .rsplit('.')
        .next()
        .unwrap_or(cleaned)
        .trim();
    if last.is_empty() || !last.chars().next()?.is_alphabetic() && last.chars().next()? != '_' {
        return None;
    }
    Some(last.to_string())
}

fn collect_imports(
    node: tree_sitter::Node,
    source: &[u8],
    language: Language,
    out: &mut ParsedFile,
) {
    match language {
        Language::Rust => {
            let raw = match text(node, source) {
                Some(t) => t,
                None => return,
            };
            if let Some(module) = clean_rust_use(raw) {
                out.imports.push(ParsedImport {
                    module,
                    line: node.start_position().row + 1,
                });
            }
        }
        Language::Python => {
            if node.kind() == "import_statement" {
                let raw = text(node, source).unwrap_or("");
                for part in raw.trim_start_matches("import ").split(',') {
                    let module = part.trim().split(" as ").next().unwrap_or("").trim();
                    if !module.is_empty() {
                        out.imports.push(ParsedImport {
                            module: module.to_string(),
                            line: node.start_position().row + 1,
                        });
                    }
                }
            } else {
                // import_from_statement has a `module_name` field in recent
                // grammars; fall back to parsing the text.
                let module = node
                    .child_by_field_name("module_name")
                    .and_then(|n| text(n, source))
                    .map(str::to_string)
                    .or_else(|| {
                        let raw = text(node, source)?;
                        let rest = raw.trim_start().strip_prefix("from ")?;
                        Some(rest.split_whitespace().next()?.to_string())
                    });
                if let Some(module) = module {
                    out.imports.push(ParsedImport {
                        module,
                        line: node.start_position().row + 1,
                    });
                }
            }
        }
        Language::TypeScript | Language::Tsx | Language::JavaScript => {
            if let Some(src) = node.child_by_field_name("source") {
                if let Some(raw) = text(src, source) {
                    let module = raw.trim_matches(|c| c == '"' || c == '\'' || c == '`');
                    if !module.is_empty() {
                        out.imports.push(ParsedImport {
                            module: module.to_string(),
                            line: node.start_position().row + 1,
                        });
                    }
                }
            }
        }
    }
}

fn clean_rust_use(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    s = s.strip_prefix("pub ").unwrap_or(s);
    s = s.strip_prefix("use ").unwrap_or(s);
    s = s.trim_end_matches(';').trim();
    if s.is_empty() {
        return None;
    }
    // `use crate::db::{store, models};` → keep the path prefix before `{`
    if let Some((head, _)) = s.split_once('{') {
        s = head.trim_end_matches("::").trim();
    }
    s = s.split(" as ").next().unwrap_or(s).trim();
    s = s.trim_end_matches("::*").trim();
    if s.is_empty() || s == "*" {
        return None;
    }
    Some(s.to_string())
}

// ── module resolution (imports → file paths) ────────────────────────────────

/// Resolve an import module string to a project-relative file path.
///
/// Only matches paths that already exist in `all_paths`, so the result is
/// guaranteed to point at an indexed file.
pub fn resolve_module(
    from_path: &str,
    module: &str,
    all_paths: &[String],
    language: Language,
) -> Option<String> {
    let from_path = from_path.trim_start_matches("./");
    let module = module.trim();
    if module.is_empty() {
        return None;
    }

    match language {
        Language::Rust => resolve_rust(from_path, module, all_paths),
        Language::Python => resolve_python(from_path, module, all_paths),
        Language::TypeScript | Language::Tsx | Language::JavaScript => {
            resolve_web(from_path, module, all_paths)
        }
    }
}

fn resolve_rust(from_path: &str, module: &str, all_paths: &[String]) -> Option<String> {
    let mut parts: Vec<&str> = module.split("::").collect();
    // Drop leading crate::/self::
    while matches!(parts.first(), Some(&"crate") | Some(&"self")) {
        parts.remove(0);
    }
    let mut dir = PathBuf::from(from_path);
    dir.pop();
    while matches!(parts.first(), Some(&"super")) {
        parts.remove(0);
        dir.pop();
    }
    if parts.is_empty() {
        return None;
    }
    // Ignore groups/glob leftovers.
    let parts: Vec<&str> = parts
        .into_iter()
        .filter(|p| *p != "*" && !p.is_empty() && !p.contains('{') && !p.contains('}'))
        .collect();
    if parts.is_empty() {
        return None;
    }
    let base = parts.join("/");
    let mut candidates = Vec::new();
    let relative = dir.join(&base);
    candidates.push(format!("{}.rs", relative.to_string_lossy()));
    candidates.push(format!("{}/mod.rs", relative.to_string_lossy()));
    candidates.push(format!("src/{}.rs", base));
    candidates.push(format!("src/{}/mod.rs", base));

    candidates
        .into_iter()
        .map(|c| normalize_rel(&c))
        .find(|c| all_paths.iter().any(|p| p == c))
}

fn resolve_python(from_path: &str, module: &str, all_paths: &[String]) -> Option<String> {
    let mut dir = PathBuf::from(from_path);
    dir.pop();

    if module.starts_with('.') {
        let dots = module.chars().take_while(|c| *c == '.').count();
        for _ in 1..dots {
            dir.pop();
        }
        let rest = module[dots..].replace('.', "/");
        dir.push(rest);
    } else {
        dir = PathBuf::from(module.replace('.', "/"));
    }
    let base = normalize_rel(&dir.to_string_lossy());
    let candidates = [
        format!("{base}.py"),
        format!("{base}/__init__.py"),
        format!("{base}.pyi"),
    ];
    candidates
        .into_iter()
        .find(|c| all_paths.iter().any(|p| p == c))
}

fn resolve_web(from_path: &str, module: &str, all_paths: &[String]) -> Option<String> {
    if !module.starts_with('.') {
        return None; // bare specifier: node_modules/alias, not our graph
    }
    let mut dir = PathBuf::from(from_path);
    dir.pop();
    let joined = normalize_rel(&format!("{}/{}", dir.to_string_lossy(), module));

    let mut candidates = vec![joined.clone()];
    for ext in ["ts", "tsx", "js", "jsx", "mjs", "cjs"] {
        candidates.push(format!("{joined}.{ext}"));
        candidates.push(format!("{joined}/index.{ext}"));
    }
    if joined.ends_with('/') {
        for ext in ["ts", "tsx", "js", "jsx"] {
            candidates.push(format!("{joined}index.{ext}"));
        }
    }
    candidates
        .into_iter()
        .find(|c| all_paths.iter().any(|p| p == c))
}

/// Lexically normalise a relative path (`a/../b` → `b`), keeping it relative.
pub fn normalize_rel(path: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other),
        }
    }
    stack.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_symbols_imports_calls() {
        let src = r#"
use crate::db::store;
use std::collections::HashMap as Map;

pub struct Engine { value: i32 }

impl Engine {
    pub fn new() -> Self { Self { value: 0 } }
    fn run(&self) { helper(); self.step(); }
}

pub async fn helper() {}
"#;
        let parsed = parse(Language::Rust, src);
        let names: Vec<&str> = parsed.symbols.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Engine"), "{names:?}");
        assert!(names.contains(&"new"), "{names:?}");
        assert!(names.contains(&"run"), "{names:?}");
        assert!(names.contains(&"helper"), "{names:?}");

        let imports: Vec<&str> = parsed.imports.iter().map(|i| i.module.as_str()).collect();
        assert!(imports.contains(&"crate::db::store"), "{imports:?}");
        assert!(imports
            .iter()
            .any(|i| i.starts_with("std::collections::HashMap")));

        let calls: Vec<&str> = parsed.calls.iter().map(|c| c.callee.as_str()).collect();
        assert!(calls.contains(&"helper"), "{calls:?}");
        assert!(calls.contains(&"step"), "{calls:?}");
    }

    #[test]
    fn python_symbols_and_relative_imports() {
        let src = r#"
import os.path
from . import util
from ..pkg import thing

class Backend:
    def encode(self, texts):
        return self._run(texts)

def top():
    helper()
"#;
        let parsed = parse(Language::Python, src);
        let names: Vec<&str> = parsed.symbols.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Backend"), "{names:?}");
        assert!(names.contains(&"encode"), "{names:?}");
        assert!(names.contains(&"top"), "{names:?}");

        let modules: Vec<&str> = parsed.imports.iter().map(|i| i.module.as_str()).collect();
        assert!(modules.contains(&"os.path"), "{modules:?}");
        assert!(modules.contains(&"."), "{modules:?}");
        assert!(modules.contains(&"..pkg"), "{modules:?}");

        let calls: Vec<&str> = parsed.calls.iter().map(|c| c.callee.as_str()).collect();
        assert!(calls.contains(&"_run"), "{calls:?}");
        assert!(calls.contains(&"helper"), "{calls:?}");
    }

    #[test]
    fn typescript_arrow_and_import() {
        let src = r#"
import { rank } from "./ranker";
import type { Ctx } from "../types";

export const fuse = (a: number) => a + 1;
export function search(q: string) { rank(q); }

export class Indexer {}
export interface Hit { id: string }
"#;
        let parsed = parse(Language::TypeScript, src);
        let names: Vec<&str> = parsed.symbols.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"fuse"), "{names:?}");
        assert!(names.contains(&"search"), "{names:?}");
        assert!(names.contains(&"Indexer"), "{names:?}");
        assert!(names.contains(&"Hit"), "{names:?}");

        let modules: Vec<&str> = parsed.imports.iter().map(|i| i.module.as_str()).collect();
        assert_eq!(modules, vec!["./ranker", "../types"]);

        let calls: Vec<&str> = parsed.calls.iter().map(|c| c.callee.as_str()).collect();
        assert!(calls.contains(&"rank"), "{calls:?}");
    }

    #[test]
    fn rust_module_resolution() {
        let files = vec![
            "crates/core/src/graph.rs".to_string(),
            "crates/core/src/db/store.rs".to_string(),
            "crates/core/src/db/mod.rs".to_string(),
        ];
        assert_eq!(
            resolve_module(
                "crates/core/src/lib.rs",
                "crate::db::store",
                &files,
                Language::Rust
            )
            .as_deref(),
            Some("crates/core/src/db/store.rs")
        );
        assert_eq!(
            resolve_module(
                "crates/core/src/db/store.rs",
                "super::models",
                &files,
                Language::Rust
            ),
            None
        );
    }

    #[test]
    fn python_module_resolution() {
        let files = vec![
            "pkg/context/embed_backend.py".to_string(),
            "pkg/context/__init__.py".to_string(),
            "pkg/util.py".to_string(),
        ];
        assert_eq!(
            resolve_module(
                "pkg/context/ranker.py",
                ".embed_backend",
                &files,
                Language::Python
            )
            .as_deref(),
            Some("pkg/context/embed_backend.py")
        );
        assert_eq!(
            resolve_module(
                "pkg/context/ranker.py",
                "pkg.util",
                &files,
                Language::Python
            )
            .as_deref(),
            Some("pkg/util.py")
        );
    }

    #[test]
    fn web_module_resolution() {
        let files = vec![
            "web/src/ranker.ts".to_string(),
            "web/src/types/index.ts".to_string(),
        ];
        assert_eq!(
            resolve_module("web/src/app.ts", "./ranker", &files, Language::TypeScript).as_deref(),
            Some("web/src/ranker.ts")
        );
        assert_eq!(
            resolve_module("web/src/app.ts", "./types", &files, Language::TypeScript).as_deref(),
            Some("web/src/types/index.ts")
        );
        assert_eq!(
            resolve_module("web/src/app.ts", "react", &files, Language::TypeScript),
            None
        );
    }

    #[test]
    fn normalize_relative_paths() {
        assert_eq!(normalize_rel("a/b/../c/./d"), "a/c/d");
        assert_eq!(normalize_rel("./a//b"), "a/b");
        assert_eq!(normalize_rel("../../x"), "x");
    }

    #[test]
    fn unknown_language_is_none() {
        assert!(Language::from_path(Path::new("a.txt")).is_none());
        assert_eq!(Language::from_path(Path::new("a.tsx")), Some(Language::Tsx));
    }
}
