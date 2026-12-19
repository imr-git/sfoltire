//! Pure-Rust regex validator, anti-ReDoS guard, and PCRE -> PostgreSQL POSIX ARE
//! translator for `search_hybrid` and `count_exact`.
//!
//! Enforces:
//! - Non-empty pattern with `chars().count() <= 256`
//! - Explicit rejection of backreferences (`\1`..`\9`), lookarounds
//!   (`(?=`, `(?!`, `(?<=`, `(?<!`), and bounded quantifiers `{m,n}` with `m > 100`
//!   or `n > 100`
//! - Linear-time NFA compilation via `regex::RegexBuilder::new(pat).size_limit(1 << 20)`
//! - Safe translation of PCRE word-boundary `\b` (and `\B`) outside `[...]`
//!   character classes to PostgreSQL POSIX ARE `\y` (and `\Y`), because in
//!   PostgreSQL `~`, `\b` matches ASCII backspace (`0x08`).

use regex::{Regex, RegexBuilder};

pub const MAX_REGEX_LEN: usize = 256;
pub const MAX_QUANTIFIER_BOUND: usize = 100;
pub const MAX_REGEX_SIZE_LIMIT: usize = 1 << 20;

#[derive(Debug, Clone)]
pub struct ValidatedRegex {
    pub raw: String,
    /// Pattern translated for PostgreSQL POSIX ARE (`~` operator): `\b` outside
    /// character classes becomes `\y` (and `\B` becomes `\Y`).
    pub pg_pattern: String,
    /// Compiled linear-time Rust `Regex` for in-process line matching & snippet
    /// highlighting.
    pub compiled: Regex,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegexGuardError {
    Empty,
    TooLong { len: usize, max: usize },
    BackreferenceNotAllowed,
    LookaroundNotAllowed,
    UnsupportedPostgresConstruct(String),
    QuantifierTooLarge { bound: usize, max: usize },
    CompileError(String),
}

impl std::fmt::Display for RegexGuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "regex pattern must not be empty"),
            Self::TooLong { len, max } => {
                write!(
                    f,
                    "regex pattern length {len} exceeds maximum of {max} chars"
                )
            }
            Self::BackreferenceNotAllowed => {
                write!(f, "regex backreferences (\\1..\\9) are not allowed")
            }
            Self::LookaroundNotAllowed => {
                write!(
                    f,
                    "regex lookarounds ((?=, (?!, (?<=, (?<!) are not allowed"
                )
            }
            Self::UnsupportedPostgresConstruct(msg) => {
                write!(
                    f,
                    "regex construct not supported by PostgreSQL POSIX ARE: {msg}"
                )
            }
            Self::QuantifierTooLarge { bound, max } => {
                write!(f, "regex quantifier bound {bound} exceeds maximum of {max}")
            }
            Self::CompileError(msg) => write!(f, "invalid regex: {msg}"),
        }
    }
}

impl std::error::Error for RegexGuardError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClassState {
    Outside,
    /// Just saw `[` — next `^` or `]` is literal/negation, not closing.
    Open,
    /// Just saw `[^` — next `]` is literal, not closing.
    AfterCaret,
    Inside,
}

/// Validate `raw` against ReDoS / unsupported PCRE constructs, compile it with
/// a 1 MiB NFA size limit, and translate `\b`/`\B` outside `[...]` to
/// PostgreSQL POSIX ARE `\y`/`\Y`.
pub fn validate_and_translate_regex(raw: &str) -> Result<ValidatedRegex, RegexGuardError> {
    if raw.trim().is_empty() {
        return Err(RegexGuardError::Empty);
    }
    let char_len = raw.chars().count();
    if char_len > MAX_REGEX_LEN {
        return Err(RegexGuardError::TooLong {
            len: char_len,
            max: MAX_REGEX_LEN,
        });
    }

    let chars: Vec<char> = raw.chars().collect();
    let mut pg_pattern = String::with_capacity(raw.len());
    let mut state = ClassState::Outside;
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' {
            if i + 1 < chars.len() {
                let next = chars[i + 1];
                if state == ClassState::Outside {
                    if matches!(next, '1'..='9') {
                        return Err(RegexGuardError::BackreferenceNotAllowed);
                    }
                    if matches!(next, 'p' | 'P') {
                        return Err(RegexGuardError::UnsupportedPostgresConstruct(
                            "Unicode property escapes (\\p/\\P)".to_string(),
                        ));
                    }
                    if next == 'z' {
                        return Err(RegexGuardError::UnsupportedPostgresConstruct(
                            "\\z anchor".to_string(),
                        ));
                    }
                    if next == 'b' {
                        pg_pattern.push_str("\\y");
                        i += 2;
                        continue;
                    }
                    if next == 'B' {
                        pg_pattern.push_str("\\Y");
                        i += 2;
                        continue;
                    }
                }
                pg_pattern.push('\\');
                pg_pattern.push(next);
                if matches!(state, ClassState::Open | ClassState::AfterCaret) {
                    state = ClassState::Inside;
                }
                i += 2;
                continue;
            }
            // Trailing lone backslash; let regex compiler report syntax error.
            pg_pattern.push('\\');
            i += 1;
            continue;
        }

        match state {
            ClassState::Outside => {
                if ch == '[' {
                    state = ClassState::Open;
                    pg_pattern.push(ch);
                    i += 1;
                    continue;
                }
                if ch == '(' && i + 2 < chars.len() && chars[i + 1] == '?' {
                    let c2 = chars[i + 2];
                    if c2 == '=' || c2 == '!' {
                        return Err(RegexGuardError::LookaroundNotAllowed);
                    }
                    if c2 == '<' {
                        if i + 3 < chars.len() && (chars[i + 3] == '=' || chars[i + 3] == '!') {
                            return Err(RegexGuardError::LookaroundNotAllowed);
                        }
                        return Err(RegexGuardError::UnsupportedPostgresConstruct(
                            "named capture group (?<name>...)".to_string(),
                        ));
                    }
                    if c2 == 'P' && i + 3 < chars.len() && chars[i + 3] == '<' {
                        return Err(RegexGuardError::UnsupportedPostgresConstruct(
                            "named capture group (?P<name>...)".to_string(),
                        ));
                    }
                    // Reject negated or scoped inline flags like `(?-i)` or `(?i:foo)`
                    // which PostgreSQL POSIX ARE rejects with SQLSTATE 2201B.
                    if c2 != ':' {
                        let mut k = i + 2;
                        while k < chars.len() && chars[k] != ')' {
                            if chars[k] == '-' || chars[k] == ':' {
                                return Err(RegexGuardError::UnsupportedPostgresConstruct(
                                    "scoped or negated inline flags".to_string(),
                                ));
                            }
                            k += 1;
                        }
                    }
                }
                if ch == '{' {
                    check_quantifier(&chars, i)?;
                }
                pg_pattern.push(ch);
                i += 1;
            }
            ClassState::Open => {
                if ch == '^' {
                    state = ClassState::AfterCaret;
                    pg_pattern.push(ch);
                    i += 1;
                } else if ch == '['
                    && i + 1 < chars.len()
                    && matches!(chars[i + 1], ':' | '.' | '=')
                {
                    let consumed = consume_posix_bracket(&chars, i, &mut pg_pattern);
                    state = ClassState::Inside;
                    i += consumed;
                } else {
                    // `[]...]` treats the leading `]` as a literal member.
                    state = ClassState::Inside;
                    pg_pattern.push(ch);
                    i += 1;
                }
            }
            ClassState::AfterCaret => {
                if ch == '[' && i + 1 < chars.len() && matches!(chars[i + 1], ':' | '.' | '=') {
                    let consumed = consume_posix_bracket(&chars, i, &mut pg_pattern);
                    state = ClassState::Inside;
                    i += consumed;
                } else {
                    // `[^]...]` treats the `]` after `^` as a literal member.
                    state = ClassState::Inside;
                    pg_pattern.push(ch);
                    i += 1;
                }
            }
            ClassState::Inside => {
                if ch == '[' && i + 1 < chars.len() && matches!(chars[i + 1], ':' | '.' | '=') {
                    let consumed = consume_posix_bracket(&chars, i, &mut pg_pattern);
                    i += consumed;
                } else {
                    if ch == ']' {
                        state = ClassState::Outside;
                    }
                    pg_pattern.push(ch);
                    i += 1;
                }
            }
        }
    }

    let compiled = RegexBuilder::new(raw)
        .size_limit(MAX_REGEX_SIZE_LIMIT)
        .build()
        .map_err(|e| RegexGuardError::CompileError(e.to_string()))?;

    // Enable newline-sensitive matching (`(?n)`) in PostgreSQL POSIX ARE so
    // `^`, `$`, and `.` match line-by-line semantics consistent with Rust `lines()`.
    let pg_pattern = prepend_pg_newline_flag(pg_pattern);

    Ok(ValidatedRegex {
        raw: raw.to_string(),
        pg_pattern,
        compiled,
    })
}

fn consume_posix_bracket(chars: &[char], start: usize, out: &mut String) -> usize {
    let delim = chars[start + 1];
    out.push('[');
    out.push(delim);
    let mut j = start + 2;
    while j + 1 < chars.len() {
        if chars[j] == delim && chars[j + 1] == ']' {
            out.push(delim);
            out.push(']');
            return (j + 2) - start;
        }
        out.push(chars[j]);
        j += 1;
    }
    while j < chars.len() {
        out.push(chars[j]);
        j += 1;
    }
    j - start
}

fn prepend_pg_newline_flag(pg_pattern: String) -> String {
    if let Some(rest) = pg_pattern.strip_prefix("(?") {
        if let Some(close) = rest.find(')') {
            let flags = &rest[..close];
            if !flags.is_empty() && flags.chars().all(|c| c.is_ascii_alphabetic()) {
                if flags.contains('n') {
                    return pg_pattern;
                }
                return format!("(?n{flags}){}", &rest[close + 1..]);
            }
        }
    }
    format!("(?n){pg_pattern}")
}

fn check_quantifier(chars: &[char], open_idx: usize) -> Result<(), RegexGuardError> {
    let mut j = open_idx + 1;
    let mut first = String::new();
    while j < chars.len() && chars[j].is_ascii_digit() {
        first.push(chars[j]);
        j += 1;
    }
    if first.is_empty() || j >= chars.len() {
        return Ok(());
    }
    let mut second = String::new();
    let has_comma = if chars[j] == ',' {
        j += 1;
        while j < chars.len() && chars[j].is_ascii_digit() {
            second.push(chars[j]);
            j += 1;
        }
        true
    } else {
        false
    };
    if j >= chars.len() || chars[j] != '}' {
        return Ok(());
    }
    let m = first.parse::<usize>().unwrap_or(usize::MAX);
    if m > MAX_QUANTIFIER_BOUND {
        return Err(RegexGuardError::QuantifierTooLarge {
            bound: m,
            max: MAX_QUANTIFIER_BOUND,
        });
    }
    if has_comma && !second.is_empty() {
        let n = second.parse::<usize>().unwrap_or(usize::MAX);
        if n > MAX_QUANTIFIER_BOUND {
            return Err(RegexGuardError::QuantifierTooLarge {
                bound: n,
                max: MAX_QUANTIFIER_BOUND,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_word_boundaries_outside_char_classes_only() {
        let v = validate_and_translate_regex(r"\b12\b").expect("valid");
        assert_eq!(v.pg_pattern, r"(?n)\y12\y");
        assert!(v.compiled.is_match("item 12 done"));
        assert!(!v.compiled.is_match("item 123 done"));

        // Escaped backslash before `b` (`\\b`) is a literal backslash + 'b'.
        let v3 = validate_and_translate_regex(r"\\b12\b").expect("valid");
        assert_eq!(v3.pg_pattern, r"(?n)\\b12\y");

        // Leading `]` inside `[]...]` or `[^]...]` does not close the class early.
        let v4 = validate_and_translate_regex(r"[]a]x\b").expect("valid");
        assert_eq!(v4.pg_pattern, r"(?n)[]a]x\y");
        let v5 = validate_and_translate_regex(r"[^]a]x\b").expect("valid");
        assert_eq!(v5.pg_pattern, r"(?n)[^]a]x\y");

        // Character class with literal `b` and `\x08` stays intact while outer `\b` translates.
        let v6 = validate_and_translate_regex(r"[b\x08]foo\b").expect("valid");
        assert_eq!(v6.pg_pattern, r"(?n)[b\x08]foo\y");

        // POSIX bracket expression `[[:alpha:]a{1,101}]` stays inside char class.
        let v7 = validate_and_translate_regex(r"[[:alpha:]a{1,101}]\b").expect("valid");
        assert_eq!(v7.pg_pattern, r"(?n)[[:alpha:]a{1,101}]\y");

        // Leading inline flag merges `n` cleanly.
        let v8 = validate_and_translate_regex(r"(?i)\bfoo\b").expect("valid");
        assert_eq!(v8.pg_pattern, r"(?ni)\yfoo\y");
    }

    #[test]
    fn rejects_pg_incompatible_constructs() {
        assert!(matches!(
            validate_and_translate_regex(r"\p{L}+"),
            Err(RegexGuardError::UnsupportedPostgresConstruct(_))
        ));
        assert!(matches!(
            validate_and_translate_regex(r"(?P<name>foo)"),
            Err(RegexGuardError::UnsupportedPostgresConstruct(_))
        ));
        assert!(matches!(
            validate_and_translate_regex(r"(?i:foo)"),
            Err(RegexGuardError::UnsupportedPostgresConstruct(_))
        ));
        assert!(matches!(
            validate_and_translate_regex(r"(?-i)foo"),
            Err(RegexGuardError::UnsupportedPostgresConstruct(_))
        ));
    }

    #[test]
    fn rejects_backreferences_lookarounds_huge_quantifiers_and_overlong() {
        assert_eq!(
            validate_and_translate_regex(r"(foo)\1").unwrap_err(),
            RegexGuardError::BackreferenceNotAllowed
        );
        assert_eq!(
            validate_and_translate_regex(r"(?=foo)bar").unwrap_err(),
            RegexGuardError::LookaroundNotAllowed
        );
        assert_eq!(
            validate_and_translate_regex(r"(?!foo)bar").unwrap_err(),
            RegexGuardError::LookaroundNotAllowed
        );
        assert_eq!(
            validate_and_translate_regex(r"(?<=foo)bar").unwrap_err(),
            RegexGuardError::LookaroundNotAllowed
        );
        assert_eq!(
            validate_and_translate_regex(r"(?<!foo)bar").unwrap_err(),
            RegexGuardError::LookaroundNotAllowed
        );
        assert_eq!(
            validate_and_translate_regex(r"a{1,101}").unwrap_err(),
            RegexGuardError::QuantifierTooLarge {
                bound: 101,
                max: 100
            }
        );
        assert_eq!(
            validate_and_translate_regex(r"a{101}").unwrap_err(),
            RegexGuardError::QuantifierTooLarge {
                bound: 101,
                max: 100
            }
        );
        assert!(validate_and_translate_regex(r"a{1,100}").is_ok());

        let too_long = "a".repeat(257);
        assert_eq!(
            validate_and_translate_regex(&too_long).unwrap_err(),
            RegexGuardError::TooLong { len: 257, max: 256 }
        );
        assert_eq!(
            validate_and_translate_regex("   ").unwrap_err(),
            RegexGuardError::Empty
        );
    }
}
