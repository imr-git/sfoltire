//! Pure, I/O-free epistemic adjudication engine for Truth Ledger v2.
//!
//! Implements:
//! - Discrete 4-tier Evidence Lattice (`EvidenceTier`) with strict Witness Gating
//! - Bounded ATMS conditional scope isolation (`scopes_compatible`, max 8 keys)
//! - Deterministic CPU contradiction detection (`detect_contradiction`)
//! - Unified linear-time `O(|V| + |E|)` Dung grounded semantics + Doyle JTMS
//!   dependency/STALE propagation (`adjudicate_cluster_graph`)
//! - Model family classifier (`infer_model_family`), anonymized blind dossier
//!   builder (`build_blind_dossier`), and dual-pass swap verdict evaluator
//!   (`evaluate_dual_pass_verdict`).

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::canonical::truncate_chars;
use crate::failed_attempts::strip_comments_and_normalize_tokens_for_path;
use crate::semantic::cosine;

/// Maximum normalized key-value pairs retained in a bounded ATMS scope map.
pub const MAX_SCOPE_KEYS: usize = 8;

/// Symmetric character budget (~180 tokens) per candidate proposition in a blind dossier.
pub const BLIND_DOSSIER_MAX_PROPOSITION_CHARS: usize = 720;

/// Character cap per verified quote excerpt inside a blind dossier.
pub const BLIND_DOSSIER_MAX_QUOTE_CHARS: usize = 480;

/// Minimum cosine similarity against negation embedding for CLASH dual asymmetry.
pub const CLASH_MIN_NEG_COSINE: f32 = 0.72;

/// Minimum delta `cos(claim_b, neg_a) - cos(claim_b, claim_a)` for CLASH dual asymmetry.
pub const CLASH_MIN_DELTA: f32 = 0.04;

/// Discrete 4-level Evidence Lattice. Higher tiers strictly dominate lower tiers
/// under Witness Gating (`u.tier >= v.tier` required for an effective attack).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EvidenceTier {
    LlmAssertion = 0,
    BlindCrossFamilyConsensus = 1,
    HumanAdjudicated = 2,
    DeterministicWitness = 3,
}

impl EvidenceTier {
    pub fn from_i16(v: i16) -> Self {
        match v {
            3.. => Self::DeterministicWitness,
            2 => Self::HumanAdjudicated,
            1 => Self::BlindCrossFamilyConsensus,
            _ => Self::LlmAssertion,
        }
    }

    pub fn as_i16(self) -> i16 {
        self as u8 as i16
    }
}

/// Explicit logical polarity of a proposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Polarity {
    Affirms,
    Denies,
}

impl Polarity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Affirms => "AFFIRMS",
            Self::Denies => "DENIES",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "AFFIRMS" | "AFFIRM" | "TRUE" | "POSITIVE" => Some(Self::Affirms),
            "DENIES" | "DENY" | "FALSE" | "NEGATIVE" | "REFUTES" => Some(Self::Denies),
            _ => None,
        }
    }
}

/// Truth Ledger v2 adjudication state (7-state epistemic lattice projection).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AdjudicationState {
    VerifiedTrue,
    Falsified,
    Superseded,
    Claimed,
    Stale,
    Contested,
    ConsensusSupported,
}

impl AdjudicationState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedTrue => "VERIFIED_TRUE",
            Self::Falsified => "FALSIFIED",
            Self::Superseded => "SUPERSEDED",
            Self::Claimed => "CLAIMED",
            Self::Stale => "STALE",
            Self::Contested => "CONTESTED",
            Self::ConsensusSupported => "CONSENSUS_SUPPORTED",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "VERIFIED_TRUE" => Some(Self::VerifiedTrue),
            "FALSIFIED" => Some(Self::Falsified),
            "SUPERSEDED" => Some(Self::Superseded),
            "CLAIMED" => Some(Self::Claimed),
            "STALE" => Some(Self::Stale),
            "CONTESTED" | "DISPUTED" => Some(Self::Contested),
            "CONSENSUS_SUPPORTED" => Some(Self::ConsensusSupported),
            _ => None,
        }
    }

    /// Map v2 state down to the v1 `truth_facts.truth_status` CHECK constraint
    /// so legacy readers never confuse `CONTESTED` or `CONSENSUS_SUPPORTED`
    /// with deterministic `VERIFIED_TRUE`.
    pub fn to_v1_truth_status(&self) -> &'static str {
        match self {
            Self::VerifiedTrue => "VERIFIED_TRUE",
            Self::Falsified => "FALSIFIED",
            Self::Superseded => "SUPERSEDED",
            Self::Stale => "STALE",
            Self::Claimed | Self::Contested | Self::ConsensusSupported => "CLAIMED",
        }
    }
}

/// Directed edge kinds between propositions in `truth_edges`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TruthEdgeKind {
    DependsOn,
    Supports,
    Attacks,
    QualifiesScope,
    Supersedes,
}

impl TruthEdgeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DependsOn => "DEPENDS_ON",
            Self::Supports => "SUPPORTS",
            Self::Attacks => "ATTACKS",
            Self::QualifiesScope => "QUALIFIES_SCOPE",
            Self::Supersedes => "SUPERSEDES",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "DEPENDS_ON" => Some(Self::DependsOn),
            "SUPPORTS" => Some(Self::Supports),
            "ATTACKS" => Some(Self::Attacks),
            "QUALIFIES_SCOPE" => Some(Self::QualifiesScope),
            "SUPERSEDES" => Some(Self::Supersedes),
            _ => None,
        }
    }
}

// ── Bounded ATMS conditional scope isolation ────────────────────────────────

/// Normalize a scope key-value map: trim keys/values, lowercase keys, drop
/// empty entries, and cap at [`MAX_SCOPE_KEYS`] (`8`) in deterministic order.
pub fn normalize_scope_map<I, K, V>(entries: I) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    let mut all = BTreeMap::new();
    for (k, v) in entries {
        let key = k.as_ref().trim().to_ascii_lowercase();
        let val = v.as_ref().trim().to_string();
        if !key.is_empty() && !val.is_empty() {
            all.insert(key, val);
        }
    }
    if all.len() <= MAX_SCOPE_KEYS {
        return all;
    }
    all.into_iter().take(MAX_SCOPE_KEYS).collect()
}

/// Extract and normalize a scope map from a JSON value (object of scalar values).
pub fn scope_map_from_json(value: &serde_json::Value) -> BTreeMap<String, String> {
    let Some(obj) = value.as_object() else {
        return BTreeMap::new();
    };
    let mut pairs = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let rendered = match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Bool(b) => b.to_string(),
            serde_json::Value::Number(n) => n.to_string(),
            _ => continue,
        };
        pairs.push((k.as_str(), rendered));
    }
    normalize_scope_map(pairs)
}

/// Convert a normalized scope map to canonical JSON object.
pub fn scope_map_to_json(scope: &BTreeMap<String, String>) -> serde_json::Value {
    let mut map = serde_json::Map::with_capacity(scope.len());
    for (k, v) in scope {
        map.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    serde_json::Value::Object(map)
}

/// Short 8-char SHA-256 hex suffix for non-empty scope maps (used to keep
/// `(project, subject, predicate)` distinct for conditional truths).
pub fn scope_hash_prefix(scope: &BTreeMap<String, String>) -> Option<String> {
    if scope.is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    for (k, v) in scope {
        hasher.update(k.as_bytes());
        hasher.update(b"=");
        hasher.update(v.as_bytes());
        hasher.update(b"\n");
    }
    let full = hex::encode(hasher.finalize());
    Some(full[..8].to_string())
}

/// Bounded ATMS scope compatibility in `O(min(|a|, |b|))`: two scopes are
/// compatible iff every shared key has an equal value (case-insensitive after
/// trimming). Empty scope `{}` is global and compatible with all scopes.
pub fn scopes_compatible(a: &BTreeMap<String, String>, b: &BTreeMap<String, String>) -> bool {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    for (k, va) in small {
        if let Some(vb) = large.get(k) {
            if !va.trim().eq_ignore_ascii_case(vb.trim()) {
                return false;
            }
        }
    }
    true
}

// ── Deterministic CPU contradiction detection ───────────────────────────────

/// Lightweight view of an active proposition for CPU contradiction checks.
#[derive(Clone, Debug)]
pub struct PropositionSnapshot<'a> {
    pub subject: &'a str,
    pub predicate_base: &'a str,
    pub value_json: &'a serde_json::Value,
    pub polarity: Polarity,
    pub scope: &'a BTreeMap<String, String>,
    pub proposition_text: &'a str,
    pub embedding: Option<&'a [f32]>,
    pub negation_embedding: Option<&'a [f32]>,
}

/// Result returned when two propositions are detected as contradictory.
#[derive(Clone, Debug, PartialEq)]
pub struct ContradictionMatch {
    pub detector_kind: &'static str,
    pub score: f32,
    pub reason: String,
}

fn canonical_key_part(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn values_structurally_incompatible(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value;
    if matches!(a, Value::Null) || matches!(b, Value::Null) {
        return false;
    }
    if a == b {
        return false;
    }
    match (a, b) {
        (Value::String(sa), Value::String(sb)) => !sa.trim().eq_ignore_ascii_case(sb.trim()),
        (Value::Number(na), Value::Number(nb)) => match (na.as_f64(), nb.as_f64()) {
            (Some(fa), Some(fb)) => (fa - fb).abs() > 1e-9,
            _ => na != nb,
        },
        _ => true,
    }
}

fn check_clash_direction(
    claim_a: Option<&[f32]>,
    neg_a: Option<&[f32]>,
    claim_b: Option<&[f32]>,
) -> Option<f32> {
    let (ea, ena, eb) = (claim_a?, neg_a?, claim_b?);
    if ea.is_empty() || ena.is_empty() || eb.is_empty() {
        return None;
    }
    let cos_pos = cosine(eb, ea);
    let cos_neg = cosine(eb, ena);
    if cos_neg >= CLASH_MIN_NEG_COSINE && cos_neg >= cos_pos + CLASH_MIN_DELTA {
        Some(cos_neg)
    } else {
        None
    }
}

/// Deterministic CPU contradiction detector between two active propositions in
/// the same topic cluster.
///
/// Returns `None` immediately when their scopes are disjoint (`!scopes_compatible`).
pub fn detect_contradiction(
    a: &PropositionSnapshot<'_>,
    b: &PropositionSnapshot<'_>,
) -> Option<ContradictionMatch> {
    if !scopes_compatible(a.scope, b.scope) {
        return None;
    }

    // 1. Explicit polarity opposition (AFFIRMS vs DENIES) within same cluster.
    if a.polarity != b.polarity {
        return Some(ContradictionMatch {
            detector_kind: "RULE_POLARITY",
            score: 1.0,
            reason: format!(
                "opposite polarity ({} vs {}) in compatible scope",
                a.polarity.as_str(),
                b.polarity.as_str()
            ),
        });
    }

    // 2. Same normalized (subject, predicate_base) with incompatible values.
    let subj_a = canonical_key_part(a.subject);
    let subj_b = canonical_key_part(b.subject);
    let pred_a = canonical_key_part(a.predicate_base);
    let pred_b = canonical_key_part(b.predicate_base);
    if !subj_a.is_empty()
        && !pred_a.is_empty()
        && subj_a == subj_b
        && pred_a == pred_b
        && values_structurally_incompatible(a.value_json, b.value_json)
    {
        return Some(ContradictionMatch {
            detector_kind: "RULE_POLARITY",
            score: 1.0,
            reason: format!("incompatible values for ({subj_a}, {pred_a})"),
        });
    }

    // 3. CLASH dual embedding asymmetry (either direction).
    if let Some(score) = check_clash_direction(a.embedding, a.negation_embedding, b.embedding)
        .or_else(|| check_clash_direction(b.embedding, b.negation_embedding, a.embedding))
    {
        return Some(ContradictionMatch {
            detector_kind: "CLASH_HYDE",
            score,
            reason: format!("CLASH negation asymmetry (cos={score:.3})"),
        });
    }

    None
}

// ── Linear-time O(|V| + |E|) Dung Grounded + Doyle JTMS + Witness Gating ───

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeLabel {
    Undec,
    In,
    Out,
    Stale,
}

/// Node in a cluster epistemic graph.
#[derive(Clone, Debug)]
pub struct FactNode {
    pub fact_id: i64,
    pub tier: EvidenceTier,
    pub scope: BTreeMap<String, String>,
    pub depends_on_paths: Vec<String>,
    /// `false` when a `DeterministicWitness` hash no longer matches disk/DB.
    pub witness_hash_valid: bool,
    pub is_superseded: bool,
    pub is_stale: bool,
}

/// Directed edge between node indices in `adjudicate_cluster_graph`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TruthGraphEdge {
    pub src_idx: usize,
    pub dst_idx: usize,
    pub kind: TruthEdgeKind,
}

/// Unified deterministic solver combining Doyle JTMS (`DependsOn` + `STALE`
/// cascade), bounded ATMS (`scopes_compatible`), strict Witness Gating
/// (`u.tier >= v.tier`), and Dung Grounded semantics in `O(|V| + |E|)` time.
pub fn adjudicate_cluster_graph(
    nodes: &[FactNode],
    edges: &[TruthGraphEdge],
    changed_paths: &HashSet<String>,
) -> Vec<AdjudicationState> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }

    let mut dep_out: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rem_premises: Vec<usize> = vec![0; n];
    let mut seen_dep: HashSet<(usize, usize)> = HashSet::new();

    // Phase 1: Dependency graph + initial STALE cascade -> O(V + E_dep)
    let mut labels = vec![NodeLabel::Undec; n];
    let mut stale_q = VecDeque::new();

    for e in edges {
        if e.kind != TruthEdgeKind::DependsOn
            || e.src_idx >= n
            || e.dst_idx >= n
            || e.src_idx == e.dst_idx
        {
            continue;
        }
        if seen_dep.insert((e.src_idx, e.dst_idx)) {
            dep_out[e.src_idx].push(e.dst_idx);
            if !nodes[e.dst_idx].is_superseded {
                rem_premises[e.dst_idx] += 1;
            }
        }
    }

    for (i, node) in nodes.iter().enumerate() {
        if node.is_superseded {
            labels[i] = NodeLabel::Stale;
            stale_q.push_back(i);
            continue;
        }
        let path_dirty = node
            .depends_on_paths
            .iter()
            .any(|p| changed_paths.contains(p));
        let witness_broken =
            node.tier == EvidenceTier::DeterministicWitness && !node.witness_hash_valid;
        if node.is_stale || path_dirty || witness_broken {
            labels[i] = NodeLabel::Stale;
            stale_q.push_back(i);
        }
    }

    while let Some(u) = stale_q.pop_front() {
        for &c in &dep_out[u] {
            if labels[c] == NodeLabel::Undec && !nodes[c].is_superseded {
                labels[c] = NodeLabel::Stale;
                stale_q.push_back(c);
            }
        }
    }

    // Phase 2: Effective attack projection (ATMS Scope + Witness Gating) -> O(E_att)
    let mut att_out: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rem_attackers: Vec<usize> = vec![0; n];
    let mut witness_attackers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut seen_att: HashSet<(usize, usize)> = HashSet::new();

    for e in edges {
        if e.kind != TruthEdgeKind::Attacks
            || e.src_idx >= n
            || e.dst_idx >= n
            || e.src_idx == e.dst_idx
        {
            continue;
        }
        let (u, v) = (e.src_idx, e.dst_idx);
        if labels[u] == NodeLabel::Stale || labels[v] == NodeLabel::Stale {
            continue;
        }
        if !scopes_compatible(&nodes[u].scope, &nodes[v].scope) {
            continue;
        }
        // Strict Witness Gating: lower-tier assertions can NEVER attack or
        // degrade higher-tier witnesses.
        if nodes[u].tier < nodes[v].tier {
            continue;
        }
        if seen_att.insert((u, v)) {
            att_out[u].push(v);
            rem_attackers[v] += 1;
            if nodes[u].tier >= EvidenceTier::HumanAdjudicated {
                witness_attackers[v].push(u);
            }
        }
    }

    // Phase 3: Monotone propagation via in_q / defeated_q -> O(V + E)
    let mut in_q = VecDeque::new();
    let mut defeated_q = VecDeque::new();

    for i in 0..n {
        if labels[i] == NodeLabel::Undec && rem_premises[i] == 0 && rem_attackers[i] == 0 {
            in_q.push_back(i);
        }
    }

    while !in_q.is_empty() || !defeated_q.is_empty() {
        while let Some(u) = in_q.pop_front() {
            if labels[u] != NodeLabel::Undec {
                continue;
            }
            labels[u] = NodeLabel::In;

            for &c in &dep_out[u] {
                if labels[c] == NodeLabel::Undec {
                    rem_premises[c] = rem_premises[c].saturating_sub(1);
                    if rem_premises[c] == 0 && rem_attackers[c] == 0 {
                        in_q.push_back(c);
                    }
                }
            }

            for &v in &att_out[u] {
                if labels[v] == NodeLabel::Undec {
                    labels[v] = NodeLabel::Out;
                    defeated_q.push_back(v);
                }
            }
        }

        while let Some(v) = defeated_q.pop_front() {
            for &c in &dep_out[v] {
                if labels[c] == NodeLabel::Undec {
                    labels[c] = NodeLabel::Stale;
                    defeated_q.push_back(c);
                }
            }

            for &w in &att_out[v] {
                if labels[w] == NodeLabel::Undec {
                    rem_attackers[w] = rem_attackers[w].saturating_sub(1);
                    if rem_attackers[w] == 0 && rem_premises[w] == 0 {
                        in_q.push_back(w);
                    }
                }
            }
        }
    }

    // Phase 4: Project labels onto AdjudicationState -> O(V + E_att)
    let mut states = Vec::with_capacity(n);
    for (i, node) in nodes.iter().enumerate() {
        if node.is_superseded {
            states.push(AdjudicationState::Superseded);
            continue;
        }
        let st = match labels[i] {
            NodeLabel::Stale => AdjudicationState::Stale,
            NodeLabel::Undec => AdjudicationState::Contested,
            NodeLabel::Out => {
                let defeated_by_witness = witness_attackers[i]
                    .iter()
                    .any(|&u| labels[u] == NodeLabel::In);
                if defeated_by_witness {
                    AdjudicationState::Falsified
                } else {
                    AdjudicationState::Contested
                }
            }
            NodeLabel::In => match node.tier {
                EvidenceTier::DeterministicWitness | EvidenceTier::HumanAdjudicated => {
                    AdjudicationState::VerifiedTrue
                }
                EvidenceTier::BlindCrossFamilyConsensus => AdjudicationState::ConsensusSupported,
                EvidenceTier::LlmAssertion => AdjudicationState::Claimed,
            },
        };
        states.push(st);
    }
    states
}

// ── Model family classifier & Blind Dossier / Dual-Pass Swap protocol ───────

/// Classify a model identifier (including `alias/model` or `provider/model`)
/// into a canonical model family for cross-family independence checks.
pub fn infer_model_family(model: &str) -> String {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let full_low = trimmed.to_ascii_lowercase();
    let tail = full_low.rsplit('/').next().unwrap_or(&full_low);

    let matches_any = |needles: &[&str]| -> bool {
        needles
            .iter()
            .any(|n| tail.contains(n) || full_low.contains(n))
    };

    if matches_any(&["qwen"]) {
        return "qwen".to_string();
    }
    if matches_any(&["claude", "anthropic"]) {
        return "claude".to_string();
    }
    if matches_any(&["gemini"]) {
        return "gemini".to_string();
    }
    if matches_any(&["deepseek"]) {
        return "deepseek".to_string();
    }
    if matches_any(&["gemma"]) {
        return "gemma".to_string();
    }
    if matches_any(&["llama", "meta-llama"]) {
        return "llama".to_string();
    }
    if matches_any(&["mistral", "mixtral", "codestral", "devstral"]) {
        return "mistral".to_string();
    }
    if matches_any(&["gpt", "openai", "chatgpt"])
        || tail.starts_with("o1")
        || tail.starts_with("o3")
        || tail.starts_with("o4-")
    {
        return "gpt".to_string();
    }

    let norm: String = tail
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let norm = norm.trim_matches('-');
    if norm.is_empty() {
        String::new()
    } else {
        format!("other:{norm}")
    }
}

/// Verified quote attached to a candidate position inside a blind dossier.
#[derive(Clone, Debug)]
pub struct VerifiedQuoteInput {
    pub citation_ref: String,
    pub path: Option<String>,
    pub is_code: bool,
    pub raw_excerpt: String,
    pub sha256: String,
}

/// Input candidate for `build_blind_dossier` (author identity is stripped and
/// never serialized into the judge-facing payload).
#[derive(Clone, Debug)]
pub struct BlindCandidateInput {
    pub fact_id: i64,
    pub proposition: String,
    pub polarity: Polarity,
    pub scope: BTreeMap<String, String>,
    pub verified_quotes: Vec<VerifiedQuoteInput>,
    pub crux_cmd: Option<String>,
}

/// Sanitized quote serialized inside the judge-facing blind dossier.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindQuote {
    pub citation_ref: String,
    pub sha256: String,
    pub v_quote: String,
}

/// Anonymized slot view presented to the judge LLM (zero `fact_id`, zero
/// `author_model`, zero `author_agent`, zero vote counts).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindSlot {
    pub slot: String,
    pub proposition: String,
    pub polarity: Polarity,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scope: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quotes: Vec<BlindQuote>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crux_cmd: Option<String>,
}

/// One pass of the dual-pass swap protocol (`SLOT_1` followed by `SLOT_2`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindPassView {
    pub slot_1: BlindSlot,
    pub slot_2: BlindSlot,
}

/// Private server-side mapping persisted in `truth_adjudications.slot_mapping_json`
/// to decode `pass1_choice` and `pass2_choice` back to underlying `fact_id`s.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SlotMapping {
    pub pass1_slot_1_fact_id: i64,
    pub pass1_slot_2_fact_id: i64,
    pub pass2_slot_1_fact_id: i64,
    pub pass2_slot_2_fact_id: i64,
}

/// Judge-facing anonymized dossier (strictly free of author metadata and fact IDs).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindDossier {
    pub dossier_token: String,
    pub topic_label: String,
    pub pass1: BlindPassView,
    pub pass2: BlindPassView,
    pub dossier_sha256: String,
}

/// Complete output of `build_blind_dossier`: judge-facing dossier plus
/// server-side slot mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltBlindDossier {
    pub dossier: BlindDossier,
    pub slot_mapping: SlotMapping,
}

fn looks_like_code_path(path: Option<&str>) -> bool {
    let Some(p) = path.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let Some((_, ext)) = p.rsplit_once('.') else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "rs" | "py"
            | "js"
            | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "jsx"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "cc"
            | "cs"
            | "sql"
            | "sh"
            | "bash"
            | "ps1"
    )
}

fn sanitize_quote_for_blind_dossier(q: &VerifiedQuoteInput) -> BlindQuote {
    let stripped = if q.is_code || looks_like_code_path(q.path.as_deref()) {
        strip_comments_and_normalize_tokens_for_path(q.path.as_deref(), &q.raw_excerpt)
    } else {
        q.raw_excerpt
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let capped = truncate_chars(&stripped, BLIND_DOSSIER_MAX_QUOTE_CHARS);
    let sha_short = if q.sha256.len() > 16 {
        &q.sha256[..16]
    } else {
        q.sha256.as_str()
    };
    BlindQuote {
        citation_ref: q.citation_ref.clone(),
        sha256: q.sha256.clone(),
        v_quote: format!(
            "<v_quote ref=\"{}\" sha256=\"{}\">{}</v_quote>",
            q.citation_ref, sha_short, capped
        ),
    }
}

fn build_slot(slot_label: &str, c: &BlindCandidateInput) -> BlindSlot {
    let prop_clean: String = c
        .proposition
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let prop_capped = truncate_chars(&prop_clean, BLIND_DOSSIER_MAX_PROPOSITION_CHARS).to_string();
    let quotes = c
        .verified_quotes
        .iter()
        .take(6)
        .map(sanitize_quote_for_blind_dossier)
        .collect();
    let crux_cmd = c
        .crux_cmd
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(s, 240).to_string());
    BlindSlot {
        slot: slot_label.to_string(),
        proposition: prop_capped,
        polarity: c.polarity,
        scope: c.scope.clone(),
        quotes,
        crux_cmd,
    }
}

/// Build an anonymized dual-pass swap dossier for two competing representatives
/// (`candidate_a`, `candidate_b`).
///
/// Guarantees:
/// - Zero `author_agent`, `author_model`, or vote counts in `dossier`.
/// - Propositions symmetrically capped at `<= 720` chars (`~180` tokens).
/// - Code quotes stripped of comments via `strip_comments_and_normalize_tokens_for_path`.
/// - `pass1` ordering deterministically permuted by `Sha256(dossier_token)`, and
///   `pass2` strictly inverted (`SLOT_1 <-> SLOT_2`).
pub fn build_blind_dossier(
    dossier_token: &str,
    topic_label: &str,
    candidate_a: &BlindCandidateInput,
    candidate_b: &BlindCandidateInput,
) -> BuiltBlindDossier {
    let token_hash = Sha256::digest(dossier_token.as_bytes());
    let swap_pass1 = (token_hash[0] & 1) == 1;

    let (p1_first, p1_second) = if swap_pass1 {
        (candidate_b, candidate_a)
    } else {
        (candidate_a, candidate_b)
    };

    let pass1 = BlindPassView {
        slot_1: build_slot("SLOT_1", p1_first),
        slot_2: build_slot("SLOT_2", p1_second),
    };
    let pass2 = BlindPassView {
        slot_1: build_slot("SLOT_1", p1_second),
        slot_2: build_slot("SLOT_2", p1_first),
    };

    let slot_mapping = SlotMapping {
        pass1_slot_1_fact_id: p1_first.fact_id,
        pass1_slot_2_fact_id: p1_second.fact_id,
        pass2_slot_1_fact_id: p1_second.fact_id,
        pass2_slot_2_fact_id: p1_first.fact_id,
    };

    let canonical_payload = serde_json::json!({
        "dossier_token": dossier_token,
        "topic_label": topic_label,
        "pass1": &pass1,
        "pass2": &pass2,
    });
    let dossier_sha256 = hex::encode(Sha256::digest(canonical_payload.to_string().as_bytes()));

    BuiltBlindDossier {
        dossier: BlindDossier {
            dossier_token: dossier_token.to_string(),
            topic_label: topic_label.to_string(),
            pass1,
            pass2,
            dossier_sha256,
        },
        slot_mapping,
    }
}

/// Outcome of evaluating a judge LLM's dual-pass swap choices.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DualPassVerdict {
    ConsensusWinner {
        winner_fact_id: i64,
        loser_fact_id: i64,
        judge_family: String,
        swap_consistent: bool,
    },
    ScopeSplit {
        judge_family: String,
        swap_consistent: bool,
    },
    RejectedSameFamily {
        judge_family: String,
        reason: String,
    },
    RejectedPositionBias {
        judge_family: String,
        pass1_winner_fact_id: Option<i64>,
        pass2_winner_fact_id: Option<i64>,
        reason: String,
    },
    Insufficient {
        judge_family: String,
        reason: String,
    },
}

fn normalize_choice(raw: &str) -> &'static str {
    match raw.trim().to_ascii_uppercase().as_str() {
        "SLOT_1" | "SLOT1" | "1" => "SLOT_1",
        "SLOT_2" | "SLOT2" | "2" => "SLOT_2",
        "SCOPE_SPLIT" | "SPLIT" => "SCOPE_SPLIT",
        "INSUFFICIENT" | "ABSTAIN" | "TIE" => "INSUFFICIENT",
        _ => "INVALID",
    }
}

/// Evaluate a dual-pass swap verdict.
///
/// Promotion to `CONSENSUS_SUPPORTED` (`Tier 1`) is granted ONLY when:
/// 1. `judge_family` is non-empty and distinct from every author family on both
///    sides of the dispute.
/// 2. `pass1_choice` and `pass2_choice` resolve to the **same underlying `fact_id`**
///    after inverting the slot mapping (`swap_consistent == true`).
pub fn evaluate_dual_pass_verdict(
    mapping: &SlotMapping,
    author_families_a: &[String],
    author_families_b: &[String],
    judge_model: &str,
    pass1_choice: &str,
    pass2_choice: &str,
) -> DualPassVerdict {
    let judge_family = infer_model_family(judge_model);
    if judge_family.is_empty() {
        return DualPassVerdict::RejectedSameFamily {
            judge_family,
            reason: "judge_model is required to verify cross-family independence".to_string(),
        };
    }

    let missing_author_a = author_families_a.is_empty()
        || author_families_a
            .iter()
            .any(|f| infer_model_family(f).is_empty());
    let missing_author_b = author_families_b.is_empty()
        || author_families_b
            .iter()
            .any(|f| infer_model_family(f).is_empty());
    if missing_author_a || missing_author_b {
        return DualPassVerdict::RejectedSameFamily {
            judge_family,
            reason: "cross-family promotion to CONSENSUS_SUPPORTED (Tier 1) requires an identifiable author_model on both sides of the dispute".to_string(),
        };
    }

    let conflicted_author = author_families_a
        .iter()
        .chain(author_families_b.iter())
        .map(|f| infer_model_family(f))
        .any(|f| !f.is_empty() && f == judge_family);
    if conflicted_author {
        return DualPassVerdict::RejectedSameFamily {
            judge_family: judge_family.clone(),
            reason: format!(
                "judge family '{judge_family}' matches an author family in the dispute; use an independent model family"
            ),
        };
    }

    let c1 = normalize_choice(pass1_choice);
    let c2 = normalize_choice(pass2_choice);

    if c1 == "SCOPE_SPLIT" && c2 == "SCOPE_SPLIT" {
        return DualPassVerdict::ScopeSplit {
            judge_family,
            swap_consistent: true,
        };
    }

    let p1_fact = match c1 {
        "SLOT_1" => Some(mapping.pass1_slot_1_fact_id),
        "SLOT_2" => Some(mapping.pass1_slot_2_fact_id),
        _ => None,
    };
    let p2_fact = match c2 {
        "SLOT_1" => Some(mapping.pass2_slot_1_fact_id),
        "SLOT_2" => Some(mapping.pass2_slot_2_fact_id),
        _ => None,
    };

    match (p1_fact, p2_fact) {
        (Some(w1), Some(w2)) if w1 == w2 => {
            let loser = if w1 == mapping.pass1_slot_1_fact_id {
                mapping.pass1_slot_2_fact_id
            } else {
                mapping.pass1_slot_1_fact_id
            };
            DualPassVerdict::ConsensusWinner {
                winner_fact_id: w1,
                loser_fact_id: loser,
                judge_family,
                swap_consistent: true,
            }
        }
        (Some(w1), Some(w2)) => DualPassVerdict::RejectedPositionBias {
            judge_family,
            pass1_winner_fact_id: Some(w1),
            pass2_winner_fact_id: Some(w2),
            reason: format!(
                "dual-pass swap inconsistency ({c1} -> fact:{w1}, {c2} -> fact:{w2}); keeping CONTESTED"
            ),
        },
        _ => DualPassVerdict::Insufficient {
            judge_family,
            reason: format!(
                "non-decisive or invalid choices (pass1={c1}, pass2={c2}); keeping CONTESTED"
            ),
        },
    }
}

/// Extract normalized technical tokens (`pg_trgm` anchor) from subject,
/// predicate, and proposition text for anti-drift topic clustering.
pub fn extract_trgm_tokens(subject: &str, predicate: &str, proposition: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "not", "does",
        "did", "has", "have", "had", "can", "will", "should", "must", "use", "uses", "using",
        "los", "las", "del", "con", "por", "para", "que", "una", "uno", "como", "pero", "sobre",
    ];
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for source in [subject, predicate, proposition] {
        for raw in source.split(|c: char| {
            !c.is_ascii_alphanumeric() && c != '_' && c != '.' && c != '/' && c != ':'
        }) {
            let tok = raw
                .trim_matches(|c: char| c == '.' || c == ':' || c == '/')
                .to_ascii_lowercase();
            if tok.len() < 3 || STOPWORDS.contains(&tok.as_str()) {
                continue;
            }
            seen.insert(tok);
            if seen.len() >= 48 {
                break;
            }
        }
    }
    seen.into_iter().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node(id: i64, tier: EvidenceTier) -> FactNode {
        FactNode {
            fact_id: id,
            tier,
            scope: BTreeMap::new(),
            depends_on_paths: Vec::new(),
            witness_hash_valid: true,
            is_superseded: false,
            is_stale: false,
        }
    }

    #[test]
    fn minority_truth_3_vs_1_witness_survives_and_falsifies_all_three() {
        let nodes = vec![
            node(1, EvidenceTier::LlmAssertion),
            node(2, EvidenceTier::LlmAssertion),
            node(3, EvidenceTier::LlmAssertion),
            node(4, EvidenceTier::DeterministicWitness),
        ];
        // All 3 Tier 0 claims attack Tier 3 witness, and Tier 3 witness attacks all 3.
        let edges = vec![
            TruthGraphEdge {
                src_idx: 0,
                dst_idx: 3,
                kind: TruthEdgeKind::Attacks,
            },
            TruthGraphEdge {
                src_idx: 1,
                dst_idx: 3,
                kind: TruthEdgeKind::Attacks,
            },
            TruthGraphEdge {
                src_idx: 2,
                dst_idx: 3,
                kind: TruthEdgeKind::Attacks,
            },
            TruthGraphEdge {
                src_idx: 3,
                dst_idx: 0,
                kind: TruthEdgeKind::Attacks,
            },
            TruthGraphEdge {
                src_idx: 3,
                dst_idx: 1,
                kind: TruthEdgeKind::Attacks,
            },
            TruthGraphEdge {
                src_idx: 3,
                dst_idx: 2,
                kind: TruthEdgeKind::Attacks,
            },
        ];
        let states = adjudicate_cluster_graph(&nodes, &edges, &HashSet::new());
        assert_eq!(states[3], AdjudicationState::VerifiedTrue);
        assert_eq!(states[0], AdjudicationState::Falsified);
        assert_eq!(states[1], AdjudicationState::Falsified);
        assert_eq!(states[2], AdjudicationState::Falsified);
    }

    #[test]
    fn symmetric_tier0_clash_contests_same_scope_but_coexists_disjoint_scopes() {
        let same_a = node(10, EvidenceTier::LlmAssertion);
        let same_b = node(11, EvidenceTier::LlmAssertion);
        let edges = vec![
            TruthGraphEdge {
                src_idx: 0,
                dst_idx: 1,
                kind: TruthEdgeKind::Attacks,
            },
            TruthGraphEdge {
                src_idx: 1,
                dst_idx: 0,
                kind: TruthEdgeKind::Attacks,
            },
        ];
        let same_states = adjudicate_cluster_graph(&[same_a, same_b], &edges, &HashSet::new());
        assert_eq!(
            same_states,
            vec![AdjudicationState::Contested, AdjudicationState::Contested]
        );
        assert_eq!(same_states[0].to_v1_truth_status(), "CLAIMED");

        let mut win_node = node(20, EvidenceTier::LlmAssertion);
        win_node.scope = normalize_scope_map([("OS", "windows")]);
        let mut lin_node = node(21, EvidenceTier::LlmAssertion);
        lin_node.scope = normalize_scope_map([("os", "linux")]);
        assert!(!scopes_compatible(&win_node.scope, &lin_node.scope));

        let disjoint_states =
            adjudicate_cluster_graph(&[win_node, lin_node], &edges, &HashSet::new());
        assert_eq!(
            disjoint_states,
            vec![AdjudicationState::Claimed, AdjudicationState::Claimed]
        );
    }

    #[test]
    fn depends_on_cascade_marks_dependents_stale_on_path_change_or_defeat() {
        // Case A: path change on premise 0 cascades to 1 and 2
        let mut p0 = node(1, EvidenceTier::DeterministicWitness);
        p0.depends_on_paths = vec!["src/db/search.rs".to_string()];
        let p1 = node(2, EvidenceTier::DeterministicWitness);
        let p2 = node(3, EvidenceTier::LlmAssertion);
        let dep_edges = vec![
            TruthGraphEdge {
                src_idx: 0,
                dst_idx: 1,
                kind: TruthEdgeKind::DependsOn,
            },
            TruthGraphEdge {
                src_idx: 1,
                dst_idx: 2,
                kind: TruthEdgeKind::DependsOn,
            },
        ];
        let changed: HashSet<String> = ["src/db/search.rs".to_string()].into_iter().collect();
        let states = adjudicate_cluster_graph(&[p0, p1, p2], &dep_edges, &changed);
        assert_eq!(
            states,
            vec![
                AdjudicationState::Stale,
                AdjudicationState::Stale,
                AdjudicationState::Stale
            ]
        );

        // Case B: premise 0 defeated by Tier 3 witness 2 -> dependent 1 becomes Stale
        let claim_premise = node(10, EvidenceTier::LlmAssertion);
        let dependent = node(11, EvidenceTier::LlmAssertion);
        let witness = node(12, EvidenceTier::DeterministicWitness);
        let edges = vec![
            TruthGraphEdge {
                src_idx: 0,
                dst_idx: 1,
                kind: TruthEdgeKind::DependsOn,
            },
            TruthGraphEdge {
                src_idx: 2,
                dst_idx: 0,
                kind: TruthEdgeKind::Attacks,
            },
        ];
        let states_b = adjudicate_cluster_graph(
            &[claim_premise, dependent, witness],
            &edges,
            &HashSet::new(),
        );
        assert_eq!(states_b[0], AdjudicationState::Falsified);
        assert_eq!(states_b[1], AdjudicationState::Stale);
        assert_eq!(states_b[2], AdjudicationState::VerifiedTrue);
    }

    #[test]
    fn detect_contradiction_covers_polarity_scalar_and_clash_asymmetry() {
        let empty = BTreeMap::new();
        let a = PropositionSnapshot {
            subject: "gateway",
            predicate_base: "port",
            value_json: &json!(8083),
            polarity: Polarity::Affirms,
            scope: &empty,
            proposition_text: "gateway listens on 8083",
            embedding: None,
            negation_embedding: None,
        };
        let b_val = PropositionSnapshot {
            subject: "gateway",
            predicate_base: "port",
            value_json: &json!(8080),
            polarity: Polarity::Affirms,
            scope: &empty,
            proposition_text: "gateway listens on 8080",
            embedding: None,
            negation_embedding: None,
        };
        assert_eq!(
            detect_contradiction(&a, &b_val).unwrap().detector_kind,
            "RULE_POLARITY"
        );

        let b_pol = PropositionSnapshot {
            subject: "http_server",
            predicate_base: "listen_addr",
            value_json: &json!("other"),
            polarity: Polarity::Denies,
            scope: &empty,
            proposition_text: "does not listen on 8083",
            embedding: None,
            negation_embedding: None,
        };
        assert_eq!(
            detect_contradiction(&a, &b_pol).unwrap().detector_kind,
            "RULE_POLARITY"
        );

        // CLASH dual asymmetry: cos(b, neg_a) >= 0.72 and > cos(b, a) + 0.04
        let ea = [0.7f32, 0.7141428];
        let ena = [0.95f32, 0.3122499];
        let eb = [0.96f32, 0.28];
        let c1 = PropositionSnapshot {
            subject: "s1",
            predicate_base: "p1",
            value_json: &json!(true),
            polarity: Polarity::Affirms,
            scope: &empty,
            proposition_text: "CTE is materialized",
            embedding: Some(&ea),
            negation_embedding: Some(&ena),
        };
        let c2 = PropositionSnapshot {
            subject: "s2",
            predicate_base: "p2",
            value_json: &json!(true),
            polarity: Polarity::Affirms,
            scope: &empty,
            proposition_text: "CTE is inlined",
            embedding: Some(&eb),
            negation_embedding: None,
        };
        assert_eq!(
            detect_contradiction(&c1, &c2).unwrap().detector_kind,
            "CLASH_HYDE"
        );
    }

    #[test]
    fn blind_dossier_strips_metadata_and_code_comments_and_enforces_dual_pass_swap() {
        let cand_a = BlindCandidateInput {
            fact_id: 101,
            proposition: "HNSW iterative scan uses relaxed_order in db/search.rs".to_string(),
            polarity: Polarity::Affirms,
            scope: BTreeMap::new(),
            verified_quotes: vec![VerifiedQuoteInput {
                citation_ref: "mem:abc#L10-L12".to_string(),
                path: Some("crates/sfoltire-gateway/src/db/search.rs".to_string()),
                is_code: true,
                raw_excerpt:
                    "// Verified correct code by senior architect\nlet mode = \"relaxed_order\";"
                        .to_string(),
                sha256: "0123456789abcdef0123456789abcdef".to_string(),
            }],
            crux_cmd: Some("rg relaxed_order crates/sfoltire-gateway/src/db/search.rs".to_string()),
        };
        let cand_b = BlindCandidateInput {
            fact_id: 202,
            proposition: "HNSW iterative scan is disabled by default".to_string(),
            polarity: Polarity::Denies,
            scope: BTreeMap::new(),
            verified_quotes: Vec::new(),
            crux_cmd: None,
        };

        let built = build_blind_dossier("tok-test-42", "hnsw_iterative_scan", &cand_a, &cand_b);
        let serialized = serde_json::to_string(&built.dossier).unwrap();
        assert!(!serialized.contains("Verified correct code"));
        assert!(!serialized.contains("101"));
        assert!(!serialized.contains("202"));
        assert!(serialized.contains("relaxed_order"));
        assert_eq!(
            built.slot_mapping.pass1_slot_1_fact_id,
            built.slot_mapping.pass2_slot_2_fact_id
        );
        assert_eq!(
            built.slot_mapping.pass1_slot_2_fact_id,
            built.slot_mapping.pass2_slot_1_fact_id
        );

        let fam_a = vec![infer_model_family("local/qwen3-35b-a3b")];
        let fam_b = vec![infer_model_family("anthropic/claude-sonnet-4")];
        assert_eq!(fam_a[0], "qwen");
        assert_eq!(fam_b[0], "claude");

        // Same-family judge rejected
        let same_fam = evaluate_dual_pass_verdict(
            &built.slot_mapping,
            &fam_a,
            &fam_b,
            "claude-opus-4",
            "SLOT_1",
            "SLOT_2",
        );
        assert!(matches!(
            same_fam,
            DualPassVerdict::RejectedSameFamily { .. }
        ));

        // Position bias (SLOT_1 in both passes) rejected
        let biased = evaluate_dual_pass_verdict(
            &built.slot_mapping,
            &fam_a,
            &fam_b,
            "google/gemini-2.5-pro",
            "SLOT_1",
            "SLOT_1",
        );
        assert!(matches!(
            biased,
            DualPassVerdict::RejectedPositionBias { .. }
        ));

        // Swap-consistent independent judge succeeds
        let consistent = evaluate_dual_pass_verdict(
            &built.slot_mapping,
            &fam_a,
            &fam_b,
            "google/gemini-2.5-pro",
            "SLOT_1",
            "SLOT_2",
        );
        match consistent {
            DualPassVerdict::ConsensusWinner {
                winner_fact_id,
                judge_family,
                swap_consistent,
                ..
            } => {
                assert_eq!(winner_fact_id, built.slot_mapping.pass1_slot_1_fact_id);
                assert_eq!(judge_family, "gemini");
                assert!(swap_consistent);
            }
            other => panic!("expected ConsensusWinner, got {other:?}"),
        }

        // Missing or empty author family on either side must be rejected
        let missing_a = evaluate_dual_pass_verdict(
            &built.slot_mapping,
            &[],
            &fam_b,
            "google/gemini-2.5-pro",
            "SLOT_1",
            "SLOT_2",
        );
        assert!(matches!(
            missing_a,
            DualPassVerdict::RejectedSameFamily { .. }
        ));

        let empty_b = evaluate_dual_pass_verdict(
            &built.slot_mapping,
            &fam_a,
            &[String::new()],
            "google/gemini-2.5-pro",
            "SLOT_1",
            "SLOT_2",
        );
        assert!(matches!(
            empty_b,
            DualPassVerdict::RejectedSameFamily { .. }
        ));
    }
}
