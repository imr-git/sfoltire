//! Weighted graph + personalised PageRank over the `code_edges` table.
//!
//! This is a real power-iteration PPR, not a degree heuristic:
//!
//! ```text
//! r ← (1−α)·p + α·(d·p + M·r)
//! ```
//!
//! where `M` is the column-stochastic transition matrix (`M[i][j] = w(i→j) /
//! out(i)`), `d` is the dangling mass (nodes without outgoing edges) and `p` is
//! the personalised restart distribution seeded by the lexical/semantic hits.
//! Iteration stops when the L1 change is below `tolerance`. PageRank mass is
//! conserved (`Σr = 1`), which makes the resulting scores directly comparable
//! across queries.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CodeGraph {
    nodes: Vec<String>,
    index: HashMap<String, usize>,
    /// Outgoing adjacency: (target, weight).
    out: Vec<Vec<(usize, f64)>>,
    out_sum: Vec<f64>,
    edge_count: usize,
}

impl Default for CodeGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeGraph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            index: HashMap::new(),
            out: Vec::new(),
            out_sum: Vec::new(),
            edge_count: 0,
        }
    }

    pub fn from_edges<I>(edges: I) -> Self
    where
        I: IntoIterator<Item = (String, String, f64)>,
    {
        let mut g = Self::new();
        for (src, dst, weight) in edges {
            g.add_edge(&src, &dst, weight);
        }
        g
    }

    pub fn add_node(&mut self, id: &str) -> usize {
        if let Some(&i) = self.index.get(id) {
            return i;
        }
        let i = self.nodes.len();
        self.nodes.push(id.to_string());
        self.index.insert(id.to_string(), i);
        self.out.push(Vec::new());
        self.out_sum.push(0.0);
        i
    }

    pub fn add_edge(&mut self, src: &str, dst: &str, weight: f64) {
        if weight <= 0.0 || !weight.is_finite() {
            return;
        }
        let s = self.add_node(src);
        let d = self.add_node(dst);
        // Merge duplicate edges (same pair) to keep the transition matrix sparse
        // and deterministic.
        if let Some(slot) = self.out[s].iter_mut().find(|(t, _)| *t == d) {
            slot.1 += weight;
        } else {
            self.out[s].push((d, weight));
        }
        self.out_sum[s] += weight;
        self.edge_count += 1;
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edge_count
    }

    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.index.get(id).copied()
    }

    pub fn node_name(&self, i: usize) -> &str {
        &self.nodes[i]
    }

    pub fn nodes(&self) -> &[String] {
        &self.nodes
    }
}

#[derive(Debug, Clone)]
pub struct PprConfig {
    pub damping: f64,
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl Default for PprConfig {
    fn default() -> Self {
        Self {
            damping: 0.85,
            tolerance: 1e-8,
            max_iterations: 100,
        }
    }
}

/// Compute personalised PageRank scores for every node.
///
/// `seeds` are `(node_index, weight)` pairs; weights are normalised internally.
/// An empty seed set yields the uniform distribution (plain PageRank).
pub fn personalized_pagerank(
    graph: &CodeGraph,
    seeds: &[(usize, f64)],
    cfg: &PprConfig,
) -> Vec<f64> {
    let n = graph.node_count();
    if n == 0 {
        return Vec::new();
    }
    let damping = cfg.damping.clamp(0.0, 1.0);
    let mut restart = vec![0.0f64; n];

    let mut total = 0.0;
    for &(idx, w) in seeds {
        if idx < n && w > 0.0 && w.is_finite() {
            restart[idx] += w;
            total += w;
        }
    }
    if total <= 0.0 {
        for r in restart.iter_mut() {
            *r = 1.0 / n as f64;
        }
    } else {
        for r in restart.iter_mut() {
            *r /= total;
        }
    }

    let mut rank = restart.clone();
    let mut next = vec![0.0f64; n];

    for _ in 0..cfg.max_iterations {
        let dangling: f64 = (0..n)
            .filter(|&i| graph.out_sum[i] <= 0.0)
            .map(|i| rank[i])
            .sum();

        for j in 0..n {
            next[j] = (1.0 - damping) * restart[j] + damping * dangling * restart[j];
        }

        for i in 0..n {
            let denom = graph.out_sum[i];
            if denom <= 0.0 {
                continue;
            }
            let share = damping * rank[i] / denom;
            if share == 0.0 {
                continue;
            }
            for &(j, w) in &graph.out[i] {
                next[j] += share * w;
            }
        }

        let delta: f64 = next
            .iter()
            .zip(rank.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        std::mem::swap(&mut rank, &mut next);
        if delta < cfg.tolerance {
            break;
        }
    }

    // Renormalise to absorb floating-point drift.
    let sum: f64 = rank.iter().sum();
    if sum > 0.0 {
        for r in rank.iter_mut() {
            *r /= sum;
        }
    }
    rank
}

/// Top-`k` nodes by score. Ties break on node name for deterministic output.
pub fn top_k(graph: &CodeGraph, scores: &[f64], k: usize) -> Vec<(String, f64)> {
    let mut items: Vec<(String, f64)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (graph.node_name(i).to_string(), s))
        .collect();
    items.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    items.truncate(k);
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score_of(g: &CodeGraph, scores: &[f64], name: &str) -> f64 {
        scores[g.index_of(name).unwrap()]
    }

    #[test]
    fn empty_graph_is_empty() {
        let g = CodeGraph::new();
        assert!(personalized_pagerank(&g, &[], &PprConfig::default()).is_empty());
    }

    #[test]
    fn two_node_symmetric_graph_is_uniform() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", 1.0);
        g.add_edge("b", "a", 1.0);
        let seeds = vec![
            (g.index_of("a").unwrap(), 1.0),
            (g.index_of("b").unwrap(), 1.0),
        ];
        let r = personalized_pagerank(&g, &seeds, &PprConfig::default());
        assert!((r[0] - 0.5).abs() < 1e-9);
        assert!((r[1] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn mass_is_conserved_with_dangling_nodes() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", 1.0);
        g.add_edge("b", "c", 1.0); // c dangles
        g.add_node("d"); // isolated, dangles
        let seeds = vec![(g.index_of("a").unwrap(), 1.0)];
        let r = personalized_pagerank(&g, &seeds, &PprConfig::default());
        let sum: f64 = r.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "mass = {sum}");
    }

    #[test]
    fn chain_ranks_decay_from_seed() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", 1.0);
        g.add_edge("b", "c", 1.0);
        g.add_edge("c", "a", 1.0);
        let seeds = vec![(g.index_of("a").unwrap(), 1.0)];
        let r = personalized_pagerank(&g, &seeds, &PprConfig::default());
        let a = score_of(&g, &r, "a");
        let b = score_of(&g, &r, "b");
        let c = score_of(&g, &r, "c");
        assert!(a > b, "a={a} b={b}");
        assert!(b > c, "b={b} c={c}");
    }

    #[test]
    fn star_center_beats_leaves() {
        let mut g = CodeGraph::new();
        for leaf in ["l1", "l2", "l3", "l4"] {
            g.add_edge(leaf, "hub", 1.0);
            g.add_edge("hub", leaf, 1.0);
        }
        let seeds: Vec<(usize, f64)> = g
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, _)| (i, 1.0))
            .collect();
        let r = personalized_pagerank(&g, &seeds, &PprConfig::default());
        let hub = score_of(&g, &r, "hub");
        for leaf in ["l1", "l2", "l3", "l4"] {
            assert!(hub > score_of(&g, &r, leaf));
        }
    }

    #[test]
    fn personalised_beats_uniform_for_seeded_node() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", 1.0);
        g.add_edge("b", "a", 1.0);
        g.add_edge("b", "c", 1.0);
        g.add_edge("c", "a", 1.0);
        let uniform = personalized_pagerank(&g, &[], &PprConfig::default());
        let seeded = personalized_pagerank(
            &g,
            &[(g.index_of("b").unwrap(), 1.0)],
            &PprConfig::default(),
        );
        let b_uniform = score_of(&g, &uniform, "b");
        let b_seeded = score_of(&g, &seeded, "b");
        assert!(
            b_seeded > b_uniform,
            "seeded={b_seeded} uniform={b_uniform}"
        );
    }

    #[test]
    fn edge_weight_biases_flow() {
        let mut g = CodeGraph::new();
        g.add_edge("seed", "heavy", 9.0);
        g.add_edge("seed", "light", 1.0);
        let seeds = vec![(g.index_of("seed").unwrap(), 1.0)];
        let r = personalized_pagerank(&g, &seeds, &PprConfig::default());
        assert!(score_of(&g, &r, "heavy") > score_of(&g, &r, "light"));
    }

    #[test]
    fn duplicate_edges_merge() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", 1.0);
        g.add_edge("a", "b", 2.0);
        assert_eq!(g.edge_count(), 2);
        assert_eq!(g.node_count(), 2);
        assert_eq!(g.out[g.index_of("a").unwrap()].len(), 1);
        assert_eq!(g.out_sum[g.index_of("a").unwrap()], 3.0);
    }

    #[test]
    fn invalid_weights_ignored() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", f64::NAN);
        g.add_edge("a", "c", -1.0);
        g.add_edge("a", "d", 1.0);
        assert_eq!(g.node_count(), 2);
        assert_eq!(g.edge_count(), 1);
    }

    #[test]
    fn top_k_is_deterministic_on_ties() {
        let mut g = CodeGraph::new();
        g.add_node("b");
        g.add_node("a");
        let scores = vec![0.5, 0.5];
        let top = top_k(&g, &scores, 2);
        assert_eq!(top[0].0, "a");
        assert_eq!(top[1].0, "b");
    }

    #[test]
    fn damping_zero_returns_restart_distribution() {
        let mut g = CodeGraph::new();
        g.add_edge("a", "b", 1.0);
        let seeds = vec![(g.index_of("a").unwrap(), 1.0)];
        let cfg = PprConfig {
            damping: 0.0,
            ..Default::default()
        };
        let r = personalized_pagerank(&g, &seeds, &cfg);
        assert!((score_of(&g, &r, "a") - 1.0).abs() < 1e-12);
        assert!((score_of(&g, &r, "b")).abs() < 1e-12);
    }
}
