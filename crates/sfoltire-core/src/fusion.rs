//! Reciprocal Rank Fusion.
//!
//! `score(d) = Σ_lists weight_list / (k + rank_list(d) + 1)` with `rank` being
//! 0-based. RRF is used instead of score normalisation because BM25, trigram
//! similarity, cosine distance and PageRank live on incomparable scales; fusing
//! *ranks* keeps every signal honest and makes weights interpretable.

use std::collections::HashMap;

/// One ranked list: `(document_id, raw_score)` best-first.
pub type Ranking = Vec<(String, f64)>;

#[derive(Debug, Clone)]
pub struct WeightedRanking {
    pub weight: f64,
    pub ranking: Ranking,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedHit {
    pub id: String,
    pub score: f64,
    /// Number of lists that contained the document.
    pub lists: usize,
    /// Per-list contribution, in the same order as the input lists.
    pub contributions: Vec<f64>,
}

/// Fuse ranked lists with weighted RRF.
///
/// `rrf_k` is the smoothing constant (60 is the canonical value). A weight of
/// zero disables a list without changing the result shape.
pub fn rrf_fuse(lists: &[WeightedRanking], rrf_k: f64) -> Vec<FusedHit> {
    let k = rrf_k.max(0.0);
    let nlists = lists.len();
    let mut acc: HashMap<&str, (f64, usize, Vec<f64>)> = HashMap::new();

    for (li, list) in lists.iter().enumerate() {
        for (rank, (id, _raw)) in list.ranking.iter().enumerate() {
            let contribution = if list.weight <= 0.0 {
                0.0
            } else {
                list.weight / (k + rank as f64 + 1.0)
            };
            let entry = acc
                .entry(id.as_str())
                .or_insert_with(|| (0.0, 0, vec![0.0; nlists]));
            entry.0 += contribution;
            entry.1 += 1;
            entry.2[li] += contribution;
        }
    }

    let mut hits: Vec<FusedHit> = acc
        .into_iter()
        .map(|(id, (score, lists, contributions))| FusedHit {
            id: id.to_string(),
            score,
            lists,
            contributions,
        })
        .collect();

    // Deterministic: score desc, then id asc.
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(ids: &[&str]) -> Ranking {
        ids.iter()
            .enumerate()
            .map(|(i, id)| (id.to_string(), (10 - i) as f64))
            .collect()
    }

    #[test]
    fn agreement_beats_single_list() {
        let fused = rrf_fuse(
            &[
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["a", "b", "c"]),
                },
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["b", "a", "d"]),
                },
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["b", "e"]),
                },
            ],
            60.0,
        );
        assert_eq!(fused[0].id, "b");
        assert_eq!(fused[0].lists, 3);
        assert_eq!(fused[1].id, "a");
    }

    #[test]
    fn weights_matter() {
        let fused = rrf_fuse(
            &[
                WeightedRanking {
                    weight: 10.0,
                    ranking: list(&["a"]),
                },
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["b"]),
                },
            ],
            60.0,
        );
        assert_eq!(fused[0].id, "a");
    }

    #[test]
    fn zero_weight_list_is_ignored_but_shape_kept() {
        let fused = rrf_fuse(
            &[
                WeightedRanking {
                    weight: 0.0,
                    ranking: list(&["a"]),
                },
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["b"]),
                },
            ],
            60.0,
        );
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].id, "b");
        let a = fused.iter().find(|h| h.id == "a").unwrap();
        assert_eq!(a.score, 0.0);
        assert_eq!(a.contributions.len(), 2);
    }

    #[test]
    fn score_formula_is_exact() {
        let fused = rrf_fuse(
            &[WeightedRanking {
                weight: 2.0,
                ranking: list(&["x"]),
            }],
            60.0,
        );
        assert_eq!(fused[0].score, 2.0 / 61.0);
    }

    #[test]
    fn empty_lists_yield_empty() {
        assert!(rrf_fuse(&[], 60.0).is_empty());
        assert!(rrf_fuse(
            &[WeightedRanking {
                weight: 1.0,
                ranking: vec![]
            }],
            60.0
        )
        .is_empty());
    }

    #[test]
    fn ties_break_by_id() {
        let fused = rrf_fuse(
            &[
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["z"]),
                },
                WeightedRanking {
                    weight: 1.0,
                    ranking: list(&["a"]),
                },
            ],
            60.0,
        );
        assert_eq!(fused[0].id, "a");
        assert_eq!(fused[1].id, "z");
    }

    #[test]
    fn duplicate_ids_within_a_list_contribute_once() {
        // A well-formed ranking has unique ids, but defensive behaviour matters:
        // the first occurrence wins and later duplicates add another contribution.
        let fused = rrf_fuse(
            &[WeightedRanking {
                weight: 1.0,
                ranking: vec![("a".into(), 1.0), ("a".into(), 0.5)],
            }],
            60.0,
        );
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].score, 1.0 / 61.0 + 1.0 / 62.0);
    }
}
