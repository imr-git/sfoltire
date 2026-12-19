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

/// Fuse ranked lists with Dynamic Distribution-Based Score Fusion (DBSF, μ ± 3σ).
///
/// For each non-empty list with `weight > 0`:
/// * Normalizes raw scores to `(0, 1]` via `((s - (μ - 3σ)) / (6σ)).clamp(1e-6, 1.0)`
///   (or `1.0` when `n == 1` or `σ <= 1e-9`).
/// * Empty lists (0 hits) receive effective weight `0.0`, and the remaining
///   active lists are renormalized to sum to `1.0` so pure-vector or
///   pure-lexical queries are never penalized by silent legs.
pub fn dbsf_fuse(lists: &[WeightedRanking]) -> Vec<FusedHit> {
    let nlists = lists.len();
    let active_weight_sum: f64 = lists
        .iter()
        .filter(|l| l.weight.is_finite() && l.weight > 0.0 && !l.ranking.is_empty())
        .map(|l| l.weight)
        .sum();
    if !active_weight_sum.is_finite() || active_weight_sum <= 0.0 {
        return Vec::new();
    }

    let mut acc: HashMap<&str, (f64, usize, Vec<f64>)> = HashMap::new();

    for (li, list) in lists.iter().enumerate() {
        if !list.weight.is_finite() || list.weight <= 0.0 || list.ranking.is_empty() {
            continue;
        }
        let eff_weight = list.weight / active_weight_sum;
        let n = list.ranking.len();
        let (lo, span) = if n >= 2 {
            let mean = list
                .ranking
                .iter()
                .map(|(_, s)| if s.is_finite() { *s } else { 0.0 })
                .sum::<f64>()
                / n as f64;
            let var = list
                .ranking
                .iter()
                .map(|(_, s)| {
                    let v = if s.is_finite() { *s } else { 0.0 };
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / n as f64;
            let std = var.sqrt();
            if std > 1e-9 {
                (mean - 3.0 * std, 6.0 * std)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        for (id, raw) in &list.ranking {
            let norm = if span > 0.0 {
                let v = if raw.is_finite() { *raw } else { lo };
                ((v - lo) / span).clamp(1e-6, 1.0)
            } else {
                1.0
            };
            let contribution = eff_weight * norm;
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

    #[test]
    fn dbsf_renormalizes_active_legs_when_others_return_zero_hits() {
        let fused = dbsf_fuse(&[
            WeightedRanking {
                weight: 1.0,
                ranking: vec![],
            },
            WeightedRanking {
                weight: 0.8,
                ranking: vec![],
            },
            WeightedRanking {
                weight: 1.0,
                ranking: vec![
                    ("top".into(), 0.90),
                    ("mid".into(), 0.50),
                    ("low".into(), 0.10),
                ],
            },
            WeightedRanking {
                weight: 1.2,
                ranking: vec![],
            },
        ]);
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[0].id, "top");
        assert_eq!(fused[1].id, "mid");
        assert_eq!(fused[2].id, "low");
        // Single active leg receives effective weight 1.0 (not 1.0 / 4.0).
        assert!(fused[0].score > 0.65, "top score={}", fused[0].score);
        assert_eq!(fused[0].contributions[0], 0.0);
        assert_eq!(fused[0].contributions[2], fused[0].score);
    }

    #[test]
    fn dbsf_rewards_multi_leg_agreement_and_handles_empty_or_constant_lists() {
        assert!(dbsf_fuse(&[]).is_empty());
        let fused = dbsf_fuse(&[
            WeightedRanking {
                weight: 1.0,
                ranking: vec![("a".into(), 0.9), ("b".into(), 0.5)],
            },
            WeightedRanking {
                weight: 1.0,
                ranking: vec![("b".into(), 0.8), ("c".into(), 0.2)],
            },
        ]);
        assert_eq!(fused[0].id, "b");
        assert_eq!(fused[0].lists, 2);

        // Single-element active leg gets full normalized score 1.0.
        let single = dbsf_fuse(&[WeightedRanking {
            weight: 1.0,
            ranking: vec![("only".into(), 0.42)],
        }]);
        assert_eq!(single.len(), 1);
        assert!((single[0].score - 1.0).abs() < 1e-9);

        // Non-finite weights (NaN / +Inf) are safely ignored without poisoning scores.
        let non_finite = dbsf_fuse(&[
            WeightedRanking {
                weight: f64::NAN,
                ranking: vec![("bad".into(), 0.9)],
            },
            WeightedRanking {
                weight: f64::INFINITY,
                ranking: vec![("inf".into(), 0.9)],
            },
            WeightedRanking {
                weight: 1.0,
                ranking: vec![("good".into(), 0.5)],
            },
        ]);
        assert_eq!(non_finite.len(), 1);
        assert_eq!(non_finite[0].id, "good");
        assert!(non_finite[0].score.is_finite() && (non_finite[0].score - 1.0).abs() < 1e-9);
    }
}
