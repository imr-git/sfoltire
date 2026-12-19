//! Bi-temporal epistemic ledger.
//!
//! Invariants enforced here (not just by the schema):
//!
//! * at most one live `VERIFIED_TRUE` per `(project, subject, predicate)`; a new
//!   verified value supersedes the previous one instead of overwriting it,
//! * `CLAIMED` facts never touch verified truth — they are hypotheses,
//! * `FALSIFIED` retires the live verified fact and leaves a tombstone,
//! * a change to a file listed in `depends_on_paths` marks facts `STALE`
//!   recursively, following both path dependencies and `evidence_ref =
//!   'fact:<id>'` references.

use chrono::Utc;
use sqlx::PgPool;

use crate::db::models::{BlackboardAuthorStat, BlackboardStats, NewFact, TruthAnswer, TruthFact};
use crate::error::GatewayError;

const ALLOWED: &[&str] = &[
    "VERIFIED_TRUE",
    "FALSIFIED",
    "SUPERSEDED",
    "CLAIMED",
    "STALE",
];

pub async fn report_fact(pool: &PgPool, fact: NewFact) -> Result<TruthFact, GatewayError> {
    let status = fact.truth_status.to_ascii_uppercase();
    if !ALLOWED.contains(&status.as_str()) {
        return Err(GatewayError::bad_request(format!(
            "invalid truth_status {status:?}; expected one of {ALLOWED:?}"
        )));
    }
    match status.as_str() {
        "SUPERSEDED" | "STALE" => {
            return Err(GatewayError::bad_request(
                "SUPERSEDED and STALE are derived states; report CLAIMED, VERIFIED_TRUE or FALSIFIED",
            ));
        }
        _ => {}
    }
    let confidence = if fact.confidence.is_finite() && fact.confidence > 0.0 {
        fact.confidence.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut tx = pool.begin().await?;

    // Serialize concurrent multi-agent writes on the exact same
    // `(project, subject, predicate)` key even when no row exists yet (preventing
    // `idx_truth_active` unique violations under parallel Blackboard writers).
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2 || ':' || $3))")
        .bind(&fact.project)
        .bind(&fact.subject)
        .bind(&fact.predicate)
        .execute(&mut *tx)
        .await?;

    let active = sqlx::query_as::<_, TruthFact>(
        r#"
        SELECT id, project, subject, predicate, value_json, truth_status,
               supersedes_id, depends_on_paths, evidence_type, evidence_ref,
               author_agent, author_model, session_id, confidence,
               valid_from, invalidated_at, created_at
        FROM truth_facts
        WHERE project = $1 AND subject = $2 AND predicate = $3
          AND truth_status = 'VERIFIED_TRUE' AND invalidated_at IS NULL
        ORDER BY created_at DESC
        LIMIT 1
        FOR UPDATE
        "#,
    )
    .bind(&fact.project)
    .bind(&fact.subject)
    .bind(&fact.predicate)
    .fetch_optional(&mut *tx)
    .await?;

    // Idempotent re-verification: same value, same status → keep the existing
    // row and refresh evidence + optional author attribution.
    if let Some(existing) = &active {
        if status == "VERIFIED_TRUE" && existing.value_json == fact.value_json {
            let author_agent = if fact.author_agent.is_empty() {
                &existing.author_agent
            } else {
                &fact.author_agent
            };
            let author_model = if fact.author_model.is_empty() {
                &existing.author_model
            } else {
                &fact.author_model
            };
            let session_id = fact.session_id.or(existing.session_id);
            let refreshed = sqlx::query_as::<_, TruthFact>(
                r#"
                UPDATE truth_facts
                SET evidence_type = $2, evidence_ref = $3,
                    depends_on_paths = $4,
                    author_agent = $5, author_model = $6,
                    session_id = $7, confidence = $8
                WHERE id = $1
                RETURNING id, project, subject, predicate, value_json, truth_status,
                          supersedes_id, depends_on_paths, evidence_type, evidence_ref,
                          author_agent, author_model, session_id, confidence,
                          valid_from, invalidated_at, created_at
                "#,
            )
            .bind(existing.id)
            .bind(&fact.evidence_type)
            .bind(&fact.evidence_ref)
            .bind(&fact.depends_on_paths)
            .bind(author_agent)
            .bind(author_model)
            .bind(session_id)
            .bind(confidence)
            .fetch_one(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(refreshed);
        }
    }

    // If a verified fact previously turned STALE (due to a file edit) and is now
    // being re-verified or falsified, link `supersedes_id` to that STALE row and
    // close its `invalidated_at` timestamp so the causal chain stays unbroken.
    let latest_stale_id =
        if active.is_none() && (status == "VERIFIED_TRUE" || status == "FALSIFIED") {
            sqlx::query_scalar::<_, i64>(
                r#"
            SELECT id
            FROM truth_facts
            WHERE project = $1 AND subject = $2 AND predicate = $3
              AND truth_status = 'STALE' AND invalidated_at IS NULL
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            "#,
            )
            .bind(&fact.project)
            .bind(&fact.subject)
            .bind(&fact.predicate)
            .fetch_optional(&mut *tx)
            .await?
        } else {
            None
        };

    // A verified value or a tombstone retires live hypotheses and unclosed STALE
    // rows for the same key.
    if status == "VERIFIED_TRUE" || status == "FALSIFIED" {
        sqlx::query(
            r#"
            UPDATE truth_facts
            SET truth_status = CASE WHEN truth_status = 'CLAIMED' THEN 'SUPERSEDED' ELSE truth_status END,
                invalidated_at = now()
            WHERE project = $1 AND subject = $2 AND predicate = $3
              AND truth_status IN ('CLAIMED', 'STALE') AND invalidated_at IS NULL
            "#,
        )
        .bind(&fact.project)
        .bind(&fact.subject)
        .bind(&fact.predicate)
        .execute(&mut *tx)
        .await?;
    }

    // Only VERIFIED_TRUE and FALSIFIED retire an active verified truth;
    // CLAIMED hypotheses coexist without touching live verified facts.
    let mutates_truth = matches!(status.as_str(), "VERIFIED_TRUE" | "FALSIFIED");
    let supersedes = if mutates_truth {
        active.as_ref().map(|f| f.id).or(latest_stale_id)
    } else {
        None
    };

    if mutates_truth {
        if let Some(existing) = &active {
            // Retire the live fact; keep its value for history.
            sqlx::query(
                r#"
                UPDATE truth_facts
                SET truth_status = 'SUPERSEDED', invalidated_at = now()
                WHERE id = $1
                "#,
            )
            .bind(existing.id)
            .execute(&mut *tx)
            .await?;
        }
    }

    let subordinate_claimed = status == "CLAIMED" && active.is_some();
    let initial_invalidated_at = if subordinate_claimed {
        Some(Utc::now())
    } else {
        None
    };
    let inserted = sqlx::query_as::<_, TruthFact>(
        r#"
        INSERT INTO truth_facts
            (project, subject, predicate, value_json, truth_status, supersedes_id,
             depends_on_paths, evidence_type, evidence_ref,
             author_agent, author_model, session_id, confidence, valid_from, invalidated_at)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, now(), $14)
        RETURNING id, project, subject, predicate, value_json, truth_status,
                  supersedes_id, depends_on_paths, evidence_type, evidence_ref,
                  author_agent, author_model, session_id, confidence,
                  valid_from, invalidated_at, created_at
        "#,
    )
    .bind(&fact.project)
    .bind(&fact.subject)
    .bind(&fact.predicate)
    .bind(&fact.value_json)
    .bind(&status)
    .bind(supersedes)
    .bind(&fact.depends_on_paths)
    .bind(&fact.evidence_type)
    .bind(&fact.evidence_ref)
    .bind(&fact.author_agent)
    .bind(&fact.author_model)
    .bind(fact.session_id)
    .bind(confidence)
    .bind(initial_invalidated_at)
    .fetch_one(&mut *tx)
    .await?;

    tx.commit().await?;
    Ok(inserted)
}

/// Explicit revocation label for rows returned when revoked rows are included.
/// `superseded_by` points forward to the newer fact that retired this row
/// (unlike `fact.supersedes_id`, which points backward to an older row).
pub fn format_revoked_tag(fact: &TruthFact, superseded_by: Option<i64>) -> Option<String> {
    let ts = fact.invalidated_at?;
    let sup = superseded_by.map_or_else(|| "none".to_string(), |id| id.to_string());
    Some(format!(
        "[REVOKED {} | superseded_by={sup}]",
        ts.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
    ))
}

/// Resolve forward `superseded_by` pointers and populate `revoked_tag` in one
/// batched query for any revoked rows (`invalidated_at.is_some()`) in `rows`.
pub async fn annotate_revoked_facts(
    pool: &PgPool,
    rows: &mut [TruthFact],
) -> Result<(), GatewayError> {
    let revoked_ids: Vec<i64> = rows
        .iter()
        .filter(|r| r.invalidated_at.is_some())
        .map(|r| r.id)
        .collect();
    if revoked_ids.is_empty() {
        return Ok(());
    }

    let pairs: Vec<(i64, Option<i64>)> = sqlx::query_as(
        r#"
        SELECT f.id,
               COALESCE(
                   (SELECT c.id FROM truth_facts c
                    WHERE c.supersedes_id = f.id
                    ORDER BY c.id DESC LIMIT 1),
                   (SELECT a.id FROM truth_facts a
                    WHERE a.project = f.project
                      AND a.subject = f.subject
                      AND a.predicate = f.predicate
                      AND a.invalidated_at IS NULL
                      AND a.truth_status IN ('VERIFIED_TRUE', 'FALSIFIED')
                      AND a.id <> f.id
                    ORDER BY a.id DESC LIMIT 1)
               ) AS superseded_by_id
        FROM truth_facts f
        WHERE f.id = ANY($1::bigint[])
        "#,
    )
    .bind(&revoked_ids)
    .fetch_all(pool)
    .await?;

    let map: std::collections::HashMap<i64, Option<i64>> = pairs.into_iter().collect();
    for fact in rows.iter_mut() {
        if fact.invalidated_at.is_some() {
            let sup_by = map.get(&fact.id).copied().flatten();
            fact.superseded_by = sup_by;
            fact.revoked_tag = format_revoked_tag(fact, sup_by);
        }
    }
    Ok(())
}

/// Current belief plus live history (`invalidated_at IS NULL` by default).
pub async fn truth_query(
    pool: &PgPool,
    project: &str,
    subject: &str,
    predicate: Option<&str>,
) -> Result<TruthAnswer, GatewayError> {
    truth_query_with_options(pool, project, subject, predicate, false).await
}

/// Current belief plus history, filtering `invalidated_at IS NULL` by default.
/// When `include_revoked == true`, revoked rows are included in `history`
/// (never promoted to `current`) and explicitly tagged with
/// `[REVOKED <ts> | superseded_by=<id>]`.
pub async fn truth_query_with_options(
    pool: &PgPool,
    project: &str,
    subject: &str,
    predicate: Option<&str>,
    include_revoked: bool,
) -> Result<TruthAnswer, GatewayError> {
    let mut rows = sqlx::query_as::<_, TruthFact>(
        r#"
        SELECT id, project, subject, predicate, value_json, truth_status,
               supersedes_id, depends_on_paths, evidence_type, evidence_ref,
               author_agent, author_model, session_id, confidence,
               valid_from, invalidated_at, created_at
        FROM truth_facts
        WHERE project = $1 AND subject = $2
          AND ($3::text IS NULL OR predicate = $3)
          AND ($4::bool OR invalidated_at IS NULL)
        ORDER BY (invalidated_at IS NULL) DESC, created_at DESC, id DESC
        "#,
    )
    .bind(project)
    .bind(subject)
    .bind(predicate)
    .bind(include_revoked)
    .fetch_all(pool)
    .await?;

    if include_revoked {
        annotate_revoked_facts(pool, &mut rows).await?;
    }

    let current = rows
        .iter()
        .find(|f| f.invalidated_at.is_none() && f.truth_status == "VERIFIED_TRUE")
        .or_else(|| {
            rows.iter()
                .find(|f| f.invalidated_at.is_none() && f.truth_status == "FALSIFIED")
        })
        .or_else(|| {
            rows.iter()
                .find(|f| f.invalidated_at.is_none() && f.truth_status == "CLAIMED")
        })
        .cloned();

    let stale_fact = if current.is_none() {
        rows.iter()
            .find(|f| f.invalidated_at.is_none() && f.truth_status == "STALE")
            .cloned()
    } else {
        None
    };

    let history = rows
        .into_iter()
        .filter(|f| Some(f.id) != current.as_ref().map(|c| c.id))
        .collect();

    Ok(TruthAnswer {
        current,
        stale_fact,
        history,
    })
}

/// Mark every live verified fact that depends (directly or transitively) on any
/// of `changed_paths` as `STALE`. Returns the affected fact ids.
pub async fn propagate_stale(
    pool: &PgPool,
    project: &str,
    changed_paths: &[String],
) -> Result<Vec<i64>, GatewayError> {
    if changed_paths.is_empty() {
        return Ok(Vec::new());
    }

    let ids = sqlx::query_scalar::<_, i64>(
        r#"
        WITH RECURSIVE seeds AS (
            SELECT id, subject
            FROM truth_facts
            WHERE project = $1
              AND truth_status = 'VERIFIED_TRUE'
              AND invalidated_at IS NULL
              AND (
                    depends_on_paths && $2::text[]
                 OR EXISTS (
                        SELECT 1
                        FROM unnest(COALESCE(depends_on_paths, '{}'::text[])) AS dp(p),
                             unnest($2::text[]) AS cp(p)
                        WHERE dp.p <> '' AND cp.p <> ''
                          AND (
                                dp.p = cp.p
                             OR right(cp.p, length(dp.p) + 1) = '/' || dp.p
                             OR right(dp.p, length(cp.p) + 1) = '/' || cp.p
                          )
                    )
              )
        ), cascade AS (
            SELECT id, subject FROM seeds
            UNION
            SELECT f.id, f.subject
            FROM truth_facts f
            JOIN cascade c
              ON f.project = $1
             AND f.truth_status = 'VERIFIED_TRUE'
             AND f.invalidated_at IS NULL
             AND (
                   f.depends_on_paths && ARRAY[c.subject]
                OR f.evidence_ref = 'fact:' || c.id::text
             )
        )
        UPDATE truth_facts
        SET truth_status = 'STALE'
        WHERE id IN (SELECT id FROM cascade)
        RETURNING id
        "#,
    )
    .bind(project)
    .bind(changed_paths)
    .fetch_all(pool)
    .await?;

    Ok(ids)
}

/// Explicitly retire a fact (e.g. the whole project was re-indexed).
pub async fn invalidate_fact(
    pool: &PgPool,
    id: i64,
    status: &str,
) -> Result<Option<TruthFact>, GatewayError> {
    let status = status.to_ascii_uppercase();
    if !matches!(status.as_str(), "FALSIFIED" | "SUPERSEDED" | "STALE") {
        return Err(GatewayError::bad_request(
            "invalidate_fact accepts FALSIFIED, SUPERSEDED or STALE",
        ));
    }
    let fact = sqlx::query_as::<_, TruthFact>(
        r#"
        UPDATE truth_facts
        SET truth_status = $2, invalidated_at = now()
        WHERE id = $1
        RETURNING id, project, subject, predicate, value_json, truth_status,
                  supersedes_id, depends_on_paths, evidence_type, evidence_ref,
                  author_agent, author_model, session_id, confidence,
                  valid_from, invalidated_at, created_at
        "#,
    )
    .bind(id)
    .bind(&status)
    .fetch_optional(pool)
    .await?;
    Ok(fact)
}

/// Multi-agent Blackboard telemetry rollup for a project (`LbMAS` / `Blackboard`).
pub async fn blackboard_stats(
    pool: &PgPool,
    project: &str,
) -> Result<BlackboardStats, GatewayError> {
    let counts = sqlx::query_as::<_, (i64, i64, i64, i64, i64, i64, i64, i64)>(
        r#"
        SELECT
            COUNT(*)::bigint AS total_facts,
            COUNT(*) FILTER (WHERE truth_status = 'VERIFIED_TRUE' AND invalidated_at IS NULL)::bigint AS verified_true,
            COUNT(*) FILTER (WHERE truth_status = 'CLAIMED' AND invalidated_at IS NULL)::bigint AS claimed,
            COUNT(*) FILTER (WHERE truth_status = 'FALSIFIED' AND invalidated_at IS NULL)::bigint AS falsified,
            COUNT(*) FILTER (WHERE truth_status = 'SUPERSEDED')::bigint AS superseded,
            COUNT(*) FILTER (WHERE truth_status = 'STALE')::bigint AS stale,
            COUNT(DISTINCT NULLIF(author_agent, ''))::bigint AS distinct_agents,
            COUNT(DISTINCT NULLIF(author_model, ''))::bigint AS distinct_models
        FROM truth_facts
        WHERE project = $1
        "#,
    )
    .bind(project)
    .fetch_one(pool)
    .await?;

    let cross_agent_resolutions = sqlx::query_scalar::<_, i64>(
        r#"
        SELECT COUNT(*)::bigint
        FROM truth_facts cur
        WHERE cur.project = $1
          AND cur.truth_status IN ('VERIFIED_TRUE', 'FALSIFIED')
          AND cur.author_agent <> ''
          AND EXISTS (
              SELECT 1
              FROM truth_facts prev
              WHERE prev.project = cur.project
                AND prev.subject = cur.subject
                AND prev.predicate = cur.predicate
                AND prev.id < cur.id
                AND prev.author_agent <> ''
                AND prev.author_agent <> cur.author_agent
          )
        "#,
    )
    .bind(project)
    .fetch_one(pool)
    .await?;

    let authors = sqlx::query_as::<_, BlackboardAuthorStat>(
        r#"
        SELECT
            author_agent,
            author_model,
            COUNT(*)::bigint AS total_facts,
            COUNT(*) FILTER (WHERE truth_status = 'VERIFIED_TRUE')::bigint AS verified_true,
            COUNT(*) FILTER (WHERE truth_status = 'CLAIMED')::bigint AS claimed,
            COUNT(*) FILTER (WHERE truth_status = 'FALSIFIED')::bigint AS falsified
        FROM truth_facts
        WHERE project = $1 AND (author_agent <> '' OR author_model <> '')
        GROUP BY author_agent, author_model
        ORDER BY total_facts DESC, author_agent, author_model
        LIMIT 50
        "#,
    )
    .bind(project)
    .fetch_all(pool)
    .await?;

    Ok(BlackboardStats {
        project: project.to_string(),
        total_facts: counts.0,
        verified_true: counts.1,
        claimed: counts.2,
        falsified: counts.3,
        superseded: counts.4,
        stale: counts.5,
        distinct_agents: counts.6,
        distinct_models: counts.7,
        cross_agent_resolutions,
        authors,
    })
}

/// Convenience used by the indexer: a fact whose validity is anchored to files.
pub fn paths_for_project(root: &std::path::Path, files: &[String]) -> Vec<String> {
    files
        .iter()
        .map(|f| {
            root.join(f)
                .to_string_lossy()
                .trim_start_matches("./")
                .to_string()
        })
        .collect()
}

pub fn now() -> chrono::DateTime<Utc> {
    Utc::now()
}
