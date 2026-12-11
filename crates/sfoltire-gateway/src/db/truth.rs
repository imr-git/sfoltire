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

use crate::db::models::{NewFact, TruthAnswer, TruthFact};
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

    let mut tx = pool.begin().await?;

    let active = sqlx::query_as::<_, TruthFact>(
        r#"
        SELECT id, project, subject, predicate, value_json, truth_status,
               supersedes_id, depends_on_paths, evidence_type, evidence_ref,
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
    // row and only refresh the evidence pointer.
    if let Some(existing) = &active {
        if status == "VERIFIED_TRUE" && existing.value_json == fact.value_json {
            let refreshed = sqlx::query_as::<_, TruthFact>(
                r#"
                UPDATE truth_facts
                SET evidence_type = $2, evidence_ref = $3,
                    depends_on_paths = $4
                WHERE id = $1
                RETURNING id, project, subject, predicate, value_json, truth_status,
                          supersedes_id, depends_on_paths, evidence_type, evidence_ref,
                          valid_from, invalidated_at, created_at
                "#,
            )
            .bind(existing.id)
            .bind(&fact.evidence_type)
            .bind(&fact.evidence_ref)
            .bind(&fact.depends_on_paths)
            .fetch_one(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(refreshed);
        }
    }

    // A verified value or a tombstone retires live hypotheses for the same
    // key: claims are only meaningful while nothing has been proven.
    if status == "VERIFIED_TRUE" || status == "FALSIFIED" {
        sqlx::query(
            r#"
            UPDATE truth_facts
            SET truth_status = 'SUPERSEDED', invalidated_at = now()
            WHERE project = $1 AND subject = $2 AND predicate = $3
              AND truth_status = 'CLAIMED' AND invalidated_at IS NULL
            "#,
        )
        .bind(&fact.project)
        .bind(&fact.subject)
        .bind(&fact.predicate)
        .execute(&mut *tx)
        .await?;
    }

    let supersedes = active.as_ref().map(|f| f.id);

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

    let inserted = sqlx::query_as::<_, TruthFact>(
        r#"
        INSERT INTO truth_facts
            (project, subject, predicate, value_json, truth_status, supersedes_id,
             depends_on_paths, evidence_type, evidence_ref, valid_from)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, now())
        RETURNING id, project, subject, predicate, value_json, truth_status,
                  supersedes_id, depends_on_paths, evidence_type, evidence_ref,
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
    .fetch_one(&mut *tx)
    .await?;

    tx.commit().await?;
    Ok(inserted)
}

/// Current belief plus full history, newest first.
pub async fn truth_query(
    pool: &PgPool,
    project: &str,
    subject: &str,
    predicate: Option<&str>,
) -> Result<TruthAnswer, GatewayError> {
    let rows = sqlx::query_as::<_, TruthFact>(
        r#"
        SELECT id, project, subject, predicate, value_json, truth_status,
               supersedes_id, depends_on_paths, evidence_type, evidence_ref,
               valid_from, invalidated_at, created_at
        FROM truth_facts
        WHERE project = $1 AND subject = $2
          AND ($3::text IS NULL OR predicate = $3)
        ORDER BY created_at DESC, id DESC
        "#,
    )
    .bind(project)
    .bind(subject)
    .bind(predicate)
    .fetch_all(pool)
    .await?;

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

    let history = rows
        .into_iter()
        .filter(|f| Some(f.id) != current.as_ref().map(|c| c.id))
        .collect();

    Ok(TruthAnswer { current, history })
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
              AND depends_on_paths && $2::text[]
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
                  valid_from, invalidated_at, created_at
        "#,
    )
    .bind(id)
    .bind(&status)
    .fetch_optional(pool)
    .await?;
    Ok(fact)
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
