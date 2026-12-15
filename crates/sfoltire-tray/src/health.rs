//! Pure health-JSON classification shared by the tray UI and its unit tests.

use serde_json::Value;

/// Tray status colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Health {
    Green,
    Amber,
    #[default]
    Red,
}

impl Health {
    pub fn dot_rgb(self) -> [u8; 3] {
        match self {
            Self::Green => [46, 184, 92],
            Self::Amber => [235, 166, 34],
            Self::Red => [214, 61, 54],
        }
    }
}

/// Parsed subset of `GET /health` used by the tray.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HealthReport {
    pub health: Health,
    pub db_ok: bool,
    pub embed_ok: Option<bool>,
    pub embed_enabled: Option<bool>,
    pub upstream_model: Option<String>,
}

impl HealthReport {
    /// Short status used by the disabled menu header.
    pub fn status_label(&self, external: bool, port: u16) -> String {
        match self.health {
            Health::Green if external => format!("External (:{port})"),
            Health::Green => format!("Online (:{port})"),
            Health::Amber => format!("Degraded (:{port})"),
            Health::Red => "Stopped".to_string(),
        }
    }

    pub fn tooltip(&self, external: bool, port: u16) -> String {
        let status = self.status_label(external, port);
        if self.health == Health::Green && self.db_ok {
            format!("sfoltire — {status} · DB OK")
        } else {
            format!("sfoltire — {status}")
        }
    }
}

/// Classify a `/health` response.
///
/// * `None` status = TCP connect/read failed → red.
/// * Reachable but not healthy (non-200, `db.ok != true`, embedder reporting a
///   failure, or unparseable JSON while starting) → amber.
/// * `200` + `db.ok == true` + no embedder failure → green.
pub fn classify(http_status: Option<u16>, body: &str) -> HealthReport {
    let Some(status) = http_status else {
        return HealthReport::default();
    };
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return HealthReport {
            health: Health::Amber,
            ..HealthReport::default()
        };
    };
    let db_ok = value
        .get("db")
        .and_then(|db| db.get("ok"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let embedding = value.get("embedding");
    let embed_ok = embedding.and_then(|e| e.get("ok")).and_then(Value::as_bool);
    let embed_enabled = embedding
        .and_then(|e| e.get("enabled"))
        .and_then(Value::as_bool);
    let upstream_model = value
        .get("upstream_model")
        .and_then(Value::as_str)
        .map(str::to_string);

    let health = if status == 200 && db_ok && embed_ok != Some(false) {
        Health::Green
    } else {
        Health::Amber
    };
    HealthReport {
        health,
        db_ok,
        embed_ok,
        embed_enabled,
        upstream_model,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healthy_database_without_embedder_failure_is_green() {
        let report = classify(
            Some(200),
            r#"{"status":"ok","db":{"ok":true},"embedding":{"ok":true,"enabled":true},"upstream_model":"qwen"}"#,
        );
        assert_eq!(report.health, Health::Green);
        assert!(report.db_ok);
        assert_eq!(report.upstream_model.as_deref(), Some("qwen"));
        assert_eq!(
            report.tooltip(false, 8083),
            "sfoltire — Online (:8083) · DB OK"
        );
    }

    #[test]
    fn embedder_failure_degrades_to_amber() {
        let report = classify(
            Some(200),
            r#"{"status":"ok","db":{"ok":true},"embedding":{"ok":false,"enabled":true}}"#,
        );
        assert_eq!(report.health, Health::Amber);
        assert_eq!(report.status_label(false, 8083), "Degraded (:8083)");
    }

    #[test]
    fn database_failure_is_amber_while_the_server_answers() {
        let report = classify(Some(503), r#"{"status":"degraded","db":{"ok":false}}"#);
        assert_eq!(report.health, Health::Amber);
        assert!(!report.db_ok);
    }

    #[test]
    fn unreachable_server_is_red() {
        let report = classify(None, "");
        assert_eq!(report.health, Health::Red);
        assert_eq!(report.status_label(false, 8083), "Stopped");
    }

    #[test]
    fn external_mode_changes_the_green_label() {
        let report = classify(Some(200), r#"{"db":{"ok":true}}"#);
        assert_eq!(report.status_label(true, 8083), "External (:8083)");
    }

    #[test]
    fn unparseable_body_while_starting_is_amber() {
        assert_eq!(classify(Some(200), "not json yet").health, Health::Amber);
    }
}
