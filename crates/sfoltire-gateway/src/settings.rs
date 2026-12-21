//! Persistent runtime configuration (`gateway_settings` table) editable at
//! runtime from the Web UI `⚙ Settings` modal (including LAN/Windows URLs,
//! UI language, timestamp format, and ReFold/Rescue thresholds).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::{
    normalize_v1_base_url, same_origin, validate_settings_api_key_env, validate_upstream_alias,
    Config, ReasoningEffortMap, ThinkingToggleMode, UpstreamProfile,
};
use crate::db::store;
use crate::error::GatewayError;
use crate::Gateway;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SettingsPatch {
    #[serde(default)]
    pub upstream_url: Option<String>,
    /// `0` clears the explicit override and reverts to live auto-detection.
    #[serde(default)]
    pub upstream_max_ctx: Option<usize>,
    #[serde(default)]
    pub embed_url: Option<String>,
    #[serde(default)]
    pub embed_model: Option<String>,
    #[serde(default)]
    pub embed_dim: Option<usize>,
    #[serde(default)]
    pub embed_enabled: Option<bool>,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default)]
    pub ui_lang: Option<String>,
    #[serde(default)]
    pub date_format: Option<String>,
    #[serde(default)]
    pub refold_stride: Option<usize>,
    #[serde(default)]
    pub pending_max_chars: Option<usize>,
    #[serde(default)]
    pub refold_activate_pct: Option<f32>,
    #[serde(default)]
    pub refold_low_pct: Option<f32>,
    #[serde(default)]
    pub admission_crush_chars: Option<usize>,
    #[serde(default)]
    pub query_guard: Option<bool>,
    #[serde(default)]
    pub query_guard_graph: Option<bool>,
    #[serde(default)]
    pub coordinated_epoch: Option<bool>,
    #[serde(default)]
    pub tail_truth: Option<bool>,
    #[serde(default)]
    pub preserve_prefix_below_watermark: Option<bool>,
    #[serde(default)]
    pub tail_recall_chars: Option<usize>,
    #[serde(default)]
    pub length_rescue: Option<bool>,
    #[serde(default)]
    pub length_rescue_max_tokens: Option<u32>,
    #[serde(default)]
    pub loop_break: Option<bool>,
    #[serde(default)]
    pub clean_alias: Option<bool>,
    #[serde(default)]
    pub contract_guard: Option<bool>,
    #[serde(default)]
    pub syntax_alerts: Option<bool>,
    #[serde(default)]
    pub keep_recent_visuals: Option<usize>,
    #[serde(default)]
    pub max_video_tokens: Option<usize>,
    #[serde(default)]
    pub max_image_edge: Option<u32>,
    #[serde(default)]
    pub reasoning_effort_map: Option<String>,
    /// Named upstream profiles (non-secret fields only; raw API keys are never accepted or persisted).
    #[serde(default)]
    pub upstreams: Option<Vec<UpstreamProfilePatch>>,
}

/// Non-secret upstream profile entry accepted by `POST /v1/settings` and stored
/// in `gateway_settings`. Intentionally omits `api_key` so secrets are never
/// written to PostgreSQL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpstreamProfilePatch {
    pub alias: String,
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ctx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_toggle_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
}

impl SettingsPatch {
    pub fn apply_to(&self, cfg: &mut Config) {
        if let Some(u) = &self.upstream_url {
            let trimmed = u.trim();
            if !trimmed.is_empty() {
                cfg.upstream_url = normalize_v1_base_url(trimmed);
            }
        }
        if let Some(max_ctx) = self.upstream_max_ctx {
            cfg.upstream_max_ctx = (max_ctx > 0).then_some(max_ctx);
        }
        if let Some(u) = &self.embed_url {
            let trimmed = u.trim();
            if !trimmed.is_empty() {
                cfg.embed_url = normalize_v1_base_url(trimmed);
            }
        }
        if let Some(m) = &self.embed_model {
            let trimmed = m.trim();
            if !trimmed.is_empty() {
                cfg.embed_model = trimmed.to_string();
            }
        }
        if let Some(dim) = self.embed_dim {
            cfg.embed_dim = dim.clamp(1, 4096);
        }
        if let Some(en) = self.embed_enabled {
            cfg.embed_enabled = en;
        }
        if let Some(p) = &self.project {
            let trimmed = p.trim();
            if !trimmed.is_empty() {
                cfg.project = trimmed.to_string();
            }
        }
        if let Some(lang) = &self.ui_lang {
            let l = lang.trim().to_ascii_lowercase();
            if matches!(l.as_str(), "es" | "en" | "zh" | "auto") {
                cfg.ui_lang = l;
            }
        }
        if let Some(fmt) = &self.date_format {
            let f = fmt.trim().to_ascii_lowercase();
            if matches!(f.as_str(), "24h" | "iso" | "us") {
                cfg.date_format = f;
            }
        }
        if let Some(stride) = self.refold_stride {
            cfg.refold.stride = stride.clamp(1, 32);
        }
        if let Some(cap) = self.pending_max_chars {
            cfg.refold.pending_max_chars = cap;
        }
        if let Some(act) = self.refold_activate_pct {
            if act.is_finite() {
                cfg.refold.activate_pct = act.clamp(0.0, 1.0);
            }
        }
        if let Some(low) = self.refold_low_pct {
            if low.is_finite() {
                cfg.refold.target_low_pct = low.clamp(0.0, 1.0);
            }
        }
        if let Some(crush) = self.admission_crush_chars {
            cfg.refold.admission_crush_chars = crush;
        }
        if let Some(qg) = self.query_guard {
            cfg.refold.query_guard = qg;
        }
        if let Some(qgg) = self.query_guard_graph {
            cfg.refold.query_guard_graph = qgg;
        }
        if let Some(ce) = self.coordinated_epoch {
            cfg.refold.coordinated_epoch = ce;
        }
        if let Some(tt) = self.tail_truth {
            cfg.tail_truth = tt;
        }
        if let Some(pp) = self.preserve_prefix_below_watermark {
            cfg.preserve_prefix_below_watermark = pp;
        }
        if let Some(trc) = self.tail_recall_chars {
            cfg.tail_recall_chars = trc.min(32_000);
        }
        if let Some(lr) = self.length_rescue {
            cfg.length_rescue = lr;
        }
        if let Some(lrm) = self.length_rescue_max_tokens {
            cfg.length_rescue_max_tokens = lrm.clamp(64, 16_384);
        }
        if let Some(lb) = self.loop_break {
            cfg.loop_break = lb;
        }
        if let Some(ca) = self.clean_alias {
            cfg.clean_alias = ca;
        }
        if let Some(cg) = self.contract_guard {
            cfg.contract_guard = cg;
        }
        if let Some(sa) = self.syntax_alerts {
            cfg.syntax_alerts = sa;
        }
        if let Some(krv) = self.keep_recent_visuals {
            cfg.keep_recent_visuals = krv.min(64);
        }
        if let Some(mvt) = self.max_video_tokens {
            cfg.max_video_tokens = mvt.clamp(300, 32_768);
        }
        if let Some(mie) = self.max_image_edge {
            cfg.max_image_edge = if mie == 0 { 0 } else { mie.clamp(256, 4096) };
        }
        if let Some(rem) = &self.reasoning_effort_map {
            if let Some(parsed) = ReasoningEffortMap::parse(rem) {
                cfg.reasoning_effort_map = parsed;
            }
        }
        if let Some(list) = &self.upstreams {
            let mut next_map = std::collections::BTreeMap::new();
            for item in list {
                let Ok(alias) = validate_upstream_alias(&item.alias) else {
                    continue;
                };
                if alias == "default" {
                    continue;
                }
                let trimmed_url = item.base_url.trim();
                if trimmed_url.is_empty() {
                    continue;
                }
                let next_base_url = normalize_v1_base_url(trimmed_url);
                let next_api_key_env = item
                    .api_key_env
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .filter(|s| validate_settings_api_key_env(s).is_ok())
                    .map(str::to_string);
                // Preserve an in-memory API key only when neither the target
                // origin nor `api_key_env` changed (prevents redirecting a
                // provider's key to a different host or shadowing a new env var).
                let existing_key = cfg.upstreams.get(&alias).and_then(|prev| {
                    if same_origin(&prev.base_url, &next_base_url)
                        && prev.api_key_env == next_api_key_env
                    {
                        prev.api_key.clone()
                    } else {
                        None
                    }
                });
                let thinking_toggle_mode = item
                    .thinking_toggle_mode
                    .as_deref()
                    .and_then(ThinkingToggleMode::parse);
                let reasoning_effort_map = item
                    .reasoning_effort_map
                    .as_deref()
                    .and_then(ReasoningEffortMap::parse);
                next_map.insert(
                    alias.clone(),
                    UpstreamProfile {
                        alias,
                        base_url: next_base_url,
                        api_key_env: next_api_key_env,
                        api_key: existing_key,
                        max_ctx: item.max_ctx.filter(|&c| c > 0),
                        thinking_toggle_mode,
                        reasoning_effort_map,
                        default_model: item
                            .default_model
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    },
                );
            }
            cfg.upstreams = next_map;
        }
    }

    pub fn validate_upstreams(&self) -> Result<(), GatewayError> {
        if let Some(ref rem) = self.reasoning_effort_map {
            if ReasoningEffortMap::parse(rem).is_none() {
                return Err(GatewayError::bad_request(format!(
                    "invalid reasoning_effort_map {rem:?}"
                )));
            }
        }
        let Some(list) = &self.upstreams else {
            return Ok(());
        };
        let mut seen = std::collections::HashSet::with_capacity(list.len());
        for item in list {
            let alias = validate_upstream_alias(&item.alias).map_err(|e| {
                GatewayError::bad_request(format!("upstream alias {:?}: {e}", item.alias))
            })?;
            if alias == "default" {
                return Err(GatewayError::bad_request(
                    "upstream alias 'default' is reserved for upstream_url",
                ));
            }
            if !seen.insert(alias.clone()) {
                return Err(GatewayError::bad_request(format!(
                    "duplicate upstream alias '{alias}'"
                )));
            }
            if item.base_url.trim().is_empty() {
                return Err(GatewayError::bad_request(format!(
                    "upstream '{alias}' base_url must not be empty"
                )));
            }
            if let Some(ref mode) = item.thinking_toggle_mode {
                if !mode.trim().is_empty() && ThinkingToggleMode::parse(mode).is_none() {
                    return Err(GatewayError::bad_request(format!(
                        "upstream '{alias}' invalid thinking_toggle_mode {mode:?}"
                    )));
                }
            }
            if let Some(ref effort_map) = item.reasoning_effort_map {
                if !effort_map.trim().is_empty() && ReasoningEffortMap::parse(effort_map).is_none()
                {
                    return Err(GatewayError::bad_request(format!(
                        "upstream '{alias}' invalid reasoning_effort_map {effort_map:?}"
                    )));
                }
            }
            if let Some(ref env_name) = item.api_key_env {
                if !env_name.trim().is_empty() {
                    validate_settings_api_key_env(env_name).map_err(|e| {
                        GatewayError::bad_request(format!("upstream '{alias}' {e}"))
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// Startup-side repair for stale `env` / DB rows. The HTTP path must reject an
/// inverted pair with 400 (see `validate_hysteresis`), but a previously saved
/// row or env var must never make boot invert ReFold or crash.
pub fn clamp_hysteresis(cfg: &mut Config) {
    let activate = cfg.refold.activate_pct;
    let low = cfg.refold.target_low_pct;
    if activate > 0.0 && low > 0.0 && low >= activate {
        let safe = ((activate * 0.6).min(activate - 0.05)).clamp(0.0, activate * 0.5);
        tracing::warn!(
            activate_pct = activate,
            low_pct = low,
            clamped_low_pct = safe,
            "inverted ReFold hysteresis on startup; clamping target_low_pct below activate_pct"
        );
        cfg.refold.target_low_pct = safe;
    }
}

pub fn apply_overrides(cfg: &mut Config, saved: &HashMap<String, Value>) {
    if let Some(runtime_val) = saved.get("runtime") {
        if let Ok(patch) = serde_json::from_value::<SettingsPatch>(runtime_val.clone()) {
            patch.apply_to(cfg);
        }
    }
    clamp_hysteresis(cfg);
}

pub fn mask_database_url(url: &str) -> String {
    if let Ok(mut parsed) = reqwest::Url::parse(url) {
        if parsed.password().is_some() {
            let _ = parsed.set_password(Some("***"));
        }
        return parsed.to_string();
    }
    if let (Some(scheme_end), Some(at_pos)) = (url.find("://"), url.rfind('@')) {
        let user_part = &url[scheme_end + 3..at_pos];
        if let Some((user, _)) = user_part.split_once(':') {
            return format!("{}{}:***{}", &url[..scheme_end + 3], user, &url[at_pos..]);
        }
    }
    url.to_string()
}

pub fn view_from_config(cfg: &Config, detected_max_ctx: Option<usize>) -> Value {
    json!({
        "bind": cfg.bind.to_string(),
        "database_url_masked": mask_database_url(&cfg.database_url),
        "api_token_configured": cfg.api_token.is_some(),
        "upstream_url": cfg.upstream_url,
        "upstream_max_ctx": cfg.upstream_max_ctx.unwrap_or(0),
        "detected_max_ctx": detected_max_ctx,
        "embed_url": cfg.embed_url,
        "embed_model": cfg.embed_model,
        "embed_dim": cfg.embed_dim,
        "storage_embed_dim": crate::embed::PG_EMBED_DIM,
        "embed_enabled": cfg.embed_enabled,
        "project": cfg.project,
        "ui_lang": cfg.ui_lang,
        "date_format": cfg.date_format,
        "refold_stride": cfg.refold.stride,
        "pending_max_chars": cfg.refold.pending_max_chars,
        "refold_activate_pct": cfg.refold.activate_pct,
        "refold_low_pct": cfg.refold.target_low_pct,
        "admission_crush_chars": cfg.refold.admission_crush_chars,
        "query_guard": cfg.refold.query_guard,
        "query_guard_graph": cfg.refold.query_guard_graph,
        "coordinated_epoch": cfg.refold.coordinated_epoch,
        "tail_truth": cfg.tail_truth,
        "preserve_prefix_below_watermark": cfg.preserve_prefix_below_watermark,
        "tail_recall_chars": cfg.tail_recall_chars,
        "length_rescue": cfg.length_rescue,
        "length_rescue_max_tokens": cfg.length_rescue_max_tokens,
        "loop_break": cfg.loop_break,
        "clean_alias": cfg.clean_alias,
        "contract_guard": cfg.contract_guard,
        "syntax_alerts": cfg.syntax_alerts,
        "max_body_mb": cfg.max_body_mb,
        "keep_recent_visuals": cfg.keep_recent_visuals,
        "max_video_tokens": cfg.max_video_tokens,
        "max_image_edge": cfg.max_image_edge,
        "reasoning_effort_map": cfg.reasoning_effort_map.as_str(),
        "upstreams": cfg.upstream_public_views(),
    })
}

/// Hysteresis invariant: once both thresholds are enabled, the low watermark
/// must stay strictly below the activation watermark. Returning a `BadRequest`
/// keeps an inverted configuration from ever reaching PostgreSQL or the live
/// `Config`.
pub fn validate_hysteresis(cfg: &Config) -> Result<(), GatewayError> {
    let activate = cfg.refold.activate_pct;
    let low = cfg.refold.target_low_pct;
    if activate > 0.0 && low > 0.0 && low >= activate {
        return Err(GatewayError::bad_request(format!(
            "target_low_pct ({low:.2}) must be strictly less than activate_pct ({activate:.2})"
        )));
    }
    Ok(())
}

pub async fn persist_and_apply(gw: &Gateway, patch: SettingsPatch) -> Result<Config, GatewayError> {
    patch.validate_upstreams()?;
    let mut merged = store::load_gateway_settings(&gw.pool)
        .await
        .ok()
        .and_then(|mut m| m.remove("runtime"))
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    if let Ok(Value::Object(patch_obj)) = serde_json::to_value(&patch) {
        for (k, v) in patch_obj {
            if !v.is_null() {
                merged.insert(k, v);
            }
        }
    }

    let mut next_cfg = (*gw.config()).clone();
    patch.apply_to(&mut next_cfg);
    validate_hysteresis(&next_cfg)?;

    store::save_gateway_setting(&gw.pool, "runtime", &Value::Object(merged)).await?;
    gw.apply_config(next_cfg.clone())?;
    let _ = gw.reconcile_embed_space().await;
    Ok(next_cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_clamp_repairs_an_inverted_hysteresis_pair() {
        let mut cfg = Config::default();
        cfg.refold.activate_pct = 0.2;
        cfg.refold.target_low_pct = 0.9;
        clamp_hysteresis(&mut cfg);
        assert!(cfg.refold.target_low_pct < cfg.refold.activate_pct);
        assert!(cfg.refold.target_low_pct > 0.0);
    }

    #[test]
    fn startup_clamp_keeps_tiny_activation_windows_valid() {
        let mut cfg = Config::default();
        cfg.refold.activate_pct = 0.01;
        cfg.refold.target_low_pct = 0.9;
        clamp_hysteresis(&mut cfg);
        assert!(cfg.refold.target_low_pct < cfg.refold.activate_pct);
    }

    #[test]
    fn startup_clamp_leaves_valid_and_disabled_pairs_untouched() {
        let mut cfg = Config::default();
        cfg.refold.activate_pct = 0.45;
        cfg.refold.target_low_pct = 0.25;
        clamp_hysteresis(&mut cfg);
        assert_eq!(cfg.refold.target_low_pct, 0.25);

        cfg.refold.target_low_pct = 0.0;
        clamp_hysteresis(&mut cfg);
        assert_eq!(cfg.refold.target_low_pct, 0.0);
    }

    #[test]
    fn api_validation_still_rejects_inverted_pairs() {
        let mut cfg = Config::default();
        cfg.refold.activate_pct = 0.15;
        cfg.refold.target_low_pct = 0.25;
        assert!(validate_hysteresis(&cfg).is_err());
        cfg.refold.target_low_pct = 0.10;
        assert!(validate_hysteresis(&cfg).is_ok());
    }

    #[test]
    fn settings_validation_rejects_invalid_reasoning_effort_map() {
        let bad_global = SettingsPatch {
            reasoning_effort_map: Some("ultra".to_string()),
            ..Default::default()
        };
        assert!(bad_global.validate_upstreams().is_err());

        let empty_global = SettingsPatch {
            reasoning_effort_map: Some("   ".to_string()),
            ..Default::default()
        };
        assert!(empty_global.validate_upstreams().is_err());

        let bad_upstream = SettingsPatch {
            upstreams: Some(vec![UpstreamProfilePatch {
                alias: "local".to_string(),
                base_url: "http://127.0.0.1:8080/v1".to_string(),
                max_ctx: None,
                thinking_toggle_mode: None,
                reasoning_effort_map: Some("bogus".to_string()),
                default_model: None,
                api_key_env: None,
            }]),
            ..Default::default()
        };
        assert!(bad_upstream.validate_upstreams().is_err());

        let ok_patch = SettingsPatch {
            reasoning_effort_map: Some("medium_to_low".to_string()),
            upstreams: Some(vec![UpstreamProfilePatch {
                alias: "local".to_string(),
                base_url: "http://127.0.0.1:8080/v1".to_string(),
                max_ctx: None,
                thinking_toggle_mode: None,
                reasoning_effort_map: Some("medium_to_high".to_string()),
                default_model: None,
                api_key_env: None,
            }]),
            ..Default::default()
        };
        assert!(ok_patch.validate_upstreams().is_ok());
        let mut cfg = Config::default();
        ok_patch.apply_to(&mut cfg);
        assert_eq!(cfg.reasoning_effort_map, ReasoningEffortMap::MediumToLow);
        assert_eq!(
            cfg.upstreams["local"].reasoning_effort_map,
            Some(ReasoningEffortMap::MediumToHigh)
        );
    }
}
