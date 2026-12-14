//! Multimodal pre-processor & Qwen4-VL vision geometry for `/v1/chat/completions`.
//!
//! 1. Parses PNG, JPEG, WebP and GIF image headers directly from `data:image/...;base64,...`
//!    without full decode so ReFold estimates exact Qwen4-VL vision tokens
//!    (`ceil(W / 32) * ceil(H / 32) + 2` for `patch_size=16, spatial_merge_size=2`).
//! 2. Optionally downscales oversized `data:image/...` captures (> `max_image_edge`) via
//!    cached deterministic `ffmpeg` JPEG re-encoding so 4K/tall captures never waste context
//!    or TabbyAPI's vision embedding cache while preserving 100% prefix KV stability.
//! 3. Transcodes `video_url` / `video` parts (`data:video/...` or `file:///abs/path`) into
//!    duration- and context-headroom-adaptive JPEG keyframes via concurrent `ffmpeg` workers
//!    interleaved with explicit `[frame i/N <t seconds>]` temporal anchors.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use futures_util::stream::{self, StreamExt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::error::GatewayError;

const VIDEO_CACHE_CAPACITY: usize = 24;
const IMAGE_RESIZE_CACHE_CAPACITY: usize = 64;
const QWEN4_LONGEST_EDGE_PIXELS: u64 = 16_777_216;
const DEFAULT_IMAGE_VISION_TOKENS: usize = 920;
const DEFAULT_VIDEO_VISION_TOKENS: usize = 3_600;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageHeaderInfo {
    pub width: u32,
    pub height: u32,
    pub mime: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct MultimodalNormalizeOptions {
    pub max_video_tokens: usize,
    pub available_context_tokens: usize,
    pub max_image_edge: u32,
}

impl Default for MultimodalNormalizeOptions {
    fn default() -> Self {
        Self {
            max_video_tokens: DEFAULT_VIDEO_VISION_TOKENS,
            available_context_tokens: 65_536,
            max_image_edge: 1_536,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoTranscodePlan {
    pub num_frames: usize,
    pub scaled_w: u32,
    pub scaled_h: u32,
    pub per_frame_tokens: usize,
    pub total_tokens: usize,
    pub timestamps_s: Vec<f64>,
}

#[derive(Debug, Clone)]
struct CachedVideo {
    duration_s: f64,
    src_w: u32,
    src_h: u32,
    plan: VideoTranscodePlan,
    frames: Vec<String>,
}

type VideoCacheEntry = (String, CachedVideo);
type ImageResizeCacheEntry = (String, String);

static VIDEO_FRAME_CACHE: OnceLock<Mutex<Vec<VideoCacheEntry>>> = OnceLock::new();
static IMAGE_RESIZE_CACHE: OnceLock<Mutex<Vec<ImageResizeCacheEntry>>> = OnceLock::new();

fn video_cache() -> &'static Mutex<Vec<VideoCacheEntry>> {
    VIDEO_FRAME_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn image_resize_cache() -> &'static Mutex<Vec<ImageResizeCacheEntry>> {
    IMAGE_RESIZE_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

struct TempVideoGuard(PathBuf);

impl Drop for TempVideoGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Inspect PNG, GIF, WebP or JPEG headers from raw bytes.
pub fn inspect_image_bytes(bytes: &[u8]) -> Option<ImageHeaderInfo> {
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if width > 0 && height > 0 {
            return Some(ImageHeaderInfo {
                width,
                height,
                mime: "image/png",
            });
        }
    }
    if bytes.len() >= 10 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        let width = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
        let height = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
        if width > 0 && height > 0 {
            return Some(ImageHeaderInfo {
                width,
                height,
                mime: "image/gif",
            });
        }
    }
    if bytes.len() >= 30 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let chunk = &bytes[12..16];
        if chunk == b"VP8 " && bytes[23] == 0x9d && bytes[24] == 0x01 && bytes[25] == 0x2a {
            let width = (u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3fff) as u32;
            let height = (u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3fff) as u32;
            if width > 0 && height > 0 {
                return Some(ImageHeaderInfo {
                    width,
                    height,
                    mime: "image/webp",
                });
            }
        } else if chunk == b"VP8L" && bytes[20] == 0x2f {
            let packed = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let width = (packed & 0x3fff) + 1;
            let height = ((packed >> 14) & 0x3fff) + 1;
            return Some(ImageHeaderInfo {
                width,
                height,
                mime: "image/webp",
            });
        } else if chunk == b"VP8X" {
            let width =
                (bytes[24] as u32 | ((bytes[25] as u32) << 8) | ((bytes[26] as u32) << 16)) + 1;
            let height =
                (bytes[27] as u32 | ((bytes[28] as u32) << 8) | ((bytes[29] as u32) << 16)) + 1;
            return Some(ImageHeaderInfo {
                width,
                height,
                mime: "image/webp",
            });
        }
    }
    if bytes.len() >= 4 && bytes[0] == 0xff && bytes[1] == 0xd8 {
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            while i < bytes.len() && bytes[i] != 0xff {
                i += 1;
            }
            while i < bytes.len() && bytes[i] == 0xff {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xd9 || marker == 0xda {
                break;
            }
            if marker == 0x00 || marker == 0x01 || (0xd0..=0xd7).contains(&marker) {
                continue;
            }
            if i + 1 >= bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf
            );
            if is_sof && seg_len >= 7 {
                let height = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let width = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                if width > 0 && height > 0 {
                    return Some(ImageHeaderInfo {
                        width,
                        height,
                        mime: "image/jpeg",
                    });
                }
            }
            i += seg_len;
        }
    }
    None
}

/// Extract image header dimensions from a `data:image/...;base64,...` URL without
/// decoding the full multi-megabyte payload.
pub fn inspect_data_url_image(url: &str) -> Option<ImageHeaderInfo> {
    if !url.starts_with("data:image/") {
        return None;
    }
    let (header, b64) = url.split_once(";base64,")?;
    let max_b64_chars = if header.to_ascii_lowercase().contains("jpeg")
        || header.to_ascii_lowercase().contains("jpg")
    {
        48_000
    } else {
        256
    };
    let mut prefix = String::with_capacity(max_b64_chars.min(b64.len()));
    for ch in b64.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        prefix.push(ch);
        if prefix.len() >= max_b64_chars {
            break;
        }
    }
    if prefix.len() == max_b64_chars {
        let aligned = prefix.len() & !3;
        prefix.truncate(aligned);
    }
    let bytes = decode_base64(&prefix)?;
    inspect_image_bytes(&bytes)
}

/// Exact Qwen4-VL / Qwen3-VL vision token count (`patch_size=16`, `spatial_merge_size=2`
/// => 1 merged token per `32x32` pixels plus `<|vision_start|>`/`<|vision_end|>`).
pub fn estimate_qwen_vision_tokens(width: u32, height: u32) -> usize {
    if width == 0 || height == 0 {
        return DEFAULT_IMAGE_VISION_TOKENS;
    }
    let pixels = (width as u64).saturating_mul(height as u64);
    let (eff_w, eff_h) = if pixels > QWEN4_LONGEST_EDGE_PIXELS {
        let scale = (QWEN4_LONGEST_EDGE_PIXELS as f64 / pixels as f64).sqrt();
        (
            ((width as f64 * scale).round() as u32).max(32),
            ((height as f64 * scale).round() as u32).max(32),
        )
    } else {
        (width, height)
    };
    let gw = eff_w.max(32).div_ceil(32) as usize;
    let gh = eff_h.max(32).div_ceil(32) as usize;
    (gw * gh + 2).max(6)
}

/// Estimate Qwen4-VL vision tokens represented by a `data:...;base64,...` URI.
pub fn estimate_data_url_vision_tokens(url: &str) -> usize {
    if url.starts_with("data:video/") {
        return DEFAULT_VIDEO_VISION_TOKENS;
    }
    if let Some(info) = inspect_data_url_image(url) {
        return estimate_qwen_vision_tokens(info.width, info.height);
    }
    DEFAULT_IMAGE_VISION_TOKENS
}

fn scale_dims_even(src_w: u32, src_h: u32, max_edge: u32) -> (u32, u32) {
    let w = src_w.max(64);
    let h = src_h.max(64);
    let long = w.max(h);
    let (sw, sh) = if long <= max_edge {
        (w, h)
    } else if w >= h {
        let nh = (((h as u64 * max_edge as u64) / w as u64) as u32).max(32);
        (max_edge, nh)
    } else {
        let nw = (((w as u64 * max_edge as u64) / h as u64) as u32).max(32);
        (nw, max_edge)
    };
    let even_w = (sw & !1).max(32);
    let even_h = (sh & !1).max(32);
    (even_w, even_h)
}

/// Deterministic spatial-temporal keyframe allocation bounded by both `max_video_tokens`
/// and remaining prompt context headroom.
pub fn plan_video_transcode(
    duration_s: f64,
    src_w: u32,
    src_h: u32,
    max_video_tokens: usize,
    available_context_tokens: usize,
) -> VideoTranscodePlan {
    let dur = if duration_s.is_finite() && duration_s > 0.05 {
        duration_s
    } else {
        8.0
    };
    let (base_frames, pref_edge): (usize, u32) = if dur <= 4.0 {
        (3, 768)
    } else if dur < 15.0 {
        ((dur * 0.75).round().clamp(4.0, 8.0) as usize, 768)
    } else if dur <= 180.0 {
        (
            (8.0 + (dur - 15.0) / 20.0).round().clamp(8.0, 16.0) as usize,
            576,
        )
    } else if dur <= 900.0 {
        (
            (16.0 + (dur - 180.0) / 90.0).round().clamp(16.0, 24.0) as usize,
            448,
        )
    } else {
        (28, 384)
    };

    let budget = max_video_tokens.min(available_context_tokens).max(240);
    let mut chosen_dims = scale_dims_even(src_w, src_h, 320);
    let mut chosen_per_frame = estimate_qwen_vision_tokens(chosen_dims.0, chosen_dims.1);
    let mut fits = false;

    for &edge in &[768u32, 640, 576, 512, 448, 384, 320] {
        if edge > pref_edge {
            continue;
        }
        let dims = scale_dims_even(src_w, src_h, edge);
        let tok = estimate_qwen_vision_tokens(dims.0, dims.1);
        chosen_dims = dims;
        chosen_per_frame = tok;
        if base_frames.saturating_mul(tok) <= budget {
            fits = true;
            break;
        }
    }

    let num_frames = if fits {
        base_frames
    } else {
        (budget / chosen_per_frame.max(1)).clamp(2, base_frames)
    };
    let max_seek = (dur - 0.05).max(0.0);
    let timestamps_s = (0..num_frames)
        .map(|i| {
            let ts = ((i as f64 + 0.5) / num_frames as f64) * dur;
            ts.min(max_seek)
        })
        .collect();

    VideoTranscodePlan {
        num_frames,
        scaled_w: chosen_dims.0,
        scaled_h: chosen_dims.1,
        per_frame_tokens: chosen_per_frame,
        total_tokens: num_frames.saturating_mul(chosen_per_frame),
        timestamps_s,
    }
}

/// Fast-path scan + normalize any `video_url` / `video` parts (into duration-adaptive
/// timestamped `image_url` keyframes) and optionally downscale oversized `data:image/`
/// captures above `opts.max_image_edge`. Returns the number of video parts transcoded.
pub async fn normalize_multimodal_messages(
    messages: &mut [Value],
    allowed_roots: &[PathBuf],
) -> Result<usize, GatewayError> {
    normalize_multimodal_messages_with_opts(
        messages,
        allowed_roots,
        MultimodalNormalizeOptions::default(),
    )
    .await
}

pub async fn normalize_multimodal_messages_with_opts(
    messages: &mut [Value],
    allowed_roots: &[PathBuf],
    opts: MultimodalNormalizeOptions,
) -> Result<usize, GatewayError> {
    let has_media = messages.iter().any(|m| {
        m.get("content")
            .and_then(|c| c.as_array())
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    matches!(
                        p.get("type").and_then(|t| t.as_str()),
                        Some("video_url" | "video" | "image_url")
                    )
                })
            })
    });
    if !has_media {
        return Ok(0);
    }

    let mut converted = 0usize;
    for msg in messages.iter_mut() {
        let Some(parts) = msg.get("content").and_then(|c| c.as_array()).cloned() else {
            continue;
        };
        let msg_has_video = parts.iter().any(|p| {
            matches!(
                p.get("type").and_then(|t| t.as_str()),
                Some("video_url" | "video")
            )
        });
        let msg_needs_image_check = opts.max_image_edge > 0
            && parts.iter().any(|p| {
                p.pointer("/image_url/url")
                    .and_then(Value::as_str)
                    .is_some_and(|u| {
                        inspect_data_url_image(u)
                            .is_some_and(|info| info.width.max(info.height) > opts.max_image_edge)
                    })
            });
        if !msg_has_video && !msg_needs_image_check {
            continue;
        }

        let mut next_parts = Vec::with_capacity(parts.len() + 16);
        for mut part in parts {
            let ptype = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if ptype == "image_url" && opts.max_image_edge > 0 {
                if let Some(url) = part
                    .pointer("/image_url/url")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                {
                    if let Some(resized_url) =
                        maybe_downscale_image(&url, opts.max_image_edge).await
                    {
                        if let Some(img_obj) =
                            part.get_mut("image_url").and_then(Value::as_object_mut)
                        {
                            img_obj.insert("url".to_string(), Value::String(resized_url));
                        }
                    }
                }
                next_parts.push(part);
                continue;
            }
            if !matches!(ptype, "video_url" | "video") {
                next_parts.push(part);
                continue;
            }
            let Some(url) = extract_video_url(&part) else {
                next_parts.push(part);
                continue;
            };
            let video = transcode_video_to_keyframes(&url, allowed_roots, opts).await?;
            let count = video.frames.len();
            next_parts.push(json!({
                "type": "text",
                "text": format!(
                    "[video transcoded by sfoltire: {count} keyframes across {:.1}s ({}x{} -> {}x{}, ~{} vision tokens)]",
                    video.duration_s,
                    video.src_w,
                    video.src_h,
                    video.plan.scaled_w,
                    video.plan.scaled_h,
                    video.plan.total_tokens
                ),
            }));
            for (idx, (data_url, ts_s)) in video
                .frames
                .into_iter()
                .zip(video.plan.timestamps_s.iter().copied())
                .enumerate()
            {
                next_parts.push(json!({
                    "type": "text",
                    "text": format!("[frame {}/{count} <{ts_s:.1} seconds>]", idx + 1),
                }));
                next_parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": data_url },
                }));
            }
            converted += 1;
        }
        msg["content"] = Value::Array(next_parts);
    }
    Ok(converted)
}

fn extract_video_url(part: &Value) -> Option<String> {
    part.pointer("/video_url/url")
        .and_then(Value::as_str)
        .or_else(|| part.get("video_url").and_then(Value::as_str))
        .or_else(|| part.pointer("/video/url").and_then(Value::as_str))
        .or_else(|| part.get("url").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

async fn maybe_downscale_image(url: &str, max_edge: u32) -> Option<String> {
    let info = inspect_data_url_image(url)?;
    if info.width.max(info.height) <= max_edge {
        return None;
    }
    let edge = max_edge.clamp(256, 4096);
    let digest = hex::encode(Sha256::digest(url.as_bytes()));
    let cache_key = format!("{digest}:{edge}");
    if let Some(hit) = lookup_image_cache(&cache_key) {
        return Some(hit);
    }
    let (_, b64) = url.split_once(";base64,")?;
    let raw_bytes = decode_base64(b64)?;
    let (tw, th) = scale_dims_even(info.width, info.height, edge);
    let scale_arg = format!("scale={tw}:{th}");
    let mut child = tokio::process::Command::new("ffmpeg")
        .arg("-nostdin")
        .arg("-loglevel")
        .arg("error")
        .arg("-i")
        .arg("pipe:0")
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        .arg(&scale_arg)
        .arg("-q:v")
        .arg("4")
        .arg("-f")
        .arg("image2pipe")
        .arg("-vcodec")
        .arg("mjpeg")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&raw_bytes).await;
    }
    let out = child.wait_with_output().await.ok()?;
    if !out.status.success() || out.stdout.is_empty() {
        return None;
    }
    let encoded = format!("data:image/jpeg;base64,{}", encode_base64(&out.stdout));
    insert_image_cache(cache_key, encoded.clone());
    Some(encoded)
}

async fn transcode_video_to_keyframes(
    url: &str,
    allowed_roots: &[PathBuf],
    opts: MultimodalNormalizeOptions,
) -> Result<CachedVideo, GatewayError> {
    let mut temp_guard: Option<TempVideoGuard> = None;
    let (local_path, base_digest): (PathBuf, String) = if url.starts_with("data:") {
        let Some((header, b64)) = url.split_once(";base64,") else {
            return Err(GatewayError::bad_request(
                "video data URL must be base64 encoded",
            ));
        };
        let ext = video_ext_from_mime(header);
        let bytes = decode_base64(b64)
            .ok_or_else(|| GatewayError::bad_request("invalid base64 payload inside video_url"))?;
        let digest = hex::encode(Sha256::digest(&bytes));
        let tmp_path = std::env::temp_dir().join(format!("sfoltire-vid-{digest}.{ext}"));
        if !tmp_path.exists() {
            tokio::fs::write(&tmp_path, &bytes)
                .await
                .map_err(|e| GatewayError::Config(format!("failed to stage temp video: {e}")))?;
        }
        temp_guard = Some(TempVideoGuard(tmp_path.clone()));
        (tmp_path, digest)
    } else {
        let raw_path = url.strip_prefix("file://").unwrap_or(url);
        let path_obj = Path::new(raw_path);
        if !path_obj.is_absolute() {
            return Err(GatewayError::bad_request(format!(
                "unsupported video_url scheme (expected data:video/... or file:///abs/path): {url}"
            )));
        }
        let canon = std::fs::canonicalize(path_obj).map_err(|e| {
            GatewayError::bad_request(format!("video file {raw_path:?} is not accessible: {e}"))
        })?;
        ensure_video_path_allowed(&canon, allowed_roots)?;
        let meta = tokio::fs::metadata(&canon)
            .await
            .map_err(|e| GatewayError::bad_request(format!("cannot stat {raw_path:?}: {e}")))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut hasher = Sha256::new();
        hasher.update(canon.to_string_lossy().as_bytes());
        hasher.update(meta.len().to_le_bytes());
        hasher.update(mtime.to_le_bytes());
        (canon, hex::encode(hasher.finalize()))
    };

    let (duration_s, src_w, src_h) = probe_video_metadata(&local_path).await;
    let plan = plan_video_transcode(
        duration_s,
        src_w,
        src_h,
        opts.max_video_tokens,
        opts.available_context_tokens,
    );
    let cache_key = format!(
        "{base_digest}:{}x{}@{}",
        plan.scaled_w, plan.scaled_h, plan.num_frames
    );
    if let Some(hit) = lookup_video_cache(&cache_key) {
        return Ok(hit);
    }

    let frames = extract_keyframes_ffmpeg(&local_path, &plan).await?;
    drop(temp_guard);

    if frames.is_empty() {
        return Err(GatewayError::bad_request(
            "ffmpeg extracted 0 keyframes from video",
        ));
    }

    let result = CachedVideo {
        duration_s,
        src_w,
        src_h,
        plan,
        frames,
    };
    insert_video_cache(cache_key, result.clone());
    Ok(result)
}

fn ensure_video_path_allowed(canon: &Path, allowed_roots: &[PathBuf]) -> Result<(), GatewayError> {
    if allowed_roots.is_empty() {
        return Ok(());
    }
    if let Ok(tmp) = std::fs::canonicalize(std::env::temp_dir()) {
        if canon.starts_with(&tmp) {
            return Ok(());
        }
    }
    for root in allowed_roots {
        if let Ok(r) = std::fs::canonicalize(root) {
            if canon.starts_with(&r) {
                return Ok(());
            }
        }
    }
    Err(GatewayError::bad_request(format!(
        "video path {} is outside SFOLTIRE_INDEX_ALLOWLIST / watched roots",
        canon.display()
    )))
}

fn lookup_video_cache(key: &str) -> Option<CachedVideo> {
    let guard = video_cache().lock().ok()?;
    guard.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn insert_video_cache(key: String, val: CachedVideo) {
    if let Ok(mut guard) = video_cache().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        if guard.len() >= VIDEO_CACHE_CAPACITY {
            guard.remove(0);
        }
        guard.push((key, val));
    }
}

fn lookup_image_cache(key: &str) -> Option<String> {
    let guard = image_resize_cache().lock().ok()?;
    guard.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn insert_image_cache(key: String, val: String) {
    if let Ok(mut guard) = image_resize_cache().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        if guard.len() >= IMAGE_RESIZE_CACHE_CAPACITY {
            guard.remove(0);
        }
        guard.push((key, val));
    }
}

fn video_ext_from_mime(header: &str) -> &'static str {
    let low = header.to_ascii_lowercase();
    if low.contains("webm") {
        "webm"
    } else if low.contains("quicktime") || low.contains("mov") {
        "mov"
    } else if low.contains("x-matroska") || low.contains("mkv") {
        "mkv"
    } else if low.contains("avi") {
        "avi"
    } else {
        "mp4"
    }
}

async fn probe_video_metadata(path: &Path) -> (f64, u32, u32) {
    let out = tokio::process::Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("v:0")
        .arg("-show_entries")
        .arg("stream=width,height:format=duration")
        .arg("-of")
        .arg("json")
        .arg(path)
        .output()
        .await;
    if let Ok(o) = out {
        if o.status.success() {
            if let Ok(val) = serde_json::from_slice::<Value>(&o.stdout) {
                let dur = val
                    .pointer("/format/duration")
                    .and_then(|v| {
                        v.as_str()
                            .and_then(|s| s.parse::<f64>().ok())
                            .or_else(|| v.as_f64())
                    })
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .unwrap_or(8.0);
                let stream = val
                    .get("streams")
                    .and_then(|s| s.as_array())
                    .and_then(|a| a.first());
                let w = stream
                    .and_then(|s| s.get("width"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1280) as u32;
                let h = stream
                    .and_then(|s| s.get("height"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(720) as u32;
                return (dur, w.max(64), h.max(64));
            }
        }
    }
    (8.0, 1280, 720)
}

async fn extract_keyframes_ffmpeg(
    path: &Path,
    plan: &VideoTranscodePlan,
) -> Result<Vec<String>, GatewayError> {
    let scale_arg = format!("scale={}:{}", plan.scaled_w, plan.scaled_h);
    let results = stream::iter(plan.timestamps_s.iter().copied().enumerate())
        .map(|(idx, ts)| {
            let path = path.to_path_buf();
            let scale_arg = scale_arg.clone();
            async move {
                let ts_arg = format!("{ts:.3}");
                let output = tokio::process::Command::new("ffmpeg")
                    .arg("-nostdin")
                    .arg("-loglevel")
                    .arg("error")
                    .arg("-ss")
                    .arg(&ts_arg)
                    .arg("-i")
                    .arg(&path)
                    .arg("-frames:v")
                    .arg("1")
                    .arg("-vf")
                    .arg(&scale_arg)
                    .arg("-q:v")
                    .arg("5")
                    .arg("-f")
                    .arg("image2pipe")
                    .arg("-vcodec")
                    .arg("mjpeg")
                    .arg("-")
                    .output()
                    .await
                    .map_err(|e| {
                        GatewayError::bad_request(format!(
                            "video payloads require `ffmpeg` on PATH (install it, e.g. `winget install ffmpeg`); text, code and image workflows are unaffected: {e}"
                        ))
                    })?;

                if output.status.success() && !output.stdout.is_empty() {
                    Ok::<_, GatewayError>(Some((
                        idx,
                        format!("data:image/jpeg;base64,{}", encode_base64(&output.stdout)),
                    )))
                } else {
                    Ok(None)
                }
            }
        })
        .buffered(4)
        .collect::<Vec<_>>()
        .await;

    let mut frames: Vec<(usize, String)> = Vec::with_capacity(plan.num_frames);
    for item in results {
        if let Some(pair) = item? {
            frames.push(pair);
        }
    }
    frames.sort_by_key(|(idx, _)| *idx);
    Ok(frames.into_iter().map(|(_, url)| url).collect())
}

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHA[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHA[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHA[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrips_arbitrary_bytes() {
        for payload in [b"".as_slice(), b"f", b"fo", b"foo", b"\x00\xff\x10\x7f\xfe"] {
            let enc = encode_base64(payload);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, payload);
        }
    }

    #[test]
    fn inspects_png_jpeg_webp_gif_headers_and_estimates_qwen4_tokens() {
        let mut png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        png.extend_from_slice(&1920u32.to_be_bytes());
        png.extend_from_slice(&1080u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0]);
        let png_uri = format!("data:image/png;base64,{}", encode_base64(&png));
        let info = inspect_data_url_image(&png_uri).unwrap();
        assert_eq!(
            (info.width, info.height, info.mime),
            (1920, 1080, "image/png")
        );
        assert_eq!(estimate_qwen_vision_tokens(1920, 1080), 2_042);
        assert_eq!(estimate_qwen_vision_tokens(1280, 720), 922);
        assert_eq!(estimate_qwen_vision_tokens(768, 432), 338);
        assert_eq!(estimate_qwen_vision_tokens(480, 270), 137);

        let mut jpg = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10];
        jpg.extend_from_slice(&[0u8; 14]);
        jpg.extend_from_slice(&[0xff, 0xc0, 0x00, 0x0b, 0x08]);
        jpg.extend_from_slice(&720u16.to_be_bytes());
        jpg.extend_from_slice(&1280u16.to_be_bytes());
        jpg.extend_from_slice(&[3, 1, 0x22, 0]);
        let jpg_uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpg));
        let jinfo = inspect_data_url_image(&jpg_uri).unwrap();
        assert_eq!(
            (jinfo.width, jinfo.height, jinfo.mime),
            (1280, 720, "image/jpeg")
        );

        let mut webp = b"RIFF\x20\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00".to_vec();
        let wm1 = 480u32 - 1;
        let hm1 = 270u32 - 1;
        webp.extend_from_slice(&[(wm1 & 0xff) as u8, ((wm1 >> 8) & 0xff) as u8, 0]);
        webp.extend_from_slice(&[(hm1 & 0xff) as u8, ((hm1 >> 8) & 0xff) as u8, 0]);
        let webp_uri = format!("data:image/webp;base64,{}", encode_base64(&webp));
        let winfo = inspect_data_url_image(&webp_uri).unwrap();
        assert_eq!(
            (winfo.width, winfo.height, winfo.mime),
            (480, 270, "image/webp")
        );

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&320u16.to_le_bytes());
        gif.extend_from_slice(&180u16.to_le_bytes());
        let ginfo = inspect_image_bytes(&gif).unwrap();
        assert_eq!(
            (ginfo.width, ginfo.height, ginfo.mime),
            (320, 180, "image/gif")
        );
    }

    #[test]
    fn plans_adaptive_video_keyframes_across_durations_and_tight_context() {
        let short = plan_video_transcode(8.0, 1920, 1080, 3_600, 65_536);
        assert_eq!(short.num_frames, 6);
        assert_eq!((short.scaled_w, short.scaled_h), (768, 432));
        assert!(short.total_tokens <= 3_600);

        let med = plan_video_transcode(90.0, 1080, 1920, 3_600, 65_536);
        assert!(med.num_frames >= 10 && med.num_frames <= 16);
        assert!(med.scaled_h <= 576 && med.scaled_w < med.scaled_h);
        assert!(med.total_tokens <= 3_600);

        let long = plan_video_transcode(600.0, 1920, 1080, 3_600, 65_536);
        assert!(long.num_frames >= 16);
        assert!(long.scaled_w <= 448);
        assert!(long.total_tokens <= 3_600);

        let tight = plan_video_transcode(120.0, 1920, 1080, 3_600, 600);
        assert!(tight.num_frames >= 2);
        assert!(
            tight.total_tokens <= 600,
            "plan exceeded tight budget: {tight:?}"
        );
    }

    #[tokio::test]
    async fn transcodes_local_file_video_into_jpeg_keyframes_if_ffmpeg_present() {
        let has_ffmpeg = tokio::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .await
            .is_ok_and(|o| o.status.success());
        if !has_ffmpeg {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("sfoltire-vid-test-{}.mp4", uuid::Uuid::new_v4()));
        let gen = tokio::process::Command::new("ffmpeg")
            .arg("-nostdin")
            .arg("-loglevel")
            .arg("error")
            .arg("-y")
            .arg("-f")
            .arg("lavfi")
            .arg("-i")
            .arg("color=c=teal:s=160x120:d=1.2")
            .arg("-pix_fmt")
            .arg("yuv420p")
            .arg(&tmp)
            .output()
            .await
            .unwrap();
        assert!(gen.status.success(), "synthetic video failed: {gen:?}");

        let mut msgs = vec![json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "Analyze this video" },
                { "type": "video_url", "video_url": { "url": format!("file://{}", tmp.display()) } }
            ]
        })];
        let count = normalize_multimodal_messages(&mut msgs, &[]).await.unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(count, 1);
        let parts = msgs[0]["content"].as_array().unwrap();
        assert!(parts.iter().any(|p| {
            p["type"] == "text"
                && p["text"]
                    .as_str()
                    .is_some_and(|t| t.contains("[frame 1/") && t.contains("seconds>]"))
        }));
        assert!(parts.iter().any(|p| {
            p["type"] == "image_url"
                && p["image_url"]["url"]
                    .as_str()
                    .is_some_and(|u| u.starts_with("data:image/jpeg;base64,"))
        }));
        assert!(!parts.iter().any(|p| p["type"] == "video_url"));
    }
}
