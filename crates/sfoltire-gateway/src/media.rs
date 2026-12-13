//! Multimodal pre-processor for `/v1/chat/completions`.
//!
//! OpenAI-compatible vision servers such as TabbyAPI only accept `text` and
//! `image_url` parts (`Literal["text", "image_url"]` in `ChatCompletionMessagePart`)
//! and reject `video_url` / `video` parts with `HTTP 422`. Furthermore, raw video
//! files can easily exceed hundreds of MiB or overflow context at 30 fps.
//!
//! `normalize_multimodal_messages` transparently transcodes any `video_url` /
//! `video` part (either `data:video/...;base64,...` up to `max_body_mb` OR local
//! `file:///abs/path` multi-GB disk references) into up to 8 uniformly spaced
//! scaled JPEG keyframes (`image_url`) via `ffprobe` + `ffmpeg`, caching
//! results by SHA-256 so multi-turn follow-ups pay zero transcoding latency.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::error::GatewayError;

const MAX_KEYFRAMES: usize = 8;
const VIDEO_CACHE_CAPACITY: usize = 12;

type FrameCacheEntry = (String, (f64, Vec<String>));

static VIDEO_FRAME_CACHE: OnceLock<Mutex<Vec<FrameCacheEntry>>> = OnceLock::new();

fn frame_cache() -> &'static Mutex<Vec<FrameCacheEntry>> {
    VIDEO_FRAME_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

struct TempVideoGuard(PathBuf);

impl Drop for TempVideoGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Fast-path scan + transcode any `video_url` / `video` parts into `image_url`
/// keyframes for upstreams that only accept `text` + `image_url` (e.g. TabbyAPI).
/// Returns the number of video parts transcoded.
pub async fn normalize_multimodal_messages(
    messages: &mut [Value],
    allowed_roots: &[PathBuf],
) -> Result<usize, GatewayError> {
    let has_video = messages.iter().any(|m| {
        m.get("content")
            .and_then(|c| c.as_array())
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    matches!(
                        p.get("type").and_then(|t| t.as_str()),
                        Some("video_url" | "video")
                    )
                })
            })
    });
    if !has_video {
        return Ok(0);
    }

    let mut converted = 0usize;
    for msg in messages.iter_mut() {
        let Some(parts) = msg.get("content").and_then(|c| c.as_array()).cloned() else {
            continue;
        };
        if !parts.iter().any(|p| {
            matches!(
                p.get("type").and_then(|t| t.as_str()),
                Some("video_url" | "video")
            )
        }) {
            continue;
        }

        let mut next_parts = Vec::with_capacity(parts.len() + MAX_KEYFRAMES);
        for part in parts {
            let ptype = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if !matches!(ptype, "video_url" | "video") {
                next_parts.push(part);
                continue;
            }
            let Some(url) = extract_video_url(&part) else {
                next_parts.push(part);
                continue;
            };
            let (duration_s, frame_data_urls) =
                transcode_video_to_keyframes(&url, allowed_roots).await?;
            let count = frame_data_urls.len();
            next_parts.push(json!({
                "type": "text",
                "text": format!(
                    "[video transcoded by sfoltire: {count} keyframes sampled across {duration_s:.1}s]"
                ),
            }));
            for data_url in frame_data_urls {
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

async fn transcode_video_to_keyframes(
    url: &str,
    allowed_roots: &[PathBuf],
) -> Result<(f64, Vec<String>), GatewayError> {
    let mut temp_guard: Option<TempVideoGuard> = None;
    let (local_path, cache_key): (PathBuf, String) = if url.starts_with("data:") {
        let Some((header, b64)) = url.split_once(";base64,") else {
            return Err(GatewayError::bad_request(
                "video data URL must be base64 encoded",
            ));
        };
        let ext = video_ext_from_mime(header);
        let bytes = decode_base64(b64)
            .ok_or_else(|| GatewayError::bad_request("invalid base64 payload inside video_url"))?;
        let digest = hex::encode(Sha256::digest(&bytes));
        if let Some(hit) = lookup_cache(&digest) {
            return Ok(hit);
        }
        let tmp_path = std::env::temp_dir().join(format!("sfoltire-vid-{digest}.{ext}"));
        tokio::fs::write(&tmp_path, &bytes)
            .await
            .map_err(|e| GatewayError::Config(format!("failed to stage temp video: {e}")))?;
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
        let key = hex::encode(hasher.finalize());
        if let Some(hit) = lookup_cache(&key) {
            return Ok(hit);
        }
        (canon, key)
    };

    let duration_s = probe_duration_seconds(&local_path).await;
    let frames = extract_keyframes_ffmpeg(&local_path, duration_s, MAX_KEYFRAMES).await?;
    drop(temp_guard);

    if frames.is_empty() {
        return Err(GatewayError::bad_request(
            "ffmpeg extracted 0 keyframes from video",
        ));
    }

    let result = (duration_s, frames);
    insert_cache(cache_key, result.clone());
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

fn lookup_cache(key: &str) -> Option<(f64, Vec<String>)> {
    let guard = frame_cache().lock().ok()?;
    guard.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn insert_cache(key: String, val: (f64, Vec<String>)) {
    if let Ok(mut guard) = frame_cache().lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        if guard.len() >= VIDEO_CACHE_CAPACITY {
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

async fn probe_duration_seconds(path: &Path) -> f64 {
    let out = tokio::process::Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-show_entries")
        .arg("format=duration")
        .arg("-of")
        .arg("default=noprint_wrappers=1:nokey=1")
        .arg(path)
        .output()
        .await;
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(8.0),
        _ => 8.0,
    }
}

async fn extract_keyframes_ffmpeg(
    path: &Path,
    duration_s: f64,
    max_frames: usize,
) -> Result<Vec<String>, GatewayError> {
    let n = if duration_s < 1.5 {
        2
    } else if duration_s < 4.0 {
        4
    } else {
        max_frames.max(2)
    };
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let ts = if n <= 1 {
            0.0
        } else {
            ((i as f64 + 0.5) / n as f64) * duration_s
        };
        let ts_arg = format!("{:.3}", ts.min((duration_s - 0.05).max(0.0)));
        let output = tokio::process::Command::new("ffmpeg")
            .arg("-nostdin")
            .arg("-loglevel")
            .arg("error")
            .arg("-ss")
            .arg(&ts_arg)
            .arg("-i")
            .arg(path)
            .arg("-frames:v")
            .arg("1")
            .arg("-vf")
            .arg("scale='min(768,iw)':-2")
            .arg("-q:v")
            .arg("5")
            .arg("-f")
            .arg("image2pipe")
            .arg("-vcodec")
            .arg("mjpeg")
            .arg("-")
            .output()
            .await
            .map_err(|e| GatewayError::Config(format!("failed to invoke ffmpeg: {e}")))?;

        if output.status.success() && !output.stdout.is_empty() {
            frames.push(format!(
                "data:image/jpeg;base64,{}",
                encode_base64(&output.stdout)
            ));
        }
    }
    Ok(frames)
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
            p["type"] == "image_url"
                && p["image_url"]["url"]
                    .as_str()
                    .is_some_and(|u| u.starts_with("data:image/jpeg;base64,"))
        }));
        assert!(!parts.iter().any(|p| p["type"] == "video_url"));
    }
}
