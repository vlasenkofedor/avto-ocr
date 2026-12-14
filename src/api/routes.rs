use std::{
    io::Cursor,
    sync::{Arc, atomic::Ordering},
};

use axum::{
    Json,
    body::Bytes,
    extract::{FromRequest, Multipart, Query, State},
    http::{HeaderMap, header::CONTENT_TYPE},
};
use image::{ImageReader, Limits, RgbImage};
use serde::{Deserialize, Serialize};

use crate::{
    domain::{tracker::StreamFrameResponse, types::RecognizeResponse},
    error::AlprError,
    inference::pool::AlprPool,
    metrics::InFlightGuard,
    thermal::{ThermalStatus, read_thermal_status},
};

const MAX_IMAGE_DIM: u32 = 8192;
const MAX_DECODE_ALLOC_BYTES: u64 = 128 * 1024 * 1024;
const MAX_CAMERA_ID_LEN: usize = 128;

#[derive(Deserialize)]
pub struct RecognizeQuery {
    #[serde(default)]
    pub crop: bool,
}

#[derive(Deserialize)]
pub struct StreamQuery {
    #[serde(default = "default_cam")]
    pub camera_id: String,
    #[serde(default)]
    pub frame_id: Option<u64>,
    #[serde(default)]
    pub motion_gate: bool,
}

fn default_cam() -> String {
    "default".to_string()
}

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub pool_size: usize,
    pub intra_threads: usize,
    pub pose_hw: [usize; 2],
    pub ocr_wh: [usize; 2],
    pub in_flight: usize,
    pub active_cameras: usize,
    pub active_tracks: usize,
    pub thermal: ThermalStatus,
}

pub async fn health(State(pool): State<AlprPool>) -> Json<HealthResponse> {
    let (active_cameras, active_tracks) = pool.tracker_stats();
    Json(HealthResponse {
        status: "ok",
        pool_size: pool.pool_size,
        intra_threads: pool.intra_threads,
        pose_hw: [pool.pose_hw.0, pool.pose_hw.1],
        ocr_wh: [pool.ocr_wh.0, pool.ocr_wh.1],
        in_flight: pool.metrics.in_flight.load(Ordering::Relaxed),
        active_cameras,
        active_tracks,
        thermal: read_thermal_status(),
    })
}

pub async fn metrics(State(pool): State<AlprPool>) -> String {
    let (active_cameras, active_tracks) = pool.tracker_stats();
    pool.metrics
        .render_prometheus(active_cameras, active_tracks, pool.pool_size)
}

fn record_outcome<T>(pool: &AlprPool, res: Result<T, AlprError>) -> Result<T, AlprError> {
    match &res {
        Ok(_) => {
            pool.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
        }
        Err(AlprError::InvalidImage(_) | AlprError::MissingImage) => {
            pool.metrics.requests_4xx.fetch_add(1, Ordering::Relaxed);
        }
        Err(AlprError::Inference(_) | AlprError::PoolClosed) => {
            pool.metrics.requests_5xx.fetch_add(1, Ordering::Relaxed);
        }
    }
    res
}

fn decode_image_bounded(raw_bytes: &[u8]) -> Result<RgbImage, AlprError> {
    let mut reader = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
    if img.width() == 0 || img.height() == 0 {
        return Err(AlprError::InvalidImage(
            "image has zero dimensions".to_string(),
        ));
    }
    Ok(img.to_rgb8())
}

async fn extract_and_decode_image(
    pool: &AlprPool,
    headers: &HeaderMap,
    request: axum::extract::Request,
) -> Result<RgbImage, AlprError> {
    let ct = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let raw_bytes: Bytes = if ct.starts_with("multipart/form-data") {
        let mut mp = Multipart::from_request(request, pool)
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
        let mut found = None;
        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?
        {
            let is_preferred = matches!(field.name(), Some("image" | "file"));
            if is_preferred || found.is_none() {
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
                if !data.is_empty() {
                    found = Some(data);
                    if is_preferred {
                        break;
                    }
                }
            }
        }
        found.ok_or(AlprError::MissingImage)?
    } else {
        let bytes = Bytes::from_request(request, pool)
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
        if bytes.is_empty() {
            return Err(AlprError::MissingImage);
        }
        bytes
    };

    tokio::task::spawn_blocking(move || decode_image_bounded(&raw_bytes))
        .await
        .map_err(|e| AlprError::InvalidImage(e.to_string()))?
}

pub async fn recognize(
    State(pool): State<AlprPool>,
    Query(query): Query<RecognizeQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Json<RecognizeResponse>, AlprError> {
    let _guard = InFlightGuard::enter(Arc::clone(&pool.metrics));
    let rgb = match extract_and_decode_image(&pool, &headers, request).await {
        Ok(img) => img,
        Err(e) => return record_outcome(&pool, Err(e)),
    };
    record_outcome(&pool, pool.recognize(rgb, query.crop).await.map(Json))
}

pub async fn stream_frame(
    State(pool): State<AlprPool>,
    Query(query): Query<StreamQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Json<StreamFrameResponse>, AlprError> {
    let _guard = InFlightGuard::enter(Arc::clone(&pool.metrics));
    if query.camera_id.is_empty() || query.camera_id.len() > MAX_CAMERA_ID_LEN {
        return record_outcome(
            &pool,
            Err(AlprError::InvalidImage(format!(
                "camera_id must be 1..={MAX_CAMERA_ID_LEN} bytes"
            ))),
        );
    }
    let rgb = match extract_and_decode_image(&pool, &headers, request).await {
        Ok(img) => img,
        Err(e) => return record_outcome(&pool, Err(e)),
    };
    record_outcome(
        &pool,
        pool.recognize_stream(rgb, query.camera_id, query.frame_id, query.motion_gate)
            .await
            .map(Json),
    )
}
