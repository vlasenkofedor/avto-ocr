use axum::{
    body::Bytes,
    extract::{Multipart, Query, State},
    http::{header::CONTENT_TYPE, HeaderMap},
    Json,
};
use serde::{Deserialize, Serialize};

use crate::{
    domain::{tracker::StreamFrameResponse, types::RecognizeResponse},
    error::AlprError,
    inference::pool::AlprPool,
    thermal::{read_thermal_status, ThermalStatus},
};

#[derive(Deserialize)]
pub struct RecognizeQuery {
    #[serde(default)]
    pub crop: bool,
}

#[derive(Deserialize)]
pub struct StreamQuery {
    #[serde(default = "default_cam")]
    pub camera_id: String,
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
    pub thermal: ThermalStatus,
}

pub async fn health(State(pool): State<AlprPool>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        pool_size: pool.pool_size,
        intra_threads: pool.intra_threads,
        pose_hw: [pool.pose_hw.0, pool.pose_hw.1],
        ocr_wh: [pool.ocr_wh.0, pool.ocr_wh.1],
        thermal: read_thermal_status(),
    })
}

pub async fn recognize(
    State(pool): State<AlprPool>,
    Query(query): Query<RecognizeQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Json<RecognizeResponse>, AlprError> {
    let ct = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let raw_bytes: Vec<u8> = if ct.starts_with("multipart/form-data") {
        use axum::extract::FromRequest;
        let mut mp = Multipart::from_request(request, &pool)
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
        let mut found = None;
        while let Some(field) = mp.next_field().await.map_err(|e| AlprError::InvalidImage(e.to_string()))? {
            let is_preferred = matches!(field.name(), Some("image" | "file"));
            if is_preferred || found.is_none() {
                let data = field.bytes().await.map_err(|e| AlprError::InvalidImage(e.to_string()))?;
                if !data.is_empty() {
                    found = Some(data.to_vec());
                    if is_preferred {
                        break;
                    }
                }
            }
        }
        found.ok_or(AlprError::MissingImage)?
    } else {
        use axum::extract::FromRequest;
        let bytes = Bytes::from_request(request, &pool)
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
        if bytes.is_empty() {
            return Err(AlprError::MissingImage);
        }
        bytes.to_vec()
    };

    let rgb = tokio::task::spawn_blocking(move || {
        image::load_from_memory(&raw_bytes)
            .map(|img| img.to_rgb8())
            .map_err(|e| AlprError::InvalidImage(e.to_string()))
    })
    .await
    .map_err(|e| AlprError::InvalidImage(e.to_string()))??;

    let res = pool.recognize(rgb, query.crop).await?;
    Ok(Json(res))
}

pub async fn stream_frame(
    State(pool): State<AlprPool>,
    Query(query): Query<StreamQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Json<StreamFrameResponse>, AlprError> {
    let ct = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let raw_bytes: Vec<u8> = if ct.starts_with("multipart/form-data") {
        use axum::extract::FromRequest;
        let mut mp = Multipart::from_request(request, &pool)
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
        let mut found = None;
        while let Some(field) = mp.next_field().await.map_err(|e| AlprError::InvalidImage(e.to_string()))? {
            if matches!(field.name(), Some("image" | "file")) || found.is_none() {
                let data = field.bytes().await.map_err(|e| AlprError::InvalidImage(e.to_string()))?;
                if !data.is_empty() {
                    found = Some(data.to_vec());
                    break;
                }
            }
        }
        found.ok_or(AlprError::MissingImage)?
    } else {
        use axum::extract::FromRequest;
        let bytes = Bytes::from_request(request, &pool)
            .await
            .map_err(|e| AlprError::InvalidImage(e.to_string()))?;
        if bytes.is_empty() {
            return Err(AlprError::MissingImage);
        }
        bytes.to_vec()
    };
    let rgb = tokio::task::spawn_blocking(move || {
        image::load_from_memory(&raw_bytes)
            .map(|img| img.to_rgb8())
            .map_err(|e| AlprError::InvalidImage(e.to_string()))
    })
    .await
    .map_err(|e| AlprError::InvalidImage(e.to_string()))??;
    let res = pool.recognize_stream(rgb, query.camera_id).await?;
    Ok(Json(res))
}
