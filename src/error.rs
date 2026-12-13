use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AlprError {
    #[error("invalid or unsupported image payload: {0}")]
    InvalidImage(String),
    #[error("missing image field in multipart upload")]
    MissingImage,
    #[error("ONNX inference failure: {0}")]
    Inference(String),
    #[error("worker pool closed")]
    PoolClosed,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

impl IntoResponse for AlprError {
    fn into_response(self) -> Response {
        let status = match &self {
            Self::InvalidImage(_) | Self::MissingImage => StatusCode::BAD_REQUEST,
            Self::Inference(_) | Self::PoolClosed => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorBody {
                error: self.to_string(),
            }),
        )
            .into_response()
    }
}
