use serde::Serialize;

pub type Point2D = (f32, f32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateScript {
    StandardLatin,
    Cyrillic,
    Latin,
    AmbiguousHomoglyph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlateShape {
    WideSingleLine,
    SquareMultiline,
    DirectCrop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionMode {
    PoseDetector,
    DirectCropFallback,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlateResult {
    pub raw_ocr: String,
    pub display_plate: String,
    pub dstu_cyrillic: String,
    pub canonical_key: String,
    pub fuzzy_key: String,
    pub script: PlateScript,
    pub shape: PlateShape,
    pub aspect_ratio: f32,
    pub det_confidence: f32,
    pub ocr_confidence: f32,
    pub bbox_xyxy: [f32; 4],
    pub corners_tl_tr_br_bl: [Point2D; 4],
    pub detection_mode: DetectionMode,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimingsMs {
    pub det_ms: f32,
    pub warp_ms: f32,
    pub ocr_ms: f32,
    pub total_ms: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecognizeResponse {
    pub plates: Vec<PlateResult>,
    pub timings_ms: TimingsMs,
}
