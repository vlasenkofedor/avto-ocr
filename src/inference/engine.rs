use std::{path::Path, time::Instant};

use image::RgbImage;
use ndarray::Array4;
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};

use crate::{
    domain::{
        geometry::{
            compute_aspect_and_shape, decode_yolo_pose, is_valid_plate_geometry,
            order_corners_clockwise,
        },
        normalizer::{
            active_slot_entropy, disambiguate_plate, is_standard_eu_plate, is_standard_ua_plate,
            passes_joint_anti_fp_gate, viterbi_decode_dstu,
        },
        tracker::{StreamFrameResponse, StreamRegistry, TrackedPlate},
        types::{DetectionMode, PlateResult, PlateShape, Point2D, RecognizeResponse, TimingsMs},
    },
    error::AlprError,
    inference::image_ops::{
        compute_motion_luma, letterbox_pose_into, resize_direct_crop_into, warp_plate_to_ocr_into,
    },
    metrics::ServerMetrics,
};

pub struct AlprWorker {
    pose_sess: Session,
    ocr_sess: Session,
    pose_buf: Array4<f32>,
    ocr_buf: Array4<f32>,
    pub pose_hw: (usize, usize),
    pub ocr_wh: (usize, usize),
    det_conf: f32,
    crop_fallback_conf: f32,
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    intra_threads: usize,
) -> Result<Session, AlprError> {
    let mut builder = Session::builder(env)
        .map_err(|e| AlprError::Inference(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| AlprError::Inference(e.to_string()))?
        .with_intra_threads(intra_threads)
        .map_err(|e| AlprError::Inference(e.to_string()))?
        .with_inter_threads(1)
        .map_err(|e| AlprError::Inference(e.to_string()))?
        .with_parallel_execution(false)
        .map_err(|e| AlprError::Inference(e.to_string()))?;

    #[cfg(feature = "openvino")]
    {
        builder = builder
            .with_execution_providers([ort::ep::OpenVINO::default().build()])
            .map_err(|e| AlprError::Inference(e.to_string()))?;
    }

    #[cfg(feature = "xnnpack")]
    {
        builder = builder
            .with_execution_providers([ort::ep::XNNPACK::default().build()])
            .map_err(|e| AlprError::Inference(e.to_string()))?;
    }

    builder
        .commit_from_file(model_path)
        .map_err(|e| AlprError::Inference(e.to_string()))
}

fn input_dims(sess: &Session) -> Vec<i64> {
    sess.inputs()
        .first()
        .and_then(|i| i.dtype().tensor_shape())
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default()
}

impl AlprWorker {
    pub fn new(
        env: &Environment,
        pose_path: &Path,
        ocr_path: &Path,
        intra_threads: usize,
        det_conf: f32,
    ) -> Result<Self, AlprError> {
        let pose_sess = build_session(env, pose_path, intra_threads)?;
        let ocr_sess = build_session(env, ocr_path, intra_threads)?;
        let ps = input_dims(&pose_sess);
        let os = input_dims(&ocr_sess);
        let pose_hw = (
            ps.get(2).copied().filter(|&v| v > 0).unwrap_or(448) as usize,
            ps.get(3).copied().filter(|&v| v > 0).unwrap_or(448) as usize,
        );
        let ocr_wh = (
            os.get(2).copied().filter(|&v| v > 0).unwrap_or(144) as usize,
            os.get(1).copied().filter(|&v| v > 0).unwrap_or(72) as usize,
        );
        let pose_buf = Array4::<f32>::zeros((1, 3, pose_hw.0, pose_hw.1));
        let ocr_buf = Array4::<f32>::zeros((1, ocr_wh.1, ocr_wh.0, 3));
        Ok(Self {
            pose_sess,
            ocr_sess,
            pose_buf,
            ocr_buf,
            pose_hw,
            ocr_wh,
            det_conf,
            crop_fallback_conf: 0.55,
        })
    }

    fn run_ocr_buf(&mut self) -> Result<(String, f32, f32), AlprError> {
        let inp = TensorRef::from_array_view(self.ocr_buf.view())
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let outputs = self
            .ocr_sess
            .run(ort::inputs![inp])
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let (_, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let (raw, conf) = viterbi_decode_dstu(probs);
        let ent = active_slot_entropy(probs, raw.chars().count());
        Ok((raw, conf, ent))
    }

    fn run_ocr_batch(
        &mut self,
        rgb: &RgbImage,
        items: &[&[Point2D; 4]],
        pad_x: f32,
        pad_y: f32,
    ) -> Result<Vec<(String, f32, f32)>, AlprError> {
        let n = items.len();
        let (tw, th) = self.ocr_wh;
        let stride = th * tw * 3;
        let mut batch = Array4::<f32>::zeros((n, th, tw, 3));
        if let Some(dst) = batch.as_slice_mut() {
            for (i, corners) in items.iter().enumerate() {
                warp_plate_to_ocr_into(rgb, corners, pad_x, pad_y, self.ocr_wh, &mut self.ocr_buf);
                if let Some(src) = self.ocr_buf.as_slice() {
                    dst[i * stride..(i + 1) * stride].copy_from_slice(src);
                }
            }
        }
        let inp = TensorRef::from_array_view(batch.view())
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let outputs = self
            .ocr_sess
            .run(ort::inputs![inp])
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let (_, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let per_plate = probs.len() / n.max(1);
        Ok((0..n)
            .map(|i| {
                let slice = &probs[i * per_plate..(i + 1) * per_plate];
                let (raw, conf) = viterbi_decode_dstu(slice);
                let ent = active_slot_entropy(slice, raw.chars().count());
                (raw, conf, ent)
            })
            .collect())
    }

    fn recognize_warped_adaptive(
        &mut self,
        rgb: &RgbImage,
        corners: &[Point2D; 4],
    ) -> Result<(String, f32, f32), AlprError> {
        warp_plate_to_ocr_into(rgb, corners, 0.0, 0.0, self.ocr_wh, &mut self.ocr_buf);
        let (r1, p1, e1) = self.run_ocr_buf()?;
        let (_, _, canon1, _, _) = disambiguate_plate(&r1);
        let std1 = is_standard_ua_plate(&canon1) || is_standard_eu_plate(&canon1);
        if p1 < 0.82 || !std1 {
            warp_plate_to_ocr_into(rgb, corners, 0.025, 0.035, self.ocr_wh, &mut self.ocr_buf);
            let (r2, p2, e2) = self.run_ocr_buf()?;
            let (_, _, canon2, _, _) = disambiguate_plate(&r2);
            let std2 = is_standard_ua_plate(&canon2) || is_standard_eu_plate(&canon2);
            if (u8::from(std2), p2) > (u8::from(std1), p1) {
                return Ok((r2, p2, e2));
            }
        }
        Ok((r1, p1, e1))
    }

    pub fn recognize_image(
        &mut self,
        rgb: &RgbImage,
        force_crop: bool,
        metrics: &ServerMetrics,
    ) -> Result<RecognizeResponse, AlprError> {
        let t0 = Instant::now();
        let (mut det_ms, mut warp_ms, mut ocr_ms) = (0.0f32, 0.0f32, 0.0f32);
        let (mut rej_geom, mut rej_fp) = (0usize, 0usize);
        let mut results = Vec::new();

        if !force_crop {
            let td0 = Instant::now();
            let dets = {
                let (scale, pad_xy) = letterbox_pose_into(rgb, self.pose_hw, &mut self.pose_buf);
                let inp = TensorRef::from_array_view(self.pose_buf.view())
                    .map_err(|e| AlprError::Inference(e.to_string()))?;
                let outs = self
                    .pose_sess
                    .run(ort::inputs![inp])
                    .map_err(|e| AlprError::Inference(e.to_string()))?;
                let (shape, raw) = outs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| AlprError::Inference(e.to_string()))?;
                let anchors = *shape.get(2).unwrap_or(&0) as usize;
                decode_yolo_pose(raw, anchors, scale, pad_xy, self.det_conf, 0.45)
            };
            det_ms = td0.elapsed().as_secs_f32() * 1000.0;

            let tw0 = Instant::now();
            let mut valid = Vec::with_capacity(dets.len());
            for det in dets {
                let ordered = order_corners_clockwise(det.corners);
                let (ratio, shape) = compute_aspect_and_shape(&ordered);
                if is_valid_plate_geometry(det.bbox_xyxy, ratio) {
                    valid.push((det, ordered, ratio, shape));
                } else {
                    rej_geom += 1;
                }
            }
            warp_ms = tw0.elapsed().as_secs_f32() * 1000.0;

            let to0 = Instant::now();
            let mut ocr_reads: Vec<(String, f32, f32)> = if valid.len() == 1 {
                vec![self.recognize_warped_adaptive(rgb, &valid[0].1)?]
            } else if valid.len() > 1 {
                let refs: Vec<&[Point2D; 4]> = valid.iter().map(|v| &v.1).collect();
                let mut first = self.run_ocr_batch(rgb, &refs, 0.0, 0.0)?;
                let retry_idx: Vec<usize> = first
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (r, p, _))| {
                        let (_, _, c, _, _) = disambiguate_plate(r);
                        let is_std = is_standard_ua_plate(&c) || is_standard_eu_plate(&c);
                        if *p < 0.82 || !is_std { Some(i) } else { None }
                    })
                    .collect();
                if !retry_idx.is_empty() {
                    let retry_refs: Vec<&[Point2D; 4]> =
                        retry_idx.iter().map(|&i| &valid[i].1).collect();
                    let second = self.run_ocr_batch(rgb, &retry_refs, 0.025, 0.035)?;
                    for (i, (r2, p2, e2)) in retry_idx.into_iter().zip(second) {
                        let (_, _, c1, _, _) = disambiguate_plate(&first[i].0);
                        let (_, _, c2, _, _) = disambiguate_plate(&r2);
                        let std1 = is_standard_ua_plate(&c1) || is_standard_eu_plate(&c1);
                        let std2 = is_standard_ua_plate(&c2) || is_standard_eu_plate(&c2);
                        if (u8::from(std2), p2) > (u8::from(std1), first[i].1) {
                            first[i] = (r2, p2, e2);
                        }
                    }
                }
                first
            } else {
                Vec::new()
            };
            ocr_ms = to0.elapsed().as_secs_f32() * 1000.0;

            for ((det, ordered, ratio, shape), (raw_ocr, ocr_conf, mean_ent)) in
                valid.into_iter().zip(ocr_reads.drain(..))
            {
                let (disp, dstu, canon, fuzzy, script) = disambiguate_plate(&raw_ocr);
                let is_std_ua = is_standard_ua_plate(&canon);
                if passes_joint_anti_fp_gate(
                    det.conf,
                    ocr_conf,
                    mean_ent,
                    canon.chars().count(),
                    is_std_ua,
                ) {
                    results.push(PlateResult {
                        raw_ocr,
                        display_plate: disp,
                        dstu_cyrillic: dstu,
                        canonical_key: canon,
                        fuzzy_key: fuzzy,
                        script,
                        shape,
                        aspect_ratio: (ratio * 1000.0).round() / 1000.0,
                        det_confidence: det.conf,
                        ocr_confidence: ocr_conf,
                        bbox_xyxy: det.bbox_xyxy,
                        corners_tl_tr_br_bl: ordered,
                        detection_mode: DetectionMode::PoseDetector,
                    });
                } else {
                    rej_fp += 1;
                }
            }
        }

        if results.is_empty() {
            let to0 = Instant::now();
            resize_direct_crop_into(rgb, self.ocr_wh, &mut self.ocr_buf);
            let (raw_ocr, ocr_conf, _ent) = self.run_ocr_buf()?;
            let (disp, dstu, canon, fuzzy, script) = disambiguate_plate(&raw_ocr);
            ocr_ms += to0.elapsed().as_secs_f32() * 1000.0;

            if canon.chars().count() >= 2 && (force_crop || ocr_conf >= self.crop_fallback_conf) {
                let (w, h) = (rgb.width() as f32, rgb.height() as f32);
                results.push(PlateResult {
                    raw_ocr,
                    display_plate: disp,
                    dstu_cyrillic: dstu,
                    canonical_key: canon,
                    fuzzy_key: fuzzy,
                    script,
                    shape: PlateShape::DirectCrop,
                    aspect_ratio: w / h.max(1.0),
                    det_confidence: 1.0,
                    ocr_confidence: ocr_conf,
                    bbox_xyxy: [0.0, 0.0, w, h],
                    corners_tl_tr_br_bl: [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)],
                    detection_mode: DetectionMode::DirectCropFallback,
                });
            }
        }

        let total_ms = t0.elapsed().as_secs_f32() * 1000.0;
        metrics.record_inference(det_ms, ocr_ms, total_ms, results.len(), rej_geom, rej_fp, 0);
        Ok(RecognizeResponse {
            plates: results,
            timings_ms: TimingsMs {
                det_ms,
                warp_ms,
                ocr_ms,
                total_ms,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn recognize_stream_frame(
        &mut self,
        rgb: &RgbImage,
        camera_id: &str,
        frame_id: Option<u64>,
        motion_gate: bool,
        registry: &StreamRegistry,
        metrics: &ServerMetrics,
    ) -> Result<StreamFrameResponse, AlprError> {
        let t0 = Instant::now();
        let accepted_order = registry
            .with_camera(camera_id, |tr| tr.accept_frame_id(frame_id))
            .ok_or(AlprError::PoolClosed)?;
        if !accepted_order {
            metrics
                .out_of_order_dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(StreamFrameResponse {
                camera_id: camera_id.to_string(),
                frame_id,
                out_of_order_dropped: true,
                motion_skipped: false,
                tracks: Vec::new(),
                ocr_skipped_count: 0,
                timings_ms: TimingsMs {
                    det_ms: 0.0,
                    warp_ms: 0.0,
                    ocr_ms: 0.0,
                    total_ms: t0.elapsed().as_secs_f32() * 1000.0,
                },
            });
        }
        if motion_gate {
            let luma = compute_motion_luma(rgb);
            let moved = registry
                .with_camera(camera_id, |tr| tr.has_motion(luma))
                .ok_or(AlprError::PoolClosed)?;
            if !moved {
                metrics
                    .motion_skipped
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let cached_tracks = registry
                    .with_camera(camera_id, |tr| tr.cached_locked_tracks())
                    .unwrap_or_default();
                let skipped_ocr = cached_tracks.len();
                return Ok(StreamFrameResponse {
                    camera_id: camera_id.to_string(),
                    frame_id,
                    out_of_order_dropped: false,
                    motion_skipped: true,
                    tracks: cached_tracks,
                    ocr_skipped_count: skipped_ocr,
                    timings_ms: TimingsMs {
                        det_ms: 0.0,
                        warp_ms: 0.0,
                        ocr_ms: 0.0,
                        total_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    },
                });
            }
        }
        let td0 = Instant::now();
        let dets = {
            let (scale, pad_xy) = letterbox_pose_into(rgb, self.pose_hw, &mut self.pose_buf);
            let inp = TensorRef::from_array_view(self.pose_buf.view())
                .map_err(|e| AlprError::Inference(e.to_string()))?;
            let outs = self
                .pose_sess
                .run(ort::inputs![inp])
                .map_err(|e| AlprError::Inference(e.to_string()))?;
            let (shape, raw) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| AlprError::Inference(e.to_string()))?;
            let anchors = *shape.get(2).unwrap_or(&0) as usize;
            decode_yolo_pose(raw, anchors, scale, pad_xy, self.det_conf, 0.45)
        };
        let det_ms = td0.elapsed().as_secs_f32() * 1000.0;

        let tw0 = Instant::now();
        let mut valid = Vec::with_capacity(dets.len());
        let mut bboxes = Vec::with_capacity(dets.len());
        let mut rej_geom = 0usize;
        for det in dets {
            let ordered = order_corners_clockwise(det.corners);
            let (ratio, shape) = compute_aspect_and_shape(&ordered);
            if is_valid_plate_geometry(det.bbox_xyxy, ratio) {
                bboxes.push(det.bbox_xyxy);
                valid.push((det, ordered, ratio, shape));
            } else {
                rej_geom += 1;
            }
        }
        let warp_ms = tw0.elapsed().as_secs_f32() * 1000.0;

        let matches = registry
            .with_camera(camera_id, |tr| tr.match_detections(&bboxes))
            .ok_or(AlprError::PoolClosed)?;

        let to0 = Instant::now();
        let mut tracks = Vec::with_capacity(valid.len());
        let mut ocr_skipped_count = 0usize;
        let mut rej_fp = 0usize;
        for ((det, ordered, ratio, shape), m) in valid.into_iter().zip(matches) {
            if m.skip_ocr
                && let Some(mut plate) = m.cached_plate
            {
                plate.bbox_xyxy = det.bbox_xyxy;
                plate.corners_tl_tr_br_bl = ordered;
                plate.det_confidence = det.conf;
                ocr_skipped_count += 1;
                tracks.push(TrackedPlate {
                    track_id: m.track_id,
                    hits: m.hits,
                    locked: true,
                    ocr_skipped: true,
                    plate,
                });
                continue;
            }
            if m.is_revalidation {
                metrics
                    .locked_revalidations
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            warp_plate_to_ocr_into(rgb, &ordered, 0.0, 0.0, self.ocr_wh, &mut self.ocr_buf);
            let inp = TensorRef::from_array_view(self.ocr_buf.view())
                .map_err(|e| AlprError::Inference(e.to_string()))?;
            let outputs = self
                .ocr_sess
                .run(ort::inputs![inp])
                .map_err(|e| AlprError::Inference(e.to_string()))?;
            let (_, probs) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| AlprError::Inference(e.to_string()))?;
            if let Some(Some(tp)) = registry.with_camera(camera_id, |tr| {
                tr.update_track_ocr(
                    m.track_id,
                    probs,
                    det.conf,
                    det.bbox_xyxy,
                    ordered,
                    ratio,
                    shape,
                )
            }) {
                tracks.push(tp);
            } else {
                rej_fp += 1;
            }
        }
        let ocr_ms = to0.elapsed().as_secs_f32() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f32() * 1000.0;
        metrics.record_inference(
            det_ms,
            ocr_ms,
            total_ms,
            tracks.len(),
            rej_geom,
            rej_fp,
            ocr_skipped_count,
        );
        Ok(StreamFrameResponse {
            camera_id: camera_id.to_string(),
            frame_id,
            out_of_order_dropped: false,
            motion_skipped: false,
            tracks,
            ocr_skipped_count,
            timings_ms: TimingsMs {
                det_ms,
                warp_ms,
                ocr_ms,
                total_ms,
            },
        })
    }
}
