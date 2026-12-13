use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::domain::{
    geometry::bbox_iou,
    normalizer::{
        ALPHABET, MAX_PLATE_SLOTS, active_slot_entropy, disambiguate_plate, is_standard_eu_plate,
        is_standard_ua_plate, passes_joint_anti_fp_gate, viterbi_decode_dstu,
    },
    types::{DetectionMode, PlateResult, PlateShape, Point2D, TimingsMs},
};

const PROB_LEN: usize = MAX_PLATE_SLOTS * ALPHABET.len();
const MAX_CAMERAS: usize = 256;
const MAX_TRACKS_PER_CAMERA: usize = 64;
const CAMERA_IDLE_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Serialize)]
pub struct TrackedPlate {
    pub track_id: u64,
    pub hits: u32,
    pub locked: bool,
    pub ocr_skipped: bool,
    pub plate: PlateResult,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamFrameResponse {
    pub camera_id: String,
    pub tracks: Vec<TrackedPlate>,
    pub ocr_skipped_count: usize,
    pub timings_ms: TimingsMs,
}

#[derive(Debug, Clone)]
struct Track {
    id: u64,
    bbox_xyxy: [f32; 4],
    hits: u32,
    misses: u32,
    locked: bool,
    log_probs: [f32; PROB_LEN],
    weight_sum: f32,
    last_plate: Option<PlateResult>,
}

impl Track {
    fn new(id: u64, bbox_xyxy: [f32; 4]) -> Self {
        Self {
            id,
            bbox_xyxy,
            hits: 0,
            misses: 0,
            locked: false,
            log_probs: [0.0; PROB_LEN],
            weight_sum: 0.0,
            last_plate: None,
        }
    }

    fn fused_probs(&self) -> [f32; PROB_LEN] {
        let mut out = [0.0f32; PROB_LEN];
        let vocab = ALPHABET.len();
        let inv_w = 1.0 / self.weight_sum.max(1e-6);
        for s in 0..MAX_PLATE_SLOTS {
            let row = &self.log_probs[s * vocab..(s + 1) * vocab];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * inv_w;
            let mut sum = 0.0f32;
            for c in 0..vocab {
                let e = (row[c] * inv_w - max_v).exp();
                out[s * vocab + c] = e;
                sum += e;
            }
            let inv_s = 1.0 / sum.max(1e-9);
            for c in 0..vocab {
                out[s * vocab + c] *= inv_s;
            }
        }
        out
    }
}

pub struct CameraTracker {
    next_id: u64,
    tracks: Vec<Track>,
    last_seen: Instant,
}

impl Default for CameraTracker {
    fn default() -> Self {
        Self {
            next_id: 1,
            tracks: Vec::new(),
            last_seen: Instant::now(),
        }
    }
}

impl CameraTracker {
    /// Matches detections to active tracks (IoU >= 0.30). Returns (track_id, hits, locked, cached_plate).
    pub fn match_detections(
        &mut self,
        bboxes: &[[f32; 4]],
    ) -> Vec<(u64, u32, bool, Option<PlateResult>)> {
        self.last_seen = Instant::now();
        for t in &mut self.tracks {
            t.misses += 1;
        }
        let mut matched_track_idx = vec![false; self.tracks.len()];
        let mut out = Vec::with_capacity(bboxes.len());

        for &bb in bboxes {
            let best = self
                .tracks
                .iter()
                .enumerate()
                .filter(|(i, _)| !matched_track_idx[*i])
                .map(|(i, t)| (i, bbox_iou(&t.bbox_xyxy, &bb)))
                .filter(|(_, iou)| *iou >= 0.30)
                .max_by(|a, b| a.1.total_cmp(&b.1));

            if let Some((idx, _)) = best {
                matched_track_idx[idx] = true;
                let t = &mut self.tracks[idx];
                t.bbox_xyxy = bb;
                t.misses = 0;
                if t.locked {
                    t.hits = t.hits.saturating_add(1);
                }
                out.push((t.id, t.hits, t.locked, t.last_plate.clone()));
            } else {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1).max(1);
                if self.tracks.len() < MAX_TRACKS_PER_CAMERA {
                    self.tracks.push(Track::new(id, bb));
                    matched_track_idx.push(true);
                }
                out.push((id, 0, false, None));
            }
        }
        self.tracks.retain(|t| t.misses <= 8);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_track_ocr(
        &mut self,
        track_id: u64,
        probs: &[f32],
        det_conf: f32,
        bbox_xyxy: [f32; 4],
        corners: [Point2D; 4],
        ratio: f32,
        shape: PlateShape,
    ) -> Option<TrackedPlate> {
        let track = self.tracks.iter_mut().find(|t| t.id == track_id)?;
        let w = det_conf.clamp(0.1, 1.0);
        for (dst, &p) in track.log_probs.iter_mut().zip(probs.iter().take(PROB_LEN)) {
            *dst += w * p.max(1e-7).ln();
        }
        track.weight_sum += w;
        track.hits += 1;

        let fused = track.fused_probs();
        let (raw_ocr, ocr_conf) = viterbi_decode_dstu(&fused);
        let ent = active_slot_entropy(&fused, raw_ocr.chars().count());
        let (disp, dstu, canon, fuzzy, script) = disambiguate_plate(&raw_ocr);
        let is_std_ua = is_standard_ua_plate(&canon);

        if !passes_joint_anti_fp_gate(det_conf, ocr_conf, ent, canon.chars().count(), is_std_ua) {
            return None;
        }
        let is_std_any = is_std_ua || is_standard_eu_plate(&canon);
        if (track.hits >= 3 && ocr_conf >= 0.96)
            || (track.hits >= 5 && is_std_any && ocr_conf >= 0.88)
        {
            track.locked = true;
        }
        let plate = PlateResult {
            raw_ocr,
            display_plate: disp,
            dstu_cyrillic: dstu,
            canonical_key: canon,
            fuzzy_key: fuzzy,
            script,
            shape,
            aspect_ratio: (ratio * 1000.0).round() / 1000.0,
            det_confidence: det_conf,
            ocr_confidence: ocr_conf,
            bbox_xyxy,
            corners_tl_tr_br_bl: corners,
            detection_mode: DetectionMode::PoseDetector,
        };
        track.last_plate = Some(plate.clone());
        Some(TrackedPlate {
            track_id,
            hits: track.hits,
            locked: track.locked,
            ocr_skipped: false,
            plate,
        })
    }
}

#[derive(Clone, Default)]
pub struct StreamRegistry {
    cameras: Arc<Mutex<HashMap<String, CameraTracker>>>,
}

impl StreamRegistry {
    pub fn with_camera<R>(
        &self,
        camera_id: &str,
        f: impl FnOnce(&mut CameraTracker) -> R,
    ) -> Option<R> {
        let mut guard = self.cameras.lock().ok()?;
        let now = Instant::now();
        if !guard.contains_key(camera_id) && guard.len() >= MAX_CAMERAS {
            guard.retain(|_, tr| now.duration_since(tr.last_seen) < CAMERA_IDLE_TTL);
            if guard.len() >= MAX_CAMERAS
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, tr)| tr.last_seen)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        let tracker = guard.entry(camera_id.to_string()).or_default();
        tracker.last_seen = now;
        Some(f(tracker))
    }

    pub fn stats(&self) -> (usize, usize) {
        self.cameras
            .lock()
            .map(|g| (g.len(), g.values().map(|tr| tr.tracks.len()).sum()))
            .unwrap_or((0, 0))
    }

    #[cfg(test)]
    pub fn camera_count(&self) -> usize {
        self.stats().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_hot_plate(text: &str, conf: f32) -> [f32; PROB_LEN] {
        let vocab = ALPHABET.len();
        let mut arr = [(1.0 - conf) / (vocab as f32 - 1.0); PROB_LEN];
        for s in 0..MAX_PLATE_SLOTS {
            let ch = text.chars().nth(s).unwrap_or('_');
            let idx = ALPHABET.iter().position(|&c| c == ch).unwrap_or(vocab - 1);
            arr[s * vocab + idx] = conf;
        }
        arr
    }

    #[test]
    fn temporal_logit_fusion_corrects_noise_and_locks_for_early_exit() {
        let mut tr = CameraTracker::default();
        let bb = [100.0, 100.0, 300.0, 150.0];
        let c = [
            (100.0, 100.0),
            (300.0, 100.0),
            (300.0, 150.0),
            (100.0, 150.0),
        ];

        let m1 = tr.match_detections(&[bb]);
        let r1 = tr.update_track_ocr(
            m1[0].0,
            &one_hot_plate("KA12O4BB", 0.55),
            0.70,
            bb,
            c,
            4.0,
            PlateShape::WideSingleLine,
        );
        // Noisy non-UA read (O instead of 0, conf 0.55 < 0.60) is rejected on frame 1,
        // while its log-probabilities are still accumulated for temporal fusion.
        assert!(r1.is_none());

        let m2 = tr.match_detections(&[bb]);
        let _ = tr.update_track_ocr(
            m2[0].0,
            &one_hot_plate("KA1204BB", 0.99),
            0.98,
            bb,
            c,
            4.0,
            PlateShape::WideSingleLine,
        );

        let m3 = tr.match_detections(&[bb]);
        let r3 = tr.update_track_ocr(
            m3[0].0,
            &one_hot_plate("KA1204BB", 0.99),
            0.98,
            bb,
            c,
            4.0,
            PlateShape::WideSingleLine,
        );
        assert_eq!(
            r3.as_ref().map(|x| x.plate.display_plate.as_str()),
            Some("KA1204BB")
        );
        assert_eq!(r3.as_ref().map(|x| x.locked), Some(true));

        // Frame 4: already locked -> Early Exit skips OCR and increments hits!
        let m4 = tr.match_detections(&[bb]);
        assert_eq!(m4[0].1, 4);
        assert!(m4[0].2);
        assert_eq!(
            m4[0].3.as_ref().map(|p| p.display_plate.as_str()),
            Some("KA1204BB")
        );
    }

    #[test]
    fn handles_multiple_detections_on_first_frame_without_panic() {
        let mut tr = CameraTracker::default();
        let b1 = [10.0, 10.0, 110.0, 40.0];
        let b2 = [200.0, 10.0, 300.0, 40.0];
        let b3 = [400.0, 10.0, 500.0, 40.0];
        let matched = tr.match_detections(&[b1, b2, b3]);
        assert_eq!(matched.len(), 3);
        assert_ne!(matched[0].0, matched[1].0);
        assert_ne!(matched[1].0, matched[2].0);
    }

    #[test]
    fn bounds_camera_registry_and_tracks_against_unbounded_growth() {
        let reg = StreamRegistry::default();
        for i in 0..(MAX_CAMERAS + 40) {
            let cid = format!("cam_{i}");
            assert!(
                reg.with_camera(&cid, |tr| tr.match_detections(&[]))
                    .is_some()
            );
        }
        assert!(reg.camera_count() <= MAX_CAMERAS);

        let mut tr = CameraTracker::default();
        let many: Vec<[f32; 4]> = (0..100)
            .map(|i| [i as f32 * 50.0, 0.0, i as f32 * 50.0 + 30.0, 20.0])
            .collect();
        let res = tr.match_detections(&many);
        assert_eq!(res.len(), 100);
        assert!(tr.tracks.len() <= MAX_TRACKS_PER_CAMERA);
    }
}
