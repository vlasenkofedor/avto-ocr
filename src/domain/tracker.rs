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
const LOCKED_REVALIDATE_INTERVAL: u32 = 10;

pub const MOTION_GRID_W: usize = 64;
pub const MOTION_GRID_H: usize = 36;
pub const MOTION_GRID_LEN: usize = MOTION_GRID_W * MOTION_GRID_H;
const MOTION_MAD_THRESHOLD: f32 = 4.5;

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
    pub frame_id: Option<u64>,
    pub out_of_order_dropped: bool,
    pub motion_skipped: bool,
    pub tracks: Vec<TrackedPlate>,
    pub ocr_skipped_count: usize,
    pub timings_ms: TimingsMs,
}

pub struct TrackMatch {
    pub track_id: u64,
    pub hits: u32,
    pub skip_ocr: bool,
    pub is_revalidation: bool,
    pub cached_plate: Option<PlateResult>,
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
    last_frame_id: Option<u64>,
    last_luma: Option<[u8; MOTION_GRID_LEN]>,
}

impl Default for CameraTracker {
    fn default() -> Self {
        Self {
            next_id: 1,
            tracks: Vec::new(),
            last_seen: Instant::now(),
            last_frame_id: None,
            last_luma: None,
        }
    }
}

impl CameraTracker {
    /// Returns true if the scene changed enough (or first frame) to run YOLO, false if static.
    pub fn has_motion(&mut self, luma: [u8; MOTION_GRID_LEN]) -> bool {
        let Some(prev) = &self.last_luma else {
            self.last_luma = Some(luma);
            return true;
        };
        let sum_abs: u32 = prev
            .iter()
            .zip(luma.iter())
            .map(|(&a, &b)| u32::from(a.abs_diff(b)))
            .sum();
        let mad = sum_abs as f32 / MOTION_GRID_LEN as f32;
        if mad >= MOTION_MAD_THRESHOLD {
            self.last_luma = Some(luma);
            true
        } else {
            false
        }
    }

    pub fn cached_locked_tracks(&self) -> Vec<TrackedPlate> {
        self.tracks
            .iter()
            .filter_map(|t| {
                if t.locked
                    && let Some(p) = &t.last_plate
                {
                    Some(TrackedPlate {
                        track_id: t.id,
                        hits: t.hits,
                        locked: true,
                        ocr_skipped: true,
                        plate: p.clone(),
                    })
                } else {
                    None
                }
            })
            .collect()
    }
    /// Returns false if `frame_id` is stale/out-of-order (`<= last_frame_id`).
    pub fn accept_frame_id(&mut self, frame_id: Option<u64>) -> bool {
        self.last_seen = Instant::now();
        if let Some(fid) = frame_id {
            if let Some(prev) = self.last_frame_id
                && fid <= prev
            {
                return false;
            }
            self.last_frame_id = Some(fid);
        }
        true
    }

    /// Matches detections to active tracks (IoU >= 0.30).
    /// Any locked track that disappeared for >= 1 frame (`misses >= 2`) is unlocked & reset
    /// to prevent a newly arriving vehicle from inheriting a previous vehicle's plate.
    pub fn match_detections(&mut self, bboxes: &[[f32; 4]]) -> Vec<TrackMatch> {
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
                let had_gap = t.misses >= 2;
                t.bbox_xyxy = bb;
                t.misses = 0;
                if had_gap && t.locked {
                    t.locked = false;
                    t.hits = 0;
                    t.weight_sum = 0.0;
                    t.log_probs.fill(0.0);
                    t.last_plate = None;
                }
                if t.locked {
                    t.hits = t.hits.saturating_add(1);
                    let is_reval = t.hits.is_multiple_of(LOCKED_REVALIDATE_INTERVAL);
                    out.push(TrackMatch {
                        track_id: t.id,
                        hits: t.hits,
                        skip_ocr: !is_reval,
                        is_revalidation: is_reval,
                        cached_plate: t.last_plate.clone(),
                    });
                } else {
                    out.push(TrackMatch {
                        track_id: t.id,
                        hits: t.hits,
                        skip_ocr: false,
                        is_revalidation: false,
                        cached_plate: t.last_plate.clone(),
                    });
                }
            } else {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1).max(1);
                if self.tracks.len() < MAX_TRACKS_PER_CAMERA {
                    self.tracks.push(Track::new(id, bb));
                    matched_track_idx.push(true);
                }
                out.push(TrackMatch {
                    track_id: id,
                    hits: 0,
                    skip_ocr: false,
                    is_revalidation: false,
                    cached_plate: None,
                });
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
        if track.locked {
            let (fresh_raw, fresh_conf) = viterbi_decode_dstu(probs);
            let (_, _, fresh_canon, _, _) = disambiguate_plate(&fresh_raw);
            if let Some(prev) = &track.last_plate
                && fresh_conf >= 0.70
                && !fresh_canon.is_empty()
                && fresh_canon != prev.canonical_key
            {
                track.locked = false;
                track.hits = 0;
                track.weight_sum = 0.0;
                track.log_probs.fill(0.0);
                track.last_plate = None;
            } else {
                let mut plate = track.last_plate.clone()?;
                plate.bbox_xyxy = bbox_xyxy;
                plate.corners_tl_tr_br_bl = corners;
                plate.det_confidence = det_conf;
                return Some(TrackedPlate {
                    track_id,
                    hits: track.hits,
                    locked: true,
                    ocr_skipped: false,
                    plate,
                });
            }
        }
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
            m1[0].track_id,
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
            m2[0].track_id,
            &one_hot_plate("KA1204BB", 0.99),
            0.98,
            bb,
            c,
            4.0,
            PlateShape::WideSingleLine,
        );

        let m3 = tr.match_detections(&[bb]);
        let r3 = tr.update_track_ocr(
            m3[0].track_id,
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
        assert_eq!(m4[0].hits, 4);
        assert!(m4[0].skip_ocr);
        assert_eq!(
            m4[0]
                .cached_plate
                .as_ref()
                .map(|p| p.display_plate.as_str()),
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
        assert_ne!(matched[0].track_id, matched[1].track_id);
        assert_ne!(matched[1].track_id, matched[2].track_id);
    }

    #[test]
    fn vehicle_swap_after_gap_invalidates_locked_track() {
        let mut tr = CameraTracker::default();
        let bb = [100.0, 100.0, 300.0, 150.0];
        let c = [
            (100.0, 100.0),
            (300.0, 100.0),
            (300.0, 150.0),
            (100.0, 150.0),
        ];
        for _ in 0..3 {
            let m = tr.match_detections(&[bb]);
            let _ = tr.update_track_ocr(
                m[0].track_id,
                &one_hot_plate("AA1111BB", 0.99),
                0.98,
                bb,
                c,
                4.0,
                PlateShape::WideSingleLine,
            );
        }
        // 1 empty frame (car A leaves) -> car B arrives at same bbox
        let _ = tr.match_detections(&[]);
        let m_new = tr.match_detections(&[bb]);
        assert!(
            !m_new[0].skip_ocr,
            "Locked track must reset after any absence gap"
        );
        let r_b = tr.update_track_ocr(
            m_new[0].track_id,
            &one_hot_plate("BC9999EE", 0.99),
            0.98,
            bb,
            c,
            4.0,
            PlateShape::WideSingleLine,
        );
        assert_eq!(
            r_b.as_ref().map(|x| x.plate.canonical_key.as_str()),
            Some("BC9999EE")
        );
    }

    #[test]
    fn locked_track_revalidates_periodically_on_zero_gap_swap() {
        let mut tr = CameraTracker::default();
        let bb = [100.0, 100.0, 300.0, 150.0];
        let c = [
            (100.0, 100.0),
            (300.0, 100.0),
            (300.0, 150.0),
            (100.0, 150.0),
        ];
        for _ in 0..3 {
            let m = tr.match_detections(&[bb]);
            let _ = tr.update_track_ocr(
                m[0].track_id,
                &one_hot_plate("AA1111BB", 0.99),
                0.98,
                bb,
                c,
                4.0,
                PlateShape::WideSingleLine,
            );
        }
        let mut reval_match = None;
        for _ in 4..=10 {
            let m = tr.match_detections(&[bb]);
            if m[0].is_revalidation {
                reval_match = Some(m);
            }
        }
        let m10 = reval_match.expect("hit 10 must trigger periodic revalidation");
        assert!(!m10[0].skip_ocr);
        let r_swap = tr.update_track_ocr(
            m10[0].track_id,
            &one_hot_plate("KA7777TT", 0.99),
            0.98,
            bb,
            c,
            4.0,
            PlateShape::WideSingleLine,
        );
        assert_eq!(
            r_swap.as_ref().map(|x| x.plate.canonical_key.as_str()),
            Some("KA7777TT")
        );
        assert_eq!(r_swap.as_ref().map(|x| x.locked), Some(false));
    }

    #[test]
    fn rejects_stale_out_of_order_frame_id() {
        let mut tr = CameraTracker::default();
        assert!(tr.accept_frame_id(Some(10)));
        assert!(!tr.accept_frame_id(Some(10)));
        assert!(!tr.accept_frame_id(Some(9)));
        assert!(tr.accept_frame_id(Some(11)));
    }

    #[test]
    fn motion_gate_skips_static_frame_and_wakes_on_change() {
        let mut tr = CameraTracker::default();
        let static_scene = [100u8; MOTION_GRID_LEN];
        assert!(tr.has_motion(static_scene));
        assert!(!tr.has_motion([101u8; MOTION_GRID_LEN]));
        assert!(tr.has_motion([120u8; MOTION_GRID_LEN]));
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
