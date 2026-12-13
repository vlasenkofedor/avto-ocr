use crate::domain::types::{PlateShape, Point2D};

/// Order 4 arbitrary points deterministically as [TL, TR, BR, BL] (clockwise from top-left).
pub fn order_corners_clockwise(pts: [Point2D; 4]) -> [Point2D; 4] {
    let cx = pts.iter().map(|p| p.0).sum::<f32>() * 0.25;
    let cy = pts.iter().map(|p| p.1).sum::<f32>() * 0.25;

    let mut with_angle: [(f32, Point2D); 4] = [
        ((pts[0].1 - cy).atan2(pts[0].0 - cx), pts[0]),
        ((pts[1].1 - cy).atan2(pts[1].0 - cx), pts[1]),
        ((pts[2].1 - cy).atan2(pts[2].0 - cx), pts[2]),
        ((pts[3].1 - cy).atan2(pts[3].0 - cx), pts[3]),
    ];
    with_angle.sort_by(|a, b| a.0.total_cmp(&b.0));

    let cw: [Point2D; 4] = [
        with_angle[0].1,
        with_angle[1].1,
        with_angle[2].1,
        with_angle[3].1,
    ];
    let mut best_idx = 0usize;
    let mut best_sum = f32::INFINITY;
    for (i, &(x, y)) in cw.iter().enumerate() {
        if x + y < best_sum {
            best_sum = x + y;
            best_idx = i;
        }
    }
    [
        cw[best_idx],
        cw[(best_idx + 1) % 4],
        cw[(best_idx + 2) % 4],
        cw[(best_idx + 3) % 4],
    ]
}

pub fn compute_aspect_and_shape(corners: &[Point2D; 4]) -> (f32, PlateShape) {
    let [tl, tr, br, bl] = *corners;
    let w = 0.5 * ((tr.0 - tl.0).hypot(tr.1 - tl.1) + (br.0 - bl.0).hypot(br.1 - bl.1));
    let h = 0.5 * ((bl.0 - tl.0).hypot(bl.1 - tl.1) + (br.0 - tr.0).hypot(br.1 - tr.1));
    let ratio = w / h.max(1e-6);
    let shape = if ratio < 2.6 {
        PlateShape::SquareMultiline
    } else {
        PlateShape::WideSingleLine
    };
    (ratio, shape)
}

pub fn expand_quad_outward(corners: [Point2D; 4], pad_x: f32, pad_y: f32) -> [Point2D; 4] {
    if pad_x == 0.0 && pad_y == 0.0 {
        return corners;
    }
    let [tl, tr, br, bl] = corners;
    let (tx, ty) = (tr.0 - tl.0, tr.1 - tl.1);
    let (bx, by) = (br.0 - bl.0, br.1 - bl.1);
    let (lx, ly) = (bl.0 - tl.0, bl.1 - tl.1);
    let (rx, ry) = (br.0 - tr.0, br.1 - tr.1);
    [
        (
            tl.0 - pad_x * tx - pad_y * lx,
            tl.1 - pad_x * ty - pad_y * ly,
        ),
        (
            tr.0 + pad_x * tx - pad_y * rx,
            tr.1 + pad_x * ty - pad_y * ry,
        ),
        (
            br.0 + pad_x * bx + pad_y * rx,
            br.1 + pad_x * by + pad_y * ry,
        ),
        (
            bl.0 - pad_x * bx + pad_y * lx,
            bl.1 - pad_x * by + pad_y * ly,
        ),
    ]
}

#[derive(Debug, Clone)]
pub struct PoseDetection {
    pub conf: f32,
    pub bbox_xyxy: [f32; 4],
    pub corners: [Point2D; 4],
}

pub fn bbox_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(1e-6) * (a[3] - a[1]).max(1e-6);
    let area_b = (b[2] - b[0]).max(1e-6) * (b[3] - b[1]).max(1e-6);
    inter / (area_a + area_b - inter).max(1e-6)
}

/// Decode (1, 13, N) YOLO26n-pose ONNX output tensor and apply greedy NMS.
pub fn decode_yolo_pose(
    raw: &[f32],
    num_anchors: usize,
    scale: f32,
    pad_xy: (f32, f32),
    conf_thres: f32,
    iou_thres: f32,
) -> Vec<PoseDetection> {
    if num_anchors == 0 || raw.len() < 13 * num_anchors || scale <= 0.0 || !scale.is_finite() {
        return Vec::new();
    }
    let (px, py) = pad_xy;
    let inv_scale = 1.0 / scale;
    let mut cands = Vec::new();
    for i in 0..num_anchors {
        let conf = raw[4 * num_anchors + i];
        if conf < conf_thres {
            continue;
        }
        let cx = raw[i];
        let cy = raw[num_anchors + i];
        let bw = raw[2 * num_anchors + i];
        let bh = raw[3 * num_anchors + i];
        let x1 = (cx - 0.5 * bw - px) * inv_scale;
        let y1 = (cy - 0.5 * bh - py) * inv_scale;
        let x2 = (cx + 0.5 * bw - px) * inv_scale;
        let y2 = (cy + 0.5 * bh - py) * inv_scale;
        let mut pts = [(0.0f32, 0.0f32); 4];
        for (k, slot) in pts.iter_mut().enumerate() {
            let kx = (raw[(5 + 2 * k) * num_anchors + i] - px) * inv_scale;
            let ky = (raw[(6 + 2 * k) * num_anchors + i] - py) * inv_scale;
            *slot = (kx, ky);
        }
        cands.push(PoseDetection {
            conf,
            bbox_xyxy: [x1, y1, x2, y2],
            corners: pts,
        });
    }
    cands.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    let mut keep: Vec<PoseDetection> = Vec::new();
    for cand in cands {
        if keep
            .iter()
            .all(|k| bbox_iou(&k.bbox_xyxy, &cand.bbox_xyxy) < iou_thres)
        {
            keep.push(cand);
        }
    }
    keep
}

/// Rejects degenerate or impossible detector boxes (grilles, signs) before OCR.
pub fn is_valid_plate_geometry(bbox_xyxy: [f32; 4], ratio: f32) -> bool {
    let bw = bbox_xyxy[2] - bbox_xyxy[0];
    let bh = bbox_xyxy[3] - bbox_xyxy[1];
    bw >= 18.0 && bh >= 9.0 && (0.55..=8.5).contains(&ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_corners_and_expands_outward() {
        let pts = [
            (300.0, 250.0),
            (100.0, 200.0),
            (100.0, 250.0),
            (300.0, 200.0),
        ];
        let ordered = order_corners_clockwise(pts);
        assert_eq!(
            ordered,
            [
                (100.0, 200.0),
                (300.0, 200.0),
                (300.0, 250.0),
                (100.0, 250.0)
            ]
        );
        let exp = expand_quad_outward(ordered, 0.05, 0.10);
        assert_eq!(
            exp,
            [(90.0, 195.0), (310.0, 195.0), (310.0, 255.0), (90.0, 255.0)]
        );
    }

    #[test]
    fn decode_yolo_pose_handles_malformed_or_zero_scale_safely() {
        assert!(decode_yolo_pose(&[], 10, 1.0, (0.0, 0.0), 0.25, 0.45).is_empty());
        assert!(decode_yolo_pose(&[0.0; 130], 10, 0.0, (0.0, 0.0), 0.25, 0.45).is_empty());
        assert!(decode_yolo_pose(&[0.0; 130], 10, f32::NAN, (0.0, 0.0), 0.25, 0.45).is_empty());
    }
}
