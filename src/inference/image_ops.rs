use image::{imageops::FilterType, RgbImage};
use ndarray::Array4;

use crate::domain::{geometry::expand_quad_outward, types::Point2D};

fn sample_bilinear_clamped(raw: &[u8], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0.0, (w.saturating_sub(1)) as f32);
    let y = y.clamp(0.0, (h.saturating_sub(1)) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;
    let w00 = (1.0 - dx) * (1.0 - dy);
    let w10 = dx * (1.0 - dy);
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    let i00 = (y0 * w + x0) * 3;
    let i10 = (y0 * w + x1) * 3;
    let i01 = (y1 * w + x0) * 3;
    let i11 = (y1 * w + x1) * 3;
    [
        raw[i00] as f32 * w00 + raw[i10] as f32 * w10 + raw[i01] as f32 * w01 + raw[i11] as f32 * w11,
        raw[i00 + 1] as f32 * w00 + raw[i10 + 1] as f32 * w10 + raw[i01 + 1] as f32 * w01 + raw[i11 + 1] as f32 * w11,
        raw[i00 + 2] as f32 * w00 + raw[i10 + 2] as f32 * w10 + raw[i01 + 2] as f32 * w01 + raw[i11 + 2] as f32 * w11,
    ]
}

/// Gaussian-elimination 8x8 solver for dst (tw x th) -> src 4-corner homography.
fn solve_homography(dst: [Point2D; 4], src: [Point2D; 4]) -> [f32; 9] {
    let mut m = [[0.0f64; 9]; 8];
    for (i, (&(x, y), &(u, v))) in dst.iter().zip(src.iter()).enumerate() {
        let (x, y, u, v) = (x as f64, y as f64, u as f64, v as f64);
        m[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        m[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let mut piv = col;
        for r in (col + 1)..8 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        m.swap(col, piv);
        let div = if m[col][col].abs() < 1e-12 { 1e-12 } else { m[col][col] };
        for c in col..9 {
            m[col][c] /= div;
        }
        for r in 0..8 {
            if r != col {
                let f = m[r][col];
                for c in col..9 {
                    m[r][c] -= f * m[col][c];
                }
            }
        }
    }
    [
        m[0][8] as f32, m[1][8] as f32, m[2][8] as f32,
        m[3][8] as f32, m[4][8] as f32, m[5][8] as f32,
        m[6][8] as f32, m[7][8] as f32, 1.0,
    ]
}

/// Letterbox RGB image into pre-allocated NCHW (1, 3, H, W) f32 [0..1] with 114/255 gray padding.
pub fn letterbox_pose_into(rgb: &RgbImage, target_hw: (usize, usize), out: &mut Array4<f32>) -> (f32, (f32, f32)) {
    let (th, tw) = target_hw;
    let (w, h) = (rgb.width() as f32, rgb.height() as f32);
    let scale = (th as f32 / h).min(tw as f32 / w);
    let nw = ((w * scale).round() as u32).max(1);
    let nh = ((h * scale).round() as u32).max(1);

    let resized = image::imageops::resize(rgb, nw, nh, FilterType::Triangle);
    let left = ((tw as f32 - nw as f32) * 0.5 - 0.1).round().max(0.0) as usize;
    let top = ((th as f32 - nh as f32) * 0.5 - 0.1).round().max(0.0) as usize;

    out.fill(114.0 / 255.0);
    let slice = out.as_slice_mut().unwrap_or(&mut []);
    let plane = th * tw;
    let raw = resized.as_raw();
    let (nw_u, nh_u) = (nw as usize, nh as usize);
    for y in 0..nh_u.min(th.saturating_sub(top)) {
        let dy = top + y;
        for x in 0..nw_u.min(tw.saturating_sub(left)) {
            let dx = left + x;
            let si = (y * nw_u + x) * 3;
            let di = dy * tw + dx;
            slice[di] = raw[si] as f32 / 255.0;
            slice[plane + di] = raw[si + 1] as f32 / 255.0;
            slice[2 * plane + di] = raw[si + 2] as f32 / 255.0;
        }
    }
    (scale, (left as f32, top as f32))
}

/// Perspective-rectify 4 corners into pre-allocated NHWC (1, H, W, 3) f32 [0..255] for CCT-XS-v2.1.
pub fn warp_plate_to_ocr_into(
    rgb: &RgbImage,
    corners: &[Point2D; 4],
    pad_x: f32,
    pad_y: f32,
    target_wh: (usize, usize),
    out: &mut Array4<f32>,
) {
    let (tw, th) = target_wh;
    let src = expand_quad_outward(*corners, pad_x, pad_y);
    let dst = [(0.0, 0.0), ((tw - 1) as f32, 0.0), ((tw - 1) as f32, (th - 1) as f32), (0.0, (th - 1) as f32)];
    let hmat = solve_homography(dst, src);

    let raw = rgb.as_raw();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    let out_slice = out.as_slice_mut().unwrap_or(&mut []);

    for y in 0..th {
        let yf = y as f32;
        for x in 0..tw {
            let xf = x as f32;
            let den = (hmat[6] * xf + hmat[7] * yf + hmat[8]).max(1e-6);
            let sx = (hmat[0] * xf + hmat[1] * yf + hmat[2]) / den;
            let sy = (hmat[3] * xf + hmat[4] * yf + hmat[5]) / den;
            let px = sample_bilinear_clamped(raw, sw, sh, sx, sy);
            let di = (y * tw + x) * 3;
            out_slice[di] = px[0];
            out_slice[di + 1] = px[1];
            out_slice[di + 2] = px[2];
        }
    }
}

pub fn resize_direct_crop_into(rgb: &RgbImage, target_wh: (usize, usize), out: &mut Array4<f32>) {
    let (tw, th) = target_wh;
    let resized = image::imageops::resize(rgb, tw as u32, th as u32, FilterType::Triangle);
    if let Some(dst) = out.as_slice_mut() {
        for (d, s) in dst.iter_mut().zip(resized.as_raw().iter()) {
            *d = *s as f32;
        }
    }
}
