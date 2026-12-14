use image::RgbImage;
use ndarray::Array4;

use crate::domain::{
    geometry::expand_quad_outward,
    tracker::{MOTION_GRID_H, MOTION_GRID_LEN, MOTION_GRID_W},
    types::Point2D,
};

/// Fast nearest-neighbor 64x36 luma thumbnail (~0.05 ms) for Motion Gate.
pub fn compute_motion_luma(rgb: &RgbImage) -> [u8; MOTION_GRID_LEN] {
    let mut out = [0u8; MOTION_GRID_LEN];
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    if sw == 0 || sh == 0 {
        return out;
    }
    let raw = rgb.as_raw();
    for y in 0..MOTION_GRID_H {
        let sy = (y * sh) / MOTION_GRID_H;
        let row_off = sy * sw;
        for x in 0..MOTION_GRID_W {
            let sx = (x * sw) / MOTION_GRID_W;
            let i = (row_off + sx) * 3;
            out[y * MOTION_GRID_W + x] = ((u16::from(raw[i]) * 77
                + u16::from(raw[i + 1]) * 150
                + u16::from(raw[i + 2]) * 29)
                >> 8) as u8;
        }
    }
    out
}

#[inline(always)]
fn sample_bilinear_clamped(raw: &[u8], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    if w == 0 || h == 0 {
        return [0.0; 3];
    }
    let max_x = w - 1;
    let max_y = h - 1;
    let x = x.clamp(0.0, max_x as f32);
    let y = y.clamp(0.0, max_y as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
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
        f32::from(raw[i00]) * w00
            + f32::from(raw[i10]) * w10
            + f32::from(raw[i01]) * w01
            + f32::from(raw[i11]) * w11,
        f32::from(raw[i00 + 1]) * w00
            + f32::from(raw[i10 + 1]) * w10
            + f32::from(raw[i01 + 1]) * w01
            + f32::from(raw[i11 + 1]) * w11,
        f32::from(raw[i00 + 2]) * w00
            + f32::from(raw[i10 + 2]) * w10
            + f32::from(raw[i01 + 2]) * w01
            + f32::from(raw[i11 + 2]) * w11,
    ]
}

#[inline(always)]
fn sample_bilinear_row(
    raw: &[u8],
    w: usize,
    max_x: usize,
    row0_off: usize,
    row1_off: usize,
    dy: f32,
    x: f32,
) -> [f32; 3] {
    let x = x.clamp(0.0, max_x as f32);
    let x0 = x.floor() as usize;
    let x1 = (x0 + 1).min(max_x);
    let dx = x - x0 as f32;
    let inv_dy = 1.0 - dy;
    let w00 = (1.0 - dx) * inv_dy;
    let w10 = dx * inv_dy;
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    let i00 = (row0_off + x0) * 3;
    let i10 = (row0_off + x1) * 3;
    let i01 = (row1_off + x0) * 3;
    let i11 = (row1_off + x1) * 3;
    let _ = w;
    [
        f32::from(raw[i00]) * w00
            + f32::from(raw[i10]) * w10
            + f32::from(raw[i01]) * w01
            + f32::from(raw[i11]) * w11,
        f32::from(raw[i00 + 1]) * w00
            + f32::from(raw[i10 + 1]) * w10
            + f32::from(raw[i01 + 1]) * w01
            + f32::from(raw[i11 + 1]) * w11,
        f32::from(raw[i00 + 2]) * w00
            + f32::from(raw[i10 + 2]) * w10
            + f32::from(raw[i01 + 2]) * w01
            + f32::from(raw[i11 + 2]) * w11,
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
        let div = if m[col][col].abs() < 1e-12 {
            1e-12
        } else {
            m[col][col]
        };
        for v in m[col].iter_mut().skip(col) {
            *v /= div;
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
        m[0][8] as f32,
        m[1][8] as f32,
        m[2][8] as f32,
        m[3][8] as f32,
        m[4][8] as f32,
        m[5][8] as f32,
        m[6][8] as f32,
        m[7][8] as f32,
        1.0,
    ]
}

/// Fused single-pass bilinear resize + normalize [0..1] + HWC->NCHW into pre-allocated buffer (zero temp allocations).
pub fn letterbox_pose_into(
    rgb: &RgbImage,
    target_hw: (usize, usize),
    out: &mut Array4<f32>,
) -> (f32, (f32, f32)) {
    let (th, tw) = target_hw;
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    out.fill(114.0 / 255.0);
    if sw == 0 || sh == 0 || th == 0 || tw == 0 {
        return (1.0, (0.0, 0.0));
    }
    let (w, h) = (sw as f32, sh as f32);
    let scale = (th as f32 / h).min(tw as f32 / w);
    let nw = ((w * scale).round() as usize).max(1);
    let nh = ((h * scale).round() as usize).max(1);

    let left = ((tw as f32 - nw as f32) * 0.5 - 0.1).round().max(0.0) as usize;
    let top = ((th as f32 - nh as f32) * 0.5 - 0.1).round().max(0.0) as usize;

    let Some(slice) = out.as_slice_mut() else {
        return (scale, (left as f32, top as f32));
    };
    let plane = th * tw;
    let raw = rgb.as_raw();
    let inv_255 = 1.0f32 / 255.0;
    let sx_step = w / nw as f32;
    let sy_step = h / nh as f32;
    let y_lim = nh.min(th.saturating_sub(top));
    let x_lim = nw.min(tw.saturating_sub(left));
    let max_x = sw - 1;
    let max_y = sh - 1;

    for y in 0..y_lim {
        let sy = ((y as f32 + 0.5) * sy_step - 0.5).clamp(0.0, max_y as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(max_y);
        let dy = sy - y0 as f32;
        let row0_off = y0 * sw;
        let row1_off = y1 * sw;
        let dy_off = (top + y) * tw + left;
        for x in 0..x_lim {
            let sx = (x as f32 + 0.5) * sx_step - 0.5;
            let px = sample_bilinear_row(raw, sw, max_x, row0_off, row1_off, dy, sx);
            let di = dy_off + x;
            slice[di] = px[0] * inv_255;
            slice[plane + di] = px[1] * inv_255;
            slice[2 * plane + di] = px[2] * inv_255;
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
    let dst = [
        (0.0, 0.0),
        ((tw - 1) as f32, 0.0),
        ((tw - 1) as f32, (th - 1) as f32),
        (0.0, (th - 1) as f32),
    ];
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

/// Fused bilinear resize into pre-allocated NHWC (1, H, W, 3) f32 [0..255] without temp image allocation.
pub fn resize_direct_crop_into(rgb: &RgbImage, target_wh: (usize, usize), out: &mut Array4<f32>) {
    let (tw, th) = target_wh;
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    if sw == 0 || sh == 0 || tw == 0 || th == 0 {
        out.fill(0.0);
        return;
    }
    let raw = rgb.as_raw();
    let sx_step = sw as f32 / tw as f32;
    let sy_step = sh as f32 / th as f32;
    let max_x = sw - 1;
    let max_y = sh - 1;
    if let Some(dst) = out.as_slice_mut() {
        for y in 0..th {
            let sy = ((y as f32 + 0.5) * sy_step - 0.5).clamp(0.0, max_y as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(max_y);
            let dy = sy - y0 as f32;
            let row0_off = y0 * sw;
            let row1_off = y1 * sw;
            for x in 0..tw {
                let sx = (x as f32 + 0.5) * sx_step - 0.5;
                let px = sample_bilinear_row(raw, sw, max_x, row0_off, row1_off, dy, sx);
                let di = (y * tw + x) * 3;
                dst[di] = px[0];
                dst[di + 1] = px[1];
                dst[di + 2] = px[2];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_sized_images_do_not_panic() {
        let empty = RgbImage::new(0, 0);
        let mut pose_buf = Array4::<f32>::zeros((1, 3, 16, 16));
        let mut ocr_buf = Array4::<f32>::zeros((1, 8, 16, 3));
        let (sc, _) = letterbox_pose_into(&empty, (16, 16), &mut pose_buf);
        assert_eq!(sc, 1.0);
        resize_direct_crop_into(&empty, (16, 8), &mut ocr_buf);
    }
}
