//! Laser-stripe detection straight from the camera's YUV_420_888 planes.
//!
//! Port of the desktop prototype's `detect_laser`: score saturated, bright pixels of the
//! laser HUE (not channel dominance, which collapses when the laser
//! oversaturates to magenta or lands on a coloured object), take the response
//! PEAK per scan line with a windowed sub-pixel centroid, and keep only long
//! continuous CHAINS of peaks, tried along both scan axes.
//!
//! The response is computed per pixel from YUV without a colour-space
//! conversion pass: with `R,G,B = Y + a(Cb, Cr)`, the HSV product `S·V/255`
//! the desktop prototype used is exactly the chroma `max − min` of the clamped RGB, and
//! the hue test reduces to integer comparisons. Only rows/columns inside the
//! region of interest are touched, and row bands run in parallel.
//!
//! That response is (up to clamping) a function of chroma alone, and chroma is
//! subsampled 2x2. Sampling it nearest-neighbour would quantise the stripe
//! centroid to 2-px blocks, so chroma is upsampled with libjpeg's "fancy"
//! triangle filter (centred siting, weights 9/3/3/1) — the same smooth profile
//! the desktop prototype got from its JPEG decoder.

#[cfg(not(target_os = "android"))]
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaserColor {
    /// Red, also oversaturated pink / magenta.
    Red,
    Green,
    /// Run both and keep whichever finds the longer stripe.
    Auto,
}

/// Detection tuning, in the desktop prototype's units. The pixel tolerances (peak
/// window, chain gaps) were tuned on a 1920-px-long frame and are scaled to
/// the actual frame by [`LaserDetector::detect`].
#[derive(Clone, Copy, Debug)]
pub struct LaserParams {
    pub color: LaserColor,
    /// Response floor (lower = more sensitive, for a dim laser).
    pub thresh: u8,
    /// Minimum HSV saturation of a laser pixel.
    pub min_sat: u8,
    /// Minimum summed response in a scan line's peak window.
    pub min_mass: f32,
    pub min_points: usize,
    /// Optional point-count cap per frame (`0` = unlimited, keep every detected scanline point).
    pub max_points: usize,
    /// Adaptive threshold as a fraction of the frame's response peak.
    pub frac: f32,
}

impl Default for LaserParams {
    fn default() -> Self {
        Self {
            color: LaserColor::Red,
            thresh: 12,
            min_sat: 40,
            min_mass: 50.0,
            min_points: 10,
            max_points: 0,
            frac: 0.18,
        }
    }
}

/// A borrowed YUV_420_888 image as Camera2's `Image` exposes it: a full-size
/// luma plane and two half-size chroma planes with a shared row stride and a
/// pixel stride of 1 (planar) or 2 (semi-planar NV12/NV21).
#[derive(Clone, Copy)]
pub struct YuvFrame<'a> {
    pub width: usize,
    pub height: usize,
    pub y: &'a [u8],
    pub y_stride: usize,
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub uv_stride: usize,
    pub uv_pixel_stride: usize,
}

impl YuvFrame<'_> {
    /// Full-range BT.601 (JFIF) RGB of one pixel.
    pub fn rgb_at(&self, x: usize, y: usize) -> [u8; 3] {
        let yv = self.y[y * self.y_stride + x] as i32;
        let cx = (x >> 1).min((self.width / 2).saturating_sub(1));
        let cy = (y >> 1).min((self.height / 2).saturating_sub(1));
        let ci = cy * self.uv_stride + cx * self.uv_pixel_stride;
        let (ar, ag, ab) = chroma_offsets(self.u[ci], self.v[ci]);
        [
            (yv + ar).clamp(0, 255) as u8,
            (yv + ag).clamp(0, 255) as u8,
            (yv + ab).clamp(0, 255) as u8,
        ]
    }
}

/// Zero-copy ROI view over either a full `YuvFrame` or `GpuPass1Output`'s `HOST_CACHED`
/// `[y0..y1)` / `[cy_lo..=cy_hi]` staging buffers so CPU Phase 2 reads L1/L2-cached RAM
/// with 0.000-bit difference and zero uncached Camera2 Gralloc DMA-BUF random loads.
#[cfg(any(not(target_os = "android"), test))]
#[derive(Clone, Copy)]
struct CachedRoiYuv<'a> {
    width: usize,
    height: usize,
    y0: usize,
    cy_lo: usize,
    y: &'a [u8],
    y_stride: usize,
    u: &'a [u8],
    v: &'a [u8],
    uv_stride: usize,
    uv_pixel_stride: usize,
}

#[cfg(any(not(target_os = "android"), test))]
impl<'a> CachedRoiYuv<'a> {
    #[inline(always)]
    fn from_frame(f: &YuvFrame<'a>) -> Self {
        Self {
            width: f.width,
            height: f.height,
            y0: 0,
            cy_lo: 0,
            y: f.y,
            y_stride: f.y_stride,
            u: f.u,
            v: f.v,
            uv_stride: f.uv_stride,
            uv_pixel_stride: f.uv_pixel_stride,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    fn from_gpu(
        width: usize,
        height: usize,
        y0: usize,
        cy_lo: usize,
        y_cached: &'a [u8],
        y_stride: usize,
        uv_cached: &'a [u8],
        uv_stride: usize,
        uv_nv21: bool,
    ) -> Self {
        let (u, v) = if uv_nv21 {
            (&uv_cached[1..], uv_cached)
        } else {
            (uv_cached, &uv_cached[1..])
        };
        Self {
            width,
            height,
            y0,
            cy_lo,
            y: y_cached,
            y_stride,
            u,
            v,
            uv_stride,
            uv_pixel_stride: 2,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    fn y_row(&self, y: usize) -> &'a [u8] {
        let off = (y - self.y0) * self.y_stride;
        &self.y[off..off + self.width]
    }

    #[inline(always)]
    fn y_at(&self, x: usize, y: usize) -> u8 {
        self.y[(y - self.y0) * self.y_stride + x]
    }

    #[inline(always)]
    fn rgb_at(&self, x: usize, y: usize) -> [u8; 3] {
        let yv = self.y_at(x, y) as i32;
        let cx = (x >> 1).min((self.width / 2).saturating_sub(1));
        let cy = (y >> 1).min((self.height / 2).saturating_sub(1));
        let ci = (cy - self.cy_lo) * self.uv_stride + cx * self.uv_pixel_stride;
        let (ar, ag, ab) = chroma_offsets(self.u[ci], self.v[ci]);
        [
            (yv + ar).clamp(0, 255) as u8,
            (yv + ag).clamp(0, 255) as u8,
            (yv + ab).clamp(0, 255) as u8,
        ]
    }
}

/// `(R−Y, G−Y, B−Y)` for one chroma sample, 8.8 fixed point, JFIF matrix.
#[inline(always)]
fn chroma_offsets(u: u8, v: u8) -> (i32, i32, i32) {
    chroma_offsets_16(u as i32 * 16, v as i32 * 16)
}

/// Same, from chroma in 1/16 units (the output of the 9/3/3/1 upsampler).
#[inline(always)]
fn chroma_offsets_16(u16: i32, v16: i32) -> (i32, i32, i32) {
    let cb = u16 - 128 * 16;
    let cr = v16 - 128 * 16;
    ((359 * cr + 2048) >> 12, -((88 * cb + 183 * cr + 2048) >> 12), (454 * cb + 2048) >> 12)
}

/// 16-bit Q8.8 fixed-point `(R-Y, G-Y, B-Y)` from chroma in 1/16 units (1.0 RGB level = 256).
/// Matches `laser_pass1.comp::eval_pixel` bit-for-bit with 256x finer precision than integer RGB.
#[cfg(any(not(target_os = "android"), test))]
#[inline(always)]
fn chroma_offsets_16_q8(u16: i32, v16: i32) -> (i32, i32, i32) {
    let cb = u16 - 128 * 16;
    let cr = v16 - 128 * 16;
    ((359 * cr + 8) >> 4, -((88 * cb + 183 * cr + 8) >> 4), (454 * cb + 8) >> 4)
}

/// 16-bit Q8.8 laser response of one RGB pixel (`r, g, b` in `0..=65280`, where `255.0 * 256 = 65280`):
/// returns Q8.8 HSV chroma `max - min` (`0..=65280`) when the pixel has the laser hue and enough
/// saturation, else 0. Matches `laser_pass1.comp::eval_pixel` bit-for-bit.
///
/// Saturation gate is luma-adaptive: dark pixels (`mx <= 165*256`) keep full `min_sat` so dark-room
/// high-ISO noise stays cleanly rejected, while bright surfaces (`mx = 165*256..240*256`, e.g. white
/// PLA / AESUB spray / beige ceramic / sunlit paper) taper smoothly down to `min(min_sat, 22)` so
/// real additive laser stripes on bright surfaces are never mathematically blocked by HSV wash-out.
#[cfg(any(not(target_os = "android"), test))]
#[inline(always)]
fn response_q8(r: i32, g: i32, b: i32, color: LaserColor, min_sat: i32) -> u16 {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let c = mx - mn;
    let eff_sat = if min_sat <= 22 || mx <= 42240 {
        min_sat
    } else if mx >= 61440 {
        22
    } else {
        min_sat - ((min_sat - 22) * ((mx - 42240) >> 8)) / 75
    };
    // round(255·c/mx) < eff_sat  ⇔  510·c < (2·eff_sat − 1)·mx
    if c == 0 || (eff_sat > 0 && 510 * c < (2 * eff_sat - 1) * mx) {
        return 0;
    }
    // OpenCV's sector order: R wins ties, then G, then B.
    let ok = match color {
        LaserColor::Red | LaserColor::Auto => {
            if r == mx {
                // Physical 650 nm red laser hue gate:
                // - Warm side: hue < +18° (60·(g−b) < 18·c) rejects orange stickers, yellow plastic,
                //   and warm wood grain (which cluster at +20°..+35°).
                // - Cool (magenta) side: bright oversaturated laser cores (r >= 165*256) bloom pink down
                //   to -60°; dimmer pixels (r < 165*256) must stay genuinely red-dominant (hue >= -42°,
                //   10·(r−b) >= 3·c) so warm-lit dark blue/purple plastic (R ≈ B > G) is rejected.
                if g >= b {
                    60 * (g - b) < 18 * c
                } else {
                    r >= 42240 || 10 * (r - b) >= 3 * c
                }
            } else {
                // Never accept B > R (dark blue/purple plastic under warm indoor lighting).
                false
            }
        }
        LaserColor::Green => {
            if r == mx {
                false
            } else if g == mx {
                // hue = 120 + 60·(b−r)/c ≥ 79°
                60 * (b - r) >= -41 * c
            } else if g >= 51200 && b >= 58880 && g > r + 10240 {
                // Bright tungsten AWB cyan-shifted 520 nm core (G>=200, B>=230): allow hue < 198°
                // while keeping sky-blue monitors (201°+) and blue plastic strictly rejected.
                60 * (r - g) < -42 * c
            } else {
                // hue = 240 + 60·(r−g)/c < 192° (520 nm green leaks into Bayer B near pure cyan 180°,
                // so allow cyan-green where G >= R + 0.80*(B - R) while rejecting blue >= 192°).
                60 * (r - g) < -48 * c
            }
        }
    };
    if ok { c as u16 } else { 0 }
}

/// Integer 8-bit laser response wrapper for exact integer RGB unit tests.
#[cfg(test)]
#[inline(always)]
fn response(r: i32, g: i32, b: i32, color: LaserColor, min_sat: i32) -> u8 {
    (response_q8(r << 8, g << 8, b << 8, color, min_sat) >> 8) as u8
}

/// Rejects 4:2:0 chroma-subsampling / anti-aliasing seams between two non-laser colors
/// (e.g. orange sticker touching blue plastic, which blends into a spurious red fringe).
/// Because `R`, `R - G` (or `G`, `G - R` for green), and luma `Y` are linear in RGB, any convex
/// blend `t*A + (1-t)*B` satisfies `dom <= max(dom_l, dom_r)`, `excess <= max(ex_l, ex_r)`, AND
/// `Y <= max(Y_l, Y_r)`. A physical additive laser adds photons, raising luma above its shoulders
/// even when the dominant channel clips at 255 and `R - G` dips on saturated white-hot / magenta cores.
#[cfg(any(not(target_os = "android"), test))]
#[inline(always)]
fn is_chroma_blend_seam(
    center: [u8; 3],
    center_y: u8,
    left: [u8; 3],
    left_y: u8,
    right: [u8; 3],
    right_y: u8,
    color: LaserColor,
) -> bool {
    let yc = center_y as i32;
    let y_max = left_y.max(right_y) as i32;
    // Short-circuit false when the core is strictly brighter in luma than its shoulders
    // (including saturated white-hot cores yc >= 215, magenta cores, and lasers on bright red surfaces).
    if yc > y_max + 8 {
        return false;
    }
    let (dc, dl, dr, ec, el, er) = match color {
        LaserColor::Green => (
            center[1] as i32,
            left[1] as i32,
            right[1] as i32,
            center[1] as i32 - center[0] as i32,
            left[1] as i32 - left[0] as i32,
            right[1] as i32 - right[0] as i32,
        ),
        _ => (
            center[0] as i32,
            left[0] as i32,
            right[0] as i32,
            center[0] as i32 - center[1] as i32,
            left[0] as i32 - left[1] as i32,
            right[0] as i32 - right[1] as i32,
        ),
    };
    dc <= dl.max(dr) + 4 && ec <= el.max(er) + 4
}

/// Pass-1 bidirectional ridge prominence check (inspired by ALACS/bRCE, arXiv:2311.08674v1,
/// fused with our hue/chroma response and luma channels).
///
/// Rejects broad flat colored surfaces (e.g. red books, red apples, painted stickers) and 1-sided
/// color step edges BEFORE candidate peaks enter Viterbi contour linking, while letting a genuine
/// laser line sitting *on top of* a bright red object pop out cleanly via bidirectional `R` / luma
/// prominence. Returns `(ridge_ok, max_shoulder_resp)` so the caller can also subtract any
/// underlying colored-object baseline from the centroid pedestal.
#[cfg(any(not(target_os = "android"), test))]
#[inline(always)]
fn bidirectional_ridge_check(
    cand_v: u16,
    center_rgb: [u8; 3],
    center_y: u8,
    l1_rgb: [u8; 3],
    l2_rgb: [u8; 3],
    r1_rgb: [u8; 3],
    r2_rgb: [u8; 3],
    l1_y: u8,
    l2_y: u8,
    r1_y: u8,
    r2_y: u8,
    l1_resp: u16,
    l2_resp: u16,
    r1_resp: u16,
    r2_resp: u16,
    color: LaserColor,
) -> (bool, u16) {
    let sh_resp = l1_resp.min(l2_resp).max(r1_resp.min(r2_resp));
    let brce_resp = cand_v.saturating_sub(sh_resp);

    let dom_ch = |rgb: [u8; 3]| -> i32 {
        match color {
            LaserColor::Green => rgb[1] as i32,
            _ => rgb[0] as i32,
        }
    };
    let dom_c = dom_ch(center_rgb);
    let sh_dom = dom_ch(l1_rgb).min(dom_ch(l2_rgb)).max(dom_ch(r1_rgb).min(dom_ch(r2_rgb)));
    let brce_dom = dom_c - sh_dom;

    let sh_y = l1_y.min(l2_y).max(r1_y.min(r2_y));
    let brce_y = center_y as i32 - sh_y as i32;

    let ridge_ok = (brce_resp >= (cand_v >> 2).max(6 << 8) && (brce_dom >= 8 || dom_c >= 245))
        || (brce_dom >= 28 && brce_resp >= (8 << 8))
        || (center_y >= 215 && brce_y >= 40 && (brce_dom >= 12 || dom_c >= 245));
    (ridge_ok, sh_resp)
}

/// Shared row-axis ridge peak extractor (Pass 1b) used identically by both CPU Pass 1 and
/// Vulkan GPU Pass 1 so saturated white-core restoration, plateau expansion, bRCE ridge checks,
/// FWHM/centroiding, chroma-blend seam rejection, and secondary peak selection are bit-exact.
#[cfg(any(not(target_os = "android"), test))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn extract_row_peaks_from_resp(
    f: &CachedRoiYuv<'_>,
    y: usize,
    w: usize,
    cw: usize,
    ch: usize,
    sx0: usize,
    sx1: usize,
    y_row: &[u8],
    row_out: &mut [u16],
    band: &mut Band,
    line_peaks: &mut LinePeaks,
    best: u16,
    best_x: usize,
    dirty_lo: &mut u32,
    dirty_hi: &mut u32,
    color: LaserColor,
    win: usize,
    halo_r: usize,
    halo_min: u16,
    max_plat_r: usize,
    low_peak_val: u16,
    low_min_mass: f32,
    min_sep: usize,
    strong_thresh: u16,
    use_band_uv: bool,
    hi_res_luma: bool,
) {
    let yu = y as u32;
    let mut excl_spans = [(0usize, 0usize); MAX_SCAN_ATTEMPTS];
    let mut n_excl = 0usize;
    let mut cand_x = best_x;
    let mut cand_v = best;
    let mut best_v = best;
    let brce_d1 = (win / 2).max(3);
    let brce_d2 = (win * 2).max(8);
    let cy = (y >> 1).min(ch - 1);
    let cyn = if y & 1 == 0 { cy.saturating_sub(1) } else { (cy + 1).min(ch - 1) };
    let (r0, r1) = ((cy - f.cy_lo) * f.uv_stride, (cyn - f.cy_lo) * f.uv_stride);
    let ps = f.uv_pixel_stride;
    let low_min_mass_q8 = low_min_mass * 256.0;

    loop {
        if cand_v < low_peak_val {
            break;
        }
        if cand_v >= halo_min {
            band.sat_fill.clear();
            let max_core = halo_r * 2;
            let rad = max_core + win;
            let scan_a = cand_x.saturating_sub(rad).max(sx0);
            let scan_b = (cand_x + rad + 1).min(sx1);
            let mut last_halo: Option<usize> = None;
            for x in scan_a..scan_b {
                let rv = row_out[x];
                let xy = y_row[x];
                if rv >= halo_min && !(xy >= 245 && rv < (70 << 8)) {
                    if let Some(lh) = last_halo {
                        if x > lh + 1 && x - lh <= max_core + 1 {
                            for fx in (lh + 1)..x {
                                let yv = y_row[fx];
                                let yv_q8 = (yv as u16) << 8;
                                if yv < 215 || row_out[fx] >= yv_q8 {
                                    continue;
                                }
                                let cx = (fx >> 1).min(cw - 1);
                                let nx = if fx & 1 == 0 { cx.saturating_sub(1) } else { (cx + 1).min(cw - 1) };
                                let (u16, v16) = if use_band_uv {
                                    (
                                        3 * band.u4[cx] as i32 + band.u4[nx] as i32,
                                        3 * band.v4[cx] as i32 + band.v4[nx] as i32,
                                    )
                                } else {
                                    let u4_c = 3 * f.u[r0 + cx * ps] as i32 + f.u[r1 + cx * ps] as i32;
                                    let u4_n = 3 * f.u[r0 + nx * ps] as i32 + f.u[r1 + nx * ps] as i32;
                                    let v4_c = 3 * f.v[r0 + cx * ps] as i32 + f.v[r1 + cx * ps] as i32;
                                    let v4_n = 3 * f.v[r0 + nx * ps] as i32 + f.v[r1 + nx * ps] as i32;
                                    (3 * u4_c + u4_n, 3 * v4_c + v4_n)
                                };
                                let (ar, ag, _ab) = chroma_offsets_16(u16, v16);
                                let dom = match color {
                                    LaserColor::Green => (yv as i32 + ag).clamp(0, 255),
                                    _ => (yv as i32 + ar).clamp(0, 255),
                                };
                                if dom >= 240 {
                                    band.sat_fill.push((fx, yv));
                                }
                            }
                        }
                    }
                    last_halo = Some(x);
                } else if xy < 165 && rv < low_peak_val {
                    last_halo = None;
                }
            }
            for &(x, yv) in &band.sat_fill {
                let yv_q8 = (yv as u16) << 8;
                let prev = row_out[x];
                if use_band_uv {
                    if prev > 0 {
                        let pb = (prev >> 8) as usize;
                        band.hist[pb] = band.hist[pb].saturating_sub(1);
                    }
                    band.hist[yv as usize] += 1;
                } else {
                    if prev > 0 {
                        band.hist_delta[(prev >> 8) as usize] -= 1;
                    }
                    band.hist_delta[yv as usize] += 1;
                }
                row_out[x] = yv_q8;
                let xu = x as u32;
                if xu < *dirty_lo { *dirty_lo = xu; }
                if xu + 1 > *dirty_hi { *dirty_hi = xu + 1; }
                if yv_q8 > cand_v {
                    cand_v = yv_q8;
                    cand_x = x;
                }
                if yv_q8 > best_v {
                    best_v = yv_q8;
                }
                if yu < band.col_y_lo[x] { band.col_y_lo[x] = yu; }
                if yu + 1 > band.col_y_hi[x] { band.col_y_hi[x] = yu + 1; }
                if yv_q8 > band.col_val[x] || (yv_q8 == band.col_val[x] && yu < band.col_row[x]) {
                    band.col_val[x] = yv_q8;
                    band.col_row[x] = yu;
                }
            }
        }

        let excl = &excl_spans[..n_excl];
        let is_excl = |pos: usize| -> bool {
            for &(elo, ehi) in excl {
                if pos >= elo && pos <= ehi {
                    return true;
                }
            }
            false
        };
        let plat_min = cand_v.saturating_sub(2 << 8);
        let lim_lo = cand_x.saturating_sub(max_plat_r).max(sx0);
        let lim_hi = (cand_x + max_plat_r).min(sx1 - 1);
        let mut p_lo = cand_x;
        while p_lo > lim_lo && !is_excl(p_lo - 1) && row_out[p_lo - 1] >= plat_min {
            p_lo -= 1;
        }
        let mut p_hi = cand_x;
        while p_hi < lim_hi && !is_excl(p_hi + 1) && row_out[p_hi + 1] >= plat_min {
            p_hi += 1;
        }
        let skirt_of_excl = (p_lo > sx0 && is_excl(p_lo - 1) && row_out[p_lo - 1] >= plat_min)
            || (p_hi + 1 < sx1 && is_excl(p_hi + 1) && row_out[p_hi + 1] >= plat_min);
        let half_plat = (p_hi - p_lo) >> 1;
        let win_eff = if p_hi > p_lo { win.max(half_plat + 3) } else { win };
        let margin = win_eff.saturating_sub(half_plat);
        let a = p_lo.saturating_sub(margin).max(sx0);
        let b = (p_hi + 1 + margin).min(sx1);

        let center_y = y_row[cand_x];
        let center_rgb = f.rgb_at(cand_x, y);
        let dom_c = match color {
            LaserColor::Green => center_rgb[1],
            _ => center_rgb[0],
        };
        let wide_clipped = p_hi >= p_lo + 4 && (cand_v >= (215 << 8) || center_y >= 215 || dom_c >= 245);
        let brce_d2_eff = if wide_clipped {
            brce_d2.max((p_hi - p_lo) + win * 2)
        } else {
            brce_d2
        };
        let has_both_shoulders = p_lo >= sx0 + brce_d1 && p_hi + brce_d1 < sx1;
        let mut use_luma_cent = false;
        let (mut luma_sh_mid, mut luma_sh_cx, mut luma_slope_q8, mut luma_y_ped) = (0i32, 0i32, 0i32, 0i32);
        let (ridge_ok, sh_resp) = if skirt_of_excl {
            (false, 0)
        } else if has_both_shoulders {
            let lx1 = p_lo - brce_d1;
            let lx2 = p_lo.saturating_sub(brce_d2_eff).max(sx0);
            let rx1 = p_hi + brce_d1;
            let rx2 = (p_hi + brce_d2_eff).min(sx1 - 1);
            let (l1y, l2y, r1y, r2y) = (y_row[lx1], y_row[lx2], y_row[rx1], y_row[rx2]);
            let (ok, sr) = bidirectional_ridge_check(
                cand_v,
                center_rgb,
                center_y,
                f.rgb_at(lx1, y),
                f.rgb_at(lx2, y),
                f.rgb_at(rx1, y),
                f.rgb_at(rx2, y),
                l1y,
                l2y,
                r1y,
                r2y,
                row_out[lx1],
                row_out[lx2],
                row_out[rx1],
                row_out[rx2],
                color,
            );
            if hi_res_luma && ok {
                let sh_y_l = (l1y as i32).min(l2y as i32);
                let sh_y_r = (r1y as i32).min(r2y as i32);
                let sh_y = sh_y_l.max(sh_y_r);
                let brce_y = center_y as i32 - sh_y;
                if center_y < 245
                    && (p_hi - p_lo) <= 3
                    && cand_v < 62720
                    && brce_y >= 20
                    && (sh_y_l - sh_y_r).abs() <= 18
                    && (l1y as i32 - l2y as i32).abs() <= 16
                    && (r1y as i32 - r2y as i32).abs() <= 16
                {
                    let bg_l = (l1y as i32 + l2y as i32) >> 1;
                    let bg_r = (r1y as i32 + r2y as i32) >> 1;
                    let pos_l = ((lx1 + lx2) >> 1) as i32;
                    let pos_r = ((rx1 + rx2) >> 1) as i32;
                    let sh_span = (pos_r - pos_l).max(1);
                    use_luma_cent = true;
                    luma_sh_mid = (bg_l + bg_r) >> 1;
                    luma_sh_cx = (pos_l + pos_r) >> 1;
                    luma_slope_q8 = ((bg_r - bg_l) * 256) / sh_span;
                    luma_y_ped = (brce_y >> 2).max(4);
                }
            }
            (ok, sr)
        } else {
            (true, 0)
        };

        let mut flat_lo = p_lo;
        let mut flat_hi = p_hi;
        if ridge_ok {
            let ped_base = if cand_v >= (245 << 8) && p_hi >= p_lo + 4 {
                cand_v >> 1
            } else {
                cand_v >> 2
            };
            let ped = ped_base.max(sh_resp).min(cand_v.saturating_sub(8 << 8));
            let half_v = (((cand_v as u32 + sh_resp as u32) >> 1).max(1)) as u16;
            let mut f_lo = p_lo;
            while f_lo > a && row_out[f_lo - 1] >= half_v {
                f_lo -= 1;
            }
            let mut f_hi = p_hi;
            while f_hi + 1 < b && row_out[f_hi + 1] >= half_v {
                f_hi += 1;
            }
            let fwhm = (f_hi - f_lo + 1) as f32;
            let (mut raw_mass, mut w_mass, mut w_moment) = (0u32, 0u32, 0u64);
            for (xi, &rv) in row_out[a..b].iter().enumerate() {
                let x = a + xi;
                if is_excl(x) {
                    continue;
                }
                raw_mass += rv as u32;
                let wv = rv.saturating_sub(ped) as u32;
                if wv > 0 {
                    w_mass += wv;
                    w_moment += wv as u64 * x as u64;
                }
            }
            if raw_mass as f32 >= low_min_mass_q8 && w_mass > 0 {
                let seam_pad = if wide_clipped {
                    (half_plat + 3).max(brce_d2_eff)
                } else {
                    (half_plat + 3).max(4)
                };
                let lx = p_lo.saturating_sub(seam_pad).max(sx0);
                let rx = (p_hi + seam_pad).min(sx1 - 1);
                let seam = is_chroma_blend_seam(
                    center_rgb,
                    center_y,
                    f.rgb_at(lx, y),
                    y_row[lx],
                    f.rgb_at(rx, y),
                    y_row[rx],
                    color,
                );
                if !seam {
                    if use_luma_cent {
                        let rv_gate = (cand_v >> 3).max(1);
                        let y_lo = a.max(f_lo.saturating_sub(2));
                        let y_hi = b.min(f_hi + 3);
                        let mut y_mass = 0u32;
                        let mut y_mom = 0u32;
                        for x in y_lo..y_hi {
                            let rv = row_out[x];
                            if rv >= rv_gate && !is_excl(x) {
                                let yv_i = y_row[x] as i32;
                                let y_bg = luma_sh_mid + (((x as i32 - luma_sh_cx) * luma_slope_q8) >> 8);
                                let y_exc = yv_i - y_bg;
                                if y_exc > luma_y_ped {
                                    let yw = (y_exc - luma_y_ped) as u32;
                                    y_mass += yw;
                                    y_mom += yw * x as u32;
                                }
                            }
                        }
                        if y_mass >= 16 {
                            let r_pos = (((w_moment >> 32) as u32 as f32) * 4294967296.0
                                + ((w_moment & 0xFFFF_FFFF) as u32 as f32))
                                / (w_mass as f32);
                            let y_pos = (y_mom as f32) / (y_mass as f32);
                            if (y_pos - r_pos).abs() <= 1.25 {
                                w_moment = y_mom as u64;
                                w_mass = y_mass;
                            }
                        }
                    }
                    let pos = pos_from_mom_u64(w_moment, w_mass);
                    line_peaks.push(ScanPeak {
                        pos,
                        val: cand_v,
                        fwhm,
                        mass: raw_mass as f32 * (1.0 / 256.0),
                        steger_x: pos,
                        steger_y: y as f32,
                    });
                }
            }
        } else {
            let flat_floor = cand_v.saturating_sub(14 << 8).max(low_peak_val);
            while flat_lo > sx0 && !is_excl(flat_lo - 1) && row_out[flat_lo - 1] >= flat_floor {
                flat_lo -= 1;
            }
            while flat_hi + 1 < sx1 && !is_excl(flat_hi + 1) && row_out[flat_hi + 1] >= flat_floor {
                flat_hi += 1;
            }
        }

        excl_spans[n_excl] = (flat_lo.saturating_sub(min_sep), (flat_hi + min_sep).min(w));
        n_excl += 1;
        if best_v < strong_thresh
            || line_peaks.count as usize >= MAX_PEAKS_PER_LINE
            || n_excl >= MAX_SCAN_ATTEMPTS
            || (*dirty_hi).saturating_sub(*dirty_lo) <= (min_sep * 2) as u32
        {
            break;
        }
        let dlo = *dirty_lo as usize;
        let dhi = *dirty_hi as usize;
        let (mut next_v, mut next_x) = (0u16, 0usize);
        let mut x = dlo;
        while x < dhi {
            let mut jumped = false;
            for &(elo, ehi) in &excl_spans[..n_excl] {
                if x >= elo && x <= ehi {
                    x = ehi + 1;
                    jumped = true;
                    break;
                }
            }
            if jumped {
                continue;
            }
            let v = row_out[x];
            if v > next_v && v >= low_peak_val {
                next_v = v;
                next_x = x;
            }
            x += 1;
        }
        if next_v < low_peak_val {
            break;
        }
        cand_x = next_x;
        cand_v = next_v;
    }
}

/// The image region to search: one `[x0, x1)` span per row from `y0`.
/// Rows outside `y0..y0 + spans.len()` and pixels outside a row's span are
/// never touched (treated as zero response).
#[derive(Clone, Debug, Default)]
pub struct Roi {
    pub y0: usize,
    pub spans: Vec<(u32, u32)>,
}

impl Roi {
    pub fn full(width: usize, height: usize) -> Roi {
        Roi { y0: 0, spans: vec![(0, width as u32); height] }
    }

    pub fn y1(&self) -> usize {
        self.y0 + self.spans.len()
    }

    /// Number of pixels inside the region.
    pub fn area(&self) -> usize {
        self.spans.iter().map(|&(a, b)| b.saturating_sub(a) as usize).sum()
    }
}

/// Pixel tolerances scaled from the desktop prototype's 1920-px reference.
#[derive(Clone, Copy, Debug)]
struct Tolerances {
    peak_win: usize,
    max_gap: f32,
    dy_step: f32,
    min_chain: usize,
    min_mass: f32,
    fwhm_scale: f32,
}

impl Tolerances {
    fn for_frame(w: usize, h: usize, p: &LaserParams) -> Self {
        let max_dim = w.max(h);
        let s = (max_dim as f32 / 1920.0).max(0.1);
        if max_dim > HIGH_RES_LASER_OPT_MIN_DIM {
            Self {
                peak_win: ((10.0 * s).round() as usize).max(2),
                max_gap: 28.0 * s,
                dy_step: 10.0 * s,
                // Preserve 2-3 mm stepped ledges & small bosses on > 2048 frames (~21 px vs 31 px)
                min_chain: ((10.0 * s).round() as usize).max(p.min_points),
                min_mass: p.min_mass * s,
                fwhm_scale: s,
            }
        } else {
            Self {
                peak_win: ((10.0 * s).round() as usize).max(2),
                max_gap: 28.0 * s,
                dy_step: 10.0 * s,
                min_chain: ((15.0 * s).round() as usize).max(p.min_points),
                min_mass: p.min_mass * s,
                fwhm_scale: 1.0,
            }
        }
    }
}

/// What the last detection saw, for the HUD.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaserStats {
    /// Highest response in the region (0..255).
    pub peak: u8,
    /// Pixels above the adaptive level.
    pub above_level: u32,
    /// Pixels scored.
    pub area: u32,
    /// True when Vulkan GPU Pass 1 ran for this frame.
    pub gpu_used: bool,
}

/// Execution policy for Vulkan GPU Pass 1 acceleration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuLaserMode {
    /// Use Vulkan GPU Pass 1 automatically when available and `roi.area() >= GPU_MIN_ROI_AREA`.
    #[default]
    Auto,
    /// Always use Vulkan GPU Pass 1 when available (even for tiny ROIs; used in parity tests).
    ForceGpu,
    /// Always run Pass 1 on CPU.
    ForceCpu,
}

/// Tracked-corridor ROI policy for freehand / 3D-Scan-Box laser detection.
///
/// When Vulkan GPU laser is active, 3D Scan Box `ext_roi` is always scanned in full (never clipped
/// down to a narrow previous-frame corridor that blinds stepped box faces), freehand <= 4 MP uses
/// the tracked stripe corridor with a full-frame refresh every 24 frames (`max_tracked_age = 24`)
/// and > 4 MP refreshes every 30 frames (`max_tracked_age = 30`), avoiding wasteful 4-5 Hz blind
/// full-frame CPU Phase 2 rescans during solid tracking while valid `near_edge` stripes still expand
/// to full ROI on the next frame (and true misses rescan immediately).
/// Conservative 12/24-frame corridor tracking without same-frame rescan is used for CPU laser mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CorridorPolicy {
    pub clip_ext_roi_to_corridor: bool,
    pub max_tracked_age: u32,
    pub immediate_rescan_on_near_edge: bool,
}

impl CorridorPolicy {
    pub fn for_frame(width: usize, height: usize, gpu_active: bool) -> Self {
        let high_res = width.saturating_mul(height) > 4_000_000;
        if gpu_active {
            Self {
                clip_ext_roi_to_corridor: false,
                max_tracked_age: if high_res { 30 } else { 24 },
                // Keep valid near-edge stripes and expand to full ROI on the next 60 Hz frame
                // instead of running GPU Pass 1 + CPU Phase 2 twice on the same frame.
                immediate_rescan_on_near_edge: false,
            }
        } else {
            Self {
                clip_ext_roi_to_corridor: true,
                max_tracked_age: if high_res { 24 } else { 12 },
                immediate_rescan_on_near_edge: false,
            }
        }
    }
}

/// Minimum ROI pixel area for automatic GPU dispatch (~1.1% of 1920x1440; small 3D Scan Boxes stay on GPU).
#[cfg(not(target_os = "android"))]
const GPU_MIN_ROI_AREA: usize = 30_000;

const MAX_PEAKS_PER_LINE: usize = 6;
#[cfg(not(target_os = "android"))]
const MAX_SCAN_ATTEMPTS: usize = 8;
#[cfg(not(target_os = "android"))]
static INIT_LASER_RAYON: std::sync::Once = std::sync::Once::new();

/// Exact u64 / u32 -> f32 matching `laser_steger_1d.comp::peak_pos_at` bit-for-bit (0 ULP).
#[inline(always)]
fn pos_from_mom_u64(w_mom: u64, w_mass: u32) -> f32 {
    let m = w_mass as u64;
    let q = (w_mom / m) as u32;
    let rem = (w_mom - (q as u64) * m) as u32;
    (q as f32) + ((rem as f32) / (w_mass as f32))
}

#[derive(Clone, Copy, Debug, Default)]
struct ScanPeak {
    /// Sub-pixel centroid position along the cross-axis (`x` on rows, `y` on columns).
    pos: f32,
    /// Peak response intensity in 16-bit Q8.8 fixed-point (`0..=65280`; divide by `256.0` for `0..=255.0`).
    val: u16,
    /// Measured full-width at half-maximum (`>= 1.0 px`) for multi-scale Steger & glare scoring.
    fwhm: f32,
    /// Summed response mass inside the peak window in `0..255`-per-pixel units.
    mass: f32,
    /// Pre-refined 1D Directional Normal-Steger sub-pixel X coordinate (computed in GPU Submit 1).
    steger_x: f32,
    /// Pre-refined 1D Directional Normal-Steger sub-pixel Y coordinate (computed in GPU Submit 1).
    steger_y: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct LinePeaks {
    count: u8,
    peaks: [ScanPeak; MAX_PEAKS_PER_LINE],
}

impl LinePeaks {
    #[inline(always)]
    fn clear(&mut self) {
        self.count = 0;
    }

    #[inline(always)]
    fn push(&mut self, pk: ScanPeak) {
        let i = self.count as usize;
        if i < MAX_PEAKS_PER_LINE {
            self.peaks[i] = pk;
            self.count = (i + 1) as u8;
        }
    }

    #[inline(always)]
    fn slice(&self) -> &[ScanPeak] {
        &self.peaks[..self.count as usize]
    }
}

#[cfg(not(target_os = "android"))]
#[derive(Default)]
struct Band {
    col_val: Vec<u16>,
    col_row: Vec<u32>,
    col_y_lo: Vec<u32>,
    col_y_hi: Vec<u32>,
    hist: Vec<u32>,
    /// Signed histogram adjustments made by saturated white-core fill during GPU Pass 1.
    hist_delta: Vec<i32>,
    /// One luma row's vertically interpolated chroma, ×4.
    u4: Vec<u16>,
    v4: Vec<u16>,
    /// Per-chroma-column candidate flag (1 if chroma can exceed response floor).
    cand: Vec<u8>,
    /// Scratch for saturated white-core luma restoration within a laser-hue halo.
    sat_fill: Vec<(usize, u8)>,
}

/// Reusable detector: owns the response map and per-band scratch so a frame
/// allocates nothing once warmed up.
#[derive(Default)]
pub struct LaserDetector {
    #[cfg(not(target_os = "android"))]
    resp: Vec<u16>,
    #[cfg(not(target_os = "android"))]
    resp_w: usize,
    #[cfg(not(target_os = "android"))]
    resp_h: usize,
    /// Per-row dirty `[lo, hi)` column span in `resp` from the previous frame,
    /// so we clear only pixels actually written rather than zeroing megabytes of DRAM.
    #[cfg(not(target_os = "android"))]
    row_dirty: Vec<(u32, u32)>,
    /// Reusable coarse 64-bucket horizontal activity bitmask per 16-row strip (1.5 KB at 4080x3060)
    /// used on >3.5 MP frames to skip empty background regions before full-res chroma upsampling.
    #[cfg(not(target_os = "android"))]
    coarse_raw: Vec<u64>,
    #[cfg(not(target_os = "android"))]
    coarse_masks: Vec<u64>,
    row_peaks: Vec<LinePeaks>,
    col_peaks: Vec<LinePeaks>,
    #[cfg(not(target_os = "android"))]
    bands: Vec<Band>,
    col_val: Vec<u16>,
    #[cfg(not(target_os = "android"))]
    col_row: Vec<u32>,
    #[cfg(not(target_os = "android"))]
    col_y_lo: Vec<u32>,
    #[cfg(not(target_os = "android"))]
    col_y_hi: Vec<u32>,
    col_pts: Vec<[f32; 2]>,
    col_ref_pts: Vec<[f32; 2]>,
    row_pts: Vec<[f32; 2]>,
    row_ref_pts: Vec<[f32; 2]>,
    merged_pts: Vec<[f32; 2]>,
    merged_ref_pts: Vec<[f32; 2]>,
    merge_grid: Vec<(u32, u32)>,
    merge_coarse_grid: Vec<(u32, u32)>,
    contour_scratch: ContourScratch,
    /// Dedicated scratch + persistent `BIG`-pinned helper thread used ONLY on high-res
    /// (`> 2048`) GPU frames to overlap `col_peaks` unpack + `colC` contour extraction
    /// directly behind `rowC` (0-ULP bit-exact; `<= 2048` never spawns or touches this).
    col_contour_scratch: ContourScratch,
    hi_res_col_worker: Option<HighResColWorker>,
    gpu: Option<crate::gpu_laser::GpuLaserPass1>,
    gpu_init_attempted: bool,
    gpu_mode: GpuLaserMode,
    gpu_frames: u64,
    gpu_up_sum_ms: f64,
    gpu_disp_sum_ms: f64,
    gpu_s1_wall_sum_ms: f64,
    gpu_stg_wall_sum_ms: f64,
    gpu_stg_hits: u64,
    gpu_hw_ts_samples: u64,
    gpu_fill_hw_sum_ms: f64,
    gpu_p1_hw_sum_ms: f64,
    gpu_rpk_hw_sum_ms: f64,
    gpu_cred_hw_sum_ms: f64,
    gpu_csf_hw_sum_ms: f64,
    gpu_csat_hw_sum_ms: f64,
    gpu_cpk_hw_sum_ms: f64,
    gpu_stg_hw_sum_ms: f64,
    gpu_unpk_sum_ms: f64,
    gpu_rowc_sum_ms: f64,
    gpu_colc_sum_ms: f64,
    gpu_mrg_sum_ms: f64,
    gpu_detect_sum_ms: f64,
    pub stats: LaserStats,
}

impl LaserDetector {
    /// Controls Vulkan GPU Pass 1 dispatch policy (defaults to `GpuLaserMode::Auto`).
    pub fn set_gpu_mode(&mut self, mode: GpuLaserMode) {
        self.gpu_mode = mode;
    }

    /// Returns true when GPU laser mode is enabled (not `ForceCpu`) and a Vulkan GPU context is initialized.
    pub fn is_gpu_active(&self) -> bool {
        self.gpu_mode != GpuLaserMode::ForceCpu && self.gpu.is_some()
    }

    /// Lazily initializes the Vulkan GPU context if GPU mode is enabled, returning true when GPU is ready.
    pub fn ensure_gpu_ready(&mut self) -> bool {
        if self.gpu_mode == GpuLaserMode::ForceCpu {
            return false;
        }
        if !self.gpu_init_attempted {
            self.gpu_init_attempted = true;
            self.gpu = crate::gpu_laser::GpuLaserPass1::try_new();
        }
        self.gpu.is_some()
    }

    /// Name of the active Vulkan GPU device once initialized, if any.
    pub fn gpu_device_name(&self) -> Option<&str> {
        self.gpu.as_ref().map(|g| g.device_name.as_str())
    }
    /// Find the stripe centre-line. Fills `out` with sub-pixel points ordered
    /// along the stripe and returns true, or clears it and returns false when
    /// no stripe is present.
    pub fn detect(&mut self, f: &YuvFrame, roi: &Roi, p: &LaserParams, out: &mut Vec<[f32; 2]>) -> bool {
        out.clear();
        if p.color == LaserColor::Auto {
            let mut red = Vec::new();
            let mut green = Vec::new();
            let r = self.detect_color(f, roi, p, LaserColor::Red, &mut red);
            let red_stats = self.stats;
            let g = self.detect_color(f, roi, p, LaserColor::Green, &mut green);
            if r && (!g || red.len() >= green.len()) {
                self.stats = red_stats;
                *out = red;
                return true;
            }
            if g {
                *out = green;
                return true;
            }
            return false;
        }
        self.detect_color(f, roi, p, p.color, out)
    }

    fn detect_color(
        &mut self,
        f: &YuvFrame,
        roi: &Roi,
        p: &LaserParams,
        color: LaserColor,
        out: &mut Vec<[f32; 2]>,
    ) -> bool {
        let (w, h) = (f.width, f.height);
        let tol = Tolerances::for_frame(w, h, p);
        let y0 = roi.y0.min(h);
        let y1 = roi.y1().min(h);
        self.stats = LaserStats { area: roi.area() as u32, ..Default::default() };
        if y1 <= y0 {
            return false;
        }

        self.row_peaks.resize(h, LinePeaks::default());
        self.col_peaks.resize(w, LinePeaks::default());
        let rows = y1 - y0;
        let n_bands = rows
            .div_ceil(64)
            .clamp(2, 32)
            .min(rows)
            .max(1);
        let band_rows = rows.div_ceil(n_bands);
        let min_sat = p.min_sat as i32;
        let win = tol.peak_win;
        let min_mass = tol.min_mass;
        // Hysteresis continuation floors: allow a strong-seeded contour to continue smoothly
        // across dim black/matte patches without ever letting isolated noise start a chain.
        let low_min_mass = (min_mass * 0.30).max(8.0);
        let low_peak_val_u8 = ((p.thresh as u32 * 55) / 100).max(6).min(255) as u8;
        let low_peak_val: u16 = (low_peak_val_u8 as u16) << 8;
        let min_sep = (win * 2).max(8);
        let min_col_v_without_halo: u16 =
            ((low_min_mass * 256.0) / (2 * win + 1) as f32).floor().clamp(0.0, 65535.0) as u16;
        #[cfg(not(target_os = "android"))]
        let cw = (w / 2).max(1);
        #[cfg(not(target_os = "android"))]
        let ch = (h / 2).max(1);
        let is_red = color != LaserColor::Green;
        // Exact convex chroma fast-reject thresholds (in ×4 units of u4, v4):
        //  - Red:   6*V + U <= 896 guarantees response == 0 for ALL Y in 0..=255 and min_sat >= 0.
        //           6*V + U <= 902 guarantees response <= 4 < 6 (lossless for hysteresis floor >= 6).
        //  - Green: V >= 128 && 2*V + U >= 384 guarantees response == 0 for ALL Y and min_sat >= 0.
        //           V >= 126 && 2*V + U >= 380 guarantees response <= 4 < 6 (lossless for hysteresis >= 6).
        let red_cut4: u16 = if p.thresh >= 12 {
            902 * 4
        } else {
            896 * 4
        };
        let (grn_v_cut4, grn_s_cut4): (u16, u16) = if p.thresh >= 12 {
            (126 * 4, 380 * 4)
        } else {
            (128 * 4, 384 * 4)
        };
        let hi_scale = (w.max(h) as f32 / 1920.0).max(1.0);
        // Half-width budget for O(N) continuous saturated white-hot laser core restoration
        // (up to 2*halo_r = 88 px wide at 12 MP, capped so 2*(2*halo_r + win) + 1 <= 256 for fm[8]).
        let halo_r = (win * 2 + 2)
            .clamp(8, (22.0 * hi_scale).round() as usize)
            .min(126usize.saturating_sub(win) / 2);
        let halo_min_u8 = p.thresh.max(24);
        let halo_min: u16 = (halo_min_u8 as u16) << 8;
        let strong_thresh_q8: u16 = (p.thresh as u16) << 8;
        let max_plat_r = (halo_r * 2 + 4).max(20);

        let t_detect0 = std::time::Instant::now();
        // ── Full-GPU Vulkan Pipeline (Stage 1: pass1 + row_peaks + col_reduce;
        //    optional Stage 2A: col_peaks + col_sat_apply; Stage 2B: 1D Normal-Steger) ──
        // Zero CPU pixel/scanline/Hessian loops, zero 2.76 MB response readback, and zero Rayon
        // `es-laser` threads woken when GPU compute is active.
        // On Android, GPU laser extraction is strictly mandatory (no silent CPU fallback).
        let try_gpu = match self.gpu_mode {
            GpuLaserMode::ForceCpu => {
                #[cfg(target_os = "android")]
                {
                    log::error!(
                        "GpuLaserFull: ForceCpu rejected on Android ({}x{}, roi={}px) — CPU fallback disabled",
                        w,
                        h,
                        roi.area()
                    );
                    out.clear();
                    self.stats.gpu_used = false;
                    return false;
                }
                #[cfg(not(target_os = "android"))]
                {
                    false
                }
            }
            GpuLaserMode::ForceGpu => true,
            GpuLaserMode::Auto => {
                #[cfg(target_os = "android")]
                {
                    true
                }
                #[cfg(not(target_os = "android"))]
                {
                    roi.area() >= GPU_MIN_ROI_AREA
                }
            }
        };
        if try_gpu && !self.gpu_init_attempted {
            self.gpu_init_attempted = true;
            self.gpu = crate::gpu_laser::GpuLaserPass1::try_new();
            #[cfg(target_os = "android")]
            if self.gpu.is_none() {
                log::error!("GpuLaserFull: Vulkan GpuLaserPass1::try_new() FAILED — CPU fallback disabled");
            }
        }
        let mut gpu_fail_reason: &'static str = "gpu_unavailable";
        if try_gpu {
            if let Some(gpu) = self.gpu.as_mut() {
                'gpu_full: {
                    let base_sigma = (1.25 * (w.max(h) as f32 / 1280.0).sqrt())
                        .clamp(1.0, 2.6 * hi_scale.sqrt());
                    let sc = hi_scale.clamp(1.0, 2.5);
                    let (steger_kernels, fw_fine, fw_mid, fw_sat, curv_scale) =
                        build_steger_params(base_sigma, hi_scale);
                    let mut gpu_kernels = [crate::gpu_laser::GpuStegerKernel::default(); 3];
                    for (dst, src) in gpu_kernels.iter_mut().zip(steger_kernels.iter()) {
                        dst.rad = src.rad as u32;
                        dst.klen = src.klen as u32;
                        dst.g1[..MAX_STEGER_KLEN].copy_from_slice(&src.g1);
                        dst.g2[..MAX_STEGER_KLEN].copy_from_slice(&src.g2);
                    }
                    let steger_uniforms = crate::gpu_laser::GpuStegerUniforms {
                        w: w as u32,
                        h: h as u32,
                        y0: y0 as u32,
                        rows: rows as u32,
                        resp_stride_u32: 0,
                        col_peaks_off_u32: 0,
                        fw_fine,
                        fw_mid,
                        fw_sat,
                        curv_scale,
                        max_step: 6.0 * sc,
                        pad1: 0,
                        kernels: gpu_kernels,
                    };

                    let Some(s1_out) = gpu.run_stage1(
                        f,
                        roi,
                        y0,
                        y1,
                        is_red,
                        min_sat,
                        red_cut4,
                        grn_v_cut4,
                        grn_s_cut4,
                        n_bands,
                        band_rows,
                        win,
                        halo_r,
                        halo_min,
                        max_plat_r,
                        low_peak_val,
                        low_min_mass,
                        min_sep,
                        strong_thresh_q8,
                        min_col_v_without_halo,
                        p.thresh,
                        p.frac,
                        p.min_points,
                        &steger_uniforms,
                    ) else {
                        gpu_fail_reason = "run_stage1";
                        break 'gpu_full;
                    };

                    let hist = *s1_out.hist;
                    let up_ms = s1_out.upload_ms;
                    let readback_cached = s1_out.readback_cached;
                    let readback_coherent = s1_out.readback_coherent;
                    let roi_x0 = s1_out.roi_x0;
                    let roi_x1 = s1_out.roi_x1;
                    let col_sat_count = s1_out.col_sat_count;

                    let peak = (1..256).rev().find(|&i| hist[i] > 0).unwrap_or(0);
                    self.stats.gpu_used = true;
                    self.stats.peak = peak as u8;
                    if (peak as f32) < (p.thresh as f32).max(1.0) {
                        self.record_gpu_timing(w, h, roi.area(), up_ms, t_detect0.elapsed().as_secs_f64() * 1000.0, 0.0, 0.0, 0.0, 0.0, readback_cached, readback_coherent);
                        return false;
                    }
                    let level = (p.thresh as f32).max(p.frac * peak as f32);
                    let above: u32 = hist[(level.floor() as usize + 1).min(256)..].iter().sum();
                    self.stats.above_level = above;
                    if (above as usize) < p.min_points {
                        self.record_gpu_timing(w, h, roi.area(), up_ms, t_detect0.elapsed().as_secs_f64() * 1000.0, 0.0, 0.0, 0.0, 0.0, readback_cached, readback_coherent);
                        return false;
                    }

                    let t_unpk0 = std::time::Instant::now();
                    unpack_gpu_peaks_slice(
                        s1_out.row_peaks_u32,
                        s1_out.row_steger_xy,
                        &mut self.row_peaks[y0..y1],
                    );

                    let strong_val_floor = (((level.ceil() as u8).max(p.thresh).max(1)) as u16) << 8;
                    let strong_floor_u8 = (strong_val_floor >> 8) as u8;
                    let stride = crate::gpu_laser::PEAKS_STRIDE_U32;
                    let col_peaks_u32 = s1_out.col_peaks_u32;
                    self.col_val.clear();
                    self.col_val.resize(w, 0);
                    let mut active_col_count = 0usize;
                    let mut post_strong_cols = 0usize;
                    for x in roi_x0..roi_x1 {
                        let hdr = col_peaks_u32[x * stride];
                        let pre_v = ((hdr >> 8) & 0xFFFF) as u16;
                        self.col_val[x] = pre_v;
                        if pre_v >= low_peak_val && (pre_v >= halo_min || pre_v > min_col_v_without_halo) {
                            active_col_count += 1;
                            if ((hdr >> 24) as u8) >= strong_floor_u8 {
                                post_strong_cols += 1;
                            }
                        }
                    }
                    let mut unpk_ms = t_unpk0.elapsed().as_secs_f64() * 1000.0;

                    let row_bounds = AxisBounds {
                        lo: 0,
                        hi: y1 - y0,
                        lo_cropped: y0 >= 16,
                        hi_cropped: y1 + 16 <= h,
                    };
                    let use_high_res_fast = w.max(h) > HIGH_RES_LASER_OPT_MIN_DIM;
                    let min_strong_cols = (tol.min_chain / 3).max(5).min(tol.min_chain);
                    let can_speculate_col = use_high_res_fast
                        && active_col_count >= tol.min_chain
                        && col_sat_count <= crate::gpu_laser::COL_SAT_CAP as u32
                        && post_strong_cols >= min_strong_cols;

                    // On high-res (`> 2048`) frames, overlap `col_peaks` unpack + column contour
                    // extraction on 1 persistent non-PRIME `BIG` helper thread while `rowC` runs
                    // on `es-proc`. If `should_skip_col_pass` later returns true, we simply clear
                    // `self.col_pts` for 100% 0-ULP bit-exact parity.
                    if can_speculate_col {
                        let col_bounds = AxisBounds::from_roi_cols(roi, y1 - y0, w);
                        let worker = self.hi_res_col_worker.get_or_insert_with(HighResColWorker::new);
                        // SAFETY: all referenced slices/vecs remain exclusively borrowed until
                        // `worker.finish()` returns immediately after `rowC` below.
                        unsafe {
                            worker.start(HiResColJob {
                                col_peaks_u32_ptr: col_peaks_u32.as_ptr(),
                                col_peaks_u32_len: col_peaks_u32.len(),
                                col_steger_ptr: s1_out.col_steger_xy.as_ptr(),
                                col_steger_len: s1_out.col_steger_xy.len(),
                                col_peaks_ptr: self.col_peaks.as_mut_ptr(),
                                w,
                                roi_x0,
                                roi_x1,
                                col_bounds,
                                tol,
                                params: *p,
                                strong_val_floor,
                                scratch_ptr: &mut self.col_contour_scratch as *mut ContourScratch,
                                out_pts_ptr: &mut self.col_pts as *mut Vec<[f32; 2]>,
                                out_ref_ptr: &mut self.col_ref_pts as *mut Vec<[f32; 2]>,
                            });
                        }
                    }

                    let t_rowc0 = std::time::Instant::now();
                    let row_score = extract_adaptive_contour(
                        &self.row_peaks[y0..y1],
                        y0,
                        true,
                        row_bounds,
                        &tol,
                        p,
                        strong_val_floor,
                        use_high_res_fast,
                        &mut self.contour_scratch,
                        &mut self.row_pts,
                        &mut self.row_ref_pts,
                    );
                    let rowc_ms = t_rowc0.elapsed().as_secs_f64() * 1000.0;
                    let b = row_score > 0.0;

                    let mut colc_ms = 0.0f64;
                    let spec_col_score = if can_speculate_col {
                        let t_wait0 = std::time::Instant::now();
                        let s = self.hi_res_col_worker.as_mut().unwrap().finish();
                        colc_ms = t_wait0.elapsed().as_secs_f64() * 1000.0;
                        s
                    } else {
                        0.0
                    };

                    let skip_col_pass = should_skip_col_pass(
                        b,
                        &self.row_pts,
                        &self.col_val,
                        w,
                        p.min_points,
                        max_plat_r,
                        low_peak_val,
                        halo_min,
                        min_col_v_without_halo,
                        strong_val_floor,
                        tol.min_chain,
                        use_high_res_fast,
                    );

                    let col_score = 'gpu_col_pass: {
                        if skip_col_pass || active_col_count < tol.min_chain {
                            self.col_pts.clear();
                            self.col_ref_pts.clear();
                            break 'gpu_col_pass 0.0;
                        }
                        if col_sat_count > crate::gpu_laser::COL_SAT_CAP as u32 {
                            gpu_fail_reason = "col_sat_overflow";
                            self.stats.gpu_used = false;
                            break 'gpu_full;
                        }
                        if post_strong_cols < min_strong_cols {
                            self.col_pts.clear();
                            self.col_ref_pts.clear();
                            break 'gpu_col_pass 0.0;
                        }
                        if can_speculate_col {
                            break 'gpu_col_pass spec_col_score;
                        }
                        let t_cunpk0 = std::time::Instant::now();
                        for lp in &mut self.col_peaks[0..roi_x0] {
                            lp.clear();
                        }
                        if roi_x0 < roi_x1 {
                            unpack_gpu_peaks_slice(
                                &col_peaks_u32[roi_x0 * stride..roi_x1 * stride],
                                &s1_out.col_steger_xy[roi_x0 * MAX_PEAKS_PER_LINE..roi_x1 * MAX_PEAKS_PER_LINE],
                                &mut self.col_peaks[roi_x0..roi_x1],
                            );
                        }
                        for lp in &mut self.col_peaks[roi_x1..w] {
                            lp.clear();
                        }
                        unpk_ms += t_cunpk0.elapsed().as_secs_f64() * 1000.0;
                        let col_bounds = AxisBounds::from_roi_cols(roi, y1 - y0, w);
                        let t_colc0 = std::time::Instant::now();
                        let score = extract_adaptive_contour(
                            &self.col_peaks[0..w],
                            0,
                            false,
                            col_bounds,
                            &tol,
                            p,
                            strong_val_floor,
                            use_high_res_fast,
                            &mut self.contour_scratch,
                            &mut self.col_pts,
                            &mut self.col_ref_pts,
                        );
                        colc_ms = t_colc0.elapsed().as_secs_f64() * 1000.0;
                        score
                    };

                    let merge_scale = (w.max(h) as f32 / 960.0).max(0.6);
                    let min_merge_run = (tol.min_chain / 2).max(6);
                    let a = col_score > 0.0;
                    let t_mrg0 = std::time::Instant::now();
                    match (a, b) {
                        (false, false) => {
                            self.record_gpu_timing(w, h, roi.area(), up_ms, t_detect0.elapsed().as_secs_f64() * 1000.0, unpk_ms, rowc_ms, colc_ms, 0.0, readback_cached, readback_coherent);
                            return false;
                        }
                        (true, false) => {
                            merge_dual_axis_contours(
                                &self.col_pts,
                                &self.col_ref_pts,
                                &[],
                                &[],
                                false,
                                min_merge_run,
                                tol.max_gap,
                                merge_scale,
                                use_high_res_fast,
                                &mut self.merge_grid,
                                &mut self.merge_coarse_grid,
                                &mut self.merged_pts,
                                &mut self.merged_ref_pts,
                            );
                        }
                        (false, true) => {
                            merge_dual_axis_contours(
                                &self.row_pts,
                                &self.row_ref_pts,
                                &[],
                                &[],
                                true,
                                min_merge_run,
                                tol.max_gap,
                                merge_scale,
                                use_high_res_fast,
                                &mut self.merge_grid,
                                &mut self.merge_coarse_grid,
                                &mut self.merged_pts,
                                &mut self.merged_ref_pts,
                            );
                        }
                        (true, true) if col_score >= row_score => {
                            merge_dual_axis_contours(
                                &self.col_pts,
                                &self.col_ref_pts,
                                &self.row_pts,
                                &self.row_ref_pts,
                                false,
                                min_merge_run,
                                tol.max_gap,
                                merge_scale,
                                use_high_res_fast,
                                &mut self.merge_grid,
                                &mut self.merge_coarse_grid,
                                &mut self.merged_pts,
                                &mut self.merged_ref_pts,
                            );
                        }
                        (true, true) => {
                            merge_dual_axis_contours(
                                &self.row_pts,
                                &self.row_ref_pts,
                                &self.col_pts,
                                &self.col_ref_pts,
                                true,
                                min_merge_run,
                                tol.max_gap,
                                merge_scale,
                                use_high_res_fast,
                                &mut self.merge_grid,
                                &mut self.merge_coarse_grid,
                                &mut self.merged_pts,
                                &mut self.merged_ref_pts,
                            );
                        }
                    }
                    let mrg_ms = t_mrg0.elapsed().as_secs_f64() * 1000.0;
                    if self.merged_pts.len() < p.min_points {
                        self.record_gpu_timing(w, h, roi.area(), up_ms, t_detect0.elapsed().as_secs_f64() * 1000.0, unpk_ms, rowc_ms, colc_ms, mrg_ms, readback_cached, readback_coherent);
                        return false;
                    }
                    let step = if p.max_points > 0 && self.merged_pts.len() > p.max_points {
                        self.merged_pts.len() / p.max_points + 1
                    } else {
                        1
                    };
                    out.clear();
                    for &pt in self.merged_ref_pts.iter().step_by(step) {
                        out.push(pt);
                    }
                    self.record_gpu_timing(w, h, roi.area(), up_ms, t_detect0.elapsed().as_secs_f64() * 1000.0, unpk_ms, rowc_ms, colc_ms, mrg_ms, readback_cached, readback_coherent);
                    return true;
                }
            }
        }

        #[cfg(target_os = "android")]
        {
            log::error!(
                "GpuLaserFull FAILED at '{}' ({}x{}, roi={}px) — CPU fallback disabled on Android",
                gpu_fail_reason,
                w,
                h,
                roi.area()
            );
            out.clear();
            self.stats.gpu_used = false;
            return false;
        }

        #[cfg(not(target_os = "android"))]
        {
        let _ = gpu_fail_reason;
        // ── Host-only CPU path (used exclusively by non-Android unit tests) ──
        INIT_LASER_RAYON.call_once(|| {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .thread_name(|i| format!("es-laser-{i}"))
                .build_global();
        });
        if self.resp_w != w || self.resp_h != h {
            self.resp.clear();
            self.resp.resize(w * h, 0);
            self.row_dirty.clear();
            self.row_dirty.resize(h, (0, 0));
            self.resp_w = w;
            self.resp_h = h;
        } else {
            // Clear any dirty spans left outside the current ROI from a previous frame.
            for y in (0..y0).chain(y1..h) {
                let (lo, hi) = self.row_dirty[y];
                if lo < hi {
                    self.resp[y * w + lo as usize..y * w + hi as usize].fill(0);
                    self.row_dirty[y] = (0, 0);
                }
            }
        }
        if self.bands.len() < n_bands {
            self.bands.resize_with(n_bands, Band::default);
        }
        let mut hist = [0u32; 256];
        {
        // ── coarse-to-fine 4K chroma pre-filter (>3.5 MP): lossless criss-cross chroma probe ──
        // On 4000x3000 / 4080x3060 frames, probes every 4th chroma row across all columns
        // (catches any 1-px vertical/diagonal stripe >= 8 px tall) and every 4th chroma column
        // across all rows (catches any 1-px horizontal/diagonal stripe >= 8 px wide) using the
        // exact convex chroma inequality, producing a 64-bucket bitmask per 16-row strip (1.5 KB).
        let use_coarse = roi.area() >= 150_000 && w >= 1920;
        let bucket_w = w.div_ceil(64).max(1);
        let n_strips = h.div_ceil(16);
        let mut coarse_any = true;
        if use_coarse {
            self.coarse_raw.clear();
            self.coarse_raw.resize(n_strips, 0);
            self.coarse_masks.clear();
            self.coarse_masks.resize(n_strips, 0);
            let red_cut1: u16 = red_cut4 >> 2;
            let grn_v_cut1: u16 = grn_v_cut4 >> 2;
            let grn_s_cut1: u16 = grn_s_cut4 >> 2;
            let ps = f.uv_pixel_stride;
            let s0 = y0 >> 4;
            let s1 = ((y1 - 1) >> 4).min(n_strips - 1);
            let strip_chunk = (s1 - s0 + 1).div_ceil(n_bands).max(1);
            self.coarse_raw[s0..=s1]
                .par_chunks_mut(strip_chunk)
                .enumerate()
                .for_each(|(bi, out_chunk)| {
                    let sb0 = s0 + bi * strip_chunk;
                    for (si, out_m) in out_chunk.iter_mut().enumerate() {
                        let strip = sb0 + si;
                        let ly_start = (strip << 4).max(y0);
                        let ly_end = ((strip + 1) << 4).min(y1);
                        if ly_end <= ly_start {
                            continue;
                        }
                        let cy_start = (ly_start >> 1).min(ch - 1);
                        let cy_end = ((ly_end - 1) >> 1).min(ch - 1);
                        let mut m = 0u64;
                        for cy in cy_start..=cy_end {
                            let y_even = (cy << 1).max(ly_start);
                            let y_odd = ((cy << 1) + 1).min(ly_end - 1);
                            let (a0, a1) = roi.spans[y_even - roi.y0];
                            let (b0, b1) = roi.spans[y_odd - roi.y0];
                            let rx0 = (a0.min(b0) as usize).min(w);
                            let rx1 = (a1.max(b1) as usize).min(w);
                            if rx1 <= rx0 {
                                continue;
                            }
                            let cx0 = (rx0 >> 1).min(cw - 1);
                            let cx1 = ((rx1 - 1) >> 1).min(cw - 1);
                            let row_off = cy * f.uv_stride;
                            let u_row = &f.u[row_off..=row_off + cx1 * ps];
                            let v_row = &f.v[row_off..=row_off + cx1 * ps];
                            let y_row0 = &f.y[y_even * f.y_stride..y_even * f.y_stride + w];
                            let y_row1 = &f.y[y_odd * f.y_stride..y_odd * f.y_stride + w];
                            let step = if (cy & 3) == 0 { 1usize } else { 4usize };
                            let mut cx = cx0;
                            if is_red {
                                if ps == 2 {
                                    while cx <= cx1 {
                                        let o = cx << 1;
                                        let uu = u_row[o] as u16;
                                        let vv = v_row[o] as u16;
                                        if 6 * vv + uu > red_cut1 {
                                            let cb = uu as i32 - 128;
                                            let cr = vv as i32 - 128;
                                            let skip_warm = if 2907 * cr + 4058 * cb <= -5_120
                                                && 183 * cr + 542 * cb <= -1_024
                                            {
                                                let y_clamp = (((-454 * cb + 255) >> 8) + 2).clamp(1, 254) as u8;
                                                let lx0 = cx << 1;
                                                let lx1 = (lx0 + 1).min(w - 1);
                                                y_row0[lx0] >= y_clamp
                                                    && y_row0[lx1] >= y_clamp
                                                    && y_row1[lx0] >= y_clamp
                                                    && y_row1[lx1] >= y_clamp
                                            } else {
                                                false
                                            };
                                            if !skip_warm {
                                                let b = ((cx << 1) / bucket_w).min(63);
                                                m |= 1u64 << b;
                                            }
                                        }
                                        cx += step;
                                    }
                                } else {
                                    while cx <= cx1 {
                                        let o = cx * ps;
                                        let uu = u_row[o] as u16;
                                        let vv = v_row[o] as u16;
                                        if 6 * vv + uu > red_cut1 {
                                            let cb = uu as i32 - 128;
                                            let cr = vv as i32 - 128;
                                            let skip_warm = if 2907 * cr + 4058 * cb <= -5_120
                                                && 183 * cr + 542 * cb <= -1_024
                                            {
                                                let y_clamp = (((-454 * cb + 255) >> 8) + 2).clamp(1, 254) as u8;
                                                let lx0 = cx << 1;
                                                let lx1 = (lx0 + 1).min(w - 1);
                                                y_row0[lx0] >= y_clamp
                                                    && y_row0[lx1] >= y_clamp
                                                    && y_row1[lx0] >= y_clamp
                                                    && y_row1[lx1] >= y_clamp
                                            } else {
                                                false
                                            };
                                            if !skip_warm {
                                                let b = ((cx << 1) / bucket_w).min(63);
                                                m |= 1u64 << b;
                                            }
                                        }
                                        cx += step;
                                    }
                                }
                            } else if ps == 2 {
                                while cx <= cx1 {
                                    let o = cx << 1;
                                    let vv = v_row[o] as u16;
                                    let uu = u_row[o] as u16;
                                    if vv < grn_v_cut1 || 2 * vv + uu < grn_s_cut1 {
                                        let b = ((cx << 1) / bucket_w).min(63);
                                        m |= 1u64 << b;
                                    }
                                    cx += step;
                                }
                            } else {
                                while cx <= cx1 {
                                    let o = cx * ps;
                                    let vv = v_row[o] as u16;
                                    let uu = u_row[o] as u16;
                                    if vv < grn_v_cut1 || 2 * vv + uu < grn_s_cut1 {
                                        let b = ((cx << 1) / bucket_w).min(63);
                                        m |= 1u64 << b;
                                    }
                                    cx += step;
                                }
                            }
                        }
                        *out_m = m;
                    }
                });
            let pad_b = ((halo_r * 2 + win + 4).div_ceil(bucket_w)).clamp(1, 5);
            let pad_s = (halo_r * 2 + 8).div_ceil(16).clamp(1, 8);
            let mut any_bits = 0u64;
            for s in s0..=s1 {
                let raw = self.coarse_raw[s];
                if raw == 0 {
                    continue;
                }
                let mut dil = raw;
                for d in 1..=pad_b {
                    dil |= (raw << d) | (raw >> d);
                }
                any_bits |= dil;
                let lo = s.saturating_sub(pad_s);
                let hi = (s + pad_s).min(n_strips - 1);
                for ds in lo..=hi {
                    self.coarse_masks[ds] |= dil;
                }
            }
            coarse_any = any_bits != 0;
        }
        if !coarse_any {
            // Still clear any leftover dirty spans inside y0..y1 so resp stays clean.
            for y in y0..y1 {
                let (lo, hi) = self.row_dirty[y];
                if lo < hi {
                    self.resp[y * w + lo as usize..y * w + hi as usize].fill(0);
                    self.row_dirty[y] = (0, 0);
                }
            }
            return false;
        }
        let coarse_masks_ref: &[u64] = if use_coarse { &self.coarse_masks } else { &[] };

        // ── pass 1 (parallel by row bands): response map, per-band column
        //    peaks + vertical spans, histogram, and Top-3 row-axis peaks + FWHM. ──
        self.resp[y0 * w..y1 * w]
            .par_chunks_mut(band_rows * w)
            .zip(self.row_dirty[y0..y1].par_chunks_mut(band_rows))
            .zip(self.row_peaks[y0..y1].par_chunks_mut(band_rows))
            .zip(self.bands[..n_bands].par_iter_mut())
            .enumerate()
            .for_each(|(bi, (((resp_band, dirty_band), peaks_band), band))| {
                band.col_val.clear();
                band.col_val.resize(w, 0);
                band.col_row.clear();
                band.col_row.resize(w, 0);
                band.col_y_lo.clear();
                band.col_y_lo.resize(w, h as u32);
                band.col_y_hi.clear();
                band.col_y_hi.resize(w, 0);
                band.hist.clear();
                band.hist.resize(256, 0);
                band.u4.resize(cw, 0);
                band.v4.resize(cw, 0);
                band.cand.resize(cw, 0);
                let by0 = y0 + bi * band_rows;
                let ps = f.uv_pixel_stride;
                for (ri, ((row_out, dirty), line_peaks)) in resp_band
                    .chunks_mut(w)
                    .zip(dirty_band.iter_mut())
                    .zip(peaks_band.iter_mut())
                    .enumerate()
                {
                    let y = by0 + ri;
                    let yu = y as u32;
                    let (sx0, sx1) = roi.spans[y - roi.y0];
                    let (sx0, sx1) = ((sx0 as usize).min(w), (sx1 as usize).min(w));
                    let (prev_lo, prev_hi) = *dirty;
                    if prev_lo < prev_hi {
                        row_out[prev_lo as usize..prev_hi as usize].fill(0);
                        *dirty = (0, 0);
                    }
                    line_peaks.clear();
                    if sx1 <= sx0 {
                        continue;
                    }
                    let row_coarse_mask = if use_coarse {
                        let m = coarse_masks_ref[y >> 4];
                        if m == 0 {
                            continue;
                        }
                        m
                    } else {
                        u64::MAX
                    };
                    // vertical half of the triangle filter: 3/4 own chroma row,
                    // 1/4 the neighbour on this luma row's side
                    let cy = (y >> 1).min(ch - 1);
                    let cyn = if y & 1 == 0 { cy.saturating_sub(1) } else { (cy + 1).min(ch - 1) };
                    let (r0, r1) = (cy * f.uv_stride, cyn * f.uv_stride);
                    let y_row = &f.y[y * f.y_stride..y * f.y_stride + w];
                    let (mut best, mut best_x) = (0u16, 0usize);
                    let mut dirty_lo = w as u32;
                    let mut dirty_hi = 0u32;

                    // Process either the whole row span [sx0..sx1) (<=3.5 MP) or only active
                    // 64-bucket runs from the coarse 4K chroma pre-filter.
                    let mut rem_mask = row_coarse_mask;
                    while rem_mask != 0 {
                        let (run_sx0, run_sx1) = if use_coarse {
                            let b0 = rem_mask.trailing_zeros() as usize;
                            let shifted = rem_mask >> b0;
                            let run_bits = (!shifted).trailing_zeros() as usize;
                            let b1 = (b0 + run_bits).min(64);
                            if b1 >= 64 {
                                rem_mask = 0;
                            } else {
                                rem_mask &= !0u64 << b1;
                            }
                            let rx0 = (b0 * bucket_w).max(sx0);
                            let rx1 = (b1 * bucket_w).min(sx1);
                            if rx1 <= rx0 {
                                continue;
                            }
                            (rx0, rx1)
                        } else {
                            rem_mask = 0;
                            (sx0, sx1)
                        };
                        let c0 = (run_sx0 >> 1).min(cw - 1).saturating_sub(1);
                        let c1 = (((run_sx1 - 1) >> 1) + 1).min(cw - 1);
                        let mut row_has_cand = false;
                        let u_r0 = &f.u[r0..=r0 + c1 * ps];
                        let u_r1 = &f.u[r1..=r1 + c1 * ps];
                        let v_r0 = &f.v[r0..=r0 + c1 * ps];
                        let v_r1 = &f.v[r1..=r1 + c1 * ps];
                        if is_red {
                            if ps == 2 {
                                for cx in c0..=c1 {
                                    let o = cx << 1;
                                    let u4 = 3 * u_r0[o] as u16 + u_r1[o] as u16;
                                    let v4 = 3 * v_r0[o] as u16 + v_r1[o] as u16;
                                    band.u4[cx] = u4;
                                    band.v4[cx] = v4;
                                    if 6 * v4 + u4 <= red_cut4 {
                                        band.cand[cx] = 0;
                                    } else {
                                        let cb4 = u4 as i32 - 512;
                                        let cr4 = v4 as i32 - 512;
                                        if 2907 * cr4 + 4058 * cb4 <= -20_480
                                            && 183 * cr4 + 542 * cb4 <= -4_096
                                        {
                                            // Warm orange/wood/yellow convex half-space: response is
                                            // mathematically 0 whenever B is unclamped (Y >= y_clamp).
                                            let y_clamp = (((-454 * cb4 + 1023) >> 10) + 2).clamp(1, 254) as u8;
                                            band.cand[cx] = y_clamp;
                                        } else {
                                            band.cand[cx] = 255;
                                        }
                                        row_has_cand = true;
                                    }
                                }
                            } else if ps == 1 {
                                for cx in c0..=c1 {
                                    let u4 = 3 * u_r0[cx] as u16 + u_r1[cx] as u16;
                                    let v4 = 3 * v_r0[cx] as u16 + v_r1[cx] as u16;
                                    band.u4[cx] = u4;
                                    band.v4[cx] = v4;
                                    if 6 * v4 + u4 <= red_cut4 {
                                        band.cand[cx] = 0;
                                    } else {
                                        let cb4 = u4 as i32 - 512;
                                        let cr4 = v4 as i32 - 512;
                                        if 2907 * cr4 + 4058 * cb4 <= -20_480
                                            && 183 * cr4 + 542 * cb4 <= -4_096
                                        {
                                            let y_clamp = (((-454 * cb4 + 1023) >> 10) + 2).clamp(1, 254) as u8;
                                            band.cand[cx] = y_clamp;
                                        } else {
                                            band.cand[cx] = 255;
                                        }
                                        row_has_cand = true;
                                    }
                                }
                            } else {
                                for cx in c0..=c1 {
                                    let o = cx * ps;
                                    let u4 = 3 * u_r0[o] as u16 + u_r1[o] as u16;
                                    let v4 = 3 * v_r0[o] as u16 + v_r1[o] as u16;
                                    band.u4[cx] = u4;
                                    band.v4[cx] = v4;
                                    if 6 * v4 + u4 <= red_cut4 {
                                        band.cand[cx] = 0;
                                    } else {
                                        let cb4 = u4 as i32 - 512;
                                        let cr4 = v4 as i32 - 512;
                                        if 2907 * cr4 + 4058 * cb4 <= -20_480
                                            && 183 * cr4 + 542 * cb4 <= -4_096
                                        {
                                            let y_clamp = (((-454 * cb4 + 1023) >> 10) + 2).clamp(1, 254) as u8;
                                            band.cand[cx] = y_clamp;
                                        } else {
                                            band.cand[cx] = 255;
                                        }
                                        row_has_cand = true;
                                    }
                                }
                            }
                        } else if ps == 2 {
                            for cx in c0..=c1 {
                                let o = cx << 1;
                                let u4 = 3 * u_r0[o] as u16 + u_r1[o] as u16;
                                let v4 = 3 * v_r0[o] as u16 + v_r1[o] as u16;
                                band.u4[cx] = u4;
                                band.v4[cx] = v4;
                                let ok = v4 < grn_v_cut4 || 2 * v4 + u4 < grn_s_cut4;
                                band.cand[cx] = if ok { 255 } else { 0 };
                                row_has_cand |= ok;
                            }
                        } else {
                            for cx in c0..=c1 {
                                let o = cx * ps;
                                let u4 = 3 * u_r0[o] as u16 + u_r1[o] as u16;
                                let v4 = 3 * v_r0[o] as u16 + v_r1[o] as u16;
                                band.u4[cx] = u4;
                                band.v4[cx] = v4;
                                let ok = v4 < grn_v_cut4 || 2 * v4 + u4 < grn_s_cut4;
                                band.cand[cx] = if ok { 255 } else { 0 };
                                row_has_cand |= ok;
                            }
                        }
                        if !row_has_cand {
                            continue;
                        }
                        let cx_start = (run_sx0 >> 1).min(cw - 1);
                        let cx_end = ((run_sx1 - 1) >> 1).min(cw - 1);
                        for cx in cx_start..=cx_end {
                            let c_cur = band.cand[cx];
                            let cx_l = cx.saturating_sub(1);
                            let cx_r = (cx + 1).min(cw - 1);
                            let c_l = band.cand[cx_l];
                            let c_r = band.cand[cx_r];
                            if (c_cur | c_l | c_r) == 0 {
                                continue;
                            }
                            let x0 = cx << 1;
                            if x0 >= run_sx0 && x0 < run_sx1 && (c_cur | c_l) != 0 {
                                let yv_u8 = y_row[x0];
                                if c_cur > 0 && c_cur < 255 && c_l > 0 && c_l < 255 && yv_u8 >= c_cur.max(c_l) {
                                    // Both chroma neighbours lie in the warm-orange/wood convex
                                    // half-space and B is unclamped -> response is guaranteed 0.
                                } else {
                                    let u16 = 3 * band.u4[cx] as i32 + band.u4[cx_l] as i32;
                                    let v16 = 3 * band.v4[cx] as i32 + band.v4[cx_l] as i32;
                                    let (ar, ag, ab) = chroma_offsets_16_q8(u16, v16);
                                    let yv = (yv_u8 as i32) << 8;
                                    let v = response_q8(
                                        (yv + ar).clamp(0, 65280),
                                        (yv + ag).clamp(0, 65280),
                                        (yv + ab).clamp(0, 65280),
                                        color,
                                        min_sat,
                                    );
                                    if v != 0 {
                                        row_out[x0] = v;
                                        let xu = x0 as u32;
                                        if xu < dirty_lo { dirty_lo = xu; }
                                        if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                        band.hist[(v >> 8) as usize] += 1;
                                        if v > best {
                                            best = v;
                                            best_x = x0;
                                        }
                                        if yu < band.col_y_lo[x0] { band.col_y_lo[x0] = yu; }
                                        if yu + 1 > band.col_y_hi[x0] { band.col_y_hi[x0] = yu + 1; }
                                        if v > band.col_val[x0] {
                                            band.col_val[x0] = v;
                                            band.col_row[x0] = yu;
                                        }
                                    }
                                }
                            }
                            let x1 = x0 + 1;
                            if x1 >= run_sx0 && x1 < run_sx1 && (c_cur | c_r) != 0 {
                                let yv_u8 = y_row[x1];
                                if c_cur > 0 && c_cur < 255 && c_r > 0 && c_r < 255 && yv_u8 >= c_cur.max(c_r) {
                                    // Both chroma neighbours lie in the warm-orange/wood convex
                                    // half-space and B is unclamped -> response is guaranteed 0.
                                } else {
                                    let u16 = 3 * band.u4[cx] as i32 + band.u4[cx_r] as i32;
                                    let v16 = 3 * band.v4[cx] as i32 + band.v4[cx_r] as i32;
                                    let (ar, ag, ab) = chroma_offsets_16_q8(u16, v16);
                                    let yv = (yv_u8 as i32) << 8;
                                    let v = response_q8(
                                        (yv + ar).clamp(0, 65280),
                                        (yv + ag).clamp(0, 65280),
                                        (yv + ab).clamp(0, 65280),
                                        color,
                                        min_sat,
                                    );
                                    if v != 0 {
                                        row_out[x1] = v;
                                        let xu = x1 as u32;
                                        if xu < dirty_lo { dirty_lo = xu; }
                                        if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                        band.hist[(v >> 8) as usize] += 1;
                                        if v > best {
                                            best = v;
                                            best_x = x1;
                                        }
                                        if yu < band.col_y_lo[x1] { band.col_y_lo[x1] = yu; }
                                        if yu + 1 > band.col_y_hi[x1] { band.col_y_hi[x1] = yu + 1; }
                                        if v > band.col_val[x1] {
                                            band.col_val[x1] = v;
                                            band.col_row[x1] = yu;
                                        }
                                    }
                                }
                            }
                        }
                        // Handle any trailing odd-width pixel past 2*cw.
                        if run_sx1 > (cw << 1) {
                            let cx = cw - 1;
                            for x in (cw << 1).max(run_sx0)..run_sx1 {
                                let nx = if x & 1 == 0 { cx.saturating_sub(1) } else { cx };
                                if (band.cand[cx] | band.cand[nx]) == 0 {
                                    continue;
                                }
                                let u16 = 3 * band.u4[cx] as i32 + band.u4[nx] as i32;
                                let v16 = 3 * band.v4[cx] as i32 + band.v4[nx] as i32;
                                let (ar, ag, ab) = chroma_offsets_16_q8(u16, v16);
                                let yv = (y_row[x] as i32) << 8;
                                let v = response_q8(
                                    (yv + ar).clamp(0, 65280),
                                    (yv + ag).clamp(0, 65280),
                                    (yv + ab).clamp(0, 65280),
                                    color,
                                    min_sat,
                                );
                                if v != 0 {
                                    row_out[x] = v;
                                    let xu = x as u32;
                                    if xu < dirty_lo { dirty_lo = xu; }
                                    if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                    band.hist[(v >> 8) as usize] += 1;
                                    if v > best {
                                        best = v;
                                        best_x = x;
                                    }
                                    if yu < band.col_y_lo[x] { band.col_y_lo[x] = yu; }
                                    if yu + 1 > band.col_y_hi[x] { band.col_y_hi[x] = yu + 1; }
                                    if v > band.col_val[x] {
                                        band.col_val[x] = v;
                                        band.col_row[x] = yu;
                                    }
                                }
                            }
                        }
                    }
                    if best == 0 {
                        continue;
                    }

                    let cf_cpu = CachedRoiYuv::from_frame(f);
                    extract_row_peaks_from_resp(
                        &cf_cpu,
                        y,
                        w,
                        cw,
                        ch,
                        sx0,
                        sx1,
                        y_row,
                        row_out,
                        band,
                        line_peaks,
                        best,
                        best_x,
                        &mut dirty_lo,
                        &mut dirty_hi,
                        color,
                        win,
                        halo_r,
                        halo_min,
                        max_plat_r,
                        low_peak_val,
                        low_min_mass,
                        min_sep,
                        strong_thresh_q8,
                        true,
                        w.max(h) > HIGH_RES_LASER_OPT_MIN_DIM,
                    );
                    if dirty_lo < dirty_hi {
                        *dirty = (dirty_lo, dirty_hi);
                    }
                }
            });

        for band in &self.bands[..n_bands] {
            for (hv, bv) in hist.iter_mut().zip(&band.hist) {
                *hv += *bv;
            }
        }
        } // end if !gpu_done

        // ── merge bands: column peaks + vertical spans ──
        self.col_val.clear();
        self.col_val.resize(w, 0);
        self.col_row.clear();
        self.col_row.resize(w, 0);
        self.col_y_lo.clear();
        self.col_y_lo.resize(w, h as u32);
        self.col_y_hi.clear();
        self.col_y_hi.resize(w, 0);
        for band in &self.bands[..n_bands] {
            for x in 0..w {
                if band.col_val[x] > self.col_val[x] {
                    self.col_val[x] = band.col_val[x];
                    self.col_row[x] = band.col_row[x];
                }
                if band.col_y_lo[x] < self.col_y_lo[x] {
                    self.col_y_lo[x] = band.col_y_lo[x];
                }
                if band.col_y_hi[x] > self.col_y_hi[x] {
                    self.col_y_hi[x] = band.col_y_hi[x];
                }
            }
        }
        let peak = (1..256).rev().find(|&i| hist[i] > 0).unwrap_or(0);
        self.stats.peak = peak as u8;
        if (peak as f32) < (p.thresh as f32).max(1.0) {
            return false;
        }
        let level = (p.thresh as f32).max(p.frac * peak as f32);
        let above: u32 = hist[(level.floor() as usize + 1).min(256)..].iter().sum();
        self.stats.above_level = above;
        if (above as usize) < p.min_points {
            return false;
        }

        // ── pass 2a: Row-axis 1D Steger (before Pass 2b col sat-fill) + adaptive contour ──
        let base_sigma =
            (1.25 * (w.max(h) as f32 / 1280.0).sqrt()).clamp(1.0, 2.6 * hi_scale.sqrt());
        refine_peaks_steger_1d(
            &self.resp,
            f.y,
            f.y_stride,
            w,
            h,
            y0,
            y1,
            &mut self.row_peaks[y0..y1],
            true,
            base_sigma,
            hi_scale,
        );
        let strong_val_floor = (((level.ceil() as u8).max(p.thresh).max(1)) as u16) << 8;
        let row_bounds = AxisBounds {
            lo: 0,
            hi: y1 - y0,
            lo_cropped: y0 >= 16,
            hi_cropped: y1 + 16 <= h,
        };
        let use_high_res_fast = w.max(h) > HIGH_RES_LASER_OPT_MIN_DIM;
        let row_score = extract_adaptive_contour(
            &self.row_peaks[y0..y1],
            y0,
            true,
            row_bounds,
            &tol,
            p,
            strong_val_floor,
            use_high_res_fast,
            &mut self.contour_scratch,
            &mut self.row_pts,
            &mut self.row_ref_pts,
        );
        let b = row_score > 0.0;

        let skip_col_pass = should_skip_col_pass(
            b,
            &self.row_pts,
            &self.col_val,
            w,
            p.min_points,
            max_plat_r,
            low_peak_val,
            halo_min,
            min_col_v_without_halo,
            strong_val_floor,
            tol.min_chain,
            use_high_res_fast,
        );

        // Lossless early skip: if fewer active columns exist than the minimum chain length,
        // no column-axis contour can ever form.
        let min_strong_cols = (tol.min_chain / 3).max(5).min(tol.min_chain);
        let mut active_col_count = 0usize;
        let mut strong_col_count = 0usize;
        if !skip_col_pass {
            for x in 0..w {
                let v0 = self.col_val[x];
                if v0 >= low_peak_val && (v0 >= halo_min || v0 > min_col_v_without_halo) {
                    active_col_count += 1;
                    if v0 >= strong_val_floor {
                        strong_col_count += 1;
                    }
                }
            }
        }

        let col_score = 'cpu_col_pass: {
            if skip_col_pass || active_col_count < tol.min_chain {
                self.col_pts.clear();
                self.col_ref_pts.clear();
                break 'cpu_col_pass 0.0;
            }
            // ── pass 2b: Restore saturated white-hot cores only on the few halo-bright columns ──
            let mut col_sat_fill: Vec<(usize, u8)> = Vec::new();
            let mut col_windows: Vec<(usize, usize)> = Vec::with_capacity(n_bands);
            let max_core = halo_r * 2;
            let rad = max_core + win;
            for x in 0..w {
                if self.col_val[x] < halo_min {
                    continue;
                }
                col_windows.clear();
                for bi in 0..n_bands {
                    if self.bands[bi].col_val[x] < halo_min {
                        continue;
                    }
                    let r = self.bands[bi].col_row[x] as usize;
                    let scan_a = r.saturating_sub(rad).max(y0);
                    let scan_b = (r + rad + 1).min(y1);
                    if let Some(last) = col_windows.last_mut() {
                        if scan_a <= last.1 {
                            last.1 = last.1.max(scan_b);
                            continue;
                        }
                    }
                    col_windows.push((scan_a, scan_b));
                }
                for &(scan_a, scan_b) in &col_windows {
                    col_sat_fill.clear();
                    let mut last_halo: Option<usize> = None;
                    for yy in scan_a..scan_b {
                        let rv = self.resp[yy * w + x];
                        let xy = f.y[yy * f.y_stride + x];
                        if rv >= halo_min && !(xy >= 245 && rv < (70 << 8)) {
                            if let Some(lh) = last_halo {
                                if yy > lh + 1 && yy - lh <= max_core + 1 {
                                    for fy in (lh + 1)..yy {
                                        let yv = f.y[fy * f.y_stride + x];
                                        if yv < 215 {
                                            continue;
                                        }
                                        let yv_q8 = (yv as u16) << 8;
                                        if self.resp[fy * w + x] >= yv_q8 {
                                            continue;
                                        }
                                        let rgb = f.rgb_at(x, fy);
                                        let dom = match color {
                                            LaserColor::Green => rgb[1],
                                            _ => rgb[0],
                                        };
                                        if dom >= 240 {
                                            col_sat_fill.push((fy, yv));
                                        }
                                    }
                                }
                            }
                            last_halo = Some(yy);
                        } else if xy < 165 && rv < low_peak_val {
                            last_halo = None;
                        }
                    }
                    for &(yy, yv) in &col_sat_fill {
                        let yv_q8 = (yv as u16) << 8;
                        self.resp[yy * w + x] = yv_q8;
                        let (lo, hi) = &mut self.row_dirty[yy];
                        let xu = x as u32;
                        if *lo >= *hi {
                            *lo = xu;
                            *hi = xu + 1;
                        } else {
                            if xu < *lo { *lo = xu; }
                            if xu + 1 > *hi { *hi = xu + 1; }
                        }
                        let yyu = yy as u32;
                        let obi = ((yy - y0) / band_rows).min(n_bands - 1);
                        let ob = &mut self.bands[obi];
                        if yyu < ob.col_y_lo[x] { ob.col_y_lo[x] = yyu; }
                        if yyu + 1 > ob.col_y_hi[x] { ob.col_y_hi[x] = yyu + 1; }
                        if yv_q8 > ob.col_val[x] {
                            ob.col_val[x] = yv_q8;
                            ob.col_row[x] = yyu;
                        }
                        if yyu < self.col_y_lo[x] { self.col_y_lo[x] = yyu; }
                        if yyu + 1 > self.col_y_hi[x] { self.col_y_hi[x] = yyu + 1; }
                        if yv_q8 > self.col_val[x] {
                            if self.col_val[x] < strong_val_floor && yv_q8 >= strong_val_floor {
                                strong_col_count += 1;
                            }
                            self.col_val[x] = yv_q8;
                            self.col_row[x] = yyu;
                        }
                    }
                }
            }

            if strong_col_count < min_strong_cols {
                self.col_pts.clear();
                self.col_ref_pts.clear();
                break 'cpu_col_pass 0.0;
            }

            // ── pass 2c (parallel): column-axis Top-6 peaks + FWHM using O(1) band-peak lookup ──
            let resp_ref: &[u16] = &self.resp;
            let bands_ref: &[Band] = &self.bands[..n_bands];
            let col_val_ref: &[u16] = &self.col_val;
            let col_row_ref: &[u32] = &self.col_row;
            let col_ylo_ref: &[u32] = &self.col_y_lo;
            let col_yhi_ref: &[u32] = &self.col_y_hi;
            let strong_thresh = strong_val_floor;
            let low_min_mass_q8 = low_min_mass * 256.0;

            self.col_peaks[0..w]
                .par_iter_mut()
                .enumerate()
                .for_each(|(x, line_peaks)| {
                    line_peaks.clear();
                    let best_v0 = col_val_ref[x];
                    if best_v0 < low_peak_val {
                        return;
                    }
                    if best_v0 < halo_min && best_v0 <= min_col_v_without_halo {
                        return;
                    }
                    let mut excl_spans = [(0usize, 0usize); MAX_SCAN_ATTEMPTS];
                    let mut n_excl = 0usize;
                    let mut r = col_row_ref[x] as usize;
                    let mut best_v = best_v0;
                    let cy_lo = (col_ylo_ref[x] as usize).max(y0);
                    let cy_hi = (col_yhi_ref[x] as usize).min(y1);
                    let brce_d1 = (win / 2).max(3);
                    let brce_d2 = (win * 2).max(8);
                    loop {
                        if best_v < low_peak_val {
                            break;
                        }
                        let excl = &excl_spans[..n_excl];
                        let is_excl = |pos: usize| -> bool {
                            for &(elo, ehi) in excl {
                                if pos >= elo && pos <= ehi {
                                    return true;
                                }
                            }
                            false
                        };
                        let plat_min = best_v.saturating_sub(2 << 8);
                        let lim_lo = r.saturating_sub(max_plat_r).max(y0);
                        let lim_hi = (r + max_plat_r).min(y1 - 1);
                        let mut p_lo = r;
                        while p_lo > lim_lo && !is_excl(p_lo - 1) && resp_ref[(p_lo - 1) * w + x] >= plat_min {
                            p_lo -= 1;
                        }
                        let mut p_hi = r;
                        while p_hi < lim_hi && !is_excl(p_hi + 1) && resp_ref[(p_hi + 1) * w + x] >= plat_min {
                            p_hi += 1;
                        }
                        let skirt_of_excl = (p_lo > y0 && is_excl(p_lo - 1) && resp_ref[(p_lo - 1) * w + x] >= plat_min)
                            || (p_hi + 1 < y1 && is_excl(p_hi + 1) && resp_ref[(p_hi + 1) * w + x] >= plat_min);
                        let half_plat = (p_hi - p_lo) >> 1;
                        let win_eff = if p_hi > p_lo { win.max(half_plat + 3) } else { win };
                        let margin = win_eff.saturating_sub(half_plat);
                        let a_row = p_lo.saturating_sub(margin).max(y0);
                        let b_row = (p_hi + 1 + margin).min(y1);

                        let center_y = f.y[r * f.y_stride + x];
                        let center_rgb = f.rgb_at(x, r);
                        let dom_c = match color {
                            LaserColor::Green => center_rgb[1],
                            _ => center_rgb[0],
                        };
                        let wide_clipped = p_hi >= p_lo + 4 && (best_v >= (215 << 8) || center_y >= 215 || dom_c >= 245);
                        let brce_d2_eff = if wide_clipped {
                            brce_d2.max((p_hi - p_lo) + win * 2)
                        } else {
                            brce_d2
                        };
                        let has_both_shoulders = p_lo >= y0 + brce_d1 && p_hi + brce_d1 < y1;
                        let mut use_luma_cent = false;
                        let (mut luma_sh_mid, mut luma_sh_cy, mut luma_slope_q8, mut luma_y_ped) = (0i32, 0i32, 0i32, 0i32);
                        let (ridge_ok, sh_resp) = if skirt_of_excl {
                            (false, 0)
                        } else if has_both_shoulders {
                            let ly1 = p_lo - brce_d1;
                            let ly2 = p_lo.saturating_sub(brce_d2_eff).max(y0);
                            let ry1 = p_hi + brce_d1;
                            let ry2 = (p_hi + brce_d2_eff).min(y1 - 1);
                            let (l1y, l2y, r1y, r2y) = (
                                f.y[ly1 * f.y_stride + x],
                                f.y[ly2 * f.y_stride + x],
                                f.y[ry1 * f.y_stride + x],
                                f.y[ry2 * f.y_stride + x],
                            );
                            let (ok, sr) = bidirectional_ridge_check(
                                best_v,
                                center_rgb,
                                center_y,
                                f.rgb_at(x, ly1),
                                f.rgb_at(x, ly2),
                                f.rgb_at(x, ry1),
                                f.rgb_at(x, ry2),
                                l1y,
                                l2y,
                                r1y,
                                r2y,
                                resp_ref[ly1 * w + x],
                                resp_ref[ly2 * w + x],
                                resp_ref[ry1 * w + x],
                                resp_ref[ry2 * w + x],
                                color,
                            );
                            if use_high_res_fast && ok {
                                let sh_y_l = (l1y as i32).min(l2y as i32);
                                let sh_y_r = (r1y as i32).min(r2y as i32);
                                let sh_y = sh_y_l.max(sh_y_r);
                                let brce_y = center_y as i32 - sh_y;
                                if center_y < 245
                                    && (p_hi - p_lo) <= 3
                                    && best_v < 62720
                                    && brce_y >= 20
                                    && (sh_y_l - sh_y_r).abs() <= 18
                                    && (l1y as i32 - l2y as i32).abs() <= 16
                                    && (r1y as i32 - r2y as i32).abs() <= 16
                                {
                                    let bg_l = (l1y as i32 + l2y as i32) >> 1;
                                    let bg_r = (r1y as i32 + r2y as i32) >> 1;
                                    let pos_l = ((ly1 + ly2) >> 1) as i32;
                                    let pos_r = ((ry1 + ry2) >> 1) as i32;
                                    let sh_span = (pos_r - pos_l).max(1);
                                    use_luma_cent = true;
                                    luma_sh_mid = (bg_l + bg_r) >> 1;
                                    luma_sh_cy = (pos_l + pos_r) >> 1;
                                    luma_slope_q8 = ((bg_r - bg_l) * 256) / sh_span;
                                    luma_y_ped = (brce_y >> 2).max(4);
                                }
                            }
                            (ok, sr)
                        } else {
                            (true, 0)
                        };

                        let mut flat_lo = p_lo;
                        let mut flat_hi = p_hi;
                        if ridge_ok {
                            let ped_base = if best_v >= (245 << 8) && p_hi >= p_lo + 4 {
                                best_v >> 1
                            } else {
                                best_v >> 2
                            };
                            let ped = ped_base.max(sh_resp).min(best_v.saturating_sub(8 << 8));
                            let half_v = (((best_v as u32 + sh_resp as u32) >> 1).max(1)) as u16;
                            let mut f_lo = p_lo;
                            while f_lo > a_row && resp_ref[(f_lo - 1) * w + x] >= half_v {
                                f_lo -= 1;
                            }
                            let mut f_hi = p_hi;
                            while f_hi + 1 < b_row && resp_ref[(f_hi + 1) * w + x] >= half_v {
                                f_hi += 1;
                            }
                            let fwhm = (f_hi - f_lo + 1) as f32;
                            let (mut raw_mass, mut w_mass, mut w_moment) = (0u32, 0u32, 0u64);
                            for yy in a_row..b_row {
                                if is_excl(yy) {
                                    continue;
                                }
                                let rv = resp_ref[yy * w + x];
                                raw_mass += rv as u32;
                                let wv = rv.saturating_sub(ped) as u32;
                                if wv > 0 {
                                    w_mass += wv;
                                    w_moment += wv as u64 * yy as u64;
                                }
                            }
                            if raw_mass as f32 >= low_min_mass_q8 && w_mass > 0 {
                                let seam_pad = if wide_clipped {
                                    (half_plat + 3).max(brce_d2_eff)
                                } else {
                                    (half_plat + 3).max(4)
                                };
                                let ly = p_lo.saturating_sub(seam_pad).max(y0);
                                let ry = (p_hi + seam_pad).min(y1 - 1);
                                let seam = is_chroma_blend_seam(
                                    center_rgb,
                                    center_y,
                                    f.rgb_at(x, ly),
                                    f.y[ly * f.y_stride + x],
                                    f.rgb_at(x, ry),
                                    f.y[ry * f.y_stride + x],
                                    color,
                                );
                                if !seam {
                                    if use_luma_cent {
                                        let rv_gate = (best_v >> 3).max(1);
                                        let y_lo = a_row.max(f_lo.saturating_sub(2));
                                        let y_hi = b_row.min(f_hi + 3);
                                        let mut y_mass = 0u32;
                                        let mut y_mom = 0u32;
                                        for yy in y_lo..y_hi {
                                            let rv = resp_ref[yy * w + x];
                                            if rv >= rv_gate && !is_excl(yy) {
                                                let yv_i = f.y[yy * f.y_stride + x] as i32;
                                                let y_bg = luma_sh_mid + (((yy as i32 - luma_sh_cy) * luma_slope_q8) >> 8);
                                                let y_exc = yv_i - y_bg;
                                                if y_exc > luma_y_ped {
                                                    let yw = (y_exc - luma_y_ped) as u32;
                                                    y_mass += yw;
                                                    y_mom += yw * yy as u32;
                                                }
                                            }
                                        }
                                        if y_mass >= 16 {
                                            let r_pos = (((w_moment >> 32) as u32 as f32) * 4294967296.0
                                                + ((w_moment & 0xFFFF_FFFF) as u32 as f32))
                                                / (w_mass as f32);
                                            let y_pos = (y_mom as f32) / (y_mass as f32);
                                            if (y_pos - r_pos).abs() <= 1.25 {
                                                w_moment = y_mom as u64;
                                                w_mass = y_mass;
                                            }
                                        }
                                    }
                                    let pos = pos_from_mom_u64(w_moment, w_mass);
                                    line_peaks.push(ScanPeak {
                                        pos,
                                        val: best_v,
                                        fwhm,
                                        mass: raw_mass as f32 * (1.0 / 256.0),
                                        steger_x: x as f32,
                                        steger_y: pos,
                                    });
                                }
                            }
                        } else {
                            let flat_floor = best_v.saturating_sub(14 << 8).max(low_peak_val);
                            while flat_lo > y0 && !is_excl(flat_lo - 1) && resp_ref[(flat_lo - 1) * w + x] >= flat_floor {
                                flat_lo -= 1;
                            }
                            while flat_hi + 1 < y1 && !is_excl(flat_hi + 1) && resp_ref[(flat_hi + 1) * w + x] >= flat_floor {
                                flat_hi += 1;
                            }
                        }

                        excl_spans[n_excl] = (flat_lo.saturating_sub(min_sep), (flat_hi + min_sep).min(h));
                        n_excl += 1;
                        if best_v0 < strong_thresh
                            || line_peaks.count as usize >= MAX_PEAKS_PER_LINE
                            || n_excl >= MAX_SCAN_ATTEMPTS
                            || cy_hi.saturating_sub(cy_lo) <= min_sep
                        {
                            break;
                        }
                        let (mut next_v, mut next_y) = (0u16, 0usize);
                        for band in bands_ref.iter() {
                            let bv = band.col_val[x];
                            if bv <= next_v || bv < low_peak_val {
                                continue;
                            }
                            // O(1) per-band fast path when the cached band peak is unblocked;
                            // when blocked (e.g. brighter specular bounce or flat red object in the
                            // same band, or single-band <=32-row ROI), scan only unblocked rows
                            // inside this band's active span `[blo..bhi)`, jumping over excl_spans.
                            let br = band.col_row[x] as usize;
                            let mut peak_blocked = false;
                            for &(elo, ehi) in &excl_spans[..n_excl] {
                                if br >= elo && br <= ehi {
                                    peak_blocked = true;
                                    break;
                                }
                            }
                            if !peak_blocked {
                                next_v = bv;
                                next_y = br;
                            } else {
                                let blo = (band.col_y_lo[x] as usize).max(cy_lo);
                                let bhi = (band.col_y_hi[x] as usize).min(cy_hi);
                                let mut yy = blo;
                                while yy < bhi {
                                    let mut jumped = false;
                                    for &(elo, ehi) in &excl_spans[..n_excl] {
                                        if yy >= elo && yy <= ehi {
                                            yy = ehi + 1;
                                            jumped = true;
                                            break;
                                        }
                                    }
                                    if jumped {
                                        continue;
                                    }
                                    let v = resp_ref[yy * w + x];
                                    if v > next_v && v >= low_peak_val {
                                        next_v = v;
                                        next_y = yy;
                                    }
                                    yy += 1;
                                }
                            }
                        }
                        if next_v < low_peak_val {
                            break;
                        }
                        r = next_y;
                        best_v = next_v;
                    }
                });

            refine_peaks_steger_1d(
                &self.resp,
                f.y,
                f.y_stride,
                w,
                h,
                y0,
                y1,
                &mut self.col_peaks[0..w],
                false,
                base_sigma,
                hi_scale,
            );
            let col_bounds = AxisBounds::from_roi_cols(roi, y1 - y0, w);
            extract_adaptive_contour(
                &self.col_peaks[0..w],
                0,
                false,
                col_bounds,
                &tol,
                p,
                strong_val_floor,
                use_high_res_fast,
                &mut self.contour_scratch,
                &mut self.col_pts,
                &mut self.col_ref_pts,
            )
        };
        let merge_scale = (w.max(h) as f32 / 960.0).max(0.6);
        let min_merge_run = (tol.min_chain / 2).max(6);
        let a = col_score > 0.0;
        match (a, b) {
            (false, false) => return false,
            (true, false) => {
                merge_dual_axis_contours(
                    &self.col_pts,
                    &self.col_ref_pts,
                    &[],
                    &[],
                    false,
                    min_merge_run,
                    tol.max_gap,
                    merge_scale,
                    use_high_res_fast,
                    &mut self.merge_grid,
                    &mut self.merge_coarse_grid,
                    &mut self.merged_pts,
                    &mut self.merged_ref_pts,
                );
            }
            (false, true) => {
                merge_dual_axis_contours(
                    &self.row_pts,
                    &self.row_ref_pts,
                    &[],
                    &[],
                    true,
                    min_merge_run,
                    tol.max_gap,
                    merge_scale,
                    use_high_res_fast,
                    &mut self.merge_grid,
                    &mut self.merge_coarse_grid,
                    &mut self.merged_pts,
                    &mut self.merged_ref_pts,
                );
            }
            (true, true) if col_score >= row_score => {
                merge_dual_axis_contours(
                    &self.col_pts,
                    &self.col_ref_pts,
                    &self.row_pts,
                    &self.row_ref_pts,
                    false,
                    min_merge_run,
                    tol.max_gap,
                    merge_scale,
                    use_high_res_fast,
                    &mut self.merge_grid,
                    &mut self.merge_coarse_grid,
                    &mut self.merged_pts,
                    &mut self.merged_ref_pts,
                );
            }
            (true, true) => {
                merge_dual_axis_contours(
                    &self.row_pts,
                    &self.row_ref_pts,
                    &self.col_pts,
                    &self.col_ref_pts,
                    true,
                    min_merge_run,
                    tol.max_gap,
                    merge_scale,
                    use_high_res_fast,
                    &mut self.merge_grid,
                    &mut self.merge_coarse_grid,
                    &mut self.merged_pts,
                    &mut self.merged_ref_pts,
                );
            }
        }
        if self.merged_pts.len() < p.min_points {
            return false;
        }
        let step = if p.max_points > 0 && self.merged_pts.len() > p.max_points {
            self.merged_pts.len() / p.max_points + 1
        } else {
            1
        };
        for &pt in self.merged_ref_pts.iter().step_by(step) {
            out.push(pt);
        }
        true
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gpu_timing(
        &mut self,
        w: usize,
        h: usize,
        roi_area: usize,
        up_ms: f32,
        detect_ms: f64,
        unpk_ms: f64,
        rowc_ms: f64,
        colc_ms: f64,
        mrg_ms: f64,
        readback_cached: bool,
        readback_coherent: bool,
    ) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let disp_ms = gpu.last_dispatch_ms;
        self.gpu_frames += 1;
        self.gpu_up_sum_ms += up_ms as f64;
        self.gpu_disp_sum_ms += disp_ms as f64;
        self.gpu_s1_wall_sum_ms += gpu.last_s1_wall_ms as f64;
        self.gpu_stg_wall_sum_ms += gpu.last_steger_wall_ms as f64;
        if gpu.last_steger_ran {
            self.gpu_stg_hits += 1;
        }
        if gpu.last_ts_sampled {
            self.gpu_hw_ts_samples += 1;
            self.gpu_fill_hw_sum_ms += gpu.last_fill_gpu_ms as f64;
            self.gpu_p1_hw_sum_ms += gpu.last_pass1_gpu_ms as f64;
            self.gpu_rpk_hw_sum_ms += gpu.last_row_pk_gpu_ms as f64;
            self.gpu_cred_hw_sum_ms += gpu.last_col_red_gpu_ms as f64;
            self.gpu_csf_hw_sum_ms += gpu.last_col_sf_gpu_ms as f64;
            self.gpu_csat_hw_sum_ms += gpu.last_col_sat_gpu_ms as f64;
            self.gpu_cpk_hw_sum_ms += gpu.last_col_pk_gpu_ms as f64;
            self.gpu_stg_hw_sum_ms += gpu.last_steger_gpu_ms as f64;
        }
        self.gpu_unpk_sum_ms += unpk_ms;
        self.gpu_rowc_sum_ms += rowc_ms;
        self.gpu_colc_sum_ms += colc_ms;
        self.gpu_mrg_sum_ms += mrg_ms;
        self.gpu_detect_sum_ms += detect_ms;
        const LOG_EVERY: u64 = 30;
        if self.gpu_frames == 1 || self.gpu_frames % LOG_EVERY == 0 {
            let denom = if self.gpu_frames == 1 { 1.0 } else { LOG_EVERY as f64 };
            let hw_denom = self.gpu_hw_ts_samples.max(1) as f64;
            let up = self.gpu_up_sum_ms / denom;
            let wall = self.gpu_disp_sum_ms / denom;
            let s1_w = self.gpu_s1_wall_sum_ms / denom;
            let stg_w = self.gpu_stg_wall_sum_ms / denom;
            let fill_hw = self.gpu_fill_hw_sum_ms / hw_denom;
            let p1_hw = self.gpu_p1_hw_sum_ms / hw_denom;
            let rpk_hw = self.gpu_rpk_hw_sum_ms / hw_denom;
            let cred_hw = self.gpu_cred_hw_sum_ms / hw_denom;
            let csf_hw = self.gpu_csf_hw_sum_ms / hw_denom;
            let csat_hw = self.gpu_csat_hw_sum_ms / hw_denom;
            let cpk_hw = self.gpu_cpk_hw_sum_ms / hw_denom;
            let stg_hw = self.gpu_stg_hw_sum_ms / hw_denom;
            let hw_sum = fill_hw + p1_hw + rpk_hw + cred_hw + csf_hw + csat_hw + cpk_hw + stg_hw;
            let det = self.gpu_detect_sum_ms / denom;
            let cpu_rest = (det - up - wall).max(0.0);
            let unpk_avg = self.gpu_unpk_sum_ms / denom;
            let rowc_avg = self.gpu_rowc_sum_ms / denom;
            let colc_avg = self.gpu_colc_sum_ms / denom;
            let mrg_avg = self.gpu_mrg_sum_ms / denom;
            let stg_pct = ((self.gpu_stg_hits as f64 / denom) * 100.0).round() as u32;
            log::info!(
                "GpuLaserFull frames={} dev='{}' {}x{} rows={} fullW={} roi={}px up={:.2}ms wallAll={:.2}ms(s1={:.2} stg={:.2}[{}%]) hwAll={:.2}ms(fill={:.2} p1={:.2} rowPk={:.2} colRed={:.2} colSF={:.2} colSA={:.2} colPk={:.2} stg={:.2}) cpuRest={:.2}ms(u={:.2} r={:.2} c={:.2} m={:.2}) det={:.2}ms (cached={}, coh={})",
                self.gpu_frames,
                gpu.device_name,
                w,
                h,
                gpu.last_rows,
                gpu.last_full_width_roi,
                roi_area,
                up,
                wall,
                s1_w,
                stg_w,
                stg_pct,
                hw_sum,
                fill_hw,
                p1_hw,
                rpk_hw,
                cred_hw,
                csf_hw,
                csat_hw,
                cpk_hw,
                stg_hw,
                cpu_rest,
                unpk_avg,
                rowc_avg,
                colc_avg,
                mrg_avg,
                det,
                readback_cached,
                readback_coherent,
            );
            self.gpu_up_sum_ms = 0.0;
            self.gpu_disp_sum_ms = 0.0;
            self.gpu_s1_wall_sum_ms = 0.0;
            self.gpu_stg_wall_sum_ms = 0.0;
            self.gpu_stg_hits = 0;
            self.gpu_hw_ts_samples = 0;
            self.gpu_fill_hw_sum_ms = 0.0;
            self.gpu_p1_hw_sum_ms = 0.0;
            self.gpu_rpk_hw_sum_ms = 0.0;
            self.gpu_cred_hw_sum_ms = 0.0;
            self.gpu_csf_hw_sum_ms = 0.0;
            self.gpu_csat_hw_sum_ms = 0.0;
            self.gpu_cpk_hw_sum_ms = 0.0;
            self.gpu_stg_hw_sum_ms = 0.0;
            self.gpu_unpk_sum_ms = 0.0;
            self.gpu_rowc_sum_ms = 0.0;
            self.gpu_colc_sum_ms = 0.0;
            self.gpu_mrg_sum_ms = 0.0;
            self.gpu_detect_sum_ms = 0.0;
        }
    }
}

#[inline]
fn unpack_gpu_peaks_slice(src_u32: &[u32], steger_xy: &[[f32; 2]], dst_lines: &mut [LinePeaks]) {
    let stride = crate::gpu_laser::PEAKS_STRIDE_U32;
    for (i, lp) in dst_lines.iter_mut().enumerate() {
        lp.clear();
        let base = i * stride;
        let cnt = ((src_u32[base] & 0xFF) as usize).min(MAX_PEAKS_PER_LINE);
        if cnt == 0 {
            continue;
        }
        let st_base = i * MAX_PEAKS_PER_LINE;
        for k in 0..cnt {
            let off = base + 1 + k * 5;
            let w_mom = (src_u32[off] as u64) | ((src_u32[off + 1] as u64) << 32);
            let w_mass = src_u32[off + 2];
            let val_fwhm = src_u32[off + 3];
            let raw_mass = src_u32[off + 4];
            if w_mass > 0 {
                let st = steger_xy[st_base + k];
                lp.push(ScanPeak {
                    pos: pos_from_mom_u64(w_mom, w_mass),
                    val: (val_fwhm >> 16) as u16,
                    fwhm: (val_fwhm & 0xFFFF) as f32,
                    mass: raw_mass as f32 * (1.0 / 256.0),
                    steger_x: st[0],
                    steger_y: st[1],
                });
            }
        }
    }
}

/// Merges the primary-axis contour with any contiguous non-duplicate perpendicular secondary-axis
/// segments (points `>= 2.0 px` Euclidean distance from all primary points, verified via an exact
/// 2x2 px spatial hash grid, requiring at least `min_run` contiguous non-duplicate points so
/// 1-2 px tangent-wing stubs at curved turnarounds are never added while real 90-degree ledges are).
///
/// Also enforces a monocular 2D `+` / `T`-cross reflection guard using a coarse 16x16 px spatial
/// hash grid (`O(1)` neighborhood queries, bit-exact with linear scans): a real single-plane laser
/// stripe on opaque 3D geometry can meet a perpendicular ledge at a corner (where the primary branch
/// terminates on at least one side, as in L- and Z-shaped ledges), but can never form a T- or
/// +-junction piercing the unbroken interior of a continuous primary branch. Secondary runs that
/// T-intersect an unbroken interior of `primary_pts` (e.g. vertical corner bounces or specular
/// flare spikes crossing a horizontal laser line) are therefore discarded.
#[allow(clippy::too_many_arguments)]
fn merge_dual_axis_contours(
    primary_pts: &[[f32; 2]],
    primary_ref_pts: &[[f32; 2]],
    secondary_pts: &[[f32; 2]],
    secondary_ref_pts: &[[f32; 2]],
    primary_is_rows: bool,
    min_run: usize,
    max_gap: f32,
    scale: f32,
    use_high_res_fast: bool,
    grid: &mut Vec<(u32, u32)>,
    coarse_grid: &mut Vec<(u32, u32)>,
    out_pts: &mut Vec<[f32; 2]>,
    out_ref_pts: &mut Vec<[f32; 2]>,
) {
    out_pts.clear();
    out_ref_pts.clear();
    out_pts.extend_from_slice(primary_pts);
    out_ref_pts.extend_from_slice(primary_ref_pts);
    if secondary_pts.len() < min_run {
        return;
    }
    const EMPTY: u32 = u32::MAX;
    let cap = (primary_pts.len() * 4).next_power_of_two().max(64);
    let mask = cap - 1;
    // Lower-res (`<= 2048`) keeps the exact original multiplicative hash untouched.
    // High-res (`> 2048`) mixes the upper 16 bits (`cy << 16`) into the low bucket bits
    // so vertical laser stripes (constant `cx`, 3000 distinct `cy` rows) no longer collide
    // into a single 3000-entry linear-probe chain (bit-exact across all queries).
    let hash_slot = |key: u32| -> usize {
        let mut h = key.wrapping_mul(0x9E37_79B1);
        if use_high_res_fast {
            h ^= h >> 16;
            h = h.wrapping_mul(0x85EB_CA6B);
            h ^= h >> 13;
        }
        (h as usize) & mask
    };
    grid.clear();
    grid.resize(cap, (EMPTY, 0));
    coarse_grid.clear();
    coarse_grid.resize(cap, (EMPTY, 0));
    for (idx, p) in primary_pts.iter().enumerate() {
        let cx = (p[0] * 0.5).floor().max(0.0) as u32;
        let cy = (p[1] * 0.5).floor().max(0.0) as u32;
        let key = (cy << 16) | (cx & 0xFFFF);
        let mut slot = hash_slot(key);
        while grid[slot].0 != EMPTY {
            slot = (slot + 1) & mask;
        }
        grid[slot] = (key, idx as u32);

        let ccx = (p[0] * 0.0625).floor().max(0.0) as u32;
        let ccy = (p[1] * 0.0625).floor().max(0.0) as u32;
        let ckey = (ccy << 16) | (ccx & 0xFFFF);
        let mut cslot = hash_slot(ckey);
        while coarse_grid[cslot].0 != EMPTY {
            cslot = (cslot + 1) & mask;
        }
        coarse_grid[cslot] = (ckey, idx as u32);
    }

    let ax = if primary_is_rows { 1usize } else { 0usize };
    let co = 1usize - ax;
    let junc_r = (12.0 * scale).clamp(8.0, 32.0);
    let junc_r2 = junc_r * junc_r;
    let ray_hit_r = (5.0 * scale).clamp(3.5, 14.0);
    let ray_hit_r2 = ray_hit_r * ray_hit_r;
    let extrap_max = (36.0 * scale).clamp(24.0, 96.0);
    let extrap_step = (2.0 * scale).clamp(1.5, 5.0);
    let t_near = (8.0 * scale).clamp(6.0, 20.0);
    let t_far = (36.0 * scale).clamp(24.0, 96.0);
    let co_band = (22.0 * scale).clamp(14.0, 56.0);
    let min_side_pts = (5.0 * scale).round().clamp(4.0, 14.0) as usize;
    let mid_probe_stride = ((junc_r * 0.5).round() as usize).max(2);

    // Returns true iff primary point `origin` sits inside the unbroken interior of a primary
    // branch (with >= `min_side_pts` primary points on BOTH `-ax` and `+ax` sides within
    // `[t_near, t_far]` and orthogonal band `co_band`). Robust to small reflection-induced gaps
    // right at the crossing while returning false for L/Z/U corners (0 points on the ended side).
    let is_primary_interior_pt = |origin: [f32; 2]| -> bool {
        let (rx, ry) = if primary_is_rows { (co_band, t_far) } else { (t_far, co_band) };
        let x_hi = origin[0] + rx;
        let y_hi = origin[1] + ry;
        if x_hi < 0.0 || y_hi < 0.0 {
            return false;
        }
        let cx0 = ((origin[0] - rx) * 0.0625).floor().max(0.0) as u32;
        let cx1 = (x_hi * 0.0625).floor().max(0.0) as u32;
        let cy0 = ((origin[1] - ry) * 0.0625).floor().max(0.0) as u32;
        let cy1 = (y_hi * 0.0625).floor().max(0.0) as u32;
        let mut neg_cnt = 0usize;
        let mut pos_cnt = 0usize;
        for ccy in cy0..=cy1 {
            for ccx in cx0..=cx1 {
                let ckey = (ccy << 16) | (ccx & 0xFFFF);
                let mut cslot = hash_slot(ckey);
                while coarse_grid[cslot].0 != EMPTY {
                    if coarse_grid[cslot].0 == ckey {
                        let q = primary_pts[coarse_grid[cslot].1 as usize];
                        if (q[co] - origin[co]).abs() <= co_band {
                            let d_ax = q[ax] - origin[ax];
                            if d_ax <= -t_near && d_ax >= -t_far {
                                neg_cnt += 1;
                            } else if d_ax >= t_near && d_ax <= t_far {
                                pos_cnt += 1;
                            }
                            if neg_cnt >= min_side_pts && pos_cnt >= min_side_pts {
                                return true;
                            }
                        }
                    }
                    cslot = (cslot + 1) & mask;
                }
            }
        }
        false
    };

    // Returns Some(q) for the nearest primary point within `max_r2` (preserving `idx > best_idx`
    // tie-break order identical to linear scan over `primary_pts`), else None.
    let nearest_primary = |pt: [f32; 2], max_r: f32, max_r2: f32| -> Option<[f32; 2]> {
        let x_hi = pt[0] + max_r;
        let y_hi = pt[1] + max_r;
        if x_hi < 0.0 || y_hi < 0.0 {
            return None;
        }
        let cx0 = ((pt[0] - max_r) * 0.0625).floor().max(0.0) as u32;
        let cx1 = (x_hi * 0.0625).floor().max(0.0) as u32;
        let cy0 = ((pt[1] - max_r) * 0.0625).floor().max(0.0) as u32;
        let cy1 = (y_hi * 0.0625).floor().max(0.0) as u32;
        let mut best_d2 = max_r2;
        let mut best_idx: i32 = -1;
        let mut best_q: Option<[f32; 2]> = None;
        for ccy in cy0..=cy1 {
            for ccx in cx0..=cx1 {
                let ckey = (ccy << 16) | (ccx & 0xFFFF);
                let mut cslot = hash_slot(ckey);
                while coarse_grid[cslot].0 != EMPTY {
                    if coarse_grid[cslot].0 == ckey {
                        let idx = coarse_grid[cslot].1 as usize;
                        let q = primary_pts[idx];
                        let dx = pt[0] - q[0];
                        let dy = pt[1] - q[1];
                        let d2 = dx * dx + dy * dy;
                        if d2 < best_d2 || (d2 == best_d2 && (idx as i32) > best_idx) {
                            best_d2 = d2;
                            best_idx = idx as i32;
                            best_q = Some(q);
                        }
                    }
                    cslot = (cslot + 1) & mask;
                }
            }
        }
        best_q
    };

    let hits_primary_interior = |pt: [f32; 2]| -> bool {
        nearest_primary(pt, junc_r, junc_r2).is_some_and(is_primary_interior_pt)
    };

    // Marches a straight tangent ray from a secondary run endpoint across blooming-band gaps
    // (where a bright 20-35 px horizontal stripe suppresses column peaks around the intersection)
    // and tests whether the FIRST primary hit along that ray is an unbroken primary interior.
    // On real L/Z/U ledges, the first primary hit is a corner endpoint (returns false).
    let ray_hits_primary_interior = |origin: [f32; 2], dir_x: f32, dir_y: f32| -> bool {
        let len = (dir_x * dir_x + dir_y * dir_y).sqrt();
        if !len.is_finite() || len < 1.0 {
            return false;
        }
        let ux = dir_x / len;
        let uy = dir_y / len;
        let mut dist = extrap_step;
        while dist <= extrap_max {
            let probe = [origin[0] + ux * dist, origin[1] + uy * dist];
            if let Some(hit_q) = nearest_primary(probe, ray_hit_r, ray_hit_r2) {
                return is_primary_interior_pt(hit_q);
            }
            dist += extrap_step;
        }
        false
    };

    const MIN_DIST2: f32 = 4.0; // 2.0 px * 2.0 px
    let max_gap2 = max_gap * max_gap;
    let mut run_start = out_pts.len();
    let mut prev_pt: Option<[f32; 2]> = None;

    let flush_run = |run_start: &mut usize,
                     prev_pt: &mut Option<[f32; 2]>,
                     pts: &mut Vec<[f32; 2]>,
                     ref_pts: &mut Vec<[f32; 2]>| {
        let run_len = pts.len() - *run_start;
        if run_len < min_run {
            pts.truncate(*run_start);
            ref_pts.truncate(*run_start);
        } else {
            let run = &pts[*run_start..];
            let mut is_t_reflection =
                hits_primary_interior(run[0]) || hits_primary_interior(run[run_len - 1]);
            if !is_t_reflection {
                // Check ray-extrapolated T-intersection from both ends of the secondary run
                // across blooming stripe gaps (up to `extrap_max` px).
                let span = (run_len - 1).min(16).max(1);
                let p0 = run[0];
                let p0_in = run[span];
                let p1 = run[run_len - 1];
                let p1_in = run[run_len - 1 - span];
                is_t_reflection =
                    ray_hits_primary_interior(p0, p0[0] - p0_in[0], p0[1] - p0_in[1]) ||
                    ray_hits_primary_interior(p1, p1[0] - p1_in[0], p1[1] - p1_in[1]);
            }
            if !is_t_reflection && run_len > mid_probe_stride {
                let mut idx = mid_probe_stride;
                while idx + 1 < run_len {
                    if hits_primary_interior(run[idx]) {
                        is_t_reflection = true;
                        break;
                    }
                    idx += mid_probe_stride;
                }
            }
            if is_t_reflection {
                pts.truncate(*run_start);
                ref_pts.truncate(*run_start);
            } else {
                *run_start = pts.len();
            }
        }
        *prev_pt = None;
    };

    for (sp, &sref) in secondary_pts.iter().zip(secondary_ref_pts.iter()) {
        let cx = (sp[0] * 0.5).floor() as i32;
        let cy = (sp[1] * 0.5).floor() as i32;
        let mut duplicate = false;
        'cells: for dy in -1..=1 {
            let ny = cy + dy;
            if ny < 0 {
                continue;
            }
            for dx in -1..=1 {
                let nx = cx + dx;
                if nx < 0 {
                    continue;
                }
                let key = ((ny as u32) << 16) | ((nx as u32) & 0xFFFF);
                let mut slot = hash_slot(key);
                while grid[slot].0 != EMPTY {
                    if grid[slot].0 == key {
                        let q = primary_pts[grid[slot].1 as usize];
                        let ddx = sp[0] - q[0];
                        let ddy = sp[1] - q[1];
                        if ddx * ddx + ddy * ddy < MIN_DIST2 {
                            duplicate = true;
                            break 'cells;
                        }
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        if duplicate {
            flush_run(&mut run_start, &mut prev_pt, out_pts, out_ref_pts);
            continue;
        }
        if let Some(prev) = prev_pt {
            let gdx = sp[0] - prev[0];
            let gdy = sp[1] - prev[1];
            if gdx * gdx + gdy * gdy > max_gap2 {
                flush_run(&mut run_start, &mut prev_pt, out_pts, out_ref_pts);
            }
        }
        out_pts.push(*sp);
        out_ref_pts.push(sref);
        prev_pt = Some(*sp);
    }
    flush_run(&mut run_start, &mut prev_pt, out_pts, out_ref_pts);
}

#[allow(clippy::too_many_arguments)]
fn should_skip_col_pass(
    has_row_stripe: bool,
    row_pts: &[[f32; 2]],
    col_val: &[u16],
    w: usize,
    min_points: usize,
    max_plat_r: usize,
    low_peak_val: u16,
    halo_min: u16,
    min_col_v_without_halo: u16,
    strong_val_floor: u16,
    min_chain: usize,
    hi_res: bool,
) -> bool {
    if !has_row_stripe || row_pts.len() < min_points.max(40) {
        return false;
    }
    let (mut x0, mut x1, mut y0p, mut y1p) =
        (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    for pt in row_pts {
        if pt[0] < x0 { x0 = pt[0]; }
        if pt[0] > x1 { x1 = pt[0]; }
        if pt[1] < y0p { y0p = pt[1]; }
        if pt[1] > y1p { y1p = pt[1]; }
    }
    if (y1p - y0p) < (x1 - x0) * 1.35 || (y1p - y0p) < 80.0 {
        return false;
    }
    // Never skip the column pass when `row_pts` jumps horizontally across an internal Z-step
    // ledge (`|dx| >= step_thresh`), so 90-degree step faces inside `[x0..x1]` are always recovered.
    // On > 2048 frames, trigger on >= 12 px (~1.15 mm lateral / ~3.5 mm depth step) since col peaks
    // are already extracted on GPU + speculatively unpacked on the background helper thread.
    let step_thresh = if hi_res {
        12.0f32
    } else {
        (min_chain as f32).max(12.0)
    };
    for pair in row_pts.windows(2) {
        if (pair[1][0] - pair[0][0]).abs() >= step_thresh {
            return false;
        }
    }
    let pad = max_plat_r as f32;
    let excl_x0 = ((x0 - pad).floor().max(0.0) as usize).min(w);
    let excl_x1 = ((x1 + pad).ceil().max(0.0) as usize).min(w);
    let min_strong = (min_chain / 3).max(5).min(min_chain);
    let mut outside_active = 0usize;
    let mut outside_strong = 0usize;
    for x in (0..excl_x0).chain(excl_x1..w) {
        let v0 = col_val[x];
        if v0 >= low_peak_val && (v0 >= halo_min || v0 > min_col_v_without_halo) {
            outside_active += 1;
            if v0 >= strong_val_floor {
                outside_strong += 1;
            }
            if outside_active >= min_chain && outside_strong >= min_strong {
                return false;
            }
        }
    }
    true
}

/// Unified zero-copy read view into either CPU `self.resp` or persistently mapped GPU `resp_buf`
/// (16-bit Q8.8 fixed-point response values `0..=65280`).
/// Masks out any coordinates outside the active ROI/dirty spans so stale samples from prior frames
/// are strictly zero without zeroing or copying megabytes of DRAM.
#[cfg(test)]
#[allow(dead_code)]
enum RespView<'a> {
    Cpu {
        data: &'a [u16],
        w: usize,
    },
    Gpu {
        data: &'a [u16],
        stride_u16: usize,
        y0: usize,
        y1: usize,
        row_meta: &'a [[u32; 4]],
    },
}

#[cfg(test)]
impl RespView<'_> {
    #[inline(always)]
    fn get(&self, x: usize, y: usize) -> u16 {
        match *self {
            RespView::Cpu { data, w } => data[y * w + x],
            RespView::Gpu { data, stride_u16, y0, y1, row_meta } => {
                if y < y0 || y >= y1 {
                    return 0;
                }
                let ry = y - y0;
                let m = row_meta[ry];
                let xu = x as u32;
                if m[2] == 0 || xu < m[0] || xu >= m[1] {
                    0
                } else {
                    data[ry * stride_u16 + x]
                }
            }
        }
    }
}

/// Precomputed 1-D separable Gaussian + 1st/2nd derivative kernels for Steger ridge refinement.
/// Supports broad 12 MP defocused stripes (`sigma` up to `6.0`, `rad` up to `16`, `klen <= 33`).
const MAX_STEGER_KLEN: usize = 33;

struct StegerKernel {
    rad: usize,
    klen: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    g0: [f32; MAX_STEGER_KLEN],
    g1: [f32; MAX_STEGER_KLEN],
    g2: [f32; MAX_STEGER_KLEN],
}

impl StegerKernel {
    fn new(sigma: f32) -> Self {
        let s = sigma.clamp(0.9, 6.0);
        let rad = ((2.5 * s).ceil() as usize).clamp(2, 16);
        let klen = 2 * rad + 1;
        let inv2s2 = 1.0f32 / (2.0 * s * s);
        let inv_s2 = 1.0f32 / (s * s);
        let inv_s4 = inv_s2 * inv_s2;

        let mut g0 = [0.0f32; MAX_STEGER_KLEN];
        let mut g1 = [0.0f32; MAX_STEGER_KLEN];
        let mut g2 = [0.0f32; MAX_STEGER_KLEN];
        let mut sum0 = 0.0f32;
        for i in 0..klen {
            let x = i as f32 - rad as f32;
            let v = (-x * x * inv2s2).exp();
            g0[i] = v;
            sum0 += v;
        }
        let norm = 1.0f32 / sum0.max(1e-6);
        let mut sum2 = 0.0f32;
        for i in 0..klen {
            let x = i as f32 - rad as f32;
            g0[i] *= norm;
            g1[i] = x * inv_s2 * g0[i];
            g2[i] = (x * x - s * s) * inv_s4 * g0[i];
            sum2 += g2[i];
        }
        // Subtract truncated-tail DC mean so constant colored backgrounds contribute zero Hessian bias.
        let mean2 = sum2 / klen as f32;
        for i in 0..klen {
            g2[i] -= mean2;
        }
        Self { rad, klen, g0, g1, g2 }
    }
}

fn build_steger_params(base_sigma: f32, hi_scale: f32) -> ([StegerKernel; 3], f32, f32, f32, f32) {
    let sc = hi_scale.clamp(1.0, 2.5);
    let kernels = [
        StegerKernel::new((base_sigma * 0.90).clamp(1.0, 2.2 * sc.sqrt())),
        StegerKernel::new((base_sigma * 1.40).clamp(1.5, 3.2 * sc.sqrt())),
        StegerKernel::new((base_sigma * 2.15).clamp(2.3, (4.2 * sc.sqrt()).min(6.0))),
    ];
    (kernels, 3.6 * sc, 5.8 * sc, 5.0 * sc, 1.0 / sc)
}

/// Host-only per-peak 1D Directional Normal-Steger refinement matching `laser_steger_1d.comp`
/// bit-for-bit (0 ULP), called right after Pass 1b (row peaks, before Pass 2b column sat-fill)
/// and right after Pass 2c (column peaks, after Pass 2b column sat-fill).
#[cfg(not(target_os = "android"))]
#[allow(clippy::too_many_arguments)]
fn refine_peaks_steger_1d(
    resp: &[u16],
    y_plane: &[u8],
    y_stride: usize,
    w: usize,
    h: usize,
    y0: usize,
    y1: usize,
    lines: &mut [LinePeaks],
    is_rows: bool,
    base_sigma: f32,
    hi_scale: f32,
) {
    let hi_res = w.max(h) > HIGH_RES_LASER_OPT_MIN_DIM;
    let sc = hi_scale.clamp(1.0, 2.5);
    let max_step = 6.0 * sc;
    let max_step2 = max_step * max_step;
    let max_shift = if hi_res {
        (0.65 * (w.max(h) as f32 / 1920.0)).min(1.35)
    } else {
        0.65f32
    };
    let max_recenter: isize = if hi_res { 2 } else { 1 };
    let (kernels, fw_fine, fw_mid, fw_sat, curv_scale) = build_steger_params(base_sigma, hi_scale);
    let w_i = w as isize;
    let h_i = h as isize;
    let y0_i = y0 as isize;
    let y1_i = y1 as isize;
    let y_up0_i = y0.saturating_sub(152) as isize;
    let y_up1_i = (y1 + 152).min(h) as isize;
    let n = lines.len();

    let load_px = |x: isize, y: isize| -> u16 {
        if x < 0 || x >= w_i || y < y0_i || y >= y1_i {
            0
        } else {
            resp[y as usize * w + x as usize]
        }
    };

    let load_y_px = |x: isize, y: isize| -> f32 {
        let xc = x.clamp(0, w_i - 1) as usize;
        let yc = y.clamp(y_up0_i, y_up1_i - 1) as usize;
        y_plane[yc * y_stride + xc] as f32
    };

    let sample_y_bilinear = |fx: f32, fy: f32| -> f32 {
        let x0 = fx.floor() as isize;
        let y0f = fy.floor() as isize;
        let tx = fx - (x0 as f32);
        let ty = fy - (y0f as f32);
        if tx == 0.0 && ty == 0.0 {
            return load_y_px(x0, y0f);
        }
        let v00 = load_y_px(x0, y0f);
        let v10 = if tx > 0.0 { load_y_px(x0 + 1, y0f) } else { v00 };
        let v01 = if ty > 0.0 { load_y_px(x0, y0f + 1) } else { v00 };
        let v11 = if tx > 0.0 && ty > 0.0 {
            load_y_px(x0 + 1, y0f + 1)
        } else if tx > 0.0 {
            v10
        } else {
            v01
        };
        let omx = 1.0 - tx;
        let omy = 1.0 - ty;
        let r0 = (omx * v00) + (tx * v10);
        let r1 = (omx * v01) + (tx * v11);
        (omy * r0) + (ty * r1)
    };

    let sample_bilinear = |fx: f32, fy: f32| -> f32 {
        let x0 = fx.floor() as isize;
        let y0f = fy.floor() as isize;
        let tx = fx - (x0 as f32);
        let ty = fy - (y0f as f32);
        if tx == 0.0 && ty == 0.0 {
            return (load_px(x0, y0f) as f32) * (1.0 / 256.0);
        }
        let v00 = load_px(x0, y0f) as f32;
        let v10 = if tx > 0.0 { load_px(x0 + 1, y0f) as f32 } else { v00 };
        let v01 = if ty > 0.0 { load_px(x0, y0f + 1) as f32 } else { v00 };
        let v11 = if tx > 0.0 && ty > 0.0 {
            load_px(x0 + 1, y0f + 1) as f32
        } else if tx > 0.0 {
            v10
        } else {
            v01
        };
        let omx = 1.0 - tx;
        let omy = 1.0 - ty;
        let r0 = (omx * v00) + (tx * v10);
        let r1 = (omx * v01) + (tx * v11);
        ((omy * r0) + (ty * r1)) * (1.0 / 256.0)
    };

    let mut refined = vec![[[0.0f32; 2]; MAX_PEAKS_PER_LINE]; n];
    for s in 0..n {
        let cnt = (lines[s].count as usize).min(MAX_PEAKS_PER_LINE);
        if cnt == 0 {
            continue;
        }
        for k in 0..cnt {
            let pk = lines[s].peaks[k];
            let p_pos = pk.pos;
            let px = if is_rows { p_pos } else { s as f32 };
            let py = if is_rows { (y0 + s) as f32 } else { p_pos };
            let mut out_x = px;
            let mut out_y = py;

            let mut cur_s = s;
            let mut cur_pos = p_pos;
            let mut b_s = s;
            let mut b_pos = p_pos;
            let mut found_b = false;
            for d in 1..=4usize {
                if s < d {
                    break;
                }
                let ns = s - d;
                let ncnt = (lines[ns].count as usize).min(MAX_PEAKS_PER_LINE);
                if ncnt == 0 {
                    continue;
                }
                let mut best_ad = 1e30f32;
                let mut best_np = 0.0f32;
                let mut any_np = false;
                for j in 0..ncnt {
                    let np = lines[ns].peaks[j].pos;
                    let ad = (np - cur_pos).abs();
                    if !any_np || ad < best_ad {
                        best_ad = ad;
                        best_np = np;
                        any_np = true;
                    }
                }
                if !any_np {
                    continue;
                }
                let dp = best_np - cur_pos;
                let ds = (cur_s - ns) as f32;
                if (dp * dp) + (ds * ds) > max_step2 {
                    break;
                }
                cur_s = ns;
                cur_pos = best_np;
                b_s = ns;
                b_pos = best_np;
                found_b = true;
            }

            cur_s = s;
            cur_pos = p_pos;
            let mut f_s = s;
            let mut f_pos = p_pos;
            let mut found_f = false;
            for d in 1..=4usize {
                let ns = s + d;
                if ns >= n {
                    break;
                }
                let ncnt = (lines[ns].count as usize).min(MAX_PEAKS_PER_LINE);
                if ncnt == 0 {
                    continue;
                }
                let mut best_ad = 1e30f32;
                let mut best_np = 0.0f32;
                let mut any_np = false;
                for j in 0..ncnt {
                    let np = lines[ns].peaks[j].pos;
                    let ad = (np - cur_pos).abs();
                    if !any_np || ad < best_ad {
                        best_ad = ad;
                        best_np = np;
                        any_np = true;
                    }
                }
                if !any_np {
                    continue;
                }
                let dp = best_np - cur_pos;
                let ds = (ns - cur_s) as f32;
                if (dp * dp) + (ds * ds) > max_step2 {
                    break;
                }
                cur_s = ns;
                cur_pos = best_np;
                f_s = ns;
                f_pos = best_np;
                found_f = true;
            }

            let (bx, by, fx, fy, tx, ty) = if is_rows {
                (
                    p_pos - b_pos,
                    (s - b_s) as f32,
                    f_pos - p_pos,
                    (f_s - s) as f32,
                    f_pos - b_pos,
                    (f_s - b_s) as f32,
                )
            } else {
                (
                    (s - b_s) as f32,
                    p_pos - b_pos,
                    (f_s - s) as f32,
                    f_pos - p_pos,
                    (f_s - b_s) as f32,
                    f_pos - b_pos,
                )
            };

            let mut do_refine = true;
            if found_b && found_f {
                let bl = ((bx * bx) + (by * by)).sqrt();
                let fl = ((fx * fx) + (fy * fy)).sqrt();
                if bl >= 1.0 && fl >= 1.0 && ((bx * fx) + (by * fy)) < (0.55 * bl * fl) {
                    do_refine = false;
                }
            }
            let tl = ((tx * tx) + (ty * ty)).sqrt();
            if tl < 1.2 {
                do_refine = false;
            }

            if do_refine {
                let mut nx = (-ty) / tl;
                let mut ny = tx / tl;
                if ny.abs() < 0.05 {
                    nx = if nx >= 0.0 { 1.0 } else { -1.0 };
                    ny = 0.0;
                } else if nx.abs() < 0.05 {
                    nx = 0.0;
                    ny = if ny >= 0.0 { 1.0 } else { -1.0 };
                }
                let fw = pk.fwhm;
                let kern = if fw <= fw_fine {
                    &kernels[0]
                } else if fw <= fw_mid {
                    &kernels[1]
                } else {
                    &kernels[2]
                };
                let rad_i = kern.rad as isize;
                let ix = px.round() as isize;
                let iy = py.round() as isize;
                let curv_floor = (if fw > fw_mid { -0.8 } else { -2.0 }) * curv_scale;

                let is_sat_plateau = |cx: isize, cy: isize| -> bool {
                    const SAT_Q8: u16 = 250 << 8;
                    fw >= fw_sat
                        && load_px(cx, cy) >= SAT_Q8
                        && ((load_px(cx - 1, cy) >= SAT_Q8 && load_px(cx + 1, cy) >= SAT_Q8)
                            || (load_px(cx, cy - 1) >= SAT_Q8 && load_px(cx, cy + 1) >= SAT_Q8))
                };

                let eval_1d_luma_at = |cx: isize, cy: isize| -> Option<(f32, f32)> {
                    if !hi_res || y_stride == 0 {
                        return None;
                    }
                    let margin = rad_i + 6;
                    if cx < margin || cx + margin >= w_i || cy - margin < y_up0_i || cy + margin >= y_up1_i {
                        return None;
                    }
                    let rc = load_px(cx, cy);
                    if rc == 0 || rc >= (245 << 8) {
                        return None;
                    }
                    let fcx = cx as f32;
                    let fcy = cy as f32;
                    let yc = load_y_px(cx, cy);
                    if yc >= 245.0 {
                        return None;
                    }
                    let yn1 = sample_y_bilinear(fcx - nx, fcy - ny);
                    let yp1 = sample_y_bilinear(fcx + nx, fcy + ny);
                    let yn2 = sample_y_bilinear(fcx - 2.0 * nx, fcy - 2.0 * ny);
                    let yp2 = sample_y_bilinear(fcx + 2.0 * nx, fcy + 2.0 * ny);
                    if yn1.max(yp1).max(yn2.max(yp2)) >= 250.0 {
                        return None;
                    }
                    let d1 = (rad_i + 2) as f32;
                    let d2 = (rad_i + 6) as f32;
                    let yl1 = sample_y_bilinear(fcx - d1 * nx, fcy - d1 * ny);
                    let yl2 = sample_y_bilinear(fcx - d2 * nx, fcy - d2 * ny);
                    let yr1 = sample_y_bilinear(fcx + d1 * nx, fcy + d1 * ny);
                    let yr2 = sample_y_bilinear(fcx + d2 * nx, fcy + d2 * ny);
                    let sh_l = yl1.min(yl2);
                    let sh_r = yr1.min(yr2);
                    let sh_max = sh_l.max(sh_r);
                    if yc < sh_max + 20.0
                        || (sh_l - sh_r).abs() > 18.0
                        || (yl1 - yl2).abs() > 16.0
                        || (yr1 - yr2).abs() > 16.0
                    {
                        return None;
                    }
                    let bg_l = 0.5 * (yl1 + yl2);
                    let bg_r = 0.5 * (yr1 + yr2);
                    let slope = (bg_r - bg_l) / (d1 + d2);
                    let mut r1 = 0.0f32;
                    let mut r2 = 0.0f32;
                    for i in 0..kern.klen {
                        let s_tap = (i as isize - rad_i) as f32;
                        let sx = fcx + (s_tap * nx);
                        let sy = fcy + (s_tap * ny);
                        let v = sample_y_bilinear(sx, sy) - (slope * s_tap);
                        r1 += v * kern.g1[i];
                        r2 += v * kern.g2[i];
                    }
                    let y_curv_floor = curv_floor * 0.5;
                    if r2 >= y_curv_floor || r2 >= -1e-4 {
                        return None;
                    }
                    let t = (-r1) / r2;
                    Some((t * nx, t * ny))
                };

                let eval_1d_at = |cx: isize, cy: isize| -> Option<(f32, f32)> {
                    if cx < rad_i || cy < rad_i || cx + rad_i >= w_i || cy + rad_i >= h_i {
                        return None;
                    }
                    if is_sat_plateau(cx, cy) {
                        return None;
                    }
                    if let Some(res_y) = eval_1d_luma_at(cx, cy) {
                        return Some(res_y);
                    }
                    let mut r1 = 0.0f32;
                    let mut r2 = 0.0f32;
                    let fcx = cx as f32;
                    let fcy = cy as f32;
                    for i in 0..kern.klen {
                        let s_tap = (i as isize - rad_i) as f32;
                        let sx = fcx + (s_tap * nx);
                        let sy = fcy + (s_tap * ny);
                        let v = sample_bilinear(sx, sy);
                        r1 += v * kern.g1[i];
                        r2 += v * kern.g2[i];
                    }
                    if r2 >= curv_floor || r2 >= -1e-4 {
                        return None;
                    }
                    let t = (-r1) / r2;
                    Some((t * nx, t * ny))
                };

                if let Some((dx, dy)) = eval_1d_at(ix, iy) {
                    let mut cand_x = (ix as f32) + dx;
                    let mut cand_y = (iy as f32) + dy;
                    let mut step_ok = true;
                    if dx.abs() > 0.55 || dy.abs() > 0.55 {
                        let ix2 = cand_x.round() as isize;
                        let iy2 = cand_y.round() as isize;
                        if (ix2 != ix || iy2 != iy)
                            && (ix2 - ix).abs() <= max_recenter
                            && (iy2 - iy).abs() <= max_recenter
                        {
                            if let Some((dx2, dy2)) = eval_1d_at(ix2, iy2) {
                                cand_x = (ix2 as f32) + dx2;
                                cand_y = (iy2 as f32) + dy2;
                            } else {
                                step_ok = false;
                            }
                        }
                    }
                    if step_ok && (cand_x - px).abs() <= max_shift && (cand_y - py).abs() <= max_shift {
                        out_x = cand_x;
                        out_y = cand_y;
                    }
                }
            }
            refined[s][k] = [out_x, out_y];
        }
    }
    for (lp, rf) in lines.iter_mut().zip(refined.iter()) {
        let cnt = (lp.count as usize).min(MAX_PEAKS_PER_LINE);
        for k in 0..cnt {
            lp.peaks[k].steger_x = rf[k][0];
            lp.peaks[k].steger_y = rf[k][1];
        }
    }
}

/// Computes local stripe contour unit normals `[nx, ny, mode]` in `O(N)` from adjacent contour points:
///   - `mode = +1.0`: valid smooth contour normal `(nx, ny)` for 1D directional Gaussian ridge refinement
///   - `mode = -1.0`: sharp corner / 90-degree elbow or degenerate chord (preserve unrefined vertex)
///   - `mode =  0.0`: isolated single point (`pts.len() == 1`, synthetic unit test fallback)
#[cfg(test)]
fn compute_contour_normals(pts: &[[f32; 2]], sc: f32, out_normals: &mut Vec<[f32; 3]>) {
    out_normals.clear();
    let n = pts.len();
    out_normals.reserve(n);
    if n < 2 {
        out_normals.resize(n, [0.0, 0.0, 0.0]);
        return;
    }
    let max_step = 6.0 * sc;
    let max_step2 = max_step * max_step;
    for i in 0..n {
        let mut i0 = i;
        let min_i = i.saturating_sub(4);
        while i0 > min_i {
            let dx = pts[i0][0] - pts[i0 - 1][0];
            let dy = pts[i0][1] - pts[i0 - 1][1];
            if dx * dx + dy * dy > max_step2 {
                break;
            }
            i0 -= 1;
        }
        let mut i1 = i;
        let max_i = (i + 4).min(n - 1);
        while i1 < max_i {
            let dx = pts[i1 + 1][0] - pts[i1][0];
            let dy = pts[i1 + 1][1] - pts[i1][1];
            if dx * dx + dy * dy > max_step2 {
                break;
            }
            i1 += 1;
        }
        if i0 < i && i1 > i {
            let bx = pts[i][0] - pts[i0][0];
            let by = pts[i][1] - pts[i0][1];
            let fx = pts[i1][0] - pts[i][0];
            let fy = pts[i1][1] - pts[i][1];
            let bl = (bx * bx + by * by).sqrt();
            let fl = (fx * fx + fy * fy).sqrt();
            if bl >= 1.0 && fl >= 1.0 && (bx * fx + by * fy) < 0.55 * bl * fl {
                out_normals.push([0.0, 0.0, -1.0]);
                continue;
            }
        }
        let tx = pts[i1][0] - pts[i0][0];
        let ty = pts[i1][1] - pts[i0][1];
        let tl = (tx * tx + ty * ty).sqrt();
        if tl < 1.2 {
            out_normals.push([0.0, 0.0, -1.0]);
            continue;
        }
        let mut nx = -ty / tl;
        let mut ny = tx / tl;
        if ny.abs() < 0.05 {
            nx = if nx >= 0.0 { 1.0 } else { -1.0 };
            ny = 0.0;
        } else if nx.abs() < 0.05 {
            nx = 0.0;
            ny = if ny >= 0.0 { 1.0 } else { -1.0 };
        }
        out_normals.push([nx, ny, 1.0]);
    }
}

/// FWHM-adaptive multi-scale 1D Directional Normal-Steger sub-pixel ridge refinement over Q8.8 response
/// (used by standalone synthetic Steger unit tests).
#[cfg(test)]
fn refine_steger_hessian_adaptive(
    resp: &RespView<'_>,
    w: usize,
    h: usize,
    pts: &mut [[f32; 2]],
    fwhms: &[f32],
    base_sigma: f32,
    hi_scale: f32,
) {
    let sc = hi_scale.clamp(1.0, 2.5);
    let (kernels, fw_fine, fw_mid, fw_sat, curv_scale) = build_steger_params(base_sigma, hi_scale);
    let w_i = w as isize;
    let h_i = h as isize;
    let mut normals = Vec::new();
    compute_contour_normals(pts, sc, &mut normals);

    let load_px = |x: isize, y: isize| -> u16 {
        if x < 0 || x >= w_i || y < 0 || y >= h_i {
            0
        } else {
            resp.get(x as usize, y as usize)
        }
    };

    let sample_bilinear = |fx: f32, fy: f32| -> f32 {
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);
        if tx == 0.0 && ty == 0.0 {
            return (load_px(x0, y0) as f32) * (1.0 / 256.0);
        }
        let v00 = load_px(x0, y0) as f32;
        let v10 = if tx > 0.0 { load_px(x0 + 1, y0) as f32 } else { v00 };
        let v01 = if ty > 0.0 { load_px(x0, y0 + 1) as f32 } else { v00 };
        let v11 = if tx > 0.0 && ty > 0.0 {
            load_px(x0 + 1, y0 + 1) as f32
        } else if tx > 0.0 {
            v10
        } else {
            v01
        };
        let omx = 1.0 - tx;
        let omy = 1.0 - ty;
        let r0 = (omx * v00) + (tx * v10);
        let r1 = (omx * v01) + (tx * v11);
        ((omy * r0) + (ty * r1)) * (1.0 / 256.0)
    };

    for ((pt, &fw), &nm) in pts.iter_mut().zip(fwhms.iter()).zip(normals.iter()) {
        if nm[2] < 0.0 {
            continue;
        }
        let k = if fw <= fw_fine {
            &kernels[0]
        } else if fw <= fw_mid {
            &kernels[1]
        } else {
            &kernels[2]
        };
        let rad_i = k.rad as isize;
        let orig_x = pt[0];
        let orig_y = pt[1];
        let ix = orig_x.round() as isize;
        let iy = orig_y.round() as isize;
        let curv_floor = (if fw > fw_mid { -0.8 } else { -2.0 }) * curv_scale;

        let is_sat_plateau = |cx: usize, cy: usize| -> bool {
            const SAT_Q8: u16 = 250 << 8;
            fw >= fw_sat
                && resp.get(cx, cy) >= SAT_Q8
                && ((resp.get(cx - 1, cy) >= SAT_Q8 && resp.get(cx + 1, cy) >= SAT_Q8)
                    || (resp.get(cx, cy - 1) >= SAT_Q8 && resp.get(cx, cy + 1) >= SAT_Q8))
        };

        if nm[2] > 0.0 {
            let nx = nm[0];
            let ny = nm[1];
            let eval_1d_at = |cx: isize, cy: isize| -> Option<(f32, f32)> {
                if cx < rad_i || cy < rad_i || cx + rad_i >= w_i || cy + rad_i >= h_i {
                    return None;
                }
                if is_sat_plateau(cx as usize, cy as usize) {
                    return None;
                }
                let mut r1 = 0.0f32;
                let mut r2 = 0.0f32;
                let fcx = cx as f32;
                let fcy = cy as f32;
                for i in 0..k.klen {
                    let s = (i as isize - rad_i) as f32;
                    let sx = fcx + (s * nx);
                    let sy = fcy + (s * ny);
                    let v = sample_bilinear(sx, sy);
                    r1 += v * k.g1[i];
                    r2 += v * k.g2[i];
                }
                if r2 >= curv_floor || r2 >= -1e-4 {
                    return None;
                }
                let t = (-r1) / r2;
                Some((t * nx, t * ny))
            };

            let Some((dx, dy)) = eval_1d_at(ix, iy) else {
                continue;
            };
            let mut cand_x = (ix as f32) + dx;
            let mut cand_y = (iy as f32) + dy;
            if dx.abs() > 0.55 || dy.abs() > 0.55 {
                let ix2 = cand_x.round() as isize;
                let iy2 = cand_y.round() as isize;
                if (ix2 != ix || iy2 != iy) && (ix2 - ix).abs() <= 1 && (iy2 - iy).abs() <= 1 {
                    let Some((dx2, dy2)) = eval_1d_at(ix2, iy2) else {
                        continue;
                    };
                    cand_x = (ix2 as f32) + dx2;
                    cand_y = (iy2 as f32) + dy2;
                }
            }
            if (cand_x - orig_x).abs() <= 0.65 && (cand_y - orig_y).abs() <= 0.65 {
                pt[0] = cand_x;
                pt[1] = cand_y;
            }
            continue;
        }

        // Single isolated point fallback (`pts.len() == 1` unit tests):
        let eval_2d_at = |cx: isize, cy: isize| -> Option<(f32, f32)> {
            if cx < rad_i || cy < rad_i || cx + rad_i >= w_i || cy + rad_i >= h_i {
                return None;
            }
            if is_sat_plateau(cx as usize, cy as usize) {
                return None;
            }
            let mut rx = 0.0f32;
            let mut ry = 0.0f32;
            let mut rxx = 0.0f32;
            let mut rxy = 0.0f32;
            let mut ryy = 0.0f32;
            let x0 = (cx - rad_i) as usize;
            for dy in 0..k.klen {
                let yy = (cy + dy as isize - rad_i) as usize;
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                for dx in 0..k.klen {
                    let v = resp.get(x0 + dx, yy) as f32 * (1.0 / 256.0);
                    s0 += v * k.g0[dx];
                    s1 += v * k.g1[dx];
                    s2 += v * k.g2[dx];
                }
                rx += s1 * k.g0[dy];
                ry += s0 * k.g1[dy];
                rxx += s2 * k.g0[dy];
                rxy += s1 * k.g1[dy];
                ryy += s0 * k.g2[dy];
            }
            let tr = rxx + ryy;
            let diff = rxx - ryy;
            let disc = (diff * diff + 4.0 * rxy * rxy).sqrt();
            let lambda_min = 0.5 * (tr - disc);
            let lambda_max = 0.5 * (tr + disc);
            if lambda_min >= curv_floor || lambda_min.abs() <= 2.0 * lambda_max.abs() {
                return None;
            }
            let (vx, vy) = if diff >= 0.0 {
                (-rxy, 0.5 * (diff + disc))
            } else {
                (0.5 * (-diff + disc), -rxy)
            };
            let vlen = (vx * vx + vy * vy).sqrt();
            if vlen < 1e-6 {
                return None;
            }
            let nx = vx / vlen;
            let ny = vy / vlen;
            let num = rx * nx + ry * ny;
            let den = rxx * nx * nx + 2.0 * rxy * nx * ny + ryy * ny * ny;
            if den >= -1e-4 {
                return None;
            }
            let t = -num / den;
            Some((t * nx, t * ny))
        };

        let Some((dx, dy)) = eval_2d_at(ix, iy) else {
            continue;
        };
        let mut cand_x = ix as f32 + dx;
        let mut cand_y = iy as f32 + dy;
        if dx.abs() > 0.55 || dy.abs() > 0.55 {
            let ix2 = cand_x.round() as isize;
            let iy2 = cand_y.round() as isize;
            if (ix2 != ix || iy2 != iy) && (ix2 - ix).abs() <= 1 && (iy2 - iy).abs() <= 1 {
                let Some((dx2, dy2)) = eval_2d_at(ix2, iy2) else {
                    continue;
                };
                cand_x = ix2 as f32 + dx2;
                cand_y = iy2 as f32 + dy2;
            }
        }
        if (cand_x - orig_x).abs() <= 0.65 && (cand_y - orig_y).abs() <= 0.65 {
            pt[0] = cand_x;
            pt[1] = cand_y;
        }
    }
}

const MAX_VITERBI_STATES: usize = 12;

#[derive(Clone, Copy, Default)]
struct LineSlot {
    count: u8,
    cids: [u16; MAX_VITERBI_STATES],
    peaks: [ScanPeak; MAX_VITERBI_STATES],
    is_virtual: [bool; MAX_VITERBI_STATES],
}

/// Compact L2-resident Stage C / Viterbi slot used ONLY for high-resolution (`> 2048`)
/// frames: `52 bytes` vs `~336 bytes` for `LineSlot` (`6.5x` smaller, `~208 KB` for 4000
/// scanlines so it fits completely inside a Cortex-A715 L2 cache). `pt_idx == u16::MAX`
/// encodes a virtual carry-forward gap state.
#[derive(Clone, Copy)]
struct CompactLineSlot {
    count: u8,
    cids: [u16; MAX_VITERBI_STATES],
    pt_idx: [u16; MAX_VITERBI_STATES],
}

impl Default for CompactLineSlot {
    fn default() -> Self {
        Self {
            count: 0,
            cids: [0; MAX_VITERBI_STATES],
            pt_idx: [u16::MAX; MAX_VITERBI_STATES],
        }
    }
}

/// Persistent single non-PRIME `BIG` helper thread used ONLY on high-res (`> 2048`) GPU frames
/// to run `col_peaks` unpack + `extract_adaptive_contour(col)` concurrently with `rowC`.
struct HiResColJob {
    col_peaks_u32_ptr: *const u32,
    col_peaks_u32_len: usize,
    col_steger_ptr: *const [f32; 2],
    col_steger_len: usize,
    col_peaks_ptr: *mut LinePeaks,
    w: usize,
    roi_x0: usize,
    roi_x1: usize,
    col_bounds: AxisBounds,
    tol: Tolerances,
    params: LaserParams,
    strong_val_floor: u16,
    scratch_ptr: *mut ContourScratch,
    out_pts_ptr: *mut Vec<[f32; 2]>,
    out_ref_ptr: *mut Vec<[f32; 2]>,
}

// SAFETY: `HiResColJob` is strictly scoped between `start()` and `finish()` on the single
// caller thread (`es-proc`), and points to disjoint buffers from `rowC`.
unsafe impl Send for HiResColJob {}

struct HiResColWorkerShared {
    mu: std::sync::Mutex<(u64, Option<HiResColJob>, bool)>,
    cv_start: std::sync::Condvar,
    cv_done: std::sync::Condvar,
    done_mu: std::sync::Mutex<()>,
    done: std::sync::atomic::AtomicBool,
    score_bits: std::sync::atomic::AtomicU32,
}

struct HighResColWorker {
    shared: std::sync::Arc<HiResColWorkerShared>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(target_os = "android")]
fn pin_current_thread_to_big_non_prime(name: &str) {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        fn pthread_self() -> usize;
        fn pthread_setname_np(thread: usize, name: *const std::ffi::c_char) -> i32;
    }
    let mut caps = [(0usize, 0u32); 16];
    let mut n_cpu = 0usize;
    let mut min_cap = u32::MAX;
    let mut max_cap = 0u32;
    for cpu in 0..16usize {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
        if let Ok(s) = std::fs::read_to_string(&path) {
            if let Ok(cap) = s.trim().parse::<u32>() {
                caps[n_cpu] = (cpu, cap);
                n_cpu += 1;
                min_cap = min_cap.min(cap);
                max_cap = max_cap.max(cap);
            }
        }
    }
    // Select strictly middle BIG tier (min_cap < cap < max_cap), keeping PRIME idle.
    let mut mask: u64 = 0;
    for &(cpu, cap) in &caps[..n_cpu] {
        if cap > min_cap && cap < max_cap && cpu < 64 {
            mask |= 1u64 << cpu;
        }
    }
    if mask == 0 {
        for &(cpu, cap) in &caps[..n_cpu] {
            if cap > min_cap && cpu < 64 {
                mask |= 1u64 << cpu;
            }
        }
    }
    unsafe {
        if let Ok(cname) = std::ffi::CString::new(name) {
            let _ = pthread_setname_np(pthread_self(), cname.as_ptr());
        }
        if mask != 0 {
            let _ = sched_setaffinity(0, std::mem::size_of::<u64>(), &mask as *const u64);
        }
        let _ = setpriority(0, 0, -4);
    }
    log::info!("HighResColWorker [{}]: pinned BIG mask=0x{:x} (non-PRIME, nice=-4)", name, mask);
}

impl HighResColWorker {
    fn new() -> Self {
        let shared = std::sync::Arc::new(HiResColWorkerShared {
            mu: std::sync::Mutex::new((0u64, None, false)),
            cv_start: std::sync::Condvar::new(),
            cv_done: std::sync::Condvar::new(),
            done_mu: std::sync::Mutex::new(()),
            done: std::sync::atomic::AtomicBool::new(true),
            score_bits: std::sync::atomic::AtomicU32::new(0),
        });
        let s = std::sync::Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("es-hires-colc".into())
            .spawn(move || {
                #[cfg(target_os = "android")]
                pin_current_thread_to_big_non_prime("es-hires-colc");
                let mut seen_gen = 0u64;
                loop {
                    let job = {
                        let mut g = s.mu.lock().unwrap();
                        while g.0 == seen_gen && !g.2 {
                            g = s.cv_start.wait(g).unwrap();
                        }
                        if g.2 {
                            return;
                        }
                        seen_gen = g.0;
                        g.1.take()
                    };
                    if let Some(job) = job {
                        let score = unsafe {
                            let col_peaks_u32 = std::slice::from_raw_parts(
                                job.col_peaks_u32_ptr,
                                job.col_peaks_u32_len,
                            );
                            let col_steger = std::slice::from_raw_parts(
                                job.col_steger_ptr,
                                job.col_steger_len,
                            );
                            let col_peaks = std::slice::from_raw_parts_mut(job.col_peaks_ptr, job.w);
                            let stride = crate::gpu_laser::PEAKS_STRIDE_U32;
                            for lp in &mut col_peaks[0..job.roi_x0] {
                                lp.clear();
                            }
                            if job.roi_x0 < job.roi_x1 {
                                unpack_gpu_peaks_slice(
                                    &col_peaks_u32[job.roi_x0 * stride..job.roi_x1 * stride],
                                    &col_steger[job.roi_x0 * MAX_PEAKS_PER_LINE..job.roi_x1 * MAX_PEAKS_PER_LINE],
                                    &mut col_peaks[job.roi_x0..job.roi_x1],
                                );
                            }
                            for lp in &mut col_peaks[job.roi_x1..job.w] {
                                lp.clear();
                            }
                            extract_adaptive_contour(
                                col_peaks,
                                0,
                                false,
                                job.col_bounds,
                                &job.tol,
                                &job.params,
                                job.strong_val_floor,
                                true,
                                &mut *job.scratch_ptr,
                                &mut *job.out_pts_ptr,
                                &mut *job.out_ref_ptr,
                            )
                        };
                        s.score_bits.store(score.to_bits(), std::sync::atomic::Ordering::Relaxed);
                        s.done.store(true, std::sync::atomic::Ordering::Release);
                        let _d = s.done_mu.lock().unwrap();
                        s.cv_done.notify_one();
                    }
                }
            })
            .ok();
        Self { shared, handle }
    }

    unsafe fn start(&mut self, job: HiResColJob) {
        if self.handle.is_none() {
            // Thread spawn fallback (unreachable on Linux/Android): run inline.
            let score = unsafe {
                let col_peaks_u32 = std::slice::from_raw_parts(job.col_peaks_u32_ptr, job.col_peaks_u32_len);
                let col_steger = std::slice::from_raw_parts(job.col_steger_ptr, job.col_steger_len);
                let col_peaks = std::slice::from_raw_parts_mut(job.col_peaks_ptr, job.w);
                let stride = crate::gpu_laser::PEAKS_STRIDE_U32;
                for lp in &mut col_peaks[0..job.roi_x0] {
                    lp.clear();
                }
                if job.roi_x0 < job.roi_x1 {
                    unpack_gpu_peaks_slice(
                        &col_peaks_u32[job.roi_x0 * stride..job.roi_x1 * stride],
                        &col_steger[job.roi_x0 * MAX_PEAKS_PER_LINE..job.roi_x1 * MAX_PEAKS_PER_LINE],
                        &mut col_peaks[job.roi_x0..job.roi_x1],
                    );
                }
                for lp in &mut col_peaks[job.roi_x1..job.w] {
                    lp.clear();
                }
                extract_adaptive_contour(
                    col_peaks,
                    0,
                    false,
                    job.col_bounds,
                    &job.tol,
                    &job.params,
                    job.strong_val_floor,
                    true,
                    &mut *job.scratch_ptr,
                    &mut *job.out_pts_ptr,
                    &mut *job.out_ref_ptr,
                )
            };
            self.shared.score_bits.store(score.to_bits(), std::sync::atomic::Ordering::Relaxed);
            self.shared.done.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        self.shared.done.store(false, std::sync::atomic::Ordering::Release);
        {
            let mut g = self.shared.mu.lock().unwrap();
            g.0 = g.0.wrapping_add(1);
            g.1 = Some(job);
        }
        self.shared.cv_start.notify_one();
    }

    fn finish(&mut self) -> f32 {
        let mut spins = 0u32;
        while !self.shared.done.load(std::sync::atomic::Ordering::Acquire) {
            if spins >= 4000 {
                let mut d = self.shared.done_mu.lock().unwrap();
                while !self.shared.done.load(std::sync::atomic::Ordering::Acquire) {
                    d = self.shared.cv_done.wait(d).unwrap();
                }
                break;
            }
            spins += 1;
            std::hint::spin_loop();
        }
        f32::from_bits(self.shared.score_bits.load(std::sync::atomic::Ordering::Relaxed))
    }
}

impl Drop for HighResColWorker {
    fn drop(&mut self) {
        {
            let mut g = self.shared.mu.lock().unwrap();
            g.2 = true;
        }
        self.shared.cv_start.notify_one();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Default)]
struct CandidateChain {
    points: Vec<(usize, ScanPeak)>,
    strong_count: usize,
    sum_val: f32,
    sum_fwhm: f32,
    last_line: usize,
    last_pos: f32,
}

/// Resolution gate separating the confirmed `<= 2048` (`1920x1440` and below) laser code path
/// from the bit-exact high-resolution (`4000x3000` / `4080x3060`) optimized code path.
const HIGH_RES_LASER_OPT_MIN_DIM: usize = 2048;

const STAGE_A_BINS: usize = 512;
const STAGE_A_NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Default)]
struct OpenChain {
    cid: u32,
    last_line: u32,
    last_pos: f32,
    limit: f32,
}

/// Contiguous L1-friendly open-chain record stored inside each 1D spatial bin for high-res
/// (`max(w, h) > 2048`) Stage A matching.
#[derive(Clone, Copy, Default)]
struct BinOpenEntry {
    cid: u32,
    last_line: u32,
    last_pos: f32,
}

/// Zero-allocation reusable scratch owned by `LaserDetector` for `extract_adaptive_contour`
/// (eliminates ~920 KB/frame of `LineSlot`, `CandidateChain`, Viterbi `backptr`, and Stage D
/// temporary heap allocations).
#[derive(Default)]
struct ContourScratch {
    chain_pool: Vec<CandidateChain>,
    // Confirmed lower-res (`<= 2048`) Stage A buffers:
    open_chains: Vec<OpenChain>,
    chain_used: Vec<bool>,
    // High-res (`> 2048`) contiguous 1D spatial-bin Stage A & compact Stage C buffers:
    stage_a_bins: Vec<Vec<BinOpenEntry>>,
    stage_a_max_bin: usize,
    compact_slots: Vec<CompactLineSlot>,
    chain_norm: Vec<f32>,
    valid_ids: Vec<usize>,
    chain_scores: Vec<f32>,
    slots: Vec<LineSlot>,
    dirty_slots: Vec<usize>,
    order: Vec<usize>,
    occ_lines: Vec<usize>,
    backptr: Vec<[u8; MAX_VITERBI_STATES]>,
    chosen: Vec<u8>,
    prim_lines: Vec<(usize, u16, ScanPeak)>,
    prim_keep: Vec<bool>,
    kept_win_count: Vec<usize>,
    win_first_s: Vec<usize>,
    win_last_s: Vec<usize>,
    win_first_pos: Vec<f32>,
    win_last_pos: Vec<f32>,
    primary_vid: Vec<u16>,
    primary_pos: Vec<f32>,
    primary_fwhm: Vec<f32>,
    primary_val: Vec<f32>,
    cand_order: Vec<usize>,
    recover_whole: Vec<bool>,
    claimed_gaps: Vec<(usize, usize, usize, usize)>,
    ov_bids: Vec<(u16, usize)>,
    recovered_vids: Vec<usize>,
}

#[derive(Clone, Copy)]
struct AxisBounds {
    lo: usize,
    hi: usize,
    lo_cropped: bool,
    hi_cropped: bool,
}

impl AxisBounds {
    #[cfg(test)]
    fn full(len: usize) -> Self {
        Self { lo: 0, hi: len, lo_cropped: false, hi_cropped: false }
    }

    fn from_roi_cols(roi: &Roi, n_rows: usize, w: usize) -> Self {
        let (mut x0, mut x1) = (w, 0usize);
        for &(a, b) in &roi.spans[..n_rows.min(roi.spans.len())] {
            let a = (a as usize).min(w);
            let b = (b as usize).min(w);
            if b > a {
                x0 = x0.min(a);
                x1 = x1.max(b);
            }
        }
        if x0 >= x1 {
            x0 = 0;
            x1 = w;
        }
        Self {
            lo: x0,
            hi: x1,
            lo_cropped: x0 >= 16,
            hi_cropped: x1 + 16 <= w,
        }
    }
}

/// Adaptive Contour Extraction over Top-6 multi-peak scanlines:
///
/// 1. **Multi-peak chain linking with hysteresis**: links up to 6 candidate peaks per scanline
///    into continuous spatial chains; low-SNR dark-surface continuations attach cleanly to a
///    strong-seeded chain while unseeded dim noise is pruned completely.
/// 2. **1-D Viterbi DP overlap resolution**: whenever a specular bounce or concave double
///    reflection overlaps the primary laser stripe on the same scanlines, global DP chooses the
///    longest, sharpest continuous contour—rejecting brighter ghost reflections while switching
///    cleanly across genuine depth step discontinuities.
/// 3. **Oblique-baseline multi-surface overlap recovery**: when a phone-mounted laser emitter is
///    laterally offset along the stripe axis (`Y_L != 0`), a foreground object casts its shadow
///    shifted diagonally along the background wall so BOTH the foreground surface and the wall
///    directly behind it illuminate the exact same camera scanlines. Recovering chains backed by
///    a partial Viterbi win, a ray-conservation shadow gap on the overlapping background chain,
///    or a cropped 3D Scan Box ROI preserves foreground objects while continuing to reject
///    unshadowed specular bounces.
#[allow(clippy::too_many_arguments)]
fn extract_adaptive_contour(
    lines: &[LinePeaks],
    line_offset: usize,
    rows: bool,
    axis_bounds: AxisBounds,
    tol: &Tolerances,
    p: &LaserParams,
    strong_val_floor: u16,
    use_high_res_fast: bool,
    scratch: &mut ContourScratch,
    out_pts: &mut Vec<[f32; 2]>,
    out_ref_pts: &mut Vec<[f32; 2]>,
) -> f32 {
    out_pts.clear();
    out_ref_pts.clear();
    let n_lines = lines.len();
    if n_lines < p.min_points {
        return 0.0;
    }

    let max_gap_u = tol.max_gap.ceil().max(1.0) as usize;
    let mut n_chains = 0usize;

    if !use_high_res_fast {
        // Confirmed lower-resolution (`<= 2048`) Stage A: exact original open-chain matcher.
        scratch.open_chains.clear();
        for (local_s, lp) in lines.iter().enumerate() {
            let pks = lp.slice();
            if pks.is_empty() {
                continue;
            }
            let local_s_u = local_s as u32;
            let mut write_oi = 0usize;
            for read_oi in 0..scratch.open_chains.len() {
                let mut oc = scratch.open_chains[read_oi];
                let gap_u = local_s.saturating_sub(oc.last_line as usize);
                if gap_u <= max_gap_u {
                    oc.limit = tol.dy_step + 0.6 * (gap_u as f32);
                    scratch.open_chains[write_oi] = oc;
                    write_oi += 1;
                }
            }
            scratch.open_chains.truncate(write_oi);

            let mut pk_assigned = [false; MAX_PEAKS_PER_LINE];
            let n_open = scratch.open_chains.len();
            scratch.chain_used.clear();
            scratch.chain_used.resize(n_open, false);

            if n_open > 0 {
                loop {
                    let mut best_dist = f32::INFINITY;
                    let mut best_pi = usize::MAX;
                    let mut best_oi = usize::MAX;
                    for (pi, pk) in pks.iter().enumerate() {
                        if pk_assigned[pi] {
                            continue;
                        }
                        let pos = pk.pos;
                        for oi in 0..n_open {
                            if scratch.chain_used[oi] {
                                continue;
                            }
                            let oc = scratch.open_chains[oi];
                            let d = (pos - oc.last_pos).abs();
                            if d <= oc.limit && d < best_dist {
                                best_dist = d;
                                best_pi = pi;
                                best_oi = oi;
                            }
                        }
                    }
                    if best_pi == usize::MAX {
                        break;
                    }
                    pk_assigned[best_pi] = true;
                    scratch.chain_used[best_oi] = true;
                    let pk = pks[best_pi];
                    let cid = scratch.open_chains[best_oi].cid as usize;
                    scratch.open_chains[best_oi].last_line = local_s_u;
                    scratch.open_chains[best_oi].last_pos = pk.pos;
                    let ch = &mut scratch.chain_pool[cid];
                    let is_strong = pk.mass > tol.min_mass && pk.val >= strong_val_floor;
                    ch.points.push((local_s, pk));
                    if is_strong {
                        ch.strong_count += 1;
                    }
                    ch.sum_val += pk.val as f32 * (1.0 / 256.0);
                    ch.sum_fwhm += pk.fwhm;
                    ch.last_line = local_s;
                    ch.last_pos = pk.pos;
                }
            }

            for (pi, &pk) in pks.iter().enumerate() {
                if pk_assigned[pi] {
                    continue;
                }
                let cid = n_chains;
                n_chains += 1;
                let is_strong = pk.mass > tol.min_mass && pk.val >= strong_val_floor;
                if cid < scratch.chain_pool.len() {
                    let ch = &mut scratch.chain_pool[cid];
                    ch.points.clear();
                    ch.points.push((local_s, pk));
                    ch.strong_count = usize::from(is_strong);
                    ch.sum_val = pk.val as f32 * (1.0 / 256.0);
                    ch.sum_fwhm = pk.fwhm;
                    ch.last_line = local_s;
                    ch.last_pos = pk.pos;
                } else {
                    scratch.chain_pool.push(CandidateChain {
                        points: vec![(local_s, pk)],
                        strong_count: usize::from(is_strong),
                        sum_val: pk.val as f32 * (1.0 / 256.0),
                        sum_fwhm: pk.fwhm,
                        last_line: local_s,
                        last_pos: pk.pos,
                    });
                }
                scratch.open_chains.push(OpenChain {
                    cid: cid as u32,
                    last_line: local_s_u,
                    last_pos: pk.pos,
                    limit: 0.0,
                });
            }
        }
    } else {
        // High-resolution (`max(w, h) > 2048`) bit-exact Stage A: contiguous 1D spatial bins
        // (`bin_w = max_limit + 1.0`, zero pointer-chasing, O(1) swap-remove expiry, per-peak
        // 3-bin search + lazy conflict-only re-query, exact `(d, pi, cid)` tie-breaking).
        let max_limit = tol.dy_step + 0.6 * (max_gap_u as f32);
        let bin_w = (max_limit + 1.0).max(1.0);
        let inv_bin_w = 1.0 / bin_w;
        if scratch.stage_a_bins.len() != STAGE_A_BINS {
            scratch.stage_a_bins.resize_with(STAGE_A_BINS, Vec::new);
            scratch.stage_a_max_bin = STAGE_A_BINS - 1;
        }
        let clear_hi = scratch.stage_a_max_bin.min(STAGE_A_BINS - 1);
        for b in &mut scratch.stage_a_bins[..=clear_hi] {
            b.clear();
        }
        scratch.stage_a_max_bin = 0;

        let pos_to_bin = |pos: f32| -> usize {
            if pos <= 0.0 || !pos.is_finite() {
                0
            } else {
                ((pos * inv_bin_w) as usize).min(STAGE_A_BINS - 1)
            }
        };

        let find_best_for_peak = |pos: f32,
                                  local_s: usize,
                                  local_s_u: u32,
                                  min_valid_line: u32,
                                  bins: &mut [Vec<BinOpenEntry>]|
         -> (f32, u32, u16, u16) {
            let b = pos_to_bin(pos);
            let lo = b.saturating_sub(1);
            let hi = (b + 1).min(STAGE_A_BINS - 1);
            let mut best_d = f32::INFINITY;
            let mut best_cid = STAGE_A_NONE;
            let mut best_bin = 0u16;
            let mut best_idx = 0u16;
            for bb in lo..=hi {
                let vec = &mut bins[bb];
                let mut i = 0usize;
                while i < vec.len() {
                    let e = vec[i];
                    if e.last_line == local_s_u {
                        i += 1;
                        continue;
                    }
                    if e.last_line < min_valid_line {
                        vec.swap_remove(i);
                        continue;
                    }
                    let d = (pos - e.last_pos).abs();
                    if d <= max_limit {
                        let gap_u = local_s - (e.last_line as usize);
                        let limit = tol.dy_step + 0.6 * (gap_u as f32);
                        if d <= limit && (d < best_d || (d == best_d && e.cid < best_cid)) {
                            best_d = d;
                            best_cid = e.cid;
                            best_bin = bb as u16;
                            best_idx = i as u16;
                        }
                    }
                    i += 1;
                }
            }
            (best_d, best_cid, best_bin, best_idx)
        };

        for (local_s, lp) in lines.iter().enumerate() {
            let pks = lp.slice();
            if pks.is_empty() {
                continue;
            }
            let local_s_u = local_s as u32;
            let min_valid_line = local_s_u.saturating_sub(max_gap_u as u32);
            let n_pks = pks.len();
            let mut pk_assigned = [false; MAX_PEAKS_PER_LINE];
            let mut pk_best_d = [f32::INFINITY; MAX_PEAKS_PER_LINE];
            let mut pk_best_cid = [STAGE_A_NONE; MAX_PEAKS_PER_LINE];
            let mut pk_best_bin = [0u16; MAX_PEAKS_PER_LINE];
            let mut pk_best_idx = [0u16; MAX_PEAKS_PER_LINE];

            if n_chains > 0 {
                let mut any_match = false;
                for pi in 0..n_pks {
                    let (bd, bc, bb, bi) = find_best_for_peak(
                        pks[pi].pos,
                        local_s,
                        local_s_u,
                        min_valid_line,
                        &mut scratch.stage_a_bins,
                    );
                    pk_best_d[pi] = bd;
                    pk_best_cid[pi] = bc;
                    pk_best_bin[pi] = bb;
                    pk_best_idx[pi] = bi;
                    if bc != STAGE_A_NONE {
                        any_match = true;
                    }
                }
                if any_match {
                    loop {
                        let mut best_dist = f32::INFINITY;
                        let mut best_pi = usize::MAX;
                        let mut best_cid = STAGE_A_NONE;
                        for pi in 0..n_pks {
                            if pk_assigned[pi] || pk_best_cid[pi] == STAGE_A_NONE {
                                continue;
                            }
                            if pk_best_d[pi] < best_dist {
                                best_dist = pk_best_d[pi];
                                best_pi = pi;
                                best_cid = pk_best_cid[pi];
                            }
                        }
                        if best_pi == usize::MAX {
                            break;
                        }
                        pk_assigned[best_pi] = true;
                        let pk = pks[best_pi];
                        let cid = best_cid as usize;
                        let old_b = pk_best_bin[best_pi] as usize;
                        let old_idx = pk_best_idx[best_pi] as usize;
                        let new_b = pos_to_bin(pk.pos);
                        let mut moved_bin = false;
                        let vec = &mut scratch.stage_a_bins[old_b];
                        let actual_idx = if old_idx < vec.len() && vec[old_idx].cid == best_cid {
                            old_idx
                        } else {
                            vec.iter().position(|e| e.cid == best_cid).unwrap()
                        };
                        if new_b == old_b {
                            vec[actual_idx].last_line = local_s_u;
                            vec[actual_idx].last_pos = pk.pos;
                        } else {
                            vec.swap_remove(actual_idx);
                            if new_b > scratch.stage_a_max_bin {
                                scratch.stage_a_max_bin = new_b;
                            }
                            scratch.stage_a_bins[new_b].push(BinOpenEntry {
                                cid: best_cid,
                                last_line: local_s_u,
                                last_pos: pk.pos,
                            });
                            moved_bin = true;
                        }
                        let ch = &mut scratch.chain_pool[cid];
                        let is_strong = pk.mass > tol.min_mass && pk.val >= strong_val_floor;
                        ch.points.push((local_s, pk));
                        if is_strong {
                            ch.strong_count += 1;
                        }
                        ch.sum_val += pk.val as f32 * (1.0 / 256.0);
                        ch.sum_fwhm += pk.fwhm;
                        ch.last_line = local_s;
                        ch.last_pos = pk.pos;

                        // Re-query ONLY unmatched peaks whose best chain was claimed or whose bin mutated.
                        for pi in 0..n_pks {
                            if !pk_assigned[pi]
                                && (pk_best_cid[pi] == best_cid
                                    || (moved_bin && pk_best_bin[pi] as usize == old_b))
                            {
                                let (bd, bc, bb, bi) = find_best_for_peak(
                                    pks[pi].pos,
                                    local_s,
                                    local_s_u,
                                    min_valid_line,
                                    &mut scratch.stage_a_bins,
                                );
                                pk_best_d[pi] = bd;
                                pk_best_cid[pi] = bc;
                                pk_best_bin[pi] = bb;
                                pk_best_idx[pi] = bi;
                            }
                        }
                    }
                }
            }

            for (pi, &pk) in pks.iter().enumerate() {
                if pk_assigned[pi] {
                    continue;
                }
                let cid = n_chains;
                n_chains += 1;
                let is_strong = pk.mass > tol.min_mass && pk.val >= strong_val_floor;
                if cid < scratch.chain_pool.len() {
                    let ch = &mut scratch.chain_pool[cid];
                    ch.points.clear();
                    ch.points.push((local_s, pk));
                    ch.strong_count = usize::from(is_strong);
                    ch.sum_val = pk.val as f32 * (1.0 / 256.0);
                    ch.sum_fwhm = pk.fwhm;
                    ch.last_line = local_s;
                    ch.last_pos = pk.pos;
                } else {
                    scratch.chain_pool.push(CandidateChain {
                        points: vec![(local_s, pk)],
                        strong_count: usize::from(is_strong),
                        sum_val: pk.val as f32 * (1.0 / 256.0),
                        sum_fwhm: pk.fwhm,
                        last_line: local_s,
                        last_pos: pk.pos,
                    });
                }
                let b = pos_to_bin(pk.pos);
                if b > scratch.stage_a_max_bin {
                    scratch.stage_a_max_bin = b;
                }
                scratch.stage_a_bins[b].push(BinOpenEntry {
                    cid: cid as u32,
                    last_line: local_s_u,
                    last_pos: pk.pos,
                });
            }
        }
    }

    let chains = &scratch.chain_pool[..n_chains];

    // Stage B: Keep only long chains anchored by genuine strong laser seeds.
    scratch.valid_ids.clear();
    scratch.chain_scores.clear();
    let mut max_score = 1.0f32;
    for (cid, ch) in chains.iter().enumerate() {
        let len = ch.points.len();
        if len < tol.min_chain {
            continue;
        }
        let min_strong = (tol.min_chain / 3).max(5).min(len);
        if ch.strong_count < min_strong {
            continue;
        }
        let len_f = len as f32;
        let len_term = len_f.powf(1.20);
        let mean_fwhm = (ch.sum_fwhm / len_f).max(1.0);
        let sharp_factor = (4.5 * tol.fwhm_scale / mean_fwhm.max(2.5 * tol.fwhm_scale)).clamp(0.45, 1.15);
        let mean_val = ch.sum_val / len_f;
        let val_factor = (mean_val / 80.0).powf(0.85).clamp(0.40, 2.20);
        let score = len_term * sharp_factor * val_factor;
        if score > max_score {
            max_score = score;
        }
        scratch.valid_ids.push(cid);
        scratch.chain_scores.push(score);
    }
    if scratch.valid_ids.is_empty() {
        return 0.0;
    }

    let push_point = |local_s: usize,
                      pk: ScanPeak,
                      pts: &mut Vec<[f32; 2]>,
                      ref_pts: &mut Vec<[f32; 2]>| {
        let s_abs = (line_offset + local_s) as f32;
        if rows {
            pts.push([pk.pos, s_abs]);
        } else {
            pts.push([s_abs, pk.pos]);
        }
        ref_pts.push([pk.steger_x, pk.steger_y]);
    };

    if use_high_res_fast {
        // High-res (`> 2048`) compact L2-resident Stage C + hoisted-invariant Viterbi DP
        // (52 B `CompactLineSlot` vs 336 B `LineSlot` = 6.5x smaller; 0-ULP bit-exact).
        if scratch.compact_slots.len() < n_lines {
            scratch.compact_slots.resize(n_lines, CompactLineSlot::default());
        }
        for &ds in &scratch.dirty_slots {
            if ds < scratch.compact_slots.len() {
                scratch.compact_slots[ds].count = 0;
            }
        }
        scratch.dirty_slots.clear();

        let mut has_overlap = false;
        let mut min_dirty = n_lines;
        let mut max_dirty = 0usize;
        for (vid_idx, &cid) in scratch.valid_ids.iter().enumerate() {
            let slot_cid = vid_idx as u16;
            for (pi, &(local_s, _pk)) in chains[cid].points.iter().enumerate() {
                let sl = &mut scratch.compact_slots[local_s];
                let k = sl.count as usize;
                if k == 0 {
                    scratch.dirty_slots.push(local_s);
                    if local_s < min_dirty { min_dirty = local_s; }
                    if local_s > max_dirty { max_dirty = local_s; }
                }
                if k < MAX_VITERBI_STATES {
                    sl.cids[k] = slot_cid;
                    sl.pt_idx[k] = pi as u16;
                    sl.count = (k + 1) as u8;
                    if k >= 1 {
                        has_overlap = true;
                    }
                }
            }
        }

        scratch.order.clear();
        scratch.order.extend(0..scratch.valid_ids.len());
        let chain_scores = &scratch.chain_scores;
        scratch.order.sort_by(|&a, &b| chain_scores[b].total_cmp(&chain_scores[a]));
        for &vid_idx in &scratch.order {
            let slot_cid = vid_idx as u16;
            let pts = &chains[scratch.valid_ids[vid_idx]].points;
            for pair in pts.windows(2) {
                let s_prev = pair[0].0;
                let s_next = pair[1].0;
                if s_next > s_prev + 1 && s_next - s_prev <= max_gap_u {
                    for g in (s_prev + 1)..s_next {
                        let sl = &mut scratch.compact_slots[g];
                        if sl.count == 0 {
                            continue;
                        }
                        let k = sl.count as usize;
                        if k < MAX_VITERBI_STATES && !sl.cids[..k].contains(&slot_cid) {
                            sl.cids[k] = slot_cid;
                            sl.pt_idx[k] = u16::MAX;
                            sl.count = (k + 1) as u8;
                            has_overlap = true;
                        }
                    }
                }
            }
        }

        let cslots = &scratch.compact_slots[..n_lines];
        let valid_ids = &scratch.valid_ids;
        if !has_overlap {
            let mut sum_val = 0.0f32;
            if min_dirty < n_lines {
                for local_s in min_dirty..=max_dirty {
                    let sl = &cslots[local_s];
                    if sl.count > 0 && sl.pt_idx[0] != u16::MAX {
                        let pk = chains[valid_ids[sl.cids[0] as usize]].points[sl.pt_idx[0] as usize].1;
                        sum_val += pk.val as f32 * (1.0 / 256.0);
                        push_point(local_s, pk, out_pts, out_ref_pts);
                    }
                }
            }
            if out_pts.len() >= p.min_points {
                let mean_v = (sum_val / out_pts.len() as f32).max(1.0);
                return (out_pts.len() as f32) * mean_v.powf(0.85);
            }
            return 0.0;
        }

        scratch.occ_lines.clear();
        if min_dirty < n_lines {
            for local_s in min_dirty..=max_dirty {
                if cslots[local_s].count > 0 {
                    scratch.occ_lines.push(local_s);
                }
            }
        }
        let m = scratch.occ_lines.len();
        if m < p.min_points {
            return 0.0;
        }

        scratch.chain_norm.clear();
        scratch.chain_norm.extend(
            scratch.chain_scores.iter().map(|&sc| 0.65 * (sc / max_score)),
        );
        let chain_norm = &scratch.chain_norm;

        if scratch.backptr.len() < m {
            scratch.backptr.resize(m, [0; MAX_VITERBI_STATES]);
        }
        let mut prev_dp = [0.0f32; MAX_VITERBI_STATES];
        let mut cur_dp = [0.0f32; MAX_VITERBI_STATES];
        let mut prev_still_active = [false; MAX_VITERBI_STATES];

        for t in 0..m {
            let sl = &cslots[scratch.occ_lines[t]];
            let cnt = sl.count as usize;
            if t == 0 {
                for j in 0..cnt {
                    let pi = sl.pt_idx[j];
                    if pi == u16::MAX {
                        prev_dp[j] = 0.0;
                    } else {
                        let cid = sl.cids[j] as usize;
                        let pk = chains[valid_ids[cid]].points[pi as usize].1;
                        prev_dp[j] = 1.0
                            + chain_norm[cid]
                            + 0.15 * (pk.val as f32 / (255.0 * 256.0))
                            - 0.08 * (pk.fwhm / 6.0).min(1.0);
                    }
                }
                continue;
            }
            let prev_sl = &cslots[scratch.occ_lines[t - 1]];
            let prev_cnt = prev_sl.count as usize;
            for i in 0..prev_cnt {
                prev_still_active[i] = sl.cids[..cnt].contains(&prev_sl.cids[i]);
            }
            for j in 0..cnt {
                let pi = sl.pt_idx[j];
                let emit = if pi == u16::MAX {
                    0.0
                } else {
                    let cid = sl.cids[j] as usize;
                    let pk = chains[valid_ids[cid]].points[pi as usize].1;
                    1.0 + chain_norm[cid]
                        + 0.15 * (pk.val as f32 / (255.0 * 256.0))
                        - 0.08 * (pk.fwhm / 6.0).min(1.0)
                };
                let cur_cid = sl.cids[j];
                let mut best_val = f32::NEG_INFINITY;
                let mut best_i = 0usize;
                for i in 0..prev_cnt {
                    let trans = if prev_sl.cids[i] == cur_cid {
                        0.0
                    } else if prev_still_active[i] {
                        -25.0
                    } else {
                        -2.0
                    };
                    let score = prev_dp[i] + trans + emit;
                    if score > best_val {
                        best_val = score;
                        best_i = i;
                    }
                }
                cur_dp[j] = best_val;
                scratch.backptr[t][j] = best_i as u8;
            }
            prev_dp = cur_dp;
        }

        let last_cnt = cslots[scratch.occ_lines[m - 1]].count as usize;
        let mut best_state = 0usize;
        let mut best_end = f32::NEG_INFINITY;
        for j in 0..last_cnt {
            if prev_dp[j] > best_end {
                best_end = prev_dp[j];
                best_state = j;
            }
        }
        if scratch.chosen.len() < m {
            scratch.chosen.resize(m, 0);
        }
        scratch.chosen[m - 1] = best_state as u8;
        for t in (1..m).rev() {
            scratch.chosen[t - 1] = scratch.backptr[t][scratch.chosen[t] as usize];
        }

        scratch.prim_lines.clear();
        for t in 0..m {
            let local_s = scratch.occ_lines[t];
            let st = scratch.chosen[t] as usize;
            let pi = cslots[local_s].pt_idx[st];
            if pi == u16::MAX {
                continue;
            }
            let vid = cslots[local_s].cids[st];
            let pk = chains[valid_ids[vid as usize]].points[pi as usize].1;
            scratch.prim_lines.push((local_s, vid, pk));
        }
        if scratch.prim_lines.len() < p.min_points {
            return 0.0;
        }
    } else {
    // Stage C: Place surviving chain points into reusable per-scanline slots and detect overlap.
    // Virtual carry-forward gap states let an active chain bridge short internal dropouts
    // (<= max_gap_u) during overlap without paying a forced switch onto a ghost reflection.
    if scratch.slots.len() < n_lines {
        scratch.slots.resize(n_lines, LineSlot::default());
    }
    for &ds in &scratch.dirty_slots {
        if ds < scratch.slots.len() {
            scratch.slots[ds].count = 0;
        }
    }
    scratch.dirty_slots.clear();

    let mut has_overlap = false;
    for (vid_idx, &cid) in scratch.valid_ids.iter().enumerate() {
        let slot_cid = vid_idx as u16;
        for &(local_s, pk) in &chains[cid].points {
            let sl = &mut scratch.slots[local_s];
            let k = sl.count as usize;
            if k == 0 {
                scratch.dirty_slots.push(local_s);
            }
            if k < MAX_VITERBI_STATES {
                sl.cids[k] = slot_cid;
                sl.peaks[k] = pk;
                sl.is_virtual[k] = false;
                sl.count = (k + 1) as u8;
                if k >= 1 {
                    has_overlap = true;
                }
            }
        }
    }

    // Insert virtual carry-forward gap states for active chains spanning a dropout on any
    // scanline occupied by another surviving chain (highest-scoring chains prioritized first).
    scratch.order.clear();
    scratch.order.extend(0..scratch.valid_ids.len());
    let chain_scores = &scratch.chain_scores;
    scratch.order.sort_by(|&a, &b| chain_scores[b].total_cmp(&chain_scores[a]));
    for &vid_idx in &scratch.order {
        let slot_cid = vid_idx as u16;
        let pts = &chains[scratch.valid_ids[vid_idx]].points;
        for pair in pts.windows(2) {
            let s_prev = pair[0].0;
            let s_next = pair[1].0;
            if s_next > s_prev + 1 && s_next - s_prev <= max_gap_u {
                for g in (s_prev + 1)..s_next {
                    let sl = &mut scratch.slots[g];
                    if sl.count == 0 {
                        continue;
                    }
                    let k = sl.count as usize;
                    if k < MAX_VITERBI_STATES && !sl.cids[..k].contains(&slot_cid) {
                        sl.cids[k] = slot_cid;
                        sl.peaks[k] = ScanPeak::default();
                        sl.is_virtual[k] = true;
                        sl.count = (k + 1) as u8;
                        has_overlap = true;
                    }
                }
            }
        }
    }

    let slots = &scratch.slots[..n_lines];
    if !has_overlap {
        // Fast path: zero overlapping chains (clean stripe or non-overlapping stepped object).
        let mut sum_val = 0.0f32;
        for (local_s, sl) in slots.iter().enumerate() {
            if sl.count > 0 && !sl.is_virtual[0] {
                sum_val += sl.peaks[0].val as f32 * (1.0 / 256.0);
                push_point(local_s, sl.peaks[0], out_pts, out_ref_pts);
            }
        }
        if out_pts.len() >= p.min_points {
            let mean_v = (sum_val / out_pts.len() as f32).max(1.0);
            return (out_pts.len() as f32) * mean_v.powf(0.85);
        }
        return 0.0;
    }

    // 1-D Viterbi DP over occupied scanlines to choose one clean physical surface contour per line.
    scratch.occ_lines.clear();
    for (local_s, sl) in slots.iter().enumerate() {
        if sl.count > 0 {
            scratch.occ_lines.push(local_s);
        }
    }
    let m = scratch.occ_lines.len();
    if m < p.min_points {
        return 0.0;
    }

    if scratch.backptr.len() < m {
        scratch.backptr.resize(m, [0; MAX_VITERBI_STATES]);
    }
    let mut prev_dp = [0.0f32; MAX_VITERBI_STATES];
    let mut cur_dp = [0.0f32; MAX_VITERBI_STATES];

    for t in 0..m {
        let sl = &slots[scratch.occ_lines[t]];
        let cnt = sl.count as usize;
        if t == 0 {
            for j in 0..cnt {
                if sl.is_virtual[j] {
                    prev_dp[j] = 0.0;
                } else {
                    let cid = sl.cids[j] as usize;
                    let pk = sl.peaks[j];
                    prev_dp[j] = 1.0
                        + 0.65 * (chain_scores[cid] / max_score)
                        + 0.15 * (pk.val as f32 / (255.0 * 256.0))
                        - 0.08 * (pk.fwhm / 6.0).min(1.0);
                }
            }
            continue;
        }
        let prev_sl = &slots[scratch.occ_lines[t - 1]];
        let prev_cnt = prev_sl.count as usize;
        for j in 0..cnt {
            let emit = if sl.is_virtual[j] {
                0.0
            } else {
                let cid = sl.cids[j] as usize;
                let pk = sl.peaks[j];
                1.0 + 0.65 * (chain_scores[cid] / max_score)
                    + 0.15 * (pk.val as f32 / (255.0 * 256.0))
                    - 0.08 * (pk.fwhm / 6.0).min(1.0)
            };
            let mut best_val = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for i in 0..prev_cnt {
                let prev_cid = prev_sl.cids[i];
                let trans = if prev_cid == sl.cids[j] {
                    0.0
                } else {
                    // Jumping off an unbroken active chain (real or carry-forward gap) onto an
                    // overlapping bounce pays heavy penalty; switching after a real chain ended
                    // at a step edge pays only a tiny transition cost.
                    let prev_still_active = sl.cids[..cnt].contains(&prev_cid);
                    if prev_still_active { -25.0 } else { -2.0 }
                };
                let score = prev_dp[i] + trans + emit;
                if score > best_val {
                    best_val = score;
                    best_i = i;
                }
            }
            cur_dp[j] = best_val;
            scratch.backptr[t][j] = best_i as u8;
        }
        prev_dp = cur_dp;
    }

    let last_cnt = slots[scratch.occ_lines[m - 1]].count as usize;
    let mut best_state = 0usize;
    let mut best_end = f32::NEG_INFINITY;
    for j in 0..last_cnt {
        if prev_dp[j] > best_end {
            best_end = prev_dp[j];
            best_state = j;
        }
    }
    if scratch.chosen.len() < m {
        scratch.chosen.resize(m, 0);
    }
    scratch.chosen[m - 1] = best_state as u8;
    for t in (1..m).rev() {
        scratch.chosen[t - 1] = scratch.backptr[t][scratch.chosen[t] as usize];
    }

    // Collect winning real Viterbi points (skipping virtual carry-forward gap states) with their
    // chain IDs so we can prune tiny clipped orphan segments and recover genuine oblique-parallax
    // foreground chains that overlap a background surface on the same scanlines.
    scratch.prim_lines.clear();
    for t in 0..m {
        let local_s = scratch.occ_lines[t];
        let st = scratch.chosen[t] as usize;
        if slots[local_s].is_virtual[st] {
            continue;
        }
        scratch
            .prim_lines
            .push((local_s, slots[local_s].cids[st], slots[local_s].peaks[st]));
    }
    if scratch.prim_lines.len() < p.min_points {
        return 0.0;
    }
    }

    // Prune tiny orphan segments (< tol.min_chain) from the primary Viterbi contour.
    let pn = scratch.prim_lines.len();
    scratch.prim_keep.clear();
    scratch.prim_keep.resize(pn, false);
    let mut seg_start = 0usize;
    for i in 1..=pn {
        let split = i == pn || {
            let gap = (scratch.prim_lines[i].0 - scratch.prim_lines[i - 1].0) as f32;
            let dy = (scratch.prim_lines[i].2.pos - scratch.prim_lines[i - 1].2.pos).abs();
            gap > tol.max_gap || dy > tol.dy_step + 0.6 * gap
        };
        if split {
            if i - seg_start >= tol.min_chain {
                scratch.prim_keep[seg_start..i].fill(true);
            }
            seg_start = i;
        }
    }
    let mut write = 0usize;
    for i in 0..pn {
        if scratch.prim_keep[i] {
            scratch.prim_lines[write] = scratch.prim_lines[i];
            write += 1;
        }
    }
    scratch.prim_lines.truncate(write);
    if scratch.prim_lines.len() < p.min_points {
        return 0.0;
    }

    // Stage D: Oblique-baseline multi-surface overlap recovery.
    // On phone rigs where the laser emitter sits laterally offset along the stripe axis, a
    // foreground object casts its shadow shifted along the background surface so both the
    // foreground object and the background wall behind it appear on the exact same scanlines.
    let n_valid = scratch.valid_ids.len();
    scratch.kept_win_count.clear();
    scratch.kept_win_count.resize(n_valid, 0);
    scratch.win_first_s.clear();
    scratch.win_first_s.resize(n_valid, usize::MAX);
    scratch.win_last_s.clear();
    scratch.win_last_s.resize(n_valid, 0);
    scratch.win_first_pos.clear();
    scratch.win_first_pos.resize(n_valid, 0.0);
    scratch.win_last_pos.clear();
    scratch.win_last_pos.resize(n_valid, 0.0);

    if scratch.primary_vid.len() < n_lines {
        scratch.primary_vid.resize(n_lines, u16::MAX);
        scratch.primary_pos.resize(n_lines, f32::NAN);
        scratch.primary_fwhm.resize(n_lines, 0.0);
        scratch.primary_val.resize(n_lines, 0.0);
    }

    for &(local_s, vid, pk) in &scratch.prim_lines {
        let vi = vid as usize;
        scratch.kept_win_count[vi] += 1;
        if local_s < scratch.win_first_s[vi] {
            scratch.win_first_s[vi] = local_s;
            scratch.win_first_pos[vi] = pk.pos;
        }
        if local_s >= scratch.win_last_s[vi] {
            scratch.win_last_s[vi] = local_s;
            scratch.win_last_pos[vi] = pk.pos;
        }
        scratch.primary_vid[local_s] = vid;
        scratch.primary_pos[local_s] = pk.pos;
        scratch.primary_fwhm[local_s] = pk.fwhm;
        scratch.primary_val[local_s] = pk.val as f32 * (1.0 / 256.0);
    }
    let first_prim_s = scratch.prim_lines.first().unwrap().0;
    let last_prim_s = scratch.prim_lines.last().unwrap().0;

    scratch.cand_order.clear();
    scratch.cand_order.extend(0..n_valid);
    scratch
        .cand_order
        .sort_by(|&a, &b| scratch.chain_scores[b].total_cmp(&scratch.chain_scores[a]));
    let s_scale = (tol.dy_step / 10.0).max(0.25);
    let min_sep_dp = tol.dy_step.max(6.0 * s_scale);
    let min_partial_win = (tol.min_chain / 2).max(8);
    let axis_lo = axis_bounds.lo.min(n_lines);
    let axis_hi = axis_bounds.hi.min(n_lines);

    scratch.recover_whole.clear();
    scratch.recover_whole.resize(n_valid, false);
    scratch.claimed_gaps.clear();
    let gap_blocked_by_claim = |g0: usize,
                                g1: usize,
                                sf: usize,
                                sl: usize,
                                claims: &[(usize, usize, usize, usize)]|
     -> bool {
        let flen = sl.saturating_sub(sf) + 1;
        for &(cg0, cg1, csf, csl) in claims {
            if g0 < cg1 && cg0 < g1 {
                let ov_lo = sf.max(csf);
                let ov_hi = sl.min(csl);
                if ov_hi >= ov_lo && (ov_hi - ov_lo + 1) * 2 > flen {
                    return true;
                }
            }
        }
        false
    };

    let primary_vid = &scratch.primary_vid[..n_lines];
    let primary_pos = &scratch.primary_pos[..n_lines];
    let primary_fwhm = &scratch.primary_fwhm[..n_lines];
    let primary_val = &scratch.primary_val[..n_lines];

    for ci in 0..n_valid {
        let vid_idx = scratch.cand_order[ci];
        let ch = &chains[scratch.valid_ids[vid_idx]];
        let chain_len = ch.points.len();
        let won = scratch.kept_win_count[vid_idx];
        if won >= chain_len {
            continue;
        }
        // Inter-chain dedup: never recover a weaker candidate chain that runs parallel within
        // `min_sep_dp` of an already-recovered Stage D chain on overlapping scanlines.
        let mut too_close_to_recovered = false;
        let s_first = ch.points.first().unwrap().0;
        let s_last = ch.points.last().unwrap().0;
        for (rv, &is_rec) in scratch.recover_whole.iter().enumerate() {
            if !is_rec {
                continue;
            }
            let rpts = &chains[scratch.valid_ids[rv]].points;
            if rpts.is_empty()
                || s_last < rpts.first().unwrap().0
                || rpts.last().unwrap().0 < s_first
            {
                continue;
            }
            let (mut ia, mut ib) = (0usize, 0usize);
            let mut ov = 0usize;
            let mut dp_sum = 0.0f32;
            while ia < ch.points.len() && ib < rpts.len() {
                let sa = ch.points[ia].0;
                let sb = rpts[ib].0;
                if sa == sb {
                    ov += 1;
                    dp_sum += (ch.points[ia].1.pos - rpts[ib].1.pos).abs();
                    ia += 1;
                    ib += 1;
                } else if sa < sb {
                    ia += 1;
                } else {
                    ib += 1;
                }
            }
            if ov > 0 && (dp_sum / ov as f32) < min_sep_dp {
                too_close_to_recovered = true;
                break;
            }
        }
        if too_close_to_recovered {
            continue;
        }
        let mean_fwhm = (ch.sum_fwhm / chain_len as f32).max(1.0);
        let mean_val = ch.sum_val / chain_len as f32;

        let mut ov_cnt = 0usize;
        let mut sum_dp = 0.0f32;
        let mut sum_pfwhm = 0.0f32;
        let mut sum_pval = 0.0f32;
        scratch.ov_bids.clear();
        for &(local_s, pk) in &ch.points {
            let pv = primary_vid[local_s];
            if pv != u16::MAX && pv as usize != vid_idx {
                ov_cnt += 1;
                sum_dp += (pk.pos - primary_pos[local_s]).abs();
                sum_pfwhm += primary_fwhm[local_s];
                sum_pval += primary_val[local_s];
                if let Some(entry) = scratch.ov_bids.iter_mut().find(|e| e.0 == pv) {
                    entry.1 += 1;
                } else {
                    scratch.ov_bids.push((pv, 1));
                }
            }
        }
        if ov_cnt == 0 {
            scratch.recover_whole[vid_idx] = true;
            continue;
        }
        let mean_dp = sum_dp / ov_cnt as f32;
        if mean_dp < min_sep_dp {
            continue;
        }
        let mean_pfwhm = (sum_pfwhm / ov_cnt as f32).max(1.0);
        let mean_pval = (sum_pval / ov_cnt as f32).max(1.0);

        // Criterion A: Chain already won Viterbi on a substantial unoverlapped portion (e.g. a
        // wide foreground object partially overlapped by the background wall on one side).
        if won >= min_partial_win {
            scratch.recover_whole[vid_idx] = true;
            continue;
        }

        // Criteria B / C / D: Fully overlapped foreground object verified by a companion shadow
        // gap on an overlapping background chain (projective ray conservation) or cropped 3D Box.
        let max_shift = (4.0 * mean_dp + 24.0 * s_scale).ceil() as usize;
        let min_internal_gap = ((0.40 * chain_len as f32)
            .max(tol.max_gap + 1.0)
            .max(tol.min_chain as f32))
            .ceil() as usize;
        let min_short_internal_gap = ((0.40 * chain_len as f32).max(10.0)).ceil() as usize;
        let min_edge_gap = ((0.45 * chain_len as f32)
            .max(tol.max_gap + 1.0)
            .max(tol.min_chain as f32))
            .ceil() as usize;
        let min_bloom_edge_gap = ((0.85 * chain_len as f32)
            .max(tol.max_gap + 1.0)
            .max(tol.min_chain as f32))
            .ceil() as usize;
        let sharp_ok = mean_fwhm <= 1.35 * mean_pfwhm;
        let not_haze = mean_fwhm <= 2.2 * mean_pfwhm || mean_val >= 0.45 * mean_pval;
        let bg_pos_tol = 2.5 * tol.dy_step;

        scratch.ov_bids.sort_by(|a, b| b.1.cmp(&a.1));
        let mut matched_gap: Option<(usize, usize)> = None;

        'search_bg: for &(bid, b_ov) in &scratch.ov_bids {
            if b_ov < 4 && scratch.ov_bids.len() > 1 {
                continue;
            }
            let bi = bid as usize;
            let b_first = scratch.win_first_s[bi];
            let b_last = scratch.win_last_s[bi];
            let pos_b_start = scratch.win_first_pos[bi];
            let pos_b_end = scratch.win_last_pos[bi];

            // 1. Right-cast shadow at termination of background chain `bi` (`g0 = b_last + 1`).
            let g0 = b_last + 1;
            if g0 >= s_first && g0 - s_first <= max_shift {
                let mut g1_empty = g0;
                while g1_empty < axis_hi && primary_vid[g1_empty] == u16::MAX {
                    g1_empty += 1;
                }
                let empty_internal = g1_empty <= last_prim_s && g1_empty < axis_hi;
                if empty_internal
                    && (g1_empty - g0) >= min_internal_gap
                    && g1_empty >= s_last
                    && not_haze
                    && !gap_blocked_by_claim(g0, g1_empty, s_first, s_last, &scratch.claimed_gaps)
                {
                    matched_gap = Some((g0, g1_empty));
                    break 'search_bg;
                }
                // Secondary check: another foreground object sits inside `bi`'s shadow, so `bi`'s
                // background depth disappears until resuming at `g1_bg`.
                let mut g1_bg = g0;
                while g1_bg < axis_hi {
                    if primary_vid[g1_bg] != u16::MAX {
                        let slope_tol = bg_pos_tol + 0.35 * (g1_bg - g0) as f32;
                        if (primary_pos[g1_bg] - pos_b_end).abs() <= slope_tol {
                            break;
                        }
                    }
                    g1_bg += 1;
                }
                let bg_internal = g1_bg <= last_prim_s && g1_bg < axis_hi;
                if bg_internal {
                    if (g1_bg - g0) >= min_internal_gap
                        && g1_bg >= s_last
                        && not_haze
                        && !gap_blocked_by_claim(g0, g1_bg, s_first, s_last, &scratch.claimed_gaps)
                    {
                        matched_gap = Some((g0, g1_bg));
                        break 'search_bg;
                    }
                } else {
                    let edge_len = axis_hi.saturating_sub(g0);
                    let edge_ok = (edge_len >= min_edge_gap && sharp_ok)
                        || (edge_len >= min_bloom_edge_gap
                            && mean_val >= 180.0
                            && mean_fwhm <= 2.2 * mean_pfwhm);
                    let crop_ok = axis_bounds.hi_cropped
                        && b_last + max_gap_u + 1 >= axis_hi
                        && axis_hi.saturating_sub(s_first) <= max_shift
                        && (sharp_ok || (mean_val >= 200.0 && mean_fwhm <= 2.2 * mean_pfwhm));
                    if (edge_ok || crop_ok)
                        && !gap_blocked_by_claim(g0, axis_hi, s_first, s_last, &scratch.claimed_gaps)
                    {
                        matched_gap = Some((g0, axis_hi));
                        break 'search_bg;
                    }
                }
            }

            // 2. Left-cast shadow at start of background chain `bi` (`g1 = b_first`).
            let g1 = b_first;
            if g1 <= s_last + 1 && (s_last + 1) - g1 <= max_shift {
                let mut g0_empty = g1;
                while g0_empty > axis_lo && primary_vid[g0_empty - 1] == u16::MAX {
                    g0_empty -= 1;
                }
                let empty_internal = g0_empty > first_prim_s && g0_empty > axis_lo;
                if empty_internal
                    && (g1 - g0_empty) >= min_internal_gap
                    && g0_empty <= s_first
                    && not_haze
                    && !gap_blocked_by_claim(g0_empty, g1, s_first, s_last, &scratch.claimed_gaps)
                {
                    matched_gap = Some((g0_empty, g1));
                    break 'search_bg;
                }
                let mut g0_bg = g1;
                while g0_bg > axis_lo {
                    let prev = g0_bg - 1;
                    if primary_vid[prev] != u16::MAX {
                        let slope_tol = bg_pos_tol + 0.35 * (g1 - prev) as f32;
                        if (primary_pos[prev] - pos_b_start).abs() <= slope_tol {
                            break;
                        }
                    }
                    g0_bg = prev;
                }
                let bg_internal = g0_bg > first_prim_s && g0_bg > axis_lo;
                if bg_internal {
                    if (g1 - g0_bg) >= min_internal_gap
                        && g0_bg <= s_first
                        && not_haze
                        && !gap_blocked_by_claim(g0_bg, g1, s_first, s_last, &scratch.claimed_gaps)
                    {
                        matched_gap = Some((g0_bg, g1));
                        break 'search_bg;
                    }
                } else {
                    let edge_len = g1.saturating_sub(axis_lo);
                    let edge_ok = (edge_len >= min_edge_gap && sharp_ok)
                        || (edge_len >= min_bloom_edge_gap
                            && mean_val >= 180.0
                            && mean_fwhm <= 2.2 * mean_pfwhm);
                    let crop_ok = axis_bounds.lo_cropped
                        && b_first <= axis_lo + max_gap_u
                        && s_last.saturating_sub(axis_lo) <= max_shift
                        && (sharp_ok || (mean_val >= 200.0 && mean_fwhm <= 2.2 * mean_pfwhm));
                    if (edge_ok || crop_ok)
                        && !gap_blocked_by_claim(axis_lo, g1, s_first, s_last, &scratch.claimed_gaps)
                    {
                        matched_gap = Some((axis_lo, g1));
                        break 'search_bg;
                    }
                }
            }

            // 3. Narrow foreground object whose short shadow gap (10..=max_gap_u) was bridged
            // internally inside `bi` by Stage A.
            if chain_len <= max_gap_u * 2 {
                let scan_lo = b_first.max(s_first.saturating_sub(max_shift));
                let scan_hi = b_last.min(s_last + max_shift);
                let mut s = scan_lo;
                while s <= scan_hi {
                    if primary_vid[s] == u16::MAX {
                        let ig0 = s;
                        while s <= scan_hi && primary_vid[s] == u16::MAX {
                            s += 1;
                        }
                        let ig1 = s;
                        if (ig1 - ig0) >= min_short_internal_gap && ig0 > b_first && ig1 <= b_last {
                            let right_match = ig0 >= s_first && ig0 - s_first <= max_shift && ig1 >= s_last;
                            let left_match = ig1 <= s_last + 1 && (s_last + 1) - ig1 <= max_shift && ig0 <= s_first;
                            if (right_match || left_match)
                                && not_haze
                                && !gap_blocked_by_claim(ig0, ig1, s_first, s_last, &scratch.claimed_gaps)
                            {
                                matched_gap = Some((ig0, ig1));
                                break 'search_bg;
                            }
                        }
                    } else {
                        s += 1;
                    }
                }
            }
        }

        if let Some((cg0, cg1)) = matched_gap {
            scratch.recover_whole[vid_idx] = true;
            scratch.claimed_gaps.push((cg0, cg1, s_first, s_last));
        }
    }

    // Emit all non-recovered primary points first, then each recovered overlapping chain as a
    // single unbroken contiguous run (sorted by starting scanline for deterministic ordering).
    let mut sum_val = 0.0f32;
    for &(local_s, vid, pk) in &scratch.prim_lines {
        scratch.primary_vid[local_s] = u16::MAX;
        if scratch.recover_whole[vid as usize] {
            continue;
        }
        sum_val += pk.val as f32 * (1.0 / 256.0);
        push_point(local_s, pk, out_pts, out_ref_pts);
    }
    scratch.recovered_vids.clear();
    scratch
        .recovered_vids
        .extend((0..n_valid).filter(|&v| scratch.recover_whole[v]));
    let valid_ids = &scratch.valid_ids;
    scratch
        .recovered_vids
        .sort_by_key(|&v| chains[valid_ids[v]].points.first().map_or(usize::MAX, |pt| pt.0));
    for &vid_idx in &scratch.recovered_vids {
        for &(local_s, pk) in &chains[valid_ids[vid_idx]].points {
            sum_val += pk.val as f32 * (1.0 / 256.0);
            push_point(local_s, pk, out_pts, out_ref_pts);
        }
    }
    if out_pts.len() >= p.min_points {
        let mean_v = (sum_val / out_pts.len() as f32).max(1.0);
        (out_pts.len() as f32) * mean_v.powf(0.85)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Planar I420 test image built from an RGB painter. Chroma is the mean
    /// of each 2x2 block (centred siting), like a camera ISP produces.
    struct TestImage {
        w: usize,
        h: usize,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    }

    impl TestImage {
        fn new(w: usize, h: usize, paint: impl Fn(usize, usize) -> [u8; 3]) -> Self {
            let mut y = vec![0; w * h];
            let mut uf = vec![0.0f64; (w / 2) * (h / 2)];
            let mut vf = vec![0.0f64; (w / 2) * (h / 2)];
            for yy in 0..h {
                for xx in 0..w {
                    let [r, g, b] = paint(xx, yy).map(|c| c as f64);
                    y[yy * w + xx] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
                    let ci = (yy / 2) * (w / 2) + xx / 2;
                    uf[ci] += 0.25 * (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b);
                    vf[ci] += 0.25 * (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b);
                }
            }
            let q = |c: &f64| c.round().clamp(0.0, 255.0) as u8;
            TestImage { w, h, y, u: uf.iter().map(q).collect(), v: vf.iter().map(q).collect() }
        }

        fn frame(&self) -> YuvFrame<'_> {
            YuvFrame {
                width: self.w,
                height: self.h,
                y: &self.y,
                y_stride: self.w,
                u: &self.u,
                v: &self.v,
                uv_stride: self.w / 2,
                uv_pixel_stride: 1,
            }
        }
    }

    /// Grey-ish background with a soft red stripe centred on `line(x)`.
    fn stripe_image(w: usize, h: usize, line: impl Fn(f64) -> f64) -> TestImage {
        TestImage::new(w, h, |x, y| {
            let d = (y as f64 - line(x as f64)).abs();
            let k = (-d * d / 2.0).exp();
            let bg = [90.0, 95.0, 92.0];
            let laser = [255.0, 30.0, 40.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        })
    }

    #[test]
    fn red_response_matches_hsv_definition() {
        // pure red: S = 255, V = 255 → S·V/255 = 255
        assert_eq!(response(255, 0, 0, LaserColor::Red, 40), 255);
        // magenta-ish oversaturated laser still counts as red
        assert!(response(255, 120, 230, LaserColor::Red, 40) > 0);
        // white / grey: no saturation
        assert_eq!(response(200, 200, 200, LaserColor::Red, 40), 0);
        // green object is not red, but is green
        assert_eq!(response(30, 200, 40, LaserColor::Red, 40), 0);
        assert!(response(30, 200, 40, LaserColor::Green, 40) > 0);
        // 520 nm cyan-green laser on Fold5 (B slightly > G, hue ~181°..191°) passes,
        // while sky-blue / blue plastic (hue >= 192°) stays rejected.
        assert_eq!(response(168, 253, 255, LaserColor::Green, 40), 87);
        assert_eq!(response(62, 248, 255, LaserColor::Green, 40), 193);
        assert_eq!(response(100, 200, 255, LaserColor::Green, 40), 0);
        assert_eq!(response(15, 45, 115, LaserColor::Green, 40), 0);
        // yellow (hue 60°) is outside the red band
        assert_eq!(response(220, 220, 20, LaserColor::Red, 40), 0);
    }

    #[test]
    fn finds_horizontal_stripe_with_subpixel_centre() {
        let img = stripe_image(640, 480, |x| 200.3 + 0.05 * x);
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(640, 480), &LaserParams::default(), &mut out));
        assert!(out.len() >= 300, "only {} points", out.len());
        let worst = out
            .iter()
            .map(|p| (p[1] as f64 - (200.3 + 0.05 * p[0] as f64)).abs())
            .fold(0.0, f64::max);
        assert!(worst < 0.6, "worst centre error {worst} px");
    }

    #[test]
    fn finds_vertical_stripe_on_row_axis() {
        let img = TestImage::new(320, 480, |x, _y| {
            let d = (x as f64 - 150.0).abs();
            if d < 2.0 { [250, 20, 30] } else { [60, 60, 60] }
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(320, 480), &LaserParams::default(), &mut out));
        assert!(out.iter().all(|p| (p[0] - 150.0).abs() < 1.0));
        // default max_points == 0 keeps every detected row without stride thinning
        assert!(out.len() >= 450 && out.len() <= 480, "{} points", out.len());
    }

    #[test]
    fn saturated_white_core_recovers_exact_centre() {
        // White-hot saturated centre (R=255, G=252, B=252 -> chroma ≈ 3) flanked by red halos
        // at ±2..3 px. Without luma-core restoration, the centroid splits ±2.5 px onto a halo.
        let true_x = 180.4f64;
        let img = TestImage::new(360, 240, |x, _y| {
            let d = (x as f64 - true_x).abs();
            if d < 1.2 {
                [255, 252, 252]
            } else if d < 3.6 {
                let t = 1.0 - (d - 1.2) / 2.4;
                [255, (60.0 + 40.0 * (1.0 - t)) as u8, (65.0 + 35.0 * (1.0 - t)) as u8]
            } else {
                [70, 72, 70]
            }
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(360, 240), &LaserParams::default(), &mut out));
        assert!(out.len() >= 200, "only {} points", out.len());
        let mean_err: f64 = out.iter().map(|p| (p[0] as f64 - true_x).abs()).sum::<f64>() / out.len() as f64;
        assert!(mean_err < 0.35, "saturated core drifted onto halo: mean_err={mean_err:.3} px");
    }

    #[test]
    fn scattered_specks_are_rejected() {
        // isolated red dots on a regular lattice never form a chain
        let img = TestImage::new(400, 300, |x, y| {
            if x % 37 == 0 && y % 41 == 0 { [255, 0, 0] } else { [80, 80, 80] }
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(!det.detect(&img.frame(), &Roi::full(400, 300), &LaserParams::default(), &mut out));
        assert!(out.is_empty());
    }

    #[test]
    fn roi_excludes_stripe_outside_region() {
        let img = stripe_image(320, 240, |_| 60.0);
        let roi = Roi { y0: 120, spans: vec![(0, 320); 120] };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(!det.detect(&img.frame(), &roi, &LaserParams::default(), &mut out));
        let inside = Roi { y0: 30, spans: vec![(0, 320); 60] };
        assert!(det.detect(&img.frame(), &inside, &LaserParams::default(), &mut out));
    }

    #[test]
    fn semi_planar_chroma_layout_matches_planar() {
        let img = stripe_image(256, 128, |x| 50.0 + 0.1 * x);
        // interleave U/V like NV12 (pixel stride 2)
        let mut uv = Vec::with_capacity(img.u.len() * 2);
        for (u, v) in img.u.iter().zip(&img.v) {
            uv.push(*u);
            uv.push(*v);
        }
        let nv12 = YuvFrame {
            width: 256,
            height: 128,
            y: &img.y,
            y_stride: 256,
            u: &uv,
            v: &uv[1..],
            uv_stride: 256,
            uv_pixel_stride: 2,
        };
        let mut det = LaserDetector::default();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        assert!(det.detect(&img.frame(), &Roi::full(256, 128), &LaserParams::default(), &mut a));
        assert!(det.detect(&nv12, &Roi::full(256, 128), &LaserParams::default(), &mut b));
        assert_eq!(a, b);
        assert_eq!(img.frame().rgb_at(10, 10), nv12.rgb_at(10, 10));
    }

    #[test]
    fn steger_refines_diagonal_and_curved_stripes_subpixel() {
        // 45-degree diagonal stripe: 1-D scanline slicing is oblique, while Steger measures
        // strictly along the perpendicular Hessian normal.
        let diag = TestImage::new(400, 400, |x, y| {
            let perp = ((y as f64) - (x as f64 + 12.35)).abs() * std::f64::consts::FRAC_1_SQRT_2;
            let k = (-perp * perp / (2.0 * 1.4 * 1.4)).exp();
            let bg = [80.0, 82.0, 80.0];
            let laser = [255.0, 25.0, 35.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&diag.frame(), &Roi::full(400, 400), &LaserParams::default(), &mut out));
        assert!(out.len() >= 150, "only {} points", out.len());
        let mut perp_errs: Vec<f64> = out
            .iter()
            .filter(|p| p[0] > 30.0 && p[0] < 350.0 && p[1] > 30.0 && p[1] < 350.0)
            .map(|p| ((p[1] as f64) - (p[0] as f64 + 12.35)).abs() * std::f64::consts::FRAC_1_SQRT_2)
            .collect();
        perp_errs.sort_by(|a, b| a.total_cmp(b));
        let p95 = perp_errs[(perp_errs.len() as f64 * 0.95) as usize];
        assert!(p95 < 0.25, "diagonal Steger p95 perpendicular error {p95:.3} px");

        // Curved sinusoidal stripe across wide angles.
        let curved = TestImage::new(480, 320, |x, y| {
            let cx = x as f64;
            let cy = 160.0 + 48.0 * (cx * 0.025).sin();
            let slope = 48.0 * 0.025 * (cx * 0.025).cos();
            let perp = (y as f64 - cy).abs() / (1.0 + slope * slope).sqrt();
            let k = (-perp * perp / (2.0 * 1.3 * 1.3)).exp();
            let bg = [85.0, 88.0, 85.0];
            let laser = [255.0, 20.0, 30.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        assert!(det.detect(&curved.frame(), &Roi::full(480, 320), &LaserParams::default(), &mut out));
        assert!(out.len() >= 200, "only {} curved points", out.len());
        let mut curve_errs: Vec<f64> = out
            .iter()
            .filter(|p| p[0] > 30.0 && p[0] < 450.0)
            .map(|p| {
                let cx = p[0] as f64;
                let cy = 160.0 + 48.0 * (cx * 0.025).sin();
                let slope = 48.0 * 0.025 * (cx * 0.025).cos();
                (p[1] as f64 - cy).abs() / (1.0 + slope * slope).sqrt()
            })
            .collect();
        curve_errs.sort_by(|a, b| a.total_cmp(b));
        let cp95 = curve_errs[(curve_errs.len() as f64 * 0.95) as usize];
        assert!(cp95 < 0.30, "curved Steger p95 perpendicular error {cp95:.3} px");
    }

    #[test]
    fn wide_saturated_plateau_with_asymmetric_clutter_recovers_exact_centre() {
        // Simulates a bright-exposure Wide frame where a 7-px saturated white-hot core (Y=255)
        // sits on top of asymmetric warm-red background clutter on the right side only.
        // Without plateau midpoint centering + pedestal subtraction, best_x picks the leftmost
        // tied Y=255 pixel and the asymmetric clutter pulls the centroid >0.6 px off center.
        let true_x = 240.35f64;
        let vert = TestImage::new(480, 320, |x, _y| {
            let dx = x as f64 - true_x;
            let d = dx.abs();
            if d <= 3.5 {
                [255, 255, 255]
            } else if d <= 6.0 {
                let t = 1.0 - (d - 3.5) / 2.5;
                [255, (50.0 + 50.0 * (1.0 - t)) as u8, (55.0 + 45.0 * (1.0 - t)) as u8]
            } else if dx > 6.0 && dx <= 16.0 {
                // Asymmetric reddish clutter on right wing only (~35 response)
                [140, 100, 102]
            } else {
                [120, 122, 120]
            }
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&vert.frame(), &Roi::full(480, 320), &LaserParams::default(), &mut out));
        assert!(out.len() >= 280, "only {} vertical points", out.len());
        let mean_err: f64 = out.iter().map(|p| (p[0] as f64 - true_x).abs()).sum::<f64>() / out.len() as f64;
        let signed_bias: f64 = out.iter().map(|p| p[0] as f64 - true_x).sum::<f64>() / out.len() as f64;
        assert!(
            mean_err < 0.25 && signed_bias.abs() < 0.20,
            "vertical 7-px saturated plateau drifted: mean_err={mean_err:.3} px, bias={signed_bias:+.3} px"
        );

        // Same test along column axis (horizontal stripe) with asymmetric clutter below.
        let true_y = 160.35f64;
        let horiz = TestImage::new(480, 320, |_x, y| {
            let dy = y as f64 - true_y;
            let d = dy.abs();
            if d <= 3.5 {
                [255, 255, 255]
            } else if d <= 6.0 {
                let t = 1.0 - (d - 3.5) / 2.5;
                [255, (50.0 + 50.0 * (1.0 - t)) as u8, (55.0 + 45.0 * (1.0 - t)) as u8]
            } else if dy > 6.0 && dy <= 16.0 {
                [140, 100, 102]
            } else {
                [120, 122, 120]
            }
        });
        assert!(det.detect(&horiz.frame(), &Roi::full(480, 320), &LaserParams::default(), &mut out));
        assert!(out.len() >= 420, "only {} horizontal points", out.len());
        let h_err: f64 = out.iter().map(|p| (p[1] as f64 - true_y).abs()).sum::<f64>() / out.len() as f64;
        let h_bias: f64 = out.iter().map(|p| p[1] as f64 - true_y).sum::<f64>() / out.len() as f64;
        assert!(
            h_err < 0.25 && h_bias.abs() < 0.20,
            "horizontal 7-px saturated plateau drifted: mean_err={h_err:.3} px, bias={h_bias:+.3} px"
        );
    }

    #[test]
    fn dirty_span_clearing_matches_fresh_detector_across_roi_and_color_changes() {
        let img1 = stripe_image(320, 240, |x| 50.0 + 0.05 * x);
        let img2 = stripe_image(320, 240, |x| 180.0 - 0.03 * x);
        let green_img = TestImage::new(320, 240, |x, y| {
            let d = (y as f64 - (110.0 + 0.04 * x as f64)).abs();
            let k = (-d * d / 2.0).exp();
            let bg = [85.0, 88.0, 86.0];
            let laser = [20.0, 255.0, 35.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });

        let mut reused = LaserDetector::default();
        let mut out_reused = Vec::new();
        // Run full-frame Red, then Auto on green, then shrunk ROI on img2
        assert!(reused.detect(&img1.frame(), &Roi::full(320, 240), &LaserParams::default(), &mut out_reused));
        let auto_p = LaserParams { color: LaserColor::Auto, ..LaserParams::default() };
        assert!(reused.detect(&green_img.frame(), &Roi::full(320, 240), &auto_p, &mut out_reused));
        let shrunk_roi = Roi { y0: 140, spans: vec![(20, 300); 80] };
        assert!(reused.detect(&img2.frame(), &shrunk_roi, &LaserParams::default(), &mut out_reused));

        let mut fresh = LaserDetector::default();
        let mut out_fresh = Vec::new();
        assert!(fresh.detect(&img2.frame(), &shrunk_roi, &LaserParams::default(), &mut out_fresh));
        assert_eq!(out_reused, out_fresh);
        assert_eq!(reused.resp, fresh.resp);
    }

    #[test]
    fn chroma_fast_reject_never_drops_above_threshold_response() {
        // Exhaustively verify for all (u, v) in 0..=255 and extreme Y that rejected chroma
        // samples can never produce a response >= thresh (and == 0 for the exact zero bound).
        for u in 0u16..=255 {
            for v in 0u16..=255 {
                let (ar, ag, ab) = chroma_offsets_16(u as i32 * 16, v as i32 * 16);
                let mut max_red = 0u8;
                let mut max_grn = 0u8;
                for y in [0, 1, 128, 254, 255, (-ar).clamp(0, 255), (-ag).clamp(0, 255), (-ab).clamp(0, 255),
                          (255 - ar).clamp(0, 255), (255 - ag).clamp(0, 255), (255 - ab).clamp(0, 255)] {
                    let r = (y + ar).clamp(0, 255);
                    let g = (y + ag).clamp(0, 255);
                    let b = (y + ab).clamp(0, 255);
                    max_red = max_red.max(response(r, g, b, LaserColor::Red, 0));
                    max_grn = max_grn.max(response(r, g, b, LaserColor::Green, 0));
                }
                if 6 * v + u <= 896 {
                    assert_eq!(max_red, 0, "Red exact-zero failed at u={u}, v={v}: max_red={max_red}");
                }
                if 6 * v + u <= 902 {
                    assert!(max_red < 6, "Red hysteresis low_peak=6 failed at u={u}, v={v}: max_red={max_red}");
                }
                if 6 * v + u <= 908 {
                    assert!(max_red < 12, "Red thresh=12 failed at u={u}, v={v}: max_red={max_red}");
                }
                if 6 * v + u <= 912 {
                    assert!(max_red < 16, "Red thresh=16 failed at u={u}, v={v}: max_red={max_red}");
                }
                if v >= 128 && 2 * v + u >= 384 {
                    assert_eq!(max_grn, 0, "Green exact-zero failed at u={u}, v={v}: max_grn={max_grn}");
                }
                if v >= 126 && 2 * v + u >= 380 {
                    assert!(max_grn < 6, "Green hysteresis low_peak=6 failed at u={u}, v={v}: max_grn={max_grn}");
                }
                if v >= 125 && 2 * v + u >= 378 {
                    assert!(max_grn < 12, "Green thresh=12 failed at u={u}, v={v}: max_grn={max_grn}");
                }
            }
        }

        // Exhaustively verify the warm-orange/wood convex half-space fast-reject over ALL
        // (u, v) in 0..=255 and ALL Y >= y_clamp (and convex blends of any two H2 pairs).
        let mut h2_samples: Vec<(u16, u16, u8)> = Vec::new();
        for u in 0u16..=255 {
            for v in 0u16..=255 {
                let cb4 = (u as i32 * 4) - 512;
                let cr4 = (v as i32 * 4) - 512;
                if 2907 * cr4 + 4058 * cb4 <= -20_480 && 183 * cr4 + 542 * cb4 <= -4_096 {
                    let y_clamp = (((-454 * cb4 + 1023) >> 10) + 2).clamp(1, 254) as u8;
                    let (ar, ag, ab) = chroma_offsets_16(u as i32 * 16, v as i32 * 16);
                    for y in (y_clamp as i32)..=255 {
                        let r = (y + ar).clamp(0, 255);
                        let g = (y + ag).clamp(0, 255);
                        let b = (y + ab).clamp(0, 255);
                        assert_eq!(
                            response(r, g, b, LaserColor::Red, 0),
                            0,
                            "H2 warm-wood fast-reject failed at u={u}, v={v}, y={y} (y_clamp={y_clamp}): rgb=({r},{g},{b})"
                        );
                    }
                    if (u & 7) == 0 && (v & 7) == 0 {
                        h2_samples.push((u * 4, v * 4, y_clamp));
                    }
                }
            }
        }
        for &(u4a, v4a, yca) in &h2_samples {
            for &(u4b, v4b, ycb) in &h2_samples {
                let u16 = 3 * u4a as i32 + u4b as i32;
                let v16 = 3 * v4a as i32 + v4b as i32;
                let (ar, ag, ab) = chroma_offsets_16(u16, v16);
                let yc = yca.max(ycb) as i32;
                for y in [yc, (yc + 255) / 2, 255] {
                    let r = (y + ar).clamp(0, 255);
                    let g = (y + ag).clamp(0, 255);
                    let b = (y + ab).clamp(0, 255);
                    assert_eq!(
                        response(r, g, b, LaserColor::Red, 0),
                        0,
                        "H2 convex blend failed: ({u4a},{v4a})+({u4b},{v4b}) y={y}"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_brighter_specular_bounce_and_tracks_continuous_primary_stripe() {
        // Vertical primary stripe (x = 180.3, response ~100, crisp sigma=1.3) across rows 10..290,
        // PLUS a 2.4x BRIGHTER specular mirror reflection (x = 295.0, response ~245, sigma=2.2)
        // overlapping on rows 100..180. Single-peak detectors jump onto the 245 ghost bounce;
        // Adaptive Contour DP must stay 100% locked on the real continuous stripe!
        let vert = TestImage::new(480, 320, |x, y| {
            let bg: [f64; 3] = [70.0, 72.0, 70.0];
            let mut r = bg[0];
            let mut g = bg[1];
            let mut b = bg[2];
            if y >= 10 && y <= 290 {
                let d1 = (x as f64 - 180.3).abs();
                let k1 = (-d1 * d1 / (2.0 * 1.3 * 1.3)).exp();
                r = r.max(bg[0] + k1 * 110.0);
                g = g * (1.0 - 0.65 * k1);
                b = b * (1.0 - 0.65 * k1);
            }
            if y >= 100 && y <= 180 {
                let d2 = (x as f64 - 295.0).abs();
                let k2 = (-d2 * d2 / (2.0 * 2.2 * 2.2)).exp();
                r = r.max(bg[0] + k2 * 185.0);
                g = g * (1.0 - 0.90 * k2);
                b = b * (1.0 - 0.90 * k2);
            }
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&vert.frame(), &Roi::full(480, 320), &LaserParams::default(), &mut out));
        assert!(out.len() >= 250, "expected >= 250 primary points, got {}", out.len());
        let ghosts = out.iter().filter(|p| (p[0] - 295.0).abs() < 20.0).count();
        assert_eq!(ghosts, 0, "Viterbi contour must reject all {ghosts} brighter specular ghost hits");
        let overlap_real = out.iter().filter(|p| p[1] >= 100.0 && p[1] <= 180.0 && (p[0] - 180.3).abs() < 1.0).count();
        assert!(overlap_real >= 75, "must track real stripe continuously through overlap zone (got {overlap_real}/81)");

        // Same test on the column axis (horizontal primary stripe y=120.4 + brighter bounce y=230 on x=150..250).
        let horiz = TestImage::new(480, 320, |x, y| {
            let bg: [f64; 3] = [70.0, 72.0, 70.0];
            let mut r = bg[0];
            let mut g = bg[1];
            let mut b = bg[2];
            if x >= 20 && x <= 460 {
                let d1 = (y as f64 - 120.4).abs();
                let k1 = (-d1 * d1 / (2.0 * 1.3 * 1.3)).exp();
                r = r.max(bg[0] + k1 * 110.0);
                g = g * (1.0 - 0.65 * k1);
                b = b * (1.0 - 0.65 * k1);
            }
            if x >= 150 && x <= 250 {
                let d2 = (y as f64 - 230.0).abs();
                let k2 = (-d2 * d2 / (2.0 * 2.2 * 2.2)).exp();
                r = r.max(bg[0] + k2 * 185.0);
                g = g * (1.0 - 0.90 * k2);
                b = b * (1.0 - 0.90 * k2);
            }
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        });
        assert!(det.detect(&horiz.frame(), &Roi::full(480, 320), &LaserParams::default(), &mut out));
        let h_ghosts = out.iter().filter(|p| (p[1] - 230.0).abs() < 20.0).count();
        assert_eq!(h_ghosts, 0, "column-axis Viterbi must reject all {h_ghosts} specular bounce hits");
        let h_overlap_real = out.iter().filter(|p| p[0] >= 150.0 && p[0] <= 250.0 && (p[1] - 120.4).abs() < 1.0).count();
        assert!(h_overlap_real >= 95, "column-axis must stay locked across overlap (got {h_overlap_real}/101)");
    }

    #[test]
    fn hysteresis_tracks_continuously_across_mixed_white_and_dark_black_surface() {
        // Real laser crosses bright white material (rows 20..140, response ~240) straight onto
        // matte black rubber (rows 141..260, dim peak ~24, mass below strong min_mass).
        // Also place a disconnected dim noise band at x = 350 with NO strong laser seed.
        let img = TestImage::new(480, 320, |x, y| {
            let d = (x as f64 - 160.2).abs();
            let k = (-d * d / (2.0 * 1.2 * 1.2)).exp();
            if y >= 20 && y <= 140 {
                let bg = [130.0, 132.0, 130.0];
                let laser = [255.0, 15.0, 20.0];
                [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
            } else if y > 140 && y <= 260 {
                // Dim matte-black response (~24 chroma peak, ~45 raw mass << high min_mass=90).
                let bg = [18.0, 18.0, 18.0];
                let laser = [46.0, 16.0, 16.0];
                [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
            } else {
                // Disconnected dim red clutter band on right (must NOT seed a chain!).
                let dn = (x as f64 - 350.0).abs();
                if dn < 2.0 && y >= 20 && y <= 260 {
                    [44, 16, 16]
                } else {
                    [20, 20, 20]
                }
            }
        });
        let params = LaserParams { min_mass: 240.0, ..LaserParams::default() };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(480, 320), &params, &mut out));
        let dark_pts = out.iter().filter(|p| p[1] > 145.0 && p[1] <= 255.0 && (p[0] - 160.2).abs() < 1.5).count();
        assert!(dark_pts >= 90, "hysteresis must continue locked stripe across matte black section (got {dark_pts}/110)");
        let false_noise = out.iter().filter(|p| (p[0] - 350.0).abs() < 20.0).count();
        assert_eq!(false_noise, 0, "unseeded dim noise must be rejected completely");
    }

    #[test]
    fn preserves_clean_step_discontinuity_across_object_edge() {
        // Genuine stepped object (table at x=130 on rows 20..140, sudden 90 px jump to box at x=220 on rows 141..260).
        let img = TestImage::new(480, 320, |x, y| {
            let cx = if y <= 140 { 130.3 } else { 220.6 };
            if y >= 20 && y <= 260 {
                let d = (x as f64 - cx).abs();
                let k = (-d * d / (2.0 * 1.3 * 1.3)).exp();
                let bg = [70.0, 72.0, 70.0];
                let laser = [255.0, 20.0, 30.0];
                [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
            } else {
                [70, 72, 70]
            }
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(480, 320), &LaserParams::default(), &mut out));
        let lower_step = out.iter().filter(|p| p[1] <= 140.0 && (p[0] - 130.3).abs() < 1.0).count();
        let upper_step = out.iter().filter(|p| p[1] > 140.0 && (p[0] - 220.6).abs() < 1.0).count();
        assert!(lower_step >= 110, "table segment missing (got {lower_step})");
        assert!(upper_step >= 110, "stepped object segment missing (got {upper_step})");
    }

    #[test]
    fn adaptive_multiscale_steger_refines_wide_defocused_diagonal_stripe() {
        // Wide defocused / translucent-plastic 45-degree stripe (sigma = 2.9 px, FWHM ≈ 6.8 px).
        let diag = TestImage::new(480, 480, |x, y| {
            let perp = ((y as f64) - (x as f64 + 14.35)).abs() * std::f64::consts::FRAC_1_SQRT_2;
            let k = (-perp * perp / (2.0 * 2.9 * 2.9)).exp();
            let bg = [80.0, 82.0, 80.0];
            let laser = [250.0, 25.0, 35.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&diag.frame(), &Roi::full(480, 480), &LaserParams::default(), &mut out));
        assert!(out.len() >= 200, "only {} wide diagonal points", out.len());
        let mut errs: Vec<f64> = out
            .iter()
            .filter(|p| p[0] > 40.0 && p[0] < 420.0 && p[1] > 40.0 && p[1] < 420.0)
            .map(|p| ((p[1] as f64) - (p[0] as f64 + 14.35)).abs() * std::f64::consts::FRAC_1_SQRT_2)
            .collect();
        errs.sort_by(|a, b| a.total_cmp(b));
        let p95 = errs[(errs.len() as f64 * 0.95) as usize];
        assert!(p95 < 0.30, "wide defocused diagonal p95 perpendicular error {p95:.3} px");
    }

    #[test]
    fn warm_wood_1920x1440_vertical_stripe_is_accurate_and_fast() {
        // Realistic Fold5 1920x1440 warm wooden table (R~130, G~96, B~55 matching real f00400:
        // ~75% passes 6*V+U > 902, ~15% warm-red grain pixels pass response()!) + vertical red stripe.
        let img = TestImage::new(1920, 1440, |x, y| {
            let grain = (((x * 7 + y * 3) % 29) as f64 - 14.0) * 1.1;
            let warm_knot = if (x + y * 2) % 7 == 0 { 16.0 } else { 0.0 };
            let mut r = 128.0 + grain + warm_knot;
            let mut g = 96.0 + grain * 0.6;
            let mut b = 55.0 + grain * 0.3;
            let dx = x as f64 - 960.35;
            if dx.abs() < 8.0 && (200..1240).contains(&y) {
                let k = (-dx * dx / (2.0 * 1.4 * 1.4)).exp();
                r = (r + 180.0 * k).min(255.0);
                g = (g * (1.0 - 0.6 * k)).max(0.0);
                b = (b * (1.0 - 0.5 * k)).max(0.0);
            }
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        });
        let frame = img.frame();
        let full_roi = Roi::full(1920, 1440);
        let corridor_roi = Roi { y0: 0, spans: vec![(680, 1240); 1440] };
        let p = LaserParams::default();
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&frame, &full_roi, &p, &mut out));
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            assert!(det.detect(&frame, &full_roi, &p, &mut out));
        }
        let full_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            assert!(det.detect(&frame, &corridor_roi, &p, &mut out));
        }
        let corr_ms = t1.elapsed().as_secs_f64() * 1000.0 / 10.0;
        eprintln!(
            "1920x1440 warm-wood laser::detect: full={:.2} ms, corridor(560px)={:.2} ms ({} pts)",
            full_ms, corr_ms, out.len()
        );
        assert!(out.len() >= 900, "only {} pts", out.len());
    }

    #[test]
    fn rejects_warm_lit_blue_plastic_and_orange_wood_false_positives() {
        // Real RGB samples from Fold5 20261205-110703 (laser OFF):
        // warm-lit dark blue plastic (R ≈ B > G), orange stickers, Paw Patrol yellow-orange bin, warm wood.
        assert_eq!(response(71, 42, 70, LaserColor::Red, 60), 0, "warm-lit blue plastic (71,42,70) must be 0");
        assert_eq!(response(84, 56, 90, LaserColor::Red, 60), 0, "blue/purple plastic (84,56,90) must be 0");
        assert_eq!(response(28, 24, 47, LaserColor::Red, 60), 0, "dark blue plastic (28,24,47) must be 0");
        assert_eq!(response(139, 56, 16, LaserColor::Red, 60), 0, "orange sticker (139,56,16) must be 0");
        assert_eq!(response(152, 103, 24, LaserColor::Red, 60), 0, "yellow-orange bin (152,103,24) must be 0");
        assert_eq!(response(115, 71, 34, LaserColor::Red, 60), 0, "warm wood table (115,71,34) must be 0");

        // Real 650 nm red & pink/magenta laser pixels must still respond strongly.
        assert!(response(247, 52, 172, LaserColor::Red, 60) > 150, "bright pink laser core must respond");
        assert!(response(165, 45, 75, LaserColor::Red, 60) > 100, "real red-pink laser on metal must respond");
        assert!(response(125, 25, 35, LaserColor::Red, 60) >= 80, "dim real red laser must respond");

        // Full-frame blue plastic + orange sticker + warm wood scene with NO laser must detect nothing.
        let img = TestImage::new(480, 320, |x, y| {
            if x >= 180 && x <= 260 && y >= 60 && y <= 260 {
                if x.abs_diff(210) <= 4 {
                    [145, 68, 16] // orange sticker band
                } else {
                    [71, 42, 70]  // warm-lit dark blue plastic
                }
            } else {
                [122, 78, 36]     // warm wooden table
            }
        });
        let p = LaserParams { color: LaserColor::Red, thresh: 20, min_sat: 60, ..LaserParams::default() };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(!det.detect(&img.frame(), &Roi::full(480, 320), &p, &mut out), "laser-off blue+orange scene emitted {} pts", out.len());
    }

    #[test]
    fn adaptive_level_keeps_bright_laser_over_longer_dim_clutter() {
        // Real laser (shorter vertical segment, bright val ~210) vs a much longer dim red edge (val ~24).
        // With adaptive level = max(thresh, frac*peak) = 38 passed to contour extraction, the dim
        // clutter cannot seed a strong chain and the real laser wins cleanly.
        let img = TestImage::new(480, 320, |x, y| {
            let d_laser = (x as f64 - 240.3).abs();
            if y >= 100 && y <= 190 && d_laser < 4.0 {
                let k = (-d_laser * d_laser / (2.0 * 1.2 * 1.2)).exp();
                let bg = [40.0, 40.0, 40.0];
                let laser = [250.0, 30.0, 120.0];
                return [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8);
            }
            let d_clutter = (y as f64 - 40.0).abs();
            if x >= 20 && x <= 460 && d_clutter < 2.0 {
                return [48, 22, 22]; // dim long red clutter (resp = 26 > thresh 20, but < level 38)
            }
            [35, 35, 35]
        });
        let p = LaserParams { color: LaserColor::Red, thresh: 20, min_sat: 60, ..LaserParams::default() };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(480, 320), &p, &mut out));
        let on_laser = out.iter().filter(|pt| (pt[0] - 240.3).abs() < 2.0).count();
        let on_clutter = out.iter().filter(|pt| (pt[1] - 40.0).abs() < 4.0).count();
        assert!(on_laser >= 75, "must lock on bright laser (got {on_laser})");
        assert_eq!(on_clutter, 0, "longer dim clutter must not hijack frame (got {on_clutter})");
    }

    #[test]
    fn brce_pass1_detects_laser_on_red_object_and_skips_brighter_flat_red_book() {
        // Scenario 1: Giant bright flat red book (x=40..220, R=215, G=20, B=20 -> resp=195)
        // PLUS a dimmer real red laser (x=350.3, R=165, G=35, B=50 -> resp=130) on gray.
        // Without Pass-1 bRCE + flat-surface skip, the flat red book steals all 3 peaks and hides the laser!
        let book_and_laser = TestImage::new(480, 320, |x, y| {
            if x >= 40 && x <= 220 && y >= 30 && y <= 290 {
                return [215, 20, 20];
            }
            if y >= 40 && y <= 280 {
                let d = (x as f64 - 350.3).abs();
                if d < 5.0 {
                    let k = (-d * d / (2.0 * 1.3 * 1.3)).exp();
                    let bg: [f64; 3] = [55.0, 58.0, 56.0];
                    let laser = [175.0, 35.0, 50.0];
                    return [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8);
                }
            }
            [55, 58, 56]
        });
        let p = LaserParams { color: LaserColor::Red, thresh: 20, min_sat: 60, ..LaserParams::default() };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&book_and_laser.frame(), &Roi::full(480, 320), &p, &mut out));
        let on_laser = out.iter().filter(|pt| (pt[0] - 350.3).abs() < 1.2).count();
        let on_book = out.iter().filter(|pt| pt[0] >= 35.0 && pt[0] <= 225.0).count();
        assert!(on_laser >= 200, "real laser must be recovered past flat red book (got {on_laser})");
        assert_eq!(on_book, 0, "flat red book must produce 0 peaks (got {on_book})");

        // Scenario 2: Red laser shining directly across a bright red apple (x=120..360, R=175, G=25, B=25)
        // with additive laser peak at x=240.4 (R=255, G=45, B=85). Must extract exact subpixel centerline!
        let red_apple_laser = TestImage::new(480, 320, |x, y| {
            let in_apple = x >= 120 && x <= 360 && y >= 40 && y <= 280;
            let mut bg = if in_apple { [175.0, 25.0, 25.0] } else { [50.0, 52.0, 50.0] };
            if y >= 50 && y <= 270 {
                let d = (x as f64 - 240.4).abs();
                if d < 5.0 {
                    let k = (-d * d / (2.0 * 1.2 * 1.2)).exp();
                    bg[0] = (bg[0] + 100.0 * k).min(255.0);
                    bg[1] = (bg[1] + 20.0 * k).min(255.0);
                    bg[2] = (bg[2] + 60.0 * k).min(255.0);
                }
            }
            bg.map(|v| v.round().clamp(0.0, 255.0) as u8)
        });
        assert!(det.detect(&red_apple_laser.frame(), &Roi::full(480, 320), &p, &mut out));
        let on_apple = out.iter().filter(|pt| (pt[0] - 240.4).abs() < 1.0).count();
        assert!(on_apple >= 180, "red laser on bright red apple must be extracted cleanly (got {on_apple})");

        // Scenario 3: Flat red book alone with NO laser must produce ZERO detections!
        let book_only = TestImage::new(480, 320, |x, y| {
            if x >= 80 && x <= 380 && y >= 40 && y <= 280 { [215, 20, 20] } else { [55, 58, 56] }
        });
        assert!(!det.detect(&book_only.frame(), &Roi::full(480, 320), &p, &mut out),
            "flat red book with no laser must return false (got {} pts)", out.len());
    }

    #[test]
    fn chroma_blend_seam_preserves_saturated_white_and_magenta_cores() {
        let luma = |[r, g, b]: [u8; 3]| -> u8 {
            (0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64).round().clamp(0.0, 255.0) as u8
        };
        // Saturated white-hot core flanked by wide red bloom halo: must NOT be rejected as seam.
        let white_core = [255, 252, 252];
        let red_halo = [255, 80, 90];
        assert!(!is_chroma_blend_seam(
            white_core, luma(white_core),
            red_halo, luma(red_halo),
            red_halo, luma(red_halo),
            LaserColor::Red,
        ));
        // Magenta laser core flanked by red wings: must NOT be rejected.
        let mag_core = [247, 52, 172];
        let red_wing = [250, 35, 50];
        assert!(!is_chroma_blend_seam(
            mag_core, luma(mag_core),
            red_wing, luma(red_wing),
            red_wing, luma(red_wing),
            LaserColor::Red,
        ));
        // Red laser crossing bright red surface: must NOT be rejected.
        let laser_on_red = [255, 45, 85];
        let bright_red = [252, 20, 20];
        assert!(!is_chroma_blend_seam(
            laser_on_red, luma(laser_on_red),
            bright_red, luma(bright_red),
            bright_red, luma(bright_red),
            LaserColor::Red,
        ));
        // True convex chroma blend seam between orange sticker and blue plastic: MUST still be rejected.
        let orange = [145, 68, 16];
        let blue = [71, 42, 70];
        let seam_mid = [112, 56, 40];
        assert!(is_chroma_blend_seam(
            seam_mid, luma(seam_mid),
            orange, luma(orange),
            blue, luma(blue),
            LaserColor::Red,
        ));
    }

    #[test]
    fn stage_a_handles_more_than_32_simultaneous_open_chains() {
        let p = LaserParams::default();
        let tol = Tolerances::for_frame(1920, 1440, &p);
        let mut lines = vec![LinePeaks::default(); 120];
        // Seed 42 isolated noise peaks in rows 0..14 (3 peaks/row, far apart) so open_ids.len() > 32.
        for r in 0..14 {
            for k in 0..3 {
                let pos = (r * 3 + k) as f32 * 40.0 + 20.0;
                lines[r].push(ScanPeak { pos, val: 90 << 8, fwhm: 2.0, mass: 120.0, steger_x: pos, steger_y: r as f32 });
            }
        }
        // Start the real laser chain on row 15..115 while all 42 noise chains are still within max_gap_u (28).
        for r in 15..115 {
            lines[r].push(ScanPeak { pos: 1850.0, val: 220 << 8, fwhm: 2.2, mass: 400.0, steger_x: 1850.0, steger_y: r as f32 });
        }
        let mut scratch = ContourScratch::default();
        let (mut out_pts, mut out_ref_pts) = (Vec::new(), Vec::new());
        let score = extract_adaptive_contour(
            &lines,
            0,
            true,
            AxisBounds::full(lines.len()),
            &tol,
            &p,
            40 << 8,
            false,
            &mut scratch,
            &mut out_pts,
            &mut out_ref_pts,
        );
        assert!(score > 0.0, "real laser chain beyond 32 open noise chains must still be linked");
        assert!(out_pts.len() >= 95, "expected >= 95 linked laser points, got {}", out_pts.len());
    }

    #[test]
    fn skip_col_pass_does_not_discard_horizontal_laser_beside_vertical_edge() {
        // 100-px vertical red segment at x=80, y=40..140 PLUS a 460-px horizontal laser stripe at y=300, x=110..570.
        let img = TestImage::new(640, 480, |x, y| {
            let bg = [70.0, 72.0, 70.0];
            let laser = [255.0, 25.0, 35.0];
            let mut k = 0.0f64;
            if (40..=140).contains(&y) {
                let dv = (x as f64 - 80.2).abs();
                if dv < 5.0 {
                    k = k.max((-dv * dv / (2.0 * 1.3 * 1.3)).exp());
                }
            }
            if (110..=570).contains(&x) {
                let dh = (y as f64 - 300.4).abs();
                if dh < 5.0 {
                    k = k.max((-dh * dh / (2.0 * 1.3 * 1.3)).exp());
                }
            }
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&img.frame(), &Roi::full(640, 480), &LaserParams::default(), &mut out));
        let on_horiz = out.iter().filter(|pt| (pt[1] - 300.4).abs() < 1.5).count();
        assert!(on_horiz >= 400, "horizontal laser must not be skipped by short vertical edge (got {on_horiz})");
    }

    #[test]
    fn odd_dimensions_rgb_at_and_trailing_roi_do_not_panic() {
        let (w, h) = (101usize, 75usize);
        let (cw, ch) = (w / 2, h / 2);
        let y = vec![120u8; w * h];
        let u = vec![128u8; cw * ch];
        let v = vec![200u8; cw * ch];
        let frame = YuvFrame {
            width: w,
            height: h,
            y: &y,
            y_stride: w,
            u: &u,
            v: &v,
            uv_stride: cw,
            uv_pixel_stride: 1,
        };
        let _ = frame.rgb_at(w - 1, h - 1);
        let _ = frame.rgb_at(w - 1, 0);
        let _ = frame.rgb_at(0, h - 1);
        let trailing_roi = Roi { y0: 0, spans: vec![((cw * 2) as u32, w as u32); h] };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        let _ = det.detect(&frame, &trailing_roi, &LaserParams::default(), &mut out);
    }

    #[test]
    fn steger_g2_kernel_is_zero_mean() {
        for &sigma in &[0.9f32, 1.0, 1.38, 2.14, 3.2, 4.8, 6.0] {
            let k = StegerKernel::new(sigma);
            assert!(k.rad <= 16 && k.klen <= MAX_STEGER_KLEN);
            let sum2: f32 = k.g2[..k.klen].iter().sum();
            assert!(sum2.abs() < 1e-6, "Steger g2 kernel for sigma={sigma} has non-zero DC mean sum={sum2}");
        }
    }

    #[test]
    fn pass2c_recovers_horizontal_stripe_sharing_band_with_brighter_bounce_or_flat_red() {
        // RT-P1-15: 640x480 has 3 bands of 160 rows (band 0 = rows 0..160).
        // Put BOTH a brighter specular bounce (y=32, resp~240) AND a horizontal primary laser
        // (y=115.4, resp~120) inside band 0! Previously Pass 2c saw only 1 peak/col/band and
        // lost the laser across the entire overlap.
        let same_band_bounce = TestImage::new(640, 480, |x, y| {
            let bg: [f64; 3] = [65.0, 68.0, 66.0];
            let mut r = bg[0];
            let mut g = bg[1];
            let mut b = bg[2];
            if (20..=620).contains(&x) {
                let d1 = (y as f64 - 115.4).abs();
                let k1 = (-d1 * d1 / (2.0 * 1.3 * 1.3)).exp();
                r = r.max(bg[0] + k1 * 120.0);
                g *= 1.0 - 0.65 * k1;
                b *= 1.0 - 0.65 * k1;
            }
            if (180..=380).contains(&x) {
                let d2 = (y as f64 - 32.0).abs();
                let k2 = (-d2 * d2 / (2.0 * 2.0 * 2.0)).exp();
                r = r.max(bg[0] + k2 * 190.0);
                g *= 1.0 - 0.90 * k2;
                b *= 1.0 - 0.90 * k2;
            }
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        });
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&same_band_bounce.frame(), &Roi::full(640, 480), &LaserParams::default(), &mut out));
        let ghosts = out.iter().filter(|pt| (pt[1] - 32.0).abs() < 15.0).count();
        assert_eq!(ghosts, 0, "same-band specular bounce must be rejected (got {ghosts} ghosts)");
        let overlap_real = out.iter().filter(|pt| pt[0] >= 180.0 && pt[0] <= 380.0 && (pt[1] - 115.4).abs() < 1.2).count();
        assert!(overlap_real >= 185, "horizontal stripe in same band as bounce vanished (got {overlap_real}/201)");

        // Same band with a giant flat red book (y=15..80, R=215, G=20, B=20) + horizontal laser (y=125.4).
        let same_band_book = TestImage::new(640, 480, |x, y| {
            if (150..=450).contains(&x) && (15..=80).contains(&y) {
                return [215, 20, 20];
            }
            if (20..=620).contains(&x) {
                let d1 = (y as f64 - 125.4).abs();
                if d1 < 5.0 {
                    let k = (-d1 * d1 / (2.0 * 1.3 * 1.3)).exp();
                    let bg: [f64; 3] = [55.0, 58.0, 56.0];
                    let laser = [180.0, 35.0, 50.0];
                    return [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8);
                }
            }
            [55, 58, 56]
        });
        let p = LaserParams { color: LaserColor::Red, thresh: 20, min_sat: 60, ..LaserParams::default() };
        assert!(det.detect(&same_band_book.frame(), &Roi::full(640, 480), &p, &mut out));
        let book_overlap_real = out.iter().filter(|pt| pt[0] >= 150.0 && pt[0] <= 450.0 && (pt[1] - 125.4).abs() < 1.5).count();
        assert!(book_overlap_real >= 280, "horizontal laser under flat red book in same band vanished (got {book_overlap_real}/301)");

        // Single-band (32-row) narrow ROI containing BOTH a brighter bounce (y=106) and primary stripe (y=124).
        let narrow_roi = Roi { y0: 100, spans: vec![(0, 640); 32] };
        let narrow_img = TestImage::new(640, 480, |x, y| {
            let bg: [f64; 3] = [65.0, 68.0, 66.0];
            let mut r = bg[0];
            let mut g = bg[1];
            let mut b = bg[2];
            if (20..=620).contains(&x) {
                let d1 = (y as f64 - 124.3).abs();
                let k1 = (-d1 * d1 / (2.0 * 1.1 * 1.1)).exp();
                r = r.max(bg[0] + k1 * 125.0);
                g *= 1.0 - 0.65 * k1;
                b *= 1.0 - 0.65 * k1;
            }
            if (200..=340).contains(&x) {
                let d2 = (y as f64 - 106.0).abs();
                let k2 = (-d2 * d2 / (2.0 * 1.4 * 1.4)).exp();
                r = r.max(bg[0] + k2 * 190.0);
                g *= 1.0 - 0.90 * k2;
                b *= 1.0 - 0.90 * k2;
            }
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        });
        assert!(det.detect(&narrow_img.frame(), &narrow_roi, &LaserParams::default(), &mut out));
        let narrow_overlap = out.iter().filter(|pt| pt[0] >= 200.0 && pt[0] <= 340.0 && (pt[1] - 124.3).abs() < 1.5).count();
        assert!(narrow_overlap >= 125, "32-row single-band ROI dropped secondary stripe (got {narrow_overlap}/141)");
    }

    #[test]
    fn viterbi_virtual_gap_prevents_dropout_lock_onto_brighter_ghost() {
        // RT-P1-18: Primary chain A spans rows 10..290 at x=180.0 (val=120), with 1-row dropout
        // at row 120 and 3-row dropout at rows 160..=162 right inside an overlap with a brighter
        // ghost reflection B spanning rows 90..230 at x=300.0 (val=240).
        // Without virtual carry-forward gap states, A's 1-row dropout forces A->B (-2.0) and
        // locks onto B for 100+ scanlines because B->A costs -25.0.
        let p = LaserParams::default();
        let tol = Tolerances::for_frame(640, 480, &p);
        let mut lines = vec![LinePeaks::default(); 300];
        for r in 10..290 {
            let primary_dropped = r == 120 || (160..=162).contains(&r);
            if !primary_dropped {
                lines[r].push(ScanPeak { pos: 180.0, val: 120 << 8, fwhm: 2.2, mass: 260.0, steger_x: 180.0, steger_y: r as f32 });
            }
            if (90..=230).contains(&r) {
                lines[r].push(ScanPeak { pos: 300.0, val: 240 << 8, fwhm: 3.5, mass: 520.0, steger_x: 300.0, steger_y: r as f32 });
            }
        }
        let mut scratch = ContourScratch::default();
        let (mut out_pts, mut out_ref_pts) = (Vec::new(), Vec::new());
        let score = extract_adaptive_contour(
            &lines,
            0,
            true,
            AxisBounds::full(lines.len()),
            &tol,
            &p,
            40 << 8,
            false,
            &mut scratch,
            &mut out_pts,
            &mut out_ref_pts,
        );
        assert!(score > 0.0, "expected valid contour");
        let ghosts = out_pts.iter().filter(|pt| (pt[0] - 300.0).abs() < 20.0).count();
        assert_eq!(ghosts, 0, "primary dropout must NOT lock onto ghost reflection (got {ghosts} ghost pts)");
        let primary = out_pts.iter().filter(|pt| (pt[0] - 180.0).abs() < 2.0).count();
        assert_eq!(primary, 276, "all 276 real primary points must be emitted without virtual dummies");
    }

    #[test]
    fn detects_4080x3060_vertical_and_horizontal_stripes_with_4k_coarse_prefilter() {
        // Synthesize realistic Fold5 4080x3060 NV21 YUV_420_888 frames (12.48 MP) to verify:
        // 1. Coarse criss-cross chroma pre-filter + scaled halo_r / Steger kernels recover full
        //    vertical (including saturated white-hot 14 px core + far red distractor) AND thin
        //    horizontal stripes with sub-pixel accuracy (< 0.35 px RMS).
        // 2. Measure real 4080x3060 frame detection latency.
        let (w, h) = (4080usize, 3060usize);
        let (cw, ch) = (w / 2, h / 2);
        let mut y_plane = vec![68u8; w * h];
        // NV21 interleaved VU chroma (uv_pixel_stride = 2) with neutral gray (128, 128).
        let mut uv_interleaved = vec![128u8; cw * ch * 2];

        // Paint a tilted vertical red laser stripe across rows 120..2940 with a bright saturated
        // white-hot core (~12 px wide) around x_true(y) = 1980.35 + 0.04 * (y - 1530).
        // Use centered 2x2 chroma siting matching real Camera2 ISP YUV_420_888 output.
        let x_true_fn = |y: f64| -> f64 { 1980.35 + 0.04 * (y - 1530.0) };
        let stripe_rgb = |x: f64, y: f64| -> (f64, f64, f64) {
            let xt = x_true_fn(y);
            let d = (x - xt).abs();
            let k = (-d * d / (2.0 * 5.2 * 5.2)).exp();
            let r = (68.0 + 360.0 * k).clamp(0.0, 255.0);
            let g = if d <= 5.0 { (68.0 + 185.0 * (1.0 - d / 5.5)).clamp(0.0, 255.0) } else { (68.0 * (1.0 - 0.7 * k)).clamp(0.0, 255.0) };
            (r, g, g)
        };
        for y in 120..2940 {
            let xt = x_true_fn(y as f64);
            let x0 = (xt.floor() as isize - 24).max(0) as usize;
            let x1 = (xt.ceil() as isize + 24).min((w - 1) as isize) as usize;
            let row_off = y * w;
            for x in x0..=x1 {
                let (r, g, b) = stripe_rgb(x as f64, y as f64);
                y_plane[row_off + x] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
                if (y & 1) == 0 && (x & 1) == 0 {
                    let (rc, gc, bc) = stripe_rgb(x as f64 + 0.5, y as f64 + 0.5);
                    let u = (128.0 - 0.168736 * rc - 0.331264 * gc + 0.5 * bc).round().clamp(0.0, 255.0) as u8;
                    let v = (128.0 + 0.5 * rc - 0.418688 * gc - 0.081312 * bc).round().clamp(0.0, 255.0) as u8;
                    let ci = (y / 2) * (cw * 2) + (x / 2) * 2;
                    uv_interleaved[ci] = v;
                    uv_interleaved[ci + 1] = u;
                }
            }
        }
        // Add a flat red distractor rectangle far away on the left edge (x=100..260, y=400..700).
        for y in 400..700 {
            for x in 100..260 {
                y_plane[y * w + x] = 90;
                if (y & 1) == 0 && (x & 1) == 0 {
                    let ci = (y / 2) * (cw * 2) + (x / 2) * 2;
                    uv_interleaved[ci] = 205;
                    uv_interleaved[ci + 1] = 95;
                }
            }
        }

        let frame = YuvFrame {
            width: w,
            height: h,
            y: &y_plane,
            y_stride: w,
            u: &uv_interleaved[1..],
            v: &uv_interleaved[..],
            uv_stride: cw * 2,
            uv_pixel_stride: 2,
        };
        let roi = Roi::full(w, h);
        let corridor_roi = Roi { y0: 0, spans: vec![(1600, 2360); h] };
        let p = LaserParams { color: LaserColor::Red, thresh: 20, min_sat: 60, ..LaserParams::default() };
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        // Warm up buffers once, then time steady-state 4080x3060 full-frame & tracked-corridor detection.
        assert!(det.detect(&frame, &roi, &p, &mut out));
        let t0 = std::time::Instant::now();
        assert!(det.detect(&frame, &roi, &p, &mut out));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tc0 = std::time::Instant::now();
        let mut out_cor = Vec::new();
        assert!(det.detect(&frame, &corridor_roi, &p, &mut out_cor));
        let cor_ms = tc0.elapsed().as_secs_f64() * 1000.0;
        assert!(out.len() >= 2700, "expected >= 2700 4K vertical stripe points, got {}", out.len());
        let mut sq_err = 0.0f64;
        for pt in &out {
            let err = pt[0] as f64 - x_true_fn(pt[1] as f64);
            sq_err += err * err;
        }
        let rms = (sq_err / out.len() as f64).sqrt();
        println!(
            "4080x3060 vertical laser detect: {} pts, rms={:.3} px, full={:.2} ms, corridor(760px)={:.2} ms",
            out.len(), rms, elapsed_ms, cor_ms
        );
        assert!(rms < 0.25, "expected sub-pixel 4K vertical RMS < 0.25 px (0.08mm @ 25cm), got {rms:.3}");

        // Now paint a thin horizontal red stripe at y=1503.4 (non-multiple of 8 to exercise
        // the criss-cross horizontal probe!) across x=400..3600 on a clean 4080x3060 frame.
        y_plane.fill(68);
        uv_interleaved.fill(128);
        let y_true = 1503.4f64;
        let h_rgb = |y: f64| -> (f64, f64, f64) {
            let d = (y - y_true).abs();
            let k = (-d * d / (2.0 * 2.4 * 2.4)).exp();
            let r = (68.0 + 180.0 * k).clamp(0.0, 255.0);
            let g = (68.0 * (1.0 - 0.85 * k)).clamp(0.0, 255.0);
            (r, g, g)
        };
        for x in 400..3600 {
            for y in 1492..=1515 {
                let (r, g, b) = h_rgb(y as f64);
                y_plane[y * w + x] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
                if (y & 1) == 0 && (x & 1) == 0 {
                    let (rc, gc, bc) = h_rgb(y as f64 + 0.5);
                    let u = (128.0 - 0.168736 * rc - 0.331264 * gc + 0.5 * bc).round().clamp(0.0, 255.0) as u8;
                    let v = (128.0 + 0.5 * rc - 0.418688 * gc - 0.081312 * bc).round().clamp(0.0, 255.0) as u8;
                    let ci = (y / 2) * (cw * 2) + (x / 2) * 2;
                    uv_interleaved[ci] = v;
                    uv_interleaved[ci + 1] = u;
                }
            }
        }
        let h_frame = YuvFrame {
            width: w,
            height: h,
            y: &y_plane,
            y_stride: w,
            u: &uv_interleaved[1..],
            v: &uv_interleaved[..],
            uv_stride: cw * 2,
            uv_pixel_stride: 2,
        };
        let th0 = std::time::Instant::now();
        assert!(det.detect(&h_frame, &roi, &p, &mut out));
        let h_ms = th0.elapsed().as_secs_f64() * 1000.0;
        assert!(out.len() >= 3000, "expected >= 3000 4K horizontal stripe points, got {}", out.len());
        let h_rms = (out.iter().map(|pt| (pt[1] as f64 - y_true).powi(2)).sum::<f64>() / out.len() as f64).sqrt();
        println!("4080x3060 horizontal laser detect: {} pts, rms={:.3} px, full={:.2} ms", out.len(), h_rms, h_ms);
        assert!(h_rms < 0.20, "expected sub-pixel 4K horizontal RMS < 0.20 px, got {h_rms:.3}");
    }

    #[test]
    fn gpu_pass1_is_bit_exact_with_cpu_across_all_scenarios() {
        let mut probe = LaserDetector::default();
        probe.set_gpu_mode(GpuLaserMode::ForceGpu);
        let probe_img = stripe_image(64, 64, |x| 32.0 + 0.0 * x);
        let mut tmp = Vec::new();
        let _ = probe.detect(&probe_img.frame(), &Roi::full(64, 64), &LaserParams::default(), &mut tmp);
        if !probe.stats.gpu_used {
            eprintln!("Skipping GPU parity test: no Vulkan compute device available");
            return;
        }
        eprintln!("Testing bit-exact GPU vs CPU parity on Vulkan device: {:?}", probe.gpu_device_name());

        let assert_exact = |name: &str, f: &YuvFrame, roi: &Roi, p: &LaserParams| {
            let mut cpu = LaserDetector::default();
            cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
            let mut gpu = LaserDetector::default();
            gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
            let mut out_c = Vec::new();
            let mut out_g = Vec::new();
            let ok_c = cpu.detect(f, roi, p, &mut out_c);
            let ok_g = gpu.detect(f, roi, p, &mut out_g);
            assert!(gpu.stats.gpu_used, "{name}: GPU pipeline did not run");
            assert!(gpu.resp.is_empty(), "{name}: GPU path must NOT allocate/copy CPU resp!");
            assert_eq!(cpu.stats.peak, gpu.stats.peak, "{name}: peak mismatch");
            assert_eq!(cpu.stats.above_level, gpu.stats.above_level, "{name}: above_level mismatch");
            if (cpu.stats.peak as f32) >= (p.thresh as f32).max(1.0)
                && (cpu.stats.above_level as usize) >= p.min_points
            {
                let y0 = roi.y0.min(f.height);
                let y1 = roi.y1().min(f.height);
                for y in y0..y1 {
                    let rc = cpu.row_peaks[y];
                    let rg = gpu.row_peaks[y];
                    assert_eq!(rc.count, rg.count, "{name}: row_peaks[{y}].count mismatch ({rc:?} vs {rg:?})");
                    for k in 0..rc.count as usize {
                        assert_eq!(rc.peaks[k].pos.to_bits(), rg.peaks[k].pos.to_bits(), "{name}: row[{y}][{k}].pos mismatch");
                        assert_eq!(rc.peaks[k].val, rg.peaks[k].val, "{name}: row[{y}][{k}].val mismatch");
                        assert_eq!(rc.peaks[k].fwhm.to_bits(), rg.peaks[k].fwhm.to_bits(), "{name}: row[{y}][{k}].fwhm mismatch");
                        assert_eq!(rc.peaks[k].mass.to_bits(), rg.peaks[k].mass.to_bits(), "{name}: row[{y}][{k}].mass mismatch");
                    }
                }
                if !cpu.col_pts.is_empty() && !gpu.col_pts.is_empty() {
                    for x in 0..f.width {
                        let cc = cpu.col_peaks[x];
                        let cg = gpu.col_peaks[x];
                        assert_eq!(cc.count, cg.count, "{name}: col_peaks[{x}].count mismatch ({cc:?} vs {cg:?})");
                        for k in 0..cc.count as usize {
                            assert_eq!(cc.peaks[k].pos.to_bits(), cg.peaks[k].pos.to_bits(), "{name}: col[{x}][{k}].pos mismatch");
                            assert_eq!(cc.peaks[k].val, cg.peaks[k].val, "{name}: col[{x}][{k}].val mismatch");
                            assert_eq!(cc.peaks[k].fwhm.to_bits(), cg.peaks[k].fwhm.to_bits(), "{name}: col[{x}][{k}].fwhm mismatch");
                            assert_eq!(cc.peaks[k].mass.to_bits(), cg.peaks[k].mass.to_bits(), "{name}: col[{x}][{k}].mass mismatch");
                        }
                    }
                }
            }
            assert_eq!(ok_c, ok_g, "{name}: found mismatch");
            assert_eq!(out_c.len(), out_g.len(), "{name}: point count mismatch");
            let mut max_diff = 0.0f32;
            for (pc, pg) in out_c.iter().zip(out_g.iter()) {
                max_diff = max_diff.max((pc[0] - pg[0]).abs()).max((pc[1] - pg[1]).abs());
            }
            assert!(
                max_diff <= 2e-4,
                "{name}: point coords differed by {max_diff} px (exceeds 2e-4 px GPU f32 sqrt/div tolerance)"
            );
            eprintln!("  {name}: ok (n={}, max_diff={max_diff:.6} px)", out_g.len());
        };

        // 1. Horizontal saturated plateau with asymmetric clutter
        let true_y = 160.35f64;
        let horiz_sat = TestImage::new(480, 320, |_x, y| {
            let dy = y as f64 - true_y;
            let d = dy.abs();
            if d <= 3.5 {
                [255, 255, 255]
            } else if d <= 6.0 {
                let t = 1.0 - (d - 3.5) / 2.5;
                [255, (50.0 + 50.0 * (1.0 - t)) as u8, (55.0 + 45.0 * (1.0 - t)) as u8]
            } else if dy > 6.0 && dy <= 16.0 {
                [140, 100, 102]
            } else {
                [120, 122, 120]
            }
        });
        assert_exact("horiz_sat_480x320", &horiz_sat.frame(), &Roi::full(480, 320), &LaserParams::default());

        // 2. Vertical saturated plateau with asymmetric clutter
        let true_x = 240.35f64;
        let vert_sat = TestImage::new(480, 320, |x, _y| {
            let dx = x as f64 - true_x;
            let d = dx.abs();
            if d <= 3.5 {
                [255, 255, 255]
            } else if d <= 6.0 {
                let t = 1.0 - (d - 3.5) / 2.5;
                [255, (50.0 + 50.0 * (1.0 - t)) as u8, (55.0 + 45.0 * (1.0 - t)) as u8]
            } else if dx > 6.0 && dx <= 16.0 {
                [140, 100, 102]
            } else {
                [120, 122, 120]
            }
        });
        assert_exact("vert_sat_480x320", &vert_sat.frame(), &Roi::full(480, 320), &LaserParams::default());

        // 3. Odd dimensions + cropped non-zero ROI (raw YuvFrame, matching odd_dimensions test)
        let (ow, oh) = (199usize, 151usize);
        let (ocw, och) = (ow / 2, oh / 2);
        let mut oy = vec![110u8; ow * oh];
        let mut ou = vec![128u8; ocw * och];
        let mut ov = vec![128u8; ocw * och];
        for yy in 0..oh {
            for xx in 0..ow {
                let d = (yy as f64 - (70.3 + 0.12 * xx as f64)).abs();
                if d <= 2.5 {
                    oy[yy * ow + xx] = 160;
                    let cx = (xx / 2).min(ocw - 1);
                    let cy = (yy / 2).min(och - 1);
                    ou[cy * ocw + cx] = 84;
                    ov[cy * ocw + cx] = 240;
                }
            }
        }
        let odd_frame = YuvFrame {
            width: ow, height: oh, y: &oy, y_stride: ow,
            u: &ou, v: &ov, uv_stride: ocw, uv_pixel_stride: 1,
        };
        let mut odd_roi = Roi { y0: 25, spans: vec![(17, 183); 105] };
        odd_roi.spans[10] = (40, 40);
        assert_exact("odd_cropped_199x151", &odd_frame, &odd_roi, &LaserParams::default());

        // 4. Green stripe
        let green_img = TestImage::new(320, 240, |x, y| {
            let d = (y as f64 - (110.25 + 0.08 * x as f64)).abs();
            let k = (-d * d / 2.0).exp();
            let bg = [85.0, 88.0, 86.0];
            let laser = [20.0, 255.0, 35.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let p_green = LaserParams { color: LaserColor::Green, ..LaserParams::default() };
        assert_exact("green_320x240", &green_img.frame(), &Roi::full(320, 240), &p_green);

        // 5. NV12 and NV21 semi-planar 1920x1440 warm wood (real Fold5 format)
        let (w, h) = (1920usize, 1440usize);
        let warm = TestImage::new(w, h, |x, y| {
            let cx = 960.35 + 120.0 * (y as f64 / 300.0).sin();
            let dx = (x as f64 - cx).abs();
            if dx <= 6.0 && y >= 120 && y < 1320 {
                let k = (-dx * dx / 2.2).exp();
                let bg = [180.0, 130.0, 95.0];
                let ls = [255.0, 20.0, 25.0];
                [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + ls[i] * k).round() as u8)
            } else {
                [175, 126, 92]
            }
        });
        let cw = w / 2;
        let ch = h / 2;
        let mut nv12 = vec![0u8; cw * ch * 2];
        let mut nv21 = vec![0u8; cw * ch * 2];
        for i in 0..(cw * ch) {
            nv12[i * 2] = warm.u[i];
            nv12[i * 2 + 1] = warm.v[i];
            nv21[i * 2] = warm.v[i];
            nv21[i * 2 + 1] = warm.u[i];
        }
        let f_nv12 = YuvFrame {
            width: w, height: h, y: &warm.y, y_stride: w,
            u: &nv12[0..nv12.len() - 1], v: &nv12[1..], uv_stride: w, uv_pixel_stride: 2,
        };
        let f_nv21 = YuvFrame {
            width: w, height: h, y: &warm.y, y_stride: w,
            u: &nv21[1..], v: &nv21[0..nv21.len() - 1], uv_stride: w, uv_pixel_stride: 2,
        };
        assert_exact("nv12_warm_1920x1440", &f_nv12, &Roi::full(w, h), &LaserParams::default());
        assert_exact("nv21_warm_1920x1440", &f_nv21, &Roi::full(w, h), &LaserParams::default());

        // 6. Reused detector across ROI shrink/grow/empty/color-switch (multi-frame parity)
        let mut cpu_r = LaserDetector::default();
        cpu_r.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut gpu_r = LaserDetector::default();
        gpu_r.set_gpu_mode(GpuLaserMode::ForceGpu);
        let empty = TestImage::new(320, 240, |_, _| [100, 105, 100]);
        let img4 = stripe_image(320, 240, |x| 95.4 - 0.07 * x);
        let seq: Vec<(&str, YuvFrame<'_>, Roi, LaserParams)> = vec![
            ("seq1_full", green_img.frame(), Roi::full(320, 240), p_green),
            ("seq2_empty", empty.frame(), Roi::full(320, 240), LaserParams::default()),
            ("seq3_crop", green_img.frame(), Roi { y0: 40, spans: vec![(30, 280); 160] }, p_green),
            ("seq4_red", img4.frame(), Roi::full(320, 240), LaserParams::default()),
            ("seq5_vert_sat", vert_sat.frame(), Roi::full(480, 320), LaserParams::default()),
            ("seq6_horiz_sat", horiz_sat.frame(), Roi::full(480, 320), LaserParams::default()),
        ];
        for (name, fr, roi, p) in seq {
            let mut oc = Vec::new();
            let mut og = Vec::new();
            let kc = cpu_r.detect(&fr, &roi, &p, &mut oc);
            let kg = gpu_r.detect(&fr, &roi, &p, &mut og);
            assert_eq!(kc, kg, "{name}: reused found mismatch");
            assert_eq!(oc.len(), og.len(), "{name}: reused point count mismatch");
            let mut max_d = 0.0f32;
            for (pc, pg) in oc.iter().zip(og.iter()) {
                max_d = max_d.max((pc[0] - pg[0]).abs()).max((pc[1] - pg[1]).abs());
            }
            assert!(max_d <= 2e-4, "{name}: reused points differed by {max_d} px");
            if name == "seq6_horiz_sat" {
                let h_bias_c: f64 = oc.iter().map(|pt| pt[1] as f64 - true_y).sum::<f64>() / oc.len() as f64;
                let h_bias_g: f64 = og.iter().map(|pt| pt[1] as f64 - true_y).sum::<f64>() / og.len() as f64;
                eprintln!("seq6_horiz_sat: cpu bias={h_bias_c:+.4} px (n={}), gpu bias={h_bias_g:+.4} px (n={})", oc.len(), og.len());
            }
        }

        // 7. Steady-state 1920x1440 NV21 warm-wood benchmark (CPU vs Vulkan GPU)
        let mut bench_cpu = LaserDetector::default();
        bench_cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut bench_gpu = LaserDetector::default();
        bench_gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut ob = Vec::new();
        let full_roi = Roi::full(w, h);
        let lp = LaserParams::default();
        for _ in 0..3 {
            let _ = bench_cpu.detect(&f_nv21, &full_roi, &lp, &mut ob);
            let _ = bench_gpu.detect(&f_nv21, &full_roi, &lp, &mut ob);
        }
        let t_c0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = bench_cpu.detect(&f_nv21, &full_roi, &lp, &mut ob);
        }
        let cpu_ms = t_c0.elapsed().as_secs_f64() * 100.0;
        let t_g0 = std::time::Instant::now();
        let (mut up_sum, mut disp_sum) = (0.0f64, 0.0f64);
        for _ in 0..10 {
            let _ = bench_gpu.detect(&f_nv21, &full_roi, &lp, &mut ob);
            if let Some(g) = bench_gpu.gpu.as_ref() {
                up_sum += g.last_upload_ms as f64;
                disp_sum += g.last_dispatch_ms as f64;
            }
        }
        let gpu_ms = t_g0.elapsed().as_secs_f64() * 100.0;
        let (up_ms, disp_ms) = (up_sum / 10.0, disp_sum / 10.0);
        let post_ms = (gpu_ms - up_ms - disp_ms).max(0.0);
        if let Some(g) = bench_gpu.gpu.as_ref() {
            eprintln!(
                "1920x1440 NV21 warm-wood (10-frame avg): CPU={cpu_ms:.2} ms vs GPU={gpu_ms:.2} ms (up={up_ms:.2}, disp={disp_ms:.2}[s1={:.2} stg={:.2}], hw: fill={:.2} p1={:.2} rowPk={:.2} colRed={:.2} colSF={:.2} colSA={:.2} colPk={:.2} stg={:.2}, post={post_ms:.2})",
                g.last_s1_wall_ms, g.last_steger_wall_ms, g.last_fill_gpu_ms, g.last_pass1_gpu_ms, g.last_row_pk_gpu_ms, g.last_col_red_gpu_ms, g.last_col_sf_gpu_ms, g.last_col_sat_gpu_ms, g.last_col_pk_gpu_ms, g.last_steger_gpu_ms
            );
        }

        // Also benchmark a cluttered reddish room (forces CPU full-frame Pass 1 across 100% of frame)
        let clutter = TestImage::new(w, h, |x, y| {
            let cx = 960.35 + 120.0 * (y as f64 / 300.0).sin();
            let dx = (x as f64 - cx).abs();
            if dx <= 5.0 && y >= 120 && y < 1320 {
                let k = (-dx * dx / 2.0).exp();
                let bg = [180.0, 95.0, 90.0];
                let ls = [255.0, 15.0, 20.0];
                [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + ls[i] * k).round() as u8)
            } else {
                // Reddish-pink textured room clutter that defeats coarse chroma skip
                let n = ((x * 37 + y * 17) & 15) as u8;
                [165 + n, 115, 120]
            }
        });
        let mut nv21_c = vec![0u8; cw * ch * 2];
        for i in 0..(cw * ch) {
            nv21_c[i * 2] = clutter.v[i];
            nv21_c[i * 2 + 1] = clutter.u[i];
        }
        let f_clutter = YuvFrame {
            width: w, height: h, y: &clutter.y, y_stride: w,
            u: &nv21_c[1..], v: &nv21_c[0..nv21_c.len() - 1], uv_stride: w, uv_pixel_stride: 2,
        };
        assert_exact("nv21_clutter_1920x1440", &f_clutter, &full_roi, &lp);
        for _ in 0..2 {
            let _ = bench_cpu.detect(&f_clutter, &full_roi, &lp, &mut ob);
            let _ = bench_gpu.detect(&f_clutter, &full_roi, &lp, &mut ob);
        }
        let tc1 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = bench_cpu.detect(&f_clutter, &full_roi, &lp, &mut ob);
        }
        let cpu_c_ms = tc1.elapsed().as_secs_f64() * 100.0;
        let tg1 = std::time::Instant::now();
        let (mut up_c_sum, mut disp_c_sum) = (0.0f64, 0.0f64);
        for _ in 0..10 {
            let _ = bench_gpu.detect(&f_clutter, &full_roi, &lp, &mut ob);
            if let Some(g) = bench_gpu.gpu.as_ref() {
                up_c_sum += g.last_upload_ms as f64;
                disp_c_sum += g.last_dispatch_ms as f64;
            }
        }
        let gpu_c_ms = tg1.elapsed().as_secs_f64() * 100.0;
        let (up_c, disp_c) = (up_c_sum / 10.0, disp_c_sum / 10.0);
        let post_c = (gpu_c_ms - up_c - disp_c).max(0.0);
        if let Some(g) = bench_gpu.gpu.as_ref() {
            eprintln!(
                "1920x1440 NV21 cluttered-room (10-frame avg): CPU={cpu_c_ms:.2} ms vs GPU={gpu_c_ms:.2} ms (up={up_c:.2}, disp={disp_c:.2}[s1={:.2} stg={:.2}], hw: fill={:.2} p1={:.2} rowPk={:.2} colRed={:.2} colSF={:.2} colSA={:.2} colPk={:.2} stg={:.2}, post={post_c:.2})",
                g.last_s1_wall_ms, g.last_steger_wall_ms, g.last_fill_gpu_ms, g.last_pass1_gpu_ms, g.last_row_pk_gpu_ms, g.last_col_red_gpu_ms, g.last_col_sf_gpu_ms, g.last_col_sat_gpu_ms, g.last_col_pk_gpu_ms, g.last_steger_gpu_ms
            );
        }

        // 8. Worst-case Fold5 scenario: cluttered reddish room with NO laser at roi=100%
        // (forces BOTH row peak search AND full-frame column peak search across all 1920 cols!).
        let clutter_nolaser = TestImage::new(w, h, |x, y| {
            let n = ((x * 37 + y * 17) & 31) as u8;
            let stripe_ish = if ((x / 40 + y / 40) & 1) == 0 { 25 } else { 0 };
            [180u8.saturating_add(n).saturating_add(stripe_ish), 95, 100]
        });
        let mut nv21_nl = vec![0u8; cw * ch * 2];
        for i in 0..(cw * ch) {
            nv21_nl[i * 2] = clutter_nolaser.v[i];
            nv21_nl[i * 2 + 1] = clutter_nolaser.u[i];
        }
        let f_nolaser = YuvFrame {
            width: w, height: h, y: &clutter_nolaser.y, y_stride: w,
            u: &nv21_nl[1..], v: &nv21_nl[0..nv21_nl.len() - 1], uv_stride: w, uv_pixel_stride: 2,
        };
        assert_exact("nv21_clutter_nolaser_1920x1440", &f_nolaser, &full_roi, &lp);
        for _ in 0..2 {
            let _ = bench_cpu.detect(&f_nolaser, &full_roi, &lp, &mut ob);
            let _ = bench_gpu.detect(&f_nolaser, &full_roi, &lp, &mut ob);
        }
        let tc2 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = bench_cpu.detect(&f_nolaser, &full_roi, &lp, &mut ob);
        }
        let cpu_nl_ms = tc2.elapsed().as_secs_f64() * 100.0;
        let tg2 = std::time::Instant::now();
        let (mut up_nl_sum, mut disp_nl_sum) = (0.0f64, 0.0f64);
        for _ in 0..10 {
            let _ = bench_gpu.detect(&f_nolaser, &full_roi, &lp, &mut ob);
            if let Some(g) = bench_gpu.gpu.as_ref() {
                up_nl_sum += g.last_upload_ms as f64;
                disp_nl_sum += g.last_dispatch_ms as f64;
            }
        }
        let gpu_nl_ms = tg2.elapsed().as_secs_f64() * 100.0;
        let (up_nl, disp_nl) = (up_nl_sum / 10.0, disp_nl_sum / 10.0);
        let post_nl = (gpu_nl_ms - up_nl - disp_nl).max(0.0);
        if let Some(g) = bench_gpu.gpu.as_ref() {
            eprintln!(
                "1920x1440 NV21 cluttered-NO-laser roi=100% (10-frame avg): CPU={cpu_nl_ms:.2} ms vs GPU={gpu_nl_ms:.2} ms (up={up_nl:.2}, disp={disp_nl:.2}[s1={:.2} stg={:.2}], hw: fill={:.2} p1={:.2} rowPk={:.2} colRed={:.2} colSF={:.2} colSA={:.2} colPk={:.2} stg={:.2}, post={post_nl:.2})",
                g.last_s1_wall_ms, g.last_steger_wall_ms, g.last_fill_gpu_ms, g.last_pass1_gpu_ms, g.last_row_pk_gpu_ms, g.last_col_red_gpu_ms, g.last_col_sf_gpu_ms, g.last_col_sat_gpu_ms, g.last_col_pk_gpu_ms, g.last_steger_gpu_ms
            );
        }

        // 9. Stale-buffer guard: full-frame red clutter followed immediately by narrow tilted ROI
        // whose stripe sits right next to the ROI border (must NEVER read stale prior-frame bytes).
        let tilted_spans: Vec<(u32, u32)> = (100..1300)
            .map(|y| {
                let cx = 960.35 + 120.0 * (y as f64 / 300.0).sin();
                let a = (cx - 18.0).max(0.0) as u32;
                let b = (cx + 18.0).min(w as f64) as u32;
                (a, b)
            })
            .collect();
        let tilted_roi = Roi { y0: 100, spans: tilted_spans };
        let mut oc_s = Vec::new();
        let mut og_s = Vec::new();
        let _ = bench_cpu.detect(&f_nolaser, &full_roi, &lp, &mut oc_s);
        let _ = bench_gpu.detect(&f_nolaser, &full_roi, &lp, &mut og_s);
        let kc_s = bench_cpu.detect(&f_nv21, &tilted_roi, &lp, &mut oc_s);
        let kg_s = bench_gpu.detect(&f_nv21, &tilted_roi, &lp, &mut og_s);
        assert_eq!(kc_s, kg_s, "stale_roi: found mismatch");
        assert_eq!(oc_s.len(), og_s.len(), "stale_roi: point count differed after full->narrow tilted ROI switch!");
        let mut stale_max_d = 0.0f32;
        for (pc, pg) in oc_s.iter().zip(og_s.iter()) {
            stale_max_d = stale_max_d.max((pc[0] - pg[0]).abs()).max((pc[1] - pg[1]).abs());
        }
        assert!(
            stale_max_d <= 2e-4,
            "stale_roi: points differed by {stale_max_d} px after full->narrow tilted ROI switch!"
        );
        // Also verify GPU-after-clutter == fresh-GPU bit-for-bit (0 ULP), proving zero stale buffer leaks.
        let mut fresh_gpu = LaserDetector::default();
        fresh_gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut og_fresh = Vec::new();
        assert_eq!(fresh_gpu.detect(&f_nv21, &tilted_roi, &lp, &mut og_fresh), kg_s);
        assert_eq!(og_s, og_fresh, "stale_roi: reused GPU output differed from fresh GPU!");
    }

    #[test]
    fn close_range_blooming_green_laser_1920x1440_tracks_accurately_on_cpu_and_gpu() {
        // Simulates a bright 520 nm green line laser at ~20-23 cm on a 1920x1440 Fold5 frame:
        // 28 px wide saturated white-hot core (R=G=B=255) flanked by 18 px bright green bloom halos
        // on both sides (total stripe+bloom ~64 px wide). Must track the exact center on BOTH CPU
        // and Vulkan GPU with bit-exact parity, while a pure white ceiling light without green halos
        // is completely rejected.
        let (w, h) = (1920usize, 1440usize);
        let true_x = 960.25f64;
        let img = TestImage::new(w, h, |x, _y| {
            let d = (x as f64 - true_x).abs();
            if d <= 14.0 {
                [255, 255, 255]
            } else if d <= 32.0 {
                let t = 1.0 - (d - 14.0) / 18.0;
                [
                    (55.0 + 95.0 * t * t).round() as u8,
                    (110.0 + 145.0 * t).round().min(255.0) as u8,
                    (55.0 + 95.0 * t * t).round() as u8,
                ]
            } else {
                [75, 78, 76]
            }
        });
        let cw = w / 2;
        let ch = h / 2;
        let mut nv21 = vec![0u8; cw * ch * 2];
        for i in 0..(cw * ch) {
            nv21[i * 2] = img.v[i];
            nv21[i * 2 + 1] = img.u[i];
        }
        let frame = YuvFrame {
            width: w,
            height: h,
            y: &img.y,
            y_stride: w,
            u: &nv21[1..],
            v: &nv21[0..nv21.len() - 1],
            uv_stride: w,
            uv_pixel_stride: 2,
        };
        let gp = LaserParams { color: LaserColor::Green, ..LaserParams::default() };
        let full_roi = Roi::full(w, h);

        let mut det_cpu = LaserDetector::default();
        det_cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_cpu = Vec::new();
        assert!(
            det_cpu.detect(&frame, &full_roi, &gp, &mut out_cpu),
            "close-range 28px saturated blooming green laser must be detected on CPU!"
        );
        assert!(out_cpu.len() >= 1200, "expected >= 1200 stripe points, got {}", out_cpu.len());
        let mean_err: f64 = out_cpu.iter().map(|p| (p[0] as f64 - true_x).abs()).sum::<f64>() / out_cpu.len() as f64;
        assert!(mean_err < 0.35, "blooming green center drifted: mean_err={mean_err:.3} px");

        let mut det_gpu = LaserDetector::default();
        det_gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_gpu = Vec::new();
        let found_gpu = det_gpu.detect(&frame, &full_roi, &gp, &mut out_gpu);
        if det_gpu.stats.gpu_used {
            assert!(found_gpu, "close-range blooming green laser must be detected on GPU!");
            assert_eq!(out_cpu, out_gpu, "CPU vs GPU differed on close-range blooming green laser!");
        }

        // Control: identical 28 px wide white light strip with NO green halos must be rejected!
        let lamp = TestImage::new(w, h, |x, _y| {
            let d = (x as f64 - true_x).abs();
            if d <= 14.0 { [255, 255, 255] } else { [75, 78, 76] }
        });
        let mut out_lamp = Vec::new();
        assert!(
            !det_cpu.detect(&lamp.frame(), &full_roi, &gp, &mut out_lamp),
            "white ceiling lamp with no green halo must be rejected!"
        );
    }

    #[test]
    fn q8_fixed_point_preserves_sub_integer_precision_and_matches_gpu() {
        // Verify Q8.8 chroma offsets produce genuine fractional (non-multiple-of-256) values
        // across a smooth 1/16 chroma ramp on a dim matte-black surface, eliminating u8 quantization ripple.
        let mut fractional_count = 0usize;
        let mut prev = 0u16;
        let mut monotonic_steps = 0usize;
        for step in 0..16 {
            let v16 = 136 * 16 + step; // fractional 1/16 chroma steps
            let u16_val = 124 * 16;
            let (ar, ag, ab) = chroma_offsets_16_q8(u16_val, v16);
            let yv = 36 << 8;
            let val = response_q8(
                (yv + ar).clamp(0, 65280),
                (yv + ag).clamp(0, 65280),
                (yv + ab).clamp(0, 65280),
                LaserColor::Red,
                40,
            );
            if (val & 0xFF) != 0 {
                fractional_count += 1;
            }
            if val > prev {
                monotonic_steps += 1;
            }
            prev = val;
        }
        assert!(fractional_count >= 12, "expected fractional Q8.8 steps, got {fractional_count}/16");
        assert!(monotonic_steps >= 14, "expected smooth monotonic Q8.8 ramp, got {monotonic_steps}/16");

        // Dim matte-black slanted stripe: verify accurate sub-pixel extraction + bit-exact CPU/GPU parity.
        let slope = 0.04;
        let dim = TestImage::new(320, 240, |x, y| {
            let cx = 160.35 + slope * (y as f64 - 120.0);
            let d = (x as f64 - cx).abs();
            let k = (-d * d / (2.0 * 1.4 * 1.4)).exp();
            let bg = [24.0, 25.0, 24.0];
            let laser = [78.0, 22.0, 24.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let roi = Roi::full(320, 240);
        let p = LaserParams::default();
        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_c = Vec::new();
        assert!(cpu.detect(&dim.frame(), &roi, &p, &mut out_c));
        assert!(out_c.len() >= 200, "only {} dim matte points", out_c.len());
        let rms = (out_c
            .iter()
            .map(|pt| (pt[0] as f64 - (160.35 + slope * (pt[1] as f64 - 120.0))).powi(2))
            .sum::<f64>()
            / out_c.len() as f64)
            .sqrt();
        assert!(rms < 0.20, "dim matte Q8.8 RMS too high: {rms:.4} px");

        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_g = Vec::new();
        let ok_g = gpu.detect(&dim.frame(), &roi, &p, &mut out_g);
        if gpu.stats.gpu_used {
            assert!(ok_g);
            assert_eq!(out_c, out_g, "dim matte Q8.8 CPU vs GPU differed");
        }
    }

    #[test]
    fn steger_half_pixel_gate_broad_12mp_kernel_and_elbow_white_core_fallbacks() {
        // 1. Exact `.5` pixel center fix: ridge centered at 32.66, initial centroid at 32.49
        //    (ix = round(32.49) = 32 -> dx from ix is +0.66 > 0.65, but shift from 32.49 is +0.17 <= 0.65).
        let (w, h) = (96usize, 96usize);
        let make_ridge = |true_x: f32, sigma: f32| -> Vec<u16> {
            let mut buf = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - true_x;
                    let v = 180.0 * (-dx * dx / (2.0 * sigma * sigma)).exp();
                    buf[y * w + x] = (v * 256.0).round().clamp(0.0, 65280.0) as u16;
                }
            }
            buf
        };

        let ridge_hi = make_ridge(32.66, 1.3);
        let view_hi = RespView::Cpu { data: &ridge_hi, w };
        let mut pts_hi = vec![[32.49f32, 48.0f32]];
        let fwhm_hi = vec![3.1f32];
        refine_steger_hessian_adaptive(&view_hi, w, h, &mut pts_hi, &fwhm_hi, 1.3, 1.0);
        assert!(
            (pts_hi[0][0] - 32.66).abs() < 0.03,
            "Steger falsely rejected +0.17 px shift near .5 boundary: got {:.4} (expected ~32.66)",
            pts_hi[0][0]
        );

        // Symmetric case: ridge at 32.35, initial centroid at 32.52 (ix = 33, shift -0.17).
        let ridge_lo = make_ridge(32.35, 1.3);
        let view_lo = RespView::Cpu { data: &ridge_lo, w };
        let mut pts_lo = vec![[32.52f32, 48.0f32]];
        refine_steger_hessian_adaptive(&view_lo, w, h, &mut pts_lo, &fwhm_hi, 1.3, 1.0);
        assert!(
            (pts_lo[0][0] - 32.35).abs() < 0.03,
            "Steger falsely rejected -0.17 px shift near .5 boundary: got {:.4} (expected ~32.35)",
            pts_lo[0][0]
        );

        // 2. Broad 12 MP kernel (sigma up to 6.0, rad up to 16) on a wide defocused stripe.
        let k_broad = StegerKernel::new(6.0);
        assert_eq!(k_broad.rad, 15);
        assert!(k_broad.klen <= MAX_STEGER_KLEN);
        let wide_ridge = make_ridge(48.35, 4.5);
        let view_wide = RespView::Cpu { data: &wide_ridge, w };
        let mut pts_wide = vec![[48.55f32, 48.0f32]];
        let fwhm_wide = vec![14.0f32];
        refine_steger_hessian_adaptive(&view_wide, w, h, &mut pts_wide, &fwhm_wide, 2.25, 2.125);
        assert!(
            (pts_wide[0][0] - 48.35).abs() < 0.05,
            "12 MP broad Steger kernel failed to refine wide stripe: got {:.4}",
            pts_wide[0][0]
        );

        // 3. Sharp 90-degree laser elbow: isotropic Hessian at corner must fall back cleanly.
        let mut elbow = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let d_vert = if y <= 48 { (x as f32 - 48.0).abs() } else { (x as f32 - 48.0).hypot(y as f32 - 48.0) };
                let d_horz = if x >= 48 { (y as f32 - 48.0).abs() } else { (x as f32 - 48.0).hypot(y as f32 - 48.0) };
                let d = d_vert.min(d_horz);
                let v = 200.0 * (-d * d / (2.0 * 1.4 * 1.4)).exp();
                elbow[y * w + x] = (v * 256.0).round().clamp(0.0, 65280.0) as u16;
            }
        }
        let view_elbow = RespView::Cpu { data: &elbow, w };
        let mut pts_elbow = vec![[48.0f32, 48.0f32]];
        let fwhm_elbow = vec![3.2f32];
        refine_steger_hessian_adaptive(&view_elbow, w, h, &mut pts_elbow, &fwhm_elbow, 1.3, 1.0);
        assert!(
            (pts_elbow[0][0] - 48.0).abs() < 0.01 && (pts_elbow[0][1] - 48.0).abs() < 0.01,
            "Steger degraded 90-deg elbow center: {:?}",
            pts_elbow[0]
        );

        // 4. Saturated white-core plateau: must preserve exact plateau-centered centroid.
        let mut sat = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 48.35).abs();
                let v = if dx <= 3.5 {
                    255.0
                } else {
                    255.0 * (-(dx - 3.5).powi(2) / (2.0 * 1.5 * 1.5)).exp()
                };
                sat[y * w + x] = (v * 256.0).round().clamp(0.0, 65280.0) as u16;
            }
        }
        let view_sat = RespView::Cpu { data: &sat, w };
        let mut pts_sat = vec![[48.35f32, 48.0f32]];
        let fwhm_sat = vec![8.0f32];
        refine_steger_hessian_adaptive(&view_sat, w, h, &mut pts_sat, &fwhm_sat, 1.3, 1.0);
        assert_eq!(pts_sat[0][0], 48.35, "Steger must not alter saturated white-core centroid");
    }

    #[test]
    fn dual_axis_merge_recovers_l_shaped_and_z_stepped_horizontal_ledges_without_duplicates() {
        // Z-shaped stepped box corner: vertical leg 1 at x=160 (y=40..180), 90-degree horizontal
        // ledge at y=180 (x=160..320), vertical leg 2 at x=320 (y=180..360).
        // Because the horizontal ledge lies strictly between x=160 and x=320, `should_skip_col_pass`
        // previously skipped it! On GPU (never skips col pass), dual-axis merge keeps both vertical
        // legs AND the horizontal ledge densely without double-counting (< 2.0 px duplicates).
        let (w, h) = (480usize, 400usize);
        let z_img = TestImage::new(w, h, |x, y| {
            let mut k = 0.0f64;
            if (40..=180).contains(&y) {
                let d = (x as f64 - 160.3).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (180..=360).contains(&y) {
                let d = (x as f64 - 320.4).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (160..=320).contains(&x) {
                let d = (y as f64 - 180.3).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            let bg = [65.0, 68.0, 66.0];
            let laser = [255.0, 20.0, 30.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let roi = Roi::full(w, h);
        let p = LaserParams::default();

        // Also test an L-shape (vertical leg x=120, y=40..320 + horizontal ledge y=320, x=120..300)
        // which runs dual-axis merge on BOTH CPU and GPU!
        let l_img = TestImage::new(w, h, |x, y| {
            let mut k = 0.0f64;
            if (40..=320).contains(&y) {
                let d = (x as f64 - 120.3).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (120..=300).contains(&x) {
                let d = (y as f64 - 320.4).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            let bg = [65.0, 68.0, 66.0];
            let laser = [255.0, 20.0, 30.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });

        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_l_cpu = Vec::new();
        assert!(cpu.detect(&l_img.frame(), &roi, &p, &mut out_l_cpu));
        let l_vert = out_l_cpu.iter().filter(|pt| (pt[0] - 120.3).abs() < 1.5 && pt[1] < 316.0).count();
        let l_horz = out_l_cpu.iter().filter(|pt| (pt[1] - 320.4).abs() < 1.5 && pt[0] > 124.0).count();
        assert!(l_vert >= 240, "L-shape vertical leg missing on CPU (got {l_vert})");
        assert!(l_horz >= 140, "L-shape horizontal ledge missing on CPU (got {l_horz})");

        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_l_gpu = Vec::new();
        let ok_l_gpu = gpu.detect(&l_img.frame(), &roi, &p, &mut out_l_gpu);
        if gpu.stats.gpu_used {
            assert!(ok_l_gpu);
            assert_eq!(out_l_cpu, out_l_gpu, "L-shape CPU vs GPU merge differed");

            // Now test Z-shape on GPU: horizontal ledge strictly inside [x0..x1] must be recovered!
            let mut out_z_gpu = Vec::new();
            assert!(gpu.detect(&z_img.frame(), &roi, &p, &mut out_z_gpu));
            let z_vert1 = out_z_gpu.iter().filter(|pt| (pt[0] - 160.3).abs() < 1.5 && pt[1] < 176.0).count();
            let z_vert2 = out_z_gpu.iter().filter(|pt| (pt[0] - 320.4).abs() < 1.5 && pt[1] > 184.0).count();
            let z_ledge = out_z_gpu.iter().filter(|pt| (pt[1] - 180.3).abs() < 1.5 && pt[0] > 165.0 && pt[0] < 315.0).count();
            assert!(z_vert1 >= 110, "Z-shape vert1 missing on GPU (got {z_vert1})");
            assert!(z_vert2 >= 140, "Z-shape vert2 missing on GPU (got {z_vert2})");
            assert!(z_ledge >= 120, "Z-shape internal horizontal ledge missing on GPU (got {z_ledge})");
            // Ensure no primary-vs-secondary point duplication on the merged ledge (< 2 px).
            let primary_n = gpu.row_pts.len();
            for sp in &out_z_gpu[primary_n..] {
                let min_d2 = out_z_gpu[..primary_n]
                    .iter()
                    .map(|q| (sp[0] - q[0]).powi(2) + (sp[1] - q[1]).powi(2))
                    .fold(f32::INFINITY, f32::min);
                assert!(min_d2 >= 1.5 * 1.5, "merged secondary point too close to primary: d={:.2}", min_d2.sqrt());
            }
        }
    }

    #[test]
    fn dual_axis_merge_rejects_cross_and_t_junction_reflections_while_keeping_primary() {
        let (w, h) = (520usize, 400usize);
        let roi = Roi::full(w, h);
        let p = LaserParams {
            color: LaserColor::Green,
            ..LaserParams::default()
        };

        // 1. Plus-cross reflection (like a vertical corner bounce + glossy lid spike piercing
        //    the middle of an unbroken primary laser stripe):
        //    Primary: x = 260.3, y = 30..370
        //    Reflection arms: y = 200.4, x = 150..360 (piercing primary on BOTH sides)
        let cross_img = TestImage::new(w, h, |x, y| {
            let mut k = 0.0f64;
            if (30..=370).contains(&y) {
                let d = (x as f64 - 260.3).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (150..=360).contains(&x) {
                let d = (y as f64 - 200.4).abs();
                if d < 5.0 { k = k.max(0.9 * (-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            let bg = [40.0, 42.0, 40.0];
            let laser = [25.0, 255.0, 35.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });

        // 2. One-sided T-bounce reflection shooting off the interior of a 15-degree sloped primary stripe:
        let t_img = TestImage::new(w, h, |x, y| {
            let mut k = 0.0f64;
            if (30..=370).contains(&y) {
                let px = 220.0 + 0.25 * (y as f64 - 200.0);
                let d = (x as f64 - px).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (220..=360).contains(&x) {
                let d = (y as f64 - 200.4).abs();
                if d < 5.0 { k = k.max(0.85 * (-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            let bg = [40.0, 42.0, 40.0];
            let laser = [25.0, 255.0, 35.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });

        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_cross_cpu = Vec::new();
        assert!(cpu.detect(&cross_img.frame(), &roi, &p, &mut out_cross_cpu));
        let cross_primary = out_cross_cpu.iter().filter(|pt| (pt[0] - 260.3).abs() < 2.5).count();
        let cross_refl = out_cross_cpu.iter().filter(|pt| (pt[0] - 260.3).abs() > 6.0).count();
        assert!(cross_primary >= 300, "primary stripe lost on +-cross (got {cross_primary})");
        assert_eq!(cross_refl, 0, "+-cross reflection arms must be 100% rejected (got {cross_refl} pts)");

        let mut out_t_cpu = Vec::new();
        assert!(cpu.detect(&t_img.frame(), &roi, &p, &mut out_t_cpu));
        let t_primary = out_t_cpu
            .iter()
            .filter(|pt| (pt[0] - (220.0 + 0.25 * (pt[1] - 200.0))).abs() < 3.0)
            .count();
        let t_refl = out_t_cpu
            .iter()
            .filter(|pt| (pt[0] - (220.0 + 0.25 * (pt[1] - 200.0))).abs() > 8.0)
            .count();
        assert!(t_primary >= 300, "sloped primary stripe lost on T-bounce (got {t_primary})");
        assert_eq!(t_refl, 0, "T-bounce reflection arm must be 100% rejected (got {t_refl} pts)");

        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_cross_gpu = Vec::new();
        let ok_gpu = gpu.detect(&cross_img.frame(), &roi, &p, &mut out_cross_gpu);
        if gpu.stats.gpu_used {
            assert!(ok_gpu);
            assert_eq!(out_cross_cpu, out_cross_gpu, "+-cross CPU vs GPU merge differed");
            let mut out_t_gpu = Vec::new();
            assert!(gpu.detect(&t_img.frame(), &roi, &p, &mut out_t_gpu));
            assert_eq!(out_t_cpu, out_t_gpu, "T-bounce CPU vs GPU merge differed");
        }

        // 3. Blooming 1920x1440 green laser (24 px wide bright cyan-green bloom halo matching
        //    real Fold5 capture): col_peaks stops ~20-35 px short of the blooming primary stripe,
        //    requiring ray-extrapolated T-intersection to kill both vertical arms while still
        //    preserving a real blooming 1920x1440 L-ledge!
        let (bw, bh) = (1920usize, 1440usize);
        let broi = Roi::full(bw, bh);
        let bloom_cross = TestImage::new(bw, bh, |x, y| {
            let mut k = 0.0f64;
            if (300..=1350).contains(&y) {
                let d = (x as f64 - 1180.0).abs();
                if d < 20.0 { k = k.max((-d * d / (2.0 * 6.5 * 6.5)).exp()); }
            }
            if (960..=1320).contains(&x) {
                let d = (y as f64 - 810.0).abs();
                if d < 10.0 { k = k.max(0.95 * (-d * d / (2.0 * 2.4 * 2.4)).exp()); }
            }
            let bg = [25.0, 28.0, 24.0];
            let laser = [20.0, 255.0, 245.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).clamp(0.0, 255.0).round() as u8)
        });
        let mut out_bloom_cross = Vec::new();
        assert!(cpu.detect(&bloom_cross.frame(), &broi, &p, &mut out_bloom_cross));
        let bc_primary = out_bloom_cross.iter().filter(|pt| (pt[0] - 1180.0).abs() < 12.0).count();
        let bc_refl = out_bloom_cross.iter().filter(|pt| (pt[0] - 1180.0).abs() > 18.0).count();
        assert!(bc_primary >= 800, "blooming 1920x1440 primary lost (got {bc_primary})");
        assert_eq!(bc_refl, 0, "blooming 1920x1440 +-cross arms must be 100% rejected (got {bc_refl} pts)");

        let bloom_l = TestImage::new(bw, bh, |x, y| {
            let mut k = 0.0f64;
            if (300..=900).contains(&y) {
                let d = (x as f64 - 1180.0).abs();
                if d < 20.0 { k = k.max((-d * d / (2.0 * 6.5 * 6.5)).exp()); }
            }
            if (960..=1180).contains(&x) {
                let d = (y as f64 - 900.0).abs();
                if d < 10.0 { k = k.max((-d * d / (2.0 * 2.4 * 2.4)).exp()); }
            }
            let bg = [25.0, 28.0, 24.0];
            let laser = [20.0, 255.0, 245.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).clamp(0.0, 255.0).round() as u8)
        });
        let mut out_bloom_l = Vec::new();
        assert!(cpu.detect(&bloom_l.frame(), &broi, &p, &mut out_bloom_l));
        let bl_primary = out_bloom_l.iter().filter(|pt| (pt[0] - 1180.0).abs() < 12.0 && pt[1] < 890.0).count();
        let bl_ledge = out_bloom_l.iter().filter(|pt| (pt[1] - 900.0).abs() < 8.0 && pt[0] < 1150.0).count();
        assert!(bl_primary >= 500, "blooming L-shape primary lost (got {bl_primary})");
        assert!(bl_ledge >= 140, "blooming L-shape perpendicular ledge must be preserved (got {bl_ledge})");
    }

    #[test]
    fn lifted_caps_recover_laser_past_five_distractors_small_roi_on_gpu_and_wide_12mp_bloom() {
        // 1. 5 brighter red clutter stripes + 1 dimmer real laser stripe on the same scanlines:
        //    requires MAX_PEAKS_PER_LINE >= 6 & MAX_SCAN_ATTEMPTS >= 8!
        let (w, h) = (640usize, 320usize);
        let distractors = [60.0f64, 140.0, 220.0, 300.0, 380.0];
        let real_x = 520.35f64;
        let clutter_img = TestImage::new(w, h, |x, y| {
            let bg: [f64; 3] = [55.0, 58.0, 56.0];
            let mut r = bg[0];
            let mut g = bg[1];
            let mut b = bg[2];
            // 5 short brighter specular-like vertical strips overlapping rows 90..170
            if (90..=170).contains(&y) {
                for &dx0 in &distractors {
                    let d = (x as f64 - dx0).abs();
                    if d < 6.0 {
                        let k = (-d * d / (2.0 * 1.8 * 1.8)).exp();
                        r = r.max(bg[0] + 195.0 * k);
                        g = g.min(bg[1] * (1.0 - 0.85 * k));
                        b = b.min(bg[2] * (1.0 - 0.85 * k));
                    }
                }
            }
            // Real continuous dimmer laser stripe across rows 20..300
            if (20..=300).contains(&y) {
                let d = (x as f64 - real_x).abs();
                if d < 5.0 {
                    let k = (-d * d / (2.0 * 1.2 * 1.2)).exp();
                    r = r.max(bg[0] + 115.0 * k);
                    g = g.min(bg[1] * (1.0 - 0.70 * k));
                    b = b.min(bg[2] * (1.0 - 0.70 * k));
                }
            }
            [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
        });
        let roi = Roi::full(w, h);
        let p = LaserParams::default();
        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_c = Vec::new();
        assert!(cpu.detect(&clutter_img.frame(), &roi, &p, &mut out_c));
        let overlap_c = out_c.iter().filter(|pt| pt[1] >= 90.0 && pt[1] <= 170.0 && (pt[0] - real_x as f32).abs() < 1.5).count();
        assert!(overlap_c >= 75, "CPU lost real laser behind 5 distractors (got {overlap_c}/81)");

        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_g = Vec::new();
        let ok_g = gpu.detect(&clutter_img.frame(), &roi, &p, &mut out_g);
        if gpu.stats.gpu_used {
            assert!(ok_g);
            assert_eq!(out_c, out_g, "6-peak clutter CPU vs GPU mismatch");
        }

        // 2. Small 3D Scan Box ROI (200x200 = 40,000 px >= GPU_MIN_ROI_AREA=30,000 < old 120,000)
        //    must stay on GPU in GpuLaserMode::Auto!
        let small_roi = Roi { y0: 40, spans: vec![(420, 620); 200] };
        assert_eq!(small_roi.area(), 40_000);
        let mut auto_det = LaserDetector::default();
        auto_det.set_gpu_mode(GpuLaserMode::Auto);
        let mut out_small = Vec::new();
        assert!(auto_det.detect(&clutter_img.frame(), &small_roi, &p, &mut out_small));
        if gpu.stats.gpu_used {
            assert!(auto_det.stats.gpu_used, "40,000 px 3D Scan Box ROI must stay on GPU in Auto mode!");
        }

        // 3. Widened halo_r (fm[8] = 256-px span): 60 px wide saturated white-hot core on 4080x3060
        //    (previously clipped at max_core = 40 px by the 128-bit fm0..fm3 limit).
        let (w4, h4) = (4080usize, 3060usize);
        let (cw4, ch4) = (w4 / 2, h4 / 2);
        let mut y4 = vec![70u8; w4 * h4];
        let mut u4 = vec![128u8; cw4 * ch4];
        let mut v4 = vec![128u8; cw4 * ch4];
        let true_x4 = 2040.25f64;
        for y in 1200..1500 {
            let row_off = y * w4;
            for x in 1980..=2100 {
                let d = (x as f64 - true_x4).abs();
                let (r, g, b) = if d <= 28.0 {
                    (255.0, 255.0, 255.0) // 56 px wide white-hot saturated core (> old 40 px cap!)
                } else if d <= 48.0 {
                    let t = 1.0 - (d - 28.0) / 20.0;
                    (255.0, 45.0 + 50.0 * (1.0 - t), 55.0 + 45.0 * (1.0 - t))
                } else {
                    (70.0, 72.0, 70.0)
                };
                y4[row_off + x] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
                if (y & 1) == 0 && (x & 1) == 0 {
                    let ci = (y / 2) * cw4 + (x / 2);
                    u4[ci] = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b).round().clamp(0.0, 255.0) as u8;
                    v4[ci] = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let f4 = YuvFrame {
            width: w4, height: h4, y: &y4, y_stride: w4,
            u: &u4, v: &v4, uv_stride: cw4, uv_pixel_stride: 1,
        };
        let roi4 = Roi { y0: 1200, spans: vec![(1900, 2180); 300] };
        let mut out4_c = Vec::new();
        assert!(cpu.detect(&f4, &roi4, &p, &mut out4_c));
        assert!(out4_c.len() >= 260, "56 px wide 12 MP blooming core missed (got {})", out4_c.len());
        let err4: f64 = out4_c.iter().map(|pt| (pt[0] as f64 - true_x4).abs()).sum::<f64>() / out4_c.len() as f64;
        assert!(err4 < 0.40, "56 px wide 12 MP blooming core drifted onto halo: err={err4:.3} px");
        let mut out4_g = Vec::new();
        let ok4_g = gpu.detect(&f4, &roi4, &p, &mut out4_g);
        if gpu.stats.gpu_used {
            assert!(ok4_g);
            assert_eq!(out4_c, out4_g, "56 px wide 12 MP blooming core CPU vs GPU mismatch");
        }
    }

    #[test]
    fn corridor_policy_scans_full_ext_roi_on_gpu_and_preserves_cpu_fallback() {
        // GPU active at <= 4 MP (1920x1440): never clip ext_roi, tracked corridor with 24-frame refresh + next-frame near-edge expansion.
        let gpu_2mp = CorridorPolicy::for_frame(1920, 1440, true);
        assert!(!gpu_2mp.clip_ext_roi_to_corridor);
        assert_eq!(gpu_2mp.max_tracked_age, 24);
        assert!(!gpu_2mp.immediate_rescan_on_near_edge);

        // GPU active at > 4 MP (4080x3060): never clip ext_roi, tracked corridor with 30-frame refresh + next-frame near-edge expansion.
        let gpu_12mp = CorridorPolicy::for_frame(4080, 3060, true);
        assert!(!gpu_12mp.clip_ext_roi_to_corridor);
        assert_eq!(gpu_12mp.max_tracked_age, 30);
        assert!(!gpu_12mp.immediate_rescan_on_near_edge);

        // Pure CPU mode: preserve conservative 12 / 24 frame corridor tracking.
        let cpu_2mp = CorridorPolicy::for_frame(1920, 1440, false);
        assert!(cpu_2mp.clip_ext_roi_to_corridor);
        assert_eq!(cpu_2mp.max_tracked_age, 12);
        assert!(!cpu_2mp.immediate_rescan_on_near_edge);

        let cpu_12mp = CorridorPolicy::for_frame(4080, 3060, false);
        assert!(cpu_12mp.clip_ext_roi_to_corridor);
        assert_eq!(cpu_12mp.max_tracked_age, 24);
        assert!(!cpu_12mp.immediate_rescan_on_near_edge);

        // End-to-end 3D Scan Box non-clipping check: ext_roi spans [80..560]. Frame 1 has a stripe
        // on the left face (x=140); frame 2 steps onto a protruding right face (x=460) outside any
        // narrow left-face corridor. Under GPU policy (`!clip_ext_roi_to_corridor`), scanning the
        // full `ext_roi` detects the stepped right face immediately with zero blind frames!
        let (w, h) = (640usize, 480usize);
        let ext_roi = Roi { y0: 40, spans: vec![(80, 560); 400] };
        let frame2 = TestImage::new(w, h, |x, y| {
            let mut k = 0.0f64;
            if (60..=220).contains(&y) {
                let d = (x as f64 - 140.3).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (221..=420).contains(&y) {
                let d = (x as f64 - 460.4).abs();
                if d < 5.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            let bg = [65.0, 68.0, 66.0];
            let laser = [255.0, 20.0, 30.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let policy = CorridorPolicy::for_frame(w, h, true);
        assert!(!policy.clip_ext_roi_to_corridor);
        let mut det = LaserDetector::default();
        let mut out = Vec::new();
        assert!(det.detect(&frame2.frame(), &ext_roi, &LaserParams::default(), &mut out));
        let left_face = out.iter().filter(|pt| (pt[0] - 140.3).abs() < 1.5).count();
        let stepped_right_face = out.iter().filter(|pt| (pt[0] - 460.4).abs() < 1.5).count();
        assert!(left_face >= 140, "left face missing (got {left_face})");
        assert!(stepped_right_face >= 170, "stepped right face blinded inside ext_roi (got {stepped_right_face})");
    }

    #[test]
    fn oblique_baseline_recovers_overlapped_foreground_box_with_shadow_and_in_3d_box_roi() {
        // Reproduces exact Fold5 oblique-baseline geometry (lateral laser offset Y_L != 0):
        //   - Background wall behind box: rows 455..=798 at x = 1100.3
        //   - Foreground cardboard box:   rows 541..=733 at x = 952.4 (100% inside wall's rows!)
        //   - Oblique shadow gap on wall: rows 799..=1075 (empty, shifted +258..342 px right)
        //   - Right background wall:      rows 1076..=1224 at x = 1138.2
        // Previously 1-D Viterbi picked only the longer background wall and deleted 100% of the box.
        let (w, h) = (1920usize, 1440usize);
        let img = TestImage::new(w, h, |x, y| {
            let mut k = 0.0f64;
            if (455..=798).contains(&y) {
                let d = (x as f64 - 1100.3).abs();
                if d < 10.0 {
                    k = k.max((-d * d / (2.0 * 1.8 * 1.8)).exp() * 0.85);
                }
            }
            if (541..=733).contains(&y) {
                let d = (x as f64 - 952.4).abs();
                if d < 10.0 {
                    k = k.max((-d * d / (2.0 * 1.6 * 1.6)).exp());
                }
            }
            if (1076..=1224).contains(&y) {
                let d = (x as f64 - 1138.2).abs();
                if d < 10.0 {
                    k = k.max((-d * d / (2.0 * 1.8 * 1.8)).exp() * 0.80);
                }
            }
            let bg = [42.0, 36.0, 24.0];
            let laser = [85.0, 248.0, 220.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let p = LaserParams { color: LaserColor::Green, ..LaserParams::default() };
        let full_roi = Roi::full(w, h);

        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_cpu = Vec::new();
        assert!(cpu.detect(&img.frame(), &full_roi, &p, &mut out_cpu));
        let box_pts = out_cpu.iter().filter(|pt| pt[1] >= 541.0 && pt[1] <= 733.0 && (pt[0] - 952.4).abs() < 2.0).count();
        let wall_l = out_cpu.iter().filter(|pt| pt[1] >= 455.0 && pt[1] <= 798.0 && (pt[0] - 1100.3).abs() < 2.0).count();
        let wall_r = out_cpu.iter().filter(|pt| pt[1] >= 1076.0 && pt[1] <= 1224.0 && (pt[0] - 1138.2).abs() < 2.0).count();
        assert!(box_pts >= 180, "overlapped foreground box must be recovered (got {box_pts}/193)");
        assert!(wall_l >= 330, "background wall behind box must stay intact (got {wall_l}/344)");
        assert!(wall_r >= 135, "right wall past shadow must stay intact (got {wall_r}/149)");

        // GPU parity check on the exact same scene.
        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_gpu = Vec::new();
        let ok_gpu = gpu.detect(&img.frame(), &full_roi, &p, &mut out_gpu);
        if gpu.stats.gpu_used {
            assert!(ok_gpu);
            assert_eq!(out_cpu.len(), out_gpu.len(), "CPU/GPU multi-surface point count must match");
        }

        // Tight cropped 3D Scan Box ROI around the foreground box (`y = 495..780`), which crops
        // the shadow gap `[799..1075]` completely outside the ROI: Criterion D must still recover
        // the crisp foreground box!
        let box_roi = Roi { y0: 495, spans: vec![(800, 1250); 285] };
        let mut out_crop = Vec::new();
        assert!(cpu.detect(&img.frame(), &box_roi, &p, &mut out_crop));
        let crop_box_pts = out_crop.iter().filter(|pt| pt[1] >= 541.0 && pt[1] <= 733.0 && (pt[0] - 952.4).abs() < 2.0).count();
        assert!(crop_box_pts >= 180, "foreground box inside tight 3D Scan Box ROI must be recovered (got {crop_box_pts}/193)");

        // Wide foreground box (Criterion A: partially overlapped on left rows 150..220, unoverlapped
        // on right rows 221..310): must recover 100% of the box including its overlapped left half!
        let wide_img = TestImage::new(640, 480, |x, y| {
            let mut k = 0.0f64;
            if (20..=220).contains(&y) {
                let d = (x as f64 - 280.3).abs();
                if d < 6.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (150..=310).contains(&y) {
                let d = (x as f64 - 190.6).abs();
                if d < 6.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            if (381..=460).contains(&y) {
                let d = (x as f64 - 280.3).abs();
                if d < 6.0 { k = k.max((-d * d / (2.0 * 1.3 * 1.3)).exp()); }
            }
            let bg = [55.0, 58.0, 56.0];
            let laser = [255.0, 20.0, 30.0];
            [0, 1, 2].map(|i| (bg[i] * (1.0 - k) + laser[i] * k).round() as u8)
        });
        let mut out_wide = Vec::new();
        assert!(cpu.detect(&wide_img.frame(), &Roi::full(640, 480), &LaserParams::default(), &mut out_wide));
        let wide_left_ov = out_wide.iter().filter(|pt| pt[1] >= 150.0 && pt[1] <= 220.0 && (pt[0] - 190.6).abs() < 1.5).count();
        let wide_right = out_wide.iter().filter(|pt| pt[1] > 220.0 && pt[1] <= 310.0 && (pt[0] - 190.6).abs() < 1.5).count();
        assert!(wide_left_ov >= 65, "wide box's overlapped left half must not be chopped (got {wide_left_ov}/71)");
        assert!(wide_right >= 85, "wide box's unoverlapped right half missing (got {wide_right}/90)");
    }

    #[test]
    fn ambient_green_scatter_1920x1440_skips_col_pass_and_stepped_is_fast_and_bit_exact() {
        // Reproduces exact Fold5 20:17:21.536 green-laser + torch ambient desk scatter:
        //   - Ambient desk RGB = (167, 210, 193) -> resp_q8 = 43 << 8 (>= halo_min 24 << 8, >= thresh 12 << 8)
        //   - Bright white desk region RGB = (189, 238, 228) -> Y = 222 >= 215
        //   - Blooming white-core green laser stripe at x = 1293.35 (or Z-stepped onto x = 1190.4 + horizontal ledge)
        let (w, h) = (1920usize, 1440usize);
        let roi = Roi::full(w, h);
        let p = LaserParams {
            color: LaserColor::Green,
            ..LaserParams::default()
        };

        // 1. Straight vertical stripe over ambient-green + white desk: column pass must be skipped!
        let straight_img = TestImage::new(w, h, |x, y| {
            let mut bg = if x > 1420 && ((y / 8) & 1 == 0) {
                [189.0, 238.0, 228.0]
            } else {
                [167.0, 210.0, 193.0]
            };
            if (40..=1399).contains(&y) {
                let d = (x as f64 - 1293.35).abs();
                if d <= 2.2 {
                    return [252, 255, 255];
                } else if d < 9.0 {
                    let k = (-((d - 2.2) * (d - 2.2)) / (2.0 * 2.1 * 2.1)).exp();
                    let halo = [40.0, 255.0, 200.0];
                    bg = [0, 1, 2].map(|i| bg[i] * (1.0 - k) + halo[i] * k);
                }
            }
            bg.map(|v| v.round().clamp(0.0, 255.0) as u8)
        });

        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_c = Vec::new();
        assert!(cpu.detect(&straight_img.frame(), &roi, &p, &mut out_c));
        assert!(cpu.col_pts.is_empty(), "ambient green background must skip col_pass on straight vertical stripe");
        assert!(out_c.len() >= 1320, "expected >= 1320 points, got {}", out_c.len());
        let mean_err: f64 = out_c.iter().map(|pt| (pt[0] as f64 - 1293.35).abs()).sum::<f64>() / out_c.len() as f64;
        assert!(mean_err < 0.25, "subpixel accuracy degraded: {mean_err:.3} px");

        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_g = Vec::new();
        let ok_g = gpu.detect(&straight_img.frame(), &roi, &p, &mut out_g);
        if gpu.stats.gpu_used {
            assert!(ok_g);
            assert!(gpu.col_pts.is_empty());
            assert_eq!(out_c, out_g, "straight ambient-green CPU vs GPU mismatch");
        }

        // 2. Z-stepped stripe over the exact same ambient-green + white desk (triggers Phase 2b + 2c):
        //    must recover horizontal step ledge AND match CPU bit-for-bit without col_sat binary search!
        let stepped_img = TestImage::new(w, h, |x, y| {
            let mut bg = if x > 1420 && ((y / 8) & 1 == 0) {
                [189.0, 238.0, 228.0]
            } else {
                [167.0, 210.0, 193.0]
            };
            let mut d = 999.0f64;
            if (60..=700).contains(&y) {
                d = d.min((x as f64 - 1293.35).abs());
            }
            if (1190..=1293).contains(&x) {
                d = d.min((y as f64 - 700.4).abs());
            }
            if (700..=1380).contains(&y) {
                d = d.min((x as f64 - 1190.4).abs());
            }
            if d <= 2.2 {
                return [252, 255, 255];
            } else if d < 9.0 {
                let k = (-((d - 2.2) * (d - 2.2)) / (2.0 * 2.1 * 2.1)).exp();
                let halo = [40.0, 255.0, 200.0];
                bg = [0, 1, 2].map(|i| bg[i] * (1.0 - k) + halo[i] * k);
            }
            bg.map(|v| v.round().clamp(0.0, 255.0) as u8)
        });

        let mut out_sc = Vec::new();
        assert!(cpu.detect(&stepped_img.frame(), &roi, &p, &mut out_sc));
        let ledge_c = out_sc
            .iter()
            .filter(|pt| (pt[1] - 700.4).abs() < 1.8 && pt[0] > 1198.0 && pt[0] < 1285.0)
            .count();
        assert!(ledge_c >= 70, "Z-step horizontal ledge missed over ambient green desk (got {ledge_c})");
        if gpu.stats.gpu_used {
            let mut out_sg = Vec::new();
            assert!(gpu.detect(&stepped_img.frame(), &roi, &p, &mut out_sg));
            assert_eq!(out_sc, out_sg, "Z-stepped ambient-green CPU vs GPU mismatch");
        }
    }

    #[test]
    fn blooming_wide_saturated_stripe_emits_no_skirt_twins_and_matches_gpu() {
        // Reproduces close-range 960x720 blooming saturated green stripe whose outer shoulder
        // exceeds the primary peak's exclusion radius (`half_w_excl` / `min_sep`). Previously,
        // `plat_min` plateau walk-back could cross into the excluded primary span and emit a
        // duplicate skirt peak on the same row/col, which Stage D could also recover as a twin.
        let (w, h) = (960usize, 720usize);
        let roi = Roi::full(w, h);
        let p = LaserParams {
            color: LaserColor::Green,
            ..LaserParams::default()
        };
        let img = TestImage::new(w, h, |x, y| {
            let mut bg = [44.0, 48.0, 42.0];
            if (60..=660).contains(&y) {
                let d = (x as f64 - 480.35).abs();
                if d <= 5.5 {
                    // Wide white-core saturated plateau (11 px core)
                    return [252, 255, 252];
                } else if d < 18.0 {
                    // Broad green halo skirt with a gentle shoulder ripple outside the core
                    let k = (-((d - 5.5) * (d - 5.5)) / (2.0 * 4.2 * 4.2)).exp();
                    let ripple = if (d - 8.5).abs() < 1.8 { 0.08 } else { 0.0 };
                    let a = (k + ripple).clamp(0.0, 1.0);
                    let halo = [30.0, 255.0, 110.0];
                    bg = [0, 1, 2].map(|i| bg[i] * (1.0 - a) + halo[i] * a);
                }
            }
            bg.map(|v| v.round().clamp(0.0, 255.0) as u8)
        });

        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut out_c = Vec::new();
        assert!(cpu.detect(&img.frame(), &roi, &p, &mut out_c));
        assert!(out_c.len() >= 580, "primary blooming stripe missing: {}", out_c.len());

        // Every detected point must belong to the single true stripe at x = 480.35 (no skirt twins).
        let mut per_row = vec![0usize; h];
        for pt in &out_c {
            let r = pt[1].round() as usize;
            if r < h {
                per_row[r] += 1;
            }
            assert!(
                (pt[0] as f64 - 480.35).abs() < 1.5,
                "phantom skirt/twin peak emitted at ({:.2}, {:.2})",
                pt[0],
                pt[1]
            );
        }
        let multi_rows = per_row.iter().filter(|&&c| c > 1).count();
        assert_eq!(multi_rows, 0, "expected 0 rows with duplicate skirt peaks, got {multi_rows}");

        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let mut out_g = Vec::new();
        let ok_g = gpu.detect(&img.frame(), &roi, &p, &mut out_g);
        if gpu.stats.gpu_used {
            assert!(ok_g);
            assert_eq!(out_c, out_g, "blooming skirt CPU vs GPU mismatch");
        }
    }

    #[test]
    fn subgroup_boundaries_uniform_vs_tilted_roi_and_horiz_sat_match_gpu() {
        // Guards against two Adreno 740 / 1920x1440 regressions:
        //   1. Adreno Vulkan 1.3 drivers report `gl_NumSubgroups == 1` even for 128/256-thread
        //      workgroups, silently dropping Subgroup 1 (`tile_tid 64..127`, second 256 px of
        //      every 512-px tile) unless subgroup count is derived from `gl_WorkGroupSize.x`.
        //   2. `laser_col_reduce.comp` `!is_halo_anchor` `has_y215` gating, `sub_min` flat-walk
        //      skipping, and `uniform_rect_roi` (`uv_swap` bit 2) fast-path vs non-uniform tilted
        //      ROIs must all stay bit-exact with CPU.
        let (w, h) = (1920usize, 1440usize);
        let full = Roi::full(w, h);
        let p = LaserParams {
            color: LaserColor::Green,
            thresh: 20,
            min_sat: 60,
            ..LaserParams::default()
        };

        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);

        let mut out_c = Vec::new();
        let mut out_g = Vec::new();

        // 1. Subgroup-boundary x-sweep covering both sg=0 (tile_tid < 64) and sg=1 (tile_tid >= 64)
        for &cx in &[100.3f64, 256.3, 380.3, 800.3, 1250.3, 1340.3, 1800.3] {
            let img = TestImage::new(w, h, |x, y| {
                let d = (x as f64 - cx).abs();
                let bg = [
                    55.0 + ((x * 7 + y * 13) % 25) as f64,
                    58.0 + ((x * 11 + y * 5) % 25) as f64,
                    38.0 + ((x * 3 + y * 17) % 20) as f64,
                ];
                if d <= 4.0 {
                    [if d < 2.0 { 45 } else { 2 }, 255, 255]
                } else if d <= 10.0 {
                    let k = (-((d - 4.0) * (d - 4.0)) / (2.0 * 2.5 * 2.5)).exp();
                    [
                        (bg[0] * (1.0 - k)).round() as u8,
                        (bg[1] * (1.0 - k) + 254.0 * k).round().min(255.0) as u8,
                        (bg[2] * (1.0 - k) + 230.0 * k).round().min(255.0) as u8,
                    ]
                } else {
                    [bg[0] as u8, bg[1] as u8, bg[2] as u8]
                }
            });
            out_c.clear();
            assert!(cpu.detect(&img.frame(), &full, &p, &mut out_c), "CPU failed at cx={cx}");
            assert_eq!(out_c.len(), h, "CPU expected {h} pts at cx={cx}");

            out_g.clear();
            let ok_g = gpu.detect(&img.frame(), &full, &p, &mut out_g);
            if gpu.stats.gpu_used {
                assert!(ok_g, "GPU failed at cx={cx}");
                assert_eq!(out_c, out_g, "GPU vs CPU mismatch at cx={cx}");
                assert_eq!(cpu.stats.peak, gpu.stats.peak, "peak mismatch at cx={cx}");
            }
        }

        // 2. Blooming vertical laser with both uniform tracked ROI (`uv_swap & 4 != 0`) and
        //    non-uniform tilted epipolar ROI (`uv_swap & 4 == 0`), exercising `sub_min` flat-walk
        //    skipping and per-row `roi_spans` gating.
        let img_bloom = TestImage::new(w, h, |x, y| {
            let d = (x as f64 - 1375.4).abs();
            let bg = [
                65.0 + ((x * 7 + y * 13) % 30) as f64,
                72.0 + ((x * 11 + y * 5) % 30) as f64,
                42.0 + ((x * 3 + y * 17) % 25) as f64,
            ];
            if d <= 3.0 {
                [238, 255, 255]
            } else if d <= 7.0 {
                let t = (d - 3.0) / 4.0;
                [(238.0 * (1.0 - t) + 120.0 * t) as u8, 255, 255]
            } else if d <= 14.0 {
                let k = (-((d - 7.0) * (d - 7.0)) / (2.0 * 3.0 * 3.0)).exp();
                [
                    (bg[0] * (1.0 - k)).round() as u8,
                    (bg[1] * (1.0 - k) + 220.0 * k).round().min(255.0) as u8,
                    (bg[2] * (1.0 - k) + 190.0 * k).round().min(255.0) as u8,
                ]
            } else {
                [bg[0] as u8, bg[1] as u8, bg[2] as u8]
            }
        });
        let uniform_roi = Roi { y0: 0, spans: vec![(1247, 1503); h] };
        let tilted_roi = Roi {
            y0: 0,
            spans: (0..h)
                .map(|y| {
                    let cx = 1280 + (y / 10);
                    ((cx - 120) as u32, (cx + 120).min(w) as u32)
                })
                .collect(),
        };
        for (label, roi) in [("uniform_tracked", &uniform_roi), ("tilted_epipolar", &tilted_roi)] {
            out_c.clear();
            assert!(cpu.detect(&img_bloom.frame(), roi, &p, &mut out_c), "CPU failed on {label}");
            out_g.clear();
            let ok_g = gpu.detect(&img_bloom.frame(), roi, &p, &mut out_g);
            if gpu.stats.gpu_used {
                assert!(ok_g, "GPU failed on {label}");
                assert_eq!(out_c, out_g, "GPU vs CPU mismatch on {label}");
            }
        }

        // 3. Horizontal saturated white-core blooming laser: exercises `has_y215` `!is_halo_anchor`
        //    gating + `col_sat_find` + `col_sat_apply` + `col_peaks` parity.
        let img_horiz = TestImage::new(w, h, |x, y| {
            let d = (y as f64 - 720.4).abs();
            let bg = [
                55.0 + ((x * 7 + y * 13) % 25) as f64,
                58.0 + ((x * 11 + y * 5) % 25) as f64,
                38.0 + ((x * 3 + y * 17) % 20) as f64,
            ];
            if d <= 2.5 {
                [245, 255, 255]
            } else if d <= 6.0 {
                [110, 255, 255]
            } else if d <= 12.0 {
                let k = (-((d - 6.0) * (d - 6.0)) / (2.0 * 2.5 * 2.5)).exp();
                [
                    (bg[0] * (1.0 - k)).round() as u8,
                    (bg[1] * (1.0 - k) + 230.0 * k).round().min(255.0) as u8,
                    (bg[2] * (1.0 - k) + 200.0 * k).round().min(255.0) as u8,
                ]
            } else {
                [bg[0] as u8, bg[1] as u8, bg[2] as u8]
            }
        });
        out_c.clear();
        assert!(cpu.detect(&img_horiz.frame(), &full, &p, &mut out_c));
        assert!(out_c.len() >= 1880, "horiz sat stripe missed points: {}", out_c.len());
        out_g.clear();
        let ok_g = gpu.detect(&img_horiz.frame(), &full, &p, &mut out_g);
        if gpu.stats.gpu_used {
            assert!(ok_g);
            assert_eq!(out_c, out_g, "horiz sat GPU vs CPU mismatch");
        }
    }

    #[test]
    fn stage_a_spatial_bins_bit_exact_with_bruteforce_4k_clutter() {
        // Exact original O(n_lines * 36 * n_open) reference implementation for Stage A
        // to prove 0.000000 px / 100% bit-exact parity across 4000-line heavy-clutter cases,
        // boundary ties, exact-distance ties, expirations, and bin crossings.
        fn stage_a_reference(
            lines: &[LinePeaks],
            tol: &Tolerances,
            strong_val_floor: u16,
        ) -> Vec<Vec<(usize, f32, u16)>> {
            #[derive(Clone, Copy)]
            struct RefOc {
                cid: usize,
                last_line: usize,
                last_pos: f32,
                limit: f32,
            }
            let max_gap_u = tol.max_gap.ceil().max(1.0) as usize;
            let mut chains: Vec<Vec<(usize, f32, u16)>> = Vec::new();
            let mut open: Vec<RefOc> = Vec::new();
            let _ = strong_val_floor;
            for (local_s, lp) in lines.iter().enumerate() {
                let pks = lp.slice();
                if pks.is_empty() {
                    continue;
                }
                open.retain_mut(|oc| {
                    let gap_u = local_s.saturating_sub(oc.last_line);
                    if gap_u <= max_gap_u {
                        oc.limit = tol.dy_step + 0.6 * (gap_u as f32);
                        true
                    } else {
                        false
                    }
                });
                let mut pk_assigned = [false; MAX_PEAKS_PER_LINE];
                let mut chain_used = vec![false; open.len()];
                if !open.is_empty() {
                    loop {
                        let mut best_dist = f32::INFINITY;
                        let mut best_pi = usize::MAX;
                        let mut best_oi = usize::MAX;
                        for (pi, pk) in pks.iter().enumerate() {
                            if pk_assigned[pi] {
                                continue;
                            }
                            for (oi, oc) in open.iter().enumerate() {
                                if chain_used[oi] {
                                    continue;
                                }
                                let d = (pk.pos - oc.last_pos).abs();
                                if d <= oc.limit && d < best_dist {
                                    best_dist = d;
                                    best_pi = pi;
                                    best_oi = oi;
                                }
                            }
                        }
                        if best_pi == usize::MAX {
                            break;
                        }
                        pk_assigned[best_pi] = true;
                        chain_used[best_oi] = true;
                        let pk = pks[best_pi];
                        let cid = open[best_oi].cid;
                        open[best_oi].last_line = local_s;
                        open[best_oi].last_pos = pk.pos;
                        chains[cid].push((local_s, pk.pos, pk.val));
                    }
                }
                for (pi, &pk) in pks.iter().enumerate() {
                    if pk_assigned[pi] {
                        continue;
                    }
                    let cid = chains.len();
                    chains.push(vec![(local_s, pk.pos, pk.val)]);
                    open.push(RefOc {
                        cid,
                        last_line: local_s,
                        last_pos: pk.pos,
                        limit: 0.0,
                    });
                }
            }
            chains
        }

        let p = LaserParams::default();
        let tol = Tolerances::for_frame(4000, 3000, &p);
        let strong_floor: u16 = 80 << 8;

        // Deterministic PRNG producing heavy 4K clutter: 2 sinuous stripes + 4 random background
        // peaks per scanline + forced exact distance ties + bin-boundary crossings.
        let mut seed: u64 = 0x5EED_4000_1234_5678;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        let mut lines = vec![LinePeaks::default(); 4000];
        for (s, lp) in lines.iter_mut().enumerate() {
            // Primary stripe + parallel reflection + exact tie pairs + random clutter
            let main_pos = 1800.0 + 350.0 * ((s as f32) * 0.004).sin();
            let refl_pos = main_pos + 18.0 + 8.0 * ((s as f32) * 0.01).cos();
            let add = |lp: &mut LinePeaks, pos: f32, val: u16| {
                let c = lp.count as usize;
                if c < MAX_PEAKS_PER_LINE {
                    lp.peaks[c] = ScanPeak {
                        pos,
                        val,
                        mass: 12000.0,
                        fwhm: 3.0,
                        steger_x: pos,
                        steger_y: s as f32,
                    };
                    lp.count = (c + 1) as u8;
                }
            };
            if s % 17 != 0 {
                add(lp, main_pos, 220 << 8);
            }
            if s % 5 != 0 {
                add(lp, refl_pos, 140 << 8);
            }
            // Inject deliberate exact ties every 50 lines
            if s % 50 == 25 {
                add(lp, main_pos - 4.0, 120 << 8);
                add(lp, main_pos + 4.0, 120 << 8);
            }
            while (lp.count as usize) < MAX_PEAKS_PER_LINE {
                let r = (next_u32() % 4000) as f32 + ((next_u32() & 7) as f32) * 0.125;
                add(lp, r, ((40 + (next_u32() % 180)) as u16) << 8);
            }
        }

        let ref_chains = stage_a_reference(&lines, &tol, strong_floor);

        let mut scratch_ref = ContourScratch::default();
        let mut out_pts_ref = Vec::new();
        let mut out_ref_ref = Vec::new();
        // Warm & time confirmed lower-res brute-force path (`use_high_res_fast = false`).
        let _ = extract_adaptive_contour(
            &lines, 0, true, AxisBounds::full(4000), &tol, &p, strong_floor, false,
            &mut scratch_ref, &mut out_pts_ref, &mut out_ref_ref,
        );
        let t_ref = std::time::Instant::now();
        let score_ref = extract_adaptive_contour(
            &lines, 0, true, AxisBounds::full(4000), &tol, &p, strong_floor, false,
            &mut scratch_ref, &mut out_pts_ref, &mut out_ref_ref,
        );
        let ref_ms = t_ref.elapsed().as_secs_f64() * 1000.0;

        let mut scratch = ContourScratch::default();
        let mut out_pts = Vec::new();
        let mut out_ref = Vec::new();
        // Warm & time high-res contiguous spatial-bin path (`use_high_res_fast = true`).
        let _ = extract_adaptive_contour(
            &lines, 0, true, AxisBounds::full(4000), &tol, &p, strong_floor, true,
            &mut scratch, &mut out_pts, &mut out_ref,
        );
        let t_fast = std::time::Instant::now();
        let score_fast = extract_adaptive_contour(
            &lines, 0, true, AxisBounds::full(4000), &tol, &p, strong_floor, true,
            &mut scratch, &mut out_pts, &mut out_ref,
        );
        let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(score_fast.to_bits(), score_ref.to_bits(), "contour score bit mismatch");
        assert_eq!(out_pts, out_pts_ref, "emitted contour points mismatch");
        assert_eq!(out_ref, out_ref_ref, "emitted steger ref points mismatch");
        assert!(scratch.chain_pool.len() >= ref_chains.len());
        for (cid, rc) in ref_chains.iter().enumerate() {
            let fc: Vec<(usize, f32, u16)> = scratch.chain_pool[cid]
                .points
                .iter()
                .map(|&(s, pk)| (s, pk.pos, pk.val))
                .collect();
            assert_eq!(fc.len(), rc.len(), "chain {cid} length mismatch");
            for (k, (&(fs, fp, fv), &(rs, rp, rv))) in fc.iter().zip(rc.iter()).enumerate() {
                assert_eq!(fs, rs, "chain {cid} pt {k} line mismatch");
                assert_eq!(fp.to_bits(), rp.to_bits(), "chain {cid} pt {k} pos bits mismatch");
                assert_eq!(fv, rv, "chain {cid} pt {k} val mismatch");
            }
        }
        eprintln!(
            "Stage A 4K heavy-clutter parity PASS ({} chains, {} pts): confirmed-path={:.2}ms vs highres-bins={:.2}ms ({:.1}x faster)",
            ref_chains.len(),
            out_pts.len(),
            ref_ms,
            fast_ms,
            ref_ms / fast_ms.max(0.01)
        );
    }

    #[test]
    fn high_res_12mp_gpu_shaders_are_bit_exact_with_cpu_on_bloom_clutter_and_curved_roi() {
        let mut probe = LaserDetector::default();
        probe.set_gpu_mode(GpuLaserMode::ForceGpu);
        if !probe.ensure_gpu_ready() {
            eprintln!("Skipping 12 MP GPU shader parity test (no Vulkan device)");
            return;
        }
        let (w, h) = (4000usize, 3000usize);
        let (cw, ch) = (w / 2, h / 2);

        // Build a 4000x3000 green NV12 frame with BOTH a vertical blooming white-hot stripe
        // + 4 vertical distractors + wide flat green patch (exercises `laser_row_peaks_hi.comp`
        // sat-fill shared hist, flat walk, blocked buckets, exclusions) AND a horizontal blooming
        // stripe + 3 horizontal distractors + flat green patch (exercises `laser_col_peaks_hi.comp`).
        let mut y_buf = vec![65u8; w * h];
        let mut uv_buf = vec![128u8; cw * ch * 2]; // interleaved NV12 [U, V, ...]
        let paint_rgb = |y_buf: &mut [u8], uv_buf: &mut [u8], x: usize, y: usize, r: f64, g: f64, b: f64| {
            y_buf[y * w + x] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
            if (x & 1) == 0 && (y & 1) == 0 {
                let ci = ((y / 2) * cw + (x / 2)) * 2;
                uv_buf[ci] = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b).round().clamp(0.0, 255.0) as u8;
                uv_buf[ci + 1] = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b).round().clamp(0.0, 255.0) as u8;
            }
        };

        // Case 1: Vertical blooming green stripe + distractors + flat rejected patch + curved ROI
        for y in 200..2800 {
            let cx = 2000.35 + 45.0 * ((y as f64) * 0.003).sin();
            // Wide flat green reflection patch at x=1350..1580 (triggers !ridge_ok + flat_lo/flat_hi walk)
            if (500..2100).contains(&y) {
                for x in 1350..1580 {
                    paint_rgb(&mut y_buf, &mut uv_buf, x, y, 40.0, 210.0, 45.0);
                }
            }
            // 3 vertical distractors (forces multiple attempts, exclusions, blocked buckets)
            for &dx0 in &[1680.0f64, 1790.0, 2260.0] {
                let x0 = (dx0 as usize).saturating_sub(14);
                let x1 = (dx0 as usize + 14).min(w - 1);
                for x in x0..=x1 {
                    let d = (x as f64 - dx0).abs();
                    let k = (-d * d / (2.0 * 3.5 * 3.5)).exp();
                    paint_rgb(&mut y_buf, &mut uv_buf, x, y, 65.0 * (1.0 - 0.6 * k), 65.0 + 185.0 * k, 65.0 * (1.0 - 0.6 * k));
                }
            }
            // Main blooming white-hot green laser stripe (width ~24 px white core + halo)
            let x0 = (cx as usize).saturating_sub(45);
            let x1 = (cx as usize + 45).min(w - 1);
            for x in x0..=x1 {
                let d = (x as f64 - cx).abs();
                let (r, g, b) = if d <= 12.0 {
                    (255.0, 255.0, 255.0)
                } else if d <= 32.0 {
                    let t = 1.0 - (d - 12.0) / 20.0;
                    (40.0 + 40.0 * (1.0 - t), 255.0, 45.0 + 35.0 * (1.0 - t))
                } else {
                    (65.0, 68.0, 65.0)
                };
                paint_rgb(&mut y_buf, &mut uv_buf, x, y, r, g, b);
            }
        }
        let curved_roi = Roi {
            y0: 200,
            spans: (200..2800)
                .map(|y| {
                    let shift = ((y as f32 * 0.004).sin() * 120.0) as i32;
                    let a = (1200 + shift).clamp(0, w as i32 - 1) as u32;
                    let b = (2500 + shift).clamp(a as i32 + 100, w as i32) as u32;
                    (a, b)
                })
                .collect(),
        };
        let frame_v = YuvFrame {
            width: w,
            height: h,
            y: &y_buf,
            y_stride: w,
            u: &uv_buf[..uv_buf.len() - 1],
            v: &uv_buf[1..],
            uv_stride: cw * 2,
            uv_pixel_stride: 2,
        };
        let p_green = LaserParams { color: LaserColor::Green, ..LaserParams::default() };
        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);

        let mut out_c = Vec::new();
        let mut out_g = Vec::new();
        assert!(cpu.detect(&frame_v, &curved_roi, &p_green, &mut out_c));
        assert!(gpu.detect(&frame_v, &curved_roi, &p_green, &mut out_g));
        assert!(gpu.stats.gpu_used);
        assert!(out_c.len() >= 2200, "expected >=2200 vertical 12MP pts, got {}", out_c.len());
        assert_eq!(out_c.len(), out_g.len(), "12MP vertical curved-ROI count mismatch");
        let max_diff_v = out_c
            .iter()
            .zip(out_g.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            .fold(0.0f32, f32::max);
        let vert_pts = out_g.len();
        assert!(
            max_diff_v <= 1e-4,
            "12MP vertical curved-ROI GPU vs CPU max_diff={max_diff_v:.6} px"
        );

        // Case 2: Horizontal blooming green stripe + distractors + flat patch + curved ROI
        // (exercises `laser_col_peaks_hi.comp` heavily!)
        y_buf.fill(65u8);
        uv_buf.fill(128u8);
        for x in 400..3600 {
            let cy_line = 1500.4 + 40.0 * ((x as f64) * 0.0025).sin();
            if (800..2600).contains(&x) {
                for y in 980..1180 {
                    paint_rgb(&mut y_buf, &mut uv_buf, x, y, 40.0, 210.0, 45.0);
                }
            }
            for &dy0 in &[1250.0f64, 1340.0, 1740.0] {
                let y0_d = (dy0 as usize).saturating_sub(14);
                let y1_d = (dy0 as usize + 14).min(h - 1);
                for y in y0_d..=y1_d {
                    let d = (y as f64 - dy0).abs();
                    let k = (-d * d / (2.0 * 3.5 * 3.5)).exp();
                    paint_rgb(&mut y_buf, &mut uv_buf, x, y, 65.0 * (1.0 - 0.6 * k), 65.0 + 185.0 * k, 65.0 * (1.0 - 0.6 * k));
                }
            }
            let y0_s = (cy_line as usize).saturating_sub(42);
            let y1_s = (cy_line as usize + 42).min(h - 1);
            for y in y0_s..=y1_s {
                let d = (y as f64 - cy_line).abs();
                let (r, g, b) = if d <= 10.0 {
                    (255.0, 255.0, 255.0)
                } else if d <= 28.0 {
                    let t = 1.0 - (d - 10.0) / 18.0;
                    (40.0 + 40.0 * (1.0 - t), 255.0, 45.0 + 35.0 * (1.0 - t))
                } else {
                    (65.0, 68.0, 65.0)
                };
                paint_rgb(&mut y_buf, &mut uv_buf, x, y, r, g, b);
            }
        }
        let curved_roi_h = Roi {
            y0: 900,
            spans: (900..1950)
                .map(|y| {
                    let shift = ((y as f32 * 0.005).cos() * 90.0) as i32;
                    let a = (350 + shift).clamp(0, w as i32 - 1) as u32;
                    let b = (3650 + shift).clamp(a as i32 + 100, w as i32) as u32;
                    (a, b)
                })
                .collect(),
        };
        let frame_h = YuvFrame {
            width: w,
            height: h,
            y: &y_buf,
            y_stride: w,
            u: &uv_buf[..uv_buf.len() - 1],
            v: &uv_buf[1..],
            uv_stride: cw * 2,
            uv_pixel_stride: 2,
        };
        out_c.clear();
        out_g.clear();
        assert!(cpu.detect(&frame_h, &curved_roi_h, &p_green, &mut out_c));
        assert!(gpu.detect(&frame_h, &curved_roi_h, &p_green, &mut out_g));
        assert!(gpu.stats.gpu_used);
        assert!(out_c.len() >= 2800, "expected >=2800 horizontal 12MP pts, got {}", out_c.len());
        assert_eq!(out_c.len(), out_g.len(), "12MP horizontal curved-ROI count mismatch");
        let max_diff_h = out_c
            .iter()
            .zip(out_g.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_h <= 1e-4,
            "12MP horizontal curved-ROI GPU vs CPU max_diff={max_diff_h:.6} px"
        );
        eprintln!(
            "12MP GPU hi-res shader parity PASS: vert={} pts (max_diff={max_diff_v:.6}px), horiz={} pts (max_diff={max_diff_h:.6}px)",
            vert_pts,
            out_g.len()
        );
    }

    #[test]
    fn multi_scene_4k_cpu_rest_parity_and_profile() {
        let p = LaserParams::default();
        let tol = Tolerances::for_frame(4000, 3000, &p);
        let strong_floor: u16 = 80 << 8;
        let merge_scale = (4000.0f32 / 960.0).max(0.6);
        let min_merge_run = (tol.min_chain / 2).max(6);

        let add = |lp: &mut LinePeaks, pos: f32, val: u16, fwhm: f32, s: usize, rows: bool| {
            let c = lp.count as usize;
            if c < MAX_PEAKS_PER_LINE {
                lp.peaks[c] = ScanPeak {
                    pos,
                    val,
                    mass: 14000.0,
                    fwhm,
                    steger_x: if rows { pos } else { s as f32 },
                    steger_y: if rows { s as f32 } else { pos },
                };
                lp.count = (c + 1) as u8;
            }
        };

        let build_scene = |kind: usize| -> (&'static str, Vec<LinePeaks>, Vec<LinePeaks>) {
            let mut rlines = vec![LinePeaks::default(); 3000];
            let mut clines = vec![LinePeaks::default(); 4000];
            let mut seed: u64 = 0x1234_5678_9ABC_DEF0 ^ (kind as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut next_u32 = || -> u32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 32) as u32
            };
            match kind {
                0 => {
                    // Clean vertical stripe across 3000 rows + sparse col hits
                    for (y, lp) in rlines.iter_mut().enumerate() {
                        let x = 2100.0 + 40.0 * (y as f32 * 0.002).sin();
                        add(lp, x, 240 << 8, 4.0, y, true);
                    }
                    ("clean_vertical", rlines, clines)
                }
                1 => {
                    // 90-deg stepped cube ledges (both row + col contours active)
                    for (y, lp) in rlines.iter_mut().enumerate() {
                        let x = if (900..1800).contains(&y) { 1750.0 } else { 2250.0 };
                        add(lp, x, 250 << 8, 5.0, y, true);
                        if (850..1850).contains(&y) {
                            add(lp, 2250.0 + 18.0, 140 << 8, 7.0, y, true);
                        }
                    }
                    for x in 1750..2250 {
                        add(&mut clines[x], 900.0, 245 << 8, 5.0, x, false);
                        add(&mut clines[x], 1800.0, 245 << 8, 5.0, x, false);
                    }
                    ("stepped_cube_ledges", rlines, clines)
                }
                2 => {
                    // Saturated bright green stripe + multi-shoulder glow/reflections (3000 rows + 1500 cols)
                    for (y, lp) in rlines.iter_mut().enumerate() {
                        let x = 2050.0 + 120.0 * (y as f32 * 0.003).sin();
                        add(lp, x, 255 << 8, 12.0, y, true);
                        add(lp, x - 38.0, 160 << 8, 8.0, y, true);
                        add(lp, x + 42.0, 155 << 8, 8.0, y, true);
                        if y % 3 == 0 {
                            add(lp, x + 180.0 + (next_u32() % 60) as f32, 95 << 8, 6.0, y, true);
                        }
                    }
                    for x in 1400..2900 {
                        let y = 1500.0 + 300.0 * ((x as f32 - 1400.0) * 0.004).cos();
                        add(&mut clines[x], y, 220 << 8, 9.0, x, false);
                        add(&mut clines[x], (y + 35.0).min(2990.0), 130 << 8, 7.0, x, false);
                        if x % 2 == 0 {
                            add(&mut clines[x], (next_u32() % 2990) as f32, 90 << 8, 5.0, x, false);
                        }
                    }
                    ("saturated_green_refl", rlines, clines)
                }
                3 => {
                    // Heavy cluttered workshop background (6 peaks/line on both axes)
                    for (y, lp) in rlines.iter_mut().enumerate() {
                        let x = 1900.0 + 250.0 * (y as f32 * 0.004).sin();
                        if y % 13 != 0 {
                            add(lp, x, 230 << 8, 4.0, y, true);
                        }
                        if y % 4 != 0 {
                            add(lp, x + 22.0, 145 << 8, 6.0, y, true);
                        }
                        while (lp.count as usize) < MAX_PEAKS_PER_LINE {
                            let rx = (next_u32() % 4000) as f32;
                            add(lp, rx, ((40 + next_u32() % 180) as u16) << 8, 4.0, y, true);
                        }
                    }
                    for (x, lp) in clines.iter_mut().enumerate() {
                        let y = 1400.0 + 200.0 * (x as f32 * 0.003).cos();
                        if x % 11 != 0 {
                            add(lp, y, 210 << 8, 4.0, x, false);
                        }
                        while (lp.count as usize) < MAX_PEAKS_PER_LINE {
                            let ry = (next_u32() % 3000) as f32;
                            add(lp, ry, ((40 + next_u32() % 180) as u16) << 8, 4.0, x, false);
                        }
                    }
                    ("heavy_clutter_4k", rlines, clines)
                }
                _ => {
                    // Faint broken dark-surface segments with wide gaps
                    for (y, lp) in rlines.iter_mut().enumerate() {
                        if (y % 45) < 28 {
                            let x = 2000.0 + 90.0 * (y as f32 * 0.005).sin();
                            add(lp, x, 95 << 8, 3.0, y, true);
                        }
                    }
                    for x in 1600..2400 {
                        if (x % 35) < 22 {
                            add(&mut clines[x], 1500.0 + 20.0 * (x as f32 * 0.01).sin(), 90 << 8, 3.0, x, false);
                        }
                    }
                    ("faint_broken_dark", rlines, clines)
                }
            }
        };

        for kind in 0..5 {
            let (name, rlines, clines) = build_scene(kind);
            let mut sc_ref = ContourScratch::default();
            let mut sc_hi = ContourScratch::default();
            let (mut rpts_ref, mut rref_ref, mut cpts_ref, mut cref_ref) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut rpts_hi, mut rref_hi, mut cpts_hi, mut cref_hi) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut g1, mut g2, mut mpts_ref, mut mref_ref) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut g3, mut g4, mut mpts_hi, mut mref_hi) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());

            // Warm both paths (both axes, matching steady-state live frame buffers)
            let _ = extract_adaptive_contour(&rlines, 0, true, AxisBounds::full(3000), &tol, &p, strong_floor, false, &mut sc_ref, &mut rpts_ref, &mut rref_ref);
            let _ = extract_adaptive_contour(&clines, 0, false, AxisBounds::full(4000), &tol, &p, strong_floor, false, &mut sc_ref, &mut cpts_ref, &mut cref_ref);
            let _ = extract_adaptive_contour(&rlines, 0, true, AxisBounds::full(3000), &tol, &p, strong_floor, true, &mut sc_hi, &mut rpts_hi, &mut rref_hi);
            let _ = extract_adaptive_contour(&clines, 0, false, AxisBounds::full(4000), &tol, &p, strong_floor, true, &mut sc_hi, &mut cpts_hi, &mut cref_hi);

            let t0 = std::time::Instant::now();
            let rs_ref = extract_adaptive_contour(&rlines, 0, true, AxisBounds::full(3000), &tol, &p, strong_floor, false, &mut sc_ref, &mut rpts_ref, &mut rref_ref);
            let t1 = std::time::Instant::now();
            let cs_ref = extract_adaptive_contour(&clines, 0, false, AxisBounds::full(4000), &tol, &p, strong_floor, false, &mut sc_ref, &mut cpts_ref, &mut cref_ref);
            let t2 = std::time::Instant::now();
            merge_dual_axis_contours(&rpts_ref, &rref_ref, &cpts_ref, &cref_ref, true, min_merge_run, tol.max_gap, merge_scale, false, &mut g1, &mut g2, &mut mpts_ref, &mut mref_ref);
            let t3 = std::time::Instant::now();

            let h0 = std::time::Instant::now();
            let rs_hi = extract_adaptive_contour(&rlines, 0, true, AxisBounds::full(3000), &tol, &p, strong_floor, true, &mut sc_hi, &mut rpts_hi, &mut rref_hi);
            let h1 = std::time::Instant::now();
            let cs_hi = extract_adaptive_contour(&clines, 0, false, AxisBounds::full(4000), &tol, &p, strong_floor, true, &mut sc_hi, &mut cpts_hi, &mut cref_hi);
            let h2 = std::time::Instant::now();
            merge_dual_axis_contours(&rpts_hi, &rref_hi, &cpts_hi, &cref_hi, true, min_merge_run, tol.max_gap, merge_scale, true, &mut g3, &mut g4, &mut mpts_hi, &mut mref_hi);
            let h3 = std::time::Instant::now();

            assert_eq!(rs_hi.to_bits(), rs_ref.to_bits(), "{name} row score mismatch");
            assert_eq!(cs_hi.to_bits(), cs_ref.to_bits(), "{name} col score mismatch");
            assert_eq!(rpts_hi, rpts_ref, "{name} row pts mismatch");
            assert_eq!(cpts_hi, cpts_ref, "{name} col pts mismatch");
            assert_eq!(mpts_hi, mpts_ref, "{name} merged pts mismatch");
            assert_eq!(mref_hi, mref_ref, "{name} merged ref mismatch");

            eprintln!(
                "4K scene {:22}: REF(row={:.2} col={:.2} mrg={:.2} tot={:.2}ms) | HI(row={:.2} col={:.2} mrg={:.2} tot={:.2}ms) pts(r={} c={} m={})",
                name,
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3,
                (t3 - t0).as_secs_f64() * 1e3,
                (h1 - h0).as_secs_f64() * 1e3,
                (h2 - h1).as_secs_f64() * 1e3,
                (h3 - h2).as_secs_f64() * 1e3,
                (h3 - h0).as_secs_f64() * 1e3,
                rpts_hi.len(),
                cpts_hi.len(),
                mpts_hi.len(),
            );
        }
    }

    #[test]
    fn high_res_12mp_full_res_y_luma_precision_albedo_guard_and_lowres_invariance() {
        let p = LaserParams { color: LaserColor::Green, ..LaserParams::default() };
        // 1. Verify <= 2048 tolerances remain 100% unchanged while > 2048 enables 12 MP detail tuning.
        let tol_2k = Tolerances::for_frame(1920, 1440, &p);
        assert_eq!(tol_2k.peak_win, 10);
        assert_eq!(tol_2k.min_chain, 15);
        assert_eq!(tol_2k.fwhm_scale, 1.0);
        let tol_4k = Tolerances::for_frame(4000, 3000, &p);
        assert_eq!(tol_4k.peak_win, 21);
        assert_eq!(tol_4k.min_chain, 21);
        assert!((tol_4k.fwhm_scale - (4000.0 / 1920.0)).abs() < 1e-5);

        let mut probe = LaserDetector::default();
        probe.set_gpu_mode(GpuLaserMode::ForceGpu);
        if !probe.ensure_gpu_ready() {
            eprintln!("Skipping 12 MP full-res Y GPU precision test (no Vulkan device)");
            return;
        }

        let (w, h) = (4000usize, 3000usize);
        let (cw, ch) = (w / 2, h / 2);

        // Helper: render exact RGB into 4000x3000 NV12 with proper 2x2 box-averaged chroma subsampling.
        let build_nv12 = |rgb_fn: &dyn Fn(usize, usize) -> (f64, f64, f64)| -> (Vec<u8>, Vec<u8>) {
            let mut y_buf = vec![0u8; w * h];
            let mut uv_buf = vec![128u8; cw * ch * 2];
            for cy in 0..ch {
                let y0 = cy * 2;
                for cx in 0..cw {
                    let x0 = cx * 2;
                    let (r00, g00, b00) = rgb_fn(x0, y0);
                    let (r10, g10, b10) = rgb_fn(x0 + 1, y0);
                    let (r01, g01, b01) = rgb_fn(x0, y0 + 1);
                    let (r11, g11, b11) = rgb_fn(x0 + 1, y0 + 1);
                    y_buf[y0 * w + x0] = (0.299 * r00 + 0.587 * g00 + 0.114 * b00).round().clamp(0.0, 255.0) as u8;
                    y_buf[y0 * w + x0 + 1] = (0.299 * r10 + 0.587 * g10 + 0.114 * b10).round().clamp(0.0, 255.0) as u8;
                    y_buf[(y0 + 1) * w + x0] = (0.299 * r01 + 0.587 * g01 + 0.114 * b01).round().clamp(0.0, 255.0) as u8;
                    y_buf[(y0 + 1) * w + x0 + 1] = (0.299 * r11 + 0.587 * g11 + 0.114 * b11).round().clamp(0.0, 255.0) as u8;
                    let rm = 0.25 * (r00 + r10 + r01 + r11);
                    let gm = 0.25 * (g00 + g10 + g01 + g11);
                    let bm = 0.25 * (b00 + b10 + b01 + b11);
                    let ci = (cy * cw + cx) * 2;
                    uv_buf[ci] = (128.0 - 0.168736 * rm - 0.331264 * gm + 0.5 * bm).round().clamp(0.0, 255.0) as u8;
                    uv_buf[ci + 1] = (128.0 + 0.5 * rm - 0.418688 * gm - 0.081312 * bm).round().clamp(0.0, 255.0) as u8;
                }
            }
            (y_buf, uv_buf)
        };

        // 2. Crisp thin unsaturated vertical green stripe (sigma=1.5 px) on a shaded background:
        //    Tests full-res 4000x3000 Y centroid + Y Steger + linear shading slope cancellation.
        let true_cx = |y: f64| -> f64 { 2000.13 + 35.0 * (y * 0.015).sin() };
        let (y_v, uv_v) = build_nv12(&|x, y| {
            let bg = (80.0 + 0.04 * (x as f64 - 2000.0)).clamp(40.0, 140.0);
            let d = x as f64 - true_cx(y as f64);
            let dg = if d.abs() <= 12.0 { 155.0 * (-d * d / (2.0 * 1.5 * 1.5)).exp() } else { 0.0 };
            (bg, (bg + dg).min(255.0), bg)
        });
        let roi_v = Roi { y0: 400, spans: vec![(1700, 2300); 2200] };
        let frame_v = YuvFrame {
            width: w, height: h, y: &y_v, y_stride: w,
            u: &uv_v[..uv_v.len() - 1], v: &uv_v[1..], uv_stride: cw * 2, uv_pixel_stride: 2,
        };
        let mut cpu = LaserDetector::default();
        cpu.set_gpu_mode(GpuLaserMode::ForceCpu);
        let mut gpu = LaserDetector::default();
        gpu.set_gpu_mode(GpuLaserMode::ForceGpu);
        let (mut out_c, mut out_g) = (Vec::new(), Vec::new());
        assert!(cpu.detect(&frame_v, &roi_v, &p, &mut out_c));
        assert!(gpu.detect(&frame_v, &roi_v, &p, &mut out_g));
        assert_eq!(out_c.len(), out_g.len(), "12MP full-res Y vertical count mismatch");
        let max_gpu_diff_v = out_c.iter().zip(out_g.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_gpu_diff_v <= 1e-4, "12MP full-res Y vertical GPU vs CPU diff={max_gpu_diff_v}");
        let mut sum_sq = 0.0f64;
        let mut max_err_v = 0.0f64;
        let mut n_mid = 0usize;
        for pt in &out_g {
            if pt[1] >= 440.0 && pt[1] <= 2560.0 {
                let err = (pt[0] as f64 - true_cx(pt[1] as f64)).abs();
                sum_sq += err * err;
                max_err_v = max_err_v.max(err);
                n_mid += 1;
            }
        }
        let rms_v = (sum_sq / n_mid.max(1) as f64).sqrt();
        assert!(n_mid >= 2000 && rms_v < 0.04, "12MP full-res Y vertical RMS={rms_v:.5} px (max={max_err_v:.5}, n={n_mid})");

        // 3. Sharp black-Sharpie-to-white-PLA albedo step (Y=185 -> Y=35 at x = cx + 3):
        //    Verifies albedo-step guard falls back cleanly to chroma with zero bright-side pull!
        let step_cx = 2000.30f64;
        let (y_s, uv_s) = build_nv12(&|x, _y| {
            let bg = if (x as f64) < step_cx + 3.0 { 185.0 } else { 35.0 };
            let d = x as f64 - step_cx;
            let dg = if d.abs() <= 14.0 { 135.0 * (-d * d / (2.0 * 2.0 * 2.0)).exp() } else { 0.0 };
            (bg, (bg + dg).min(255.0), bg)
        });
        let roi_s = Roi { y0: 900, spans: vec![(1700, 2300); 1200] };
        let frame_s = YuvFrame {
            width: w, height: h, y: &y_s, y_stride: w,
            u: &uv_s[..uv_s.len() - 1], v: &uv_s[1..], uv_stride: cw * 2, uv_pixel_stride: 2,
        };
        out_c.clear();
        out_g.clear();
        assert!(cpu.detect(&frame_s, &roi_s, &p, &mut out_c));
        assert!(gpu.detect(&frame_s, &roi_s, &p, &mut out_g));
        assert_eq!(out_c.len(), out_g.len(), "12MP albedo-step count mismatch");
        let max_gpu_diff_s = out_c.iter().zip(out_g.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_gpu_diff_s <= 1e-4, "12MP albedo-step GPU vs CPU diff={max_gpu_diff_s}");
        let mut mean_x = 0.0f64;
        let mut ns = 0usize;
        for pt in &out_g {
            if pt[1] >= 940.0 && pt[1] <= 2060.0 {
                mean_x += pt[0] as f64;
                ns += 1;
            }
        }
        let step_bias = (mean_x / ns.max(1) as f64) - step_cx;
        assert!(ns >= 1000 && step_bias.abs() < 0.55, "12MP albedo-step bias={step_bias:.4} px (should not pull onto bright Y=185 side)");

        eprintln!(
            "12MP Phase-2 Full-Res Y PASS: thin-stripe RMS={rms_v:.4}px (max={max_err_v:.4}px, gpu_diff={max_gpu_diff_v:.6}px), albedo-step bias={step_bias:+.4}px (gpu_diff={max_gpu_diff_s:.6}px)"
        );
    }
}
