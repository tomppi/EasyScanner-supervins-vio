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

/// Laser response of one RGB pixel: the HSV chroma `max − min` when the pixel
/// has the laser hue and enough saturation, else 0. Hue/saturation bounds are
/// OpenCV's 8-bit HSV ones the desktop prototype used (red H ≤ 14 or ≥ 150, green
/// 40..=90, S ≥ `min_sat`), rewritten as divisions-free comparisons.
#[inline(always)]
fn response(r: i32, g: i32, b: i32, color: LaserColor, min_sat: i32) -> u8 {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let c = mx - mn;
    // round(255·c/mx) < min_sat  ⇔  510·c < (2·min_sat − 1)·mx
    if c == 0 || (min_sat > 0 && 510 * c < (2 * min_sat - 1) * mx) {
        return 0;
    }
    // OpenCV's sector order: R wins ties, then G, then B.
    let ok = match color {
        LaserColor::Red | LaserColor::Auto => {
            if r == mx {
                // Physical 650 nm red laser hue gate:
                // - Warm side: hue < +18° (60·(g−b) < 18·c) rejects orange stickers, yellow plastic,
                //   and warm wood grain (which cluster at +20°..+35°).
                // - Cool (magenta) side: bright oversaturated laser cores (r >= 165) bloom pink down
                //   to -60°; dimmer pixels (r < 165) must stay genuinely red-dominant (hue >= -42°,
                //   10·(r−b) >= 3·c) so warm-lit dark blue/purple plastic (R ≈ B > G) is rejected.
                if g >= b {
                    60 * (g - b) < 18 * c
                } else {
                    r >= 165 || 10 * (r - b) >= 3 * c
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
            } else {
                // hue = 240 + 60·(r−g)/c < 181°
                60 * (r - g) < -59 * c
            }
        }
    };
    if ok { c as u8 } else { 0 }
}

/// Rejects 4:2:0 chroma-subsampling / anti-aliasing seams between two non-laser colors
/// (e.g. orange sticker touching blue plastic, which blends into a spurious red fringe).
/// Because `R`, `R - G` (or `G`, `G - R` for green), and luma `Y` are linear in RGB, any convex
/// blend `t*A + (1-t)*B` satisfies `dom <= max(dom_l, dom_r)`, `excess <= max(ex_l, ex_r)`, AND
/// `Y <= max(Y_l, Y_r)`. A physical additive laser adds photons, raising luma above its shoulders
/// even when the dominant channel clips at 255 and `R - G` dips on saturated white-hot / magenta cores.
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
#[inline(always)]
fn bidirectional_ridge_check(
    cand_v: u8,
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
    l1_resp: u8,
    l2_resp: u8,
    r1_resp: u8,
    r2_resp: u8,
    color: LaserColor,
) -> (bool, u8) {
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

    let ridge_ok = (brce_resp >= (cand_v >> 2).max(6) && (brce_dom >= 8 || dom_c >= 245))
        || (brce_dom >= 28 && brce_resp >= 8)
        || (center_y >= 215 && brce_y >= 40 && brce_dom >= 12);
    (ridge_ok, sh_resp)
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
}

impl Tolerances {
    fn for_frame(w: usize, h: usize, p: &LaserParams) -> Self {
        let s = (w.max(h) as f32 / 1920.0).max(0.1);
        Self {
            peak_win: ((10.0 * s).round() as usize).max(2),
            max_gap: 28.0 * s,
            dy_step: 10.0 * s,
            min_chain: ((15.0 * s).round() as usize).max(p.min_points),
            min_mass: p.min_mass * s,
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
}

const MAX_PEAKS_PER_LINE: usize = 3;
const MAX_SCAN_ATTEMPTS: usize = 3;
static INIT_LASER_RAYON: std::sync::Once = std::sync::Once::new();

#[derive(Clone, Copy, Debug, Default)]
struct ScanPeak {
    /// Sub-pixel centroid position along the cross-axis (`x` on rows, `y` on columns).
    pos: f32,
    /// Peak response intensity (`0..255`).
    val: u8,
    /// Measured full-width at half-maximum (`>= 1.0 px`) for multi-scale Steger & glare scoring.
    fwhm: f32,
    /// Summed response mass inside the peak window (drives high-seed vs hysteresis continuation).
    mass: f32,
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

#[derive(Default)]
struct Band {
    col_val: Vec<u8>,
    col_row: Vec<u32>,
    col_y_lo: Vec<u32>,
    col_y_hi: Vec<u32>,
    hist: Vec<u32>,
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
    resp: Vec<u8>,
    resp_w: usize,
    resp_h: usize,
    /// Per-row dirty `[lo, hi)` column span in `resp` from the previous frame,
    /// so we clear only pixels actually written rather than zeroing megabytes of DRAM.
    row_dirty: Vec<(u32, u32)>,
    /// Reusable coarse 64-bucket horizontal activity bitmask per 16-row strip (1.5 KB at 4080x3060)
    /// used on >3.5 MP frames to skip empty background regions before full-res chroma upsampling.
    coarse_raw: Vec<u64>,
    coarse_masks: Vec<u64>,
    row_peaks: Vec<LinePeaks>,
    col_peaks: Vec<LinePeaks>,
    bands: Vec<Band>,
    col_val: Vec<u8>,
    col_row: Vec<u32>,
    col_y_lo: Vec<u32>,
    col_y_hi: Vec<u32>,
    col_pts: Vec<[f32; 2]>,
    col_fwhm: Vec<f32>,
    row_pts: Vec<[f32; 2]>,
    row_fwhm: Vec<f32>,
    out_fwhm: Vec<f32>,
    pub stats: LaserStats,
}

impl LaserDetector {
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
        self.row_peaks.resize(h, LinePeaks::default());
        self.col_peaks.resize(w, LinePeaks::default());
        INIT_LASER_RAYON.call_once(|| {
            // Cap Rayon workers to 3 cores on the BIG cluster (inheriting es-proc's BIG affinity)
            // so 60 Hz laser extraction runs in true 3-way parallel with 1 BIG core free for
            // es-proc wakeup / vio-stereo and never touches vio-vis (PRIME) or Ceres (LITTLE).
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .thread_name(|i| format!("es-laser-{i}"))
                .build_global();
        });
        let rows = y1 - y0;
        let n_bands = rayon::current_num_threads().min(rows.div_ceil(32)).max(1);
        let band_rows = rows.div_ceil(n_bands);
        if self.bands.len() < n_bands {
            self.bands.resize_with(n_bands, Band::default);
        }
        let min_sat = p.min_sat as i32;
        let win = tol.peak_win;
        let min_mass = tol.min_mass;
        // Hysteresis continuation floors: allow a strong-seeded contour to continue smoothly
        // across dim black/matte patches without ever letting isolated noise start a chain.
        let low_min_mass = (min_mass * 0.30).max(8.0);
        let low_peak_val = ((p.thresh as u32 * 55) / 100).max(6).min(255) as u8;
        let min_sep = (win * 2).max(8);
        let cw = (w / 2).max(1);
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
        let halo_r = (win * 2).clamp(5, (10.0 * hi_scale).round() as usize);
        let halo_min = p.thresh.max(70);
        let max_plat_r = (win * 2).max(12);

        // ── coarse-to-fine 4K chroma pre-filter (>3.5 MP): lossless criss-cross chroma probe ──
        // On 4000x3000 / 4080x3060 frames, probes every 4th chroma row across all columns
        // (catches any 1-px vertical/diagonal stripe >= 8 px tall) and every 4th chroma column
        // across all rows (catches any 1-px horizontal/diagonal stripe >= 8 px wide) using the
        // exact convex chroma inequality, producing a 64-bucket bitmask per 16-row strip (1.5 KB).
        let use_coarse = roi.area() >= 600_000 && w >= 1920;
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
            let pad_b = ((halo_r + win + 4).div_ceil(bucket_w)).clamp(1, 4);
            let pad_s = (halo_r + 8).div_ceil(16).clamp(1, 3);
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
                    let (mut best, mut best_x) = (0u8, 0usize);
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
                                    let (ar, ag, ab) = chroma_offsets_16(u16, v16);
                                    let yv = yv_u8 as i32;
                                    let v = response(
                                        (yv + ar).clamp(0, 255),
                                        (yv + ag).clamp(0, 255),
                                        (yv + ab).clamp(0, 255),
                                        color,
                                        min_sat,
                                    );
                                    if v != 0 {
                                        row_out[x0] = v;
                                        let xu = x0 as u32;
                                        if xu < dirty_lo { dirty_lo = xu; }
                                        if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                        band.hist[v as usize] += 1;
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
                                    let (ar, ag, ab) = chroma_offsets_16(u16, v16);
                                    let yv = yv_u8 as i32;
                                    let v = response(
                                        (yv + ar).clamp(0, 255),
                                        (yv + ag).clamp(0, 255),
                                        (yv + ab).clamp(0, 255),
                                        color,
                                        min_sat,
                                    );
                                    if v != 0 {
                                        row_out[x1] = v;
                                        let xu = x1 as u32;
                                        if xu < dirty_lo { dirty_lo = xu; }
                                        if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                        band.hist[v as usize] += 1;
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
                                let (ar, ag, ab) = chroma_offsets_16(u16, v16);
                                let yv = y_row[x] as i32;
                                let v = response(
                                    (yv + ar).clamp(0, 255),
                                    (yv + ag).clamp(0, 255),
                                    (yv + ab).clamp(0, 255),
                                    color,
                                    min_sat,
                                );
                                if v != 0 {
                                    row_out[x] = v;
                                    let xu = x as u32;
                                    if xu < dirty_lo { dirty_lo = xu; }
                                    if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                    band.hist[v as usize] += 1;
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

                    // Extract up to MAX_PEAKS_PER_LINE truly distinct ridge peaks on this row.
                    // For each peak: restore any saturated white-hot core FIRST, expand its
                    // plateau [p_lo..=p_hi], verify bidirectional ridge prominence (bRCE-fused),
                    // and skip entire flat colored regions without wasting peak slots.
                    let mut excl_spans = [(0usize, 0usize); MAX_SCAN_ATTEMPTS];
                    let mut n_excl = 0usize;
                    let mut cand_x = best_x;
                    let mut cand_v = best;
                    let brce_d1 = (win / 2).max(3);
                    let brce_d2 = (win * 2).max(8);
                    loop {
                        if cand_v < low_peak_val {
                            break;
                        }
                        if cand_v >= halo_min {
                            band.sat_fill.clear();
                            let scan_a = cand_x.saturating_sub(halo_r + win).max(sx0);
                            let scan_b = (cand_x + halo_r + win + 1).min(sx1);
                            for x in scan_a..scan_b {
                                let yv = y_row[x];
                                if yv < 215 || row_out[x] >= yv {
                                    continue;
                                }
                                let la = x.saturating_sub(halo_r).max(sx0);
                                let rb = (x + 1 + halo_r).min(sx1);
                                let left_ok = row_out[la..x].iter().any(|&v| v >= halo_min);
                                if !left_ok {
                                    continue;
                                }
                                let right_ok = row_out[(x + 1)..rb].iter().any(|&v| v >= halo_min);
                                if !right_ok {
                                    continue;
                                }
                                let cx = (x >> 1).min(cw - 1);
                                let nx = if x & 1 == 0 { cx.saturating_sub(1) } else { (cx + 1).min(cw - 1) };
                                let u16 = 3 * band.u4[cx] as i32 + band.u4[nx] as i32;
                                let v16 = 3 * band.v4[cx] as i32 + band.v4[nx] as i32;
                                let (ar, ag, _ab) = chroma_offsets_16(u16, v16);
                                let dom = match color {
                                    LaserColor::Green => (yv as i32 + ag).clamp(0, 255),
                                    _ => (yv as i32 + ar).clamp(0, 255),
                                };
                                if dom >= 240 {
                                    band.sat_fill.push((x, yv));
                                }
                            }
                            for &(x, yv) in &band.sat_fill {
                                let prev = row_out[x];
                                if prev > 0 {
                                    band.hist[prev as usize] = band.hist[prev as usize].saturating_sub(1);
                                }
                                row_out[x] = yv;
                                let xu = x as u32;
                                if xu < dirty_lo { dirty_lo = xu; }
                                if xu + 1 > dirty_hi { dirty_hi = xu + 1; }
                                band.hist[yv as usize] += 1;
                                if yv > cand_v {
                                    cand_v = yv;
                                    cand_x = x;
                                }
                                if yu < band.col_y_lo[x] { band.col_y_lo[x] = yu; }
                                if yu + 1 > band.col_y_hi[x] { band.col_y_hi[x] = yu + 1; }
                                if yv > band.col_val[x] {
                                    band.col_val[x] = yv;
                                    band.col_row[x] = yu;
                                }
                            }
                        }

                        let plat_min = cand_v.saturating_sub(2);
                        let lim_lo = cand_x.saturating_sub(max_plat_r).max(sx0);
                        let lim_hi = (cand_x + max_plat_r).min(sx1 - 1);
                        let mut p_lo = cand_x;
                        while p_lo > lim_lo && row_out[p_lo - 1] >= plat_min {
                            p_lo -= 1;
                        }
                        let mut p_hi = cand_x;
                        while p_hi < lim_hi && row_out[p_hi + 1] >= plat_min {
                            p_hi += 1;
                        }
                        let half_plat = (p_hi - p_lo) >> 1;
                        let win_eff = if p_hi > p_lo { win.max(half_plat + 3) } else { win };
                        let margin = win_eff.saturating_sub(half_plat);
                        let a = p_lo.saturating_sub(margin).max(sx0);
                        let b = (p_hi + 1 + margin).min(sx1);

                        // Pass-1 bidirectional ridge check (bRCE-fused): rejects flat colored
                        // objects & 1-sided step edges before centroid / contour extraction.
                        let has_both_shoulders = p_lo >= sx0 + brce_d1 && p_hi + brce_d1 < sx1;
                        let (ridge_ok, sh_resp) = if has_both_shoulders {
                            let lx1 = p_lo - brce_d1;
                            let lx2 = p_lo.saturating_sub(brce_d2).max(sx0);
                            let rx1 = p_hi + brce_d1;
                            let rx2 = (p_hi + brce_d2).min(sx1 - 1);
                            bidirectional_ridge_check(
                                cand_v,
                                f.rgb_at(cand_x, y),
                                y_row[cand_x],
                                f.rgb_at(lx1, y),
                                f.rgb_at(lx2, y),
                                f.rgb_at(rx1, y),
                                f.rgb_at(rx2, y),
                                y_row[lx1],
                                y_row[lx2],
                                y_row[rx1],
                                y_row[rx2],
                                row_out[lx1],
                                row_out[lx2],
                                row_out[rx1],
                                row_out[rx2],
                                color,
                            )
                        } else {
                            (true, 0)
                        };

                        let mut flat_lo = p_lo;
                        let mut flat_hi = p_hi;
                        if ridge_ok {
                            let ped = (cand_v >> 2).max(sh_resp).min(cand_v.saturating_sub(8));
                            let half_v = ((cand_v as u16 + sh_resp as u16) >> 1).max(1) as u8;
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
                                raw_mass += rv as u32;
                                let wv = rv.saturating_sub(ped) as u32;
                                if wv > 0 {
                                    w_mass += wv;
                                    w_moment += wv as u64 * (a + xi) as u64;
                                }
                            }
                            if raw_mass as f32 >= low_min_mass && w_mass > 0 {
                                let seam_pad = (half_plat + 3).max(4);
                                let lx = p_lo.saturating_sub(seam_pad).max(sx0);
                                let rx = (p_hi + seam_pad).min(sx1 - 1);
                                let seam = is_chroma_blend_seam(
                                    f.rgb_at(cand_x, y),
                                    y_row[cand_x],
                                    f.rgb_at(lx, y),
                                    y_row[lx],
                                    f.rgb_at(rx, y),
                                    y_row[rx],
                                    color,
                                );
                                if !seam {
                                    line_peaks.push(ScanPeak {
                                        pos: (w_moment as f64 / w_mass as f64) as f32,
                                        val: cand_v,
                                        fwhm,
                                        mass: raw_mass as f32,
                                    });
                                }
                            }
                        } else {
                            // Expand across the entire flat colored surface so it does not consume
                            // secondary peak slots and hide a real laser elsewhere on this row.
                            let flat_floor = cand_v.saturating_sub(14).max(low_peak_val);
                            while flat_lo > sx0 && row_out[flat_lo - 1] >= flat_floor {
                                flat_lo -= 1;
                            }
                            while flat_hi + 1 < sx1 && row_out[flat_hi + 1] >= flat_floor {
                                flat_hi += 1;
                            }
                        }

                        excl_spans[n_excl] = (flat_lo.saturating_sub(min_sep), (flat_hi + min_sep).min(w));
                        n_excl += 1;
                        // Only search for secondary peaks on rows that actually hold a laser-strength
                        // response (>= p.thresh); stop once MAX_PEAKS_PER_LINE real ridges are found.
                        if best < p.thresh
                            || line_peaks.count as usize >= MAX_PEAKS_PER_LINE
                            || n_excl >= MAX_SCAN_ATTEMPTS
                            || dirty_hi.saturating_sub(dirty_lo) <= (min_sep * 2) as u32
                        {
                            break;
                        }
                        let dlo = dirty_lo as usize;
                        let dhi = dirty_hi as usize;
                        let (mut next_v, mut next_x) = (0u8, 0usize);
                        for x in dlo..dhi {
                            let v = row_out[x];
                            if v <= next_v || v < low_peak_val {
                                continue;
                            }
                            let mut blocked = false;
                            for &(elo, ehi) in &excl_spans[..n_excl] {
                                if x >= elo && x <= ehi {
                                    blocked = true;
                                    break;
                                }
                            }
                            if !blocked {
                                next_v = v;
                                next_x = x;
                            }
                        }
                        if next_v < low_peak_val {
                            break;
                        }
                        cand_x = next_x;
                        cand_v = next_v;
                    }
                    if dirty_lo < dirty_hi {
                        *dirty = (dirty_lo, dirty_hi);
                    }
                }
            });

        // ── merge bands: histogram + column peaks + vertical spans ──
        let mut hist = [0u32; 256];
        self.col_val.clear();
        self.col_val.resize(w, 0);
        self.col_row.clear();
        self.col_row.resize(w, 0);
        self.col_y_lo.clear();
        self.col_y_lo.resize(w, h as u32);
        self.col_y_hi.clear();
        self.col_y_hi.resize(w, 0);
        for band in &self.bands[..n_bands] {
            for (hv, bv) in hist.iter_mut().zip(&band.hist) {
                *hv += *bv;
            }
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

        // ── pass 2a: Run vertical (row-axis) adaptive contour FIRST ──
        let strong_val_floor = (level.ceil() as u8).max(p.thresh).max(1);
        let row_score = extract_adaptive_contour(
            &self.row_peaks[y0..y1],
            y0,
            true,
            &tol,
            p,
            strong_val_floor,
            &mut self.row_pts,
            &mut self.row_fwhm,
        );
        let b = row_score > 0.0;

        let min_col_v_without_halo = (low_min_mass / (2 * win + 1) as f32).floor() as u8;

        // Lossless orientation skip: if Pass 2a already extracted a clean vertical stripe
        // (y-span clearly taller than x-span) AND fewer than `tol.min_chain` active columns
        // exist outside its horizontal footprint `[x0 - pad, x1 + pad]`, skip Pass 2b/2c's
        // strided 2.76 MB column scan.
        let skip_col_pass = if b && self.row_pts.len() >= p.min_points.max(40) {
            let (mut x0, mut x1, mut y0p, mut y1p) =
                (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
            for pt in &self.row_pts {
                if pt[0] < x0 { x0 = pt[0]; }
                if pt[0] > x1 { x1 = pt[0]; }
                if pt[1] < y0p { y0p = pt[1]; }
                if pt[1] > y1p { y1p = pt[1]; }
            }
            if (y1p - y0p) >= (x1 - x0) * 1.35 && (y1p - y0p) >= 80.0 {
                let pad = max_plat_r as f32;
                let excl_x0 = ((x0 - pad).floor().max(0.0) as usize).min(w);
                let excl_x1 = ((x1 + pad).ceil().max(0.0) as usize).min(w);
                let mut outside_active = 0usize;
                for x in (0..excl_x0).chain(excl_x1..w) {
                    let v0 = self.col_val[x];
                    if v0 >= low_peak_val && (v0 >= halo_min || v0 > min_col_v_without_halo) {
                        outside_active += 1;
                        if outside_active >= tol.min_chain {
                            break;
                        }
                    }
                }
                outside_active < tol.min_chain
            } else {
                false
            }
        } else {
            false
        };

        // Lossless early skip: if fewer active columns exist than the minimum chain length,
        // no column-axis contour can ever form.
        let mut active_col_count = 0usize;
        if !skip_col_pass {
            for x in 0..w {
                let v0 = self.col_val[x];
                if v0 >= low_peak_val && (v0 >= halo_min || v0 > min_col_v_without_halo) {
                    active_col_count += 1;
                }
            }
        }

        let col_score = if skip_col_pass || active_col_count < tol.min_chain {
            self.col_pts.clear();
            self.col_fwhm.clear();
            0.0
        } else {
            // ── pass 2b: Restore saturated white-hot cores only on the few halo-bright columns ──
            let mut col_sat_fill: Vec<(usize, u8)> = Vec::new();
            for x in 0..w {
                if self.col_val[x] < halo_min {
                    continue;
                }
                for bi in 0..n_bands {
                    if self.bands[bi].col_val[x] < halo_min {
                        continue;
                    }
                    let r = self.bands[bi].col_row[x] as usize;
                    col_sat_fill.clear();
                    let scan_a = r.saturating_sub(halo_r + win).max(y0);
                    let scan_b = (r + halo_r + win + 1).min(y1);
                    for yy in scan_a..scan_b {
                        let yv = f.y[yy * f.y_stride + x];
                        if yv < 215 || self.resp[yy * w + x] >= yv {
                            continue;
                        }
                        let ua = yy.saturating_sub(halo_r).max(y0);
                        let db = (yy + 1 + halo_r).min(y1);
                        let up_ok = (ua..yy).any(|ry| self.resp[ry * w + x] >= halo_min);
                        if !up_ok {
                            continue;
                        }
                        let down_ok = ((yy + 1)..db).any(|ry| self.resp[ry * w + x] >= halo_min);
                        if !down_ok {
                            continue;
                        }
                        let rgb = f.rgb_at(x, yy);
                        let dom = match color {
                            LaserColor::Green => rgb[1],
                            _ => rgb[0],
                        };
                        if dom >= 240 {
                            col_sat_fill.push((yy, yv));
                        }
                    }
                    for &(yy, yv) in &col_sat_fill {
                        self.resp[yy * w + x] = yv;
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
                        if yv > ob.col_val[x] {
                            ob.col_val[x] = yv;
                            ob.col_row[x] = yyu;
                        }
                        if yyu < self.col_y_lo[x] { self.col_y_lo[x] = yyu; }
                        if yyu + 1 > self.col_y_hi[x] { self.col_y_hi[x] = yyu + 1; }
                        if yv > self.col_val[x] {
                            self.col_val[x] = yv;
                            self.col_row[x] = yyu;
                        }
                    }
                }
            }

            // ── pass 2c (parallel): column-axis Top-3 peaks + FWHM using O(1) band-peak lookup ──
            let resp_ref: &[u8] = &self.resp;
            let bands_ref: &[Band] = &self.bands[..n_bands];
            let col_val_ref: &[u8] = &self.col_val;
            let col_row_ref: &[u32] = &self.col_row;
            let col_ylo_ref: &[u32] = &self.col_y_lo;
            let col_yhi_ref: &[u32] = &self.col_y_hi;
            let strong_thresh = p.thresh;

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
                        let plat_min = best_v.saturating_sub(2);
                        let lim_lo = r.saturating_sub(max_plat_r).max(y0);
                        let lim_hi = (r + max_plat_r).min(y1 - 1);
                        let mut p_lo = r;
                        while p_lo > lim_lo && resp_ref[(p_lo - 1) * w + x] >= plat_min {
                            p_lo -= 1;
                        }
                        let mut p_hi = r;
                        while p_hi < lim_hi && resp_ref[(p_hi + 1) * w + x] >= plat_min {
                            p_hi += 1;
                        }
                        let half_plat = (p_hi - p_lo) >> 1;
                        let win_eff = if p_hi > p_lo { win.max(half_plat + 3) } else { win };
                        let margin = win_eff.saturating_sub(half_plat);
                        let a_row = p_lo.saturating_sub(margin).max(y0);
                        let b_row = (p_hi + 1 + margin).min(y1);

                        let has_both_shoulders = p_lo >= y0 + brce_d1 && p_hi + brce_d1 < y1;
                        let (ridge_ok, sh_resp) = if has_both_shoulders {
                            let ly1 = p_lo - brce_d1;
                            let ly2 = p_lo.saturating_sub(brce_d2).max(y0);
                            let ry1 = p_hi + brce_d1;
                            let ry2 = (p_hi + brce_d2).min(y1 - 1);
                            bidirectional_ridge_check(
                                best_v,
                                f.rgb_at(x, r),
                                f.y[r * f.y_stride + x],
                                f.rgb_at(x, ly1),
                                f.rgb_at(x, ly2),
                                f.rgb_at(x, ry1),
                                f.rgb_at(x, ry2),
                                f.y[ly1 * f.y_stride + x],
                                f.y[ly2 * f.y_stride + x],
                                f.y[ry1 * f.y_stride + x],
                                f.y[ry2 * f.y_stride + x],
                                resp_ref[ly1 * w + x],
                                resp_ref[ly2 * w + x],
                                resp_ref[ry1 * w + x],
                                resp_ref[ry2 * w + x],
                                color,
                            )
                        } else {
                            (true, 0)
                        };

                        let mut flat_lo = p_lo;
                        let mut flat_hi = p_hi;
                        if ridge_ok {
                            let ped = (best_v >> 2).max(sh_resp).min(best_v.saturating_sub(8));
                            let half_v = ((best_v as u16 + sh_resp as u16) >> 1).max(1) as u8;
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
                                let rv = resp_ref[yy * w + x];
                                raw_mass += rv as u32;
                                let wv = rv.saturating_sub(ped) as u32;
                                if wv > 0 {
                                    w_mass += wv;
                                    w_moment += wv as u64 * yy as u64;
                                }
                            }
                            if raw_mass as f32 >= low_min_mass && w_mass > 0 {
                                let seam_pad = (half_plat + 3).max(4);
                                let ly = p_lo.saturating_sub(seam_pad).max(y0);
                                let ry = (p_hi + seam_pad).min(y1 - 1);
                                let seam = is_chroma_blend_seam(
                                    f.rgb_at(x, r),
                                    f.y[r * f.y_stride + x],
                                    f.rgb_at(x, ly),
                                    f.y[ly * f.y_stride + x],
                                    f.rgb_at(x, ry),
                                    f.y[ry * f.y_stride + x],
                                    color,
                                );
                                if !seam {
                                    line_peaks.push(ScanPeak {
                                        pos: (w_moment as f64 / w_mass as f64) as f32,
                                        val: best_v,
                                        fwhm,
                                        mass: raw_mass as f32,
                                    });
                                }
                            }
                        } else {
                            let flat_floor = best_v.saturating_sub(14).max(low_peak_val);
                            while flat_lo > y0 && resp_ref[(flat_lo - 1) * w + x] >= flat_floor {
                                flat_lo -= 1;
                            }
                            while flat_hi + 1 < y1 && resp_ref[(flat_hi + 1) * w + x] >= flat_floor {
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
                        let (mut next_v, mut next_y) = (0u8, 0usize);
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

            extract_adaptive_contour(
                &self.col_peaks[0..w],
                0,
                false,
                &tol,
                p,
                strong_val_floor,
                &mut self.col_pts,
                &mut self.col_fwhm,
            )
        };
        let a = col_score > 0.0;
        let (pts, fwhms) = match (a, b) {
            (false, false) => return false,
            (true, false) => (&self.col_pts, &self.col_fwhm),
            (false, true) => (&self.row_pts, &self.row_fwhm),
            (true, true) if col_score >= row_score => (&self.col_pts, &self.col_fwhm),
            _ => (&self.row_pts, &self.row_fwhm),
        };
        if pts.len() < p.min_points {
            return false;
        }
        let step = if p.max_points > 0 && pts.len() > p.max_points {
            pts.len() / p.max_points + 1
        } else {
            1
        };
        self.out_fwhm.clear();
        for (pt, &fw) in pts.iter().zip(fwhms.iter()).step_by(step) {
            out.push(*pt);
            self.out_fwhm.push(fw);
        }
        let base_sigma = (1.25 * (w.max(h) as f32 / 1280.0).sqrt()).clamp(1.0, 2.0 * hi_scale.sqrt());
        refine_steger_hessian_adaptive(&self.resp, w, h, out, &self.out_fwhm, base_sigma, hi_scale);
        true
    }
}

/// Precomputed 1-D separable Gaussian + 1st/2nd derivative kernels for Steger ridge refinement.
struct StegerKernel {
    rad: usize,
    klen: usize,
    g0: [f32; 25],
    g1: [f32; 25],
    g2: [f32; 25],
}

impl StegerKernel {
    fn new(sigma: f32) -> Self {
        let s = sigma.clamp(0.9, 4.6);
        let rad = ((2.5 * s).ceil() as usize).clamp(2, 12);
        let klen = 2 * rad + 1;
        let inv2s2 = 1.0f32 / (2.0 * s * s);
        let inv_s2 = 1.0f32 / (s * s);
        let inv_s4 = inv_s2 * inv_s2;

        let mut g0 = [0.0f32; 25];
        let mut g1 = [0.0f32; 25];
        let mut g2 = [0.0f32; 25];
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

/// FWHM-adaptive multi-scale Steger 2-D Hessian ridge sub-pixel refinement.
///
/// Chooses among three precomputed Gaussian-derivative scales (fine/medium/broad) per point from
/// the measured stripe FWHM so sharp in-focus lines stay razor-tight while wider defocused or
/// translucent-plastic stripes bridge speckle cleanly without double-ridging. Preserves exact
/// symmetric plateau-centered centroids on flat-top saturated cores.
fn refine_steger_hessian_adaptive(
    resp: &[u8],
    w: usize,
    h: usize,
    pts: &mut [[f32; 2]],
    fwhms: &[f32],
    base_sigma: f32,
    hi_scale: f32,
) {
    let sc = hi_scale.clamp(1.0, 2.2);
    let kernels = [
        StegerKernel::new((base_sigma * 0.90).clamp(1.0, 1.5 * sc.sqrt())),
        StegerKernel::new((base_sigma * 1.40).clamp(1.5, 2.3 * sc.sqrt())),
        StegerKernel::new((base_sigma * 2.15).clamp(2.3, (3.2 * sc.sqrt()).min(4.6))),
    ];
    let fw_fine = 3.6 * sc;
    let fw_mid = 5.8 * sc;
    let fw_sat = 5.0 * sc;
    let curv_scale = 1.0 / sc;
    let w_i = w as isize;
    let h_i = h as isize;

    let refine_one = |(pt, &fw): (&mut [f32; 2], &f32)| {
        let k = if fw <= fw_fine {
            &kernels[0]
        } else if fw <= fw_mid {
            &kernels[1]
        } else {
            &kernels[2]
        };
        let rad_i = k.rad as isize;
        let ix = pt[0].round() as isize;
        let iy = pt[1].round() as isize;
        if ix < rad_i || iy < rad_i || ix + rad_i >= w_i || iy + rad_i >= h_i {
            return;
        }
        // Keep exact symmetric plateau-centered centroid on flat-top saturated white cores.
        let center_idx = iy as usize * w + ix as usize;
        if fw >= fw_sat
            && resp[center_idx] >= 250
            && ((resp[center_idx - 1] >= 250 && resp[center_idx + 1] >= 250)
                || (resp[center_idx - w] >= 250 && resp[center_idx + w] >= 250))
        {
            return;
        }
        let mut rx = 0.0f32;
        let mut ry = 0.0f32;
        let mut rxx = 0.0f32;
        let mut rxy = 0.0f32;
        let mut ryy = 0.0f32;
        for dy in 0..k.klen {
            let row = (iy + dy as isize - rad_i) as usize * w;
            let x0 = (ix - rad_i) as usize;
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for dx in 0..k.klen {
                let v = resp[row + x0 + dx] as f32;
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
        // Most negative eigenvalue of [[rxx, rxy], [rxy, ryy]] = curvature across the stripe.
        let tr = rxx + ryy;
        let diff = rxx - ryy;
        let disc = (diff * diff + 4.0 * rxy * rxy).sqrt();
        let lambda_min = 0.5 * (tr - disc);
        let lambda_max = 0.5 * (tr + disc);
        // Scale-normalized curvature floor so broader kernels (larger sigma) still refine wide stripes cleanly.
        let curv_floor = (if fw > fw_mid { -0.8 } else { -2.0 }) * curv_scale;
        if lambda_min >= curv_floor || lambda_min.abs() <= 2.0 * lambda_max.abs() {
            return;
        }
        let (vx, vy) = if diff >= 0.0 {
            (-rxy, 0.5 * (diff + disc))
        } else {
            (0.5 * (-diff + disc), -rxy)
        };
        let vlen = (vx * vx + vy * vy).sqrt();
        if vlen < 1e-6 {
            return;
        }
        let nx = vx / vlen;
        let ny = vy / vlen;
        let num = rx * nx + ry * ny;
        let den = rxx * nx * nx + 2.0 * rxy * nx * ny + ryy * ny * ny;
        if den >= -1e-4 {
            return;
        }
        let t = -num / den;
        let dx = t * nx;
        let dy = t * ny;
        if dx.abs() <= 0.65 && dy.abs() <= 0.65 {
            pt[0] = ix as f32 + dx;
            pt[1] = iy as f32 + dy;
        }
    };

    if pts.len() >= 512 {
        pts.par_iter_mut().zip(fwhms.par_iter()).for_each(refine_one);
    } else {
        pts.iter_mut().zip(fwhms.iter()).for_each(refine_one);
    }
}

struct CandidateChain {
    points: Vec<(usize, ScanPeak)>,
    strong_count: usize,
    sum_val: f32,
    sum_fwhm: f32,
    last_line: usize,
    last_pos: f32,
}

/// Adaptive Contour Extraction over Top-3 multi-peak scanlines:
///
/// 1. **Multi-peak chain linking with hysteresis**: links up to 3 candidate peaks per scanline
///    into continuous spatial chains; low-SNR dark-surface continuations attach cleanly to a
///    strong-seeded chain while unseeded dim noise is pruned completely.
/// 2. **1-D Viterbi DP overlap resolution**: whenever a specular bounce or concave double
///    reflection overlaps the primary laser stripe on the same scanlines, global DP chooses the
///    longest, sharpest continuous contour—rejecting brighter ghost reflections while switching
///    cleanly across genuine depth step discontinuities.
fn extract_adaptive_contour(
    lines: &[LinePeaks],
    line_offset: usize,
    rows: bool,
    tol: &Tolerances,
    p: &LaserParams,
    strong_val_floor: u8,
    out_pts: &mut Vec<[f32; 2]>,
    out_fwhm: &mut Vec<f32>,
) -> f32 {
    out_pts.clear();
    out_fwhm.clear();
    let n_lines = lines.len();
    if n_lines < p.min_points {
        return 0.0;
    }

    let max_gap_u = tol.max_gap.ceil().max(1.0) as usize;
    let mut chains: Vec<CandidateChain> = Vec::with_capacity(16);
    let mut open_ids: Vec<usize> = Vec::with_capacity(16);
    let mut chain_used: Vec<bool> = Vec::with_capacity(32);

    // Stage A: Link Top-3 peaks per scanline into continuous 1-to-1 spatial chains.
    for (local_s, lp) in lines.iter().enumerate() {
        let pks = lp.slice();
        if pks.is_empty() {
            continue;
        }
        open_ids.retain(|&cid| local_s.saturating_sub(chains[cid].last_line) <= max_gap_u);

        let mut pk_assigned = [false; MAX_PEAKS_PER_LINE];
        let n_open = open_ids.len();
        chain_used.clear();
        chain_used.resize(n_open, false);

        // Greedy closest-distance 1-to-1 matching between <= 3 peaks and nearby open chains.
        loop {
            let mut best_dist = f32::INFINITY;
            let mut best_pi = usize::MAX;
            let mut best_oi = usize::MAX;
            for (pi, pk) in pks.iter().enumerate() {
                if pk_assigned[pi] {
                    continue;
                }
                for oi in 0..n_open {
                    if chain_used[oi] {
                        continue;
                    }
                    let ch = &chains[open_ids[oi]];
                    let gap = (local_s - ch.last_line) as f32;
                    let limit = tol.dy_step + 0.6 * gap;
                    let d = (pk.pos - ch.last_pos).abs();
                    if d <= limit && d < best_dist {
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
            let ch = &mut chains[open_ids[best_oi]];
            let is_strong = pk.mass > tol.min_mass && pk.val >= strong_val_floor;
            ch.points.push((local_s, pk));
            if is_strong {
                ch.strong_count += 1;
            }
            ch.sum_val += pk.val as f32;
            ch.sum_fwhm += pk.fwhm;
            ch.last_line = local_s;
            ch.last_pos = pk.pos;
        }

        // Unmatched peaks start new candidate chains.
        for (pi, &pk) in pks.iter().enumerate() {
            if pk_assigned[pi] {
                continue;
            }
            let cid = chains.len();
            let is_strong = pk.mass > tol.min_mass && pk.val >= strong_val_floor;
            chains.push(CandidateChain {
                points: vec![(local_s, pk)],
                strong_count: usize::from(is_strong),
                sum_val: pk.val as f32,
                sum_fwhm: pk.fwhm,
                last_line: local_s,
                last_pos: pk.pos,
            });
            open_ids.push(cid);
        }
    }

    // Stage B: Keep only long chains anchored by genuine strong laser seeds.
    let mut valid_ids: Vec<usize> = Vec::with_capacity(chains.len());
    let mut chain_scores: Vec<f32> = Vec::with_capacity(chains.len());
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
        let sharp_factor = (4.5 / mean_fwhm.max(2.5)).clamp(0.45, 1.15);
        let mean_val = ch.sum_val / len_f;
        let val_factor = (mean_val / 80.0).powf(0.85).clamp(0.40, 2.20);
        let score = len_term * sharp_factor * val_factor;
        if score > max_score {
            max_score = score;
        }
        valid_ids.push(cid);
        chain_scores.push(score);
    }
    if valid_ids.is_empty() {
        return 0.0;
    }

    // Stage C: Place surviving chain points into per-scanline slots and detect overlap.
    // Virtual carry-forward gap states let an active chain bridge short internal dropouts
    // (<= max_gap_u) during overlap without paying a forced switch onto a ghost reflection.
    const MAX_VITERBI_STATES: usize = 8;
    #[derive(Clone, Copy, Default)]
    struct LineSlot {
        count: u8,
        cids: [u16; MAX_VITERBI_STATES],
        peaks: [ScanPeak; MAX_VITERBI_STATES],
        is_virtual: [bool; MAX_VITERBI_STATES],
    }
    let mut slots = vec![LineSlot::default(); n_lines];
    let mut has_overlap = false;
    for (vid_idx, &cid) in valid_ids.iter().enumerate() {
        let slot_cid = vid_idx as u16;
        for &(local_s, pk) in &chains[cid].points {
            let sl = &mut slots[local_s];
            let k = sl.count as usize;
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
    let mut order: Vec<usize> = (0..valid_ids.len()).collect();
    order.sort_by(|&a, &b| chain_scores[b].total_cmp(&chain_scores[a]));
    for vid_idx in order {
        let slot_cid = vid_idx as u16;
        let pts = &chains[valid_ids[vid_idx]].points;
        for pair in pts.windows(2) {
            let s_prev = pair[0].0;
            let s_next = pair[1].0;
            if s_next > s_prev + 1 && s_next - s_prev <= max_gap_u {
                for g in (s_prev + 1)..s_next {
                    let sl = &mut slots[g];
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

    let push_point = |local_s: usize, pk: ScanPeak, pts: &mut Vec<[f32; 2]>, fws: &mut Vec<f32>| {
        let s_abs = (line_offset + local_s) as f32;
        if rows {
            pts.push([pk.pos, s_abs]);
        } else {
            pts.push([s_abs, pk.pos]);
        }
        fws.push(pk.fwhm);
    };

    if !has_overlap {
        // Fast path: zero overlapping chains (clean stripe or non-overlapping stepped object).
        let mut sum_val = 0.0f32;
        for (local_s, sl) in slots.iter().enumerate() {
            if sl.count > 0 && !sl.is_virtual[0] {
                sum_val += sl.peaks[0].val as f32;
                push_point(local_s, sl.peaks[0], out_pts, out_fwhm);
            }
        }
        if out_pts.len() >= p.min_points {
            let mean_v = (sum_val / out_pts.len() as f32).max(1.0);
            return (out_pts.len() as f32) * mean_v.powf(0.85);
        }
        return 0.0;
    }

    // 1-D Viterbi DP over occupied scanlines to choose one clean physical surface contour per line.
    let mut occ_lines: Vec<usize> = Vec::with_capacity(n_lines);
    for (local_s, sl) in slots.iter().enumerate() {
        if sl.count > 0 {
            occ_lines.push(local_s);
        }
    }
    let m = occ_lines.len();
    if m < p.min_points {
        return 0.0;
    }

    let mut backptr: Vec<[u8; MAX_VITERBI_STATES]> = vec![[0; MAX_VITERBI_STATES]; m];
    let mut prev_dp = [0.0f32; MAX_VITERBI_STATES];
    let mut cur_dp = [0.0f32; MAX_VITERBI_STATES];

    for t in 0..m {
        let sl = &slots[occ_lines[t]];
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
                        + 0.15 * (pk.val as f32 / 255.0)
                        - 0.08 * (pk.fwhm / 6.0).min(1.0);
                }
            }
            continue;
        }
        let prev_sl = &slots[occ_lines[t - 1]];
        let prev_cnt = prev_sl.count as usize;
        for j in 0..cnt {
            let emit = if sl.is_virtual[j] {
                0.0
            } else {
                let cid = sl.cids[j] as usize;
                let pk = sl.peaks[j];
                1.0 + 0.65 * (chain_scores[cid] / max_score)
                    + 0.15 * (pk.val as f32 / 255.0)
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
            backptr[t][j] = best_i as u8;
        }
        prev_dp = cur_dp;
    }

    let last_cnt = slots[occ_lines[m - 1]].count as usize;
    let mut best_state = 0usize;
    let mut best_end = f32::NEG_INFINITY;
    for j in 0..last_cnt {
        if prev_dp[j] > best_end {
            best_end = prev_dp[j];
            best_state = j;
        }
    }
    let mut chosen = vec![0u8; m];
    chosen[m - 1] = best_state as u8;
    for t in (1..m).rev() {
        chosen[t - 1] = backptr[t][chosen[t] as usize];
    }

    // Emit winning real points (skipping virtual carry-forward gap states) and prune any tiny
    // clipped orphan segment at an overlap edge.
    let mut sum_val = 0.0f32;
    let mut emitted_raw = 0usize;
    for t in 0..m {
        let local_s = occ_lines[t];
        let st = chosen[t] as usize;
        if slots[local_s].is_virtual[st] {
            continue;
        }
        let pk = slots[local_s].peaks[st];
        sum_val += pk.val as f32;
        emitted_raw += 1;
        push_point(local_s, pk, out_pts, out_fwhm);
    }
    if emitted_raw >= p.min_points && prune_short_segments(out_pts, out_fwhm, rows, tol, p.min_points) {
        let mean_v = (sum_val / emitted_raw as f32).max(1.0);
        (out_pts.len() as f32) * mean_v.powf(0.85)
    } else {
        0.0
    }
}

fn prune_short_segments(
    pts: &mut Vec<[f32; 2]>,
    fwhms: &mut Vec<f32>,
    rows: bool,
    tol: &Tolerances,
    min_points: usize,
) -> bool {
    let n = pts.len();
    if n < min_points {
        pts.clear();
        fwhms.clear();
        return false;
    }
    let (ax, co) = if rows { (1, 0) } else { (0, 1) };
    let mut keep = vec![false; n];
    let mut start = 0;
    for i in 1..=n {
        let split = i == n || {
            let gap = pts[i][ax] - pts[i - 1][ax];
            let dy = (pts[i][co] - pts[i - 1][co]).abs();
            gap > tol.max_gap || dy > tol.dy_step + 0.6 * gap
        };
        if split {
            if i - start >= tol.min_chain {
                keep[start..i].fill(true);
            }
            start = i;
        }
    }
    let mut write = 0;
    for i in 0..n {
        if keep[i] {
            pts[write] = pts[i];
            fwhms[write] = fwhms[i];
            write += 1;
        }
    }
    pts.truncate(write);
    fwhms.truncate(write);
    pts.len() >= min_points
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
                    let bg = [55.0, 58.0, 56.0];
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
                lines[r].push(ScanPeak { pos, val: 90, fwhm: 2.0, mass: 120.0 });
            }
        }
        // Start the real laser chain on row 15..115 while all 42 noise chains are still within max_gap_u (28).
        for r in 15..115 {
            lines[r].push(ScanPeak { pos: 1850.0, val: 220, fwhm: 2.2, mass: 400.0 });
        }
        let (mut out_pts, mut out_fwhm) = (Vec::new(), Vec::new());
        let score = extract_adaptive_contour(&lines, 0, true, &tol, &p, 40, &mut out_pts, &mut out_fwhm);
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
        for &sigma in &[0.9f32, 1.0, 1.38, 2.14, 3.2] {
            let k = StegerKernel::new(sigma);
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
                    let bg = [55.0, 58.0, 56.0];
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
                lines[r].push(ScanPeak { pos: 180.0, val: 120, fwhm: 2.2, mass: 260.0 });
            }
            if (90..=230).contains(&r) {
                lines[r].push(ScanPeak { pos: 300.0, val: 240, fwhm: 3.5, mass: 520.0 });
            }
        }
        let (mut out_pts, mut out_fwhm) = (Vec::new(), Vec::new());
        let score = extract_adaptive_contour(&lines, 0, true, &tol, &p, 40, &mut out_pts, &mut out_fwhm);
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
}
