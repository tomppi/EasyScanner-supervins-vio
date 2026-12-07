//! Live intrinsics self-calibration from the stream — port of the desktop prototype's
//! `calib_live.py`: collect diverse ChArUco views, then one
//! `cv::calibrateCamera` (USE_INTRINSIC_GUESS | ZERO_TANGENT_DIST | FIX_K3)
//! behind the same RMS and plausibility gates. The solve runs on its own
//! thread so the viewfinder keeps going.

use std::thread::JoinHandle;

use opencv::core::{self, Mat, Point2f, Point3f, Size, TermCriteria, Vector};
use opencv::prelude::*;
use opencv::calib3d;
use scan_algo::config::{BoardSpec, intrinsics_plausible};
use scan_algo::geom::Intrinsics;

use crate::board::make_board;

/// Reprojection-RMS ceiling (px) at 1920 px, scaled up for larger frames.
const MAX_RMS_PX: f64 = 2.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibState {
    Idle = 0,
    Collecting = 1,
    Solving = 2,
    Saved = 3,
    Rejected = 4,
}

pub enum Outcome {
    Solved {
        k: Intrinsics,
        rms: f64,
        camera_id: String,
        focus_diopters: Option<f64>,
    },
    Rejected {
        rms: f64,
        reason: String,
    },
}

struct View {
    corners: Vec<Point2f>,
    ids: Vec<i32>,
}

pub fn focus_matches(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.is_finite() && y.is_finite() && (x - y).abs() <= 0.05,
        (None, None) => true,
        _ => false,
    }
}

pub struct LiveCalibrator {
    pub target: usize,
    min_corners: usize,
    views: Vec<View>,
    wh: Option<(u32, u32)>,
    captured_camera_id: Option<String>,
    captured_focus_diopters: Option<Option<f64>>,
    solved_at: usize,
    generation: u64,
    job: Option<(u64, JoinHandle<Outcome>)>,
    pub last_rms: Option<f64>,
}

impl LiveCalibrator {
    pub fn new(target: usize) -> Self {
        LiveCalibrator {
            target,
            min_corners: 8,
            views: Vec::new(),
            wh: None,
            captured_camera_id: None,
            captured_focus_diopters: None,
            solved_at: 0,
            generation: 0,
            job: None,
            last_rms: None,
        }
    }

    pub fn count(&self) -> usize {
        self.views.len()
    }

    pub fn solving(&self) -> bool {
        self.job.as_ref().is_some_and(|(job_gen, _)| *job_gen == self.generation)
    }

    /// Store one detected view. Rejects too few corners and near-duplicates
    /// (same corner count, centroid moved less than ~8 px at 1920 px), so
    /// holding the board still does not flood the set. Views must share one
    /// resolution, camera id, and focus setting; a change starts the set over.
    pub fn capture(
        &mut self,
        corners: &Vector<Point2f>,
        ids: &Vector<i32>,
        wh: (u32, u32),
        camera_id: &str,
        focus_diopters: Option<f64>,
    ) -> bool {
        if self.solving() || corners.len() < self.min_corners {
            return false;
        }
        let meta_changed = self.wh != Some(wh)
            || self.captured_camera_id.as_deref() != Some(camera_id)
            || self.captured_focus_diopters.is_none_or(|f| !focus_matches(f, focus_diopters));
        if meta_changed {
            self.views.clear();
            self.solved_at = 0;
            self.wh = Some(wh);
            self.captured_camera_id = Some(camera_id.to_string());
            self.captured_focus_diopters = Some(focus_diopters);
        }
        let c: Vec<Point2f> = corners.to_vec();
        let centroid = mean(&c);
        let tol = 8.0 * (wh.0.max(wh.1) as f32 / 1920.0).max(0.25);
        let dup = self.views.iter().any(|v| {
            let m = mean(&v.corners);
            v.corners.len() == c.len() && ((m.0 - centroid.0).powi(2) + (m.1 - centroid.1).powi(2)).sqrt() < tol
        });
        if dup {
            return false;
        }
        let max_views = (self.target * 3).max(128);
        if self.views.len() >= max_views {
            self.views.remove(0);
            self.solved_at = self.solved_at.saturating_sub(1);
        }
        self.views.push(View { corners: c, ids: ids.to_vec() });
        true
    }

    pub fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.views.clear();
        self.wh = None;
        self.captured_camera_id = None;
        self.captured_focus_diopters = None;
        self.solved_at = 0;
        self.last_rms = None;
    }

    /// Start a background solve once the set reaches the target, and again
    /// every `target/12` new views after a rejected attempt.
    pub fn maybe_solve(
        &mut self,
        spec: BoardSpec,
        seed: Intrinsics,
        camera_id: &str,
        focus_diopters: Option<f64>,
    ) -> bool {
        let step = (self.target / 12).max(1);
        let Some(wh) = self.wh else { return false };
        if self.solving() || self.views.len() < self.target || self.views.len().saturating_sub(self.solved_at) < step {
            return false;
        }
        if self.captured_camera_id.as_deref() != Some(camera_id)
            || self.captured_focus_diopters.is_none_or(|f| !focus_matches(f, focus_diopters))
        {
            return false;
        }
        self.solved_at = self.views.len();
        let views: Vec<(Vec<Point2f>, Vec<i32>)> = self.views.iter().map(|v| (v.corners.clone(), v.ids.clone())).collect();
        let (min_corners, min_views) = (self.min_corners, self.target);
        let job_gen = self.generation;
        let cap_cam_id = self.captured_camera_id.clone().unwrap_or_else(|| camera_id.to_string());
        let cap_focus = self.captured_focus_diopters.unwrap_or(focus_diopters);
        let handle = std::thread::spawn(move || {
            match solve(spec, &views, wh, seed, min_corners, min_views, cap_cam_id, cap_focus) {
                Ok(o) => o,
                Err(e) => Outcome::Rejected { rms: f64::INFINITY, reason: format!("calibrateCamera failed: {e}") },
            }
        });
        self.job = Some((job_gen, handle));
        true
    }

    /// The finished background solve, if any. Discards results from superseded generations.
    pub fn poll(&mut self) -> Option<Outcome> {
        if !self.job.as_ref()?.1.is_finished() {
            return None;
        }
        let (job_gen, handle) = self.job.take()?;
        let out = handle.join().unwrap_or(Outcome::Rejected { rms: f64::INFINITY, reason: "solver panicked".into() });
        if job_gen != self.generation {
            return None;
        }
        match &out {
            Outcome::Solved { rms, .. } | Outcome::Rejected { rms, .. } => self.last_rms = rms.is_finite().then_some(*rms),
        }
        Some(out)
    }
}

fn mean(c: &[Point2f]) -> (f32, f32) {
    let n = c.len().max(1) as f32;
    (c.iter().map(|p| p.x).sum::<f32>() / n, c.iter().map(|p| p.y).sum::<f32>() / n)
}

#[allow(clippy::too_many_arguments)]
fn solve(
    spec: BoardSpec,
    views: &[(Vec<Point2f>, Vec<i32>)],
    (w, h): (u32, u32),
    seed: Intrinsics,
    min_corners: usize,
    min_views: usize,
    camera_id: String,
    focus_diopters: Option<f64>,
) -> opencv::Result<Outcome> {
    let board = make_board(&spec)?;
    let mut obj_all: Vector<Vector<Point3f>> = Vector::new();
    let mut img_all: Vector<Vector<Point2f>> = Vector::new();
    for (corners, ids) in views {
        let (mut obj, mut img) = (Vector::<Point3f>::new(), Vector::<Point2f>::new());
        board.match_image_points(&Vector::from_slice(corners), &Vector::from_slice(ids), &mut obj, &mut img)?;
        if obj.len() >= min_corners {
            obj_all.push(obj);
            img_all.push(img);
        }
    }
    if obj_all.len() < min_views {
        return Ok(Outcome::Rejected {
            rms: f64::INFINITY,
            reason: format!("only {} usable views of {min_views}", obj_all.len()),
        });
    }

    // Seed with the camera's own estimate when it is sane, else the classic
    // centred guess with f ≈ the longer side.
    let seed = seed.for_frame(w, h);
    let seed = if intrinsics_plausible(&seed) {
        seed
    } else {
        let f = w.max(h) as f64;
        Intrinsics { fx: f, fy: f, cx: w as f64 / 2.0, cy: h as f64 / 2.0, dist: [0.0; 5], width: w as f64, height: h as f64 }
    };
    let mut k = Mat::from_slice_2d(&[[seed.fx, 0.0, seed.cx], [0.0, seed.fy, seed.cy], [0.0, 0.0, 1.0]])?;
    let mut d = Mat::from_slice(&[0.0f64; 5])?.try_clone()?;
    let (mut rvecs, mut tvecs) = (Vector::<Mat>::new(), Vector::<Mat>::new());
    // never FIX_ASPECT_RATIO / FIX_PRINCIPAL_POINT (same as the server)
    let flags = calib3d::CALIB_USE_INTRINSIC_GUESS | calib3d::CALIB_ZERO_TANGENT_DIST | calib3d::CALIB_FIX_K3;
    let criteria = TermCriteria::new(core::TermCriteria_COUNT + core::TermCriteria_EPS, 30, f64::EPSILON)?;
    let rms = calib3d::calibrate_camera(
        &obj_all,
        &img_all,
        Size::new(w as i32, h as i32),
        &mut k,
        &mut d,
        &mut rvecs,
        &mut tvecs,
        flags,
        criteria,
    )?;

    let gate = MAX_RMS_PX * (w.max(h) as f64 / 1920.0).max(1.0);
    if !rms.is_finite() || rms > gate {
        return Ok(Outcome::Rejected { rms, reason: format!("rms {rms:.2} px > {gate:.2}") });
    }
    let mut dist = [0.0; 5];
    for (i, v) in dist.iter_mut().enumerate() {
        *v = *d.at::<f64>(i as i32)?;
    }
    let out = Intrinsics {
        fx: *k.at_2d::<f64>(0, 0)?,
        fy: *k.at_2d::<f64>(1, 1)?,
        cx: *k.at_2d::<f64>(0, 2)?,
        cy: *k.at_2d::<f64>(1, 2)?,
        dist,
        width: w as f64,
        height: h as f64,
    };
    if !intrinsics_plausible(&out) {
        return Ok(Outcome::Rejected {
            rms,
            reason: format!(
                "K implausible (fx {:.0} fy {:.0} cx {:.0} cy {:.0} k1 {:.3}) — more varied angles",
                out.fx, out.fy, out.cx, out.cy, out.dist[0]
            ),
        });
    }
    Ok(Outcome::Solved { k: out, rms, camera_id, focus_diopters })
}
