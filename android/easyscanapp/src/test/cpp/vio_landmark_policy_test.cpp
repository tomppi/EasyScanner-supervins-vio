#include <cassert>
#include <cmath>
#include <cstdio>

#include "vio_landmark_policy.h"

int main() {
  const auto policy = supervins::VioLandmarkGatePolicy::forFocalPx(380.0);

  // 1) Calibration tier stays strictly >= 3.5 deg parallax for VioSurfaceLaserCalibrator.
  assert(policy.strict_calib.min_parallax_deg >= 3.49);
  assert(policy.strict_calib.max_rms_reproj_px <= 1.51);

  // 2) Live tier remains loose for responsiveness & 3D Scan Box background rejection,
  //    while Tier-2 saved loop stereo anchors stay capped to close scanning range (<= 0.75 m).
  assert(policy.live_mv.min_parallax_deg < 1.0);
  assert(policy.live_stereo.min_obs == 2);
  assert(policy.live_stereo.max_depth_m >= 3.0);
  assert(policy.loop_hq_mv.min_parallax_deg >= 1.75);
  assert(policy.loop_hq_stereo.min_obs >= 3);
  assert(policy.loop_hq_stereo.max_depth_m <= 0.80 && policy.loop_hq_stereo.max_depth_m >= 0.65);

  // 3) Along-ray depth convergence at 0.70 m (e.g. 15 mm refinement along Z, 0 mm lateral)
  //    MUST preserve & increment stable_solves rather than resetting to 1.
  supervins::StableLandmarkEntry sl;
  const Eigen::Vector3d cam(0.0, 0.0, 0.0);
  assert(supervins::VioLandmarkGatePolicy::updateStability(sl, Eigen::Vector3d(0.0, 0.0, 0.700), cam, 1) == 1);
  assert(supervins::VioLandmarkGatePolicy::updateStability(sl, Eigen::Vector3d(0.0, 0.0, 0.685), cam, 2) == 2);
  assert(supervins::VioLandmarkGatePolicy::updateStability(sl, Eigen::Vector3d(0.0, 0.0, 0.674), cam, 3) == 3);
  assert(sl.last_seen_frame == 3);

  // 4) Cross-ray lateral screen jump (25 mm sideways at 0.70 m >> 9.8 mm lateral tolerance)
  //    MUST reset stable_solves back to 1 (blocking moving/shimmering points).
  assert(supervins::VioLandmarkGatePolicy::updateStability(sl, Eigen::Vector3d(0.025, 0.0, 0.674), cam, 4) == 1);
  assert(std::fabs(sl.p_w_locked.x() - 0.025) < 1e-9);

  // 5) Anchor stereo qualification helper checks (close range <= 0.75 m, >= 2 stereo obs, >= 3 frames).
  assert(supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(true, 2, 3, 0.55, policy.loop_hq_stereo));
  assert(supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(true, 3, 4, 0.75, policy.loop_hq_stereo));
  assert(!supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(true, 2, 2, 0.55, policy.loop_hq_stereo));
  assert(!supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(true, 1, 3, 0.55, policy.loop_hq_stereo));
  assert(!supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(true, 2, 4, 1.20, policy.loop_hq_stereo));
  assert(!supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(false, 2, 4, 0.50, policy.loop_hq_stereo));

  // 6) Required consecutive solves: young tracks need 3 solves; deep stereo tracks (>= 5 obs) need 2.
  assert(supervins::VioLandmarkGatePolicy::requiredAnchorSolves(2, 3) == 3);
  assert(supervins::VioLandmarkGatePolicy::requiredAnchorSolves(1, 5) == 3);
  assert(supervins::VioLandmarkGatePolicy::requiredAnchorSolves(2, 5) == 2);

  std::printf("ALL vio_landmark_policy_test CHECKS PASSED!\n");
  return 0;
}
