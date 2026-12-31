#include "vio_state.h"
#include "ba_snapshot_io.h"
#include "flight_log.h"
#include "prescan_ba_lock_io.h"

using namespace vio_internal;

extern "C" JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSnapshotGlobalBa(JNIEnv *, jclass, jlong h) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || !st->loop_closer) return 0;
  auto snap = st->loop_closer->exportGlobalBaSnapshot(
      st->cfg.fx, st->cfg.fy, st->cfg.cx, st->cfg.cy, st->cfg.width, st->cfg.height,
      st->cfg.k1, st->cfg.k2, st->cfg.p1, st->cfg.p2,
      st->stereo_active && st->cfg.has_cam1_intrinsics,
      st->cfg.cam1_fx, st->cfg.cam1_fy, st->cfg.cam1_cx, st->cfg.cam1_cy,
      st->cfg.cam1_k1, st->cfg.cam1_k2, st->cfg.cam1_p1, st->cfg.cam1_p2);
  if (!snap) return 0;
  return reinterpret_cast<jlong>(snap.release());
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaFree(JNIEnv *, jclass, jlong snapH) {
  auto *snap = reinterpret_cast<supervins::OfflineGlobalRacoBa::Snapshot *>(snapH);
  delete snap;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeSaveGlobalBaSnapshotAndFree(
    JNIEnv *env, jclass, jlong snapH, jstring outPathJ) {
  std::unique_ptr<supervins::OfflineGlobalRacoBa::Snapshot> snap(
      reinterpret_cast<supervins::OfflineGlobalRacoBa::Snapshot *>(snapH));
  if (!snap || !outPathJ) return JNI_FALSE;
  const char *cpath = env->GetStringUTFChars(outPathJ, nullptr);
  if (!cpath || cpath[0] == '\0') {
    if (cpath) env->ReleaseStringUTFChars(outPathJ, cpath);
    return JNI_FALSE;
  }
  const std::string path(cpath);
  env->ReleaseStringUTFChars(outPathJ, cpath);

  const auto t0 = std::chrono::steady_clock::now();
  const size_t n_kfs = snap->kfs.size();
  const bool ok = supervins::ba_snapshot_io::saveSnapshot(*snap, path);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  if (ok) {
    __android_log_print(ANDROID_LOG_INFO, VTAG,
                        "Saved BA snapshot (%zu KFs) to %s in %.0f ms",
                        n_kfs, path.c_str(), ms);
    supervins::flightLog(supervins::FlightLevel::OK, "PC_OFFLOAD",
                         "Saved ba_snapshot.bin (%zu KFs, %.0f ms)", n_kfs, ms);
  } else {
    __android_log_print(ANDROID_LOG_ERROR, VTAG,
                        "Failed to save BA snapshot (%zu KFs) to %s",
                        n_kfs, path.c_str());
    supervins::flightLog(supervins::FlightLevel::FAIL, "PC_OFFLOAD",
                         "Failed to save ba_snapshot.bin (%zu KFs)", n_kfs);
  }
  return ok ? JNI_TRUE : JNI_FALSE;
}

namespace {

static supervins::OfflineGlobalRacoBa::MatchFn makeGlobalBaMatcher() {
  if (!sp_lightglue_ready()) return nullptr;
  return [](const float *kp0, const float *desc0, int n0,
            const float *kp1, const float *desc1, int n1,
            int *out_pairs, int max_pairs) -> int {
    // Single shared QNN-HTP LighterGlue (~6.7 ms/pair on Hexagon NPU).
    const int nm = sp_lightglue_wait_match_scored(
        kp0, desc0, n0, kp1, desc1, n1, 0.14f, out_pairs, nullptr, max_pairs);
    if (nm >= 0) return nm;
    return supervins::OfflineGlobalRacoBa::matchMnn64(desc0, n0, desc1, n1, out_pairs, max_pairs);
  };
}

/// Configures offline high-res 896x672 FP32 RaCo (1024-2048 kp) + ALIKED (128-D) + LightGlue+
/// onto `bopt` & `outMatchFn` for Post-Scan Global BA.
/// Falls back cleanly to legacy 64-D XFeat + LighterGlue if offline models are unavailable.
static void configureOfflineFp16Ba(
    supervins::OfflineGlobalRacoBa::Options &bopt,
    supervins::OfflineGlobalRacoBa::MatchFn &outMatchFn,
    int maxKp,
    int maxLgUpgradePairs,
    int maxLgTotalPairs,
    bool preferGpuFp32,
    int camW = supervins::OfflineRacoAlikedLg::kImgW,
    int camH = supervins::OfflineRacoAlikedLg::kImgH) {
  auto &eng = supervins::OfflineRacoAlikedLg::instance();
  if (!eng.isConfigured() || !eng.ensureLoaded(preferGpuFp32)) {
    outMatchFn = makeGlobalBaMatcher();
    return;
  }

  bopt.offline_backend_label = eng.backendSummary();
  bopt.max_lg_fallback_pairs = maxLgTotalPairs;
  bopt.max_lg_upgrade_pairs = maxLgUpgradePairs;
  bopt.lg_upgrade_inlier_thresh = 180;
  bopt.offline_extract_fn = [maxKp](
      const supervins::OfflineGlobalRacoBa::Keyframe &src,
      const supervins::OfflineGlobalRacoBa::Camera &cam,
      supervins::OfflineGlobalRacoBa::Keyframe &dst) -> bool {
    if (!src.uw_luma || src.uw_luma->empty() || src.uw_luma_w < 64 || src.uw_luma_h < 64) {
      return false;
    }
    std::vector<float> kp640, cov3, desc128;
    int nKp = 0;
    if (!supervins::OfflineRacoAlikedLg::instance().extractKeyframe(
            src.uw_luma->data(), src.uw_luma_w, src.uw_luma_h, maxKp,
            kp640, cov3, desc128, nKp) || nKp < 14) {
      return false;
    }

    dst = src;
    dst.n_kp = nKp;
    dst.desc_dim = supervins::OfflineRacoAlikedLg::kAlikedDescDim;
    dst.kp = std::move(kp640);
    dst.cov = std::move(cov3);
    dst.desc = std::move(desc128);
    dst.un.resize((size_t)nKp * 2);
    dst.in_roi.assign((size_t)nKp, 0u);
    dst.has_3d.assign((size_t)nKp, 0u);
    dst.p3d_cam.assign((size_t)nKp, Eigen::Vector3f::Zero());
    dst.laser_z_m.assign((size_t)nKp, 0.0f);
    // Full-res uw_luma and wide_luma remain attached for GPU 1920x1440 ZNCC; drop stale live patches.
    dst.patches.clear();
    dst.patch_valid.clear();
    dst.wide_patch_idx.clear();
    dst.wide_seed_uv.clear();
    dst.wide_patches.clear();

    // Scale coordinates if camera width/height differs from 640x480 canonical grid.
    const float sx = (cam.width > 0) ? (float(cam.width) / float(supervins::OfflineRacoAlikedLg::kImgW)) : 1.0f;
    const float sy = (cam.height > 0) ? (float(cam.height) / float(supervins::OfflineRacoAlikedLg::kImgH)) : 1.0f;
    const bool needScale = (std::fabs(sx - 1.0f) > 1e-4f || std::fabs(sy - 1.0f) > 1e-4f);
    if (needScale) {
      for (int i = 0; i < nKp; ++i) {
        dst.kp[i * 2 + 0] = (dst.kp[i * 2 + 0] + 0.5f) * sx - 0.5f;
        dst.kp[i * 2 + 1] = (dst.kp[i * 2 + 1] + 0.5f) * sy - 0.5f;
        dst.cov[i * 3 + 0] *= sx * sx;
        dst.cov[i * 3 + 1] *= sx * sy;
        dst.cov[i * 3 + 2] *= sy * sy;
      }
    }

    const auto kf_cam = cam.withFocusCorrection(
        src.cam0_fx_sc, src.cam0_fy_sc, src.cam0_dcx, src.cam0_dcy);
    for (int i = 0; i < nKp; ++i) {
      const Eigen::Vector2d un = kf_cam.undistort(dst.kp[i * 2 + 0], dst.kp[i * 2 + 1]);
      dst.un[i * 2 + 0] = float(un.x());
      dst.un[i * 2 + 1] = float(un.y());
    }

    // Preserve ROI flags & calibrated laser depth priors from nearest live keypoint within 4.5 px.
    if (src.n_kp > 0 && src.kp.size() >= (size_t)src.n_kp * 2) {
      const bool haveRoi = (src.in_roi.size() >= (size_t)src.n_kp);
      const bool haveLaser = (src.laser_z_m.size() >= (size_t)src.n_kp);
      if (haveRoi || haveLaser) {
        constexpr float kMaxRoiDist2 = 4.5f * 4.5f;
        constexpr float kMaxLaserDist2 = 1.8f * 1.8f;
        for (int i = 0; i < nKp; ++i) {
          const float ux = dst.kp[i * 2 + 0];
          const float uy = dst.kp[i * 2 + 1];
          float bestD2 = kMaxRoiDist2;
          int bestK = -1;
          for (int k = 0; k < src.n_kp; ++k) {
            const float dx = ux - src.kp[k * 2 + 0];
            const float dy = uy - src.kp[k * 2 + 1];
            const float d2 = dx * dx + dy * dy;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestK = k;
            }
          }
          if (bestK >= 0) {
            if (haveRoi) dst.in_roi[i] = src.in_roi[bestK];
            if (haveLaser && bestD2 <= kMaxLaserDist2) dst.laser_z_m[i] = src.laser_z_m[bestK];
          }
        }
      }
    }

    // Build L2-normalized 128-D ALIKED global descriptor for visual loop candidate discovery.
    constexpr int kD = supervins::OfflineRacoAlikedLg::kAlikedDescDim;
    dst.global_desc_vec.assign(kD, 0.0f);
    for (int i = 0; i < nKp; ++i) {
      const float *d = dst.desc.data() + (size_t)i * kD;
      for (int c = 0; c < kD; ++c) dst.global_desc_vec[c] += d[c];
    }
    double gn2 = 0.0;
    for (int c = 0; c < kD; ++c) gn2 += double(dst.global_desc_vec[c]) * double(dst.global_desc_vec[c]);
    if (std::isfinite(gn2) && gn2 > 1e-12) {
      const float inv = float(1.0 / std::sqrt(gn2));
      for (int c = 0; c < kD; ++c) dst.global_desc_vec[c] *= inv;
    }
    return true;
  };

  outMatchFn = [camW, camH](const float *kp0, const float *desc0, int n0,
                            const float *kp1, const float *desc1, int n1,
                            int *out_pairs, int max_pairs) -> int {
    return supervins::OfflineRacoAlikedLg::instance().matchLightGluePlus(
        kp0, desc0, n0, kp1, desc1, n1, out_pairs, max_pairs, 0.10f, camW, camH);
  };
}

static bool writeBaPointsPly(
    const char *path,
    const std::vector<supervins::OfflineGlobalRacoBa::OptPoint> &pts,
    bool requireMultiViewVisual = false) {
  if (!path || path[0] == '\0' || pts.empty()) return false;
  auto acceptPt = [&](const supervins::OfflineGlobalRacoBa::OptPoint &p) -> bool {
    if (!supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(p)) return false;
    if (requireMultiViewVisual && (p.obs_count < 3 || p.max_parallax_deg < 4.0f)) return false;
    return true;
  };
  size_t hq_count = 0;
  for (const auto &p : pts) {
    if (acceptPt(p)) ++hq_count;
  }
  const bool filter_hq = (hq_count > 0);
  const size_t n_write = filter_hq ? hq_count : pts.size();
  FILE *fp = std::fopen(path, "w");
  if (!fp) return false;
  std::fprintf(
      fp,
      "ply\nformat ascii 1.0\n"
      "comment EasyScanner Global RaCo-C 6-DoF BA 3D landmarks (meters + symmetric Sigma_3D m^2; obs>=3,>=6deg,<=1.8px)\n"
      "element vertex %zu\n"
      "property float x\nproperty float y\nproperty float z\n"
      "property uchar red\nproperty uchar green\nproperty uchar blue\n"
      "property float cov_xx\nproperty float cov_xy\nproperty float cov_xz\n"
      "property float cov_yy\nproperty float cov_yz\nproperty float cov_zz\n"
      "end_header\n",
      n_write);
  for (const auto &p : pts) {
    if (filter_hq && !acceptPt(p)) continue;
    int r = 110, g = 168, b = 254;
    if (p.has_laser_depth) {
      r = 255; g = 215; b = 0;      // Gold: laser-depth-coupled BA landmark
    } else if (p.in_roi) {
      r = 0; g = 230; b = 255;      // Cyan: on-object ROI BA landmark
    }
    const float cxx = p.has_cov3d ? p.cov3d_w[0] : 0.0f;
    const float cxy = p.has_cov3d ? p.cov3d_w[1] : 0.0f;
    const float cxz = p.has_cov3d ? p.cov3d_w[2] : 0.0f;
    const float cyy = p.has_cov3d ? p.cov3d_w[3] : 0.0f;
    const float cyz = p.has_cov3d ? p.cov3d_w[4] : 0.0f;
    const float czz = p.has_cov3d ? p.cov3d_w[5] : 0.0f;
    std::fprintf(fp, "%.6f %.6f %.6f %d %d %d %.7g %.7g %.7g %.7g %.7g %.7g\n",
                 p.p_w.x(), p.p_w.y(), p.p_w.z(), r, g, b,
                 cxx, cxy, cxz, cyy, cyz, czz);
  }
  std::fclose(fp);
  return true;
}

}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeConfigureOfflineFp16Models(
    JNIEnv *env, jclass,
    jstring libDirJ, jstring racoPathJ, jstring alikedPathJ, jstring lgPathJ, jstring xfeatDescPathJ) {
  auto toStr = [&](jstring js) -> std::string {
    if (!js) return {};
    const char *p = env->GetStringUTFChars(js, nullptr);
    std::string s = p ? std::string(p) : std::string();
    if (p) env->ReleaseStringUTFChars(js, p);
    return s;
  };
  supervins::OfflineRacoAlikedLg::instance().configure(
      toStr(libDirJ), toStr(racoPathJ), toStr(alikedPathJ), toStr(lgPathJ), toStr(xfeatDescPathJ));
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeOfflineFp16Benchmark(JNIEnv *env, jclass) {
  const std::string rep = supervins::OfflineRacoAlikedLg::instance().runSelfTestBenchmark();
  return env->NewStringUTF(rep.c_str());
}

static jdoubleArray solveGlobalBaAndFreeImpl(
    JNIEnv *env, jlong snapH, jobjectArray outMeta2J, jstring outPlyPathJ,
    jstring sessionDirJ = nullptr, jdouble wideToVioTdShiftSec = 0.0,
    jboolean preferCnnLaser = JNI_TRUE,
    jboolean preserveVisualScaleForLaser = JNI_FALSE) {
  std::unique_ptr<supervins::OfflineGlobalRacoBa::Snapshot> snap(
      reinterpret_cast<supervins::OfflineGlobalRacoBa::Snapshot *>(snapH));
  if (!snap) return nullptr;

  supervins::OfflineGlobalRacoBa::Options bopt;
  // Unlimited KFs, pairs, and 3D landmarks: never subsample or drop tight/20-min scan keyframes.
  bopt.max_kfs = 0;
  bopt.max_pairs = 0;
  bopt.pass1_iters = 24;
  bopt.pass2_iters = 32;
  bopt.max_points = 0;
  bopt.max_ba_points = 0;
  bopt.max_wide_ba_points = 0;
  bopt.use_hybrid_cpu_gpu_matcher = true;
  const int nSnapKfs = static_cast<int>(snap->kfs.size());
  supervins::flightLog(supervins::FlightLevel::ACT, "POST_BA",
                       "Global BA started: kfs=%d cnn=%d preserveScale=%d",
                       nSnapKfs, preferCnnLaser == JNI_TRUE ? 1 : 0,
                       preserveVisualScaleForLaser == JNI_TRUE ? 1 : 0);
  supervins::flightSetStatus("POST_BA", supervins::SubsysState::INIT,
                             "Solving Global BA (%d KFs)...", nSnapKfs);
  bopt.max_lg_fallback_pairs = std::max(300, nSnapKfs / 2);
  bopt.enable_full_img_zncc_completion = true;
  bopt.include_wide_points_in_output = true;
  // Post-Scan Global BA runs at full 896x672 FP32 + Full-Scan Laser Depth: use Pre-Scan BA Lock
  // poses as a high-quality initial guess rather than hard-pinning them to lower-res visual-only poses.
  bopt.unfreeze_prescan_anchors = true;
  bopt.preserve_visual_scale_for_laser = (preserveVisualScaleForLaser == JNI_TRUE);
  supervins::OfflineGlobalRacoBa::MatchFn matchFn;
  // Post-scan Global BA runs after live VIO pauses: full 896x672 FP32 compute on Adreno GPU
  // (`QNN-GPU-FP32`) with LightGlue+ rescue budget scaled linearly to full keyframe count.
  const int lgUpgradeBudget = std::max(500, nSnapKfs);
  const int lgTotalBudget = std::max(640, (nSnapKfs * 3) / 2);
  configureOfflineFp16Ba(bopt, matchFn, /*maxKp=*/1536,
                         /*maxLgUpgradePairs=*/lgUpgradeBudget,
                         /*maxLgTotalPairs=*/lgTotalBudget,
                         /*preferGpuFp32=*/true, snap->cam.width, snap->cam.height);

  // Upgrade #1: Full-Scan 1:1 640x480 foreground-clustered laser depth coupling onto ALL ZNCC-refined
  // & newly completed UW observations after Pass-1 visual BA + UW ZNCC completion.
  std::shared_ptr<std::vector<supervins::LaserPostBaRefiner::SessionLaserFrame>> session_las_frames;
  if (sessionDirJ) {
    const char *sdir = env->GetStringUTFChars(sessionDirJ, nullptr);
    if (sdir && sdir[0] != '\0') {
      auto loaded = supervins::LaserPostBaRefiner::loadSessionLaserFrames(
          std::string(sdir), static_cast<double>(wideToVioTdShiftSec),
          preferCnnLaser == JNI_TRUE, &snap->live_drift_log);
      bopt.laser_frames_loaded = static_cast<int>(loaded.size());
      if (loaded.size() >= 10) {
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "Post-Scan BA Upgrade #1: loaded %zu laser frames from %s (cnn=%d) for full-scan 640x480 depth tagging",
            loaded.size(), sdir, preferCnnLaser == JNI_TRUE ? 1 : 0);
        session_las_frames = std::make_shared<std::vector<supervins::LaserPostBaRefiner::SessionLaserFrame>>(
            std::move(loaded));
        bopt.use_laser_depth = true;
        bopt.laser_depth_sigma_min_m = 0.0015;
        bopt.laser_depth_sigma_rel = 0.006;
        bopt.post_pass1_laser_depth_fn = [session_las_frames](
            const std::vector<const supervins::OfflineGlobalRacoBa::Keyframe *> &kfs,
            const supervins::OfflineGlobalRacoBa::Camera &cam,
            const std::vector<std::vector<float>> &work_un,
            const std::vector<Eigen::Matrix3d> &R_cw_p1,
            const std::vector<Eigen::Vector3d> &t_cw_p1,
            std::vector<std::vector<float>> &io_laser_z) {
          const auto st = supervins::LaserPostBaRefiner::tagFullScanLaserDepthsForKfs(
              kfs, cam, R_cw_p1, t_cw_p1, *session_las_frames,
              /*local_time_window_s=*/5.0,
              /*allow_fullscan_fallback=*/true,
              io_laser_z, /*req_threads=*/0, &work_un);
          __android_log_print(
              ANDROID_LOG_INFO, VTAG,
              "Post-Scan BA Upgrade #1 tagged %d/%d ZNCC+FP32 obs (local=%d, fullscan=%d, edgeRej=%d) in %.0f ms",
              st.local_tagged + st.fullscan_tagged, st.total_kp,
              st.local_tagged, st.fullscan_tagged, st.edge_rejected, st.elapsed_ms);
        };
      } else {
        __android_log_print(
            ANDROID_LOG_WARN, VTAG,
            "Post-Scan BA Upgrade #1 skipped: only %zu laser frames loaded from %s (need >= 10)",
            loaded.size(), sdir);
        supervins::flightLog(supervins::FlightLevel::WARN, "POST_BA",
                             "Laser depth tagging skipped: only %zu laser frames (need >=10)",
                             loaded.size());
      }
    }
    if (sdir) env->ReleaseStringUTFChars(sessionDirJ, sdir);
  }

  const auto res = supervins::OfflineGlobalRacoBa::solve(*snap, matchFn, bopt);
  // Release HTP FP16 delegates immediately after post-scan BA (compiled binaries stay cached on disk).
  supervins::OfflineRacoAlikedLg::instance().release();
  if (outMeta2J) {
    const jsize len = env->GetArrayLength(outMeta2J);
    if (len >= 1) {
      jstring jJson = env->NewStringUTF(res.json_report.c_str());
      if (jJson) {
        env->SetObjectArrayElement(outMeta2J, 0, jJson);
        env->DeleteLocalRef(jJson);
      }
    }
    if (len >= 2) {
      jstring jSum = env->NewStringUTF(res.summary.c_str());
      if (jSum) {
        env->SetObjectArrayElement(outMeta2J, 1, jSum);
        env->DeleteLocalRef(jSum);
      }
    }
  }
  if (!res.accepted || res.deltas_6dof.size() < 16) {
    const char *why = !res.summary.empty()
        ? res.summary.c_str()
        : (!res.reject_reason.empty() ? res.reject_reason.c_str() : "unknown");
    supervins::flightSetStatus("POST_BA", supervins::SubsysState::FAIL,
                               "Global BA rejected/failed (%s)", why);
    supervins::flightLog(supervins::FlightLevel::FAIL, "POST_BA",
                         "Global BA FAILED/rejected: %s", why);
    return nullptr;
  }
  supervins::flightSetStatus("POST_BA", supervins::SubsysState::OK,
                             "Accepted (%s)", res.summary.c_str());
  supervins::flightLog(supervins::FlightLevel::OK, "POST_BA",
                       "Global BA completed: %s", res.summary.c_str());
  if (outPlyPathJ && !res.opt_points.empty()) {
    const char *cpath = env->GetStringUTFChars(outPlyPathJ, nullptr);
    if (cpath) {
      writeBaPointsPly(cpath, res.opt_points, /*requireMultiViewVisual=*/preserveVisualScaleForLaser == JNI_TRUE);
      env->ReleaseStringUTFChars(outPlyPathJ, cpath);
    }
  }
  jdoubleArray arr = env->NewDoubleArray((jsize)res.deltas_6dof.size());
  if (!arr) return nullptr;
  env->SetDoubleArrayRegion(arr, 0, (jsize)res.deltas_6dof.size(), res.deltas_6dof.data());
  return arr;
}

static jdoubleArray solveGlobalBaFastAndFreeImpl(
    JNIEnv *env, jlong snapH, jobjectArray outMeta2J, jobjectArray outPointsHolder1J) {
  std::unique_ptr<supervins::OfflineGlobalRacoBa::Snapshot> snap(
      reinterpret_cast<supervins::OfflineGlobalRacoBa::Snapshot *>(snapH));
  if (!snap || snap->kfs.size() < 6) return nullptr;

  // Fast on-phone 6-DoF visual BA using already-extracted live RaCo + 64-D XFeat + 15x15 UW patches
  // (zero HTP LighterGlue lock, zero slow 1920x1440 CPU Wide patch BA, zero full-image ZNCC flood).
  // Pure Stereo-UW visual scale (use_laser_depth = false, tight +/-6% scale guard).
  // Normal 15-25s sweeps produce 45-90 KFs (zero thinning); capping at 120 KFs / 700 pairs prevents
  // accidental multi-minute idle sweeps (e.g. 490 KFs) from stalling mobile CPU for >100 s.
  // For full unbounded FP32 RaCo+ALIKED+LightGlue+ + Wide BA on all KFs, use "Solve on PC (CUDA)".
  supervins::OfflineGlobalRacoBa::Options bopt;
  bopt.max_kfs = 120;
  bopt.max_pairs = 700;
  bopt.pass1_iters = 12;
  bopt.pass2_iters = 14;
  bopt.max_points = 0;
  bopt.max_ba_points = 0;
  bopt.max_wide_ba_points = 0;
  bopt.use_hybrid_cpu_gpu_matcher = true;
  bopt.max_lg_fallback_pairs = 0;
  bopt.enable_full_img_zncc_completion = false;
  bopt.use_patch_refine = true;
  bopt.use_wide_patch_ba = false;
  bopt.include_wide_points_in_output = false;
  bopt.use_laser_depth = false;
  bopt.min_scale_ratio = 0.94;
  bopt.max_scale_ratio = 1.06;
  // VioLaserPlaneRefiner projects BA 3D points into BA camera frames (R_i * P_w + t_i), which is
  // strictly invariant to global world-frame tilt; allow handheld VIO init gravity corrections
  // (e.g. 5-10 deg during fresh refit start) instead of discarding converged <1 px stereo BA solves.
  bopt.max_grav_delta_deg = 15.0;
  supervins::OfflineGlobalRacoBa::MatchFn matchFn;
  const auto res = supervins::OfflineGlobalRacoBa::solve(*snap, matchFn, bopt);

  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "Live Orbit Fast 6-DoF BA: ok=%d kfs=%d/%d pts=%d (opt=%zu) rms=%.2f->%.2fpx shift=%.1fmm %.0fms (%s)",
      res.accepted ? 1 : 0, res.kfs_used, res.kfs_total, res.points_final, res.opt_points.size(),
      res.init_rms_px, res.final_rms_px, res.max_shift_mm, res.total_ms,
      res.reject_reason.c_str());

  if (outMeta2J) {
    const jsize len = env->GetArrayLength(outMeta2J);
    if (len >= 1) {
      jstring jJson = env->NewStringUTF(res.json_report.c_str());
      if (jJson) { env->SetObjectArrayElement(outMeta2J, 0, jJson); env->DeleteLocalRef(jJson); }
    }
    if (len >= 2) {
      jstring jSum = env->NewStringUTF(res.summary.c_str());
      if (jSum) { env->SetObjectArrayElement(outMeta2J, 1, jSum); env->DeleteLocalRef(jSum); }
    }
  }
  if (!res.accepted || res.deltas_6dof.size() < 16) {
    const char *why = !res.summary.empty()
        ? res.summary.c_str()
        : (!res.reject_reason.empty() ? res.reject_reason.c_str() : "unknown");
    supervins::flightSetStatus("POST_BA", supervins::SubsysState::FAIL,
                               "Global BA rejected/failed (%s)", why);
    supervins::flightLog(supervins::FlightLevel::FAIL, "POST_BA",
                         "Global BA FAILED/rejected: %s", why);
    return nullptr;
  }
  supervins::flightSetStatus("POST_BA", supervins::SubsysState::OK,
                             "Accepted (%s)", res.summary.c_str());
  supervins::flightLog(supervins::FlightLevel::OK, "POST_BA",
                       "Global BA completed: %s", res.summary.c_str());
  if (outPointsHolder1J && env->GetArrayLength(outPointsHolder1J) >= 1 && !res.opt_points.empty()) {
    std::vector<const supervins::OfflineGlobalRacoBa::OptPoint *> picked;
    picked.reserve(res.opt_points.size());
    for (const auto &p : res.opt_points) {
      if (supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(p) && p.p_w.allFinite()) {
        picked.push_back(&p);
      }
    }
    if (picked.size() < 40) {
      picked.clear();
      for (const auto &p : res.opt_points) {
        if (p.p_w.allFinite() && p.obs_count >= 3 && p.max_parallax_deg >= 3.5f &&
            std::isfinite(p.rms_reproj_px) && p.rms_reproj_px >= 0.0f && p.rms_reproj_px <= 2.4f) {
          picked.push_back(&p);
        }
      }
    }
    const size_t maxExport = 8000;
    const size_t nOut = std::min(picked.size(), maxExport);
    if (nOut >= 20) {
      const bool wantCov = (env->GetArrayLength(outPointsHolder1J) >= 2);
      std::vector<jfloat> xyz(nOut * 3);
      std::vector<jfloat> cov6(wantCov ? nOut * 6 : 0, 0.0f);
      for (size_t i = 0; i < nOut; ++i) {
        const size_t idx = (nOut == picked.size()) ? i : ((i * picked.size()) / nOut);
        const auto *op = picked[idx];
        const auto &pw = op->p_w;
        xyz[i * 3] = static_cast<jfloat>(pw.x());
        xyz[i * 3 + 1] = static_cast<jfloat>(pw.y());
        xyz[i * 3 + 2] = static_cast<jfloat>(pw.z());
        if (wantCov && op->has_cov3d) {
          for (int c = 0; c < 6; ++c) cov6[i * 6 + c] = static_cast<jfloat>(op->cov3d_w[c]);
        }
      }
      jfloatArray jPts = env->NewFloatArray(static_cast<jsize>(xyz.size()));
      if (jPts) {
        env->SetFloatArrayRegion(jPts, 0, static_cast<jsize>(xyz.size()), xyz.data());
        env->SetObjectArrayElement(outPointsHolder1J, 0, jPts);
        env->DeleteLocalRef(jPts);
      }
      if (wantCov) {
        jfloatArray jCov = env->NewFloatArray(static_cast<jsize>(cov6.size()));
        if (jCov) {
          env->SetFloatArrayRegion(jCov, 0, static_cast<jsize>(cov6.size()), cov6.data());
          env->SetObjectArrayElement(outPointsHolder1J, 1, jCov);
          env->DeleteLocalRef(jCov);
        }
      }
    }
  }
  jdoubleArray arr = env->NewDoubleArray((jsize)res.deltas_6dof.size());
  if (!arr) return nullptr;
  env->SetDoubleArrayRegion(arr, 0, (jsize)res.deltas_6dof.size(), res.deltas_6dof.data());
  return arr;
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveFastAndFree(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J) {
  return solveGlobalBaFastAndFreeImpl(env, snapH, outMeta2J, nullptr);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveFastWithPointsAndFree(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J, jobjectArray outPointsHolder1J) {
  return solveGlobalBaFastAndFreeImpl(env, snapH, outMeta2J, outPointsHolder1J);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveAndFree(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J) {
  return solveGlobalBaAndFreeImpl(env, snapH, outMeta2J, nullptr, nullptr, 0.0);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveAndFreeWithPly(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J, jstring outPlyPathJ) {
  return solveGlobalBaAndFreeImpl(env, snapH, outMeta2J, outPlyPathJ, nullptr, 0.0);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeGlobalBaSolveAndFreeWithLaser(
    JNIEnv *env, jclass, jlong snapH, jobjectArray outMeta2J, jstring outPlyPathJ,
    jstring sessionDirJ, jdouble wideToVioTdShiftSec, jboolean preferCnnLaser,
    jboolean preserveVisualScaleForLaser) {
  return solveGlobalBaAndFreeImpl(env, snapH, outMeta2J, outPlyPathJ, sessionDirJ,
                                  wideToVioTdShiftSec, preferCnnLaser,
                                  preserveVisualScaleForLaser);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRefineLaserCrossSweepP2Pl(
    JNIEnv *env, jclass, jstring sessionDirJ, jboolean preferCnnLaser,
    jdouble wideToVioTdShiftSec, jdoubleArray overridePlane4J, jobjectArray outMeta2J) {
  if (!sessionDirJ) return nullptr;
  const char *sdir = env->GetStringUTFChars(sessionDirJ, nullptr);
  if (!sdir || sdir[0] == '\0') {
    if (sdir) env->ReleaseStringUTFChars(sessionDirJ, sdir);
    return nullptr;
  }
  const std::string dir_str(sdir);
  env->ReleaseStringUTFChars(sessionDirJ, sdir);

  double plane_buf[4] = {0.0, 0.0, 0.0, 0.0};
  const double *plane_ptr = nullptr;
  if (overridePlane4J && env->GetArrayLength(overridePlane4J) >= 4) {
    env->GetDoubleArrayRegion(overridePlane4J, 0, 4, plane_buf);
    plane_ptr = plane_buf;
  }

  // Load already BA-polished frames.csv + laser_cnn/laser stripes (optional in-memory reprojection
  // onto Post-BA 3-DoF refined plane; no live_drift_log inversion).
  // Keep joint plane refinement disabled on this legacy JNI entrypoint because its caller only
  // consumes 6-DoF trajectory deltas (PC worker `pc_run_laser_p2pl_v2` consumes refined_plane_4).
  const auto frames = supervins::LaserPostBaRefiner::loadSessionLaserFrames(
      dir_str, static_cast<double>(wideToVioTdShiftSec),
      preferCnnLaser == JNI_TRUE, nullptr, plane_ptr);
  supervins::LaserPostBaRefiner::P2PlRunOptions p2_opts;
  p2_opts.enable_joint_plane = false;
  p2_opts.init_plane_4 = plane_ptr;
  const auto res = supervins::LaserPostBaRefiner::runTwoStageCrossSweepP2Pl(frames, p2_opts);
  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "Post-Scan BA Upgrade #2: %s", res.summary.c_str());

  if (outMeta2J) {
    const jsize len = env->GetArrayLength(outMeta2J);
    if (len >= 1) {
      jstring jJson = env->NewStringUTF(res.json_report.c_str());
      if (jJson) { env->SetObjectArrayElement(outMeta2J, 0, jJson); env->DeleteLocalRef(jJson); }
    }
    if (len >= 2) {
      jstring jSum = env->NewStringUTF(res.summary.c_str());
      if (jSum) { env->SetObjectArrayElement(outMeta2J, 1, jSum); env->DeleteLocalRef(jSum); }
    }
  }
  if (!res.accepted || res.deltas_6dof.size() < 16) {
    supervins::flightSetStatus("POST_P2PL", supervins::SubsysState::FAIL,
                               "Laser P2Pl rejected/failed (%s)", res.summary.c_str());
    supervins::flightLog(supervins::FlightLevel::FAIL, "POST_P2PL",
                         "Laser P2Pl FAILED/rejected: %s", res.summary.c_str());
    return nullptr;
  }
  supervins::flightSetStatus("POST_P2PL", supervins::SubsysState::OK,
                             "Accepted (%s)", res.summary.c_str());
  supervins::flightLog(supervins::FlightLevel::OK, "POST_P2PL",
                       "Laser P2Pl completed: %s", res.summary.c_str());
  jdoubleArray arr = env->NewDoubleArray((jsize)res.deltas_6dof.size());
  if (!arr) return nullptr;
  env->SetDoubleArrayRegion(arr, 0, (jsize)res.deltas_6dof.size(), res.deltas_6dof.data());
  return arr;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioLockPreScanBa(
    JNIEnv *env, jclass, jlong h, jobjectArray outMeta2J, jintArray outCounts2J) {
  auto writeMeta = [&](const std::string &json, const std::string &summary) {
    if (!outMeta2J) return;
    const jsize len = env->GetArrayLength(outMeta2J);
    if (len >= 1) {
      jstring jJson = env->NewStringUTF(json.c_str());
      if (jJson) { env->SetObjectArrayElement(outMeta2J, 0, jJson); env->DeleteLocalRef(jJson); }
    }
    if (len >= 2) {
      jstring jSum = env->NewStringUTF(summary.c_str());
      if (jSum) { env->SetObjectArrayElement(outMeta2J, 1, jSum); env->DeleteLocalRef(jSum); }
    }
  };
  auto writeCounts = [&](int kfs, int pts) {
    if (!outCounts2J || env->GetArrayLength(outCounts2J) < 2) return;
    jint buf[2] = {static_cast<jint>(kfs), static_cast<jint>(pts)};
    env->SetIntArrayRegion(outCounts2J, 0, 2, buf);
  };
  writeCounts(0, 0);

  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !st->loop_closer) {
    writeMeta("{\"accepted\":false,\"reason\":\"vio_not_ready\"}", "vio_not_ready");
    return 0;
  }

  const uint32_t epoch_before = st->reboot_epoch_.load(std::memory_order_acquire);
  const uint64_t loop_gen_before = st->loop_closer->resetGen();
  auto snap = st->loop_closer->exportGlobalBaSnapshot(
      st->cfg.fx, st->cfg.fy, st->cfg.cx, st->cfg.cy, st->cfg.width, st->cfg.height,
      st->cfg.k1, st->cfg.k2, st->cfg.p1, st->cfg.p2,
      st->stereo_active && st->cfg.has_cam1_intrinsics,
      st->cfg.cam1_fx, st->cfg.cam1_fy, st->cfg.cam1_cx, st->cfg.cam1_cy,
      st->cfg.cam1_k1, st->cfg.cam1_k2, st->cfg.cam1_p1, st->cfg.cam1_p2);
  if (!snap || snap->kfs.size() < 6) {
    writeMeta("{\"accepted\":false,\"reason\":\"too_few_keyframes\"}",
              "need at least 6 keyframes");
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "Pre-Scan BA Lock skipped: fewer than 6 keyframes (%zu)",
                         snap ? snap->kfs.size() : 0u);
    return 0;
  }

  // Count calibrated millimeter laser-depth observations attached to live pre-scan keyframes.
  // When the user swept the laser across the ground/scene before locking (with a calibrated plane),
  // enable laser-depth residuals automatically so the locked 6-DoF scaffold has true millimeter
  // scale (and allow up to +-12% scale correction on drifted stereo VIO). Without enough laser
  // observations (e.g. laser-OFF photo pre-scan), stay pure stereo visual BA.
  int laser_tagged_pts = 0;
  int laser_tagged_kfs = 0;
  for (const auto& kf : snap->kfs) {
    int kf_cnt = 0;
    for (float lz : kf.laser_z_m) {
      if (std::isfinite(lz) && lz >= 0.06f && lz <= 2.50f) {
        kf_cnt++;
      }
    }
    if (kf_cnt > 0) {
      laser_tagged_pts += kf_cnt;
      laser_tagged_kfs++;
    }
  }
  const bool use_laser_metric = (laser_tagged_pts >= 20 && laser_tagged_kfs >= 2);

  // Fast on-phone 6-DoF visual BA on live pre-scan keyframes (~2-3 s, zero HTP LighterGlue lock,
  // zero slow mobile CPU Wide-patch BA) so live VIO stays responsive while pre-scan KFs lock.
  supervins::OfflineGlobalRacoBa::Options bopt;
  bopt.max_kfs = 120;
  bopt.max_pairs = 700;
  bopt.pass1_iters = 12;
  bopt.pass2_iters = 14;
  bopt.max_points = 0;
  bopt.max_ba_points = 0;
  bopt.max_wide_ba_points = 0;
  bopt.use_hybrid_cpu_gpu_matcher = true;
  bopt.max_lg_fallback_pairs = 0;
  bopt.enable_full_img_zncc_completion = false;
  bopt.use_patch_refine = true;
  bopt.use_wide_patch_ba = false;
  bopt.include_wide_points_in_output = false;
  bopt.use_laser_depth = use_laser_metric;
  if (use_laser_metric) {
    bopt.laser_depth_sigma_min_m = 0.005;
    bopt.laser_depth_sigma_rel = 0.015;
    bopt.min_scale_ratio = 0.88;
    bopt.max_scale_ratio = 1.12;
  } else {
    bopt.min_scale_ratio = 0.92;
    bopt.max_scale_ratio = 1.08;
  }
  // Keep Pre-Scan BA scaffold tightly leveled to IMU gravity (~0.29 deg prior) so
  // post-lock 6-DoF loop closures match live Stereo+IMU gravity with < 0.4 deg tilt.
  bopt.grav_sigma_rad = 0.005;
  bopt.max_grav_delta_deg = 6.0;
  supervins::OfflineGlobalRacoBa::MatchFn matchFn;
  const auto res = supervins::OfflineGlobalRacoBa::solve(*snap, matchFn, bopt);

  __android_log_print(
      ANDROID_LOG_INFO, VTAG,
      "Pre-Scan 6-DoF BA Lock (%s, laserPts=%d/%dKFs): ok=%d kfs=%d/%d loops=%d pts=%d rms=%.2f->%.2fpx scale=%.4f shift=%.1fmm rot=%.2fdeg %.0fms (%s)",
      use_laser_metric ? "laser-metric" : "stereo-visual",
      laser_tagged_pts, laser_tagged_kfs,
      res.accepted ? 1 : 0, res.kfs_used, res.kfs_total, res.loop_pairs_verified,
      res.points_final, res.init_rms_px, res.final_rms_px, res.scale_ratio,
      res.max_shift_mm, res.max_rot_deg, res.total_ms, res.reject_reason.c_str());

  const std::string fail_summary = !res.summary.empty()
      ? res.summary
      : (!res.reject_reason.empty() ? res.reject_reason : "unknown");
  writeMeta(res.json_report, res.accepted ? res.summary : fail_summary);

  if (!res.accepted || res.selected_indices.size() < 6) {
    supervins::flightSetStatus("PRESCAN_BA", supervins::SubsysState::FAIL,
                               "Pre-Scan BA rejected (%s)", fail_summary.c_str());
    supervins::flightLog(supervins::FlightLevel::FAIL, "PRESCAN_BA",
                         "Pre-Scan BA Lock FAILED: %s (kfs=%d/%d rms=%.2f->%.2fpx scale=%.3f)",
                         fail_summary.c_str(), res.kfs_used, res.kfs_total,
                         res.init_rms_px, res.final_rms_px, res.scale_ratio);
    return 0;
  }

  if (st->shutting_down.load(std::memory_order_acquire) ||
      st->reboot_epoch_.load(std::memory_order_acquire) != epoch_before) {
    writeMeta("{\"accepted\":false,\"reason\":\"vio_rebooted\"}", "VIO restarted during BA");
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "Pre-Scan BA Lock aborted: VIO restarted during solve");
    return 0;
  }

  const int locked_kfs = st->loop_closer->applyPreScanBaLock(
      res.selected_indices, res.opt_R_WC, res.opt_p_CinW, res.opt_points, loop_gen_before);
  if (locked_kfs <= 0) {
    writeMeta("{\"accepted\":false,\"reason\":\"loop_map_reset\"}",
              "loop map was cleared during BA");
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "Pre-Scan BA Lock aborted: loop map reset raced with lock");
    return 0;
  }

  const int locked_pts = st->loop_closer->lockedAnchorPointCount();
  writeCounts(locked_kfs, locked_pts);
  const char* ba_mode = use_laser_metric ? "laser-metric" : "stereo";
  supervins::flightSetStatus("PRESCAN_BA", supervins::SubsysState::OK,
                             "Locked %d KFs · %d pts (%s, %.2f->%.2fpx)",
                             locked_kfs, locked_pts, ba_mode, res.init_rms_px, res.final_rms_px);
  supervins::flightLog(supervins::FlightLevel::OK, "PRESCAN_BA",
                       "Pre-Scan BA Locked (%s, laserPts=%d/%dKFs) %d KFs · %d BA pts in %.1fs (%.2f->%.2fpx, scale=%.4f, max %.1fmm / %.2fdeg)",
                       ba_mode, laser_tagged_pts, laser_tagged_kfs,
                       locked_kfs, locked_pts, res.total_ms * 1e-3,
                       res.init_rms_px, res.final_rms_px, res.scale_ratio,
                       res.max_shift_mm, res.max_rot_deg);
  return static_cast<jint>(locked_kfs);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioExportPreScanSnapshot(
    JNIEnv *env, jclass, jlong h, jstring outPathJ, jlongArray outGuard2J) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !st->loop_closer || !outPathJ) {
    return 0;
  }
  const uint32_t epoch_before = st->reboot_epoch_.load(std::memory_order_acquire);
  const uint64_t loop_gen_before = st->loop_closer->resetGen();
  auto snap = st->loop_closer->exportGlobalBaSnapshot(
      st->cfg.fx, st->cfg.fy, st->cfg.cx, st->cfg.cy, st->cfg.width, st->cfg.height,
      st->cfg.k1, st->cfg.k2, st->cfg.p1, st->cfg.p2,
      st->stereo_active && st->cfg.has_cam1_intrinsics,
      st->cfg.cam1_fx, st->cfg.cam1_fy, st->cfg.cam1_cx, st->cfg.cam1_cy,
      st->cfg.cam1_k1, st->cfg.cam1_k2, st->cfg.cam1_p1, st->cfg.cam1_p2);
  if (!snap || snap->kfs.size() < 6) {
    return 0;
  }

  const char *cpath = env->GetStringUTFChars(outPathJ, nullptr);
  if (!cpath || cpath[0] == '\0') {
    if (cpath) env->ReleaseStringUTFChars(outPathJ, cpath);
    return 0;
  }
  const std::string path(cpath);
  env->ReleaseStringUTFChars(outPathJ, cpath);

  const size_t n_kfs = snap->kfs.size();
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = supervins::ba_snapshot_io::saveSnapshot(*snap, path);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  if (!ok) {
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "Failed to export Pre-Scan ba_snapshot.bin (%zu KFs)", n_kfs);
    return -1;
  }
  if (outGuard2J && env->GetArrayLength(outGuard2J) >= 2) {
    jlong guard[2] = {static_cast<jlong>(epoch_before), static_cast<jlong>(loop_gen_before)};
    env->SetLongArrayRegion(outGuard2J, 0, 2, guard);
  }
  __android_log_print(ANDROID_LOG_INFO, VTAG,
                      "Exported Pre-Scan BA snapshot (%zu KFs) in %.0f ms", n_kfs, ms);
  return static_cast<jint>(n_kfs);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioApplyExternalPreScanBaLock(
    JNIEnv *env, jclass,
    jlong h,
    jbyteArray lockBlobJ,
    jlong expectedEpoch,
    jlong expectedLoopGen,
    jstring pcSummaryJ,
    jintArray outCounts2J) {
  auto writeCounts = [&](int kfs, int pts) {
    if (!outCounts2J || env->GetArrayLength(outCounts2J) < 2) return;
    jint buf[2] = {static_cast<jint>(kfs), static_cast<jint>(pts)};
    env->SetIntArrayRegion(outCounts2J, 0, 2, buf);
  };
  writeCounts(0, 0);

  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_acquire) || !st->loop_closer || !lockBlobJ) {
    return 0;
  }
  const jsize len = env->GetArrayLength(lockBlobJ);
  if (len < 20) return -1;
  std::vector<uint8_t> blob(static_cast<size_t>(len));
  env->GetByteArrayRegion(lockBlobJ, 0, len, reinterpret_cast<jbyte *>(blob.data()));
  if (env->ExceptionCheck()) return -1;

  std::vector<int> sel_idx;
  std::vector<Eigen::Matrix3d> opt_R;
  std::vector<Eigen::Vector3d> opt_p;
  std::vector<supervins::OfflineGlobalRacoBa::OptPoint> opt_pts;
  if (!supervins::prescan_ba_lock_io::deserializeLockPayload(
          blob.data(), blob.size(), sel_idx, opt_R, opt_p, opt_pts)) {
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "PC Pre-Scan BA lock blob corrupt (%d bytes)", static_cast<int>(len));
    return -2;
  }

  if (st->shutting_down.load(std::memory_order_acquire) ||
      static_cast<jlong>(st->reboot_epoch_.load(std::memory_order_acquire)) != expectedEpoch) {
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "PC Pre-Scan BA Lock aborted: VIO restarted during PC solve");
    return -3;
  }

  const int locked_kfs = st->loop_closer->applyPreScanBaLock(
      sel_idx, opt_R, opt_p, opt_pts, static_cast<uint64_t>(expectedLoopGen));
  if (locked_kfs <= 0) {
    supervins::flightLog(supervins::FlightLevel::WARN, "PRESCAN_BA",
                         "PC Pre-Scan BA Lock aborted: loop map reset raced with PC solve");
    return -4;
  }

  const int locked_pts = st->loop_closer->lockedAnchorPointCount();
  writeCounts(locked_kfs, locked_pts);
  std::string pcSum;
  if (pcSummaryJ) {
    const char *cs = env->GetStringUTFChars(pcSummaryJ, nullptr);
    if (cs) {
      pcSum = cs;
      env->ReleaseStringUTFChars(pcSummaryJ, cs);
    }
  }
  supervins::flightSetStatus("PRESCAN_BA", supervins::SubsysState::OK,
                             "PC-CUDA Locked %d KFs · %d pts", locked_kfs, locked_pts);
  supervins::flightLog(supervins::FlightLevel::OK, "PRESCAN_BA",
                       "PC-CUDA Pre-Scan BA Locked %d KFs · %d live BA pts (%s)",
                       locked_kfs, locked_pts, pcSum.empty() ? "ok" : pcSum.c_str());
  return static_cast<jint>(locked_kfs);
}
