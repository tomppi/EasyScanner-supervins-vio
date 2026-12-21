#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-copy"
#endif

#ifndef LASER_PLANE_SOLVERS_HOST_TEST
#include <jni.h>
#endif

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace laser_plane_solvers {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

// VioLaserPlaneRefiner constants
constexpr int MIN_BA_ANCHORS = 40;
constexpr int MAX_BA_ANCHORS = 4000;
constexpr int MAX_BA_WORLD_POINTS = 16000;
constexpr float BA_STRIPE_MATCH_RAD = 0.0025f;
constexpr double BA_INITIAL_DEPTH_CORRIDOR_M = 0.12;
constexpr int MIN_POINTS_PER_FRAME = 18;
constexpr double MAX_INITIAL_PLANE_MAD_MM = 2.5;
constexpr int MAX_CLUSTERS = 4;
constexpr double MIN_CLUSTER_SEP_DEG = 25.0;
constexpr double MAX_ASSIGN_ANGLE_DEG = 22.0;
constexpr int MIN_FRAMES_PER_CLUSTER = 6;
constexpr int MAX_RAYS_PER_CLUSTER = 720;
constexpr int QUERY_RAYS_PER_CLUSTER = 180;
constexpr double MIN_BASELINE_MM = 20.0;
constexpr double MAX_BASELINE_MM = 450.0;
constexpr double MAX_TILT_DEG = 16.0;
constexpr double MAX_ROLL_DEG = 6.0;
constexpr double MAX_ACCEPTED_ERROR_MM = 22.0;
constexpr double MAX_UNVERIFIED_BASELINE_RATIO = 2.25;
constexpr double MAX_TRUSTED_VIO_MAD_MM = 4.5;
constexpr double MIN_IMPROVEMENT_MM = 2.0;
constexpr double MIN_IMPROVEMENT_FRAC = 0.14;
constexpr double ROLL_MIN_INITIAL_MAD_MM = 1.5;
constexpr double ROLL_MAX_FINAL_MAD_MM = 1.2;
constexpr double ROLL_MIN_DELTA_MINOR = 0.006;
constexpr double ROLL_MAX_DELTA_MINOR = 0.085;
constexpr double POSTBA_MAX_BASELINE_DELTA_MM = 12.0;
constexpr double POSTBA_MAX_NORMAL_ANGLE_DEG = 4.0;
constexpr double POSTBA_MAX_YAW_DEG = 4.0;
constexpr double POSTBA_MAX_ROLL_DEG = 4.0;
constexpr double LIVE_ORBIT_MAX_BASELINE_DELTA_MM = 22.0;
constexpr double LIVE_ORBIT_MAX_NORMAL_ANGLE_DEG = 9.0;
constexpr double LIVE_ORBIT_MAX_YAW_DEG = 9.0;
constexpr double LIVE_ORBIT_MAX_ROLL_DEG = 6.0;
constexpr double LIVE_ORBIT_MAX_FINAL_THICK_MM = 2.2;
constexpr double LIVE_ORBIT_MAX_FINAL_VERT_MM = 2.5;
constexpr int POSTBA_MIN_VERT_RAYS_PER_SECTOR = 12;
constexpr double POSTBA_MIN_AZIMUTH_SPAN_DEG = 60.0;
constexpr double POSTBA_MIN_WALL_NORMAL_EIG = 0.04;
constexpr double POSTBA_MIN_WALL_XY_MINOR_STD_MM = 3.5;
constexpr double POSTBA_MAX_FINAL_THICK_MM = 2.4;
constexpr double POSTBA_MAX_FINAL_VERT_MM = 2.8;
constexpr double POSTBA_MAX_FINAL_HORIZ_MM = 2.5;
constexpr double POSTBA_MIN_IMPROVEMENT_MM = 0.18;
constexpr double POSTBA_MIN_IMPROVEMENT_FRAC = 0.16;

// VioSurfaceLaserCalibrator constants
constexpr int MIN_SURFACE_INLIERS = 10;
constexpr double MIN_SURFACE_INLIER_FRAC = 0.42;
constexpr int STRONG_SURFACE_INLIERS = 28;
constexpr double STRONG_SURFACE_INLIER_FRAC = 0.22;
constexpr int SURFACE_RANSAC_ITERS = 280;
constexpr double SURFACE_INLIER_MM = 9.5;
constexpr double SURFACE_HUBER_MM = 3.0;
constexpr double SURFACE_MIN_TRI_AREA2_MM2 = 2200.0;
constexpr double MAX_SURFACE_MAD_MM = 5.0;
constexpr double MIN_SURFACE_STD_MINOR_MM = 20.0;
constexpr double MIN_SURFACE_STD_MAJOR_MM = 38.0;

constexpr int SURF_MIN_FRAMES_TO_LOCK = 6;
constexpr int SURF_MIN_POINTS_TO_LOCK = 120;
constexpr int SURF_MIN_Z_BINS_TO_LOCK = 4;
constexpr double SURF_MIN_Z_SPAN_MM = 110.0;
constexpr int SURF_RANSAC_EVAL_CAP = 1280;
constexpr int SURF_LASER_RANSAC_ITERS = 160;
constexpr double SURF_LASER_INLIER_MM = 6.0;
constexpr double SURF_LASER_HUBER_MM = 1.8;
constexpr int SURF_MIN_LASER_INLIERS = 75;
constexpr double SURF_MIN_LASER_INLIER_FRAC = 0.55;
constexpr double SURF_MAX_LOCK_MAD_MM = 3.5;
constexpr double MIN_MAJOR_AXIS_NORMAL = 0.85;

// VioOrbitLaserCalibrator constants
constexpr int ORBIT_MIN_TOTAL_FRAMES_TO_SOLVE = 20;
constexpr int ORBIT_MIN_LASER_PX = 18;

struct FrameTwist {
  bool active = false;
  bool hasDist = false;
  double skewSec = 0.0;
  double omX = 0.0, omY = 0.0, omZ = 0.0;
  double velXMps = 0.0, velYMps = 0.0, velZMps = 0.0;
  double fy = 0.0, cy = 0.0;
  int frameHeight = 0;
  double invHm1 = 1.0;
  double k1 = 0.0, k2 = 0.0, p1 = 0.0, p2 = 0.0, k3 = 0.0;

  static FrameTwist fromPacked15(const double *a) {
    FrameTwist tw;
    if (!a) return tw;
    const double skew = a[0];
    const int h = static_cast<int>(std::llround(a[9]));
    if (!std::isfinite(skew) || skew < 0.0005 || skew > 0.040 || h < 16) {
      return tw;
    }
    const double fy = a[7];
    const double cy = a[8];
    if (!std::isfinite(fy) || fy <= 10.0 || !std::isfinite(cy)) {
      return tw;
    }
    for (int i = 1; i <= 6; ++i) {
      if (!std::isfinite(a[i])) return tw;
    }
    const double ox = a[1], oy = a[2], oz = a[3];
    const double vx = a[4], vy = a[5], vz = a[6];
    const double wNorm = std::sqrt(ox * ox + oy * oy + oz * oz);
    const double vNorm = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (wNorm < 1e-4 && vNorm < 1e-4) return tw;
    const double wScale = (wNorm > 6.0) ? (6.0 / wNorm) : 1.0;
    const double vScale = (vNorm > 2.5) ? (2.5 / vNorm) : 1.0;

    tw.active = true;
    tw.skewSec = skew;
    tw.omX = ox * wScale;
    tw.omY = oy * wScale;
    tw.omZ = oz * wScale;
    tw.velXMps = vx * vScale;
    tw.velYMps = vy * vScale;
    tw.velZMps = vz * vScale;
    tw.fy = fy;
    tw.cy = cy;
    tw.frameHeight = h;
    tw.invHm1 = 1.0 / static_cast<double>(std::max(1, h - 1));
    tw.k1 = std::isfinite(a[10]) ? a[10] : 0.0;
    tw.k2 = std::isfinite(a[11]) ? a[11] : 0.0;
    tw.p1 = std::isfinite(a[12]) ? a[12] : 0.0;
    tw.p2 = std::isfinite(a[13]) ? a[13] : 0.0;
    tw.k3 = std::isfinite(a[14]) ? a[14] : 0.0;
    tw.hasDist = (tw.k1 != 0.0 || tw.k2 != 0.0 || tw.p1 != 0.0 || tw.p2 != 0.0 || tw.k3 != 0.0);
    return tw;
  }

  inline double rowDtFromPreRsNorm(double xn, double yn) const {
    double yd;
    if (hasDist) {
      const double r2 = std::min(2.5, xn * xn + yn * yn);
      const double r4 = r2 * r2;
      const double rad = std::clamp(1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2, 0.6, 1.4);
      yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    } else {
      yd = yn;
    }
    const double vRow = std::clamp(fy * yd + cy, 0.0, static_cast<double>(frameHeight - 1));
    return skewSec * (vRow * invHm1 - 0.5);
  }

  inline void rotateRay(double px, double py, double pz, double dt, double out3[3]) const {
    const double rx = omX * dt;
    const double ry = omY * dt;
    const double rz = omZ * dt;
    const double theta = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (theta > 1e-9) {
      const double kx = rx / theta;
      const double ky = ry / theta;
      const double kz = rz / theta;
      const double s = std::sin(theta);
      const double c = std::cos(theta);
      const double c1 = 1.0 - c;
      const double kdp = kx * px + ky * py + kz * pz;
      const double cxp = ky * pz - kz * py;
      const double cyp = kz * px - kx * pz;
      const double czp = kx * py - ky * px;
      out3[0] = px * c + cxp * s + kx * kdp * c1;
      out3[1] = py * c + cyp * s + ky * kdp * c1;
      out3[2] = pz * c + czp * s + kz * kdp * c1;
    } else {
      out3[0] = px + (ry * pz - rz * py);
      out3[1] = py + (rz * px - rx * pz);
      out3[2] = pz + (rx * py - ry * px);
    }
  }

  inline void forwardPreRsToMid(
      double pxTv, double pyTv, double pzTv,
      double dt, double unitScaleFromMeters,
      double out3[3]) const {
    rotateRay(pxTv, pyTv, pzTv, dt, out3);
    out3[0] += velXMps * unitScaleFromMeters * dt;
    out3[1] += velYMps * unitScaleFromMeters * dt;
    out3[2] += velZMps * unitScaleFromMeters * dt;
  }

  inline bool invertMidToPreRs(
      double pxMid, double pyMid, double pzMid,
      double unitScaleFromMeters,
      double out4[4]) const {
    if (!active) return false;
    if (!std::isfinite(pxMid) || !std::isfinite(pyMid) || !std::isfinite(pzMid) ||
        pzMid <= 1e-4 * unitScaleFromMeters) {
      return false;
    }
    const double vxU = velXMps * unitScaleFromMeters;
    const double vyU = velYMps * unitScaleFromMeters;
    const double vzU = velZMps * unitScaleFromMeters;
    double dt = rowDtFromPreRsNorm(pxMid / pzMid, pyMid / pzMid);
    double tx = pxMid;
    double ty = pyMid;
    double tz = pzMid;
    double rot3[3];
    for (int iter = 0; iter < 3; ++iter) {
      const double sx = pxMid - vxU * dt;
      const double sy = pyMid - vyU * dt;
      const double sz = pzMid - vzU * dt;
      rotateRay(sx, sy, sz, -dt, rot3);
      tx = rot3[0];
      ty = rot3[1];
      tz = rot3[2];
      if (!std::isfinite(tz) || tz <= 1e-4 * unitScaleFromMeters) return false;
      dt = rowDtFromPreRsNorm(tx / tz, ty / tz);
    }
    out4[0] = tx;
    out4[1] = ty;
    out4[2] = tz;
    out4[3] = dt;
    return true;
  }
};

struct PlaneModel {
  double nx = 1.0;
  double ny = 0.0;
  double nz = 0.0;
  double dMm = -50.0;
  double residualMadMm = 0.0;
  int inlierCount = 0;
  double zSpanMm = 0.0;
  int totalPoints = 0;
  int activeBins = 0;
  int framesAccepted = 0;
  double azimuthSpanDeg = std::numeric_limits<double>::quiet_NaN();
  double deskMadMm = std::numeric_limits<double>::quiet_NaN();

  inline double baselineMm() const { return std::fabs(dMm); }
};

struct RefinementResult {
  PlaneModel initialPlane;
  PlaneModel refinedPlane;
  double initialErrorMm = 0.0;
  double refinedErrorMm = 0.0;
  double viewAngleSpanDeg = 0.0;
  int clusterCount = 0;
  int baAnchorHits = 0;
  double baDepthMadMm = std::numeric_limits<double>::quiet_NaN();

  void packTo26(double *out) const {
    out[0] = initialPlane.nx;
    out[1] = initialPlane.ny;
    out[2] = initialPlane.nz;
    out[3] = initialPlane.dMm;
    out[4] = initialPlane.residualMadMm;
    out[5] = static_cast<double>(initialPlane.inlierCount);
    out[6] = initialPlane.zSpanMm;

    out[7] = refinedPlane.nx;
    out[8] = refinedPlane.ny;
    out[9] = refinedPlane.nz;
    out[10] = refinedPlane.dMm;
    out[11] = refinedPlane.residualMadMm;
    out[12] = static_cast<double>(refinedPlane.inlierCount);
    out[13] = refinedPlane.zSpanMm;
    out[14] = static_cast<double>(refinedPlane.totalPoints);
    out[15] = static_cast<double>(refinedPlane.activeBins);
    out[16] = static_cast<double>(refinedPlane.framesAccepted);
    out[17] = refinedPlane.azimuthSpanDeg;
    out[18] = refinedPlane.deskMadMm;

    out[19] = initialErrorMm;
    out[20] = refinedErrorMm;
    out[21] = viewAngleSpanDeg;
    out[22] = static_cast<double>(clusterCount);
    out[23] = static_cast<double>(baAnchorHits);
    out[24] = baDepthMadMm;
    out[25] = 0.0;
  }
};

struct InputFrameView {
  double r[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
  double t[3]{0, 0, 0};
  const float *ptsCamM = nullptr;
  int pointCount = 0;
  FrameTwist tw;
};

inline bool isPhysicallyPlausiblePlane(double nx, double ny, double dMm) {
  if (-dMm < MIN_BASELINE_MM || -dMm > MAX_BASELINE_MM) return false;
  return std::max(std::fabs(nx), std::fabs(ny)) >= MIN_MAJOR_AXIS_NORMAL;
}

inline double angleDeg3(const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
  const double dot = std::clamp(a.dot(b), -1.0, 1.0);
  return std::acos(dot) * kRadToDeg;
}

struct WeightedPlaneFit {
  Eigen::Vector3d n = Eigen::Vector3d::UnitX();
  double d = 0.0;
  double evalMid = 0.0;
  double evalMax = 0.0;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
};

// Weighted 3x3 symmetric covariance eigendecomposition using Eigen::SelfAdjointEigenSolver.
inline bool fitWeightedPlaneWithSpread(
    const double *xs, const double *ys, const double *zs,
    const double *weights, int n,
    WeightedPlaneFit &out) {
  double wSum = 0.0;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (int i = 0; i < n; ++i) {
    const double w = weights ? weights[i] : 1.0;
    if (w <= 0.0) continue;
    wSum += w;
    mean.x() += w * xs[i];
    mean.y() += w * ys[i];
    mean.z() += w * zs[i];
  }
  if (!std::isfinite(wSum) || wSum <= 1e-6) return false;
  mean /= wSum;

  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  for (int i = 0; i < n; ++i) {
    const double w = weights ? weights[i] : 1.0;
    if (w <= 0.0) continue;
    const double dx = xs[i] - mean.x();
    const double dy = ys[i] - mean.y();
    const double dz = zs[i] - mean.z();
    cov(0, 0) += w * dx * dx;
    cov(0, 1) += w * dx * dy;
    cov(0, 2) += w * dx * dz;
    cov(1, 1) += w * dy * dy;
    cov(1, 2) += w * dy * dz;
    cov(2, 2) += w * dz * dz;
  }
  cov /= wSum;
  cov(1, 0) = cov(0, 1);
  cov(2, 0) = cov(0, 2);
  cov(2, 1) = cov(1, 2);

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
  if (eig.info() != Eigen::Success) return false;
  Eigen::Vector3d nv = eig.eigenvectors().col(0);
  const double len = nv.norm();
  if (!std::isfinite(len) || len < 1e-9) return false;
  nv /= len;

  out.n = nv;
  out.d = -nv.dot(mean);
  out.evalMid = eig.eigenvalues()(1);
  out.evalMax = eig.eigenvalues()(2);
  out.mean = mean;
  return true;
}

// Fits the recorded rigid plane n·X + d = 0 (mm) across the later locked portion of frames.
bool fitInitialPlaneMm(const std::vector<InputFrameView> &frames, PlaneModel &outPlane) {
  const int numFrames = static_cast<int>(frames.size());
  if (numFrames <= 0) return false;
  const int startIdx = (numFrames >= 45) ? (numFrames / 3) : 0;
  const int spanCount = std::max(1, numFrames - startIdx);
  constexpr int maxSamples = 2400;
  std::vector<double> xs(maxSamples), ys(maxSamples), zs(maxSamples);
  int n = 0;
  const int frameStep = std::max(1, spanCount / 120);
  double rsInv4[4];

  for (int fi = startIdx; fi < numFrames && n < maxSamples; fi += frameStep) {
    const InputFrameView &fr = frames[fi];
    const int pc = fr.pointCount;
    if (pc >= 10 && fr.ptsCamM) {
      const int pStep = std::max(1, pc / 20);
      for (int pi = 0; pi < pc && n < maxSamples; pi += pStep) {
        double x = static_cast<double>(fr.ptsCamM[pi * 3]) * 1000.0;
        double y = static_cast<double>(fr.ptsCamM[pi * 3 + 1]) * 1000.0;
        double z = static_cast<double>(fr.ptsCamM[pi * 3 + 2]) * 1000.0;
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && z >= 60.0 && z <= 1100.0) {
          if (fr.tw.active && fr.tw.invertMidToPreRs(x, y, z, 1000.0, rsInv4)) {
            x = rsInv4[0];
            y = rsInv4[1];
            z = rsInv4[2];
          }
          if (z >= 60.0 && z <= 1100.0) {
            xs[n] = x;
            ys[n] = y;
            zs[n] = z;
            n++;
          }
        }
      }
    }
  }
  if (n < 60) return false;

  WeightedPlaneFit fit;
  if (!fitWeightedPlaneWithSpread(xs.data(), ys.data(), zs.data(), nullptr, n, fit)) {
    return false;
  }
  double nx = fit.n.x();
  double ny = fit.n.y();
  double nz = fit.n.z();
  double d = fit.d;
  if (d > 0.0) {
    nx = -nx;
    ny = -ny;
    nz = -nz;
    d = -d;
  }
  if (-d < 15.0 || -d > MAX_BASELINE_MM) return false;

  std::vector<double> errs(n);
  for (int i = 0; i < n; ++i) {
    errs[i] = std::fabs(nx * xs[i] + ny * ys[i] + nz * zs[i] + d);
  }
  std::sort(errs.begin(), errs.end());
  const double madMm = errs[n / 2];

  std::vector<double> zSorted(zs.begin(), zs.begin() + n);
  std::sort(zSorted.begin(), zSorted.end());
  const double zSpan = zSorted[(n * 9) / 10] - zSorted[n / 10];

  outPlane = PlaneModel{};
  outPlane.nx = nx;
  outPlane.ny = ny;
  outPlane.nz = nz;
  outPlane.dMm = d;
  outPlane.residualMadMm = madMm;
  outPlane.inlierCount = n;
  outPlane.zSpanMm = zSpan;
  outPlane.totalPoints = n;
  return true;
}

// Reprojects one frame's camera-frame points (metres) onto plane with optional RS un-skew/re-skew.
int reprojectFramePointsSingle(
    const float *pointsCamM,
    int nPoints,
    const FrameTwist &tw,
    float nx, float ny, float nz, float negDM,
    float zMinM, float zMaxM,
    float *outPointsCamM) {
  if (nPoints <= 0 || !pointsCamM || !outPointsCamM) return 0;
  double rsInv4[4];
  double rsMid3[3];
  int w = 0;
  for (int i = 0; i < nPoints; ++i) {
    const float x = pointsCamM[i * 3];
    const float y = pointsCamM[i * 3 + 1];
    const float z = pointsCamM[i * 3 + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= 0.03f) continue;
    if (tw.active &&
        tw.invertMidToPreRs(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z), 1.0, rsInv4)) {
      const float rx = static_cast<float>(rsInv4[0] / rsInv4[2]);
      const float ry = static_cast<float>(rsInv4[1] / rsInv4[2]);
      const float denom = nx * rx + ny * ry + nz;
      if (!std::isfinite(denom) || denom <= 0.025f) continue;
      const float zn = negDM / denom;
      if (!std::isfinite(zn) || zn < zMinM || zn > zMaxM) continue;
      tw.forwardPreRsToMid(
          static_cast<double>(rx * zn),
          static_cast<double>(ry * zn),
          static_cast<double>(zn),
          rsInv4[3],
          1.0,
          rsMid3);
      outPointsCamM[w * 3] = static_cast<float>(rsMid3[0]);
      outPointsCamM[w * 3 + 1] = static_cast<float>(rsMid3[1]);
      outPointsCamM[w * 3 + 2] = static_cast<float>(rsMid3[2]);
    } else {
      const float rx = x / z;
      const float ry = y / z;
      const float denom = nx * rx + ny * ry + nz;
      if (!std::isfinite(denom) || denom <= 0.025f) continue;
      const float zn = negDM / denom;
      if (!std::isfinite(zn) || zn < zMinM || zn > zMaxM) continue;
      outPointsCamM[w * 3] = rx * zn;
      outPointsCamM[w * 3 + 1] = ry * zn;
      outPointsCamM[w * 3 + 2] = zn;
    }
    w++;
  }
  return w;
}

int reprojectFramesBatchParallel(
    int numFrames,
    const float *allPointsCamM,
    const int *framePointCounts,
    const int *frameOffsetsPts,
    const FrameTwist *twists,
    double planeNx, double planeNy, double planeNz, double planeDMm,
    float zMinM, float zMaxM,
    float *outPointsCamM,
    int *outFramePointCounts) {
  if (numFrames <= 0) return 0;
  const float nx = static_cast<float>(planeNx);
  const float ny = static_cast<float>(planeNy);
  const float nz = static_cast<float>(planeNz);
  const float negDM = static_cast<float>(-planeDMm * 0.001);
  const int totalInPts = frameOffsetsPts[numFrames];

  const unsigned hc = std::thread::hardware_concurrency();
  const int maxHw = std::clamp(hc > 0 ? static_cast<int>(hc) : 4, 1, 6);
  const int numThreads = (totalInPts >= 4096 && numFrames >= 4)
      ? std::min({numFrames, maxHw, (totalInPts + 2047) / 2048})
      : 1;

  const FrameTwist emptyTwist{};
  if (numThreads <= 1) {
    int totalKept = 0;
    for (int f = 0; f < numFrames; ++f) {
      const int cnt = framePointCounts[f];
      const int off = frameOffsetsPts[f];
      const FrameTwist &tw = twists ? twists[f] : emptyTwist;
      const int kept = (cnt > 0)
          ? reprojectFramePointsSingle(
                allPointsCamM + static_cast<size_t>(off) * 3u,
                cnt,
                tw,
                nx, ny, nz, negDM,
                zMinM, zMaxM,
                outPointsCamM + static_cast<size_t>(off) * 3u)
          : 0;
      outFramePointCounts[f] = kept;
      totalKept += kept;
    }
    return totalKept;
  }

  std::atomic<int> nextFrame{0};
  std::atomic<int> totalKeptAtomic{0};
  constexpr int kChunk = 8;
  auto worker = [&]() {
    int localSum = 0;
    while (true) {
      const int start = nextFrame.fetch_add(kChunk, std::memory_order_relaxed);
      if (start >= numFrames) break;
      const int end = std::min(numFrames, start + kChunk);
      for (int f = start; f < end; ++f) {
        const int cnt = framePointCounts[f];
        const int off = frameOffsetsPts[f];
        const FrameTwist &tw = twists ? twists[f] : emptyTwist;
        const int kept = (cnt > 0)
            ? reprojectFramePointsSingle(
                  allPointsCamM + static_cast<size_t>(off) * 3u,
                  cnt,
                  tw,
                  nx, ny, nz, negDM,
                  zMinM, zMaxM,
                  outPointsCamM + static_cast<size_t>(off) * 3u)
            : 0;
        outFramePointCounts[f] = kept;
        localSum += kept;
      }
    }
    totalKeptAtomic.fetch_add(localSum, std::memory_order_relaxed);
  };

  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(numThreads - 1));
  for (int t = 1; t < numThreads; ++t) {
    pool.emplace_back(worker);
  }
  worker();
  for (auto &th : pool) {
    th.join();
  }
  return totalKeptAtomic.load(std::memory_order_relaxed);
}

struct BaLaserAnchors {
  int count = 0;
  std::vector<float> rx;
  std::vector<float> ry;
  std::vector<float> zBaMm;
  std::vector<float> weights;
  double depthToPlaneScale = 0.2;
};

bool collectBaLaserAnchors(
    const std::vector<InputFrameView> &frames,
    const PlaneModel &initial,
    const float *baPointsWorldM,
    int nBaTotal,
    double maxZFilterM,
    bool sortVertical,
    BaLaserAnchors &outAnchors) {
  if (!baPointsWorldM || nBaTotal < 10 || frames.empty()) return false;
  const int numFrames = static_cast<int>(frames.size());
  const int baStride = std::max(1, (nBaTotal + MAX_BA_WORLD_POINTS - 1) / MAX_BA_WORLD_POINTS);
  const int fStep = std::max(1, (numFrames + 119) / 120);

  const double n0x = initial.nx;
  const double n0y = initial.ny;
  const double n0z = initial.nz;
  const double negD0M = -initial.dMm * 0.001;
  const float maxZFilterF = static_cast<float>(maxZFilterM);

  std::vector<float> hitRx;
  std::vector<float> hitRy;
  std::vector<float> hitZMm;
  hitRx.reserve(2048);
  hitRy.reserve(2048);
  hitZMm.reserve(2048);

  float mainArr[512];
  float perpArr[512];
  constexpr int maxZBufBins = 320;
  int corrHitBin[1536];
  float corrHitZ[1536];
  float binCutZ[maxZBufBins];
  float binScratch[256];
  int frameHitBin[512];
  float frameHitRx[512];
  float frameHitRy[512];
  float frameHitZ[512];
  double rsInv4[4];

  for (int fi = 0; fi < numFrames && static_cast<int>(hitRx.size()) < 24000; fi += fStep) {
    const InputFrameView &f = frames[fi];
    const float *pts = f.ptsCamM;
    const int pc = f.pointCount;
    if (pc < MIN_POINTS_PER_FRAME || !pts) continue;
    const int pStride = std::max(1, (pc + 511) / 512);
    int m = 0;
    for (int pi = 0; pi < pc && m < 512; pi += pStride) {
      float x = pts[pi * 3];
      float y = pts[pi * 3 + 1];
      float z = pts[pi * 3 + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.08f || z > maxZFilterF) continue;
      if (f.tw.active &&
          f.tw.invertMidToPreRs(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z), 1.0, rsInv4)) {
        x = static_cast<float>(rsInv4[0]);
        y = static_cast<float>(rsInv4[1]);
        z = static_cast<float>(rsInv4[2]);
        if (z < 0.08f || z > maxZFilterF) continue;
      }
      const float rx = x / z;
      const float ry = y / z;
      if (sortVertical) {
        mainArr[m] = ry;
        perpArr[m] = rx;
      } else {
        mainArr[m] = rx;
        perpArr[m] = ry;
      }
      m++;
    }
    if (m < 8) continue;

    for (int i = 1; i < m; ++i) {
      const float km = mainArr[i];
      const float kp = perpArr[i];
      int j = i - 1;
      while (j >= 0 && mainArr[j] > km) {
        mainArr[j + 1] = mainArr[j];
        perpArr[j + 1] = perpArr[j];
        j--;
      }
      mainArr[j + 1] = km;
      perpArr[j + 1] = kp;
    }

    const float mainMin = mainArr[0];
    const float mainMax = mainArr[m - 1];
    const float mainSpan = std::max(1e-4f, mainMax - mainMin);
    const float binRad = std::max(0.005f, mainSpan / static_cast<float>(maxZBufBins - 1));
    const float invBinRad = 1.0f / binRad;
    const int nBins = std::clamp(static_cast<int>(std::ceil(static_cast<double>(mainSpan * invBinRad))) + 1, 1, maxZBufBins);
    for (int b = 0; b < nBins; ++b) {
      binCutZ[b] = std::numeric_limits<float>::infinity();
    }

    float perpMin = perpArr[0];
    float perpMax = perpArr[0];
    for (int i = 1; i < m; ++i) {
      const float pv = perpArr[i];
      if (pv < perpMin) perpMin = pv;
      if (pv > perpMax) perpMax = pv;
    }
    constexpr float perpCorridorRad = 0.022f;
    const float perpLo = perpMin - perpCorridorRad;
    const float perpHi = perpMax + perpCorridorRad;

    const double r0 = f.r[0], r1 = f.r[1], r2 = f.r[2];
    const double r3 = f.r[3], r4 = f.r[4], r5 = f.r[5];
    const double r6 = f.r[6], r7 = f.r[7], r8 = f.r[8];
    const double tx = f.t[0], ty = f.t[1], tz = f.t[2];

    int fHits = 0;
    int cHits = 0;
    for (int bi = 0; bi < nBaTotal && fHits < 512; bi += baStride) {
      const double wx = static_cast<double>(baPointsWorldM[bi * 3]);
      const double wy = static_cast<double>(baPointsWorldM[bi * 3 + 1]);
      const double wz = static_cast<double>(baPointsWorldM[bi * 3 + 2]);
      if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;
      double zc = r6 * wx + r7 * wy + r8 * wz + tz;
      if (zc < 0.08 || zc > maxZFilterM) continue;
      double xc = r0 * wx + r1 * wy + r2 * wz + tx;
      double yc = r3 * wx + r4 * wy + r5 * wz + ty;
      if (f.tw.active && f.tw.invertMidToPreRs(xc, yc, zc, 1.0, rsInv4)) {
        xc = rsInv4[0];
        yc = rsInv4[1];
        zc = rsInv4[2];
        if (zc < 0.08 || zc > maxZFilterM) continue;
      }
      const double invZ = 1.0 / zc;
      const float brx = static_cast<float>(xc * invZ);
      const float bry = static_cast<float>(yc * invZ);
      const float bMain = sortVertical ? bry : brx;
      if (bMain <= mainMin || bMain >= mainMax) continue;
      const float bPerp = sortVertical ? brx : bry;
      if (bPerp < perpLo || bPerp > perpHi) continue;

      int lo = 0;
      int hi = m - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (mainArr[mid] < bMain) lo = mid + 1;
        else hi = mid;
      }
      const int i1 = lo;
      const int i0 = i1 - 1;
      if (i0 < 0 || i1 >= m) continue;
      const float dm = mainArr[i1] - mainArr[i0];
      if (dm <= 1e-6f || dm > 0.006f) continue;
      if (std::fabs(perpArr[i1] - perpArr[i0]) > 0.015f) continue;
      const float frac = (bMain - mainArr[i0]) / dm;
      const float perpInterp = perpArr[i0] + frac * (perpArr[i1] - perpArr[i0]);
      const float perpDiff = std::fabs(perpInterp - bPerp);
      if (perpDiff > perpCorridorRad) continue;

      const float rxLas = sortVertical ? perpInterp : bMain;
      const float ryLas = sortVertical ? bMain : perpInterp;
      const double den0 = n0x * static_cast<double>(rxLas) + n0y * static_cast<double>(ryLas) + n0z;
      if (den0 <= 0.03) continue;
      const double zLas0 = negD0M / den0;
      if (!std::isfinite(zLas0) || std::fabs(zLas0 - zc) > BA_INITIAL_DEPTH_CORRIDOR_M) continue;

      const int bin = std::clamp(static_cast<int>((bMain - mainMin) * invBinRad), 0, nBins - 1);
      const float zf = static_cast<float>(zc);
      if (cHits < 1536) {
        corrHitBin[cHits] = bin;
        corrHitZ[cHits] = zf;
        cHits++;
      }
      if (perpDiff <= BA_STRIPE_MATCH_RAD) {
        frameHitBin[fHits] = bin;
        frameHitRx[fHits] = rxLas;
        frameHitRy[fHits] = ryLas;
        frameHitZ[fHits] = zf;
        fHits++;
      }
    }
    if (fHits == 0) continue;

    for (int b = 0; b < nBins; ++b) {
      int sc = 0;
      for (int ci = 0; ci < cHits; ++ci) {
        if (std::abs(corrHitBin[ci] - b) <= 1 && sc < 256) {
          binScratch[sc++] = corrHitZ[ci];
        }
      }
      if (sc == 0) continue;
      std::sort(binScratch, binScratch + sc);
      int frontEnd = 1;
      while (frontEnd < sc) {
        const float gap = binScratch[frontEnd] - binScratch[frontEnd - 1];
        const float medFront = binScratch[(frontEnd - 1) / 2];
        if (gap > 0.014f || binScratch[frontEnd] > medFront + 0.018f) break;
        frontEnd++;
      }
      binCutZ[b] = binScratch[frontEnd - 1] + 0.006f;
    }

    for (int k = 0; k < fHits; ++k) {
      if (static_cast<int>(hitRx.size()) >= 24000) break;
      const int b = frameHitBin[k];
      if (frameHitZ[k] > binCutZ[b]) continue;
      hitRx.push_back(frameHitRx[k]);
      hitRy.push_back(frameHitRy[k]);
      hitZMm.push_back(frameHitZ[k] * 1000.0f);
    }
  }

  const int hitCount = static_cast<int>(hitRx.size());
  if (hitCount < MIN_BA_ANCHORS) return false;

  const int outCount = std::min(hitCount, MAX_BA_ANCHORS);
  outAnchors.count = outCount;
  outAnchors.rx.resize(outCount);
  outAnchors.ry.resize(outCount);
  outAnchors.zBaMm.resize(outCount);
  outAnchors.weights.resize(outCount);

  if (outCount == hitCount) {
    std::memcpy(outAnchors.rx.data(), hitRx.data(), static_cast<size_t>(outCount) * sizeof(float));
    std::memcpy(outAnchors.ry.data(), hitRy.data(), static_cast<size_t>(outCount) * sizeof(float));
    std::memcpy(outAnchors.zBaMm.data(), hitZMm.data(), static_cast<size_t>(outCount) * sizeof(float));
  } else {
    for (int k = 0; k < outCount; ++k) {
      const int src = static_cast<int>((static_cast<int64_t>(k) * hitCount) / outCount);
      outAnchors.rx[k] = hitRx[src];
      outAnchors.ry[k] = hitRy[src];
      outAnchors.zBaMm[k] = hitZMm[src];
    }
  }

  std::vector<float> zSorted = outAnchors.zBaMm;
  std::sort(zSorted.begin(), zSorted.end());
  const double medZMm = std::clamp(static_cast<double>(zSorted[outCount / 2]), 100.0, 1000.0);
  const double b0Mm = initial.baselineMm();
  for (int k = 0; k < outCount; ++k) {
    const double den0 = std::max(
        0.03,
        n0x * static_cast<double>(outAnchors.rx[k]) +
            n0y * static_cast<double>(outAnchors.ry[k]) +
            n0z);
    const double zLas0Mm = b0Mm / den0;
    outAnchors.weights[k] = static_cast<float>(std::clamp(medZMm / zLas0Mm, 0.45, 2.20));
  }
  outAnchors.depthToPlaneScale = std::clamp(b0Mm / medZMm, 0.08, 0.35);
  return true;
}

struct ViewCluster {
  int count = 0;
  std::vector<float> rx, ry;
  std::vector<float> r0, r1, r2, r3, r4, r5, r6, r7, r8;
  std::vector<float> t0, t1, t2;
  std::vector<float> wx, wy, wz;
  int validCount = 0;
};

ViewCluster buildCluster(const std::vector<const InputFrameView *> &frames, int maxRays, float maxZM) {
  const int fSize = static_cast<int>(frames.size());
  const int frameStep = std::max(1, fSize / 75);
  std::vector<const InputFrameView *> picked;
  for (int idx = 0; idx < fSize; idx += frameStep) {
    picked.push_back(frames[idx]);
  }
  const int perFrame = std::max(2, maxRays / std::max(1, static_cast<int>(picked.size())));

  ViewCluster vc;
  vc.rx.resize(maxRays);
  vc.ry.resize(maxRays);
  vc.r0.resize(maxRays); vc.r1.resize(maxRays); vc.r2.resize(maxRays);
  vc.r3.resize(maxRays); vc.r4.resize(maxRays); vc.r5.resize(maxRays);
  vc.r6.resize(maxRays); vc.r7.resize(maxRays); vc.r8.resize(maxRays);
  vc.t0.resize(maxRays); vc.t1.resize(maxRays); vc.t2.resize(maxRays);

  int w = 0;
  for (const InputFrameView *f : picked) {
    const int n = f->pointCount;
    if (n < 6 || !f->ptsCamM) continue;
    const int step = std::max(1, n / perFrame);
    for (int i = 0; i < n && w < maxRays; i += step) {
      const float x = f->ptsCamM[i * 3];
      const float y = f->ptsCamM[i * 3 + 1];
      const float z = f->ptsCamM[i * 3 + 2];
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && z >= 0.08f && z <= maxZM) {
        vc.rx[w] = x / z;
        vc.ry[w] = y / z;
        vc.r0[w] = static_cast<float>(f->r[0]);
        vc.r1[w] = static_cast<float>(f->r[1]);
        vc.r2[w] = static_cast<float>(f->r[2]);
        vc.r3[w] = static_cast<float>(f->r[3]);
        vc.r4[w] = static_cast<float>(f->r[4]);
        vc.r5[w] = static_cast<float>(f->r[5]);
        vc.r6[w] = static_cast<float>(f->r[6]);
        vc.r7[w] = static_cast<float>(f->r[7]);
        vc.r8[w] = static_cast<float>(f->r[8]);
        vc.t0[w] = static_cast<float>(f->t[0]);
        vc.t1[w] = static_cast<float>(f->t[1]);
        vc.t2[w] = static_cast<float>(f->t[2]);
        w++;
      }
    }
    if (w >= maxRays) break;
  }
  vc.count = w;
  vc.rx.resize(w); vc.ry.resize(w);
  vc.r0.resize(w); vc.r1.resize(w); vc.r2.resize(w);
  vc.r3.resize(w); vc.r4.resize(w); vc.r5.resize(w);
  vc.r6.resize(w); vc.r7.resize(w); vc.r8.resize(w);
  vc.t0.resize(w); vc.t1.resize(w); vc.t2.resize(w);
  vc.wx.resize(w); vc.wy.resize(w); vc.wz.resize(w);
  return vc;
}

// VioLaserPlaneRefiner.refine(frames): 3-DoF multi-angle VIO-orbit rigid plane refiner.
bool refineOrbit3Dof(const std::vector<InputFrameView> &frames, RefinementResult &outRes) {
  if (static_cast<int>(frames.size()) < 16) return false;

  PlaneModel initial;
  if (!fitInitialPlaneMm(frames, initial)) return false;
  if (initial.residualMadMm > MAX_INITIAL_PLANE_MAD_MM) return false;

  std::vector<std::pair<const InputFrameView *, Eigen::Vector3d>> validFrames;
  validFrames.reserve(frames.size());
  for (const auto &f : frames) {
    if (f.pointCount >= MIN_POINTS_PER_FRAME && f.ptsCamM) {
      Eigen::Vector3d v(f.r[6], f.r[7], f.r[8]);
      const double len = v.norm();
      if (len > 0.9) {
        validFrames.emplace_back(&f, v / len);
      }
    }
  }
  if (static_cast<int>(validFrames.size()) < 16) return false;

  std::vector<Eigen::Vector3d> centers;
  centers.reserve(MAX_CLUSTERS);
  centers.push_back(validFrames.front().second);
  double maxSpanDeg = 0.0;
  while (static_cast<int>(centers.size()) < MAX_CLUSTERS) {
    int bestIdx = -1;
    double bestMinAngle = 0.0;
    for (size_t i = 0; i < validFrames.size(); ++i) {
      const Eigen::Vector3d &v = validFrames[i].second;
      double minAng = 180.0;
      for (const auto &c : centers) {
        const double ang = angleDeg3(v, c);
        if (ang < minAng) minAng = ang;
      }
      if (minAng > bestMinAngle) {
        bestMinAngle = minAng;
        bestIdx = static_cast<int>(i);
      }
    }
    if (bestMinAngle > maxSpanDeg) maxSpanDeg = bestMinAngle;
    if (bestIdx < 0 || bestMinAngle < MIN_CLUSTER_SEP_DEG) break;
    centers.push_back(validFrames[bestIdx].second);
  }
  if (static_cast<int>(centers.size()) < 2 || maxSpanDeg < MIN_CLUSTER_SEP_DEG) return false;

  std::vector<std::vector<const InputFrameView *>> buckets(centers.size());
  for (const auto &fv : validFrames) {
    int bestC = -1;
    double bestAng = MAX_ASSIGN_ANGLE_DEG;
    for (size_t c = 0; c < centers.size(); ++c) {
      const double ang = angleDeg3(fv.second, centers[c]);
      if (ang < bestAng) {
        bestAng = ang;
        bestC = static_cast<int>(c);
      }
    }
    if (bestC >= 0) buckets[bestC].push_back(fv.first);
  }

  const float maxClusterZM = (initial.baselineMm() > 180.0) ? 1.35f : 0.90f;
  const float maxEvalZM = (initial.baselineMm() > 180.0) ? 1.60f : 1.10f;

  std::vector<ViewCluster> clusters;
  std::vector<Eigen::Vector3d> clusterDirs;
  for (size_t idx = 0; idx < buckets.size(); ++idx) {
    if (static_cast<int>(buckets[idx].size()) >= MIN_FRAMES_PER_CLUSTER) {
      ViewCluster vc = buildCluster(buckets[idx], MAX_RAYS_PER_CLUSTER, maxClusterZM);
      if (vc.count >= 40) {
        clusters.push_back(std::move(vc));
        clusterDirs.push_back(centers[idx]);
      }
    }
  }
  if (static_cast<int>(clusters.size()) < 2) return false;

  std::vector<std::pair<int, int>> evalPairs;
  for (size_t aIdx = 0; aIdx < clusters.size(); ++aIdx) {
    for (size_t bIdx = 0; bIdx < clusters.size(); ++bIdx) {
      if (aIdx == bIdx) continue;
      const double sep = angleDeg3(clusterDirs[aIdx], clusterDirs[bIdx]);
      if (sep >= 22.0 && sep <= 85.0) {
        evalPairs.emplace_back(static_cast<int>(aIdx), static_cast<int>(bIdx));
      }
    }
  }
  if (evalPairs.empty()) {
    for (size_t aIdx = 0; aIdx < clusters.size(); ++aIdx) {
      for (size_t bIdx = 0; bIdx < clusters.size(); ++bIdx) {
        if (aIdx != bIdx) evalPairs.emplace_back(static_cast<int>(aIdx), static_cast<int>(bIdx));
      }
    }
  }

  const Eigen::Vector3d n0(initial.nx, initial.ny, initial.nz);
  Eigen::Vector3d u(-n0.z() * n0.x(), -n0.z() * n0.y(), 1.0 - n0.z() * n0.z());
  const double uLen = u.norm();
  if (uLen < 1e-4) u = Eigen::Vector3d::UnitX();
  else u /= uLen;
  const Eigen::Vector3d v = n0.cross(u);

  int totalRays = 0;
  for (const auto &c : clusters) totalRays += c.count;
  float distScratch[MAX_RAYS_PER_CLUSTER];

  auto planeNormal = [&](double alphaDeg, double betaDeg) -> Eigen::Vector3d {
    const double ta = std::tan(alphaDeg * kDegToRad);
    const double tb = std::tan(betaDeg * kDegToRad);
    return (n0 + ta * u + tb * v).normalized();
  };

  auto evalCandidate = [&](double alphaDeg, double betaDeg, double baselineMm) -> double {
    if (baselineMm < MIN_BASELINE_MM || baselineMm > MAX_BASELINE_MM) {
      return std::numeric_limits<double>::infinity();
    }
    const Eigen::Vector3d nVec = planeNormal(alphaDeg, betaDeg);
    const float nx = static_cast<float>(nVec.x());
    const float ny = static_cast<float>(nVec.y());
    const float nz = static_cast<float>(nVec.z());
    const float dM = static_cast<float>(baselineMm * 0.001);

    int validTotal = 0;
    for (auto &c : clusters) {
      int w = 0;
      const int n = c.count;
      for (int i = 0; i < n; ++i) {
        const float rx = c.rx[i];
        const float ry = c.ry[i];
        const float denom = nx * rx + ny * ry + nz;
        if (denom <= 0.025f) continue;
        const float z = dM / denom;
        if (z < 0.06f || z > maxEvalZM) continue;
        const float xc = rx * z;
        const float yc = ry * z;
        const float dx = xc - c.t0[i];
        const float dy = yc - c.t1[i];
        const float dz = z - c.t2[i];
        c.wx[w] = c.r0[i] * dx + c.r3[i] * dy + c.r6[i] * dz;
        c.wy[w] = c.r1[i] * dx + c.r4[i] * dy + c.r7[i] * dz;
        c.wz[w] = c.r2[i] * dx + c.r5[i] * dy + c.r8[i] * dz;
        w++;
      }
      c.validCount = w;
      if (w < 25) return std::numeric_limits<double>::infinity();
      validTotal += w;
    }
    if (validTotal < static_cast<int>(totalRays * 0.72)) {
      return std::numeric_limits<double>::infinity();
    }

    double pairSum = 0.0;
    int pairCount = 0;
    for (const auto &pr : evalPairs) {
      const ViewCluster &a = clusters[pr.first];
      const ViewCluster &b = clusters[pr.second];
      const int an = a.validCount;
      const int bn = b.validCount;
      const int qStep = std::max(1, an / QUERY_RAYS_PER_CLUSTER);
      int qCount = 0;
      for (int i = 0; i < an && qCount < MAX_RAYS_PER_CLUSTER; i += qStep) {
        const float ax = a.wx[i], ay = a.wy[i], az = a.wz[i];
        float bestD2 = std::numeric_limits<float>::infinity();
        for (int j = 0; j < bn; ++j) {
          const float ddx = ax - b.wx[j];
          const float ddy = ay - b.wy[j];
          const float ddz = az - b.wz[j];
          const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (d2 < bestD2) bestD2 = d2;
        }
        distScratch[qCount++] = std::sqrt(bestD2) * 1000.0f;
      }
      if (qCount < 16) continue;
      std::sort(distScratch, distScratch + qCount);
      const double p25 = static_cast<double>(distScratch[(qCount * 25) / 100]);
      const double p40 = static_cast<double>(distScratch[(qCount * 40) / 100]);
      pairSum += 0.5 * (p25 + p40);
      pairCount++;
    }
    return (pairCount > 0) ? (pairSum / pairCount) : std::numeric_limits<double>::infinity();
  };

  const double d0 = initial.baselineMm();
  const double initialErr = evalCandidate(0.0, 0.0, d0);
  if (!std::isfinite(initialErr)) return false;

  const double dLo = std::max(MIN_BASELINE_MM, d0 * 0.65);
  const double dHi = std::min(MAX_BASELINE_MM, std::max(d0 * 2.35, 110.0));
  constexpr int dSteps = 16;
  double bestScore = initialErr;
  double bestAlpha = 0.0;
  double bestBeta = 0.0;
  double bestD = d0;

  double secondScore = std::numeric_limits<double>::infinity();
  double secondAlpha = 0.0;
  double secondD = d0;

  for (int ai = -5; ai <= 5; ++ai) {
    const double alpha = ai * 2.4;
    for (int di = 0; di <= dSteps; ++di) {
      const double d = dLo + (dHi - dLo) * (static_cast<double>(di) / dSteps);
      const double sc = evalCandidate(alpha, 0.0, d);
      if (sc < bestScore) {
        if (std::fabs(alpha - bestAlpha) >= 3.0 || std::fabs(d - bestD) >= 8.0) {
          secondScore = bestScore;
          secondAlpha = bestAlpha;
          secondD = bestD;
        }
        bestScore = sc;
        bestAlpha = alpha;
        bestD = d;
      } else if (sc < secondScore &&
                 (std::fabs(alpha - bestAlpha) >= 3.0 || std::fabs(d - bestD) >= 8.0)) {
        secondScore = sc;
        secondAlpha = alpha;
        secondD = d;
      }
    }
  }

  const double medDStep = std::max(1.5, (dHi - dLo) / (dSteps * 6.0));
  const double microDStep = std::max(0.5, medDStep * 0.25);
  auto polish = [&](double startA, double startB, double startD) -> std::array<double, 4> {
    double ca = startA, cb = startB, cd = startD;
    double cScore = evalCandidate(ca, cb, cd);
    const double a0 = ca, dStart = cd;
    for (int da = -4; da <= 4; ++da) {
      const double a = std::clamp(a0 + da * 0.6, -MAX_TILT_DEG, MAX_TILT_DEG);
      for (int dd = -4; dd <= 4; ++dd) {
        const double d = std::clamp(dStart + dd * medDStep, MIN_BASELINE_MM, MAX_BASELINE_MM);
        const double sc = evalCandidate(a, cb, d);
        if (sc < cScore) {
          cScore = sc;
          ca = a;
          cd = d;
        }
      }
    }
    const double b0 = cb;
    for (int db = -4; db <= 4; ++db) {
      const double b = std::clamp(b0 + db * 1.0, -MAX_ROLL_DEG, MAX_ROLL_DEG);
      const double sc = evalCandidate(ca, b, cd);
      if (sc < cScore) {
        cScore = sc;
        cb = b;
      }
    }
    const double a1 = ca, b1 = cb, d1 = cd;
    for (int da = -3; da <= 3; ++da) {
      const double a = std::clamp(a1 + da * 0.2, -MAX_TILT_DEG, MAX_TILT_DEG);
      for (int dd = -3; dd <= 3; ++dd) {
        const double d = std::clamp(d1 + dd * microDStep, MIN_BASELINE_MM, MAX_BASELINE_MM);
        const double sc = evalCandidate(a, b1, d);
        if (sc < cScore) {
          cScore = sc;
          ca = a;
          cd = d;
        }
      }
    }
    return {cScore, ca, cb, cd};
  };

  auto polished = polish(bestAlpha, bestBeta, bestD);
  if (std::isfinite(secondScore) && secondScore < initialErr) {
    const auto alt = polish(secondAlpha, 0.0, secondD);
    if (alt[0] < polished[0]) polished = alt;
  }

  const double finalScore = polished[0];
  const double finalAlpha = polished[1];
  const double finalBeta = polished[2];
  const double finalD = polished[3];

  const double improvementMm = initialErr - finalScore;
  const double baselineRatio = (d0 > 1e-6)
      ? std::max(finalD / d0, d0 / finalD)
      : std::numeric_limits<double>::infinity();
  if (!std::isfinite(finalScore) ||
      finalScore > MAX_ACCEPTED_ERROR_MM ||
      improvementMm < MIN_IMPROVEMENT_MM ||
      finalScore > initialErr * (1.0 - MIN_IMPROVEMENT_FRAC) ||
      (baselineRatio > MAX_UNVERIFIED_BASELINE_RATIO && finalScore > MAX_TRUSTED_VIO_MAD_MM)) {
    return false;
  }

  const Eigen::Vector3d nFinal = planeNormal(finalAlpha, finalBeta);
  PlaneModel refined{};
  refined.nx = nFinal.x();
  refined.ny = nFinal.y();
  refined.nz = nFinal.z();
  refined.dMm = -finalD;
  refined.residualMadMm = finalScore;
  refined.inlierCount = totalRays;
  refined.zSpanMm = initial.zSpanMm;
  refined.totalPoints = totalRays;

  outRes = RefinementResult{};
  outRes.initialPlane = initial;
  outRes.refinedPlane = refined;
  outRes.initialErrorMm = initialErr;
  outRes.refinedErrorMm = finalScore;
  outRes.viewAngleSpanDeg = maxSpanDeg;
  outRes.clusterCount = static_cast<int>(clusters.size());
  return true;
}

// VioLaserPlaneRefiner.refineRollOnly(frames): 1-DoF scale-preserving online roll refiner.
bool refineRollOnly1Dof(const std::vector<InputFrameView> &frames, RefinementResult &outRes) {
  const int numFrames = static_cast<int>(frames.size());
  if (numFrames < 24) return false;
  PlaneModel initial;
  if (!fitInitialPlaneMm(frames, initial)) return false;
  if (initial.residualMadMm > MAX_INITIAL_PLANE_MAD_MM) return false;

  const bool verticalStripe = std::fabs(initial.nx) >= std::fabs(initial.ny);
  const double majorSign = verticalStripe
      ? ((initial.nx >= 0.0) ? 1.0 : -1.0)
      : ((initial.ny >= 0.0) ? 1.0 : -1.0);
  const double minor0 = verticalStripe ? initial.ny : initial.nx;
  const double nz0 = initial.nz;
  const double negDM = -initial.dMm * 0.001;

  struct StripeSample {
    double cz;
    double r02, r12, r22;
    std::vector<float> rx;
    std::vector<float> ry;
  };

  std::vector<StripeSample> samples;
  std::vector<double> yaws;
  samples.reserve(220);
  yaws.reserve(220);
  const int step = std::max(1, numFrames / 220);
  double wzScratch[512];

  const double maxZFilterM = std::min(1.10, std::max(0.70, initial.baselineMm() * 0.003));
  const double maxZProjM = std::max(1.00, maxZFilterM + 0.30);

  for (int fi = 0; fi < numFrames; fi += step) {
    const InputFrameView &f = frames[fi];
    const int n = f.pointCount;
    if (n < 20 || !f.ptsCamM) continue;
    const double cz = -(f.r[2] * f.t[0] + f.r[5] * f.t[1] + f.r[8] * f.t[2]);
    const double r02 = f.r[2], r12 = f.r[5], r22 = f.r[8];
    const int pStep = std::max(1, n / 120);
    int m = 0;
    for (int pi = 0; pi < n && m < 512; pi += pStep) {
      const double x = static_cast<double>(f.ptsCamM[pi * 3]);
      const double y = static_cast<double>(f.ptsCamM[pi * 3 + 1]);
      const double z = static_cast<double>(f.ptsCamM[pi * 3 + 2]);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.08 || z > maxZFilterM) continue;
      wzScratch[m++] = cz + r02 * x + r12 * y + r22 * z;
    }
    if (m < 14) continue;
    std::sort(wzScratch, wzScratch + m);
    const double zCut = wzScratch[(m * 35) / 100] + 0.008;

    std::vector<float> rxList(m), ryList(m);
    double minSpan = std::numeric_limits<double>::infinity();
    double maxSpan = -std::numeric_limits<double>::infinity();
    int k = 0;
    for (int pi = 0; pi < n && k < m; pi += pStep) {
      const double x = static_cast<double>(f.ptsCamM[pi * 3]);
      const double y = static_cast<double>(f.ptsCamM[pi * 3 + 1]);
      const double z = static_cast<double>(f.ptsCamM[pi * 3 + 2]);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.08 || z > maxZFilterM) continue;
      const double wz = cz + r02 * x + r12 * y + r22 * z;
      if (wz <= zCut) {
        rxList[k] = static_cast<float>(x / z);
        ryList[k] = static_cast<float>(y / z);
        const double coord = verticalStripe ? y : x;
        if (coord < minSpan) minSpan = coord;
        if (coord > maxSpan) maxSpan = coord;
        k++;
      }
    }
    if (k >= 10 && (maxSpan - minSpan) >= 0.060) {
      rxList.resize(k);
      ryList.resize(k);
      samples.push_back(StripeSample{cz, r02, r12, r22, std::move(rxList), std::move(ryList)});
      yaws.push_back(std::atan2(f.r[7], f.r[6]) * kRadToDeg);
    }
  }
  if (static_cast<int>(samples.size()) < 16) return false;

  double yawSpanDeg = 0.0;
  for (size_t i = 0; i < yaws.size(); ++i) {
    for (size_t j = i + 1; j < yaws.size(); ++j) {
      double d = std::fabs(yaws[j] - yaws[i]);
      if (d > 180.0) d = 360.0 - d;
      if (d > yawSpanDeg) yawSpanDeg = d;
    }
  }
  if (yawSpanDeg < 45.0) return false;

  std::vector<double> frameMads(samples.size());
  double zBuf[512];
  double devBuf[512];

  auto evalMinor = [&](double minor, double &outP50, double &outP75) -> bool {
    const double sq = 1.0 - minor * minor - nz0 * nz0;
    if (sq <= 0.25) return false;
    const double major = majorSign * std::sqrt(sq);
    const double nx = verticalStripe ? major : minor;
    const double ny = verticalStripe ? minor : major;
    int validFrames = 0;
    for (const auto &s : samples) {
      const int k = static_cast<int>(s.rx.size());
      int c = 0;
      for (int i = 0; i < k && c < 512; ++i) {
        const double rx = static_cast<double>(s.rx[i]);
        const double ry = static_cast<double>(s.ry[i]);
        const double den = nx * rx + ny * ry + nz0;
        if (den <= 0.03) continue;
        const double z = negDM / den;
        if (!std::isfinite(z) || z < 0.06 || z > maxZProjM) continue;
        zBuf[c++] = s.cz + z * (s.r02 * rx + s.r12 * ry + s.r22);
      }
      if (c < 8) continue;
      std::sort(zBuf, zBuf + c);
      const double med = zBuf[c / 2];
      for (int i = 0; i < c; ++i) devBuf[i] = std::fabs(zBuf[i] - med);
      std::sort(devBuf, devBuf + c);
      frameMads[validFrames++] = devBuf[c / 2] * 1000.0;
    }
    if (validFrames < (static_cast<int>(samples.size()) * 3) / 4) return false;
    std::sort(frameMads.begin(), frameMads.begin() + validFrames);
    outP50 = frameMads[validFrames / 2];
    outP75 = frameMads[(validFrames * 3) / 4];
    return true;
  };

  double initP50 = 0.0, initP75 = 0.0;
  if (!evalMinor(minor0, initP50, initP75)) return false;
  if (!std::isfinite(initP50) || initP50 < ROLL_MIN_INITIAL_MAD_MM) return false;

  double bestMinor = minor0;
  double bestP50 = initP50;
  double bestP75 = initP75;
  for (int i = -10; i <= 10; ++i) {
    const double cand = minor0 + i * 0.008;
    double p50 = 0.0, p75 = 0.0;
    if (!evalMinor(cand, p50, p75)) continue;
    if (p50 < bestP50) {
      bestP50 = p50;
      bestP75 = p75;
      bestMinor = cand;
    }
  }
  for (double stepFine : {0.002, 0.0005}) {
    const double c0 = bestMinor;
    for (int i = -4; i <= 4; ++i) {
      const double cand = std::clamp(c0 + i * stepFine, minor0 - ROLL_MAX_DELTA_MINOR, minor0 + ROLL_MAX_DELTA_MINOR);
      double p50 = 0.0, p75 = 0.0;
      if (!evalMinor(cand, p50, p75)) continue;
      if (p50 < bestP50) {
        bestP50 = p50;
        bestP75 = p75;
        bestMinor = cand;
      }
    }
  }

  const double deltaMinor = std::fabs(bestMinor - minor0);
  if (deltaMinor < ROLL_MIN_DELTA_MINOR ||
      bestP50 > ROLL_MAX_FINAL_MAD_MM ||
      bestP50 > initP50 * 0.55 ||
      bestP75 > initP75 * 0.65) {
    return false;
  }

  const double majorNew = majorSign * std::sqrt(std::max(0.25, 1.0 - bestMinor * bestMinor - nz0 * nz0));
  const double nxNew = verticalStripe ? majorNew : bestMinor;
  const double nyNew = verticalStripe ? bestMinor : majorNew;

  PlaneModel refined = initial;
  refined.nx = nxNew;
  refined.ny = nyNew;
  refined.nz = nz0;
  refined.dMm = initial.dMm;
  refined.residualMadMm = bestP50;

  outRes = RefinementResult{};
  outRes.initialPlane = initial;
  outRes.refinedPlane = refined;
  outRes.initialErrorMm = initP50;
  outRes.refinedErrorMm = bestP50;
  outRes.viewAngleSpanDeg = yawSpanDeg;
  outRes.clusterCount = static_cast<int>(samples.size());
  return true;
}

// VioLaserPlaneRefiner.refinePostGlobalBaInternal(...)
bool refinePostGlobalBaInternal(
    const std::vector<InputFrameView> &frames,
    bool liveCalibrationMode,
    const float *baPointsWorldM,
    int nBaWorldPts,
    RefinementResult &outRes,
    std::string *diagOut) {
  const int numFrames = static_cast<int>(frames.size());
  const int minFrames = liveCalibrationMode ? 20 : 24;
  char msgBuf[256];
  if (numFrames < minFrames) {
    if (diagOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "few_frames(%d)", numFrames);
      diagOut->append(msgBuf);
    }
    return false;
  }

  PlaneModel initial;
  if (!fitInitialPlaneMm(frames, initial)) {
    if (diagOut) diagOut->append("init_plane_null");
    return false;
  }
  if (initial.residualMadMm > MAX_INITIAL_PLANE_MAD_MM) {
    if (diagOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "init_mad_high(%.1f)", initial.residualMadMm);
      diagOut->append(msgBuf);
    }
    return false;
  }

  const double maxZFilterM = std::min(1.25, std::max(0.90, initial.baselineMm() * 0.008));
  const double maxZProjM = std::max(1.05, maxZFilterM + 0.15);
  const bool sortVertical = std::fabs(initial.nx) >= std::fabs(initial.ny);

  const int fStep = std::max(1, (numFrames + 479) / 480);
  const int maxFrames = (numFrames + fStep - 1) / fStep + 1;
  std::vector<double> fR(static_cast<size_t>(maxFrames) * 9u);
  std::vector<double> fT(static_cast<size_t>(maxFrames) * 3u);
  std::vector<double> fAzDeg(maxFrames);
  std::vector<uint8_t> fHasVert(maxFrames, 0);
  std::vector<int> fVertSec(maxFrames, 0);
  int nF = 0;

  constexpr int maxRaysPerSector = 240;
  constexpr int maxVertRays = maxRaysPerSector * 12;
  constexpr int maxHorizRays = maxRaysPerSector * 12;

  std::vector<float> vRx(maxVertRays), vRy(maxVertRays);
  std::vector<float> vRmx(maxVertRays), vRmy(maxVertRays), vRmz(maxVertRays);
  std::vector<float> vVdx(maxVertRays), vVdy(maxVertRays), vVdz(maxVertRays);
  std::vector<float> vRxA(maxVertRays), vRyA(maxVertRays);
  std::vector<float> vRmxA(maxVertRays), vRmyA(maxVertRays), vRmzA(maxVertRays);
  std::vector<float> vVdxA(maxVertRays), vVdyA(maxVertRays), vVdzA(maxVertRays);
  std::vector<float> vRxB(maxVertRays), vRyB(maxVertRays);
  std::vector<float> vRmxB(maxVertRays), vRmyB(maxVertRays), vRmzB(maxVertRays);
  std::vector<float> vVdxB(maxVertRays), vVdyB(maxVertRays), vVdzB(maxVertRays);
  std::vector<int> vFrame(maxVertRays), vSec(maxVertRays);
  int vSecCount[12]{};
  int nVert = 0;

  std::vector<float> hRx(maxHorizRays), hRy(maxHorizRays);
  std::vector<float> hRmx(maxHorizRays), hRmy(maxHorizRays), hRmz(maxHorizRays);
  std::vector<float> hVdx(maxHorizRays), hVdy(maxHorizRays), hVdz(maxHorizRays);
  std::vector<int> hFrame(maxHorizRays), hSec(maxHorizRays);
  int hSecCount[12]{};
  int nHoriz = 0;
  uint32_t horizSecMask = 0u;

  int sortIdx[512];
  float camX[512], camY[512], camZ[512];
  float preRxTmp[512], preRyTmp[512];
  float rmxTmp[512], rmyTmp[512], rmzTmp[512];
  float vdxTmp[512], vdyTmp[512], vdzTmp[512];
  double rsInv4[4];
  double rsRot3[3];
  double wX[512], wY[512], wZ[512];
  int vertIdxTmp[512];
  int vertSortedPosTmp[512];
  int horizIdxTmp[512];

  const int expectedPerSec = std::max(1, maxFrames / 10);
  constexpr int maxVertPerFrame = 24;
  const int maxHorizPerFrame = std::clamp(maxRaysPerSector / expectedPerSec, 6, 22);
  const float maxZFilterF = static_cast<float>(maxZFilterM);

  for (int fi = 0; fi < numFrames && nF < maxFrames; fi += fStep) {
    const InputFrameView &f = frames[fi];
    const float *pts = f.ptsCamM;
    const int pc = f.pointCount;
    if (pc < MIN_POINTS_PER_FRAME || !pts) continue;
    const double azHorizNorm = std::hypot(f.r[6], f.r[7]);
    if (azHorizNorm < 0.15) continue;
    const double az = std::atan2(f.r[7], f.r[6]);
    const int sec = std::clamp(static_cast<int>((az + kPi) / (2.0 * kPi / 12.0)), 0, 11);

    const int pStride = std::max(1, (pc + 511) / 512);
    int m = 0;
    for (int pi = 0; pi < pc && m < 512; pi += pStride) {
      const float x = pts[pi * 3];
      const float y = pts[pi * 3 + 1];
      const float z = pts[pi * 3 + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < 0.08f || z > maxZFilterF) continue;
      camX[m] = x;
      camY[m] = y;
      camZ[m] = z;
      if (f.tw.active &&
          f.tw.invertMidToPreRs(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z), 1.0, rsInv4)) {
        const double prx = rsInv4[0] / rsInv4[2];
        const double pry = rsInv4[1] / rsInv4[2];
        const double dt = rsInv4[3];
        f.tw.rotateRay(prx, pry, 1.0, dt, rsRot3);
        preRxTmp[m] = static_cast<float>(prx);
        preRyTmp[m] = static_cast<float>(pry);
        rmxTmp[m] = static_cast<float>(rsRot3[0]);
        rmyTmp[m] = static_cast<float>(rsRot3[1]);
        rmzTmp[m] = static_cast<float>(rsRot3[2]);
        vdxTmp[m] = static_cast<float>(f.tw.velXMps * dt);
        vdyTmp[m] = static_cast<float>(f.tw.velYMps * dt);
        vdzTmp[m] = static_cast<float>(f.tw.velZMps * dt);
      } else {
        const float prx = x / z;
        const float pry = y / z;
        preRxTmp[m] = prx;
        preRyTmp[m] = pry;
        rmxTmp[m] = prx;
        rmyTmp[m] = pry;
        rmzTmp[m] = 1.0f;
        vdxTmp[m] = 0.0f;
        vdyTmp[m] = 0.0f;
        vdzTmp[m] = 0.0f;
      }
      sortIdx[m] = m;
      m++;
    }
    if (m < 8) continue;

    for (int i = 1; i < m; ++i) {
      const int key = sortIdx[i];
      const float kCoord = sortVertical ? preRyTmp[key] : preRxTmp[key];
      int j = i - 1;
      while (j >= 0) {
        const int sj = sortIdx[j];
        const float sCoord = sortVertical ? preRyTmp[sj] : preRxTmp[sj];
        if (sCoord <= kCoord) break;
        sortIdx[j + 1] = sj;
        j--;
      }
      sortIdx[j + 1] = key;
    }

    for (int i = 0; i < m; ++i) {
      const int k = sortIdx[i];
      const double dx = static_cast<double>(camX[k]) - f.t[0];
      const double dy = static_cast<double>(camY[k]) - f.t[1];
      const double dz = static_cast<double>(camZ[k]) - f.t[2];
      wX[i] = f.r[0] * dx + f.r[3] * dy + f.r[6] * dz;
      wY[i] = f.r[1] * dx + f.r[4] * dy + f.r[7] * dz;
      wZ[i] = f.r[2] * dx + f.r[5] * dy + f.r[8] * dz;
    }

    int vCnt = 0;
    int hCnt = 0;
    for (int i = 2; i < m - 2; ++i) {
      int off = 2;
      double ddx = wX[i + 2] - wX[i - 2];
      double ddy = wY[i + 2] - wY[i - 2];
      double ddz = wZ[i + 2] - wZ[i - 2];
      double dist = std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
      if (dist > 0.024) {
        off = 1;
        ddx = wX[i + 1] - wX[i - 1];
        ddy = wY[i + 1] - wY[i - 1];
        ddz = wZ[i + 1] - wZ[i - 1];
        dist = std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
      }
      if (dist < 0.002 || dist > 0.036) continue;
      const double slopeZ = std::fabs(ddz) / dist;
      const int orig = sortIdx[i];
      if (slopeZ >= 0.45) {
        vertSortedPosTmp[vCnt] = (i << 2) | off;
        vertIdxTmp[vCnt++] = orig;
      } else if (slopeZ <= 0.18) {
        horizIdxTmp[hCnt++] = orig;
      }
    }
    if (vCnt == 0 && hCnt == 0) continue;

    bool addedAny = false;
    bool addedVert = false;
    const int vRoom = std::min(maxVertPerFrame, std::min(maxRaysPerSector - vSecCount[sec], maxVertRays - nVert));
    if (vCnt > 0 && vRoom > 0) {
      const int keepV = std::min(vCnt, vRoom);
      for (int q = 0; q < keepV; ++q) {
        const int idxInTmp = (q * vCnt) / keepV;
        const int orig = vertIdxTmp[idxInTmp];
        const int enc = vertSortedPosTmp[idxInTmp];
        const int sPos = enc >> 2;
        const int off = enc & 3;
        const int origA = sortIdx[sPos - off];
        const int origB = sortIdx[sPos + off];
        vRx[nVert] = preRxTmp[orig];
        vRy[nVert] = preRyTmp[orig];
        vRmx[nVert] = rmxTmp[orig];
        vRmy[nVert] = rmyTmp[orig];
        vRmz[nVert] = rmzTmp[orig];
        vVdx[nVert] = vdxTmp[orig];
        vVdy[nVert] = vdyTmp[orig];
        vVdz[nVert] = vdzTmp[orig];
        vRxA[nVert] = preRxTmp[origA];
        vRyA[nVert] = preRyTmp[origA];
        vRmxA[nVert] = rmxTmp[origA];
        vRmyA[nVert] = rmyTmp[origA];
        vRmzA[nVert] = rmzTmp[origA];
        vVdxA[nVert] = vdxTmp[origA];
        vVdyA[nVert] = vdyTmp[origA];
        vVdzA[nVert] = vdzTmp[origA];
        vRxB[nVert] = preRxTmp[origB];
        vRyB[nVert] = preRyTmp[origB];
        vRmxB[nVert] = rmxTmp[origB];
        vRmyB[nVert] = rmyTmp[origB];
        vRmzB[nVert] = rmzTmp[origB];
        vVdxB[nVert] = vdxTmp[origB];
        vVdyB[nVert] = vdyTmp[origB];
        vVdzB[nVert] = vdzTmp[origB];
        vFrame[nVert] = nF;
        vSec[nVert] = sec;
        nVert++;
      }
      vSecCount[sec] += keepV;
      addedVert = true;
      addedAny = true;
    }

    const int hRoom = std::min(maxHorizPerFrame, std::min(maxRaysPerSector - hSecCount[sec], maxHorizRays - nHoriz));
    if (hCnt > 0 && hRoom > 0) {
      const int keepH = std::min(hCnt, hRoom);
      for (int q = 0; q < keepH; ++q) {
        const int orig = horizIdxTmp[(q * hCnt) / keepH];
        hRx[nHoriz] = preRxTmp[orig];
        hRy[nHoriz] = preRyTmp[orig];
        hRmx[nHoriz] = rmxTmp[orig];
        hRmy[nHoriz] = rmyTmp[orig];
        hRmz[nHoriz] = rmzTmp[orig];
        hVdx[nHoriz] = vdxTmp[orig];
        hVdy[nHoriz] = vdyTmp[orig];
        hVdz[nHoriz] = vdzTmp[orig];
        hFrame[nHoriz] = nF;
        hSec[nHoriz] = sec;
        nHoriz++;
      }
      hSecCount[sec] += keepH;
      horizSecMask |= (1u << sec);
      addedAny = true;
    }

    if (addedAny) {
      std::memcpy(&fR[static_cast<size_t>(nF) * 9u], f.r, 9u * sizeof(double));
      std::memcpy(&fT[static_cast<size_t>(nF) * 3u], f.t, 3u * sizeof(double));
      fAzDeg[nF] = az * kRadToDeg;
      fHasVert[nF] = addedVert ? 1 : 0;
      fVertSec[nF] = sec;
      nF++;
    }
  }

  uint32_t validVertSecMask = 0u;
  int vertSectors = 0;
  for (int s = 0; s < 12; ++s) {
    if (vSecCount[s] >= POSTBA_MIN_VERT_RAYS_PER_SECTOR) {
      validVertSecMask |= (1u << s);
      vertSectors++;
    }
  }
  if (nF < 16 || nVert < 120 || vertSectors < 3) {
    if (diagOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "low_vert(f=%d,v=%d,sec=%d)", nF, nVert, vertSectors);
      diagOut->append(msgBuf);
    }
    return false;
  }

  double exactSpanDeg = 0.0;
  for (int i = 0; i < nF; ++i) {
    if (!fHasVert[i] || (validVertSecMask & (1u << fVertSec[i])) == 0u) continue;
    const double ai = fAzDeg[i];
    for (int j = i + 1; j < nF; ++j) {
      if (!fHasVert[j] || (validVertSecMask & (1u << fVertSec[j])) == 0u) continue;
      double diff = std::fabs(ai - fAzDeg[j]);
      if (diff > 180.0) diff = 360.0 - diff;
      if (diff > exactSpanDeg) exactSpanDeg = diff;
    }
  }
  const double spanDeg = exactSpanDeg;
  if (spanDeg < POSTBA_MIN_AZIMUTH_SPAN_DEG) {
    if (diagOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "low_vspan(%.0fdeg,v=%d,sec=%d)", spanDeg, nVert, vertSectors);
      diagOut->append(msgBuf);
    }
    return false;
  }

  int horizSectors = 0;
  for (int s = 0; s < 12; ++s) {
    if ((horizSecMask & (1u << s)) != 0u) horizSectors++;
  }
  const bool hasHorizConstraint = (nHoriz >= 120 && horizSectors >= 3);

  const Eigen::Vector3d n0(initial.nx, initial.ny, initial.nz);
  Eigen::Vector3d u(-n0.z() * n0.x(), -n0.z() * n0.y(), 1.0 - n0.z() * n0.z());
  const double uLen = u.norm();
  if (uLen < 1e-4) u = Eigen::Vector3d::UnitX();
  else u /= uLen;
  const Eigen::Vector3d v = n0.cross(u);

  auto planeNormal = [&](double alphaDeg, double betaDeg) -> Eigen::Vector3d {
    const double ta = std::tan(alphaDeg * kDegToRad);
    const double tb = std::tan(betaDeg * kDegToRad);
    return (n0 + ta * u + tb * v).normalized();
  };
  auto normalAngleFromInitialDeg = [&](const Eigen::Vector3d &nVec) -> double {
    return std::acos(std::clamp(n0.dot(nVec), -1.0, 1.0)) * kRadToDeg;
  };

  constexpr int hashCap = 4096;
  constexpr uint32_t hashMask = static_cast<uint32_t>(hashCap - 1);
  std::vector<int> hEpoch(hashCap, 0);
  std::vector<int> hHead(hashCap, -1);
  std::vector<int> nextIdx(std::max(maxVertRays, maxHorizRays), -1);
  int gridEpoch = 0;

  std::vector<double> vwX(maxVertRays), vwY(maxVertRays), vwZ(maxVertRays);
  std::vector<int> vwSec(maxVertRays), vwSrc(maxVertRays);

  std::vector<double> hwX(maxHorizRays), hwY(maxHorizRays), hwZ(maxHorizRays);
  std::vector<int> hwSec(maxHorizRays), hwSrc(maxHorizRays);

  double distScratch[640];
  double scoreOut[8];
  int lastNv = 0;
  const double d0 = initial.baselineMm();

  BaLaserAnchors baAnchors;
  const bool hasBaAnchors = collectBaLaserAnchors(
      frames, initial, baPointsWorldM, nBaWorldPts, maxZFilterM, sortVertical, baAnchors) &&
      baAnchors.count >= MIN_BA_ANCHORS;
  const int nBaAnchors = hasBaAnchors ? baAnchors.count : 0;
  std::vector<double> baAbsScratch(hasBaAnchors ? nBaAnchors : 0);
  std::vector<double> baSignedScratch(hasBaAnchors ? nBaAnchors : 0);

  auto evalBaDepthScoreMm = [&](const Eigen::Vector3d &nVec, double baselineMm) -> double {
    if (!hasBaAnchors) return std::numeric_limits<double>::quiet_NaN();
    const double scale = baAnchors.depthToPlaneScale;
    const int cnt = baAnchors.count;
    double sum = 0.0;
    double wSum = 0.0;
    int valid = 0;
    constexpr double eps = 0.15;
    constexpr double eps2 = eps * eps;
    for (int k = 0; k < cnt; ++k) {
      const double den = nVec.x() * static_cast<double>(baAnchors.rx[k]) +
          nVec.y() * static_cast<double>(baAnchors.ry[k]) + nVec.z();
      if (den <= 0.03) continue;
      const double zLasMm = baselineMm / den;
      if (!std::isfinite(zLasMm) || zLasMm < 50.0 || zLasMm > 1500.0) continue;
      const double rEq = (zLasMm - static_cast<double>(baAnchors.zBaMm[k])) * scale;
      const double wk = static_cast<double>(baAnchors.weights[k]);
      sum += wk * (std::sqrt(rEq * rEq + eps2) - eps);
      wSum += wk;
      valid++;
    }
    if (valid < (cnt * 90) / 100 || wSum <= 1e-6) return std::numeric_limits<double>::infinity();
    return sum / wSum;
  };

  auto evalBaDepthStatsMm = [&](const Eigen::Vector3d &nVec, double baselineMm) -> std::pair<double, double> {
    const double nanVal = std::numeric_limits<double>::quiet_NaN();
    if (!hasBaAnchors) return {nanVal, nanVal};
    const int cnt = baAnchors.count;
    int w = 0;
    for (int k = 0; k < cnt; ++k) {
      const double den = nVec.x() * static_cast<double>(baAnchors.rx[k]) +
          nVec.y() * static_cast<double>(baAnchors.ry[k]) + nVec.z();
      if (den <= 0.03) continue;
      const double zLasMm = baselineMm / den;
      if (!std::isfinite(zLasMm) || zLasMm < 50.0 || zLasMm > 1500.0) continue;
      const double dz = zLasMm - static_cast<double>(baAnchors.zBaMm[k]);
      baSignedScratch[w] = dz;
      baAbsScratch[w] = std::fabs(dz);
      w++;
    }
    if (w < MIN_BA_ANCHORS) return {nanVal, nanVal};
    std::sort(baAbsScratch.begin(), baAbsScratch.begin() + w);
    std::sort(baSignedScratch.begin(), baSignedScratch.begin() + w);
    return {baAbsScratch[w / 2], baSignedScratch[w / 2]};
  };

  auto projectSubset = [&](
      const std::vector<float> &rxArr, const std::vector<float> &ryArr,
      const std::vector<float> &rmxArr, const std::vector<float> &rmyArr, const std::vector<float> &rmzArr,
      const std::vector<float> &vdxArr, const std::vector<float> &vdyArr, const std::vector<float> &vdzArr,
      const std::vector<int> &frameArr, const std::vector<int> &secArr, int count,
      const Eigen::Vector3d &nVec, double dM,
      std::vector<double> &outX, std::vector<double> &outY, std::vector<double> &outZ,
      std::vector<int> &outSec, std::vector<int> &outSrc) -> int {
    int outN = 0;
    for (int i = 0; i < count; ++i) {
      const double rx = static_cast<double>(rxArr[i]);
      const double ry = static_cast<double>(ryArr[i]);
      const double den = nVec.x() * rx + nVec.y() * ry + nVec.z();
      if (den <= 0.03) continue;
      const double z = dM / den;
      if (!std::isfinite(z) || z < 0.07 || z > maxZProjM) continue;
      const int f = frameArr[i];
      const size_t ro = static_cast<size_t>(f) * 9u;
      const size_t to = static_cast<size_t>(f) * 3u;
      const double xc = static_cast<double>(rmxArr[i]) * z + static_cast<double>(vdxArr[i]) - fT[to];
      const double yc = static_cast<double>(rmyArr[i]) * z + static_cast<double>(vdyArr[i]) - fT[to + 1];
      const double dz = static_cast<double>(rmzArr[i]) * z + static_cast<double>(vdzArr[i]) - fT[to + 2];
      outX[outN] = (fR[ro] * xc + fR[ro + 3] * yc + fR[ro + 6] * dz) * 1000.0;
      outY[outN] = (fR[ro + 1] * xc + fR[ro + 4] * yc + fR[ro + 7] * dz) * 1000.0;
      outZ[outN] = (fR[ro + 2] * xc + fR[ro + 5] * yc + fR[ro + 8] * dz) * 1000.0;
      outSec[outN] = secArr[i];
      outSrc[outN] = i;
      outN++;
    }
    return outN;
  };

  const double maxBaselineDeltaMm = liveCalibrationMode ? LIVE_ORBIT_MAX_BASELINE_DELTA_MM : POSTBA_MAX_BASELINE_DELTA_MM;
  const double maxNormalAngleDeg = liveCalibrationMode ? LIVE_ORBIT_MAX_NORMAL_ANGLE_DEG : POSTBA_MAX_NORMAL_ANGLE_DEG;
  const double maxYawDeg = liveCalibrationMode ? LIVE_ORBIT_MAX_YAW_DEG : POSTBA_MAX_YAW_DEG;
  const double maxRollDeg = liveCalibrationMode ? LIVE_ORBIT_MAX_ROLL_DEG : POSTBA_MAX_ROLL_DEG;

  auto evalContinuousCrossView = [&](double alphaDeg, double betaDeg, double baselineMm) -> double {
    const double infVal = std::numeric_limits<double>::infinity();
    const double nanVal = std::numeric_limits<double>::quiet_NaN();
    scoreOut[0] = infVal;
    scoreOut[1] = infVal;
    scoreOut[2] = infVal;
    scoreOut[3] = 0.0;
    scoreOut[4] = 0.0;
    scoreOut[5] = 0.0;
    scoreOut[6] = nanVal;
    scoreOut[7] = infVal;

    if (baselineMm < MIN_BASELINE_MM || baselineMm > MAX_BASELINE_MM) return infVal;
    if (std::fabs(baselineMm - d0) > maxBaselineDeltaMm + 1e-6) return infVal;
    const Eigen::Vector3d nVec = planeNormal(alphaDeg, betaDeg);
    if (normalAngleFromInitialDeg(nVec) > maxNormalAngleDeg + 1e-6) return infVal;
    const double dM = baselineMm * 0.001;

    const int nv = projectSubset(
        vRx, vRy, vRmx, vRmy, vRmz, vVdx, vVdy, vVdz,
        vFrame, vSec, nVert, nVec, dM, vwX, vwY, vwZ, vwSec, vwSrc);
    lastNv = nv;
    if (nv < std::max(100, (nVert * 70) / 100)) return infVal;

    constexpr double invCellV = 1.0 / 30.0;
    gridEpoch++;
    for (int i = 0; i < nv; ++i) {
      const auto ix = static_cast<uint32_t>(static_cast<int32_t>(std::floor(vwX[i] * invCellV)));
      const auto iy = static_cast<uint32_t>(static_cast<int32_t>(std::floor(vwY[i] * invCellV)));
      const auto iz = static_cast<uint32_t>(static_cast<int32_t>(std::floor(vwZ[i] * invCellV)));
      const uint32_t slot = ((ix * 73856093u) ^ (iy * 19349663u) ^ (iz * 83492791u)) & hashMask;
      nextIdx[i] = (hEpoch[slot] == gridEpoch) ? hHead[slot] : -1;
      hEpoch[slot] = gridEpoch;
      hHead[slot] = i;
    }

    const int qCountV = std::min(600, nv);
    constexpr double maxD2V = 30.0 * 30.0;
    constexpr double diskRadiusMm = 6.0;
    int matchedNormV = 0;
    int matchedAllV = 0;
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    int normOrientN = 0;

    for (int q = 0; q < qCountV; ++q) {
      const int qi = (q * nv) / qCountV;
      const double qx = vwX[qi], qy = vwY[qi], qz = vwZ[qi];
      const int qs = vwSec[qi];
      const int src = vwSrc[qi];
      const int qFrame = vFrame[src];

      bool hasT1 = false;
      double t1x = 0.0, t1y = 0.0, t1z = 0.0;
      const double rxA = static_cast<double>(vRxA[src]), ryA = static_cast<double>(vRyA[src]);
      const double rxB = static_cast<double>(vRxB[src]), ryB = static_cast<double>(vRyB[src]);
      const double denA = nVec.x() * rxA + nVec.y() * ryA + nVec.z();
      const double denB = nVec.x() * rxB + nVec.y() * ryB + nVec.z();
      if (denA > 0.03 && denB > 0.03) {
        const double zA = dM / denA;
        const double zB = dM / denB;
        if (zA >= 0.07 && zA <= maxZProjM && zB >= 0.07 && zB <= maxZProjM) {
          const size_t ro = static_cast<size_t>(qFrame) * 9u;
          const double dcx = (static_cast<double>(vRmxB[src]) * zB + static_cast<double>(vVdxB[src])) -
              (static_cast<double>(vRmxA[src]) * zA + static_cast<double>(vVdxA[src]));
          const double dcy = (static_cast<double>(vRmyB[src]) * zB + static_cast<double>(vVdyB[src])) -
              (static_cast<double>(vRmyA[src]) * zA + static_cast<double>(vVdyA[src]));
          const double dcz = (static_cast<double>(vRmzB[src]) * zB + static_cast<double>(vVdzB[src])) -
              (static_cast<double>(vRmzA[src]) * zA + static_cast<double>(vVdzA[src]));
          t1x = fR[ro] * dcx + fR[ro + 3] * dcy + fR[ro + 6] * dcz;
          t1y = fR[ro + 1] * dcx + fR[ro + 4] * dcy + fR[ro + 7] * dcz;
          t1z = fR[ro + 2] * dcx + fR[ro + 5] * dcy + fR[ro + 8] * dcz;
          const double t1l = std::sqrt(t1x * t1x + t1y * t1y + t1z * t1z);
          if (t1l > 1e-4) {
            t1x /= t1l;
            t1y /= t1l;
            t1z /= t1l;
            hasT1 = true;
          }
        }
      }

      const int32_t ix0 = static_cast<int32_t>(std::floor(qx * invCellV));
      const int32_t iy0 = static_cast<int32_t>(std::floor(qy * invCellV));
      const int32_t iz0 = static_cast<int32_t>(std::floor(qz * invCellV));
      double bestD2 = maxD2V;
      int bestCrossJ = -1;
      double bestSameD2 = 14.0 * 14.0;
      bool hasNormal = false;
      double nwx = 0.0, nwy = 0.0, nwz = 0.0;

      for (int dz = -1; dz <= 1; ++dz) {
        const uint32_t hz = static_cast<uint32_t>(iz0 + dz) * 83492791u;
        for (int dy = -1; dy <= 1; ++dy) {
          const uint32_t hyz = (static_cast<uint32_t>(iy0 + dy) * 19349663u) ^ hz;
          for (int dx = -1; dx <= 1; ++dx) {
            const uint32_t slot = ((static_cast<uint32_t>(ix0 + dx) * 73856093u) ^ hyz) & hashMask;
            if (hEpoch[slot] != gridEpoch) continue;
            int j = hHead[slot];
            while (j >= 0) {
              const int diff = std::abs(qs - vwSec[j]);
              const int sep = std::min(diff, 12 - diff);
              if (sep >= 1 && sep <= 3) {
                const double ex = vwX[j] - qx;
                const double ey = vwY[j] - qy;
                const double ez = vwZ[j] - qz;
                const double d2 = ex * ex + ey * ey + ez * ez;
                if (d2 < bestD2) {
                  bestD2 = d2;
                  bestCrossJ = j;
                }
              } else if (sep == 0 && hasT1 && vFrame[vwSrc[j]] != qFrame) {
                const double ex = vwX[j] - qx;
                const double ey = vwY[j] - qy;
                const double ez = vwZ[j] - qz;
                const double d2 = ex * ex + ey * ey + ez * ez;
                if (d2 > 2.2 * 2.2 && d2 < bestSameD2) {
                  const double cx = t1y * ez - t1z * ey;
                  const double cy = t1z * ex - t1x * ez;
                  const double cz = t1x * ey - t1y * ex;
                  const double c2 = cx * cx + cy * cy + cz * cz;
                  if (c2 >= 0.2025 * d2) {
                    const double cl = std::sqrt(c2);
                    nwx = cx / cl;
                    nwy = cy / cl;
                    nwz = cz / cl;
                    bestSameD2 = d2;
                    hasNormal = true;
                  }
                }
              }
              j = nextIdx[j];
            }
          }
        }
      }

      if (bestCrossJ >= 0) {
        if (hasNormal) {
          const double ex = vwX[bestCrossJ] - qx;
          const double ey = vwY[bestCrossJ] - qy;
          const double ez = vwZ[bestCrossJ] - qz;
          const double dNorm = std::fabs(ex * nwx + ey * nwy + ez * nwz);
          const double dTang = std::sqrt(std::max(0.0, bestD2 - dNorm * dNorm));
          const double dExcess = std::max(0.0, dTang - diskRadiusMm);
          distScratch[matchedNormV++] = std::hypot(dNorm, dExcess);
          const double hLen = std::hypot(nwx, nwy);
          if (hLen > 0.35) {
            const double uxn = nwx / hLen;
            const double uyn = nwy / hLen;
            sxx += uxn * uxn;
            sxy += uxn * uyn;
            syy += uyn * uyn;
            normOrientN++;
          }
        }
        matchedAllV++;
      }
    }

    if (matchedNormV < 60 || matchedAllV < 80) return infVal;
    double wallMinorEig = 0.0;
    if (normOrientN >= 40) {
      const double mxx = sxx / normOrientN;
      const double mxy = sxy / normOrientN;
      const double myy = syy / normOrientN;
      const double disc = std::sqrt((mxx - myy) * (mxx - myy) + 4.0 * mxy * mxy);
      wallMinorEig = std::max(0.0, 0.5 * (1.0 - disc));
    }
    std::sort(distScratch, distScratch + matchedNormV);
    const int keepV = std::max(40, (matchedNormV * 70) / 100);
    double sumV = 0.0;
    for (int i = 0; i < keepV; ++i) sumV += distScratch[i];
    const double vScore = sumV / keepV;

    double hScore = nanVal;
    int matchedHCount = 0;
    if (hasHorizConstraint) {
      const int nh = projectSubset(
          hRx, hRy, hRmx, hRmy, hRmz, hVdx, hVdy, hVdz,
          hFrame, hSec, nHoriz, nVec, dM, hwX, hwY, hwZ, hwSec, hwSrc);
      if (nh < std::max(80, (nHoriz * 70) / 100)) return infVal;
      constexpr double invCellH = 1.0 / 14.0;
      gridEpoch++;
      for (int i = 0; i < nh; ++i) {
        const auto ix = static_cast<uint32_t>(static_cast<int32_t>(std::floor(hwX[i] * invCellH)));
        const auto iy = static_cast<uint32_t>(static_cast<int32_t>(std::floor(hwY[i] * invCellH)));
        const uint32_t slot = ((ix * 73856093u) ^ (iy * 19349663u)) & hashMask;
        nextIdx[i] = (hEpoch[slot] == gridEpoch) ? hHead[slot] : -1;
        hEpoch[slot] = gridEpoch;
        hHead[slot] = i;
      }
      const int qCountH = std::min(600, nh);
      constexpr double maxXy2 = 12.0 * 12.0;
      int matchedH = 0;
      for (int q = 0; q < qCountH; ++q) {
        const int qi = (q * nh) / qCountH;
        const double qx = hwX[qi], qy = hwY[qi], qz = hwZ[qi];
        const int qs = hwSec[qi];
        const int32_t ix0 = static_cast<int32_t>(std::floor(qx * invCellH));
        const int32_t iy0 = static_cast<int32_t>(std::floor(qy * invCellH));
        double bestXy2 = maxXy2;
        double bestDz = nanVal;
        for (int dy = -1; dy <= 1; ++dy) {
          const uint32_t hy = static_cast<uint32_t>(iy0 + dy) * 19349663u;
          for (int dx = -1; dx <= 1; ++dx) {
            const uint32_t slot = ((static_cast<uint32_t>(ix0 + dx) * 73856093u) ^ hy) & hashMask;
            if (hEpoch[slot] != gridEpoch) continue;
            int j = hHead[slot];
            while (j >= 0) {
              const int diff = std::abs(qs - hwSec[j]);
              const int sep = std::min(diff, 12 - diff);
              if (sep >= 2) {
                const double adz = std::fabs(qz - hwZ[j]);
                if (adz < 25.0) {
                  const double ex = qx - hwX[j];
                  const double ey = qy - hwY[j];
                  const double xy2 = ex * ex + ey * ey;
                  if (xy2 < bestXy2) {
                    bestXy2 = xy2;
                    bestDz = adz;
                  }
                }
              }
              j = nextIdx[j];
            }
          }
        }
        if (std::isfinite(bestDz)) {
          distScratch[matchedH++] = bestDz;
        }
      }
      if (matchedH < 80) return infVal;
      matchedHCount = matchedH;
      std::sort(distScratch, distScratch + matchedH);
      const int keepH = std::max(40, (matchedH * 75) / 100);
      double sumH = 0.0;
      for (int i = 0; i < keepH; ++i) sumH += distScratch[i];
      hScore = sumH / keepH;
    }

    const double laserCross = std::isfinite(hScore) ? (0.65 * vScore + 0.35 * hScore) : vScore;
    double baScore = nanVal;
    double total = laserCross;
    if (hasBaAnchors) {
      baScore = evalBaDepthScoreMm(nVec, baselineMm);
      if (!std::isfinite(baScore)) return infVal;
      total = 0.50 * laserCross + 0.50 * baScore;
    }
    scoreOut[0] = total;
    scoreOut[1] = vScore;
    scoreOut[2] = hScore;
    scoreOut[3] = static_cast<double>(matchedNormV);
    scoreOut[4] = static_cast<double>(matchedHCount);
    scoreOut[5] = wallMinorEig;
    scoreOut[6] = baScore;
    scoreOut[7] = laserCross;
    return total;
  };

  const double initScore = evalContinuousCrossView(0.0, 0.0, d0);
  const double initV = scoreOut[1];
  const double initH = scoreOut[2];
  const int initMatchedNormV = static_cast<int>(scoreOut[3]);
  const int initMatchedH = static_cast<int>(scoreOut[4]);
  const double initWallMinorEig = scoreOut[5];
  const double initBaScore = scoreOut[6];
  const double initLaserCross = scoreOut[7];
  const Eigen::Vector3d nInit = planeNormal(0.0, 0.0);
  const auto [initBaDepthMadMm, initBaMedSignedMm] = evalBaDepthStatsMm(nInit, d0);

  const bool initAlreadySharp = hasBaAnchors
      ? (initLaserCross < 0.45 && std::fabs(initBaMedSignedMm) < 1.5 && initBaDepthMadMm < 4.5)
      : (initScore < 0.45);
  if (!std::isfinite(initScore) || (!liveCalibrationMode && initAlreadySharp)) return false;
  if (initWallMinorEig < POSTBA_MIN_WALL_NORMAL_EIG) return false;

  double meanRx = 0.0;
  double meanRy = 0.0;
  for (int i = 0; i < nVert; ++i) {
    meanRx += static_cast<double>(vRx[i]);
    meanRy += static_cast<double>(vRy[i]);
  }
  meanRx /= nVert;
  meanRy /= nVert;

  auto canyonScale = [&](double alphaDeg, double betaDeg, double refAlpha, double refBeta) -> double {
    const Eigen::Vector3d nRef = planeNormal(refAlpha, refBeta);
    const double denRef = nRef.x() * meanRx + nRef.y() * meanRy + nRef.z();
    const Eigen::Vector3d nNew = planeNormal(alphaDeg, betaDeg);
    const double denNew = nNew.x() * meanRx + nNew.y() * meanRy + nNew.z();
    return (denRef > 0.05 && denNew > 0.05) ? (denNew / denRef) : 1.0;
  };

  const double dMinBound = std::max(MIN_BASELINE_MM, std::max(d0 * (liveCalibrationMode ? 0.55 : 0.78), d0 - maxBaselineDeltaMm));
  const double dMaxBound = std::min(MAX_BASELINE_MM, std::min(d0 * (liveCalibrationMode ? 1.65 : 1.24), d0 + maxBaselineDeltaMm));
  const double dLo = std::max(dMinBound, d0 * (liveCalibrationMode ? 0.58 : 0.80));
  const double dHi = std::min(dMaxBound, d0 * (liveCalibrationMode ? 1.60 : 1.22));

  double bestScore = initScore;
  double bestAlpha = 0.0;
  double bestBeta = 0.0;
  double bestD = d0;
  double secScore = std::numeric_limits<double>::infinity();
  double secAlpha = 0.0;
  double secBeta = 0.0;
  double secD = d0;

  static constexpr double kOffsetsLive[11] = {-0.32, -0.22, -0.14, -0.07, -0.03, 0.0, 0.03, 0.07, 0.14, 0.22, 0.32};
  static constexpr double kOffsetsPostBa[9] = {-0.15, -0.09, -0.05, -0.02, 0.0, 0.02, 0.05, 0.09, 0.15};
  const double *perpOffsetsFrac = liveCalibrationMode ? kOffsetsLive : kOffsetsPostBa;
  const int nPerpOffsets = liveCalibrationMode ? 11 : 9;
  const double alphaStepDeg = liveCalibrationMode ? 1.0 : 0.6;
  const int alphaSteps = liveCalibrationMode ? 8 : 6;

  auto scanYawBaselineAtBeta = [&](double betaFixed) {
    for (int ai = -alphaSteps; ai <= alphaSteps; ++ai) {
      const double alpha = ai * alphaStepDeg;
      const double dValley = d0 * canyonScale(alpha, betaFixed, 0.0, 0.0);
      for (int oi = 0; oi < nPerpOffsets; ++oi) {
        const double d = dValley + perpOffsetsFrac[oi] * d0;
        if (d < dLo || d > dHi) continue;
        const double sc = evalContinuousCrossView(alpha, betaFixed, d);
        if (sc < bestScore) {
          if (std::fabs(alpha - bestAlpha) >= 1.2 ||
              std::fabs(d - bestD) >= 3.5 ||
              std::fabs(betaFixed - bestBeta) >= 1.4) {
            secScore = bestScore;
            secAlpha = bestAlpha;
            secBeta = bestBeta;
            secD = bestD;
          }
          bestScore = sc;
          bestAlpha = alpha;
          bestBeta = betaFixed;
          bestD = d;
        } else if (sc < secScore &&
                   (std::fabs(alpha - bestAlpha) >= 1.2 ||
                    std::fabs(d - bestD) >= 3.5 ||
                    std::fabs(betaFixed - bestBeta) >= 1.4)) {
          secScore = sc;
          secAlpha = alpha;
          secBeta = betaFixed;
          secD = d;
        }
      }
    }
  };

  scanYawBaselineAtBeta(0.0);
  const double zeroRollAlpha = bestAlpha;
  const double zeroRollD = bestD;

  double rollBestB = bestBeta;
  double rollBestSc = bestScore;
  for (int bi = -6; bi <= 6; ++bi) {
    const double b = bi * 0.6;
    const double sc = evalContinuousCrossView(bestAlpha, b, bestD);
    if (sc < rollBestSc) {
      rollBestSc = sc;
      rollBestB = b;
    }
  }
  bestBeta = rollBestB;
  bestScore = rollBestSc;

  double roll0BestB = 0.0;
  double roll0BestSc = initScore;
  for (int bi = -6; bi <= 6; ++bi) {
    const double b = bi * 0.6;
    const double sc = evalContinuousCrossView(0.0, b, d0);
    if (sc < roll0BestSc) {
      roll0BestSc = sc;
      roll0BestB = b;
    }
  }
  if (std::fabs(roll0BestB) >= 1.2 && roll0BestSc < initScore * 0.90 && std::fabs(roll0BestB - bestBeta) >= 1.0) {
    scanYawBaselineAtBeta(roll0BestB);
  }

  auto polish3Dof = [&](double startA, double startB, double startD) -> std::array<double, 4> {
    auto evalParam = [&](double a, double b, double dp) -> double {
      if (std::fabs(a) > maxYawDeg || std::fabs(b) > maxRollDeg) {
        return std::numeric_limits<double>::infinity();
      }
      const double d = startD * canyonScale(a, b, startA, startB) + dp;
      if (d < dMinBound || d > dMaxBound) return std::numeric_limits<double>::infinity();
      return evalContinuousCrossView(a, b, d);
    };
    const double stepA = (startA > 2.5) ? -0.55 : 0.55;
    const double stepB = (startB > 2.5) ? -0.60 : 0.60;
    const double stepD = (startD > dMaxBound - 2.0) ? -1.4 : 1.4;
    std::array<Eigen::Vector3d, 4> vx = {
        Eigen::Vector3d(startA, startB, 0.0),
        Eigen::Vector3d(std::clamp(startA + stepA, -maxYawDeg, maxYawDeg), startB, 0.0),
        Eigen::Vector3d(startA, std::clamp(startB + stepB, -maxRollDeg, maxRollDeg), 0.0),
        Eigen::Vector3d(startA, startB, stepD),
    };
    std::array<double, 4> fv;
    for (int i = 0; i < 4; ++i) {
      fv[i] = evalParam(vx[i].x(), vx[i].y(), vx[i].z());
    }
    for (int iter = 0; iter < 60; ++iter) {
      for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 4; ++j) {
          if (fv[j] < fv[i]) {
            std::swap(fv[i], fv[j]);
            std::swap(vx[i], vx[j]);
          }
        }
      }
      const double spreadA = std::max({std::fabs(vx[1].x() - vx[0].x()), std::fabs(vx[2].x() - vx[0].x()), std::fabs(vx[3].x() - vx[0].x())});
      const double spreadB = std::max({std::fabs(vx[1].y() - vx[0].y()), std::fabs(vx[2].y() - vx[0].y()), std::fabs(vx[3].y() - vx[0].y())});
      const double spreadD = std::max({std::fabs(vx[1].z() - vx[0].z()), std::fabs(vx[2].z() - vx[0].z()), std::fabs(vx[3].z() - vx[0].z())});
      if (spreadA < 0.025 && spreadB < 0.03 && spreadD < 0.06) break;

      const Eigen::Vector3d c = (vx[0] + vx[1] + vx[2]) / 3.0;
      const Eigen::Vector3d xr = c + (c - vx[3]);
      const double fr = evalParam(xr.x(), xr.y(), xr.z());
      if (fr < fv[0]) {
        const Eigen::Vector3d xe = c + 2.0 * (xr - c);
        const double fe = evalParam(xe.x(), xe.y(), xe.z());
        if (fe < fr) {
          vx[3] = xe;
          fv[3] = fe;
        } else {
          vx[3] = xr;
          fv[3] = fr;
        }
      } else if (fr < fv[2]) {
        vx[3] = xr;
        fv[3] = fr;
      } else {
        const bool useReflected = fr < fv[3];
        const Eigen::Vector3d xc = useReflected ? (c + 0.5 * (xr - c)) : (c + 0.5 * (vx[3] - c));
        const double fc = evalParam(xc.x(), xc.y(), xc.z());
        if (fc < std::min(fr, fv[3])) {
          vx[3] = xc;
          fv[3] = fc;
        } else {
          for (int i = 1; i < 4; ++i) {
            vx[i] = vx[0] + 0.5 * (vx[i] - vx[0]);
            fv[i] = evalParam(vx[i].x(), vx[i].y(), vx[i].z());
          }
        }
      }
    }
    int bestI = 0;
    for (int i = 1; i < 4; ++i) {
      if (fv[i] < fv[bestI]) bestI = i;
    }
    const double ca = vx[bestI].x();
    const double cb = vx[bestI].y();
    const double cd = std::clamp(startD * canyonScale(ca, cb, startA, startB) + vx[bestI].z(), dMinBound, dMaxBound);
    return {fv[bestI], ca, cb, cd};
  };

  auto polished = polish3Dof(zeroRollAlpha, 0.0, zeroRollD);
  if (std::fabs(bestBeta) > 0.25 || std::fabs(bestAlpha - zeroRollAlpha) > 0.3 || std::fabs(bestD - zeroRollD) > 1.5) {
    const auto altB = polish3Dof(bestAlpha, bestBeta, bestD);
    if (altB[0] < polished[0]) polished = altB;
  }
  if (std::isfinite(secScore) && secScore < initScore) {
    const auto alt = polish3Dof(secAlpha, secBeta, secD);
    if (alt[0] < polished[0]) polished = alt;
  }

  const double finalAlpha = polished[1];
  const double finalBeta = polished[2];
  const double finalD = polished[3];
  const double finalScore = evalContinuousCrossView(finalAlpha, finalBeta, finalD);
  const double finalV = scoreOut[1];
  const double finalH = scoreOut[2];
  const int finalMatchedNormV = static_cast<int>(scoreOut[3]);
  const int finalMatchedH = static_cast<int>(scoreOut[4]);
  const double finalWallMinorEig = scoreOut[5];
  const double finalBaScore = scoreOut[6];
  const double finalLaserCross = scoreOut[7];

  const Eigen::Vector3d nFinal = planeNormal(finalAlpha, finalBeta);
  const auto [finalBaDepthMadMm, finalBaMedSignedMm] = evalBaDepthStatsMm(nFinal, finalD);

  double finalWallXyMinorStdMm = 0.0;
  if (std::isfinite(finalScore) && lastNv >= 40) {
    double meanWx = 0.0, meanWy = 0.0;
    for (int i = 0; i < lastNv; ++i) {
      meanWx += vwX[i];
      meanWy += vwY[i];
    }
    meanWx /= lastNv;
    meanWy /= lastNv;
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (int i = 0; i < lastNv; ++i) {
      const double dxw = vwX[i] - meanWx;
      const double dyw = vwY[i] - meanWy;
      cxx += dxw * dxw;
      cxy += dxw * dyw;
      cyy += dyw * dyw;
    }
    cxx /= lastNv;
    cxy /= lastNv;
    cyy /= lastNv;
    const double discXy = std::sqrt((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy);
    finalWallXyMinorStdMm = std::sqrt(std::max(0.0, 0.5 * (cxx + cyy - discXy)));
  }

  const double normalDeltaDeg = normalAngleFromInitialDeg(nFinal);
  const double baselineDeltaMm = std::fabs(finalD - d0);

  const double maxFinalHorizMm = liveCalibrationMode ? 3.2 : POSTBA_MAX_FINAL_HORIZ_MM;
  const double maxFinalThickMm = liveCalibrationMode ? LIVE_ORBIT_MAX_FINAL_THICK_MM : POSTBA_MAX_FINAL_THICK_MM;
  const double maxFinalVertMm = liveCalibrationMode ? LIVE_ORBIT_MAX_FINAL_VERT_MM : POSTBA_MAX_FINAL_VERT_MM;

  if (!std::isfinite(finalScore) || !std::isfinite(finalV) ||
      baselineDeltaMm > maxBaselineDeltaMm + 1e-6 ||
      normalDeltaDeg > maxNormalAngleDeg + 1e-6 ||
      finalWallMinorEig < POSTBA_MIN_WALL_NORMAL_EIG ||
      finalWallXyMinorStdMm < POSTBA_MIN_WALL_XY_MINOR_STD_MM ||
      finalScore > maxFinalThickMm ||
      finalV > maxFinalVertMm ||
      finalMatchedNormV < std::max(60, (initMatchedNormV * 65) / 100)) {
    if (diagOut) {
      std::snprintf(
          msgBuf, sizeof(msgBuf),
          "gate_fail(sc=%.2f/%.1f,v=%.2f/%.1f,h=%.2f,eig=%.2f,xy=%.1f,mV=%d/%d,dB=%.1f,dN=%.1f)",
          finalScore, maxFinalThickMm, finalV, maxFinalVertMm,
          std::isfinite(finalH) ? finalH : -1.0,
          finalWallMinorEig, finalWallXyMinorStdMm, finalMatchedNormV, initMatchedNormV,
          baselineDeltaMm, normalDeltaDeg);
      diagOut->append(msgBuf);
    }
    return false;
  }

  if (!liveCalibrationMode) {
    const bool standardImproved = finalScore < initScore &&
        finalV <= initV * 0.92 &&
        (initScore - finalScore) >= POSTBA_MIN_IMPROVEMENT_MM &&
        finalScore <= initScore * (1.0 - POSTBA_MIN_IMPROVEMENT_FRAC);
    const bool baBiasCorrected = hasBaAnchors &&
        finalScore < initScore &&
        std::fabs(initBaMedSignedMm) >= 1.5 &&
        std::fabs(finalBaMedSignedMm) <= std::fabs(initBaMedSignedMm) * 0.45 &&
        finalBaScore <= initBaScore * 0.94 &&
        finalV <= initV * 1.05 + 0.10;
    if (!standardImproved && !baBiasCorrected) {
      return false;
    }
    if (hasBaAnchors && finalBaScore > initBaScore * 1.08 + 0.08) {
      return false;
    }
  }

  if (liveCalibrationMode && finalScore > initScore + 0.05) {
    if (diagOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "worse(%.2f>%.2f)", finalScore, initScore);
      diagOut->append(msgBuf);
    }
    return false;
  }

  if (hasHorizConstraint &&
      (!std::isfinite(finalH) ||
       finalH > maxFinalHorizMm ||
       (!liveCalibrationMode && finalH > initH * 1.10 + 0.15) ||
       finalMatchedH < std::max(80, (initMatchedH * 65) / 100))) {
    if (diagOut) {
      std::snprintf(
          msgBuf, sizeof(msgBuf),
          "horiz_fail(h=%.2f/%.1f,sc=%.2f,v=%.2f,mH=%d/%d)",
          std::isfinite(finalH) ? finalH : -1.0, maxFinalHorizMm,
          finalScore, finalV, finalMatchedH, initMatchedH);
      diagOut->append(msgBuf);
    }
    return false;
  }

  if (diagOut) {
    if (hasBaAnchors) {
      std::snprintf(
          msgBuf, sizeof(msgBuf),
          "ok(sc=%.2f,l=%.2f,ba=%.2f[n=%d,z=%.1fmm],v=%.2f,h=%.2f,vN=%d,sec=%d,az=%.0f)",
          finalScore, finalLaserCross, finalBaScore, nBaAnchors, finalBaDepthMadMm,
          finalV, std::isfinite(finalH) ? finalH : -1.0, nVert, vertSectors, spanDeg);
    } else {
      std::snprintf(
          msgBuf, sizeof(msgBuf),
          "ok(sc=%.2f,v=%.2f,h=%.2f,vN=%d,sec=%d,az=%.0f)",
          finalScore, finalV, std::isfinite(finalH) ? finalH : -1.0, nVert, vertSectors, spanDeg);
    }
    diagOut->append(msgBuf);
  }

  const int totalEvaluatedPts = std::max(1, nVert + nHoriz + nBaAnchors);
  const int matchedHorizPts = hasHorizConstraint ? std::clamp(finalMatchedH, 0, nHoriz) : nHoriz;
  const int inlierEvaluatedPts = std::clamp(
      std::clamp(lastNv, 0, nVert) + matchedHorizPts + nBaAnchors,
      1,
      totalEvaluatedPts);

  PlaneModel refined{};
  refined.nx = nFinal.x();
  refined.ny = nFinal.y();
  refined.nz = nFinal.z();
  refined.dMm = -finalD;
  refined.residualMadMm = std::isfinite(finalLaserCross) ? finalLaserCross : finalScore;
  refined.inlierCount = inlierEvaluatedPts;
  refined.zSpanMm = initial.zSpanMm;
  refined.totalPoints = totalEvaluatedPts;
  refined.activeBins = vertSectors;
  refined.framesAccepted = nF;
  refined.azimuthSpanDeg = spanDeg;
  refined.deskMadMm = std::isfinite(finalH) ? finalH : std::numeric_limits<double>::quiet_NaN();

  outRes = RefinementResult{};
  outRes.initialPlane = initial;
  outRes.refinedPlane = refined;
  outRes.initialErrorMm = initScore;
  outRes.refinedErrorMm = finalScore;
  outRes.viewAngleSpanDeg = spanDeg;
  outRes.clusterCount = vertSectors;
  outRes.baAnchorHits = nBaAnchors;
  outRes.baDepthMadMm = finalBaDepthMadMm;
  return true;
}

struct OwnedFrameBatch {
  std::vector<float> pool;
  std::vector<InputFrameView> views;
};

void reprojectViewsForLiveOrbit(
    const std::vector<InputFrameView> &src,
    const PlaneModel &plane,
    OwnedFrameBatch &dst) {
  size_t totalPts = 0;
  for (const auto &f : src) totalPts += static_cast<size_t>(std::max(0, f.pointCount));
  dst.pool.resize(totalPts * 3u);
  dst.views.clear();
  dst.views.reserve(src.size());

  const float nx = static_cast<float>(plane.nx);
  const float ny = static_cast<float>(plane.ny);
  const float nz = static_cast<float>(plane.nz);
  const float negDM = static_cast<float>(-plane.dMm * 0.001);
  size_t cursorPts = 0;
  for (const auto &f : src) {
    float *outPtr = dst.pool.data() + cursorPts * 3u;
    const int kept = reprojectFramePointsSingle(
        f.ptsCamM, f.pointCount, f.tw, nx, ny, nz, negDM, 0.06f, 1.10f, outPtr);
    if (kept >= MIN_POINTS_PER_FRAME) {
      InputFrameView v = f;
      v.ptsCamM = outPtr;
      v.pointCount = kept;
      dst.views.push_back(v);
      cursorPts += static_cast<size_t>(kept);
    }
  }
}

// VioLaserPlaneRefiner.refineLiveOrbit(...)
bool refineLiveOrbitInternal(
    const std::vector<InputFrameView> &frames,
    bool allowWideBootstrap,
    const float *baPointsWorldM,
    int nBaWorldPts,
    RefinementResult &outRes,
    std::string *diagOut) {
  if (static_cast<int>(frames.size()) < 20) {
    if (diagOut) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "few_frames(%zu)", frames.size());
      diagOut->append(buf);
    }
    return false;
  }
  const bool wantBaAnchors = (baPointsWorldM != nullptr && nBaWorldPts >= 10);
  std::string directDiag;
  RefinementResult directRes;
  bool hasDirect = refinePostGlobalBaInternal(
      frames, true, baPointsWorldM, nBaWorldPts, directRes, &directDiag);

  if (hasDirect && wantBaAnchors && directRes.baAnchorHits < MIN_BA_ANCHORS) {
    OwnedFrameBatch repDirect;
    reprojectViewsForLiveOrbit(frames, directRes.refinedPlane, repDirect);
    if (static_cast<int>(repDirect.views.size()) >= 20) {
      std::string reAnchorDiag;
      RefinementResult reAnchored;
      if (refinePostGlobalBaInternal(
              repDirect.views, true, baPointsWorldM, nBaWorldPts, reAnchored, &reAnchorDiag) &&
          reAnchored.baAnchorHits >= MIN_BA_ANCHORS) {
        reAnchored.initialPlane = directRes.initialPlane;
        reAnchored.initialErrorMm = directRes.initialErrorMm;
        directRes = reAnchored;
        directDiag = "reBA+" + reAnchorDiag;
      }
    }
  }

  if (hasDirect &&
      directRes.refinedErrorMm <= LIVE_ORBIT_MAX_FINAL_THICK_MM &&
      (!wantBaAnchors || directRes.baAnchorHits >= MIN_BA_ANCHORS || !allowWideBootstrap)) {
    if (diagOut) diagOut->append(directDiag);
    outRes = directRes;
    return true;
  }
  if (!allowWideBootstrap) {
    if (diagOut) diagOut->append(directDiag);
    if (hasDirect) outRes = directRes;
    return hasDirect;
  }

  RefinementResult wideRes;
  if (!refineOrbit3Dof(frames, wideRes)) {
    if (diagOut) diagOut->append(directDiag);
    if (hasDirect) outRes = directRes;
    return hasDirect;
  }

  OwnedFrameBatch reprojected;
  reprojectViewsForLiveOrbit(frames, wideRes.refinedPlane, reprojected);
  if (static_cast<int>(reprojected.views.size()) < 20) {
    if (diagOut) diagOut->append(directDiag);
    if (hasDirect) outRes = directRes;
    return hasDirect;
  }

  std::string polishDiag;
  RefinementResult polished;
  if (!refinePostGlobalBaInternal(
          reprojected.views, true, baPointsWorldM, nBaWorldPts, polished, &polishDiag)) {
    if (diagOut) {
      diagOut->append("boot(");
      diagOut->append(polishDiag);
      diagOut->push_back(')');
    }
    if (hasDirect) outRes = directRes;
    return hasDirect;
  }

  if (diagOut) {
    diagOut->append("boot+");
    diagOut->append(polishDiag);
  }
  polished.initialPlane = wideRes.initialPlane;
  polished.initialErrorMm = wideRes.initialErrorMm;
  outRes = polished;
  return true;
}

// ---------------- VioOrbitLaserCalibrator Native Helpers ----------------

struct KeyframeDelta6DoF {
  double tsSec;
  double qw, qx, qy, qz;
  double dtx, dty, dtz;
};

std::vector<KeyframeDelta6DoF> parseDeltas6DoF(const double *packed, int countDoubles) {
  std::vector<KeyframeDelta6DoF> out;
  if (!packed || countDoubles < 8) return out;
  const int n = countDoubles / 8;
  out.reserve(n);
  for (int i = 0; i < n; ++i) {
    const int b = i * 8;
    const double ts = packed[b];
    double qw = packed[b + 1];
    double qx = packed[b + 2];
    double qy = packed[b + 3];
    double qz = packed[b + 4];
    const double dx = packed[b + 5];
    const double dy = packed[b + 6];
    const double dz = packed[b + 7];
    if (!std::isfinite(ts) || !std::isfinite(qw) || !std::isfinite(qx) ||
        !std::isfinite(qy) || !std::isfinite(qz) ||
        !std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) {
      continue;
    }
    const double qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (qn < 1e-9) continue;
    const double inv = (qw < 0.0) ? (-1.0 / qn) : (1.0 / qn);
    qw *= inv;
    qx *= inv;
    qy *= inv;
    qz *= inv;
    out.push_back(KeyframeDelta6DoF{ts, qw, qx, qy, qz, dx, dy, dz});
  }
  std::stable_sort(out.begin(), out.end(), [](const KeyframeDelta6DoF &a, const KeyframeDelta6DoF &b) {
    return a.tsSec < b.tsSec;
  });
  return out;
}

KeyframeDelta6DoF interpolateDelta6DoF(const std::vector<KeyframeDelta6DoF> &deltas, double tsSec) {
  if (deltas.size() == 1 || tsSec <= deltas.front().tsSec) return deltas.front();
  if (tsSec >= deltas.back().tsSec) return deltas.back();
  int lo = 0;
  int hi = static_cast<int>(deltas.size()) - 1;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (deltas[mid].tsSec <= tsSec) lo = mid;
    else hi = mid;
  }
  const KeyframeDelta6DoF &a = deltas[lo];
  const KeyframeDelta6DoF &b = deltas[hi];
  const double span = b.tsSec - a.tsSec;
  if (span <= 1e-9) return a;
  const double u = std::clamp((tsSec - a.tsSec) / span, 0.0, 1.0);

  double bw = b.qw, bx = b.qx, by = b.qy, bz = b.qz;
  double dot = a.qw * bw + a.qx * bx + a.qy * by + a.qz * bz;
  if (dot < 0.0) {
    dot = -dot;
    bw = -bw;
    bx = -bx;
    by = -by;
    bz = -bz;
  }
  double rw, rx, ry, rz;
  if (dot > 0.9995) {
    rw = a.qw + u * (bw - a.qw);
    rx = a.qx + u * (bx - a.qx);
    ry = a.qy + u * (by - a.qy);
    rz = a.qz + u * (bz - a.qz);
  } else {
    const double theta = std::acos(std::clamp(dot, -1.0, 1.0));
    const double invSin = 1.0 / std::sin(theta);
    const double wa = std::sin((1.0 - u) * theta) * invSin;
    const double wb = std::sin(u * theta) * invSin;
    rw = wa * a.qw + wb * bw;
    rx = wa * a.qx + wb * bx;
    ry = wa * a.qy + wb * by;
    rz = wa * a.qz + wb * bz;
  }
  const double rn = std::max(1e-12, std::sqrt(rw * rw + rx * rx + ry * ry + rz * rz));
  const double inv = 1.0 / rn;
  return KeyframeDelta6DoF{
      tsSec,
      rw * inv, rx * inv, ry * inv, rz * inv,
      a.dtx + u * (b.dtx - a.dtx),
      a.dty + u * (b.dty - a.dty),
      a.dtz + u * (b.dtz - a.dtz),
  };
}

void applyDelta6DoFToPose(
    const double inR[9], const double inT[3],
    double tsSec,
    const std::vector<KeyframeDelta6DoF> &deltas,
    double outR[9], double outT[3]) {
  const KeyframeDelta6DoF d = interpolateDelta6DoF(deltas, tsSec);
  const double w = d.qw, x = d.qx, y = d.qy, z = d.qz;
  const double q00 = 1.0 - 2.0 * (y * y + z * z);
  const double q01 = 2.0 * (x * y - z * w);
  const double q02 = 2.0 * (x * z + y * w);
  const double q10 = 2.0 * (x * y + z * w);
  const double q11 = 1.0 - 2.0 * (x * x + z * z);
  const double q12 = 2.0 * (y * z - x * w);
  const double q20 = 2.0 * (x * z - y * w);
  const double q21 = 2.0 * (y * z + x * w);
  const double q22 = 1.0 - 2.0 * (x * x + y * y);

  double rCand[9];
  rCand[0] = inR[0] * q00 + inR[1] * q01 + inR[2] * q02;
  rCand[1] = inR[0] * q10 + inR[1] * q11 + inR[2] * q12;
  rCand[2] = inR[0] * q20 + inR[1] * q21 + inR[2] * q22;
  rCand[3] = inR[3] * q00 + inR[4] * q01 + inR[5] * q02;
  rCand[4] = inR[3] * q10 + inR[4] * q11 + inR[5] * q12;
  rCand[5] = inR[3] * q20 + inR[4] * q21 + inR[5] * q22;
  rCand[6] = inR[6] * q00 + inR[7] * q01 + inR[8] * q02;
  rCand[7] = inR[6] * q10 + inR[7] * q11 + inR[8] * q12;
  rCand[8] = inR[6] * q20 + inR[7] * q21 + inR[8] * q22;

  double tCand[3];
  tCand[0] = inT[0] - (rCand[0] * d.dtx + rCand[1] * d.dty + rCand[2] * d.dtz);
  tCand[1] = inT[1] - (rCand[3] * d.dtx + rCand[4] * d.dty + rCand[5] * d.dtz);
  tCand[2] = inT[2] - (rCand[6] * d.dtx + rCand[7] * d.dty + rCand[8] * d.dtz);

  // Match RigidPose.fromRowMajor16 validation (falls back to inR/inT on invalid matrix).
  bool ok = true;
  for (int i = 0; i < 9; ++i) if (!std::isfinite(rCand[i])) ok = false;
  for (int i = 0; i < 3; ++i) if (!std::isfinite(tCand[i])) ok = false;
  if (ok) {
    const double det = rCand[0] * (rCand[4] * rCand[8] - rCand[5] * rCand[7]) -
        rCand[1] * (rCand[3] * rCand[8] - rCand[5] * rCand[6]) +
        rCand[2] * (rCand[3] * rCand[7] - rCand[4] * rCand[6]);
    if (!std::isfinite(det) || det < 0.95 || det > 1.05) {
      ok = false;
    } else {
      for (int i = 0; i < 3 && ok; ++i) {
        for (int j = 0; j < 3; ++j) {
          const double dot = rCand[i] * rCand[j] + rCand[i + 3] * rCand[j + 3] + rCand[i + 6] * rCand[j + 6];
          const double expected = (i == j) ? 1.0 : 0.0;
          if (std::fabs(dot - expected) > 0.05) {
            ok = false;
            break;
          }
        }
      }
    }
  }

  if (ok) {
    std::memcpy(outR, rCand, 9u * sizeof(double));
    std::memcpy(outT, tCand, 3u * sizeof(double));
  } else {
    std::memcpy(outR, inR, 9u * sizeof(double));
    std::memcpy(outT, inT, 3u * sizeof(double));
  }
}

PlaneModel estimateAdaptiveColdSeed(
    int numFrames,
    const float *allRaysRx,
    const float *allRaysRy,
    const int *frameRayCounts,
    const int *frameRayOffsets) {
  PlaneModel def{};
  def.nx = 1.0;
  def.ny = 0.0;
  def.nz = 0.0;
  def.dMm = -50.0;
  def.residualMadMm = 1.0;
  def.inlierCount = 100;
  def.zSpanMm = 200.0;
  def.totalPoints = 100;
  if (numFrames <= 0) return def;

  double sumRx = 0.0, sumRy = 0.0;
  int cnt = 0;
  double spanRxSum = 0.0, spanRySum = 0.0;
  int fCnt = 0;
  const int step = std::max(1, numFrames / 48);
  for (int fi = 0; fi < numFrames; fi += step) {
    const int n = frameRayCounts[fi];
    if (n < 6) continue;
    const int off = frameRayOffsets[fi];
    float minX = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
      const float x = allRaysRx[off + i];
      const float y = allRaysRy[off + i];
      if (!std::isfinite(x) || !std::isfinite(y)) continue;
      sumRx += static_cast<double>(x);
      sumRy += static_cast<double>(y);
      cnt++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    if (maxX >= minX && maxY >= minY) {
      spanRxSum += static_cast<double>(maxX - minX);
      spanRySum += static_cast<double>(maxY - minY);
      fCnt++;
    }
  }
  if (cnt < 20 || fCnt == 0) return def;

  const double meanRx = std::clamp(sumRx / cnt, -0.45, 0.45);
  const double meanRy = std::clamp(sumRy / cnt, -0.45, 0.45);
  const bool verticalStripe = spanRySum >= spanRxSum;
  constexpr double targetDen = 0.19;
  const double maxToeRad = 22.0 * kDegToRad;

  PlaneModel seed = def;
  seed.dMm = -57.0;
  if (verticalStripe) {
    const double signX = (meanRx < -0.18) ? -1.0 : 1.0;
    const double yaw = std::clamp(
        std::atan2(targetDen - signX * meanRx, 1.0 + targetDen * signX * meanRx),
        -maxToeRad, maxToeRad);
    seed.nx = signX * std::cos(yaw);
    seed.ny = 0.0;
    seed.nz = std::sin(yaw);
  } else {
    const double signY = (meanRy < -0.18) ? -1.0 : 1.0;
    const double pitch = std::clamp(
        std::atan2(targetDen - signY * meanRy, 1.0 + targetDen * signY * meanRy),
        -maxToeRad, maxToeRad);
    seed.nx = 0.0;
    seed.ny = signY * std::cos(pitch);
    seed.nz = std::sin(pitch);
  }
  return seed;
}

// Returns: 1 = solved, 0 = declined, -2 = seed_proj_empty (< 20 projected frames)
int solveVioOrbitFromRays(
    int numFrames,
    const double *framePoses12,
    const double *frameTimestampsSec,
    const float *allRaysRx,
    const float *allRaysRy,
    const int *frameRayCounts,
    const int *frameRayOffsets,
    const FrameTwist *twists,
    const double *seedPlane4,
    const double *deltas6DoF8,
    int deltasDoublesCount,
    const float *baPointsWorldM,
    int nBaWorldPts,
    bool allowWideBootstrap,
    RefinementResult &outRes,
    std::string *diagOut) {
  if (numFrames < ORBIT_MIN_TOTAL_FRAMES_TO_SOLVE) return 0;

  PlaneModel resolvedSeed;
  if (seedPlane4 &&
      std::isfinite(seedPlane4[0]) && std::isfinite(seedPlane4[1]) &&
      std::isfinite(seedPlane4[2]) && std::isfinite(seedPlane4[3])) {
    resolvedSeed.nx = seedPlane4[0];
    resolvedSeed.ny = seedPlane4[1];
    resolvedSeed.nz = seedPlane4[2];
    resolvedSeed.dMm = seedPlane4[3];
  } else {
    resolvedSeed = estimateAdaptiveColdSeed(
        numFrames, allRaysRx, allRaysRy, frameRayCounts, frameRayOffsets);
  }

  const std::vector<KeyframeDelta6DoF> deltas6 = parseDeltas6DoF(deltas6DoF8, deltasDoublesCount);
  const bool hasDeltas = static_cast<int>(deltas6.size()) >= 2;

  const float nx = static_cast<float>(resolvedSeed.nx);
  const float ny = static_cast<float>(resolvedSeed.ny);
  const float nz = static_cast<float>(resolvedSeed.nz);
  const float negDM = static_cast<float>(-resolvedSeed.dMm * 0.001);

  const int totalRays = frameRayOffsets[numFrames];
  std::vector<float> ptsPool(static_cast<size_t>(std::max(1, totalRays)) * 3u);
  std::vector<InputFrameView> inputs;
  inputs.reserve(numFrames);

  size_t poolPtsCursor = 0;
  double rsTmp[3];
  const FrameTwist emptyTwist{};

  for (int f = 0; f < numFrames; ++f) {
    const int n = frameRayCounts[f];
    const int off = frameRayOffsets[f];
    const FrameTwist &tw = twists ? twists[f] : emptyTwist;
    float *pts = ptsPool.data() + poolPtsCursor * 3u;
    int w = 0;
    for (int i = 0; i < n; ++i) {
      const float x = allRaysRx[off + i];
      const float y = allRaysRy[off + i];
      const float den = nx * x + ny * y + nz;
      if (!std::isfinite(den) || den <= 0.03f) continue;
      const float z = negDM / den;
      if (!std::isfinite(z) || z < 0.07f || z > 1.20f) continue;
      if (tw.active) {
        const double dt = tw.rowDtFromPreRsNorm(static_cast<double>(x), static_cast<double>(y));
        tw.forwardPreRsToMid(
            static_cast<double>(x * z), static_cast<double>(y * z), static_cast<double>(z),
            dt, 1.0, rsTmp);
        pts[w * 3] = static_cast<float>(rsTmp[0]);
        pts[w * 3 + 1] = static_cast<float>(rsTmp[1]);
        pts[w * 3 + 2] = static_cast<float>(rsTmp[2]);
      } else {
        pts[w * 3] = x * z;
        pts[w * 3 + 1] = y * z;
        pts[w * 3 + 2] = z;
      }
      w++;
    }
    if (w >= ORBIT_MIN_LASER_PX) {
      InputFrameView iv;
      const double *p12 = framePoses12 + static_cast<size_t>(f) * 12u;
      const double ts = frameTimestampsSec ? frameTimestampsSec[f] : std::numeric_limits<double>::quiet_NaN();
      if (hasDeltas && std::isfinite(ts)) {
        applyDelta6DoFToPose(p12, p12 + 9, ts, deltas6, iv.r, iv.t);
      } else {
        std::memcpy(iv.r, p12, 9u * sizeof(double));
        std::memcpy(iv.t, p12 + 9, 3u * sizeof(double));
      }
      iv.ptsCamM = pts;
      iv.pointCount = w;
      iv.tw = tw;
      inputs.push_back(iv);
      poolPtsCursor += static_cast<size_t>(w);
    }
  }

  if (static_cast<int>(inputs.size()) < ORBIT_MIN_TOTAL_FRAMES_TO_SOLVE) {
    if (diagOut) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "seed_proj_empty(%zu)", inputs.size());
      diagOut->assign(buf);
    }
    return -2;
  }

  const bool solved = refineLiveOrbitInternal(
      inputs, allowWideBootstrap, baPointsWorldM, nBaWorldPts, outRes, diagOut);
  return solved ? 1 : 0;
}

// ---------------- VioSurfaceLaserCalibrator Native Solvers ----------------

// Replaces VioSurfaceLaserCalibrator.fitWorldSurfacePlane(...)
// Status codes:
//   0 = ok
//   1 = ransac_inliers
//   2 = svd_wsum
//   3 = svd_fail
//   4 = not_2d_spread
//   5 = post_svd_inliers
//   6 = mad_high
int fitSurfaceLocalPlaneRansac(
    const double *xs, const double *ys, const double *zs, int n,
    double camWx, double camWy, double camWz,
    const double *seedPlane4,
    double outPlane12[12]) {
  const double nanVal = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < 12; ++i) outPlane12[i] = 0.0;
  outPlane12[4] = nanVal;
  if (n < 3) return 1;

  int bestInliers = 0;
  double bestNx = 0.0, bestNy = 0.0, bestNz = 0.0, bestD = 0.0;

  if (seedPlane4 &&
      std::isfinite(seedPlane4[0]) && std::isfinite(seedPlane4[1]) &&
      std::isfinite(seedPlane4[2]) && std::isfinite(seedPlane4[3])) {
    const double snx = seedPlane4[0], sny = seedPlane4[1], snz = seedPlane4[2], sd = seedPlane4[3];
    int cnt = 0;
    for (int k = 0; k < n; ++k) {
      if (std::fabs(snx * xs[k] + sny * ys[k] + snz * zs[k] + sd) <= SURFACE_INLIER_MM) {
        cnt++;
      }
    }
    if (cnt > bestInliers) {
      bestInliers = cnt;
      bestNx = snx;
      bestNy = sny;
      bestNz = snz;
      bestD = sd;
    }
  }

  uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(static_cast<int64_t>(n)) << 16);
  auto nextInt = [&](int bound) -> int {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<int>((rng >> 17) % static_cast<uint64_t>(bound));
  };

  for (int iter = 0; iter < SURFACE_RANSAC_ITERS; ++iter) {
    const int i0 = nextInt(n);
    const int i1 = nextInt(n);
    const int i2 = nextInt(n);
    if (i0 == i1 || i1 == i2 || i0 == i2) continue;
    const double ax = xs[i1] - xs[i0], ay = ys[i1] - ys[i0], az = zs[i1] - zs[i0];
    const double bx = xs[i2] - xs[i0], by = ys[i2] - ys[i0], bz = zs[i2] - zs[i0];
    const double cx = ay * bz - az * by;
    const double cy = az * bx - ax * bz;
    const double cz = ax * by - ay * bx;
    const double area2 = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (area2 < SURFACE_MIN_TRI_AREA2_MM2) continue;
    const double nx = cx / area2;
    const double ny = cy / area2;
    const double nz = cz / area2;
    const double d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0]);
    int cnt = 0;
    for (int k = 0; k < n; ++k) {
      if (std::fabs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= SURFACE_INLIER_MM) cnt++;
    }
    if (cnt > bestInliers) {
      bestInliers = cnt;
      bestNx = nx;
      bestNy = ny;
      bestNz = nz;
      bestD = d;
    }
  }

  const int minNeeded = std::max(MIN_SURFACE_INLIERS, static_cast<int>(n * MIN_SURFACE_INLIER_FRAC));
  const bool strongFlatDesk = (bestInliers >= STRONG_SURFACE_INLIERS) &&
      (bestInliers >= static_cast<int>(n * STRONG_SURFACE_INLIER_FRAC));
  outPlane12[5] = static_cast<double>(bestInliers);
  outPlane12[9] = (n > 0) ? (static_cast<double>(bestInliers) / n) : 0.0;
  if (bestInliers < minNeeded && !strongFlatDesk) {
    return 1;
  }

  std::vector<double> weights(n);
  double nx = bestNx, ny = bestNy, nz = bestNz, d = bestD;
  double eval1 = 0.0, eval2 = 0.0;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (int pass = 0; pass < 2; ++pass) {
    double wSum = 0.0;
    for (int k = 0; k < n; ++k) {
      const double e = std::fabs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d);
      if (e <= SURFACE_INLIER_MM * 1.2) {
        const double wk = (e <= SURFACE_HUBER_MM) ? 1.0 : (SURFACE_HUBER_MM / e);
        weights[k] = wk;
        wSum += wk;
      } else {
        weights[k] = 0.0;
      }
    }
    if (wSum < MIN_SURFACE_INLIERS) {
      return 2;
    }
    WeightedPlaneFit fit;
    if (!fitWeightedPlaneWithSpread(xs, ys, zs, weights.data(), n, fit)) {
      return 3;
    }
    nx = fit.n.x();
    ny = fit.n.y();
    nz = fit.n.z();
    d = fit.d;
    eval1 = fit.evalMid;
    eval2 = fit.evalMax;
    mean = fit.mean;
  }

  outPlane12[10] = eval1;
  outPlane12[11] = eval2;
  if (eval1 < MIN_SURFACE_STD_MINOR_MM * MIN_SURFACE_STD_MINOR_MM ||
      eval2 < MIN_SURFACE_STD_MAJOR_MM * MIN_SURFACE_STD_MAJOR_MM) {
    return 4;
  }

  if (nx * camWx + ny * camWy + nz * camWz + d < 0.0) {
    nx = -nx;
    ny = -ny;
    nz = -nz;
    d = -d;
  }

  std::vector<double> errs(n);
  int inl = 0;
  for (int k = 0; k < n; ++k) {
    const double e = std::fabs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d);
    if (e <= SURFACE_INLIER_MM) {
      errs[inl++] = e;
    }
  }
  outPlane12[5] = static_cast<double>(inl);
  outPlane12[9] = (n > 0) ? (static_cast<double>(inl) / n) : 0.0;
  const bool strongFlatDeskPost = (inl >= STRONG_SURFACE_INLIERS) &&
      (inl >= static_cast<int>(n * STRONG_SURFACE_INLIER_FRAC));
  if (inl < minNeeded && !strongFlatDeskPost) {
    return 5;
  }

  std::sort(errs.begin(), errs.begin() + inl);
  const double mad = errs[inl / 2];
  outPlane12[4] = mad;
  if (!std::isfinite(mad) || mad > MAX_SURFACE_MAD_MM) {
    return 6;
  }

  outPlane12[0] = nx;
  outPlane12[1] = ny;
  outPlane12[2] = nz;
  outPlane12[3] = d;
  outPlane12[6] = mean.x();
  outPlane12[7] = mean.y();
  outPlane12[8] = mean.z();
  return 0;
}

// Analytical 3-DoF Huber-IRLS Levenberg-Marquardt polish on fused desk rays.
bool polishPlaneOnFusedDesk(
    double initNx, double initNy, double initNz, double initD,
    const double *deskRx, const double *deskRy,
    const double *deskA, const double *deskDc,
    const int *deskCell, const int *cellRayCount,
    int nRays,
    double outPolished5[5]) {
  std::vector<double> errScratch(nRays);
  auto evalDeskMad = [&](double cx, double cy, double cz, double bMm) -> double {
    int m = 0;
    for (int k = 0; k < nRays; ++k) {
      const double den = cx * deskRx[k] + cy * deskRy[k] + cz;
      if (den <= 0.05) continue;
      const double e = std::fabs((bMm * deskA[k]) / den + deskDc[k]);
      if (std::isfinite(e)) errScratch[m++] = e;
    }
    if (m < SURF_MIN_LASER_INLIERS) return std::numeric_limits<double>::quiet_NaN();
    std::sort(errScratch.begin(), errScratch.begin() + m);
    return errScratch[m / 2];
  };

  Eigen::Vector3d nVec(initNx, initNy, initNz);
  double b = -initD;
  const double initMad = evalDeskMad(nVec.x(), nVec.y(), nVec.z(), b);
  if (!std::isfinite(initMad)) return false;

  Eigen::Vector3d bestN = nVec;
  double bestB = b;
  double bestMad = initMad;
  double lambda = 1e-3;

  for (int iter = 0; iter < 8; ++iter) {
    const double delta = std::max(0.8, 1.5 * bestMad);
    const double clip = std::max(12.0, 6.0 * bestMad);

    Eigen::Vector3d u(-nVec.z() * nVec.x(), -nVec.z() * nVec.y(), 1.0 - nVec.z() * nVec.z());
    const double uLen = u.norm();
    if (uLen > 1e-5) u /= uLen;
    else u = Eigen::Vector3d::UnitX();
    const Eigen::Vector3d v = nVec.cross(u);

    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    Eigen::Vector3d g = Eigen::Vector3d::Zero();
    int used = 0;

    for (int k = 0; k < nRays; ++k) {
      const double rx = deskRx[k];
      const double ry = deskRy[k];
      const double den = nVec.x() * rx + nVec.y() * ry + nVec.z();
      if (den <= 0.05) continue;
      const double aVal = deskA[k];
      const double res = (b * aVal) / den + deskDc[k];
      const double aRes = std::fabs(res);
      if (!std::isfinite(aRes) || aRes > clip) continue;
      const double wCell = 1.0 / static_cast<double>(std::max(1, cellRayCount[deskCell[k]]));
      const double wHuber = (aRes <= delta) ? 1.0 : (delta / aRes);
      const double wt = wCell * wHuber;

      const double jb = aVal / den;
      const double sc = -(b * aVal) / (den * den);
      const double ja = sc * (u.x() * rx + u.y() * ry + u.z());
      const double jbt = sc * (v.x() * rx + v.y() * ry + v.z());

      const Eigen::Vector3d J(ja, jbt, jb);
      H.noalias() += wt * (J * J.transpose());
      g.noalias() += (wt * res) * J;
      used++;
    }
    if (used < SURF_MIN_LASER_INLIERS) break;

    Eigen::Matrix3d Hd = H;
    Hd(0, 0) += lambda * std::max(H(0, 0), 1e-3);
    Hd(1, 1) += lambda * std::max(H(1, 1), 1e-3);
    Hd(2, 2) += lambda * std::max(H(2, 2), 1e-3);

    const double det = Hd.determinant();
    if (!std::isfinite(det) || std::fabs(det) < 1e-12) break;
    const Eigen::Vector3d step = Hd.inverse() * (-g);
    const double da = std::clamp(step.x(), -0.05, 0.05);
    const double db = std::clamp(step.y(), -0.05, 0.05);
    const double dB = std::clamp(step.z(), -8.0, 8.0);

    Eigen::Vector3d cn = nVec + da * u + db * v;
    const double nLen = cn.norm();
    const double cb = b + dB;
    if (!std::isfinite(nLen) || nLen < 1e-6 || !std::isfinite(cb)) break;
    cn /= nLen;
    if (!isPhysicallyPlausiblePlane(cn.x(), cn.y(), -cb)) {
      lambda *= 10.0;
      continue;
    }
    const double candMad = evalDeskMad(cn.x(), cn.y(), cn.z(), cb);
    if (std::isfinite(candMad) && candMad <= bestMad + 0.01) {
      nVec = cn;
      b = cb;
      if (candMad < bestMad) {
        bestN = nVec;
        bestB = b;
        bestMad = candMad;
      }
      lambda = std::max(1e-5, lambda * 0.3);
      if (std::fabs(da) < 1e-4 && std::fabs(db) < 1e-4 && std::fabs(dB) < 0.02) break;
    } else {
      lambda *= 8.0;
      if (lambda > 1e3) break;
    }
  }

  if (bestMad <= initMad + 0.02 && isPhysicallyPlausiblePlane(bestN.x(), bestN.y(), -bestB)) {
    outPolished5[0] = bestN.x();
    outPolished5[1] = bestN.y();
    outPolished5[2] = bestN.z();
    outPolished5[3] = -bestB;
    outPolished5[4] = bestMad;
  } else {
    outPolished5[0] = initNx;
    outPolished5[1] = initNy;
    outPolished5[2] = initNz;
    outPolished5[3] = initD;
    outPolished5[4] = initMad;
  }
  return true;
}

// Replaces VioSurfaceLaserCalibrator.trySolveLaserPlane global RANSAC + cell-balanced Huber-IRLS SVD
// + 3-DoF world-desk LM polish + depth-third bias & tangent Fisher covariance estErr30cmMm diagnostics.
bool solveSurfaceGlobalPlaneIrls(
    const double *xs, const double *ys, const double *zs,
    const int *rayCell,
    const double *deskA, const double *deskDc,
    int total,
    int numBins,
    int azQuadrants,
    int nStoredFrames,
    int nDeskFrames,
    double outModel18[18],
    std::string *reasonOut) {
  const double nanVal = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < 18; ++i) outModel18[i] = 0.0;
  char msgBuf[128];

  if (numBins <= 0 || azQuadrants <= 0) return false;
  const int numCells = numBins * azQuadrants;
  std::vector<int> rayBinCount(numBins, 0);
  std::vector<int> cellRayCount(numCells, 0);

  for (int k = 0; k < total; ++k) {
    const int cIdx = std::clamp(rayCell[k], 0, numCells - 1);
    const int b = std::clamp(cIdx / azQuadrants, 0, numBins - 1);
    rayBinCount[b]++;
    cellRayCount[cIdx]++;
  }

  int activeBins = 0;
  for (int b = 0; b < numBins; ++b) {
    if (rayBinCount[b] >= 4) activeBins++;
  }
  if (total < SURF_MIN_POINTS_TO_LOCK || activeBins < SURF_MIN_Z_BINS_TO_LOCK) {
    if (reasonOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "few_pts(%d,b=%d)", total, activeBins);
      reasonOut->assign(msgBuf);
    }
    return false;
  }

  std::vector<double> zSorted(zs, zs + total);
  std::sort(zSorted.begin(), zSorted.end());
  const double zMinMm = zSorted[total / 10];
  const double zMaxMm = zSorted[(total * 9) / 10];
  const double zSpan = zMaxMm - zMinMm;
  if (zSpan < SURF_MIN_Z_SPAN_MM) {
    if (reasonOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "span(%dmm)", static_cast<int>(zSpan));
      reasonOut->assign(msgBuf);
    }
    return false;
  }

  std::vector<double> cellBalanceW(total);
  for (int k = 0; k < total; ++k) {
    const int cIdx = std::clamp(rayCell[k], 0, numCells - 1);
    cellBalanceW[k] = 1.0 / static_cast<double>(std::max(1, cellRayCount[cIdx]));
  }

  const int ransacStep = std::max(1, total / SURF_RANSAC_EVAL_CAP);
  int bestRansacScore = 0;
  double bestNx = 0.0, bestNy = 0.0, bestNz = 0.0, bestD = 0.0;
  uint64_t rng = 0x5DEECE66DULL ^ static_cast<uint64_t>(static_cast<int64_t>(total));
  auto nextInt = [&](int bound) -> int {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<int>((rng >> 17) % static_cast<uint64_t>(bound));
  };

  for (int iter = 0; iter < SURF_LASER_RANSAC_ITERS; ++iter) {
    const int i0 = nextInt(total);
    const int i1 = nextInt(total);
    const int i2 = nextInt(total);
    if (i0 == i1 || i1 == i2 || i0 == i2) continue;
    const double ax = xs[i1] - xs[i0], ay = ys[i1] - ys[i0], az = zs[i1] - zs[i0];
    const double bx = xs[i2] - xs[i0], by = ys[i2] - ys[i0], bz = zs[i2] - zs[i0];
    const double cx = ay * bz - az * by;
    const double cy = az * bx - ax * bz;
    const double cz = ax * by - ay * bx;
    const double area2 = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (area2 < 1500.0) continue;
    double nx = cx / area2;
    double ny = cy / area2;
    double nz = cz / area2;
    double d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0]);
    if (d > 0.0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
      d = -d;
    }
    if (!isPhysicallyPlausiblePlane(nx, ny, d)) continue;
    int cnt = 0;
    for (int k = 0; k < total; k += ransacStep) {
      if (std::fabs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= SURF_LASER_INLIER_MM) cnt++;
    }
    if (cnt > bestRansacScore) {
      bestRansacScore = cnt;
      bestNx = nx;
      bestNy = ny;
      bestNz = nz;
      bestD = d;
    }
  }

  int bestInliers = 0;
  if (bestRansacScore > 0) {
    for (int k = 0; k < total; ++k) {
      if (std::fabs(bestNx * xs[k] + bestNy * ys[k] + bestNz * zs[k] + bestD) <= SURF_LASER_INLIER_MM) {
        bestInliers++;
      }
    }
  }

  const int minInliers = std::max(SURF_MIN_LASER_INLIERS, static_cast<int>(total * SURF_MIN_LASER_INLIER_FRAC));
  if (bestInliers < minInliers) {
    if (reasonOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "ransac_inl(%d/%d)", bestInliers, total);
      reasonOut->assign(msgBuf);
    }
    return false;
  }

  double nx = bestNx, ny = bestNy, nz = bestNz, d = bestD;
  double meanX = 0.0, meanY = 0.0, meanZ = 0.0;
  std::vector<double> weights(total);
  for (int pass = 0; pass < 2; ++pass) {
    const double thresh = (pass == 0) ? (SURF_LASER_INLIER_MM * 1.4) : (SURF_LASER_INLIER_MM * 1.1);
    int inlWCount = 0;
    for (int k = 0; k < total; ++k) {
      const double e = std::fabs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d);
      if (e <= thresh) {
        const double huber = (e <= SURF_LASER_HUBER_MM) ? 1.0 : (SURF_LASER_HUBER_MM / e);
        weights[k] = huber * cellBalanceW[k];
        inlWCount++;
      } else {
        weights[k] = 0.0;
      }
    }
    if (inlWCount < SURF_MIN_LASER_INLIERS) {
      if (reasonOut) {
        std::snprintf(msgBuf, sizeof(msgBuf), "svd_inl(%d)", inlWCount);
        reasonOut->assign(msgBuf);
      }
      return false;
    }
    WeightedPlaneFit fit;
    if (!fitWeightedPlaneWithSpread(xs, ys, zs, weights.data(), total, fit)) {
      if (reasonOut) reasonOut->assign("svd_fail");
      return false;
    }
    nx = fit.n.x();
    ny = fit.n.y();
    nz = fit.n.z();
    d = fit.d;
    meanX = fit.mean.x();
    meanY = fit.mean.y();
    meanZ = fit.mean.z();
    if (d > 0.0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
      d = -d;
    }
  }

  if (!isPhysicallyPlausiblePlane(nx, ny, d)) {
    if (reasonOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "implausible(B=%d)", static_cast<int>(-d));
      reasonOut->assign(msgBuf);
    }
    return false;
  }

  double deskMadMm = nanVal;
  if (deskA && deskDc && total >= SURF_MIN_LASER_INLIERS && nDeskFrames >= SURF_MIN_FRAMES_TO_LOCK) {
    std::vector<double> deskRx(total), deskRy(total);
    std::vector<int> clampedCell(total);
    for (int k = 0; k < total; ++k) {
      const double invZ = (std::fabs(zs[k]) > 1e-6) ? (1.0 / zs[k]) : 0.0;
      deskRx[k] = xs[k] * invZ;
      deskRy[k] = ys[k] * invZ;
      clampedCell[k] = std::clamp(rayCell[k], 0, numCells - 1);
    }
    double polished5[5];
    if (polishPlaneOnFusedDesk(
            nx, ny, nz, d,
            deskRx.data(), deskRy.data(), deskA, deskDc,
            clampedCell.data(), cellRayCount.data(), total, polished5)) {
      nx = polished5[0];
      ny = polished5[1];
      nz = polished5[2];
      d = polished5[3];
      deskMadMm = polished5[4];

      double wSumM = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
      for (int k = 0; k < total; ++k) {
        const double e = std::fabs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d);
        if (e <= SURF_LASER_INLIER_MM * 1.1) {
          const double wk = ((e <= SURF_LASER_HUBER_MM) ? 1.0 : (SURF_LASER_HUBER_MM / e)) * cellBalanceW[k];
          weights[k] = wk;
          wSumM += wk;
          mx += wk * xs[k];
          my += wk * ys[k];
          mz += wk * zs[k];
        } else {
          weights[k] = 0.0;
        }
      }
      if (wSumM > 1e-6) {
        meanX = mx / wSumM;
        meanY = my / wSumM;
        meanZ = mz / wSumM;
      }
    }
  }

  const bool verticalStripe = std::fabs(nx) >= std::fabs(ny);
  std::vector<double> errs(total);
  std::vector<double> inlZ(total);
  std::vector<double> inlLong(total);
  std::vector<double> inlSigned(total);
  int inl = 0;
  for (int k = 0; k < total; ++k) {
    const double sr = nx * xs[k] + ny * ys[k] + nz * zs[k] + d;
    const double e = std::fabs(sr);
    if (e <= SURF_LASER_INLIER_MM * 1.2) {
      errs[inl] = e;
      inlZ[inl] = zs[k];
      inlLong[inl] = verticalStripe ? ys[k] : xs[k];
      inlSigned[inl] = sr;
      inl++;
    }
  }
  if (inl < minInliers) {
    if (reasonOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "post_inl(%d/%d)", inl, total);
      reasonOut->assign(msgBuf);
    }
    return false;
  }
  std::sort(errs.begin(), errs.begin() + inl);
  const double madMm = errs[inl / 2];
  if (!std::isfinite(madMm) || madMm > SURF_MAX_LOCK_MAD_MM) {
    if (reasonOut) {
      std::snprintf(msgBuf, sizeof(msgBuf), "mad(%.1fmm)", madMm);
      reasonOut->assign(msgBuf);
    }
    return false;
  }

  std::sort(inlLong.begin(), inlLong.begin() + inl);
  const double ySpanMm = inlLong[(inl * 9) / 10] - inlLong[inl / 10];

  std::vector<double> inlZSorted(inlZ.begin(), inlZ.begin() + inl);
  std::sort(inlZSorted.begin(), inlZSorted.end());
  const double z33 = inlZSorted[inl / 3];
  const double z66 = inlZSorted[(inl * 2) / 3];
  std::vector<double> nearR(inl), midR(inl), farR(inl);
  int nNear = 0, nMid = 0, nFar = 0;
  for (int k = 0; k < inl; ++k) {
    const double z = inlZ[k];
    if (z <= z33) nearR[nNear++] = inlSigned[k];
    else if (z >= z66) farR[nFar++] = inlSigned[k];
    else midR[nMid++] = inlSigned[k];
  }
  double maxBinBiasMm = 0.0;
  if (nNear >= 8) {
    std::sort(nearR.begin(), nearR.begin() + nNear);
    maxBinBiasMm = std::max(maxBinBiasMm, std::fabs(nearR[nNear / 2]));
  }
  if (nMid >= 8) {
    std::sort(midR.begin(), midR.begin() + nMid);
    maxBinBiasMm = std::max(maxBinBiasMm, std::fabs(midR[nMid / 2]));
  }
  if (nFar >= 8) {
    std::sort(farR.begin(), farR.begin() + nFar);
    maxBinBiasMm = std::max(maxBinBiasMm, std::fabs(farR[nFar / 2]));
  }

  Eigen::Vector3d nVec(nx, ny, nz);
  Eigen::Vector3d ez(-nz * nx, -nz * ny, 1.0 - nz * nz);
  const double ezLen = ez.norm();
  if (ezLen > 1e-6) ez /= ezLen;
  else ez = Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d ey = nVec.cross(ez);

  double wSumCov = 0.0;
  double sUU = 0.0, sVV = 0.0, sUV = 0.0;
  for (int k = 0; k < total; ++k) {
    const double wk = weights[k];
    if (wk <= 0.0) continue;
    const Eigen::Vector3d dp(xs[k] - meanX, ys[k] - meanY, zs[k] - meanZ);
    const double uk = dp.dot(ez);
    const double vk = dp.dot(ey);
    wSumCov += wk;
    sUU += wk * uk * uk;
    sVV += wk * vk * vk;
    sUV += wk * uk * vk;
  }
  const double cUU = (wSumCov > 1e-6) ? (sUU / wSumCov) : 0.0;
  const double cVV = (wSumCov > 1e-6) ? (sVV / wSumCov) : 0.0;
  const double cUV = (wSumCov > 1e-6) ? (sUV / wSumCov) : 0.0;
  const double nEff = std::max(3.0, std::min(static_cast<double>(nStoredFrames), activeBins * 3.0));
  const double sigmaPerp = std::max(0.25, 1.4826 * madMm);
  const double detCov = cUU * cVV - cUV * cUV;
  const double varFactor = (sigmaPerp * sigmaPerp) / nEff;

  double sigmaYawRad = nanVal;
  if (detCov > 1.0 && cVV > 0.0) sigmaYawRad = std::sqrt(std::max(0.0, varFactor * (cVV / detCov)));
  else if (cUU > 1.0) sigmaYawRad = std::sqrt(varFactor / cUU);

  double sigmaRollRad = nanVal;
  if (detCov > 1.0 && cUU > 0.0) sigmaRollRad = std::sqrt(std::max(0.0, varFactor * (cUU / detCov)));
  else if (cVV > 1.0) sigmaRollRad = std::sqrt(varFactor / cVV);

  const double sigmaYawDeg = std::isfinite(sigmaYawRad) ? (sigmaYawRad * kRadToDeg) : nanVal;
  const double sigmaRollDeg = std::isfinite(sigmaRollRad) ? (sigmaRollRad * kRadToDeg) : nanVal;
  const double sigmaDmMm = sigmaPerp / std::sqrt(nEff);
  const double leverMm = std::max(60.0, std::max(std::fabs(200.0 - meanZ), std::fabs(350.0 - meanZ)));
  const double sigmaPerpScan = std::isfinite(sigmaYawRad) ? std::hypot(sigmaDmMm, leverMm * sigmaYawRad) : sigmaDmMm;
  const double sigmaPerpTotal = std::hypot(sigmaPerpScan, maxBinBiasMm);
  const double estErr30cmMm = sigmaPerpTotal * (300.0 / std::max(25.0, std::fabs(d)));

  outModel18[0] = nx;
  outModel18[1] = ny;
  outModel18[2] = nz;
  outModel18[3] = d;
  outModel18[4] = madMm;
  outModel18[5] = static_cast<double>(inl);
  outModel18[6] = zSpan;
  outModel18[7] = static_cast<double>(total);
  outModel18[8] = static_cast<double>(activeBins);
  outModel18[9] = zMinMm;
  outModel18[10] = zMaxMm;
  outModel18[11] = ySpanMm;
  outModel18[12] = maxBinBiasMm;
  outModel18[13] = sigmaYawDeg;
  outModel18[14] = sigmaRollDeg;
  outModel18[15] = estErr30cmMm;
  outModel18[16] = deskMadMm;
  outModel18[17] = 0.0;
  return true;
}

}  // namespace laser_plane_solvers

#ifndef LASER_PLANE_SOLVERS_HOST_TEST

namespace {

void writeJniDiagString(JNIEnv *env, jobjectArray outHolder1J, const std::string &text) {
  if (!outHolder1J || env->GetArrayLength(outHolder1J) < 1) return;
  jstring jstr = env->NewStringUTF(text.c_str());
  if (jstr) {
    env->SetObjectArrayElement(outHolder1J, 0, jstr);
    env->DeleteLocalRef(jstr);
  }
}

bool unpackJniInputFrames(
    JNIEnv *env,
    jint numFrames,
    jdoubleArray framePoses12J,
    jfloatArray allPointsCamMJ,
    jintArray framePointCountsJ,
    jdoubleArray frameTwists15J,
    std::vector<float> &ptsStorage,
    std::vector<laser_plane_solvers::InputFrameView> &outViews) {
  if (numFrames <= 0 || numFrames > 200000 ||
      !framePoses12J || !allPointsCamMJ || !framePointCountsJ) {
    return false;
  }
  const jsize posesLen = env->GetArrayLength(framePoses12J);
  const jsize countsLen = env->GetArrayLength(framePointCountsJ);
  const jsize allPtsLen = env->GetArrayLength(allPointsCamMJ);
  if (countsLen < numFrames || static_cast<int64_t>(posesLen) < static_cast<int64_t>(numFrames) * 12LL) {
    return false;
  }

  std::vector<int> counts(numFrames);
  env->GetIntArrayRegion(framePointCountsJ, 0, numFrames, counts.data());
  if (env->ExceptionCheck()) return false;

  int64_t totalPts64 = 0;
  for (int i = 0; i < numFrames; ++i) {
    if (counts[i] < 0) return false;
    totalPts64 += counts[i];
  }
  if (totalPts64 * 3LL > static_cast<int64_t>(allPtsLen)) {
    return false;
  }

  std::vector<double> poses(static_cast<size_t>(numFrames) * 12u);
  env->GetDoubleArrayRegion(framePoses12J, 0, numFrames * 12, poses.data());
  if (env->ExceptionCheck()) return false;

  ptsStorage.resize(static_cast<size_t>(totalPts64) * 3u);
  if (totalPts64 > 0) {
    env->GetFloatArrayRegion(
        allPointsCamMJ, 0, static_cast<jsize>(totalPts64 * 3LL), ptsStorage.data());
    if (env->ExceptionCheck()) return false;
  }

  std::vector<double> twistsRaw;
  bool hasTwists = false;
  if (frameTwists15J) {
    const jsize twLen = env->GetArrayLength(frameTwists15J);
    if (static_cast<int64_t>(twLen) >= static_cast<int64_t>(numFrames) * 15LL) {
      twistsRaw.resize(static_cast<size_t>(numFrames) * 15u);
      env->GetDoubleArrayRegion(frameTwists15J, 0, numFrames * 15, twistsRaw.data());
      if (env->ExceptionCheck()) return false;
      hasTwists = true;
    }
  }

  outViews.resize(numFrames);
  size_t offPts = 0;
  for (int i = 0; i < numFrames; ++i) {
    auto &v = outViews[i];
    const double *p = poses.data() + static_cast<size_t>(i) * 12u;
    std::memcpy(v.r, p, 9u * sizeof(double));
    std::memcpy(v.t, p + 9, 3u * sizeof(double));
    v.ptsCamM = (counts[i] > 0) ? (ptsStorage.data() + offPts * 3u) : nullptr;
    v.pointCount = counts[i];
    v.tw = hasTwists
        ? laser_plane_solvers::FrameTwist::fromPacked15(twistsRaw.data() + static_cast<size_t>(i) * 15u)
        : laser_plane_solvers::FrameTwist{};
    offPts += static_cast<size_t>(counts[i]);
  }
  return true;
}

}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserPlaneRefinePostBa(
    JNIEnv *env, jclass /*clazz*/,
    jint numFrames,
    jdoubleArray framePoses12J,
    jfloatArray allPointsCamMJ,
    jintArray framePointCountsJ,
    jdoubleArray frameTwists15J,
    jfloatArray baPointsWorldMJ,
    jint mode,
    jdoubleArray outResult26J,
    jobjectArray outDiag1J) {
  if (!outResult26J || env->GetArrayLength(outResult26J) < 26) {
    return JNI_FALSE;
  }
  try {
    std::vector<float> ptsStorage;
    std::vector<laser_plane_solvers::InputFrameView> views;
    if (!unpackJniInputFrames(
            env, numFrames, framePoses12J, allPointsCamMJ, framePointCountsJ, frameTwists15J,
            ptsStorage, views)) {
      return JNI_FALSE;
    }

    std::vector<float> baPts;
    int nBaPts = 0;
    if (baPointsWorldMJ) {
      const jsize baLen = env->GetArrayLength(baPointsWorldMJ);
      nBaPts = static_cast<int>(baLen / 3);
      if (nBaPts >= 10) {
        baPts.resize(static_cast<size_t>(nBaPts) * 3u);
        env->GetFloatArrayRegion(baPointsWorldMJ, 0, nBaPts * 3, baPts.data());
        if (env->ExceptionCheck()) return JNI_FALSE;
      } else {
        nBaPts = 0;
      }
    }

    std::string diag;
    laser_plane_solvers::RefinementResult res;
    bool ok = false;
    if (mode == 2 || mode == 3) {
      ok = laser_plane_solvers::refineLiveOrbitInternal(
          views,
          /*allowWideBootstrap=*/(mode == 3),
          nBaPts > 0 ? baPts.data() : nullptr,
          nBaPts,
          res,
          outDiag1J ? &diag : nullptr);
    } else {
      ok = laser_plane_solvers::refinePostGlobalBaInternal(
          views,
          /*liveCalibrationMode=*/(mode == 1),
          nBaPts > 0 ? baPts.data() : nullptr,
          nBaPts,
          res,
          outDiag1J ? &diag : nullptr);
    }
    if (outDiag1J) writeJniDiagString(env, outDiag1J, diag);
    if (!ok) return JNI_FALSE;

    double out26[26];
    res.packTo26(out26);
    env->SetDoubleArrayRegion(outResult26J, 0, 26, out26);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  } catch (...) {
    return JNI_FALSE;
  }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserPlaneRefineOrbit(
    JNIEnv *env, jclass /*clazz*/,
    jint numFrames,
    jdoubleArray framePoses12J,
    jfloatArray allPointsCamMJ,
    jintArray framePointCountsJ,
    jdoubleArray frameTwists15J,
    jboolean rollOnly,
    jdoubleArray outResult26J) {
  if (!outResult26J || env->GetArrayLength(outResult26J) < 26) {
    return JNI_FALSE;
  }
  try {
    std::vector<float> ptsStorage;
    std::vector<laser_plane_solvers::InputFrameView> views;
    if (!unpackJniInputFrames(
            env, numFrames, framePoses12J, allPointsCamMJ, framePointCountsJ, frameTwists15J,
            ptsStorage, views)) {
      return JNI_FALSE;
    }

    laser_plane_solvers::RefinementResult res;
    const bool ok = (rollOnly == JNI_TRUE)
        ? laser_plane_solvers::refineRollOnly1Dof(views, res)
        : laser_plane_solvers::refineOrbit3Dof(views, res);
    if (!ok) return JNI_FALSE;

    double out26[26];
    res.packTo26(out26);
    env->SetDoubleArrayRegion(outResult26J, 0, 26, out26);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  } catch (...) {
    return JNI_FALSE;
  }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeReprojectLaserFramesRs(
    JNIEnv *env, jclass /*clazz*/,
    jint numFrames,
    jfloatArray allPointsCamMJ,
    jintArray framePointCountsJ,
    jdoubleArray frameTwists15J,
    jdouble planeNx,
    jdouble planeNy,
    jdouble planeNz,
    jdouble planeDMm,
    jfloat zMinM,
    jfloat zMaxM,
    jfloatArray outPointsCamMJ,
    jintArray outFramePointCountsJ) {
  if (numFrames < 0 || numFrames > 200000 ||
      !allPointsCamMJ || !framePointCountsJ || !outPointsCamMJ || !outFramePointCountsJ) {
    return -1;
  }
  if (numFrames == 0) return 0;
  if (env->GetArrayLength(framePointCountsJ) < numFrames ||
      env->GetArrayLength(outFramePointCountsJ) < numFrames) {
    return -1;
  }
  if (!std::isfinite(planeNx) || !std::isfinite(planeNy) ||
      !std::isfinite(planeNz) || !std::isfinite(planeDMm) ||
      !std::isfinite(zMinM) || !std::isfinite(zMaxM) || zMaxM < zMinM) {
    return -1;
  }

  try {
    std::vector<int> counts(numFrames);
    env->GetIntArrayRegion(framePointCountsJ, 0, numFrames, counts.data());
    if (env->ExceptionCheck()) return -1;

    std::vector<int> offsets(numFrames + 1, 0);
    int64_t totalPts64 = 0;
    for (int f = 0; f < numFrames; ++f) {
      if (counts[f] < 0) return -1;
      offsets[f] = static_cast<int>(totalPts64);
      totalPts64 += counts[f];
      if (totalPts64 > 50000000LL) return -1;
    }
    offsets[numFrames] = static_cast<int>(totalPts64);

    const jsize inFloatsLen = env->GetArrayLength(allPointsCamMJ);
    const jsize outFloatsLen = env->GetArrayLength(outPointsCamMJ);
    if (totalPts64 * 3LL > static_cast<int64_t>(inFloatsLen) ||
        totalPts64 * 3LL > static_cast<int64_t>(outFloatsLen)) {
      return -1;
    }

    std::vector<int> outCounts(numFrames, 0);
    if (totalPts64 == 0) {
      env->SetIntArrayRegion(outFramePointCountsJ, 0, numFrames, outCounts.data());
      return env->ExceptionCheck() ? -1 : 0;
    }

    std::vector<float> inPts(static_cast<size_t>(totalPts64) * 3u);
    std::vector<float> outPts(static_cast<size_t>(totalPts64) * 3u);
    env->GetFloatArrayRegion(
        allPointsCamMJ, 0, static_cast<jsize>(totalPts64 * 3LL), inPts.data());
    if (env->ExceptionCheck()) return -1;

    std::vector<laser_plane_solvers::FrameTwist> twists;
    if (frameTwists15J &&
        static_cast<int64_t>(env->GetArrayLength(frameTwists15J)) >= static_cast<int64_t>(numFrames) * 15LL) {
      std::vector<double> twistsRaw(static_cast<size_t>(numFrames) * 15u);
      env->GetDoubleArrayRegion(frameTwists15J, 0, numFrames * 15, twistsRaw.data());
      if (env->ExceptionCheck()) return -1;
      twists.resize(numFrames);
      for (int f = 0; f < numFrames; ++f) {
        twists[f] = laser_plane_solvers::FrameTwist::fromPacked15(
            twistsRaw.data() + static_cast<size_t>(f) * 15u);
      }
    }

    const int totalKept = laser_plane_solvers::reprojectFramesBatchParallel(
        numFrames,
        inPts.data(),
        counts.data(),
        offsets.data(),
        twists.empty() ? nullptr : twists.data(),
        planeNx, planeNy, planeNz, planeDMm,
        zMinM, zMaxM,
        outPts.data(),
        outCounts.data());

    env->SetFloatArrayRegion(
        outPointsCamMJ, 0, static_cast<jsize>(totalPts64 * 3LL), outPts.data());
    env->SetIntArrayRegion(outFramePointCountsJ, 0, numFrames, outCounts.data());
    return env->ExceptionCheck() ? -1 : totalKept;
  } catch (...) {
    return -1;
  }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSurfaceFitLocalPlaneRansac(
    JNIEnv *env, jclass /*clazz*/,
    jdoubleArray xsMmJ,
    jdoubleArray ysMmJ,
    jdoubleArray zsMmJ,
    jint count,
    jdouble camWxMm,
    jdouble camWyMm,
    jdouble camWzMm,
    jdoubleArray seedPlane4J,
    jdoubleArray outPlane12J) {
  if (!xsMmJ || !ysMmJ || !zsMmJ || !outPlane12J ||
      count <= 0 || count > 100000 ||
      env->GetArrayLength(xsMmJ) < count ||
      env->GetArrayLength(ysMmJ) < count ||
      env->GetArrayLength(zsMmJ) < count ||
      env->GetArrayLength(outPlane12J) < 12) {
    return -1;
  }
  try {
    std::vector<double> xs(count), ys(count), zs(count);
    env->GetDoubleArrayRegion(xsMmJ, 0, count, xs.data());
    env->GetDoubleArrayRegion(ysMmJ, 0, count, ys.data());
    env->GetDoubleArrayRegion(zsMmJ, 0, count, zs.data());
    if (env->ExceptionCheck()) return -1;

    double seed4[4];
    bool hasSeed = false;
    if (seedPlane4J && env->GetArrayLength(seedPlane4J) >= 4) {
      env->GetDoubleArrayRegion(seedPlane4J, 0, 4, seed4);
      if (env->ExceptionCheck()) return -1;
      hasSeed = true;
    }

    double out12[12];
    const int code = laser_plane_solvers::fitSurfaceLocalPlaneRansac(
        xs.data(), ys.data(), zs.data(), count,
        camWxMm, camWyMm, camWzMm,
        hasSeed ? seed4 : nullptr,
        out12);
    env->SetDoubleArrayRegion(outPlane12J, 0, 12, out12);
    return env->ExceptionCheck() ? -1 : code;
  } catch (...) {
    return -1;
  }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioSurfaceSolveGlobalPlaneIrls(
    JNIEnv *env, jclass /*clazz*/,
    jdoubleArray xsMmJ,
    jdoubleArray ysMmJ,
    jdoubleArray zsMmJ,
    jintArray rayCellJ,
    jdoubleArray deskAJ,
    jdoubleArray deskDcMmJ,
    jint totalPoints,
    jint numBins,
    jint azQuadrants,
    jint nStoredFrames,
    jint nDeskFrames,
    jdoubleArray outModel18J,
    jobjectArray outReason1J) {
  if (!xsMmJ || !ysMmJ || !zsMmJ || !rayCellJ || !deskAJ || !deskDcMmJ || !outModel18J ||
      totalPoints <= 0 || totalPoints > 200000 ||
      numBins <= 0 || numBins > 256 || azQuadrants <= 0 || azQuadrants > 64 ||
      env->GetArrayLength(xsMmJ) < totalPoints ||
      env->GetArrayLength(ysMmJ) < totalPoints ||
      env->GetArrayLength(zsMmJ) < totalPoints ||
      env->GetArrayLength(rayCellJ) < totalPoints ||
      env->GetArrayLength(deskAJ) < totalPoints ||
      env->GetArrayLength(deskDcMmJ) < totalPoints ||
      env->GetArrayLength(outModel18J) < 18) {
    return JNI_FALSE;
  }
  try {
    std::vector<double> xs(totalPoints), ys(totalPoints), zs(totalPoints);
    std::vector<int> rayCell(totalPoints);
    std::vector<double> deskA(totalPoints), deskDc(totalPoints);
    env->GetDoubleArrayRegion(xsMmJ, 0, totalPoints, xs.data());
    env->GetDoubleArrayRegion(ysMmJ, 0, totalPoints, ys.data());
    env->GetDoubleArrayRegion(zsMmJ, 0, totalPoints, zs.data());
    env->GetIntArrayRegion(rayCellJ, 0, totalPoints, rayCell.data());
    env->GetDoubleArrayRegion(deskAJ, 0, totalPoints, deskA.data());
    env->GetDoubleArrayRegion(deskDcMmJ, 0, totalPoints, deskDc.data());
    if (env->ExceptionCheck()) return JNI_FALSE;

    double out18[18];
    std::string reason;
    const bool ok = laser_plane_solvers::solveSurfaceGlobalPlaneIrls(
        xs.data(), ys.data(), zs.data(),
        rayCell.data(), deskA.data(), deskDc.data(),
        totalPoints, numBins, azQuadrants, nStoredFrames, nDeskFrames,
        out18, outReason1J ? &reason : nullptr);
    if (outReason1J) writeJniDiagString(env, outReason1J, reason);
    if (!ok) return JNI_FALSE;

    env->SetDoubleArrayRegion(outModel18J, 0, 18, out18);
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
  } catch (...) {
    return JNI_FALSE;
  }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioOrbitSolvePlane(
    JNIEnv *env, jclass /*clazz*/,
    jint numFrames,
    jdoubleArray framePoses12J,
    jdoubleArray frameTimestampsSecJ,
    jfloatArray allRaysRxJ,
    jfloatArray allRaysRyJ,
    jintArray frameRayCountsJ,
    jdoubleArray frameTwists15J,
    jdoubleArray seedPlane4J,
    jdoubleArray deltas6DoF8J,
    jfloatArray baPointsWorldMJ,
    jboolean allowWideBootstrap,
    jdoubleArray outResult26J,
    jobjectArray outDiag1J) {
  if (numFrames <= 0 || numFrames > 100000 ||
      !framePoses12J || !frameTimestampsSecJ || !allRaysRxJ || !allRaysRyJ ||
      !frameRayCountsJ || !outResult26J ||
      static_cast<int64_t>(env->GetArrayLength(framePoses12J)) < static_cast<int64_t>(numFrames) * 12LL ||
      env->GetArrayLength(frameTimestampsSecJ) < numFrames ||
      env->GetArrayLength(frameRayCountsJ) < numFrames ||
      env->GetArrayLength(outResult26J) < 26) {
    return -1;
  }
  try {
    std::vector<int> rayCounts(numFrames);
    env->GetIntArrayRegion(frameRayCountsJ, 0, numFrames, rayCounts.data());
    if (env->ExceptionCheck()) return -1;

    std::vector<int> rayOffsets(numFrames + 1, 0);
    int64_t totalRays64 = 0;
    for (int f = 0; f < numFrames; ++f) {
      if (rayCounts[f] < 0) return -1;
      rayOffsets[f] = static_cast<int>(totalRays64);
      totalRays64 += rayCounts[f];
    }
    rayOffsets[numFrames] = static_cast<int>(totalRays64);

    if (totalRays64 <= 0 ||
        totalRays64 > static_cast<int64_t>(env->GetArrayLength(allRaysRxJ)) ||
        totalRays64 > static_cast<int64_t>(env->GetArrayLength(allRaysRyJ))) {
      return -1;
    }

    std::vector<double> poses(static_cast<size_t>(numFrames) * 12u);
    std::vector<double> tsSec(numFrames);
    std::vector<float> rx(totalRays64), ry(totalRays64);
    env->GetDoubleArrayRegion(framePoses12J, 0, numFrames * 12, poses.data());
    env->GetDoubleArrayRegion(frameTimestampsSecJ, 0, numFrames, tsSec.data());
    env->GetFloatArrayRegion(allRaysRxJ, 0, static_cast<jsize>(totalRays64), rx.data());
    env->GetFloatArrayRegion(allRaysRyJ, 0, static_cast<jsize>(totalRays64), ry.data());
    if (env->ExceptionCheck()) return -1;

    std::vector<laser_plane_solvers::FrameTwist> twists;
    if (frameTwists15J &&
        static_cast<int64_t>(env->GetArrayLength(frameTwists15J)) >= static_cast<int64_t>(numFrames) * 15LL) {
      std::vector<double> twistsRaw(static_cast<size_t>(numFrames) * 15u);
      env->GetDoubleArrayRegion(frameTwists15J, 0, numFrames * 15, twistsRaw.data());
      if (env->ExceptionCheck()) return -1;
      twists.resize(numFrames);
      for (int f = 0; f < numFrames; ++f) {
        twists[f] = laser_plane_solvers::FrameTwist::fromPacked15(
            twistsRaw.data() + static_cast<size_t>(f) * 15u);
      }
    }

    double seed4[4];
    bool hasSeed = false;
    if (seedPlane4J && env->GetArrayLength(seedPlane4J) >= 4) {
      env->GetDoubleArrayRegion(seedPlane4J, 0, 4, seed4);
      if (env->ExceptionCheck()) return -1;
      hasSeed = true;
    }

    std::vector<double> deltasRaw;
    if (deltas6DoF8J) {
      const jsize dLen = env->GetArrayLength(deltas6DoF8J);
      if (dLen >= 16) {
        deltasRaw.resize(dLen);
        env->GetDoubleArrayRegion(deltas6DoF8J, 0, dLen, deltasRaw.data());
        if (env->ExceptionCheck()) return -1;
      }
    }

    std::vector<float> baPts;
    int nBaPts = 0;
    if (baPointsWorldMJ) {
      const jsize baLen = env->GetArrayLength(baPointsWorldMJ);
      nBaPts = static_cast<int>(baLen / 3);
      if (nBaPts >= 10) {
        baPts.resize(static_cast<size_t>(nBaPts) * 3u);
        env->GetFloatArrayRegion(baPointsWorldMJ, 0, nBaPts * 3, baPts.data());
        if (env->ExceptionCheck()) return -1;
      } else {
        nBaPts = 0;
      }
    }

    std::string diag;
    laser_plane_solvers::RefinementResult res;
    const int status = laser_plane_solvers::solveVioOrbitFromRays(
        numFrames,
        poses.data(),
        tsSec.data(),
        rx.data(),
        ry.data(),
        rayCounts.data(),
        rayOffsets.data(),
        twists.empty() ? nullptr : twists.data(),
        hasSeed ? seed4 : nullptr,
        deltasRaw.empty() ? nullptr : deltasRaw.data(),
        static_cast<int>(deltasRaw.size()),
        nBaPts > 0 ? baPts.data() : nullptr,
        nBaPts,
        allowWideBootstrap == JNI_TRUE,
        res,
        outDiag1J ? &diag : nullptr);
    if (outDiag1J) writeJniDiagString(env, outDiag1J, diag);
    if (status == 1) {
      double out26[26];
      res.packTo26(out26);
      env->SetDoubleArrayRegion(outResult26J, 0, 26, out26);
      if (env->ExceptionCheck()) return -1;
    }
    return status;
  } catch (...) {
    return -1;
  }
}

#endif  // LASER_PLANE_SOLVERS_HOST_TEST

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
