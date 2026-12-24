#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cpu_topology.h"
#include "vk_compute_hub.h"

#define LEXP_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "NativeLaserExp", __VA_ARGS__)
#define LEXP_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "NativeLaserExp", __VA_ARGS__)
#define LEXP_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "NativeLaserExp", __VA_ARGS__)

namespace {

// ============================================================================
// Shared constants matching LaserCnnPostProcessor, LaserReflectionCleaner,
// LaserOnlyExporter, and SplatExporter 100%.
// ============================================================================

constexpr float kKeepProbThresh = 0.28f;
constexpr float kRecoverProbThresh = 0.55f;
constexpr float kRecoverNeighborThresh = 0.40f;
constexpr int kGateRadiusPx = 2;
constexpr float kMinExcessRidgeContrast = 0.045f;
constexpr float kRecoverCorridorHalfPx = 55.0f;
constexpr int kRecoverMinRunLen = 5;
constexpr float kRoughSlicePriorTolPx = 45.0f;
constexpr double kRoughSlicePriorBonus = 2.2;

constexpr double kRsMaxOmegaRadS = 6.0;
constexpr double kRsMaxVelMS = 2.5;

constexpr int kMinCleanPoints = 200;
constexpr int kMinSweepBuckets = 3;
constexpr int64_t kMaxGridCells = 8000000LL;

constexpr size_t kIoBufferBytes = 256 * 1024; // 256 KB buffered file I/O

inline int roundToEvenInt(double x) {
    return static_cast<int>(std::rint(x));
}

inline int roundToEvenInt(float x) {
    return static_cast<int>(std::rint(x));
}

inline float cnnResScale(int cnnW) {
    return std::max(1.0f, static_cast<float>(cnnW) / 384.0f);
}

// ============================================================================
// Endian-safe binary little-endian serialization & buffered 256 KB file writer
// ============================================================================

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
inline uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8) |
           ((v & 0xFF000000u) >> 24);
}
#endif

inline float readLeFloat32(const uint8_t* src) {
    uint32_t u = 0;
    std::memcpy(&u, src, sizeof(uint32_t));
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    u = bswap32(u);
#endif
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline void writeLeFloat32(uint8_t* dst, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    u = bswap32(u);
#endif
    std::memcpy(dst, &u, sizeof(uint32_t));
}

class BufferedFileWriter {
public:
    explicit BufferedFileWriter(size_t bufCap = kIoBufferBytes)
        : buf_(bufCap), pos_(0), fp_(nullptr), ok_(false) {}

    ~BufferedFileWriter() {
        close();
    }

    bool open(const std::string& path) {
        close();
        if (path.empty()) return false;
        fp_ = std::fopen(path.c_str(), "wb");
        pos_ = 0;
        ok_ = (fp_ != nullptr);
        return ok_;
    }

    bool writeBytes(const void* data, size_t len) {
        if (!ok_ || !fp_) return false;
        if (len == 0) return true;
        const auto* src = static_cast<const uint8_t*>(data);
        if (pos_ + len <= buf_.size()) {
            std::memcpy(buf_.data() + pos_, src, len);
            pos_ += len;
            return true;
        }
        if (!flushBuffer()) return false;
        if (len >= buf_.size()) {
            if (std::fwrite(src, 1, len, fp_) != len) {
                ok_ = false;
                return false;
            }
            return true;
        }
        std::memcpy(buf_.data(), src, len);
        pos_ = len;
        return true;
    }

    uint8_t* reserveRecord(size_t recBytes) {
        if (!ok_ || !fp_) return nullptr;
        if (pos_ + recBytes > buf_.size()) {
            if (!flushBuffer()) return nullptr;
        }
        uint8_t* p = buf_.data() + pos_;
        pos_ += recBytes;
        return p;
    }

    bool finish() {
        if (!fp_) return false;
        const bool flushed = flushBuffer();
        const int ffl = std::fflush(fp_);
        const int rc = std::fclose(fp_);
        fp_ = nullptr;
        ok_ = ok_ && flushed && (ffl == 0) && (rc == 0);
        return ok_;
    }

    void close() {
        if (fp_) {
            flushBuffer();
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

private:
    bool flushBuffer() {
        if (!ok_ || !fp_) return false;
        if (pos_ == 0) return true;
        const size_t w = std::fwrite(buf_.data(), 1, pos_, fp_);
        if (w != pos_) {
            ok_ = false;
            return false;
        }
        pos_ = 0;
        return true;
    }

    std::vector<uint8_t> buf_;
    size_t pos_;
    std::FILE* fp_;
    bool ok_;
};

bool readJString(JNIEnv* env, jstring js, std::string& out) {
    out.clear();
    if (!js) return false;
    const char* utf = env->GetStringUTFChars(js, nullptr);
    if (!utf) return false;
    out.assign(utf);
    env->ReleaseStringUTFChars(js, utf);
    return !out.empty();
}

bool readFloatTriplesMmFile(const std::string& path, std::vector<float>& outMm) {
    outMm.clear();
    if (path.empty()) return false;
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    const int64_t nPts = static_cast<int64_t>(st.st_size) / 12;
    if (nPts <= 0) return true;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    const size_t byteCount = static_cast<size_t>(nPts) * 12;
    std::vector<uint8_t> raw(byteCount);
    const size_t got = std::fread(raw.data(), 1, byteCount, fp);
    std::fclose(fp);
    const size_t actualPts = got / 12;
    outMm.resize(actualPts * 3);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (actualPts > 0) {
        std::memcpy(outMm.data(), raw.data(), actualPts * 12);
    }
#else
    for (size_t i = 0; i < actualPts * 3; ++i) {
        outMm[i] = readLeFloat32(raw.data() + i * 4);
    }
#endif
    return true;
}

bool writeFloatTriplesMmFile(const std::string& path, const float* ptsMm, size_t floatCount) {
    if (path.empty()) return false;
    const size_t validFloats = (floatCount / 3) * 3;
    if (validFloats == 0) {
        // 0-byte file signals all points on this frame were rejected as reflections
        // (prevents callers from falling back to raw laser/fNNNNN.f32).
        std::FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        return std::fclose(fp) == 0;
    }
    BufferedFileWriter writer(kIoBufferBytes);
    if (!writer.open(path)) return false;
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (!writer.writeBytes(ptsMm, validFloats * sizeof(float))) return false;
#else
    for (size_t i = 0; i < validFloats; ++i) {
        uint8_t* dst = writer.reserveRecord(4);
        if (!dst) return false;
        writeLeFloat32(dst, ptsMm[i]);
    }
#endif
    return writer.finish();
}

// ============================================================================
// Intrinsics, Rolling-Shutter FrameTwist, and Laser Plane models
// ============================================================================

struct IntrinsicsCpp {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    int srcW = 0;
    int srcH = 0;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    double k3 = 0.0;
    bool hasDist = false;
    bool valid = false;

    static IntrinsicsCpp fromArray(const double* a, int len) {
        IntrinsicsCpp m;
        if (!a || len < 6) return m;
        m.fx = a[0];
        m.fy = a[1];
        m.cx = a[2];
        m.cy = a[3];
        m.srcW = static_cast<int>(std::llround(a[4]));
        m.srcH = static_cast<int>(std::llround(a[5]));
        if (len >= 7) m.k1 = a[6];
        if (len >= 8) m.k2 = a[7];
        if (len >= 9) m.p1 = a[8];
        if (len >= 10) m.p2 = a[9];
        if (len >= 11) m.k3 = a[10];
        m.hasDist = (std::fabs(m.k1) > 0.0 || std::fabs(m.k2) > 0.0 ||
                     std::fabs(m.p1) > 0.0 || std::fabs(m.p2) > 0.0 ||
                     std::fabs(m.k3) > 0.0);
        m.valid = std::isfinite(m.fx) && std::isfinite(m.fy) &&
                  std::isfinite(m.cx) && std::isfinite(m.cy) &&
                  m.fx > 10.0 && m.fy > 10.0 && m.srcW > 0 && m.srcH > 0;
        return m;
    }
};

struct LaserPlaneCpp {
    double nx = 0.0;
    double ny = 0.0;
    double nz = 0.0;
    double dMm = 0.0;
    bool valid = false;

    static LaserPlaneCpp fromArray(const double* a, int len) {
        LaserPlaneCpp p;
        if (!a || len < 4) return p;
        p.nx = a[0];
        p.ny = a[1];
        p.nz = a[2];
        p.dMm = a[3];
        const double n2 = p.nx * p.nx + p.ny * p.ny + p.nz * p.nz;
        p.valid = std::isfinite(n2) && n2 > 0.5 && std::isfinite(p.dMm) && std::fabs(p.dMm) >= 5.0;
        return p;
    }
};

inline void projectCameraToPixel(
    double x, double y, double z,
    const IntrinsicsCpp& intr,
    double& outU, double& outV
) {
    const double xn = x / z;
    const double yn = y / z;
    const double r2 = xn * xn + yn * yn;
    const double r4 = r2 * r2;
    const double radial = 1.0 + intr.k1 * r2 + intr.k2 * r4 + intr.k3 * r4 * r2;
    const double xd = xn * radial + 2.0 * intr.p1 * xn * yn + intr.p2 * (r2 + 2.0 * xn * xn);
    const double yd = yn * radial + intr.p1 * (r2 + 2.0 * yn * yn) + 2.0 * intr.p2 * xn * yn;
    outU = intr.fx * xd + intr.cx;
    outV = intr.fy * yd + intr.cy;
}

// Exact 2D Newton-Raphson Brown-Conrady undistortion with fixed-point fallback.
inline void undistortPixelToRay(
    double u, double v,
    const IntrinsicsCpp& intr,
    double& outX, double& outY
) {
    const double xd = (u - intr.cx) / intr.fx;
    const double yd = (v - intr.cy) / intr.fy;
    if (!intr.hasDist) {
        outX = xd;
        outY = yd;
        return;
    }
    double x = xd;
    double y = yd;
    for (int iter = 0; iter < 8; ++iter) {
        const double r2 = x * x + y * y;
        if (!std::isfinite(r2) || r2 > 16.0) break;
        const double r4 = r2 * r2;
        const double radial = 1.0 + intr.k1 * r2 + intr.k2 * r4 + intr.k3 * r4 * r2;
        const double fxv = x * radial + 2.0 * intr.p1 * x * y + intr.p2 * (r2 + 2.0 * x * x);
        const double fyv = y * radial + intr.p1 * (r2 + 2.0 * y * y) + 2.0 * intr.p2 * x * y;
        const double ex = fxv - xd;
        const double ey = fyv - yd;
        if (std::fabs(ex) + std::fabs(ey) < 1e-11) break;

        const double drad = intr.k1 + r2 * (2.0 * intr.k2 + 3.0 * intr.k3 * r2);
        const double j00 = radial + 2.0 * x * x * drad + 2.0 * intr.p1 * y + 6.0 * intr.p2 * x;
        const double j01 = 2.0 * x * y * drad + 2.0 * intr.p1 * x + 2.0 * intr.p2 * y;
        const double j11 = radial + 2.0 * y * y * drad + 6.0 * intr.p1 * y + 2.0 * intr.p2 * x;
        const double det = j00 * j11 - j01 * j01;
        if (!std::isfinite(det) || std::fabs(det) < 1e-9) {
            if (std::fabs(radial) < 1e-6) break;
            const double dx = 2.0 * intr.p1 * x * y + intr.p2 * (r2 + 2.0 * x * x);
            const double dy = intr.p1 * (r2 + 2.0 * y * y) + 2.0 * intr.p2 * x * y;
            x = (xd - dx) / radial;
            y = (yd - dy) / radial;
        } else {
            const double invDet = 1.0 / det;
            const double stepX = std::clamp((j11 * ex - j01 * ey) * invDet, -0.5, 0.5);
            const double stepY = std::clamp((-j01 * ex + j00 * ey) * invDet, -0.5, 0.5);
            x -= stepX;
            y -= stepY;
            if (std::fabs(stepX) + std::fabs(stepY) < 1e-11) break;
        }
    }
    outX = x;
    outY = y;
}

struct FrameTwistCpp {
    double skewSec = 0.0;
    double omX = 0.0, omY = 0.0, omZ = 0.0;
    double velX = 0.0, velY = 0.0, velZ = 0.0;
    double fy = 0.0, cy = 0.0;
    int frameHeight = 0;
    double invHm1 = 1.0;
    double k1 = 0.0, k2 = 0.0, p1 = 0.0, p2 = 0.0, k3 = 0.0;
    bool hasDist = false;
    bool active = false;

    static int inferFrameHeight(double cy, int fallbackH) {
        if (fallbackH >= 16) return fallbackH;
        if (!std::isfinite(cy) || cy <= 16.0) return 0;
        if (cy >= 640.0 && cy <= 820.0) return 1440;
        if (cy >= 460.0 && cy <= 610.0) return 1080;
        if (cy >= 310.0 && cy <= 410.0) return 720;
        if (cy >= 200.0 && cy <= 280.0) return 480;
        return std::max(16, static_cast<int>(std::llround(cy * 2.0)));
    }

    static FrameTwistCpp create(
        const double* twist9, int len,
        int fallbackH,
        const double* dist5
    ) {
        FrameTwistCpp tw;
        if (!twist9 || len < 9) return tw;
        const double skew = twist9[0];
        const double ox = twist9[1], oy = twist9[2], oz = twist9[3];
        const double vx = twist9[4], vy = twist9[5], vz = twist9[6];
        const double fy = twist9[7], cy = twist9[8];
        const int h = inferFrameHeight(cy, fallbackH);
        if (h < 16 || !std::isfinite(skew) || skew < 0.0005 || skew > 0.040) return tw;
        if (!std::isfinite(fy) || fy <= 10.0 || !std::isfinite(cy)) return tw;
        if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
            !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
            return tw;
        }
        const double wNorm = std::sqrt(ox * ox + oy * oy + oz * oz);
        const double vNorm = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (wNorm < 1e-4 && vNorm < 1e-4) return tw;
        const double wScale = (wNorm > kRsMaxOmegaRadS) ? (kRsMaxOmegaRadS / wNorm) : 1.0;
        const double vScale = (vNorm > kRsMaxVelMS) ? (kRsMaxVelMS / vNorm) : 1.0;
        tw.skewSec = skew;
        tw.omX = ox * wScale;
        tw.omY = oy * wScale;
        tw.omZ = oz * wScale;
        tw.velX = vx * vScale;
        tw.velY = vy * vScale;
        tw.velZ = vz * vScale;
        tw.fy = fy;
        tw.cy = cy;
        tw.frameHeight = h;
        tw.invHm1 = 1.0 / static_cast<double>(std::max(1, h - 1));
        if (dist5) {
            tw.k1 = dist5[0];
            tw.k2 = dist5[1];
            tw.p1 = dist5[2];
            tw.p2 = dist5[3];
            tw.k3 = dist5[4];
            tw.hasDist = (tw.k1 != 0.0 || tw.k2 != 0.0 || tw.p1 != 0.0 || tw.p2 != 0.0 || tw.k3 != 0.0);
        }
        tw.active = true;
        return tw;
    }

    double rowDtFromPreRsNorm(double xn, double yn) const {
        double yd = yn;
        if (hasDist) {
            const double r2 = std::min(2.5, xn * xn + yn * yn);
            const double r4 = r2 * r2;
            const double rad = std::clamp(1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2, 0.6, 1.4);
            yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
        }
        const double vRow = std::clamp(fy * yd + cy, 0.0, static_cast<double>(frameHeight - 1));
        return skewSec * (vRow * invHm1 - 0.5);
    }

    double rowDtFromPixelRow(double vPx) const {
        const double vRow = std::clamp(vPx, 0.0, static_cast<double>(frameHeight - 1));
        return skewSec * (vRow * invHm1 - 0.5);
    }

    void rotateRay(double px, double py, double pz, double dt, double& ox, double& oy, double& oz) const {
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
            ox = px * c + cxp * s + kx * kdp * c1;
            oy = py * c + cyp * s + ky * kdp * c1;
            oz = pz * c + czp * s + kz * kdp * c1;
        } else {
            ox = px + (ry * pz - rz * py);
            oy = py + (rz * px - rx * pz);
            oz = pz + (rx * py - ry * px);
        }
    }

    void forwardPreRsToMid(
        double pxTv, double pyTv, double pzTv,
        double dt, double unitScaleFromMeters,
        double& ox, double& oy, double& oz
    ) const {
        rotateRay(pxTv, pyTv, pzTv, dt, ox, oy, oz);
        ox += velX * unitScaleFromMeters * dt;
        oy += velY * unitScaleFromMeters * dt;
        oz += velZ * unitScaleFromMeters * dt;
    }

    bool invertMidToPreRs(
        double pxMid, double pyMid, double pzMid,
        double unitScaleFromMeters,
        double& ox, double& oy, double& oz
    ) const {
        if (!std::isfinite(pxMid) || !std::isfinite(pyMid) || !std::isfinite(pzMid) ||
            pzMid <= 1e-4 * unitScaleFromMeters) {
            return false;
        }
        const double vxU = velX * unitScaleFromMeters;
        const double vyU = velY * unitScaleFromMeters;
        const double vzU = velZ * unitScaleFromMeters;
        double dt = rowDtFromPreRsNorm(pxMid / pzMid, pyMid / pzMid);
        double tx = pxMid, ty = pyMid, tz = pzMid;
        for (int iter = 0; iter < 3; ++iter) {
            const double sx = pxMid - vxU * dt;
            const double sy = pyMid - vyU * dt;
            const double sz = pzMid - vzU * dt;
            rotateRay(sx, sy, sz, -dt, tx, ty, tz);
            if (!std::isfinite(tz) || tz <= 1e-4 * unitScaleFromMeters) return false;
            dt = rowDtFromPreRsNorm(tx / tz, ty / tz);
        }
        ox = tx;
        oy = ty;
        oz = tz;
        return true;
    }
};

// ============================================================================
// Symmetric 3x3 Jacobi Eigensolver (smallest eigenvector)
// ============================================================================

bool smallestEigenvector3x3(
    double a00, double a01, double a02,
    double a11, double a12, double a22,
    double& outNx, double& outNy, double& outNz
) {
    double a[3][3] = {
        {a00, a01, a02},
        {a01, a11, a12},
        {a02, a12, a22},
    };
    double v[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    for (int iter = 0; iter < 24; ++iter) {
        int p = 0, q = 1;
        double maxOff = std::fabs(a[0][1]);
        if (std::fabs(a[0][2]) > maxOff) { maxOff = std::fabs(a[0][2]); p = 0; q = 2; }
        if (std::fabs(a[1][2]) > maxOff) { maxOff = std::fabs(a[1][2]); p = 1; q = 2; }
        if (maxOff < 1e-12) break;

        const double diff = a[q][q] - a[p][p];
        double t = 0.0;
        if (std::fabs(a[p][q]) >= 1e-30) {
            const double phi = diff / (2.0 * a[p][q]);
            t = (phi >= 0.0)
                ? (1.0 / (phi + std::sqrt(1.0 + phi * phi)))
                : (-1.0 / (-phi + std::sqrt(1.0 + phi * phi)));
        }
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double app = a[p][p];
        const double aqq = a[q][q];
        const double apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r != p && r != q) {
                const double arp = a[r][p];
                const double arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            const double vrp = v[r][p];
            const double vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    int minIdx = 0;
    if (a[1][1] < a[minIdx][minIdx]) minIdx = 1;
    if (a[2][2] < a[minIdx][minIdx]) minIdx = 2;
    const double nx = v[0][minIdx];
    const double ny = v[1][minIdx];
    const double nz = v[2][minIdx];
    const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!std::isfinite(norm) || norm < 1e-12) return false;
    outNx = nx / norm;
    outNy = ny / norm;
    outNz = nz / norm;
    return true;
}

// ============================================================================
// Part A: LaserCnnPostProcessor C++ kernels
// ============================================================================

void applyPhysicsExcessRidgeGateCpp(
    float* probMap,
    const float* excessMap,
    int cnnW, int cnnH,
    float minRidgeContrast,
    int flankRadiusPx,
    int roiMinX, int roiMinY, int roiMaxX, int roiMaxY
) {
    if (!probMap || !excessMap || cnnW < 4 || cnnH < 4) return;
    const int r = std::clamp(
        flankRadiusPx > 0 ? flankRadiusPx : roundToEvenInt(6.0f * cnnResScale(cnnW)),
        3, 24
    );
    const int peakRad = (cnnW >= 720) ? 2 : 1;
    const int yLo = std::clamp(roiMinY, 0, cnnH - 1);
    const int yHi = std::clamp(roiMaxY, yLo, cnnH - 1);
    const int xLo = std::clamp(roiMinX, 0, cnnW - 1);
    const int xHi = std::clamp(roiMaxX, xLo, cnnW - 1);

    for (int y = yLo; y <= yHi; ++y) {
        const int ro = y * cnnW;
        const int py0 = std::max(0, y - peakRad);
        const int py1 = std::min(cnnH - 1, y + peakRad);
        const int yFlankLo = std::max(0, y - r) * cnnW;
        const int yFlankHi = std::min(cnnH - 1, y + r) * cnnW;
        for (int x = xLo; x <= xHi; ++x) {
            const int idx = ro + x;
            if (probMap[idx] < 0.05f) continue;
            const int px0 = std::max(0, x - peakRad);
            const int px1 = std::min(cnnW - 1, x + peakRad);
            float maxLocal = 0.0f;
            for (int py = py0; py <= py1; ++py) {
                const int pro = py * cnnW;
                for (int px = px0; px <= px1; ++px) {
                    const float v = excessMap[pro + px];
                    if (v > maxLocal) maxLocal = v;
                }
            }
            const float bgH = std::max(excessMap[ro + std::max(0, x - r)], excessMap[ro + std::min(cnnW - 1, x + r)]);
            const float bgV = std::max(excessMap[yFlankLo + x], excessMap[yFlankHi + x]);
            const float ridge = std::max(maxLocal - bgH, maxLocal - bgV);
            if (ridge < minRidgeContrast) {
                probMap[idx] = 0.0f;
            }
        }
    }
}

void suppressSecondaryProbRidgesCpp(
    float* probMap,
    int cnnW, int cnnH,
    float peakThresh,
    int roiMinX, int roiMinY, int roiMaxX, int roiMaxY,
    const float* roughSlicePx, int roughSliceCount,
    int roughSliceSrcW, int roughSliceSrcH
) {
    if (!probMap || cnnW <= 0 || cnnH <= 0) return;
    const int scanY0 = std::clamp(roiMinY, 0, cnnH - 1);
    const int scanY1 = std::clamp(roiMaxY, scanY0, cnnH - 1);
    const int scanX0 = std::clamp(roiMinX, 0, cnnW - 1);
    const int scanX1 = std::clamp(roiMaxX, scanX0, cnnW - 1);

    int minX = cnnW, maxX = -1, minY = cnnH, maxY = -1;
    int pMinX = cnnW, pMaxX = -1, pMinY = cnnH, pMaxY = -1;
    int active = 0;
    for (int y = scanY0; y <= scanY1; ++y) {
        const int ro = y * cnnW;
        for (int x = scanX0; x <= scanX1; ++x) {
            const float p = probMap[ro + x];
            if (p >= peakThresh) {
                if (x < pMinX) pMinX = x;
                if (x > pMaxX) pMaxX = x;
                if (y < pMinY) pMinY = y;
                if (y > pMaxY) pMaxY = y;
            }
            if (p >= 0.35f) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
                active++;
            }
        }
    }

    const float scale = cnnResScale(cnnW);
    const int minActive = roundToEvenInt(10.0f * scale);
    if (active < minActive || pMaxX < pMinX) return;

    const bool vertical = (maxY - minY) >= (maxX - minX);
    const int axisLen = vertical ? cnnH : cnnW;
    const int crossLen = vertical ? cnnW : cnnH;
    const int sMin = vertical ? minY : minX;
    const int sMax = vertical ? maxY : maxX;
    const int cMin = std::clamp(vertical ? pMinX : pMinY, 0, crossLen - 1);
    const int cMax = std::clamp(vertical ? pMaxX : pMaxY, cMin, crossLen - 1);

    constexpr int kMaxPeaks = 3;
    std::vector<int> peakPos(static_cast<size_t>(axisLen) * kMaxPeaks, -1);
    std::vector<float> peakVal(static_cast<size_t>(axisLen) * kMaxPeaks, 0.0f);
    std::vector<int> peakCnt(static_cast<size_t>(axisLen), 0);
    std::vector<uint8_t> used(static_cast<size_t>(crossLen), 0);

    bool anyOverlap = false;
    const int minSep = roundToEvenInt(5.0f * scale);
    const int maxChainCrossDist = roundToEvenInt(6.0f * scale);
    const int maxChainGapS = roundToEvenInt(4.0f * scale);
    const int loseHalf = roundToEvenInt(4.0f * scale);
    const int winProtect = roundToEvenInt(3.0f * scale);

    for (int s = sMin; s <= sMax; ++s) {
        int k = 0;
        std::memset(used.data() + cMin, 0, static_cast<size_t>(cMax - cMin + 1));
        const int rowOff = vertical ? (s * cnnW) : 0;
        while (k < kMaxPeaks) {
            int bestC = -1;
            float bestP = peakThresh;
            if (vertical) {
                for (int c = cMin; c <= cMax; ++c) {
                    if (used[c]) continue;
                    const float p = probMap[rowOff + c];
                    if (p >= bestP) {
                        bestP = p;
                        bestC = c;
                    }
                }
            } else {
                for (int c = cMin; c <= cMax; ++c) {
                    if (used[c]) continue;
                    const float p = probMap[c * cnnW + s];
                    if (p >= bestP) {
                        bestP = p;
                        bestC = c;
                    }
                }
            }
            if (bestC < 0) break;
            peakPos[s * kMaxPeaks + k] = bestC;
            peakVal[s * kMaxPeaks + k] = bestP;
            k++;
            const int lo = std::max(cMin, bestC - minSep);
            const int hi = std::min(cMax, bestC + minSep);
            for (int u = lo; u <= hi; ++u) used[u] = 1;
        }
        peakCnt[s] = k;
        if (k >= 2) anyOverlap = true;
    }
    if (!anyOverlap) return;

    std::vector<int> chainId(static_cast<size_t>(axisLen) * kMaxPeaks, -1);
    std::vector<int> chainLastS;
    std::vector<int> chainLastC;
    std::vector<int> chainLen;
    std::vector<double> chainProbSum;
    chainLastS.reserve(16);
    chainLastC.reserve(16);
    chainLen.reserve(16);
    chainProbSum.reserve(16);

    const int sliceN = (roughSlicePx != nullptr && roughSliceCount >= 4) ? roughSliceCount : 0;
    const bool hasRoughSlice = (sliceN >= 4 && roughSliceSrcW > 0 && roughSliceSrcH > 0);
    const float invSx = hasRoughSlice ? (static_cast<float>(roughSliceSrcW) / static_cast<float>(cnnW)) : 1.0f;
    const float invSy = hasRoughSlice ? (static_cast<float>(roughSliceSrcH) / static_cast<float>(cnnH)) : 1.0f;
    const float sliceTol2 = kRoughSlicePriorTolPx * kRoughSlicePriorTolPx;
    std::vector<int> chainNearSlice;
    if (hasRoughSlice) chainNearSlice.reserve(16);

    auto isNearRoughSlice = [&](int s, int c) -> bool {
        if (!hasRoughSlice || !roughSlicePx) return false;
        const int xCnn = vertical ? c : s;
        const int yCnn = vertical ? s : c;
        const float uFull = (static_cast<float>(xCnn) + 0.5f) * invSx - 0.5f;
        const float vFull = (static_cast<float>(yCnn) + 0.5f) * invSy - 0.5f;
        for (int j = 0; j < sliceN; ++j) {
            const float su = roughSlicePx[j * 2];
            const float sv = roughSlicePx[j * 2 + 1];
            if (!std::isfinite(su) || !std::isfinite(sv)) continue;
            const float dx = uFull - su;
            const float dy = vFull - sv;
            if (dx * dx + dy * dy <= sliceTol2) return true;
        }
        return false;
    };

    for (int s = sMin; s <= sMax; ++s) {
        const int k = peakCnt[s];
        if (k == 0) continue;
        int claimed[kMaxPeaks] = {-1, -1, -1};
        int claimedN = 0;
        auto isClaimed = [&](int cid) -> bool {
            for (int ci = 0; ci < claimedN; ++ci) {
                if (claimed[ci] == cid) return true;
            }
            return false;
        };

        for (int pi = 0; pi < k; ++pi) {
            const int c = peakPos[s * kMaxPeaks + pi];
            const float p = peakVal[s * kMaxPeaks + pi];
            const bool nearSlice = hasRoughSlice ? isNearRoughSlice(s, c) : false;
            int bestCid = -1;
            int bestDist = maxChainCrossDist;
            const int numChains = static_cast<int>(chainLastS.size());
            for (int cid = 0; cid < numChains; ++cid) {
                if (isClaimed(cid)) continue;
                const int ds = s - chainLastS[cid];
                if (ds < 1 || ds > maxChainGapS) continue;
                const int dc = std::abs(c - chainLastC[cid]);
                if (dc < bestDist) {
                    bestDist = dc;
                    bestCid = cid;
                }
            }
            if (bestCid >= 0) {
                claimed[claimedN++] = bestCid;
                chainId[s * kMaxPeaks + pi] = bestCid;
                chainLastS[bestCid] = s;
                chainLastC[bestCid] = c;
                chainLen[bestCid] += 1;
                chainProbSum[bestCid] += static_cast<double>(p);
                if (hasRoughSlice && nearSlice) {
                    chainNearSlice[bestCid] += 1;
                }
            } else {
                const int cid = static_cast<int>(chainLastS.size());
                claimed[claimedN++] = cid;
                chainId[s * kMaxPeaks + pi] = cid;
                chainLastS.push_back(s);
                chainLastC.push_back(c);
                chainLen.push_back(1);
                chainProbSum.push_back(static_cast<double>(p));
                if (hasRoughSlice) {
                    chainNearSlice.push_back(nearSlice ? 1 : 0);
                }
            }
        }
    }

    const size_t nChains = chainLen.size();
    std::vector<double> scores(nChains, 0.0);
    for (size_t cid = 0; cid < nChains; ++cid) {
        const double l = static_cast<double>(chainLen[cid]);
        const double meanP = (l > 0.0) ? (chainProbSum[cid] / l) : 0.0;
        const double baseScore = std::pow(l, 1.35) * meanP;
        const int near = hasRoughSlice ? chainNearSlice[cid] : 0;
        double sliceBonus = 1.0;
        if (hasRoughSlice && near >= 2 && l > 0.0) {
            const double frac = std::clamp(static_cast<double>(near) / l / 0.35, 0.0, 1.0);
            sliceBonus = 1.0 + (kRoughSlicePriorBonus - 1.0) * frac;
        }
        scores[cid] = baseScore * sliceBonus;
    }

    int prevWinCid = -1;
    for (int s = sMin; s <= sMax; ++s) {
        const int k = peakCnt[s];
        if (k == 0) continue;
        if (k == 1) {
            prevWinCid = chainId[s * kMaxPeaks];
            continue;
        }
        int winPi = 0;
        double winScore = -std::numeric_limits<double>::infinity();
        for (int pi = 0; pi < k; ++pi) {
            const int cid = chainId[s * kMaxPeaks + pi];
            if (cid < 0) continue;
            const double bonus = (cid == prevWinCid) ? 1.25 : 1.0;
            const double sc = scores[cid] * bonus;
            if (sc > winScore) {
                winScore = sc;
                winPi = pi;
            }
        }
        const int winC = peakPos[s * kMaxPeaks + winPi];
        prevWinCid = chainId[s * kMaxPeaks + winPi];
        for (int pi = 0; pi < k; ++pi) {
            if (pi == winPi) continue;
            const int loseC = peakPos[s * kMaxPeaks + pi];
            const int lo = std::max(0, loseC - loseHalf);
            const int hi = std::min(crossLen - 1, loseC + loseHalf);
            for (int c = lo; c <= hi; ++c) {
                if (std::abs(c - winC) <= winProtect) continue;
                if (vertical) {
                    probMap[s * cnnW + c] = 0.0f;
                } else {
                    probMap[c * cnnW + s] = 0.0f;
                }
            }
        }
    }
}

void prepareGateAndRecoveryMapsCpp(
    float* gateProb,
    const float* excessMap,
    int cnnW, int cnnH,
    float* recoverProb,
    float minRidgeContrast,
    int roiMinX, int roiMinY, int roiMaxX, int roiMaxY,
    const float* roughSlicePx, int roughSliceCount,
    int roughSliceSrcW, int roughSliceSrcH
) {
    const int n = cnnW * cnnH;
    if (!gateProb || !recoverProb || n <= 0) return;
    std::memcpy(recoverProb, gateProb, static_cast<size_t>(n) * sizeof(float));
    suppressSecondaryProbRidgesCpp(
        gateProb, cnnW, cnnH, kKeepProbThresh,
        roiMinX, roiMinY, roiMaxX, roiMaxY,
        roughSlicePx, roughSliceCount, roughSliceSrcW, roughSliceSrcH
    );
    if (excessMap) {
        applyPhysicsExcessRidgeGateCpp(
            recoverProb, excessMap, cnnW, cnnH, minRidgeContrast, -1,
            roiMinX, roiMinY, roiMaxX, roiMaxY
        );
    }
    suppressSecondaryProbRidgesCpp(
        recoverProb, cnnW, cnnH, kKeepProbThresh,
        roiMinX, roiMinY, roiMaxX, roiMaxY,
        roughSlicePx, roughSliceCount, roughSliceSrcW, roughSliceSrcH
    );
}

struct GatedFrameCpp {
    std::vector<float> keptMm;
    std::vector<uint8_t> coveredCols;
    std::vector<uint8_t> coveredRows;
    float verifiedCenterX = -1.0f;
    float verifiedCenterY = -1.0f;
};

GatedFrameCpp gateFullResPointsCpp(
    const float* pointsMm, int rawCount,
    const IntrinsicsCpp& intr,
    const float* gateProb, int cnnW, int cnnH,
    float keepThresh,
    int radiusPx,
    const FrameTwistCpp& rsTwist
) {
    GatedFrameCpp res;
    res.coveredCols.assign(static_cast<size_t>(std::max(0, cnnW)), 0);
    res.coveredRows.assign(static_cast<size_t>(std::max(0, cnnH)), 0);
    if (!pointsMm || rawCount <= 0 || !intr.valid || !gateProb || cnnW <= 0 || cnnH <= 0) {
        if (pointsMm && rawCount > 0) {
            res.keptMm.assign(pointsMm, pointsMm + static_cast<size_t>(rawCount) * 3);
        }
        return res;
    }

    const int effRadius = (radiusPx >= 0)
        ? radiusPx
        : std::clamp(roundToEvenInt(1.6f * cnnResScale(cnnW)), kGateRadiusPx, 5);
    const double sx = static_cast<double>(cnnW) / static_cast<double>(intr.srcW);
    const double sy = static_cast<double>(cnnH) / static_cast<double>(intr.srcH);
    res.keptMm.reserve(static_cast<size_t>(rawCount) * 3);

    int kept = 0;
    double sumUx = 0.0;
    double sumVy = 0.0;
    for (int i = 0; i < rawCount; ++i) {
        const size_t b = static_cast<size_t>(i) * 3;
        double x = static_cast<double>(pointsMm[b]);
        double y = static_cast<double>(pointsMm[b + 1]);
        double z = static_cast<double>(pointsMm[b + 2]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= 1e-3) continue;
        if (rsTwist.active) {
            double tx = 0.0, ty = 0.0, tz = 0.0;
            if (rsTwist.invertMidToPreRs(x, y, z, 1000.0, tx, ty, tz)) {
                x = tx;
                y = ty;
                z = tz;
                if (z <= 1e-3) continue;
            }
        }

        double uSrc = 0.0, vSrc = 0.0;
        projectCameraToPixel(x, y, z, intr, uSrc, vSrc);
        const double ux = (uSrc + 0.5) * sx - 0.5;
        const double vy = (vSrc + 0.5) * sy - 0.5;
        if (!std::isfinite(ux) || !std::isfinite(vy)) continue;
        const int ix = roundToEvenInt(ux);
        const int iy = roundToEvenInt(vy);
        if (ix < -effRadius || ix >= cnnW + effRadius || iy < -effRadius || iy >= cnnH + effRadius) continue;

        float pMax = 0.0f;
        const int y0 = std::max(0, iy - effRadius);
        const int y1 = std::min(cnnH - 1, iy + effRadius);
        const int x0 = std::max(0, ix - effRadius);
        const int x1 = std::min(cnnW - 1, ix + effRadius);
        for (int py = y0; py <= y1; ++py) {
            const int ro = py * cnnW;
            for (int px = x0; px <= x1; ++px) {
                const float p = gateProb[ro + px];
                if (p > pMax) pMax = p;
            }
        }
        if (pMax >= keepThresh) {
            res.keptMm.push_back(pointsMm[b]);
            res.keptMm.push_back(pointsMm[b + 1]);
            res.keptMm.push_back(pointsMm[b + 2]);
            kept++;
            sumUx += ux;
            sumVy += vy;
            if (ix >= 0 && ix < cnnW) res.coveredCols[ix] = 1;
            if (iy >= 0 && iy < cnnH) res.coveredRows[iy] = 1;
        }
    }
    if (kept >= 8) {
        res.verifiedCenterX = static_cast<float>(sumUx / kept);
        res.verifiedCenterY = static_cast<float>(sumVy / kept);
    }
    return res;
}

std::vector<float> extractRecoveryPixelsCpp(
    const float* probMap,
    const float* excessMap,
    int cnnW, int cnnH,
    const uint8_t* coveredCols,
    const uint8_t* coveredRows,
    float recoverThresh,
    float neighborThresh,
    float verifiedCenterX,
    float verifiedCenterY,
    float corridorHalfPx,
    int minRunLen
) {
    std::vector<float> out;
    if (!probMap || cnnW < 4 || cnnH < 4) return out;

    const float scale = cnnResScale(cnnW);
    const float effCorridor = (corridorHalfPx > 0.0f) ? corridorHalfPx : (kRecoverCorridorHalfPx * scale);
    const int effMinRunLen = (minRunLen > 0) ? minRunLen : roundToEvenInt(static_cast<float>(kRecoverMinRunLen) * scale);
    const int minActive = roundToEvenInt(8.0f * scale);
    const int neighborRad = roundToEvenInt(3.0f * scale);
    const int centroidRad = roundToEvenInt(3.0f * scale);
    const int flankR = std::clamp(roundToEvenInt(6.0f * scale), 4, 15);
    const int peakWin = (cnnW >= 720) ? 4 : 2;
    const bool hasExcess = (excessMap != nullptr);
    const int runMaxGapS = roundToEvenInt(3.0f * scale);
    const float runMaxJumpC = 6.0f * scale;

    int minX = cnnW, maxX = -1, minY = cnnH, maxY = -1;
    int activeCount = 0;
    for (int y = 0; y < cnnH; ++y) {
        const int ro = y * cnnW;
        for (int x = 0; x < cnnW; ++x) {
            if (probMap[ro + x] >= 0.45f) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
                activeCount++;
            }
        }
    }
    if (activeCount < minActive) return out;

    const bool verticalStripe = (maxY - minY) >= (maxX - minX);
    std::vector<int> rawS;
    std::vector<float> rawCross;
    rawS.reserve(256);
    rawCross.reserve(256);

    if (verticalStripe) {
        const int xLo = (verifiedCenterX >= 0.0f) ? std::max(0, static_cast<int>(verifiedCenterX - effCorridor)) : 0;
        const int xHi = (verifiedCenterX >= 0.0f) ? std::min(cnnW - 1, static_cast<int>(verifiedCenterX + effCorridor)) : (cnnW - 1);
        const int yStart = std::max(1, minY);
        const int yEnd = std::min(cnnH - 2, maxY);
        for (int y = yStart; y <= yEnd; ++y) {
            if (coveredRows && coveredRows[y]) continue;
            const int ro = y * cnnW;
            int bestX = -1;
            float bestP = recoverThresh;
            for (int x = xLo; x <= xHi; ++x) {
                const float p = probMap[ro + x];
                if (p >= bestP) {
                    bestP = p;
                    bestX = x;
                }
            }
            if (bestX < 0) continue;

            bool hasNeighbor = false;
            const int nx0 = std::max(0, bestX - neighborRad);
            const int nx1 = std::min(cnnW - 1, bestX + neighborRad);
            for (int nx = nx0; nx <= nx1; ++nx) {
                if (probMap[(y - 1) * cnnW + nx] >= neighborThresh ||
                    probMap[(y + 1) * cnnW + nx] >= neighborThresh) {
                    hasNeighbor = true;
                    break;
                }
            }
            if (!hasNeighbor) continue;

            double wSum = 0.0;
            double xSum = 0.0;
            const int cx0 = std::max(0, bestX - centroidRad);
            const int cx1 = std::min(cnnW - 1, bestX + centroidRad);
            if (hasExcess) {
                int peakX = bestX;
                float peakEx = -1.0f;
                for (int cx = cx0; cx <= cx1; ++cx) {
                    if (probMap[ro + cx] < 0.20f) continue;
                    const float ex = excessMap[ro + cx];
                    if (ex > peakEx) {
                        peakEx = ex;
                        peakX = cx;
                    }
                }
                const float bgEx = std::max(
                    excessMap[ro + std::max(0, peakX - flankR)],
                    excessMap[ro + std::min(cnnW - 1, peakX + flankR)]
                );
                if (peakEx - bgEx >= 0.025f) {
                    const int px0 = std::max(0, peakX - peakWin);
                    const int px1 = std::min(cnnW - 1, peakX + peakWin);
                    for (int cx = px0; cx <= px1; ++cx) {
                        const float p = probMap[ro + cx];
                        if (p < 0.12f) continue;
                        const float above = excessMap[ro + cx] - bgEx;
                        if (above <= 0.0f) continue;
                        const double w = static_cast<double>(above * above) * static_cast<double>(std::max(0.15f, p));
                        wSum += w;
                        xSum += w * static_cast<double>(cx);
                    }
                }
            }
            if (wSum <= 1e-6) {
                wSum = 0.0;
                xSum = 0.0;
                for (int cx = cx0; cx <= cx1; ++cx) {
                    const float p = probMap[ro + cx];
                    if (p < 0.20f) continue;
                    const float ex = hasExcess ? excessMap[ro + cx] : 0.0f;
                    const double w = static_cast<double>(p * p) * (0.35 + static_cast<double>(ex));
                    wSum += w;
                    xSum += w * static_cast<double>(cx);
                }
            }
            if (wSum > 1e-6) {
                rawS.push_back(y);
                rawCross.push_back(static_cast<float>(xSum / wSum));
            }
        }
    } else {
        const int yLo = (verifiedCenterY >= 0.0f) ? std::max(0, static_cast<int>(verifiedCenterY - effCorridor)) : 0;
        const int yHi = (verifiedCenterY >= 0.0f) ? std::min(cnnH - 1, static_cast<int>(verifiedCenterY + effCorridor)) : (cnnH - 1);
        const int xStart = std::max(1, minX);
        const int xEnd = std::min(cnnW - 2, maxX);
        for (int x = xStart; x <= xEnd; ++x) {
            if (coveredCols && coveredCols[x]) continue;
            int bestY = -1;
            float bestP = recoverThresh;
            for (int y = yLo; y <= yHi; ++y) {
                const float p = probMap[y * cnnW + x];
                if (p >= bestP) {
                    bestP = p;
                    bestY = y;
                }
            }
            if (bestY < 0) continue;

            bool hasNeighbor = false;
            const int ny0 = std::max(0, bestY - neighborRad);
            const int ny1 = std::min(cnnH - 1, bestY + neighborRad);
            for (int ny = ny0; ny <= ny1; ++ny) {
                if (probMap[ny * cnnW + (x - 1)] >= neighborThresh ||
                    probMap[ny * cnnW + (x + 1)] >= neighborThresh) {
                    hasNeighbor = true;
                    break;
                }
            }
            if (!hasNeighbor) continue;

            double wSum = 0.0;
            double ySum = 0.0;
            const int cy0 = std::max(0, bestY - centroidRad);
            const int cy1 = std::min(cnnH - 1, bestY + centroidRad);
            if (hasExcess) {
                int peakY = bestY;
                float peakEx = -1.0f;
                for (int cy = cy0; cy <= cy1; ++cy) {
                    const int idx = cy * cnnW + x;
                    if (probMap[idx] < 0.20f) continue;
                    const float ex = excessMap[idx];
                    if (ex > peakEx) {
                        peakEx = ex;
                        peakY = cy;
                    }
                }
                const float bgEx = std::max(
                    excessMap[std::max(0, peakY - flankR) * cnnW + x],
                    excessMap[std::min(cnnH - 1, peakY + flankR) * cnnW + x]
                );
                if (peakEx - bgEx >= 0.025f) {
                    const int py0 = std::max(0, peakY - peakWin);
                    const int py1 = std::min(cnnH - 1, peakY + peakWin);
                    for (int cy = py0; cy <= py1; ++cy) {
                        const int idx = cy * cnnW + x;
                        const float p = probMap[idx];
                        if (p < 0.12f) continue;
                        const float above = excessMap[idx] - bgEx;
                        if (above <= 0.0f) continue;
                        const double w = static_cast<double>(above * above) * static_cast<double>(std::max(0.15f, p));
                        wSum += w;
                        ySum += w * static_cast<double>(cy);
                    }
                }
            }
            if (wSum <= 1e-6) {
                wSum = 0.0;
                ySum = 0.0;
                for (int cy = cy0; cy <= cy1; ++cy) {
                    const int idx = cy * cnnW + x;
                    const float p = probMap[idx];
                    if (p < 0.20f) continue;
                    const float ex = hasExcess ? excessMap[idx] : 0.0f;
                    const double w = static_cast<double>(p * p) * (0.35 + static_cast<double>(ex));
                    wSum += w;
                    ySum += w * static_cast<double>(cy);
                }
            }
            if (wSum > 1e-6) {
                rawS.push_back(x);
                rawCross.push_back(static_cast<float>(ySum / wSum));
            }
        }
    }

    const size_t total = rawS.size();
    out.reserve(total * 2);
    size_t start = 0;
    while (start < total) {
        size_t end = start + 1;
        while (end < total &&
               (rawS[end] - rawS[end - 1]) <= runMaxGapS &&
               std::fabs(rawCross[end] - rawCross[end - 1]) <= runMaxJumpC) {
            end++;
        }
        if (static_cast<int>(end - start) >= effMinRunLen) {
            for (size_t k = start; k < end; ++k) {
                if (verticalStripe) {
                    out.push_back(rawCross[k]);
                    out.push_back(static_cast<float>(rawS[k]));
                } else {
                    out.push_back(static_cast<float>(rawS[k]));
                    out.push_back(rawCross[k]);
                }
            }
        }
        start = end;
    }
    return out;
}

std::vector<float> triangulateRecoveryPixelsCpp(
    const float* pixelsCnn, int pairCount,
    const IntrinsicsCpp& intr,
    const LaserPlaneCpp& plane,
    int cnnW, int cnnH,
    const FrameTwistCpp& rsTwist
) {
    std::vector<float> out;
    if (!pixelsCnn || pairCount <= 0 || !intr.valid || !plane.valid || cnnW <= 0 || cnnH <= 0) {
        return out;
    }
    const double sx = static_cast<double>(intr.srcW) / static_cast<double>(cnnW);
    const double sy = static_cast<double>(intr.srcH) / static_cast<double>(cnnH);
    out.reserve(static_cast<size_t>(pairCount) * 3);

    for (int i = 0; i < pairCount; ++i) {
        const double uSrc = (static_cast<double>(pixelsCnn[i * 2]) + 0.5) * sx - 0.5;
        const double vSrc = (static_cast<double>(pixelsCnn[i * 2 + 1]) + 0.5) * sy - 0.5;
        double rx = 0.0, ry = 0.0;
        undistortPixelToRay(uSrc, vSrc, intr, rx, ry);
        const double denom = plane.nx * rx + plane.ny * ry + plane.nz;
        if (std::fabs(denom) < 1e-6) continue;
        const double zMm = plane.dMm / denom;
        if (!std::isfinite(zMm) || zMm < 80.0 || zMm > 1100.0) continue;
        double xMm = rx * zMm;
        double yMm = ry * zMm;
        double zOutMm = zMm;
        if (!std::isfinite(xMm) || !std::isfinite(yMm)) continue;
        if (rsTwist.active) {
            const double dt = rsTwist.rowDtFromPixelRow(vSrc);
            rsTwist.forwardPreRsToMid(xMm, yMm, zMm, dt, 1000.0, xMm, yMm, zOutMm);
        }
        out.push_back(static_cast<float>(xMm));
        out.push_back(static_cast<float>(yMm));
        out.push_back(static_cast<float>(zOutMm));
    }
    return out;
}

bool fitCaptureLaserPlaneCpp(
    const float* ptsMm, int pointCount,
    double outPlane5[5]
) {
    if (!ptsMm || pointCount < 30) return false;
    std::vector<double> valid;
    valid.reserve(static_cast<size_t>(pointCount) * 3);
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (int i = 0; i < pointCount; ++i) {
        const double x = static_cast<double>(ptsMm[i * 3]);
        const double y = static_cast<double>(ptsMm[i * 3 + 1]);
        const double z = static_cast<double>(ptsMm[i * 3 + 2]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        valid.push_back(x);
        valid.push_back(y);
        valid.push_back(z);
        mx += x;
        my += y;
        mz += z;
    }
    const size_t n = valid.size() / 3;
    if (n < 30) return false;

    const double invN = 1.0 / static_cast<double>(n);
    mx *= invN;
    my *= invN;
    mz *= invN;

    double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = valid[i * 3] - mx;
        const double dy = valid[i * 3 + 1] - my;
        const double dz = valid[i * 3 + 2] - mz;
        sxx += dx * dx; sxy += dx * dy; sxz += dx * dz;
        syy += dy * dy; syz += dy * dz; szz += dz * dz;
    }

    double nx = 0.0, ny = 0.0, nz = 0.0;
    if (!smallestEigenvector3x3(sxx, sxy, sxz, syy, syz, szz, nx, ny, nz)) return false;
    double dMm = nx * mx + ny * my + nz * mz;
    if (dMm < 0.0) {
        nx = -nx; ny = -ny; nz = -nz; dMm = -dMm;
    }
    if (std::fabs(dMm) < 5.0) return false;

    std::vector<double> resid(n);
    auto computeMedianResid = [&](double pnx, double pny, double pnz, double pd) -> double {
        for (size_t i = 0; i < n; ++i) {
            resid[i] = std::fabs(pnx * valid[i * 3] + pny * valid[i * 3 + 1] + pnz * valid[i * 3 + 2] - pd);
        }
        std::nth_element(resid.begin(), resid.begin() + static_cast<ptrdiff_t>(n / 2), resid.end());
        return resid[n / 2];
    };

    double bestMed = computeMedianResid(nx, ny, nz, dMm);

    // 3 iterations of Huber IRLS to immunize against surviving reflection outliers while
    // strictly reporting the unweighted median residual over all N points (preserving the
    // <= 1.0 mm non-planar 3D cloud safety rail).
    if (bestMed > 0.05 && bestMed < 5.0) {
        double cnx = nx, cny = ny, cnz = nz, cd = dMm, cMed = bestMed;
        for (int iter = 0; iter < 3; ++iter) {
            const double huberDelta = std::clamp(1.4826 * cMed, 0.35, 3.0);
            double wSum = 0.0, wmx = 0.0, wmy = 0.0, wmz = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double r = std::fabs(cnx * valid[i * 3] + cny * valid[i * 3 + 1] + cnz * valid[i * 3 + 2] - cd);
                const double w = (r <= huberDelta) ? 1.0 : (huberDelta / r);
                wSum += w;
                wmx += w * valid[i * 3];
                wmy += w * valid[i * 3 + 1];
                wmz += w * valid[i * 3 + 2];
            }
            if (wSum < 10.0) break;
            wmx /= wSum; wmy /= wSum; wmz /= wSum;

            double wsxx = 0.0, wsxy = 0.0, wsxz = 0.0, wsyy = 0.0, wsyz = 0.0, wszz = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double x = valid[i * 3], y = valid[i * 3 + 1], z = valid[i * 3 + 2];
                const double r = std::fabs(cnx * x + cny * y + cnz * z - cd);
                const double w = (r <= huberDelta) ? 1.0 : (huberDelta / r);
                const double dx = x - wmx, dy = y - wmy, dz = z - wmz;
                wsxx += w * dx * dx; wsxy += w * dx * dy; wsxz += w * dx * dz;
                wsyy += w * dy * dy; wsyz += w * dy * dz; wszz += w * dz * dz;
            }
            double nnx = 0.0, nny = 0.0, nnz = 0.0;
            if (!smallestEigenvector3x3(wsxx, wsxy, wsxz, wsyy, wsyz, wszz, nnx, nny, nnz)) break;
            double nd = nnx * wmx + nny * wmy + nnz * wmz;
            if (nd < 0.0) {
                nnx = -nnx; nny = -nny; nnz = -nnz; nd = -nd;
            }
            if (std::fabs(nd) < 5.0) break;
            const double nMed = computeMedianResid(nnx, nny, nnz, nd);
            cnx = nnx; cny = nny; cnz = nnz; cd = nd; cMed = nMed;
            if (nMed <= bestMed) {
                nx = nnx; ny = nny; nz = nnz; dMm = nd; bestMed = nMed;
            }
        }
    }

    outPlane5[0] = nx;
    outPlane5[1] = ny;
    outPlane5[2] = nz;
    outPlane5[3] = dMm;
    outPlane5[4] = bestMed;
    return true;
}

// ============================================================================
// Part B.1: Fast C++ frames.csv + parallel .f32 session reader
// ============================================================================

struct RigidPose12 {
    double r[9] = {};
    double t[3] = {};
    bool valid = false;
};

bool parseRigidPose16(const char* s, size_t len, double translationScale, RigidPose12& out) {
    out.valid = false;
    if (!s || len == 0) return false;
    const char* p = s;
    const char* end = s + len;
    double v[16];
    for (int i = 0; i < 16; ++i) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '"' || *p == '\'')) ++p;
        if (p >= end) return false;
        char* next = nullptr;
        v[i] = std::strtod(p, &next);
        if (next == p || !std::isfinite(v[i])) {
            if (i < 12) return false;
            if (next == p) return false;
        }
        p = next;
    }
    const double r[9] = {v[0], v[1], v[2], v[4], v[5], v[6], v[8], v[9], v[10]};
    const double det =
        r[0] * (r[4] * r[8] - r[5] * r[7]) -
        r[1] * (r[3] * r[8] - r[5] * r[6]) +
        r[2] * (r[3] * r[7] - r[4] * r[6]);
    if (!std::isfinite(det) || det < 0.95 || det > 1.05) return false;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double dot = r[i] * r[j] + r[i + 3] * r[j + 3] + r[i + 6] * r[j + 6];
            const double expected = (i == j) ? 1.0 : 0.0;
            if (std::fabs(dot - expected) > 0.05) return false;
        }
    }
    std::memcpy(out.r, r, sizeof(r));
    out.t[0] = v[3] * translationScale;
    out.t[1] = v[7] * translationScale;
    out.t[2] = v[11] * translationScale;
    out.valid = true;
    return true;
}

bool isDirectoryNonEmpty(const std::string& dirPath) {
    DIR* d = ::opendir(dirPath.c_str());
    if (!d) return false;
    bool hasEntry = false;
    while (struct dirent* e = ::readdir(d)) {
        if (std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0) {
            hasEntry = true;
            break;
        }
    }
    ::closedir(d);
    return hasEntry;
}

struct CsvCandidateRow {
    int frameIdx = -1;
    double tsSec = std::numeric_limits<double>::quiet_NaN();
    RigidPose12 boardPose;
    RigidPose12 vioPose;
    double twist9[9] = {};
    bool hasTwistCols = false;
};

void splitCsvColumns(const char* line, size_t len, std::vector<std::pair<const char*, size_t>>& cols) {
    cols.clear();
    size_t start = 0;
    for (size_t i = 0; i <= len; ++i) {
        if (i == len || line[i] == ',') {
            size_t a = start;
            size_t b = i;
            while (a < b && (line[a] == ' ' || line[a] == '\t' || line[a] == '\r')) ++a;
            while (b > a && (line[b - 1] == ' ' || line[b - 1] == '\t' || line[b - 1] == '\r')) --b;
            cols.emplace_back(line + a, b - a);
            start = i + 1;
        }
    }
}

bool parseDoubleSpan(const std::pair<const char*, size_t>& sp, double& out) {
    if (sp.second == 0) return false;
    char stackBuf[64];
    std::string heapBuf;
    const char* cstr = nullptr;
    if (sp.second < sizeof(stackBuf)) {
        std::memcpy(stackBuf, sp.first, sp.second);
        stackBuf[sp.second] = '\0';
        cstr = stackBuf;
    } else {
        heapBuf.assign(sp.first, sp.second);
        cstr = heapBuf.c_str();
    }
    char* next = nullptr;
    const double v = std::strtod(cstr, &next);
    if (next == cstr) return false;
    out = v;
    return true;
}

bool parseInt64Span(const std::pair<const char*, size_t>& sp, int64_t& out) {
    if (sp.second == 0) return false;
    char stackBuf[48];
    if (sp.second >= sizeof(stackBuf)) return false;
    std::memcpy(stackBuf, sp.first, sp.second);
    stackBuf[sp.second] = '\0';
    char* next = nullptr;
    const long long v = std::strtoll(stackBuf, &next, 10);
    if (next == stackBuf || *next != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool readLaserPointsMetersFiltered(
    const std::string& path,
    float zMinM, float zMaxM,
    std::vector<float>& outCamM
) {
    outCamM.clear();
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 12) {
        return false;
    }
    const size_t nPts = static_cast<size_t>(st.st_size) / 12;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::vector<uint8_t> raw(nPts * 12);
    const size_t got = std::fread(raw.data(), 1, raw.size(), fp);
    std::fclose(fp);
    const size_t gotPts = got / 12;
    outCamM.reserve(gotPts * 3);
    const bool checkZ = (zMaxM > zMinM);
    for (size_t i = 0; i < gotPts; ++i) {
        const uint8_t* p = raw.data() + i * 12;
        const float x = readLeFloat32(p) * 0.001f;
        const float y = readLeFloat32(p + 4) * 0.001f;
        const float z = readLeFloat32(p + 8) * 0.001f;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        if (checkZ && (z <= zMinM || z > zMaxM)) continue;
        outCamM.push_back(x);
        outCamM.push_back(y);
        outCamM.push_back(z);
    }
    return outCamM.size() >= 3;
}

// ============================================================================
// Part B.2: LaserReflectionCleaner — Flat Open-Addressed C++ Hash Table
// ============================================================================

inline uint64_t hashMix64(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    k ^= k >> 31;
    return k;
}

inline uint64_t packVoxelKey21(int32_t kx, int32_t ky, int32_t kz) {
    // 21 signed-safe bits per axis = 63 bits total; bit 63 is ALWAYS 0,
    // so kEmptyVoxelKey (~0ULL, bit 63 = 1) never collides with any coordinate!
    return ((static_cast<uint64_t>(static_cast<uint32_t>(kx)) & 0x1FFFFFULL) << 42) |
           ((static_cast<uint64_t>(static_cast<uint32_t>(ky)) & 0x1FFFFFULL) << 21) |
           (static_cast<uint64_t>(static_cast<uint32_t>(kz)) & 0x1FFFFFULL);
}

constexpr uint64_t kEmptyVoxelKey = ~0ULL;

constexpr uint8_t kCleanFlagSolid = 1u;
constexpr uint8_t kCleanFlagClosed = 2u;

struct CleanVoxelSlot {
    uint64_t key = kEmptyVoxelKey;
    int32_t ptCnt = 0;
    int32_t lastBucket = 0;
    int32_t killedB = 0;
    int32_t ptCntB = 0;
    uint16_t sweepCnt = 0;
    uint16_t sweepCntB = 0;
    uint16_t carveCnt = 0;
    uint8_t flags = 0;
    uint8_t pad = 0;
};

class FlatCleanVoxelMap {
public:
    void init(size_t expectedEntries) {
        size_t cap = 1024;
        const size_t minCap = std::max<size_t>(1024, expectedEntries * 2);
        while (cap < minCap) cap <<= 1;
        slots_.assign(cap, CleanVoxelSlot{});
        mask_ = cap - 1;
        size_ = 0;
    }

    size_t capacity() const { return slots_.size(); }
    CleanVoxelSlot* data() { return slots_.data(); }
    const CleanVoxelSlot* data() const { return slots_.data(); }

    int32_t findOrInsert(uint64_t key) {
        if ((size_ + 1) * 10 >= slots_.size() * 7) {
            rehash(slots_.size() * 2);
        }
        size_t idx = static_cast<size_t>(hashMix64(key)) & mask_;
        while (true) {
            CleanVoxelSlot& s = slots_[idx];
            if (s.key == key) return static_cast<int32_t>(idx);
            if (s.key == kEmptyVoxelKey) {
                s.key = key;
                size_++;
                return static_cast<int32_t>(idx);
            }
            idx = (idx + 1) & mask_;
        }
    }

    int32_t findSlot(uint64_t key) const {
        size_t idx = static_cast<size_t>(hashMix64(key)) & mask_;
        while (true) {
            const CleanVoxelSlot& s = slots_[idx];
            if (s.key == key) return static_cast<int32_t>(idx);
            if (s.key == kEmptyVoxelKey) return -1;
            idx = (idx + 1) & mask_;
        }
    }

private:
    void rehash(size_t newCap) {
        std::vector<CleanVoxelSlot> old = std::move(slots_);
        slots_.assign(newCap, CleanVoxelSlot{});
        mask_ = newCap - 1;
        for (const auto& s : old) {
            if (s.key == kEmptyVoxelKey) continue;
            size_t idx = static_cast<size_t>(hashMix64(s.key)) & mask_;
            while (slots_[idx].key != kEmptyVoxelKey) {
                idx = (idx + 1) & mask_;
            }
            slots_[idx] = s;
        }
    }

    std::vector<CleanVoxelSlot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

bool inferLaserEmitterCamMetersCpp(
    const float* pointsCamM,
    const int* offsets,
    const int* counts,
    int totalFrames,
    float outEmitter3[3]
) {
    if (!pointsCamM || !offsets || !counts || totalFrames <= 0) return false;
    std::vector<double> sample;
    sample.reserve(1500);
    const int frameStep = std::max(1, totalFrames / 60);
    for (int fi = 0; fi < totalFrames && sample.size() < 1500; fi += frameStep) {
        const int off = offsets[fi];
        const int nPts = counts[fi];
        if (off < 0 || nPts < 8) continue;
        const int pStep = std::max(1, nPts / 12);
        for (int pi = 0; pi < nPts && sample.size() < 1500; pi += pStep) {
            const size_t b = static_cast<size_t>(off) + static_cast<size_t>(pi) * 3;
            const double x = static_cast<double>(pointsCamM[b]);
            const double y = static_cast<double>(pointsCamM[b + 1]);
            const double z = static_cast<double>(pointsCamM[b + 2]);
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && z >= 0.06 && z <= 1.8) {
                sample.push_back(x);
                sample.push_back(y);
                sample.push_back(z);
            }
        }
    }
    const size_t m = sample.size() / 3;
    if (m < 30) return false;

    double mx = 0.0, my = 0.0, mz = 0.0;
    for (size_t i = 0; i < m; ++i) {
        mx += sample[i * 3];
        my += sample[i * 3 + 1];
        mz += sample[i * 3 + 2];
    }
    mx /= static_cast<double>(m);
    my /= static_cast<double>(m);
    mz /= static_cast<double>(m);

    double c00 = 0.0, c01 = 0.0, c02 = 0.0, c11 = 0.0, c12 = 0.0, c22 = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const double dx = sample[i * 3] - mx;
        const double dy = sample[i * 3 + 1] - my;
        const double dz = sample[i * 3 + 2] - mz;
        c00 += dx * dx; c01 += dx * dy; c02 += dx * dz;
        c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
    }

    double nx = 0.0, ny = 0.0, nz = 0.0;
    if (!smallestEigenvector3x3(c00, c01, c02, c11, c12, c22, nx, ny, nz)) return false;
    double d = nx * mx + ny * my + nz * mz;
    if (d < 0.0) {
        nx = -nx; ny = -ny; nz = -nz; d = -d;
    }
    if (!std::isfinite(d) || d < 0.015 || d > 0.35) return false;

    double sqSum = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const double res = nx * sample[i * 3] + ny * sample[i * 3 + 1] + nz * sample[i * 3 + 2] - d;
        sqSum += res * res;
    }
    const double rmsM = std::sqrt(sqSum / static_cast<double>(m));
    if (!std::isfinite(rmsM) || rmsM > 0.004) return false;

    outEmitter3[0] = static_cast<float>(nx * d);
    outEmitter3[1] = static_cast<float>(ny * d);
    outEmitter3[2] = static_cast<float>(nz * d);
    return true;
}

struct CleanReflectionsStats {
    bool applied = false;
    int keptCount = 0;
    int droppedCount = 0;
    int totalCount = 0;
    int behindOpaqueCount = 0;
    int ghostVoxelCount = 0;
    int carvedAirCount = 0;
    int isolatedSpeckCount = 0;
    double elapsedMs = 0.0;
    std::string bypassReason;
};

CleanReflectionsStats cleanLaserReflectionsCpp(
    float* worldXyzM,
    float* worldCamM,
    const int* frameIds,
    int count,
    const float* worldEmitterM,
    float voxelMm,
    int sweepBucketFrames
) {
    const auto t0 = std::chrono::steady_clock::now();
    CleanReflectionsStats st;
    st.totalCount = count;
    st.keptCount = count;
    if (count < kMinCleanPoints || !worldXyzM || !worldCamM || !frameIds) {
        st.bypassReason = "too_few_pts";
        return st;
    }
    const bool hasEmitter = (worldEmitterM != nullptr);

    const int bucketDiv = std::max(1, sweepBucketFrames);
    int distinctBuckets = 0;
    int prevBucket = std::numeric_limits<int>::min();
    for (int i = 0; i < count; ++i) {
        const int b = frameIds[i] / bucketDiv;
        if (b != prevBucket) {
            distinctBuckets++;
            prevBucket = b;
        }
    }
    if (distinctBuckets < kMinSweepBuckets) {
        st.bypassReason = "few_sweeps_" + std::to_string(distinctBuckets);
        return st;
    }

    // Robust [0.2%, 99.8%] bounding box (sampled <= 65,536 pts)
    const int stride = std::max(1, count / 65536);
    const int sCap = (count + stride - 1) / stride;
    std::vector<float> sx(sCap), sy(sCap), sz(sCap);
    int sn = 0;
    for (int idx = 0; idx < count && sn < sCap; idx += stride) {
        const size_t o = static_cast<size_t>(idx) * 3;
        const float x = worldXyzM[o], y = worldXyzM[o + 1], z = worldXyzM[o + 2];
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            sx[sn] = x; sy[sn] = y; sz[sn] = z;
            sn++;
        }
    }
    if (sn < 64) {
        st.bypassReason = "bad_bounds";
        return st;
    }
    std::sort(sx.begin(), sx.begin() + sn);
    std::sort(sy.begin(), sy.begin() + sn);
    std::sort(sz.begin(), sz.begin() + sn);
    const int loI = std::clamp(static_cast<int>(sn * 0.002f), 0, sn - 1);
    const int hiI = std::clamp(static_cast<int>(sn * 0.998f), loI, sn - 1);
    constexpr float kPadM = 0.010f;
    const float minX = sx[loI] - kPadM, maxX = sx[hiI] + kPadM;
    const float minY = sy[loI] - kPadM, maxY = sy[hiI] + kPadM;
    const float minZ = sz[loI] - kPadM, maxZ = sz[hiI] + kPadM;
    const float spanX = maxX - minX, spanY = maxY - minY, spanZ = maxZ - minZ;
    if (!std::isfinite(spanX) || !std::isfinite(spanY) || !std::isfinite(spanZ) ||
        std::max({spanX, spanY, spanZ}) < 0.015f) {
        st.bypassReason = "tiny_span";
        return st;
    }

    float voxM = std::clamp(voxelMm * 0.001f, 0.0015f, 0.010f);
    int gx = static_cast<int>(std::ceil(spanX / voxM)) + 2;
    int gy = static_cast<int>(std::ceil(spanY / voxM)) + 2;
    int gz = static_cast<int>(std::ceil(spanZ / voxM)) + 2;
    while (static_cast<int64_t>(gx) * static_cast<int64_t>(gy) * static_cast<int64_t>(gz) > kMaxGridCells) {
        voxM *= 1.25f;
        gx = static_cast<int>(std::ceil(spanX / voxM)) + 2;
        gy = static_cast<int>(std::ceil(spanY / voxM)) + 2;
        gz = static_cast<int>(std::ceil(spanZ / voxM)) + 2;
    }
    const float invVox = 1.0f / voxM;

    // Pass 1: Bin occupied voxels into flat open-addressed C++ hash table (zero empty-air bloat!).
    FlatCleanVoxelMap grid;
    grid.init(static_cast<size_t>(std::min(count, 262144)));
    std::vector<uint64_t> ptKeys(static_cast<size_t>(count), kEmptyVoxelKey);

    for (int i = 0; i < count; ++i) {
        const size_t o = static_cast<size_t>(i) * 3;
        const int ix = static_cast<int>(std::floor((worldXyzM[o] - minX) * invVox));
        const int iy = static_cast<int>(std::floor((worldXyzM[o + 1] - minY) * invVox));
        const int iz = static_cast<int>(std::floor((worldXyzM[o + 2] - minZ) * invVox));
        if (ix < 0 || ix >= gx || iy < 0 || iy >= gy || iz < 0 || iz >= gz) {
            continue;
        }
        const uint64_t key = packVoxelKey21(ix, iy, iz);
        ptKeys[i] = key;
        const int32_t slotIdx = grid.findOrInsert(key);
        CleanVoxelSlot& s = grid.data()[slotIdx];
        s.ptCnt++;
        const int b = (frameIds[i] / bucketDiv) + 1;
        if (s.lastBucket != b) {
            s.lastBucket = b;
            if (s.sweepCnt < 32767u) s.sweepCnt++;
        }
    }

    // Solid opaque surface mask + O(solidCells) 6-neighbor 1-voxel hole bridge.
    std::vector<int32_t> solidCoords;
    solidCoords.reserve(16384 * 3);
    int solidCells = 0;
    for (size_t si = 0; si < grid.capacity(); ++si) {
        CleanVoxelSlot& s = grid.data()[si];
        if (s.key == kEmptyVoxelKey) continue;
        s.lastBucket = 0; // reset for Pass 2
        if ((s.sweepCnt >= 4 && s.ptCnt >= 12) || s.ptCnt >= 28) {
            s.flags |= (kCleanFlagSolid | kCleanFlagClosed);
            solidCells++;
            const int32_t ix = static_cast<int32_t>((s.key >> 42) & 0x1FFFFFULL);
            const int32_t iy = static_cast<int32_t>((s.key >> 21) & 0x1FFFFFULL);
            const int32_t iz = static_cast<int32_t>(s.key & 0x1FFFFFULL);
            solidCoords.push_back(ix);
            solidCoords.push_back(iy);
            solidCoords.push_back(iz);
        }
    }
    if (solidCells < 20) {
        st.elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.bypassReason = "few_solid_" + std::to_string(solidCells);
        return st;
    }

    // Exact 6-neighbor hole-bridge over interior cells [1..gx-2] x [1..gy-2] x [1..gz-2]:
    // Any cell bridged between (ix-1,iy,iz) and (ix+1,iy,iz) starts from solid cell (ix-1) with
    // solid partner at (ix-1)+2 (and analogously along Y and Z).
    const size_t nSolid = solidCoords.size() / 3;
    auto isSolidAt = [&](int32_t x, int32_t y, int32_t z) -> bool {
        const int32_t sl = grid.findSlot(packVoxelKey21(x, y, z));
        return sl >= 0 && (grid.data()[sl].flags & kCleanFlagSolid) != 0;
    };
    std::vector<uint64_t> bridgedKeys;
    bridgedKeys.reserve(nSolid);
    for (size_t k = 0; k < nSolid; ++k) {
        const int32_t ix = solidCoords[k * 3];
        const int32_t iy = solidCoords[k * 3 + 1];
        const int32_t iz = solidCoords[k * 3 + 2];
        if (iy >= 1 && iy < gy - 1 && iz >= 1 && iz < gz - 1 && ix + 2 < gx && isSolidAt(ix + 2, iy, iz)) {
            bridgedKeys.push_back(packVoxelKey21(ix + 1, iy, iz));
        }
        if (ix >= 1 && ix < gx - 1 && iz >= 1 && iz < gz - 1 && iy + 2 < gy && isSolidAt(ix, iy + 2, iz)) {
            bridgedKeys.push_back(packVoxelKey21(ix, iy + 1, iz));
        }
        if (ix >= 1 && ix < gx - 1 && iy >= 1 && iy < gy - 1 && iz + 2 < gz && isSolidAt(ix, iy, iz + 2)) {
            bridgedKeys.push_back(packVoxelKey21(ix, iy, iz + 1));
        }
    }
    for (uint64_t bk : bridgedKeys) {
        const int32_t sl = grid.findOrInsert(bk);
        grid.data()[sl].flags |= kCleanFlagClosed;
    }

    // Cache final immutable slot indices per point (no more inserts after hole-bridging).
    std::vector<int32_t> ptSlots(static_cast<size_t>(count), -1);
    for (int i = 0; i < count; ++i) {
        if (ptKeys[i] != kEmptyVoxelKey) {
            ptSlots[i] = grid.findSlot(ptKeys[i]);
        }
    }
    std::vector<uint64_t>().swap(ptKeys);

    // Pass 2: Parallel dual-ray exit-then-reenter opaque occlusion check (read-only on grid!).
    const float stepM = std::max(0.0014f, voxM * 0.64f);
    const float startM = std::max(0.0020f, voxM * 0.80f);
    constexpr float kMaxMarchM = 0.140f;
    constexpr float kEndMarginM = 0.020f;

    auto isRayBlocked = [&](float px, float py, float pz, float ox, float oy, float oz) -> bool {
        const float vx = ox - px, vy = oy - py, vz = oz - pz;
        const float dist = std::sqrt(vx * vx + vy * vy + vz * vz);
        const float limit = std::min(kMaxMarchM, dist - kEndMarginM);
        if (!std::isfinite(dist) || limit <= startM) return false;
        const float invD = 1.0f / dist;
        const float dx = vx * invD, dy = vy * invD, dz = vz * invD;
        int airRun = 0;
        bool leftAir = false;
        for (float d = startM; d < limit; d += stepM) {
            const int qx = static_cast<int>(std::floor((px + dx * d - minX) * invVox));
            const int qy = static_cast<int>(std::floor((py + dy * d - minY) * invVox));
            const int qz = static_cast<int>(std::floor((pz + dz * d - minZ) * invVox));
            int32_t sl = -1;
            if (qx >= 0 && qx < gx && qy >= 0 && qy < gy && qz >= 0 && qz < gz) {
                sl = grid.findSlot(packVoxelKey21(qx, qy, qz));
            }
            const bool isSol = (sl >= 0) && ((grid.data()[sl].flags & kCleanFlagClosed) != 0);
            const bool isEmptyAir = !isSol && (sl < 0 || grid.data()[sl].ptCnt == 0);
            if (isEmptyAir) {
                airRun++;
                if (airRun >= 2) leftAir = true;
            } else if (isSol) {
                if (leftAir) return true;
                airRun = 0;
            }
        }
        return false;
    };

    std::vector<uint8_t> isBehind(static_cast<size_t>(count), 0);
    const int nWorkers = (count >= 16384)
        ? std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 2, 4)
        : 1;
    if (nWorkers <= 1) {
        for (int i = 0; i < count; ++i) {
            if (ptSlots[i] < 0) continue;
            const size_t o = static_cast<size_t>(i) * 3;
            const float px = worldXyzM[o], py = worldXyzM[o + 1], pz = worldXyzM[o + 2];
            bool blocked = isRayBlocked(px, py, pz, worldCamM[o], worldCamM[o + 1], worldCamM[o + 2]);
            if (!blocked && hasEmitter) {
                blocked = isRayBlocked(px, py, pz, worldEmitterM[o], worldEmitterM[o + 1], worldEmitterM[o + 2]);
            }
            if (blocked) isBehind[i] = 1;
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(nWorkers);
        const int chunk = (count + nWorkers - 1) / nWorkers;
        for (int t = 0; t < nWorkers; ++t) {
            const int i0 = t * chunk;
            const int i1 = std::min(count, i0 + chunk);
            if (i0 >= i1) break;
            workers.emplace_back([&, i0, i1]() {
                supervins::pinCurrentThreadToCluster(supervins::CpuCluster::FAST_ALL, "laser-clean", 0);
                for (int i = i0; i < i1; ++i) {
                    if (ptSlots[i] < 0) continue;
                    const size_t o = static_cast<size_t>(i) * 3;
                    const float px = worldXyzM[o], py = worldXyzM[o + 1], pz = worldXyzM[o + 2];
                    bool blocked = isRayBlocked(px, py, pz, worldCamM[o], worldCamM[o + 1], worldCamM[o + 2]);
                    if (!blocked && hasEmitter) {
                        blocked = isRayBlocked(px, py, pz, worldEmitterM[o], worldEmitterM[o + 1], worldEmitterM[o + 2]);
                    }
                    if (blocked) isBehind[i] = 1;
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    // Deterministic chronological Pass-2 sweep accumulation.
    int solidSurvivingCount = 0;
    for (int i = 0; i < count; ++i) {
        const int32_t sl = ptSlots[i];
        if (sl < 0) continue;
        CleanVoxelSlot& s = grid.data()[sl];
        if (isBehind[i]) {
            s.killedB++;
        } else {
            s.ptCntB++;
            const int b = (frameIds[i] / bucketDiv) + 1;
            if (s.lastBucket != b) {
                s.lastBucket = b;
                if (s.sweepCntB < 32767u) s.sweepCntB++;
            }
            if ((s.flags & kCleanFlagSolid) != 0) solidSurvivingCount++;
        }
    }

    // Pass 3: Free-space carving from up to 100k confirmed unblocked solid-surface rays.
    // Only occupied voxels are ever tested in Pass 4, so probing grid directly needs 0 extra RAM!
    const float carveStepM = voxM;
    const float carveStartM = std::max(0.0075f, voxM * 3.0f);
    constexpr float kCarveMaxM = 0.160f;
    if (solidSurvivingCount >= 50) {
        const int rayStride = std::max(1, solidSurvivingCount / 100000);
        int seenSolid = 0;
        for (int i = 0; i < count; ++i) {
            const int32_t sl = ptSlots[i];
            if (sl < 0 || isBehind[i] || (grid.data()[sl].flags & kCleanFlagSolid) == 0) continue;
            if ((seenSolid++ % rayStride) != 0) continue;
            const size_t o = static_cast<size_t>(i) * 3;
            const float px = worldXyzM[o], py = worldXyzM[o + 1], pz = worldXyzM[o + 2];
            const float vx = worldCamM[o] - px, vy = worldCamM[o + 1] - py, vz = worldCamM[o + 2] - pz;
            const float dist = std::sqrt(vx * vx + vy * vy + vz * vz);
            const float limit = std::min(kCarveMaxM, dist - kEndMarginM);
            if (!std::isfinite(dist) || limit <= carveStartM) continue;
            const float invD = 1.0f / dist;
            const float dx = vx * invD, dy = vy * invD, dz = vz * invD;
            uint64_t prevKey = kEmptyVoxelKey;
            for (float d = carveStartM; d < limit; d += carveStepM) {
                const int qx = static_cast<int>(std::floor((px + dx * d - minX) * invVox));
                const int qy = static_cast<int>(std::floor((py + dy * d - minY) * invVox));
                const int qz = static_cast<int>(std::floor((pz + dz * d - minZ) * invVox));
                if (qx >= 0 && qx < gx && qy >= 0 && qy < gy && qz >= 0 && qz < gz) {
                    const uint64_t cKey = packVoxelKey21(qx, qy, qz);
                    if (cKey != prevKey) {
                        prevKey = cKey;
                        const int32_t cSl = grid.findSlot(cKey);
                        if (cSl >= 0) {
                            CleanVoxelSlot& cs = grid.data()[cSl];
                            if (cs.carveCnt < 32767u) cs.carveCnt++;
                        }
                    }
                }
            }
        }
    }

    // Pass 4: Classify & safety-fuse check before compacting in place.
    std::vector<uint8_t> keep(static_cast<size_t>(count), 0);
    int keptCount = 0;
    int nBehind = 0, nGhost = 0, nCarved = 0, nSpeck = 0;
    for (int i = 0; i < count; ++i) {
        const int32_t sl = ptSlots[i];
        if (sl < 0) continue;
        const CleanVoxelSlot& s = grid.data()[sl];
        const int totC = std::max(1, s.ptCnt);
        const float ghostRatio = static_cast<float>(s.killedB) / static_cast<float>(totC);
        const int swB = static_cast<int>(s.sweepCntB);
        const int cntB = s.ptCntB;
        const int crv = static_cast<int>(s.carveCnt);

        if (isBehind[i] && (ghostRatio >= 0.25f || swB <= 2)) {
            nBehind++;
        } else if (ghostRatio >= 0.60f && swB <= 3) {
            nGhost++;
        } else if (crv >= 5 && crv >= swB * 2 && cntB < 20) {
            nCarved++;
        } else if (cntB < 5 && swB <= 1) {
            nSpeck++;
        } else {
            keep[i] = 1;
            keptCount++;
        }
    }

    st.behindOpaqueCount = nBehind;
    st.ghostVoxelCount = nGhost;
    st.carvedAirCount = nCarved;
    st.isolatedSpeckCount = nSpeck;
    st.elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (keptCount < count / 2 || keptCount < kMinCleanPoints) {
        st.applied = false;
        st.keptCount = count;
        st.droppedCount = 0;
        st.bypassReason = "safety_fuse_" + std::to_string(keptCount) + "/" + std::to_string(count);
        return st;
    }

    int w = 0;
    for (int i = 0; i < count; ++i) {
        if (!keep[i]) continue;
        if (w != i) {
            const size_t src = static_cast<size_t>(i) * 3;
            const size_t dst = static_cast<size_t>(w) * 3;
            worldXyzM[dst] = worldXyzM[src];
            worldXyzM[dst + 1] = worldXyzM[src + 1];
            worldXyzM[dst + 2] = worldXyzM[src + 2];
            worldCamM[dst] = worldCamM[src];
            worldCamM[dst + 1] = worldCamM[src + 1];
            worldCamM[dst + 2] = worldCamM[src + 2];
        }
        w++;
    }
    st.applied = true;
    st.keptCount = keptCount;
    st.droppedCount = count - keptCount;
    return st;
}

// ============================================================================
// Part B.3: Flat Open-Addressed Voxel Deduplicator + Camera-Oriented Normals +
//           256 KB Buffered Binary .PLY (mm) & 32-byte .SPLAT (mm) Exporter
// ============================================================================

struct ExportVoxelSlot {
    uint64_t key = kEmptyVoxelKey;
    float relSumX = 0.0f;
    float relSumY = 0.0f;
    float relSumZ = 0.0f;
    float camSumX = 0.0f;
    float camSumY = 0.0f;
    float camSumZ = 0.0f;
    uint32_t count = 0;
    int32_t outIdx = -1;
};

class FlatExportVoxelMap {
public:
    void init(size_t expectedEntries) {
        size_t cap = 1024;
        const size_t minCap = std::max<size_t>(1024, expectedEntries * 2);
        while (cap < minCap) cap <<= 1;
        slots_.assign(cap, ExportVoxelSlot{});
        mask_ = cap - 1;
        size_ = 0;
    }

    size_t size() const { return size_; }
    size_t capacity() const { return slots_.size(); }
    ExportVoxelSlot* data() { return slots_.data(); }
    const ExportVoxelSlot* data() const { return slots_.data(); }

    ExportVoxelSlot& findOrInsert(uint64_t key) {
        if ((size_ + 1) * 10 >= slots_.size() * 6) {
            rehash(slots_.size() * 2);
        }
        size_t idx = static_cast<size_t>(hashMix64(key)) & mask_;
        while (true) {
            ExportVoxelSlot& s = slots_[idx];
            if (s.key == key) return s;
            if (s.key == kEmptyVoxelKey) {
                s.key = key;
                size_++;
                return s;
            }
            idx = (idx + 1) & mask_;
        }
    }

    int32_t findOutIdx(uint64_t key) const {
        size_t idx = static_cast<size_t>(hashMix64(key)) & mask_;
        while (true) {
            const ExportVoxelSlot& s = slots_[idx];
            if (s.key == key) return s.outIdx;
            if (s.key == kEmptyVoxelKey) return -1;
            idx = (idx + 1) & mask_;
        }
    }

private:
    void rehash(size_t newCap) {
        std::vector<ExportVoxelSlot> old = std::move(slots_);
        slots_.assign(newCap, ExportVoxelSlot{});
        mask_ = newCap - 1;
        for (const auto& s : old) {
            if (s.key == kEmptyVoxelKey) continue;
            size_t idx = static_cast<size_t>(hashMix64(s.key)) & mask_;
            while (slots_[idx].key != kEmptyVoxelKey) {
                idx = (idx + 1) & mask_;
            }
            slots_[idx] = s;
        }
    }

    std::vector<ExportVoxelSlot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

float computeRobustSpanMetres(const float* xyzM, int count) {
    if (count < 4) return 0.3f;
    const int step = std::max(1, count / 4000);
    const int cap = (count + step - 1) / step;
    std::vector<float> xs(cap), ys(cap), zs(cap);
    int sn = 0;
    for (int i = 0; i < count && sn < cap; i += step) {
        const size_t o = static_cast<size_t>(i) * 3;
        xs[sn] = xyzM[o];
        ys[sn] = xyzM[o + 1];
        zs[sn] = xyzM[o + 2];
        sn++;
    }
    if (sn < 2) return 0.3f;
    std::sort(xs.begin(), xs.begin() + sn);
    std::sort(ys.begin(), ys.begin() + sn);
    std::sort(zs.begin(), zs.begin() + sn);
    const int lo = static_cast<int>(sn * 0.05);
    const int hi = std::min(sn - 1, static_cast<int>(sn * 0.95));
    const double span = std::max({
        static_cast<double>(xs[hi] - xs[lo]),
        static_cast<double>(ys[hi] - ys[lo]),
        static_cast<double>(zs[hi] - zs[lo]),
    });
    return static_cast<float>(std::clamp(span, 0.05, 5.0));
}

inline void heightColorRamp(float zM, float minZM, float invZSpanM, uint8_t& rOut, uint8_t& gOut, uint8_t& bOut) {
    const float t = std::clamp((zM - minZM) * invZSpanM, 0.0f, 1.0f);
    // Exact cyan -> emerald -> gold height ramp matching LaserOnlyExporter & FusionPreviewView.
    const int r = std::clamp(static_cast<int>(36.0f + 215.0f * t), 0, 255);
    const int g = std::clamp(static_cast<int>(190.0f + 50.0f * (1.0f - std::fabs(2.0f * t - 1.0f))), 0, 255);
    const int b = std::clamp(static_cast<int>(240.0f * (1.0f - t) + 30.0f), 0, 255);
    rOut = static_cast<uint8_t>(r);
    gOut = static_cast<uint8_t>(g);
    bOut = static_cast<uint8_t>(b);
}

bool writeHeightColoredPlyMmCpp(
    const std::string& outPath,
    const float* xyzM,
    int count,
    float minZM,
    float maxZM
) {
    BufferedFileWriter writer(kIoBufferBytes);
    if (!writer.open(outPath)) return false;

    char hdr[256];
    const int hdrLen = std::snprintf(
        hdr, sizeof(hdr),
        "ply\nformat binary_little_endian 1.0\n"
        "element vertex %d\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n",
        count
    );
    if (hdrLen <= 0 || !writer.writeBytes(hdr, static_cast<size_t>(hdrLen))) {
        return false;
    }

    const float zSpanM = std::max(1e-4f, maxZM - minZM);
    const float invZSpanM = 1.0f / zSpanM;
    for (int i = 0; i < count; ++i) {
        uint8_t* rec = writer.reserveRecord(15);
        if (!rec) return false;
        const size_t o = static_cast<size_t>(i) * 3;
        const float xMm = xyzM[o] * 1000.0f;
        const float yMm = xyzM[o + 1] * 1000.0f;
        const float zM = xyzM[o + 2];
        const float zMm = zM * 1000.0f;
        uint8_t r = 0, g = 0, b = 0;
        heightColorRamp(zM, minZM, invZSpanM, r, g, b);
        writeLeFloat32(rec, xMm);
        writeLeFloat32(rec + 4, yMm);
        writeLeFloat32(rec + 8, zMm);
        rec[12] = r;
        rec[13] = g;
        rec[14] = b;
    }
    return writer.finish();
}

bool writeHeightColoredSplatMmCpp(
    const std::string& outPath,
    const float* xyzM,
    int count,
    float minZM,
    float maxZM,
    float voxelMm
) {
    if (count <= 0) return false;
    float minx = std::numeric_limits<float>::max();
    float miny = std::numeric_limits<float>::max();
    float minz = std::numeric_limits<float>::max();
    float maxx = -std::numeric_limits<float>::max();
    float maxy = -std::numeric_limits<float>::max();
    float maxz = -std::numeric_limits<float>::max();
    for (int i = 0; i < count; ++i) {
        const size_t o = static_cast<size_t>(i) * 3;
        const float x = xyzM[o] * 1000.0f;
        const float y = xyzM[o + 1] * 1000.0f;
        const float z = xyzM[o + 2] * 1000.0f;
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
        if (z < minz) minz = z;
        if (z > maxz) maxz = z;
    }
    const float cx = (minx + maxx) * 0.5f;
    const float cy = (miny + maxy) * 0.5f;
    const float cz = (minz + maxz) * 0.5f;

    const int sampleStep = std::max(1, count / 20000);
    const int sampleCap = (count + sampleStep - 1) / sampleStep;
    std::vector<float> sx(sampleCap), sy(sampleCap), sz(sampleCap);
    int sn = 0;
    for (int si = 0; si < count && sn < sampleCap; si += sampleStep) {
        const size_t o = static_cast<size_t>(si) * 3;
        sx[sn] = xyzM[o] * 1000.0f;
        sy[sn] = xyzM[o + 1] * 1000.0f;
        sz[sn] = xyzM[o + 2] * 1000.0f;
        sn++;
    }
    std::sort(sx.begin(), sx.begin() + sn);
    std::sort(sy.begin(), sy.begin() + sn);
    std::sort(sz.begin(), sz.begin() + sn);
    const int lo = std::clamp(static_cast<int>(sn * 0.05), 0, sn - 1);
    const int hi = std::clamp(static_cast<int>(sn * 0.95), lo, sn - 1);
    const float rawSpan = std::max({sx[hi] - sx[lo], sy[hi] - sy[lo], sz[hi] - sz[lo]});
    const float p95Span = (rawSpan > 1e-4f)
        ? rawSpan
        : std::max({maxx - minx, maxy - miny, maxz - minz, 1e-3f});
    const float denom = std::max(25.0f, std::sqrt(static_cast<float>(count)));
    const float densityScale = std::clamp(
        (p95Span / denom) * 0.28f,
        p95Span * 0.00035f,
        p95Span * 0.005f
    );
    const float scaleOut = (voxelMm > 0.0f)
        ? std::max(p95Span * 0.00035f, std::min(voxelMm * 0.35f, densityScale))
        : densityScale;

    BufferedFileWriter writer(kIoBufferBytes);
    if (!writer.open(outPath)) return false;

    const float zSpanM = std::max(1e-4f, maxZM - minZM);
    const float invZSpanM = 1.0f / zSpanM;

    for (int i = 0; i < count; ++i) {
        uint8_t* rec = writer.reserveRecord(32);
        if (!rec) return false;
        const size_t o = static_cast<size_t>(i) * 3;
        const float xMm = xyzM[o] * 1000.0f;
        const float yMm = xyzM[o + 1] * 1000.0f;
        const float zM = xyzM[o + 2];
        const float zMm = zM * 1000.0f;
        uint8_t r = 0, g = 0, b = 0;
        heightColorRamp(zM, minZM, invZSpanM, r, g, b);

        // Exact 32-byte Aholo / CloudView .splat record:
        // Right-handed (det=+1) Z-up -> COLMAP Y-down: (x - cx, -(z - cz), y - cy)
        writeLeFloat32(rec + 0, xMm - cx);
        writeLeFloat32(rec + 4, -(zMm - cz));
        writeLeFloat32(rec + 8, yMm - cy);
        writeLeFloat32(rec + 12, scaleOut);
        writeLeFloat32(rec + 16, scaleOut);
        writeLeFloat32(rec + 20, scaleOut);
        rec[24] = r;
        rec[25] = g;
        rec[26] = b;
        rec[27] = 0xFFu;
        // Identity quaternion (w=1, x=0, y=0, z=0) -> (255, 128, 128, 128)
        rec[28] = 0xFFu;
        rec[29] = 128u;
        rec[30] = 128u;
        rec[31] = 128u;
    }
    return writer.finish();
}

// Vulkan 1.3 GPU 27/125-neighbor camera-oriented PCA normal estimator + 26-neighbor bilateral smooth.
void estimateVoxelCameraNormals(
    const FlatExportVoxelMap& voxMap,
    const std::vector<int32_t>& voxCoords3,
    const std::vector<float>& outXyzM,
    const std::vector<float>& outCamM,
    const std::vector<float>& outWeights,
    float voxM,
    std::vector<float>& outNormals
) {
    const int n = static_cast<int>(outXyzM.size() / 3);
    outNormals.assign(static_cast<size_t>(n) * 3, 0.0f);
    if (n <= 0) return;

#if defined(__ANDROID__)
    auto fillHashSlots = [&](supervins::VkComputeHub::VoxelHashSlot* dst) {
        const size_t cap = voxMap.capacity();
        const ExportVoxelSlot* src = voxMap.data();
        for (size_t s = 0; s < cap; ++s) {
            const uint64_t key = src[s].key;
            dst[s].key_lo = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
            dst[s].key_hi = static_cast<uint32_t>(key >> 32u);
            dst[s].out_idx = src[s].outIdx;
            dst[s].pad = 0u;
        }
    };
    const bool ok = supervins::VkComputeHub::instance().estimateVoxelCameraNormalsGpu(
        voxMap.capacity(),
        fillHashSlots,
        voxCoords3.data(),
        outXyzM.data(),
        outCamM.data(),
        outWeights.data(),
        n,
        voxM,
        outNormals
    );
    if (!ok) {
        LEXP_LOGE("estimateVoxelCameraNormals FAILED on Vulkan 1.3 GPU (n=%d hashCap=%zu) — CPU fallback disabled!",
                  n, voxMap.capacity());
    }
    return;
#else
    const float sigma2 = std::max(1e-8f, (2.2f * voxM) * (2.2f * voxM));
    const float invTwoSigma2 = 0.5f / sigma2;

    const int nWorkers = (n >= 8192)
        ? std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 2, 4)
        : 1;

    auto computeRange = [&](int i0, int i1) {
        int nbrIdx[125];
        for (int i = i0; i < i1; ++i) {
            const int32_t kx = voxCoords3[i * 3];
            const int32_t ky = voxCoords3[i * 3 + 1];
            const int32_t kz = voxCoords3[i * 3 + 2];
            const float px = outXyzM[i * 3];
            const float py = outXyzM[i * 3 + 1];
            const float pz = outXyzM[i * 3 + 2];
            float vx = outCamM[i * 3] - px;
            float vy = outCamM[i * 3 + 1] - py;
            float vz = outCamM[i * 3 + 2] - pz;
            const float vLen = std::sqrt(vx * vx + vy * vy + vz * vz);
            if (vLen > 1e-6f) {
                vx /= vLen; vy /= vLen; vz /= vLen;
            } else {
                vx = 0.0f; vy = 0.0f; vz = 1.0f;
            }

            int nbCount = 0;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int32_t j = voxMap.findOutIdx(packVoxelKey21(kx + dx, ky + dy, kz + dz));
                        if (j >= 0) nbrIdx[nbCount++] = j;
                    }
                }
            }
            if (nbCount < 5) {
                nbCount = 0;
                for (int dz = -2; dz <= 2; ++dz) {
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int32_t j = voxMap.findOutIdx(packVoxelKey21(kx + dx, ky + dy, kz + dz));
                            if (j >= 0) nbrIdx[nbCount++] = j;
                        }
                    }
                }
            }

            double nx = vx, ny = vy, nz = vz;
            if (nbCount >= 4) {
                double wSum = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
                double wArr[125];
                for (int k = 0; k < nbCount; ++k) {
                    const int j = nbrIdx[k];
                    const float qx = outXyzM[j * 3], qy = outXyzM[j * 3 + 1], qz = outXyzM[j * 3 + 2];
                    const float d2 = (qx - px) * (qx - px) + (qy - py) * (qy - py) + (qz - pz) * (qz - pz);
                    const double w = static_cast<double>(std::min(16.0f, outWeights[j])) *
                                     std::exp(-static_cast<double>(d2 * invTwoSigma2));
                    wArr[k] = w;
                    wSum += w;
                    mx += w * qx;
                    my += w * qy;
                    mz += w * qz;
                }
                if (wSum > 1e-9) {
                    mx /= wSum; my /= wSum; mz /= wSum;
                    double c00 = 0.0, c01 = 0.0, c02 = 0.0, c11 = 0.0, c12 = 0.0, c22 = 0.0;
                    for (int k = 0; k < nbCount; ++k) {
                        const int j = nbrIdx[k];
                        const double w = wArr[k];
                        const double dx = outXyzM[j * 3] - mx;
                        const double dy = outXyzM[j * 3 + 1] - my;
                        const double dz = outXyzM[j * 3 + 2] - mz;
                        c00 += w * dx * dx; c01 += w * dx * dy; c02 += w * dx * dz;
                        c11 += w * dy * dy; c12 += w * dy * dz; c22 += w * dz * dz;
                    }
                    double enx = 0.0, eny = 0.0, enz = 0.0;
                    if (smallestEigenvector3x3(c00, c01, c02, c11, c12, c22, enx, eny, enz)) {
                        if (enx * vx + eny * vy + enz * vz < 0.0) {
                            enx = -enx; eny = -eny; enz = -enz;
                        }
                        nx = enx; ny = eny; nz = enz;
                    }
                }
            }
            outNormals[i * 3] = static_cast<float>(nx);
            outNormals[i * 3 + 1] = static_cast<float>(ny);
            outNormals[i * 3 + 2] = static_cast<float>(nz);
        }
    };

    if (nWorkers <= 1) {
        computeRange(0, n);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(nWorkers);
        const int chunk = (n + nWorkers - 1) / nWorkers;
        for (int t = 0; t < nWorkers; ++t) {
            const int i0 = t * chunk;
            const int i1 = std::min(n, i0 + chunk);
            if (i0 >= i1) break;
            workers.emplace_back([&, i0, i1]() {
                supervins::pinCurrentThreadToCluster(supervins::CpuCluster::FAST_ALL, "laser-norm", 0);
                computeRange(i0, i1);
            });
        }
        for (auto& w : workers) w.join();
    }

    // 1-pass bilateral 26-neighbor normal smoothing preserving sharp creases (>= ~37 deg).
    std::vector<float> smoothed(outNormals.size());
    for (int i = 0; i < n; ++i) {
        const int32_t kx = voxCoords3[i * 3];
        const int32_t ky = voxCoords3[i * 3 + 1];
        const int32_t kz = voxCoords3[i * 3 + 2];
        const float n0x = outNormals[i * 3];
        const float n0y = outNormals[i * 3 + 1];
        const float n0z = outNormals[i * 3 + 2];
        float sx = n0x * 2.0f, sy = n0y * 2.0f, sz = n0z * 2.0f;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    const int32_t j = voxMap.findOutIdx(packVoxelKey21(kx + dx, ky + dy, kz + dz));
                    if (j < 0) continue;
                    const float jnx = outNormals[j * 3], jny = outNormals[j * 3 + 1], jnz = outNormals[j * 3 + 2];
                    const float dot = n0x * jnx + n0y * jny + n0z * jnz;
                    if (dot > 0.25f) {
                        const float w = dot * dot;
                        sx += w * jnx;
                        sy += w * jny;
                        sz += w * jnz;
                    }
                }
            }
        }
        const float len = std::sqrt(sx * sx + sy * sy + sz * sz);
        if (len > 1e-6f) {
            sx /= len; sy /= len; sz /= len;
        } else {
            sx = n0x; sy = n0y; sz = n0z;
        }
        const float vx = outCamM[i * 3] - outXyzM[i * 3];
        const float vy = outCamM[i * 3 + 1] - outXyzM[i * 3 + 1];
        const float vz = outCamM[i * 3 + 2] - outXyzM[i * 3 + 2];
        if (sx * vx + sy * vy + sz * vz < 0.0f) {
            sx = -sx; sy = -sy; sz = -sz;
        }
        smoothed[i * 3] = sx;
        smoothed[i * 3 + 1] = sy;
        smoothed[i * 3 + 2] = sz;
    }
    outNormals.swap(smoothed);
#endif
}

// Sign-extend 21-bit unsigned field back to signed int32_t.
inline int32_t unpackSigned21(uint64_t field21) {
    const uint32_t u = static_cast<uint32_t>(field21 & 0x1FFFFFULL);
    return (u & 0x100000u) ? static_cast<int32_t>(u | 0xFFE00000u) : static_cast<int32_t>(u);
}

} // namespace

// ============================================================================
// JNI Surface: com.rawmechatronics.easyscanner.NativeLib
// ============================================================================

extern "C" {

/**
 * Decodes a recorded laser JPEG (via OpenCV cv::imread, zero BitmapFactory / Bitmap.getPixels)
 * or reads an existing ARGB_8888 buffer, area-downsamples/resizes to [cnnW x cnnH], and fills:
 *  - [outArgbCnn] (optional IntArray[cnnW * cnnH]): packed ARGB_8888 ready for 1:1 LaserCnnNpu.segmentArgb
 *  - [outInputTensor] (optional FloatArray): 4-channel physics NHWC [prim, opp, excess, luma] if len >= 4*N,
 *                     or 3-channel RGB NHWC [r, g, b] in [0, 1] if len >= 3*N
 *  - [outExcess] (optional FloatArray[cnnW * cnnH]): physics excess map max(0, prim - opp) in [0, 1]
 *  - [outDecodedSize2] (optional IntArray[2]): [decodedW, decodedH]
 */
JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserCnnPrepareInputAndExcess(
    JNIEnv* env, jclass,
    jstring jJpegPath,
    jintArray jArgb,
    jint srcW,
    jint srcH,
    jint cnnW,
    jint cnnH,
    jboolean isGreen,
    jintArray jOutArgbCnn,
    jfloatArray jOutInputTensor,
    jfloatArray jOutExcess,
    jintArray jOutDecodedSize2
) {
    if (cnnW <= 0 || cnnH <= 0) return JNI_FALSE;
    const size_t cnnN = static_cast<size_t>(cnnW) * static_cast<size_t>(cnnH);

    cv::Mat srcBgr;
    int origW = 0, origH = 0;
    std::string jpegPath;
    if (readJString(env, jJpegPath, jpegPath)) {
        srcBgr = cv::imread(jpegPath, cv::IMREAD_COLOR);
        if (srcBgr.empty() || srcBgr.cols <= 0 || srcBgr.rows <= 0) {
            return JNI_FALSE;
        }
        origW = srcBgr.cols;
        origH = srcBgr.rows;
    } else if (jArgb && srcW > 0 && srcH > 0) {
        const jsize argbLen = env->GetArrayLength(jArgb);
        if (static_cast<int64_t>(argbLen) < static_cast<int64_t>(srcW) * srcH) return JNI_FALSE;
        std::vector<int32_t> argbHost(static_cast<size_t>(srcW) * static_cast<size_t>(srcH));
        env->GetIntArrayRegion(jArgb, 0, srcW * srcH, reinterpret_cast<jint*>(argbHost.data()));
        if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
        origW = srcW;
        origH = srcH;
        srcBgr.create(srcH, srcW, CV_8UC3);
        for (int y = 0; y < srcH; ++y) {
            uint8_t* dstRow = srcBgr.ptr<uint8_t>(y);
            const uint32_t* srcRow = reinterpret_cast<const uint32_t*>(argbHost.data()) + static_cast<size_t>(y) * srcW;
            for (int x = 0; x < srcW; ++x) {
                const uint32_t p = srcRow[x];
                dstRow[x * 3 + 0] = static_cast<uint8_t>(p & 0xFFu);
                dstRow[x * 3 + 1] = static_cast<uint8_t>((p >> 8) & 0xFFu);
                dstRow[x * 3 + 2] = static_cast<uint8_t>((p >> 16) & 0xFFu);
            }
        }
    } else {
        return JNI_FALSE;
    }

    if (jOutDecodedSize2 && env->GetArrayLength(jOutDecodedSize2) >= 2) {
        jint dims[2] = {origW, origH};
        env->SetIntArrayRegion(jOutDecodedSize2, 0, 2, dims);
    }

    cv::Mat cnnBgr;
    if (origW == cnnW && origH == cnnH) {
        cnnBgr = srcBgr;
    } else {
        const int interp = (origW > cnnW || origH > cnnH) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(srcBgr, cnnBgr, cv::Size(cnnW, cnnH), 0.0, 0.0, interp);
    }

    const bool wantArgb = (jOutArgbCnn && static_cast<size_t>(env->GetArrayLength(jOutArgbCnn)) >= cnnN);
    const jsize tensorLen = jOutInputTensor ? env->GetArrayLength(jOutInputTensor) : 0;
    const int tensorChannels = (static_cast<size_t>(tensorLen) >= cnnN * 4) ? 4
                             : ((static_cast<size_t>(tensorLen) >= cnnN * 3) ? 3 : 0);
    const bool wantExcess = (jOutExcess && static_cast<size_t>(env->GetArrayLength(jOutExcess)) >= cnnN);
    const bool green = (isGreen == JNI_TRUE);

    std::vector<jint> outArgb;
    std::vector<float> outTensor;
    std::vector<float> outEx;
    if (wantArgb) outArgb.resize(cnnN);
    if (tensorChannels > 0) outTensor.resize(cnnN * static_cast<size_t>(tensorChannels));
    if (wantExcess) outEx.resize(cnnN);

    constexpr float kInv255 = 1.0f / 255.0f;
    for (int y = 0; y < cnnH; ++y) {
        const uint8_t* row = cnnBgr.ptr<uint8_t>(y);
        const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(cnnW);
        for (int x = 0; x < cnnW; ++x) {
            const uint32_t b = row[x * 3 + 0];
            const uint32_t g = row[x * 3 + 1];
            const uint32_t r = row[x * 3 + 2];
            const size_t idx = ro + static_cast<size_t>(x);
            if (wantArgb) {
                outArgb[idx] = static_cast<jint>(0xFF000000u | (r << 16) | (g << 8) | b);
            }
            if (tensorChannels > 0 || wantExcess) {
                const float rf = static_cast<float>(r) * kInv255;
                const float gf = static_cast<float>(g) * kInv255;
                const float bf = static_cast<float>(b) * kInv255;
                const float prim = green ? gf : rf;
                const float opp = green ? std::max(rf, bf) : std::max(gf, bf);
                const float ex = std::max(0.0f, prim - opp);
                if (wantExcess) outEx[idx] = ex;
                if (tensorChannels == 4) {
                    const float luma = 0.299f * rf + 0.587f * gf + 0.114f * bf;
                    float* dst4 = outTensor.data() + idx * 4;
                    dst4[0] = prim;
                    dst4[1] = opp;
                    dst4[2] = ex;
                    dst4[3] = luma;
                } else if (tensorChannels == 3) {
                    float* dst3 = outTensor.data() + idx * 3;
                    dst3[0] = rf;
                    dst3[1] = gf;
                    dst3[2] = bf;
                }
            }
        }
    }

    if (wantArgb) {
        env->SetIntArrayRegion(jOutArgbCnn, 0, static_cast<jsize>(cnnN), outArgb.data());
    }
    if (tensorChannels > 0) {
        env->SetFloatArrayRegion(jOutInputTensor, 0, static_cast<jsize>(cnnN * tensorChannels), outTensor.data());
    }
    if (wantExcess) {
        env->SetFloatArrayRegion(jOutExcess, 0, static_cast<jsize>(cnnN), outEx.data());
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
    return JNI_TRUE;
}

/**
 * Native auto-color (RED vs GREEN) excess accumulator directly from a recorded JPEG + optional .f32
 * without BitmapFactory/Bitmap.getPixels. Adds [ridgeRed, ridgeGreen, rawRed, rawGreen] into outScores4.
 */
JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserCnnAutoColorAccumulate(
    JNIEnv* env, jclass,
    jstring jJpegPath,
    jstring jF32Path,
    jdoubleArray jIntr11,
    jdoubleArray jOutScores4
) {
    if (!jJpegPath || !jOutScores4 || env->GetArrayLength(jOutScores4) < 4) return JNI_FALSE;
    std::string jpegPath;
    if (!readJString(env, jJpegPath, jpegPath)) return JNI_FALSE;

    cv::Mat img = cv::imread(jpegPath, cv::IMREAD_COLOR);
    if (img.empty() || img.cols < 16 || img.rows < 16) return JNI_FALSE;
    const int imgW = img.cols;
    const int imgH = img.rows;

    auto redEx = [&](int x, int y) -> int {
        const uint8_t* p = img.ptr<uint8_t>(y) + x * 3;
        return std::max(0, static_cast<int>(p[2]) - std::max(static_cast<int>(p[1]), static_cast<int>(p[0])));
    };
    auto greenEx = [&](int x, int y) -> int {
        const uint8_t* p = img.ptr<uint8_t>(y) + x * 3;
        return std::max(0, static_cast<int>(p[1]) - std::max(static_cast<int>(p[2]), static_cast<int>(p[0])));
    };

    double scores[4] = {};
    env->GetDoubleArrayRegion(jOutScores4, 0, 4, scores);
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }

    std::string f32Path;
    const bool hasF32 = readJString(env, jF32Path, f32Path) && jIntr11 != nullptr;
    constexpr int kFlank = 6;

    if (hasF32) {
        const jsize intrLen = std::min<jsize>(11, env->GetArrayLength(jIntr11));
        double intrBuf[11] = {};
        env->GetDoubleArrayRegion(jIntr11, 0, intrLen, intrBuf);
        const IntrinsicsCpp intr = IntrinsicsCpp::fromArray(intrBuf, intrLen);
        std::vector<float> rawMm;
        if (!intr.valid || !readFloatTriplesMmFile(f32Path, rawMm) || rawMm.size() < 12) {
            return JNI_FALSE;
        }
        const int n = static_cast<int>(rawMm.size() / 3);
        const double sx = static_cast<double>(imgW) / static_cast<double>(intr.srcW);
        const double sy = static_cast<double>(imgH) / static_cast<double>(intr.srcH);
        const int step = std::max(1, n / 200);
        for (int i = 0; i < n; i += step) {
            const double x = rawMm[i * 3];
            const double y = rawMm[i * 3 + 1];
            const double z = rawMm[i * 3 + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= 1e-3) continue;
            double u = 0.0, v = 0.0;
            projectCameraToPixel(x, y, z, intr, u, v);
            const int ix = roundToEvenInt((u + 0.5) * sx - 0.5);
            const int iy = roundToEvenInt((v + 0.5) * sy - 0.5);
            if (ix < 1 || ix >= imgW - 1 || iy < 1 || iy >= imgH - 1) continue;
            int peakR = 0, peakG = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    peakR = std::max(peakR, redEx(ix + dx, iy + dy));
                    peakG = std::max(peakG, greenEx(ix + dx, iy + dy));
                }
            }
            const int xl = std::max(0, ix - kFlank), xr = std::min(imgW - 1, ix + kFlank);
            const int yu = std::max(0, iy - kFlank), yd = std::min(imgH - 1, iy + kFlank);
            const int bgR = std::min(std::max(redEx(xl, iy), redEx(xr, iy)), std::max(redEx(ix, yu), redEx(ix, yd)));
            const int bgG = std::min(std::max(greenEx(xl, iy), greenEx(xr, iy)), std::max(greenEx(ix, yu), greenEx(ix, yd)));
            scores[0] += static_cast<double>(std::max(0, peakR - bgR));
            scores[1] += static_cast<double>(std::max(0, peakG - bgG));
            scores[2] += static_cast<double>(peakR);
            scores[3] += static_cast<double>(peakG);
        }
    } else {
        if (imgW < 20 || imgH < 20) return JNI_FALSE;
        for (int y = kFlank; y < imgH - kFlank; y += 2) {
            for (int x = kFlank; x < imgW - kFlank; x += 2) {
                const int re = redEx(x, y);
                if (re >= 35) {
                    const int bgR = std::min(
                        std::max(redEx(x - kFlank, y), redEx(x + kFlank, y)),
                        std::max(redEx(x, y - kFlank), redEx(x, y + kFlank))
                    );
                    if (re - bgR >= 25) scores[0] += static_cast<double>(re - bgR);
                }
                const int ge = greenEx(x, y);
                if (ge >= 35) {
                    const int bgG = std::min(
                        std::max(greenEx(x - kFlank, y), greenEx(x + kFlank, y)),
                        std::max(greenEx(x, y - kFlank), greenEx(x, y + kFlank))
                    );
                    if (ge - bgG >= 25) scores[1] += static_cast<double>(ge - bgG);
                }
            }
        }
    }

    env->SetDoubleArrayRegion(jOutScores4, 0, 4, scores);
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
    return JNI_TRUE;
}

/**
 * Native C++ in-place prepareGateAndRecoveryMaps (accelerates both offline LaserCnnPostProcessor
 * and real-time LiveLaserCnnFilter).
 */
JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserCnnPrepareMaps(
    JNIEnv* env, jclass,
    jfloatArray jGateProb,
    jfloatArray jExcessMap,
    jint cnnW,
    jint cnnH,
    jfloatArray jRecoverProb,
    jfloat minRidgeContrast,
    jintArray jRoi4,
    jfloatArray jRoughSlicePx,
    jint roughSliceCount,
    jint roughSliceSrcW,
    jint roughSliceSrcH
) {
    if (!jGateProb || !jExcessMap || !jRecoverProb || cnnW <= 0 || cnnH <= 0) return JNI_FALSE;
    const int n = cnnW * cnnH;
    if (env->GetArrayLength(jGateProb) < n ||
        env->GetArrayLength(jExcessMap) < n ||
        env->GetArrayLength(jRecoverProb) < n) {
        return JNI_FALSE;
    }

    std::vector<float> gateProb(static_cast<size_t>(n));
    std::vector<float> excessMap(static_cast<size_t>(n));
    std::vector<float> recoverProb(static_cast<size_t>(n));
    env->GetFloatArrayRegion(jGateProb, 0, n, gateProb.data());
    env->GetFloatArrayRegion(jExcessMap, 0, n, excessMap.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }

    int roi[4] = {0, 0, cnnW - 1, cnnH - 1};
    if (jRoi4 && env->GetArrayLength(jRoi4) >= 4) {
        env->GetIntArrayRegion(jRoi4, 0, 4, roi);
    }

    std::vector<float> roughSlice;
    int effSliceCount = 0;
    if (jRoughSlicePx && roughSliceCount >= 4) {
        const jsize slLen = env->GetArrayLength(jRoughSlicePx);
        effSliceCount = std::min<int>(roughSliceCount, slLen / 2);
        if (effSliceCount >= 4) {
            roughSlice.resize(static_cast<size_t>(effSliceCount) * 2);
            env->GetFloatArrayRegion(jRoughSlicePx, 0, effSliceCount * 2, roughSlice.data());
        } else {
            effSliceCount = 0;
        }
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }

    prepareGateAndRecoveryMapsCpp(
        gateProb.data(), excessMap.data(), cnnW, cnnH, recoverProb.data(),
        minRidgeContrast, roi[0], roi[1], roi[2], roi[3],
        effSliceCount >= 4 ? roughSlice.data() : nullptr,
        effSliceCount, roughSliceSrcW, roughSliceSrcH
    );

    env->SetFloatArrayRegion(jGateProb, 0, n, gateProb.data());
    env->SetFloatArrayRegion(jRecoverProb, 0, n, recoverProb.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
    return JNI_TRUE;
}

/**
 * Full-frame native C++ CNN reflection gating + dark-surface / gap subpixel recovery + optional
 * ray-plane triangulation + optional direct binary little-endian `.f32` file output (in mm).
 *
 * - [outStats] (len >= 3): [keptPoints, removedPoints, recoveredPoints, (optional) rawPoints]
 * - When [jPlane4] is non-null: triangulates recovered 2D centroids onto the verified laser plane,
 *   merges `keptMm + recMm`, optionally writes [jOutF32Path], and returns the merged `FloatArray`.
 * - When [jPlane4] is null (Pass 1 before session plane fit): returns `keptMm` and optionally
 *   populates `jOutAuxHolders2[0] = candidatesCnn2d` and `jOutAuxHolders2[1] = preRsPlaneSamplesMm`.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserCnnGateAndRecoverFrame(
    JNIEnv* env, jclass,
    jfloatArray jProbMap,
    jfloatArray jExcessMap,
    jint cnnW,
    jint cnnH,
    jfloatArray jPointsMmIn,
    jstring jInF32Path,
    jdoubleArray jIntr11,
    jdoubleArray jPlane4,
    jdoubleArray jRsTwist9,
    jintArray jRoi4,
    jfloatArray jRoughSlicePx,
    jintArray jRoughSliceMeta3,
    jstring jOutF32Path,
    jintArray jOutStats,
    jobjectArray jOutAuxHolders2
) {
    if (!jProbMap || cnnW <= 0 || cnnH <= 0) return nullptr;
    const int cnnN = cnnW * cnnH;
    if (env->GetArrayLength(jProbMap) < cnnN) return nullptr;

    std::vector<float> gateProb(static_cast<size_t>(cnnN));
    std::vector<float> recoverProb(static_cast<size_t>(cnnN));
    std::vector<float> excessMap;
    env->GetFloatArrayRegion(jProbMap, 0, cnnN, gateProb.data());
    if (jExcessMap && env->GetArrayLength(jExcessMap) >= cnnN) {
        excessMap.resize(static_cast<size_t>(cnnN));
        env->GetFloatArrayRegion(jExcessMap, 0, cnnN, excessMap.data());
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    std::vector<float> rawMm;
    if (jPointsMmIn) {
        const jsize nFloats = (env->GetArrayLength(jPointsMmIn) / 3) * 3;
        if (nFloats > 0) {
            rawMm.resize(static_cast<size_t>(nFloats));
            env->GetFloatArrayRegion(jPointsMmIn, 0, nFloats, rawMm.data());
        }
    } else {
        std::string inPath;
        if (readJString(env, jInF32Path, inPath)) {
            readFloatTriplesMmFile(inPath, rawMm);
        }
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }
    const int rawCount = static_cast<int>(rawMm.size() / 3);

    IntrinsicsCpp intr;
    double dist5[5] = {};
    if (jIntr11) {
        const jsize il = std::min<jsize>(11, env->GetArrayLength(jIntr11));
        double ibuf[11] = {};
        env->GetDoubleArrayRegion(jIntr11, 0, il, ibuf);
        intr = IntrinsicsCpp::fromArray(ibuf, il);
        for (int k = 0; k < 5 && (6 + k) < il; ++k) dist5[k] = ibuf[6 + k];
    }

    LaserPlaneCpp plane;
    if (jPlane4) {
        const jsize pl = std::min<jsize>(4, env->GetArrayLength(jPlane4));
        double pbuf[4] = {};
        env->GetDoubleArrayRegion(jPlane4, 0, pl, pbuf);
        plane = LaserPlaneCpp::fromArray(pbuf, pl);
    }

    FrameTwistCpp rsTwist;
    if (jRsTwist9) {
        const jsize tl = std::min<jsize>(9, env->GetArrayLength(jRsTwist9));
        double tbuf[9] = {};
        env->GetDoubleArrayRegion(jRsTwist9, 0, tl, tbuf);
        rsTwist = FrameTwistCpp::create(tbuf, tl, intr.valid ? intr.srcH : 0, dist5);
    }

    int roi[4] = {0, 0, cnnW - 1, cnnH - 1};
    if (jRoi4 && env->GetArrayLength(jRoi4) >= 4) {
        env->GetIntArrayRegion(jRoi4, 0, 4, roi);
    }

    std::vector<float> roughSlice;
    int sliceCount = 0, sliceSrcW = cnnW, sliceSrcH = cnnH;
    if (jRoughSlicePx && jRoughSliceMeta3 && env->GetArrayLength(jRoughSliceMeta3) >= 3) {
        jint meta[3] = {};
        env->GetIntArrayRegion(jRoughSliceMeta3, 0, 3, meta);
        sliceCount = std::min<int>(meta[0], env->GetArrayLength(jRoughSlicePx) / 2);
        sliceSrcW = meta[1];
        sliceSrcH = meta[2];
        if (sliceCount >= 4) {
            roughSlice.resize(static_cast<size_t>(sliceCount) * 2);
            env->GetFloatArrayRegion(jRoughSlicePx, 0, sliceCount * 2, roughSlice.data());
        } else {
            sliceCount = 0;
        }
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    prepareGateAndRecoveryMapsCpp(
        gateProb.data(),
        excessMap.empty() ? nullptr : excessMap.data(),
        cnnW, cnnH,
        recoverProb.data(),
        kMinExcessRidgeContrast,
        roi[0], roi[1], roi[2], roi[3],
        sliceCount >= 4 ? roughSlice.data() : nullptr,
        sliceCount, sliceSrcW, sliceSrcH
    );

    GatedFrameCpp gated = gateFullResPointsCpp(
        rawMm.data(), rawCount, intr, gateProb.data(), cnnW, cnnH,
        kKeepProbThresh, -1, rsTwist
    );
    const int keptCount = static_cast<int>(gated.keptMm.size() / 3);
    const int removedCount = std::max(0, rawCount - keptCount);

    std::vector<float> candidates2d;
    if (intr.valid) {
        candidates2d = extractRecoveryPixelsCpp(
            recoverProb.data(),
            excessMap.empty() ? nullptr : excessMap.data(),
            cnnW, cnnH,
            gated.coveredCols.data(),
            gated.coveredRows.data(),
            kRecoverProbThresh,
            kRecoverNeighborThresh,
            gated.verifiedCenterX,
            gated.verifiedCenterY,
            -1.0f,
            -1
        );
    }

    int recoveredCount = 0;
    if (plane.valid && intr.valid && !candidates2d.empty()) {
        std::vector<float> recMm = triangulateRecoveryPixelsCpp(
            candidates2d.data(),
            static_cast<int>(candidates2d.size() / 2),
            intr, plane, cnnW, cnnH, rsTwist
        );
        recoveredCount = static_cast<int>(recMm.size() / 3);
        if (!recMm.empty()) {
            gated.keptMm.insert(gated.keptMm.end(), recMm.begin(), recMm.end());
        }
    } else if (jOutAuxHolders2) {
        const jsize auxLen = env->GetArrayLength(jOutAuxHolders2);
        if (auxLen >= 1) {
            jfloatArray jCand = nullptr;
            if (!candidates2d.empty()) {
                jCand = env->NewFloatArray(static_cast<jsize>(candidates2d.size()));
                if (jCand) {
                    env->SetFloatArrayRegion(jCand, 0, static_cast<jsize>(candidates2d.size()), candidates2d.data());
                }
            }
            env->SetObjectArrayElement(jOutAuxHolders2, 0, jCand);
            if (jCand) env->DeleteLocalRef(jCand);
        }
        if (auxLen >= 2 && keptCount > 0) {
            const int step = std::max(1, keptCount / 24);
            std::vector<float> samples;
            samples.reserve(static_cast<size_t>((keptCount + step - 1) / step) * 3);
            for (int i = 0; i < keptCount; i += step) {
                double px = gated.keptMm[i * 3];
                double py = gated.keptMm[i * 3 + 1];
                double pz = gated.keptMm[i * 3 + 2];
                if (rsTwist.active) {
                    double tx = 0.0, ty = 0.0, tz = 0.0;
                    if (rsTwist.invertMidToPreRs(px, py, pz, 1000.0, tx, ty, tz)) {
                        px = tx; py = ty; pz = tz;
                    }
                }
                samples.push_back(static_cast<float>(px));
                samples.push_back(static_cast<float>(py));
                samples.push_back(static_cast<float>(pz));
            }
            jfloatArray jSamp = env->NewFloatArray(static_cast<jsize>(samples.size()));
            if (jSamp) {
                env->SetFloatArrayRegion(jSamp, 0, static_cast<jsize>(samples.size()), samples.data());
                env->SetObjectArrayElement(jOutAuxHolders2, 1, jSamp);
                env->DeleteLocalRef(jSamp);
            }
        }
    }

    if (jOutStats) {
        const jsize sl = env->GetArrayLength(jOutStats);
        jint stBuf[4] = {keptCount, removedCount, recoveredCount, rawCount};
        if (sl >= 3) {
            env->SetIntArrayRegion(jOutStats, 0, std::min<jsize>(sl, 4), stBuf);
        }
    }

    std::string outPath;
    if (readJString(env, jOutF32Path, outPath)) {
        if (!writeFloatTriplesMmFile(outPath, gated.keptMm.data(), gated.keptMm.size())) {
            LEXP_LOGW("Failed writing refined .f32 to %s", outPath.c_str());
        }
    }

    jfloatArray jOut = env->NewFloatArray(static_cast<jsize>(gated.keptMm.size()));
    if (jOut && !gated.keptMm.empty()) {
        env->SetFloatArrayRegion(jOut, 0, static_cast<jsize>(gated.keptMm.size()), gated.keptMm.data());
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }
    return jOut;
}

/**
 * Pass-2 native helper: triangulates 2D CNN recovery candidates onto the fitted capture laser plane,
 * optionally merges with existing `keptMm`, and optionally writes the final little-endian `.f32`.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserCnnTriangulateRecovery(
    JNIEnv* env, jclass,
    jfloatArray jPixelsCnn2d,
    jfloatArray jExistingKeptMm,
    jint cnnW,
    jint cnnH,
    jdoubleArray jIntr11,
    jdoubleArray jPlane4,
    jdoubleArray jRsTwist9,
    jstring jOutF32Path
) {
    if (!jPixelsCnn2d || !jIntr11 || !jPlane4 || cnnW <= 0 || cnnH <= 0) return nullptr;

    const jsize pixLen = (env->GetArrayLength(jPixelsCnn2d) / 2) * 2;
    std::vector<float> pixels(static_cast<size_t>(pixLen));
    if (pixLen > 0) {
        env->GetFloatArrayRegion(jPixelsCnn2d, 0, pixLen, pixels.data());
    }

    const jsize il = std::min<jsize>(11, env->GetArrayLength(jIntr11));
    double ibuf[11] = {};
    env->GetDoubleArrayRegion(jIntr11, 0, il, ibuf);
    const IntrinsicsCpp intr = IntrinsicsCpp::fromArray(ibuf, il);
    double dist5[5] = {};
    for (int k = 0; k < 5 && (6 + k) < il; ++k) dist5[k] = ibuf[6 + k];

    const jsize pl = std::min<jsize>(4, env->GetArrayLength(jPlane4));
    double pbuf[4] = {};
    env->GetDoubleArrayRegion(jPlane4, 0, pl, pbuf);
    const LaserPlaneCpp plane = LaserPlaneCpp::fromArray(pbuf, pl);

    FrameTwistCpp rsTwist;
    if (jRsTwist9) {
        const jsize tl = std::min<jsize>(9, env->GetArrayLength(jRsTwist9));
        double tbuf[9] = {};
        env->GetDoubleArrayRegion(jRsTwist9, 0, tl, tbuf);
        rsTwist = FrameTwistCpp::create(tbuf, tl, intr.srcH, dist5);
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    std::vector<float> recMm = triangulateRecoveryPixelsCpp(
        pixels.data(), pixLen / 2, intr, plane, cnnW, cnnH, rsTwist
    );

    std::vector<float> outMm;
    if (jExistingKeptMm) {
        const jsize exLen = (env->GetArrayLength(jExistingKeptMm) / 3) * 3;
        outMm.resize(static_cast<size_t>(exLen) + recMm.size());
        if (exLen > 0) {
            env->GetFloatArrayRegion(jExistingKeptMm, 0, exLen, outMm.data());
        }
        if (!recMm.empty()) {
            std::memcpy(outMm.data() + exLen, recMm.data(), recMm.size() * sizeof(float));
        }
    } else {
        outMm.swap(recMm);
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    std::string outPath;
    if (readJString(env, jOutF32Path, outPath)) {
        writeFloatTriplesMmFile(outPath, outMm.data(), outMm.size());
    }

    jfloatArray jOut = env->NewFloatArray(static_cast<jsize>(outMm.size()));
    if (jOut && !outMm.empty()) {
        env->SetFloatArrayRegion(jOut, 0, static_cast<jsize>(outMm.size()), outMm.data());
    }
    return jOut;
}

/**
 * Fast C++ Jacobi-SVD + Huber-IRLS capture-time laser plane fitter over CNN-verified 3D points (mm).
 * Returns DoubleArray(5) = [nx, ny, nz, dMm, medianResidualMm], or null if < 30 points / invalid.
 */
JNIEXPORT jdoubleArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLaserCnnFitVerifiedPlane(
    JNIEnv* env, jclass,
    jfloatArray jPointsMm,
    jint pointCount
) {
    if (!jPointsMm || pointCount < 30) return nullptr;
    const int nPts = std::min<int>(pointCount, env->GetArrayLength(jPointsMm) / 3);
    if (nPts < 30) return nullptr;

    std::vector<float> pts(static_cast<size_t>(nPts) * 3);
    env->GetFloatArrayRegion(jPointsMm, 0, nPts * 3, pts.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    double plane5[5] = {};
    if (!fitCaptureLaserPlaneCpp(pts.data(), nPts, plane5)) {
        return nullptr;
    }

    jdoubleArray jOut = env->NewDoubleArray(5);
    if (!jOut) return nullptr;
    env->SetDoubleArrayRegion(jOut, 0, 5, plane5);
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }
    return jOut;
}

/**
 * Fast parallel C++ reader for `frames.csv` + up to thousands of little-endian `laser/fNNNNN.f32`
 * (or `laser_cnn/fNNNNN.f32`) files.
 *
 * Selects the single pure dominant pose stream (`vio_pose16` vs `pose16`, never mixing unaligned frames),
 * scales `.f32` points from mm -> metres, filters `(zMinM, zMaxM]`, and populates:
 *  - return value: concatenated `pointsCamM` (`totalPoints * 3` floats, metres)
 *  - `outPosesHolder[0]`: `DoubleArray(F * 12)` `[r0..r8, tx, ty, tz]` (world-to-camera, t in metres)
 *  - `outTimestampsHolder[0]`: `DoubleArray(F)` timestamps in seconds (NaN if missing)
 *  - `outTwistsHolder[0]`: `DoubleArray(F * 9)` `[skewSec, omX, omY, omZ, velX, velY, velZ, fy, cy]`
 *  - `outOffsetsHolder[0]`: `IntArray(F)` float offset (`ptStart * 3`) into `pointsCamM`
 *  - `outCountsHolder[0]`: `IntArray(F)` 3D point count per frame
 *  - `outMeta4`: `[selectedFrames, totalPoints, boardFrameCount, vioFrameCount]`
 */
JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeLoadSessionLaserFrames(
    JNIEnv* env, jclass,
    jstring jSessionDirPath,
    jboolean preferCnnLaser,
    jfloat zMinM,
    jfloat zMaxM,
    jobjectArray jOutPosesHolder,
    jobjectArray jOutTimestampsHolder,
    jobjectArray jOutTwistsHolder,
    jobjectArray jOutOffsetsHolder,
    jobjectArray jOutCountsHolder,
    jintArray jOutMeta4
) {
    std::string sessionDir;
    if (!readJString(env, jSessionDirPath, sessionDir)) return nullptr;
    if (!jOutPosesHolder || !jOutOffsetsHolder || !jOutCountsHolder) return nullptr;

    const std::string csvPath = sessionDir + "/frames.csv";
    const std::string laserDir = sessionDir + "/laser";
    const std::string cnnDirCandidate = sessionDir + "/laser_cnn";
    const bool hasCnnDir = (preferCnnLaser == JNI_TRUE) && isDirectoryNonEmpty(cnnDirCandidate);

    std::FILE* fp = std::fopen(csvPath.c_str(), "rb");
    if (!fp) return nullptr;
    std::fseek(fp, 0, SEEK_END);
    const long csvBytes = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (csvBytes <= 0 || csvBytes > 128L * 1024L * 1024L) {
        std::fclose(fp);
        return nullptr;
    }
    std::string csvText(static_cast<size_t>(csvBytes), '\0');
    const size_t gotCsv = std::fread(&csvText[0], 1, csvText.size(), fp);
    std::fclose(fp);
    csvText.resize(gotCsv);

    // Parse header & rows without allocations
    std::vector<std::pair<const char*, size_t>> cols;
    cols.reserve(24);

    size_t pos = 0;
    auto nextLine = [&](const char*& linePtr, size_t& lineLen) -> bool {
        if (pos >= csvText.size()) return false;
        const size_t nl = csvText.find('\n', pos);
        if (nl == std::string::npos) {
            linePtr = csvText.data() + pos;
            lineLen = csvText.size() - pos;
            pos = csvText.size();
        } else {
            linePtr = csvText.data() + pos;
            lineLen = nl - pos;
            pos = nl + 1;
        }
        if (lineLen > 0 && linePtr[lineLen - 1] == '\r') --lineLen;
        return true;
    };

    const char* hdrLine = nullptr;
    size_t hdrLen = 0;
    if (!nextLine(hdrLine, hdrLen)) return nullptr;
    splitCsvColumns(hdrLine, hdrLen, cols);

    auto findCol = [&](const char* name) -> int {
        const size_t nlen = std::strlen(name);
        for (size_t i = 0; i < cols.size(); ++i) {
            if (cols[i].second == nlen && std::memcmp(cols[i].first, name, nlen) == 0) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    const int iFrame = findCol("frame");
    if (iFrame < 0) return nullptr;
    const int iTs = findCol("ts_ns");
    const int iPose = findCol("pose16");
    const int iVio = findCol("vio_pose16");
    const int iFy = findCol("fy");
    const int iCy = findCol("cy");
    const int iOmX = findCol("omega_x");
    const int iOmY = findCol("omega_y");
    const int iOmZ = findCol("omega_z");
    const int iVelX = findCol("vel_x");
    const int iVelY = findCol("vel_y");
    const int iVelZ = findCol("vel_z");
    const int iSkew = findCol("skew_s");
    const bool twistColsAvail = (iFy >= 0 && iCy >= 0 && iOmX >= 0 && iOmY >= 0 && iOmZ >= 0 &&
                                 iVelX >= 0 && iVelY >= 0 && iVelZ >= 0 && iSkew >= 0);

    std::vector<CsvCandidateRow> rows;
    rows.reserve(2048);
    const char* rowLine = nullptr;
    size_t rowLen = 0;
    while (nextLine(rowLine, rowLen)) {
        if (rowLen == 0) continue;
        splitCsvColumns(rowLine, rowLen, cols);
        if (static_cast<int>(cols.size()) <= iFrame) continue;
        int64_t frame64 = -1;
        if (!parseInt64Span(cols[iFrame], frame64) || frame64 < 0 || frame64 > 9999999) continue;

        CsvCandidateRow r;
        r.frameIdx = static_cast<int>(frame64);
        if (iTs >= 0 && iTs < static_cast<int>(cols.size())) {
            int64_t tsNs = 0;
            if (parseInt64Span(cols[iTs], tsNs)) {
                r.tsSec = static_cast<double>(tsNs) * 1e-9;
            }
        }
        if (iPose >= 0 && iPose < static_cast<int>(cols.size())) {
            parseRigidPose16(cols[iPose].first, cols[iPose].second, 0.001, r.boardPose);
        }
        if (iVio >= 0 && iVio < static_cast<int>(cols.size())) {
            parseRigidPose16(cols[iVio].first, cols[iVio].second, 1.0, r.vioPose);
        }
        if (!r.boardPose.valid && !r.vioPose.valid) continue;

        if (twistColsAvail && std::max({iFy, iCy, iOmX, iOmY, iOmZ, iVelX, iVelY, iVelZ, iSkew}) < static_cast<int>(cols.size())) {
            double skew = 0.0, fy = 0.0, cy = 0.0, ox = 0.0, oy = 0.0, oz = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
            if (parseDoubleSpan(cols[iSkew], skew) && std::isfinite(skew) && skew >= 0.0005 &&
                parseDoubleSpan(cols[iFy], fy) && parseDoubleSpan(cols[iCy], cy) &&
                parseDoubleSpan(cols[iOmX], ox) && parseDoubleSpan(cols[iOmY], oy) && parseDoubleSpan(cols[iOmZ], oz) &&
                parseDoubleSpan(cols[iVelX], vx) && parseDoubleSpan(cols[iVelY], vy) && parseDoubleSpan(cols[iVelZ], vz)) {
                r.twist9[0] = skew;
                r.twist9[1] = ox; r.twist9[2] = oy; r.twist9[3] = oz;
                r.twist9[4] = vx; r.twist9[5] = vy; r.twist9[6] = vz;
                r.twist9[7] = fy; r.twist9[8] = cy;
                r.hasTwistCols = true;
            }
        }
        rows.push_back(r);
    }
    std::string().swap(csvText);

    const int nRows = static_cast<int>(rows.size());
    if (nRows == 0) return nullptr;

    std::vector<std::vector<float>> rowPts(static_cast<size_t>(nRows));
    const int nWorkers = (nRows >= 32)
        ? std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 2, 4)
        : 1;

    auto loadSlice = [&](int r0, int r1) {
        char fname[32];
        for (int ri = r0; ri < r1; ++ri) {
            std::snprintf(fname, sizeof(fname), "/f%05d.f32", rows[ri].frameIdx);
            std::string chosenPath;
            if (hasCnnDir) {
                const std::string cnnPath = cnnDirCandidate + fname;
                struct stat st {};
                if (::stat(cnnPath.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                    // Preserve 0-byte CNN reflection-rejected files (never fall back to raw laser/!).
                    if (st.st_size < 12) continue;
                    chosenPath = cnnPath;
                }
            }
            if (chosenPath.empty()) {
                chosenPath = laserDir + fname;
            }
            readLaserPointsMetersFiltered(chosenPath, zMinM, zMaxM, rowPts[ri]);
        }
    };

    if (nWorkers <= 1) {
        loadSlice(0, nRows);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(nWorkers);
        const int chunk = (nRows + nWorkers - 1) / nWorkers;
        for (int t = 0; t < nWorkers; ++t) {
            const int r0 = t * chunk;
            const int r1 = std::min(nRows, r0 + chunk);
            if (r0 >= r1) break;
            workers.emplace_back([&, r0, r1]() {
                supervins::pinCurrentThreadToCluster(supervins::CpuCluster::FAST_ALL, "laser-io", 0);
                loadSlice(r0, r1);
            });
        }
        for (auto& w : workers) w.join();
    }

    int boardCount = 0;
    int vioCount = 0;
    for (int ri = 0; ri < nRows; ++ri) {
        if (rowPts[ri].size() < 3) continue;
        if (rows[ri].boardPose.valid) boardCount++;
        if (rows[ri].vioPose.valid) vioCount++;
    }
    const bool useVio = (vioCount > boardCount);
    const int selectedFrames = useVio ? vioCount : boardCount;
    if (selectedFrames <= 0) return nullptr;

    size_t totalFloats = 0;
    for (int ri = 0; ri < nRows; ++ri) {
        if (rowPts[ri].size() < 3) continue;
        const RigidPose12& p = useVio ? rows[ri].vioPose : rows[ri].boardPose;
        if (!p.valid) continue;
        totalFloats += rowPts[ri].size();
    }
    if (totalFloats < 3 || totalFloats > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        return nullptr;
    }

    std::vector<double> poses12(static_cast<size_t>(selectedFrames) * 12);
    std::vector<double> timestamps(static_cast<size_t>(selectedFrames));
    std::vector<double> twists9(static_cast<size_t>(selectedFrames) * 9, 0.0);
    std::vector<jint> offsets(static_cast<size_t>(selectedFrames));
    std::vector<jint> counts(static_cast<size_t>(selectedFrames));
    std::vector<float> allPtsCamM(totalFloats);

    int fOut = 0;
    size_t floatCursor = 0;
    for (int ri = 0; ri < nRows; ++ri) {
        const auto& pts = rowPts[ri];
        if (pts.size() < 3) continue;
        const RigidPose12& p = useVio ? rows[ri].vioPose : rows[ri].boardPose;
        if (!p.valid) continue;

        double* pd = poses12.data() + static_cast<size_t>(fOut) * 12;
        std::memcpy(pd, p.r, 9 * sizeof(double));
        pd[9] = p.t[0];
        pd[10] = p.t[1];
        pd[11] = p.t[2];

        timestamps[fOut] = rows[ri].tsSec;
        if (rows[ri].hasTwistCols) {
            std::memcpy(twists9.data() + static_cast<size_t>(fOut) * 9, rows[ri].twist9, 9 * sizeof(double));
        }

        offsets[fOut] = static_cast<jint>(floatCursor);
        counts[fOut] = static_cast<jint>(pts.size() / 3);
        std::memcpy(allPtsCamM.data() + floatCursor, pts.data(), pts.size() * sizeof(float));
        floatCursor += pts.size();
        fOut++;
    }

    jdoubleArray jPoses = env->NewDoubleArray(static_cast<jsize>(poses12.size()));
    jintArray jOffs = env->NewIntArray(selectedFrames);
    jintArray jCnts = env->NewIntArray(selectedFrames);
    jfloatArray jPts = env->NewFloatArray(static_cast<jsize>(allPtsCamM.size()));
    if (!jPoses || !jOffs || !jCnts || !jPts) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return nullptr;
    }

    env->SetDoubleArrayRegion(jPoses, 0, static_cast<jsize>(poses12.size()), poses12.data());
    env->SetIntArrayRegion(jOffs, 0, selectedFrames, offsets.data());
    env->SetIntArrayRegion(jCnts, 0, selectedFrames, counts.data());
    env->SetFloatArrayRegion(jPts, 0, static_cast<jsize>(allPtsCamM.size()), allPtsCamM.data());

    env->SetObjectArrayElement(jOutPosesHolder, 0, jPoses);
    env->SetObjectArrayElement(jOutOffsetsHolder, 0, jOffs);
    env->SetObjectArrayElement(jOutCountsHolder, 0, jCnts);
    env->DeleteLocalRef(jPoses);
    env->DeleteLocalRef(jOffs);
    env->DeleteLocalRef(jCnts);

    if (jOutTimestampsHolder && env->GetArrayLength(jOutTimestampsHolder) >= 1) {
        jdoubleArray jTs = env->NewDoubleArray(selectedFrames);
        if (jTs) {
            env->SetDoubleArrayRegion(jTs, 0, selectedFrames, timestamps.data());
            env->SetObjectArrayElement(jOutTimestampsHolder, 0, jTs);
            env->DeleteLocalRef(jTs);
        }
    }
    if (jOutTwistsHolder && env->GetArrayLength(jOutTwistsHolder) >= 1) {
        jdoubleArray jTw = env->NewDoubleArray(static_cast<jsize>(twists9.size()));
        if (jTw) {
            env->SetDoubleArrayRegion(jTw, 0, static_cast<jsize>(twists9.size()), twists9.data());
            env->SetObjectArrayElement(jOutTwistsHolder, 0, jTw);
            env->DeleteLocalRef(jTw);
        }
    }
    if (jOutMeta4 && env->GetArrayLength(jOutMeta4) >= 4) {
        jint meta[4] = {
            selectedFrames,
            static_cast<jint>(allPtsCamM.size() / 3),
            boardCount,
            vioCount,
        };
        env->SetIntArrayRegion(jOutMeta4, 0, 4, meta);
    }

    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }
    return jPts;
}

/**
 * Native C++ helper for `LaserReflectionCleaner.inferLaserEmitterCamMeters`.
 * Note: [jOffsets] holds float start offsets (`ptIdx * 3`) into [jPointsCamM], [jCounts] holds 3D point counts.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeInferLaserEmitterCamMeters(
    JNIEnv* env, jclass,
    jfloatArray jPointsCamM,
    jintArray jOffsets,
    jintArray jCounts,
    jint frameCount
) {
    if (!jPointsCamM || !jOffsets || !jCounts || frameCount <= 0) return nullptr;
    if (env->GetArrayLength(jOffsets) < frameCount || env->GetArrayLength(jCounts) < frameCount) return nullptr;
    const jsize ptsLen = env->GetArrayLength(jPointsCamM);
    if (ptsLen < 90) return nullptr;

    std::vector<int> offsets(static_cast<size_t>(frameCount));
    std::vector<int> counts(static_cast<size_t>(frameCount));
    env->GetIntArrayRegion(jOffsets, 0, frameCount, reinterpret_cast<jint*>(offsets.data()));
    env->GetIntArrayRegion(jCounts, 0, frameCount, reinterpret_cast<jint*>(counts.data()));
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    for (int f = 0; f < frameCount; ++f) {
        if (offsets[f] < 0 || counts[f] < 0 ||
            static_cast<int64_t>(offsets[f]) + static_cast<int64_t>(counts[f]) * 3 > ptsLen) {
            counts[f] = 0;
        }
    }

    std::vector<float> pts(static_cast<size_t>(ptsLen));
    env->GetFloatArrayRegion(jPointsCamM, 0, ptsLen, pts.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    float emitter3[3] = {};
    if (!inferLaserEmitterCamMetersCpp(pts.data(), offsets.data(), counts.data(), frameCount, emitter3)) {
        return nullptr;
    }

    jfloatArray jOut = env->NewFloatArray(3);
    if (!jOut) return nullptr;
    env->SetFloatArrayRegion(jOut, 0, 3, emitter3);
    return jOut;
}

/**
 * Standalone native C++17 `LaserReflectionCleaner.cleanInPlace` using a cache-friendly flat
 * open-addressed C++ hash table (0 boxed Long keys, ~50x less peak RAM than 8M dense voxel arrays).
 *
 * When applied (returns true), compacts `jWorldXyzM` and `jWorldCamM` in place to `0 ..< keptCount * 3`.
 * `jOutStats7` receives `[keptCount, droppedCount, totalCount, behindOpaque, ghostVoxel, carvedAir, isolatedSpeck]`.
 */
JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeCleanLaserReflections(
    JNIEnv* env, jclass,
    jfloatArray jWorldXyzM,
    jfloatArray jWorldCamM,
    jintArray jFrameIds,
    jint count,
    jfloatArray jWorldEmitterM,
    jfloat voxelMm,
    jint sweepBucketFrames,
    jintArray jOutStats7,
    jobjectArray jOutReason1
) {
    if (!jWorldXyzM || !jWorldCamM || !jFrameIds || count <= 0) return JNI_FALSE;
    if (env->GetArrayLength(jWorldXyzM) < count * 3 ||
        env->GetArrayLength(jWorldCamM) < count * 3 ||
        env->GetArrayLength(jFrameIds) < count) {
        return JNI_FALSE;
    }

    std::vector<float> worldXyzM(static_cast<size_t>(count) * 3);
    std::vector<float> worldCamM(static_cast<size_t>(count) * 3);
    std::vector<int> frameIds(static_cast<size_t>(count));
    std::vector<float> worldEmitterM;

    env->GetFloatArrayRegion(jWorldXyzM, 0, count * 3, worldXyzM.data());
    env->GetFloatArrayRegion(jWorldCamM, 0, count * 3, worldCamM.data());
    env->GetIntArrayRegion(jFrameIds, 0, count, reinterpret_cast<jint*>(frameIds.data()));
    if (jWorldEmitterM && env->GetArrayLength(jWorldEmitterM) >= count * 3) {
        worldEmitterM.resize(static_cast<size_t>(count) * 3);
        env->GetFloatArrayRegion(jWorldEmitterM, 0, count * 3, worldEmitterM.data());
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }

    const CleanReflectionsStats st = cleanLaserReflectionsCpp(
        worldXyzM.data(),
        worldCamM.data(),
        frameIds.data(),
        count,
        worldEmitterM.empty() ? nullptr : worldEmitterM.data(),
        voxelMm,
        sweepBucketFrames
    );

    if (st.applied && st.keptCount > 0) {
        env->SetFloatArrayRegion(jWorldXyzM, 0, st.keptCount * 3, worldXyzM.data());
        env->SetFloatArrayRegion(jWorldCamM, 0, st.keptCount * 3, worldCamM.data());
    }
    if (jOutStats7 && env->GetArrayLength(jOutStats7) >= 7) {
        jint stats[7] = {
            st.keptCount,
            st.droppedCount,
            st.totalCount,
            st.behindOpaqueCount,
            st.ghostVoxelCount,
            st.carvedAirCount,
            st.isolatedSpeckCount,
        };
        env->SetIntArrayRegion(jOutStats7, 0, 7, stats);
    }
    if (jOutReason1 && env->GetArrayLength(jOutReason1) >= 1) {
        jstring jReason = env->NewStringUTF(st.bypassReason.c_str());
        env->SetObjectArrayElement(jOutReason1, 0, jReason);
        if (jReason) env->DeleteLocalRef(jReason);
    }
    if (env->ExceptionCheck()) { env->ExceptionClear(); return JNI_FALSE; }
    return st.applied ? JNI_TRUE : JNI_FALSE;
}

/**
 * Full C++17 native session exporter pipeline:
 *  1. Transforms posed camera-frame points (`poses12`, `pointsCamM`, `offsets`, `counts`, `[zMinM, zMaxM]`)
 *     into world frame (`C_w = -R^T t`, `P_w = R^T (P_cam - t)`).
 *  2. Optionally runs integrated multi-view dual-ray reflection cleaning (`cleanReflections = true`).
 *  3. Deduplicates & averages sub-voxel centroids + camera view vectors in a pre-sized flat C++
 *     open-addressed hash table (when `voxelMm > 0f`, 0 boxed Long keys, ~10x less RAM).
 *  4. Writes binary little-endian `.ply` in **millimetres** (`plyOutPath`) and CloudView/Aholo
 *     32-byte `.splat` in **millimetres** (`splatOutPath`) via 256 KB buffered C++ I/O.
 *  5. Return modes for optional Screened Poisson STL meshing:
 *      - `returnMode == 0`: returns `null` (0 JVM array allocations when STL meshing is disabled!)
 *      - `returnMode == 1`: returns oriented `FloatArray(N * 6)` `[wx, wy, wz, nx, ny, nz]` (metres)
 *                           with camera-oriented 27-neighbor PCA + bilateral smoothed normals
 *                           (and `outAuxHolder1[0] = weights` hit counts)
 *      - `returnMode == 2`: returns `worldXyzM` `FloatArray(N * 3)` (metres) and populates
 *                           `outAuxHolder1[0] = worldCamM` `FloatArray(N * 3)` (metres) for
 *                           `NativePoissonMesher.nativeReconstructFromCameraPoints`.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVoxelExportPlyAndSplat(
    JNIEnv* env, jclass,
    jdoubleArray jPoses12,
    jfloatArray jPointsCamM,
    jintArray jOffsets,
    jintArray jCounts,
    jint frameCount,
    jfloat zMinM,
    jfloat zMaxM,
    jfloat voxelMm,
    jboolean cleanReflections,
    jfloat cleanVoxelMm,
    jint sweepBucketFrames,
    jstring jPlyOutPath,
    jstring jSplatOutPath,
    jint returnMode,
    jintArray jOutCounts3,
    jfloatArray jOutBounds4,
    jintArray jOutCleanStats7,
    jobjectArray jOutCleanReason1,
    jobjectArray jOutAuxHolder1
) {
    if (!jPoses12 || !jPointsCamM || !jOffsets || !jCounts || frameCount <= 0) return nullptr;
    if (env->GetArrayLength(jPoses12) < frameCount * 12 ||
        env->GetArrayLength(jOffsets) < frameCount ||
        env->GetArrayLength(jCounts) < frameCount) {
        return nullptr;
    }
    const jsize camFloatsLen = env->GetArrayLength(jPointsCamM);
    if (camFloatsLen < 3) return nullptr;

    std::string plyPath, splatPath;
    readJString(env, jPlyOutPath, plyPath);
    readJString(env, jSplatOutPath, splatPath);

    std::vector<double> poses12(static_cast<size_t>(frameCount) * 12);
    std::vector<int> offsets(static_cast<size_t>(frameCount));
    std::vector<int> counts(static_cast<size_t>(frameCount));
    std::vector<float> pointsCamM(static_cast<size_t>(camFloatsLen));

    env->GetDoubleArrayRegion(jPoses12, 0, frameCount * 12, poses12.data());
    env->GetIntArrayRegion(jOffsets, 0, frameCount, reinterpret_cast<jint*>(offsets.data()));
    env->GetIntArrayRegion(jCounts, 0, frameCount, reinterpret_cast<jint*>(counts.data()));
    env->GetFloatArrayRegion(jPointsCamM, 0, camFloatsLen, pointsCamM.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }

    size_t maxPts = 0;
    for (int f = 0; f < frameCount; ++f) {
        if (offsets[f] < 0 || counts[f] <= 0 ||
            static_cast<int64_t>(offsets[f]) + static_cast<int64_t>(counts[f]) * 3 > camFloatsLen) {
            counts[f] = 0;
            continue;
        }
        maxPts += static_cast<size_t>(counts[f]);
    }
    if (maxPts == 0) return nullptr;

    const bool doClean = (cleanReflections == JNI_TRUE);
    float emitterCam3[3] = {};
    const bool hasEmitter = doClean &&
        inferLaserEmitterCamMetersCpp(pointsCamM.data(), offsets.data(), counts.data(), frameCount, emitterCam3);

    const bool checkZ = (zMaxM > zMinM);
    const bool useVoxelDedup = (voxelMm > 0.0f);

    std::vector<float> worldXyzM;
    std::vector<float> worldCamM;
    std::vector<float> worldWeights;
    int rawValidPts = 0;
    int postCleanPts = 0;

    FlatExportVoxelMap voxMap;
    std::vector<int32_t> voxCoords3;
    const float voxM = useVoxelDedup ? std::max(1e-5f, voxelMm * 0.001f) : 0.001f;
    const double invVoxM = 1.0 / static_cast<double>(voxM);

    if (!doClean && useVoxelDedup) {
        // Streaming zero-intermediate-buffer path: transform camera->world directly into flat voxel table!
        voxMap.init(std::min<size_t>(maxPts, 524288));
        for (int f = 0; f < frameCount; ++f) {
            const int nPts = counts[f];
            if (nPts <= 0) continue;
            const double* p12 = poses12.data() + static_cast<size_t>(f) * 12;
            const double r0 = p12[0], r1 = p12[1], r2 = p12[2];
            const double r3 = p12[3], r4 = p12[4], r5 = p12[5];
            const double r6 = p12[6], r7 = p12[7], r8 = p12[8];
            const double tx = p12[9], ty = p12[10], tz = p12[11];
            const float cx = static_cast<float>(-(r0 * tx + r3 * ty + r6 * tz));
            const float cy = static_cast<float>(-(r1 * tx + r4 * ty + r7 * tz));
            const float cz = static_cast<float>(-(r2 * tx + r5 * ty + r8 * tz));

            const float* pts = pointsCamM.data() + offsets[f];
            for (int i = 0; i < nPts; ++i) {
                const float px = pts[i * 3];
                const float py = pts[i * 3 + 1];
                const float pz = pts[i * 3 + 2];
                if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
                if (checkZ && (pz <= zMinM || pz > zMaxM)) continue;
                const double dx = static_cast<double>(px) - tx;
                const double dy = static_cast<double>(py) - ty;
                const double dz = static_cast<double>(pz) - tz;
                const float wx = static_cast<float>(r0 * dx + r3 * dy + r6 * dz);
                const float wy = static_cast<float>(r1 * dx + r4 * dy + r7 * dz);
                const float wz = static_cast<float>(r2 * dx + r5 * dy + r8 * dz);
                if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;
                rawValidPts++;

                const int32_t kx = static_cast<int32_t>(std::floor(static_cast<double>(wx) * invVoxM));
                const int32_t ky = static_cast<int32_t>(std::floor(static_cast<double>(wy) * invVoxM));
                const int32_t kz = static_cast<int32_t>(std::floor(static_cast<double>(wz) * invVoxM));
                ExportVoxelSlot& sl = voxMap.findOrInsert(packVoxelKey21(kx, ky, kz));
                sl.relSumX += (wx - static_cast<float>(kx) * voxM);
                sl.relSumY += (wy - static_cast<float>(ky) * voxM);
                sl.relSumZ += (wz - static_cast<float>(kz) * voxM);
                sl.camSumX += cx;
                sl.camSumY += cy;
                sl.camSumZ += cz;
                sl.count++;
            }
        }
        std::vector<float>().swap(pointsCamM);
        postCleanPts = rawValidPts;
    } else {
        // Materialize world arrays when reflection cleaning is enabled or voxelMm <= 0 (raw cloud).
        worldXyzM.resize(maxPts * 3);
        worldCamM.resize(maxPts * 3);
        std::vector<float> worldEmitterM;
        std::vector<int> frameIds;
        if (doClean) {
            frameIds.resize(maxPts);
            if (hasEmitter) worldEmitterM.resize(maxPts * 3);
        }
        const double lcx = emitterCam3[0], lcy = emitterCam3[1], lcz = emitterCam3[2];

        for (int f = 0; f < frameCount; ++f) {
            const int nPts = counts[f];
            if (nPts <= 0) continue;
            const double* p12 = poses12.data() + static_cast<size_t>(f) * 12;
            const double r0 = p12[0], r1 = p12[1], r2 = p12[2];
            const double r3 = p12[3], r4 = p12[4], r5 = p12[5];
            const double r6 = p12[6], r7 = p12[7], r8 = p12[8];
            const double tx = p12[9], ty = p12[10], tz = p12[11];
            const float cx = static_cast<float>(-(r0 * tx + r3 * ty + r6 * tz));
            const float cy = static_cast<float>(-(r1 * tx + r4 * ty + r7 * tz));
            const float cz = static_cast<float>(-(r2 * tx + r5 * ty + r8 * tz));
            const double ldx = lcx - tx, ldy = lcy - ty, ldz = lcz - tz;
            const float lx = static_cast<float>(r0 * ldx + r3 * ldy + r6 * ldz);
            const float ly = static_cast<float>(r1 * ldx + r4 * ldy + r7 * ldz);
            const float lz = static_cast<float>(r2 * ldx + r5 * ldy + r8 * ldz);

            const float* pts = pointsCamM.data() + offsets[f];
            for (int i = 0; i < nPts; ++i) {
                const float px = pts[i * 3];
                const float py = pts[i * 3 + 1];
                const float pz = pts[i * 3 + 2];
                if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
                if (checkZ && (pz <= zMinM || pz > zMaxM)) continue;
                const double dx = static_cast<double>(px) - tx;
                const double dy = static_cast<double>(py) - ty;
                const double dz = static_cast<double>(pz) - tz;
                const float wx = static_cast<float>(r0 * dx + r3 * dy + r6 * dz);
                const float wy = static_cast<float>(r1 * dx + r4 * dy + r7 * dz);
                const float wz = static_cast<float>(r2 * dx + r5 * dy + r8 * dz);
                if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) continue;
                const size_t o = static_cast<size_t>(rawValidPts) * 3;
                worldXyzM[o] = wx; worldXyzM[o + 1] = wy; worldXyzM[o + 2] = wz;
                worldCamM[o] = cx; worldCamM[o + 1] = cy; worldCamM[o + 2] = cz;
                if (doClean) {
                    frameIds[rawValidPts] = f;
                    if (hasEmitter) {
                        worldEmitterM[o] = lx; worldEmitterM[o + 1] = ly; worldEmitterM[o + 2] = lz;
                    }
                }
                rawValidPts++;
            }
        }
        std::vector<float>().swap(pointsCamM);
        postCleanPts = rawValidPts;

        if (doClean && rawValidPts >= kMinCleanPoints) {
            const CleanReflectionsStats cst = cleanLaserReflectionsCpp(
                worldXyzM.data(),
                worldCamM.data(),
                frameIds.data(),
                rawValidPts,
                hasEmitter ? worldEmitterM.data() : nullptr,
                cleanVoxelMm > 0.0f ? cleanVoxelMm : 2.5f,
                sweepBucketFrames > 0 ? sweepBucketFrames : 10
            );
            if (cst.applied) {
                postCleanPts = cst.keptCount;
            }
            if (jOutCleanStats7 && env->GetArrayLength(jOutCleanStats7) >= 7) {
                jint cbuf[7] = {
                    cst.keptCount, cst.droppedCount, cst.totalCount,
                    cst.behindOpaqueCount, cst.ghostVoxelCount,
                    cst.carvedAirCount, cst.isolatedSpeckCount,
                };
                env->SetIntArrayRegion(jOutCleanStats7, 0, 7, cbuf);
            }
            if (jOutCleanReason1 && env->GetArrayLength(jOutCleanReason1) >= 1) {
                jstring jReason = env->NewStringUTF(cst.bypassReason.c_str());
                env->SetObjectArrayElement(jOutCleanReason1, 0, jReason);
                if (jReason) env->DeleteLocalRef(jReason);
            }
        }
        std::vector<float>().swap(worldEmitterM);
        std::vector<int>().swap(frameIds);

        worldXyzM.resize(static_cast<size_t>(postCleanPts) * 3);
        worldCamM.resize(static_cast<size_t>(postCleanPts) * 3);

        if (useVoxelDedup && postCleanPts > 0) {
            voxMap.init(std::min<size_t>(static_cast<size_t>(postCleanPts), 524288));
            for (int i = 0; i < postCleanPts; ++i) {
                const size_t o = static_cast<size_t>(i) * 3;
                const float wx = worldXyzM[o], wy = worldXyzM[o + 1], wz = worldXyzM[o + 2];
                const int32_t kx = static_cast<int32_t>(std::floor(static_cast<double>(wx) * invVoxM));
                const int32_t ky = static_cast<int32_t>(std::floor(static_cast<double>(wy) * invVoxM));
                const int32_t kz = static_cast<int32_t>(std::floor(static_cast<double>(wz) * invVoxM));
                ExportVoxelSlot& sl = voxMap.findOrInsert(packVoxelKey21(kx, ky, kz));
                sl.relSumX += (wx - static_cast<float>(kx) * voxM);
                sl.relSumY += (wy - static_cast<float>(ky) * voxM);
                sl.relSumZ += (wz - static_cast<float>(kz) * voxM);
                sl.camSumX += worldCamM[o];
                sl.camSumY += worldCamM[o + 1];
                sl.camSumZ += worldCamM[o + 2];
                sl.count++;
            }
            std::vector<float>().swap(worldXyzM);
            std::vector<float>().swap(worldCamM);
        }
    }

    if (useVoxelDedup) {
        const size_t uniq = voxMap.size();
        worldXyzM.resize(uniq * 3);
        worldCamM.resize(uniq * 3);
        if (returnMode == 1) {
            worldWeights.resize(uniq);
            voxCoords3.resize(uniq * 3);
        }
        int32_t outIdx = 0;
        for (size_t si = 0; si < voxMap.capacity(); ++si) {
            ExportVoxelSlot& sl = voxMap.data()[si];
            if (sl.key == kEmptyVoxelKey || sl.count == 0) continue;
            sl.outIdx = outIdx;
            const int32_t kx = unpackSigned21(sl.key >> 42);
            const int32_t ky = unpackSigned21(sl.key >> 21);
            const int32_t kz = unpackSigned21(sl.key);
            const float invC = 1.0f / static_cast<float>(sl.count);
            const size_t o = static_cast<size_t>(outIdx) * 3;
            worldXyzM[o] = static_cast<float>(kx) * voxM + sl.relSumX * invC;
            worldXyzM[o + 1] = static_cast<float>(ky) * voxM + sl.relSumY * invC;
            worldXyzM[o + 2] = static_cast<float>(kz) * voxM + sl.relSumZ * invC;
            worldCamM[o] = sl.camSumX * invC;
            worldCamM[o + 1] = sl.camSumY * invC;
            worldCamM[o + 2] = sl.camSumZ * invC;
            if (returnMode == 1) {
                worldWeights[outIdx] = static_cast<float>(sl.count);
                voxCoords3[o] = kx;
                voxCoords3[o + 1] = ky;
                voxCoords3[o + 2] = kz;
            }
            outIdx++;
        }
    }

    const int emittedCount = static_cast<int>(worldXyzM.size() / 3);
    if (emittedCount <= 0) return nullptr;

    float minZM = std::numeric_limits<float>::infinity();
    float maxZM = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < emittedCount; ++i) {
        const float wz = worldXyzM[static_cast<size_t>(i) * 3 + 2];
        if (wz < minZM) minZM = wz;
        if (wz > maxZM) maxZM = wz;
    }
    const float robustSpanM = computeRobustSpanMetres(worldXyzM.data(), emittedCount);

    if (!plyPath.empty()) {
        if (!writeHeightColoredPlyMmCpp(plyPath, worldXyzM.data(), emittedCount, minZM, maxZM)) {
            LEXP_LOGE("Failed writing binary PLY to %s", plyPath.c_str());
            return nullptr;
        }
    }
    if (!splatPath.empty()) {
        if (!writeHeightColoredSplatMmCpp(splatPath, worldXyzM.data(), emittedCount, minZM, maxZM, voxelMm)) {
            LEXP_LOGW("Failed writing binary .splat to %s", splatPath.c_str());
        }
    }

    if (jOutCounts3 && env->GetArrayLength(jOutCounts3) >= 3) {
        jint c3[3] = {rawValidPts, postCleanPts, emittedCount};
        env->SetIntArrayRegion(jOutCounts3, 0, 3, c3);
    }
    if (jOutBounds4 && env->GetArrayLength(jOutBounds4) >= 4) {
        jfloat b4[4] = {minZM, maxZM, robustSpanM, useVoxelDedup ? voxelMm : 0.0f};
        env->SetFloatArrayRegion(jOutBounds4, 0, 4, b4);
    }

    jfloatArray jRet = nullptr;
    if (returnMode == 1) {
        std::vector<float> normals;
        if (useVoxelDedup) {
            estimateVoxelCameraNormals(voxMap, voxCoords3, worldXyzM, worldCamM, worldWeights, voxM, normals);
        } else {
            // Build temporary 1.5 mm spatial lookup for normal estimation on un-deduplicated cloud.
            constexpr float kTmpVoxM = 0.0015f;
            FlatExportVoxelMap tmpMap;
            tmpMap.init(std::min<size_t>(static_cast<size_t>(emittedCount), 262144));
            for (int i = 0; i < emittedCount; ++i) {
                const float wx = worldXyzM[i * 3], wy = worldXyzM[i * 3 + 1], wz = worldXyzM[i * 3 + 2];
                const int32_t kx = static_cast<int32_t>(std::floor(wx / kTmpVoxM));
                const int32_t ky = static_cast<int32_t>(std::floor(wy / kTmpVoxM));
                const int32_t kz = static_cast<int32_t>(std::floor(wz / kTmpVoxM));
                ExportVoxelSlot& sl = tmpMap.findOrInsert(packVoxelKey21(kx, ky, kz));
                if (sl.outIdx < 0) sl.outIdx = i;
                sl.count++;
            }
            std::vector<int32_t> tmpCoords(static_cast<size_t>(emittedCount) * 3);
            std::vector<float> tmpW(static_cast<size_t>(emittedCount), 1.0f);
            for (int i = 0; i < emittedCount; ++i) {
                tmpCoords[i * 3] = static_cast<int32_t>(std::floor(worldXyzM[i * 3] / kTmpVoxM));
                tmpCoords[i * 3 + 1] = static_cast<int32_t>(std::floor(worldXyzM[i * 3 + 1] / kTmpVoxM));
                tmpCoords[i * 3 + 2] = static_cast<int32_t>(std::floor(worldXyzM[i * 3 + 2] / kTmpVoxM));
            }
            estimateVoxelCameraNormals(tmpMap, tmpCoords, worldXyzM, worldCamM, tmpW, kTmpVoxM, normals);
            worldWeights.swap(tmpW);
        }

        std::vector<float> xyzNxyz(static_cast<size_t>(emittedCount) * 6);
        for (int i = 0; i < emittedCount; ++i) {
            float* dst = xyzNxyz.data() + static_cast<size_t>(i) * 6;
            dst[0] = worldXyzM[i * 3];
            dst[1] = worldXyzM[i * 3 + 1];
            dst[2] = worldXyzM[i * 3 + 2];
            dst[3] = normals[i * 3];
            dst[4] = normals[i * 3 + 1];
            dst[5] = normals[i * 3 + 2];
        }
        jRet = env->NewFloatArray(static_cast<jsize>(xyzNxyz.size()));
        if (jRet) {
            env->SetFloatArrayRegion(jRet, 0, static_cast<jsize>(xyzNxyz.size()), xyzNxyz.data());
        }
        if (jOutAuxHolder1 && env->GetArrayLength(jOutAuxHolder1) >= 1 && !worldWeights.empty()) {
            jfloatArray jW = env->NewFloatArray(emittedCount);
            if (jW) {
                env->SetFloatArrayRegion(jW, 0, emittedCount, worldWeights.data());
                env->SetObjectArrayElement(jOutAuxHolder1, 0, jW);
                env->DeleteLocalRef(jW);
            }
        }
    } else if (returnMode == 2) {
        jRet = env->NewFloatArray(static_cast<jsize>(worldXyzM.size()));
        if (jRet) {
            env->SetFloatArrayRegion(jRet, 0, static_cast<jsize>(worldXyzM.size()), worldXyzM.data());
        }
        if (jOutAuxHolder1 && env->GetArrayLength(jOutAuxHolder1) >= 1) {
            jfloatArray jCam = env->NewFloatArray(static_cast<jsize>(worldCamM.size()));
            if (jCam) {
                env->SetFloatArrayRegion(jCam, 0, static_cast<jsize>(worldCamM.size()), worldCamM.data());
                env->SetObjectArrayElement(jOutAuxHolder1, 0, jCam);
                env->DeleteLocalRef(jCam);
            }
        }
    }

    if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }
    return jRet;
}

} // extern "C"
