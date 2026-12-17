// Parallax: JNI bridge for io.github.foadsf.parallax.NativeCore.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>

#include <opencv2/core/utility.hpp>

#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>

#include <QnnTFLiteDelegate.h>
#include <tensorflow/lite/c/c_api.h>

#include "core.hpp"
#include "diffmvs.hpp"
#include "live.hpp"
#include "probe.hpp"
#include "resplat_engine.h"

#define LOG_TAG "Parallax"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

using namespace parallax;

namespace {

Tracker gTracker;

bool frameFrom(JNIEnv* env, jobject y, jobject u, jobject v, jint w, jint h, jint ys, jint uvs, jint uvp, YuvFrame& f) {
    f.y = static_cast<const uint8_t*>(env->GetDirectBufferAddress(y));
    f.u = static_cast<const uint8_t*>(env->GetDirectBufferAddress(u));
    f.v = static_cast<const uint8_t*>(env->GetDirectBufferAddress(v));
    f.width = w;
    f.height = h;
    f.yStride = ys;
    f.uvStride = uvs;
    f.uvPixelStride = uvp;
    return f.y && f.u && f.v && w > 0 && h > 0;
}

std::string str(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    if (!c) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return {};
    }
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_buildInfo(JNIEnv* env, jobject) {
    const std::string info = "OpenCV " CV_VERSION ", " + std::to_string(cv::getNumberOfCPUs()) + " CPUs, " +
                             std::to_string(cv::getNumThreads()) + " threads";
    return env->NewStringUTF(info.c_str());
}

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_cpuFeatures(JNIEnv* env, jobject) {
    return env->NewStringUTF(cpuFeatures().c_str());
}

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_openclSummary(JNIEnv* env, jobject) {
    return env->NewStringUTF(openclSummary().c_str());
}

JNIEXPORT void JNICALL Java_com_tomppi_splatproto_NativeCore_trackerReset(JNIEnv*, jobject) { gTracker.reset(); }

JNIEXPORT void JNICALL Java_com_tomppi_splatproto_NativeCore_setDiffMvsPaths(
    JNIEnv* env, jobject, jstring modelDir, jstring nativeLibDir) {
    setDiffMvsPaths(str(env, modelDir), str(env, nativeLibDir));
}

JNIEXPORT void JNICALL Java_com_tomppi_splatproto_NativeCore_trackerMarkKeyframe(JNIEnv*, jobject) {
    gTracker.markKeyframe();
}

// out: [progress, sharpness, meanY, darkRatio, clipRatio, keyframe(0/1), tracked, sharp(0/1)]
// pts: x, y, anchorX, anchorY per point, normalised, in the sensor frame. Returns the number of points.
JNIEXPORT jint JNICALL Java_com_tomppi_splatproto_NativeCore_trackFrame(
    JNIEnv* env, jobject, jobject y, jobject u, jobject v, jint w, jint h, jint ys, jint uvs, jint uvp, jobject preview,
    jint rotation, jboolean track, jfloatArray out, jfloatArray pts) {
    YuvFrame f;
    if (!frameFrom(env, y, u, v, w, h, ys, uvs, uvp, f)) return 0;
    if (preview) {
        AndroidBitmapInfo info;
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, preview, &info) == ANDROID_BITMAP_RESULT_SUCCESS &&
            info.format == ANDROID_BITMAP_FORMAT_RGBA_8888 &&
            AndroidBitmap_lockPixels(env, preview, &pixels) == ANDROID_BITMAP_RESULT_SUCCESS) {
            renderPreview(f, rotation, static_cast<uint8_t*>(pixels), int(info.width), int(info.height), int(info.stride));
            AndroidBitmap_unlockPixels(env, preview);
        }
    }
    if (!track) return 0;
    const TrackResult r = gTracker.process(f);
    const jfloat o[8] = {r.progress, r.sharpness, r.meanY, r.darkRatio, r.clipRatio, r.keyframe ? 1.f : 0.f,
                         float(r.tracked), r.sharp ? 1.f : 0.f};
    env->SetFloatArrayRegion(out, 0, std::min<jsize>(8, env->GetArrayLength(out)), o);
    const int cap = env->GetArrayLength(pts) / 4;
    const int n = std::min(cap, int(r.points.size()));
    std::vector<jfloat> buf(size_t(n) * 4);
    for (int i = 0; i < n; ++i) {
        buf[4 * i] = r.points[i].x; buf[4 * i + 1] = r.points[i].y;
        buf[4 * i + 2] = r.anchors[i].x; buf[4 * i + 3] = r.anchors[i].y;
    }
    if (n > 0) env->SetFloatArrayRegion(pts, 0, 4 * n, buf.data());
    return n;
}

JNIEXPORT jboolean JNICALL Java_com_tomppi_splatproto_NativeCore_saveJpeg(JNIEnv* env, jobject, jobject y, jobject u,
                                                                              jobject v, jint w, jint h, jint ys, jint uvs,
                                                                              jint uvp, jstring path, jint quality) {
    YuvFrame f;
    if (!frameFrom(env, y, u, v, w, h, ys, uvs, uvp, f)) return JNI_FALSE;
    return saveJpeg(f, str(env, path), quality) ? JNI_TRUE : JNI_FALSE;
}

// cameras: 15 doubles per camera:
//   id, width, height, fx, fy, cx, cy, k1, k2, p1, p2, k3, lensX, lensY, lensZ
// cameraFlags: per camera, bit 0 = calibrated, bit 1 = has lens position.
// images: paths; imageCams/imageRig per image; imageUp: 3 floats per image;
// imageMotion: 6 doubles per image: time (s), rolling-shutter skew (s), gyro x y z, has gyro.
// options: [dense(0/1), featureMaxSide, maxFeatures, denseMaxSide, maxDenseImages,
//           markerSizeMm, matchWindow, ratioTest*1000, maxReprojError*1000,
//           minTriAngleDeg*1000, rollingShutterMode(0=default,1=off,2=on),
//           featureMode(0=hybrid,1=neural_only,2=sift_only)]
//           Any non-positive value in slots 1..10 preserves parallax::Options defaults.
JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_reconstruct(
    JNIEnv* env, jobject, jdoubleArray cameras, jintArray cameraFlags, jobjectArray images, jintArray imageCams,
    jintArray imageRig, jfloatArray imageUp, jdoubleArray imageMotion, jdoubleArray imageVio,
    jintArray imageVioFlags, jstring outDir, jstring imageRoot, jintArray options, jobject progress,
    jobject neural) {
    if (!cameras || !cameraFlags || !images || !imageCams || !imageRig || !imageUp || !imageMotion || !progress) {
        return env->NewStringUTF("{\"ok\":false,\"message\":\"missing required JNI reconstruction argument\"}");
    }
    Options opt;
    if (options) {
        jint o[12] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const jsize len = std::min<jsize>(12, env->GetArrayLength(options));
        if (len > 0) env->GetIntArrayRegion(options, 0, len, o);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return env->NewStringUTF("{\"ok\":false,\"message\":\"invalid options array\"}");
        }
        opt.dense = o[0] != 0;
        if (len > 1 && o[1] > 0) opt.featureMaxSide = o[1];
        if (len > 2 && o[2] > 0) opt.maxFeatures = o[2];
        if (len > 3 && o[3] > 0) opt.denseMaxSide = o[3];
        if (len > 4 && o[4] > 0) opt.maxDenseImages = o[4];
        if (len > 5 && o[5] > 0) opt.markerSizeMm = o[5];
        if (len > 6 && o[6] > 0) opt.matchWindow = o[6];
        if (len > 7 && o[7] > 0) opt.ratioTest = static_cast<float>(o[7]) / 1000.0f;
        if (len > 8 && o[8] > 0) opt.maxReprojError = static_cast<double>(o[8]) / 1000.0;
        if (len > 9 && o[9] > 0) opt.minTriAngleDeg = static_cast<double>(o[9]) / 1000.0;
        if (len > 10 && o[10] > 0) opt.rollingShutter = (o[10] >= 2);
        if (len > 11 && o[11] >= 0 && o[11] <= 2) opt.featureMode = static_cast<FeatureMode>(o[11]);
    }
    Reconstructor rec(opt);
    const int nc = env->GetArrayLength(cameraFlags);
    if (nc < 0 || env->GetArrayLength(cameras) < nc * 15) {
        return env->NewStringUTF("{\"ok\":false,\"message\":\"invalid camera array length\"}");
    }
    std::vector<jdouble> c(size_t(nc) * 15);
    std::vector<jint> flags(nc);
    if (nc > 0) {
        env->GetDoubleArrayRegion(cameras, 0, jsize(c.size()), c.data());
        env->GetIntArrayRegion(cameraFlags, 0, nc, flags.data());
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return env->NewStringUTF("{\"ok\":false,\"message\":\"camera copy failed\"}");
        }
    }
    for (int k = 0; k < nc; ++k) {
        const double* p = &c[size_t(k) * 15];
        CameraModel m;
        m.id = int(p[0]);
        m.width = int(p[1]);
        m.height = int(p[2]);
        m.fx = p[3]; m.fy = p[4]; m.cx = p[5]; m.cy = p[6];
        m.k1 = p[7]; m.k2 = p[8]; m.p1 = p[9]; m.p2 = p[10]; m.k3 = p[11];
        m.lensX = p[12]; m.lensY = p[13]; m.lensZ = p[14];
        m.calibrated = flags[k] & 1;
        m.hasLensPosition = flags[k] & 2;
        rec.addCamera(m);
    }
    const int ni = env->GetArrayLength(images);
    const int motionLen = imageMotion ? env->GetArrayLength(imageMotion) : 0;
    const int mStride = (ni > 0 && motionLen >= ni * 12) ? 12 : ((ni > 0 && motionLen >= ni * 10) ? 10 : 6);
    if (ni < 0 || env->GetArrayLength(imageCams) < ni || env->GetArrayLength(imageRig) < ni ||
        env->GetArrayLength(imageUp) < ni * 3 || motionLen < ni * 6) {
        return env->NewStringUTF("{\"ok\":false,\"message\":\"invalid image metadata array length\"}");
    }
    std::vector<jint> cams(ni), rig(ni);
    std::vector<jfloat> up(size_t(ni) * 3);
    std::vector<jdouble> motion(size_t(ni) * size_t(mStride));
    std::vector<jdouble> vio(size_t(ni) * 16, 0.0);
    std::vector<jint> vioFlags(ni, 0);
    if (ni > 0) {
        env->GetIntArrayRegion(imageCams, 0, ni, cams.data());
        env->GetIntArrayRegion(imageRig, 0, ni, rig.data());
        env->GetFloatArrayRegion(imageUp, 0, ni * 3, up.data());
        env->GetDoubleArrayRegion(imageMotion, 0, ni * mStride, motion.data());
        if (imageVio && env->GetArrayLength(imageVio) >= ni * 16) {
            env->GetDoubleArrayRegion(imageVio, 0, ni * 16, vio.data());
        }
        if (imageVioFlags && env->GetArrayLength(imageVioFlags) >= ni) {
            env->GetIntArrayRegion(imageVioFlags, 0, ni, vioFlags.data());
        }
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return env->NewStringUTF("{\"ok\":false,\"message\":\"image metadata copy failed\"}");
        }
    }
    int focusIntrCount = 0;
    for (int i = 0; i < ni; ++i) {
        auto js = static_cast<jstring>(env->GetObjectArrayElement(images, i));
        ImageInput in;
        in.path = str(env, js);
        env->DeleteLocalRef(js);
        in.cameraId = cams[i];
        in.rigGroup = rig[i];
        in.upX = up[3 * i];
        in.upY = up[3 * i + 1];
        in.upZ = up[3 * i + 2];
        const double* mo = &motion[size_t(i) * size_t(mStride)];
        in.time = mo[0];
        in.rollingShutterSkew = mo[1];
        in.gyroX = mo[2]; in.gyroY = mo[3]; in.gyroZ = mo[4];
        in.hasGyro = mo[5] > 0.5;
        if (mStride >= 10) {
            const double fxs = mo[6], fys = mo[7], dcx = mo[8], dcy = mo[9];
            if (std::isfinite(fxs) && std::isfinite(fys) && std::isfinite(dcx) && std::isfinite(dcy) &&
                fxs >= 0.90 && fxs <= 1.10 && fys >= 0.90 && fys <= 1.10 &&
                std::abs(dcx) <= 40.0 && std::abs(dcy) <= 40.0 &&
                (std::abs(fxs - 1.0) > 1e-5 || std::abs(fys - 1.0) > 1e-5 ||
                 std::abs(dcx) > 0.01 || std::abs(dcy) > 0.01)) {
                in.hasFocusIntr = true;
                in.fxScale = fxs;
                in.fyScale = fys;
                in.dCxPx = dcx;
                in.dCyPx = dcy;
                ++focusIntrCount;
            }
        }
        if (mStride >= 12) {
            const double sh = mo[10], sm = mo[11];
            if (std::isfinite(sh) && sh > 0.0) in.sharpness = sh;
            if (std::isfinite(sm) && sm >= 0.0) in.pixelSmearPx = sm;
        }
        if (vioFlags[i] > 0) {
            in.hasVio = true;
            in.vioGlobalBaVerified = ((vioFlags[i] & 2) != 0);
            const double* v = &vio[size_t(i) * 16];
            // row-major 4x4: rotation is the top-left 3x3, translation is column 3
            in.vioR[0] = v[0]; in.vioR[1] = v[1]; in.vioR[2] = v[2];
            in.vioR[3] = v[4]; in.vioR[4] = v[5]; in.vioR[5] = v[6];
            in.vioR[6] = v[8]; in.vioR[7] = v[9]; in.vioR[8] = v[10];
            in.vioT[0] = v[3]; in.vioT[1] = v[7]; in.vioT[2] = v[11];
        }
        rec.addImage(in);
    }

    bool neuralAttached = false;
    if (neural && opt.featureMode != FeatureMode::SiftOnly) {
        jclass nCls = env->GetObjectClass(neural);
        jmethodID midExtract = env->GetMethodID(nCls, "extractXFeat", "([B)[F");
        jmethodID midExtractRaCo = env->GetMethodID(nCls, "extractRaCo", "([B[B)[F");
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            midExtractRaCo = nullptr;
        }
        jmethodID midMatch = env->GetMethodID(nCls, "matchLighterGlue", "([F[F[F[F)[I");
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            midExtract = nullptr;
            midMatch = nullptr;
        }
        env->DeleteLocalRef(nCls);
        if ((midExtract || midExtractRaCo) && midMatch) {
            NeuralFrontend nf;
            if (midExtractRaCo) {
                nf.extractRaCo = [env, neural, midExtractRaCo](const uint8_t* rgb640x480,
                                                               const uint8_t* gray640x480,
                                                               std::vector<float>& outKp640,
                                                               std::vector<float>& outDesc64,
                                                               std::vector<float>& outCov3) -> int {
                    constexpr jsize kRgbBytes = 640 * 480 * 3;
                    constexpr jsize kGrayBytes = 640 * 480;
                    jbyteArray jRgb = env->NewByteArray(kRgbBytes);
                    jbyteArray jGray = env->NewByteArray(kGrayBytes);
                    if (!jRgb || !jGray) {
                        if (jRgb) env->DeleteLocalRef(jRgb);
                        if (jGray) env->DeleteLocalRef(jGray);
                        if (env->ExceptionCheck()) env->ExceptionClear();
                        return 0;
                    }
                    env->SetByteArrayRegion(jRgb, 0, kRgbBytes, reinterpret_cast<const jbyte*>(rgb640x480));
                    env->SetByteArrayRegion(jGray, 0, kGrayBytes, reinterpret_cast<const jbyte*>(gray640x480));
                    auto jOut = static_cast<jfloatArray>(env->CallObjectMethod(neural, midExtractRaCo, jRgb, jGray));
                    env->DeleteLocalRef(jRgb);
                    env->DeleteLocalRef(jGray);
                    if (env->ExceptionCheck() || !jOut) {
                        if (env->ExceptionCheck()) env->ExceptionClear();
                        if (jOut) env->DeleteLocalRef(jOut);
                        return 0;
                    }
                    const jsize len = env->GetArrayLength(jOut);
                    int count = 0;
                    if (len >= 2) {
                        std::vector<jfloat> buf(static_cast<size_t>(len));
                        env->GetFloatArrayRegion(jOut, 0, len, buf.data());
                        const int n = int(buf[0] + 0.5f);
                        const bool hasCov = buf[1] > 0.5f;
                        if (n > 0 && len >= 2 + n * 66) {
                            outKp640.assign(buf.begin() + 2, buf.begin() + 2 + static_cast<size_t>(n) * 2);
                            outDesc64.assign(buf.begin() + 2 + static_cast<size_t>(n) * 2,
                                             buf.begin() + 2 + static_cast<size_t>(n) * 66);
                            if (hasCov && len >= 2 + n * 69) {
                                outCov3.assign(buf.begin() + 2 + static_cast<size_t>(n) * 66,
                                               buf.begin() + 2 + static_cast<size_t>(n) * 69);
                            } else {
                                outCov3.clear();
                            }
                            count = n;
                        }
                    }
                    env->DeleteLocalRef(jOut);
                    return count;
                };
            }
            if (midExtract) {
            nf.extractXFeat = [env, neural, midExtract](const uint8_t* gray640x480,
                                                        std::vector<float>& outKp640,
                                                        std::vector<float>& outDesc64) -> int {
                constexpr jsize kBytes = 640 * 480;
                jbyteArray jGray = env->NewByteArray(kBytes);
                if (!jGray) {
                    if (env->ExceptionCheck()) env->ExceptionClear();
                    return 0;
                }
                env->SetByteArrayRegion(jGray, 0, kBytes, reinterpret_cast<const jbyte*>(gray640x480));
                auto jOut = static_cast<jfloatArray>(env->CallObjectMethod(neural, midExtract, jGray));
                env->DeleteLocalRef(jGray);
                if (env->ExceptionCheck() || !jOut) {
                    if (env->ExceptionCheck()) env->ExceptionClear();
                    if (jOut) env->DeleteLocalRef(jOut);
                    return 0;
                }
                const jsize len = env->GetArrayLength(jOut);
                int count = 0;
                if (len >= 1) {
                    std::vector<jfloat> buf(static_cast<size_t>(len));
                    env->GetFloatArrayRegion(jOut, 0, len, buf.data());
                    const int n = int(buf[0] + 0.5f);
                    if (n > 0 && len >= 1 + n * 2 + n * 64) {
                        outKp640.assign(buf.begin() + 1, buf.begin() + 1 + static_cast<size_t>(n) * 2);
                        outDesc64.assign(buf.begin() + 1 + static_cast<size_t>(n) * 2, buf.begin() + 1 + static_cast<size_t>(n) * 66);
                        count = n;
                    }
                }
                env->DeleteLocalRef(jOut);
                return count;
            };
            }
            nf.matchLighterGlue = [env, neural, midMatch](const float* kp0, const float* desc0, int n0,
                                                          const float* kp1, const float* desc1, int n1)
                -> std::vector<std::pair<int, int>> {
                std::vector<std::pair<int, int>> out;
                if (n0 <= 0 || n1 <= 0) return out;
                jfloatArray jKp0 = env->NewFloatArray(n0 * 2);
                jfloatArray jD0 = env->NewFloatArray(n0 * 64);
                jfloatArray jKp1 = env->NewFloatArray(n1 * 2);
                jfloatArray jD1 = env->NewFloatArray(n1 * 64);
                if (!jKp0 || !jD0 || !jKp1 || !jD1) {
                    if (jKp0) env->DeleteLocalRef(jKp0);
                    if (jD0) env->DeleteLocalRef(jD0);
                    if (jKp1) env->DeleteLocalRef(jKp1);
                    if (jD1) env->DeleteLocalRef(jD1);
                    if (env->ExceptionCheck()) env->ExceptionClear();
                    return out;
                }
                env->SetFloatArrayRegion(jKp0, 0, n0 * 2, kp0);
                env->SetFloatArrayRegion(jD0, 0, n0 * 64, desc0);
                env->SetFloatArrayRegion(jKp1, 0, n1 * 2, kp1);
                env->SetFloatArrayRegion(jD1, 0, n1 * 64, desc1);
                auto jPairs = static_cast<jintArray>(env->CallObjectMethod(neural, midMatch, jKp0, jD0, jKp1, jD1));
                env->DeleteLocalRef(jKp0);
                env->DeleteLocalRef(jD0);
                env->DeleteLocalRef(jKp1);
                env->DeleteLocalRef(jD1);
                if (env->ExceptionCheck() || !jPairs) {
                    if (env->ExceptionCheck()) env->ExceptionClear();
                    if (jPairs) env->DeleteLocalRef(jPairs);
                    return out;
                }
                const jsize len = env->GetArrayLength(jPairs);
                if (len >= 1) {
                    std::vector<jint> buf(static_cast<size_t>(len));
                    env->GetIntArrayRegion(jPairs, 0, len, buf.data());
                    const int np = std::max(0, std::min(int(buf[0]), int((len - 1) / 2)));
                    out.reserve(size_t(np));
                    for (int i = 0; i < np; ++i) {
                        const int a = buf[1 + 2 * i];
                        const int b = buf[2 + 2 * i];
                        if (a >= 0 && a < n0 && b >= 0 && b < n1) out.emplace_back(a, b);
                    }
                }
                env->DeleteLocalRef(jPairs);
                return out;
            };
            rec.setNeuralFrontend(std::move(nf));
            neuralAttached = true;
        }
    }

    jclass cls = env->GetObjectClass(progress);
    jmethodID cb = env->GetMethodID(cls, "onProgress", "(Ljava/lang/String;F)Z");
    auto fn = [&](const std::string& stage, float frac) -> bool {
        jstring s = env->NewStringUTF(stage.c_str());
        const jboolean keep = env->CallBooleanMethod(progress, cb, s, frac);
        env->DeleteLocalRef(s);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        return keep == JNI_TRUE;
    };
    LOGI("reconstructing %d images (%d focus-K, neural=%d mode=%d), %d cameras (feat=%d/%d win=%d ratio=%.3f reproj=%.2f tri=%.2f rs=%d dense=%d/%d/%d marker=%.0fmm)",
         ni, focusIntrCount, neuralAttached ? 1 : 0, int(opt.featureMode), nc, opt.featureMaxSide, opt.maxFeatures,
         opt.matchWindow, opt.ratioTest, opt.maxReprojError, opt.minTriAngleDeg, opt.rollingShutter ? 1 : 0,
         opt.dense ? 1 : 0, opt.denseMaxSide, opt.maxDenseImages, opt.markerSizeMm);
    const Result r = rec.run(str(env, outDir), str(env, imageRoot), fn);
    LOGI("done: ok=%d registered=%d dense=%d", r.ok, r.imagesRegistered, r.densePoints);
    return env->NewStringUTF(resultToJson(r).c_str());
}

// ---------------------------------------------------------------------------
// ReSplat-Small QNN HTP V73 Native JNI Bridge (Production + Fold5 Bench)
// ---------------------------------------------------------------------------
namespace {

double resplatComputePsnr(const float* pred, const uint8_t* gt_u8, int V, int H, int W, bool mask_laser) {
    const size_t pix = size_t(H) * W;
    if (!mask_laser) {
        double sum = 0.0;
        for (int vi = 0; vi < V; ++vi) {
            double mse = 0.0;
            const float* p = pred + size_t(vi) * pix * 3;
            const uint8_t* g = gt_u8 + size_t(vi) * pix * 3;
            for (size_t i = 0; i < pix * 3; ++i) {
                const double d = std::min(1.0, std::max(0.0, double(p[i]))) - double(g[i]) * (1.0 / 255.0);
                mse += d * d;
            }
            mse /= double(pix * 3);
            sum += -10.0 * std::log10(std::max(mse, 1e-10));
        }
        return sum / double(std::max(1, V));
    }
    double sq = 0.0;
    size_t cnt = 0;
    for (int vi = 0; vi < V; ++vi) {
        const float* p = pred + size_t(vi) * pix * 3;
        const uint8_t* g = gt_u8 + size_t(vi) * pix * 3;
        for (size_t i = 0; i < pix; ++i) {
            const int r = g[i * 3 + 0], gr = g[i * 3 + 1], bl = g[i * 3 + 2];
            if ((r - gr) > 60 && (bl - gr) > 20) continue;
            for (int c = 0; c < 3; ++c) {
                const double d = std::min(1.0, std::max(0.0, double(p[i * 3 + c]))) - double(g[i * 3 + c]) * (1.0 / 255.0);
                sq += d * d;
                ++cnt;
            }
        }
    }
    return -10.0 * std::log10(std::max(sq / double(std::max<size_t>(1, cnt)), 1e-10));
}

void resplatWritePpm(const std::string& path, const float* rgb, int H, int W) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return;
    out << "P6\n" << W << " " << H << "\n255\n";
    std::vector<uint8_t> buf(size_t(H) * W * 3);
    for (size_t i = 0; i < buf.size(); ++i) {
        const float v = std::min(1.0f, std::max(0.0f, rgb[i]));
        buf[i] = uint8_t(v * 255.0f + 0.5f);
    }
    out.write(reinterpret_cast<const char*>(buf.data()), buf.size());
}

std::string resplatProfileToJson(bool ok, const std::string& err, int N, const resplat::StageProfile& prof,
                                 const std::string& extra_fields = "") {
    int n_htp = 0, n_cpu = 0;
    double tot_load = 0.0, tot_htp = 0.0, tot_cpu = 0.0;
    std::ostringstream models_js;
    models_js << "[";
    for (size_t i = 0; i < prof.models.size(); ++i) {
        const auto& mt = prof.models[i];
        tot_load += mt.load_ms;
        if (mt.backend.rfind("QNN", 0) == 0) { ++n_htp; tot_htp += mt.invoke_ms; }
        else { ++n_cpu; tot_cpu += mt.invoke_ms; }
        if (i) models_js << ",";
        models_js << "{\"name\":\"" << mt.name << "\",\"backend\":\"" << mt.backend
                  << "\",\"load_ms\":" << mt.load_ms << ",\"invoke_ms\":" << mt.invoke_ms
                  << ",\"invokes\":" << mt.invokes << "}";
    }
    models_js << "]";

    std::ostringstream js;
    js << "{\"ok\":" << (ok ? "true" : "false")
       << ",\"error\":\"" << err << "\""
       << ",\"gaussians\":" << N
       << ",\"htp_models\":" << n_htp
       << ",\"cpu_models\":" << n_cpu
       << ",\"load_ms\":" << tot_load
       << ",\"htp_invoke_ms\":" << tot_htp
       << ",\"cpu_invoke_ms\":" << tot_cpu
       << ",\"cost_vol_ms\":" << prof.cost_vol_ms
       << ",\"sdpa_ms\":" << prof.sdpa_ms
       << ",\"kdtree_ms\":" << prof.kdtree_ms
       << ",\"knn_attn_ms\":" << prof.knn_attn_ms
       << ",\"render_ms\":" << prof.render_ms
       << ",\"group_a_ms\":" << prof.group_a_ms
       << ",\"group_b_ms\":" << prof.group_b_ms
       << ",\"group_c_ms\":" << prof.group_c_ms
       << ",\"total_ms\":" << prof.total_ms
       << ",\"peak_rss_mb\":" << (prof.peak_rss_kb / 1024)
       << extra_fields
       << ",\"models\":" << models_js.str() << "}";
    return js.str();
}

}  // namespace

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_runResplatBench(
    JNIEnv* env, jobject,
    jstring jBundlePath, jstring jModelDir, jstring jNativeLibDir, jstring jCacheDir, jstring jOutDir,
    jint numRefine, jint maxViews, jint numThreads, jboolean useHtp) {
    const std::string bundle_path = str(env, jBundlePath);
    const std::string out_dir = str(env, jOutDir);
    if (!out_dir.empty()) mkdir(out_dir.c_str(), 0755);

    std::ifstream in(bundle_path, std::ios::binary);
    if (!in) return env->NewStringUTF("{\"ok\":false,\"error\":\"bundle open failed\"}");
    char magic[4];
    uint32_t v_ctx = 0, v_tgt = 0, h = 0, w = 0;
    float pose_scale = 6.0f, near_p = 0.01f, far_p = 200.0f;
    in.read(magic, 4);
    if (std::memcmp(magic, "RSB1", 4) != 0) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"bad bundle magic\"}");
    }
    in.read(reinterpret_cast<char*>(&v_ctx), 4);
    in.read(reinterpret_cast<char*>(&v_tgt), 4);
    in.read(reinterpret_cast<char*>(&h), 4);
    in.read(reinterpret_cast<char*>(&w), 4);
    in.read(reinterpret_cast<char*>(&pose_scale), 4);
    in.read(reinterpret_cast<char*>(&near_p), 4);
    in.read(reinterpret_cast<char*>(&far_p), 4);

    const size_t img_sz = size_t(h) * w * 3;
    std::vector<uint8_t> ctx_u8(v_ctx * img_sz), tgt_u8(v_tgt * img_sz);
    std::vector<float> ctx_c2w(v_ctx * 16), tgt_c2w(v_tgt * 16);
    std::vector<float> ctx_K(v_ctx * 9), tgt_K(v_tgt * 9);
    in.read(reinterpret_cast<char*>(ctx_u8.data()), ctx_u8.size());
    in.read(reinterpret_cast<char*>(ctx_c2w.data()), ctx_c2w.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(ctx_K.data()), ctx_K.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(tgt_u8.data()), tgt_u8.size());
    in.read(reinterpret_cast<char*>(tgt_c2w.data()), tgt_c2w.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(tgt_K.data()), tgt_K.size() * sizeof(float));
    if (!in.good()) return env->NewStringUTF("{\"ok\":false,\"error\":\"bundle read truncated\"}");

    const int V = (maxViews > 0 && maxViews <= int(v_ctx)) ? int(maxViews) : int(v_ctx);
    resplat::Config cfg;
    cfg.model_dir = str(env, jModelDir);
    cfg.qnn_skel_dir = str(env, jNativeLibDir);
    cfg.qnn_cache_dir = str(env, jCacheDir);
    cfg.use_qnn_htp = (useHtp == JNI_TRUE);
    cfg.num_threads = std::max(1, int(numThreads));
    cfg.num_refine = std::max(0, int(numRefine));
    cfg.near_plane = near_p;
    cfg.far_plane = far_p;
    cfg.pose_scale = pose_scale;

    std::vector<resplat::InputView> views(V);
    std::vector<const float*> ctx_c2w_p(V), ctx_K_p(V);
    for (int i = 0; i < V; ++i) {
        views[i].rgb_u8 = ctx_u8.data() + size_t(i) * img_sz;
        std::memcpy(views[i].c2w, ctx_c2w.data() + size_t(i) * 16, 16 * sizeof(float));
        std::memcpy(views[i].K_norm, ctx_K.data() + size_t(i) * 9, 9 * sizeof(float));
        ctx_c2w_p[i] = ctx_c2w.data() + size_t(i) * 16;
        ctx_K_p[i] = ctx_K.data() + size_t(i) * 9;
    }
    std::vector<const float*> tgt_c2w_p(v_tgt), tgt_K_p(v_tgt);
    for (uint32_t i = 0; i < v_tgt; ++i) {
        tgt_c2w_p[i] = tgt_c2w.data() + size_t(i) * 16;
        tgt_K_p[i] = tgt_K.data() + size_t(i) * 9;
    }

    std::ostringstream steps_js;
    steps_js << ",\"steps\":[";
    bool first_step = true;

    resplat::Gaussians g;
    resplat::StageProfile prof;
    const bool ok = resplat::runReSplat(cfg, views, g, prof, [&](int ri, const resplat::Gaussians& gr) {
        if (ri != 0 && ri != 2 && ri != cfg.num_refine) return;
        std::vector<float> tgt_ren, ctx_ren;
        resplat::renderViews(gr, tgt_c2w_p, tgt_K_p, cfg.near_plane, cfg.far_plane, cfg.num_threads, tgt_ren);
        resplat::renderViews(gr, ctx_c2w_p, ctx_K_p, cfg.near_plane, cfg.far_plane, cfg.num_threads, ctx_ren);
        const double p_tgt = resplatComputePsnr(tgt_ren.data(), tgt_u8.data(), int(v_tgt), int(h), int(w), false);
        const double p_ctx = resplatComputePsnr(ctx_ren.data(), ctx_u8.data(), V, int(h), int(w), false);
        const double p_all = (p_tgt * v_tgt + p_ctx * V) / double(v_tgt + V);
        const double p_tgt_nl = resplatComputePsnr(tgt_ren.data(), tgt_u8.data(), int(v_tgt), int(h), int(w), true);
        const double p_ctx_nl = resplatComputePsnr(ctx_ren.data(), ctx_u8.data(), V, int(h), int(w), true);
        __android_log_print(ANDROID_LOG_INFO, "ReSplat",
                            "[Fold5 r=%d] held-out(%uv)=%.2f dB (nl=%.2f) | input(%dv)=%.2f dB (nl=%.2f) | ALL=%.2f dB",
                            ri, v_tgt, p_tgt, p_tgt_nl, V, p_ctx, p_ctx_nl, p_all);
        if (!first_step) steps_js << ",";
        first_step = false;
        steps_js << "{\"r\":" << ri << ",\"heldout_psnr\":" << p_tgt << ",\"heldout_nl\":" << p_tgt_nl
                 << ",\"input_psnr\":" << p_ctx << ",\"input_nl\":" << p_ctx_nl << ",\"all_psnr\":" << p_all << "}";
        if (!out_dir.empty()) {
            for (int idx : {0, 4, 8, 12, 16}) {
                if (idx < int(v_tgt)) {
                    resplatWritePpm(out_dir + "/tgt_" + std::to_string(idx) + "_r" + std::to_string(ri) + ".ppm",
                                    tgt_ren.data() + size_t(idx) * img_sz, int(h), int(w));
                }
            }
            resplatWritePpm(out_dir + "/ctx_0_r" + std::to_string(ri) + ".ppm", ctx_ren.data(), int(h), int(w));
        }
    });
    steps_js << "]";

    if (ok && !out_dir.empty()) {
        resplat::writeMetricPly(out_dir + "/resplat_fold5_r" + std::to_string(cfg.num_refine) + "_metric.ply", g);
    }
    const std::string js = resplatProfileToJson(ok, ok ? "" : "runReSplat failed", g.N, prof, steps_js.str());
    __android_log_print(ANDROID_LOG_INFO, "ReSplat", "RESPLAT_BENCH_SUMMARY total_ms=%.0f peak_rss=%ldMB",
                        prof.total_ms, prof.peak_rss_kb / 1024);
    return env->NewStringUTF(js.c_str());
}

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_runResplatInference(
    JNIEnv* env, jobject,
    jbyteArray jRgbBytes, jfloatArray jC2ws, jfloatArray jKnorms, jint numViews,
    jstring jModelDir, jstring jNativeLibDir, jstring jCacheDir, jstring jOutPlyPath,
    jstring jOutStatePath, jint rotCode,
    jint numRefine, jfloat poseScale, jfloat nearPlane, jfloat farPlane,
    jint numThreads, jboolean useHtp, jint interInvokeSleepMs, jobject progress) {
    const int V = int(numViews);
    const size_t img_sz = size_t(resplat::kImgH) * resplat::kImgW * 3;
    if (V < 3 || env->GetArrayLength(jRgbBytes) < jsize(V * img_sz) ||
        env->GetArrayLength(jC2ws) < V * 16 || env->GetArrayLength(jKnorms) < V * 9) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"invalid input array sizes\"}");
    }

    std::vector<uint8_t> rgb_buf(size_t(V) * img_sz);
    std::vector<float> c2w_buf(size_t(V) * 16);
    std::vector<float> K_buf(size_t(V) * 9);
    env->GetByteArrayRegion(jRgbBytes, 0, jsize(rgb_buf.size()), reinterpret_cast<jbyte*>(rgb_buf.data()));
    env->GetFloatArrayRegion(jC2ws, 0, jsize(c2w_buf.size()), c2w_buf.data());
    env->GetFloatArrayRegion(jKnorms, 0, jsize(K_buf.size()), K_buf.data());

    resplat::Config cfg;
    cfg.model_dir = str(env, jModelDir);
    cfg.qnn_skel_dir = str(env, jNativeLibDir);
    cfg.qnn_cache_dir = str(env, jCacheDir);
    cfg.use_qnn_htp = (useHtp == JNI_TRUE);
    cfg.num_threads = std::max(1, int(numThreads));
    cfg.num_refine = std::max(0, int(numRefine));
    cfg.near_plane = nearPlane;
    cfg.far_plane = farPlane;
    cfg.pose_scale = poseScale;
    cfg.rot_code = int(rotCode);
    cfg.inter_invoke_sleep_ms = std::max(0, int(interInvokeSleepMs));
    if (jOutStatePath) {
        cfg.save_state_path = str(env, jOutStatePath);
    }

    jmethodID cb = nullptr;
    if (progress) {
        jclass cls = env->GetObjectClass(progress);
        cb = env->GetMethodID(cls, "onProgress", "(Ljava/lang/String;F)Z");
    }
    cfg.progress_cb = [&](const std::string& stage, float frac) -> bool {
        if (!progress || !cb) return true;
        jstring s = env->NewStringUTF(stage.c_str());
        const jboolean keep = env->CallBooleanMethod(progress, cb, s, frac);
        env->DeleteLocalRef(s);
        if (env->ExceptionCheck()) { env->ExceptionClear(); return false; }
        return keep == JNI_TRUE;
    };

    std::vector<resplat::InputView> views(V);
    for (int i = 0; i < V; ++i) {
        views[i].rgb_u8 = rgb_buf.data() + size_t(i) * img_sz;
        std::memcpy(views[i].c2w, c2w_buf.data() + size_t(i) * 16, 16 * sizeof(float));
        std::memcpy(views[i].K_norm, K_buf.data() + size_t(i) * 9, 9 * sizeof(float));
    }

    resplat::Gaussians g;
    resplat::StageProfile prof;
    const bool ok = resplat::runReSplat(cfg, views, g, prof);
    if (!ok) {
        return env->NewStringUTF(resplatProfileToJson(false, "ReSplat inference failed or cancelled", 0, prof).c_str());
    }
    const std::string ply_path = str(env, jOutPlyPath);
    if (cfg.progress_cb) cfg.progress_cb("ReSplat: Exporting metric 3DGS PLY", 0.96f);
    const bool wrote = resplat::writeMetricPly(ply_path, g);
    if (!wrote) {
        return env->NewStringUTF(resplatProfileToJson(false, "Failed to write metric PLY", g.N, prof).c_str());
    }
    return env->NewStringUTF(resplatProfileToJson(true, "", g.N, prof).c_str());
}

JNIEXPORT jfloatArray JNICALL Java_com_tomppi_splatproto_NativeCore_readResplatStateHeader(
    JNIEnv* env, jobject, jstring jStatePath) {
    if (!jStatePath) return nullptr;
    resplat::StateHeaderInfo info;
    if (!resplat::readStateHeader(str(env, jStatePath), info) || !info.valid) {
        return nullptr;
    }
    jfloat out[5] = {
        float(info.V), float(info.rot_code), info.pose_scale, info.near_plane, info.far_plane
    };
    jfloatArray arr = env->NewFloatArray(5);
    if (!arr) return nullptr;
    env->SetFloatArrayRegion(arr, 0, 5, out);
    return arr;
}

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_runResplatPatchFixAB(
    JNIEnv* env, jobject,
    jbyteArray jRgbBytes, jfloatArray jC2ws, jfloatArray jKnorms, jint numNewViews,
    jstring jStatePath, jstring jOutPlyPath,
    jstring jModelDir, jstring jNativeLibDir, jstring jCacheDir,
    jint numRefine, jint maxAnchors, jfloat carveMarginMm,
    jint numThreads, jboolean useHtp, jint interInvokeSleepMs, jobject progress) {
    const int V_new = int(numNewViews);
    const size_t img_sz = size_t(resplat::kImgH) * resplat::kImgW * 3;
    if (V_new < 1 || V_new > 8 || !jRgbBytes || !jC2ws || !jKnorms || !jStatePath || !jOutPlyPath ||
        env->GetArrayLength(jRgbBytes) < jsize(V_new * img_sz) ||
        env->GetArrayLength(jC2ws) < V_new * 16 || env->GetArrayLength(jKnorms) < V_new * 9) {
        return env->NewStringUTF("{\"ok\":false,\"error\":\"invalid patch input sizes\"}");
    }

    std::vector<uint8_t> rgb_buf(size_t(V_new) * img_sz);
    std::vector<float> c2w_buf(size_t(V_new) * 16);
    std::vector<float> K_buf(size_t(V_new) * 9);
    env->GetByteArrayRegion(jRgbBytes, 0, jsize(rgb_buf.size()), reinterpret_cast<jbyte*>(rgb_buf.data()));
    env->GetFloatArrayRegion(jC2ws, 0, jsize(c2w_buf.size()), c2w_buf.data());
    env->GetFloatArrayRegion(jKnorms, 0, jsize(K_buf.size()), K_buf.data());

    resplat::Config cfg;
    cfg.model_dir = str(env, jModelDir);
    cfg.qnn_skel_dir = str(env, jNativeLibDir);
    cfg.qnn_cache_dir = str(env, jCacheDir);
    cfg.use_qnn_htp = (useHtp == JNI_TRUE);
    cfg.num_threads = std::max(1, int(numThreads));
    cfg.num_refine = std::max(0, int(numRefine));
    cfg.max_anchors = std::max(2, int(maxAnchors));
    cfg.carve_margin_mm = std::max(3.0f, float(carveMarginMm));
    cfg.inter_invoke_sleep_ms = std::max(0, int(interInvokeSleepMs));

    jmethodID cb = nullptr;
    if (progress) {
        jclass cls = env->GetObjectClass(progress);
        cb = env->GetMethodID(cls, "onProgress", "(Ljava/lang/String;F)Z");
    }
    cfg.progress_cb = [&](const std::string& stage, float frac) -> bool {
        if (!progress || !cb) return true;
        jstring s = env->NewStringUTF(stage.c_str());
        const jboolean keep = env->CallBooleanMethod(progress, cb, s, frac);
        env->DeleteLocalRef(s);
        if (env->ExceptionCheck()) { env->ExceptionClear(); return false; }
        return keep == JNI_TRUE;
    };

    std::vector<resplat::InputView> new_views(V_new);
    for (int i = 0; i < V_new; ++i) {
        new_views[i].rgb_u8 = rgb_buf.data() + size_t(i) * img_sz;
        std::memcpy(new_views[i].c2w, c2w_buf.data() + size_t(i) * 16, 16 * sizeof(float));
        std::memcpy(new_views[i].K_norm, K_buf.data() + size_t(i) * 9, 9 * sizeof(float));
    }

    resplat::PatchResult res;
    resplat::StageProfile prof;
    const bool ok = resplat::runReSplatPatchFixAB(
        cfg, str(env, jStatePath), str(env, jOutPlyPath), new_views, res, prof);
    std::ostringstream extra;
    extra << ",\"total_views\":" << res.total_views
          << ",\"carved\":" << res.carved_gaussians
          << ",\"anchors\":" << res.anchors_used;
    const std::string js = resplatProfileToJson(ok && res.ok, ok ? "" : res.error, res.total_gaussians, prof, extra.str());
    return env->NewStringUTF(js.c_str());
}

JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_auditResplatHtp(
    JNIEnv* env, jobject, jstring jModelDir, jstring jNativeLibDir, jstring jCacheDir) {
    const std::string model_dir = str(env, jModelDir);
    const std::string lib_dir = str(env, jNativeLibDir);
    const std::string cache_dir = str(env, jCacheDir);
    const std::string lib_path = lib_dir + "/libQnnHtp.so";

    const std::vector<std::string> names = {
        "rs_backbone", "rs_dinov2",
        "rs_mv_trans_0", "rs_mv_trans_1", "rs_mv_trans_2", "rs_mv_trans_3", "rs_mv_trans_4", "rs_mv_trans_5",
        "rs_unet_enc", "rs_unet_mid", "rs_unet_dec0", "rs_unet_dec1", "rs_dpt_upsampler",
        "rs_init_prep", "rs_pt_qkv0",
        "rs_pt_pre_0", "rs_pt_post_0", "rs_pt_pre_1", "rs_pt_post_1",
        "rs_pt_pre_2", "rs_pt_post_2", "rs_pt_pre_3", "rs_pt_post_3",
        "rs_pt_pre_4", "rs_pt_post_4", "rs_pt_pre_5", "rs_pt_post_5",
        "rs_upd_resnet", "rs_upd_err_pre", "rs_upd_err_post_in",
        "rs_upd_blk_0", "rs_upd_blk_1", "rs_upd_blk_2", "rs_upd_final",
    };

    std::ostringstream js;
    js << "[";
    for (size_t mi = 0; mi < names.size(); ++mi) {
        const std::string& nm = names[mi];
        const std::string path = model_dir + "/" + nm + ".tflite";
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) continue;
        const size_t sz = size_t(in.tellg());
        in.seekg(0);
        std::vector<uint8_t> bytes(sz);
        in.read(reinterpret_cast<char*>(bytes.data()), sz);

        // Run CPU reference
        TfLiteModel* m_cpu = TfLiteModelCreate(bytes.data(), bytes.size());
        auto* oc = TfLiteInterpreterOptionsCreate();
        TfLiteInterpreterOptionsSetNumThreads(oc, 6);
        TfLiteInterpreter* ic = TfLiteInterpreterCreate(m_cpu, oc);
        TfLiteInterpreterOptionsDelete(oc);
        TfLiteInterpreterAllocateTensors(ic);

        const int ni = TfLiteInterpreterGetInputTensorCount(ic);
        std::vector<std::vector<float>> inputs(ni);
        for (int i = 0; i < ni; ++i) {
            auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(ic, i));
            const size_t n = TfLiteTensorByteSize(t) / sizeof(float);
            inputs[i].resize(n);
            for (size_t k = 0; k < n; ++k) {
                // Smooth realistic values in [-0.5, 0.8] (safe for depth/rgb/features)
                inputs[i][k] = 0.1f + 0.3f * std::sin(float((k * 13 + i * 7) & 1023) * 0.01f);
            }
            TfLiteTensorCopyFromBuffer(t, inputs[i].data(), n * sizeof(float));
        }
        TfLiteInterpreterInvoke(ic);
        const int no = TfLiteInterpreterGetOutputTensorCount(ic);
        std::vector<std::vector<float>> cpu_outs(no);
        for (int i = 0; i < no; ++i) {
            const auto* t = TfLiteInterpreterGetOutputTensor(ic, i);
            cpu_outs[i].resize(TfLiteTensorByteSize(t) / sizeof(float));
            TfLiteTensorCopyToBuffer(t, cpu_outs[i].data(), cpu_outs[i].size() * sizeof(float));
        }
        TfLiteInterpreterDelete(ic);
        TfLiteModelDelete(m_cpu);

        // Run QNN HTP FP16
        TfLiteModel* m_htp = TfLiteModelCreate(bytes.data(), bytes.size());
        auto qopt = TfLiteQnnDelegateOptionsDefault();
        qopt.backend_type = kHtpBackend;
        qopt.library_path = lib_path.c_str();
        qopt.skel_library_dir = lib_dir.c_str();
        qopt.cache_dir = cache_dir.c_str();
        const std::string tok = nm + "_v2";
        qopt.model_token = tok.c_str();
        qopt.htp_options.performance_mode = kHtpBurst;
        qopt.htp_options.precision = kHtpFp16;
        qopt.htp_options.pd_session = kHtpUnsignedPd;
        qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
        qopt.htp_options.useConvHmx = true;
        qopt.htp_options.useFoldRelu = true;
        qopt.log_level = kLogLevelWarn;

        TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
        auto* oh = TfLiteInterpreterOptionsCreate();
        TfLiteInterpreterOptionsSetNumThreads(oh, 6);
        if (del) TfLiteInterpreterOptionsAddDelegate(oh, del);
        TfLiteInterpreter* ih = TfLiteInterpreterCreate(m_htp, oh);
        TfLiteInterpreterOptionsDelete(oh);
        double max_err = -1.0, mae = -1.0;
        int n_nan = 0;
        if (ih && TfLiteInterpreterAllocateTensors(ih) == kTfLiteOk) {
            for (int i = 0; i < ni; ++i) {
                auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(ih, i));
                TfLiteTensorCopyFromBuffer(t, inputs[i].data(), inputs[i].size() * sizeof(float));
            }
            if (TfLiteInterpreterInvoke(ih) == kTfLiteOk) {
                double sum_e = 0.0;
                size_t tot_n = 0;
                max_err = 0.0;
                for (int i = 0; i < no; ++i) {
                    const auto* t = TfLiteInterpreterGetOutputTensor(ih, i);
                    std::vector<float> ho(TfLiteTensorByteSize(t) / sizeof(float));
                    TfLiteTensorCopyToBuffer(t, ho.data(), ho.size() * sizeof(float));
                    for (size_t k = 0; k < ho.size(); ++k) {
                        if (!std::isfinite(ho[k])) { ++n_nan; continue; }
                        const double d = std::abs(double(ho[k]) - double(cpu_outs[i][k]));
                        if (d > max_err) max_err = d;
                        sum_e += d;
                        ++tot_n;
                    }
                }
                mae = tot_n > 0 ? (sum_e / double(tot_n)) : -1.0;
            }
        }
        if (ih) TfLiteInterpreterDelete(ih);
        if (del) TfLiteQnnDelegateDelete(del);
        TfLiteModelDelete(m_htp);

        __android_log_print(ANDROID_LOG_INFO, "ReSplat", "AUDIT %-20s max_err=%.5f mae=%.6f nan=%d",
                            nm.c_str(), max_err, mae, n_nan);
        if (mi) js << ",";
        js << "{\"name\":\"" << nm << "\",\"max_err\":" << max_err << ",\"mae\":" << mae << ",\"nan\":" << n_nan << "}";
    }
    js << "]";
    return env->NewStringUTF(js.str().c_str());
}

}  // extern "C"
