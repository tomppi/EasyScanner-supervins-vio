// Parallax: JNI bridge for io.github.foadsf.parallax.NativeCore.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>

#include <opencv2/core/utility.hpp>

#include <string>

#include "core.hpp"
#include "live.hpp"
#include "probe.hpp"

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
//           minTriAngleDeg*1000, rollingShutterMode(0=default,1=off,2=on)]
//           Any non-positive value in slots 1..10 preserves parallax::Options defaults.
JNIEXPORT jstring JNICALL Java_com_tomppi_splatproto_NativeCore_reconstruct(
    JNIEnv* env, jobject, jdoubleArray cameras, jintArray cameraFlags, jobjectArray images, jintArray imageCams,
    jintArray imageRig, jfloatArray imageUp, jdoubleArray imageMotion, jdoubleArray imageVio,
    jintArray imageVioFlags, jstring outDir, jstring imageRoot, jintArray options, jobject progress) {
    if (!cameras || !cameraFlags || !images || !imageCams || !imageRig || !imageUp || !imageMotion || !progress) {
        return env->NewStringUTF("{\"ok\":false,\"message\":\"missing required JNI reconstruction argument\"}");
    }
    Options opt;
    if (options) {
        jint o[11] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const jsize len = std::min<jsize>(11, env->GetArrayLength(options));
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
    const int mStride = (ni > 0 && motionLen >= ni * 10) ? 10 : 6;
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
        if (vioFlags[i] > 0) {
            in.hasVio = true;
            const double* v = &vio[size_t(i) * 16];
            // row-major 4x4: rotation is the top-left 3x3, translation is column 3
            in.vioR[0] = v[0]; in.vioR[1] = v[1]; in.vioR[2] = v[2];
            in.vioR[3] = v[4]; in.vioR[4] = v[5]; in.vioR[5] = v[6];
            in.vioR[6] = v[8]; in.vioR[7] = v[9]; in.vioR[8] = v[10];
            in.vioT[0] = v[3]; in.vioT[1] = v[7]; in.vioT[2] = v[11];
        }
        rec.addImage(in);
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
    LOGI("reconstructing %d images (%d focus-K), %d cameras (feat=%d/%d win=%d ratio=%.3f reproj=%.2f tri=%.2f rs=%d dense=%d/%d/%d marker=%.0fmm)",
         ni, focusIntrCount, nc, opt.featureMaxSide, opt.maxFeatures, opt.matchWindow, opt.ratioTest,
         opt.maxReprojError, opt.minTriAngleDeg, opt.rollingShutter ? 1 : 0,
         opt.dense ? 1 : 0, opt.denseMaxSide, opt.maxDenseImages, opt.markerSizeMm);
    const Result r = rec.run(str(env, outDir), str(env, imageRoot), fn);
    LOGI("done: ok=%d registered=%d dense=%d", r.ok, r.imagesRegistered, r.densePoints);
    return env->NewStringUTF(resultToJson(r).c_str());
}

}  // extern "C"
