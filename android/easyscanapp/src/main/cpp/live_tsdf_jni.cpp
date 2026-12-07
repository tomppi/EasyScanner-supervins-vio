#include <GLES3/gl3.h>
#include <android/log.h>
#include <jni.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "live_tsdf.h"
#include "live_mvs.h"

using namespace livetsdf;

namespace {
constexpr const char* kTag = "LiveTsdfJNI";
constexpr size_t kDa3Pixels = static_cast<size_t>(kDa3Size) * static_cast<size_t>(kDa3Size);
constexpr size_t kMvsPixels = static_cast<size_t>(livemvs::LiveMvsEngine::kW) *
                              static_cast<size_t>(livemvs::LiveMvsEngine::kH);

std::mutex g_reg_mtx;
std::unordered_map<jlong, std::shared_ptr<NativeTsdfVolume>> g_vols;
std::unordered_map<jlong, std::shared_ptr<livemvs::LiveMvsEngine>> g_mvs;
jlong g_next_id = 1;
std::atomic<jmethodID> g_buffer_pos_mid{nullptr};

inline bool checkAndClearException(JNIEnv* env) {
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return true;
    }
    return false;
}

inline std::shared_ptr<NativeTsdfVolume> acquireVol(jlong h) {
    if (h == 0) return nullptr;
    std::lock_guard<std::mutex> lck(g_reg_mtx);
    auto it = g_vols.find(h);
    return it != g_vols.end() ? it->second : nullptr;
}

inline std::shared_ptr<livemvs::LiveMvsEngine> acquireMvs(jlong h) {
    if (h == 0) return nullptr;
    std::lock_guard<std::mutex> lck(g_reg_mtx);
    auto it = g_mvs.find(h);
    return it != g_mvs.end() ? it->second : nullptr;
}

inline bool readPose(JNIEnv* env, jdoubleArray rArr, jdoubleArray tArr, Pose& p) {
    if (!rArr || !tArr) return false;
    if (env->GetArrayLength(rArr) < 9 || env->GetArrayLength(tArr) < 3) return false;
    env->GetDoubleArrayRegion(rArr, 0, 9, p.r);
    if (checkAndClearException(env)) return false;
    env->GetDoubleArrayRegion(tArr, 0, 3, p.t);
    if (checkAndClearException(env)) return false;
    for (int i = 0; i < 9; ++i) if (!std::isfinite(p.r[i])) return false;
    for (int i = 0; i < 3; ++i) if (!std::isfinite(p.t[i])) return false;
    return true;
}

inline bool readCamera(JNIEnv* env, jdoubleArray camArr, Camera& cam) {
    if (!camArr || env->GetArrayLength(camArr) < 11) return false;
    double c[11]{};
    env->GetDoubleArrayRegion(camArr, 0, 11, c);
    if (checkAndClearException(env)) return false;
    for (int i = 0; i < 11; ++i) if (!std::isfinite(c[i])) return false;
    if (c[0] <= 0.0 || c[1] <= 0.0 || c[4] < 1.0 || c[5] < 1.0) return false;
    cam.fx = c[0]; cam.fy = c[1]; cam.cx = c[2]; cam.cy = c[3];
    cam.width = static_cast<int>(c[4]); cam.height = static_cast<int>(c[5]);
    cam.k1 = c[6]; cam.k2 = c[7]; cam.p1 = c[8]; cam.p2 = c[9]; cam.k3 = c[10];
    cam.initLimits();
    return true;
}

inline bool readJString(JNIEnv* env, jstring jstr, std::string& out) {
    if (!jstr) return false;
    const char* cstr = env->GetStringUTFChars(jstr, nullptr);
    if (!cstr) {
        checkAndClearException(env);
        return false;
    }
    out.assign(cstr);
    env->ReleaseStringUTFChars(jstr, cstr);
    return !out.empty();
}

inline bool readDirectBuffer(JNIEnv* env, jobject buf, const uint8_t*& outPtr, size_t& outRemaining) {
    if (!buf) return false;
    auto* base = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buf));
    jlong cap = env->GetDirectBufferCapacity(buf);
    if (!base || cap <= 0) return false;

    jmethodID posMid = g_buffer_pos_mid.load(std::memory_order_acquire);
    if (!posMid) {
        jclass bufCls = env->FindClass("java/nio/Buffer");
        if (bufCls) {
            posMid = env->GetMethodID(bufCls, "position", "()I");
            env->DeleteLocalRef(bufCls);
        }
        if (checkAndClearException(env) || !posMid) return false;
        g_buffer_pos_mid.store(posMid, std::memory_order_release);
    }
    jint pos = env->CallIntMethod(buf, posMid);
    if (checkAndClearException(env)) return false;
    if (pos < 0 || static_cast<jlong>(pos) > cap) return false;
    outPtr = base + pos;
    outRemaining = static_cast<size_t>(cap - pos);
    return true;
}

inline void orphanGlBuffers(GLuint vboId, GLuint iboId) {
    glBindBuffer(GL_ARRAY_BUFFER, vboId);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, iboId);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}
} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeCreate(
    JNIEnv*, jclass, jfloat voxelSizeM, jfloat truncationM, jint maxBlocks, jdouble maxDepthM
) {
    if (!std::isfinite(voxelSizeM) || voxelSizeM <= 1e-5f ||
        !std::isfinite(truncationM) || truncationM <= 1e-5f ||
        maxBlocks <= 0 || !std::isfinite(maxDepthM) || maxDepthM <= 0.05) {
        return 0;
    }
    auto vol = std::make_shared<NativeTsdfVolume>(voxelSizeM, truncationM, maxBlocks, maxDepthM);
    std::lock_guard<std::mutex> lck(g_reg_mtx);
    jlong id = g_next_id++;
    g_vols.emplace(id, std::move(vol));
    return id;
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    std::shared_ptr<NativeTsdfVolume> released;
    {
        std::lock_guard<std::mutex> lck(g_reg_mtx);
        auto it = g_vols.find(handle);
        if (it != g_vols.end()) {
            released = std::move(it->second);
            g_vols.erase(it);
        }
    }
    // Destructor runs outside g_reg_mtx once any in-flight GL/NPU call releases its shared_ptr.
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeClear(JNIEnv*, jclass, jlong handle) {
    if (auto v = acquireVol(handle)) {
        std::lock_guard<std::mutex> lck(v->mtx);
        v->clear();
    }
}

JNIEXPORT jfloat JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeEstimateNovelty(
    JNIEnv* env, jclass, jlong handle,
    jdoubleArray poseR, jdoubleArray poseT, jdoubleArray cam11,
    jfloatArray rawDepth, jdouble scale, jdouble offset, jbooleanArray validMask518
) {
    auto vol = acquireVol(handle);
    if (!vol || !rawDepth || !std::isfinite(scale) || !std::isfinite(offset)) return 1.0f;
    if (static_cast<size_t>(env->GetArrayLength(rawDepth)) < kDa3Pixels) return 1.0f;
    if (validMask518 && static_cast<size_t>(env->GetArrayLength(validMask518)) < kDa3Pixels) return 1.0f;
    Pose pose;
    Camera cam;
    if (!readPose(env, poseR, poseT, pose) || !readCamera(env, cam11, cam)) return 1.0f;
    jfloat* dPtr = env->GetFloatArrayElements(rawDepth, nullptr);
    if (!dPtr || checkAndClearException(env)) return 1.0f;
    jboolean* maskPtr = nullptr;
    if (validMask518) {
        maskPtr = env->GetBooleanArrayElements(validMask518, nullptr);
        if (!maskPtr || checkAndClearException(env)) {
            env->ReleaseFloatArrayElements(rawDepth, dPtr, JNI_ABORT);
            return 1.0f;
        }
    }
    float frac = 1.0f;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        frac = vol->estimateNoveltyFraction(
            pose, cam, dPtr, scale, offset,
            reinterpret_cast<const uint8_t*>(maskPtr));
    }
    if (maskPtr) env->ReleaseBooleanArrayElements(validMask518, maskPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(rawDepth, dPtr, JNI_ABORT);
    return frac;
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeIntegrateDepth(
    JNIEnv* env, jclass, jlong handle,
    jdoubleArray poseR, jdoubleArray poseT, jdoubleArray cam11,
    jfloatArray rawDepth, jdouble scale, jdouble offset,
    jbyteArray rgb518, jbooleanArray validMask518, jint stride, jfloat da3Weight
) {
    auto vol = acquireVol(handle);
    if (!vol || !rawDepth || !rgb518 || !std::isfinite(scale) || !std::isfinite(offset) ||
        !std::isfinite(da3Weight) || da3Weight <= 0.0f) return;
    if (static_cast<size_t>(env->GetArrayLength(rawDepth)) < kDa3Pixels) return;
    if (static_cast<size_t>(env->GetArrayLength(rgb518)) < kDa3Pixels * 3) return;
    if (validMask518 && static_cast<size_t>(env->GetArrayLength(validMask518)) < kDa3Pixels) return;
    Pose pose;
    Camera cam;
    if (!readPose(env, poseR, poseT, pose) || !readCamera(env, cam11, cam)) return;
    jfloat* dPtr = env->GetFloatArrayElements(rawDepth, nullptr);
    if (!dPtr || checkAndClearException(env)) return;
    jbyte* rgbPtr = env->GetByteArrayElements(rgb518, nullptr);
    if (!rgbPtr || checkAndClearException(env)) {
        env->ReleaseFloatArrayElements(rawDepth, dPtr, JNI_ABORT);
        return;
    }
    jboolean* maskPtr = nullptr;
    if (validMask518) {
        maskPtr = env->GetBooleanArrayElements(validMask518, nullptr);
        if (!maskPtr || checkAndClearException(env)) {
            env->ReleaseByteArrayElements(rgb518, rgbPtr, JNI_ABORT);
            env->ReleaseFloatArrayElements(rawDepth, dPtr, JNI_ABORT);
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        vol->integrateDepthMap(
            pose, cam, dPtr, scale, offset,
            reinterpret_cast<const uint8_t*>(rgbPtr),
            reinterpret_cast<const uint8_t*>(maskPtr),
            stride, da3Weight);
    }
    if (maskPtr) env->ReleaseBooleanArrayElements(validMask518, maskPtr, JNI_ABORT);
    env->ReleaseByteArrayElements(rgb518, rgbPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(rawDepth, dPtr, JNI_ABORT);
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeIntegrateMetricDepth(
    JNIEnv* env, jclass, jlong handle,
    jdoubleArray poseR, jdoubleArray poseT,
    jdouble fx, jdouble fy, jdouble cx, jdouble cy, jint w, jint h,
    jfloatArray depthM, jbyteArray rgb, jbooleanArray validMask, jint stride, jfloat baseWeight
) {
    auto vol = acquireVol(handle);
    if (!vol || !depthM || w <= 0 || h <= 0 ||
        !std::isfinite(fx) || !std::isfinite(fy) || fx <= 0.0 || fy <= 0.0 ||
        !std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(baseWeight) || baseWeight <= 0.0f) {
        return 0;
    }
    const size_t nPx = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (nPx == 0 || nPx > 64ULL * 1024ULL * 1024ULL) return 0;
    if (static_cast<size_t>(env->GetArrayLength(depthM)) < nPx) return 0;
    const bool useRgb = (rgb != nullptr) && (static_cast<size_t>(env->GetArrayLength(rgb)) >= nPx * 3);
    const bool useMask = (validMask != nullptr) && (static_cast<size_t>(env->GetArrayLength(validMask)) >= nPx);
    if ((validMask != nullptr) && !useMask) return 0;
    Pose pose;
    if (!readPose(env, poseR, poseT, pose)) return 0;
    Camera cam;
    cam.fx = fx; cam.fy = fy; cam.cx = cx; cam.cy = cy;
    cam.width = w; cam.height = h;
    cam.initLimits();
    jfloat* dPtr = env->GetFloatArrayElements(depthM, nullptr);
    if (!dPtr || checkAndClearException(env)) return 0;
    jbyte* rgbPtr = nullptr;
    if (useRgb) {
        rgbPtr = env->GetByteArrayElements(rgb, nullptr);
        if (!rgbPtr || checkAndClearException(env)) {
            env->ReleaseFloatArrayElements(depthM, dPtr, JNI_ABORT);
            return 0;
        }
    }
    jboolean* maskPtr = nullptr;
    if (useMask) {
        maskPtr = env->GetBooleanArrayElements(validMask, nullptr);
        if (!maskPtr || checkAndClearException(env)) {
            if (rgbPtr) env->ReleaseByteArrayElements(rgb, rgbPtr, JNI_ABORT);
            env->ReleaseFloatArrayElements(depthM, dPtr, JNI_ABORT);
            return 0;
        }
    }
    int validPx = 0;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        validPx = vol->integrateMetricDepth(
            pose, cam, dPtr, nullptr,
            reinterpret_cast<const uint8_t*>(rgbPtr),
            w, h, baseWeight,
            reinterpret_cast<const uint8_t*>(maskPtr),
            stride);
    }
    if (maskPtr) env->ReleaseBooleanArrayElements(validMask, maskPtr, JNI_ABORT);
    if (rgbPtr) env->ReleaseByteArrayElements(rgb, rgbPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(depthM, dPtr, JNI_ABORT);
    return validPx;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeIntegrateLaser(
    JNIEnv* env, jclass, jlong handle,
    jdoubleArray poseR, jdoubleArray poseT, jfloatArray laserCamM, jfloat laserWeight
) {
    auto vol = acquireVol(handle);
    if (!vol || !laserCamM || !std::isfinite(laserWeight) || laserWeight <= 0.0f) return 0;
    jsize len = env->GetArrayLength(laserCamM);
    if (len < 3) return 0;
    Pose pose;
    if (!readPose(env, poseR, poseT, pose)) return 0;
    jfloat* ptr = env->GetFloatArrayElements(laserCamM, nullptr);
    if (!ptr || checkAndClearException(env)) return 0;
    int count = 0;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        count = vol->integrateLaserFrame(pose, ptr, len / 3, laserWeight);
    }
    env->ReleaseFloatArrayElements(laserCamM, ptr, JNI_ABORT);
    return count;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeIntegrateLaserColored(
    JNIEnv* env, jclass, jlong handle,
    jdoubleArray poseR, jdoubleArray poseT, jfloatArray laserCamM, jbyteArray rgb, jfloat laserWeight
) {
    auto vol = acquireVol(handle);
    if (!vol || !laserCamM || !std::isfinite(laserWeight) || laserWeight <= 0.0f) return 0;
    jsize len = env->GetArrayLength(laserCamM);
    if (len < 3) return 0;
    const size_t numPoints = static_cast<size_t>(len) / 3;
    Pose pose;
    if (!readPose(env, poseR, poseT, pose)) return 0;
    jfloat* ptr = env->GetFloatArrayElements(laserCamM, nullptr);
    if (!ptr || checkAndClearException(env)) return 0;
    jbyte* rgbPtr = nullptr;
    if (rgb && static_cast<size_t>(env->GetArrayLength(rgb)) >= numPoints * 3) {
        rgbPtr = env->GetByteArrayElements(rgb, nullptr);
        if (!rgbPtr || checkAndClearException(env)) {
            env->ReleaseFloatArrayElements(laserCamM, ptr, JNI_ABORT);
            return 0;
        }
    }
    int count = 0;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        count = vol->integrateLaserFrame(
            pose, ptr, static_cast<int>(numPoints), laserWeight, reinterpret_cast<const uint8_t*>(rgbPtr)
        );
    }
    if (rgbPtr) env->ReleaseByteArrayElements(rgb, rgbPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(laserCamM, ptr, JNI_ABORT);
    return count;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeIntegrateLaserWeighted(
    JNIEnv* env, jclass, jlong handle,
    jdoubleArray poseR, jdoubleArray poseT, jfloatArray laserCamM,
    jbyteArray rgb, jfloatArray pointWeights, jfloat laserWeight
) {
    auto vol = acquireVol(handle);
    if (!vol || !laserCamM || !std::isfinite(laserWeight) || laserWeight <= 0.0f) return 0;
    jsize len = env->GetArrayLength(laserCamM);
    if (len < 3) return 0;
    const size_t numPoints = static_cast<size_t>(len) / 3;
    Pose pose;
    if (!readPose(env, poseR, poseT, pose)) return 0;
    jfloat* ptr = env->GetFloatArrayElements(laserCamM, nullptr);
    if (!ptr || checkAndClearException(env)) return 0;
    jbyte* rgbPtr = nullptr;
    if (rgb && static_cast<size_t>(env->GetArrayLength(rgb)) >= numPoints * 3) {
        rgbPtr = env->GetByteArrayElements(rgb, nullptr);
        if (!rgbPtr || checkAndClearException(env)) {
            env->ReleaseFloatArrayElements(laserCamM, ptr, JNI_ABORT);
            return 0;
        }
    }
    jfloat* wPtr = nullptr;
    if (pointWeights && static_cast<size_t>(env->GetArrayLength(pointWeights)) >= numPoints) {
        wPtr = env->GetFloatArrayElements(pointWeights, nullptr);
        if (!wPtr || checkAndClearException(env)) {
            if (rgbPtr) env->ReleaseByteArrayElements(rgb, rgbPtr, JNI_ABORT);
            env->ReleaseFloatArrayElements(laserCamM, ptr, JNI_ABORT);
            return 0;
        }
    }
    int count = 0;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        count = vol->integrateLaserFrame(
            pose, ptr, static_cast<int>(numPoints), laserWeight, reinterpret_cast<const uint8_t*>(rgbPtr), wPtr
        );
    }
    if (wPtr) env->ReleaseFloatArrayElements(pointWeights, wPtr, JNI_ABORT);
    if (rgbPtr) env->ReleaseByteArrayElements(rgb, rgbPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(laserCamM, ptr, JNI_ABORT);
    return count;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeIntegrateOrientedPoints(
    JNIEnv* env, jclass, jlong handle,
    jfloatArray xyzNxyz, jbyteArray rgb, jint numPoints, jfloat pointWeight
) {
    auto vol = acquireVol(handle);
    if (!vol || !xyzNxyz || numPoints <= 0 || !std::isfinite(pointWeight) || pointWeight <= 0.0f) return 0;
    const size_t n = static_cast<size_t>(numPoints);
    const size_t flen = static_cast<size_t>(env->GetArrayLength(xyzNxyz));
    if (n > flen / 6) return 0;
    jfloat* ptr = env->GetFloatArrayElements(xyzNxyz, nullptr);
    if (!ptr || checkAndClearException(env)) return 0;
    jbyte* rgbPtr = nullptr;
    if (rgb && static_cast<size_t>(env->GetArrayLength(rgb)) >= n * 3) {
        rgbPtr = env->GetByteArrayElements(rgb, nullptr);
        if (!rgbPtr || checkAndClearException(env)) {
            env->ReleaseFloatArrayElements(xyzNxyz, ptr, JNI_ABORT);
            return 0;
        }
    }
    int count = 0;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        count = vol->integrateOrientedPointCloud(
            ptr, reinterpret_cast<const uint8_t*>(rgbPtr), numPoints, pointWeight);
    }
    if (rgbPtr) env->ReleaseByteArrayElements(rgb, rgbPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(xyzNxyz, ptr, JNI_ABORT);
    return count;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeWriteMeshStl(
    JNIEnv* env, jclass, jlong handle, jstring path, jboolean toMillimetres
) {
    auto vol = acquireVol(handle);
    std::string spath;
    if (!vol || !readJString(env, path, spath)) return -1;
    std::lock_guard<std::mutex> lck(vol->mtx);
    return vol->writeMeshStl(spath, toMillimetres == JNI_TRUE);
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeWriteMeshStlDualContouring(
    JNIEnv* env, jclass, jlong handle, jstring path, jboolean toMillimetres
) {
    auto vol = acquireVol(handle);
    std::string spath;
    if (!vol || !readJString(env, path, spath)) return -1;
    std::lock_guard<std::mutex> lck(vol->mtx);
    return vol->writeMeshStlDualContouring(spath, toMillimetres == JNI_TRUE);
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeWriteMeshPlyDualContouring(
    JNIEnv* env, jclass, jlong handle, jstring path, jboolean toMillimetres
) {
    auto vol = acquireVol(handle);
    std::string spath;
    if (!vol || !readJString(env, path, spath)) return -1;
    std::lock_guard<std::mutex> lck(vol->mtx);
    return vol->writeMeshPlyDualContouring(spath, toMillimetres == JNI_TRUE);
}

JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeUploadToGpu(
    JNIEnv* env, jclass, jlong handle, jint vboId, jint iboId,
    jintArray outStats6, jfloatArray outBounds6
) {
    auto vol = acquireVol(handle);
    if (!vol || vboId <= 0 || iboId <= 0) return JNI_FALSE;
    std::lock_guard<std::mutex> lck(vol->mtx);
    const ExtractedMesh& m = vol->extractMesh();
    const GLsizeiptr vBytes = static_cast<GLsizeiptr>(m.verts.size() * sizeof(GpuVertex));
    const GLsizeiptr iBytes = static_cast<GLsizeiptr>(m.indices.size() * sizeof(uint32_t));
    const GLuint vbo = static_cast<GLuint>(vboId);
    const GLuint ibo = static_cast<GLuint>(iboId);
    // Drain stale GL errors before uploading so error checks reflect this upload only (P1-54).
    while (glGetError() != GL_NO_ERROR) {}
    if (vBytes > 0 && iBytes > 0) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, vBytes, m.verts.data(), GL_DYNAMIC_DRAW);
        GLenum err1 = glGetError();
        if (err1 != GL_NO_ERROR) {
            orphanGlBuffers(vbo, ibo);
            while (glGetError() != GL_NO_ERROR) {}
            __android_log_print(
                ANDROID_LOG_ERROR, kTag,
                "GPU error 0x%x uploading VBO (%ld bytes); orphaned VBO+IBO",
                static_cast<unsigned>(err1), static_cast<long>(vBytes));
            return JNI_FALSE;
        }
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, iBytes, m.indices.data(), GL_DYNAMIC_DRAW);
        GLenum err2 = glGetError();
        if (err2 != GL_NO_ERROR) {
            orphanGlBuffers(vbo, ibo);
            while (glGetError() != GL_NO_ERROR) {}
            __android_log_print(
                ANDROID_LOG_ERROR, kTag,
                "GPU error 0x%x uploading IBO (%ld bytes); orphaned VBO+IBO",
                static_cast<unsigned>(err2), static_cast<long>(iBytes));
            return JNI_FALSE;
        }
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    } else {
        orphanGlBuffers(vbo, ibo);
        while (glGetError() != GL_NO_ERROR) {}
    }
    if (outStats6 && env->GetArrayLength(outStats6) >= 6) {
        jint st[6] = {
            static_cast<jint>(m.indices.size()),
            static_cast<jint>(m.verts.size()),
            m.activeBlocks,
            m.laserBlocks,
            m.laserCells,
            m.totalLaserHits,
        };
        env->SetIntArrayRegion(outStats6, 0, 6, st);
        checkAndClearException(env);
    }
    if (outBounds6 && env->GetArrayLength(outBounds6) >= 6) {
        jfloat bd[6] = {
            m.boundsMin[0], m.boundsMin[1], m.boundsMin[2],
            m.boundsMax[0], m.boundsMax[1], m.boundsMax[2],
        };
        env->SetFloatArrayRegion(outBounds6, 0, 6, bd);
        checkAndClearException(env);
    }
    return JNI_TRUE;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativePrepareMesh(JNIEnv*, jclass, jlong handle) {
    auto vol = acquireVol(handle);
    if (!vol) return 0;
    std::lock_guard<std::mutex> lck(vol->mtx);
    return static_cast<jint>(vol->extractMesh().indices.size() / 3);
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeSampleSurface(
    JNIEnv* env, jclass, jlong handle, jint maxPoints, jfloatArray outPos, jfloatArray outNorm
) {
    auto vol = acquireVol(handle);
    if (!vol || !outPos || !outNorm || maxPoints <= 0) return 0;
    int cap = std::min(static_cast<int>(maxPoints),
                       std::min(env->GetArrayLength(outPos) / 3, env->GetArrayLength(outNorm) / 3));
    if (cap <= 0) return 0;
    jfloat* pPtr = env->GetFloatArrayElements(outPos, nullptr);
    if (!pPtr || checkAndClearException(env)) return 0;
    jfloat* nPtr = env->GetFloatArrayElements(outNorm, nullptr);
    if (!nPtr || checkAndClearException(env)) {
        env->ReleaseFloatArrayElements(outPos, pPtr, JNI_ABORT);
        return 0;
    }
    int written = 0;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        written = vol->sampleSurface(cap, pPtr, nPtr);
    }
    env->ReleaseFloatArrayElements(outPos, pPtr, 0);
    env->ReleaseFloatArrayElements(outNorm, nPtr, 0);
    return written;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeWriteMeshPly(
    JNIEnv* env, jclass, jlong handle, jstring pathStr, jboolean toMillimetres
) {
    auto vol = acquireVol(handle);
    std::string path;
    if (!vol || !readJString(env, pathStr, path)) return -1;
    std::lock_guard<std::mutex> lck(vol->mtx);
    return vol->writeMeshPly(path, toMillimetres == JNI_TRUE);
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeGetStats(
    JNIEnv* env, jclass, jlong handle, jintArray outStats5
) {
    auto vol = acquireVol(handle);
    if (!vol || !outStats5 || env->GetArrayLength(outStats5) < 5) return;
    VolumeStats s;
    {
        std::lock_guard<std::mutex> lck(vol->mtx);
        s = vol->stats();
    }
    jint out[5] = { s.activeBlocks, s.laserBlocks, s.totalLaserHits, s.integratedPatches, s.lastDirtyRebuilt };
    env->SetIntArrayRegion(outStats5, 0, 5, out);
    checkAndClearException(env);
}

JNIEXPORT jfloat JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeRaycastCenterDepthM(
    JNIEnv* env, jclass, jlong handle, jdoubleArray poseR, jdoubleArray poseT
) {
    auto vol = acquireVol(handle);
    if (!vol) return -1.0f;
    Pose pose;
    if (!readPose(env, poseR, poseT, pose)) return -1.0f;
    std::lock_guard<std::mutex> lck(vol->mtx);
    return vol->raycastCenterDepthM(pose);
}

// ---------------- Coarse Plane-Sweep Multi-View Stereo (LiveMvsEngine) ----------------

JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeMvsCreate(JNIEnv*, jclass) {
    auto eng = std::make_shared<livemvs::LiveMvsEngine>();
    std::lock_guard<std::mutex> lck(g_reg_mtx);
    jlong id = g_next_id++;
    g_mvs.emplace(id, std::move(eng));
    return id;
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeMvsDestroy(JNIEnv*, jclass, jlong mvsHandle) {
    std::shared_ptr<livemvs::LiveMvsEngine> released;
    {
        std::lock_guard<std::mutex> lck(g_reg_mtx);
        auto it = g_mvs.find(mvsHandle);
        if (it != g_mvs.end()) {
            released = std::move(it->second);
            g_mvs.erase(it);
        }
    }
    // Destroy keyframes outside global g_reg_mtx (P3-21).
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeMvsReset(JNIEnv*, jclass, jlong mvsHandle) {
    auto eng = acquireMvs(mvsHandle);
    if (eng) eng->reset();
}

JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeMvsShouldAccept(
    JNIEnv* env, jclass, jlong mvsHandle,
    jdoubleArray poseR, jdoubleArray poseT, jdouble minTransM, jdouble minRotDeg
) {
    auto eng = acquireMvs(mvsHandle);
    if (!eng || !std::isfinite(minTransM) || !std::isfinite(minRotDeg)) return JNI_FALSE;
    Pose pose;
    if (!readPose(env, poseR, poseT, pose)) return JNI_FALSE;
    return eng->shouldAcceptKeyframe(pose, minTransM, minRotDeg) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeMvsDownscaleYuv(
    JNIEnv* env, jclass,
    jobject yBuf, jint yStride,
    jobject uBuf, jobject vBuf, jint uvStride, jint uvPixStride,
    jint srcW, jint srcH,
    jbyteArray outGray, jbyteArray outRgb
) {
    if (!yBuf || !uBuf || !vBuf || !outGray || !outRgb) return;
    if (srcW <= 0 || srcH <= 0 || yStride < srcW || uvStride <= 0 || uvPixStride < 1) return;
    if (static_cast<size_t>(env->GetArrayLength(outGray)) < kMvsPixels ||
        static_cast<size_t>(env->GetArrayLength(outRgb)) < kMvsPixels * 3) return;

    const uint8_t* yPtr = nullptr;
    const uint8_t* uPtr = nullptr;
    const uint8_t* vPtr = nullptr;
    size_t yRem = 0, uRem = 0, vRem = 0;
    if (!readDirectBuffer(env, yBuf, yPtr, yRem) ||
        !readDirectBuffer(env, uBuf, uPtr, uRem) ||
        !readDirectBuffer(env, vBuf, vPtr, vRem)) {
        return;
    }

    const size_t yNeed = static_cast<size_t>(srcH - 1) * static_cast<size_t>(yStride) + static_cast<size_t>(srcW);
    const size_t cw = std::max<size_t>(1, static_cast<size_t>(srcW) / 2);
    const size_t ch = std::max<size_t>(1, static_cast<size_t>(srcH) / 2);
    const size_t uvNeed = (ch - 1) * static_cast<size_t>(uvStride) +
                          (cw - 1) * static_cast<size_t>(uvPixStride) + 1;
    if (yRem < yNeed || uRem < uvNeed || vRem < uvNeed) return;

    jbyte* gPtr = env->GetByteArrayElements(outGray, nullptr);
    if (!gPtr || checkAndClearException(env)) return;
    jbyte* rgbPtr = env->GetByteArrayElements(outRgb, nullptr);
    if (!rgbPtr || checkAndClearException(env)) {
        env->ReleaseByteArrayElements(outGray, gPtr, JNI_ABORT);
        return;
    }
    livemvs::LiveMvsEngine::downscaleYuvTo160x120(
        yPtr, yStride, uPtr, vPtr, uvStride, uvPixStride, srcW, srcH,
        reinterpret_cast<uint8_t*>(gPtr), reinterpret_cast<uint8_t*>(rgbPtr));
    env->ReleaseByteArrayElements(outGray, gPtr, 0);
    env->ReleaseByteArrayElements(outRgb, rgbPtr, 0);
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLiveTsdf_nativeMvsPushAndFuse(
    JNIEnv* env, jclass,
    jlong mvsHandle, jlong tsdfHandle,
    jbyteArray gray160x120, jbyteArray rgb160x120,
    jdoubleArray poseR, jdoubleArray poseT, jdoubleArray cam11,
    jdouble focusDepthM, jintArray outStats4
) {
    auto eng = acquireMvs(mvsHandle);
    auto vol = acquireVol(tsdfHandle);
    if (!eng || !gray160x120 || !rgb160x120 || !std::isfinite(focusDepthM)) return;
    if (static_cast<size_t>(env->GetArrayLength(gray160x120)) < kMvsPixels ||
        static_cast<size_t>(env->GetArrayLength(rgb160x120)) < kMvsPixels * 3) return;
    Pose pose;
    Camera cam;
    if (!readPose(env, poseR, poseT, pose) || !readCamera(env, cam11, cam)) return;
    jbyte* gPtr = env->GetByteArrayElements(gray160x120, nullptr);
    if (!gPtr || checkAndClearException(env)) return;
    jbyte* rgbPtr = env->GetByteArrayElements(rgb160x120, nullptr);
    if (!rgbPtr || checkAndClearException(env)) {
        env->ReleaseByteArrayElements(gray160x120, gPtr, JNI_ABORT);
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Plane-sweep runs completely outside vol->mtx; pushKeyframeAndFuse locks vol->mtx only during TSDF fusion.
    livemvs::MvsStats st = eng->pushKeyframeAndFuse(
        reinterpret_cast<const uint8_t*>(gPtr),
        reinterpret_cast<const uint8_t*>(rgbPtr),
        pose, cam, focusDepthM, vol ? vol.get() : nullptr);
    auto t1 = std::chrono::steady_clock::now();
    st.elapsedMs = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    env->ReleaseByteArrayElements(gray160x120, gPtr, JNI_ABORT);
    env->ReleaseByteArrayElements(rgb160x120, rgbPtr, JNI_ABORT);

    if (outStats4 && env->GetArrayLength(outStats4) >= 4) {
        jint out[4] = { st.keyframeCount, st.validPixels, st.elapsedMs, st.usedNeighbors };
        env->SetIntArrayRegion(outStats4, 0, 4, out);
        checkAndClearException(env);
    }
}

} // extern "C"
