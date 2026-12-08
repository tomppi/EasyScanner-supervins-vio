#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "cpu_topology.h"
#include "poisson_mesher.h"

namespace {

constexpr const char* kTag = "PoissonMesher";

bool readJString(JNIEnv* env, jstring js, std::string& out) {
    out.clear();
    if (!js) return false;
    const char* utf = env->GetStringUTFChars(js, nullptr);
    if (!utf) return false;
    out.assign(utf);
    env->ReleaseStringUTFChars(js, utf);
    return !out.empty();
}

void applyExtraParams(JNIEnv* env, jfloatArray jExtra, easyscan::PoissonParams& params) {
    if (!jExtra) return;
    const jsize n = env->GetArrayLength(jExtra);
    if (n <= 0) return;
    jfloat buf[6] = {};
    const jsize copyN = std::min<jsize>(n, 6);
    env->GetFloatArrayRegion(jExtra, 0, copyN, buf);
    if (env->ExceptionCheck()) { env->ExceptionClear(); return; }
    if (copyN >= 1 && std::isfinite(buf[0]) && buf[0] > 0.0f) params.scale = buf[0];
    if (copyN >= 2 && std::isfinite(buf[1]) && buf[1] >= 0.0f) params.holeFillRatio = buf[1];
    if (copyN >= 3 && std::isfinite(buf[2]) && buf[2] >= 1.0f) params.degree = static_cast<int>(buf[2] + 0.5f);
    if (copyN >= 4 && std::isfinite(buf[3]) && buf[3] >= 0.0f) params.boundaryType = static_cast<int>(buf[3] + 0.5f);
    if (copyN >= 5 && std::isfinite(buf[4]) && buf[4] > 0.0f) params.normalRadiusScale = buf[4];
    if (copyN >= 6 && std::isfinite(buf[5]) && buf[5] >= 0.0f) params.normalSmoothPasses = static_cast<int>(buf[5] + 0.5f);
}

void writeStats5(JNIEnv* env, jfloatArray outStats5, const easyscan::PoissonResult& r) {
    if (!outStats5 || env->GetArrayLength(outStats5) < 5) return;
    jfloat buf[5] = {
        static_cast<jfloat>(r.rawTriangles),
        static_cast<jfloat>(r.triangles),
        r.densityMin,
        r.densityP75,
        r.trimThresholdUsed,
    };
    env->SetFloatArrayRegion(outStats5, 0, 5, buf);
    if (env->ExceptionCheck()) env->ExceptionClear();
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativePoissonMesher_nativeReconstructOriented(
    JNIEnv* env, jclass,
    jfloatArray jXyzNxyz,
    jbyteArray jRgb,
    jfloatArray jWeights,
    jint count,
    jint depth,
    jfloat samplesPerNode,
    jfloat pointWeight,
    jfloat trimLevel,
    jfloat islandAreaRatio,
    jstring jOutStlPath,
    jstring jOutPlyPath,
    jboolean toMillimetres,
    jfloatArray jExtraParams,
    jfloatArray jOutStats5
) {
    if (!jXyzNxyz || count < 12) return -1;
    if (env->GetArrayLength(jXyzNxyz) < count * 6) return -1;

    std::string stlPath, plyPath;
    readJString(env, jOutStlPath, stlPath);
    readJString(env, jOutPlyPath, plyPath);
    if (stlPath.empty() && plyPath.empty()) return -1;

    // Copy inputs into compact native vectors so we never hold pinned JVM array pointers across
    // multi-second C++ Screened Poisson solves (prevents GC stalls on Android ART).
    std::vector<float> xyzNxyz(static_cast<size_t>(count) * 6);
    env->GetFloatArrayRegion(jXyzNxyz, 0, count * 6, xyzNxyz.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return -1; }

    std::vector<uint8_t> rgb;
    if (jRgb && env->GetArrayLength(jRgb) >= count * 3) {
        rgb.resize(static_cast<size_t>(count) * 3);
        env->GetByteArrayRegion(jRgb, 0, count * 3, reinterpret_cast<jbyte*>(rgb.data()));
        if (env->ExceptionCheck()) { env->ExceptionClear(); rgb.clear(); }
    }

    std::vector<float> weights;
    if (jWeights && env->GetArrayLength(jWeights) >= count) {
        weights.resize(static_cast<size_t>(count));
        env->GetFloatArrayRegion(jWeights, 0, count, weights.data());
        if (env->ExceptionCheck()) { env->ExceptionClear(); weights.clear(); }
    }

    easyscan::PoissonParams params;
    params.depth = depth;
    params.samplesPerNode = samplesPerNode;
    params.pointWeight = pointWeight;
    params.trimLevel = trimLevel;
    params.islandAreaRatio = islandAreaRatio;
    params.toMillimetres = (toMillimetres == JNI_TRUE);
    params.numThreads = 4;
    applyExtraParams(env, jExtraParams, params);

    easyscan::PoissonResult result;
    // Run on a dedicated worker thread pinned to FAST_ALL (BIG + PRIME cores) so the solver runs
    // at full speed while leaving the caller's JVM thread affinity untouched.
    std::thread worker([&]() {
        const int fastCores = supervins::pinCurrentThreadToCluster(
            supervins::CpuCluster::FAST_ALL, "poisson-recon", 0
        );
        if (fastCores >= 2) {
            params.numThreads = std::clamp(fastCores, 2, 6);
        }
        result = easyscan::reconstructPoissonMeshOriented(
            xyzNxyz.data(),
            rgb.empty() ? nullptr : rgb.data(),
            weights.empty() ? nullptr : weights.data(),
            count,
            params,
            stlPath,
            plyPath
        );
    });
    worker.join();

    if (!result.errorMsg.empty()) {
        __android_log_print(
            result.triangles > 0 ? ANDROID_LOG_WARN : ANDROID_LOG_ERROR,
            kTag,
            "oriented note/error: %s",
            result.errorMsg.c_str()
        );
    }
    __android_log_print(
        ANDROID_LOG_INFO, kTag,
        "oriented pts=%d d=%d deg=%d b=%s sc=%.2f spn=%.1f pw=%.1f trim=%.2f(th=%.2f dens=[%.2f..%.2f p75=%.2f]) "
        "hf=%.3f isl=%.3f tris=%d->%d verts=%d solve=%.0fms trim=%.0fms write=%.0fms total=%.0fms",
        count, params.depth, params.degree, params.boundaryType == 1 ? "Dir" : "Neu", params.scale,
        params.samplesPerNode, params.pointWeight,
        params.trimLevel, result.trimThresholdUsed,
        result.densityMin, result.densityMax, result.densityP75,
        params.holeFillRatio, params.islandAreaRatio,
        result.rawTriangles, result.triangles, result.vertices,
        result.solveMs, result.trimMs, result.writeMs, result.totalMs
    );

    writeStats5(env, jOutStats5, result);
    return result.triangles;
}

JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativePoissonMesher_nativeReconstructFromCameraPoints(
    JNIEnv* env, jclass,
    jfloatArray jWorldXyz,
    jfloatArray jCamCenters,
    jbyteArray jRgb,
    jfloatArray jWeights,
    jint count,
    jint depth,
    jfloat samplesPerNode,
    jfloat pointWeight,
    jfloat trimLevel,
    jfloat islandAreaRatio,
    jstring jOutStlPath,
    jstring jOutPlyPath,
    jboolean toMillimetres,
    jfloatArray jExtraParams,
    jfloatArray jOutStats5
) {
    if (!jWorldXyz || !jCamCenters || count < 12) return -1;
    if (env->GetArrayLength(jWorldXyz) < count * 3 || env->GetArrayLength(jCamCenters) < count * 3) {
        return -1;
    }

    std::string stlPath, plyPath;
    readJString(env, jOutStlPath, stlPath);
    readJString(env, jOutPlyPath, plyPath);
    if (stlPath.empty() && plyPath.empty()) return -1;

    std::vector<float> worldXyz(static_cast<size_t>(count) * 3);
    env->GetFloatArrayRegion(jWorldXyz, 0, count * 3, worldXyz.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return -1; }

    std::vector<float> camCenters(static_cast<size_t>(count) * 3);
    env->GetFloatArrayRegion(jCamCenters, 0, count * 3, camCenters.data());
    if (env->ExceptionCheck()) { env->ExceptionClear(); return -1; }

    std::vector<uint8_t> rgb;
    if (jRgb && env->GetArrayLength(jRgb) >= count * 3) {
        rgb.resize(static_cast<size_t>(count) * 3);
        env->GetByteArrayRegion(jRgb, 0, count * 3, reinterpret_cast<jbyte*>(rgb.data()));
        if (env->ExceptionCheck()) { env->ExceptionClear(); rgb.clear(); }
    }

    std::vector<float> weights;
    if (jWeights && env->GetArrayLength(jWeights) >= count) {
        weights.resize(static_cast<size_t>(count));
        env->GetFloatArrayRegion(jWeights, 0, count, weights.data());
        if (env->ExceptionCheck()) { env->ExceptionClear(); weights.clear(); }
    }

    easyscan::PoissonParams params;
    params.depth = depth;
    params.samplesPerNode = samplesPerNode;
    params.pointWeight = pointWeight;
    params.trimLevel = trimLevel;
    params.islandAreaRatio = islandAreaRatio;
    params.toMillimetres = (toMillimetres == JNI_TRUE);
    params.numThreads = 4;
    applyExtraParams(env, jExtraParams, params);

    easyscan::PoissonResult result;
    std::thread worker([&]() {
        const int fastCores = supervins::pinCurrentThreadToCluster(
            supervins::CpuCluster::FAST_ALL, "poisson-cam", 0
        );
        if (fastCores >= 2) {
            params.numThreads = std::clamp(fastCores, 2, 6);
        }
        result = easyscan::reconstructPoissonMeshFromCameraPoints(
            worldXyz.data(),
            camCenters.data(),
            rgb.empty() ? nullptr : rgb.data(),
            weights.empty() ? nullptr : weights.data(),
            count,
            params,
            stlPath,
            plyPath
        );
    });
    worker.join();

    if (!result.errorMsg.empty()) {
        __android_log_print(
            result.triangles > 0 ? ANDROID_LOG_WARN : ANDROID_LOG_ERROR,
            kTag,
            "camera-posed note/error: %s",
            result.errorMsg.c_str()
        );
    }
    __android_log_print(
        ANDROID_LOG_INFO, kTag,
        "camera-posed pts=%d d=%d deg=%d b=%s sc=%.2f spn=%.1f pw=%.1f nr=%.2f ns=%d trim=%.2f(th=%.2f dens=[%.2f..%.2f p75=%.2f]) "
        "hf=%.3f isl=%.3f tris=%d->%d verts=%d norm=%.0fms solve=%.0fms trim=%.0fms write=%.0fms total=%.0fms",
        count, params.depth, params.degree, params.boundaryType == 1 ? "Dir" : "Neu", params.scale,
        params.samplesPerNode, params.pointWeight, params.normalRadiusScale, params.normalSmoothPasses,
        params.trimLevel, result.trimThresholdUsed,
        result.densityMin, result.densityMax, result.densityP75,
        params.holeFillRatio, params.islandAreaRatio,
        result.rawTriangles, result.triangles, result.vertices,
        result.normalMs, result.solveMs, result.trimMs, result.writeMs, result.totalMs
    );

    writeStats5(env, jOutStats5, result);
    return result.triangles;
}

} // extern "C"
