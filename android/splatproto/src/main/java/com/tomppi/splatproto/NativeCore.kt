package com.tomppi.splatproto

import android.graphics.Bitmap
import java.nio.ByteBuffer

/** JNI facade over the C++ core in app/src/main/cpp. */
object NativeCore {
    init {
        System.loadLibrary("opencv_java4")
        runCatching { System.loadLibrary("tensorflowlite_jni") }
        runCatching { System.loadLibrary("QnnTFLiteDelegate") }
        System.loadLibrary("parallaxcore")
    }

    fun interface Progress {
        /** Return false to cancel. Called on the reconstruction thread. */
        fun onProgress(stage: String, fraction: Float): Boolean
    }

    /** Optional learned-feature frontend (RaCo-C / XFeat + LighterGlue on QNN NPU/GPU) invoked on the reconstruction thread. */
    interface NeuralFrontend {
        /** Extracts up to 400 XFeat keypoints+64D descriptors from a 640x480 grayscale byte array. */
        fun extractXFeat(gray640x480: ByteArray): FloatArray?
        /**
         * Optional RaCo-C + XFeatDesc extractor from 640x480 RGB888 + Gray8 buffers.
         * Layout: `[N, hasCov(0|1), x0, y0, ..., desc0_0..63, ..., (if hasCov) sxx0, sxy0, syy0, ...]`.
         */
        fun extractRaCo(rgb640x480: ByteArray, gray640x480: ByteArray): FloatArray? = null
        /** Matches two feature sets via LighterGlue; returns `[np, a0, b0, ...]` or null. */
        fun matchLighterGlue(kp0: FloatArray, desc0: FloatArray, kp1: FloatArray, desc1: FloatArray): IntArray?
    }

    external fun buildInfo(): String

    /** ISA extensions reported by the kernel, e.g. "arm64 neon fp16 dotprod ... (ARMv8.2+)". */
    external fun cpuFeatures(): String

    /** The GPU behind the vendor OpenCL driver, or why apps cannot reach it. */
    external fun openclSummary(): String

    external fun trackerReset()

    /** Configures on-device CasDiffMVS_MVG TFLite model directory and nativeLibraryDir for QNN HTP. */
    external fun setDiffMvsPaths(modelDir: String, nativeLibDir: String)

    external fun trackerMarkKeyframe()

    /**
     * Draws the frame into [preview] (rotated clockwise by [rotation]) and, when [track] is set,
     * runs the keyframe tracker. [out] receives
     * `[progress, sharpness, meanY, darkRatio, clipRatio, keyframe, tracked, sharp]`; [pts] receives
     * per point `x, y, anchorX, anchorY` normalised in the sensor frame (anchor = at the last keyframe). Returns the number of points.
     */
    external fun trackFrame(
        y: ByteBuffer, u: ByteBuffer, v: ByteBuffer, width: Int, height: Int,
        yStride: Int, uvStride: Int, uvPixelStride: Int,
        preview: Bitmap?, rotation: Int, track: Boolean, out: FloatArray, pts: FloatArray,
    ): Int

    external fun saveJpeg(
        y: ByteBuffer, u: ByteBuffer, v: ByteBuffer, width: Int, height: Int,
        yStride: Int, uvStride: Int, uvPixelStride: Int, path: String, quality: Int,
    ): Boolean

    /**
     * Runs the whole pipeline; blocks for minutes. Returns the report as JSON.
     *
     * [options] layout (length 6 legacy, or length 11 with all SfM knobs — non-positive values
     * preserve `parallax::Options` defaults):
     * - `[0]` dense (0/1)
     * - `[1]` featureMaxSide (px)
     * - `[2]` maxFeatures
     * - `[3]` denseMaxSide (px)
     * - `[4]` maxDenseImages
     * - `[5]` markerSizeMm
     * - `[6]` matchWindow (sequential circular neighbour count)
     * - `[7]` ratioTest * 1000 (e.g. 800 -> 0.8f)
     * - `[8]` maxReprojError * 1000 (px, e.g. 4000 -> 4.0)
     * - `[9]` minTriAngleDeg * 1000 (deg, e.g. 1500 -> 1.5)
     * - `[10]` rollingShutterMode (0 = C++ default, 1 = disabled/false, 2 = enabled/true)
     * - `[11]` featureMode (0 = Hybrid SIFT+XFeat, 1 = XFeat+LighterGlue Fast, 2 = SIFT Classic)
     */
    external fun reconstruct(
        cameras: DoubleArray, cameraFlags: IntArray,
        images: Array<String>, imageCams: IntArray, imageRig: IntArray, imageUp: FloatArray,
        /**
         * Per image (stride 6, 10, or 12 doubles):
         * `[time, rsSkew, gx, gy, gz, hasGyro, fxScale, fyScale, dCxPx, dCyPx, sharpness, pixelSmearPx]`.
         */
        imageMotion: DoubleArray,
        /** Per image: 16 doubles, VIO camera pose world -> camera (row-major), zeros if absent. */
        imageVio: DoubleArray,
        /** Per image: 1 when [imageVio] holds a real pose. */
        imageVioFlags: IntArray,
        outDir: String, imageRoot: String, options: IntArray, progress: Progress,
        neural: NeuralFrontend? = null,
    ): String

    /** Runs the on-device ReSplat-Small QNN HTP V73 benchmark on a preprocessed RSB1 bundle. */
    external fun runResplatBench(
        bundlePath: String,
        modelDir: String,
        nativeLibDir: String,
        cacheDir: String,
        outDir: String,
        numRefine: Int,
        maxViews: Int,
        numThreads: Int,
        useHtp: Boolean,
    ): String

    /** Runs feed-forward recurrent ReSplat-Small inference on V preprocessed 512x384 RGB views and exports a metric 3DGS PLY + optional RSS1 state checkpoint. */
    external fun runResplatInference(
        rgbBytes: ByteArray,
        c2ws: FloatArray,
        knorms: FloatArray,
        numViews: Int,
        modelDir: String,
        nativeLibDir: String,
        cacheDir: String,
        outPlyPath: String,
        outStatePath: String?,
        rotCode: Int,
        numRefine: Int,
        poseScale: Float,
        nearPlane: Float,
        farPlane: Float,
        numThreads: Int,
        useHtp: Boolean,
        interInvokeSleepMs: Int,
        progress: Progress?,
    ): String

    /** Reads compact RSS1 `.resplat.state` header: returns `[V, rotCode, poseScale, nearPlane, farPlane]` or null. */
    external fun readResplatStateHeader(statePath: String): FloatArray?

    /** Runs O(1) Local-Window FixAB incremental refinement on 1..8 newly captured locked views and atomically updates state & metric PLY. */
    external fun runResplatPatchFixAB(
        rgbBytes: ByteArray,
        c2ws: FloatArray,
        knorms: FloatArray,
        numNewViews: Int,
        statePath: String,
        outPlyPath: String,
        modelDir: String,
        nativeLibDir: String,
        cacheDir: String,
        numRefine: Int,
        maxAnchors: Int,
        carveMarginMm: Float,
        numThreads: Int,
        useHtp: Boolean,
        interInvokeSleepMs: Int,
        progress: Progress?,
    ): String

    /** Compares all 34 ReSplat submodels on QNN HTP FP16 vs CPU FP32 and returns per-model max_err/mae/nan JSON. */
    external fun auditResplatHtp(modelDir: String, nativeLibDir: String, cacheDir: String): String
}
