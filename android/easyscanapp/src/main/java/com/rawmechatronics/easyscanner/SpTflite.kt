package com.rawmechatronics.easyscanner

/** In-process TFLite SuperPoint pair model; the QNN delegate runs it on the NPU when available. */
object SpTflite {
    init { System.loadLibrary("sptflite") }
    external fun create(libDir: String, modelPath: String, fx: Double, fy: Double, cx: Double, cy: Double): Long
    external fun run(handle: Long, gray: ByteArray): FloatArray?
    external fun matmulInit(libDir: String, modelPath: String): Int
    external fun setFeatureCap(cap: Int)
    external fun features(handle: Long, gray: ByteArray): FloatArray?
    external fun featuresCrop(
        handle: Long,
        graySrc: ByteArray,
        srcStride: Int,
        srcW: Int,
        srcH: Int,
        cropFrac: Float,
    ): FloatArray?
    external fun detectCandidates(handle: Long, gray: ByteArray, maxCap: Int): FloatArray?
    external fun initDescOnly(handle: Long, libDir: String, modelPath: String): Int
    external fun sampleDescriptorsAt(handle: Long, gray: ByteArray?, kpsXY: FloatArray, count: Int): FloatArray?
    external fun backendName(handle: Long): String
    external fun isUnifiedRaCo(handle: Long): Boolean
    external fun close(handle: Long)
}
