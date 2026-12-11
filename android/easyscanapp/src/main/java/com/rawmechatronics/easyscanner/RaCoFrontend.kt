package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import java.io.File

/**
 * Public facade over EasyScanner's warm QNN-HTP cvg/RaCo-C keypoint + 2x2 anisotropic
 * covariance detector (`raco.tflite`), shared safely across live VIO, 2-World Splat Lock,
 * and `:splatproto`'s offline Parallax SfM + BA.
 */
object RaCoFrontend {
    private const val TAG = "RaCoFrontend"
    private const val VARIANT_COV = 2

    /** Ensures RaCo-C (`raco.tflite`) is initialized on QNN HTP (reusing warm singleton if loaded). */
    fun initCov(ctx: Context): Boolean {
        if (!NativeLib.hasSuperVins) return false
        if (NativeLib.nativeRaCoVariantReady(VARIANT_COV)) return true
        val libDir = ctx.applicationInfo.nativeLibraryDir ?: return false
        val modelFile = runCatching {
            AssetCopy.ensure(ctx, "raco.tflite", File(ctx.filesDir, "v8_w8a16_raco.tflite"))
        }.getOrNull() ?: return false
        val rc = runCatching {
            NativeLib.nativeRaCoInitVariant(VARIANT_COV, libDir, modelFile.absolutePath)
        }.getOrDefault(-1)
        if (rc != 0) {
            Log.w(TAG, "RaCo-C init failed (rc=$rc)")
            return false
        }
        Log.i(TAG, "RaCo-C ready (${covBackend()})")
        return true
    }

    fun isCovReady(): Boolean = NativeLib.hasSuperVins && NativeLib.nativeRaCoVariantReady(VARIANT_COV)

    fun covBackend(): String = if (NativeLib.hasSuperVins) NativeLib.nativeRaCoVariantBackend(VARIANT_COV) else "OFF"

    /**
     * Runs RaCo-C on an RGB888 640x480 buffer.
     * Returns `[N, hasCov(0|1), x0, y0, sxx0, sxy0, syy0, ...]` or `null` if unavailable.
     */
    fun detectRgb640(rgb640: ByteArray, maxKp: Int = 400): FloatArray? {
        if (!NativeLib.hasSuperVins || rgb640.size < 640 * 480 * 3) return null
        return runCatching { NativeLib.nativeRaCoDetectRgb640(rgb640, maxKp) }.getOrNull()
    }
}
