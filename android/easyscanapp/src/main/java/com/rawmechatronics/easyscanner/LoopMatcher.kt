package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import java.io.File

/**
 * Loop-closure matcher: the same 100-keypoint LightGlue model the VIO tracker
 * uses, exposed for keyframe-to-keyframe loop verification. Runs on the phone's
 * CPU-only, separate from the VIO NPU engine so patch matching never blocks
 * or reinitialises VIO's matcher.
 */
object LoopMatcher {
    private const val TAG = "LoopMatcher"

    @Volatile private var ready = false

    fun init(ctx: Context): Boolean {
        if (ready) return true
        return try {
            val model = AssetCopy.ensure(ctx, "lighterglue.tflite", File(ctx.filesDir, "v3_300_lighterglue-loop.tflite"))
            val rc = NativeLib.nativeLoopLightGlueInit(ctx.applicationInfo.nativeLibraryDir, model.absolutePath)
            ready = rc == 0 && NativeLib.nativeLoopLightGlueReady()
            Log.i(TAG, "init rc=" + rc + " ready=" + ready)
            ready
        } catch (t: Throwable) {
            Log.e(TAG, "init failed", t)
            ready = false
            false
        }
    }

    fun isReady(): Boolean = ready

    /** Returns [np, a0,b0,a1,b1,...] pairs into the two keypoint arrays, or null. */
    fun match(kp0: FloatArray, desc0: FloatArray, kp1: FloatArray, desc1: FloatArray): IntArray? {
        if (!ready) return null
        return try {
            NativeLib.nativeLoopLightGlueMatch(kp0, desc0, kp1, desc1)
        } catch (t: Throwable) {
            Log.e(TAG, "match failed", t)
            null
        }
    }

    /**
     * Initializes the primary Hexagon HTP NPU LighterGlue interpreter for offline SfM matching
     * (used when live VIO is stopped during Parallax reconstruction). Returns true only when
     * QNN HTP/GPU acceleration is active; callers can fall back to [init] / [match].
     */
    fun initHtp(ctx: Context, scoreThreshold: Float = 0.16f): Boolean {
        return try {
            val libDir = ctx.applicationInfo.nativeLibraryDir ?: return false
            val model = AssetCopy.ensure(ctx, "lighterglue.tflite", File(ctx.filesDir, "v3_300_lighterglue.tflite"))
            val rc = NativeLib.nativeVioLightGlueInit(libDir, model.absolutePath)
            val ok = rc == 0 && NativeLib.nativeVioLightGlueReady()
            if (ok) {
                NativeLib.nativeVioSetLightGlueThreshold(scoreThreshold, 0.20f)
            }
            Log.i(TAG, "initHtp rc=$rc qnnReady=$ok")
            ok
        } catch (t: Throwable) {
            Log.e(TAG, "initHtp failed", t)
            false
        }
    }

    /** Matches two XFeat feature sets on the primary QNN HTP LighterGlue interpreter. */
    fun matchHtp(kp0: FloatArray, desc0: FloatArray, kp1: FloatArray, desc1: FloatArray): IntArray? {
        return try {
            NativeLib.nativeVioLightGlueMatch(kp0, desc0, kp1, desc1)
        } catch (t: Throwable) {
            Log.e(TAG, "matchHtp failed", t)
            null
        }
    }

    /** Restores SuperVINS's real-time 60 Hz tracking match threshold after offline SfM finishes. */
    fun restoreVioThreshold() {
        runCatching { NativeLib.nativeVioSetLightGlueThreshold(0.08f, 0.20f) }
    }
}
