package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import java.io.File

/**
 * Single shared LighterGlue matcher backed by the ONE primary Hexagon QNN-HTP W8A16 interpreter
 * (~6.7 ms/pair on Snapdragon HTP, automatic FP32 fallback on non-HTP devices).
 * Shared cleanly across live VIO, loop closure, Pre-Scan/Global BA, PatchMap, 2-World SplatLock,
 * and offline Parallax SfM — never allocates a second CPU interpreter.
 */
object LoopMatcher {
    private const val TAG = "LoopMatcher"

    @Volatile private var ready = false
    @Volatile var activeModelTag: String = "LighterGlue QNN-HTP"
        private set

    /**
     * Ensures the single primary LighterGlue NPU interpreter is initialized (W8A16 HTP preferred,
     * FP32 fallback on non-HTP devices). Returns immediately if VIO already initialized it.
     */
    fun init(ctx: Context): Boolean {
        if (NativeLib.hasSuperVins && NativeLib.nativeVioLightGlueReady()) {
            ready = true
            return true
        }
        return try {
            val libDir = ctx.applicationInfo.nativeLibraryDir ?: return false
            var ok = false
            var rc = -1
            try {
                runCatching { File(ctx.filesDir, "v4_w8a16_400_lighterglue.tflite").delete() }
                runCatching { File(ctx.filesDir, "t2_w8a8_200_lighterglue.tflite").delete() }
                val lgT2 = AssetCopy.ensure(
                    ctx,
                    "lighterglue_tier2_fp16.tflite",
                    File(ctx.filesDir, "t2_fp16_200_lighterglue.tflite"),
                )
                rc = NativeLib.nativeVioLightGlueInit(libDir, lgT2.absolutePath)
                ok = rc == 0 && NativeLib.nativeVioLightGlueReady()
                if (ok) {
                    activeModelTag = "LighterGlue Tier2 FP16 QNN-HTP"
                    NativeLib.nativeVioSetLightGlueThreshold(0.08f, 0.12f)
                }
            } catch (e: Exception) {
                Log.w(TAG, "LighterGlue Tier2 FP16 init failed; falling back to legacy W8A16", e)
            }
            if (!ok) {
                try {
                    val lgQ = AssetCopy.ensure(
                        ctx,
                        "lighterglue_w8a16.tflite",
                        File(ctx.filesDir, "v4_w8a16_200_lighterglue.tflite"),
                    )
                    rc = NativeLib.nativeVioLightGlueInit(libDir, lgQ.absolutePath)
                    ok = rc == 0 && NativeLib.nativeVioLightGlueReady()
                    if (ok) activeModelTag = "LighterGlue W8A16 QNN-HTP"
                } catch (e: Exception) {
                    Log.w(TAG, "LighterGlue W8A16 init failed; falling back to FP32", e)
                }
            }
            if (!ok) {
                runCatching { File(ctx.filesDir, "v3_300_lighterglue.tflite").delete() }
                val model = AssetCopy.ensure(ctx, "lighterglue.tflite", File(ctx.filesDir, "v3_200_lighterglue.tflite"))
                rc = NativeLib.nativeVioLightGlueInit(libDir, model.absolutePath)
                ok = rc == 0 && NativeLib.nativeVioLightGlueReady()
                if (ok) activeModelTag = "LighterGlue FP32"
            }
            ready = ok
            Log.i(TAG, "init (single NPU LighterGlue) rc=$rc ready=$ok")
            ok
        } catch (t: Throwable) {
            Log.e(TAG, "init failed", t)
            ready = false
            false
        }
    }

    fun isReady(): Boolean = ready || (NativeLib.hasSuperVins && NativeLib.nativeVioLightGlueReady())

    /** Matches on the single primary LighterGlue using the loop score threshold (does not alter VIO stats). */
    fun match(kp0: FloatArray, desc0: FloatArray, kp1: FloatArray, desc1: FloatArray): IntArray? {
        if (!isReady()) return null
        return try {
            NativeLib.nativeLoopLightGlueMatch(kp0, desc0, kp1, desc1)
        } catch (t: Throwable) {
            Log.e(TAG, "match failed", t)
            null
        }
    }

    /**
     * Ensures the single primary Hexagon HTP W8A16 LighterGlue interpreter is ready for offline
     * SfM matching (Parallax reconstruction) and sets the matching score threshold.
     */
    fun initHtp(ctx: Context, scoreThreshold: Float = 0.12f): Boolean {
        val ok = init(ctx)
        if (ok) {
            NativeLib.nativeVioSetLightGlueThreshold(scoreThreshold, 0.12f)
        }
        Log.i(TAG, "initHtp ready=$ok")
        return ok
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
        runCatching { NativeLib.nativeVioSetLightGlueThreshold(0.08f, 0.12f) }
    }
}
