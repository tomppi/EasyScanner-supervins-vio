package com.tomppi.splatproto

import android.content.Context
import android.util.Log
import com.rawmechatronics.easyscanner.AssetCopy
import com.rawmechatronics.easyscanner.LoopMatcher
import com.rawmechatronics.easyscanner.RaCoFrontend
import com.rawmechatronics.easyscanner.SpTflite
import java.io.Closeable
import java.io.File

/**
 * Hardware-accelerated learned feature & matcher frontend for Parallax SfM, reusing
 * EasyScanner's packaged QNN Hexagon HTP NPU models:
 *   - Primary: `raco.tflite` (RaCo-C sub-pixel detector + 2x2 anisotropic covariance) +
 *     `xfeat_desc.tflite` (64-D descriptors) + `lighterglue.tflite`
 *   - Fallback: raw `xfeat.tflite` + `lighterglue.tflite` (or RootSIFT if NPU/TFLite unavailable).
 *
 * Always called synchronously from Parallax's reconstruction thread (never concurrently from
 * OpenCV worker threads) and closed deterministically when reconstruction finishes.
 */
class NeuralFeatureBridge private constructor(
    private var xfeatHandle: Long,
    private val useRaCoCov: Boolean,
    private val useHtpDesc: Boolean,
    private val useHtpLighterGlue: Boolean,
    private val useLoopLighterGlue: Boolean,
) : NativeCore.NeuralFrontend, Closeable {

    val backendSummary: String
        get() {
            val det = if (useRaCoCov) {
                val descTag = if (useHtpDesc) "XFeatDesc(HTP)" else "XFeatDesc"
                "RaCo-C(${RaCoFrontend.covBackend()})+$descTag"
            } else {
                "XFeat(NPU)"
            }
            val lg = if (useHtpLighterGlue) "LighterGlue(HTP-NPU)" else "LighterGlue(GPU/CPU)"
            return "$det+$lg"
        }

    override fun extractRaCo(rgb640x480: ByteArray, gray640x480: ByteArray): FloatArray? {
        if (!useRaCoCov) return null
        val h = xfeatHandle
        if (h in -4L..0L || rgb640x480.size < 640 * 480 * 3 || gray640x480.size != 640 * 480) return null
        return try {
            val raco = RaCoFrontend.detectRgb640(rgb640x480, XFEAT_MAX_KP) ?: return null
            if (raco.size < 2) return null
            val n = raco[0].toInt()
            if (n <= 0 || raco.size < 2 + n * 5) return null
            val hasCov = raco[1] > 0.5f

            val kpsXY = FloatArray(n * 2)
            for (i in 0 until n) {
                val base = 2 + i * 5
                kpsXY[i * 2] = raco[base]
                kpsXY[i * 2 + 1] = raco[base + 1]
            }

            val desc64 = SpTflite.sampleDescriptorsAt(h, gray640x480, kpsXY, n) ?: return null
            if (desc64.size < n * 64) return null

            val total = 2 + n * 2 + n * 64 + if (hasCov) n * 3 else 0
            val out = FloatArray(total)
            out[0] = n.toFloat()
            out[1] = if (hasCov) 1.0f else 0.0f
            System.arraycopy(kpsXY, 0, out, 2, n * 2)
            System.arraycopy(desc64, 0, out, 2 + n * 2, n * 64)
            if (hasCov) {
                val covOff = 2 + n * 66
                for (i in 0 until n) {
                    val srcBase = 2 + i * 5 + 2
                    val dstBase = covOff + i * 3
                    out[dstBase] = raco[srcBase]
                    out[dstBase + 1] = raco[srcBase + 1]
                    out[dstBase + 2] = raco[srcBase + 2]
                }
            }
            out
        } catch (t: Throwable) {
            Log.w(TAG, "RaCo-C + XFeatDesc extraction failed; falling back to XFeat", t)
            null
        }
    }

    override fun extractXFeat(gray640x480: ByteArray): FloatArray? {
        val h = xfeatHandle
        if (h in -4L..0L || gray640x480.size != 640 * 480) return null
        return try {
            SpTflite.features(h, gray640x480)
        } catch (t: Throwable) {
            Log.w(TAG, "XFeat extraction failed", t)
            null
        }
    }

    override fun matchLighterGlue(
        kp0: FloatArray,
        desc0: FloatArray,
        kp1: FloatArray,
        desc1: FloatArray,
    ): IntArray? {
        if (kp0.size < 2 || kp1.size < 2) return null
        return try {
            when {
                useHtpLighterGlue -> LoopMatcher.matchHtp(kp0, desc0, kp1, desc1)
                useLoopLighterGlue -> LoopMatcher.match(kp0, desc0, kp1, desc1)
                else -> null
            }
        } catch (t: Throwable) {
            Log.w(TAG, "LighterGlue match failed", t)
            null
        }
    }

    override fun close() {
        val h = xfeatHandle
        xfeatHandle = 0L
        if (h !in -4L..0L) {
            runCatching { SpTflite.close(h) }
        }
        if (useHtpLighterGlue) {
            // Restore SuperVINS real-time 60 Hz tracking thresholds.
            LoopMatcher.restoreVioThreshold()
        }
        runCatching { SpTflite.setFeatureCap(400) }
        // Keep the global RaCo-C HTP singleton warm across activities (shared with VIO & 2-World).
    }

    companion object {
        private const val TAG = "ParallaxNeural"
        private const val XFEAT_MAX_KP = 400
        private const val SFM_LG_SCORE_THRESH = 0.16f

        /**
         * Opens RaCo-C + XFeatDesc + LighterGlue interpreters using packaged assets.
         * Falls back gracefully to XFeat + LighterGlue if RaCo-C is unavailable, or `null`
         * so Parallax falls back seamlessly to RootSIFT.
         */
        fun open(ctx: Context): NeuralFeatureBridge? {
            val libDir = ctx.applicationInfo.nativeLibraryDir ?: return null
            val xfeatFile = runCatching {
                AssetCopy.ensure(ctx, "xfeat.tflite", File(ctx.filesDir, "xfeat.tflite"))
            }.getOrNull() ?: return null

            SpTflite.setFeatureCap(XFEAT_MAX_KP)
            val handle = runCatching {
                SpTflite.create(libDir, xfeatFile.absolutePath, 600.0, 600.0, 320.0, 240.0)
            }.getOrDefault(0L)
            if (handle in -4L..0L) {
                Log.w(TAG, "XFeat NPU/TFLite init failed (rc=$handle); falling back to SIFT")
                return null
            }

            // Initialize fast W8A16 descriptor-only HTP head if available (shares VIO QNN cache).
            val useHtpDesc = runCatching {
                val descFile = AssetCopy.ensure(
                    ctx,
                    "xfeat_desc.tflite",
                    File(ctx.filesDir, "v1_w8a16_xfeat_desc.tflite"),
                )
                SpTflite.initDescOnly(handle, libDir, descFile.absolutePath) == 0
            }.getOrDefault(false)

            // Prefer RaCo-C (sub-pixel + 2x2 anisotropic covariance) when running on NPU/GPU
            // (avoid slow CPU fallback when XFeat NPU is faster).
            val useRaCo = runCatching {
                RaCoFrontend.initCov(ctx) && !RaCoFrontend.covBackend().startsWith("CPU")
            }.getOrDefault(false)

            val useHtp = LoopMatcher.initHtp(ctx, scoreThreshold = SFM_LG_SCORE_THRESH)
            val useLoop = if (!useHtp) LoopMatcher.init(ctx) else false
            if (!useHtp && !useLoop) {
                Log.w(TAG, "LighterGlue init failed; closing XFeat and falling back to SIFT")
                runCatching { SpTflite.close(handle) }
                return null
            }

            val bridge = NeuralFeatureBridge(handle, useRaCo, useHtpDesc, useHtp, useLoop)
            Log.i(TAG, "Neural SfM frontend ready: ${bridge.backendSummary}")
            return bridge
        }
    }
}
