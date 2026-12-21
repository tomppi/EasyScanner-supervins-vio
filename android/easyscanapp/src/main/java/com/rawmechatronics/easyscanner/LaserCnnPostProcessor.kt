package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Post-processing Hexagon HTP NPU CNN laser stripe segmentation engine shared by both
 * Standalone Laser-Only export (`LaserOnlyExporter`) and Fusion mode (`EasyScanImport` /
 * `LaserMvsFusion`).
 *
 * For every recorded laser frame (`laser_img/fNNNNN.jpg` + `laser/fNNNNN.f32`):
 *   1. Executes `LaserStripeUNet` on Qualcomm Hexagon HTP FP16 NPU (HMX parallel MAC array) to
 *      produce a dense `384x288` primary-stripe probability map `P(x, y) in [0, 1]`.
 *   2. **Full-resolution reflection gating**: projects every recorded full-res (`1920x1440`) Steger
 *      subpixel 3D point back onto `P(x, y)` (with lens distortion) and strips specular bounces,
 *      concave mirror double-lines, glare halos, and ambient colored clutter while keeping exact
 *      full-resolution subpixel coordinates on every verified stripe point.
 *   3. **Dark-surface / gap recovery**: fits the exact capture-time laser plane `n·X = d` from the
 *      session's CNN-verified 3D points (self-verified to <= 1.0 mm residual) and triangulates
 *      subpixel CNN centroids on scanlines where matte-black / low-albedo regions caused the live
 *      detector to drop the stripe.
 *
 * Refined frames are written to `sessionDir/laser_cnn/fNNNNN.f32`, leaving original `laser/`
 * untouched. Sessions without `laser_img/` return `null` immediately with zero overhead.
 */
object LaserCnnPostProcessor {
    private const val TAG = "LaserCnnPost"
    const val OUTPUT_DIR_NAME = "laser_cnn"
    const val INPUT_IMG_DIR_NAME = "laser_img"
    const val REPORT_FILE_NAME = "report.json"

    const val KEEP_PROB_THRESH = 0.28f
    const val RECOVER_PROB_THRESH = 0.55f
    const val RECOVER_NEIGHBOR_THRESH = 0.40f
    const val GATE_RADIUS_PX = 2
    const val MIN_EXCESS_RIDGE_CONTRAST = 0.045f
    const val RECOVER_CORRIDOR_HALF_PX = 55f
    const val RECOVER_MIN_RUN_LEN = 5
    const val ROUGH_SLICE_PRIOR_TOL_PX = 45f
    const val ROUGH_SLICE_PRIOR_BONUS = 2.2
    private const val REPORT_VERSION = 4

    private val nativeSuperVinsReady: Boolean by lazy {
        runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
    }

    private fun IntrinsicsModel.toDoubleArray11(): DoubleArray = doubleArrayOf(
        fx, fy, cx, cy, srcW.toDouble(), srcH.toDouble(),
        dist.getOrElse(0) { 0.0 },
        dist.getOrElse(1) { 0.0 },
        dist.getOrElse(2) { 0.0 },
        dist.getOrElse(3) { 0.0 },
        dist.getOrElse(4) { 0.0 },
    )

    private fun CsvFrameRow.toTwist9OrNull(): DoubleArray? =
        if (skewSec >= 0.0005 && fx > 10.0 && fy > 10.0) {
            doubleArrayOf(skewSec, omegaX, omegaY, omegaZ, velX, velY, velZ, fy, cy)
        } else null

    /** Spatial resolution scale relative to the legacy 384x288 grid (1.0 at 384x288, 2.5 at 960x720). */
    private fun resScale(cnnW: Int): Float = max(1f, cnnW.toFloat() / 384f)

    data class IntrinsicsModel(
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val srcW: Int,
        val srcH: Int,
        val dist: DoubleArray = DoubleArray(5),
    )

    data class LaserPlaneModel(
        val nx: Double,
        val ny: Double,
        val nz: Double,
        val dMm: Double,
        val medianResidualMm: Double,
    )

    data class FrameRefineStats(
        val keptPoints: Int,
        val removedPoints: Int,
        val recoveredPoints: Int,
    )

    data class SessionResult(
        val outputDir: File,
        val backend: String,
        val processedFrames: Int,
        val totalFrames: Int,
        val inputPoints: Int,
        val keptPoints: Int,
        val removedPoints: Int,
        val recoveredPoints: Int,
        val totalInferMs: Double,
        val wallMs: Double,
        val planeRecovered: Boolean,
    ) {
        fun summary(): String {
            val avgMs = if (processedFrames > 0) totalInferMs / processedFrames else 0.0
            val parts = ArrayList<String>(3)
            parts += "CNN $backend (${processedFrames}f @ ${String.format(Locale.US, "%.1f", avgMs)}ms)"
            if (removedPoints > 0) parts += "-$removedPoints bounce pts"
            if (recoveredPoints > 0) parts += "+$recoveredPoints dark pts"
            if (removedPoints == 0 && recoveredPoints == 0) parts += "$keptPoints pts verified"
            return parts.joinToString(" · ")
        }
    }

    /**
     * Run NPU CNN post-processing over a recorded session directory.
     * Returns `null` if the session has no recorded `laser_img/` frames or if NPU/TFLite is unavailable.
     */
    fun refineSession(
        ctx: Context,
        sessionDir: File,
        onProgress: ((done: Int, total: Int, backend: String) -> Unit)? = null,
    ): SessionResult? {
        val imgDir = File(sessionDir, INPUT_IMG_DIR_NAME)
        val csv = File(sessionDir, "frames.csv")
        if (!imgDir.isDirectory || !csv.isFile) return null
        val imgFiles = imgDir.listFiles { f -> f.isFile && f.name.endsWith(".jpg", ignoreCase = true) }
        if (imgFiles.isNullOrEmpty()) return null

        // Return cached result immediately if this exact session was already CNN-refined.
        val outDir = File(sessionDir, OUTPUT_DIR_NAME)
        val cached = readCachedReport(outDir, imgFiles.size)
        if (cached != null) return cached

        if (!LaserCnnNpu.ensureReady(ctx)) {
            Log.w(TAG, "LaserCnnNpu not ready; skipping CNN post-processing")
            return null
        }
        val backend = LaserCnnNpu.backend()
        val tWall0 = System.nanoTime()

        val (infoSrcW, infoSrcH) = readLaserImgSrcSize(imgDir)
        val distCoeffs = loadDistortionCoeffs(ctx.filesDir, sessionDir)
        val rows = parseCsvRows(csv)
        if (rows.isEmpty()) return null

        val laserDir = File(sessionDir, "laser")
        val isGreen = resolveLaserIsGreen(sessionDir, imgDir, laserDir, rows, infoSrcW, infoSrcH, distCoeffs)
        outDir.mkdirs()

        // Pass 1: Run Hexagon HTP NPU segmentation on all laser_img frames, gate full-res 3D points,
        // and collect CNN-verified 3D points to solve the exact capture-time laser plane.
        val probBuf = FloatArray(LaserCnnNpu.CNN_PIXELS)
        val recoverProbBuf = FloatArray(LaserCnnNpu.CNN_PIXELS)
        val excessBuf = FloatArray(LaserCnnNpu.CNN_PIXELS)
        val argbScratch = IntArray(LaserCnnNpu.CNN_PIXELS)

        val verifiedPlaneSamples = ArrayList<DoubleArray>(8192)
        val frameOutputs = HashMap<Int, FloatArray>(rows.size)
        val needRecoveryFrames = ArrayList<PendingRecovery>()

        var processedFrames = 0
        var totalInputPts = 0
        var totalKeptPts = 0
        var totalRemovedPts = 0
        var totalRecoveredPts = 0
        var totalInferMs = 0.0

        val totalWithImg = rows.count { File(imgDir, "f%05d.jpg".format(it.frame)).isFile }
        var capturePlane: LaserPlaneModel? = null
        var handledNatively = false

        if (nativeSuperVinsReady) {
            handledNatively = runCatching {
                val decodedSize2 = IntArray(2)
                val stats4 = IntArray(4)
                val aux2 = arrayOfNulls<FloatArray>(2)
                val nativePlaneSamples = FloatArray(8192 * 3)
                var nativePlaneSamplePts = 0
                class NativePendingRec(
                    val frame: Int,
                    val intr11: DoubleArray,
                    val twist9: DoubleArray?,
                    val pixelsCnn2d: FloatArray,
                )
                val nativePending = ArrayList<NativePendingRec>()

                for (row in rows) {
                    val f32 = File(laserDir, "f%05d.f32".format(row.frame))
                    val jpg = File(imgDir, "f%05d.jpg".format(row.frame))
                    if (!jpg.isFile) {
                        val rawMm = if (f32.isFile && f32.length() >= 12L) readFloatTriples(f32) else FloatArray(0)
                        val rawCount = rawMm.size / 3
                        totalInputPts += rawCount
                        if (rawCount > 0) {
                            frameOutputs[row.frame] = rawMm
                            totalKeptPts += rawCount
                        }
                        continue
                    }
                    val prepOk = NativeLib.nativeLaserCnnPrepareInputAndExcess(
                        jpg.absolutePath, null, 0, 0,
                        LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H, isGreen,
                        argbScratch, null, null, decodedSize2,
                    )
                    val inferMs = if (prepOk) {
                        LaserCnnNpu.segmentArgb(argbScratch, LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H, isGreen, probBuf, excessBuf)
                    } else {
                        LaserCnnNpu.segmentJpegFile(jpg, isGreen, probBuf, excessBuf, argbScratch)
                    }
                    if (inferMs < 0.0) {
                        val rawMm = if (f32.isFile && f32.length() >= 12L) readFloatTriples(f32) else FloatArray(0)
                        val rawCount = rawMm.size / 3
                        totalInputPts += rawCount
                        if (rawCount > 0) {
                            frameOutputs[row.frame] = rawMm
                            totalKeptPts += rawCount
                        }
                        continue
                    }
                    processedFrames++
                    totalInferMs += inferMs
                    if (processedFrames == 1 || processedFrames % 15 == 0 || processedFrames == totalWithImg) {
                        onProgress?.invoke(processedFrames, max(1, totalWithImg), LaserCnnNpu.backend())
                    }

                    val effSrcW = if (infoSrcW > 0) infoSrcW else decodedSize2[0]
                    val effSrcH = if (infoSrcH > 0) infoSrcH else decodedSize2[1]
                    val intr = buildIntrinsics(row, effSrcW, effSrcH, distCoeffs)
                    val intr11 = intr?.toDoubleArray11()
                    val twist9 = row.toTwist9OrNull()
                    aux2[0] = null; aux2[1] = null
                    val keptMm = NativeLib.nativeLaserCnnGateAndRecoverFrame(
                        probBuf, excessBuf, LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H,
                        null, if (f32.isFile) f32.absolutePath else null,
                        intr11, null, twist9, null, null, null,
                        null, stats4, aux2,
                    ) ?: FloatArray(0)

                    val keptCount = stats4[0]
                    val removedCount = stats4[1]
                    val rawCount = stats4[3]
                    totalInputPts += rawCount
                    totalKeptPts += keptCount
                    totalRemovedPts += removedCount
                    frameOutputs[row.frame] = keptMm

                    val samp = aux2[1]
                    if (samp != null && nativePlaneSamplePts < 8192) {
                        val takePts = min(8192 - nativePlaneSamplePts, samp.size / 3)
                        if (takePts > 0) {
                            System.arraycopy(samp, 0, nativePlaneSamples, nativePlaneSamplePts * 3, takePts * 3)
                            nativePlaneSamplePts += takePts
                        }
                    }
                    val cand2d = aux2[0]
                    if (cand2d != null && cand2d.isNotEmpty() && intr11 != null) {
                        nativePending += NativePendingRec(row.frame, intr11, twist9, cand2d)
                    }
                }

                val plane5 = if (nativePlaneSamplePts >= 30) {
                    NativeLib.nativeLaserCnnFitVerifiedPlane(nativePlaneSamples, nativePlaneSamplePts)
                } else null
                capturePlane = if (plane5 != null && plane5.size >= 5 && plane5[4] <= 1.0) {
                    LaserPlaneModel(plane5[0], plane5[1], plane5[2], plane5[3], plane5[4])
                } else null

                val cp = capturePlane
                if (cp != null) {
                    val plane4 = doubleArrayOf(cp.nx, cp.ny, cp.nz, cp.dMm)
                    for (pr in nativePending) {
                        val existing = frameOutputs[pr.frame] ?: FloatArray(0)
                        val merged = NativeLib.nativeLaserCnnTriangulateRecovery(
                            pr.pixelsCnn2d, existing,
                            LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H,
                            pr.intr11, plane4, pr.twist9, null,
                        )
                        if (merged != null && merged.size > existing.size) {
                            frameOutputs[pr.frame] = merged
                            totalRecoveredPts += (merged.size - existing.size) / 3
                        }
                    }
                }
                true
            }.onFailure {
                frameOutputs.clear()
                processedFrames = 0
                totalInputPts = 0
                totalKeptPts = 0
                totalRemovedPts = 0
                totalRecoveredPts = 0
                totalInferMs = 0.0
                capturePlane = null
            }.getOrDefault(false)
        }

        if (!handledNatively) {
        for (row in rows) {
            val f32 = File(laserDir, "f%05d.f32".format(row.frame))
            val rawMm = if (f32.isFile && f32.length() >= 12L) readFloatTriples(f32) else FloatArray(0)
            val rawCount = rawMm.size / 3
            totalInputPts += rawCount

            val jpg = File(imgDir, "f%05d.jpg".format(row.frame))
            if (!jpg.isFile) {
                if (rawCount > 0) {
                    frameOutputs[row.frame] = rawMm
                    totalKeptPts += rawCount
                }
                continue
            }

            val inferMs = LaserCnnNpu.segmentJpegFile(jpg, isGreen, probBuf, excessBuf, argbScratch)
            if (inferMs < 0.0) {
                if (rawCount > 0) {
                    frameOutputs[row.frame] = rawMm
                    totalKeptPts += rawCount
                }
                continue
            }
            processedFrames++
            totalInferMs += inferMs
            if (processedFrames == 1 || processedFrames % 15 == 0 || processedFrames == totalWithImg) {
                onProgress?.invoke(processedFrames, max(1, totalWithImg), LaserCnnNpu.backend())
            }

            val intr = buildIntrinsics(row, infoSrcW, infoSrcH, distCoeffs)
            val rsTwist = if (intr != null && row.skewSec > 0.0) {
                LaserRollingShutter.FrameTwist.create(
                    skewSec = row.skewSec,
                    omegaX = row.omegaX, omegaY = row.omegaY, omegaZ = row.omegaZ,
                    velX = row.velX, velY = row.velY, velZ = row.velZ,
                    fy = intr.fy, cy = intr.cy, frameHeight = intr.srcH, dist = intr.dist,
                )
            } else null
            // Prepare separate probability maps for full-res gating vs dark-surface recovery:
            //   - `probBuf` (gating): real-data CNN + secondary bounce suppression ONLY. Does NOT
            //     apply the harsh 384x288 chroma ridge gate so thin/warm-wood/saturated-core full-res
            //     Steger points are never erroneously stripped.
            //   - `recoverProbBuf` (new-point recovery): adds the strict physics excess-ridge gate
            //     (>= 0.045) so inventing brand-new 3D points on dark gaps stays 100% immune to room edges.
            prepareGateAndRecoveryMaps(probBuf, excessBuf, LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H, recoverProbBuf)
            val gated = gateFullResPoints(rawMm, intr, probBuf, LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H, rsTwist = rsTwist)
            val keptCount = gated.keptMm.size / 3
            val removedCount = rawCount - keptCount
            totalKeptPts += keptCount
            totalRemovedPts += removedCount
            frameOutputs[row.frame] = gated.keptMm

            // Subsample CNN-verified full-res points for exact capture-plane estimation (inverted back
            // to sensor-row pre-RS coordinates so fast sweeps still lie strictly on the rigid plane).
            if (keptCount > 0 && verifiedPlaneSamples.size < 8192) {
                val step = max(1, keptCount / 24)
                val rsInv4 = if (rsTwist != null) DoubleArray(4) else null
                var i = 0
                while (i < keptCount && verifiedPlaneSamples.size < 8192) {
                    val b = i * 3
                    var px = gated.keptMm[b].toDouble()
                    var py = gated.keptMm[b + 1].toDouble()
                    var pz = gated.keptMm[b + 2].toDouble()
                    if (rsTwist != null && rsInv4 != null && rsTwist.invertMidToPreRs(px, py, pz, 1000.0, rsInv4)) {
                        px = rsInv4[0]; py = rsInv4[1]; pz = rsInv4[2]
                    }
                    verifiedPlaneSamples += doubleArrayOf(px, py, pz)
                    i += step
                }
            }

            // Extract candidate 2D dark-surface recovery centroids from the strictly ridge-gated
            // `recoverProbBuf`, constrained to contiguous runs within the verified stripe corridor.
            val candidates = extractRecoveryPixels(
                recoverProbBuf, excessBuf, LaserCnnNpu.CNN_W, LaserCnnNpu.CNN_H,
                gated.coveredCols, gated.coveredRows,
                verifiedCenterX = gated.verifiedCenterX,
                verifiedCenterY = gated.verifiedCenterY,
            )
            if (candidates.isNotEmpty() && intr != null) {
                needRecoveryFrames += PendingRecovery(row.frame, intr, candidates, rsTwist)
            }
        }

        // Pass 2: Fit exact capture-time laser plane from CNN-verified 3D points (self-checked <= 1.0 mm)
        // and triangulate all dark-surface recovery pixels into metric camera-frame mm points.
        capturePlane = fitCaptureLaserPlane(verifiedPlaneSamples)
            ?.takeIf { it.medianResidualMm <= 1.0 }
        val cpKotlin = capturePlane
        if (cpKotlin != null) {
            for (pr in needRecoveryFrames) {
                val recMm = triangulateRecoveryPixels(pr.pixelsCnn, pr.intr, cpKotlin, rsTwist = pr.rsTwist)
                if (recMm.isNotEmpty()) {
                    val existing = frameOutputs[pr.frame] ?: FloatArray(0)
                    val merged = FloatArray(existing.size + recMm.size)
                    System.arraycopy(existing, 0, merged, 0, existing.size)
                    System.arraycopy(recMm, 0, merged, existing.size, recMm.size)
                    frameOutputs[pr.frame] = merged
                    totalRecoveredPts += recMm.size / 3
                }
            }
        }
        }

        // Session-wide safety rail: if an unexpected laser hue/exposure causes the CNN to reject
        // >85% of all recorded points across the entire scan, abort cleanly without writing
        // `laser_cnn/` so callers fall back safely to raw `laser/` instead of an empty scan.
        val survivingTotal = totalKeptPts + totalRecoveredPts
        if (shouldAbortOverRejection(totalInputPts, survivingTotal)) {
            runCatching {
                Log.w(
                    TAG,
                    "${sessionDir.name}: CNN safety rail aborted (surviving=$survivingTotal / $totalInputPts < 15%); preserving raw laser/",
                )
                outDir.deleteRecursively()
            }
            return null
        }

        // Write refined binary `.f32` files atomically. Writing a 0-byte file when every point on a
        // frame was rejected as a reflection prevents callers from falling back to raw `laser/`.
        for ((frameIdx, ptsMm) in frameOutputs) {
            val outFile = File(outDir, "f%05d.f32".format(frameIdx))
            if (ptsMm.size >= 3) {
                writeFloatTriples(outFile, ptsMm)
            } else {
                outFile.writeBytes(ByteArray(0))
            }
        }

        val wallMs = (System.nanoTime() - tWall0) * 1e-6
        val finalBackend = LaserCnnNpu.backend().takeIf { it != "OFF" } ?: backend
        val result = SessionResult(
            outputDir = outDir,
            backend = finalBackend,
            processedFrames = processedFrames,
            totalFrames = rows.size,
            inputPoints = totalInputPts,
            keptPoints = totalKeptPts,
            removedPoints = totalRemovedPts,
            recoveredPoints = totalRecoveredPts,
            totalInferMs = totalInferMs,
            wallMs = wallMs,
            planeRecovered = capturePlane != null,
        )
        writeCachedReport(outDir, imgFiles.size, result)
        runCatching {
            Log.i(
                TAG,
                "${sessionDir.name}: ${result.summary()} (wall=${String.format(Locale.US, "%.0f", wallMs)}ms, plane=${capturePlane?.medianResidualMm?.let { String.format(Locale.US, "%.2fmm", it) } ?: "skip"})",
            )
        }
        return result
    }

    // -----------------------------------------------------------------------
    // Pure-math core (directly JVM unit-testable without Android/JNI!)
    // -----------------------------------------------------------------------

    /**
     * Session-wide over-rejection safety rail: returns true if a non-trivial scan (`>= 500` input
     * points) loses more than 85% of its points after CNN gating + dark-surface recovery.
     */
    fun shouldAbortOverRejection(inputPoints: Int, survivingPoints: Int): Boolean =
        inputPoints >= 500 && survivingPoints < (inputPoints * 0.15).toInt()

    /**
     * Prepare the two per-frame probability maps from the raw CNN output:
     *  - `gateProb` (mutated in-place): runs `suppressSecondaryProbRidges` ONLY so verified full-res
     *    Steger points on warm wood, dark perforated metal, or saturated white-hot cores are never
     *    dropped due to 5x downscale excess-ridge dilution.
     *  - `recoverProb` (filled from `gateProb` before secondary suppression): applies the strict
     *    `applyPhysicsExcessRidgeGate` (`>= 0.045`) + `suppressSecondaryProbRidges` so newly
     *    triangulated dark-surface recovery points stay 100% immune to monochrome/wood room edges.
     */
    fun prepareGateAndRecoveryMaps(
        gateProb: FloatArray,
        excessMap: FloatArray,
        cnnW: Int,
        cnnH: Int,
        recoverProb: FloatArray,
        minRidgeContrast: Float = MIN_EXCESS_RIDGE_CONTRAST,
        roiMinX: Int = 0,
        roiMinY: Int = 0,
        roiMaxX: Int = cnnW - 1,
        roiMaxY: Int = cnnH - 1,
        roughSlicePx: FloatArray? = null,
        roughSliceCount: Int = 0,
        roughSliceSrcW: Int = cnnW,
        roughSliceSrcH: Int = cnnH,
    ) {
        val n = cnnW * cnnH
        if (gateProb.size < n || recoverProb.size < n) return
        if (nativeSuperVinsReady && excessMap.size >= n) {
            val ok = runCatching {
                val roi4 = intArrayOf(roiMinX, roiMinY, roiMaxX, roiMaxY)
                NativeLib.nativeLaserCnnPrepareMaps(
                    gateProb, excessMap, cnnW, cnnH, recoverProb,
                    minRidgeContrast, roi4,
                    roughSlicePx, roughSliceCount, roughSliceSrcW, roughSliceSrcH,
                )
            }.getOrDefault(false)
            if (ok) return
        }
        System.arraycopy(gateProb, 0, recoverProb, 0, n)
        suppressSecondaryProbRidges(
            gateProb, cnnW, cnnH,
            roiMinX = roiMinX, roiMinY = roiMinY, roiMaxX = roiMaxX, roiMaxY = roiMaxY,
            roughSlicePx = roughSlicePx, roughSliceCount = roughSliceCount,
            roughSliceSrcW = roughSliceSrcW, roughSliceSrcH = roughSliceSrcH,
        )
        applyPhysicsExcessRidgeGate(recoverProb, excessMap, cnnW, cnnH, minRidgeContrast, roiMinX = roiMinX, roiMinY = roiMinY, roiMaxX = roiMaxX, roiMaxY = roiMaxY)
        suppressSecondaryProbRidges(
            recoverProb, cnnW, cnnH,
            roiMinX = roiMinX, roiMinY = roiMinY, roiMaxX = roiMaxX, roiMaxY = roiMaxY,
            roughSlicePx = roughSlicePx, roughSliceCount = roughSliceCount,
            roughSliceSrcW = roughSliceSrcW, roughSliceSrcH = roughSliceSrcH,
        )
    }

    /**
     * Physics laser-excess ridge-contrast gate operating in-place on `probMap` in `< 0.3 ms`.
     *
     * A real laser stripe—even across dim matte-black plastic or with a saturated white-hot core—
     * forms a local **ridge** of color excess (`R - max(G,B)` or `G - max(R,B)`) whose `3x3` local
     * peak rises strictly above BOTH flanking sides (`±6 px`) along at least one axis.
     * By contrast, monochrome dark-on-light chair/bowl edges (`excess ≈ 0`) and warm wooden table
     * step edges (high `excess` on one full side, `0` on the shadow side) have ridge contrast `<= 0`
     * and are suppressed cleanly before contour axis detection and recovery.
     */
    fun applyPhysicsExcessRidgeGate(
        probMap: FloatArray,
        excessMap: FloatArray,
        cnnW: Int,
        cnnH: Int,
        minRidgeContrast: Float = MIN_EXCESS_RIDGE_CONTRAST,
        flankRadiusPx: Int = -1,
        roiMinX: Int = 0,
        roiMinY: Int = 0,
        roiMaxX: Int = cnnW - 1,
        roiMaxY: Int = cnnH - 1,
    ) {
        val n = cnnW * cnnH
        if (probMap.size < n || excessMap.size < n || cnnW < 4 || cnnH < 4) return
        val r = (if (flankRadiusPx > 0) flankRadiusPx else kotlin.math.round(6f * resScale(cnnW)).toInt()).coerceIn(3, 24)
        val peakRad = if (cnnW >= 720) 2 else 1
        val yLo = roiMinY.coerceIn(0, cnnH - 1)
        val yHi = roiMaxY.coerceIn(yLo, cnnH - 1)
        val xLo = roiMinX.coerceIn(0, cnnW - 1)
        val xHi = roiMaxX.coerceIn(xLo, cnnW - 1)
        for (y in yLo..yHi) {
            val ro = y * cnnW
            val py0 = max(0, y - peakRad)
            val py1 = min(cnnH - 1, y + peakRad)
            val yFlankLo = max(0, y - r) * cnnW
            val yFlankHi = min(cnnH - 1, y + r) * cnnW
            for (x in xLo..xHi) {
                val idx = ro + x
                if (probMap[idx] < 0.05f) continue
                val px0 = max(0, x - peakRad)
                val px1 = min(cnnW - 1, x + peakRad)
                var maxLocal = 0f
                for (py in py0..py1) {
                    val pro = py * cnnW
                    for (px in px0..px1) {
                        val v = excessMap[pro + px]
                        if (v > maxLocal) maxLocal = v
                    }
                }

                val bgH = max(excessMap[ro + max(0, x - r)], excessMap[ro + min(cnnW - 1, x + r)])
                val bgV = max(excessMap[yFlankLo + x], excessMap[yFlankHi + x])
                val ridge = max(maxLocal - bgH, maxLocal - bgV)
                if (ridge < minRidgeContrast) {
                    probMap[idx] = 0f
                }
            }
        }
    }

    /**
     * Secondary-ridge contour suppressor operating directly on the CNN's `cnnW x cnnH` probability
     * map in `< 0.5 ms`.
     *
     * When a clean frame has only one ridge per scanline (including disjoint object-edge depth
     * steps on non-overlapping scanlines), this exits immediately with zero modification. When a
     * sharp flat-mirror double reflection survives as a second overlapping ridge on the same
     * scanlines, it chains ridges across scanlines, scores each chain by `len^1.35 * meanProb`,
     * and suppresses only the losing overlapping ridge pixels while leaving the dominant primary
     * contour intact.
     */
    fun suppressSecondaryProbRidges(
        probMap: FloatArray,
        cnnW: Int,
        cnnH: Int,
        peakThresh: Float = 0.28f,
        roiMinX: Int = 0,
        roiMinY: Int = 0,
        roiMaxX: Int = cnnW - 1,
        roiMaxY: Int = cnnH - 1,
        roughSlicePx: FloatArray? = null,
        roughSliceCount: Int = 0,
        roughSliceSrcW: Int = cnnW,
        roughSliceSrcH: Int = cnnH,
    ) {
        if (probMap.size < cnnW * cnnH) return
        val scanY0 = roiMinY.coerceIn(0, cnnH - 1)
        val scanY1 = roiMaxY.coerceIn(scanY0, cnnH - 1)
        val scanX0 = roiMinX.coerceIn(0, cnnW - 1)
        val scanX1 = roiMaxX.coerceIn(scanX0, cnnW - 1)
        var minX = cnnW; var maxX = -1; var minY = cnnH; var maxY = -1
        var pMinX = cnnW; var pMaxX = -1; var pMinY = cnnH; var pMaxY = -1
        var active = 0
        for (y in scanY0..scanY1) {
            val ro = y * cnnW
            for (x in scanX0..scanX1) {
                val p = probMap[ro + x]
                if (p >= peakThresh) {
                    if (x < pMinX) pMinX = x; if (x > pMaxX) pMaxX = x
                    if (y < pMinY) pMinY = y; if (y > pMaxY) pMaxY = y
                }
                if (p >= 0.35f) {
                    if (x < minX) minX = x; if (x > maxX) maxX = x
                    if (y < minY) minY = y; if (y > maxY) maxY = y
                    active++
                }
            }
        }
        val scale = resScale(cnnW)
        val minActive = kotlin.math.round(10f * scale).toInt()
        if (active < minActive || pMaxX < pMinX) return

        val vertical = (maxY - minY) >= (maxX - minX)
        val axisLen = if (vertical) cnnH else cnnW
        val crossLen = if (vertical) cnnW else cnnH
        val sMin = if (vertical) minY else minX
        val sMax = if (vertical) maxY else maxX
        val cMin = (if (vertical) pMinX else pMinY).coerceIn(0, crossLen - 1)
        val cMax = (if (vertical) pMaxX else pMaxY).coerceIn(cMin, crossLen - 1)

        val maxPeaks = 3
        val peakPos = IntArray(axisLen * maxPeaks) { -1 }
        val peakVal = FloatArray(axisLen * maxPeaks)
        val peakCnt = IntArray(axisLen)
        val used = BooleanArray(crossLen)
        var anyOverlap = false
        val minSep = kotlin.math.round(5f * scale).toInt()
        val maxChainCrossDist = kotlin.math.round(6f * scale).toInt()
        val maxChainGapS = kotlin.math.round(4f * scale).toInt()
        val loseHalf = kotlin.math.round(4f * scale).toInt()
        val winProtect = kotlin.math.round(3f * scale).toInt()

        for (s in sMin..sMax) {
            var k = 0
            used.fill(false, cMin, cMax + 1)
            val rowOff = if (vertical) s * cnnW else 0
            while (k < maxPeaks) {
                var bestC = -1
                var bestP = peakThresh
                if (vertical) {
                    for (c in cMin..cMax) {
                        if (used[c]) continue
                        val p = probMap[rowOff + c]
                        if (p >= bestP) {
                            bestP = p
                            bestC = c
                        }
                    }
                } else {
                    for (c in cMin..cMax) {
                        if (used[c]) continue
                        val p = probMap[c * cnnW + s]
                        if (p >= bestP) {
                            bestP = p
                            bestC = c
                        }
                    }
                }
                if (bestC < 0) break
                peakPos[s * maxPeaks + k] = bestC
                peakVal[s * maxPeaks + k] = bestP
                k++
                val lo = max(cMin, bestC - minSep)
                val hi = min(cMax, bestC + minSep)
                for (u in lo..hi) used[u] = true
            }
            peakCnt[s] = k
            if (k >= 2) anyOverlap = true
        }
        if (!anyOverlap) return

        // Link peaks across scanlines into connected ridge chains.
        val chainId = IntArray(axisLen * maxPeaks) { -1 }
        val chainLastS = ArrayList<Int>()
        val chainLastC = ArrayList<Int>()
        val chainLen = ArrayList<Int>()
        val chainProbSum = ArrayList<Double>()

        val sliceN = if (roughSlicePx != null && roughSliceCount >= 4 && roughSlicePx.size >= roughSliceCount * 2) {
            min(roughSliceCount, roughSlicePx.size / 2)
        } else {
            0
        }
        val hasRoughSlice = sliceN >= 4 && roughSliceSrcW > 0 && roughSliceSrcH > 0
        val invSx = if (hasRoughSlice) roughSliceSrcW.toFloat() / cnnW.toFloat() else 1f
        val invSy = if (hasRoughSlice) roughSliceSrcH.toFloat() / cnnH.toFloat() else 1f
        val sliceTol2 = ROUGH_SLICE_PRIOR_TOL_PX * ROUGH_SLICE_PRIOR_TOL_PX
        val chainNearSlice = if (hasRoughSlice) ArrayList<Int>() else null

        fun isNearRoughSlice(s: Int, c: Int): Boolean {
            if (!hasRoughSlice || roughSlicePx == null) return false
            val xCnn = if (vertical) c else s
            val yCnn = if (vertical) s else c
            val uFull = (xCnn + 0.5f) * invSx - 0.5f
            val vFull = (yCnn + 0.5f) * invSy - 0.5f
            for (j in 0 until sliceN) {
                val su = roughSlicePx[j * 2]
                val sv = roughSlicePx[j * 2 + 1]
                if (!su.isFinite() || !sv.isFinite()) continue
                val dx = uFull - su
                val dy = vFull - sv
                if (dx * dx + dy * dy <= sliceTol2) return true
            }
            return false
        }

        for (s in sMin..sMax) {
            val k = peakCnt[s]
            if (k == 0) continue
            val claimedChain = HashSet<Int>()
            for (pi in 0 until k) {
                val c = peakPos[s * maxPeaks + pi]
                val p = peakVal[s * maxPeaks + pi]
                val nearSlice = if (hasRoughSlice) isNearRoughSlice(s, c) else false
                var bestCid = -1
                var bestDist = maxChainCrossDist
                for (cid in chainLastS.indices) {
                    if (cid in claimedChain) continue
                    val ds = s - chainLastS[cid]
                    if (ds !in 1..maxChainGapS) continue
                    val dc = abs(c - chainLastC[cid])
                    if (dc < bestDist) {
                        bestDist = dc
                        bestCid = cid
                    }
                }
                if (bestCid >= 0) {
                    claimedChain.add(bestCid)
                    chainId[s * maxPeaks + pi] = bestCid
                    chainLastS[bestCid] = s
                    chainLastC[bestCid] = c
                    chainLen[bestCid] = chainLen[bestCid] + 1
                    chainProbSum[bestCid] = chainProbSum[bestCid] + p
                    if (nearSlice && chainNearSlice != null) {
                        chainNearSlice[bestCid] = chainNearSlice[bestCid] + 1
                    }
                } else {
                    val cid = chainLastS.size
                    claimedChain.add(cid)
                    chainId[s * maxPeaks + pi] = cid
                    chainLastS.add(s)
                    chainLastC.add(c)
                    chainLen.add(1)
                    chainProbSum.add(p.toDouble())
                    if (chainNearSlice != null) {
                        chainNearSlice.add(if (nearSlice) 1 else 0)
                    }
                }
            }
        }

        val scores = DoubleArray(chainLen.size) { cid ->
            val l = chainLen[cid].toDouble()
            val meanP = if (l > 0.0) chainProbSum[cid] / l else 0.0
            val baseScore = Math.pow(l, 1.35) * meanP
            // Soft RoughMesh3D bounce prior (Plug-in #3a): boost candidate ridges lying within
            // +-45 px of the projected rough-mesh laser slice by up to 2.2x. NEVER hard-clips:
            // if no ridge lies near the slice, every chain gets 1.0x (standard scoring).
            val near = chainNearSlice?.get(cid) ?: 0
            val sliceBonus = if (hasRoughSlice && near >= 2 && l > 0.0) {
                val frac = (near.toDouble() / l / 0.35).coerceIn(0.0, 1.0)
                1.0 + (ROUGH_SLICE_PRIOR_BONUS - 1.0) * frac
            } else {
                1.0
            }
            baseScore * sliceBonus
        }

        // Suppress only losing overlapping ridges on scanlines where >= 2 chains compete.
        var prevWinCid = -1
        for (s in sMin..sMax) {
            val k = peakCnt[s]
            if (k == 0) continue
            if (k == 1) {
                prevWinCid = chainId[s * maxPeaks]
                continue
            }
            var winPi = 0
            var winScore = Double.NEGATIVE_INFINITY
            for (pi in 0 until k) {
                val cid = chainId[s * maxPeaks + pi]
                if (cid < 0) continue
                val bonus = if (cid == prevWinCid) 1.25 else 1.0
                val sc = scores[cid] * bonus
                if (sc > winScore) {
                    winScore = sc
                    winPi = pi
                }
            }
            val winC = peakPos[s * maxPeaks + winPi]
            prevWinCid = chainId[s * maxPeaks + winPi]
            for (pi in 0 until k) {
                if (pi == winPi) continue
                val loseC = peakPos[s * maxPeaks + pi]
                val lo = max(0, loseC - loseHalf)
                val hi = min(crossLen - 1, loseC + loseHalf)
                for (c in lo..hi) {
                    if (abs(c - winC) <= winProtect) continue
                    if (vertical) probMap[s * cnnW + c] = 0f else probMap[c * cnnW + s] = 0f
                }
            }
        }
    }

    data class GatedResult(
        val keptMm: FloatArray,
        val coveredCols: BooleanArray,
        val coveredRows: BooleanArray,
        val verifiedCenterX: Float = -1f,
        val verifiedCenterY: Float = -1f,
    )

    /**
     * Gate full-resolution 3D camera-frame laser points (`mm`) against a `cnnW x cnnH` CNN primary
     * stripe probability map, preserving exact original subpixel 3D coordinates on verified points.
     */
    fun gateFullResPoints(
        pointsMm: FloatArray,
        intr: IntrinsicsModel?,
        probMap: FloatArray,
        cnnW: Int,
        cnnH: Int,
        keepThresh: Float = KEEP_PROB_THRESH,
        radiusPx: Int = -1,
    ): GatedResult = gateFullResPoints(pointsMm, intr, probMap, cnnW, cnnH, keepThresh, radiusPx, rsTwist = null)

    internal fun gateFullResPoints(
        pointsMm: FloatArray,
        intr: IntrinsicsModel?,
        probMap: FloatArray,
        cnnW: Int,
        cnnH: Int,
        keepThresh: Float = KEEP_PROB_THRESH,
        radiusPx: Int = -1,
        rsTwist: LaserRollingShutter.FrameTwist?,
    ): GatedResult {
        val coveredCols = BooleanArray(cnnW)
        val coveredRows = BooleanArray(cnnH)
        val n = pointsMm.size / 3
        if (n <= 0 || intr == null || probMap.size < cnnW * cnnH) {
            return GatedResult(pointsMm, coveredCols, coveredRows)
        }
        val effRadius = if (radiusPx >= 0) radiusPx else kotlin.math.round(1.6f * resScale(cnnW)).toInt().coerceIn(GATE_RADIUS_PX, 5)

        val sx = cnnW.toDouble() / intr.srcW.toDouble()
        val sy = cnnH.toDouble() / intr.srcH.toDouble()
        val out = FloatArray(n * 3)
        val rsInv4 = if (rsTwist != null) DoubleArray(4) else null
        var kept = 0
        var sumUx = 0.0
        var sumVy = 0.0

        for (i in 0 until n) {
            val b = i * 3
            var x = pointsMm[b].toDouble()
            var y = pointsMm[b + 1].toDouble()
            var z = pointsMm[b + 2].toDouble()
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 1e-3) continue
            if (rsTwist != null && rsInv4 != null && rsTwist.invertMidToPreRs(x, y, z, 1000.0, rsInv4)) {
                x = rsInv4[0]; y = rsInv4[1]; z = rsInv4[2]
                if (z <= 1e-3) continue
            }

            val uv = projectCameraToPixel(x, y, z, intr)
            val ux = (uv[0] + 0.5) * sx - 0.5
            val vy = (uv[1] + 0.5) * sy - 0.5
            val ix = kotlin.math.round(ux).toInt()
            val iy = kotlin.math.round(vy).toInt()
            if (ix < -effRadius || ix >= cnnW + effRadius || iy < -effRadius || iy >= cnnH + effRadius) continue

            var pMax = 0f
            val y0 = max(0, iy - effRadius)
            val y1 = min(cnnH - 1, iy + effRadius)
            val x0 = max(0, ix - effRadius)
            val x1 = min(cnnW - 1, ix + effRadius)
            for (py in y0..y1) {
                val ro = py * cnnW
                for (px in x0..x1) {
                    val p = probMap[ro + px]
                    if (p > pMax) pMax = p
                }
            }
            if (pMax >= keepThresh) {
                val ob = kept * 3
                out[ob] = pointsMm[b]
                out[ob + 1] = pointsMm[b + 1]
                out[ob + 2] = pointsMm[b + 2]
                kept++
                sumUx += ux
                sumVy += vy
                if (ix in 0 until cnnW) coveredCols[ix] = true
                if (iy in 0 until cnnH) coveredRows[iy] = true
            }
        }
        val cx = if (kept >= 8) (sumUx / kept).toFloat() else -1f
        val cy = if (kept >= 8) (sumVy / kept).toFloat() else -1f
        return GatedResult(if (kept == n) out else out.copyOf(kept * 3), coveredCols, coveredRows, cx, cy)
    }

    /**
     * Extract subpixel `(u_cnn, v_cnn)` centroids on uncovered scanlines where the CNN confidently
     * segments a real stripe (e.g., across dark matte-black regions dropped by the live detector).
     * Constrains recovery to contiguous runs within the verified stripe's corridor so off-stripe
     * room edges never project flying rays onto the capture laser plane.
     */
    fun extractRecoveryPixels(
        probMap: FloatArray,
        excessMap: FloatArray,
        cnnW: Int,
        cnnH: Int,
        coveredCols: BooleanArray,
        coveredRows: BooleanArray,
        recoverThresh: Float = RECOVER_PROB_THRESH,
        neighborThresh: Float = RECOVER_NEIGHBOR_THRESH,
        verifiedCenterX: Float = -1f,
        verifiedCenterY: Float = -1f,
        corridorHalfPx: Float = -1f,
        minRunLen: Int = -1,
    ): FloatArray {
        if (probMap.size < cnnW * cnnH) return FloatArray(0)
        val scale = resScale(cnnW)
        val effCorridor = if (corridorHalfPx > 0f) corridorHalfPx else RECOVER_CORRIDOR_HALF_PX * scale
        val effMinRunLen = if (minRunLen > 0) minRunLen else kotlin.math.round(RECOVER_MIN_RUN_LEN * scale).toInt()
        val minActive = kotlin.math.round(8f * scale).toInt()
        val neighborRad = kotlin.math.round(3f * scale).toInt()
        val centroidRad = kotlin.math.round(3f * scale).toInt()
        val flankR = kotlin.math.round(6f * scale).toInt().coerceIn(4, 15)
        val peakWin = if (cnnW >= 720) 4 else 2
        val hasExcess = excessMap.size >= cnnW * cnnH
        val runMaxGapS = kotlin.math.round(3f * scale).toInt()
        val runMaxJumpC = 6f * scale

        var minX = cnnW
        var maxX = -1
        var minY = cnnH
        var maxY = -1
        var activeCount = 0
        for (y in 0 until cnnH) {
            val ro = y * cnnW
            for (x in 0 until cnnW) {
                if (probMap[ro + x] >= 0.45f) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                    activeCount++
                }
            }
        }
        if (activeCount < minActive) return FloatArray(0)

        val verticalStripe = (maxY - minY) >= (maxX - minX)
        val rawS = ArrayList<Int>(256)
        val rawCross = ArrayList<Float>(256)

        if (verticalStripe) {
            val xLo = if (verifiedCenterX >= 0f) max(0, (verifiedCenterX - effCorridor).toInt()) else 0
            val xHi = if (verifiedCenterX >= 0f) min(cnnW - 1, (verifiedCenterX + effCorridor).toInt()) else cnnW - 1
            for (y in max(1, minY)..min(cnnH - 2, maxY)) {
                if (coveredRows[y]) continue
                val ro = y * cnnW
                var bestX = -1
                var bestP = recoverThresh
                for (x in xLo..xHi) {
                    val p = probMap[ro + x]
                    if (p >= bestP) {
                        bestP = p
                        bestX = x
                    }
                }
                if (bestX < 0) continue

                var hasNeighbor = false
                val nx0 = max(0, bestX - neighborRad)
                val nx1 = min(cnnW - 1, bestX + neighborRad)
                for (nx in nx0..nx1) {
                    if (probMap[(y - 1) * cnnW + nx] >= neighborThresh ||
                        probMap[(y + 1) * cnnW + nx] >= neighborThresh
                    ) {
                        hasNeighbor = true
                        break
                    }
                }
                if (!hasNeighbor) continue

                var wSum = 0.0
                var xSum = 0.0
                val cx0 = max(0, bestX - centroidRad)
                val cx1 = min(cnnW - 1, bestX + centroidRad)
                // Prefer pedestal-subtracted full-res excess peak around the CNN hit so recovered
                // points snap to the sharp optical laser centerline rather than a wider CNN blob.
                if (hasExcess) {
                    var peakX = bestX
                    var peakEx = -1f
                    for (cx in cx0..cx1) {
                        if (probMap[ro + cx] < 0.20f) continue
                        val ex = excessMap[ro + cx]
                        if (ex > peakEx) {
                            peakEx = ex
                            peakX = cx
                        }
                    }
                    val bgEx = max(
                        excessMap[ro + max(0, peakX - flankR)],
                        excessMap[ro + min(cnnW - 1, peakX + flankR)],
                    )
                    if (peakEx - bgEx >= 0.025f) {
                        val px0 = max(0, peakX - peakWin)
                        val px1 = min(cnnW - 1, peakX + peakWin)
                        for (cx in px0..px1) {
                            val p = probMap[ro + cx]
                            if (p < 0.12f) continue
                            val above = excessMap[ro + cx] - bgEx
                            if (above <= 0f) continue
                            val w = (above * above).toDouble() * max(0.15f, p).toDouble()
                            wSum += w
                            xSum += w * cx.toDouble()
                        }
                    }
                }
                if (wSum <= 1e-6) {
                    wSum = 0.0
                    xSum = 0.0
                    for (cx in cx0..cx1) {
                        val p = probMap[ro + cx]
                        if (p < 0.20f) continue
                        val ex = if (hasExcess) excessMap[ro + cx] else 0f
                        val w = (p * p).toDouble() * (0.35 + ex.toDouble())
                        wSum += w
                        xSum += w * cx.toDouble()
                    }
                }
                if (wSum > 1e-6) {
                    rawS.add(y)
                    rawCross.add((xSum / wSum).toFloat())
                }
            }
        } else {
            val yLo = if (verifiedCenterY >= 0f) max(0, (verifiedCenterY - effCorridor).toInt()) else 0
            val yHi = if (verifiedCenterY >= 0f) min(cnnH - 1, (verifiedCenterY + effCorridor).toInt()) else cnnH - 1
            for (x in max(1, minX)..min(cnnW - 2, maxX)) {
                if (coveredCols[x]) continue
                var bestY = -1
                var bestP = recoverThresh
                for (y in yLo..yHi) {
                    val p = probMap[y * cnnW + x]
                    if (p >= bestP) {
                        bestP = p
                        bestY = y
                    }
                }
                if (bestY < 0) continue

                var hasNeighbor = false
                val ny0 = max(0, bestY - neighborRad)
                val ny1 = min(cnnH - 1, bestY + neighborRad)
                for (ny in ny0..ny1) {
                    if (probMap[ny * cnnW + (x - 1)] >= neighborThresh ||
                        probMap[ny * cnnW + (x + 1)] >= neighborThresh
                    ) {
                        hasNeighbor = true
                        break
                    }
                }
                if (!hasNeighbor) continue

                var wSum = 0.0
                var ySum = 0.0
                val cy0 = max(0, bestY - centroidRad)
                val cy1 = min(cnnH - 1, bestY + centroidRad)
                if (hasExcess) {
                    var peakY = bestY
                    var peakEx = -1f
                    for (cy in cy0..cy1) {
                        val idx = cy * cnnW + x
                        if (probMap[idx] < 0.20f) continue
                        val ex = excessMap[idx]
                        if (ex > peakEx) {
                            peakEx = ex
                            peakY = cy
                        }
                    }
                    val bgEx = max(
                        excessMap[max(0, peakY - flankR) * cnnW + x],
                        excessMap[min(cnnH - 1, peakY + flankR) * cnnW + x],
                    )
                    if (peakEx - bgEx >= 0.025f) {
                        val py0 = max(0, peakY - peakWin)
                        val py1 = min(cnnH - 1, peakY + peakWin)
                        for (cy in py0..py1) {
                            val idx = cy * cnnW + x
                            val p = probMap[idx]
                            if (p < 0.12f) continue
                            val above = excessMap[idx] - bgEx
                            if (above <= 0f) continue
                            val w = (above * above).toDouble() * max(0.15f, p).toDouble()
                            wSum += w
                            ySum += w * cy.toDouble()
                        }
                    }
                }
                if (wSum <= 1e-6) {
                    wSum = 0.0
                    ySum = 0.0
                    for (cy in cy0..cy1) {
                        val idx = cy * cnnW + x
                        val p = probMap[idx]
                        if (p < 0.20f) continue
                        val ex = if (hasExcess) excessMap[idx] else 0f
                        val w = (p * p).toDouble() * (0.35 + ex.toDouble())
                        wSum += w
                        ySum += w * cy.toDouble()
                    }
                }
                if (wSum > 1e-6) {
                    rawS.add(x)
                    rawCross.add((ySum / wSum).toFloat())
                }
            }
        }

        // Keep only spatially continuous recovery runs (>= effMinRunLen) so isolated noise specks
        // never spawn stray triangulated points.
        val out = ArrayList<Float>(rawS.size * 2)
        val total = rawS.size
        var start = 0
        while (start < total) {
            var end = start + 1
            while (end < total &&
                (rawS[end] - rawS[end - 1]) <= runMaxGapS &&
                abs(rawCross[end] - rawCross[end - 1]) <= runMaxJumpC
            ) {
                end++
            }
            if (end - start >= effMinRunLen) {
                for (k in start until end) {
                    if (verticalStripe) {
                        out.add(rawCross[k])
                        out.add(rawS[k].toFloat())
                    } else {
                        out.add(rawS[k].toFloat())
                        out.add(rawCross[k])
                    }
                }
            }
            start = end
        }
        return out.toFloatArray()
    }

    /**
     * Fit the exact capture-time laser plane `n · X = d_mm` (`||n|| = 1`) via symmetric 3x3
     * Jacobi PCA on CNN-verified 3D camera-frame points (`mm`).
     */
    fun fitCaptureLaserPlane(pointsMm: List<DoubleArray>): LaserPlaneModel? {
        if (pointsMm.size < 30) return null
        if (nativeSuperVinsReady) {
            val res5 = runCatching {
                val packed = FloatArray(pointsMm.size * 3)
                for (i in pointsMm.indices) {
                    val p = pointsMm[i]
                    packed[i * 3] = p[0].toFloat()
                    packed[i * 3 + 1] = p[1].toFloat()
                    packed[i * 3 + 2] = p[2].toFloat()
                }
                NativeLib.nativeLaserCnnFitVerifiedPlane(packed, pointsMm.size)
            }.getOrNull()
            if (res5 != null && res5.size >= 5) {
                return LaserPlaneModel(res5[0], res5[1], res5[2], res5[3], res5[4])
            }
        }
        var mx = 0.0
        var my = 0.0
        var mz = 0.0
        for (p in pointsMm) {
            mx += p[0]; my += p[1]; mz += p[2]
        }
        val invN = 1.0 / pointsMm.size.toDouble()
        mx *= invN; my *= invN; mz *= invN

        // 3x3 covariance matrix (symmetric)
        var sxx = 0.0; var sxy = 0.0; var sxz = 0.0
        var syy = 0.0; var syz = 0.0; var szz = 0.0
        for (p in pointsMm) {
            val dx = p[0] - mx
            val dy = p[1] - my
            val dz = p[2] - mz
            sxx += dx * dx; sxy += dx * dy; sxz += dx * dz
            syy += dy * dy; syz += dy * dz; szz += dz * dz
        }

        val eig = smallestEigenvector3x3(sxx, sxy, sxz, syy, syz, szz) ?: return null
        val nx = eig[0]; val ny = eig[1]; val nz = eig[2]
        val dMm = nx * mx + ny * my + nz * mz
        if (abs(dMm) < 5.0) return null

        val resid = DoubleArray(pointsMm.size) { i ->
            val p = pointsMm[i]
            abs(nx * p[0] + ny * p[1] + nz * p[2] - dMm)
        }
        resid.sort()
        val med = resid[resid.size / 2]
        return LaserPlaneModel(nx, ny, nz, dMm, med)
    }

    /** Triangulate recovered CNN pixels `[u0, v0, ...]` onto the capture-time laser plane (mm). */
    fun triangulateRecoveryPixels(
        pixelsCnn: FloatArray,
        intr: IntrinsicsModel,
        plane: LaserPlaneModel,
        cnnW: Int = LaserCnnNpu.CNN_W,
        cnnH: Int = LaserCnnNpu.CNN_H,
    ): FloatArray = triangulateRecoveryPixels(pixelsCnn, intr, plane, cnnW, cnnH, rsTwist = null)

    internal fun triangulateRecoveryPixels(
        pixelsCnn: FloatArray,
        intr: IntrinsicsModel,
        plane: LaserPlaneModel,
        cnnW: Int = LaserCnnNpu.CNN_W,
        cnnH: Int = LaserCnnNpu.CNN_H,
        rsTwist: LaserRollingShutter.FrameTwist?,
    ): FloatArray {
        val count = pixelsCnn.size / 2
        if (count <= 0) return FloatArray(0)
        val sx = intr.srcW.toDouble() / cnnW.toDouble()
        val sy = intr.srcH.toDouble() / cnnH.toDouble()
        val out = FloatArray(count * 3)
        val rsMid3 = if (rsTwist != null) DoubleArray(3) else null
        var kept = 0
        for (i in 0 until count) {
            val uSrc = (pixelsCnn[i * 2].toDouble() + 0.5) * sx - 0.5
            val vSrc = (pixelsCnn[i * 2 + 1].toDouble() + 0.5) * sy - 0.5
            val ray = undistortPixelToRay(uSrc, vSrc, intr)
            val denom = plane.nx * ray[0] + plane.ny * ray[1] + plane.nz
            if (abs(denom) < 1e-6) continue
            val zMm = plane.dMm / denom
            if (!zMm.isFinite() || zMm < 80.0 || zMm > 1100.0) continue
            var xMm = ray[0] * zMm
            var yMm = ray[1] * zMm
            var zOutMm = zMm
            if (!xMm.isFinite() || !yMm.isFinite()) continue
            if (rsTwist != null && rsMid3 != null) {
                val dt = rsTwist.rowDtFromPixelRow(vSrc)
                rsTwist.forwardPreRsToMid(xMm, yMm, zMm, dt, 1000.0, rsMid3)
                xMm = rsMid3[0]; yMm = rsMid3[1]; zOutMm = rsMid3[2]
            }
            val b = kept * 3
            out[b] = xMm.toFloat()
            out[b + 1] = yMm.toFloat()
            out[b + 2] = zOutMm.toFloat()
            kept++
        }
        return if (kept == count) out else out.copyOf(kept * 3)
    }

    fun projectCameraToPixel(x: Double, y: Double, z: Double, intr: IntrinsicsModel): DoubleArray {
        val xn = x / z
        val yn = y / z
        val k1 = intr.dist.getOrElse(0) { 0.0 }
        val k2 = intr.dist.getOrElse(1) { 0.0 }
        val p1 = intr.dist.getOrElse(2) { 0.0 }
        val p2 = intr.dist.getOrElse(3) { 0.0 }
        val k3 = intr.dist.getOrElse(4) { 0.0 }
        val r2 = xn * xn + yn * yn
        val r4 = r2 * r2
        val radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2
        val xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        val yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        return doubleArrayOf(intr.fx * xd + intr.cx, intr.fy * yd + intr.cy)
    }

    fun undistortPixelToRay(u: Double, v: Double, intr: IntrinsicsModel): DoubleArray {
        val xd = (u - intr.cx) / intr.fx
        val yd = (v - intr.cy) / intr.fy
        val k1 = intr.dist.getOrElse(0) { 0.0 }
        val k2 = intr.dist.getOrElse(1) { 0.0 }
        val p1 = intr.dist.getOrElse(2) { 0.0 }
        val p2 = intr.dist.getOrElse(3) { 0.0 }
        val k3 = intr.dist.getOrElse(4) { 0.0 }
        var x = xd
        var y = yd
        for (iter in 0 until 6) {
            val r2 = x * x + y * y
            val r4 = r2 * r2
            val radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2
            val dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            val dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            if (abs(radial) < 1e-6) break
            x = (xd - dx) / radial
            y = (yd - dy) / radial
        }
        return doubleArrayOf(x, y)
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    private data class CsvFrameRow(
        val frame: Int,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val omegaX: Double = 0.0,
        val omegaY: Double = 0.0,
        val omegaZ: Double = 0.0,
        val velX: Double = 0.0,
        val velY: Double = 0.0,
        val velZ: Double = 0.0,
        val skewSec: Double = 0.0,
    )

    private data class PendingRecovery(
        val frame: Int,
        val intr: IntrinsicsModel,
        val pixelsCnn: FloatArray,
        val rsTwist: LaserRollingShutter.FrameTwist? = null,
    )

    private fun parseCsvRows(csv: File): List<CsvFrameRow> {
        val out = ArrayList<CsvFrameRow>()
        csv.bufferedReader().use { br ->
            val hdr = br.readLine()?.split(',') ?: return out
            val iFrame = hdr.indexOf("frame")
            val iFx = hdr.indexOf("fx")
            val iFy = hdr.indexOf("fy")
            val iCx = hdr.indexOf("cx")
            val iCy = hdr.indexOf("cy")
            val iOmX = hdr.indexOf("omega_x")
            val iOmY = hdr.indexOf("omega_y")
            val iOmZ = hdr.indexOf("omega_z")
            val iVelX = hdr.indexOf("vel_x")
            val iVelY = hdr.indexOf("vel_y")
            val iVelZ = hdr.indexOf("vel_z")
            val iSkew = hdr.indexOf("skew_s")
            if (iFrame < 0) return out
            while (true) {
                val line = br.readLine() ?: break
                if (line.isBlank()) continue
                val cols = line.split(',')
                val idx = cols.getOrNull(iFrame)?.trim()?.toIntOrNull() ?: continue
                val fx = if (iFx >= 0) cols.getOrNull(iFx)?.trim()?.toDoubleOrNull() ?: Double.NaN else Double.NaN
                val fy = if (iFy >= 0) cols.getOrNull(iFy)?.trim()?.toDoubleOrNull() ?: Double.NaN else Double.NaN
                val cx = if (iCx >= 0) cols.getOrNull(iCx)?.trim()?.toDoubleOrNull() ?: Double.NaN else Double.NaN
                val cy = if (iCy >= 0) cols.getOrNull(iCy)?.trim()?.toDoubleOrNull() ?: Double.NaN else Double.NaN
                val ox = if (iOmX >= 0) cols.getOrNull(iOmX)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                val oy = if (iOmY >= 0) cols.getOrNull(iOmY)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                val oz = if (iOmZ >= 0) cols.getOrNull(iOmZ)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                val vx = if (iVelX >= 0) cols.getOrNull(iVelX)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                val vy = if (iVelY >= 0) cols.getOrNull(iVelY)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                val vz = if (iVelZ >= 0) cols.getOrNull(iVelZ)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                val skew = if (iSkew >= 0) cols.getOrNull(iSkew)?.trim()?.toDoubleOrNull() ?: 0.0 else 0.0
                out += CsvFrameRow(idx, fx, fy, cx, cy, ox, oy, oz, vx, vy, vz, skew)
            }
        }
        return out
    }

    private fun buildIntrinsics(
        row: CsvFrameRow,
        infoSrcW: Int,
        infoSrcH: Int,
        dist: DoubleArray,
    ): IntrinsicsModel? {
        if (!row.fx.isFinite() || !row.fy.isFinite() || !row.cx.isFinite() || !row.cy.isFinite()) return null
        if (row.fx <= 10.0 || row.fy <= 10.0) return null
        val w = if (infoSrcW > 0) infoSrcW else max(640, (row.cx * 2.0).toInt())
        val h = if (infoSrcH > 0) infoSrcH else max(480, (row.cy * 2.0).toInt())
        return IntrinsicsModel(row.fx, row.fy, row.cx, row.cy, w, h, dist)
    }

    /**
     * Pure-math red vs green laser hue detector used when `meta.json` specifies
     * `"laser_color": "auto"` (`P1-34`). Projects recorded 3D `laser/<frame>.f32` points into the
     * decoded `laser_img` ARGB frame and compares local green vs red excess ridge prominence.
     */
    internal fun detectLaserIsGreenFromArgb(
        argb: IntArray,
        imgW: Int,
        imgH: Int,
        rawPointsMm: FloatArray,
        intr: IntrinsicsModel,
    ): Boolean {
        val ridgeSums = DoubleArray(2)
        val rawSums = DoubleArray(2)
        accumulateAutoColorExcess(argb, imgW, imgH, rawPointsMm, intr, ridgeSums, rawSums)
        val rScore = if (ridgeSums[0] + ridgeSums[1] > 1.0) ridgeSums[0] else rawSums[0]
        val gScore = if (ridgeSums[0] + ridgeSums[1] > 1.0) ridgeSums[1] else rawSums[1]
        return gScore > rScore * 1.15 && gScore > 50.0
    }

    private fun accumulateAutoColorExcess(
        argb: IntArray,
        imgW: Int,
        imgH: Int,
        rawPointsMm: FloatArray,
        intr: IntrinsicsModel,
        outRidgeRedGreen: DoubleArray,
        outRawRedGreen: DoubleArray,
    ) {
        val n = rawPointsMm.size / 3
        if (n <= 0 || imgW < 16 || imgH < 16 || argb.size < imgW * imgH) return
        val sx = imgW.toDouble() / intr.srcW.toDouble()
        val sy = imgH.toDouble() / intr.srcH.toDouble()
        val step = max(1, n / 200)
        val flank = 6

        fun redEx(x: Int, y: Int): Int {
            val p = argb[y * imgW + x]
            val r = (p ushr 16) and 0xff
            val g = (p ushr 8) and 0xff
            val b = p and 0xff
            return max(0, r - max(g, b))
        }
        fun greenEx(x: Int, y: Int): Int {
            val p = argb[y * imgW + x]
            val r = (p ushr 16) and 0xff
            val g = (p ushr 8) and 0xff
            val b = p and 0xff
            return max(0, g - max(r, b))
        }

        var i = 0
        while (i < n) {
            val b = i * 3
            val x = rawPointsMm[b].toDouble()
            val y = rawPointsMm[b + 1].toDouble()
            val z = rawPointsMm[b + 2].toDouble()
            i += step
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 1e-3) continue
            val uv = projectCameraToPixel(x, y, z, intr)
            val ix = kotlin.math.round((uv[0] + 0.5) * sx - 0.5).toInt()
            val iy = kotlin.math.round((uv[1] + 0.5) * sy - 0.5).toInt()
            if (ix < 1 || ix >= imgW - 1 || iy < 1 || iy >= imgH - 1) continue

            var peakR = 0
            var peakG = 0
            for (dy in -1..1) {
                for (dx in -1..1) {
                    val re = redEx(ix + dx, iy + dy)
                    val ge = greenEx(ix + dx, iy + dy)
                    if (re > peakR) peakR = re
                    if (ge > peakG) peakG = ge
                }
            }
            val xl = max(0, ix - flank)
            val xr = min(imgW - 1, ix + flank)
            val yu = max(0, iy - flank)
            val yd = min(imgH - 1, iy + flank)
            val bgR = min(max(redEx(xl, iy), redEx(xr, iy)), max(redEx(ix, yu), redEx(ix, yd)))
            val bgG = min(max(greenEx(xl, iy), greenEx(xr, iy)), max(greenEx(ix, yu), greenEx(ix, yd)))
            outRidgeRedGreen[0] += max(0, peakR - bgR).toDouble()
            outRidgeRedGreen[1] += max(0, peakG - bgG).toDouble()
            outRawRedGreen[0] += peakR.toDouble()
            outRawRedGreen[1] += peakG.toDouble()
        }
    }

    private fun accumulateAutoColorExcessGlobal(
        argb: IntArray,
        imgW: Int,
        imgH: Int,
        outRidgeRedGreen: DoubleArray,
    ) {
        if (imgW < 20 || imgH < 20 || argb.size < imgW * imgH) return
        val flank = 6
        fun redEx(x: Int, y: Int): Int {
            val p = argb[y * imgW + x]
            val r = (p ushr 16) and 0xff; val g = (p ushr 8) and 0xff; val b = p and 0xff
            return max(0, r - max(g, b))
        }
        fun greenEx(x: Int, y: Int): Int {
            val p = argb[y * imgW + x]
            val r = (p ushr 16) and 0xff; val g = (p ushr 8) and 0xff; val b = p and 0xff
            return max(0, g - max(r, b))
        }
        var y = flank
        while (y < imgH - flank) {
            var x = flank
            while (x < imgW - flank) {
                val re = redEx(x, y)
                if (re >= 35) {
                    val bgR = min(max(redEx(x - flank, y), redEx(x + flank, y)), max(redEx(x, y - flank), redEx(x, y + flank)))
                    val rr = re - bgR
                    if (rr >= 25) outRidgeRedGreen[0] += rr.toDouble()
                }
                val ge = greenEx(x, y)
                if (ge >= 35) {
                    val bgG = min(max(greenEx(x - flank, y), greenEx(x + flank, y)), max(greenEx(x, y - flank), greenEx(x, y + flank)))
                    val gg = ge - bgG
                    if (gg >= 25) outRidgeRedGreen[1] += gg.toDouble()
                }
                x += 2
            }
            y += 2
        }
    }

    private fun resolveLaserIsGreen(
        sessionDir: File,
        imgDir: File,
        laserDir: File,
        rows: List<CsvFrameRow>,
        infoSrcW: Int,
        infoSrcH: Int,
        distCoeffs: DoubleArray,
    ): Boolean {
        val meta = File(sessionDir, "meta.json")
        if (meta.isFile) {
            val col = runCatching { JSONObject(meta.readText()).optString("laser_color", "") }.getOrDefault("")
            if (col.equals("green", ignoreCase = true)) return true
            if (col.equals("red", ignoreCase = true)) return false
        }

        if (nativeSuperVinsReady) {
            val autoGreen = runCatching {
                val scores4 = DoubleArray(4)
                var sampled = 0
                for (row in rows) {
                    if (sampled >= 8) break
                    val jpg = File(imgDir, "f%05d.jpg".format(Locale.US, row.frame))
                    val f32 = File(laserDir, "f%05d.f32".format(Locale.US, row.frame))
                    if (!jpg.isFile || !f32.isFile || f32.length() < 48L) continue
                    val intr = buildIntrinsics(row, infoSrcW, infoSrcH, distCoeffs) ?: continue
                    if (NativeLib.nativeLaserCnnAutoColorAccumulate(jpg.absolutePath, f32.absolutePath, intr.toDoubleArray11(), scores4)) {
                        sampled++
                    }
                }
                if (sampled == 0) {
                    var globalFrames = 0
                    for (row in rows) {
                        if (globalFrames >= 4) break
                        val jpg = File(imgDir, "f%05d.jpg".format(Locale.US, row.frame))
                        if (!jpg.isFile) continue
                        if (NativeLib.nativeLaserCnnAutoColorAccumulate(jpg.absolutePath, null, null, scores4)) {
                            globalFrames++
                        }
                    }
                }
                if (sampled > 0 || scores4[2] + scores4[3] > 0.0) {
                    val rScore = if (scores4[0] + scores4[1] > 1.0) scores4[0] else scores4[2]
                    val gScore = if (scores4[0] + scores4[1] > 1.0) scores4[1] else scores4[3]
                    gScore > rScore * 1.15 && gScore > 50.0
                } else null
            }.getOrNull()
            if (autoGreen != null) return autoGreen
        }

        // `laser_color == "auto"` (or unspecified): auto-detect dominant green vs red laser excess
        // along projected `laser/*.f32` points on the first few `laser_img` frames (`P1-34`).
        val ridgeSums = DoubleArray(2)
        val rawSums = DoubleArray(2)
        var sampledFrames = 0
        val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }

        for (row in rows) {
            if (sampledFrames >= 8) break
            val jpg = File(imgDir, "f%05d.jpg".format(Locale.US, row.frame))
            val f32 = File(laserDir, "f%05d.f32".format(Locale.US, row.frame))
            if (!jpg.isFile || !f32.isFile || f32.length() < 48L) continue
            val intr = buildIntrinsics(row, infoSrcW, infoSrcH, distCoeffs) ?: continue
            val rawMm = readFloatTriples(f32)
            if (rawMm.size < 12) continue
            val bmp = runCatching { BitmapFactory.decodeFile(jpg.absolutePath, opts) }.getOrNull() ?: continue
            try {
                val bw = bmp.width
                val bh = bmp.height
                if (bw >= 16 && bh >= 16) {
                    val argb = IntArray(bw * bh)
                    bmp.getPixels(argb, 0, bw, 0, 0, bw, bh)
                    accumulateAutoColorExcess(argb, bw, bh, rawMm, intr, ridgeSums, rawSums)
                    sampledFrames++
                }
            } finally {
                bmp.recycle()
            }
        }

        if (sampledFrames == 0) {
            var globalFrames = 0
            for (row in rows) {
                if (globalFrames >= 4) break
                val jpg = File(imgDir, "f%05d.jpg".format(Locale.US, row.frame))
                if (!jpg.isFile) continue
                val bmp = runCatching { BitmapFactory.decodeFile(jpg.absolutePath, opts) }.getOrNull() ?: continue
                try {
                    val bw = bmp.width
                    val bh = bmp.height
                    if (bw >= 20 && bh >= 20) {
                        val argb = IntArray(bw * bh)
                        bmp.getPixels(argb, 0, bw, 0, 0, bw, bh)
                        accumulateAutoColorExcessGlobal(argb, bw, bh, ridgeSums)
                        globalFrames++
                    }
                } finally {
                    bmp.recycle()
                }
            }
        }

        val rScore = if (ridgeSums[0] + ridgeSums[1] > 1.0) ridgeSums[0] else rawSums[0]
        val gScore = if (ridgeSums[0] + ridgeSums[1] > 1.0) ridgeSums[1] else rawSums[1]
        val detectedGreen = gScore > rScore * 1.15 && gScore > 50.0
        runCatching {
            Log.i(
                TAG,
                "${sessionDir.name}: laser_color=auto detected ${if (detectedGreen) "GREEN" else "RED"} (G=${String.format(Locale.US, "%.0f", gScore)}, R=${String.format(Locale.US, "%.0f", rScore)}, frames=$sampledFrames)",
            )
        }
        return detectedGreen
    }

    private fun readLaserImgSrcSize(imgDir: File): Pair<Int, Int> {
        val info = File(imgDir, "info.json")
        if (!info.isFile) return 0 to 0
        return runCatching {
            val j = JSONObject(info.readText())
            j.optInt("src_w", 0) to j.optInt("src_h", 0)
        }.getOrDefault(0 to 0)
    }

    private fun loadDistortionCoeffs(filesDir: File, sessionDir: File): DoubleArray {
        val candidates = listOf(
            File(sessionDir, "live_intrinsics.json"),
            File(filesDir, "live_intrinsics.json"),
            File(filesDir, "laser_plane.json"),
        )
        for (f in candidates) {
            if (!f.isFile) continue
            val parsed = runCatching {
                val root = JSONObject(f.readText())
                val arr = root.optJSONArray("dist") ?: root.optJSONObject("k")?.optJSONArray("dist")
                if (arr != null && arr.length() >= 4) {
                    DoubleArray(5) { idx -> if (idx < arr.length()) arr.optDouble(idx, 0.0) else 0.0 }
                } else null
            }.getOrNull()
            if (parsed != null) return parsed
        }
        return DoubleArray(5)
    }

    private fun readFloatTriples(file: File): FloatArray {
        val raw = file.readBytes()
        val n = raw.size / 12
        if (n <= 0) return FloatArray(0)
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        val out = FloatArray(n * 3)
        for (i in 0 until n * 3) out[i] = bb.float
        return out
    }

    private fun writeFloatTriples(file: File, pts: FloatArray) {
        val bb = ByteBuffer.allocate(pts.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in pts) bb.putFloat(v)
        file.writeBytes(bb.array())
    }

    private fun readCachedReport(outDir: File, imgCount: Int): SessionResult? {
        val rep = File(outDir, REPORT_FILE_NAME)
        if (!rep.isFile) return null
        return runCatching {
            val j = JSONObject(rep.readText())
            if (j.optInt("img_count", -1) != imgCount) return null
            if (j.optInt("version", 0) != REPORT_VERSION) return null
            SessionResult(
                outputDir = outDir,
                backend = j.optString("backend", "QNN-HTP"),
                processedFrames = j.optInt("processed_frames", 0),
                totalFrames = j.optInt("total_frames", 0),
                inputPoints = j.optInt("input_points", 0),
                keptPoints = j.optInt("kept_points", 0),
                removedPoints = j.optInt("removed_points", 0),
                recoveredPoints = j.optInt("recovered_points", 0),
                totalInferMs = j.optDouble("total_infer_ms", 0.0),
                wallMs = j.optDouble("wall_ms", 0.0),
                planeRecovered = j.optBoolean("plane_recovered", false),
            )
        }.getOrNull()
    }

    private fun writeCachedReport(outDir: File, imgCount: Int, r: SessionResult) {
        runCatching {
            val j = JSONObject()
                .put("version", REPORT_VERSION)
                .put("img_count", imgCount)
                .put("backend", r.backend)
                .put("processed_frames", r.processedFrames)
                .put("total_frames", r.totalFrames)
                .put("input_points", r.inputPoints)
                .put("kept_points", r.keptPoints)
                .put("removed_points", r.removedPoints)
                .put("recovered_points", r.recoveredPoints)
                .put("total_infer_ms", r.totalInferMs)
                .put("wall_ms", r.wallMs)
                .put("plane_recovered", r.planeRecovered)
            File(outDir, REPORT_FILE_NAME).writeText(j.toString(2))
        }
    }

    /** Symmetric 3x3 Jacobi eigensolver returning the unit eigenvector of the smallest eigenvalue. */
    private fun smallestEigenvector3x3(
        a00: Double, a01: Double, a02: Double,
        a11: Double, a12: Double, a22: Double,
    ): DoubleArray? {
        val a = arrayOf(
            doubleArrayOf(a00, a01, a02),
            doubleArrayOf(a01, a11, a12),
            doubleArrayOf(a02, a12, a22),
        )
        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (iter in 0 until 24) {
            var p = 0; var q = 1
            var maxOff = abs(a[0][1])
            if (abs(a[0][2]) > maxOff) { maxOff = abs(a[0][2]); p = 0; q = 2 }
            if (abs(a[1][2]) > maxOff) { maxOff = abs(a[1][2]); p = 1; q = 2 }
            if (maxOff < 1e-12) break

            val diff = a[q][q] - a[p][p]
            val t = if (abs(a[p][q]) < 1e-30) 0.0 else {
                val phi = diff / (2.0 * a[p][q])
                val s = if (phi >= 0.0) 1.0 / (phi + sqrt(1.0 + phi * phi)) else -1.0 / (-phi + sqrt(1.0 + phi * phi))
                s
            }
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c
            val app = a[p][p]
            val aqq = a[q][q]
            val apq = a[p][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0
            a[q][p] = 0.0
            for (r in 0..2) {
                if (r != p && r != q) {
                    val arp = a[r][p]
                    val arq = a[r][q]
                    a[r][p] = c * arp - s * arq
                    a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq
                    a[q][r] = a[r][q]
                }
                val vrp = v[r][p]
                val vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
            }
        }
        var minIdx = 0
        if (a[1][1] < a[minIdx][minIdx]) minIdx = 1
        if (a[2][2] < a[minIdx][minIdx]) minIdx = 2
        val nx = v[0][minIdx]
        val ny = v[1][minIdx]
        val nz = v[2][minIdx]
        val norm = sqrt(nx * nx + ny * ny + nz * nz)
        if (!norm.isFinite() || norm < 1e-12) return null
        return doubleArrayOf(nx / norm, ny / norm, nz / norm)
    }
}
