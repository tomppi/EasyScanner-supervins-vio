package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Coordinates live half-res (`160x120`, ~77 ms / 13 FPS on Hexagon HTP NPU) CREStereo metric depth
 * across EasyScanner's main scanning pipeline:
 *
 *  1. **Foreground cluster segmentation**: finds the nearest dense object depth cluster `[zNearM, zFarM]`
 *     ignoring background walls/tables and isolated noise specks, and produces a hole-filled `320x240`
 *     binary foreground mask.
 *  2. **Harmonic-mean metric autofocus**: computes optimal lens focus diopters
 *     `D_opt = 0.5 * (1/zNear + 1/zFar)` (from CREStereo in normal light or nearest-cluster stereo laser
 *     in dark laser exposure) with hysteresis deadband.
 *  3. **3D world-space object volume (`ObjectVolume3D`)**: back-projects foreground pixels through the
 *     active VIO pose to auto-fit and lock a 3D world AABB around the scanned object so dark-exposure
 *     laser sweeps remain gated to the object even when CREStereo cannot see dark room texture.
 *  4. **Laser foreground + specular-ghost gating**: filters `LASER_CAM` points in-place so only laser
 *     stripes landing on the foreground object (and agreeing with local stereo surface depth) are kept.
 *  5. **Instant Splat foreground masks (`masks/<name>.png`) & metric `stereo_init.ply` point cloud**.
 */
class StereoDepthEngine {

    companion object {
        private const val TAG = "StereoDepthEngine"
        const val W = CreStereoRunner.WIDTH
        const val H = CreStereoRunner.HEIGHT
        const val PIXELS = W * H

        // Depth histogram for nearest dense foreground cluster detection (0.08m .. 2.50m, 2 cm bins).
        private const val HIST_MIN_M = 0.08f
        private const val HIST_MAX_M = 2.50f
        private const val HIST_BIN_M = 0.02f
        private const val HIST_BINS = 122

        /**
         * Segments the nearest dense foreground object cluster from a `320x240` metric depth map.
         * Returns null when too few valid depth pixels exist (e.g. dark laser exposure).
         */
        fun segmentForeground(
            depthMeters: FloatArray,
            w: Int = W,
            h: Int = H,
            frontPadM: Float = 0.06f,
            backPadM: Float = 0.16f,
        ): ForegroundResult? {
            val n = w * h
            if (depthMeters.size < n) return null

            val hist = FloatArray(HIST_BINS)
            var totalWeight = 0f
            var validCenter = 0

            // Weight pixels inside the central 70% ROI higher so the framed object dominates over corners.
            val x0 = (w * 0.12f).toInt()
            val x1 = (w * 0.88f).toInt()
            val y0 = (h * 0.12f).toInt()
            val y1 = (h * 0.88f).toInt()
            val cx = w * 0.5f
            val cy = h * 0.5f
            val invRx = 1f / max(1f, w * 0.5f)
            val invRy = 1f / max(1f, h * 0.5f)

            for (y in y0 until y1) {
                val dy = (y - cy) * invRy
                val row = y * w
                for (x in x0 until x1) {
                    val z = depthMeters[row + x]
                    if (!z.isFinite() || z < HIST_MIN_M || z > HIST_MAX_M) continue
                    val bin = ((z - HIST_MIN_M) / HIST_BIN_M).toInt().coerceIn(0, HIST_BINS - 1)
                    val dx = (x - cx) * invRx
                    val weight = 1.0f / (1.0f + 1.5f * (dx * dx + dy * dy))
                    hist[bin] += weight
                    totalWeight += weight
                    validCenter++
                }
            }
            if (validCenter < n / 25 || totalWeight <= 0f) return null

            // Smooth histogram with a [0.25, 0.5, 0.25] kernel to prevent narrow bin splits.
            val smooth = FloatArray(HIST_BINS)
            for (i in 0 until HIST_BINS) {
                val prev = if (i > 0) hist[i - 1] else hist[i]
                val next = if (i + 1 < HIST_BINS) hist[i + 1] else hist[i]
                smooth[i] = 0.25f * prev + 0.5f * hist[i] + 0.25f * next
            }

            // Pick the NEAREST dense peak (>= 3% of total weighted samples, or fallback to global max).
            val minPeakWeight = totalWeight * 0.03f
            var peakBin = -1
            var maxVal = -1f
            var maxBin = 0
            for (i in 0 until HIST_BINS) {
                if (smooth[i] > maxVal) {
                    maxVal = smooth[i]
                    maxBin = i
                }
                if (peakBin < 0 && smooth[i] >= minPeakWeight) {
                    val leftOk = i == 0 || smooth[i] >= smooth[i - 1]
                    val rightOk = i == HIST_BINS - 1 || smooth[i] >= smooth[i + 1]
                    if (leftOk && rightOk) {
                        peakBin = i
                    }
                }
            }
            if (peakBin < 0) peakBin = maxBin

            val peakZ = HIST_MIN_M + (peakBin + 0.5f) * HIST_BIN_M

            // Walk down both sides of the foreground peak until valley (< 20% of peak height) or pad limit.
            val valleyThresh = smooth[peakBin] * 0.20f
            var loBin = peakBin
            while (loBin > 0 && smooth[loBin - 1] >= valleyThresh &&
                (peakZ - (HIST_MIN_M + loBin * HIST_BIN_M)) < frontPadM
            ) {
                loBin--
            }
            var hiBin = peakBin
            while (hiBin + 1 < HIST_BINS && smooth[hiBin + 1] >= valleyThresh &&
                ((HIST_MIN_M + (hiBin + 1) * HIST_BIN_M) - peakZ) < backPadM
            ) {
                hiBin++
            }

            val zNear = (HIST_MIN_M + loBin * HIST_BIN_M - 0.03f).coerceAtLeast(HIST_MIN_M)
            val zFar = (HIST_MIN_M + (hiBin + 1) * HIST_BIN_M + 0.04f).coerceAtMost(HIST_MAX_M)

            // Raw foreground mask + 1-pass 3x3 morphological closing (dilate then erode) to fill holes.
            val raw = BooleanArray(n)
            var fgSum = 0.0
            var fgCount = 0
            var minX = w
            var maxX = -1
            var minY = h
            var maxY = -1
            for (y in 0 until h) {
                val row = y * w
                for (x in 0 until w) {
                    val z = depthMeters[row + x]
                    if (z.isFinite() && z in zNear..zFar) {
                        raw[row + x] = true
                    }
                }
            }
            val dil = BooleanArray(n)
            for (y in 1 until h - 1) {
                val row = y * w
                for (x in 1 until w - 1) {
                    val hit = raw[row + x] || raw[row + x - 1] || raw[row + x + 1] ||
                        raw[row - w + x] || raw[row + w + x]
                    dil[row + x] = hit
                }
            }
            val closed = BooleanArray(n)
            for (y in 1 until h - 1) {
                val row = y * w
                for (x in 1 until w - 1) {
                    val keep = dil[row + x] && dil[row + x - 1] && dil[row + x + 1] &&
                        dil[row - w + x] && dil[row + w + x]
                    if (keep) {
                        closed[row + x] = true
                        val z = depthMeters[row + x]
                        if (z.isFinite() && z in zNear..zFar) {
                            fgSum += z
                            fgCount++
                        }
                        if (x < minX) minX = x
                        if (x > maxX) maxX = x
                        if (y < minY) minY = y
                        if (y > maxY) maxY = y
                    }
                }
            }
            if (fgCount < n / 40) return null

            val zMean = (fgSum / fgCount).toFloat()
            val optDiopters = harmonicFocusDiopters(zNear, zFar)
            val fgPct = 100.0 * fgCount / n.toDouble()
            return ForegroundResult(
                zNearM = zNear,
                zFarM = zFar,
                zPeakM = peakZ,
                zMeanM = zMean,
                optimalDiopters = optDiopters,
                fgFractionPct = fgPct,
                mask = closed,
                bboxMinX = minX,
                bboxMaxX = maxX,
                bboxMinY = minY,
                bboxMaxY = maxY,
            )
        }

        /**
         * Harmonic-mean optimal focus diopters: DoF is symmetric in diopters (1/Z),
         * so `0.5 * (1/zNear + 1/zFar)` keeps both the front and back of the object sharp.
         */
        fun harmonicFocusDiopters(zNearM: Float, zFarM: Float, maxDiopters: Float = 10f): Float {
            val zn = zNearM.coerceAtLeast(0.08f)
            val zf = max(zn, zFarM)
            return (0.5f * (1f / zn + 1f / zf)).coerceIn(0.15f, maxDiopters)
        }

        /**
         * Computes closest-point focus diopters directly from camera-frame `LASER_CAM` 3D points
         * (millimetres) — works in pitch-black `1/500s` laser exposure!
         *
         * Always tracks the **closest real laser point** inside `[80 mm .. maxDepthM]`: skips only
         * isolated 1–4 pixel near specular glints by requiring a tight `minFront` cluster (`3..5`
         * points within `max(15 mm, 4% of z)`), then focuses directly on that closest front
         * (`1 / zClosest`) without pulling focus backward toward sloped tabletops or distant walls.
         */
        fun focusDioptersFromLaserCamMm(
            laserCamMm: FloatArray,
            pointCount: Int,
            maxDiopters: Float = 10f,
            maxDepthM: Float = 1.20f,
        ): Pair<Float, Float>? {
            if (pointCount < 3 || laserCamMm.size < pointCount * 3) return null
            val maxZ = maxDepthM.coerceIn(0.25f, 2.50f)
            val zs = FloatArray(pointCount)
            var n = 0
            for (i in 0 until pointCount) {
                val zM = laserCamMm[i * 3 + 2] * 0.001f
                if (zM.isFinite() && zM in 0.08f..maxZ) {
                    zs[n++] = zM
                }
            }
            if (n < 3) return null
            zs.sort(0, n)
            // Require only 3..5 contiguous laser points within ±15 mm (or 4% of depth) so even a
            // tiny closest corner/tip always wins over a tabletop or wall behind it, while 1–4
            // stray specular glints are still rejected cleanly.
            val minFront = when {
                n >= 120 -> 5
                n >= 20 -> 4
                else -> 3
            }.coerceAtMost(n)
            var frontStart = -1
            var frontEnd = -1
            for (i in 0..(n - minFront)) {
                val z0 = zs[i]
                val band = max(0.015f, z0 * 0.04f)
                if (zs[i + minFront - 1] <= z0 + band) {
                    var j = i + minFront
                    val capEnd = min(n, i + 12)
                    while (j < capEnd && zs[j] <= z0 + band) j++
                    frontStart = i
                    frontEnd = j
                    break
                }
            }
            val zClosest = if (frontStart >= 0) {
                zs[frontStart + (frontEnd - frontStart) / 2]
            } else {
                val fallbackIdx = if (n >= 20) min(n - 1, 3) else 0
                zs[fallbackIdx]
            }
            val diopters = (1f / zClosest.coerceAtLeast(0.08f)).coerceIn(0.15f, maxDiopters)
            return diopters to zClosest
        }

        /**
         * Un-rectifies a `rectW x rectH` Rectified-Left binary foreground mask (`fg.mask`) back into
         * raw Wide camera sensor coordinates `(wideW x wideH)` using [rectInfo] and Wide intrinsics
         * [wideK] (`[fx, fy, cx, cy]` at `wideW x wideH`). Handles arbitrary 90-degree camera-stack
         * rectification rotations (`rWideFromRectL`), UW-to-Wide baseline parallax (`tWideFromRectL`)
         * at [refDepthM], and optional Wide Brown-Conrady distortion [wideD] (P2-26).
         */
        fun projectRectMaskToWide(
            fgMask: BooleanArray,
            rectInfo: CreStereoRunner.RectifyInfo,
            wideK: DoubleArray,
            wideW: Int,
            wideH: Int,
            refDepthM: Double = 0.50,
            wideD: DoubleArray? = null,
            rectW: Int = W,
            rectH: Int = H,
        ): BooleanArray {
            if (wideW <= 0 || wideH <= 0) return BooleanArray(0)
            val out = BooleanArray(wideW * wideH)
            if (wideK.size < 4 || fgMask.size < rectW * rectH || rectInfo.fRectPx <= 1.0) return out
            val fx = wideK[0]
            val fy = wideK[1]
            val cx = wideK[2]
            val cy = wideK[3]
            if (!fx.isFinite() || !fy.isFinite() || fx <= 1.0 || fy <= 1.0) return out

            val invFx = 1.0 / fx
            val invFy = 1.0 / fy
            val fRect = rectInfo.fRectPx
            val rectCx = rectW * 0.5
            val rectCy = rectH * 0.5
            val r = rectInfo.rWideFromRectL
            val t = rectInfo.tWideFromRectL
            val useParallax = refDepthM.isFinite() && refDepthM > 0.05 &&
                (abs(t[0]) > 1e-6 || abs(t[1]) > 1e-6 || abs(t[2]) > 1e-6)
            val zRef = if (useParallax) refDepthM else 1.0
            val tx = if (useParallax) t[0] else 0.0
            val ty = if (useParallax) t[1] else 0.0
            val tz = if (useParallax) t[2] else 0.0

            val k1 = wideD?.getOrElse(0) { 0.0 } ?: 0.0
            val k2 = wideD?.getOrElse(1) { 0.0 } ?: 0.0
            val p1 = wideD?.getOrElse(2) { 0.0 } ?: 0.0
            val p2 = wideD?.getOrElse(3) { 0.0 } ?: 0.0
            val k3 = wideD?.getOrElse(4) { 0.0 } ?: 0.0
            val hasDist = abs(k1) > 1e-9 || abs(k2) > 1e-9 || abs(p1) > 1e-9 || abs(p2) > 1e-9 || abs(k3) > 1e-9

            for (vw in 0 until wideH) {
                val yd = (vw - cy) * invFy
                val outRow = vw * wideW
                for (uw in 0 until wideW) {
                    val xd = (uw - cx) * invFx
                    var xn = xd
                    var yn = yd
                    if (hasDist) {
                        // 3 fixed-point undistortion iterations (accurate to < 0.05 px on Wide).
                        for (iter in 0 until 3) {
                            val r2 = xn * xn + yn * yn
                            val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                            if (radial <= 0.1) break
                            val dx = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                            val dy = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                            xn = (xd - dx) / radial
                            yn = (yd - dy) / radial
                        }
                    }
                    val dxW = xn * zRef - tx
                    val dyW = yn * zRef - ty
                    val dzW = zRef - tz
                    // X_rectL = R_wide_from_rectL^T * (X_wide - t_wide_from_rectL)
                    val xr = r[0] * dxW + r[3] * dyW + r[6] * dzW
                    val yr = r[1] * dxW + r[4] * dyW + r[7] * dzW
                    val zr = r[2] * dxW + r[5] * dyW + r[8] * dzW
                    if (zr <= 1e-4) continue
                    val ur = (fRect * (xr / zr) + rectCx).roundToInt()
                    val vr = (fRect * (yr / zr) + rectCy).roundToInt()
                    if (ur in 0 until rectW && vr in 0 until rectH && fgMask[vr * rectW + ur]) {
                        out[outRow + uw] = true
                    }
                }
            }
            return out
        }

        /**
         * Projects Wide camera-frame `LASER_CAM` points (mm) into either:
         *  - the live CREStereo foreground mask + depth consistency band (normal/moderate light), and/or
         *  - a locked 3D world-space [ObjectVolume3D] (dark laser exposure with VIO pose).
         * Compacts kept points in-place inside `out.data` and returns `(kept, total)`.
         */
        fun filterLaserPoints(
            pointsCamMm: FloatArray,
            pointCount: Int,
            wideFx: Double,
            wideFy: Double,
            wideCx: Double,
            wideCy: Double,
            wideW: Int,
            wideH: Int,
            liveFrame: DepthSnapshot?,
            lockedVolume: ObjectVolume3D?,
            worldFromCamPose: RigidPose?,
            maxStereoDeltaM: Float = 0.08f,
        ): FilterStats {
            if (pointCount <= 0 || pointsCamMm.size < pointCount * 3) {
                return FilterStats(0, 0, 0, 0)
            }
            val useLiveMask = liveFrame != null && wideFx > 10.0 && wideFy > 10.0 && wideW > 0 && wideH > 0
            val useVol = lockedVolume != null && worldFromCamPose != null
            if (!useLiveMask && !useVol) {
                return FilterStats(pointCount, pointCount, 0, 0)
            }

            var kept = 0
            var rejMask = 0
            var rejGhost = 0
            val fg = liveFrame?.foreground
            val depthMap = liveFrame?.output?.depthMeters
            val snapPose = liveFrame?.poseAtFrame
            val canTransformToSnap = worldFromCamPose != null && snapPose != null
            val sx = W.toDouble() / max(1, wideW)
            val sy = H.toDouble() / max(1, wideH)

            for (i in 0 until pointCount) {
                val xMm = pointsCamMm[i * 3]
                val yMm = pointsCamMm[i * 3 + 1]
                val zMm = pointsCamMm[i * 3 + 2]
                val xM = xMm * 0.001f
                val yM = yMm * 0.001f
                val zM = zMm * 0.001f
                if (!zM.isFinite() || zM <= 0.05f) {
                    rejMask++
                    continue
                }

                var ok = true
                var wp: DoubleArray? = null
                if (useVol && lockedVolume != null && worldFromCamPose != null) {
                    wp = worldFromCamPose.cameraToWorld(xM.toDouble(), yM.toDouble(), zM.toDouble())
                    if (!lockedVolume.contains(wp[0].toFloat(), wp[1].toFloat(), wp[2].toFloat())) {
                        ok = false
                        rejMask++
                    }
                }
                if (ok && useLiveMask && fg != null && depthMap != null) {
                    // Transform X_curr into liveFrame's Wide camera frame via liveFrame.poseAtFrame
                    // so stale snapshots (up to ~600 ms old) stay geometrically aligned (P2-25).
                    val xSnap: Double
                    val ySnap: Double
                    val zSnap: Double
                    if (canTransformToSnap && worldFromCamPose != null && snapPose != null) {
                        val worldPt = wp ?: worldFromCamPose.cameraToWorld(xM.toDouble(), yM.toDouble(), zM.toDouble())
                        val camSnap = snapPose.worldToCamera(worldPt[0], worldPt[1], worldPt[2])
                        xSnap = camSnap[0]
                        ySnap = camSnap[1]
                        zSnap = camSnap[2]
                    } else {
                        xSnap = xM.toDouble()
                        ySnap = yM.toDouble()
                        zSnap = zM.toDouble()
                    }

                    val rInfo = liveFrame.rectInfo
                    var inFov = true
                    var u = 0
                    var v = 0
                    var zCompare = zSnap.toFloat()
                    if (rInfo.fRectPx > 50.0) {
                        // Exact projection from Wide camera frame into Rectified-Left 320x240 frame.
                        val pr = rInfo.wideToRectL(xSnap, ySnap, zSnap)
                        val zr = pr[2]
                        if (!zr.isFinite() || zr <= 0.05) {
                            // Behind stale snapshot camera: pass through unmasked (P2-25).
                            inFov = false
                        } else {
                            u = (rInfo.fRectPx * (pr[0] / zr) + W * 0.5).roundToInt()
                            v = (rInfo.fRectPx * (pr[1] / zr) + H * 0.5).roundToInt()
                            zCompare = zr.toFloat()
                            if (u !in 0 until W || v !in 0 until H) {
                                // Out-of-FOV relative to stereo frame: pass through unmasked rather
                                // than clamping onto dead fg.mask == false borders (P2-25).
                                inFov = false
                            }
                        }
                    } else {
                        if (!zSnap.isFinite() || zSnap <= 0.05) {
                            inFov = false
                        } else {
                            val uW = wideFx * (xSnap / zSnap) + wideCx
                            val vW = wideFy * (ySnap / zSnap) + wideCy
                            u = (uW * sx).roundToInt()
                            v = (vW * sy).roundToInt()
                            zCompare = zSnap.toFloat()
                            if (u !in 0 until W || v !in 0 until H) {
                                inFov = false
                            }
                        }
                    }

                    if (inFov) {
                        val idx = v * W + u
                        // Check a 3x3 neighborhood to tolerate slight epipolar offset near object silhouettes.
                        var inFg = fg.mask[idx]
                        if (!inFg) {
                            outer@ for (dy in -1..1) {
                                val yy = (v + dy).coerceIn(0, H - 1)
                                for (dx in -1..1) {
                                    val xx = (u + dx).coerceIn(0, W - 1)
                                    if (fg.mask[yy * W + xx]) {
                                        inFg = true
                                        break@outer
                                    }
                                }
                            }
                        }
                        if (!inFg && (zCompare < fg.zNearM - 0.04f || zCompare > fg.zFarM + 0.04f)) {
                            ok = false
                            rejMask++
                        } else {
                            // Reject specular/double-bounce ghosts whose depth disagrees strongly with stereo surface.
                            val zStereo = depthMap[idx]
                            if (zStereo.isFinite() && zStereo > 0.08f && abs(zCompare - zStereo) > maxStereoDeltaM) {
                                ok = false
                                rejGhost++
                            }
                        }
                    }
                }

                if (ok) {
                    if (kept != i) {
                        pointsCamMm[kept * 3] = xMm
                        pointsCamMm[kept * 3 + 1] = yMm
                        pointsCamMm[kept * 3 + 2] = zMm
                    }
                    kept++
                }
            }
            return FilterStats(kept, pointCount, rejMask, rejGhost)
        }
    }

    data class ForegroundResult(
        val zNearM: Float,
        val zFarM: Float,
        val zPeakM: Float,
        val zMeanM: Float,
        val optimalDiopters: Float,
        val fgFractionPct: Double,
        val mask: BooleanArray,
        val bboxMinX: Int,
        val bboxMaxX: Int,
        val bboxMinY: Int,
        val bboxMaxY: Int,
    )

    data class ObjectVolume3D(
        val minX: Float,
        val maxX: Float,
        val minY: Float,
        val maxY: Float,
        val minZ: Float,
        val maxZ: Float,
        val centerZCamM: Float,
    ) {
        fun contains(wx: Float, wy: Float, wz: Float, padM: Float = 0.03f): Boolean =
            wx >= minX - padM && wx <= maxX + padM &&
                wy >= minY - padM && wy <= maxY + padM &&
                wz >= minZ - padM && wz <= maxZ + padM

        val sizeSummary: String
            get() = "%.0f×%.0f×%.0f cm".format(
                Locale.US,
                (maxX - minX) * 100f,
                (maxY - minY) * 100f,
                (maxZ - minZ) * 100f,
            )
    }

    data class DepthSnapshot(
        val timestampNs: Long,
        val capturedAtMs: Long,
        val output: CreStereoRunner.FrameOutput,
        val rectInfo: CreStereoRunner.RectifyInfo,
        val foreground: ForegroundResult?,
        val poseAtFrame: RigidPose?,
    )

    data class FilterStats(
        val kept: Int,
        val total: Int,
        val rejectedMask: Int,
        val rejectedGhost: Int,
    )

    private data class RectifyRequest(
        val rig: StereoCameraRig,
        val wideW: Int,
        val wideH: Int,
        val uwW: Int,
        val uwH: Int,
        val calibratedWide: IntrinsicsGuess?,
        val wideCrop: CreStereoRunner.StreamCrop?,
        val uwCrop: CreStereoRunner.StreamCrop?,
    )

    private val exec = Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("easyscan-crestereo", 2)
                }
            }
            r.run()
        }, "easyscan-crestereo")
    }
    private val busy = AtomicBoolean(false)
    private val initializing = AtomicBoolean(false)
    private val released = AtomicBoolean(false)
    @Volatile private var pendingRectify: RectifyRequest? = null
    @Volatile private var lastWideK: DoubleArray? = null
    @Volatile private var lastWideD: DoubleArray? = null
    @Volatile private var lastWideW: Int = 0
    @Volatile private var lastWideH: Int = 0
    @Volatile var ready: Boolean = false
        private set
    @Volatile var enabled: Boolean = false
    @Volatile var status: String = "OFF"
        private set
    @Volatile var backend: String = "OFF"
        private set
    @Volatile var rectInfo: CreStereoRunner.RectifyInfo? = null
        private set
    @Volatile var latestSnapshot: DepthSnapshot? = null
        private set
    @Volatile var lockedVolume: ObjectVolume3D? = null
        private set
    @Volatile var lastFilterStats: FilterStats = FilterStats(0, 0, 0, 0)
    @Volatile var smoothedFocusDiopters: Float = Float.NaN
        private set
    @Volatile var onSnapshotReady: ((DepthSnapshot) -> Unit)? = null

    // Voxelized foreground metric point cloud accumulator for instant Splat initialization (`stereo_init.ply`).
    private val seedLock = Any()
    private val seedVoxels = HashMap<Long, FloatArray>(8192)
    private val seedVoxelM = 0.004f // 4 mm voxel grid keeps seed cloud crisp and < 60k points

    private fun executeSafe(block: () -> Unit): Boolean {
        if (released.get() || exec.isShutdown) return false
        return runCatching {
            exec.execute(block)
            true
        }.getOrDefault(false)
    }

    private fun applyRectifyLocked(req: RectifyRequest): CreStereoRunner.RectifyInfo? {
        if (released.get()) {
            ready = false
            return null
        }
        val info = CreStereoRunner.configureRectify(
            req.rig, req.wideW, req.wideH, req.uwW, req.uwH,
            req.calibratedWide, req.wideCrop, req.uwCrop,
        )
        rectInfo = info
        ready = (info != null) && !released.get()
        if (info != null) {
            val wg = req.calibratedWide ?: req.rig.wideInfo.guess
            if (wg != null && req.wideW > 0 && req.wideH > 0) {
                val activeW = req.rig.wideInfo.activeArray?.width() ?: 0
                val activeH = req.rig.wideInfo.activeArray?.height() ?: 0
                lastWideK = CreStereoRunner.scaleK(wg, req.wideW, req.wideH, req.wideCrop, activeW, activeH)
                lastWideD = CreStereoRunner.padDist5(wg.dist)
                lastWideW = req.wideW
                lastWideH = req.wideH
            }
        } else {
            status = "Rectify ERR"
        }
        return info
    }

    fun initAsync(
        ctx: Context,
        rig: StereoCameraRig,
        wideW: Int,
        wideH: Int,
        uwW: Int,
        uwH: Int,
        calibratedWide: IntrinsicsGuess?,
        wideCrop: CreStereoRunner.StreamCrop?,
        uwCrop: CreStereoRunner.StreamCrop?,
        onStateChanged: (String) -> Unit = {},
    ) {
        if (released.get()) return
        val initReq = RectifyRequest(rig, wideW, wideH, uwW, uwH, calibratedWide, wideCrop, uwCrop)
        if (ready) {
            pendingRectify = initReq
            executeSafe { applyRectifyLocked(pendingRectify ?: initReq) }
            return
        }
        if (!initializing.compareAndSet(false, true)) {
            pendingRectify = initReq
            return
        }
        status = "Preparing CREStereo..."
        onStateChanged(status)
        val appCtx = ctx.applicationContext
        val submitted = executeSafe {
            try {
                if (released.get()) return@executeSafe
                val modelFile = CreStereoRunner.ensureModel(appCtx) { msg ->
                    status = msg
                    onStateChanged(msg)
                }
                if (released.get()) return@executeSafe
                status = "Optimizing CREStereo 160p on NPU..."
                onStateChanged(status)
                val rc = CreStereoRunner.init(appCtx, modelFile)
                if (rc == 0 && !released.get()) {
                    backend = CreStereoRunner.backendName()
                    val effectiveReq = pendingRectify ?: initReq
                    applyRectifyLocked(effectiveReq)
                    status = if (ready) "READY [$backend]" else "Rectify ERR"
                } else {
                    ready = false
                    status = if (released.get()) "OFF" else "Init ERR rc=$rc"
                }
            } catch (t: Throwable) {
                ready = false
                status = "ERR: ${t.message ?: t.javaClass.simpleName}"
                Log.w(TAG, "StereoDepthEngine init failed", t)
            } finally {
                initializing.set(false)
                onStateChanged(status)
            }
        }
        if (!submitted) {
            initializing.set(false)
            ready = false
            status = "OFF"
        }
    }

    fun reconfigureRectify(
        rig: StereoCameraRig,
        wideW: Int,
        wideH: Int,
        uwW: Int,
        uwH: Int,
        calibratedWide: IntrinsicsGuess?,
        wideCrop: CreStereoRunner.StreamCrop?,
        uwCrop: CreStereoRunner.StreamCrop?,
    ) {
        if (released.get()) return
        val req = RectifyRequest(rig, wideW, wideH, uwW, uwH, calibratedWide, wideCrop, uwCrop)
        pendingRectify = req
        if (!ready) return
        executeSafe {
            applyRectifyLocked(pendingRectify ?: req)
        }
    }

    /** Returns true while an inference job is currently running on the NPU worker thread. */
    fun isBusy(): Boolean = busy.get()

    /**
     * Zero-copy direct-ByteBuffer fast path: stages ONLY the 320x240 rectified pair directly from
     * Wide's Camera2 Image.Plane ByteBuffers on `es-proc` (~0.15 ms, zero 11.06 MB YUV ByteArray
     * copies) before `img.close()`, then executes QNN/TFLite inference asynchronously on `LITTLE`.
     */
    fun tryStageAndSubmitDirect(
        wideYBuf: java.nio.ByteBuffer,
        wideUBuf: java.nio.ByteBuffer,
        wideVBuf: java.nio.ByteBuffer,
        wideYStride: Int,
        wideUvStride: Int,
        wideUvPixStride: Int,
        wideTsNs: Long,
        uw: StereoLaserTriangulator.UwYuvFrame,
        poseAtFrame: RigidPose?,
        accumulateSeedCloud: Boolean,
    ): Boolean {
        if (released.get() || !enabled || !ready || rectInfo == null) return false
        val dtMs = abs(wideTsNs - uw.timestampNs) * 1e-6
        if (dtMs > 45.0) return false
        if (!busy.compareAndSet(false, true)) return false

        val stagedOk = CreStereoRunner.stageRectifiedDirect(
            wideYBuf, wideUBuf, wideVBuf, wideYStride, wideUvStride, wideUvPixStride,
            uw.y, uw.u, uw.v, uw.yStride, uw.uvStride, uw.uvPixelStride,
        )
        if (!stagedOk) {
            busy.set(false)
            return false
        }

        val submitted = executeSafe {
            try {
                if (released.get()) return@executeSafe
                val out = CreStereoRunner.inferStaged()
                backend = CreStereoRunner.backendName()
                val curInfo = rectInfo
                if (out != null && curInfo != null) {
                    val liveFRect = CreStereoRunner.currentFRectPx()
                    val info = if (liveFRect > 50.0 && abs(liveFRect - curInfo.fRectPx) > 0.5) {
                        curInfo.copy(fRectPx = liveFRect).also { rectInfo = it }
                    } else curInfo
                    val fg = segmentForeground(out.depthMeters)
                    val snap = DepthSnapshot(
                        timestampNs = wideTsNs,
                        capturedAtMs = System.currentTimeMillis(),
                        output = out,
                        rectInfo = info,
                        foreground = fg,
                        poseAtFrame = poseAtFrame,
                    )
                    latestSnapshot = snap
                    if (fg != null) {
                        val prev = smoothedFocusDiopters
                        smoothedFocusDiopters = if (!prev.isFinite()) {
                            fg.optimalDiopters
                        } else {
                            prev * 0.65f + fg.optimalDiopters * 0.35f
                        }
                        if (accumulateSeedCloud && poseAtFrame != null) {
                            accumulateForegroundSeedPoints(out, fg, info, poseAtFrame)
                        }
                    }
                    status = if (fg != null) {
                        String.format(
                            Locale.US, "[%s] %.0fms · obj %.0fcm (%.0f–%.0fcm)",
                            backend, out.inferMs, fg.zMeanM * 100f, fg.zNearM * 100f, fg.zFarM * 100f,
                        )
                    } else {
                        String.format(Locale.US, "[%s] %.0fms · no fg", backend, out.inferMs)
                    }
                    onSnapshotReady?.invoke(snap)
                }
            } catch (t: Throwable) {
                Log.w(TAG, "CREStereo inferStaged failed", t)
            } finally {
                busy.set(false)
            }
        }
        if (!submitted) {
            busy.set(false)
            return false
        }
        return true
    }

    /**
     * Dispatches a synchronized Wide + Ultrawide pair to CREStereo 160p asynchronously without
     * blocking the 30 Hz camera/laser thread.
     */
    fun submitPair(
        wideY: ByteArray, wideU: ByteArray, wideV: ByteArray,
        wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        wideTsNs: Long,
        uw: StereoLaserTriangulator.UwYuvFrame,
        poseAtFrame: RigidPose?,
        accumulateSeedCloud: Boolean,
    ) {
        if (released.get() || !enabled || !ready) return
        val dtMs = abs(wideTsNs - uw.timestampNs) * 1e-6
        if (dtMs > 45.0) return
        if (!busy.compareAndSet(false, true)) return

        val submitted = executeSafe {
            try {
                if (released.get()) return@executeSafe
                val out = CreStereoRunner.infer(
                    wideY, wideU, wideV, wideYStride, wideUvStride, wideUvPixStride,
                    uw.y, uw.u, uw.v, uw.yStride, uw.uvStride, uw.uvPixelStride,
                )
                // Refresh backend name post-inference in case QNN fell back to CPU-FP32 (P2-37).
                backend = CreStereoRunner.backendName()
                val curInfo = rectInfo
                if (out != null && curInfo != null) {
                    val liveFRect = CreStereoRunner.currentFRectPx()
                    val info = if (liveFRect > 50.0 && abs(liveFRect - curInfo.fRectPx) > 0.5) {
                        curInfo.copy(fRectPx = liveFRect).also { rectInfo = it }
                    } else curInfo
                    val fg = segmentForeground(out.depthMeters)
                    val snap = DepthSnapshot(
                        timestampNs = wideTsNs,
                        capturedAtMs = System.currentTimeMillis(),
                        output = out,
                        rectInfo = info,
                        foreground = fg,
                        poseAtFrame = poseAtFrame,
                    )
                    latestSnapshot = snap
                    if (fg != null) {
                        val prev = smoothedFocusDiopters
                        smoothedFocusDiopters = if (!prev.isFinite()) {
                            fg.optimalDiopters
                        } else {
                            prev * 0.65f + fg.optimalDiopters * 0.35f
                        }
                        if (accumulateSeedCloud && poseAtFrame != null) {
                            accumulateForegroundSeedPoints(out, fg, info, poseAtFrame)
                        }
                    }
                    status = if (fg != null) {
                        String.format(
                            Locale.US, "[%s] %.0fms · obj %.0fcm (%.0f–%.0fcm)",
                            backend, out.inferMs, fg.zMeanM * 100f, fg.zNearM * 100f, fg.zFarM * 100f,
                        )
                    } else {
                        String.format(Locale.US, "[%s] %.0fms · no fg", backend, out.inferMs)
                    }
                    onSnapshotReady?.invoke(snap)
                }
            } catch (t: Throwable) {
                Log.w(TAG, "CREStereo submitPair failed", t)
            } finally {
                busy.set(false)
            }
        }
        if (!submitted) {
            busy.set(false)
        }
    }

    /**
     * Fits and locks a 3D world-space AABB around the current CREStereo foreground cluster using
     * the active VIO pose, so subsequent dark-exposure laser sweeps stay gated to the object.
     */
    fun lockForegroundVolumeFromLatest(pose: RigidPose?): ObjectVolume3D? {
        val snap = latestSnapshot ?: return null
        val fg = snap.foreground ?: return null
        val p = pose ?: snap.poseAtFrame ?: return null
        val info = snap.rectInfo
        val rectPose = info.rectLPoseFromWide(p)
        val depth = snap.output.depthMeters
        val f = info.fRectPx
        val cx = W * 0.5
        val cy = H * 0.5

        var minX = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY
        var count = 0

        for (y in fg.bboxMinY..fg.bboxMaxY step 3) {
            val row = y * W
            for (x in fg.bboxMinX..fg.bboxMaxX step 3) {
                val idx = row + x
                if (!fg.mask[idx]) continue
                val z = depth[idx]
                if (!z.isFinite() || z !in fg.zNearM..fg.zFarM) continue
                val xc = (x - cx) * z / f
                val yc = (y - cy) * z / f
                val wp = rectPose.cameraToWorld(xc, yc, z.toDouble())
                val wx = wp[0].toFloat()
                val wy = wp[1].toFloat()
                val wz = wp[2].toFloat()
                if (wx < minX) minX = wx
                if (wx > maxX) maxX = wx
                if (wy < minY) minY = wy
                if (wy > maxY) maxY = wy
                if (wz < minZ) minZ = wz
                if (wz > maxZ) maxZ = wz
                count++
            }
        }
        if (count < 20) return null
        val vol = ObjectVolume3D(minX, maxX, minY, maxY, minZ, maxZ, fg.zMeanM)
        lockedVolume = vol
        Log.i(TAG, "Locked stereo 3D object volume: ${vol.sizeSummary} @ %.1f cm ($count pts)".format(
            Locale.US, fg.zMeanM * 100f,
        ))
        return vol
    }

    fun clearLockedVolume() {
        lockedVolume = null
    }

    /** Returns the latest fresh snapshot if younger than [maxAgeMs]. */
    fun freshSnapshot(maxAgeMs: Long = 600L): DepthSnapshot? {
        val snap = latestSnapshot ?: return null
        return if (System.currentTimeMillis() - snap.capturedAtMs <= maxAgeMs) snap else null
    }

    /**
     * Writes an instant foreground mask PNG (`255 = keep`, `0 = ignore`) matching `splatproto`'s
     * `masks/<imageName>.png` convention from the latest CREStereo foreground segmentation.
     * Un-rectifies the Rectified-Left mask into Wide sensor coordinates when Wide intrinsics are
     * known (P2-26).
     */
    fun writeForegroundMaskPng(
        outFile: File,
        maxAgeMs: Long = 1200L,
        wideK: DoubleArray? = null,
        wideW: Int = 0,
        wideH: Int = 0,
        wideD: DoubleArray? = null,
    ): Boolean {
        val snap = freshSnapshot(maxAgeMs) ?: return false
        val fg = snap.foreground ?: return false
        return runCatching {
            val effMask: BooleanArray
            val outW: Int
            val outH: Int
            val srcK = wideK ?: lastWideK
            val srcW = if (wideW > 0) wideW else lastWideW
            val srcH = if (wideH > 0) wideH else lastWideH
            if (srcK != null && srcK.size >= 4 && srcW > 0 && srcH > 0) {
                // Keep exported PNG compact (~320px long side) while preserving Wide aspect ratio.
                val scale = if (wideW > 0 && wideH > 0) {
                    1.0
                } else {
                    val longSide = max(srcW, srcH).toDouble()
                    if (longSide > W) W.toDouble() / longSide else 1.0
                }
                outW = (srcW * scale).roundToInt().coerceAtLeast(16)
                outH = (srcH * scale).roundToInt().coerceAtLeast(16)
                val sx = outW.toDouble() / srcW.toDouble()
                val sy = outH.toDouble() / srcH.toDouble()
                val scaledK = doubleArrayOf(
                    srcK[0] * sx,
                    srcK[1] * sy,
                    (srcK[2] + 0.5) * sx - 0.5,
                    (srcK[3] + 0.5) * sy - 0.5,
                )
                effMask = projectRectMaskToWide(
                    fgMask = fg.mask,
                    rectInfo = snap.rectInfo,
                    wideK = scaledK,
                    wideW = outW,
                    wideH = outH,
                    refDepthM = fg.zMeanM.toDouble(),
                    wideD = wideD ?: lastWideD,
                )
            } else {
                effMask = fg.mask
                outW = W
                outH = H
            }
            outFile.parentFile?.mkdirs()
            val total = outW * outH
            val pixels = IntArray(total)
            for (i in 0 until total) {
                pixels[i] = if (effMask[i]) Color.WHITE else Color.BLACK
            }
            val bmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            bmp.setPixels(pixels, 0, outW, 0, 0, outW, outH)
            FileOutputStream(outFile).use { fos ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
            }
            bmp.recycle()
            true
        }.getOrDefault(false)
    }

    fun resetSeedCloud() = synchronized(seedLock) {
        seedVoxels.clear()
    }

    fun seedCloudSize(): Int = synchronized(seedLock) { seedVoxels.size }

    private fun accumulateForegroundSeedPoints(
        out: CreStereoRunner.FrameOutput,
        fg: ForegroundResult,
        info: CreStereoRunner.RectifyInfo,
        pose: RigidPose,
    ) {
        val depth = out.depthMeters
        val rgb = out.rectLeftRgb
        val f = info.fRectPx
        val cx = W * 0.5
        val cy = H * 0.5
        val rectPose = info.rectLPoseFromWide(pose)
        val invV = 1.0f / seedVoxelM

        synchronized(seedLock) {
            if (seedVoxels.size > 60_000) return
            for (y in fg.bboxMinY..fg.bboxMaxY step 4) {
                val row = y * W
                for (x in fg.bboxMinX..fg.bboxMaxX step 4) {
                    val idx = row + x
                    if (!fg.mask[idx]) continue
                    val z = depth[idx]
                    if (!z.isFinite() || z !in fg.zNearM..fg.zFarM) continue
                    val xc = (x - cx) * z / f
                    val yc = (y - cy) * z / f
                    val wp = rectPose.cameraToWorld(xc, yc, z.toDouble())
                    val wx = wp[0].toFloat()
                    val wy = wp[1].toFloat()
                    val wz = wp[2].toFloat()
                    val vx = floor(wx * invV).toLong() and 0x1FFFFFL
                    val vy = floor(wy * invV).toLong() and 0x1FFFFFL
                    val vz = floor(wz * invV).toLong() and 0x1FFFFFL
                    val key = (vx shl 42) or (vy shl 21) or vz
                    val si = idx * 3
                    val cr = (rgb[si].toInt() and 0xff).toFloat()
                    val cg = (rgb[si + 1].toInt() and 0xff).toFloat()
                    val cb = (rgb[si + 2].toInt() and 0xff).toFloat()
                    val existing = seedVoxels[key]
                    if (existing == null) {
                        seedVoxels[key] = floatArrayOf(wx, wy, wz, cr, cg, cb, 1f)
                    } else {
                        val wOld = existing[6]
                        val wNew = wOld + 1f
                        existing[0] = (existing[0] * wOld + wx) / wNew
                        existing[1] = (existing[1] * wOld + wy) / wNew
                        existing[2] = (existing[2] * wOld + wz) / wNew
                        existing[3] = (existing[3] * wOld + cr) / wNew
                        existing[4] = (existing[4] * wOld + cg) / wNew
                        existing[5] = (existing[5] * wOld + cb) / wNew
                        existing[6] = wNew
                    }
                }
            }
        }
    }

    /** Writes the accumulated metric foreground stereo point cloud as binary-friendly ASCII PLY (`stereo_init.ply`). */
    fun exportSeedCloudPly(outFile: File): Int {
        val pts: List<FloatArray> = synchronized(seedLock) {
            seedVoxels.values.filter { it[6] >= 2f }.ifEmpty { seedVoxels.values.toList() }
        }
        if (pts.isEmpty()) return 0
        outFile.parentFile?.mkdirs()
        BufferedOutputStream(FileOutputStream(outFile)).use { bos ->
            val header = buildString {
                appendLine("ply")
                appendLine("format ascii 1.0")
                appendLine("comment EasyScanner CREStereo 160p foreground metric seed cloud (metres)")
                appendLine("element vertex ${pts.size}")
                appendLine("property float x")
                appendLine("property float y")
                appendLine("property float z")
                appendLine("property uchar red")
                appendLine("property uchar green")
                appendLine("property uchar blue")
                appendLine("end_header")
            }
            bos.write(header.toByteArray())
            val sb = StringBuilder(64)
            for (p in pts) {
                sb.setLength(0)
                sb.append(String.format(Locale.US, "%.5f %.5f %.5f ", p[0], p[1], p[2]))
                sb.append(p[3].roundToInt().coerceIn(0, 255)).append(' ')
                sb.append(p[4].roundToInt().coerceIn(0, 255)).append(' ')
                sb.append(p[5].roundToInt().coerceIn(0, 255)).append('\n')
                bos.write(sb.toString().toByteArray())
            }
        }
        Log.i(TAG, "Exported ${pts.size} stereo seed points -> ${outFile.name}")
        return pts.size
    }

    fun release() {
        if (!released.compareAndSet(false, true)) return
        enabled = false
        ready = false
        pendingRectify = null
        runCatching { exec.execute { runCatching { CreStereoRunner.release() } } }
        exec.shutdown()
    }
}
