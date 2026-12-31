package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Single unified **Guided Board-Free Flat-Surface + 6-DoF Global BA** laser-plane calibrator.
 *
 * Replaces both the drifted live-VIO 12–56 cm sweep and the unguided 3D-object orbit with one
 * repeatable, visually coached workflow on **any flat textured surface** (desk, table, cutting mat):
 *
 * 1. **Guided Data Collection (~12–15 s):**
 *    - Tracks coverage across **8 depth zones (`14–54 cm`, 5 cm each)** to decouple baseline `B`
 *      from toe-in `yaw` with zero collinearity.
 *    - Tracks coverage across **4 viewing-angle arc quadrants (`Front / Right / Back / Left`
 *      relative to the user's starting heading)** so 6-DoF Global BA gets a wide 25–45 cm
 *      multi-view stereo baseline and cancels residual tilt bias symmetrically.
 *    - Emits one unambiguous real-time coaching instruction ([CoachState]) plus live depth cursor,
 *      live compass dot, and explicit gate indicators (`VIO`, `Desk`, `Laser`, `Speed`).
 * 2. **Drift-Free 6-DoF Global BA Plane Solve (On-Phone default OR PC CUDA RTX 3060 Ti):**
 *    - Never solves the final saved plane from drifted live VIO!
 *    - Applies 6-DoF Global BA poses (`deltas6DoF`, pure 1.000× calibrated Stereo-UW scale,
 *      `use_laser_depth = false`) to every captured calibration frame.
 *    - Fits **one** exact global flat world surface `Π_w` to all converged BA 3D landmarks
 *      (`baPointsWorldM`) via RANSAC + Huber-IRLS SVD.
 *    - Intersects every BA-posed frame's undistorted Wide laser rays with `Π_w` (filtered by
 *      proximity to BA surface inliers so desk edges/clutter are automatically excluded).
 *    - Solves the 3-DoF rigid laser plane `(nx, ny, nz, dMm)` via cell-balanced RANSAC +
 *      Huber-IRLS SVD + exact analytical 3-DoF Huber Levenberg-Marquardt minimizing end-to-end
 *      3D world-desk reconstruction error `e_desk(n, b) = b * (n_c · r) / (n · r) + d_c`.
 */
class GuidedLaserPlaneCalibrator {

    enum class Phase {
        WAIT_VIO,
        FIND_SURFACE,
        LASER_OFF,
        MOVE_SLOWER,
        COLLECTING,
        READY_TO_SOLVE,
        SOLVING_PHONE,
        SOLVING_PC,
        SOLVED,
    }

    data class CalibFrame(
        val vioTsSec: Double,
        val pose: RigidPose,
        val rx: FloatArray,
        val ry: FloatArray,
        val depthBin: Int,
        val arcQuad: Int,
        val relAzDeg: Double,
        val zMedMm: Double,
        val tiltDeg: Double,
        val omegaCam: FloatArray? = null,
        val velCam: FloatArray? = null,
        val skewSec: Double = 0.0,
        val exposureNs: Long = 0L,
        val uwExposureNs: Long = 0L,
        val focusD: Float = Float.NaN,
        val focusSettled: Boolean = true,
        val vNorm: FloatArray? = null,
        val qual: FloatArray? = null,
    )

    data class OverlayState(
        val phase: Phase,
        val badge: String,
        val coachHeadline: String,
        val coachSubline: String,
        val vioReady: Boolean,
        val surfaceDetected: Boolean,
        val surfaceInliers: Int,
        val surfaceMadMm: Double,
        val laserVisible: Boolean,
        val laserPaused: Boolean,
        val speedOk: Boolean,
        /** Per-depth-zone fill fraction `0..1` (`size == DEPTH_ZONES`, `14..54 cm`). */
        val depthFill: FloatArray,
        /** Live estimated distance to the flat surface (cm), or `NaN`. */
        val liveDepthCm: Float,
        /** Recommended next depth zone (`0..DEPTH_ZONES-1`), or `-1` when depth is complete. */
        val targetDepthZone: Int,
        val depthZonesCovered: Int,
        val requiredDepthZones: Int,
        val zMinCm: Float,
        val zMaxCm: Float,
        /** Per-arc-quadrant fill fraction `0..1` (`size == ARC_QUADS`: `0=Front, 1=Right, 2=Back, 3=Left`). */
        val arcFill: FloatArray,
        /** Live camera heading relative to start (deg, `-180..+180`, `0=Front, +90=Right`), or `NaN`. */
        val liveRelAzDeg: Float,
        /** Live tilt off surface normal (deg, `0..70`), or `NaN`. */
        val liveTiltDeg: Float,
        /** Recommended next arc quadrant (`0..3`), or `-1` when arc coverage is complete. */
        val targetArcQuad: Int,
        val arcQuadsCovered: Int,
        val requiredArcQuads: Int,
        val azSpanDeg: Float,
        val framesAccepted: Int,
        val canSolveEarly: Boolean,
        val readyToSolve: Boolean,
        val surfaceInlierPx: FloatArray,
        val surfaceInlierCount: Int,
        val offPlanePx: FloatArray,
        val offPlaneCount: Int,
        val solvedResult: SolveResult? = null,
    )

    data class SolveResult(
        val plane: AutoLaserPlane.PlaneModel,
        val solverLabel: String,
        val solvedOnPc: Boolean,
        val baRmsPx: Double,
        val baSurfaceMadMm: Double,
        val baLandmarksUsed: Int,
        val framesUsed: Int,
        val elapsedSec: Double,
        val summary: String,
    )

    private data class WorldPlane(
        val nx: Double,
        val ny: Double,
        val nz: Double,
        val dMm: Double,
        val madMm: Double,
        val inlierCount: Int,
    )

    private val lock = Any()
    private val cellFrames = Array(DEPTH_ZONES * ARC_QUADS) { ArrayList<CalibFrame>(MAX_FRAMES_PER_CELL) }
    private var framesAccepted = 0
    private var lastRebootEpoch = -1
    private var baseAzDeg = Double.NaN
    private var lastCamX = Double.NaN
    private var lastCamY = Double.NaN
    private var lastCamZ = Double.NaN
    private var lastAcceptedAzDeg = Double.NaN
    private var cachedLiveSurface: WorldPlane? = null
    private var lastSurfaceRansacNs: Long = 0L
    private var surfaceMissStreak = 0
    private var solvingPhase: Phase? = null
    @Volatile private var lastWideToVioTdShiftSec: Double = 0.0

    @Volatile
    var lastSolvedResult: SolveResult? = null
        private set

    @Volatile
    var lastOverlay: OverlayState = emptyOverlay(Phase.WAIT_VIO)
        private set

    fun reset() {
        synchronized(lock) {
            for (c in cellFrames) c.clear()
            framesAccepted = 0
            baseAzDeg = Double.NaN
            lastCamX = Double.NaN
            lastCamY = Double.NaN
            lastCamZ = Double.NaN
            lastAcceptedAzDeg = Double.NaN
            cachedLiveSurface = null
            lastSurfaceRansacNs = 0L
            surfaceMissStreak = 0
            solvingPhase = null
            lastWideToVioTdShiftSec = 0.0
        }
        lastSolvedResult = null
        lastOverlay = emptyOverlay(Phase.WAIT_VIO)
    }

    fun setSolving(onPc: Boolean) {
        synchronized(lock) {
            solvingPhase = if (onPc) Phase.SOLVING_PC else Phase.SOLVING_PHONE
        }
        val cur = lastOverlay
        lastOverlay = cur.copy(
            phase = if (onPc) Phase.SOLVING_PC else Phase.SOLVING_PHONE,
            badge = if (onPc) "PC CUDA BA…" else "SOLVING BA…",
            coachHeadline = if (onPc) "Solving on TOMPPIX CUDA GPU…" else "Running 6-DoF Global BA on phone…",
            coachSubline = if (onPc) {
                "Full 896×672 RaCo+ALIKED+LightGlue+ 6-DoF BA & 3-DoF desk polish"
            } else {
                "Optimizing camera poses & flat desk surface at 1.000× stereo scale"
            },
        )
    }

    fun clearSolving(errorMsg: String? = null) {
        synchronized(lock) {
            solvingPhase = null
        }
        if (errorMsg != null) {
            val cur = lastOverlay
            lastOverlay = cur.copy(
                phase = if (cur.readyToSolve) Phase.READY_TO_SOLVE else Phase.COLLECTING,
                badge = "RETRY",
                coachHeadline = errorMsg,
                coachSubline = "Keep sweeping or try Solve on PC",
            )
        }
    }

    fun applySolvedResult(result: SolveResult) {
        synchronized(lock) {
            solvingPhase = null
        }
        lastSolvedResult = result
        val cur = lastOverlay
        val g = result.plane.qualityGrade()
        lastOverlay = cur.copy(
            phase = Phase.SOLVED,
            badge = "${g.label} · ${if (result.solvedOnPc) "PC CUDA" else "BA"}",
            coachHeadline = String.format(
                Locale.US,
                "Solved: B %.1f mm · Yaw %+.2f° · Desk ±%.2f mm",
                result.plane.baselineMm,
                result.plane.yawDeg,
                if (result.plane.deskMadMm.isFinite()) result.plane.deskMadMm else result.plane.residualMadMm,
            ),
            coachSubline = "Tap Save Plane to lock (${result.solverLabel})",
            solvedResult = result,
        )
    }

    fun bufferedFrameCount(): Int = synchronized(lock) { framesAccepted }

    /**
     * Feeds one live frame during guided board-free calibration. Updates the live coaching overlay
     * (8-zone depth ladder, 4-quadrant arc compass, emerald/amber desk landmarks) and stores clean
     * slow-motion frames with exact `vioTsSec` for final 6-DoF Global BA solving.
     */
    fun feedAndRenderOverlay(
        vioReady: Boolean,
        vioTsSec: Double,
        vioRebootEpoch: Int,
        worldLandmarksM: FloatArray,
        loopAnchorPointsM: FloatArray,
        poseWorldToCam: RigidPose?,
        widePx: FloatArray,
        wideOffset: Int,
        wideCount: Int,
        wideCam: StereoLaserTriangulator.CameraModel,
        motionAcceptable: Boolean,
        laserPaused: Boolean,
        worldLandmarksCov6M2: FloatArray? = null,
        omegaCam: FloatArray? = null,
        velCam: FloatArray? = null,
        skewSec: Double = 0.0,
        exposureNs: Long = 0L,
        uwExposureNs: Long = 0L,
        focusD: Float = Float.NaN,
        focusSettled: Boolean = true,
        wideQualQ8: ByteArray? = null,
        wideToVioTdShiftSec: Double = 0.0,
    ): OverlayState {
        if (wideToVioTdShiftSec.isFinite()) {
            lastWideToVioTdShiftSec = wideToVioTdShiftSec
        }
        synchronized(lock) {
            if (lastRebootEpoch >= 0 && vioRebootEpoch != lastRebootEpoch) {
                for (c in cellFrames) c.clear()
                framesAccepted = 0
                baseAzDeg = Double.NaN
                lastCamX = Double.NaN
                lastCamY = Double.NaN
                lastCamZ = Double.NaN
                lastAcceptedAzDeg = Double.NaN
                cachedLiveSurface = null
                lastSurfaceRansacNs = 0L
                surfaceMissStreak = 0
                lastSolvedResult = null
            }
            lastRebootEpoch = vioRebootEpoch
        }

        val activeSolve = synchronized(lock) { solvingPhase }
        if (activeSolve != null) {
            return lastOverlay
        }

        if (!vioReady || poseWorldToCam == null) {
            val st = buildOverlayState(
                vioReady = false,
                surface = null,
                laserVisible = wideCount >= MIN_LASER_PX,
                laserPaused = laserPaused,
                speedOk = motionAcceptable,
                liveDepthCm = Float.NaN,
                liveRelAzDeg = Float.NaN,
                liveTiltDeg = Float.NaN,
                inPx = FloatArray(0),
                inCnt = 0,
                offPx = FloatArray(0),
                offCnt = 0,
            )
            lastOverlay = st
            return st
        }

        val r = poseWorldToCam.r
        val txMm = poseWorldToCam.t[0] * 1000.0
        val tyMm = poseWorldToCam.t[1] * 1000.0
        val tzMm = poseWorldToCam.t[2] * 1000.0
        if (!txMm.isFinite() || !tyMm.isFinite() || !tzMm.isFinite()) return lastOverlay
        val camWx = -(r[0] * txMm + r[3] * tyMm + r[6] * tzMm)
        val camWy = -(r[1] * txMm + r[4] * tyMm + r[7] * tzMm)
        val camWz = -(r[2] * txMm + r[5] * tyMm + r[8] * tzMm)

        // 1. Collect forward VIO landmarks (+ optional RaCo-propagated Sigma_3D) and loop anchors.
        val nLm = worldLandmarksM.size / 3
        val hasLmCov = worldLandmarksCov6M2 != null && worldLandmarksCov6M2.size >= nLm * 6
        val nAnc = loopAnchorPointsM.size / 3
        val cap = min(512, nLm + nAnc)
        val fxW = DoubleArray(cap)
        val fyW = DoubleArray(cap)
        val fzW = DoubleArray(cap)
        val fCov6Mm2 = if (hasLmCov) DoubleArray(cap * 6) else null
        var nFront = 0
        fun pushPts(arr: FloatArray, n: Int, covArr: FloatArray?) {
            for (i in 0 until n) {
                if (nFront >= cap) break
                val wx = arr[i * 3].toDouble() * 1000.0
                val wy = arr[i * 3 + 1].toDouble() * 1000.0
                val wz = arr[i * 3 + 2].toDouble() * 1000.0
                if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                val xc = r[0] * wx + r[1] * wy + r[2] * wz + txMm
                val yc = r[3] * wx + r[4] * wy + r[5] * wz + tyMm
                val zc = r[6] * wx + r[7] * wy + r[8] * wz + tzMm
                if (zc < 90.0 || zc > 1600.0) continue
                if (abs(xc / zc) > 1.2 || abs(yc / zc) > 1.0) continue
                fxW[nFront] = wx; fyW[nFront] = wy; fzW[nFront] = wz
                if (fCov6Mm2 != null && covArr != null && i * 6 + 5 < covArr.size) {
                    for (c in 0 until 6) {
                        fCov6Mm2[nFront * 6 + c] = covArr[i * 6 + c].toDouble() * 1.0e6
                    }
                }
                nFront++
            }
        }
        pushPts(worldLandmarksM, nLm, if (hasLmCov) worldLandmarksCov6M2 else null)
        pushPts(loopAnchorPointsM, nAnc, null)

        // Throttle desk RANSAC to ~10 Hz once a flat desk is locked so 60 Hz preview never stalls
        // on es-proc; laser ray capture, live depth cursor, and compass still run at full 60 Hz.
        val nowRansacNs = System.nanoTime()
        val prevSurf = synchronized(lock) { cachedLiveSurface }
        val runRansacNow = prevSurf == null || (nowRansacNs - lastSurfaceRansacNs) >= 100_000_000L
        var surf: WorldPlane? = if (!runRansacNow) {
            prevSurf
        } else if (nFront >= MIN_LIVE_SURFACE_PTS) {
            lastSurfaceRansacNs = nowRansacNs
            fitWorldPlaneRansac(
                fxW, fyW, fzW, nFront, camWx, camWy, camWz,
                inlierThreshMm = LIVE_SURFACE_INLIER_MM,
                cov6Mm2 = fCov6Mm2,
            )
        } else {
            lastSurfaceRansacNs = nowRansacNs
            null
        }

        if (runRansacNow) {
            synchronized(lock) {
                if (surf != null) {
                    cachedLiveSurface = surf
                    surfaceMissStreak = 0
                } else {
                    val prev = cachedLiveSurface
                    if (prev != null && nFront >= 5 && verifyPlaneOnPoints(prev, fxW, fyW, fzW, nFront, LIVE_SURFACE_INLIER_MM * 1.4)) {
                        surf = prev
                        surfaceMissStreak = 0
                    } else if (++surfaceMissStreak >= 4) {
                        cachedLiveSurface = null
                    } else {
                        surf = prev
                    }
                }
            }
        }

        // 2. Project live landmarks into screen pixels for emerald/amber visual desk feedback.
        val inPx = FloatArray(nLm * 2)
        val offPx = FloatArray(nLm * 2)
        var inCnt = 0
        var offCnt = 0
        val uv = FloatArray(2)
        for (i in 0 until nLm) {
            val wx = worldLandmarksM[i * 3].toDouble() * 1000.0
            val wy = worldLandmarksM[i * 3 + 1].toDouble() * 1000.0
            val wz = worldLandmarksM[i * 3 + 2].toDouble() * 1000.0
            if (!projectWorldToWidePx(wx, wy, wz, r, txMm, tyMm, tzMm, wideCam, uv)) continue
            val onPlane = surf != null &&
                abs(surf.nx * wx + surf.ny * wy + surf.nz * wz + surf.dMm) <= LIVE_SURFACE_INLIER_MM
            if (onPlane) {
                inPx[inCnt * 2] = uv[0]; inPx[inCnt * 2 + 1] = uv[1]; inCnt++
            } else {
                offPx[offCnt * 2] = uv[0]; offPx[offCnt * 2 + 1] = uv[1]; offCnt++
            }
        }

        // 3. Compute live distance to flat surface (center ray) + live relative heading & tilt.
        var liveDepthCm = Float.NaN
        var liveRelAzDeg = Float.NaN
        var liveTiltDeg = Float.NaN
        val sNow = surf
        var ncx = 0.0; var ncy = 0.0; var ncz = 0.0; var dcMm = 0.0
        var haveCamPlane = false
        if (sNow != null) {
            ncx = r[0] * sNow.nx + r[1] * sNow.ny + r[2] * sNow.nz
            ncy = r[3] * sNow.nx + r[4] * sNow.ny + r[5] * sNow.nz
            ncz = r[6] * sNow.nx + r[7] * sNow.ny + r[8] * sNow.nz
            dcMm = sNow.dMm - (ncx * txMm + ncy * tyMm + ncz * tzMm)
            if (ncz.isFinite() && dcMm.isFinite() && abs(ncz) >= MIN_VIEW_COS) {
                haveCamPlane = true
                val centerZMm = -dcMm / ncz
                if (centerZMm.isFinite() && centerZMm in 60.0..1500.0) {
                    liveDepthCm = (centerZMm * 0.1).toFloat()
                }
                liveTiltDeg = Math.toDegrees(acos(abs(ncz).coerceIn(0.0, 1.0))).toFloat()
                val rawAz = computeSurfaceAzimuthDeg(r, sNow)
                val refAz = synchronized(lock) {
                    if (!baseAzDeg.isFinite()) baseAzDeg = rawAz
                    baseAzDeg
                }
                liveRelAzDeg = wrapSigned180(rawAz - refAz).toFloat()
            }
        }

        // 4. Ingest clean laser frame into the 2D (8 depth zones × 4 arc quadrants) reservoir.
        val laserVisible = !laserPaused && wideCount >= MIN_LASER_PX &&
            wideOffset >= 0 && wideOffset + wideCount * 2 <= widePx.size
        if (haveCamPlane && laserVisible && motionAcceptable && vioTsSec.isFinite()) {
            val sampleN = min(wideCount, MAX_RAYS_PER_FRAME)
            val rxArr = FloatArray(sampleN)
            val ryArr = FloatArray(sampleN)
            val vNormArr = FloatArray(sampleN)
            val hasQual = wideQualQ8 != null && wideQualQ8.size >= wideCount
            val qualArr = if (hasQual) FloatArray(sampleN) else null
            val zArr = DoubleArray(sampleN)
            val norm = DoubleArray(2)
            val invHm1 = 1.0 / (wideCam.height - 1).coerceAtLeast(1).toDouble()
            var kept = 0
            for (s in 0 until sampleN) {
                val idx = if (wideCount <= MAX_RAYS_PER_FRAME || sampleN <= 1) {
                    s
                } else {
                    ((s.toLong() * (wideCount - 1)) / (sampleN - 1)).toInt()
                }
                val u = widePx[wideOffset + idx * 2].toDouble()
                val v = widePx[wideOffset + idx * 2 + 1].toDouble()
                if (!u.isFinite() || !v.isFinite()) continue
                StereoLaserTriangulator.undistortPixel(u, v, wideCam, norm)
                val rx = norm[0]; val ry = norm[1]
                if (!rx.isFinite() || !ry.isFinite() || abs(rx) > 1.25 || abs(ry) > 1.1) continue
                val den = ncx * rx + ncy * ry + ncz
                val rLen = sqrt(rx * rx + ry * ry + 1.0)
                if (!den.isFinite() || abs(den) < MIN_RAY_COS * rLen) continue
                val z = -dcMm / den
                if (!z.isFinite() || z < MIN_Z_MM || z >= MAX_Z_MM) continue
                rxArr[kept] = rx.toFloat()
                ryArr[kept] = ry.toFloat()
                vNormArr[kept] = (v * invHm1).coerceIn(0.0, 1.0).toFloat()
                if (qualArr != null && wideQualQ8 != null) {
                    val qByte = wideQualQ8[idx].toInt() and 0xFF
                    qualArr[kept] = (qByte / 255f).coerceIn(0.10f, 1.0f)
                }
                zArr[kept] = z
                kept++
            }
            if (kept >= MIN_LASER_PX) {
                zArr.sort(0, kept)
                val zMedMm = zArr[kept / 2]
                liveDepthCm = (zMedMm * 0.1).toFloat()
                val dBin = depthZoneForMm(zMedMm)
                val relAz = if (liveRelAzDeg.isFinite()) liveRelAzDeg.toDouble() else 0.0
                val aQuad = arcQuadForRelAzDeg(relAz)
                val tilt = if (liveTiltDeg.isFinite()) liveTiltDeg.toDouble() else 0.0
                val omegaCopy = omegaCam?.takeIf { it.size >= 3 && it[0].isFinite() && it[1].isFinite() && it[2].isFinite() }
                    ?.let { floatArrayOf(it[0], it[1], it[2]) }
                val velCopy = velCam?.takeIf { it.size >= 3 && it[0].isFinite() && it[1].isFinite() && it[2].isFinite() }
                    ?.let { floatArrayOf(it[0], it[1], it[2]) }
                val cleanSkew = if (skewSec.isFinite() && skewSec > 0.0) skewSec else 0.0

                synchronized(lock) {
                    val movedEnough = if (!lastCamX.isFinite()) {
                        true
                    } else {
                        val moveMm = sqrt(
                            (camWx - lastCamX) * (camWx - lastCamX) +
                                (camWy - lastCamY) * (camWy - lastCamY) +
                                (camWz - lastCamZ) * (camWz - lastCamZ),
                        )
                        val dAz = abs(wrapSigned180(relAz - lastAcceptedAzDeg))
                        moveMm >= MIN_MOVE_STEP_MM || dAz >= MIN_AZ_STEP_DEG ||
                            cellFrames[dBin * ARC_QUADS + aQuad].size < 2
                    }
                    if (movedEnough) {
                        val cell = cellFrames[dBin * ARC_QUADS + aQuad]
                        val frame = CalibFrame(
                            vioTsSec = vioTsSec,
                            pose = RigidPose(r.copyOf(9), poseWorldToCam.t.copyOf(3)),
                            rx = if (kept == sampleN) rxArr else rxArr.copyOf(kept),
                            ry = if (kept == sampleN) ryArr else ryArr.copyOf(kept),
                            depthBin = dBin,
                            arcQuad = aQuad,
                            relAzDeg = relAz,
                            zMedMm = zMedMm,
                            tiltDeg = tilt,
                            omegaCam = omegaCopy,
                            velCam = velCopy,
                            skewSec = cleanSkew,
                            exposureNs = exposureNs.coerceAtLeast(0L),
                            uwExposureNs = uwExposureNs.coerceAtLeast(0L),
                            focusD = if (focusD.isFinite() && focusD >= 0f) focusD else Float.NaN,
                            focusSettled = focusSettled,
                            vNorm = if (kept == sampleN) vNormArr else vNormArr.copyOf(kept),
                            qual = qualArr?.let { if (kept == sampleN) it else it.copyOf(kept) },
                        )
                        if (cell.size < MAX_FRAMES_PER_CELL) {
                            cell.add(frame)
                        } else {
                            cell.removeAt(0)
                            cell.add(frame)
                        }
                        framesAccepted = cellFrames.sumOf { it.size }
                        lastCamX = camWx; lastCamY = camWy; lastCamZ = camWz
                        lastAcceptedAzDeg = relAz
                    }
                }
            }
        }

        val st = buildOverlayState(
            vioReady = true,
            surface = sNow,
            laserVisible = laserVisible,
            laserPaused = laserPaused,
            speedOk = motionAcceptable,
            liveDepthCm = liveDepthCm,
            liveRelAzDeg = liveRelAzDeg,
            liveTiltDeg = liveTiltDeg,
            inPx = if (inCnt * 2 == inPx.size) inPx else inPx.copyOf(inCnt * 2),
            inCnt = inCnt,
            offPx = if (offCnt * 2 == offPx.size) offPx else offPx.copyOf(offCnt * 2),
            offCnt = offCnt,
        )
        lastOverlay = st
        return st
    }

    /**
     * Exports all buffered calibration frames as JSON so TOMPPIX CUDA PC Worker can run full
     * 896×672 RaCo+ALIKED+LightGlue+ 6-DoF Global BA and solve the exact same 3-DoF plane.
     */
    fun exportCalibFramesJson(wideToVioTdShiftSec: Double = lastWideToVioTdShiftSec): String {
        val snap = snapshotBufferedFrames()
        val root = JSONObject()
        root.put("schema", "easyscanner.guided_plane_calib.v1")
        root.put("depth_zones", DEPTH_ZONES)
        root.put("arc_quads", ARC_QUADS)
        root.put(
            "wide_to_vio_td_shift_sec",
            if (wideToVioTdShiftSec.isFinite()) wideToVioTdShiftSec else 0.0,
        )
        val arr = JSONArray()
        for (f in snap) {
            val fo = JSONObject()
            fo.put("vio_ts_sec", f.vioTsSec)
            fo.put("depth_bin", f.depthBin)
            fo.put("arc_quad", f.arcQuad)
            fo.put("rel_az_deg", f.relAzDeg)
            val m16 = JSONArray()
            val r = f.pose.r; val t = f.pose.t
            m16.put(r[0]); m16.put(r[1]); m16.put(r[2]); m16.put(t[0])
            m16.put(r[3]); m16.put(r[4]); m16.put(r[5]); m16.put(t[1])
            m16.put(r[6]); m16.put(r[7]); m16.put(r[8]); m16.put(t[2])
            m16.put(0.0); m16.put(0.0); m16.put(0.0); m16.put(1.0)
            fo.put("pose16", m16)
            val rxJ = JSONArray()
            val ryJ = JSONArray()
            for (k in f.rx.indices) {
                rxJ.put(f.rx[k].toDouble())
                ryJ.put(f.ry[k].toDouble())
            }
            fo.put("rx", rxJ)
            fo.put("ry", ryJ)
            val om = f.omegaCam
            if (om != null && om.size >= 3 && om[0].isFinite() && om[1].isFinite() && om[2].isFinite()) {
                val omJ = JSONArray()
                omJ.put(om[0].toDouble()); omJ.put(om[1].toDouble()); omJ.put(om[2].toDouble())
                fo.put("omega_cam", omJ)
            }
            val vel = f.velCam
            if (vel != null && vel.size >= 3 && vel[0].isFinite() && vel[1].isFinite() && vel[2].isFinite()) {
                val velJ = JSONArray()
                velJ.put(vel[0].toDouble()); velJ.put(vel[1].toDouble()); velJ.put(vel[2].toDouble())
                fo.put("vel_cam", velJ)
            }
            fo.put("skew_s", if (f.skewSec.isFinite() && f.skewSec >= 0.0) f.skewSec else 0.0)
            fo.put("exposure_ns", f.exposureNs.coerceAtLeast(0L))
            if (f.uwExposureNs > 0L) {
                fo.put("uw_exposure_ns", f.uwExposureNs)
            }
            if (f.focusD.isFinite() && f.focusD >= 0f) {
                fo.put("focus_d", f.focusD.toDouble())
            }
            fo.put("focus_settled", f.focusSettled)
            val vn = f.vNorm
            if (vn != null && vn.size == f.rx.size) {
                val vnJ = JSONArray()
                for (k in vn.indices) vnJ.put(vn[k].toDouble().coerceIn(0.0, 1.0))
                fo.put("v_norm", vnJ)
            }
            val ql = f.qual
            if (ql != null && ql.size == f.rx.size) {
                val qlJ = JSONArray()
                for (k in ql.indices) qlJ.put(ql[k].toDouble().coerceIn(0.10, 1.0))
                fo.put("qual", qlJ)
            }
            arr.put(fo)
        }
        root.put("frames", arr)
        return root.toString()
    }

    fun snapshotBufferedFrames(): List<CalibFrame> = synchronized(lock) {
        val out = ArrayList<CalibFrame>(framesAccepted)
        for (c in cellFrames) out.addAll(c)
        out
    }

    /**
     * Exact drift-free 6-DoF Global BA flat-surface laser-plane solver.
     *
     * 1. Applies 6-DoF BA trajectory deltas (`deltas6DoF`) to every buffered calibration frame.
     * 2. Fits ONE exact global world flat plane `Π_w` to all converged BA 3D landmarks (`baPointsWorldM`)
     *    via RANSAC + 2-pass Huber-IRLS SVD.
     * 3. Intersects all BA-posed undistorted laser rays with `Π_w` (keeping only rays supported near
     *    converged BA desk landmarks so desk edges / background clutter never pollute the fit).
     * 4. Solves `(nx, ny, nz, dMm)` via cell-balanced RANSAC + 2-pass Huber-IRLS SVD + exact
     *    analytical 3-DoF Huber Levenberg-Marquardt minimizing end-to-end world-desk error `e_desk`.
     */
    fun solveWithGlobalBa(
        deltas6DoF: DoubleArray,
        baPointsWorldM: FloatArray,
        baPointsCov6M2: FloatArray? = null,
        solverLabel: String = "On-Phone 6-DoF BA",
        solvedOnPc: Boolean = false,
        baRmsPx: Double = Double.NaN,
        elapsedSec: Double = 0.0,
    ): Result<SolveResult> {
        val rawFrames = snapshotBufferedFrames()
        return solveFramesWithGlobalBa(
            rawFrames = rawFrames,
            deltas6DoF = deltas6DoF,
            baPointsWorldM = baPointsWorldM,
            baPointsCov6M2 = baPointsCov6M2,
            solverLabel = solverLabel,
            solvedOnPc = solvedOnPc,
            baRmsPx = baRmsPx,
            elapsedSec = elapsedSec,
        )
    }

    private fun buildOverlayState(
        vioReady: Boolean,
        surface: WorldPlane?,
        laserVisible: Boolean,
        laserPaused: Boolean,
        speedOk: Boolean,
        liveDepthCm: Float,
        liveRelAzDeg: Float,
        liveTiltDeg: Float,
        inPx: FloatArray,
        inCnt: Int,
        offPx: FloatArray,
        offCnt: Int,
    ): OverlayState {
        val depthFill = FloatArray(DEPTH_ZONES)
        val arcFill = FloatArray(ARC_QUADS)
        var totalFrames = 0
        var zMinMm = Double.POSITIVE_INFINITY
        var zMaxMm = Double.NEGATIVE_INFINITY
        val azList = DoubleArray(DEPTH_ZONES * ARC_QUADS * MAX_FRAMES_PER_CELL)
        var azN = 0

        synchronized(lock) {
            for (d in 0 until DEPTH_ZONES) {
                var dCnt = 0
                for (q in 0 until ARC_QUADS) {
                    val cell = cellFrames[d * ARC_QUADS + q]
                    dCnt += cell.size
                    for (f in cell) {
                        totalFrames++
                        if (f.zMedMm < zMinMm) zMinMm = f.zMedMm
                        if (f.zMedMm > zMaxMm) zMaxMm = f.zMedMm
                        if (azN < azList.size) azList[azN++] = (f.relAzDeg + 360.0) % 360.0
                    }
                }
                depthFill[d] = (dCnt.toFloat() / TARGET_FRAMES_PER_DEPTH_ZONE.toFloat()).coerceIn(0f, 1f)
            }
            for (q in 0 until ARC_QUADS) {
                var qCnt = 0
                for (d in 0 until DEPTH_ZONES) qCnt += cellFrames[d * ARC_QUADS + q].size
                arcFill[q] = (qCnt.toFloat() / TARGET_FRAMES_PER_ARC_QUAD.toFloat()).coerceIn(0f, 1f)
            }
        }

        val depthCovered = depthFill.count { it >= 0.5f }
        val arcCovered = arcFill.count { it >= 0.5f }
        val zSpanMm = if (zMaxMm > zMinMm && zMinMm.isFinite()) (zMaxMm - zMinMm) else 0.0
        val azSpanDeg = computeCircularSpanDeg(azList, azN)

        val targetDepthZone = pickNextDepthZone(depthFill, liveDepthCm)
        val targetArcQuad = pickNextArcQuad(arcFill)

        val readyToSolve = totalFrames >= TARGET_TOTAL_FRAMES &&
            depthCovered >= REQUIRED_DEPTH_ZONES &&
            zSpanMm >= REQUIRED_Z_SPAN_MM &&
            arcCovered >= REQUIRED_ARC_QUADS &&
            azSpanDeg >= REQUIRED_AZ_SPAN_DEG
        val canSolveEarly = totalFrames >= MIN_FRAMES_EARLY_SOLVE &&
            depthCovered >= 3 &&
            zSpanMm >= 110.0

        val solved = lastSolvedResult
        val phase: Phase
        val badge: String
        val headline: String
        val subline: String

        when {
            !vioReady -> {
                phase = Phase.WAIT_VIO
                badge = "STEP 1 · VIO"
                headline = "Move gently side-to-side to lock VIO"
                subline = "Aim at a textured desk or table (~25–35 cm away)"
            }
            surface == null -> {
                phase = Phase.FIND_SURFACE
                badge = "STEP 2 · DESK"
                headline = "Aim at a flat textured desk, mat, or table"
                subline = "Wait for green surface dots to lock onto the table"
            }
            laserPaused -> {
                phase = Phase.LASER_OFF
                badge = "LASER OFF"
                headline = "Turn laser ON to capture calibration sweeps"
                subline = "VIO & flat surface ready (${surface.inlierCount} pts, ±${String.format(Locale.US, "%.1f", surface.madMm)} mm)"
            }
            !laserVisible -> {
                phase = Phase.LASER_OFF
                badge = "AIM LASER"
                headline = "Shine the laser line onto the flat surface"
                subline = "Keep the red stripe clearly visible inside the green desk dots"
            }
            !speedOk -> {
                phase = Phase.MOVE_SLOWER
                badge = "SLOW DOWN"
                headline = "Move slower for sharp, blur-free frames"
                subline = "Smooth steady sweeps give sub-millimetre accuracy"
            }
            readyToSolve -> {
                phase = Phase.READY_TO_SOLVE
                badge = "READY ✓"
                headline = "Great coverage! Tap Solve Plane (or Solve on PC)"
                subline = String.format(
                    Locale.US,
                    "%d frames · %.0f–%.0f cm · %.0f° arc · 6-DoF BA ready",
                    totalFrames,
                    if (zMinMm.isFinite()) zMinMm * 0.1 else 0.0,
                    if (zMaxMm.isFinite()) zMaxMm * 0.1 else 0.0,
                    azSpanDeg,
                )
            }
            else -> {
                phase = Phase.COLLECTING
                val needDepth = depthCovered < REQUIRED_DEPTH_ZONES || zSpanMm < REQUIRED_Z_SPAN_MM
                if (needDepth && targetDepthZone >= 0) {
                    val loCm = ((MIN_Z_MM + targetDepthZone * DEPTH_ZONE_MM) * 0.1).toInt()
                    val hiCm = loCm + (DEPTH_ZONE_MM * 0.1).toInt()
                    val dirVerb = when {
                        !liveDepthCm.isFinite() -> "Hold at"
                        liveDepthCm > hiCm -> "Move CLOSER to"
                        liveDepthCm < loCm -> "Pull FARTHER to"
                        else -> "Hold steady at"
                    }
                    badge = "DEPTH $depthCovered/$REQUIRED_DEPTH_ZONES"
                    headline = "$dirVerb ~$loCm–$hiCm cm over the desk"
                    subline = "Sweep smoothly from near (~16 cm) to far (~50 cm) to lock baseline & toe-in"
                } else {
                    val quadName = ARC_QUAD_NAMES.getOrElse(targetArcQuad.coerceIn(0, 3)) { "next side" }
                    badge = "ARC $arcCovered/$REQUIRED_ARC_QUADS"
                    headline = "Arc & tilt ~25° toward the $quadName side"
                    subline = "Keep pointing at the same desk spot while moving around it (${azSpanDeg.toInt()}°/${REQUIRED_AZ_SPAN_DEG.toInt()}°)"
                }
            }
        }

        return OverlayState(
            phase = if (solved != null) Phase.SOLVED else phase,
            badge = badge,
            coachHeadline = headline,
            coachSubline = subline,
            vioReady = vioReady,
            surfaceDetected = surface != null,
            surfaceInliers = surface?.inlierCount ?: 0,
            surfaceMadMm = surface?.madMm ?: Double.NaN,
            laserVisible = laserVisible,
            laserPaused = laserPaused,
            speedOk = speedOk,
            depthFill = depthFill,
            liveDepthCm = liveDepthCm,
            targetDepthZone = if (readyToSolve) -1 else targetDepthZone,
            depthZonesCovered = depthCovered,
            requiredDepthZones = REQUIRED_DEPTH_ZONES,
            zMinCm = if (zMinMm.isFinite()) (zMinMm * 0.1).toFloat() else Float.NaN,
            zMaxCm = if (zMaxMm.isFinite()) (zMaxMm * 0.1).toFloat() else Float.NaN,
            arcFill = arcFill,
            liveRelAzDeg = liveRelAzDeg,
            liveTiltDeg = liveTiltDeg,
            targetArcQuad = if (readyToSolve) -1 else targetArcQuad,
            arcQuadsCovered = arcCovered,
            requiredArcQuads = REQUIRED_ARC_QUADS,
            azSpanDeg = azSpanDeg.toFloat(),
            framesAccepted = totalFrames,
            canSolveEarly = canSolveEarly,
            readyToSolve = readyToSolve,
            surfaceInlierPx = inPx,
            surfaceInlierCount = inCnt,
            offPlanePx = offPx,
            offPlaneCount = offCnt,
            solvedResult = solved,
        )
    }

    private fun pickNextDepthZone(fill: FloatArray, liveDepthCm: Float): Int {
        // Prioritize extremes first (Near 14-24 cm, Far 39-54 cm) because they decouple (B, yaw) fastest.
        val priority = intArrayOf(1, 2, 5, 6, 3, 4, 0, 7)
        val liveIdx = if (liveDepthCm.isFinite()) depthZoneForMm(liveDepthCm * 10.0) else -1
        if (liveIdx in fill.indices && fill[liveIdx] < 0.5f) return liveIdx
        for (idx in priority) {
            if (fill[idx] < 0.5f) return idx
        }
        return -1
    }

    private fun pickNextArcQuad(fill: FloatArray): Int {
        // Prefer Front (0), then Right (1), Left (3), Back (2).
        val order = intArrayOf(0, 1, 3, 2)
        for (q in order) {
            if (fill[q] < 0.5f) return q
        }
        return -1
    }

    companion object {
        const val DEPTH_ZONES = 8
        const val ARC_QUADS = 4
        const val MIN_Z_MM = 140.0
        const val MAX_Z_MM = 540.0
        const val DEPTH_ZONE_MM = (MAX_Z_MM - MIN_Z_MM) / DEPTH_ZONES // 50 mm per zone
        const val MAX_FRAMES_PER_CELL = 8
        const val TARGET_FRAMES_PER_DEPTH_ZONE = 4
        const val TARGET_FRAMES_PER_ARC_QUAD = 6
        const val REQUIRED_DEPTH_ZONES = 5
        const val REQUIRED_Z_SPAN_MM = 180.0
        const val REQUIRED_ARC_QUADS = 3
        const val REQUIRED_AZ_SPAN_DEG = 85.0
        const val TARGET_TOTAL_FRAMES = 28
        const val MIN_FRAMES_EARLY_SOLVE = 14

        private const val MIN_LASER_PX = 16
        private const val MAX_RAYS_PER_FRAME = 140
        private const val MIN_LIVE_SURFACE_PTS = 10
        private const val LIVE_SURFACE_INLIER_MM = 10.0
        private const val BA_SURFACE_INLIER_MM = 5.0
        private const val BA_SUPPORT_RADIUS_MM = 85.0
        private const val MIN_VIEW_COS = 0.30
        private const val MIN_RAY_COS = 0.25
        private const val MIN_MOVE_STEP_MM = 12.0
        private const val MIN_AZ_STEP_DEG = 5.0
        private const val MIN_BASELINE_MM = 15.0
        private const val MAX_BASELINE_MM = 350.0
        private const val MIN_MAJOR_AXIS_NORMAL = 0.60
        private const val LASER_INLIER_MM = 4.5
        private const val LASER_HUBER_MM = 1.2
        private const val MIN_SOLVE_RAYS = 180

        val ARC_QUAD_NAMES = arrayOf("Front", "Right", "Opposite", "Left")

        fun depthZoneForMm(zMm: Double): Int =
            ((zMm - MIN_Z_MM) / DEPTH_ZONE_MM).toInt().coerceIn(0, DEPTH_ZONES - 1)

        fun arcQuadForRelAzDeg(relAzDeg: Double): Int {
            val a = wrapSigned180(relAzDeg)
            return when {
                a in -45.0..45.0 -> 0 // Front
                a > 45.0 && a <= 135.0 -> 1 // Right
                a < -45.0 && a >= -135.0 -> 3 // Left
                else -> 2 // Opposite/Back
            }
        }

        private fun wrapSigned180(deg: Double): Double {
            var a = (deg + 180.0) % 360.0
            if (a < 0.0) a += 360.0
            return a - 180.0
        }

        private fun emptyOverlay(phase: Phase): OverlayState = OverlayState(
            phase = phase,
            badge = "STEP 1 · VIO",
            coachHeadline = "Move gently side-to-side to lock VIO",
            coachSubline = "Aim at a textured desk or table (~25–35 cm away)",
            vioReady = false,
            surfaceDetected = false,
            surfaceInliers = 0,
            surfaceMadMm = Double.NaN,
            laserVisible = false,
            laserPaused = false,
            speedOk = true,
            depthFill = FloatArray(DEPTH_ZONES),
            liveDepthCm = Float.NaN,
            targetDepthZone = 1,
            depthZonesCovered = 0,
            requiredDepthZones = REQUIRED_DEPTH_ZONES,
            zMinCm = Float.NaN,
            zMaxCm = Float.NaN,
            arcFill = FloatArray(ARC_QUADS),
            liveRelAzDeg = Float.NaN,
            liveTiltDeg = Float.NaN,
            targetArcQuad = 0,
            arcQuadsCovered = 0,
            requiredArcQuads = REQUIRED_ARC_QUADS,
            azSpanDeg = 0f,
            framesAccepted = 0,
            canSolveEarly = false,
            readyToSolve = false,
            surfaceInlierPx = FloatArray(0),
            surfaceInlierCount = 0,
            offPlanePx = FloatArray(0),
            offPlaneCount = 0,
        )

        /**
         * Pure static solver (directly unit-testable with synthetic ground truth!) taking buffered
         * calibration frames + 6-DoF Global BA trajectory deltas + BA 3D world landmarks (metres).
         */
        fun solveFramesWithGlobalBa(
            rawFrames: List<CalibFrame>,
            deltas6DoF: DoubleArray,
            baPointsWorldM: FloatArray,
            baPointsCov6M2: FloatArray? = null,
            solverLabel: String = "On-Phone 6-DoF BA",
            solvedOnPc: Boolean = false,
            baRmsPx: Double = Double.NaN,
            elapsedSec: Double = 0.0,
        ): Result<SolveResult> {
            if (rawFrames.size < MIN_FRAMES_EARLY_SOLVE) {
                return Result.failure(IllegalStateException("Need at least $MIN_FRAMES_EARLY_SOLVE calibration frames (have ${rawFrames.size})"))
            }
            val parsedDeltas = VioLoopTrajectoryPolisher.parseDeltas6DoF(deltas6DoF)
            if (parsedDeltas.size < 2) {
                return Result.failure(IllegalStateException("6-DoF Global BA produced insufficient pose knots (${parsedDeltas.size})"))
            }
            val nBaPts = baPointsWorldM.size / 3
            if (nBaPts < 30) {
                return Result.failure(IllegalStateException("6-DoF Global BA produced too few 3D landmarks ($nBaPts < 30)"))
            }

            // 1. Apply 6-DoF BA deltas to every calibration frame pose & compute mean camera center.
            val baPoses = ArrayList<RigidPose>(rawFrames.size)
            val scratch16 = DoubleArray(16)
            var meanCamX = 0.0; var meanCamY = 0.0; var meanCamZ = 0.0
            for (f in rawFrames) {
                val p = VioOrbitLaserCalibrator.applyDelta6DoF(f.pose, f.vioTsSec, parsedDeltas, scratch16)
                baPoses.add(p)
                val r = p.r; val t = p.t
                meanCamX += -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]) * 1000.0
                meanCamY += -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]) * 1000.0
                meanCamZ += -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]) * 1000.0
            }
            meanCamX /= rawFrames.size; meanCamY /= rawFrames.size; meanCamZ /= rawFrames.size

            // 2. Fit ONE exact global world flat plane Π_w to ALL converged BA 3D landmarks (mm),
            //    weighted by RaCo-propagated normal-direction variance `n^T Sigma_3D n` when present.
            val hasBaCov = baPointsCov6M2 != null && baPointsCov6M2.size >= nBaPts * 6
            val baX = DoubleArray(nBaPts)
            val baY = DoubleArray(nBaPts)
            val baZ = DoubleArray(nBaPts)
            val baCov6Mm2 = if (hasBaCov) DoubleArray(nBaPts * 6) else null
            var validBa = 0
            for (i in 0 until nBaPts) {
                val x = baPointsWorldM[i * 3].toDouble() * 1000.0
                val y = baPointsWorldM[i * 3 + 1].toDouble() * 1000.0
                val z = baPointsWorldM[i * 3 + 2].toDouble() * 1000.0
                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                    baX[validBa] = x; baY[validBa] = y; baZ[validBa] = z
                    if (baCov6Mm2 != null && baPointsCov6M2 != null) {
                        for (c in 0 until 6) {
                            baCov6Mm2[validBa * 6 + c] = baPointsCov6M2[i * 6 + c].toDouble() * 1.0e6
                        }
                    }
                    validBa++
                }
            }
            val worldPlane = fitWorldPlaneRansac(
                baX, baY, baZ, validBa, meanCamX, meanCamY, meanCamZ,
                inlierThreshMm = BA_SURFACE_INLIER_MM,
                cov6Mm2 = baCov6Mm2,
            ) ?: return Result.failure(
                IllegalStateException("Could not find a clean flat surface in the $validBa BA 3D landmarks — aim at a flat textured desk"),
            )

            // Keep BA surface inliers for fast local ray-support verification (prevents desk-edge spill).
            val supX = DoubleArray(worldPlane.inlierCount.coerceAtLeast(16))
            val supY = DoubleArray(supX.size)
            val supZ = DoubleArray(supX.size)
            var nSup = 0
            for (i in 0 until validBa) {
                val e = abs(worldPlane.nx * baX[i] + worldPlane.ny * baY[i] + worldPlane.nz * baZ[i] + worldPlane.dMm)
                if (e <= BA_SURFACE_INLIER_MM * 1.4 && nSup < supX.size) {
                    supX[nSup] = baX[i]; supY[nSup] = baY[i]; supZ[nSup] = baZ[i]
                    nSup++
                }
            }

            // 3. Intersect every BA-posed calibration frame's laser rays with the global BA desk Π_w
            //    (applying exact per-row rolling-shutter compensation when twist + skew + v_norm are present).
            val maxRays = rawFrames.sumOf { it.rx.size }
            val xs = DoubleArray(maxRays)
            val ys = DoubleArray(maxRays)
            val zs = DoubleArray(maxRays)
            val deskRx = DoubleArray(maxRays)
            val deskRy = DoubleArray(maxRays)
            val deskA = DoubleArray(maxRays)
            val deskDc = DoubleArray(maxRays)
            val rayQual = DoubleArray(maxRays)
            val rayCell = IntArray(maxRays)
            val cellCount = IntArray(DEPTH_ZONES * ARC_QUADS)
            val azAngles = DoubleArray(rawFrames.size)
            var azCount = 0
            var total = 0
            var framesUsed = 0
            val supR2 = BA_SUPPORT_RADIUS_MM * BA_SUPPORT_RADIUS_MM
            val rsTmp3 = DoubleArray(3)
            val rsMid3 = DoubleArray(3)

            for (fi in rawFrames.indices) {
                val f = rawFrames[fi]
                val p = baPoses[fi]
                val r = p.r
                val txMm = p.t[0] * 1000.0
                val tyMm = p.t[1] * 1000.0
                val tzMm = p.t[2] * 1000.0
                val ncxMid = r[0] * worldPlane.nx + r[1] * worldPlane.ny + r[2] * worldPlane.nz
                val ncyMid = r[3] * worldPlane.nx + r[4] * worldPlane.ny + r[5] * worldPlane.nz
                val nczMid = r[6] * worldPlane.nx + r[7] * worldPlane.ny + r[8] * worldPlane.nz
                val dcMmMid = worldPlane.dMm - (ncxMid * txMm + ncyMid * tyMm + nczMid * tzMm)
                if (!nczMid.isFinite() || !dcMmMid.isFinite() || abs(nczMid) < MIN_VIEW_COS) continue

                val om = f.omegaCam
                val vel = f.velCam
                val vn = f.vNorm
                val hasRs = f.skewSec.isFinite() && f.skewSec in 0.0005..0.040 &&
                    om != null && om.size >= 3 && om[0].isFinite() && om[1].isFinite() && om[2].isFinite() &&
                    vel != null && vel.size >= 3 && vel[0].isFinite() && vel[1].isFinite() && vel[2].isFinite() &&
                    vn != null && vn.size == f.rx.size
                var omX = 0.0; var omY = 0.0; var omZ = 0.0
                var velXMm = 0.0; var velYMm = 0.0; var velZMm = 0.0
                if (hasRs) {
                    val ox = om[0].toDouble(); val oy = om[1].toDouble(); val oz = om[2].toDouble()
                    val vx = vel[0].toDouble(); val vy = vel[1].toDouble(); val vz = vel[2].toDouble()
                    val wn = sqrt(ox * ox + oy * oy + oz * oz)
                    val vnMag = sqrt(vx * vx + vy * vy + vz * vz)
                    val wSc = if (wn > LaserRollingShutter.MAX_OMEGA_RAD_S) LaserRollingShutter.MAX_OMEGA_RAD_S / wn else 1.0
                    val vSc = if (vnMag > LaserRollingShutter.MAX_VEL_M_S) LaserRollingShutter.MAX_VEL_M_S / vnMag else 1.0
                    omX = ox * wSc; omY = oy * wSc; omZ = oz * wSc
                    velXMm = vx * vSc * 1000.0; velYMm = vy * vSc * 1000.0; velZMm = vz * vSc * 1000.0
                }
                val frameFocusWeight = if (f.focusSettled) 1.0 else 0.5
                val fQual = f.qual

                var fAdded = 0
                for (k in f.rx.indices) {
                    val rx = f.rx[k].toDouble()
                    val ry = f.ry[k].toDouble()
                    var ncx = ncxMid
                    var ncy = ncyMid
                    var ncz = nczMid
                    var dcMm = dcMmMid
                    var dtRow = 0.0
                    if (hasRs) {
                        dtRow = f.skewSec * (vn[k].toDouble().coerceIn(0.0, 1.0) - 0.5)
                        if (abs(dtRow) > 1e-6) {
                            rodriguesRotateVec(-omX * dtRow, -omY * dtRow, -omZ * dtRow, ncxMid, ncyMid, nczMid, rsTmp3)
                            ncx = rsTmp3[0]; ncy = rsTmp3[1]; ncz = rsTmp3[2]
                            dcMm = dcMmMid + (ncxMid * velXMm + ncyMid * velYMm + nczMid * velZMm) * dtRow
                        }
                    }
                    val den = ncx * rx + ncy * ry + ncz
                    val rLen = sqrt(rx * rx + ry * ry + 1.0)
                    if (!den.isFinite() || abs(den) < MIN_RAY_COS * rLen) continue
                    val z = -dcMm / den
                    if (!z.isFinite() || z < 100.0 || z > 750.0) continue
                    val xc = rx * z; val yc = ry * z
                    // Check proximity to BA desk landmarks when dense enough.
                    if (nSup >= 20) {
                        val pmx: Double; val pmy: Double; val pmz: Double
                        if (hasRs && abs(dtRow) > 1e-6) {
                            rodriguesRotateVec(omX * dtRow, omY * dtRow, omZ * dtRow, xc, yc, z, rsMid3)
                            pmx = rsMid3[0] + velXMm * dtRow
                            pmy = rsMid3[1] + velYMm * dtRow
                            pmz = rsMid3[2] + velZMm * dtRow
                        } else {
                            pmx = xc; pmy = yc; pmz = z
                        }
                        val dx = pmx - txMm; val dy = pmy - tyMm; val dz = pmz - tzMm
                        val wx = r[0] * dx + r[3] * dy + r[6] * dz
                        val wy = r[1] * dx + r[4] * dy + r[7] * dz
                        val wz = r[2] * dx + r[5] * dy + r[8] * dz
                        var near = false
                        var s = 0
                        while (s < nSup) {
                            val ddx = wx - supX[s]; val ddy = wy - supY[s]; val ddz = wz - supZ[s]
                            if (ddx * ddx + ddy * ddy + ddz * ddz <= supR2) {
                                near = true
                                break
                            }
                            s++
                        }
                        if (!near) continue
                    }
                    val qRaw = if (fQual != null && k < fQual.size && fQual[k].isFinite()) {
                        fQual[k].toDouble().coerceIn(0.10, 1.0)
                    } else 1.0
                    val qk = (qRaw * frameFocusWeight).coerceIn(0.10, 1.0)
                    val dBin = depthZoneForMm(z)
                    val cIdx = dBin * ARC_QUADS + f.arcQuad.coerceIn(0, ARC_QUADS - 1)
                    xs[total] = xc; ys[total] = yc; zs[total] = z
                    deskRx[total] = rx; deskRy[total] = ry; deskA[total] = den; deskDc[total] = dcMm
                    rayQual[total] = qk
                    rayCell[total] = cIdx
                    cellCount[cIdx]++
                    total++
                    fAdded++
                }
                if (fAdded > 0) {
                    framesUsed++
                    azAngles[azCount++] = computeSurfaceAzimuthDeg(r, worldPlane)
                }
            }

            if (total < MIN_SOLVE_RAYS || framesUsed < 8) {
                return Result.failure(
                    IllegalStateException("Too few laser rays intersected the BA desk plane ($total rays across $framesUsed frames)"),
                )
            }

            val zSorted = zs.copyOf(total).also { it.sort() }
            val zMinMm = zSorted[total / 10]
            val zMaxMm = zSorted[(total * 9) / 10]
            val zSpanMm = zMaxMm - zMinMm
            if (zSpanMm < 80.0) {
                return Result.failure(IllegalStateException("Depth span too narrow (${zSpanMm.toInt()} mm < 80 mm) — sweep closer and farther"))
            }

            // 4. Cell-balanced, quality-weighted RANSAC + 2-pass Huber-IRLS SVD for initial rigid laser plane.
            val cellW = DoubleArray(total) { k -> 1.0 / cellCount[rayCell[k]].coerceAtLeast(1).toDouble() }
            val ransacStep = max(1, total / 2400)
            var bestScore = 0.0
            var bestCnt = 0
            var bestNx = 0.0; var bestNy = 0.0; var bestNz = 0.0; var bestD = 0.0
            var rng = 0x5DEECE66DL xor total.toLong()
            fun nextInt(bound: Int): Int {
                rng = rng * 6364136223846793005L + 1442695040888963407L
                return ((rng ushr 17) % bound).toInt()
            }
            for (iter in 0 until 450) {
                val i0 = nextInt(total); val i1 = nextInt(total); val i2 = nextInt(total)
                if (i0 == i1 || i1 == i2 || i0 == i2) continue
                val ax = xs[i1] - xs[i0]; val ay = ys[i1] - ys[i0]; val az = zs[i1] - zs[i0]
                val bx = xs[i2] - xs[i0]; val by = ys[i2] - ys[i0]; val bz = zs[i2] - zs[i0]
                val cx = ay * bz - az * by; val cy = az * bx - ax * bz; val cz = ax * by - ay * bx
                val area = sqrt(cx * cx + cy * cy + cz * cz)
                if (area < 1200.0) continue
                var nx = cx / area; var ny = cy / area; var nz = cz / area
                var d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0])
                if (d > 0.0) { nx = -nx; ny = -ny; nz = -nz; d = -d }
                if (!isPhysicallyPlausible(nx, ny, d)) continue
                var cnt = 0
                var score = 0.0
                var k = 0
                while (k < total) {
                    if (abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= LASER_INLIER_MM) {
                        cnt++
                        score += rayQual[k]
                    }
                    k += ransacStep
                }
                if (cnt >= 20 && score > bestScore) {
                    bestScore = score; bestCnt = cnt; bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
                }
            }
            if (bestCnt < 20) {
                return Result.failure(IllegalStateException("Laser plane RANSAC failed to find a consistent rigid sheet"))
            }

            var nx = bestNx; var ny = bestNy; var nz = bestNz; var d = bestD
            val weights = DoubleArray(total)
            for (pass in 0 until 2) {
                val thresh = if (pass == 0) LASER_INLIER_MM * 1.4 else LASER_INLIER_MM * 1.1
                var inlW = 0
                for (k in 0 until total) {
                    val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
                    if (e <= thresh) {
                        val h = if (e <= LASER_HUBER_MM) 1.0 else (LASER_HUBER_MM / e)
                        weights[k] = h * cellW[k] * rayQual[k]
                        inlW++
                    } else {
                        weights[k] = 0.0
                    }
                }
                if (inlW < 60) {
                    return Result.failure(IllegalStateException("Too few inlier laser rays ($inlW) after SVD"))
                }
                val fit = fitWeightedPlane(xs, ys, zs, weights, total)
                    ?: return Result.failure(IllegalStateException("Weighted plane SVD failed"))
                nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
                if (d > 0.0) { nx = -nx; ny = -ny; nz = -nz; d = -d }
            }

            // 5. Exact analytical 3-DoF Huber Levenberg-Marquardt minimizing world-desk error e_desk(n, b).
            val polished = polishOnGlobalDeskLm(
                initNx = nx, initNy = ny, initNz = nz, initD = d,
                deskRx = deskRx, deskRy = deskRy, deskA = deskA, deskDc = deskDc,
                rayQual = rayQual, rayCell = rayCell, cellCount = cellCount, nRays = total,
            )
            var deskMadMm = Double.NaN
            if (polished != null) {
                nx = polished[0]; ny = polished[1]; nz = polished[2]; d = polished[3]
                deskMadMm = polished[4]
            }
            if (!isPhysicallyPlausible(nx, ny, d)) {
                return Result.failure(IllegalStateException("Solved plane out of physical bounds (B=${(-d).toInt()} mm)"))
            }

            // 6. Compute honest metrology metrics: MAD, inlier ratio, depth-third bias, Fisher uncertainty.
            val verticalStripe = abs(nx) >= abs(ny)
            val errs = DoubleArray(total)
            val inlZ = DoubleArray(total)
            val inlLong = DoubleArray(total)
            val inlSigned = DoubleArray(total)
            var inl = 0
            var wSumM = 0.0; var mx = 0.0; var my = 0.0; var mz = 0.0
            for (k in 0 until total) {
                val sr = nx * xs[k] + ny * ys[k] + nz * zs[k] + d
                val e = abs(sr)
                if (e <= LASER_INLIER_MM * 1.2) {
                    errs[inl] = e
                    inlZ[inl] = zs[k]
                    inlLong[inl] = if (verticalStripe) ys[k] else xs[k]
                    inlSigned[inl] = sr
                    inl++
                    val wk = (if (e <= LASER_HUBER_MM) 1.0 else (LASER_HUBER_MM / e)) * cellW[k] * rayQual[k]
                    weights[k] = wk
                    wSumM += wk; mx += wk * xs[k]; my += wk * ys[k]; mz += wk * zs[k]
                } else {
                    weights[k] = 0.0
                }
            }
            if (inl < 60) {
                return Result.failure(IllegalStateException("Insufficient final inlier rays ($inl/$total)"))
            }
            errs.sort(0, inl)
            val madMm = errs[inl / 2]
            inlLong.sort(0, inl)
            val ySpanMm = inlLong[(inl * 9) / 10] - inlLong[inl / 10]

            val inlZSorted = inlZ.copyOf(inl).also { it.sort() }
            val z33 = inlZSorted[inl / 3]; val z66 = inlZSorted[(inl * 2) / 3]
            val nearR = DoubleArray(inl); val midR = DoubleArray(inl); val farR = DoubleArray(inl)
            var nNear = 0; var nMid = 0; var nFar = 0
            for (k in 0 until inl) {
                when {
                    inlZ[k] <= z33 -> nearR[nNear++] = inlSigned[k]
                    inlZ[k] >= z66 -> farR[nFar++] = inlSigned[k]
                    else -> midR[nMid++] = inlSigned[k]
                }
            }
            var maxBinBiasMm = 0.0
            if (nNear >= 8) { nearR.sort(0, nNear); maxBinBiasMm = max(maxBinBiasMm, abs(nearR[nNear / 2])) }
            if (nMid >= 8) { midR.sort(0, nMid); maxBinBiasMm = max(maxBinBiasMm, abs(midR[nMid / 2])) }
            if (nFar >= 8) { farR.sort(0, nFar); maxBinBiasMm = max(maxBinBiasMm, abs(farR[nFar / 2])) }

            val meanX = if (wSumM > 1e-6) mx / wSumM else 0.0
            val meanY = if (wSumM > 1e-6) my / wSumM else 0.0
            val meanZ = if (wSumM > 1e-6) mz / wSumM else 300.0

            var ezx = -nz * nx; var ezy = -nz * ny; var ezz = 1.0 - nz * nz
            val ezLen = sqrt(ezx * ezx + ezy * ezy + ezz * ezz)
            if (ezLen > 1e-6) { ezx /= ezLen; ezy /= ezLen; ezz /= ezLen } else { ezx = 0.0; ezy = 0.0; ezz = 1.0 }
            val eyx = ny * ezz - nz * ezy; val eyy = nz * ezx - nx * ezz; val eyz = nx * ezy - ny * ezx
            var wCov = 0.0; var sUU = 0.0; var sVV = 0.0; var sUV = 0.0
            for (k in 0 until total) {
                val wk = weights[k]
                if (wk <= 0.0) continue
                val dx = xs[k] - meanX; val dy = ys[k] - meanY; val dz = zs[k] - meanZ
                val uk = dx * ezx + dy * ezy + dz * ezz
                val vk = dx * eyx + dy * eyy + dz * eyz
                wCov += wk; sUU += wk * uk * uk; sVV += wk * vk * vk; sUV += wk * uk * vk
            }
            val cUU = if (wCov > 1e-6) sUU / wCov else 0.0
            val cVV = if (wCov > 1e-6) sVV / wCov else 0.0
            val cUV = if (wCov > 1e-6) sUV / wCov else 0.0
            var activeDepthZones = 0
            for (dz in 0 until DEPTH_ZONES) {
                var s = 0
                for (q in 0 until ARC_QUADS) s += cellCount[dz * ARC_QUADS + q]
                if (s >= 12) activeDepthZones++
            }
            val nEff = max(4.0, min(framesUsed.toDouble(), activeDepthZones * 4.0))
            val sigmaPerp = max(0.20, 1.4826 * madMm)
            val detCov = cUU * cVV - cUV * cUV
            val varFac = (sigmaPerp * sigmaPerp) / nEff
            val sigmaYawRad = when {
                detCov > 1.0 && cVV > 0.0 -> sqrt((varFac * (cVV / detCov)).coerceAtLeast(0.0))
                cUU > 1.0 -> sqrt(varFac / cUU)
                else -> Double.NaN
            }
            val sigmaRollRad = when {
                detCov > 1.0 && cUU > 0.0 -> sqrt((varFac * (cUU / detCov)).coerceAtLeast(0.0))
                cVV > 1.0 -> sqrt(varFac / cVV)
                else -> Double.NaN
            }
            val sigmaYawDeg = if (sigmaYawRad.isFinite()) Math.toDegrees(sigmaYawRad) else Double.NaN
            val sigmaRollDeg = if (sigmaRollRad.isFinite()) Math.toDegrees(sigmaRollRad) else Double.NaN
            val sigmaDmMm = sigmaPerp / sqrt(nEff)
            val leverMm = max(abs(200.0 - meanZ), abs(350.0 - meanZ)).coerceAtLeast(60.0)
            val sigmaPerpScan = if (sigmaYawRad.isFinite()) hypot(sigmaDmMm, leverMm * sigmaYawRad) else sigmaDmMm
            val estErr30cmMm = hypot(sigmaPerpScan, maxBinBiasMm) * (300.0 / abs(d).coerceAtLeast(25.0))
            val azSpanDeg = computeCircularSpanDeg(azAngles, azCount)

            val plane = AutoLaserPlane.PlaneModel(
                nx = nx,
                ny = ny,
                nz = nz,
                dMm = d,
                residualMadMm = madMm,
                inlierCount = inl,
                zSpanMm = zSpanMm,
                source = AutoLaserPlane.SOURCE_VIO_GUIDED_BA,
                totalPoints = total,
                activeBins = activeDepthZones,
                framesAccepted = framesUsed,
                zMinMm = zMinMm,
                zMaxMm = zMaxMm,
                ySpanMm = ySpanMm,
                surfaceMadMm = worldPlane.madMm,
                maxBinBiasMm = maxBinBiasMm,
                sigmaYawDeg = sigmaYawDeg,
                sigmaRollDeg = sigmaRollDeg,
                estErr30cmMm = estErr30cmMm,
                azimuthSpanDeg = azSpanDeg,
                deskMadMm = deskMadMm,
                calibratedAtMs = System.currentTimeMillis(),
            )

            val summary = String.format(
                Locale.US,
                "B=%.1f mm · Yaw %+.2f° · Roll %+.2f° · Desk ±%.2f mm · Z %.0f–%.0f cm · Az %.0f° (%s)",
                plane.baselineMm, plane.yawDeg, plane.rollDeg,
                if (deskMadMm.isFinite()) deskMadMm else madMm,
                zMinMm * 0.1, zMaxMm * 0.1, azSpanDeg, solverLabel,
            )

            return Result.success(
                SolveResult(
                    plane = plane,
                    solverLabel = solverLabel,
                    solvedOnPc = solvedOnPc,
                    baRmsPx = baRmsPx,
                    baSurfaceMadMm = worldPlane.madMm,
                    baLandmarksUsed = worldPlane.inlierCount,
                    framesUsed = framesUsed,
                    elapsedSec = elapsedSec,
                    summary = summary,
                ),
            )
        }

        private fun isPhysicallyPlausible(nx: Double, ny: Double, dMm: Double): Boolean =
            (-dMm in MIN_BASELINE_MM..MAX_BASELINE_MM) && max(abs(nx), abs(ny)) >= MIN_MAJOR_AXIS_NORMAL

        private fun computeSurfaceAzimuthDeg(r: DoubleArray, plane: WorldPlane): Double {
            // Camera optical axis in world: z_w = R_cw^T * (0,0,1) = (r[6], r[7], r[8])
            val zx = r[6]; val zy = r[7]; val zz = r[8]
            val dot = zx * plane.nx + zy * plane.ny + zz * plane.nz
            val px = zx - dot * plane.nx
            val py = zy - dot * plane.ny
            val pz = zz - dot * plane.nz
            // Build deterministic tangent frame (t1, t2) on the world plane.
            val ax = if (abs(plane.nz) < 0.9) 0.0 else 1.0
            val ay = 0.0
            val az = if (abs(plane.nz) < 0.9) 1.0 else 0.0
            var t1x = ay * plane.nz - az * plane.ny
            var t1y = az * plane.nx - ax * plane.nz
            var t1z = ax * plane.ny - ay * plane.nx
            val l1 = sqrt(t1x * t1x + t1y * t1y + t1z * t1z).coerceAtLeast(1e-6)
            t1x /= l1; t1y /= l1; t1z /= l1
            val t2x = plane.ny * t1z - plane.nz * t1y
            val t2y = plane.nz * t1x - plane.nx * t1z
            val t2z = plane.nx * t1y - plane.ny * t1x
            val u = px * t1x + py * t1y + pz * t1z
            val v = px * t2x + py * t2y + pz * t2z
            var deg = Math.toDegrees(atan2(v, u))
            if (deg < 0.0) deg += 360.0
            return deg
        }

        private fun computeCircularSpanDeg(anglesDeg: DoubleArray, count: Int): Double {
            if (count < 2) return 0.0
            val a = anglesDeg.copyOf(count).also { it.sort() }
            var maxGap = (a[0] + 360.0) - a[count - 1]
            for (i in 1 until count) {
                val g = a[i] - a[i - 1]
                if (g > maxGap) maxGap = g
            }
            return (360.0 - maxGap).coerceIn(0.0, 360.0)
        }

        private fun verifyPlaneOnPoints(
            p: WorldPlane,
            xs: DoubleArray,
            ys: DoubleArray,
            zs: DoubleArray,
            n: Int,
            threshMm: Double,
        ): Boolean {
            if (n < 5) return false
            var inl = 0
            for (i in 0 until n) {
                if (abs(p.nx * xs[i] + p.ny * ys[i] + p.nz * zs[i] + p.dMm) <= threshMm) inl++
            }
            return inl >= max(4, (n * 45) / 100)
        }

        /**
         * Normal-projected inverse-variance weights `1 / (n^T Sigma_3D n + sigma_floor^2)`,
         * normalized and clamped to [0.05, 10.0] around median precision. Returns null if
         * fewer than 10 points have valid 3D covariance.
         */
        private fun computeNormalPrecisionWeights(
            nx: Double,
            ny: Double,
            nz: Double,
            cov6Mm2: DoubleArray?,
            n: Int,
            sigmaFloorMm: Double = 0.5,
        ): DoubleArray? {
            if (cov6Mm2 == null || cov6Mm2.size < n * 6) return null
            val floor2 = sigmaFloorMm * sigmaFloorMm
            val raw = DoubleArray(n)
            val validVals = DoubleArray(n)
            var nValid = 0
            val nx2 = nx * nx; val ny2 = ny * ny; val nz2 = nz * nz
            val nxy2 = 2.0 * nx * ny; val nxz2 = 2.0 * nx * nz; val nyz2 = 2.0 * ny * nz
            for (i in 0 until n) {
                val b = i * 6
                val cxx = cov6Mm2[b]
                val cyy = cov6Mm2[b + 3]
                val czz = cov6Mm2[b + 5]
                if (cxx > 0.0 && cyy > 0.0 && czz > 0.0) {
                    val vn = nx2 * cxx + ny2 * cyy + nz2 * czz +
                        nxy2 * cov6Mm2[b + 1] + nxz2 * cov6Mm2[b + 2] + nyz2 * cov6Mm2[b + 4]
                    if (vn.isFinite() && vn > 0.0) {
                        val invV = 1.0 / (vn + floor2)
                        raw[i] = invV
                        validVals[nValid++] = invV
                        continue
                    }
                }
                raw[i] = -1.0
            }
            if (nValid < 10) return null
            validVals.sort(0, nValid)
            val med = validVals[nValid / 2]
            if (!med.isFinite() || med <= 0.0) return null
            for (i in 0 until n) {
                raw[i] = if (raw[i] > 0.0) (raw[i] / med).coerceIn(0.05, 10.0) else 1.0
            }
            return raw
        }

        private fun fitWorldPlaneRansac(
            xs: DoubleArray,
            ys: DoubleArray,
            zs: DoubleArray,
            n: Int,
            camWx: Double,
            camWy: Double,
            camWz: Double,
            inlierThreshMm: Double,
            cov6Mm2: DoubleArray? = null,
        ): WorldPlane? {
            if (n < MIN_LIVE_SURFACE_PTS) return null
            val step = max(1, n / 400)

            // Bias RANSAC triplet sampling toward sharpest 65% of landmarks when Sigma_3D is available.
            var samplePool: IntArray? = null
            if (cov6Mm2 != null && cov6Mm2.size >= n * 6 && n >= 20) {
                val traces = DoubleArray(n)
                var validTr = 0
                for (i in 0 until n) {
                    val b = i * 6
                    val c0 = cov6Mm2[b]; val c3 = cov6Mm2[b + 3]; val c5 = cov6Mm2[b + 5]
                    val tr = c0 + c3 + c5
                    if (c0 > 0.0 && c3 > 0.0 && c5 > 0.0 && tr.isFinite() && tr > 0.0) {
                        traces[validTr++] = tr
                    }
                }
                if (validTr >= max(16, n / 3)) {
                    traces.sort(0, validTr)
                    val cutTr = traces[(validTr * 65) / 100]
                    val tmp = IntArray(n)
                    var pc = 0
                    for (i in 0 until n) {
                        val b = i * 6
                        val tr = cov6Mm2[b] + cov6Mm2[b + 3] + cov6Mm2[b + 5]
                        if (cov6Mm2[b] > 0.0 && tr.isFinite() && tr <= cutTr) tmp[pc++] = i
                    }
                    if (pc >= 12) samplePool = tmp.copyOf(pc)
                }
            }

            var bestScore = 0.0
            var bNx = 0.0; var bNy = 0.0; var bNz = 1.0; var bD = 0.0
            var rng = 0x123456789ABCDEFL xor n.toLong()
            fun nextInt(bound: Int): Int {
                rng = rng * 6364136223846793005L + 1442695040888963407L
                return ((rng ushr 17) % bound).toInt()
            }
            val poolLen = samplePool?.size ?: n
            for (iter in 0 until 220) {
                val r0 = nextInt(poolLen); val r1 = nextInt(poolLen); val r2 = nextInt(poolLen)
                if (r0 == r1 || r1 == r2 || r0 == r2) continue
                val i0 = samplePool?.get(r0) ?: r0
                val i1 = samplePool?.get(r1) ?: r1
                val i2 = samplePool?.get(r2) ?: r2
                val ax = xs[i1] - xs[i0]; val ay = ys[i1] - ys[i0]; val az = zs[i1] - zs[i0]
                val bx = xs[i2] - xs[i0]; val by = ys[i2] - ys[i0]; val bz = zs[i2] - zs[i0]
                val cx = ay * bz - az * by; val cy = az * bx - ax * bz; val cz = ax * by - ay * bx
                val area = sqrt(cx * cx + cy * cy + cz * cz)
                if (area < 2000.0) continue
                val nx = cx / area; val ny = cy / area; val nz = cz / area
                val d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0])
                var score = 0.0
                var cnt = 0
                var k = 0
                val useCovScore = cov6Mm2 != null && cov6Mm2.size >= n * 6
                val nx2 = nx * nx; val ny2 = ny * ny; val nz2 = nz * nz
                val nxy2 = 2.0 * nx * ny; val nxz2 = 2.0 * nx * nz; val nyz2 = 2.0 * ny * nz
                while (k < n) {
                    if (abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= inlierThreshMm) {
                        cnt++
                        if (useCovScore && cov6Mm2!![k * 6] > 0.0) {
                            val b = k * 6
                            val vn = nx2 * cov6Mm2[b] + ny2 * cov6Mm2[b + 3] + nz2 * cov6Mm2[b + 5] +
                                nxy2 * cov6Mm2[b + 1] + nxz2 * cov6Mm2[b + 2] + nyz2 * cov6Mm2[b + 4]
                            score += if (vn.isFinite() && vn > 0.0) (1.0 / (1.0 + vn * 0.25)) else 1.0
                        } else {
                            score += 1.0
                        }
                    }
                    k += step
                }
                if (cnt >= 6 && score > bestScore) {
                    bestScore = score; bNx = nx; bNy = ny; bNz = nz; bD = d
                }
            }
            if (bestScore < 3.0) return null

            var nx = bNx; var ny = bNy; var nz = bNz; var d = bD
            val w = DoubleArray(n)
            // 3-pass Huber + normal-projected Sigma_3D weighted IRLS SVD.
            val mults = doubleArrayOf(1.5, 1.25, 1.15)
            for (pass in 0 until 3) {
                val th = inlierThreshMm * mults[pass]
                val wp = computeNormalPrecisionWeights(nx, ny, nz, cov6Mm2, n)
                var cnt = 0
                for (i in 0 until n) {
                    val e = abs(nx * xs[i] + ny * ys[i] + nz * zs[i] + d)
                    if (e <= th) {
                        val wh = if (e <= 1.5) 1.0 else (1.5 / e)
                        w[i] = if (wp != null) wh * wp[i] else wh
                        cnt++
                    } else w[i] = 0.0
                }
                if (cnt < 8) return null
                val fit = fitWeightedPlane(xs, ys, zs, w, n) ?: return null
                nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
            }
            // Orient plane normal toward the camera side (n · camW + d > 0).
            if (nx * camWx + ny * camWy + nz * camWz + d < 0.0) {
                nx = -nx; ny = -ny; nz = -nz; d = -d
            }
            val errs = DoubleArray(n)
            var inl = 0
            for (i in 0 until n) {
                val e = abs(nx * xs[i] + ny * ys[i] + nz * zs[i] + d)
                if (e <= inlierThreshMm * 1.2) errs[inl++] = e
            }
            if (inl < max(8, (n * 35) / 100)) return null
            errs.sort(0, inl)
            val mad = errs[inl / 2]
            if (!mad.isFinite() || mad > inlierThreshMm * 0.75) return null
            return WorldPlane(nx, ny, nz, d, mad, inl)
        }

        /** Smallest-eigenvector weighted 3x3 symmetric plane fit (exact Jacobi eigensolver). */
        private fun fitWeightedPlane(
            xs: DoubleArray,
            ys: DoubleArray,
            zs: DoubleArray,
            weights: DoubleArray,
            n: Int,
        ): DoubleArray? {
            var ws = 0.0; var mx = 0.0; var my = 0.0; var mz = 0.0
            for (i in 0 until n) {
                val wk = weights[i]
                if (wk <= 0.0) continue
                ws += wk; mx += wk * xs[i]; my += wk * ys[i]; mz += wk * zs[i]
            }
            if (ws < 1e-9) return null
            mx /= ws; my /= ws; mz /= ws

            var a00 = 0.0; var a01 = 0.0; var a02 = 0.0
            var a11 = 0.0; var a12 = 0.0; var a22 = 0.0
            for (i in 0 until n) {
                val wk = weights[i]
                if (wk <= 0.0) continue
                val dx = xs[i] - mx; val dy = ys[i] - my; val dz = zs[i] - mz
                a00 += wk * dx * dx; a01 += wk * dx * dy; a02 += wk * dx * dz
                a11 += wk * dy * dy; a12 += wk * dy * dz; a22 += wk * dz * dz
            }
            val A = arrayOf(
                doubleArrayOf(a00, a01, a02),
                doubleArrayOf(a01, a11, a12),
                doubleArrayOf(a02, a12, a22),
            )
            val V = arrayOf(
                doubleArrayOf(1.0, 0.0, 0.0),
                doubleArrayOf(0.0, 1.0, 0.0),
                doubleArrayOf(0.0, 0.0, 1.0),
            )
            for (sweep in 0 until 24) {
                var p = 0; var q = 1
                var maxOff = abs(A[0][1])
                if (abs(A[0][2]) > maxOff) { maxOff = abs(A[0][2]); p = 0; q = 2 }
                if (abs(A[1][2]) > maxOff) { maxOff = abs(A[1][2]); p = 1; q = 2 }
                if (maxOff < 1e-12) break
                val app = A[p][p]; val aqq = A[q][q]; val apq = A[p][q]
                val tau = (aqq - app) / (2.0 * apq)
                val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
                val c = 1.0 / sqrt(1.0 + t * t)
                val s = t * c
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = 0.0; A[q][p] = 0.0
                val rIdx = 3 - p - q
                val arp = A[rIdx][p]; val arq = A[rIdx][q]
                A[rIdx][p] = c * arp - s * arq; A[p][rIdx] = A[rIdx][p]
                A[rIdx][q] = s * arp + c * arq; A[q][rIdx] = A[rIdx][q]
                for (row in 0 until 3) {
                    val vp = V[row][p]; val vq = V[row][q]
                    V[row][p] = c * vp - s * vq
                    V[row][q] = s * vp + c * vq
                }
            }
            var minCol = 0
            if (A[1][1] < A[minCol][minCol]) minCol = 1
            if (A[2][2] < A[minCol][minCol]) minCol = 2
            var nx = V[0][minCol]; var ny = V[1][minCol]; var nz = V[2][minCol]
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            if (!len.isFinite() || len < 1e-9) return null
            nx /= len; ny /= len; nz /= len
            val d = -(nx * mx + ny * my + nz * mz)
            return doubleArrayOf(nx, ny, nz, d)
        }

        private fun rodriguesRotateVec(
            rx: Double,
            ry: Double,
            rz: Double,
            px: Double,
            py: Double,
            pz: Double,
            out3: DoubleArray,
        ) {
            val theta = sqrt(rx * rx + ry * ry + rz * rz)
            if (theta > 1e-9) {
                val kx = rx / theta
                val ky = ry / theta
                val kz = rz / theta
                val s = sin(theta)
                val c = cos(theta)
                val c1 = 1.0 - c
                val kdp = kx * px + ky * py + kz * pz
                val cxp = ky * pz - kz * py
                val cyp = kz * px - kx * pz
                val czp = kx * py - ky * px
                out3[0] = px * c + cxp * s + kx * kdp * c1
                out3[1] = py * c + cyp * s + ky * kdp * c1
                out3[2] = pz * c + czp * s + kz * kdp * c1
            } else {
                out3[0] = px + (ry * pz - rz * py)
                out3[1] = py + (rz * px - rx * pz)
                out3[2] = pz + (rx * py - ry * px)
            }
        }

        private fun polishOnGlobalDeskLm(
            initNx: Double,
            initNy: Double,
            initNz: Double,
            initD: Double,
            deskRx: DoubleArray,
            deskRy: DoubleArray,
            deskA: DoubleArray,
            deskDc: DoubleArray,
            rayQual: DoubleArray,
            rayCell: IntArray,
            cellCount: IntArray,
            nRays: Int,
        ): DoubleArray? {
            val errBuf = DoubleArray(nRays)
            fun evalMad(cx: Double, cy: Double, cz: Double, bMm: Double): Double {
                var m = 0
                for (k in 0 until nRays) {
                    val den = cx * deskRx[k] + cy * deskRy[k] + cz
                    if (den <= 0.05) continue
                    val e = abs((bMm * deskA[k]) / den + deskDc[k])
                    if (e.isFinite()) errBuf[m++] = e
                }
                if (m < 60) return Double.NaN
                errBuf.sort(0, m)
                return errBuf[m / 2]
            }

            var nx = initNx; var ny = initNy; var nz = initNz
            var b = -initD
            val initMad = evalMad(nx, ny, nz, b)
            if (!initMad.isFinite()) return null
            var bestNx = nx; var bestNy = ny; var bestNz = nz; var bestB = b; var bestMad = initMad
            var lambda = 1e-3

            for (iter in 0 until 10) {
                val delta = max(0.6, 1.5 * bestMad)
                val clip = max(10.0, 6.0 * bestMad)
                var ux = -nz * nx; var uy = -nz * ny; var uz = 1.0 - nz * nz
                val uLen = sqrt(ux * ux + uy * uy + uz * uz)
                if (uLen > 1e-5) { ux /= uLen; uy /= uLen; uz /= uLen } else { ux = 1.0; uy = 0.0; uz = 0.0 }
                val vx = ny * uz - nz * uy; val vy = nz * ux - nx * uz; val vz = nx * uy - ny * ux

                var h00 = 0.0; var h01 = 0.0; var h02 = 0.0
                var h11 = 0.0; var h12 = 0.0; var h22 = 0.0
                var g0 = 0.0; var g1 = 0.0; var g2 = 0.0
                var used = 0
                for (k in 0 until nRays) {
                    val rx = deskRx[k]; val ry = deskRy[k]
                    val den = nx * rx + ny * ry + nz
                    if (den <= 0.05) continue
                    val aVal = deskA[k]
                    val res = (b * aVal) / den + deskDc[k]
                    val aRes = abs(res)
                    if (!aRes.isFinite() || aRes > clip) continue
                    val wCell = 1.0 / cellCount[rayCell[k]].coerceAtLeast(1).toDouble()
                    val wHuber = if (aRes <= delta) 1.0 else (delta / aRes)
                    val wt = wCell * wHuber * rayQual[k]
                    val jb = aVal / den
                    val sc = -(b * aVal) / (den * den)
                    val ja = sc * (ux * rx + uy * ry + uz)
                    val jbt = sc * (vx * rx + vy * ry + vz)
                    h00 += wt * ja * ja; h01 += wt * ja * jbt; h02 += wt * ja * jb
                    h11 += wt * jbt * jbt; h12 += wt * jbt * jb; h22 += wt * jb * jb
                    g0 += wt * ja * res; g1 += wt * jbt * res; g2 += wt * jb * res
                    used++
                }
                if (used < 60) break
                val d00 = h00 + lambda * max(h00, 1e-3)
                val d11 = h11 + lambda * max(h11, 1e-3)
                val d22 = h22 + lambda * max(h22, 1e-3)
                val c00 = d11 * d22 - h12 * h12
                val c01 = h02 * h12 - h01 * d22
                val c02 = h01 * h12 - h02 * d11
                val c11 = d00 * d22 - h02 * h02
                val c12 = h01 * h02 - d00 * h12
                val c22 = d00 * d11 - h01 * h01
                val det = d00 * c00 + h01 * c01 + h02 * c02
                if (!det.isFinite() || abs(det) < 1e-12) break
                val invDet = 1.0 / det
                val da = (-(c00 * g0 + c01 * g1 + c02 * g2) * invDet).coerceIn(-0.05, 0.05)
                val db = (-(c01 * g0 + c11 * g1 + c12 * g2) * invDet).coerceIn(-0.05, 0.05)
                val dB = (-(c02 * g0 + c12 * g1 + c22 * g2) * invDet).coerceIn(-8.0, 8.0)

                var cnx = nx + da * ux + db * vx
                var cny = ny + da * uy + db * vy
                var cnz = nz + da * uz + db * vz
                val nLen = sqrt(cnx * cnx + cny * cny + cnz * cnz)
                val cb = b + dB
                if (!nLen.isFinite() || nLen < 1e-6 || !cb.isFinite()) break
                cnx /= nLen; cny /= nLen; cnz /= nLen
                if (!isPhysicallyPlausible(cnx, cny, -cb)) {
                    lambda *= 10.0; continue
                }
                val candMad = evalMad(cnx, cny, cnz, cb)
                if (candMad.isFinite() && candMad <= bestMad + 0.01) {
                    nx = cnx; ny = cny; nz = cnz; b = cb
                    if (candMad < bestMad) { bestNx = nx; bestNy = ny; bestNz = nz; bestB = b; bestMad = candMad }
                    lambda = max(1e-5, lambda * 0.3)
                    if (abs(da) < 1e-4 && abs(db) < 1e-4 && abs(dB) < 0.02) break
                } else {
                    lambda *= 8.0
                    if (lambda > 1e3) break
                }
            }
            return doubleArrayOf(bestNx, bestNy, bestNz, -bestB, bestMad)
        }

        private fun projectWorldToWidePx(
            wxMm: Double,
            wyMm: Double,
            wzMm: Double,
            r: DoubleArray,
            txMm: Double,
            tyMm: Double,
            tzMm: Double,
            cam: StereoLaserTriangulator.CameraModel,
            outUv: FloatArray,
        ): Boolean {
            if (!wxMm.isFinite() || !wyMm.isFinite() || !wzMm.isFinite()) return false
            val xc = r[0] * wxMm + r[1] * wyMm + r[2] * wzMm + txMm
            val yc = r[3] * wxMm + r[4] * wyMm + r[5] * wzMm + tyMm
            val zc = r[6] * wxMm + r[7] * wyMm + r[8] * wzMm + tzMm
            if (!zc.isFinite() || zc < 80.0 || zc > 2500.0) return false
            val xn = xc / zc; val yn = yc / zc
            if (abs(xn) > 1.35 || abs(yn) > 1.15) return false
            val r2 = xn * xn + yn * yn
            val dist = cam.dist
            val k1 = if (dist.isNotEmpty()) dist[0] else 0.0
            val k2 = if (dist.size > 1) dist[1] else 0.0
            val p1 = if (dist.size > 2) dist[2] else 0.0
            val p2 = if (dist.size > 3) dist[3] else 0.0
            val k3 = if (dist.size > 4) dist[4] else 0.0
            val rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            val u = cam.fx * xd + cam.cx
            val v = cam.fy * yd + cam.cy
            if (!u.isFinite() || !v.isFinite()) return false
            if (u < 0.0 || u >= cam.width.toDouble() || v < 0.0 || v >= cam.height.toDouble()) return false
            outUv[0] = u.toFloat(); outUv[1] = v.toFloat()
            return true
        }
    }
}
