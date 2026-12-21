package com.rawmechatronics.easyscanner

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Compact 3D world-space rough surface mesh built from multi-view U2-Net foreground silhouettes
 * fused with one-shot CREStereo metric depth carving/points.
 *
 * Used at 60 FPS (< 0.08 ms/frame) to intersect the calibrated laser sheet with the front surface
 * of the object and drive proactive Wide VCM focus (`D = 1 / Z_surface` -> calibrated `K(D)`),
 * without imposing a hard 3D capture clip that could slice off object geometry under VIO drift.
 */
class RoughMesh3D(
    /** Packed world-space surface points `[wx0, wy0, wz0, ...]` in metres. */
    val surfacePtsWorldM: FloatArray,
    /** Packed unit outward surface normals `[nx0, ny0, nz0, ...]` in world coordinates. */
    val surfaceNormalsWorld: FloatArray,
    /** Number of surface points (`surfacePtsWorldM.size / 3`). */
    val pointCount: Int,
    /** Approximate voxel spacing of the rough surface in metres. */
    val spacingM: Float,
    /** Upright bounding box wrapping the rough mesh (reused for wireframe/gizmo/range display). */
    val anchor: TargetTracker3D.Anchor,
    /** Total views fused (2..6). */
    val viewCount: Int,
    /** Number of views that also contributed CREStereo metric depth. */
    val stereoViewCount: Int,
) {
    data class FocusSliceResult(
        val valid: Boolean,
        val onLaserPlane: Boolean,
        val focusDiopters: Float,
        val surfaceDepthM: Double,
        val liveLaserTrimmed: Boolean,
        val normCx: Float,
        val normCy: Float,
        val normHalfW: Float,
        val normHalfH: Float,
        /** Projected 2D analysis-pixel coordinates `[u0, v0, ...]` where the laser plane slices the mesh. */
        val slicePtsPx: FloatArray,
        val sliceCount: Int,
        /** Subsampled projected 2D front-facing rough-mesh points `[u0, v0, ...]` for viewfinder preview. */
        val meshPreviewPx: FloatArray,
        val meshPreviewCount: Int,
    )

    /** Returns a translated copy when the user manually nudges/drags the box. */
    fun translated(dx: Double, dy: Double, dz: Double): RoughMesh3D {
        val pts = FloatArray(pointCount * 3)
        for (i in 0 until pointCount) {
            val b = i * 3
            pts[b] = (surfacePtsWorldM[b] + dx).toFloat()
            pts[b + 1] = (surfacePtsWorldM[b + 1] + dy).toFloat()
            pts[b + 2] = (surfacePtsWorldM[b + 2] + dz).toFloat()
        }
        val nextAnchor = anchor.copy(wx = anchor.wx + dx, wy = anchor.wy + dy, wz = anchor.wz + dz)
        return RoughMesh3D(
            pts, surfaceNormalsWorld, pointCount, spacingM, nextAnchor, viewCount, stereoViewCount,
        )
    }

    /** Returns a shallow copy with an updated bounding-box [newAnchor] (e.g. after box resize). */
    fun withAnchor(newAnchor: TargetTracker3D.Anchor): RoughMesh3D = RoughMesh3D(
        surfacePtsWorldM, surfaceNormalsWorld, pointCount, spacingM, newAnchor, viewCount, stereoViewCount,
    )

    /**
     * Intersects the front-facing rough mesh surface with the calibrated camera-frame laser plane
     * `laserPlaneCamMm = [nx, ny, nz, dMm]` (if present) and computes the optimal front-surface
     * focus distance (`focusDiopters = 1 / Z_surface`) plus projected preview & slice pixels.
     *
     * When live `LASER_CAM` points land within ±65 mm of the rough-mesh laser slice (confirmed on
     * the object, never on a far background wall), smoothly trims focus to the real laser depth.
     * When the laser plane misses the mesh (or is not calibrated yet), falls back to the frontmost
     * visible surface of the rough mesh (never the back center of the box).
     */
    fun evaluateLaserPlaneFocus(
        pose: RigidPose,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        frameW: Int,
        frameH: Int,
        dist: DoubleArray? = null,
        laserPlaneCamMm: DoubleArray? = null,
        liveLaserCamMm: FloatArray? = null,
        liveLaserCount: Int = 0,
    ): FocusSliceResult {
        if (pointCount <= 0 || frameW <= 0 || frameH <= 0) {
            return EMPTY_SLICE
        }
        val effFx = if (fx.isFinite() && fx > 10.0) fx else frameW * 0.72
        val effFy = if (fy.isFinite() && fy > 10.0) fy else effFx
        val effCx = if (cx.isFinite() && cx > 1.0) cx else frameW * 0.5
        val effCy = if (cy.isFinite() && cy > 1.0) cy else frameH * 0.5

        val r = pose.r
        val t = pose.t
        val hasPlane = laserPlaneCamMm != null && laserPlaneCamMm.size >= 4 &&
            laserPlaneCamMm[0].isFinite() && laserPlaneCamMm[1].isFinite() &&
            laserPlaneCamMm[2].isFinite() && laserPlaneCamMm[3].isFinite()
        val pnx = if (hasPlane) laserPlaneCamMm[0] else 0.0
        val pny = if (hasPlane) laserPlaneCamMm[1] else 0.0
        val pnz = if (hasPlane) laserPlaneCamMm[2] else 0.0
        val pdMm = if (hasPlane) laserPlaneCamMm[3] else 0.0
        val sliceHalfBandMm = max(16.0, spacingM * 1600.0)

        val frontZ = DoubleArray(pointCount)
        var frontN = 0
        var fMinU = Float.POSITIVE_INFINITY; var fMaxU = Float.NEGATIVE_INFINITY
        var fMinV = Float.POSITIVE_INFINITY; var fMaxV = Float.NEGATIVE_INFINITY

        val sliceZ = DoubleArray(pointCount)
        var sliceN = 0
        var sMinU = Float.POSITIVE_INFINITY; var sMaxU = Float.NEGATIVE_INFINITY
        var sMinV = Float.POSITIVE_INFINITY; var sMaxV = Float.NEGATIVE_INFINITY

        val previewMax = min(MAX_PREVIEW_DOTS, pointCount)
        val previewStep = (pointCount + previewMax - 1) / previewMax
        val previewPx = FloatArray(previewMax * 2)
        var previewN = 0

        val slicePx = FloatArray(MAX_SLICE_DOTS * 2)
        var slicePxN = 0
        val uvScratch = DoubleArray(2)

        val wF = frameW.toFloat()
        val hF = frameH.toFloat()

        val nativeProjScreen: FloatArray? = if (pointCount >= 32 && runCatching { NativeLib.hasSuperVins }.getOrDefault(false)) {
            runCatching {
                val buf = FloatArray(pointCount * 2)
                NativeLib.nativeProjectWorldPointsToScreen(
                    worldPts = surfacePtsWorldM,
                    inOffset = 0,
                    pointCount = pointCount,
                    inStride = 3,
                    poseR9 = r,
                    poseT3 = t,
                    fx = effFx, fy = effFy, cx = effCx, cy = effCy,
                    dist5 = dist,
                    frameW = frameW, frameH = frameH,
                    minZ = 0.07f, maxZ = 2.60f,
                    sensorRotDeg = 0,
                    viewScale = 1f, viewOffsetX = 0f, viewOffsetY = 0f,
                    clipToFrame = false,
                    outStride = 2,
                    compactValid = false,
                    outScreen = buf,
                )
                buf
            }.getOrNull()
        } else null

        for (i in 0 until pointCount) {
            val b = i * 3
            val wx = surfacePtsWorldM[b].toDouble()
            val wy = surfacePtsWorldM[b + 1].toDouble()
            val wz = surfacePtsWorldM[b + 2].toDouble()

            val xc = r[0] * wx + r[1] * wy + r[2] * wz + t[0]
            val yc = r[3] * wx + r[4] * wy + r[5] * wz + t[1]
            val zc = r[6] * wx + r[7] * wy + r[8] * wz + t[2]
            if (!zc.isFinite() || zc < 0.07 || zc > 2.60) continue

            // Front-facing test in camera frame: camera-to-point ray C should oppose outward normal N.
            val nwx = surfaceNormalsWorld[b].toDouble()
            val nwy = surfaceNormalsWorld[b + 1].toDouble()
            val nwz = surfaceNormalsWorld[b + 2].toDouble()
            val ncx = r[0] * nwx + r[1] * nwy + r[2] * nwz
            val ncy = r[3] * nwx + r[4] * nwy + r[5] * nwz
            val ncz = r[6] * nwx + r[7] * nwy + r[8] * nwz
            val cNorm = sqrt(xc * xc + yc * yc + zc * zc)
            if (ncx * xc + ncy * yc + ncz * zc > 0.25 * cNorm) continue

            val u: Float
            val v: Float
            if (nativeProjScreen != null) {
                u = nativeProjScreen[i * 2]
                v = nativeProjScreen[i * 2 + 1]
            } else {
                TargetTracker3D.projectCamPointInto(xc, yc, zc, effFx, effFy, effCx, effCy, dist, uvScratch)
                u = uvScratch[0].toFloat()
                v = uvScratch[1].toFloat()
            }
            if (!u.isFinite() || !v.isFinite() || u < 0f || u >= wF || v < 0f || v >= hF) continue

            frontZ[frontN++] = zc
            if (u < fMinU) fMinU = u; if (u > fMaxU) fMaxU = u
            if (v < fMinV) fMinV = v; if (v > fMaxV) fMaxV = v

            if ((i % previewStep == 0) && previewN < previewMax) {
                previewPx[previewN * 2] = u
                previewPx[previewN * 2 + 1] = v
                previewN++
            }

            if (hasPlane) {
                val distPlaneMm = abs(pnx * (xc * 1000.0) + pny * (yc * 1000.0) + pnz * (zc * 1000.0) - pdMm)
                if (distPlaneMm <= sliceHalfBandMm) {
                    sliceZ[sliceN++] = zc
                    if (u < sMinU) sMinU = u; if (u > sMaxU) sMaxU = u
                    if (v < sMinV) sMinV = v; if (v > sMaxV) sMaxV = v
                    if (slicePxN < MAX_SLICE_DOTS) {
                        slicePx[slicePxN * 2] = u
                        slicePx[slicePxN * 2 + 1] = v
                        slicePxN++
                    }
                }
            }
        }

        if (sliceN >= 4) {
            sliceZ.sort(0, sliceN)
            // Harmonic mean across the front 75% of the laser-plane slice so grazing back edges
            // never pull focus behind the primary illuminated surface.
            val zNear = sliceZ[(sliceN * 0.15).toInt().coerceIn(0, sliceN - 1)]
            val zFar = sliceZ[(sliceN * 0.70).toInt().coerceIn(0, sliceN - 1)].coerceAtLeast(zNear)
            val dMesh = 0.5 * (1.0 / zNear + 1.0 / zFar)

            val (dFinal, trimmed) = trimWithLiveLaser(dMesh, zNear, zFar, liveLaserCamMm, liveLaserCount)
            val depthM = 1.0 / dFinal.coerceIn(0.2, 12.0)
            val normCx = ((sMinU + sMaxU) * 0.5f / wF).coerceIn(0.05f, 0.95f)
            val normCy = ((sMinV + sMaxV) * 0.5f / hF).coerceIn(0.05f, 0.95f)
            val normHw = ((sMaxU - sMinU) * 0.5f / wF).coerceIn(0.04f, 0.30f)
            val normHh = ((sMaxV - sMinV) * 0.5f / hF).coerceIn(0.04f, 0.30f)
            return FocusSliceResult(
                valid = true,
                onLaserPlane = true,
                focusDiopters = dFinal.toFloat().coerceIn(0.2f, 12.0f),
                surfaceDepthM = depthM,
                liveLaserTrimmed = trimmed,
                normCx = normCx,
                normCy = normCy,
                normHalfW = normHw,
                normHalfH = normHh,
                slicePtsPx = if (slicePxN == MAX_SLICE_DOTS) slicePx else slicePx.copyOf(slicePxN * 2),
                sliceCount = slicePxN,
                meshPreviewPx = if (previewN == previewMax) previewPx else previewPx.copyOf(previewN * 2),
                meshPreviewCount = previewN,
            )
        }

        if (frontN >= 4) {
            frontZ.sort(0, frontN)
            // Fallback when laser plane misses the mesh (or before plane lock): focus on the
            // frontmost visible surface (10th..40th percentile), never the back center of the box.
            val zNear = frontZ[(frontN * 0.10).toInt().coerceIn(0, frontN - 1)]
            val zFar = frontZ[(frontN * 0.40).toInt().coerceIn(0, frontN - 1)].coerceAtLeast(zNear)
            val dFront = 0.5 * (1.0 / zNear + 1.0 / zFar)
            val (dFinal, trimmed) = trimWithLiveLaser(dFront, zNear, zFar, liveLaserCamMm, liveLaserCount)
            val normCx = ((fMinU + fMaxU) * 0.5f / wF).coerceIn(0.05f, 0.95f)
            val normCy = ((fMinV + fMaxV) * 0.5f / hF).coerceIn(0.05f, 0.95f)
            val normHw = ((fMaxU - fMinU) * 0.5f / wF).coerceIn(0.05f, 0.30f)
            val normHh = ((fMaxV - fMinV) * 0.5f / hF).coerceIn(0.05f, 0.30f)
            return FocusSliceResult(
                valid = true,
                onLaserPlane = false,
                focusDiopters = dFinal.toFloat().coerceIn(0.2f, 12.0f),
                surfaceDepthM = 1.0 / dFinal.coerceIn(0.2, 12.0),
                liveLaserTrimmed = trimmed,
                normCx = normCx,
                normCy = normCy,
                normHalfW = normHw,
                normHalfH = normHh,
                slicePtsPx = EMPTY_FLOATS,
                sliceCount = 0,
                meshPreviewPx = if (previewN == previewMax) previewPx else previewPx.copyOf(previewN * 2),
                meshPreviewCount = previewN,
            )
        }

        return EMPTY_SLICE
    }

    /**
     * Hybrid live-laser trim for Rough-Mesh AF:
     * 1) If live laser points agree within `±65 mm` of the predicted mesh slice, blend 70% live +
     *    30% mesh for sub-centimetre surface sharpness while rejecting far background walls.
     * 2) Closer-foreground safeguard: if a solid, compact foreground laser stripe (`>= 12` points,
     *    IQR `<= 80 mm`) sits strictly CLOSER than the predicted mesh inside `[0.12, 0.55] m`,
     *    prefer it (85% live + 15% mesh) so VIO drift can never defocus Wide behind the real object
     *    while far walls behind the mesh remain 100% rejected.
     */
    private fun trimWithLiveLaser(
        dMesh: Double,
        zNear: Double,
        zFar: Double,
        liveLaserCamMm: FloatArray?,
        liveLaserCount: Int,
    ): Pair<Double, Boolean> {
        if (liveLaserCamMm == null || liveLaserCount < 6 || liveLaserCamMm.size < liveLaserCount * 3) {
            return dMesh to false
        }
        val bandLo = (zNear - 0.065).coerceAtLeast(0.07)
        val bandHi = zFar + 0.065
        val cap = min(liveLaserCount, 256)
        val step = (liveLaserCount + cap - 1) / cap
        val liveZ = DoubleArray(cap)
        var ln = 0
        val closeZ = DoubleArray(cap)
        var cn = 0
        var k = 0
        while (k < liveLaserCount) {
            val lz = liveLaserCamMm[k * 3 + 2] * 0.001
            if (lz.isFinite()) {
                if (lz in bandLo..bandHi) {
                    if (ln < cap) liveZ[ln++] = lz
                } else if (lz in 0.12..0.55 && lz < bandLo) {
                    if (cn < cap) closeZ[cn++] = lz
                }
            }
            k += step
        }
        if (ln >= 6) {
            liveZ.sort(0, ln)
            val lNear = liveZ[(ln * 0.15).toInt().coerceIn(0, ln - 1)]
            val lFar = liveZ[(ln * 0.75).toInt().coerceIn(0, ln - 1)].coerceAtLeast(lNear)
            val dLive = 0.5 * (1.0 / lNear + 1.0 / lFar)
            return (0.30 * dMesh + 0.70 * dLive) to true
        }
        if (cn >= 12) {
            closeZ.sort(0, cn)
            val p25 = closeZ[(cn * 0.25).toInt().coerceIn(0, cn - 1)]
            val p75 = closeZ[(cn * 0.75).toInt().coerceIn(0, cn - 1)]
            if (p75 - p25 <= 0.08) {
                val cNear = closeZ[(cn * 0.15).toInt().coerceIn(0, cn - 1)]
                val cFar = closeZ[(cn * 0.75).toInt().coerceIn(0, cn - 1)].coerceAtLeast(cNear)
                val dClose = 0.5 * (1.0 / cNear + 1.0 / cFar)
                return (0.15 * dMesh + 0.85 * dClose) to true
            }
        }
        return dMesh to false
    }

    companion object {
        private const val MAX_PREVIEW_DOTS = 360
        private const val MAX_SLICE_DOTS = 120
        private val EMPTY_FLOATS = FloatArray(0)
        val EMPTY_SLICE = FocusSliceResult(
            valid = false,
            onLaserPlane = false,
            focusDiopters = Float.NaN,
            surfaceDepthM = Double.NaN,
            liveLaserTrimmed = false,
            normCx = 0.5f,
            normCy = 0.5f,
            normHalfW = 0.12f,
            normHalfH = 0.12f,
            slicePtsPx = EMPTY_FLOATS,
            sliceCount = 0,
            meshPreviewPx = EMPTY_FLOATS,
            meshPreviewCount = 0,
        )
    }
}

/**
 * Multi-view (2..6 viewpoints) hybrid Rough 3D Mesh builder combining:
 *  1. **Multi-view U2-Net silhouette visual hull** across all captured viewpoints around the object,
 *  2. **One-shot CREStereo metric front-surface carving & point fusion** (when paired UW + CREStereo
 *     depth is available on any captured view, eliminating visual-hull cone bulge & concavities).
 */
object RoughMeshBuilder {

    const val TARGET_VIEWS = 6
    const val STREAM_MAX_VIEWS = 18
    const val STREAM_AUTO_LOCK_MIN_VIEWS = 12
    const val STREAM_AUTO_LOCK_COVERAGE_DEG = 300
    const val STREAM_MIN_ANGLE_DEG = 16.0
    const val STREAM_MIN_BASELINE_M = 0.08
    const val STREAM_MAX_SPEED_MPS = 0.45
    const val STREAM_MAX_OMEGA_RADPS = 1.35
    const val MIN_VIEWS_TO_SOLVE = 2
    const val DEFAULT_MARGIN_M = 0.012

    private const val MIN_MASK_AREA_FRAC = 0.0012
    private const val MAX_MASK_AREA_FRAC = 0.85
    private const val MAX_RAY_MISS_M = 0.16
    private const val MIN_DEPTH_M = 0.08
    private const val MAX_DEPTH_M = 2.50
    private const val COARSE_N = 26
    private const val FINE_N = 32
    private const val MAX_SURFACE_POINTS = 1800

    data class CapturedView(
        val viewMask: TwoViewAutoBox.ViewMask,
        val stereoDepthM: FloatArray? = null,
        val stereoRectInfo: CreStereoRunner.RectifyInfo? = null,
    )

    sealed class SolveResult {
        data class Success(
            val mesh: RoughMesh3D,
            val maxSeparationDeg: Double,
            val orbitCoverageDeg: Int = 0,
        ) : SolveResult()

        data class Failure(
            val reason: String,
            val keepExistingViews: Boolean = true,
        ) : SolveResult()
    }

    /**
     * Decides whether the live camera pose should trigger a new streamed Rough Mesh capture.
     * Enforces steady handheld motion (rejects fast blur) and viewpoint novelty (`>= 16°` around
     * the object or `>= 8 cm` baseline from all previously captured views).
     */
    fun shouldAcceptStreamPose(
        candidatePose: RigidPose,
        existingViews: List<CapturedView>,
        estCenterWorld: DoubleArray? = null,
        speedMps: Double = 0.0,
        omegaRadps: Double = 0.0,
    ): Boolean {
        if (existingViews.size >= STREAM_MAX_VIEWS) return false
        if (speedMps.isFinite() && speedMps > STREAM_MAX_SPEED_MPS) return false
        if (omegaRadps.isFinite() && omegaRadps > STREAM_MAX_OMEGA_RADPS) return false
        if (existingViews.isEmpty()) return true

        val candEye = candidatePose.cameraCentre()
        val r = candidatePose.r
        val cfx = r[6]; val cfy = r[7]; val cfz = r[8]

        if (estCenterWorld != null && estCenterWorld.size >= 3) {
            val dx = candEye[0] - estCenterWorld[0]
            val dy = candEye[1] - estCenterWorld[1]
            val dz = candEye[2] - estCenterWorld[2]
            val dLen = sqrt(dx * dx + dy * dy + dz * dz)
            if (!dLen.isFinite() || dLen < 0.08 || dLen > 2.50) return false
            val ux = dx / dLen; val uy = dy / dLen; val uz = dz / dLen
            // Camera optical axis (+Z_cam in world) must aim closely at the object (< ~28 deg off).
            val aimDot = -(cfx * ux + cfy * uy + cfz * uz)
            if (aimDot < 0.88) return false

            for (v in existingViews) {
                val ve = v.viewMask.pose.cameraCentre()
                val vdx = ve[0] - estCenterWorld[0]
                val vdy = ve[1] - estCenterWorld[1]
                val vdz = ve[2] - estCenterWorld[2]
                val vdLen = sqrt(vdx * vdx + vdy * vdy + vdz * vdz)
                val sepDeg = if (vdLen > 1e-4) {
                    val dot = ((ux * vdx + uy * vdy + uz * vdz) / vdLen).coerceIn(-1.0, 1.0)
                    Math.toDegrees(acos(dot))
                } else 0.0
                val distM = sqrt(
                    (candEye[0] - ve[0]) * (candEye[0] - ve[0]) +
                        (candEye[1] - ve[1]) * (candEye[1] - ve[1]) +
                        (candEye[2] - ve[2]) * (candEye[2] - ve[2]),
                )
                if (sepDeg < STREAM_MIN_ANGLE_DEG && distM < STREAM_MIN_BASELINE_M) {
                    return false
                }
            }
            return true
        }

        // Before 2-view triangulation has solved an object center, require meaningful baseline or angle from View 1.
        for (v in existingViews) {
            val ve = v.viewMask.pose.cameraCentre()
            val vr = v.viewMask.pose.r
            val distM = sqrt(
                (candEye[0] - ve[0]) * (candEye[0] - ve[0]) +
                    (candEye[1] - ve[1]) * (candEye[1] - ve[1]) +
                    (candEye[2] - ve[2]) * (candEye[2] - ve[2]),
            )
            val rotDot = (cfx * vr[6] + cfy * vr[7] + cfz * vr[8]).coerceIn(-1.0, 1.0)
            val rotDeg = Math.toDegrees(acos(rotDot))
            if (distM < STREAM_MIN_BASELINE_M && rotDeg < STREAM_MIN_ANGLE_DEG) {
                return false
            }
        }
        return true
    }

    /** Estimates horizontal 360° orbit coverage in degrees using 24 × 15° azimuth sectors around [centerWorld]. */
    fun orbitCoverageDeg(views: List<CapturedView>, centerWorld: DoubleArray): Int {
        if (views.isEmpty() || centerWorld.size < 3) return 0
        val sectors = BooleanArray(24)
        var covered = 0
        for (v in views) {
            val e = v.viewMask.pose.cameraCentre()
            val dx = e[0] - centerWorld[0]
            val dy = e[1] - centerWorld[1]
            if (dx * dx + dy * dy < 1e-5) continue
            var ang = atan2(dy, dx)
            if (ang < 0.0) ang += 2.0 * PI
            val bin = ((ang / (2.0 * PI)) * 24.0).toInt().coerceIn(0, 23)
            if (!sectors[bin]) {
                sectors[bin] = true
                covered++
            }
        }
        return covered * 15
    }

    private data class PreparedView(
        val mask: TwoViewAutoBox.ViewMask,
        val stats: TwoViewAutoBox.MaskStats,
        val eye: DoubleArray,
        val rayDir: DoubleArray,
        val sxMask: Double,
        val syMask: Double,
        val stereoDepthM: FloatArray?,
        val stereoPose: RigidPose?,
        val stereoF: Double,
        val stereoZMin: Double,
        val stereoZMax: Double,
    )

    fun solve(
        views: List<CapturedView>,
        marginM: Double = DEFAULT_MARGIN_M,
        expectedCenterWorld: DoubleArray? = null,
    ): SolveResult {
        if (views.size < MIN_VIEWS_TO_SOLVE) {
            return SolveResult.Failure("Capture at least $MIN_VIEWS_TO_SOLVE views around the object")
        }

        val prep = ArrayList<PreparedView>(views.size)
        for ((idx, cv) in views.withIndex()) {
            val st = TwoViewAutoBox.extractMaskStats(cv.viewMask)
                ?: return SolveResult.Failure("View ${idx + 1} mask was empty — aim crosshair at object and retry")
            if (st.areaFrac < MIN_MASK_AREA_FRAC || st.areaFrac > MAX_MASK_AREA_FRAC) {
                return SolveResult.Failure("View ${idx + 1} mask invalid (${(st.areaFrac * 100).toInt()}%) — retry")
            }
            val eye = cv.viewMask.pose.cameraCentre()
            val dir = pixelRayWorld(cv.viewMask, st.centroidU, st.centroidV)
            val sxM = cv.viewMask.maskW.toDouble() / cv.viewMask.frameW.toDouble()
            val syM = cv.viewMask.maskH.toDouble() / cv.viewMask.frameH.toDouble()

            var stDepth: FloatArray? = null
            var stPose: RigidPose? = null
            var stF = 0.0
            var stZMin = 0.0
            var stZMax = 0.0
            val rawDepth = cv.stereoDepthM
            val rect = cv.stereoRectInfo
            if (rawDepth != null && rect != null && rawDepth.size >= CreStereoRunner.PIXELS && rect.fRectPx > 50.0) {
                val rPose = rect.rectLPoseFromWide(cv.viewMask.pose)
                val band = estimateMaskedStereoDepthBand(rawDepth, rect, cv.viewMask)
                if (band != null) {
                    stDepth = rawDepth
                    stPose = rPose
                    stF = rect.fRectPx
                    stZMin = band.first
                    stZMax = band.second
                }
            }
            prep += PreparedView(
                mask = cv.viewMask,
                stats = st,
                eye = eye,
                rayDir = dir,
                sxMask = sxM,
                syMask = syM,
                stereoDepthM = stDepth,
                stereoPose = stPose,
                stereoF = stF,
                stereoZMin = stZMin,
                stereoZMax = stZMax,
            )
        }

        // Verify angular separation across all captured viewpoints.
        var maxSepDeg = 0.0
        var bestPairA = 0
        var bestPairB = 1
        for (i in 0 until prep.size) {
            for (j in i + 1 until prep.size) {
                val a = prep[i].rayDir
                val b = prep[j].rayDir
                val cx = a[1] * b[2] - a[2] * b[1]
                val cy = a[2] * b[0] - a[0] * b[2]
                val cz = a[0] * b[1] - a[1] * b[0]
                val sinA = sqrt(cx * cx + cy * cy + cz * cz).coerceIn(0.0, 1.0)
                val deg = Math.toDegrees(asin(sinA))
                if (deg > maxSepDeg) {
                    maxSepDeg = deg
                    bestPairA = i
                    bestPairB = j
                }
            }
        }
        if (maxSepDeg < TwoViewAutoBox.MIN_SEPARATION_DEG) {
            return SolveResult.Failure(
                "Angle spread too small (${maxSepDeg.toInt()}°) — move around the object and tap next view",
                keepExistingViews = true,
            )
        }

        // 3D ray-consistency guard: if we already have an established object center, reject a
        // stray latest view whose mask centroid ray misses that center by > MAX_RAY_MISS_M.
        if (expectedCenterWorld != null && expectedCenterWorld.size >= 3 && prep.size >= 3) {
            val latest = prep.last()
            val missM = pointToRayDistanceM(expectedCenterWorld, latest.eye, latest.rayDir)
            if (!missM.isFinite() || missM > MAX_RAY_MISS_M) {
                return SolveResult.Failure(
                    "Latest view aimed off-target (%.0f cm miss) — keep crosshair on object".format(
                        java.util.Locale.US, missM * 100.0,
                    ),
                    keepExistingViews = true,
                )
            }
        }

        // Closed-form multi-ray 3D least-squares triangulation: sum (I - d d^T) P = sum (I - d d^T) o.
        val p0 = triangulateRaysLeastSquares(prep)
            ?: return SolveResult.Failure("Could not triangulate object center — aim crosshair at the same object")

        // Verify the initial 2 views actually intersect near the same 3D object (reject skew pairs
        // where View 1 hit the object and View 2 hit an unrelated background blob).
        if (prep.size == 2) {
            val m0 = pointToRayDistanceM(p0, prep[0].eye, prep[0].rayDir)
            val m1 = pointToRayDistanceM(p0, prep[1].eye, prep[1].rayDir)
            if (max(m0, m1) > MAX_RAY_MISS_M) {
                return SolveResult.Failure(
                    "Views did not intersect on the same object — keep crosshair centered on object",
                    keepExistingViews = true,
                )
            }
        }

        var maxSpan = 0.0
        for (pv in prep) {
            val zCam = pv.mask.pose.worldToCamera(p0[0], p0[1], p0[2])[2]
            if (!zCam.isFinite() || zCam !in MIN_DEPTH_M..MAX_DEPTH_M) {
                return SolveResult.Failure(
                    "Triangulated object out of range (%.2fm) — aim crosshair at the same object".format(
                        java.util.Locale.US, zCam,
                    ),
                )
            }
            val span = max(
                (pv.stats.maxU - pv.stats.minU) / pv.mask.fx,
                (pv.stats.maxV - pv.stats.minV) / pv.mask.fy,
            ) * zCam
            if (span > maxSpan) maxSpan = span
        }

        val yawRad = computeYawFromViews(prep[bestPairA].rayDir, prep[bestPairB].rayDir)
        val cosY = cos(yawRad)
        val sinY = sin(yawRad)
        val coarseHalf = (maxSpan * 0.95).coerceIn(0.16, 0.72)

        // Scale visual-hull vote quorum gracefully across 2..18 streamed views so 1..3 slightly
        // clipped handheld frames never carve away valid object surfaces:
        // 2..3 -> n, 4..7 -> n-1, 8..13 -> n-2, 14..18 -> n-3.
        val minMaskVotes = if (prep.size <= 3) prep.size else (prep.size - max(1, (prep.size + 2) / 6)).coerceAtLeast(3)

        // Stage 1: Coarse multi-view visual hull to locate tight object bounds around p0.
        val coarse = evaluateGrid(
            p0, cosY, sinY,
            -coarseHalf, coarseHalf, -coarseHalf, coarseHalf, -coarseHalf, coarseHalf,
            COARSE_N, prep, minMaskVotes, applyStereoCarving = false,
        ) ?: return SolveResult.Failure("Object silhouettes did not intersect in 3D — keep crosshair centered on object")

        val pad = max(0.025, 1.5 * (2.0 * coarseHalf / (COARSE_N - 1)))
        val loX = coarse.minX - pad; val hiX = coarse.maxX + pad
        val loY = coarse.minY - pad; val hiY = coarse.maxY + pad
        val loZ = coarse.minZ - pad; val hiZ = coarse.maxZ + pad

        // Stage 2: Fine 32^3 hybrid visual hull + CREStereo front-surface free-space carving.
        val stereoViewCount = prep.count { it.stereoDepthM != null }
        val fineCarved = if (stereoViewCount > 0) {
            evaluateGrid(
                p0, cosY, sinY,
                loX, hiX, loY, hiY, loZ, hiZ,
                FINE_N, prep, minMaskVotes, applyStereoCarving = true,
            )
        } else null
        val fineUncarved = if (fineCarved == null || fineCarved.count < max(24, (coarse.count * 0.25).toInt())) {
            evaluateGrid(
                p0, cosY, sinY,
                loX, hiX, loY, hiY, loZ, hiZ,
                FINE_N, prep, minMaskVotes, applyStereoCarving = false,
            )
        } else null
        val fine = fineUncarved ?: fineCarved
            ?: return SolveResult.Failure("Fine rough-mesh carve was empty — retry")

        // Stage 3: Extract outer boundary shell voxels with smooth outward 3x3x3 normals, plus
        // high-confidence masked CREStereo surface points inside the hull envelope.
        val stepX = (hiX - loX) / (FINE_N - 1)
        val stepY = (hiY - loY) / (FINE_N - 1)
        val stepZ = (hiZ - loZ) / (FINE_N - 1)
        val spacingM = ((stepX + stepY + stepZ) / 3.0).toFloat().coerceAtLeast(0.004f)

        val shellPts = ArrayList<Float>(1024 * 3)
        val shellNorms = ArrayList<Float>(1024 * 3)
        val occ = fine.occ
        val n = FINE_N
        val n2 = n * n

        var sMinX = Double.POSITIVE_INFINITY; var sMaxX = Double.NEGATIVE_INFINITY
        var sMinY = Double.POSITIVE_INFINITY; var sMaxY = Double.NEGATIVE_INFINITY
        var sMinZ = Double.POSITIVE_INFINITY; var sMaxZ = Double.NEGATIVE_INFINITY

        fun isOcc(ix: Int, iy: Int, iz: Int): Boolean {
            if (ix < 0 || ix >= n || iy < 0 || iy >= n || iz < 0 || iz >= n) return false
            return occ[ix * n2 + iy * n + iz]
        }

        for (ix in 0 until n) {
            val lx = loX + ix * stepX
            for (iy in 0 until n) {
                val ly = loY + iy * stepY
                for (iz in 0 until n) {
                    if (!occ[ix * n2 + iy * n + iz]) continue
                    val boundary = !isOcc(ix - 1, iy, iz) || !isOcc(ix + 1, iy, iz) ||
                        !isOcc(ix, iy - 1, iz) || !isOcc(ix, iy + 1, iz) ||
                        !isOcc(ix, iy, iz - 1) || !isOcc(ix, iy, iz + 1)
                    if (!boundary) continue

                    // Outward local normal = sum of empty 3x3x3 neighbor offsets.
                    var nlx = 0.0; var nly = 0.0; var nlz = 0.0
                    for (dx in -1..1) for (dy in -1..1) for (dz in -1..1) {
                        if (dx == 0 && dy == 0 && dz == 0) continue
                        if (!isOcc(ix + dx, iy + dy, iz + dz)) {
                            nlx += dx; nly += dy; nlz += dz
                        }
                    }
                    val nLen = sqrt(nlx * nlx + nly * nly + nlz * nlz)
                    if (nLen < 1e-6) continue
                    nlx /= nLen; nly /= nLen; nlz /= nLen

                    val wx = p0[0] + cosY * lx - sinY * ly
                    val wy = p0[1] + sinY * lx + cosY * ly
                    val wz = p0[2] + iz * stepZ + loZ
                    val nwx = cosY * nlx - sinY * nly
                    val nwy = sinY * nlx + cosY * nly
                    val nwz = nlz

                    shellPts.add(wx.toFloat()); shellPts.add(wy.toFloat()); shellPts.add(wz.toFloat())
                    shellNorms.add(nwx.toFloat()); shellNorms.add(nwy.toFloat()); shellNorms.add(nwz.toFloat())

                    if (lx < sMinX) sMinX = lx; if (lx > sMaxX) sMaxX = lx
                    if (ly < sMinY) sMinY = ly; if (ly > sMaxY) sMaxY = ly
                    val lz = loZ + iz * stepZ
                    if (lz < sMinZ) sMinZ = lz; if (lz > sMaxZ) sMaxZ = lz
                }
            }
        }

        // Fuse direct masked CREStereo front-surface points (inside visual-hull bounds + 2 cm pad)
        // for crisp concave surface geometry when stereo depth is available.
        if (stereoViewCount > 0 && sMaxX >= sMinX) {
            val envPad = 0.020
            val fusedSet = HashSet<Long>(512)
            val quant = (1.0 / max(0.008, spacingM.toDouble()))
            val uvScratch = DoubleArray(2)
            for (pv in prep) {
                val depth = pv.stereoDepthM ?: continue
                val rPose = pv.stereoPose ?: continue
                val f = pv.stereoF
                val w = CreStereoRunner.WIDTH
                val h = CreStereoRunner.HEIGHT
                val cxS = w * 0.5
                val cyS = h * 0.5
                val eye = pv.eye
                for (sy in 4 until h - 4 step 4) {
                    val row = sy * w
                    for (sx in 4 until w - 4 step 4) {
                        val z = depth[row + sx].toDouble()
                        if (!z.isFinite() || z < pv.stereoZMin || z > pv.stereoZMax) continue
                        val xc = (sx - cxS) * z / f
                        val yc = (sy - cyS) * z / f
                        val wp = rPose.cameraToWorld(xc, yc, z)
                        // Check against Wide U2-Net silhouette mask.
                        if (!projectsInsideMask(wp[0], wp[1], wp[2], pv, uvScratch)) continue
                        // Check inside local visual-hull envelope.
                        val rx = wp[0] - p0[0]; val ry = wp[1] - p0[1]; val rz = wp[2] - p0[2]
                        val lx = cosY * rx + sinY * ry
                        val ly = -sinY * rx + cosY * ry
                        if (lx < sMinX - envPad || lx > sMaxX + envPad ||
                            ly < sMinY - envPad || ly > sMaxY + envPad ||
                            rz < sMinZ - envPad || rz > sMaxZ + envPad
                        ) {
                            continue
                        }
                        val key = packVoxelKey(
                            (wp[0] * quant).toInt(),
                            (wp[1] * quant).toInt(),
                            (wp[2] * quant).toInt(),
                        )
                        if (!fusedSet.add(key)) continue
                        // Outward normal points from surface back toward the observing camera.
                        var nx = eye[0] - wp[0]; var ny = eye[1] - wp[1]; var nz = eye[2] - wp[2]
                        val nl = sqrt(nx * nx + ny * ny + nz * nz)
                        if (nl < 1e-6) continue
                        nx /= nl; ny /= nl; nz /= nl
                        shellPts.add(wp[0].toFloat()); shellPts.add(wp[1].toFloat()); shellPts.add(wp[2].toFloat())
                        shellNorms.add(nx.toFloat()); shellNorms.add(ny.toFloat()); shellNorms.add(nz.toFloat())
                    }
                }
            }
        }

        val totalPts = shellPts.size / 3
        if (totalPts < 12 || sMaxX < sMinX) {
            return SolveResult.Failure("Rough mesh surface too small — move slightly closer and retry")
        }

        val outPts: FloatArray
        val outNorms: FloatArray
        val outN: Int
        if (totalPts <= MAX_SURFACE_POINTS) {
            outPts = shellPts.toFloatArray()
            outNorms = shellNorms.toFloatArray()
            outN = totalPts
        } else {
            outPts = FloatArray(MAX_SURFACE_POINTS * 3)
            outNorms = FloatArray(MAX_SURFACE_POINTS * 3)
            val stride = totalPts.toDouble() / MAX_SURFACE_POINTS.toDouble()
            for (k in 0 until MAX_SURFACE_POINTS) {
                val src = (k * stride).toInt().coerceIn(0, totalPts - 1) * 3
                val dst = k * 3
                outPts[dst] = shellPts[src]; outPts[dst + 1] = shellPts[src + 1]; outPts[dst + 2] = shellPts[src + 2]
                outNorms[dst] = shellNorms[src]; outNorms[dst + 1] = shellNorms[src + 1]; outNorms[dst + 2] = shellNorms[src + 2]
            }
            outN = MAX_SURFACE_POINTS
        }

        val cLx = 0.5 * (sMinX + sMaxX)
        val cLy = 0.5 * (sMinY + sMaxY)
        val cLz = 0.5 * (sMinZ + sMaxZ)
        val wx = p0[0] + cosY * cLx - sinY * cLy
        val wy = p0[1] + sinY * cLx + cosY * cLy
        val wz = p0[2] + cLz
        val effMargin = marginM.coerceIn(0.0, 0.06)
        val halfX = (0.5 * (sMaxX - sMinX) + effMargin)
            .coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, TargetTracker3D.MAX_BOX_SIZE_M * 0.5)
        val halfY = (0.5 * (sMaxY - sMinY) + effMargin)
            .coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, TargetTracker3D.MAX_BOX_SIZE_M * 0.5)
        val halfZ = (0.5 * (sMaxZ - sMinZ) + effMargin)
            .coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, TargetTracker3D.MAX_BOX_SIZE_M * 0.5)

        val anchor = TargetTracker3D.Anchor(
            wx = wx,
            wy = wy,
            wz = wz,
            halfX = halfX,
            halfY = halfY,
            halfZ = halfZ,
            isLaserTarget = true,
            yawRad = yawRad,
        )
        val coverageDeg = orbitCoverageDeg(views, doubleArrayOf(wx, wy, wz))
        return SolveResult.Success(
            mesh = RoughMesh3D(
                surfacePtsWorldM = outPts,
                surfaceNormalsWorld = outNorms,
                pointCount = outN,
                spacingM = spacingM,
                anchor = anchor,
                viewCount = prep.size,
                stereoViewCount = stereoViewCount,
            ),
            maxSeparationDeg = maxSepDeg,
            orbitCoverageDeg = coverageDeg,
        )
    }

    private class GridResult(
        val occ: BooleanArray,
        val minX: Double,
        val maxX: Double,
        val minY: Double,
        val maxY: Double,
        val minZ: Double,
        val maxZ: Double,
        val count: Int,
    )

    private fun evaluateGrid(
        p0: DoubleArray,
        cosY: Double,
        sinY: Double,
        loX: Double,
        hiX: Double,
        loY: Double,
        hiY: Double,
        loZ: Double,
        hiZ: Double,
        n: Int,
        views: List<PreparedView>,
        minMaskVotes: Int,
        applyStereoCarving: Boolean,
    ): GridResult? {
        val occ = BooleanArray(n * n * n)
        val stepX = (hiX - loX) / (n - 1).coerceAtLeast(1)
        val stepY = (hiY - loY) / (n - 1).coerceAtLeast(1)
        val stepZ = (hiZ - loZ) / (n - 1).coerceAtLeast(1)
        val nViews = views.size
        val maxMisses = nViews - minMaskVotes
        val n2 = n * n
        val viewHitMask = BooleanArray(nViews)
        val uvScratch = DoubleArray(2)

        var minX = Double.POSITIVE_INFINITY; var maxX = Double.NEGATIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY; var maxY = Double.NEGATIVE_INFINITY
        var minZ = Double.POSITIVE_INFINITY; var maxZ = Double.NEGATIVE_INFINITY
        var hits = 0

        for (ix in 0 until n) {
            val lx = loX + ix * stepX
            val cLx = cosY * lx
            val sLx = sinY * lx
            for (iy in 0 until n) {
                val ly = loY + iy * stepY
                val wx = p0[0] + cLx - sinY * ly
                val wy = p0[1] + sLx + cosY * ly
                for (iz in 0 until n) {
                    val lz = loZ + iz * stepZ
                    val wz = p0[2] + lz

                    var misses = 0
                    var inside = true
                    for (vi in 0 until nViews) {
                        val hit = projectsInsideMask(wx, wy, wz, views[vi], uvScratch)
                        viewHitMask[vi] = hit
                        if (!hit) {
                            misses++
                            if (misses > maxMisses) {
                                inside = false
                                break
                            }
                        }
                    }
                    if (!inside) continue

                    if (applyStereoCarving) {
                        var stereoObs = 0
                        var stereoCarveVotes = 0
                        for (vi in 0 until nViews) {
                            // Never carve from a view whose U2-Net silhouette missed this voxel (e.g.
                            // clipped view landing on background table/wall behind the object).
                            if (!viewHitMask[vi]) continue
                            val pv = views[vi]
                            val depth = pv.stereoDepthM ?: continue
                            val rPose = pv.stereoPose ?: continue
                            val sc = rPose.worldToCamera(wx, wy, wz)
                            val zc = sc[2]
                            if (!zc.isFinite() || zc <= 0.06) continue
                            val u = floor(pv.stereoF * (sc[0] / zc) + CreStereoRunner.WIDTH * 0.5).toInt()
                            val v = floor(pv.stereoF * (sc[1] / zc) + CreStereoRunner.HEIGHT * 0.5).toInt()
                            if (u !in 0 until CreStereoRunner.WIDTH || v !in 0 until CreStereoRunner.HEIGHT) continue
                            val zSurf = depth[v * CreStereoRunner.WIDTH + u].toDouble()
                            if (zSurf.isFinite() && zSurf in pv.stereoZMin..pv.stereoZMax) {
                                stereoObs++
                                if (zc < zSurf - 0.028) {
                                    stereoCarveVotes++
                                }
                            }
                        }
                        val needVotes = if (stereoObs >= 2) 2 else 1
                        if (stereoObs > 0 && stereoCarveVotes >= needVotes) continue
                    }

                    occ[ix * n2 + iy * n + iz] = true
                    if (lx < minX) minX = lx; if (lx > maxX) maxX = lx
                    if (ly < minY) minY = ly; if (ly > maxY) maxY = ly
                    if (lz < minZ) minZ = lz; if (lz > maxZ) maxZ = lz
                    hits++
                }
            }
        }
        return if (hits >= 8) GridResult(occ, minX, maxX, minY, maxY, minZ, maxZ, hits) else null
    }

    private fun projectsInsideMask(
        wx: Double,
        wy: Double,
        wz: Double,
        pv: PreparedView,
        uvScratch: DoubleArray,
    ): Boolean {
        val m = pv.mask
        val r = m.pose.r
        val t = m.pose.t
        val zc = r[6] * wx + r[7] * wy + r[8] * wz + t[2]
        if (!zc.isFinite() || zc <= 0.05) return false
        val xc = r[0] * wx + r[1] * wy + r[2] * wz + t[0]
        val yc = r[3] * wx + r[4] * wy + r[5] * wz + t[1]
        TargetTracker3D.projectCamPointInto(xc, yc, zc, m.fx, m.fy, m.cx, m.cy, m.dist, uvScratch)
        val mx = floor(uvScratch[0] * pv.sxMask).toInt()
        if (mx < 0 || mx >= m.maskW) return false
        val my = floor(uvScratch[1] * pv.syMask).toInt()
        if (my < 0 || my >= m.maskH) return false
        return (m.mask[my * m.maskW + mx].toInt() and 0xFF) >= 128
    }

    /** Estimates the dense foreground CREStereo depth band `[zMin, zMax]` strictly inside the view's U2-Net mask. */
    private fun estimateMaskedStereoDepthBand(
        depthM: FloatArray,
        rect: CreStereoRunner.RectifyInfo,
        vm: TwoViewAutoBox.ViewMask,
    ): Pair<Double, Double>? {
        val w = CreStereoRunner.WIDTH
        val h = CreStereoRunner.HEIGHT
        val f = rect.fRectPx
        val cx = w * 0.5
        val cy = h * 0.5
        val sxM = vm.maskW.toDouble() / vm.frameW.toDouble()
        val syM = vm.maskH.toDouble() / vm.frameH.toDouble()
        val rw = rect.rWideFromRectL
        val tw = rect.tWideFromRectL
        val uvScratch = DoubleArray(2)

        val zs = DoubleArray(3072)
        var n = 0
        outer@ for (y in 4 until h - 4 step 5) {
            val row = y * w
            for (x in 4 until w - 4 step 5) {
                if (n >= zs.size) break@outer
                val z = depthM[row + x].toDouble()
                if (!z.isFinite() || z < 0.08 || z > 2.20) continue
                val xr = (x - cx) * z / f
                val yr = (y - cy) * z / f
                // Transform RectL -> Wide camera coordinates to test against Wide's U2-Net mask.
                val xw = rw[0] * xr + rw[1] * yr + rw[2] * z + tw[0]
                val yw = rw[3] * xr + rw[4] * yr + rw[5] * z + tw[1]
                val zw = rw[6] * xr + rw[7] * yr + rw[8] * z + tw[2]
                if (zw <= 0.05) continue
                TargetTracker3D.projectCamPointInto(xw, yw, zw, vm.fx, vm.fy, vm.cx, vm.cy, vm.dist, uvScratch)
                val mx = floor(uvScratch[0] * sxM).toInt()
                val my = floor(uvScratch[1] * syM).toInt()
                if (mx in 0 until vm.maskW && my in 0 until vm.maskH &&
                    (vm.mask[my * vm.maskW + mx].toInt() and 0xFF) >= 128
                ) {
                    zs[n++] = z
                }
            }
        }
        if (n < 16) return null
        zs.sort(0, n)
        val zLo = (zs[(n * 0.08).toInt()] - 0.03).coerceAtLeast(0.08)
        val zHi = (zs[(n * 0.92).toInt()] + 0.04).coerceAtMost(2.30)
        return if (zHi > zLo) zLo to zHi else null
    }

    private fun pointToRayDistanceM(pt: DoubleArray, origin: DoubleArray, dirUnit: DoubleArray): Double {
        val vx = pt[0] - origin[0]
        val vy = pt[1] - origin[1]
        val vz = pt[2] - origin[2]
        val proj = vx * dirUnit[0] + vy * dirUnit[1] + vz * dirUnit[2]
        if (proj <= 0.0) return Double.POSITIVE_INFINITY
        val rx = vx - proj * dirUnit[0]
        val ry = vy - proj * dirUnit[1]
        val rz = vz - proj * dirUnit[2]
        return sqrt(rx * rx + ry * ry + rz * rz)
    }

    private fun triangulateRaysLeastSquares(views: List<PreparedView>): DoubleArray? {
        var a00 = 0.0; var a01 = 0.0; var a02 = 0.0
        var a11 = 0.0; var a12 = 0.0; var a22 = 0.0
        var b0 = 0.0; var b1 = 0.0; var b2 = 0.0
        for (pv in views) {
            val dx = pv.rayDir[0]; val dy = pv.rayDir[1]; val dz = pv.rayDir[2]
            val ox = pv.eye[0]; val oy = pv.eye[1]; val oz = pv.eye[2]
            val m00 = 1.0 - dx * dx; val m01 = -dx * dy; val m02 = -dx * dz
            val m11 = 1.0 - dy * dy; val m12 = -dy * dz; val m22 = 1.0 - dz * dz
            a00 += m00; a01 += m01; a02 += m02
            a11 += m11; a12 += m12; a22 += m22
            b0 += m00 * ox + m01 * oy + m02 * oz
            b1 += m01 * ox + m11 * oy + m12 * oz
            b2 += m02 * ox + m12 * oy + m22 * oz
        }
        val c00 = a11 * a22 - a12 * a12
        val c01 = -(a01 * a22 - a12 * a02)
        val c02 = a01 * a12 - a11 * a02
        val c11 = a00 * a22 - a02 * a02
        val c12 = -(a00 * a12 - a01 * a02)
        val c22 = a00 * a11 - a01 * a01
        val det = a00 * c00 + a01 * c01 + a02 * c02
        if (!det.isFinite() || abs(det) < 1e-6) return null
        val inv = 1.0 / det
        val px = (c00 * b0 + c01 * b1 + c02 * b2) * inv
        val py = (c01 * b0 + c11 * b1 + c12 * b2) * inv
        val pz = (c02 * b0 + c12 * b1 + c22 * b2) * inv
        return if (px.isFinite() && py.isFinite() && pz.isFinite()) doubleArrayOf(px, py, pz) else null
    }

    private fun pixelRayWorld(view: TwoViewAutoBox.ViewMask, u: Double, v: Double): DoubleArray {
        val ray = TargetTracker3D.undistortPixelToRay(u, v, view.fx, view.fy, view.cx, view.cy, view.dist)
        val xc = ray.first
        val yc = ray.second
        val r = view.pose.r
        val wx = r[0] * xc + r[3] * yc + r[6]
        val wy = r[1] * xc + r[4] * yc + r[7]
        val wz = r[2] * xc + r[5] * yc + r[8]
        val len = sqrt(wx * wx + wy * wy + wz * wz).coerceAtLeast(1e-9)
        return doubleArrayOf(wx / len, wy / len, wz / len)
    }

    /**
     * Writes a [RoughMesh3D] surface cloud as a compact binary little-endian 27-byte oriented PLY
     * (`float x y z nx ny nz`, `uchar red green blue`) in metres (`z_up` world frame) for session
     * persistence, offline cropping, and desktop export.
     */
    fun writeRoughMeshPly(mesh: RoughMesh3D, outFile: File): Boolean = runCatching {
        val pts = mesh.surfacePtsWorldM
        val norms = mesh.surfaceNormalsWorld
        val n = min(mesh.pointCount, pts.size / 3)
        if (n <= 0) return@runCatching false

        var validCount = 0
        for (i in 0 until n) {
            val b = i * 3
            if (pts[b].isFinite() && pts[b + 1].isFinite() && pts[b + 2].isFinite()) {
                validCount++
            }
        }
        if (validCount <= 0) return@runCatching false

        outFile.parentFile?.mkdirs()
        val tmp = File(outFile.parentFile, "${outFile.name}.tmp")
        val hdr = "ply\n" +
            "format binary_little_endian 1.0\n" +
            "comment units m\n" +
            "comment frame z_up\n" +
            "element vertex $validCount\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float nx\nproperty float ny\nproperty float nz\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\n" +
            "end_header\n"

        BufferedOutputStream(FileOutputStream(tmp), 32 * 1024).use { os ->
            os.write(hdr.toByteArray(Charsets.US_ASCII))
            val chunk = ByteBuffer.allocate(min(max(1, validCount), 2048) * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until n) {
                val b = i * 3
                val x = pts[b]; val y = pts[b + 1]; val z = pts[b + 2]
                if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                if (chunk.remaining() < 27) {
                    os.write(chunk.array(), 0, chunk.position())
                    chunk.clear()
                }
                val hasNorm = b + 2 < norms.size &&
                    norms[b].isFinite() && norms[b + 1].isFinite() && norms[b + 2].isFinite()
                val nx = if (hasNorm) norms[b] else 0f
                val ny = if (hasNorm) norms[b + 1] else 0f
                val nz = if (hasNorm) norms[b + 2] else 1f
                chunk.putFloat(x); chunk.putFloat(y); chunk.putFloat(z)
                chunk.putFloat(nx); chunk.putFloat(ny); chunk.putFloat(nz)
                chunk.put(160.toByte()); chunk.put(210.toByte()); chunk.put(230.toByte())
            }
            if (chunk.position() > 0) {
                os.write(chunk.array(), 0, chunk.position())
            }
        }
        if (!tmp.renameTo(outFile)) {
            tmp.copyTo(outFile, overwrite = true)
            tmp.delete()
        }
        true
    }.getOrDefault(false)

    private fun computeYawFromViews(d1: DoubleArray, d2: DoubleArray): Double {
        var hx = d1[0]; var hy = d1[1]
        var hLen = sqrt(hx * hx + hy * hy)
        if (hLen < 0.15) {
            hx = d2[0]; hy = d2[1]
            hLen = sqrt(hx * hx + hy * hy)
        }
        if (hLen < 0.15) return 0.0
        val lyX = hx / hLen
        val lyY = hy / hLen
        return atan2(-lyX, lyY)
    }

    private fun packVoxelKey(ix: Int, iy: Int, iz: Int): Long {
        val ux = (ix + 524_288).toLong() and 0xFFFFFL
        val uy = (iy + 524_288).toLong() and 0xFFFFFL
        val uz = (iz + 524_288).toLong() and 0xFFFFFL
        return (ux shl 40) or (uy shl 20) or uz
    }
}
