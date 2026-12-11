package com.tomppi.splatproto

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * EGSplat-inspired Multiview Evidence-Guided Optimization for sparse-view 3D Gaussian Splatting.
 *
 * Implements the core geometric mechanisms of EGSplat (*Multiview Evidence-Guided Optimization for
 * Sparse-View 3D Gaussian Splatting*, Younis & Cheng) natively around EasyScanner's Cross3DGS
 * Vulkan trainer:
 *
 * 1. **Per-Gaussian Angular Support Score `S_i in [0, 1]`**:
 *    Projects each Gaussian into calibrated COLMAP training cameras (plus optional U2Net masks
 *    and MVS/SfM geometric scaffold), measuring:
 *    - Scaffold- & mask-consistent multiview visibility `M`,
 *    - Robust pairwise parallax angle `theta_rob` across supporting camera rays,
 *    - Baseline-to-depth normalization `rho_rob = ||O_a - O_b|| / (0.5 * (d_a + d_b))`,
 *    - Foreground mask contradictions & geometric scaffold distance.
 * 2. **Evidence-Guided Pre-Init Damping (`dampInitPly`)**:
 *    Damps weakly constrained initial Gaussians and strips background outliers before Cross3DGS
 *    begins densification.
 * 3. **Floater Pruning, Billboard Clamping & Late-Stage Opacity Attenuation (`pruneAndAttenuatePly`)**:
 *    Runs between Cross3DGS `mcmc` densification and a final `strategy = "fixed"` fixed-topology
 *    appearance-refinement pass—pruning low-evidence floaters & grazing billboards, smoothly
 *    attenuating opacity of borderline underconstrained primitives, and clamping extreme scales
 *    so the fixed-topology pass converges crisp surfaces without re-spawning floaters.
 */
object EgSplatEvidenceOptimizer {
    private const val TAG = "EgSplat"
    private const val SH_C0 = 0.28209479177387814f

    // Angular support normalization constants (EGSplat evidence curves).
    private const val PARALLAX_REF_RAD = 16.0 * (PI / 180.0)   // ~16 deg parallax saturates angular evidence
    private const val BASELINE_DEPTH_REF = 0.22                 // ~0.22 baseline/depth ratio
    private const val VIEW_COUNT_REF = 3.0                      // ~4+ consistent views saturates visibility
    /** Minimum physical clearance from any camera center (meters) to reject lens-blocking floaters. */
    const val DEFAULT_MIN_CAM_CLEARANCE_M = 0.08
    /** Max per-channel RGB L1 error (in 3x3 neighborhood) for a view to photometrically support a splat. */
    private const val PHOTO_MATCH_L1_THRESH = 0.17f

    // Default evidence thresholds for pruning & opacity attenuation.
    const val PRUNE_SUPPORT_THRESH = 0.14f
    const val ATTENUATE_SUPPORT_THRESH = 0.42f
    const val MIN_KEEP_OPACITY = 0.02f
    const val MAX_PRUNE_FRACTION = 0.65f

    data class SupportView(
        val r: DoubleArray,
        val t: DoubleArray,
        val cx: Double,
        val cy: Double,
        val cz: Double,
        val fx: Double,
        val fy: Double,
        val ppx: Double,
        val ppy: Double,
        val w: Int,
        val h: Int,
        val mask: ByteArray? = null,
        val maskW: Int = 0,
        val maskH: Int = 0,
        val rgb: ByteArray? = null,
        val rgbW: Int = 0,
        val rgbH: Int = 0,
    )

    data class SupportMetrics(
        val score: Float,
        val consistentViews: Int,
        val bgContradictions: Int,
        val robustParallaxDeg: Float,
        val robustBaselineDepth: Float,
        val photoConsistentViews: Int = 0,
        val photoTestedViews: Int = 0,
        val nearCameraViolation: Boolean = false,
    )

    data class AuditStats(
        val inputCount: Int,
        val keptCount: Int,
        val prunedFloaters: Int,
        val prunedBillboards: Int,
        val attenuatedCount: Int,
        val clampedScales: Int,
        val meanSupport: Float,
        val elapsedMs: Double,
        val relaxedSafetyRail: Boolean = false,
    ) {
        fun summary(): String = String.format(
            Locale.US,
            "EGSplat: -%d floaters, -%d billboards, %d damped (mean support %.2f, %.0fms)",
            prunedFloaters,
            prunedBillboards,
            attenuatedCount,
            meanSupport,
            elapsedMs,
        )
    }

    /**
     * Stage 0 (Pre-Training): Evaluate angular support on `init.ply` and damp weakly constrained
     * initial points while removing clear mask-contradicting outliers before Cross3DGS MCMC starts.
     */
    fun dampInitPly(
        scan: Scan,
        initPly: File,
        useMasks: Boolean = true,
    ): AuditStats? {
        if (!initPly.isFile) return null
        val views = buildSupportViews(scan, useMasks = useMasks, maxViews = 20)
        if (views.size < 3) return null
        val tmp = File(initPly.parentFile, "${initPly.name}.egtmp")
        val stats = processBinary3dgsPly(
            srcPly = initPly,
            dstPly = tmp,
            views = views,
            scaffold = null,
            sceneSpan = estimateCameraSceneSpan(views),
            pruneSupportThresh = 0.06f,
            attenuateSupportThresh = 0.38f,
            initDampMode = true,
        ) ?: return null
        if (tmp.isFile && tmp.length() > 64L) {
            if (!tmp.renameTo(initPly)) {
                tmp.copyTo(initPly, overwrite = true)
                tmp.delete()
            }
        }
        runCatching { Log.i(TAG, "Pre-init ${scan.name}: ${stats.summary()}") }
        return stats
    }

    /**
     * Stage 1.5 (Between MCMC & Fixed-Topology Polish): Audit every trained Gaussian's multiview
     * Angular Support Score against COLMAP views, U2Net masks, and the MVS/SfM geometric scaffold;
     * prune low-evidence floaters & grazing billboards, attenuate borderline opacity, and clamp
     * runaway scales into [outPly].
     */
    fun pruneAndAttenuatePly(
        scan: Scan,
        trainedPly: File,
        outPly: File,
        useMasks: Boolean = true,
    ): AuditStats? {
        if (!trainedPly.isFile) return null
        val views = buildSupportViews(scan, useMasks = useMasks, maxViews = 24)
        if (views.size < 3) return null

        val hasRealMasks = views.any { it.mask != null }
        val scaffoldCloud = LaserMvsFusion.readParallaxPly(scan.dense, maxPoints = 250_000)
            ?: LaserMvsFusion.readParallaxPly(scan.sparse, maxPoints = 150_000)
        val sceneSpan = estimateSceneSpan(views, scaffoldCloud)
        // On unmasked full-room scans, `dense.ply` only covers the close foreground object; penalizing
        // every background wall/shelf Gaussian outside `dense.ply` destroys valid room geometry.
        // Only apply the close-range MVS scaffold penalty when foreground U2Net masks are active.
        val scaffold = if (hasRealMasks && scaffoldCloud != null && scaffoldCloud.count >= 200) {
            val cellM = (sceneSpan * 0.015).coerceIn(0.004, 0.25)
            LaserMvsFusion.SurfaceIndex.fromClouds(scaffoldCloud, null, cellM = cellM, maxPoints = 180_000)
        } else null

        val stats = processBinary3dgsPly(
            srcPly = trainedPly,
            dstPly = outPly,
            views = views,
            scaffold = scaffold,
            sceneSpan = sceneSpan,
            pruneSupportThresh = PRUNE_SUPPORT_THRESH,
            attenuateSupportThresh = ATTENUATE_SUPPORT_THRESH,
            initDampMode = false,
        ) ?: return null

        runCatching { Log.i(TAG, "Mid-audit ${scan.name}: ${stats.summary()}") }
        return stats
    }

    /**
     * Post-Fixed-Topology Cleanup: strips dead near-zero-opacity Gaussians (`alpha < minAlpha`)
     * AND truly isolated mid-air dust specks (<= 2 neighbors inside a 3x3x3 adaptive voxel cube)
     * left behind after fixed-topology refinement without touching solid surfaces.
     */
    fun pruneDeadOpacityPly(ply: File, minAlpha: Float = 0.015f): Int {
        if (!ply.isFile) return 0
        val parsed = parseBinaryPly(ply) ?: return 0
        val oOpac = parsed.propOffsets["opacity"] ?: return 0
        val ox = parsed.propOffsets["x"]
        val oy = parsed.propOffsets["y"]
        val oz = parsed.propOffsets["z"]
        val n = parsed.count
        val bb = ByteBuffer.wrap(parsed.bytes).order(ByteOrder.LITTLE_ENDIAN)
        val keep = BooleanArray(n)
        var kept = 0
        for (i in 0 until n) {
            val logit = bb.getFloat(parsed.dataStart + i * parsed.stride + oOpac)
            val alpha = sigmoid(logit)
            if (alpha >= minAlpha && logit.isFinite()) {
                keep[i] = true
                kept++
            }
        }
        // Strip isolated floating mid-air specks (<= 2 neighbors in a 3x3x3 cube, capped at 15% of survivors).
        if (kept >= 1_000 && ox != null && oy != null && oz != null) {
            val sampleStep = max(1, kept / 2048)
            val xs = ArrayList<Float>(2048)
            val ys = ArrayList<Float>(2048)
            val zs = ArrayList<Float>(2048)
            var seen = 0
            for (i in 0 until n) {
                if (!keep[i]) continue
                if (seen % sampleStep == 0) {
                    val base = parsed.dataStart + i * parsed.stride
                    val x = bb.getFloat(base + ox); val y = bb.getFloat(base + oy); val z = bb.getFloat(base + oz)
                    if (x.isFinite() && y.isFinite() && z.isFinite()) {
                        xs.add(x); ys.add(y); zs.add(z)
                    }
                }
                seen++
            }
            if (xs.size >= 32) {
                xs.sort(); ys.sort(); zs.sort()
                val q05 = (xs.size - 1) * 5 / 100
                val q95 = (xs.size - 1) * 95 / 100
                val span = max(xs[q95] - xs[q05], max(ys[q95] - ys[q05], zs[q95] - zs[q05])).toDouble()
                if (span.isFinite() && span > 1e-4) {
                    val cell = (span / 20.0).coerceIn(0.012, 0.05)
                    val invCell = 1.0 / cell
                    fun packKey(ix: Int, iy: Int, iz: Int): Long =
                        ((ix.toLong() and 0x1FFFFFL) shl 42) or
                            ((iy.toLong() and 0x1FFFFFL) shl 21) or
                            (iz.toLong() and 0x1FFFFFL)
                    val grid = HashMap<Long, Int>(min(kept, 65_536))
                    for (i in 0 until n) {
                        if (!keep[i]) continue
                        val base = parsed.dataStart + i * parsed.stride
                        val x = bb.getFloat(base + ox); val y = bb.getFloat(base + oy); val z = bb.getFloat(base + oz)
                        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                        val key = packKey(
                            kotlin.math.floor(x * invCell).toInt(),
                            kotlin.math.floor(y * invCell).toInt(),
                            kotlin.math.floor(z * invCell).toInt(),
                        )
                        grid[key] = (grid[key] ?: 0) + 1
                    }
                    val isolated = ArrayList<Int>(kept / 32)
                    for (i in 0 until n) {
                        if (!keep[i]) continue
                        val base = parsed.dataStart + i * parsed.stride
                        val x = bb.getFloat(base + ox); val y = bb.getFloat(base + oy); val z = bb.getFloat(base + oz)
                        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) {
                            isolated.add(i)
                            continue
                        }
                        val ix = kotlin.math.floor(x * invCell).toInt()
                        val iy = kotlin.math.floor(y * invCell).toInt()
                        val iz = kotlin.math.floor(z * invCell).toInt()
                        var tot = 0
                        for (dx in -1..1) {
                            for (dy in -1..1) {
                                for (dz in -1..1) {
                                    tot += grid[packKey(ix + dx, iy + dy, iz + dz)] ?: 0
                                }
                            }
                        }
                        if (tot <= 3) isolated.add(i)
                    }
                    if (isolated.isNotEmpty() && isolated.size <= (kept * 15) / 100) {
                        for (idx in isolated) {
                            keep[idx] = false
                            kept--
                        }
                    }
                }
            }
        }
        val removed = n - kept
        if (removed <= 0 || kept < max(100, n / 4)) return 0
        val tmp = File(ply.parentFile, "${ply.name}.clean.tmp")
        writeFilteredPly(parsed, keep, kept, null, null, tmp)
        if (tmp.isFile && tmp.length() > 64L) {
            if (!tmp.renameTo(ply)) {
                tmp.copyTo(ply, overwrite = true)
                tmp.delete()
            }
        }
        return removed
    }

    // -----------------------------------------------------------------------
    // Pure-math core (directly JVM unit-testable without Android/Vulkan!)
    // -----------------------------------------------------------------------

    /**
     * Compute EGSplat's per-Gaussian **Multiview Angular Support Score** `S_i in [0, 1]`.
     *
     * Combines:
     *  - Mask-consistent frustum visibility `M` and background contradictions,
     *  - Robust pairwise parallax angle `theta_rob` (2nd-largest pair across supporting cameras
     *    when `M >= 3`, preventing a single outlier camera from faking parallax),
     *  - Baseline-to-depth normalization `rho_rob = ||O_a - O_b|| / (0.5 * (d_a + d_b))`,
     *  - Optional geometric scaffold proximity factor (`0.40..1.0`).
     */
    fun computeAngularSupport(
        wx: Double,
        wy: Double,
        wz: Double,
        views: List<SupportView>,
        scaffoldDist: Double = Double.NaN,
        scaffoldSigma: Double = 0.03,
        rayScratch: DoubleArray? = null,
        minCamClearanceM: Double = DEFAULT_MIN_CAM_CLEARANCE_M,
        rG: Float = Float.NaN,
        gG: Float = Float.NaN,
        bG: Float = Float.NaN,
    ): SupportMetrics {
        val maxV = views.size
        if (maxV < 2) return SupportMetrics(0f, maxV, 0, 0f, 0f)

        val hasColor = rG.isFinite() && gG.isFinite() && bG.isFinite()
        val hasAnyMask = views.any { it.mask != null }
        val minClearSq = if (minCamClearanceM > 0.0) minCamClearanceM * minCamClearanceM else 0.0

        // Scratch layout: per visible view k -> [rx, ry, rz, depth, viewIdx] (5 doubles)
        val buf = if (rayScratch != null && rayScratch.size >= maxV * 5) rayScratch else DoubleArray(maxV * 5)
        var vis = 0
        var bgContradict = 0
        var photoTested = 0
        var photoConsistent = 0

        for (vi in 0 until maxV) {
            val v = views[vi]
            val dx = v.cx - wx
            val dy = v.cy - wy
            val dz = v.cz - wz
            val dSq = dx * dx + dy * dy + dz * dz
            // Hard lens-clearance guard: never reward near-camera floaters with huge baseline/depth!
            if (minClearSq > 0.0 && dSq < minClearSq) {
                return SupportMetrics(
                    score = 0f,
                    consistentViews = 0,
                    bgContradictions = 0,
                    robustParallaxDeg = 0f,
                    robustBaselineDepth = 0f,
                    photoConsistentViews = 0,
                    photoTestedViews = 0,
                    nearCameraViolation = true,
                )
            }
            val r = v.r; val t = v.t
            val cz = r[6] * wx + r[7] * wy + r[8] * wz + t[2]
            if (cz <= 0.04) continue
            val cx = r[0] * wx + r[1] * wy + r[2] * wz + t[0]
            val cy = r[3] * wx + r[4] * wy + r[5] * wz + t[1]
            val invZ = 1.0 / cz
            val u = v.fx * (cx * invZ) + v.ppx
            val vv = v.fy * (cy * invZ) + v.ppy
            val marginX = v.w * 0.015
            val marginY = v.h * 0.015
            if (u < marginX || u >= v.w - marginX || vv < marginY || vv >= v.h - marginY) continue

            val mask = v.mask
            if (mask != null && v.maskW > 0 && v.maskH > 0) {
                val mu = ((u * v.maskW) / v.w).roundToInt().coerceIn(0, v.maskW - 1)
                val mv = ((vv * v.maskH) / v.h).roundToInt().coerceIn(0, v.maskH - 1)
                if (mask[mv * v.maskW + mu].toInt() == 0) {
                    bgContradict++
                    continue
                }
            }

            // Occlusion-robust multi-view RGB photometric consistency (3x3 min L1 error).
            val rgb = v.rgb
            if (hasColor && rgb != null && v.rgbW > 0 && v.rgbH > 0) {
                photoTested++
                val ru = ((u * v.rgbW) / v.w).roundToInt().coerceIn(0, v.rgbW - 1)
                val rv = ((vv * v.rgbH) / v.h).roundToInt().coerceIn(0, v.rgbH - 1)
                val err = minNeighborhoodRgbL1(rgb, v.rgbW, v.rgbH, ru, rv, rG, gG, bG)
                if (err <= PHOTO_MATCH_L1_THRESH) {
                    photoConsistent++
                }
            }

            val d = sqrt(dSq)
            if (d < 1e-4) continue
            val invD = 1.0 / d
            val b = vis * 5
            buf[b] = dx * invD
            buf[b + 1] = dy * invD
            buf[b + 2] = dz * invD
            buf[b + 3] = d
            buf[b + 4] = vi.toDouble()
            vis++
        }

        if (vis < 2) {
            // Single-view or invisible point -> strictly low angular support.
            val single = if (vis == 1 && bgContradict == 0) 0.05f else 0f
            return SupportMetrics(single, vis, bgContradict, 0f, 0f, photoConsistent, photoTested)
        }

        // Compute top-1 and top-2 (robust) pairwise parallax angles and baseline-to-depth ratios.
        var maxAng1 = 0.0
        var maxAng2 = 0.0
        var maxBd1 = 0.0
        var maxBd2 = 0.0
        val step = max(1, vis / 16)
        var i = 0
        while (i < vis) {
            val bi = i * 5
            val rxi = buf[bi]; val ryi = buf[bi + 1]; val rzi = buf[bi + 2]
            val di = buf[bi + 3]
            val oi = views[buf[bi + 4].toInt()]
            var j = i + step
            while (j < vis) {
                val bj = j * 5
                val dot = (rxi * buf[bj] + ryi * buf[bj + 1] + rzi * buf[bj + 2]).coerceIn(-1.0, 1.0)
                val ang = acos(dot)
                if (ang > maxAng1) {
                    maxAng2 = maxAng1
                    maxAng1 = ang
                } else if (ang > maxAng2) {
                    maxAng2 = ang
                }

                val oj = views[buf[bj + 4].toInt()]
                val bx = oi.cx - oj.cx
                val by = oi.cy - oj.cy
                val bz = oi.cz - oj.cz
                val base = sqrt(bx * bx + by * by + bz * bz)
                val bd = base / max(1e-4, 0.5 * (di + buf[bj + 3]))
                if (bd > maxBd1) {
                    maxBd2 = maxBd1
                    maxBd1 = bd
                } else if (bd > maxBd2) {
                    maxBd2 = bd
                }
                j += step
            }
            i += step
        }

        val robAng = if (vis >= 3 && maxAng2 > 0.0) maxAng2 else maxAng1
        val robBd = if (vis >= 3 && maxBd2 > 0.0) maxBd2 else maxBd1

        val eViews = 1.0 - exp(-(vis - 1).toDouble() / VIEW_COUNT_REF)
        val eAng = 1.0 - exp(-robAng / PARALLAX_REF_RAD)
        val eBd = 1.0 - exp(-robBd / BASELINE_DEPTH_REF)
        val maskFactor = max(0.0, 1.0 - 0.45 * bgContradict)

        var score = eViews * sqrt(eAng * eBd) * maskFactor
        if (scaffoldDist.isFinite() && scaffoldSigma > 1e-6) {
            val scafSupport = exp(-0.5 * (scaffoldDist / scaffoldSigma) * (scaffoldDist / scaffoldSigma))
            // Keep high-parallax foreground surface fills in MVS gaps (floor 0.40), while strongly
            // suppressing off-scaffold low-parallax floaters.
            score *= (0.40 + 0.60 * scafSupport)
        } else if (scaffoldDist.isInfinite()) {
            // Explicitly far outside scaffold search radius.
            score *= 0.40
        }

        // Photometric consistency gate: kills mid-air floaters that project inside many frustums
        // without matching the actual image pixels, while protecting real distant background walls
        // on unmasked scans even when their baseline/depth is small.
        if (photoTested >= 4) {
            when {
                photoConsistent == 0 -> score = 0.0
                photoConsistent == 1 -> score *= 0.15
                !hasAnyMask && photoConsistent >= 3 -> score = max(score, 0.32)
                !hasAnyMask && photoConsistent == 2 -> score = max(score, 0.22)
            }
        }

        return SupportMetrics(
            score = score.toFloat().coerceIn(0f, 1f),
            consistentViews = vis,
            bgContradictions = bgContradict,
            robustParallaxDeg = (robAng * (180.0 / PI)).toFloat(),
            robustBaselineDepth = robBd.toFloat(),
            photoConsistentViews = photoConsistent,
            photoTestedViews = photoTested,
        )
    }

    private fun minNeighborhoodRgbL1(
        rgb: ByteArray,
        w: Int,
        h: Int,
        u: Int,
        v: Int,
        rG: Float,
        gG: Float,
        bG: Float,
    ): Float {
        var best = 3f
        val y0 = max(0, v - 1)
        val y1 = min(h - 1, v + 1)
        val x0 = max(0, u - 1)
        val x1 = min(w - 1, u + 1)
        for (yy in y0..y1) {
            val rowOff = yy * w * 3
            for (xx in x0..x1) {
                val off = rowOff + xx * 3
                val pr = (rgb[off].toInt() and 0xFF) * (1f / 255f)
                val pg = (rgb[off + 1].toInt() and 0xFF) * (1f / 255f)
                val pb = (rgb[off + 2].toInt() and 0xFF) * (1f / 255f)
                val d = (kotlin.math.abs(pr - rG) + kotlin.math.abs(pg - gG) + kotlin.math.abs(pb - bG)) * (1f / 3f)
                if (d < best) best = d
            }
        }
        return best
    }

    /**
     * Core binary 3DGS PLY evidence processor (usable directly from tests and production pipeline).
     */
    fun processBinary3dgsPly(
        srcPly: File,
        dstPly: File,
        views: List<SupportView>,
        scaffold: LaserMvsFusion.SurfaceIndex?,
        sceneSpan: Double,
        pruneSupportThresh: Float = PRUNE_SUPPORT_THRESH,
        attenuateSupportThresh: Float = ATTENUATE_SUPPORT_THRESH,
        initDampMode: Boolean = false,
    ): AuditStats? {
        val t0 = System.nanoTime()
        val parsed = parseBinaryPly(srcPly) ?: return null
        val n = parsed.count
        if (n <= 0) return null

        val ox = parsed.propOffsets["x"] ?: return null
        val oy = parsed.propOffsets["y"] ?: return null
        val oz = parsed.propOffsets["z"] ?: return null
        val oOpac = parsed.propOffsets["opacity"] ?: return null
        val os0 = parsed.propOffsets["scale_0"]
        val os1 = parsed.propOffsets["scale_1"]
        val os2 = parsed.propOffsets["scale_2"]
        val odc0 = parsed.propOffsets["f_dc_0"]
        val odc1 = parsed.propOffsets["f_dc_1"]
        val odc2 = parsed.propOffsets["f_dc_2"]
        val hasDc = odc0 != null && odc1 != null && odc2 != null

        val safeSpan = max(0.15, sceneSpan)
        val scafSearchR = (safeSpan * 0.055).coerceIn(0.015, 0.80)
        val scafSigma = (safeSpan * 0.025).coerceIn(0.008, 0.35)
        val maxBillboardScale = (safeSpan * 0.070).toFloat()
        val clampMaxScale = (safeSpan * 0.055).toFloat()
        val clampMaxLogScale = ln(max(1e-4f, clampMaxScale))

        val scores = FloatArray(n)
        val bgContradicts = IntArray(n)
        val alphas = FloatArray(n)
        val maxScales = FloatArray(n)
        val aspects = FloatArray(n)

        // Parallel evidence evaluation across CPU cores (zero shared mutable state).
        val numThreads = min(6, max(1, Runtime.getRuntime().availableProcessors())).let { if (n < 4096) 1 else it }
        val workers = ArrayList<Thread>(numThreads)
        val chunk = (n + numThreads - 1) / numThreads
        for (ti in 0 until numThreads) {
            val lo = ti * chunk
            val hi = min(n, lo + chunk)
            if (lo >= hi) continue
            val runnable = Runnable {
                val bb = ByteBuffer.wrap(parsed.bytes).order(ByteOrder.LITTLE_ENDIAN)
                val scratch = DoubleArray(views.size * 5)
                for (i in lo until hi) {
                    val base = parsed.dataStart + i * parsed.stride
                    val x = bb.getFloat(base + ox).toDouble()
                    val y = bb.getFloat(base + oy).toDouble()
                    val z = bb.getFloat(base + oz).toDouble()
                    val logit = bb.getFloat(base + oOpac)
                    if (!x.isFinite() || !y.isFinite() || !z.isFinite() || !logit.isFinite()) {
                        scores[i] = 0f
                        alphas[i] = 0f
                        continue
                    }
                    alphas[i] = sigmoid(logit)

                    val s0 = if (os0 != null) exp(bb.getFloat(base + os0).coerceIn(-12f, 4f)) else 0.002f
                    val s1 = if (os1 != null) exp(bb.getFloat(base + os1).coerceIn(-12f, 4f)) else s0
                    val s2 = if (os2 != null) exp(bb.getFloat(base + os2).coerceIn(-12f, 4f)) else s0
                    val sMax = max(s0, max(s1, s2))
                    val sMin = max(1e-6f, min(s0, min(s1, s2)))
                    maxScales[i] = sMax
                    aspects[i] = sMax / sMin

                    val scafDist = if (scaffold != null && !scaffold.isEmpty()) {
                        val hit = scaffold.findNearest(x, y, z, scafSearchR)
                        hit?.dist ?: Double.POSITIVE_INFINITY
                    } else {
                        Double.NaN
                    }

                    val rG = if (hasDc) (0.5f + SH_C0 * bb.getFloat(base + odc0!!)).coerceIn(0f, 1f) else Float.NaN
                    val gG = if (hasDc) (0.5f + SH_C0 * bb.getFloat(base + odc1!!)).coerceIn(0f, 1f) else Float.NaN
                    val bG = if (hasDc) (0.5f + SH_C0 * bb.getFloat(base + odc2!!)).coerceIn(0f, 1f) else Float.NaN

                    val m = computeAngularSupport(
                        wx = x, wy = y, wz = z,
                        views = views,
                        scaffoldDist = scafDist,
                        scaffoldSigma = scafSigma,
                        rayScratch = scratch,
                        rG = rG, gG = gG, bG = bG,
                    )
                    scores[i] = m.score
                    bgContradicts[i] = m.bgContradictions
                }
            }
            if (numThreads == 1) {
                runnable.run()
            } else {
                workers += Thread(runnable, "egsplat-ev-$ti").apply { start() }
            }
        }
        for (t in workers) t.join()

        val keep = BooleanArray(n)
        val newLogit = FloatArray(n)
        val clampScale = BooleanArray(n)
        val bbRead = ByteBuffer.wrap(parsed.bytes).order(ByteOrder.LITTLE_ENDIAN)

        var kept = 0
        var prunedFloaters = 0
        var prunedBillboards = 0
        var attenuated = 0
        var clamped = 0
        var supportSum = 0.0

        for (i in 0 until n) {
            val s = scores[i]
            val a = alphas[i]
            val bgC = bgContradicts[i]
            val sMax = maxScales[i]
            val asp = aspects[i]
            val origLogit = bbRead.getFloat(parsed.dataStart + i * parsed.stride + oOpac)
            newLogit[i] = origLogit

            if (a < MIN_KEEP_OPACITY && !initDampMode) {
                prunedFloaters++
                continue
            }
            // Billboard / needle rejection on weakly supported splats.
            val isBillboard = !initDampMode && (
                (sMax > maxBillboardScale && s < 0.55f) ||
                    (asp > 35f && s < 0.45f)
                )
            if (isBillboard) {
                prunedBillboards++
                continue
            }
            // Low-evidence floater / mask-contradicted floater pruning.
            val isFloater = (s < pruneSupportThresh) || (bgC >= 2 && s < 0.35f)
            if (isFloater) {
                prunedFloaters++
                continue
            }

            keep[i] = true
            kept++
            supportSum += s.toDouble()

            // EGSplat opacity attenuation for underconstrained borderline primitives.
            if (initDampMode) {
                if (s < attenuateSupportThresh) {
                    val damp = 0.55f + 0.45f * (s / max(1e-4f, attenuateSupportThresh))
                    val aNew = (a * damp).coerceIn(0.02f, 0.98f)
                    newLogit[i] = logit(aNew)
                    attenuated++
                }
            } else if (s < attenuateSupportThresh) {
                val u = ((s - pruneSupportThresh) / max(1e-4f, attenuateSupportThresh - pruneSupportThresh))
                    .coerceIn(0f, 1f)
                val damp = 0.25f + 0.75f * u
                val aNew = (a * damp).coerceIn(0.02f, 0.99f)
                newLogit[i] = logit(aNew)
                attenuated++
            }

            if (!initDampMode && sMax > clampMaxScale) {
                clampScale[i] = true
                clamped++
            }
        }

        // Safety rail: never destroy a scan if masks/poses were unusual (> 65% pruned).
        var relaxed = false
        val minRequired = max(256, (n * (1.0f - MAX_PRUNE_FRACTION)).toInt())
        if (kept < minRequired && n > minRequired) {
            relaxed = true
            val order = (0 until n).sortedByDescending { scores[it] }
            java.util.Arrays.fill(keep, false)
            kept = 0
            prunedFloaters = 0
            prunedBillboards = 0
            attenuated = 0
            supportSum = 0.0
            for (rank in 0 until minRequired) {
                val idx = order[rank]
                keep[idx] = true
                kept++
                supportSum += scores[idx].toDouble()
            }
            prunedFloaters = n - kept
        }

        writeFilteredPly(
            parsed = parsed,
            keep = keep,
            keptCount = kept,
            newLogits = if (relaxed) null else newLogit,
            clampMaxLogScale = if (clamped > 0 && !relaxed) clampMaxLogScale else null,
            outFile = dstPly,
        )

        val ms = (System.nanoTime() - t0) * 1e-6
        return AuditStats(
            inputCount = n,
            keptCount = kept,
            prunedFloaters = prunedFloaters,
            prunedBillboards = prunedBillboards,
            attenuatedCount = attenuated,
            clampedScales = if (relaxed) 0 else clamped,
            meanSupport = if (kept > 0) (supportSum / kept).toFloat() else 0f,
            elapsedMs = ms,
            relaxedSafetyRail = relaxed,
        )
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    private fun buildSupportViews(scan: Scan, useMasks: Boolean, maxViews: Int): List<SupportView> {
        // Match Cross3DGS training strictly to primary Wide camera (camera_id = 1) so Wide+UW
        // stereo scans never project Ultrawide poses through Wide intrinsics.
        val poses = LaserMvsFusion.readColmapPoses(File(scan.dir, "sparse/0/images.txt"), onlyCameraId = 1)
            ?: return emptyList()
        if (poses.size < 3) return emptyList()
        val intr = LaserMvsFusion.readPrimaryIntrinsics(scan) ?: return emptyList()

        val maskViews = if (useMasks) {
            LaserMvsFusion.loadMaskViews(scan, poses, scale = 1.0, maxViews = maxViews)
        } else emptyList()

        if (maskViews.size >= 3) {
            return maskViews.map { mv ->
                val c = mv.pose.centre()
                SupportView(
                    r = mv.pose.r, t = mv.pose.t,
                    cx = c[0], cy = c[1], cz = c[2],
                    fx = intr.fx, fy = intr.fy, ppx = intr.cx, ppy = intr.cy,
                    w = intr.width, h = intr.height,
                    mask = mv.mask, maskW = mv.w, maskH = mv.h,
                )
            }
        }

        val sorted = poses.entries.sortedBy { it.key }
        val step = max(1, sorted.size / maxViews)
        val out = ArrayList<SupportView>(min(maxViews, sorted.size))
        val imgDirs = listOf(File(scan.dir, "cross3dgs/images"), scan.imagesDir)
        var i = 0
        while (i < sorted.size && out.size < maxViews) {
            val imgName = sorted[i].key
            val pose = sorted[i].value
            val c = pose.centre()
            val rgbSample = loadDownsampledRgb(imgDirs, imgName, maxSide = 320)
            out += SupportView(
                r = pose.r, t = pose.t,
                cx = c[0], cy = c[1], cz = c[2],
                fx = intr.fx, fy = intr.fy, ppx = intr.cx, ppy = intr.cy,
                w = intr.width, h = intr.height,
                rgb = rgbSample?.first,
                rgbW = rgbSample?.second ?: 0,
                rgbH = rgbSample?.third ?: 0,
            )
            i += step
        }
        return out
    }

    private fun loadDownsampledRgb(
        dirs: List<File>,
        imageName: String,
        maxSide: Int,
    ): Triple<ByteArray, Int, Int>? {
        val file = dirs.map { File(it, imageName) }.firstOrNull { it.isFile } ?: return null
        return runCatching {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.path, bounds)
            val bw = bounds.outWidth
            val bh = bounds.outHeight
            if (bw <= 0 || bh <= 0) return null
            var sample = 1
            while (max(bw / sample, bh / sample) > maxSide * 2) sample *= 2
            val opts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val bmp = BitmapFactory.decodeFile(file.path, opts) ?: return null
            try {
                val w = bmp.width
                val h = bmp.height
                val px = IntArray(w * h)
                bmp.getPixels(px, 0, w, 0, 0, w, h)
                val out = ByteArray(w * h * 3)
                for (k in px.indices) {
                    val c = px[k]
                    out[k * 3] = ((c ushr 16) and 0xFF).toByte()
                    out[k * 3 + 1] = ((c ushr 8) and 0xFF).toByte()
                    out[k * 3 + 2] = (c and 0xFF).toByte()
                }
                Triple(out, w, h)
            } finally {
                bmp.recycle()
            }
        }.getOrNull()
    }

    private fun estimateCameraSceneSpan(views: List<SupportView>): Double {
        if (views.size < 2) return 1.0
        var minX = Double.POSITIVE_INFINITY; var maxX = Double.NEGATIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY; var maxY = Double.NEGATIVE_INFINITY
        var minZ = Double.POSITIVE_INFINITY; var maxZ = Double.NEGATIVE_INFINITY
        for (v in views) {
            if (v.cx < minX) minX = v.cx; if (v.cx > maxX) maxX = v.cx
            if (v.cy < minY) minY = v.cy; if (v.cy > maxY) maxY = v.cy
            if (v.cz < minZ) minZ = v.cz; if (v.cz > maxZ) maxZ = v.cz
        }
        val dx = maxX - minX; val dy = maxY - minY; val dz = maxZ - minZ
        return max(0.15, sqrt(dx * dx + dy * dy + dz * dz) * 0.5)
    }

    private fun estimateSceneSpan(views: List<SupportView>, cloud: LaserMvsFusion.DenseCloud?): Double {
        if (cloud != null && cloud.count >= 64) {
            val step = max(1, cloud.count / 2048)
            val xs = ArrayList<Float>(2048)
            val ys = ArrayList<Float>(2048)
            val zs = ArrayList<Float>(2048)
            var i = 0
            while (i < cloud.count) {
                val x = cloud.xyzNxyz[i * 6]
                val y = cloud.xyzNxyz[i * 6 + 1]
                val z = cloud.xyzNxyz[i * 6 + 2]
                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                    xs.add(x); ys.add(y); zs.add(z)
                }
                i += step
            }
            if (xs.size >= 32) {
                xs.sort(); ys.sort(); zs.sort()
                val lo = xs.size / 20
                val hi = xs.size - 1 - lo
                val dx = (xs[hi] - xs[lo]).toDouble()
                val dy = (ys[hi] - ys[lo]).toDouble()
                val dz = (zs[hi] - zs[lo]).toDouble()
                val span = sqrt(dx * dx + dy * dy + dz * dz)
                if (span.isFinite() && span > 0.05) return span
            }
        }
        return estimateCameraSceneSpan(views)
    }

    private data class ParsedBinaryPly(
        val bytes: ByteArray,
        val headerLines: List<String>,
        val count: Int,
        val stride: Int,
        val dataStart: Int,
        val propOffsets: Map<String, Int>,
    )

    private fun parseBinaryPly(ply: File): ParsedBinaryPly? {
        val bytes = runCatching { ply.readBytes() }.getOrNull() ?: return null
        val endToken = "end_header\n".toByteArray(Charsets.US_ASCII)
        val headerEnd = indexOf(bytes, endToken) ?: return null
        val header = String(bytes, 0, headerEnd, Charsets.US_ASCII)
        val lines = header.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        if (lines.firstOrNull() != "ply") return null
        if (lines.none { it == "format binary_little_endian 1.0" }) return null
        val n = lines.firstOrNull { it.startsWith("element vertex ") }
            ?.removePrefix("element vertex ")?.trim()?.toIntOrNull() ?: return null
        if (n <= 0) return null

        val propOffsets = HashMap<String, Int>()
        var stride = 0
        for (line in lines) {
            if (!line.startsWith("property ")) continue
            val parts = line.split(Regex("\\s+"))
            if (parts.size < 3 || parts[1] == "list") return null
            val size = when (parts[1]) {
                "float", "float32", "int", "int32", "uint", "uint32" -> 4
                "uchar", "uint8", "char", "int8" -> 1
                "double", "float64" -> 8
                "short", "ushort", "int16", "uint16" -> 2
                else -> return null
            }
            propOffsets[parts[2]] = stride
            stride += size
        }
        val start = headerEnd + endToken.size
        if (start.toLong() + n.toLong() * stride.toLong() > bytes.size.toLong()) return null
        return ParsedBinaryPly(bytes, lines, n, stride, start, propOffsets)
    }

    private fun writeFilteredPly(
        parsed: ParsedBinaryPly,
        keep: BooleanArray,
        keptCount: Int,
        newLogits: FloatArray?,
        clampMaxLogScale: Float?,
        outFile: File,
    ) {
        val oOpac = parsed.propOffsets["opacity"]
        val os0 = parsed.propOffsets["scale_0"]
        val os1 = parsed.propOffsets["scale_1"]
        val os2 = parsed.propOffsets["scale_2"]

        val headerSb = StringBuilder(1024)
        for (line in parsed.headerLines) {
            if (line.startsWith("element vertex ")) {
                headerSb.append("element vertex ").append(keptCount).append('\n')
            } else {
                headerSb.append(line).append('\n')
            }
        }
        headerSb.append("end_header\n")

        outFile.parentFile?.mkdirs()
        val rowBuf = ByteArray(parsed.stride)
        val rowBb = ByteBuffer.wrap(rowBuf).order(ByteOrder.LITTLE_ENDIAN)
        BufferedOutputStream(FileOutputStream(outFile), 65536).use { os ->
            os.write(headerSb.toString().toByteArray(Charsets.US_ASCII))
            for (i in 0 until parsed.count) {
                if (!keep[i]) continue
                System.arraycopy(parsed.bytes, parsed.dataStart + i * parsed.stride, rowBuf, 0, parsed.stride)
                if (newLogits != null && oOpac != null) {
                    rowBb.putFloat(oOpac, newLogits[i])
                }
                if (clampMaxLogScale != null) {
                    if (os0 != null && rowBb.getFloat(os0) > clampMaxLogScale) rowBb.putFloat(os0, clampMaxLogScale)
                    if (os1 != null && rowBb.getFloat(os1) > clampMaxLogScale) rowBb.putFloat(os1, clampMaxLogScale)
                    if (os2 != null && rowBb.getFloat(os2) > clampMaxLogScale) rowBb.putFloat(os2, clampMaxLogScale)
                }
                os.write(rowBuf)
            }
        }
    }

    private fun sigmoid(x: Float): Float = 1.0f / (1.0f + exp(-x.coerceIn(-14f, 14f)))

    private fun logit(p: Float): Float {
        val c = p.coerceIn(1e-4f, 1f - 1e-4f)
        return ln(c / (1f - c))
    }

    private fun indexOf(hay: ByteArray, needle: ByteArray): Int? {
        outer@ for (i in 0..hay.size - needle.size) {
            for (j in needle.indices) if (hay[i + j] != needle[j]) continue@outer
            return i
        }
        return null
    }
}
