package com.tomppi.splatproto

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Builds a combined, U2Net-masked Gaussian initialization PLY (`init.ply`) in the exact COLMAP
 * world that Cross3DGS trains in:
 *
 * 1. **SfM Sparse Points (`sparse.ply`)** (scene-wide background & macro structure): depth-scaled
 *    semi-transparent Gaussians (`alpha ~ 0.12`) so full-room scans never miss background walls or
 *    shelves outside the close-range stereo/laser volume.
 * 2. **BA-aligned laser sweeps** (fine-detail authority): tight ~1.4 mm semi-transparent Gaussians
 *    (`alpha ~ 0.25`) with glare-free multi-view HD RGB sampled from a bounded `RGB_565` LRU cache.
 * 3. **Cleaned Dense MVS (`dense.ply`)** (macro object coverage): semi-transparent Gaussians
 *    (`alpha ~ 0.12`) with near-camera lens-blocking floater culling so noisy close-range MVS blobs
 *    never form an opaque fog curtain in front of cameras.
 */
object LaserInit {
    private const val TAG = "LaserInit"
    private const val SH_C0 = 0.28209479177387814f
    private const val DEFAULT_GRAY = 0x9A

    data class Options(
        /** Initial linear opacity alpha for verified laser points (3DGS standard: semi-transparent). */
        val laserInitAlpha: Float = 0.20f,
        /** Initial linear opacity alpha for dense MVS points (low so gradients flow through layers). */
        val mvsInitAlpha: Float = 0.12f,
        /** Initial linear opacity alpha for SfM sparse background points. */
        val sparseInitAlpha: Float = 0.12f,
        /** Always include SfM sparse points for wide scene/background coverage. */
        val includeSparse: Boolean = true,
        /** Include dense MVS points when laser is absent (or when [preferLaserOverDense] is false). */
        val includeDense: Boolean = true,
        /** When verified BA laser sweeps exist, prefer crisp laser + sparse over noisy dense MVS. */
        val preferLaserOverDense: Boolean = true,
        /** Include BA-aligned laser points. */
        val includeLaser: Boolean = true,
        /** Hard near-camera clearance floor in meters to strip lens-blocking MVS floaters. */
        val minCamClearanceM: Double = 0.08,
        /** Adaptive near-camera clearance as a fraction of median dense-point camera distance. */
        val minCamMedianFrac: Double = 0.40,
        /** Upper cap on adaptive near-camera clearance in meters. */
        val maxCamClearanceM: Double = 0.14,
        /** Share of post-sparse budget allocated to verified laser vs dense MVS. */
        val laserBudgetFrac: Float = 0.55f,
        /** Metric Gaussian radius for verified laser points (meters). */
        val laserScaleM: Double = 0.0014,
        /** Metric Gaussian radius for dense MVS points (meters). */
        val mvsScaleM: Double = 0.0028,
        /** Depth-proportional scale factor for sparse SfM points (`scale = factor * nearestCamDist`). */
        val sparseDepthScaleFactor: Double = 0.0075,
    )

    fun build(
        scan: Scan,
        out: File,
        maxGaussians: Int = 100_000,
        useMasks: Boolean = true,
        options: Options = Options(),
    ): Boolean {
        val allPoses = LaserMvsFusion.readColmapPoses(File(scan.dir, "sparse/0/images.txt")) ?: return false
        if (allPoses.isEmpty()) return false
        val primaryPoses = LaserMvsFusion.readColmapPoses(File(scan.dir, "sparse/0/images.txt"), onlyCameraId = 1)
            ?.takeIf { it.isNotEmpty() } ?: allPoses
        val intr = LaserMvsFusion.readPrimaryIntrinsics(scan)

        val rawDense = if (options.includeDense) {
            LaserMvsFusion.readParallaxPly(scan.dense, maxPoints = 1_200_000)
        } else null
        val rawSparse = if (options.includeSparse || rawDense == null) {
            LaserMvsFusion.readParallaxPly(scan.sparse, maxPoints = 150_000)
        } else null

        val unscaledFrames = if (options.includeLaser) {
            LaserMvsFusion.loadBaLaserFramesTyped(scan, allPoses, scale = 1.0, vioToPoseScale = 1.0)
        } else emptyList()

        // Resolve metric scale (protecting exact ArUco/VIO BA worlds while still supporting arbitrary
        // COLMAP scales when neither markers nor VIO exist): divide metric laser points by `laserScale`
        // so initial Gaussians land in COLMAP's native coordinate frame that Cross3DGS trains in.
        val scaleCloud = rawDense ?: rawSparse
        val scaleRes = LaserMvsFusion.resolveMetricScale(scan, allPoses, unscaledFrames, scaleCloud, intr)
        val laserScale = scaleRes.scale
        val invScale = 1.0 / laserScale
        val scaledFrames = if (unscaledFrames.isNotEmpty() && abs(laserScale - 1.0) > 1e-4) {
            LaserMvsFusion.loadBaLaserFramesTyped(scan, allPoses, scale = 1.0, vioToPoseScale = invScale)
        } else unscaledFrames

        val maskViews = if (useMasks && intr != null) {
            LaserMvsFusion.loadMaskViews(scan, primaryPoses, scale = 1.0, maxViews = 16)
        } else emptyList()

        val maskedFrames = if (maskViews.isNotEmpty() && intr != null && scaledFrames.isNotEmpty()) {
            LaserMvsFusion.filterLaserFramesByMasks(scaledFrames, maskViews, intr, pointScale = invScale).first
        } else scaledFrames

        val maskedDense = if (rawDense != null && maskViews.isNotEmpty() && intr != null) {
            LaserMvsFusion.filterByMasks(scan, rawDense, primaryPoses, intr, scale = 1.0, preloadedViews = maskViews).first
        } else rawDense
        val dense = maskedDense?.let { filterDenseOutliers(it) }

        val sparse = if (rawSparse != null && maskViews.isNotEmpty() && intr != null) {
            LaserMvsFusion.filterByMasks(scan, rawSparse, primaryPoses, intr, scale = 1.0, preloadedViews = maskViews).first
        } else rawSparse

        // Precompute primary camera centers for near-camera floater culling & depth-proportional sparse scales.
        val camCentres = DoubleArray(primaryPoses.size * 3)
        run {
            var ci = 0
            for (p in primaryPoses.values) {
                val c = p.centre()
                camCentres[ci * 3] = c[0]
                camCentres[ci * 3 + 1] = c[1]
                camCentres[ci * 3 + 2] = c[2]
                ci++
            }
        }
        val minCamClearance = computeNearCamClearance(dense ?: sparse, camCentres, invScale, options)
        val minCamClearanceSq = minCamClearance * minCamClearance

        // Self-calibrate laser plane in metric space against BA dense cloud and keep gap-fill points
        // inside the padded object AABB while dropping only stray air hits and actively contradicting frames.
        val frames = if (maskedFrames.isNotEmpty() && dense != null && dense.count >= 200) {
            val metricDense = if (abs(laserScale - 1.0) > 1e-4) {
                val s = laserScale.toFloat()
                val arr = dense.xyzNxyz.copyOf()
                for (i in 0 until dense.count) {
                    arr[i * 6] *= s; arr[i * 6 + 1] *= s; arr[i * 6 + 2] *= s
                }
                dense.copy(xyzNxyz = arr)
            } else dense
            val metricFrames = if (abs(laserScale - 1.0) > 1e-4) {
                maskedFrames.map { lf -> lf.copy(pose = lf.pose.scaled(laserScale)) }
            } else maskedFrames

            val surface = LaserMvsFusion.SurfaceIndex.fromClouds(metricDense, null, cellM = 0.006, maxPoints = 200_000)
            val planeCal = if (!surface.isEmpty()) {
                LaserMvsFusion.calibrateLaserPlaneAgainstSurface(metricFrames, surface)
            } else null
            val calMetricFrames = if (planeCal != null && planeCal.applied) {
                LaserMvsFusion.applyLaserPlaneCalibration(metricFrames, planeCal)
            } else metricFrames

            val bounds = LaserMvsFusion.computePaddedObjectBounds(metricDense, null, padM = 0.050)
            val keptMetric = ArrayList<LaserMvsFusion.LaserFrame>(calMetricFrames.size)
            for (lf in calMetricFrames) {
                val r = lf.pose.r; val t = lf.pose.t
                val pts = lf.pointsCamM
                val n = pts.size / 3
                if (n <= 0) continue
                val keptPts = FloatArray(pts.size)
                val p2pErrs = ArrayList<Double>(n)
                var kept = 0
                for (i in 0 until n) {
                    val px = pts[i * 3].toDouble(); val py = pts[i * 3 + 1].toDouble(); val pz = pts[i * 3 + 2].toDouble()
                    if (pz !in 0.08..1.50) continue
                    val dx = px - t[0]; val dy = py - t[1]; val dz = pz - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                    if (bounds != null &&
                        (wx !in bounds[0]..bounds[1] || wy !in bounds[2]..bounds[3] || wz !in bounds[4]..bounds[5])
                    ) continue
                    if (!surface.isEmpty()) {
                        val hit = surface.findNearest(wx, wy, wz, 0.018)
                        if (hit != null) {
                            val ar = abs(hit.signedP2p)
                            p2pErrs.add(ar)
                            if (ar > 0.009) continue
                        }
                    }
                    keptPts[kept * 3] = pts[i * 3]
                    keptPts[kept * 3 + 1] = pts[i * 3 + 1]
                    keptPts[kept * 3 + 2] = pts[i * 3 + 2]
                    kept++
                }
                val contradicted = if (p2pErrs.size >= 15) {
                    p2pErrs.sort()
                    p2pErrs[p2pErrs.size / 2] > 0.010
                } else false
                if (!contradicted && kept > 0) {
                    keptMetric += lf.copy(pointsCamM = if (kept == n) keptPts else keptPts.copyOf(kept * 3))
                }
            }
            val finalMetric = keptMetric.ifEmpty { calMetricFrames }
            if (abs(laserScale - 1.0) > 1e-4) {
                finalMetric.map { lf -> lf.copy(pose = lf.pose.scaled(invScale)) }
            } else finalMetric
        } else maskedFrames

        val hasLaser = frames.isNotEmpty()
        val hasDense = dense != null && dense.count > 0
        val hasSparse = sparse != null && sparse.count > 0
        if (!hasLaser && !hasDense && !hasSparse) return false

        val budget = maxGaussians.coerceAtLeast(1_000)

        val pts = ArrayList<Float>(budget * 3)
        val shDc = ArrayList<Float>(budget * 3)
        val logScales = ArrayList<Float>(budget)
        val opacities = ArrayList<Float>(budget)

        var sparseCount = 0
        var culledNearCam = 0

        // 1. SfM Sparse points FIRST: guarantees macro & background coverage across the whole scene.
        if (hasSparse) {
            val sp = sparse
            val sparseBudget = if (hasLaser || hasDense) min(sp.count, (budget * 0.35f).toInt().coerceAtLeast(4_000)) else budget
            val spStride = if (sp.count > sparseBudget && sparseBudget > 0) {
                (sp.count + sparseBudget - 1) / sparseBudget
            } else 1
            val sparseOpacityLogit = logit(options.sparseInitAlpha)
            val minSpScale = (0.002 * invScale).toFloat().coerceIn(2e-4f, 0.1f)
            val maxSpScale = (0.045 * invScale).toFloat().coerceIn(minSpScale, 0.5f)
            var i = 0
            while (i < sp.count) {
                val wx = sp.xyzNxyz[i * 6]
                val wy = sp.xyzNxyz[i * 6 + 1]
                val wz = sp.xyzNxyz[i * 6 + 2]
                if (wx.isFinite() && wy.isFinite() && wz.isFinite() &&
                    abs(wx) <= 1000f && abs(wy) <= 1000f && abs(wz) <= 1000f
                ) {
                    val dSq = nearestCamDistSq(wx.toDouble(), wy.toDouble(), wz.toDouble(), camCentres)
                    if (dSq < minCamClearanceSq) {
                        culledNearCam++
                    } else {
                        val cr = sp.rgb[i * 3].toInt() and 0xFF
                        val cg = sp.rgb[i * 3 + 1].toInt() and 0xFF
                        val cb = sp.rgb[i * 3 + 2].toInt() and 0xFF
                        val scale = (sqrt(dSq) * options.sparseDepthScaleFactor).toFloat().coerceIn(minSpScale, maxSpScale)
                        pts.add(wx); pts.add(wy); pts.add(wz)
                        shDc.add(((cr / 255f) - 0.5f) / SH_C0)
                        shDc.add(((cg / 255f) - 0.5f) / SH_C0)
                        shDc.add(((cb / 255f) - 0.5f) / SH_C0)
                        logScales.add(ln(scale))
                        opacities.add(sparseOpacityLogit)
                        sparseCount++
                    }
                }
                i += spStride
            }
        }

        val totalLaserPts = if (hasLaser) frames.sumOf { it.pointsCamM.size / 3 } else 0
        val emitDense = hasDense && (!options.preferLaserOverDense || totalLaserPts < 2_000)
        val remAfterSparse = (budget - sparseCount).coerceAtLeast(0)
        val laserBudget = if (emitDense) {
            (remAfterSparse * options.laserBudgetFrac.coerceIn(0.1f, 0.9f)).toInt()
        } else remAfterSparse

        val laserScaleColmap = (options.laserScaleM * invScale).toFloat().coerceIn(1e-4f, 0.25f)
        val laserLogScale = ln(laserScaleColmap)
        val laserOpacity = logit(options.laserInitAlpha)

        // 2. BA-aligned Laser sweeps (fine object detail authority).
        var laserCount = 0
        if (hasLaser && laserBudget > 0) {
            val laserStride = if (totalLaserPts > laserBudget && laserBudget > 0) {
                (totalLaserPts + laserBudget - 1) / laserBudget
            } else 1

            val maxCachedBitmaps = 6
            val bitmaps = object : LinkedHashMap<String, Bitmap?>(maxCachedBitmaps + 2, 0.75f, true) {
                override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Bitmap?>?): Boolean {
                    if (size > maxCachedBitmaps) {
                        eldest?.value?.recycle()
                        return true
                    }
                    return false
                }
            }
            fun loadRgb565(file: File): Bitmap? {
                val path = file.path
                if (bitmaps.containsKey(path)) return bitmaps[path]
                val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.RGB_565 }
                val decoded = runCatching { BitmapFactory.decodeFile(path, opts) }.getOrNull()
                bitmaps[path] = decoded
                return decoded
            }

            val rgbScratch = IntArray(3)
            val uvScratch = DoubleArray(2)
            var globalIdx = 0
            for (lf in frames) {
                val r = lf.pose.r
                val t = lf.pose.t
                val rawSources = lf.colorSources.ifEmpty {
                    val f = lf.keyframeFile
                    val p = lf.keyframePose
                    if (f != null && p != null) listOf(LaserMvsFusion.ColorSource(f, p)) else emptyList()
                }
                val sources = rawSources.filter { !it.file.name.contains("_c1.") && !it.file.name.contains("_c2.") }
                    .ifEmpty { rawSources }
                val loadedSources = if (intr != null) {
                    sources.mapNotNull { src ->
                        val b = if (src.file.isFile) loadRgb565(src.file) else null
                        if (b != null) src.pose to b else null
                    }
                } else emptyList()

                val raw = lf.pointsCamM
                val n = raw.size / 3
                for (i in 0 until n) {
                    val take = (globalIdx % laserStride) == 0
                    globalIdx++
                    if (!take) continue
                    val px = raw[i * 3].toDouble() * invScale
                    val py = raw[i * 3 + 1].toDouble() * invScale
                    val pz = raw[i * 3 + 2].toDouble() * invScale
                    val dx = px - t[0]; val dy = py - t[1]; val dz = pz - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                    if (abs(wx) > 1000.0 || abs(wy) > 1000.0 || abs(wz) > 1000.0) continue
                    if (nearestCamDistSq(wx, wy, wz, camCentres) < minCamClearanceSq) {
                        culledNearCam++
                        continue
                    }

                    var cr = DEFAULT_GRAY; var cg = DEFAULT_GRAY; var cb = DEFAULT_GRAY
                    if (intr != null && loadedSources.isNotEmpty()) {
                        var sampled = 0
                        for ((kp, bmp) in loadedSources) {
                            val kr = kp.r; val kt = kp.t
                            val cz = kr[6] * wx + kr[7] * wy + kr[8] * wz + kt[2]
                            if (cz <= 0.04) continue
                            val cx = kr[0] * wx + kr[1] * wy + kr[2] * wz + kt[0]
                            val cy = kr[3] * wx + kr[4] * wy + kr[5] * wz + kt[1]
                            if (!LaserMvsFusion.projectDistorted(cx, cy, cz, intr, uvScratch, minZ = 0.04)) continue
                            val u = (uvScratch[0] * bmp.width / max(1, intr.width)).roundToInt()
                            val v = (uvScratch[1] * bmp.height / max(1, intr.height)).roundToInt()
                            if (u in 0 until bmp.width && v in 0 until bmp.height) {
                                rgbScratch[sampled++] = bmp.getPixel(u, v)
                                if (sampled == rgbScratch.size) break
                            }
                        }
                        if (sampled > 0) {
                            val cleanRgb = LaserMvsFusion.pickCleanestRgb(
                                if (sampled == rgbScratch.size) rgbScratch else rgbScratch.copyOf(sampled),
                            )
                            cr = (cleanRgb shr 16) and 0xFF
                            cg = (cleanRgb shr 8) and 0xFF
                            cb = cleanRgb and 0xFF
                        }
                    }

                    pts.add(wx.toFloat()); pts.add(wy.toFloat()); pts.add(wz.toFloat())
                    shDc.add(((cr / 255f) - 0.5f) / SH_C0)
                    shDc.add(((cg / 255f) - 0.5f) / SH_C0)
                    shDc.add(((cb / 255f) - 0.5f) / SH_C0)
                    logScales.add(laserLogScale)
                    opacities.add(laserOpacity)
                    laserCount++
                }
            }
            for (b in bitmaps.values) b?.recycle()
            bitmaps.clear()
        }

        // 3. Cleaned Dense MVS points (with strict near-camera floater culling and low initial opacity).
        var mvsCount = 0
        val mvsBudget = (budget - sparseCount - laserCount).coerceAtLeast(0)
        if (emitDense && dense != null && dense.count > 0 && mvsBudget > 0) {
            val mvsStride = if (dense.count > mvsBudget) {
                (dense.count + mvsBudget - 1) / mvsBudget
            } else 1
            val mvsScaleColmap = if (hasLaser) {
                (options.mvsScaleM * invScale).toFloat().coerceIn(2e-4f, 0.25f)
            } else {
                val span = LaserMvsFusion.robustSpanMetres(dense, emptyList())
                (span / 160.0).toFloat().coerceIn(0.0015f, 0.08f)
            }
            val mvsLogScale = ln(mvsScaleColmap)
            val mvsOpacity = logit(options.mvsInitAlpha)

            var i = 0
            while (i < dense.count) {
                val wx = dense.xyzNxyz[i * 6]
                val wy = dense.xyzNxyz[i * 6 + 1]
                val wz = dense.xyzNxyz[i * 6 + 2]
                if (wx.isFinite() && wy.isFinite() && wz.isFinite() &&
                    abs(wx) <= 1000f && abs(wy) <= 1000f && abs(wz) <= 1000f
                ) {
                    val dSq = nearestCamDistSq(wx.toDouble(), wy.toDouble(), wz.toDouble(), camCentres)
                    if (dSq < minCamClearanceSq) {
                        culledNearCam++
                    } else {
                        val cr = dense.rgb[i * 3].toInt() and 0xFF
                        val cg = dense.rgb[i * 3 + 1].toInt() and 0xFF
                        val cb = dense.rgb[i * 3 + 2].toInt() and 0xFF
                        pts.add(wx); pts.add(wy); pts.add(wz)
                        shDc.add(((cr / 255f) - 0.5f) / SH_C0)
                        shDc.add(((cg / 255f) - 0.5f) / SH_C0)
                        shDc.add(((cb / 255f) - 0.5f) / SH_C0)
                        logScales.add(mvsLogScale)
                        opacities.add(mvsOpacity)
                        mvsCount++
                    }
                }
                i += mvsStride
            }
        }

        val count = pts.size / 3
        if (count == 0) return false

        runCatching {
            Log.i(
                TAG,
                (
                    "built Cross3DGS init: total=$count (sparse=$sparseCount laser=$laserCount mvs=$mvsCount " +
                        "culledNearCam=$culledNearCam clearance=%.3f) alpha=(sp=%.2f las=%.2f mvs=%.2f) " +
                        "laserScale=%.4f masked=${maskViews.isNotEmpty()}"
                    ).format(minCamClearance, options.sparseInitAlpha, options.laserInitAlpha, options.mvsInitAlpha, laserScale),
            )
        }

        out.parentFile?.mkdirs()
        val header = "ply\nformat binary_little_endian 1.0\n" +
            "element vertex $count\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float scale_0\nproperty float scale_1\nproperty float scale_2\n" +
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n" +
            "property float opacity\n" +
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n" +
            "end_header\n"
        FileOutputStream(out).use { os ->
            os.write(header.toByteArray(Charsets.US_ASCII))
            val chunk = ByteBuffer.allocate(minOf(count, 4096) * 14 * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until count) {
                if (chunk.remaining() < 14 * 4) {
                    os.write(chunk.array(), 0, chunk.position())
                    chunk.clear()
                }
                val b = i * 3
                val ls = logScales[i]
                chunk.putFloat(pts[b]); chunk.putFloat(pts[b + 1]); chunk.putFloat(pts[b + 2])
                chunk.putFloat(ls); chunk.putFloat(ls); chunk.putFloat(ls)
                chunk.putFloat(1f); chunk.putFloat(0f); chunk.putFloat(0f); chunk.putFloat(0f)
                chunk.putFloat(opacities[i])
                chunk.putFloat(shDc[b]); chunk.putFloat(shDc[b + 1]); chunk.putFloat(shDc[b + 2])
            }
            if (chunk.position() > 0) os.write(chunk.array(), 0, chunk.position())
        }
        return true
    }

    /** Pure-math helper (unit-testable): squared distance from `(wx,wy,wz)` to the nearest camera center. */
    internal fun nearestCamDistSq(wx: Double, wy: Double, wz: Double, camCentres: DoubleArray): Double {
        val n = camCentres.size / 3
        if (n <= 0) return Double.POSITIVE_INFINITY
        var best = Double.POSITIVE_INFINITY
        for (i in 0 until n) {
            val dx = wx - camCentres[i * 3]
            val dy = wy - camCentres[i * 3 + 1]
            val dz = wz - camCentres[i * 3 + 2]
            val d2 = dx * dx + dy * dy + dz * dz
            if (d2 < best) best = d2
        }
        return best
    }

    /** Pure-math helper (unit-testable): computes near-camera floater rejection clearance in COLMAP units. */
    internal fun computeNearCamClearance(
        cloud: LaserMvsFusion.DenseCloud?,
        camCentres: DoubleArray,
        invScale: Double,
        options: Options,
    ): Double {
        val hardMin = options.minCamClearanceM * invScale
        if (cloud == null || cloud.count < 32 || camCentres.size < 3) return hardMin
        val step = max(1, cloud.count / 2048)
        val dists = ArrayList<Double>(2048)
        var i = 0
        while (i < cloud.count) {
            val x = cloud.xyzNxyz[i * 6].toDouble()
            val y = cloud.xyzNxyz[i * 6 + 1].toDouble()
            val z = cloud.xyzNxyz[i * 6 + 2].toDouble()
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                dists.add(sqrt(nearestCamDistSq(x, y, z, camCentres)))
            }
            i += step
        }
        if (dists.size < 16) return hardMin
        dists.sort()
        val med = dists[dists.size / 2]
        val adaptive = (med * options.minCamMedianFrac).coerceAtMost(options.maxCamClearanceM * invScale)
        return max(hardMin, adaptive)
    }

    internal fun logit(alpha: Float): Float {
        val a = alpha.coerceIn(1e-3f, 1f - 1e-3f)
        return ln(a / (1f - a))
    }

    /**
     * Adaptive 3D voxel-neighborhood density filter (SOR) for raw dense MVS clouds.
     *
     * PatchMatch MVS on dim/grainy or transparent-object scans can emit thousands of isolated
     * mid-air confetti points around the object. Real reconstructed surfaces have ~50-100x higher
     * 3x3x3-voxel neighborhood density than isolated air confetti; dropping points below 6% of the
     * median local density strips MVS confetti before Cross3DGS initialization AND keeps the
     * EGSplat geometric scaffold clean so empty air stays empty.
     */
    internal fun filterDenseOutliers(cloud: LaserMvsFusion.DenseCloud): LaserMvsFusion.DenseCloud {
        val n = cloud.count
        if (n < 1_000) return cloud
        val span = LaserMvsFusion.robustSpanMetres(cloud, emptyList())
        if (!span.isFinite() || span <= 1e-4) return cloud
        val cell = (span / 25.0).coerceIn(0.006, 0.04)
        val invCell = 1.0 / cell

        fun packKey(ix: Int, iy: Int, iz: Int): Long =
            ((ix.toLong() and 0x1FFFFFL) shl 42) or
                ((iy.toLong() and 0x1FFFFFL) shl 21) or
                (iz.toLong() and 0x1FFFFFL)

        val grid = HashMap<Long, Int>(min(n, 65_536))
        val cxs = IntArray(n)
        val cys = IntArray(n)
        val czs = IntArray(n)
        for (i in 0 until n) {
            val x = cloud.xyzNxyz[i * 6]
            val y = cloud.xyzNxyz[i * 6 + 1]
            val z = cloud.xyzNxyz[i * 6 + 2]
            if (!x.isFinite() || !y.isFinite() || !z.isFinite()) {
                cxs[i] = Int.MIN_VALUE
                continue
            }
            val ix = kotlin.math.floor(x * invCell).toInt()
            val iy = kotlin.math.floor(y * invCell).toInt()
            val iz = kotlin.math.floor(z * invCell).toInt()
            cxs[i] = ix; cys[i] = iy; czs[i] = iz
            val key = packKey(ix, iy, iz)
            grid[key] = (grid[key] ?: 0) + 1
        }

        val nbrCounts = IntArray(n)
        val sampleStep = max(1, n / 4096)
        val sample = IntArray((n + sampleStep - 1) / sampleStep)
        var sIdx = 0
        for (i in 0 until n) {
            val ix = cxs[i]
            if (ix == Int.MIN_VALUE) continue
            val iy = cys[i]
            val iz = czs[i]
            var tot = 0
            for (dx in -1..1) {
                for (dy in -1..1) {
                    for (dz in -1..1) {
                        tot += grid[packKey(ix + dx, iy + dy, iz + dz)] ?: 0
                    }
                }
            }
            nbrCounts[i] = tot
            if (i % sampleStep == 0 && sIdx < sample.size) {
                sample[sIdx++] = tot
            }
        }
        if (sIdx < 16) return cloud
        sample.sort(0, sIdx)
        val med = sample[sIdx / 2]
        val thresh = max(8, (0.06 * med).roundToInt())

        var kept = 0
        for (i in 0 until n) {
            if (nbrCounts[i] >= thresh) kept++
        }
        // Safety rail: never discard more than two thirds of a legitimately sparse cloud.
        if (kept >= n || kept < max(200, n / 3)) return cloud

        val outXyz = FloatArray(kept * 6)
        val outRgb = ByteArray(kept * 3)
        var dst = 0
        for (i in 0 until n) {
            if (nbrCounts[i] < thresh) continue
            System.arraycopy(cloud.xyzNxyz, i * 6, outXyz, dst * 6, 6)
            outRgb[dst * 3] = cloud.rgb[i * 3]
            outRgb[dst * 3 + 1] = cloud.rgb[i * 3 + 1]
            outRgb[dst * 3 + 2] = cloud.rgb[i * 3 + 2]
            dst++
        }
        runCatching {
            Log.i(
                TAG,
                String.format(
                    java.util.Locale.US,
                    "dense SOR kept %d/%d (%.1f%%, cell=%.1fmm, med=%d, thresh=%d)",
                    kept, n, kept * 100.0 / n, cell * 1000.0, med, thresh,
                ),
            )
        }
        return LaserMvsFusion.DenseCloud(outXyz, outRgb, kept, cloud.hasNormals)
    }
}
