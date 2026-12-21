package com.rawmechatronics.easyscanner

import java.util.Arrays
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Post-BA multi-view 3D ray-space reflection cleaner for posed laser clouds.
 *
 * After Global BA + Cross-Sweep Laser P2Pl aligns all sweeps to sub-millimetre precision, real
 * opaque geometry occupies consistent thin surfaces across many viewpoints, whereas glossy mirror
 * reflections (e.g. below a shiny tabletop) and corner specular whiskers violate 3D visibility:
 *
 *  1. **Dual-ray exit-then-reenter occlusion check** (`Camera -> P` and `LaserEmitter -> P`):
 *     Marches from `P` back toward the camera/emitter in a `2.5 mm` hole-bridged solid-surface
 *     voxel grid. Once the ray exits `P`'s own surface into empty air (`>= 2` consecutive non-solid
 *     steps) and re-enters a separate opaque solid surface strictly in front of `P`, `P` is proven
 *     to sit behind an opaque wall/table (mirror ghost). Grazing rays on real flat tables/walls
 *     glide continuously along their own surface and never trigger self-occlusion.
 *  2. **Voxel ghost-ratio purge**: strips remaining crease stragglers inside voxels already
 *     dominated (`>= 50%`) by behind-opaque-surface reflection hits.
 *  3. **Multi-view free-space carving**: casts up to `100k` confirmed unblocked solid-surface rays
 *     and removes low-support specular whiskers floating in empty air carved by `>= 4` rays
 *     (`carve >= 2 * sweeps`).
 *  4. **Isolated 1-sweep speck cleanup**: drops tiny detached single-sweep specks (`< 5` pts).
 *
 * Includes a conservative safety fuse (`kept >= 50%`) so sparse or single-pass scans never lose
 * real geometry.
 */
object LaserReflectionCleaner {

    data class CleanResult(
        val applied: Boolean,
        val keptCount: Int,
        val droppedCount: Int,
        val totalCount: Int,
        val behindOpaqueCount: Int,
        val ghostVoxelCount: Int,
        val carvedAirCount: Int,
        val isolatedSpeckCount: Int,
        val elapsedMs: Double,
        val bypassReason: String = "",
    ) {
        fun summary(): String = if (applied) {
            "Reflection clean: kept %d/%d (-%d: occ=%d ghost=%d air=%d speck=%d, %.2fs)".format(
                Locale.US,
                keptCount, totalCount, droppedCount,
                behindOpaqueCount, ghostVoxelCount, carvedAirCount, isolatedSpeckCount,
                elapsedMs / 1000.0,
            )
        } else {
            "Reflection clean: skipped ($bypassReason)"
        }
    }

    /**
     * Infers the camera-frame laser emitter origin point `L_cam = n * d` (metres) closest to the
     * camera optical center on the rigid laser plane `n · X = d`, directly from sampled camera-frame
     * laser points. Returns `null` if points are insufficient or non-planar (planar RMS > 4 mm).
     */
    private val nativeSuperVinsReady: Boolean by lazy {
        runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
    }

    fun inferLaserEmitterCamMeters(
        framesPointsCamM: List<FloatArray>,
    ): FloatArray? {
        if (framesPointsCamM.isEmpty()) return null
        if (nativeSuperVinsReady && framesPointsCamM.size >= 8) {
            val nativeEmitter = runCatching {
                val nF = framesPointsCamM.size
                val offsets = IntArray(nF)
                val counts = IntArray(nF)
                var totalFloats = 0
                for (i in 0 until nF) {
                    offsets[i] = totalFloats
                    val c = framesPointsCamM[i].size / 3
                    counts[i] = c
                    totalFloats += c * 3
                }
                if (totalFloats >= 90) {
                    val packed = FloatArray(totalFloats)
                    for (i in 0 until nF) {
                        val len = counts[i] * 3
                        if (len > 0) System.arraycopy(framesPointsCamM[i], 0, packed, offsets[i], len)
                    }
                    true to NativeLib.nativeInferLaserEmitterCamMeters(packed, offsets, counts, nF)
                } else null
            }.getOrNull()
            if (nativeEmitter != null) return nativeEmitter.second
        }
        val sample = ArrayList<Double>(1500)
        val totalFrames = framesPointsCamM.size
        if (totalFrames == 0) return null
        val frameStep = max(1, totalFrames / 60)
        var fi = 0
        while (fi < totalFrames && sample.size < 1500) {
            val pts = framesPointsCamM[fi]
            val nPts = pts.size / 3
            if (nPts >= 8) {
                val pStep = max(1, nPts / 12)
                var pi = 0
                while (pi < nPts && sample.size < 1500) {
                    val x = pts[pi * 3].toDouble()
                    val y = pts[pi * 3 + 1].toDouble()
                    val z = pts[pi * 3 + 2].toDouble()
                    if (x.isFinite() && y.isFinite() && z.isFinite() && z in 0.06..1.8) {
                        sample.add(x); sample.add(y); sample.add(z)
                    }
                    pi += pStep
                }
            }
            fi += frameStep
        }
        val m = sample.size / 3
        if (m < 30) return null

        var mx = 0.0; var my = 0.0; var mz = 0.0
        for (i in 0 until m) {
            mx += sample[i * 3]; my += sample[i * 3 + 1]; mz += sample[i * 3 + 2]
        }
        mx /= m; my /= m; mz /= m

        // Symmetric 3x3 covariance matrix
        var c00 = 0.0; var c01 = 0.0; var c02 = 0.0
        var c11 = 0.0; var c12 = 0.0; var c22 = 0.0
        for (i in 0 until m) {
            val dx = sample[i * 3] - mx
            val dy = sample[i * 3 + 1] - my
            val dz = sample[i * 3 + 2] - mz
            c00 += dx * dx; c01 += dx * dy; c02 += dx * dz
            c11 += dy * dy; c12 += dy * dz; c22 += dz * dz
        }

        // Smallest eigenvector via 3x3 Jacobi diagonalization
        val a = arrayOf(
            doubleArrayOf(c00, c01, c02),
            doubleArrayOf(c01, c11, c12),
            doubleArrayOf(c02, c12, c22),
        )
        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (iter in 0 until 24) {
            var p = 0; var q = 1
            var maxOff = kotlin.math.abs(a[0][1])
            if (kotlin.math.abs(a[0][2]) > maxOff) { p = 0; q = 2; maxOff = kotlin.math.abs(a[0][2]) }
            if (kotlin.math.abs(a[1][2]) > maxOff) { p = 1; q = 2; maxOff = kotlin.math.abs(a[1][2]) }
            if (maxOff < 1e-12) break
            val app = a[p][p]; val aqq = a[q][q]; val apq = a[p][q]
            val tau = (aqq - app) / (2.0 * apq)
            val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0; a[q][p] = 0.0
            val r = 3 - p - q
            val arp = a[r][p]; val arq = a[r][q]
            a[r][p] = c * arp - s * arq; a[p][r] = a[r][p]
            a[r][q] = s * arp + c * arq; a[q][r] = a[r][q]
            for (k in 0 until 3) {
                val vkp = v[k][p]; val vkq = v[k][q]
                v[k][p] = c * vkp - s * vkq
                v[k][q] = s * vkp + c * vkq
            }
        }
        var minIdx = 0
        if (a[1][1] < a[minIdx][minIdx]) minIdx = 1
        if (a[2][2] < a[minIdx][minIdx]) minIdx = 2
        var nx = v[0][minIdx]; var ny = v[1][minIdx]; var nz = v[2][minIdx]
        val nLen = sqrt(nx * nx + ny * ny + nz * nz)
        if (!nLen.isFinite() || nLen < 1e-6) return null
        nx /= nLen; ny /= nLen; nz /= nLen
        var d = nx * mx + ny * my + nz * mz
        if (d < 0.0) {
            nx = -nx; ny = -ny; nz = -nz; d = -d
        }
        // Physical baseline sanity check: 15 mm .. 350 mm
        if (!d.isFinite() || d < 0.015 || d > 0.35) return null
        // Verify points lie tightly on that plane (RMS <= 4 mm)
        var sqSum = 0.0
        for (i in 0 until m) {
            val res = nx * sample[i * 3] + ny * sample[i * 3 + 1] + nz * sample[i * 3 + 2] - d
            sqSum += res * res
        }
        val rmsM = sqrt(sqSum / m)
        if (!rmsM.isFinite() || rmsM > 0.004) return null
        return floatArrayOf((nx * d).toFloat(), (ny * d).toFloat(), (nz * d).toFloat())
    }

    /**
     * Cleans [worldXyzM] and [worldCamM] **in-place** by compacting surviving points into indices
     * `0 until result.keptCount`. [frameIds] must be non-decreasing (chronological frame index per point).
     */
    fun cleanInPlace(
        worldXyzM: FloatArray,
        worldCamM: FloatArray,
        frameIds: IntArray,
        count: Int,
        worldEmitterM: FloatArray? = null,
        voxelMm: Float = 2.5f,
        sweepBucketFrames: Int = 10,
    ): CleanResult {
        val t0 = System.nanoTime()
        if (count < MIN_CLEAN_POINTS) {
            return CleanResult(false, count, 0, count, 0, 0, 0, 0, 0.0, "too_few_pts")
        }
        if (nativeSuperVinsReady) {
            val nativeRes = runCatching {
                val stats7 = IntArray(7)
                val reason1 = arrayOfNulls<String>(1)
                val applied = NativeLib.nativeCleanLaserReflections(
                    worldXyzM = worldXyzM,
                    worldCamM = worldCamM,
                    frameIds = frameIds,
                    count = count,
                    worldEmitterM = worldEmitterM,
                    voxelMm = voxelMm,
                    sweepBucketFrames = sweepBucketFrames,
                    outStats7 = stats7,
                    outReason1 = reason1,
                )
                val elapsedMs = (System.nanoTime() - t0) / 1e6
                CleanResult(
                    applied = applied,
                    keptCount = stats7[0],
                    droppedCount = stats7[1],
                    totalCount = stats7[2],
                    behindOpaqueCount = stats7[3],
                    ghostVoxelCount = stats7[4],
                    carvedAirCount = stats7[5],
                    isolatedSpeckCount = stats7[6],
                    elapsedMs = elapsedMs,
                    bypassReason = reason1[0].orEmpty(),
                )
            }.getOrNull()
            if (nativeRes != null) return nativeRes
        }
        val hasEmitter = worldEmitterM != null && worldEmitterM.size >= count * 3

        // Check distinct sweep buckets before allocating voxel grid (skip on tiny single-pass captures).
        val bucketDiv = max(1, sweepBucketFrames)
        var distinctBuckets = 0
        var prevBucket = Int.MIN_VALUE
        for (i in 0 until count) {
            val b = frameIds[i] / bucketDiv
            if (b != prevBucket) {
                distinctBuckets++
                prevBucket = b
            }
        }
        if (distinctBuckets < MIN_SWEEP_BUCKETS) {
            return CleanResult(false, count, 0, count, 0, 0, 0, 0, 0.0, "few_sweeps_$distinctBuckets")
        }

        // Robust [0.2%, 99.8%] bounding box (sampled <= 65,536 pts)
        val stride = max(1, count / 65536)
        val sCap = (count + stride - 1) / stride
        val sx = FloatArray(sCap); val sy = FloatArray(sCap); val sz = FloatArray(sCap)
        var sn = 0
        var idx = 0
        while (idx < count && sn < sCap) {
            val o = idx * 3
            val x = worldXyzM[o]; val y = worldXyzM[o + 1]; val z = worldXyzM[o + 2]
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                sx[sn] = x; sy[sn] = y; sz[sn] = z; sn++
            }
            idx += stride
        }
        if (sn < 64) {
            return CleanResult(false, count, 0, count, 0, 0, 0, 0, 0.0, "bad_bounds")
        }
        Arrays.sort(sx, 0, sn); Arrays.sort(sy, 0, sn); Arrays.sort(sz, 0, sn)
        val loI = (sn * 0.002f).toInt().coerceIn(0, sn - 1)
        val hiI = (sn * 0.998f).toInt().coerceIn(loI, sn - 1)
        val padM = 0.010f
        val minX = sx[loI] - padM; val maxX = sx[hiI] + padM
        val minY = sy[loI] - padM; val maxY = sy[hiI] + padM
        val minZ = sz[loI] - padM; val maxZ = sz[hiI] + padM
        val spanX = maxX - minX; val spanY = maxY - minY; val spanZ = maxZ - minZ
        if (!spanX.isFinite() || !spanY.isFinite() || !spanZ.isFinite() ||
            max(spanX, max(spanY, spanZ)) < 0.015f
        ) {
            return CleanResult(false, count, 0, count, 0, 0, 0, 0, 0.0, "tiny_span")
        }

        // Adapt voxel size if bounding box would exceed 8M cells (caps peak RAM <= ~45 MB).
        var voxM = (voxelMm * 0.001f).coerceIn(0.0015f, 0.010f)
        var gx = ceil(spanX / voxM).toInt() + 2
        var gy = ceil(spanY / voxM).toInt() + 2
        var gz = ceil(spanZ / voxM).toInt() + 2
        while (gx.toLong() * gy.toLong() * gz.toLong() > MAX_GRID_CELLS) {
            voxM *= 1.25f
            gx = ceil(spanX / voxM).toInt() + 2
            gy = ceil(spanY / voxM).toInt() + 2
            gz = ceil(spanZ / voxM).toInt() + 2
        }
        val invVox = 1.0f / voxM
        val nCells = gx * gy * gz
        val yzStride = gy * gz

        // Pass 1: bin all points into voxel grid + count distinct temporal sweeps per voxel.
        val flat = IntArray(count)
        val ptCnt = IntArray(nCells)
        val sweepCnt = ShortArray(nCells)
        val lastBucket = IntArray(nCells)
        for (i in 0 until count) {
            val o = i * 3
            val ix = floor((worldXyzM[o] - minX) * invVox).toInt()
            val iy = floor((worldXyzM[o + 1] - minY) * invVox).toInt()
            val iz = floor((worldXyzM[o + 2] - minZ) * invVox).toInt()
            if (ix < 0 || ix >= gx || iy < 0 || iy >= gy || iz < 0 || iz >= gz) {
                flat[i] = -1
                continue
            }
            val cell = ix * yzStride + iy * gz + iz
            flat[i] = cell
            ptCnt[cell]++
            val b = (frameIds[i] / bucketDiv) + 1
            if (lastBucket[cell] != b) {
                lastBucket[cell] = b
                val sc = sweepCnt[cell].toInt()
                if (sc < 32767) sweepCnt[cell] = (sc + 1).toShort()
            }
        }

        // Solid opaque surface mask + 1-pass 6-neighbor hole-bridge to seal diagonal 1-voxel gaps.
        val solid = ByteArray(nCells)
        var solidCells = 0
        for (c in 0 until nCells) {
            if ((sweepCnt[c].toInt() >= 4 && ptCnt[c] >= 12) || ptCnt[c] >= 28) {
                solid[c] = 1
                solidCells++
            }
        }
        if (solidCells < 20) {
            return CleanResult(false, count, 0, count, 0, 0, 0, 0, (System.nanoTime() - t0) / 1e6, "few_solid_$solidCells")
        }
        val closed = solid.copyOf()
        for (ix in 1 until gx - 1) {
            val xOff = ix * yzStride
            for (iy in 1 until gy - 1) {
                val xyOff = xOff + iy * gz
                for (iz in 1 until gz - 1) {
                    val c = xyOff + iz
                    if (closed[c] != 0.toByte()) continue
                    if ((solid[c - yzStride] != 0.toByte() && solid[c + yzStride] != 0.toByte()) ||
                        (solid[c - gz] != 0.toByte() && solid[c + gz] != 0.toByte()) ||
                        (solid[c - 1] != 0.toByte() && solid[c + 1] != 0.toByte())
                    ) {
                        closed[c] = 1
                    }
                }
            }
        }

        // Pass 2: Dual-ray exit-then-reenter opaque occlusion check (Camera -> P and LaserEmitter -> P).
        val stepM = max(0.0014f, voxM * 0.64f)
        val startM = max(0.0020f, voxM * 0.80f)
        val maxMarchM = 0.140f
        val endMarginM = 0.020f

        fun isRayBlocked(px: Float, py: Float, pz: Float, ox: Float, oy: Float, oz: Float): Boolean {
            val vx = ox - px; val vy = oy - py; val vz = oz - pz
            val dist = sqrt((vx * vx + vy * vy + vz * vz).toDouble()).toFloat()
            val limit = min(maxMarchM, dist - endMarginM)
            if (!dist.isFinite() || limit <= startM) return false
            val invD = 1.0f / dist
            val dx = vx * invD; val dy = vy * invD; val dz = vz * invD
            var airRun = 0
            var leftAir = false
            var d = startM
            while (d < limit) {
                val qx = floor((px + dx * d - minX) * invVox).toInt()
                val qy = floor((py + dy * d - minY) * invVox).toInt()
                val qz = floor((pz + dz * d - minZ) * invVox).toInt()
                val cIdx = if (qx in 0 until gx && qy in 0 until gy && qz in 0 until gz) {
                    qx * yzStride + qy * gz + qz
                } else {
                    -1
                }
                val isSol = cIdx >= 0 && closed[cIdx] != 0.toByte()
                // Only truly unoccupied, non-solid voxels count as empty air — prevents grazing
                // rays skimming along a sparse real wall from falsely triggering self-occlusion.
                val isEmptyAir = !isSol && (cIdx < 0 || ptCnt[cIdx] == 0)
                if (isEmptyAir) {
                    airRun++
                    if (airRun >= 2) leftAir = true
                } else if (isSol) {
                    if (leftAir) return true
                    airRun = 0
                }
                d += stepM
            }
            return false
        }

        val isBehind = BooleanArray(count)
        val killedB = IntArray(nCells)
        val ptCntB = IntArray(nCells)
        val sweepCntB = ShortArray(nCells)
        Arrays.fill(lastBucket, 0)
        var solidSurvivingCount = 0

        for (i in 0 until count) {
            val cell = flat[i]
            if (cell < 0) continue
            val o = i * 3
            val px = worldXyzM[o]; val py = worldXyzM[o + 1]; val pz = worldXyzM[o + 2]
            var blocked = isRayBlocked(px, py, pz, worldCamM[o], worldCamM[o + 1], worldCamM[o + 2])
            if (!blocked && hasEmitter) {
                blocked = isRayBlocked(px, py, pz, worldEmitterM[o], worldEmitterM[o + 1], worldEmitterM[o + 2])
            }
            if (blocked) {
                isBehind[i] = true
                killedB[cell]++
            } else {
                ptCntB[cell]++
                val b = (frameIds[i] / bucketDiv) + 1
                if (lastBucket[cell] != b) {
                    lastBucket[cell] = b
                    val sc = sweepCntB[cell].toInt()
                    if (sc < 32767) sweepCntB[cell] = (sc + 1).toShort()
                }
                if (solid[cell] != 0.toByte()) solidSurvivingCount++
            }
        }

        // Pass 3: Free-space carving from up to 100k confirmed unblocked solid-surface rays.
        val carveCnt = ShortArray(nCells)
        val carveStepM = voxM
        val carveStartM = max(0.0075f, voxM * 3.0f)
        val carveMaxM = 0.160f
        if (solidSurvivingCount >= 50) {
            val rayStride = max(1, solidSurvivingCount / 100_000)
            var seenSolid = 0
            for (i in 0 until count) {
                val cell = flat[i]
                if (cell < 0 || isBehind[i] || solid[cell] == 0.toByte()) continue
                if (seenSolid++ % rayStride != 0) continue
                val o = i * 3
                val px = worldXyzM[o]; val py = worldXyzM[o + 1]; val pz = worldXyzM[o + 2]
                val vx = worldCamM[o] - px; val vy = worldCamM[o + 1] - py; val vz = worldCamM[o + 2] - pz
                val dist = sqrt((vx * vx + vy * vy + vz * vz).toDouble()).toFloat()
                val limit = min(carveMaxM, dist - endMarginM)
                if (!dist.isFinite() || limit <= carveStartM) continue
                val invD = 1.0f / dist
                val dx = vx * invD; val dy = vy * invD; val dz = vz * invD
                var d = carveStartM
                var prevCell = -1
                while (d < limit) {
                    val qx = floor((px + dx * d - minX) * invVox).toInt()
                    val qy = floor((py + dy * d - minY) * invVox).toInt()
                    val qz = floor((pz + dz * d - minZ) * invVox).toInt()
                    if (qx in 0 until gx && qy in 0 until gy && qz in 0 until gz) {
                        val c = qx * yzStride + qy * gz + qz
                        if (c != prevCell) {
                            prevCell = c
                            val cv = carveCnt[c].toInt()
                            if (cv < 32767) carveCnt[c] = (cv + 1).toShort()
                        }
                    }
                    d += carveStepM
                }
            }
        }

        // Pass 4: Classify & safety-fuse check before compacting in place.
        val keep = BooleanArray(count)
        var keptCount = 0
        var nBehind = 0
        var nGhost = 0
        var nCarved = 0
        var nSpeck = 0
        for (i in 0 until count) {
            val cell = flat[i]
            if (cell < 0) continue
            val totC = max(1, ptCnt[cell])
            val ghostRatio = killedB[cell].toFloat() / totC.toFloat()
            val swB = sweepCntB[cell].toInt()
            val cntB = ptCntB[cell]
            val crv = carveCnt[cell].toInt()

            if (isBehind[i] && (ghostRatio >= 0.25f || swB <= 2)) {
                nBehind++
            } else if (ghostRatio >= 0.60f && swB <= 3) {
                nGhost++
            } else if (crv >= 5 && crv >= swB * 2 && cntB < 20) {
                nCarved++
            } else if (cntB < 5 && swB <= 1) {
                nSpeck++
            } else {
                keep[i] = true
                keptCount++
            }
        }

        val elapsedMs = (System.nanoTime() - t0) / 1e6
        if (keptCount < count / 2 || keptCount < MIN_CLEAN_POINTS) {
            return CleanResult(
                false, count, 0, count, nBehind, nGhost, nCarved, nSpeck, elapsedMs,
                "safety_fuse_${keptCount}/${count}",
            )
        }

        var w = 0
        for (i in 0 until count) {
            if (!keep[i]) continue
            if (w != i) {
                val src = i * 3
                val dst = w * 3
                worldXyzM[dst] = worldXyzM[src]
                worldXyzM[dst + 1] = worldXyzM[src + 1]
                worldXyzM[dst + 2] = worldXyzM[src + 2]
                worldCamM[dst] = worldCamM[src]
                worldCamM[dst + 1] = worldCamM[src + 1]
                worldCamM[dst + 2] = worldCamM[src + 2]
            }
            w++
        }
        return CleanResult(
            applied = true,
            keptCount = keptCount,
            droppedCount = count - keptCount,
            totalCount = count,
            behindOpaqueCount = nBehind,
            ghostVoxelCount = nGhost,
            carvedAirCount = nCarved,
            isolatedSpeckCount = nSpeck,
            elapsedMs = elapsedMs,
        )
    }

    private const val MIN_CLEAN_POINTS = 200
    private const val MIN_SWEEP_BUCKETS = 3
    private const val MAX_GRID_CELLS = 8_000_000L
}
