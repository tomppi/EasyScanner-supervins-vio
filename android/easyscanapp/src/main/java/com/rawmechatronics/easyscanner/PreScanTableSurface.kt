package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 3D table/ground plane + local 15 mm 2D heightmap captured during the pre-scan laser sweep
 * (when marking the 3D Scan Box before placing the movable object).
 *
 * Serves two roles without ever dropping raw recorded scan points:
 * 1. **Live Object-Aware Laser AF** — supplies the world-space table normal `(nx, ny, nz)` and
 *    offset `d` for per-frame re-anchored foreground isolation (`h_local >= 4.5 mm` inside the
 *    3D Scan Box), canceling ±4–6 mm live VIO vertical Z drift.
 * 2. **Non-Destructive Clean Object-Only Table Subtraction** — persisted to `pre_scan_table.json`
 *    alongside `scan_box.json` so both on-phone export and the PC CUDA worker can generate a clean
 *    table-removed `object-only.ply` / `object-mesh.ply` via 2-stage footprint-preserving height
 *    subtraction (capturing real table bow down to ~0.38 mm MAD while keeping bottom contact edges).
 */
class PreScanTableSurface(
    val nx: Double,
    val ny: Double,
    val nz: Double,
    val d: Double,
    val cellSizeM: Double = DEFAULT_CELL_SIZE_M,
    /** Packed `(gx, gy) -> median residual height (metres)` above the fitted flat plane. */
    val cells: Map<Long, Float> = emptyMap(),
    val tableMadMm: Double = 0.0,
    val pointCount: Int = 0,
    val fromPreScanSweep: Boolean = true,
) {
    /** Signed perpendicular height above the global fitted table plane in metres (`+` = above table). */
    fun planeHeightMeters(wx: Double, wy: Double, wz: Double): Double =
        nx * wx + ny * wy + nz * wz + d

    /**
     * Signed height above the local 2D table surface in metres, subtracting the bowed table's local
     * residual heightmap `z_table(x, y)` (falling back to 8-neighbor average at cell edges, then 0).
     */
    fun localHeightMeters(wx: Double, wy: Double, wz: Double): Double {
        val hPlane = planeHeightMeters(wx, wy, wz)
        if (cells.isEmpty() || cellSizeM <= 1e-4) return hPlane
        val gx = floor(wx / cellSizeM).toInt()
        val gy = floor(wy / cellSizeM).toInt()
        val direct = cells[packCell(gx, gy)]
        if (direct != null) return hPlane - direct.toDouble()
        var sum = 0.0
        var n = 0
        for (dx in -1..1) {
            for (dy in -1..1) {
                if (dx == 0 && dy == 0) continue
                val nb = cells[packCell(gx + dx, gy + dy)]
                if (nb != null) {
                    sum += nb.toDouble()
                    n++
                }
            }
        }
        return if (n > 0) hPlane - (sum / n) else hPlane
    }

    /** Short HUD summary string (e.g. `"±0.4 mm"`). */
    fun qualityLabel(): String = String.format(Locale.US, "±%.1f mm", tableMadMm)

    fun toJson(): JSONObject = JSONObject().apply {
        put("schema", SCHEMA)
        put("units", "m")
        put("frame", "z_up")
        put("normal", JSONArray().apply { put(nx); put(ny); put(nz) })
        put("d", d)
        put("cell_size_m", cellSizeM)
        put("table_mad_mm", tableMadMm)
        put("point_count", pointCount)
        put("from_pre_scan_sweep", fromPreScanSweep)
        val cellArr = JSONArray()
        for ((key, hM) in cells) {
            val gx = unpackCellX(key)
            val gy = unpackCellY(key)
            cellArr.put(JSONArray().apply {
                put(gx)
                put(gy)
                put(hM.toDouble() * 1000.0) // residual height in mm for compact precision
            })
        }
        put("cells", cellArr)
    }

    fun saveToFile(dst: File): Boolean {
        val parent = dst.parentFile ?: return false
        if (!parent.isDirectory) return false
        val json = toJson().toString(2)
        val tmp = File(parent, ".${dst.name}.tmp")
        return runCatching {
            tmp.writeText(json)
            if (!tmp.renameTo(dst)) {
                dst.writeText(json)
                tmp.delete()
            }
            true
        }.getOrElse {
            tmp.delete()
            false
        }
    }

    /**
     * Result of 2-stage footprint-preserving table subtraction.
     * [keepMask] has length [totalPoints]; true = belongs to the isolated scanned object.
     */
    data class IsolationResult(
        val keepMask: BooleanArray,
        val totalPoints: Int,
        val keptPoints: Int,
        val removedTablePoints: Int,
        val footprintCells: Int,
    )

    /**
     * **2-Stage Footprint-Preserving Object Isolation** (non-destructive mask):
     * 1. Seeds the object's XY footprint on a 3 mm grid strictly from definite foreground points
     *    (`h_local >= seedMinHM`, well above wooden table bow & noise) with `>= minSeedPtsPerCell`
     *    hits per cell, then dilates by 1 cell (±3 mm) to include contact seams.
     * 2. Keeps points inside that dilated object footprint down to `inFootprintMinHM` (`0.8 mm`),
     *    and keeps points outside the footprint only if `h_local >= outFootprintMinHM` (`7.0 mm`),
     *    optionally scoped to the padded 3D Scan Box [anchor].
     */
    fun computeObjectOnlyMask(
        worldXyzM: FloatArray,
        count: Int,
        anchor: TargetTracker3D.Anchor? = null,
        inFootprintMinHM: Double = DEFAULT_IN_FOOTPRINT_MIN_H_M,
        outFootprintMinHM: Double = DEFAULT_OUT_FOOTPRINT_MIN_H_M,
        seedMinHM: Double = DEFAULT_SEED_MIN_H_M,
        fpCellM: Double = DEFAULT_FOOTPRINT_CELL_M,
        minSeedPtsPerCell: Int = DEFAULT_MIN_SEED_PTS_PER_CELL,
        boxPadXyM: Double = DEFAULT_BOX_PAD_XY_M,
        boxPadZM: Double = DEFAULT_BOX_PAD_Z_M,
    ): IsolationResult {
        val n = min(count, worldXyzM.size / 3).coerceAtLeast(0)
        val keep = BooleanArray(n)
        if (n == 0) return IsolationResult(keep, 0, 0, 0, 0)

        val hLocal = DoubleArray(n)
        val inBox = BooleanArray(n)
        val cYaw = if (anchor != null && anchor.yawRad != 0.0) cos(anchor.yawRad) else 1.0
        val sYaw = if (anchor != null && anchor.yawRad != 0.0) sin(anchor.yawRad) else 0.0
        val hxLim = if (anchor != null) anchor.halfX + boxPadXyM else Double.POSITIVE_INFINITY
        val hyLim = if (anchor != null) anchor.halfY + boxPadXyM else Double.POSITIVE_INFINITY
        val hzLim = if (anchor != null) anchor.halfZ + boxPadZM else Double.POSITIVE_INFINITY

        val cellCounts = HashMap<Long, Int>(4096)
        for (i in 0 until n) {
            val wx = worldXyzM[i * 3].toDouble()
            val wy = worldXyzM[i * 3 + 1].toDouble()
            val wz = worldXyzM[i * 3 + 2].toDouble()
            if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) {
                hLocal[i] = Double.NEGATIVE_INFINITY
                continue
            }
            val inside = if (anchor == null) {
                true
            } else {
                val dz = wz - anchor.wz
                if (abs(dz) > hzLim) {
                    false
                } else {
                    val dx = wx - anchor.wx
                    val dy = wy - anchor.wy
                    val lx = cYaw * dx + sYaw * dy
                    val ly = -sYaw * dx + cYaw * dy
                    abs(lx) <= hxLim && abs(ly) <= hyLim
                }
            }
            inBox[i] = inside
            val h = localHeightMeters(wx, wy, wz)
            hLocal[i] = h
            if (inside && h >= seedMinHM) {
                val gx = floor(wx / fpCellM).toInt()
                val gy = floor(wy / fpCellM).toInt()
                val k = packCell(gx, gy)
                cellCounts[k] = (cellCounts[k] ?: 0) + 1
            }
        }

        // Adapt min seed density smoothly for sparser clouds while holding 8 pts/cell on dense scans.
        val effMinSeed = min(minSeedPtsPerCell, max(2, n / 15000))
        val footprint = HashSet<Long>(cellCounts.size * 4 + 16)
        for ((k, c) in cellCounts) {
            if (c >= effMinSeed) {
                val gx = unpackCellX(k)
                val gy = unpackCellY(k)
                for (dx in -1..1) {
                    for (dy in -1..1) {
                        footprint.add(packCell(gx + dx, gy + dy))
                    }
                }
            }
        }

        var kept = 0
        val keptCellPts = HashMap<Long, Int>(footprint.size + 16)
        for (i in 0 until n) {
            if (!inBox[i]) continue
            val h = hLocal[i]
            if (!h.isFinite()) continue
            val wx = worldXyzM[i * 3].toDouble()
            val wy = worldXyzM[i * 3 + 1].toDouble()
            val k = packCell(floor(wx / fpCellM).toInt(), floor(wy / fpCellM).toInt())
            val inFp = footprint.contains(k)
            val pass = if (inFp) h >= inFootprintMinHM else h >= outFootprintMinHM
            if (pass) {
                keep[i] = true
                kept++
                keptCellPts[k] = (keptCellPts[k] ?: 0) + 1
            }
        }

        // Drop tiny disconnected far-edge islands (< 3% of kept points) while preserving multi-part objects.
        if (kept >= 200 && keptCellPts.size > 1) {
            val allCells = HashSet<Long>(footprint.size + keptCellPts.size)
            allCells.addAll(footprint)
            allCells.addAll(keptCellPts.keys)
            val visited = HashSet<Long>(allCells.size)
            val comps = ArrayList<Pair<Int, List<Long>>>()
            val queue = ArrayDeque<Long>()
            for (seed in allCells) {
                if (!visited.add(seed)) continue
                queue.addLast(seed)
                val compCells = ArrayList<Long>()
                var compPts = 0
                while (queue.isNotEmpty()) {
                    val cur = queue.removeFirst()
                    compCells.add(cur)
                    compPts += keptCellPts[cur] ?: 0
                    val gx = unpackCellX(cur)
                    val gy = unpackCellY(cur)
                    for (dx in -2..2) {
                        for (dy in -2..2) {
                            if (dx == 0 && dy == 0) continue
                            val nb = packCell(gx + dx, gy + dy)
                            if (allCells.contains(nb) && visited.add(nb)) {
                                queue.addLast(nb)
                            }
                        }
                    }
                }
                if (compPts > 0) comps.add(compPts to compCells)
            }
            if (comps.size > 1) {
                comps.sortByDescending { it.first }
                val minCompPts = max(150, (kept * 0.03).toInt())
                val keptCells = HashSet<Long>()
                for (ci in comps.indices) {
                    if (ci == 0 || comps[ci].first >= minCompPts) {
                        keptCells.addAll(comps[ci].second)
                    }
                }
                kept = 0
                for (i in 0 until n) {
                    if (!keep[i]) continue
                    val wx = worldXyzM[i * 3].toDouble()
                    val wy = worldXyzM[i * 3 + 1].toDouble()
                    val k = packCell(floor(wx / fpCellM).toInt(), floor(wy / fpCellM).toInt())
                    if (keptCells.contains(k)) {
                        kept++
                    } else {
                        keep[i] = false
                    }
                }
                footprint.retainAll(keptCells)
            }
        }
        return IsolationResult(
            keepMask = keep,
            totalPoints = n,
            keptPoints = kept,
            removedTablePoints = n - kept,
            footprintCells = footprint.size,
        )
    }

    companion object {
        const val FILE_NAME = "pre_scan_table.json"
        const val SCHEMA = "easyscanner.pre_scan_table.v1"
        const val DEFAULT_CELL_SIZE_M = 0.015
        const val DEFAULT_IN_FOOTPRINT_MIN_H_M = 0.0008
        const val DEFAULT_OUT_FOOTPRINT_MIN_H_M = 0.0070
        const val DEFAULT_SEED_MIN_H_M = 0.0070
        const val DEFAULT_FOOTPRINT_CELL_M = 0.003
        const val DEFAULT_MIN_SEED_PTS_PER_CELL = 8
        const val DEFAULT_BOX_PAD_XY_M = 0.025
        const val DEFAULT_BOX_PAD_Z_M = 0.030

        private const val MIN_FIT_POINTS = 24
        private const val MIN_INLIERS = 18
        private const val RANSAC_ITERS = 160
        private const val RANSAC_THRESH_M = 0.0040
        private const val MIN_HORIZONTAL_NZ = 0.80
        private const val MAX_TABLE_MAD_MM = 6.0
        private const val CELL_INLIER_BAND_M = 0.0080
        private const val CELL_MIN_POINTS = 2

        internal fun packCell(gx: Int, gy: Int): Long =
            (gx.toLong() shl 32) or (gy.toLong() and 0xFFFFFFFFL)

        internal fun unpackCellX(key: Long): Int = (key shr 32).toInt()

        internal fun unpackCellY(key: Long): Int = key.toInt()

        /**
         * Fits a near-horizontal world table plane `(nx, ny, nz, d)` (`nz >= 0.80`) plus a
         * 15 mm 2D local residual heightmap from world-space laser points (`+Z` up, metres).
         *
         * Handles both empty-table sweeps and sweeps that partially touch a 3D object by anchoring
         * RANSAC candidates on the lower ground slice (`z <= p35(z) + 15 mm`).
         */
        fun fitFromWorldPoints(
            xs: DoubleArray,
            ys: DoubleArray,
            zs: DoubleArray,
            count: Int,
            cellSizeM: Double = DEFAULT_CELL_SIZE_M,
            fromPreScanSweep: Boolean = true,
        ): PreScanTableSurface? {
            val n = min(count, min(xs.size, min(ys.size, zs.size)))
            if (n < MIN_FIT_POINTS) return null

            // Select lower ground-slice candidates so partial object hits never skew table fit.
            val zSorted = DoubleArray(n) { zs[it] }
            zSorted.sort()
            val zP35 = zSorted[((n - 1) * 0.35).toInt().coerceIn(0, n - 1)]
            val candIdx = IntArray(n)
            var candN = 0
            for (i in 0 until n) {
                if (xs[i].isFinite() && ys[i].isFinite() && zs[i].isFinite() && zs[i] <= zP35 + 0.015) {
                    candIdx[candN++] = i
                }
            }
            if (candN < MIN_INLIERS) {
                candN = 0
                for (i in 0 until n) {
                    if (xs[i].isFinite() && ys[i].isFinite() && zs[i].isFinite()) candIdx[candN++] = i
                }
            }
            if (candN < MIN_INLIERS) return null

            // Deterministic RANSAC for dominant near-horizontal plane.
            var rng = 0x517CC1B727220A95UL.toLong() xor (candN.toLong() shl 13)
            fun nextInt(bound: Int): Int {
                rng = rng * 6364136223846793005L + 1442695040888963407L
                return ((rng ushr 17) % bound).toInt()
            }

            var bestCount = 0
            var bestNx = 0.0
            var bestNy = 0.0
            var bestNz = 1.0
            var bestD = 0.0
            for (iter in 0 until RANSAC_ITERS) {
                val i0 = candIdx[nextInt(candN)]
                val i1 = candIdx[nextInt(candN)]
                val i2 = candIdx[nextInt(candN)]
                if (i0 == i1 || i1 == i2 || i0 == i2) continue
                val ax = xs[i1] - xs[i0]
                val ay = ys[i1] - ys[i0]
                val az = zs[i1] - zs[i0]
                val bx = xs[i2] - xs[i0]
                val by = ys[i2] - ys[i0]
                val bz = zs[i2] - zs[i0]
                var nx = ay * bz - az * by
                var ny = az * bx - ax * bz
                var nz = ax * by - ay * bx
                val len = sqrt(nx * nx + ny * ny + nz * nz)
                if (len < 1e-6) continue
                nx /= len; ny /= len; nz /= len
                if (nz < 0.0) {
                    nx = -nx; ny = -ny; nz = -nz
                }
                if (nz < MIN_HORIZONTAL_NZ) continue
                val d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0])
                var inl = 0
                for (k in 0 until candN) {
                    val idx = candIdx[k]
                    val dist = abs(nx * xs[idx] + ny * ys[idx] + nz * zs[idx] + d)
                    if (dist <= RANSAC_THRESH_M) inl++
                }
                if (inl > bestCount) {
                    bestCount = inl
                    bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
                }
            }
            if (bestCount < MIN_INLIERS) return null

            // Refine plane with exact 3x3 covariance smallest eigenvector (Jacobi SVD).
            val inlIdx = IntArray(candN)
            var inlN = 0
            for (k in 0 until candN) {
                val idx = candIdx[k]
                if (abs(bestNx * xs[idx] + bestNy * ys[idx] + bestNz * zs[idx] + bestD) <= RANSAC_THRESH_M) {
                    inlIdx[inlN++] = idx
                }
            }
            if (inlN < MIN_INLIERS) return null

            val refined = refinePlaneJacobi(xs, ys, zs, inlIdx, inlN, enforcePositiveZ = true)
                ?: doubleArrayOf(bestNx, bestNy, bestNz, bestD)
            val rNx = refined[0]
            val rNy = refined[1]
            val rNz = refined[2]
            val rD = refined[3]
            if (!rNx.isFinite() || !rNy.isFinite() || !rNz.isFinite() || !rD.isFinite() || rNz < MIN_HORIZONTAL_NZ) {
                return null
            }

            // Compute table MAD and populate 15 mm 2D residual heightmap over all near-plane points.
            val absRes = DoubleArray(n)
            var absResN = 0
            val cellBuckets = HashMap<Long, MutableList<Float>>(256)
            for (i in 0 until n) {
                if (!xs[i].isFinite() || !ys[i].isFinite() || !zs[i].isFinite()) continue
                val h = rNx * xs[i] + rNy * ys[i] + rNz * zs[i] + rD
                if (abs(h) <= CELL_INLIER_BAND_M) {
                    absRes[absResN++] = abs(h)
                    val gx = floor(xs[i] / cellSizeM).toInt()
                    val gy = floor(ys[i] / cellSizeM).toInt()
                    val key = packCell(gx, gy)
                    cellBuckets.getOrPut(key) { ArrayList(8) }.add(h.toFloat())
                }
            }
            if (absResN < MIN_INLIERS) return null
            absRes.sort(0, absResN)
            val tableMadMm = absRes[absResN / 2] * 1000.0
            if (tableMadMm > MAX_TABLE_MAD_MM) return null

            val cells = HashMap<Long, Float>(cellBuckets.size)
            for ((k, list) in cellBuckets) {
                if (list.size >= CELL_MIN_POINTS) {
                    list.sort()
                    val med = list[list.size / 2].coerceIn(-CELL_INLIER_BAND_M.toFloat(), CELL_INLIER_BAND_M.toFloat())
                    cells[k] = med
                }
            }

            return PreScanTableSurface(
                nx = rNx,
                ny = rNy,
                nz = rNz,
                d = rD,
                cellSizeM = cellSizeM,
                cells = cells,
                tableMadMm = tableMadMm,
                pointCount = absResN,
                fromPreScanSweep = fromPreScanSweep,
            )
        }

        /**
         * Exact smallest eigenvector of the 3x3 centered covariance matrix via symmetric Jacobi
         * rotations. Returns `[nx, ny, nz, d]` with `||(nx,ny,nz)|| = 1` and `n·mu + d = 0`.
         */
        internal fun refinePlaneJacobi(
            xs: DoubleArray,
            ys: DoubleArray,
            zs: DoubleArray,
            indices: IntArray,
            count: Int,
            enforcePositiveZ: Boolean = false,
        ): DoubleArray? {
            if (count < 3) return null
            var mx = 0.0; var my = 0.0; var mz = 0.0
            for (k in 0 until count) {
                val i = indices[k]
                mx += xs[i]; my += ys[i]; mz += zs[i]
            }
            mx /= count; my /= count; mz /= count

            var cxx = 0.0; var cxy = 0.0; var cxz = 0.0
            var cyy = 0.0; var cyz = 0.0; var czz = 0.0
            for (k in 0 until count) {
                val i = indices[k]
                val dx = xs[i] - mx
                val dy = ys[i] - my
                val dz = zs[i] - mz
                cxx += dx * dx; cxy += dx * dy; cxz += dx * dz
                cyy += dy * dy; cyz += dy * dz; czz += dz * dz
            }

            val a = arrayOf(
                doubleArrayOf(cxx, cxy, cxz),
                doubleArrayOf(cxy, cyy, cyz),
                doubleArrayOf(cxz, cyz, czz),
            )
            val v = arrayOf(
                doubleArrayOf(1.0, 0.0, 0.0),
                doubleArrayOf(0.0, 1.0, 0.0),
                doubleArrayOf(0.0, 0.0, 1.0),
            )

            for (sweep in 0 until 15) {
                var p = 0; var q = 1
                var maxOff = abs(a[0][1])
                if (abs(a[0][2]) > maxOff) { maxOff = abs(a[0][2]); p = 0; q = 2 }
                if (abs(a[1][2]) > maxOff) { maxOff = abs(a[1][2]); p = 1; q = 2 }
                if (maxOff < 1e-15) break
                val app = a[p][p]
                val aqq = a[q][q]
                val apq = a[p][q]
                val tau = (aqq - app) / (2.0 * apq)
                val t = if (tau >= 0.0) {
                    1.0 / (tau + sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt(1.0 + tau * tau))
                }
                val c = 1.0 / sqrt(1.0 + t * t)
                val s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                val r = 3 - p - q
                val arp = a[r][p]
                val arq = a[r][q]
                a[r][p] = c * arp - s * arq
                a[p][r] = a[r][p]
                a[r][q] = s * arp + c * arq
                a[q][r] = a[r][q]
                for (row in 0 until 3) {
                    val vrp = v[row][p]
                    val vrq = v[row][q]
                    v[row][p] = c * vrp - s * vrq
                    v[row][q] = s * vrp + c * vrq
                }
            }

            var minCol = 0
            if (a[1][1] < a[minCol][minCol]) minCol = 1
            if (a[2][2] < a[minCol][minCol]) minCol = 2

            var nx = v[0][minCol]
            var ny = v[1][minCol]
            var nz = v[2][minCol]
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            if (!len.isFinite() || len < 1e-9) return null
            nx /= len; ny /= len; nz /= len
            if (enforcePositiveZ && nz < 0.0) {
                nx = -nx; ny = -ny; nz = -nz
            }
            val d = -(nx * mx + ny * my + nz * mz)
            return doubleArrayOf(nx, ny, nz, d)
        }

        fun fromJson(j: JSONObject): PreScanTableSurface? {
            val nArr = j.optJSONArray("normal") ?: return null
            if (nArr.length() < 3) return null
            var nx = nArr.optDouble(0, Double.NaN)
            var ny = nArr.optDouble(1, Double.NaN)
            var nz = nArr.optDouble(2, Double.NaN)
            val d = j.optDouble("d", Double.NaN)
            val cellSizeM = j.optDouble("cell_size_m", DEFAULT_CELL_SIZE_M)
            if (!nx.isFinite() || !ny.isFinite() || !nz.isFinite() || !d.isFinite() || cellSizeM <= 1e-4) {
                return null
            }
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            if (len < 0.5) return null
            nx /= len; ny /= len; nz /= len
            val cells = HashMap<Long, Float>()
            val cArr = j.optJSONArray("cells")
            if (cArr != null) {
                for (i in 0 until cArr.length()) {
                    val item = cArr.optJSONArray(i) ?: continue
                    if (item.length() < 3) continue
                    val gx = item.optInt(0, Int.MIN_VALUE)
                    val gy = item.optInt(1, Int.MIN_VALUE)
                    val hMm = item.optDouble(2, Double.NaN)
                    if (gx != Int.MIN_VALUE && gy != Int.MIN_VALUE && hMm.isFinite()) {
                        cells[packCell(gx, gy)] = (hMm * 0.001).toFloat()
                    }
                }
            }
            return PreScanTableSurface(
                nx = nx,
                ny = ny,
                nz = nz,
                d = d,
                cellSizeM = cellSizeM,
                cells = cells,
                tableMadMm = j.optDouble("table_mad_mm", 0.0),
                pointCount = j.optInt("point_count", 0),
                fromPreScanSweep = j.optBoolean("from_pre_scan_sweep", true),
            )
        }

        fun loadFromFile(file: File): PreScanTableSurface? {
            if (!file.isFile || file.length() < 16L) return null
            return runCatching { fromJson(JSONObject(file.readText())) }.getOrNull()
        }
    }
}
