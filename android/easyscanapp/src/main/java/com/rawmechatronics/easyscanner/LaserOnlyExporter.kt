package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Exports a finished Laser-Only capture session directly into:
 * 1. A metric binary PLY point cloud (`laser-only.ply`, millimetres) in the session folder,
 * 2. A CloudView `.splat` preview in `filesDir/splats/laser-only-<id>.splat`, and
 * 3. A metric binary STL mesh (`filesDir/scans/laser-only-<id>.stl`) built via native
 *    Screened Poisson Surface Reconstruction with density trimming, ready for TrioSlicer's build plate.
 */
object LaserOnlyExporter {
    private const val TAG = "LaserOnlyExporter"

    data class Result(
        val plyFile: File,
        val stlFile: File?,
        val splatName: String?,
        val points: Int,
        val frames: Int,
        val triangles: Int,
        val voxelMm: Float,
        val poseSource: String,
        val planeRefinedSummary: String? = null,
        val loopClosureSummary: String? = null,
        val cnnSummary: String? = null,
    )

    private data class PosedLaserFrame(
        val pose: RigidPose,
        val pointsCamM: FloatArray,
        val timestampSec: Double = Double.NaN,
    )

    fun export(
        sessionDir: File,
        filesDir: File,
        preferredVoxelMm: Float = 1.2f,
        loopClosureEnabled: Boolean = false,
        context: Context? = null,
        cnnPostProcessEnabled: Boolean = true,
        planeRefinementEnabled: Boolean = false,
        usingBoardCalibratedPlane: Boolean? = null,
        globalBaAccepted: Boolean = false,
        xyzDriftFallbackEnabled: Boolean = false,
        onStatus: ((String) -> Unit)? = null,
    ): Result {
        val csv = File(sessionDir, "frames.csv")
        require(csv.isFile) { "Missing frames.csv in ${sessionDir.name}" }
        val laserDir = File(sessionDir, "laser")
        require(laserDir.isDirectory) { "No laser frames recorded" }

        // Optional Hexagon HTP NPU CNN stripe segmentation (strips specular bounces & recovers dark surfaces).
        var cnnSummary: String? = null
        var cnnLaserDir: File? = null
        if (cnnPostProcessEnabled && context != null) {
            val cnnRes = runCatching {
                LaserCnnPostProcessor.refineSession(context, sessionDir) { done, total, backend ->
                    onStatus?.invoke("Full-res CNN ($backend): $done / $total frames…")
                }
            }.onFailure { e ->
                runCatching { Log.w(TAG, "CNN post-processing failed; using raw laser sweeps", e) }
            }.getOrNull()
            if (cnnRes != null && cnnRes.outputDir.isDirectory) {
                cnnLaserDir = cnnRes.outputDir
                cnnSummary = cnnRes.summary()
            }
        }

        val boardStream = ArrayList<PosedLaserFrame>()
        val vioStream = ArrayList<PosedLaserFrame>()

        csv.bufferedReader().use { br ->
            val hdr = br.readLine()?.split(',') ?: emptyList()
            val iFrame = hdr.indexOf("frame")
            val iTs = hdr.indexOf("ts_ns")
            val iPose = hdr.indexOf("pose16")
            val iVio = hdr.indexOf("vio_pose16")
            require(iFrame >= 0) { "Malformed frames.csv header" }

            while (true) {
                val line = br.readLine() ?: break
                if (line.isBlank()) continue
                val cols = line.split(',')
                val idx = cols.getOrNull(iFrame)?.trim()?.toIntOrNull() ?: continue
                val tsSec = if (iTs >= 0) {
                    cols.getOrNull(iTs)?.trim()?.toLongOrNull()?.let { it * 1e-9 } ?: Double.NaN
                } else Double.NaN
                val fname = "f%05d.f32".format(idx)
                val cnnCandidate = cnnLaserDir?.let { File(it, fname) }
                val f32 = if (cnnCandidate != null && cnnCandidate.isFile) cnnCandidate else File(laserDir, fname)
                if (!f32.isFile || f32.length() < 12L) continue

                val boardPose = cols.getOrNull(iPose)?.let { parsePoseString(it, 0.001) }
                val vioPose = cols.getOrNull(iVio)?.let { parsePoseString(it, 1.0) }
                if (boardPose == null && vioPose == null) continue

                val camM = readLaserPointsMeters(f32)
                if (camM.size < 3) continue
                if (boardPose != null) boardStream += PosedLaserFrame(boardPose, camM, tsSec)
                if (vioPose != null) vioStream += PosedLaserFrame(vioPose, camM, tsSec)
            }
        }
        // Never mix unaligned ChArUco board-frame poses and VIO-world poses into one cloud:
        // select a single pure dominant pose stream so plane refinement & loop closure stay active.
        val useVioStream = vioStream.size > boardStream.size
        val frames: List<PosedLaserFrame> = if (useVioStream) vioStream else boardStream
        val boardFrames = if (useVioStream) 0 else boardStream.size
        val vioFrames = if (useVioStream) vioStream.size else 0
        if (boardStream.isNotEmpty() && vioStream.isNotEmpty()) {
            runCatching {
                Log.i(
                    TAG,
                    "Mixed board (${boardStream.size}) & VIO (${vioStream.size}) poses in ${sessionDir.name}; " +
                        "using pure ${if (useVioStream) "VIO" else "board"} stream",
                )
            }
        }
        require(frames.isNotEmpty()) { "No posed laser frames to export" }

        // By default (`planeRefinementEnabled == false`), export strictly preserves the calibrated
        // laser plane recorded at capture time (either ChArUco `laser_plane.json` or board-free
        // multi-angle `VioSurfaceLaserCalibrator` `auto_laser_plane.json`) and NEVER mutates or
        // overwrites `auto_laser_plane.json`. Explicit opt-in `planeRefinementEnabled = true`
        // applies session-only refinement for this export without modifying saved calibration.
        var planeRefinedSummary: String? = null
        val vioInputsForPlane = if (planeRefinementEnabled && vioFrames > 0 && boardFrames == 0) {
            frames.map { VioLaserPlaneRefiner.InputFrame(it.pose, it.pointsCamM) }
        } else null
        val isBoardCalibrated = usingBoardCalibratedPlane ?: (
            vioInputsForPlane != null && matchesBoardLaserPlaneFile(File(filesDir, "laser_plane.json"), vioInputsForPlane)
        )
        val planeRefinedFrames: List<PosedLaserFrame> = if (vioInputsForPlane != null && !isBoardCalibrated) {
            var usedPostBa3Dof = false
            val ref = runCatching {
                if (globalBaAccepted) {
                    onStatus?.invoke("Refining 3-DoF laser plane (session-only)…")
                    val r3 = VioLaserPlaneRefiner.refinePostGlobalBa(vioInputsForPlane)
                    if (r3 != null) {
                        usedPostBa3Dof = true
                        r3
                    } else {
                        VioLaserPlaneRefiner.refine(vioInputsForPlane)
                    }
                } else {
                    VioLaserPlaneRefiner.refine(vioInputsForPlane)
                }
            }.getOrNull()
            if (ref != null) {
                val reprojected = frames.mapNotNull { f ->
                    val np = VioLaserPlaneRefiner.reprojectFramePointsMeters(f.pointsCamM, ref.refinedPlane)
                    if (np.size >= 3) PosedLaserFrame(f.pose, np, f.timestampSec) else null
                }
                if (reprojected.size >= frames.size / 2) {
                    planeRefinedSummary = if (usedPostBa3Dof) {
                        "Plane 3-DoF refined %.1f→%.1f mm · yaw %+.2f→%+.2f° · roll %+.2f→%+.2f° (err %.2f→%.2f mm, session-only)".format(
                            java.util.Locale.US,
                            ref.initialPlane.baselineMm,
                            ref.refinedPlane.baselineMm,
                            ref.initialPlane.yawDeg,
                            ref.refinedPlane.yawDeg,
                            ref.initialPlane.rollDeg,
                            ref.refinedPlane.rollDeg,
                            ref.initialErrorMm,
                            ref.refinedErrorMm,
                        )
                    } else {
                        "Plane VIO-refined %.0f→%.0f mm (error %.1f→%.1f mm, session-only)".format(
                            java.util.Locale.US,
                            ref.initialPlane.baselineMm,
                            ref.refinedPlane.baselineMm,
                            ref.initialErrorMm,
                            ref.refinedErrorMm,
                        )
                    }
                    runCatching {
                        Log.i(
                            TAG,
                            "$planeRefinedSummary (span=%.0f deg, samples=%d)".format(
                                java.util.Locale.US, ref.viewAngleSpanDeg, ref.clusterCount,
                            ),
                        )
                    }
                    reprojected
                } else frames
            } else frames
        } else frames

        // Optional tag-free geometric loop closure + guarded 3-DoF XYZ gyro-locked fallback:
        // - If opt-in 6-DoF laser loop closure is enabled, run it first.
        // - If visual Global BA & online loops both produced 0 closures (xyzDriftFallbackEnabled),
        //   run the guarded 3-DoF XYZ progressive drift alignment (0.00° gyro locked).
        var loopClosureSummary: String? = null
        val activeFrames: List<PosedLaserFrame> = if ((loopClosureEnabled || xyzDriftFallbackEnabled) && vioFrames > 0 && boardFrames == 0) {
            val inputFrames = planeRefinedFrames.map {
                LaserSweepLoopCloser.InputFrame(it.pose, it.pointsCamM, it.timestampSec)
            }
            var lc: LaserSweepLoopCloser.Result? = if (loopClosureEnabled) {
                onStatus?.invoke("Running 6-DoF laser loop closure…")
                runCatching { LaserSweepLoopCloser.refine(inputFrames) }.getOrNull()
            } else null
            if (lc == null && xyzDriftFallbackEnabled) {
                onStatus?.invoke("Aligning laser sweeps (3-DoF XYZ, gyro-locked)…")
                lc = runCatching { LaserSweepLoopCloser.refineTranslationOnly3DoF(inputFrames) }.getOrNull()
            }
            if (lc != null && lc.refinedFrames.size == planeRefinedFrames.size) {
                loopClosureSummary = lc.summary()
                runCatching {
                    Log.i(
                        TAG,
                        "$loopClosureSummary (maxShift=%.1fmm / %.2fdeg)".format(
                            java.util.Locale.US,
                            lc.maxPoseShiftMm,
                            lc.maxPoseShiftDeg,
                        ),
                    )
                }
                lc.refinedFrames.map { PosedLaserFrame(it.pose, it.pointsCamM, it.timestampSec) }
            } else planeRefinedFrames
        } else planeRefinedFrames

        val maxPts = activeFrames.sumOf { it.pointsCamM.size / 3 }
        require(maxPts > 0) { "Laser frames contained no valid 3D points" }
        var worldXyzM = FloatArray(maxPts * 3)
        var worldCamM = FloatArray(maxPts * 3)
        var ptCount = 0
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY
        for (f in activeFrames) {
            val pts = f.pointsCamM
            val r = f.pose.r
            val t = f.pose.t
            val tx = t[0]; val ty = t[1]; val tz = t[2]
            // Camera center in world frame: C_w = -R^T * t (zero per-point allocations).
            val cx = (-(r[0] * tx + r[3] * ty + r[6] * tz)).toFloat()
            val cy = (-(r[1] * tx + r[4] * ty + r[7] * tz)).toFloat()
            val cz = (-(r[2] * tx + r[5] * ty + r[8] * tz)).toFloat()
            var i = 0
            while (i + 2 < pts.size) {
                val dx = pts[i].toDouble() - tx
                val dy = pts[i + 1].toDouble() - ty
                val dz = pts[i + 2].toDouble() - tz
                val wx = (r[0] * dx + r[3] * dy + r[6] * dz).toFloat()
                val wy = (r[1] * dx + r[4] * dy + r[7] * dz).toFloat()
                val wz = (r[2] * dx + r[5] * dy + r[8] * dz).toFloat()
                if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                    val o = ptCount * 3
                    worldXyzM[o] = wx; worldXyzM[o + 1] = wy; worldXyzM[o + 2] = wz
                    worldCamM[o] = cx; worldCamM[o + 1] = cy; worldCamM[o + 2] = cz
                    if (wz < minZ) minZ = wz
                    if (wz > maxZ) maxZ = wz
                    ptCount++
                }
                i += 3
            }
        }
        val activeFrameCount = activeFrames.size
        // Free per-frame camera-space arrays before writing PLY/splat and running Screened Poisson.
        boardStream.clear()
        vioStream.clear()
        require(ptCount > 0) { "Laser frames contained no valid 3D points" }
        if (ptCount < maxPts) {
            worldXyzM = worldXyzM.copyOf(ptCount * 3)
            worldCamM = worldCamM.copyOf(ptCount * 3)
        }

        val plyFile = File(sessionDir, "laser-only.ply")
        writeHeightColoredPlyMm(plyFile, worldXyzM, ptCount, minZ, maxZ)

        val splatsDir = File(filesDir, "splats").apply { mkdirs() }
        val splatFile = File(splatsDir, "laser-only-${sessionDir.name}.splat")
        val splatOk = runCatching {
            SplatExporter.writeHeightColoredSplatMm(splatFile, worldXyzM, ptCount, minZ, maxZ) > 0
        }.getOrDefault(false)

        val spanM = robustSpanMetres(worldXyzM, ptCount).toFloat()
        val spanDivisor = if (preferredVoxelMm <= 0.6f) 512.0 else 320.0
        val targetVoxelMm = max(preferredVoxelMm, (spanM * 1000.0 / spanDivisor).toFloat()).coerceIn(0.25f, 4.0f)
        val maxDepth = if (preferredVoxelMm <= 0.6f) 10 else 9
        val depth = NativePoissonMesher.depthForVoxel(
            spanM = spanM,
            targetVoxelM = targetVoxelMm * 0.001f,
            minDepth = 7,
            maxDepth = maxDepth,
        )
        val voxelMm = NativePoissonMesher.effectiveCellMm(spanM, depth)
        val scansDir = File(filesDir, "scans").apply { mkdirs() }
        val stlOut = File(scansDir, "laser-only-${sessionDir.name}.stl")
        var triangles = 0
        if (NativePoissonMesher.available && ptCount >= 12) {
            onStatus?.invoke("Screened Poisson meshing (depth $depth, $ptCount pts)…")
            val stats = FloatArray(5)
            val tris = NativePoissonMesher.nativeReconstructFromCameraPoints(
                worldXyz = worldXyzM,
                camCenters = worldCamM,
                rgb = null,
                weights = null,
                count = ptCount,
                depth = depth,
                samplesPerNode = 2.0f,
                pointWeight = 4.0f,
                trimLevel = 0.65f,
                islandAreaRatio = 0.005f,
                outStlPath = stlOut.absolutePath,
                outPlyPath = null,
                toMillimetres = true,
                extraParams = null,
                outStats5 = stats,
            )
            triangles = max(0, tris)
        }

        val poseSource = when {
            boardFrames > 0 && vioFrames == 0 -> "board"
            vioFrames > 0 && boardFrames == 0 -> "vio"
            else -> "board+vio"
        }
        runCatching {
            Log.i(TAG, "exported ${sessionDir.name}: frames=$activeFrameCount pts=$ptCount tris=$triangles poissonDepth=$depth cell=${String.format(java.util.Locale.US, "%.2f", voxelMm)}mm ($poseSource)")
        }
        return Result(
            plyFile = plyFile,
            stlFile = stlOut.takeIf { it.isFile && it.length() > 84L && triangles > 0 },
            splatName = if (splatOk && splatFile.isFile) splatFile.name else null,
            points = ptCount,
            frames = activeFrameCount,
            triangles = triangles,
            voxelMm = voxelMm,
            poseSource = poseSource,
            planeRefinedSummary = planeRefinedSummary,
            loopClosureSummary = loopClosureSummary,
            cnnSummary = cnnSummary,
        )
    }

    private fun parsePoseString(raw: String, translationScale: Double): RigidPose? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null
        val parts = trimmed.split(Regex("\\s+"))
        if (parts.size < 16) return null
        val d = DoubleArray(16)
        for (i in 0 until 16) {
            d[i] = parts[i].toDoubleOrNull() ?: return null
        }
        return RigidPose.fromRowMajor16(d, translationScale)
    }

    private fun readLaserPointsMeters(file: File): FloatArray {
        val raw = file.readBytes()
        val n = raw.size / 12
        if (n <= 0) return FloatArray(0)
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        val out = FloatArray(n * 3)
        var kept = 0
        for (i in 0 until n) {
            val x = bb.getFloat() * 0.001f
            val y = bb.getFloat() * 0.001f
            val z = bb.getFloat() * 0.001f
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 0.08f || z > 1.10f) continue
            out[kept * 3] = x
            out[kept * 3 + 1] = y
            out[kept * 3 + 2] = z
            kept++
        }
        return if (kept == n) out else out.copyOf(kept * 3)
    }

    private fun robustSpanMetres(xyzM: FloatArray, count: Int): Double {
        if (count < 4) return 0.3
        val step = max(1, count / 4000)
        val cap = (count + step - 1) / step
        val xs = FloatArray(cap)
        val ys = FloatArray(cap)
        val zs = FloatArray(cap)
        var sn = 0
        var i = 0
        while (i < count && sn < cap) {
            val o = i * 3
            xs[sn] = xyzM[o]; ys[sn] = xyzM[o + 1]; zs[sn] = xyzM[o + 2]
            sn++
            i += step
        }
        java.util.Arrays.sort(xs, 0, sn)
        java.util.Arrays.sort(ys, 0, sn)
        java.util.Arrays.sort(zs, 0, sn)
        val lo = (sn * 0.05).toInt()
        val hi = min(sn - 1, (sn * 0.95).toInt())
        return max(xs[hi] - xs[lo], max(ys[hi] - ys[lo], zs[hi] - zs[lo])).toDouble().coerceIn(0.05, 5.0)
    }

    private fun writeHeightColoredPlyMm(out: File, xyzM: FloatArray, count: Int, minZ: Float, maxZ: Float) {
        val zSpan = max(1e-4f, maxZ - minZ)
        val hdr = "ply\nformat binary_little_endian 1.0\n" +
            "element vertex $count\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        FileOutputStream(out).use { os ->
            os.write(hdr.toByteArray(Charsets.US_ASCII))
            val chunk = ByteBuffer.allocate(min(count, 4096) * 15).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until count) {
                if (chunk.remaining() < 15) {
                    os.write(chunk.array(), 0, chunk.position())
                    chunk.clear()
                }
                val o = i * 3
                val x = xyzM[o] * 1000f
                val y = xyzM[o + 1] * 1000f
                val z = xyzM[o + 2] * 1000f
                val t = ((xyzM[o + 2] - minZ) / zSpan).coerceIn(0f, 1f)
                // Clean cyan -> emerald -> gold height ramp matching FusionPreviewView.
                val r = (36 + 215 * t).toInt().coerceIn(0, 255)
                val g = (190 + 50 * (1f - kotlin.math.abs(2f * t - 1f))).toInt().coerceIn(0, 255)
                val b = (240 * (1f - t) + 30).toInt().coerceIn(0, 255)
                chunk.putFloat(x); chunk.putFloat(y); chunk.putFloat(z)
                chunk.put(r.toByte()); chunk.put(g.toByte()); chunk.put(b.toByte())
            }
            if (chunk.position() > 0) os.write(chunk.array(), 0, chunk.position())
        }
    }

    /**
     * Returns `true` only when [boardPlaneFile] exists AND its plane normal & baseline actually
     * match the rigid laser plane recorded in [vioInputs] (within `<= 1.5°` and `<= 3.0 mm`).
     * Prevents a stale/overridden `laser_plane.json` left on disk from blocking auto-plane
     * self-calibration on a board-free capture.
     */
    internal fun matchesBoardLaserPlaneFile(
        boardPlaneFile: File,
        vioInputs: List<VioLaserPlaneRefiner.InputFrame>,
    ): Boolean {
        if (!boardPlaneFile.isFile) return false
        return runCatching {
            val text = boardPlaneFile.readText()
            val nMatch = Regex(""""(?:normal|n)"\s*:\s*\[\s*([^,\]]+)\s*,\s*([^,\]]+)\s*,\s*([^,\]]+)\s*]""").find(text)
                ?: return false
            val nx = nMatch.groupValues[1].trim().toDoubleOrNull() ?: return false
            val ny = nMatch.groupValues[2].trim().toDoubleOrNull() ?: return false
            val nz = nMatch.groupValues[3].trim().toDoubleOrNull() ?: return false
            val dMatch = Regex(""""d"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)""").find(text)
                ?: return false
            val dMm = dMatch.groupValues[1].toDoubleOrNull() ?: return false
            val nLen = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
            if (!nLen.isFinite() || nLen < 1e-6) return false
            val unx = nx / nLen; val uny = ny / nLen; val unz = nz / nLen
            val rec = VioLaserPlaneRefiner.fitInitialPlaneMm(vioInputs) ?: return false
            val cosAng = kotlin.math.abs(unx * rec.nx + uny * rec.ny + unz * rec.nz)
            val dDiffMm = kotlin.math.abs(kotlin.math.abs(dMm) - rec.baselineMm)
            cosAng >= 0.999657 && dDiffMm <= 3.0 // <= 1.5 deg and <= 3.0 mm
        }.getOrDefault(false)
    }
}
