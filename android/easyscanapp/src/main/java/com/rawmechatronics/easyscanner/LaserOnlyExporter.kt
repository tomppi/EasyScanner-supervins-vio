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
        val planeBaselineDeltaMm: Double = 0.0,
        val loopClosureSummary: String? = null,
        val cnnSummary: String? = null,
        val reflectionCleanSummary: String? = null,
    )

    private data class PosedLaserFrame(
        val pose: RigidPose,
        val pointsCamM: FloatArray,
        val timestampSec: Double = Double.NaN,
    )

    /**
     * Optional on-demand reflection cleanup run by the user afterwards from Scans & Splats.
     * Reads the already-refined `frames.csv` + `laser/` sweeps and writes non-destructive separate
     * outputs (`laser-cleaned.ply` + `filesDir/splats/laser-cleaned-<session>.splat`) without
     * modifying the raw `laser-only.ply` / `laser-only-<session>.splat`.
     */
    fun exportCleanedReflections(
        sessionDir: File,
        filesDir: File,
        onStatus: ((String) -> Unit)? = null,
    ): Result = export(
        sessionDir = sessionDir,
        filesDir = filesDir,
        loopClosureEnabled = false,
        context = null,
        cnnPostProcessEnabled = false,
        planeRefinementEnabled = false,
        globalBaAccepted = true,
        generateStl = false,
        cleanReflections = true,
        plyFileName = "laser-cleaned.ply",
        splatPrefix = "laser-cleaned",
        onStatus = onStatus,
    )

    /**
     * Runs session-only Post-Global-BA 3-DoF rigid laser plane refinement directly on BA-polished
     * `frames.csv` + `laser_cnn/` (or `laser/`) BEFORE Cross-Sweep P2Pl trajectory alignment.
     * Never writes to `laser/`, `laser_cnn/`, `laser_plane.json`, or `auto_laser_plane.json`.
     */
    fun refineSessionLaserPlanePostBa(
        sessionDir: File,
        preferCnnLaser: Boolean = true,
    ): VioLaserPlaneRefiner.RefinementResult? {
        val csv = File(sessionDir, "frames.csv")
        val laserDir = File(sessionDir, "laser")
        if (!csv.isFile || !laserDir.isDirectory) return null
        val cnnDir = if (preferCnnLaser) {
            File(sessionDir, LaserCnnPostProcessor.OUTPUT_DIR_NAME)
                .takeIf { it.isDirectory && (it.list()?.isNotEmpty() == true) }
        } else null

        val vioInputs = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        var boardCount = 0
        csv.bufferedReader().use { br ->
            val hdr = br.readLine()?.split(',') ?: return null
            val iFrame = hdr.indexOf("frame")
            val iPose = hdr.indexOf("pose16")
            val iVio = hdr.indexOf("vio_pose16")
            if (iFrame < 0 || iVio < 0) return null
            while (true) {
                val line = br.readLine() ?: break
                if (line.isBlank()) continue
                val cols = line.split(',')
                val idx = cols.getOrNull(iFrame)?.trim()?.toIntOrNull() ?: continue
                val fname = "f%05d.f32".format(idx)
                val cnnCandidate = cnnDir?.let { File(it, fname) }
                val f32 = if (cnnCandidate != null && cnnCandidate.isFile) cnnCandidate else File(laserDir, fname)
                if (!f32.isFile || f32.length() < 12L) continue
                val boardPose = if (iPose >= 0) cols.getOrNull(iPose)?.let { parsePoseString(it, 0.001) } else null
                val vioPose = cols.getOrNull(iVio)?.let { parsePoseString(it, 1.0) }
                if (boardPose != null) boardCount++
                if (vioPose == null) continue
                val camM = readLaserPointsMeters(f32)
                if (camM.size < 3) continue
                vioInputs += VioLaserPlaneRefiner.InputFrame(vioPose, camM)
            }
        }
        if (vioInputs.size < 16 || boardCount >= vioInputs.size) return null

        val ref = runCatching { VioLaserPlaneRefiner.refinePostGlobalBa(vioInputs) }.getOrNull() ?: return null
        // Verify reprojection keeps >= 80% of frames and >= 75% of points before passing to P2Pl.
        var origTotalPts = 0
        var reprojTotalPts = 0
        var keptFrames = 0
        for (f in vioInputs) {
            origTotalPts += f.pointsCamM.size / 3
            val np = VioLaserPlaneRefiner.reprojectFramePointsMeters(
                f.pointsCamM, ref.refinedPlane, zMinM = 0.04f, zMaxM = 2.00f,
            )
            if (np.size >= 3) {
                keptFrames++
                reprojTotalPts += np.size / 3
            }
        }
        val framesKeptOk = keptFrames >= (vioInputs.size * 4) / 5
        val ptsKeptOk = origTotalPts <= 0 || reprojTotalPts >= (origTotalPts * 3) / 4
        if (!framesKeptOk || !ptsKeptOk) {
            runCatching {
                Log.w(
                    TAG,
                    "Pre-P2Pl plane refinement dropped too much geometry (frames=$keptFrames/${vioInputs.size}, pts=$reprojTotalPts/$origTotalPts); keeping original plane",
                )
            }
            return null
        }
        return ref
    }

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
        generateStl: Boolean = true,
        cleanReflections: Boolean = false,
        plyFileName: String = "laser-only.ply",
        splatPrefix: String = "laser-only",
        preRefinedPlane: VioLaserPlaneRefiner.RefinementResult? = null,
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
        // Reuse pre-computed laser_cnn/ output when MainActivity ran CNN prior to Global BA + P2Pl.
        if (cnnLaserDir == null) {
            val existingCnn = File(sessionDir, LaserCnnPostProcessor.OUTPUT_DIR_NAME)
            if (existingCnn.isDirectory && (existingCnn.list()?.isNotEmpty() == true)) {
                cnnLaserDir = existingCnn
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

        // Post-Global-BA 3-DoF plane refinement (when `planeRefinementEnabled && globalBaAccepted`)
        // works on BOTH Board-calibrated (`laser_plane.json`) and VIO-surface (`auto_laser_plane.json`)
        // planes under strict physical-delta & residual-improvement safety rails, strictly session-only:
        // NEVER overwrites `laser_plane.json` or `auto_laser_plane.json` on disk.
        var planeRefinedSummary: String? = null
        var planeBaselineDeltaMm = 0.0
        val vioInputsForPlane = if ((planeRefinementEnabled || preRefinedPlane != null) && vioFrames > 0 && boardFrames == 0) {
            frames.map { VioLaserPlaneRefiner.InputFrame(it.pose, it.pointsCamM) }
        } else null
        val isBoardCalibrated = usingBoardCalibratedPlane ?: (
            vioInputsForPlane != null && matchesBoardLaserPlaneFile(File(filesDir, "laser_plane.json"), vioInputsForPlane)
        )
        val planeRefinedFrames: List<PosedLaserFrame> = if (vioInputsForPlane != null) {
            var usedPostBa3Dof = false
            val planeOriginTag = if (isBoardCalibrated) "board" else "auto"
            val ref = if (preRefinedPlane != null) {
                usedPostBa3Dof = true
                preRefinedPlane
            } else runCatching {
                if (globalBaAccepted) {
                    // Never fall back to loose legacy refine() if strict refinePostGlobalBa declines.
                    onStatus?.invoke("Refining 3-DoF laser plane (session-only)…")
                    val r3 = VioLaserPlaneRefiner.refinePostGlobalBa(vioInputsForPlane)
                    if (r3 != null) {
                        usedPostBa3Dof = true
                    } else {
                        runCatching {
                            Log.i(
                                TAG,
                                "Post-BA 3-DoF plane refinement skipped/rolled back; keeping original $planeOriginTag plane",
                            )
                        }
                    }
                    r3
                } else if (!isBoardCalibrated) {
                    VioLaserPlaneRefiner.refine(vioInputsForPlane)
                } else {
                    null
                }
            }.getOrNull()
            if (ref != null) {
                val origTotalPts = frames.sumOf { it.pointsCamM.size / 3 }
                var reprojTotalPts = 0
                val reprojected = frames.mapNotNull { f ->
                    val np = VioLaserPlaneRefiner.reprojectFramePointsMeters(
                        f.pointsCamM,
                        ref.refinedPlane,
                        zMinM = 0.04f,
                        zMaxM = 2.00f,
                    )
                    if (np.size >= 3) {
                        reprojTotalPts += np.size / 3
                        PosedLaserFrame(f.pose, np, f.timestampSec)
                    } else null
                }
                val framesKeptOk = reprojected.size >= (frames.size * 4) / 5
                val ptsKeptOk = origTotalPts <= 0 || reprojTotalPts >= (origTotalPts * 3) / 4
                if (framesKeptOk && ptsKeptOk) {
                    planeBaselineDeltaMm = ref.refinedPlane.baselineMm - ref.initialPlane.baselineMm
                    planeRefinedSummary = if (usedPostBa3Dof) {
                        "Plane 3-DoF refined %.1f→%.1f mm (%+.1f mm) · yaw %+.2f→%+.2f° · roll %+.2f→%+.2f° (err %.2f→%.2f mm, session-only)".format(
                            java.util.Locale.US,
                            ref.initialPlane.baselineMm,
                            ref.refinedPlane.baselineMm,
                            planeBaselineDeltaMm,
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
                            "$planeRefinedSummary (origin=$planeOriginTag, span=%.0f deg, sectors=%d, pts=%d/%d)".format(
                                java.util.Locale.US,
                                ref.viewAngleSpanDeg,
                                ref.clusterCount,
                                reprojTotalPts,
                                origTotalPts,
                            ),
                        )
                    }
                    reprojected
                } else {
                    runCatching {
                        Log.w(
                            TAG,
                            "Plane reprojection dropped too much geometry (frames=${reprojected.size}/${frames.size}, pts=$reprojTotalPts/$origTotalPts); rolling back to original $planeOriginTag plane",
                        )
                    }
                    frames
                }
            } else frames
        } else frames

        // Optional tag-free geometric loop closure + Stage A local strip alignment: repairs
        // single-frame VIO jumps, aligns short strips to a local submap, and closes 360° loops.
        var loopClosureSummary: String? = null
        val activeFrames: List<PosedLaserFrame> = if (loopClosureEnabled && vioFrames > 0 && boardFrames == 0) {
            onStatus?.invoke("Running 6-DoF laser loop closure…")
            val lc = runCatching {
                LaserSweepLoopCloser.refine(
                    planeRefinedFrames.map { LaserSweepLoopCloser.InputFrame(it.pose, it.pointsCamM, it.timestampSec) },
                )
            }.getOrNull()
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
        val emitterCamM = LaserReflectionCleaner.inferLaserEmitterCamMeters(activeFrames.map { it.pointsCamM })
        var worldXyzM = FloatArray(maxPts * 3)
        var worldCamM = FloatArray(maxPts * 3)
        var worldEmitterM: FloatArray? = if (emitterCamM != null) FloatArray(maxPts * 3) else null
        var frameIds: IntArray? = IntArray(maxPts)
        var ptCount = 0
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY
        val lcx = emitterCamM?.get(0)?.toDouble() ?: 0.0
        val lcy = emitterCamM?.get(1)?.toDouble() ?: 0.0
        val lcz = emitterCamM?.get(2)?.toDouble() ?: 0.0
        for ((frameOrd, f) in activeFrames.withIndex()) {
            val pts = f.pointsCamM
            val r = f.pose.r
            val t = f.pose.t
            val tx = t[0]; val ty = t[1]; val tz = t[2]
            // Camera center in world frame: C_w = -R^T * t (zero per-point allocations).
            val cx = (-(r[0] * tx + r[3] * ty + r[6] * tz)).toFloat()
            val cy = (-(r[1] * tx + r[4] * ty + r[7] * tz)).toFloat()
            val cz = (-(r[2] * tx + r[5] * ty + r[8] * tz)).toFloat()
            // Laser emitter origin in world frame: L_w = R^T * (L_cam - t).
            val ldx = lcx - tx; val ldy = lcy - ty; val ldz = lcz - tz
            val lx = (r[0] * ldx + r[3] * ldy + r[6] * ldz).toFloat()
            val ly = (r[1] * ldx + r[4] * ldy + r[7] * ldz).toFloat()
            val lz = (r[2] * ldx + r[5] * ldy + r[8] * ldz).toFloat()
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
                    worldEmitterM?.let { em ->
                        em[o] = lx; em[o + 1] = ly; em[o + 2] = lz
                    }
                    frameIds!![ptCount] = frameOrd
                    if (wz < minZ) minZ = wz
                    if (wz > maxZ) maxZ = wz
                    ptCount++
                }
                i += 3
            }
        }
        val activeFrameCount = activeFrames.size
        // Free per-frame camera-space arrays before reflection cleaning & PLY/splat export.
        boardStream.clear()
        vioStream.clear()
        require(ptCount > 0) { "Laser frames contained no valid 3D points" }

        // Optional post-BA multi-view dual-ray reflection cleaner — disabled by default so automatic
        // exports never discard sparse real surfaces; invoked explicitly via exportCleanedReflections().
        var reflectionCleanSummary: String? = null
        val fIds = frameIds
        if (cleanReflections && fIds != null && ptCount >= 200) {
            onStatus?.invoke("Cleaning multi-view reflections ($ptCount pts)…")
            val cleanRes = runCatching {
                LaserReflectionCleaner.cleanInPlace(
                    worldXyzM = worldXyzM,
                    worldCamM = worldCamM,
                    frameIds = fIds,
                    count = ptCount,
                    worldEmitterM = worldEmitterM,
                )
            }.onFailure { e ->
                runCatching { Log.w(TAG, "LaserReflectionCleaner failed; keeping raw cloud", e) }
            }.getOrNull()
            if (cleanRes != null && cleanRes.applied) {
                ptCount = cleanRes.keptCount
                reflectionCleanSummary = cleanRes.summary()
                runCatching { Log.i(TAG, "${sessionDir.name}: $reflectionCleanSummary") }
                // Recompute tight minZ/maxZ after dropping below-table mirror reflections.
                minZ = Float.POSITIVE_INFINITY
                maxZ = Float.NEGATIVE_INFINITY
                for (k in 0 until ptCount) {
                    val wz = worldXyzM[k * 3 + 2]
                    if (wz < minZ) minZ = wz
                    if (wz > maxZ) maxZ = wz
                }
            }
        }
        worldEmitterM = null
        frameIds = null

        if (ptCount < maxPts) {
            worldXyzM = worldXyzM.copyOf(ptCount * 3)
            worldCamM = worldCamM.copyOf(ptCount * 3)
        }

        val plyFile = File(sessionDir, plyFileName)
        writeHeightColoredPlyMm(plyFile, worldXyzM, ptCount, minZ, maxZ)

        val splatsDir = File(filesDir, "splats").apply { mkdirs() }
        val splatFile = File(splatsDir, "$splatPrefix-${sessionDir.name}.splat")
        val splatOk = runCatching {
            SplatExporter.writeHeightColoredSplatMm(splatFile, worldXyzM, ptCount, minZ, maxZ) > 0
        }.getOrDefault(false)

        val spanM = robustSpanMetres(worldXyzM, ptCount).toFloat()
        val poissonCfg = resolvePoissonConfig(spanM, preferredVoxelMm)
        val depth = poissonCfg.depth
        val voxelMm = poissonCfg.voxelMm
        val scansDir = File(filesDir, "scans").apply { mkdirs() }
        val stlOut = File(scansDir, "laser-only-${sessionDir.name}.stl")
        var triangles = 0
        if (generateStl && NativePoissonMesher.available && ptCount >= 12) {
            onStatus?.invoke("Screened Poisson meshing (depth $depth, d${poissonCfg.degree}, $ptCount pts)…")
            val stats = FloatArray(5)
            val tris = NativePoissonMesher.nativeReconstructFromCameraPoints(
                worldXyz = worldXyzM,
                camCenters = worldCamM,
                rgb = null,
                weights = null,
                count = ptCount,
                depth = depth,
                samplesPerNode = poissonCfg.samplesPerNode,
                pointWeight = poissonCfg.pointWeight,
                trimLevel = poissonCfg.trimLevel,
                islandAreaRatio = poissonCfg.islandAreaRatio,
                outStlPath = stlOut.absolutePath,
                outPlyPath = null,
                toMillimetres = true,
                extraParams = poissonCfg.extraParams,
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
            stlFile = if (generateStl) stlOut.takeIf { it.isFile && it.length() > 84L && triangles > 0 } else null,
            splatName = if (splatOk && splatFile.isFile) splatFile.name else null,
            points = ptCount,
            frames = activeFrameCount,
            triangles = triangles,
            voxelMm = voxelMm,
            poseSource = poseSource,
            planeRefinedSummary = planeRefinedSummary,
            planeBaselineDeltaMm = planeBaselineDeltaMm,
            loopClosureSummary = loopClosureSummary,
            cnnSummary = cnnSummary,
            reflectionCleanSummary = reflectionCleanSummary,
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

    internal data class PoissonExportConfig(
        val spanDivisor: Double,
        val targetVoxelMm: Float,
        val maxDepth: Int,
        val depth: Int,
        val voxelMm: Float,
        val samplesPerNode: Float,
        val pointWeight: Float,
        val trimLevel: Float,
        val islandAreaRatio: Float,
        val degree: Int,
        val extraParams: FloatArray,
    )

    internal fun resolvePoissonConfig(spanM: Float, preferredVoxelMm: Float): PoissonExportConfig {
        val spanMm = spanM * 1000f
        val spanDivisor = if (preferredVoxelMm <= 0.6f) 1536.0 else 1024.0
        val targetVoxelMm = max(preferredVoxelMm, (spanM * 1000.0 / spanDivisor).toFloat()).coerceIn(0.15f, 4.0f)
        val maxDepth = if (preferredVoxelMm <= 0.35f || (spanMm > 150f && preferredVoxelMm <= 0.5f)) 12 else 11
        val depth = NativePoissonMesher.depthForVoxel(
            spanM = spanM,
            targetVoxelM = targetVoxelMm * 0.001f,
            minDepth = 7,
            maxDepth = maxDepth,
        )
        val voxelMm = NativePoissonMesher.effectiveCellMm(spanM, depth)
        val degree = 2
        val extraParams = NativePoissonMesher.packExtraParams(degree = degree)
        return PoissonExportConfig(
            spanDivisor = spanDivisor,
            targetVoxelMm = targetVoxelMm,
            maxDepth = maxDepth,
            depth = depth,
            voxelMm = voxelMm,
            samplesPerNode = 1.35f,
            pointWeight = 4.0f,
            trimLevel = 0.45f,
            islandAreaRatio = 0.005f,
            degree = degree,
            extraParams = extraParams,
        )
    }

    internal fun readLaserPointsMeters(file: File): FloatArray {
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
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 0.04f || z > 2.00f) continue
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
