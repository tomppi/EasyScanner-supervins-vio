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

    private val nativeSuperVinsReady: Boolean by lazy {
        runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
    }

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
        val objectPlyFile: File? = null,
        val objectIsolationSummary: String? = null,
    )

    private data class PosedLaserFrame(
        val pose: RigidPose,
        val pointsCamM: FloatArray,
        val timestampSec: Double = Double.NaN,
        val rsTwist: LaserRollingShutter.FrameTwist? = null,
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
        val infoSrcH = readLaserImgSrcHeight(sessionDir)
        val distCoeffs = loadSessionDistCoeffs(sessionDir, sessionDir.parentFile)
        var boardCount = 0
        csv.bufferedReader().use { br ->
            val hdr = br.readLine()?.split(',') ?: return null
            val iFrame = hdr.indexOf("frame")
            val iPose = hdr.indexOf("pose16")
            val iVio = hdr.indexOf("vio_pose16")
            val twCols = TwistCsvIndices.fromHeader(hdr)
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
                val rsTwist = twCols.parse(cols, infoSrcH, distCoeffs)
                vioInputs += VioLaserPlaneRefiner.InputFrame(vioPose, camM, rsTwist)
            }
        }
        if (vioInputs.size < 16 || boardCount >= vioInputs.size) return null

        val baPtsWorldM = readBaPointsPlyMeters(File(sessionDir, "ba_object_points.ply"))
        val ref = runCatching {
            VioLaserPlaneRefiner.refinePostGlobalBa(vioInputs, baPointsWorldM = baPtsWorldM)
        }.getOrNull() ?: return null
        // Verify reprojection keeps >= 80% of frames and >= 75% of points before passing to P2Pl.
        val origTotalPts = vioInputs.sumOf { it.pointsCamM.size / 3 }
        val reprojBatch = VioLaserPlaneRefiner.reprojectFramesBatchMeters(
            framesPointsCamM = vioInputs.map { it.pointsCamM },
            twists = vioInputs.map { it.rsTwist },
            plane = ref.refinedPlane,
            zMinM = 0.04f,
            zMaxM = 2.00f,
        )
        var reprojTotalPts = 0
        var keptFrames = 0
        for (np in reprojBatch) {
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
        val infoSrcH = readLaserImgSrcHeight(sessionDir)
        val distCoeffs = loadSessionDistCoeffs(sessionDir, filesDir)

        var loadedNatively = false
        if (nativeSuperVinsReady) {
            loadedNatively = runCatching {
                val posesHolder = arrayOfNulls<DoubleArray>(1)
                val tsHolder = arrayOfNulls<DoubleArray>(1)
                val twHolder = arrayOfNulls<DoubleArray>(1)
                val offsHolder = arrayOfNulls<IntArray>(1)
                val cntsHolder = arrayOfNulls<IntArray>(1)
                val meta4 = IntArray(4)
                val pts = NativeLib.nativeLoadSessionLaserFrames(
                    sessionDirPath = sessionDir.absolutePath,
                    preferCnnLaser = cnnLaserDir != null,
                    zMinM = 0.04f,
                    zMaxM = 2.00f,
                    outPosesHolder = posesHolder,
                    outTimestampsHolder = tsHolder,
                    outTwistsHolder = twHolder,
                    outOffsetsHolder = offsHolder,
                    outCountsHolder = cntsHolder,
                    outMeta4 = meta4,
                )
                val p12 = posesHolder[0]
                val offs = offsHolder[0]
                val cnts = cntsHolder[0]
                if (pts != null && p12 != null && offs != null && cnts != null && meta4[0] > 0) {
                    val ts = tsHolder[0]
                    val tw = twHolder[0]
                    val useVio = meta4[3] > meta4[2]
                    val target = if (useVio) vioStream else boardStream
                    for (f in 0 until meta4[0]) {
                        val r = DoubleArray(9) { p12[f * 12 + it] }
                        val t = doubleArrayOf(p12[f * 12 + 9], p12[f * 12 + 10], p12[f * 12 + 11])
                        val c = cnts[f]
                        val camSlice = pts.copyOfRange(offs[f], offs[f] + c * 3)
                        val tsSec = ts?.getOrNull(f) ?: Double.NaN
                        val rsTw = if (tw != null && tw.size >= (f + 1) * 9 && tw[f * 9] >= 0.0005) {
                            val b = f * 9
                            LaserRollingShutter.FrameTwist.create(
                                skewSec = tw[b],
                                omegaX = tw[b + 1], omegaY = tw[b + 2], omegaZ = tw[b + 3],
                                velX = tw[b + 4], velY = tw[b + 5], velZ = tw[b + 6],
                                fy = tw[b + 7], cy = tw[b + 8],
                                frameHeight = infoSrcH, dist = distCoeffs,
                            )
                        } else null
                        target += PosedLaserFrame(RigidPose(r, t), camSlice, tsSec, rsTw)
                    }
                    true
                } else false
            }.onFailure {
                boardStream.clear()
                vioStream.clear()
            }.getOrDefault(false)
        }

        if (!loadedNatively) {
        csv.bufferedReader().use { br ->
            val hdr = br.readLine()?.split(',') ?: emptyList()
            val iFrame = hdr.indexOf("frame")
            val iTs = hdr.indexOf("ts_ns")
            val iPose = hdr.indexOf("pose16")
            val iVio = hdr.indexOf("vio_pose16")
            val twCols = TwistCsvIndices.fromHeader(hdr)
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
                val rsTwist = twCols.parse(cols, infoSrcH, distCoeffs)
                if (boardPose != null) boardStream += PosedLaserFrame(boardPose, camM, tsSec, rsTwist)
                if (vioPose != null) vioStream += PosedLaserFrame(vioPose, camM, tsSec, rsTwist)
            }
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
            frames.map { VioLaserPlaneRefiner.InputFrame(it.pose, it.pointsCamM, it.rsTwist) }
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
                    val baPtsWorldM = readBaPointsPlyMeters(File(sessionDir, "ba_object_points.ply"))
                    val r3 = VioLaserPlaneRefiner.refinePostGlobalBa(vioInputsForPlane, baPointsWorldM = baPtsWorldM)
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
                val reprojBatch = VioLaserPlaneRefiner.reprojectFramesBatchMeters(
                    framesPointsCamM = frames.map { it.pointsCamM },
                    twists = frames.map { it.rsTwist },
                    plane = ref.refinedPlane,
                    zMinM = 0.04f,
                    zMaxM = 2.00f,
                )
                val reprojected = ArrayList<PosedLaserFrame>(frames.size)
                for (i in frames.indices) {
                    val np = reprojBatch[i]
                    if (np.size >= 3) {
                        reprojTotalPts += np.size / 3
                        val f = frames[i]
                        reprojected.add(PosedLaserFrame(f.pose, np, f.timestampSec, f.rsTwist))
                    }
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
                            String.format(
                                java.util.Locale.US,
                                "%s (origin=%s, span=%.0f deg, sectors=%d, pts=%d/%d)",
                                planeRefinedSummary,
                                planeOriginTag,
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
                        String.format(
                            java.util.Locale.US,
                            "%s (maxShift=%.1fmm / %.2fdeg)",
                            loopClosureSummary,
                            lc.maxPoseShiftMm,
                            lc.maxPoseShiftDeg,
                        ),
                    )
                }
                lc.refinedFrames.map { PosedLaserFrame(it.pose, it.pointsCamM, it.timestampSec) }
            } else planeRefinedFrames
        } else planeRefinedFrames

        if (nativeSuperVinsReady) {
            val nativeExportResult = runCatching {
                val tClean0 = System.nanoTime()
                val fCount = activeFrames.size
                val poses12 = DoubleArray(fCount * 12)
                val offsets = IntArray(fCount)
                val counts = IntArray(fCount)
                var totFloats = 0
                for (f in 0 until fCount) {
                    val pf = activeFrames[f]
                    System.arraycopy(pf.pose.r, 0, poses12, f * 12, 9)
                    poses12[f * 12 + 9] = pf.pose.t[0]
                    poses12[f * 12 + 10] = pf.pose.t[1]
                    poses12[f * 12 + 11] = pf.pose.t[2]
                    offsets[f] = totFloats
                    val c = pf.pointsCamM.size / 3
                    counts[f] = c
                    totFloats += c * 3
                }
                require(totFloats >= 3) { "Laser frames contained no valid 3D points" }
                val pointsCamM = FloatArray(totFloats)
                for (f in 0 until fCount) {
                    val len = counts[f] * 3
                    if (len > 0) System.arraycopy(activeFrames[f].pointsCamM, 0, pointsCamM, offsets[f], len)
                }
                boardStream.clear()
                vioStream.clear()

                val plyFile = File(sessionDir, plyFileName)
                val splatsDir = File(filesDir, "splats").apply { mkdirs() }
                val splatFile = File(splatsDir, "$splatPrefix-${sessionDir.name}.splat")
                val wantPoisson = generateStl && NativePoissonMesher.available
                val returnMode = if (wantPoisson) 2 else 0
                val counts3 = IntArray(3)
                val bounds4 = FloatArray(4)
                val cleanStats7 = IntArray(7)
                val cleanReason1 = arrayOfNulls<String>(1)
                val auxHolder1 = arrayOfNulls<FloatArray>(1)

                if (cleanReflections) {
                    onStatus?.invoke("Cleaning multi-view reflections & exporting…")
                }
                val outWorldXyzM = NativeLib.nativeVoxelExportPlyAndSplat(
                    poses12 = poses12,
                    pointsCamM = pointsCamM,
                    offsets = offsets,
                    counts = counts,
                    frameCount = fCount,
                    zMinM = 0.04f,
                    zMaxM = 2.00f,
                    voxelMm = 0.0f, // Preserve 100% raw un-voxelized subpixel point density in laser-only.ply!
                    cleanReflections = cleanReflections,
                    cleanVoxelMm = 2.5f,
                    sweepBucketFrames = 10,
                    plyOutPath = plyFile.absolutePath,
                    splatOutPath = splatFile.absolutePath,
                    returnMode = returnMode,
                    outCounts3 = counts3,
                    outBounds4 = bounds4,
                    outCleanStats7 = cleanStats7,
                    outCleanReason1 = cleanReason1,
                    outAuxHolder1 = auxHolder1,
                )
                val emittedPts = counts3[2]
                if (emittedPts <= 0 || !plyFile.isFile) return@runCatching null

                val reflectionCleanSummary = if (cleanReflections && counts3[0] >= 200) {
                    val applied = cleanStats7[1] > 0 && cleanReason1[0].isNullOrEmpty()
                    LaserReflectionCleaner.CleanResult(
                        applied = applied,
                        keptCount = cleanStats7[0],
                        droppedCount = cleanStats7[1],
                        totalCount = cleanStats7[2],
                        behindOpaqueCount = cleanStats7[3],
                        ghostVoxelCount = cleanStats7[4],
                        carvedAirCount = cleanStats7[5],
                        isolatedSpeckCount = cleanStats7[6],
                        elapsedMs = (System.nanoTime() - tClean0) / 1e6,
                        bypassReason = cleanReason1[0].orEmpty(),
                    ).takeIf { it.applied }?.summary()?.also {
                        runCatching { Log.i(TAG, "${sessionDir.name}: $it") }
                    }
                } else null

                val spanM = bounds4[2].takeIf { it.isFinite() && it > 0.01f } ?: 0.3f
                val poissonCfg = resolvePoissonConfig(spanM, preferredVoxelMm)
                val depth = poissonCfg.depth
                val voxelMm = poissonCfg.voxelMm
                val scansDir = File(filesDir, "scans").apply { mkdirs() }
                val stlOut = File(scansDir, "laser-only-${sessionDir.name}.stl")
                var triangles = 0
                val outWorldCamM = auxHolder1[0]
                if (wantPoisson && emittedPts >= 12 && outWorldXyzM != null && outWorldCamM != null) {
                    onStatus?.invoke("Screened Poisson meshing (depth $depth, d${poissonCfg.degree}, $emittedPts pts)…")
                    val stats5 = FloatArray(5)
                    val tris = NativePoissonMesher.nativeReconstructFromCameraPoints(
                        worldXyz = outWorldXyzM,
                        camCenters = outWorldCamM,
                        rgb = null,
                        weights = null,
                        count = emittedPts,
                        depth = depth,
                        samplesPerNode = poissonCfg.samplesPerNode,
                        pointWeight = poissonCfg.pointWeight,
                        trimLevel = poissonCfg.trimLevel,
                        islandAreaRatio = poissonCfg.islandAreaRatio,
                        outStlPath = stlOut.absolutePath,
                        outPlyPath = null,
                        toMillimetres = true,
                        extraParams = poissonCfg.extraParams,
                        outStats5 = stats5,
                    )
                    triangles = max(0, tris)
                }

                val poseSource = when {
                    boardFrames > 0 && vioFrames == 0 -> "board"
                    vioFrames > 0 && boardFrames == 0 -> "vio"
                    else -> "board+vio"
                }
                runCatching {
                    Log.i(TAG, "exported(native) ${sessionDir.name}: frames=$fCount pts=$emittedPts tris=$triangles poissonDepth=$depth cell=${String.format(java.util.Locale.US, "%.2f", voxelMm)}mm ($poseSource)")
                }
                Result(
                    plyFile = plyFile,
                    stlFile = if (generateStl) stlOut.takeIf { it.isFile && it.length() > 84L && triangles > 0 } else null,
                    splatName = splatFile.name.takeIf { splatFile.isFile && splatFile.length() >= 32L },
                    points = emittedPts,
                    frames = fCount,
                    triangles = triangles,
                    voxelMm = voxelMm,
                    poseSource = poseSource,
                    planeRefinedSummary = planeRefinedSummary,
                    planeBaselineDeltaMm = planeBaselineDeltaMm,
                    loopClosureSummary = loopClosureSummary,
                    cnnSummary = cnnSummary,
                    reflectionCleanSummary = reflectionCleanSummary,
                )
            }.onFailure { e ->
                runCatching { Log.w(TAG, "Native laser export path failed; falling back to Kotlin", e) }
            }.getOrNull()
            if (nativeExportResult != null) return nativeExportResult
        }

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

        // Non-destructive companion Object-Only export when pre_scan_table.json exists (never
        // modifies raw laser-only.ply and skips instant raw-preview.ply so preview stays < 1 s).
        var objectPlyFile: File? = null
        var objectIsolationSummary: String? = null
        if (plyFileName == "laser-only.ply" && ptCount >= 200) {
            val preTable = PreScanTableSurface.loadFromFile(File(sessionDir, PreScanTableSurface.FILE_NAME))
            if (preTable != null) {
                runCatching {
                    val boxAnc = loadScanBoxAnchor(File(sessionDir, "scan_box.json"))
                    val iso = preTable.computeObjectOnlyMask(worldXyzM, ptCount, anchor = boxAnc)
                    if (iso.keptPoints >= 100) {
                        val objXyz = FloatArray(iso.keptPoints * 3)
                        var w = 0
                        var oMinZ = Float.POSITIVE_INFINITY
                        var oMaxZ = Float.NEGATIVE_INFINITY
                        for (i in 0 until ptCount) {
                            if (!iso.keepMask[i]) continue
                            val ox = worldXyzM[i * 3]
                            val oy = worldXyzM[i * 3 + 1]
                            val oz = worldXyzM[i * 3 + 2]
                            objXyz[w * 3] = ox
                            objXyz[w * 3 + 1] = oy
                            objXyz[w * 3 + 2] = oz
                            if (oz < oMinZ) oMinZ = oz
                            if (oz > oMaxZ) oMaxZ = oz
                            w++
                        }
                        val outObj = File(sessionDir, "object-only.ply")
                        writeHeightColoredPlyMm(outObj, objXyz, w, oMinZ, oMaxZ)
                        val objSplat = File(splatsDir, "object-only-${sessionDir.name}.splat")
                        runCatching { SplatExporter.writeHeightColoredSplatMm(objSplat, objXyz, w, oMinZ, oMaxZ) }
                        objectPlyFile = outObj
                        val pctRm = (100.0 * iso.removedTablePoints / iso.totalPoints.coerceAtLeast(1)).toInt()
                        objectIsolationSummary = "object-only $w pts (-$pctRm% table)"
                        runCatching { Log.i(TAG, "${sessionDir.name}: $objectIsolationSummary") }
                    }
                }.onFailure { e ->
                    runCatching { Log.w(TAG, "Companion object-only export failed; raw cloud intact", e) }
                }
            }
        }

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
            objectPlyFile = objectPlyFile,
            objectIsolationSummary = objectIsolationSummary,
        )
    }

    private fun loadScanBoxAnchor(file: File): TargetTracker3D.Anchor? {
        if (!file.isFile || file.length() < 16L) return null
        return runCatching {
            val j = org.json.JSONObject(file.readText())
            val cArr = j.optJSONArray("center_m")
            val hArr = j.optJSONArray("half_extents_m")
            val wx = cArr?.optDouble(0, Double.NaN) ?: j.optDouble("wx", Double.NaN)
            val wy = cArr?.optDouble(1, Double.NaN) ?: j.optDouble("wy", Double.NaN)
            val wz = cArr?.optDouble(2, Double.NaN) ?: j.optDouble("wz", Double.NaN)
            val hx = hArr?.optDouble(0, Double.NaN) ?: j.optDouble("half_x", Double.NaN)
            val hy = hArr?.optDouble(1, Double.NaN) ?: j.optDouble("half_y", Double.NaN)
            val hz = hArr?.optDouble(2, Double.NaN) ?: j.optDouble("half_z", Double.NaN)
            val yaw = j.optDouble("yaw_rad", 0.0)
            if (wx.isFinite() && wy.isFinite() && wz.isFinite() &&
                hx.isFinite() && hy.isFinite() && hz.isFinite() &&
                hx > 1e-3 && hy > 1e-3 && hz > 1e-3 && yaw.isFinite()
            ) {
                TargetTracker3D.Anchor(wx, wy, wz, hx, hy, hz, isLaserTarget = true, yawRad = yaw)
            } else null
        }.getOrNull()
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
     * Reads 3D world landmark coordinates `[wx0, wy0, wz0, ...]` (in metres) from `ba_object_points.ply`
     * (written by `writeBaPointsPly` in ASCII PLY format, or binary little-endian float32 PLY) for
     * BA-3D-anchored laser plane refinement. Returns `null` if missing or unreadable.
     */
    internal fun readBaPointsPlyMeters(file: File, maxPoints: Int = 24_000): FloatArray? {
        if (!file.isFile || file.length() < 32L) return null
        return runCatching {
            file.inputStream().buffered().use { ins ->
                var isBinaryLe = false
                var vertexCount = 0
                var strideBytes = 0
                var xOff = -1
                var yOff = -1
                var zOff = -1
                var inVertexElem = false
                val lineBuf = StringBuilder(128)
                fun readAsciiLine(): String? {
                    lineBuf.setLength(0)
                    while (true) {
                        val b = ins.read()
                        if (b < 0) return if (lineBuf.isEmpty()) null else lineBuf.toString()
                        if (b == '\n'.code) return lineBuf.toString()
                        if (b != '\r'.code) lineBuf.append(b.toChar())
                    }
                }
                while (true) {
                    val line = readAsciiLine() ?: return null
                    val trimmed = line.trim()
                    if (trimmed == "end_header") break
                    if (trimmed.startsWith("format ")) {
                        isBinaryLe = trimmed.contains("binary_little_endian")
                    } else if (trimmed.startsWith("element ")) {
                        val parts = trimmed.split(Regex("\\s+"))
                        if (parts.size >= 3 && parts[1] == "vertex") {
                            vertexCount = parts[2].toIntOrNull() ?: 0
                            inVertexElem = true
                        } else {
                            inVertexElem = false
                        }
                    } else if (inVertexElem && trimmed.startsWith("property ")) {
                        val parts = trimmed.split(Regex("\\s+"))
                        if (parts.size >= 3 && parts[1] != "list") {
                            val sz = when (parts[1]) {
                                "float", "float32", "int", "int32", "uint", "uint32" -> 4
                                "double", "float64" -> 8
                                "short", "int16", "ushort", "uint16" -> 2
                                "uchar", "uint8", "char", "int8" -> 1
                                else -> 0
                            }
                            if (sz > 0) {
                                when (parts[2]) {
                                    "x" -> if (sz == 4) xOff = strideBytes
                                    "y" -> if (sz == 4) yOff = strideBytes
                                    "z" -> if (sz == 4) zOff = strideBytes
                                }
                                strideBytes += sz
                            }
                        }
                    }
                }
                if (vertexCount < 10) return null
                val step = max(1, (vertexCount + maxPoints - 1) / maxPoints)
                val outCap = (vertexCount + step - 1) / step
                val out = FloatArray(outCap * 3)
                var w = 0
                if (!isBinaryLe) {
                    for (i in 0 until vertexCount) {
                        val line = readAsciiLine() ?: break
                        if (i % step != 0) continue
                        val t = line.trim()
                        val sp1 = t.indexOf(' ')
                        if (sp1 <= 0) continue
                        val sp2 = t.indexOf(' ', sp1 + 1)
                        if (sp2 <= sp1 + 1) continue
                        val sp3 = t.indexOf(' ', sp2 + 1)
                        val x = t.substring(0, sp1).toFloatOrNull() ?: continue
                        val y = t.substring(sp1 + 1, sp2).toFloatOrNull() ?: continue
                        val z = (if (sp3 > sp2 + 1) t.substring(sp2 + 1, sp3) else t.substring(sp2 + 1)).toFloatOrNull()
                            ?: continue
                        if (x.isFinite() && y.isFinite() && z.isFinite() && w < outCap) {
                            out[w * 3] = x
                            out[w * 3 + 1] = y
                            out[w * 3 + 2] = z
                            w++
                        }
                    }
                } else {
                    if (strideBytes < 12 || xOff < 0 || yOff < 0 || zOff < 0) return null
                    val rec = ByteArray(strideBytes)
                    val bb = ByteBuffer.wrap(rec).order(ByteOrder.LITTLE_ENDIAN)
                    for (i in 0 until vertexCount) {
                        var read = 0
                        while (read < strideBytes) {
                            val r = ins.read(rec, read, strideBytes - read)
                            if (r <= 0) break
                            read += r
                        }
                        if (read < strideBytes) break
                        if (i % step != 0) continue
                        val x = bb.getFloat(xOff)
                        val y = bb.getFloat(yOff)
                        val z = bb.getFloat(zOff)
                        if (x.isFinite() && y.isFinite() && z.isFinite() && w < outCap) {
                            out[w * 3] = x
                            out[w * 3 + 1] = y
                            out[w * 3 + 2] = z
                            w++
                        }
                    }
                }
                if (w < 10) null else if (w == outCap) out else out.copyOf(w * 3)
            }
        }.getOrNull()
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

    private class TwistCsvIndices(
        val iFy: Int,
        val iCy: Int,
        val iOmX: Int,
        val iOmY: Int,
        val iOmZ: Int,
        val iVelX: Int,
        val iVelY: Int,
        val iVelZ: Int,
        val iSkew: Int,
    ) {
        val available: Boolean =
            iFy >= 0 && iCy >= 0 && iOmX >= 0 && iOmY >= 0 && iOmZ >= 0 &&
                iVelX >= 0 && iVelY >= 0 && iVelZ >= 0 && iSkew >= 0

        fun parse(cols: List<String>, fallbackH: Int, dist: DoubleArray?): LaserRollingShutter.FrameTwist? {
            if (!available) return null
            val skew = cols.getOrNull(iSkew)?.trim()?.toDoubleOrNull() ?: return null
            if (!skew.isFinite() || skew < 0.0005) return null
            val fy = cols.getOrNull(iFy)?.trim()?.toDoubleOrNull() ?: return null
            val cy = cols.getOrNull(iCy)?.trim()?.toDoubleOrNull() ?: return null
            val ox = cols.getOrNull(iOmX)?.trim()?.toDoubleOrNull() ?: return null
            val oy = cols.getOrNull(iOmY)?.trim()?.toDoubleOrNull() ?: return null
            val oz = cols.getOrNull(iOmZ)?.trim()?.toDoubleOrNull() ?: return null
            val vx = cols.getOrNull(iVelX)?.trim()?.toDoubleOrNull() ?: return null
            val vy = cols.getOrNull(iVelY)?.trim()?.toDoubleOrNull() ?: return null
            val vz = cols.getOrNull(iVelZ)?.trim()?.toDoubleOrNull() ?: return null
            return LaserRollingShutter.FrameTwist.create(
                skewSec = skew,
                omegaX = ox, omegaY = oy, omegaZ = oz,
                velX = vx, velY = vy, velZ = vz,
                fy = fy, cy = cy, frameHeight = fallbackH, dist = dist,
            )
        }

        companion object {
            fun fromHeader(hdr: List<String>) = TwistCsvIndices(
                iFy = hdr.indexOf("fy"),
                iCy = hdr.indexOf("cy"),
                iOmX = hdr.indexOf("omega_x"),
                iOmY = hdr.indexOf("omega_y"),
                iOmZ = hdr.indexOf("omega_z"),
                iVelX = hdr.indexOf("vel_x"),
                iVelY = hdr.indexOf("vel_y"),
                iVelZ = hdr.indexOf("vel_z"),
                iSkew = hdr.indexOf("skew_s"),
            )
        }
    }

    private fun readLaserImgSrcHeight(sessionDir: File): Int {
        val info = File(File(sessionDir, "laser_img"), "info.json")
        if (!info.isFile) return 0
        return runCatching {
            Regex(""""src_h"\s*:\s*(\d+)""").find(info.readText())
                ?.groupValues?.get(1)?.toIntOrNull() ?: 0
        }.getOrDefault(0)
    }

    private fun loadSessionDistCoeffs(sessionDir: File, filesDir: File?): DoubleArray? {
        val candidates = listOfNotNull(
            File(sessionDir, "live_intrinsics.json"),
            filesDir?.let { File(it, "live_intrinsics.json") },
        )
        for (f in candidates) {
            if (!f.isFile) continue
            val parsed = runCatching {
                val m = Regex(""""dist"\s*:\s*\[\s*([^\]]+)]""").find(f.readText()) ?: return@runCatching null
                val parts = m.groupValues[1].split(',')
                if (parts.size < 4) return@runCatching null
                DoubleArray(5) { idx -> parts.getOrNull(idx)?.trim()?.toDoubleOrNull() ?: 0.0 }
            }.getOrNull()
            if (parsed != null) return parsed
        }
        return null
    }
}
