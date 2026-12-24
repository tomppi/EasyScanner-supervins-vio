package com.rawmechatronics.easyscanner

import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Live Board-Free **3D VIO-Orbit + 6-DoF Global BA** laser-plane self-calibrator.
 *
 * Uses [VioLaserPlaneRefiner.refineLiveOrbit] directly during **Refit Plane** on pure
 * Stereo-UW-VIO camera poses `(R_i, t_i)` and undistorted Wide laser rays `(rx, ry)` — with
 * **zero dependence on sparse live VIO feature landmarks**.
 *
 * To eliminate live VIO drift (`5–15 mm` across a multi-angle handheld orbit), every buffered
 * frame records its exact VIO timestamp (`vioTsSec`) so each solve retroactively applies:
 * 1. **Instant live 6-DoF Pose-Graph deltas** (`exportPoseGraphDeltas6DoF`) while orbiting, and
 * 2. **Automatic pure-visual 6-DoF Global BA** (`solveFastLiveGlobalBaSnapshot`, exact `1.000x`
 *    calibrated Stereo-UW scale, `use_laser_depth = false`) once `>= 3` viewing sectors spanning
 *    `>= 75°` are captured — locking the physical laser plane to sub-millimetre accuracy right
 *    inside `Refit Plane` before scanning begins.
 */
class VioOrbitLaserCalibrator {

    /** Fast live 6-DoF Global BA bundle: trajectory deltas + globally-adjusted 3D world landmarks (m). */
    data class FastBaBundle(
        val deltas6DoF: DoubleArray,
        val pointsWorldM: FloatArray? = null,
    )

    data class Status(
        val framesAccepted: Int,
        val sectorsPopulated: Int,
        val requiredSectors: Int,
        val azimuthSpanDeg: Double,
        val requiredSpanDeg: Double,
        val alignErrorMm: Double,
        val solving: Boolean,
        val baSolving: Boolean = false,
        val baPolished: Boolean = false,
        val locked: AutoLaserPlane.PlaneModel?,
        val rejectReason: String = "",
        val lastSolveDiag: String = "",
    )

    internal class OrbitFrame(
        val vioTsSec: Double,
        val pose: RigidPose,
        val rx: FloatArray,
        val ry: FloatArray,
        val azDeg: Double,
        val sector: Int,
        val rsTwist: LaserRollingShutter.FrameTwist? = null,
    )

    private val lock = Any()
    private val sectorFrames = Array(NUM_SECTORS) { ArrayList<OrbitFrame>(MAX_FRAMES_PER_SECTOR) }
    private var framesIngested = 0
    private var lastSolveFramesIngested = 0
    private var lastRebootEpoch = -1
    private var lastSolveDispatchNs = 0L
    private var lastBaAttemptNs = 0L
    private var lastBaSpanDeg = 0.0
    private var lastLockedWasBa = false
    private var lastLockedWasBa3d = false
    private var lastAzDegAccepted = Double.NaN
    private var lastCamX = Double.NaN
    private var lastCamY = Double.NaN
    private var lastCamZ = Double.NaN
    @Volatile private var lastSolveDiagText: String = ""

    private val solveGen = AtomicInteger(0)
    private val solveInFlight = AtomicBoolean(false)
    private val baInFlight = AtomicBoolean(false)
    private val solverExecutor = Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLaserPrime("es-vio-orbit-calib", 4)
                }
            }
            r.run()
        }, "es-vio-orbit-calib").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }

    @Volatile
    var lockedPlane: AutoLaserPlane.PlaneModel? = null
        private set

    @Volatile
    var lastStatus: Status = Status(
        framesAccepted = 0,
        sectorsPopulated = 0,
        requiredSectors = MIN_SECTORS_TO_SOLVE,
        azimuthSpanDeg = 0.0,
        requiredSpanDeg = MIN_SPAN_DEG_TO_SOLVE,
        alignErrorMm = Double.NaN,
        solving = false,
        baSolving = false,
        baPolished = false,
        locked = null,
        rejectReason = "idle",
        lastSolveDiag = "",
    )
        private set

    fun reset() {
        solveGen.incrementAndGet()
        synchronized(lock) {
            for (b in sectorFrames) b.clear()
            framesIngested = 0
            lastSolveFramesIngested = 0
            lastSolveDispatchNs = 0L
            lastBaAttemptNs = 0L
            lastBaSpanDeg = 0.0
            lastLockedWasBa = false
            lastLockedWasBa3d = false
            lastAzDegAccepted = Double.NaN
            lastCamX = Double.NaN
            lastCamY = Double.NaN
            lastCamZ = Double.NaN
        }
        lastSolveDiagText = ""
        lockedPlane = null
        lastStatus = Status(
            framesAccepted = 0,
            sectorsPopulated = 0,
            requiredSectors = MIN_SECTORS_TO_SOLVE,
            azimuthSpanDeg = 0.0,
            requiredSpanDeg = MIN_SPAN_DEG_TO_SOLVE,
            alignErrorMm = Double.NaN,
            solving = false,
            baSolving = false,
            baPolished = false,
            locked = null,
            rejectReason = "idle",
            lastSolveDiag = "",
        )
    }

    fun close() {
        solveGen.incrementAndGet()
        runCatching { solverExecutor.shutdownNow() }
    }

    private fun handleVioReboot(vioRebootEpoch: Int) {
        if (lastRebootEpoch >= 0 && vioRebootEpoch != lastRebootEpoch) {
            val prevLocked = lockedPlane
            val prevWasBa = synchronized(lock) { lastLockedWasBa }
            reset()
            if (prevLocked != null && prevLocked.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                lockedPlane = prevLocked
                synchronized(lock) { lastLockedWasBa = prevWasBa }
                updateStatusSnapshot(alignErrorMm = prevLocked.residualMadMm, rejectReason = "restored_after_reboot")
            }
        }
        lastRebootEpoch = vioRebootEpoch
    }

    /**
     * Ingests one live camera frame (Wide `world -> camera` pose + exact VIO timestamp + raw Wide
     * laser pixels) and asynchronously dispatches [VioLaserPlaneRefiner.refineLiveOrbit] once
     * multi-angle 3D coverage (`>= 3` azimuth sectors spanning `>= 60°`) has been accumulated.
     *
     * Never blocks the 30 fps camera thread. Returns the latest solved `SOURCE_VIO_ORBIT` plane.
     */
    fun feed(
        poseWorldToCam: RigidPose,
        widePx: FloatArray,
        wideOffset: Int,
        wideCount: Int,
        wideCam: StereoLaserTriangulator.CameraModel,
        vioTsSec: Double = Double.NaN,
        seedPlane: AutoLaserPlane.PlaneModel? = null,
        vioRebootEpoch: Int = 0,
        motionAcceptable: Boolean = true,
        rsTwist: LaserRollingShutter.FrameTwist? = null,
        asyncSolve: Boolean = true,
        poseGraphDeltas6DoFProvider: (() -> DoubleArray?)? = null,
        fastGlobalBaDeltas6DoFProvider: (() -> DoubleArray?)? = null,
        fastGlobalBaProvider: (() -> FastBaBundle?)? = null,
        onSolved: ((AutoLaserPlane.PlaneModel) -> Unit)? = null,
    ): AutoLaserPlane.PlaneModel? {
        handleVioReboot(vioRebootEpoch)
        val curLocked = lockedPlane
        if (!motionAcceptable) {
            updateStatusSnapshot(rejectReason = "motion_fast")
            return curLocked
        }
        if (wideCount < MIN_LASER_PX || wideOffset < 0 || wideOffset + wideCount * 2 > widePx.size) {
            updateStatusSnapshot(rejectReason = "few_laser_px")
            return curLocked
        }
        val r = poseWorldToCam.r
        val t = poseWorldToCam.t
        if (r.size < 9 || t.size < 3 || !t[0].isFinite() || !t[1].isFinite() || !t[2].isFinite()) {
            return curLocked
        }
        val azHoriz = hypot(r[6], r[7])
        if (!azHoriz.isFinite() || azHoriz < 0.18) {
            updateStatusSnapshot(rejectReason = "pointing_straight_down")
            return curLocked
        }
        val azRad = atan2(r[7], r[6])
        var azDeg = Math.toDegrees(azRad)
        if (azDeg < 0.0) azDeg += 360.0
        val sector = ((azDeg / (360.0 / NUM_SECTORS)).toInt()).coerceIn(0, NUM_SECTORS - 1)

        // Camera center in world (metres): C_w = -R^T * t
        val camX = -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2])
        val camY = -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2])
        val camZ = -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2])
        if (!camX.isFinite() || !camY.isFinite() || !camZ.isFinite()) return curLocked

        // Light spatial/angular dedup so hovering in one spot doesn't flood one sector with duplicates.
        synchronized(lock) {
            if (lastCamX.isFinite() && lastAzDegAccepted.isFinite()) {
                val moveM = sqrt(
                    (camX - lastCamX) * (camX - lastCamX) +
                        (camY - lastCamY) * (camY - lastCamY) +
                        (camZ - lastCamZ) * (camZ - lastCamZ),
                )
                var dAz = abs(azDeg - lastAzDegAccepted)
                if (dAz > 180.0) dAz = 360.0 - dAz
                if (moveM < MIN_MOVE_BETWEEN_FRAMES_M && dAz < MIN_AZ_STEP_DEG && sectorFrames[sector].size >= 4) {
                    return curLocked
                }
            }
        }

        // Undistort evenly-spaced laser pixels into normalized camera rays (rx, ry).
        val sampleCount = min(wideCount, MAX_RAYS_PER_FRAME)
        val rx = FloatArray(sampleCount)
        val ry = FloatArray(sampleCount)
        val norm = DoubleArray(2)
        var nValid = 0
        for (s in 0 until sampleCount) {
            val i = if (wideCount <= MAX_RAYS_PER_FRAME || sampleCount <= 1) {
                s
            } else {
                ((s.toLong() * (wideCount - 1)) / (sampleCount - 1)).toInt()
            }
            val u = widePx[wideOffset + i * 2].toDouble()
            val v = widePx[wideOffset + i * 2 + 1].toDouble()
            if (u.isFinite() && v.isFinite()) {
                StereoLaserTriangulator.undistortPixel(u, v, wideCam, norm)
                val x = norm[0]; val y = norm[1]
                if (x.isFinite() && y.isFinite() && abs(x) <= 1.3 && abs(y) <= 1.1) {
                    rx[nValid] = x.toFloat()
                    ry[nValid] = y.toFloat()
                    nValid++
                }
            }
        }
        if (nValid < MIN_LASER_PX) {
            updateStatusSnapshot(rejectReason = "few_valid_rays")
            return curLocked
        }
        val frame = OrbitFrame(
            vioTsSec = vioTsSec,
            pose = RigidPose(r.copyOf(9), t.copyOf(3)),
            rx = if (nValid == sampleCount) rx else rx.copyOf(nValid),
            ry = if (nValid == sampleCount) ry else ry.copyOf(nValid),
            azDeg = azDeg,
            sector = sector,
            rsTwist = rsTwist,
        )

        var readyToSolve = false
        var wantGlobalBa = false
        synchronized(lock) {
            val bucket = sectorFrames[sector]
            if (bucket.size < MAX_FRAMES_PER_SECTOR) {
                bucket.add(frame)
            } else {
                // FIFO per sector so stale pre-drift frames age out cleanly instead of sticking forever.
                bucket.removeAt(0)
                bucket.add(frame)
            }
            framesIngested++
            lastAzDegAccepted = azDeg
            lastCamX = camX; lastCamY = camY; lastCamZ = camZ

            val totalStored = sectorFrames.sumOf { it.size }
            val popSectors = sectorFrames.count { it.size >= MIN_FRAMES_PER_SECTOR }
            val spanDeg = computeSectorAzimuthSpanLocked()
            val nowNs = System.nanoTime()
            val elapsedOk = !asyncSolve || lastSolveDispatchNs == 0L ||
                (nowNs - lastSolveDispatchNs) >= SOLVE_INTERVAL_NS
            val newFramesOk = lastSolveFramesIngested == 0 ||
                (framesIngested - lastSolveFramesIngested) >= MIN_NEW_FRAMES_BETWEEN_SOLVES

            val curGoodBa = lastLockedWasBa && lockedPlane?.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD
            val baEligible = (fastGlobalBaProvider != null || fastGlobalBaDeltas6DoFProvider != null) &&
                vioTsSec.isFinite() &&
                totalStored >= MIN_FRAMES_FOR_BA &&
                popSectors >= MIN_SECTORS_FOR_BA &&
                spanDeg >= MIN_SPAN_DEG_FOR_BA &&
                (lastBaAttemptNs == 0L || (nowNs - lastBaAttemptNs) >= BA_COOLDOWN_NS) &&
                (!curGoodBa || spanDeg >= lastBaSpanDeg + BA_RETRIGGER_SPAN_GROWTH_DEG)

            if (baEligible) {
                readyToSolve = true
                wantGlobalBa = true
                lastSolveDispatchNs = nowNs
                lastBaAttemptNs = nowNs
                lastBaSpanDeg = spanDeg
                lastSolveFramesIngested = framesIngested
            } else if (totalStored >= MIN_TOTAL_FRAMES_TO_SOLVE &&
                popSectors >= MIN_SECTORS_TO_SOLVE &&
                spanDeg >= MIN_SPAN_DEG_TO_SOLVE &&
                elapsedOk && newFramesOk && !curGoodBa
            ) {
                readyToSolve = true
                lastSolveDispatchNs = nowNs
                lastSolveFramesIngested = framesIngested
            }
        }

        if (readyToSolve) {
            val effectiveSeed = lockedPlane ?: seedPlane
            if (!asyncSolve) {
                val solved = runSolveSync(
                    seed = effectiveSeed,
                    wantGlobalBa = wantGlobalBa,
                    poseGraphDeltas6DoFProvider = poseGraphDeltas6DoFProvider,
                    fastGlobalBaDeltas6DoFProvider = fastGlobalBaDeltas6DoFProvider,
                    fastGlobalBaProvider = fastGlobalBaProvider,
                )
                if (solved != null) onSolved?.invoke(solved)
            } else if (solveInFlight.compareAndSet(false, true)) {
                val genAtDispatch = solveGen.get()
                if (wantGlobalBa) baInFlight.set(true)
                updateStatusSnapshot(
                    solving = true,
                    baSolving = wantGlobalBa,
                    rejectReason = if (wantGlobalBa) "solving_ba" else "solving",
                )
                runCatching {
                    solverExecutor.execute {
                        try {
                            val solved = runSolveSync(
                                seed = effectiveSeed,
                                expectedGen = genAtDispatch,
                                wantGlobalBa = wantGlobalBa,
                                poseGraphDeltas6DoFProvider = poseGraphDeltas6DoFProvider,
                                fastGlobalBaDeltas6DoFProvider = fastGlobalBaDeltas6DoFProvider,
                                fastGlobalBaProvider = fastGlobalBaProvider,
                            )
                            if (solved != null && solveGen.get() == genAtDispatch) {
                                onSolved?.invoke(solved)
                            }
                        } finally {
                            baInFlight.set(false)
                            solveInFlight.set(false)
                            updateStatusSnapshot(solving = false, baSolving = false)
                        }
                    }
                }.onFailure {
                    baInFlight.set(false)
                    solveInFlight.set(false)
                }
            }
        } else {
            updateStatusSnapshot(rejectReason = if (lastSolveDiagText.isNotEmpty()) lastStatus.rejectReason else "orbiting")
        }
        return lockedPlane
    }

    /**
     * Triggers an immediate background 6-DoF Global Visual BA + laser-plane solve on all currently
     * buffered orbit frames (e.g. from a manual "Solve Plane (BA)" button).
     */
    fun triggerGlobalBaSolveAsync(
        seedPlane: AutoLaserPlane.PlaneModel? = null,
        poseGraphDeltas6DoFProvider: (() -> DoubleArray?)? = null,
        fastGlobalBaDeltas6DoFProvider: (() -> DoubleArray?)? = null,
        fastGlobalBaProvider: (() -> FastBaBundle?)? = null,
        onSolved: ((AutoLaserPlane.PlaneModel) -> Unit)? = null,
    ): Boolean {
        val total = synchronized(lock) { sectorFrames.sumOf { it.size } }
        if (total < MIN_TOTAL_FRAMES_TO_SOLVE) return false
        if (!solveInFlight.compareAndSet(false, true)) return false
        val genAtDispatch = solveGen.get()
        val effectiveSeed = lockedPlane ?: seedPlane
        baInFlight.set(true)
        synchronized(lock) { lastBaAttemptNs = System.nanoTime() }
        updateStatusSnapshot(solving = true, baSolving = true, rejectReason = "solving_ba")
        runCatching {
            solverExecutor.execute {
                try {
                    val solved = runSolveSync(
                        seed = effectiveSeed,
                        expectedGen = genAtDispatch,
                        wantGlobalBa = true,
                        manualBaRequest = true,
                        poseGraphDeltas6DoFProvider = poseGraphDeltas6DoFProvider,
                        fastGlobalBaDeltas6DoFProvider = fastGlobalBaDeltas6DoFProvider,
                        fastGlobalBaProvider = fastGlobalBaProvider,
                    )
                    if (solved != null && solveGen.get() == genAtDispatch) {
                        onSolved?.invoke(solved)
                    }
                } finally {
                    baInFlight.set(false)
                    solveInFlight.set(false)
                    updateStatusSnapshot(solving = false, baSolving = false)
                }
            }
        }.onFailure {
            baInFlight.set(false)
            solveInFlight.set(false)
            return false
        }
        return true
    }

    /** Synchronously runs [VioLaserPlaneRefiner.refineLiveOrbit] on all buffered frames (useful for tests & final solve). */
    fun solveNow(
        seedPlane: AutoLaserPlane.PlaneModel? = null,
        deltas6DoF: DoubleArray? = null,
        fromGlobalBa: Boolean = false,
        baPointsWorldM: FloatArray? = null,
    ): AutoLaserPlane.PlaneModel? = runSolveSync(
        seed = lockedPlane ?: seedPlane,
        wantGlobalBa = fromGlobalBa && deltas6DoF != null,
        manualBaRequest = fromGlobalBa && deltas6DoF != null,
        poseGraphDeltas6DoFProvider = if (!fromGlobalBa && deltas6DoF != null) ({ deltas6DoF }) else null,
        fastGlobalBaProvider = if (fromGlobalBa && deltas6DoF != null) ({ FastBaBundle(deltas6DoF, baPointsWorldM) }) else null,
    )

    private fun runSolveSync(
        seed: AutoLaserPlane.PlaneModel?,
        expectedGen: Int = solveGen.get(),
        wantGlobalBa: Boolean = false,
        manualBaRequest: Boolean = false,
        poseGraphDeltas6DoFProvider: (() -> DoubleArray?)? = null,
        fastGlobalBaDeltas6DoFProvider: (() -> DoubleArray?)? = null,
        fastGlobalBaProvider: (() -> FastBaBundle?)? = null,
    ): AutoLaserPlane.PlaneModel? {
        val snapshot: List<OrbitFrame> = synchronized(lock) {
            val out = ArrayList<OrbitFrame>(192)
            for (b in sectorFrames) out.addAll(b)
            out
        }
        if (snapshot.size < MIN_TOTAL_FRAMES_TO_SOLVE) return null

        var deltas6: List<VioLoopTrajectoryPolisher.KeyframeDelta6DoF> = emptyList()
        var rawDeltasPacked: DoubleArray? = null
        var baPointsWorldM: FloatArray? = null
        var usedBa = false
        if (wantGlobalBa && (fastGlobalBaProvider != null || fastGlobalBaDeltas6DoFProvider != null)) {
            val bundle = if (fastGlobalBaProvider != null) {
                runCatching { fastGlobalBaProvider.invoke() }.getOrNull()
            } else {
                runCatching { fastGlobalBaDeltas6DoFProvider?.invoke() }.getOrNull()?.let { FastBaBundle(it, null) }
            }
            if (solveGen.get() != expectedGen) return null
            val parsedBa = VioLoopTrajectoryPolisher.parseDeltas6DoF(bundle?.deltas6DoF)
            if (parsedBa.size >= 2) {
                deltas6 = parsedBa
                rawDeltasPacked = bundle?.deltas6DoF
                baPointsWorldM = bundle?.pointsWorldM
                usedBa = true
            }
        }
        if (deltas6.size < 2 && poseGraphDeltas6DoFProvider != null) {
            val packedGraph = runCatching { poseGraphDeltas6DoFProvider.invoke() }.getOrNull()
            val parsedGraph = VioLoopTrajectoryPolisher.parseDeltas6DoF(packedGraph)
            if (parsedGraph.size >= 2) {
                deltas6 = parsedGraph
                rawDeltasPacked = packedGraph
            }
        }

        val allowWide = lockedPlane == null || usedBa
        val diagSb = StringBuilder()

        var usedNativeOrbit = false
        var seedProjEmptyNative = false
        var ref: VioLaserPlaneRefiner.RefinementResult? = null

        if (VioLaserPlaneRefiner.hasNativePlaneRefiner) {
            runCatching {
                val nF = snapshot.size
                val poses12 = DoubleArray(nF * 12)
                val tsArr = DoubleArray(nF)
                val rayCounts = IntArray(nF)
                var totalRays = 0
                for (i in 0 until nF) {
                    val f = snapshot[i]
                    System.arraycopy(f.pose.r, 0, poses12, i * 12, 9)
                    System.arraycopy(f.pose.t, 0, poses12, i * 12 + 9, 3)
                    tsArr[i] = f.vioTsSec
                    rayCounts[i] = f.rx.size
                    totalRays += f.rx.size
                }
                val allRx = FloatArray(totalRays)
                val allRy = FloatArray(totalRays)
                var cur = 0
                for (i in 0 until nF) {
                    val f = snapshot[i]
                    val c = rayCounts[i]
                    if (c > 0) {
                        System.arraycopy(f.rx, 0, allRx, cur, c)
                        System.arraycopy(f.ry, 0, allRy, cur, c)
                        cur += c
                    }
                }
                val twists15 = VioLaserPlaneRefiner.packTwists15OrNull(snapshot.map { it.rsTwist })
                val seed4 = if (seed != null) {
                    doubleArrayOf(seed.nx, seed.ny, seed.nz, seed.dMm)
                } else null
                val out26 = DoubleArray(26)
                val diagHolder = arrayOfNulls<String>(1)
                val status = NativeLib.nativeVioOrbitSolvePlane(
                    numFrames = nF,
                    framePoses12 = poses12,
                    frameTimestampsSec = tsArr,
                    allRaysRx = allRx,
                    allRaysRy = allRy,
                    frameRayCounts = rayCounts,
                    frameTwists15 = twists15,
                    seedPlane4 = seed4,
                    deltas6DoF8 = rawDeltasPacked,
                    baPointsWorldM = baPointsWorldM,
                    allowWideBootstrap = allowWide,
                    outResult26 = out26,
                    outDiag1 = diagHolder,
                )
                if (status != -1) {
                    usedNativeOrbit = true
                    val dStr = diagHolder[0].orEmpty()
                    if (status == -2) {
                        seedProjEmptyNative = true
                        lastSolveDiagText = dStr.ifEmpty { "seed_proj_empty(0)" }
                    } else {
                        if (dStr.isNotEmpty()) diagSb.append(dStr)
                        if (status == 1) {
                            ref = VioLaserPlaneRefiner.unpackRefinementResult26(out26)
                        }
                    }
                }
            }
        }

        if (seedProjEmptyNative) {
            updateStatusSnapshot(rejectReason = "seed_proj_empty")
            return null
        }

        if (!usedNativeOrbit) {
            val resolvedSeed = seed ?: estimateAdaptiveColdSeed(snapshot)
            val inputs = buildInputFrames(snapshot, resolvedSeed, deltas6)
            if (inputs.size < MIN_TOTAL_FRAMES_TO_SOLVE) {
                lastSolveDiagText = "seed_proj_empty(${inputs.size})"
                updateStatusSnapshot(rejectReason = "seed_proj_empty")
                return null
            }
            ref = runCatching {
                VioLaserPlaneRefiner.refineLiveOrbit(
                    inputs,
                    allowWideBootstrap = allowWide,
                    diagOut = diagSb,
                    baPointsWorldM = baPointsWorldM,
                )
            }.getOrNull()
        }
        if (solveGen.get() != expectedGen) return null

        val baAnchored = usedBa && (ref?.baAnchorHits ?: 0) >= VioLaserPlaneRefiner.MIN_BA_ANCHORS
        val modeTag = when {
            baAnchored -> "BA3D(${deltas6.size},a=${ref?.baAnchorHits ?: 0})"
            usedBa -> "BA(${deltas6.size})"
            deltas6.size >= 2 -> "PG(${deltas6.size})"
            else -> "RAW"
        }
        if (ref == null) {
            lastSolveDiagText = "$modeTag:${diagSb.ifEmpty { "null" }}"
            updateStatusSnapshot(rejectReason = "need_3d_object_orbit")
            return null
        }

        val candidate = ref.refinedPlane
        val prev = lockedPlane
        val gradeNotWorse = prev == null || candidate.qualityGrade().ordinal <= prev.qualityGrade().ordinal
        val shouldAccept = when {
            prev == null -> true
            // First genuinely BA-3D-anchored solve (or explicit manual Solve BA tap) pulls (yaw, B)
            // out of any unanchored convex canyon to true 1.000x stereo scale without downgrading to BAD.
            baAnchored && !lastLockedWasBa3d && candidate.qualityGrade() != AutoLaserPlane.QualityGrade.BAD -> true
            manualBaRequest && usedBa && candidate.qualityGrade() != AutoLaserPlane.QualityGrade.BAD &&
                (baAnchored || candidate.residualMadMm <= prev.residualMadMm + 0.45) -> true
            baAnchored && gradeNotWorse && candidate.residualMadMm <= prev.residualMadMm + 0.25 -> true
            usedBa && !lastLockedWasBa && gradeNotWorse && candidate.residualMadMm <= prev.residualMadMm + 0.15 -> true
            !usedBa && lastLockedWasBa && prev.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD -> false
            !baAnchored && lastLockedWasBa3d && prev.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD -> false
            candidate.qualityGrade().ordinal < prev.qualityGrade().ordinal -> true
            candidate.qualityGrade() == prev.qualityGrade() &&
                (candidate.residualMadMm <= prev.residualMadMm + 0.08 ||
                    (candidate.azimuthSpanDeg.isFinite() && prev.azimuthSpanDeg.isFinite() &&
                        candidate.azimuthSpanDeg > prev.azimuthSpanDeg + 15.0 &&
                        candidate.residualMadMm <= 1.8)) -> true
            else -> false
        }
        if (shouldAccept) {
            lockedPlane = candidate
            if (usedBa) {
                synchronized(lock) {
                    lastLockedWasBa = true
                    if (baAnchored) lastLockedWasBa3d = true
                }
            }
        }
        lastSolveDiagText = "$modeTag:$diagSb"
        updateStatusSnapshot(
            alignErrorMm = if (shouldAccept) ref.refinedErrorMm else (prev?.residualMadMm ?: ref.refinedErrorMm),
            rejectReason = if (shouldAccept) "ok(${candidate.qualityGrade().label},$modeTag)" else "keep_prev($modeTag)",
        )
        return if (shouldAccept) candidate else null
    }

    private fun buildInputFrames(
        frames: List<OrbitFrame>,
        seed: AutoLaserPlane.PlaneModel,
        deltas6: List<VioLoopTrajectoryPolisher.KeyframeDelta6DoF>,
    ): List<VioLaserPlaneRefiner.InputFrame> {
        val nx = seed.nx.toFloat()
        val ny = seed.ny.toFloat()
        val nz = seed.nz.toFloat()
        val negDM = (-seed.dMm * 0.001).toFloat()
        val out = ArrayList<VioLaserPlaneRefiner.InputFrame>(frames.size)
        val hasDeltas = deltas6.size >= 2
        val pose16 = DoubleArray(16)
        val rsTmp = DoubleArray(3)
        for (f in frames) {
            val n = f.rx.size
            val pts = FloatArray(n * 3)
            val tw = f.rsTwist
            var w = 0
            for (i in 0 until n) {
                val x = f.rx[i]; val y = f.ry[i]
                val den = nx * x + ny * y + nz
                if (!den.isFinite() || den <= 0.03f) continue
                val z = negDM / den
                if (!z.isFinite() || z < 0.07f || z > 1.20f) continue
                if (tw != null) {
                    val dt = tw.rowDtFromPreRsNorm(x.toDouble(), y.toDouble())
                    tw.forwardPreRsToMid((x * z).toDouble(), (y * z).toDouble(), z.toDouble(), dt, 1.0, rsTmp)
                    pts[w * 3] = rsTmp[0].toFloat()
                    pts[w * 3 + 1] = rsTmp[1].toFloat()
                    pts[w * 3 + 2] = rsTmp[2].toFloat()
                } else {
                    pts[w * 3] = x * z
                    pts[w * 3 + 1] = y * z
                    pts[w * 3 + 2] = z
                }
                w++
            }
            if (w >= MIN_LASER_PX) {
                val effPose = if (hasDeltas && f.vioTsSec.isFinite()) {
                    applyDelta6DoF(f.pose, f.vioTsSec, deltas6, pose16)
                } else {
                    f.pose
                }
                out.add(VioLaserPlaneRefiner.InputFrame(effPose, if (w == n) pts else pts.copyOf(w * 3), tw))
            }
        }
        return out
    }

    private fun computeSectorAzimuthSpanLocked(): Double {
        val azs = ArrayList<Double>(128)
        for (b in sectorFrames) {
            if (b.size < MIN_FRAMES_PER_SECTOR) continue
            for (f in b) azs.add(f.azDeg)
        }
        if (azs.size < 2) return 0.0
        var maxSpan = 0.0
        for (i in azs.indices) {
            val ai = azs[i]
            for (j in i + 1 until azs.size) {
                var d = abs(ai - azs[j])
                if (d > 180.0) d = 360.0 - d
                if (d > maxSpan) maxSpan = d
            }
        }
        return maxSpan
    }

    private fun updateStatusSnapshot(
        alignErrorMm: Double = lastStatus.alignErrorMm,
        solving: Boolean = solveInFlight.get(),
        baSolving: Boolean = baInFlight.get(),
        rejectReason: String = lastStatus.rejectReason,
    ) {
        val total: Int
        val sectors: Int
        val span: Double
        val baDone: Boolean
        synchronized(lock) {
            total = sectorFrames.sumOf { it.size }
            sectors = sectorFrames.count { it.size >= MIN_FRAMES_PER_SECTOR }
            span = computeSectorAzimuthSpanLocked()
            baDone = lastLockedWasBa
        }
        lastStatus = Status(
            framesAccepted = total,
            sectorsPopulated = sectors,
            requiredSectors = MIN_SECTORS_TO_SOLVE,
            azimuthSpanDeg = span,
            requiredSpanDeg = MIN_SPAN_DEG_TO_SOLVE,
            alignErrorMm = alignErrorMm,
            solving = solving,
            baSolving = baSolving,
            baPolished = baDone,
            locked = lockedPlane,
            rejectReason = rejectReason,
            lastSolveDiag = lastSolveDiagText,
        )
    }

    companion object {
        private const val NUM_SECTORS = 12
        private const val MAX_FRAMES_PER_SECTOR = 16
        private const val MIN_FRAMES_PER_SECTOR = 3
        private const val MIN_SECTORS_TO_SOLVE = 3
        private const val MIN_SPAN_DEG_TO_SOLVE = 60.0
        private const val MIN_TOTAL_FRAMES_TO_SOLVE = 20
        private const val MIN_SECTORS_FOR_BA = 3
        private const val MIN_SPAN_DEG_FOR_BA = 75.0
        private const val MIN_FRAMES_FOR_BA = 28
        private const val BA_COOLDOWN_NS = 6_000_000_000L
        private const val BA_RETRIGGER_SPAN_GROWTH_DEG = 45.0
        private const val MIN_LASER_PX = 18
        private const val MAX_RAYS_PER_FRAME = 160
        private const val MIN_MOVE_BETWEEN_FRAMES_M = 0.012
        private const val MIN_AZ_STEP_DEG = 3.0
        private const val MIN_NEW_FRAMES_BETWEEN_SOLVES = 6
        private const val SOLVE_INTERVAL_NS = 1_100_000_000L

        internal fun applyDelta6DoF(
            pose: RigidPose,
            tsSec: Double,
            deltas6: List<VioLoopTrajectoryPolisher.KeyframeDelta6DoF>,
            scratch16: DoubleArray = DoubleArray(16),
        ): RigidPose {
            val r = pose.r
            val t = pose.t
            scratch16[0] = r[0]; scratch16[1] = r[1]; scratch16[2] = r[2]; scratch16[3] = t[0]
            scratch16[4] = r[3]; scratch16[5] = r[4]; scratch16[6] = r[5]; scratch16[7] = t[1]
            scratch16[8] = r[6]; scratch16[9] = r[7]; scratch16[10] = r[8]; scratch16[11] = t[2]
            scratch16[12] = 0.0; scratch16[13] = 0.0; scratch16[14] = 0.0; scratch16[15] = 1.0
            val d = VioLoopTrajectoryPolisher.interpolateDelta6DoF(deltas6, tsSec)
            val m = VioLoopTrajectoryPolisher.applyDelta6DoFToWorldToCamera16(scratch16, d)
            return RigidPose.fromRowMajor16(m, 1.0) ?: pose
        }

        /** Clean generic vertical-stripe seed (`B = 50 mm, yaw = 0°`) when no prior plane exists. */
        fun defaultSeedPlane(): AutoLaserPlane.PlaneModel = AutoLaserPlane.PlaneModel(
            nx = 1.0,
            ny = 0.0,
            nz = 0.0,
            dMm = -50.0,
            residualMadMm = 1.0,
            inlierCount = 100,
            zSpanMm = 200.0,
            source = AutoLaserPlane.SOURCE_STEREO,
        )

        /**
         * Infers an adaptive cold-start seed plane from the observed stripe ray centroid & dominant
         * axis so physically toed-in mounts (where the stripe crosses `rx <= 0.04` near or left of
         * image center) project cleanly near `Z ≈ 30 cm` instead of starving `den <= 0.03`.
         */
        internal fun estimateAdaptiveColdSeed(frames: List<OrbitFrame>): AutoLaserPlane.PlaneModel {
            if (frames.isEmpty()) return defaultSeedPlane()
            var sumRx = 0.0; var sumRy = 0.0; var cnt = 0
            var spanRxSum = 0.0; var spanRySum = 0.0; var fCnt = 0
            val step = kotlin.math.max(1, frames.size / 48)
            var fi = 0
            while (fi < frames.size) {
                val f = frames[fi]
                fi += step
                val n = f.rx.size
                if (n < 6) continue
                var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
                var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
                for (i in 0 until n) {
                    val x = f.rx[i]; val y = f.ry[i]
                    if (!x.isFinite() || !y.isFinite()) continue
                    sumRx += x; sumRy += y; cnt++
                    if (x < minX) minX = x; if (x > maxX) maxX = x
                    if (y < minY) minY = y; if (y > maxY) maxY = y
                }
                if (maxX >= minX && maxY >= minY) {
                    spanRxSum += (maxX - minX)
                    spanRySum += (maxY - minY)
                    fCnt++
                }
            }
            if (cnt < 20 || fCnt == 0) return defaultSeedPlane()
            val meanRx = (sumRx / cnt).coerceIn(-0.45, 0.45)
            val meanRy = (sumRy / cnt).coerceIn(-0.45, 0.45)
            val verticalStripe = spanRySum >= spanRxSum
            val targetDen = 0.19 // ~57 mm / 300 mm nominal working depth
            val maxToeRad = Math.toRadians(22.0)
            return if (verticalStripe) {
                // Choose nx = sign * cos(yaw), nz = sin(yaw) so nx * meanRx + nz ≈ +targetDen > 0.03.
                val signX = if (meanRx < -0.18) -1.0 else 1.0
                val yaw = atan2(targetDen - signX * meanRx, 1.0 + targetDen * signX * meanRx)
                    .coerceIn(-maxToeRad, maxToeRad)
                val nx = signX * kotlin.math.cos(yaw)
                val nz = kotlin.math.sin(yaw)
                AutoLaserPlane.PlaneModel(
                    nx = nx, ny = 0.0, nz = nz, dMm = -57.0,
                    residualMadMm = 1.0, inlierCount = 100, zSpanMm = 200.0,
                    source = AutoLaserPlane.SOURCE_STEREO,
                )
            } else {
                val signY = if (meanRy < -0.18) -1.0 else 1.0
                val pitch = atan2(targetDen - signY * meanRy, 1.0 + targetDen * signY * meanRy)
                    .coerceIn(-maxToeRad, maxToeRad)
                val ny = signY * kotlin.math.cos(pitch)
                val nz = kotlin.math.sin(pitch)
                AutoLaserPlane.PlaneModel(
                    nx = 0.0, ny = ny, nz = nz, dMm = -57.0,
                    residualMadMm = 1.0, inlierCount = 100, zSpanMm = 200.0,
                    source = AutoLaserPlane.SOURCE_STEREO,
                )
            }
        }
    }
}
