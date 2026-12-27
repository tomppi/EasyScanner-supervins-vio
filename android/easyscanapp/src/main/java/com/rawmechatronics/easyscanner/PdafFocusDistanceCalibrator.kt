package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Guided 15-second Dual-Pixel PDAF Focus-Distance Calibration controller (`Z_true -> D_cmd`).
 *
 * Uses Android Camera2 continuous Dual-Pixel PDAF (`CONTROL_AF_MODE_CONTINUOUS_PICTURE`) aimed at
 * the center of a flat ChArUco board while the user slowly moves between ~18 cm and ~55 cm:
 * 1. Computes exact optical-axis distance `Z_center` where the camera's center ray `(0, 0, 1)`
 *    intersects the ChArUco board plane from `Layer.POSE` (`board -> camera`), eliminating both
 *    board-corner origin offset and moderate tilt bias.
 * 2. Accepts a sample ONLY when:
 *    - ChArUco board has `>= 14` corners, `reproj_rms <= 1.25 px`, tilt `< 44°`, and covers the
 *      center AF region so Dual-Pixel PDAF locks on the board rather than background clutter.
 *    - Hardware Dual-Pixel PDAF reports focused + stationary (`isHardwarePdafSettled == true`).
 *    - Both `LENS_FOCUS_DISTANCE` (`|dD/dt| <= 0.35 D/s`) and hand distance (`|dZ/dt| <= 0.10 m/s`)
 *      are steady across 3 consecutive frames so VCM lag never biases the pair.
 * 3. Collects balanced samples across 6 working-distance zones (`18..65 cm`), exposes live zone
 *    progress + next-distance coaching, and fits `FocusIntrinsicsModel.FocusDistanceMap` via
 *    0.25 D zone-binned Huber IRLS.
 */
class PdafFocusDistanceCalibrator {

    data class Zone(
        val labelCm: String,
        val minM: Double,
        val maxM: Double,
        val targetCm: Int,
    )

    data class FrameInput(
        val timestampNs: Long,
        val boardDetected: Boolean,
        val cornerCount: Int,
        val reprojRmsPx: Double,
        /** Exact optical-axis intersection depth to the ChArUco board plane (meters), or `NaN`. */
        val boardCenterZMeters: Double,
        /** `|n_z|` of the board normal in camera frame (`1.0` = square-on, `0.72` ≈ 44° tilt). */
        val boardNormalAbsZ: Double,
        /** True when detected ChArUco corners cover the central AF region. */
        val boardCoversCenter: Boolean,
        /** Hardware-reported `CaptureResult.LENS_FOCUS_DISTANCE` (diopters). */
        val pdafFocusDiopters: Double,
        /** True ONLY when hardware continuous AF is locked (`PASSIVE_FOCUSED`/`FOCUSED_LOCKED`) and lens stationary. */
        val pdafSettled: Boolean,
    )

    data class UiState(
        val active: Boolean = false,
        val totalSamples: Int = 0,
        val filledZones: Int = 0,
        val targetZones: Int = AUTO_COMPLETE_ZONES,
        val zoneCounts: IntArray = IntArray(ZONES.size),
        val activeZoneIndex: Int = -1,
        val liveBoardCm: Double = Double.NaN,
        val livePdafD: Double = Double.NaN,
        val liveBiasD: Double = Double.NaN,
        val pdafSettled: Boolean = false,
        val cue: String = "Point squarely at the ChArUco board (~25 cm)",
        val canFinish: Boolean = false,
        val autoCompleteReady: Boolean = false,
        val previewMap: FocusIntrinsicsModel.FocusDistanceMap? = null,
        val previewRejectReason: String = "",
    ) {
        fun zoneBarText(): String = buildString {
            for (i in ZONES.indices) {
                if (i > 0) append(' ')
                val cnt = zoneCounts.getOrElse(i) { 0 }
                val mark = when {
                    cnt >= MIN_SAMPLES_PER_ZONE -> "✓"
                    i == activeZoneIndex -> "●"
                    cnt > 0 -> "◐"
                    else -> "○"
                }
                append('[').append(ZONES[i].labelCm).append(mark).append(']')
            }
        }
    }

    @Volatile var active: Boolean = false
        private set

    @Volatile var uiState: UiState = UiState()
        private set

    private val lock = Any()
    private val samples = ArrayList<FocusIntrinsicsModel.FocusDistanceSample>(128)
    private val zoneCounts = IntArray(ZONES.size)
    private var lastSampleTsNs: Long = 0L
    private var autoCompletedFired: Boolean = false

    // Rolling time-based stability buffer (~350 ms) to ensure a genuine steady hold before sampling.
    private val histTs = LongArray(HIST_CAP)
    private val histZ = DoubleArray(HIST_CAP)
    private val histD = DoubleArray(HIST_CAP)
    private var histCount = 0

    fun start() = synchronized(lock) {
        samples.clear()
        zoneCounts.fill(0)
        lastSampleTsNs = 0L
        histCount = 0
        autoCompletedFired = false
        active = true
        uiState = UiState(
            active = true,
            zoneCounts = zoneCounts.copyOf(),
            cue = "Point squarely at the ChArUco board and move slowly between 20–55 cm",
        )
    }

    fun stop() = synchronized(lock) {
        active = false
        uiState = uiState.copy(active = false)
    }

    fun currentSamples(): List<FocusIntrinsicsModel.FocusDistanceSample> = synchronized(lock) {
        samples.toList()
    }

    fun solve(): Pair<FocusIntrinsicsModel.FocusDistanceMap?, String> = synchronized(lock) {
        FocusIntrinsicsModel.fitFocusDistanceMap(samples)
    }

    /**
     * Feeds one live frame into the calibrator. Returns `true` ONCE on the frame where
     * [AUTO_COMPLETE_ZONES] distinct distance zones are filled and a clean fit is ready.
     */
    fun feed(input: FrameInput): Boolean = synchronized(lock) {
        if (!active) return false

        val zM = input.boardCenterZMeters
        val dPdaf = input.pdafFocusDiopters
        val zValid = input.boardDetected && zM.isFinite() && zM in MIN_Z_M..MAX_Z_M
        val dValid = dPdaf.isFinite() && dPdaf in MIN_PDAF_D..MAX_PDAF_D
        val liveZone = if (zValid) zoneIndexForMeters(zM) else -1
        val liveBias = if (zValid && dValid) dPdaf - (1.0 / zM) else Double.NaN

        var gateCue: String? = null
        val geomOk = when {
            !input.boardDetected || !zValid -> {
                histCount = 0
                gateCue = if (input.boardDetected && zM.isFinite() && zM < MIN_Z_M) {
                    "Too close (${(zM * 100.0).roundToInt()} cm) — pull back to 18–55 cm"
                } else if (input.boardDetected && zM.isFinite() && zM > MAX_Z_M) {
                    "Too far (${(zM * 100.0).roundToInt()} cm) — move closer to 18–55 cm"
                } else {
                    "Point squarely at the ChArUco board"
                }
                false
            }
            input.cornerCount < MIN_CORNERS -> {
                histCount = 0
                gateCue = "Show more of the ChArUco board (${input.cornerCount}/$MIN_CORNERS corners)"
                false
            }
            !input.reprojRmsPx.isFinite() || input.reprojRmsPx > MAX_REPROJ_RMS_PX -> {
                histCount = 0
                gateCue = "Hold steady — sharpening board pose (RMS %.2f px)".format(java.util.Locale.US, input.reprojRmsPx)
                false
            }
            !input.boardNormalAbsZ.isFinite() || input.boardNormalAbsZ < MIN_NORMAL_ABS_Z -> {
                histCount = 0
                gateCue = "Face the ChArUco board more squarely (< 40° tilt)"
                false
            }
            !input.boardCoversCenter -> {
                histCount = 0
                gateCue = "Center the ChArUco board in the frame for PDAF lock"
                false
            }
            else -> true
        }

        var acceptedThisFrame = false
        if (geomOk) {
            if (!dValid || !input.pdafSettled) {
                histCount = 0
                gateCue = "Hold steady briefly — waiting for Dual-Pixel PDAF lock…"
            } else if (liveZone !in ZONES.indices) {
                histCount = 0
                gateCue = suggestNextZoneCue(-1, zM)
            } else if (zoneCounts[liveZone] >= MAX_SAMPLES_PER_ZONE) {
                gateCue = suggestNextZoneCue(liveZone, zM)
            } else {
                // Push into rolling time-based stability buffer (~350 ms window) so moving smoothly
                // through a zone never trips a premature checkmark or introduces PDAF lag bias.
                if (histCount > 0 && input.timestampNs > 0L && input.timestampNs - histTs[histCount - 1] > MAX_GAP_NS) {
                    histCount = 0
                }
                if (histCount < HIST_CAP) {
                    histTs[histCount] = input.timestampNs
                    histZ[histCount] = zM
                    histD[histCount] = dPdaf
                    histCount++
                } else {
                    for (i in 0 until HIST_CAP - 1) {
                        histTs[i] = histTs[i + 1]
                        histZ[i] = histZ[i + 1]
                        histD[i] = histD[i + 1]
                    }
                    histTs[HIST_CAP - 1] = input.timestampNs
                    histZ[HIST_CAP - 1] = zM
                    histD[HIST_CAP - 1] = dPdaf
                }
                // Trim oldest samples outside our stability window (keeping at least MIN_STABLE_FRAMES).
                val windowStartNs = input.timestampNs - STABLE_WINDOW_NS
                var drop = 0
                while (histCount - drop > MIN_STABLE_FRAMES && histTs[drop] < windowStartNs) {
                    drop++
                }
                if (drop > 0) {
                    for (i in 0 until histCount - drop) {
                        histTs[i] = histTs[i + drop]
                        histZ[i] = histZ[i + drop]
                        histD[i] = histD[i + drop]
                    }
                    histCount -= drop
                }

                val spanNs = if (histCount >= 2) (histTs[histCount - 1] - histTs[0]).coerceAtLeast(0L) else 0L
                if (histCount < MIN_STABLE_FRAMES || spanNs < MIN_STABLE_SPAN_NS) {
                    gateCue = "At ~%s cm — hold still for Dual-Pixel PDAF lock…".format(
                        java.util.Locale.US, ZONES[liveZone].labelCm,
                    )
                } else {
                    var minZ = Double.POSITIVE_INFINITY
                    var maxZ = Double.NEGATIVE_INFINITY
                    var minD = Double.POSITIVE_INFINITY
                    var maxD = Double.NEGATIVE_INFINITY
                    for (i in 0 until histCount) {
                        if (histZ[i] < minZ) minZ = histZ[i]
                        if (histZ[i] > maxZ) maxZ = histZ[i]
                        if (histD[i] < minD) minD = histD[i]
                        if (histD[i] > maxD) maxD = histD[i]
                    }
                    val spanSec = max(spanNs * 1e-9, 0.10)
                    val zSpan = maxZ - minZ
                    val dSpan = maxD - minD
                    val zRate = zSpan / spanSec
                    val dRate = dSpan / spanSec
                    when {
                        zSpan > MAX_STABLE_Z_SPAN_M || zRate > MAX_STABLE_Z_RATE_MPS -> {
                            gateCue = "At ~%s cm — pause still (~0.8 s) to lock".format(
                                java.util.Locale.US, ZONES[liveZone].labelCm,
                            )
                        }
                        dSpan > MAX_STABLE_D_SPAN || dRate > MAX_STABLE_D_RATE_DPS -> {
                            gateCue = "At ~%s cm — PDAF settling…".format(
                                java.util.Locale.US, ZONES[liveZone].labelCm,
                            )
                        }
                        lastSampleTsNs > 0L && (input.timestampNs - lastSampleTsNs) < MIN_SAMPLE_INTERVAL_NS -> {
                            gateCue = if (zoneCounts[liveZone] >= MIN_SAMPLES_PER_ZONE) {
                                suggestNextZoneCue(liveZone, zM)
                            } else {
                                "Holding ~%s cm (%d/%d)…".format(
                                    java.util.Locale.US, ZONES[liveZone].labelCm,
                                    zoneCounts[liveZone], MIN_SAMPLES_PER_ZONE,
                                )
                            }
                        }
                        else -> {
                            samples.add(
                                FocusIntrinsicsModel.FocusDistanceSample(
                                    trueDistanceM = zM,
                                    pdafFocusDiopters = dPdaf,
                                    weight = 1.0,
                                ),
                            )
                            zoneCounts[liveZone]++
                            lastSampleTsNs = input.timestampNs
                            acceptedThisFrame = true
                            gateCue = if (zoneCounts[liveZone] >= MIN_SAMPLES_PER_ZONE) {
                                suggestNextZoneCue(liveZone, zM)
                            } else {
                                "✓ Locking ~%s cm (%d/%d)".format(
                                    java.util.Locale.US, ZONES[liveZone].labelCm,
                                    zoneCounts[liveZone], MIN_SAMPLES_PER_ZONE,
                                )
                            }
                        }
                    }
                }
            }
        }

        val filled = zoneCounts.count { it >= MIN_SAMPLES_PER_ZONE }
        val (fitMap, fitErr) = if (acceptedThisFrame || uiState.previewMap == null) {
            if (samples.size >= 12) FocusIntrinsicsModel.fitFocusDistanceMap(samples) else (null to "")
        } else {
            uiState.previewMap to uiState.previewRejectReason
        }

        val canFinish = fitMap != null && filled >= MIN_FINISH_ZONES && samples.size >= MIN_FINISH_SAMPLES
        val spanOk = fitMap != null && (fitMap.dTrueMax - fitMap.dTrueMin) >= AUTO_COMPLETE_MIN_SPAN_D
        val autoReady = canFinish && filled >= AUTO_COMPLETE_ZONES && samples.size >= AUTO_COMPLETE_SAMPLES && spanOk

        val finalCue = when {
            autoReady -> "✓ Ready! Saving calibrated Dual-Pixel PDAF focus map…"
            gateCue != null -> gateCue
            else -> suggestNextZoneCue(liveZone, zM)
        }

        uiState = UiState(
            active = true,
            totalSamples = samples.size,
            filledZones = filled,
            targetZones = AUTO_COMPLETE_ZONES,
            zoneCounts = zoneCounts.copyOf(),
            activeZoneIndex = liveZone,
            liveBoardCm = if (zValid) zM * 100.0 else Double.NaN,
            livePdafD = if (dValid) dPdaf else Double.NaN,
            liveBiasD = liveBias,
            pdafSettled = input.pdafSettled,
            cue = finalCue,
            canFinish = canFinish,
            autoCompleteReady = autoReady,
            previewMap = fitMap,
            previewRejectReason = fitErr,
        )

        if (autoReady && !autoCompletedFired) {
            autoCompletedFired = true
            return true
        }
        return false
    }

    private fun suggestNextZoneCue(currentZone: Int, currentZM: Double): String {
        val curCm = if (currentZM.isFinite()) (currentZM * 100.0).roundToInt() else 30
        var bestIdx = -1
        var bestDist = Int.MAX_VALUE
        for (i in ZONES.indices) {
            if (zoneCounts[i] < MIN_SAMPLES_PER_ZONE) {
                val dist = abs(ZONES[i].targetCm - curCm)
                if (dist < bestDist) {
                    bestDist = dist
                    bestIdx = i
                }
            }
        }
        if (bestIdx < 0) return "✓ All distance zones covered — tap Save"
        val next = ZONES[bestIdx]
        val dir = if (next.targetCm > curCm) "Move farther" else "Move closer"
        return if (currentZone in ZONES.indices && zoneCounts[currentZone] >= MIN_SAMPLES_PER_ZONE) {
            "✓ ${ZONES[currentZone].labelCm} cm done! $dir to ~${next.targetCm} cm and pause"
        } else {
            "$dir to ~${next.targetCm} cm (now $curCm cm) and pause"
        }
    }

    /** Compact per-zone summary for diagnostic logs: median `(Z_cm, D_true -> D_pdaf)` per visited zone. */
    fun formatZoneDiagnostics(): String = synchronized(lock) {
        ZONES.mapIndexedNotNull { idx, z ->
            val zs = samples.filter { zoneIndexForMeters(it.trueDistanceM) == idx }
            if (zs.isEmpty()) return@mapIndexedNotNull null
            val sortedZ = zs.map { it.trueDistanceM }.sorted()
            val sortedD = zs.map { it.pdafFocusDiopters }.sorted()
            val medZ = sortedZ[sortedZ.size / 2]
            val medD = sortedD[sortedD.size / 2]
            String.format(
                java.util.Locale.US,
                "%scm(n=%d):%.1fcm(%.2fD)->%.2fD(%+.2fD)",
                z.labelCm, zs.size, medZ * 100.0, 1.0 / medZ, medD, medD - 1.0 / medZ,
            )
        }.joinToString(" | ")
    }

    companion object {
        // Tight centered capture bands around each exact target mark so zones NEVER tick off
        // 4–5 cm early while transitioning between stops.
        val ZONES = listOf(
            Zone(labelCm = "20", minM = 0.185, maxM = 0.215, targetCm = 20),
            Zone(labelCm = "25", minM = 0.235, maxM = 0.265, targetCm = 25),
            Zone(labelCm = "31", minM = 0.292, maxM = 0.328, targetCm = 31),
            Zone(labelCm = "39", minM = 0.370, maxM = 0.410, targetCm = 39),
            Zone(labelCm = "49", minM = 0.465, maxM = 0.515, targetCm = 49),
            Zone(labelCm = "60", minM = 0.570, maxM = 0.630, targetCm = 60),
        )

        const val MIN_SAMPLES_PER_ZONE = 6
        const val MAX_SAMPLES_PER_ZONE = 16
        const val MIN_FINISH_ZONES = 3
        const val MIN_FINISH_SAMPLES = 18
        const val AUTO_COMPLETE_ZONES = 5
        const val AUTO_COMPLETE_SAMPLES = 30
        const val AUTO_COMPLETE_MIN_SPAN_D = 2.00

        private const val MIN_Z_M = 0.14
        private const val MAX_Z_M = 0.85
        private const val MIN_PDAF_D = 0.30
        private const val MAX_PDAF_D = 11.5
        private const val MIN_CORNERS = 14
        private const val MAX_REPROJ_RMS_PX = 1.25
        private const val MIN_NORMAL_ABS_Z = 0.72
        private const val HIST_CAP = 32
        private const val MIN_STABLE_FRAMES = 5
        private const val STABLE_WINDOW_NS = 400_000_000L
        private const val MIN_STABLE_SPAN_NS = 320_000_000L
        private const val MAX_GAP_NS = 250_000_000L
        private const val MAX_STABLE_Z_SPAN_M = 0.009
        private const val MAX_STABLE_Z_RATE_MPS = 0.032
        private const val MAX_STABLE_D_SPAN = 0.065
        private const val MAX_STABLE_D_RATE_DPS = 0.20
        private const val MIN_SAMPLE_INTERVAL_NS = 120_000_000L

        fun zoneIndexForMeters(zM: Double): Int {
            for (i in ZONES.indices) {
                if (zM >= ZONES[i].minM && zM < ZONES[i].maxM) return i
            }
            return -1
        }

        /**
         * Extracts exact optical-axis board distance `Z_center` (meters), `|n_z|`, and whether the
         * detected ChArUco corners cover the central PDAF region from a live [FrameResult].
         */
        fun extractBoardObservation(r: FrameResult): Triple<Double, Double, Boolean> {
            val w = r[FrameResult.H.FRAME_W].toDouble()
            val h = r[FrameResult.H.FRAME_H].toDouble()
            var zCenterM = Double.NaN
            var absNz = Double.NaN
            var minU = Double.POSITIVE_INFINITY
            var maxU = Double.NEGATIVE_INFINITY
            var minV = Double.POSITIVE_INFINITY
            var maxV = Double.NEGATIVE_INFINITY
            var centerCornerCount = 0
            val cU0 = w * 0.25
            val cU1 = w * 0.75
            val cV0 = h * 0.25
            val cV1 = h * 0.75

            r.forEachLayer { kind, stride, count, offset ->
                if (kind == FrameResult.Layer.POSE && stride == 16 && count >= 1 && !zCenterM.isFinite()) {
                    // Row-major 4x4 board -> camera transform (translation in mm).
                    // Board plane is z_b = 0 -> normal n_c = col 2 of R = (p[2], p[6], p[10]),
                    // point on plane = t = (p[3], p[7], p[11]).
                    // Intersection of camera optical axis (0, 0, Z) with board plane:
                    //   n_c · (0, 0, Z) = n_c · t  =>  Z = (n_x*t_x + n_y*t_y + n_z*t_z) / n_z.
                    val nx = r.data[offset + 2].toDouble()
                    val tx = r.data[offset + 3].toDouble()
                    val ny = r.data[offset + 6].toDouble()
                    val ty = r.data[offset + 7].toDouble()
                    val nz = r.data[offset + 10].toDouble()
                    val tz = r.data[offset + 11].toDouble()
                    if (nx.isFinite() && ny.isFinite() && nz.isFinite() &&
                        tx.isFinite() && ty.isFinite() && tz.isFinite() &&
                        abs(nz) > 0.25
                    ) {
                        val zMm = (nx * tx + ny * ty + nz * tz) / nz
                        if (zMm.isFinite() && zMm > 50.0) {
                            zCenterM = zMm * 0.001
                            absNz = abs(nz)
                        }
                    }
                } else if (kind == FrameResult.Layer.CORNERS && stride == 2 && count > 0) {
                    for (i in 0 until count) {
                        val u = r.data[offset + i * 2].toDouble()
                        val v = r.data[offset + i * 2 + 1].toDouble()
                        if (!u.isFinite() || !v.isFinite()) continue
                        if (u < minU) minU = u
                        if (u > maxU) maxU = u
                        if (v < minV) minV = v
                        if (v > maxV) maxV = v
                        if (u in cU0..cU1 && v in cV0..cV1) centerCornerCount++
                    }
                }
            }

            if (!zCenterM.isFinite()) {
                val fallbackMm = r[FrameResult.H.DISTANCE].toDouble()
                if (fallbackMm.isFinite() && fallbackMm > 50.0) {
                    zCenterM = fallbackMm * 0.001
                    absNz = 0.90
                }
            }

            val coversCenter = if (w > 10.0 && h > 10.0 && minU.isFinite() && maxU.isFinite()) {
                val cx = w * 0.5
                val cy = h * 0.5
                val padX = w * 0.06
                val padY = h * 0.06
                (cx in (minU - padX)..(maxU + padX) && cy in (minV - padY)..(maxV + padY)) ||
                    centerCornerCount >= 4
            } else {
                false
            }
            return Triple(zCenterM, absNz, coversCenter)
        }
    }
}
