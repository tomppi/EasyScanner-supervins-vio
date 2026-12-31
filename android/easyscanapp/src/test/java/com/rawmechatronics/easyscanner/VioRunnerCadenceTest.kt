package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Verifies [VioRunner.shouldRescuePendingPair] 1-slot pending stereo handoff semantics,
 * dynamic 1920x1440 / 960x720 stereo pyramid resolution helpers, and 12 MP keyframe gating:
 * - Rescues fresh near-misses so 60 Hz cameras lock cleanly at 30.0 Hz (`VISUAL_FRAME_MIN_DT_SEC = 0.030`).
 * - Rejects sub-cadence (< 30 ms) and stale (> 30 ms) pairs so latency never accumulates.
 */
class VioRunnerCadenceTest {

    @Test
    fun rescuesFreshTick3NearMiss() {
        // Tick 0 at t=10.000 s, Tick 3 at t=10.050 s arrived 2.5 ms before vio-vis finished.
        assertTrue(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = 2.5,
            )
        )
        // First-ever frame (lastDispatchSec < 0) is also accepted while fresh.
        assertTrue(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = -1.0,
                pendingTsSec = 1.000,
                pendingAgeMs = 0.0,
            )
        )
    }

    @Test
    fun rejectsSubCadenceAndOutOfOrderPairs() {
        // Tick 1 at +16.7 ms and +29.0 ms must stay below the 30 ms (30 Hz) cadence gate.
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.0167,
                pendingAgeMs = 1.0,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.029,
                pendingAgeMs = 1.0,
            )
        )
        // Tick 2 at +33.3 ms (30 Hz on 60 Hz cameras) is now accepted cleanly.
        assertTrue(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.0333,
                pendingAgeMs = 1.0,
            )
        )
        // Out-of-order / duplicate timestamp rejected.
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.050,
                pendingTsSec = 10.050,
                pendingAgeMs = 0.5,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.050,
                pendingTsSec = 10.040,
                pendingAgeMs = 0.5,
            )
        )
    }

    @Test
    fun rejectsStaleAndNonFinitePairs() {
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = VioRunner.MAX_PENDING_PAIR_AGE_MS + 0.1,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = -0.5,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = Double.NaN,
                pendingAgeMs = 1.0,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = Double.POSITIVE_INFINITY,
            )
        )
    }

    @Test
    fun simulated60HzStreamWith47msSpikesHolds20Hz() {
        // Simulate 60 Hz camera ticks (16.6667 ms) where every 3rd VIO frame suffers a 47 ms
        // HTP spike + 4 ms phase lag (51 ms finish, 1 ms after Tick 3) and normal frames take 41 ms.
        val tickSec = 1.0 / 60.0
        var lastDispatch = -1.0
        var busyUntil = 0.0
        var pendingTs = -1.0
        var pendingEnq = -1.0
        var dispatched = 0
        var rescued = 0

        for (k in 0 until 180) { // 3.0 s of 60 Hz camera ticks
            val now = k * tickSec
            // If vio-vis finished before this tick, check pending rescue at busyUntil first.
            if (pendingTs >= 0.0 && busyUntil <= now) {
                val ageMs = (busyUntil - pendingEnq) * 1000.0
                val pTs = pendingTs
                pendingTs = -1.0
                if (VioRunner.shouldRescuePendingPair(lastDispatch, pTs, ageMs)) {
                    lastDispatch = pTs
                    val dur = if (dispatched % 3 == 1) 0.047 else 0.041
                    busyUntil = busyUntil + dur
                    dispatched++
                    rescued++
                }
            }
            val withinCadence = lastDispatch < 0.0 || (now - lastDispatch) >= 0.038
            if (!withinCadence) continue
            if (now >= busyUntil) {
                lastDispatch = now
                val dur = if (dispatched % 3 == 1) 0.051 else 0.041
                busyUntil = now + dur
                dispatched++
            } else if (now > pendingTs) {
                pendingTs = now
                pendingEnq = now
            }
        }
        // Without 1-slot rescue, 1/3 of frames would drop from 50 ms to 66.7 ms (~54 frames = 18.0 Hz).
        // With 1-slot rescue, all 60 ticks in 3.0 s fire cleanly (= 20.0 Hz)!
        assertEquals(60, dispatched)
        assertTrue("Expected near-miss rescues to trigger", rescued >= 15)
    }

    @Test
    fun cam0FocusBreathingCompensatesWideAndIgnoresFixedUw() {
        val model = FocusIntrinsicsModel(
            refDiopters = 3.5,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(3.5, 1325.0, 1325.0, 480.0, 360.0, 960.0, 720.0, 0.25, "test"),
                FocusIntrinsicsModel.Anchor(5.0, 1352.0, 1352.0, 481.8, 358.8, 960.0, 720.0, 0.25, "test"),
            ),
        )
        // VIO=Wide (cam0IsAutofocusWide=true) at 5.0 D receives non-identity breathing + VCM shift.
        val wideCorr = VioRunner.resolveCam0FocusCorrection(
            cam0IsAutofocusWide = true,
            cam0FocusDiopters = 5.0f,
            model = model,
        )
        assertTrue("Expected fxScale > 1.01, got ${wideCorr.fxScale}", wideCorr.fxScale > 1.01)
        assertTrue("Expected |dCxPx| > 0.5, got ${wideCorr.dCxPx}", kotlin.math.abs(wideCorr.dCxPx) > 0.5)

        // VIO=UW (cam0IsAutofocusWide=false) stays exact IDENTITY even if diopters are finite.
        val uwCorr = VioRunner.resolveCam0FocusCorrection(
            cam0IsAutofocusWide = false,
            cam0FocusDiopters = 5.0f,
            model = model,
        )
        assertEquals(1.0, uwCorr.fxScale, 1e-12)
        assertEquals(1.0, uwCorr.fyScale, 1e-12)
        assertEquals(0.0, uwCorr.dCxPx, 1e-12)
        assertEquals(0.0, uwCorr.dCyPx, 1e-12)

        // Non-finite focus diopters return exact IDENTITY.
        val nanCorr = VioRunner.resolveCam0FocusCorrection(
            cam0IsAutofocusWide = true,
            cam0FocusDiopters = Float.NaN,
            model = model,
        )
        assertEquals(1.0, nanCorr.fxScale, 1e-12)
        assertEquals(0.0, nanCorr.dCxPx, 1e-12)
    }

    @Test
    fun simulated60HzStreamHolds30HzWith30msCadenceGate() {
        val tickSec = 1.0 / 60.0
        var lastDispatch = -1.0
        var busyUntil = 0.0
        var pendingTs = -1.0
        var pendingEnq = -1.0
        var dispatched = 0
        var rescued = 0

        for (k in 0 until 180) { // 3.0 s of 60 Hz camera ticks
            val now = k * tickSec
            if (pendingTs >= 0.0 && busyUntil <= now) {
                val ageMs = (busyUntil - pendingEnq) * 1000.0
                val pTs = pendingTs
                pendingTs = -1.0
                if (VioRunner.shouldRescuePendingPair(lastDispatch, pTs, ageMs)) {
                    lastDispatch = pTs
                    val dur = if (dispatched % 3 == 1) 0.034 else 0.028
                    busyUntil = busyUntil + dur
                    dispatched++
                    rescued++
                }
            }
            val withinCadence = lastDispatch < 0.0 || (now - lastDispatch) >= VioRunner.VISUAL_FRAME_MIN_DT_SEC
            if (!withinCadence) continue
            if (now >= busyUntil) {
                lastDispatch = now
                val dur = if (dispatched % 3 == 1) 0.035 else 0.028
                busyUntil = now + dur
                dispatched++
            } else if (now > pendingTs) {
                pendingTs = now
                pendingEnq = now
            }
        }
        assertEquals(90, dispatched)
        assertTrue("Expected near-miss rescues at 30 Hz, got $rescued", rescued >= 15)
    }

    @Test
    fun stereoPyrDimsYamlAndStrideStripPreserveFull1920x1440() {
        assertEquals(960, VioRunner.PYR_W)
        assertEquals(720, VioRunner.PYR_H)
        assertEquals(1920 to 1440, VioRunner.resolveStereoPyrDims(1920))
        assertEquals(1920 to 1440, VioRunner.resolveStereoPyrDims(1440))
        assertEquals(960 to 720, VioRunner.resolveStereoPyrDims(960))
        assertEquals(960 to 720, VioRunner.resolveStereoPyrDims(0))

        val yamlLines = VioRunner.formatStereoPyrYamlLines(1920, 1440)
        assertTrue(yamlLines.contains("stereo_pyr_width: 1920\n"))
        assertTrue(yamlLines.contains("stereo_pyr_height: 1440\n"))

        // Packed 1920x1440 passes through zero-copy (exact same array reference).
        val packed = ByteArray(1920 * 1440) { (it and 0xff).toByte() }
        val pool = ByteArray(1920 * 1440)
        val zeroCopy = VioRunner.stripOrResizeToStereoPyr(
            packed, 1920, 1920, 1440, pool, 1920, 1440, useNative = false,
        )
        assertTrue("Packed 1920x1440 must be zero-copy", zeroCopy === packed)

        // Padded-stride 1920x1440 (stride=2048) strips padding cleanly into pool without downsampling.
        val stride = 2048
        val padded = ByteArray(stride * 1440)
        for (r in 0 until 1440) {
            for (c in 0 until 1920) {
                padded[r * stride + c] = ((r * 7 + c * 3) and 0xff).toByte()
            }
            for (c in 1920 until stride) padded[r * stride + c] = 0x5A.toByte()
        }
        val stripped = VioRunner.stripOrResizeToStereoPyr(
            padded, stride, 1920, 1440, pool, 1920, 1440, useNative = false,
        )
        assertTrue("Stride-stripped 1920x1440 must write into pool", stripped === pool)
        assertEquals(((0 * 7 + 0 * 3) and 0xff).toByte(), stripped[0])
        assertEquals(((1439 * 7 + 1919 * 3) and 0xff).toByte(), stripped[1439 * 1920 + 1919])
        assertEquals(((500 * 7 + 1234 * 3) and 0xff).toByte(), stripped[500 * 1920 + 1234])
    }

    @Test
    fun unblocks12MpKeyframesAndDefaultsPauseWideVioInBoxOff() {
        assertTrue(FrameProcessor.isFullWideKeyframeSize(4080, 3060))
        assertTrue(FrameProcessor.isFullWideKeyframeSize(4200, 3200))
        assertTrue(FrameProcessor.isFullWideKeyframeSize(1920, 1440))
        assertFalse(FrameProcessor.isFullWideKeyframeSize(4201, 3200))
        assertFalse(FrameProcessor.isFullWideKeyframeSize(4080, 3201))
        assertEquals(1920 to 1440, FrameProcessor.resolveWideKeyframeLumaSize(4080, 3060))
        assertEquals(1920 to 1440, FrameProcessor.resolveWideKeyframeLumaSize(4000, 3000))
        assertEquals(1920 to 1440, FrameProcessor.resolveWideKeyframeLumaSize(3264, 2448))
        assertEquals(1920 to 1440, FrameProcessor.resolveWideKeyframeLumaSize(1920, 1440))
        assertEquals(1440 to 1080, FrameProcessor.resolveWideKeyframeLumaSize(1440, 1080))
        assertEquals(960 to 720, FrameProcessor.resolveWideKeyframeLumaSize(960, 720))
        assertFalse(
            "pauseWideVioInBox must default to false to preserve stereo triangulation inside 3D scan box",
            AppSettings.DEFAULT_PAUSE_WIDE_VIO_IN_BOX,
        )
    }

    @Test
    fun logicalMultiCameraUwStreamCropScalesIntrinsicsExactlyMatchingCreStereo() {
        // Real Fold5 Logical 0 HAL crop on physical UW camera 2 (active 4000x3000 -> crop 2732x2052).
        val fold5UwCrop = CreStereoRunner.StreamCrop(
            cropLeft = 634,
            cropTop = 474,
            cropWidth = 2732,
            cropHeight = 2052,
            zoomRatio = 1.0f,
            activeWidth = 4000,
            activeHeight = 3000,
        )
        val uncroppedUw = CreStereoRunner.StreamCrop(
            cropLeft = 0,
            cropTop = 0,
            cropWidth = 4000,
            cropHeight = 3000,
            zoomRatio = 1.0f,
            activeWidth = 4000,
            activeHeight = 3000,
        )
        assertTrue("null and full uncropped sensor must be equivalent (zero restart in Concurrent mode)",
            VioRunner.cropsEquivalent(null, uncroppedUw))
        assertFalse("null and Fold5 Logical 0 0.683x UW crop must trigger VIO reconfigure",
            VioRunner.cropsEquivalent(null, fold5UwCrop))
        assertEquals(0.683, VioRunner.effectiveCropFractionW(fold5UwCrop), 1e-6)

        val uwGuess = IntrinsicsGuess(
            fx = 379.60, fy = 380.54, cx = 467.09, cy = 355.08,
            dist = doubleArrayOf(-0.0122, 0.0, 0.0, 0.0, 0.0),
            width = 960.0, height = 720.0,
        )
        val vioK = VioRunner.scaleIntrinsicsWithCrop(
            uwGuess.fx, uwGuess.fy, uwGuess.cx, uwGuess.cy,
            uwGuess.width, uwGuess.height, 960.0, 720.0,
            crop = fold5UwCrop,
        )
        val creK = CreStereoRunner.scaleK(uwGuess, 960, 720, crop = fold5UwCrop)
        for (i in 0 until 4) {
            assertEquals("Element $i must match CreStereoRunner.scaleK bit-for-bit", creK[i], vioK[i], 1e-9)
        }
        assertEquals(379.60 / 0.683, vioK[0], 0.05)
        assertEquals(380.54 / (2052.0 / 3000.0), vioK[1], 0.05)

        // Uncropped path reduces identically to scaleIntrinsicsForVio.
        val uncroppedK = VioRunner.scaleIntrinsicsWithCrop(
            uwGuess.fx, uwGuess.fy, uwGuess.cx, uwGuess.cy,
            uwGuess.width, uwGuess.height, 960.0, 720.0,
            crop = uncroppedUw,
        )
        val baseK = VioRunner.scaleIntrinsicsForVio(
            uwGuess.fx, uwGuess.fy, uwGuess.cx, uwGuess.cy,
            uwGuess.width, uwGuess.height, 960.0, 720.0,
        )
        for (i in 0 until 4) {
            assertEquals(baseK[i], uncroppedK[i], 1e-9)
        }
    }

    @Test
    fun stereoRingPairingSurvivesFreeRunningClockDriftAt30And60Fps() {
        // Guard against anti-phase dead zones: max gap must strictly exceed half a frame period.
        assertEquals(18_000_000L, FrameProcessor.stereoPairMaxGapForFps(30))
        assertEquals(9_500_000L, FrameProcessor.stereoPairMaxGapForFps(60))

        data class Scenario(
            val fps: Int,
            val uwDurMs: Double,
            val wideDurMs: Double,
            val tdUwMinusWideMs: Double,
            val laserMs: Double,
            val cam0IsUw: Boolean,
        )

        val scenarios = listOf(
            // Exact Fold5 30 fps logcat timing (UW=33.29 ms, Wide=33.33 ms, td=-5.79 ms, laser=30 ms)
            Scenario(30, 33.29, 33.33, -5.79, 30.0, cam0IsUw = true),
            Scenario(30, 33.29, 33.33, -5.79, 0.0, cam0IsUw = true),
            Scenario(30, 33.33, 33.29, +5.79, 35.0, cam0IsUw = true),
            Scenario(30, 33.29, 33.33, -5.79, 30.0, cam0IsUw = false),
            Scenario(60, 16.65, 16.67, -5.79, 25.0, cam0IsUw = true),
            Scenario(60, 16.65, 16.67, -5.79, 0.0, cam0IsUw = true),
        )

        val uwLatNs = 23_500_000L
        val wideLatNs = 27_500_000L
        val cadenceNs = (VioRunner.VISUAL_FRAME_MIN_DT_SEC * 1e9).toLong()

        for (sc in scenarios) {
            val maxGapNs = FrameProcessor.stereoPairMaxGapForFps(sc.fps)
            val tdDiffNs = (sc.tdUwMinusWideMs * 1e6).toLong()
            val uwDurNs = (sc.uwDurMs * 1e6).toLong()
            val wideDurNs = (sc.wideDurMs * 1e6).toLong()
            val laserNs = (sc.laserMs * 1e6).toLong()
            val simEndNs = 60_000_000_000L

            data class Event(val wallNs: Long, val isUw: Boolean, val expNs: Long)
            val events = ArrayList<Event>(8000)
            var t = 100_000_000L
            while (t < simEndNs) {
                events.add(Event(t + uwLatNs, true, t))
                t += uwDurNs
            }
            t = 101_370_000L
            while (t < simEndNs) {
                events.add(Event(t + wideLatNs + laserNs, false, t))
                t += wideDurNs
            }
            events.sortBy { it.wallNs }

            val uwRing = LongArray(FrameProcessor.UW_HISTORY_SIZE)
            var uwHead = 0
            val wideRing = LongArray(FrameProcessor.WIDE_HISTORY_SIZE)
            var wideHead = 0
            var lastClaimedTsNs = -1L
            val dispatched = ArrayList<Long>(2000)
            var maxObservedPairGapNs = 0L

            for (ev in events) {
                if (ev.isUw) {
                    uwRing[uwHead] = ev.expNs
                    uwHead = (uwHead + 1) % uwRing.size
                    val idx = FrameProcessor.selectBestStereoPartnerIndex(
                        anchorTsNs = ev.expNs,
                        anchorIsUw = true,
                        cam0IsUw = sc.cam0IsUw,
                        candidateTsNs = wideRing,
                        candidateCount = wideRing.size,
                        tdUwMinusWideNs = tdDiffNs,
                        maxGapNs = maxGapNs,
                        lastClaimedTsNs = lastClaimedTsNs,
                    )
                    if (idx >= 0) {
                        val wTs = wideRing[idx]
                        val pairTs = if (sc.cam0IsUw) ev.expNs else wTs
                        if (lastClaimedTsNs < 0L || (pairTs - lastClaimedTsNs) >= cadenceNs) {
                            lastClaimedTsNs = pairTs
                            dispatched.add(pairTs)
                            maxObservedPairGapNs = maxOf(
                                maxObservedPairGapNs,
                                FrameProcessor.trueStereoExposureGapNs(ev.expNs, wTs, tdDiffNs),
                            )
                        }
                    }
                } else {
                    wideRing[wideHead] = ev.expNs
                    wideHead = (wideHead + 1) % wideRing.size
                    val idx = FrameProcessor.selectBestStereoPartnerIndex(
                        anchorTsNs = ev.expNs,
                        anchorIsUw = false,
                        cam0IsUw = sc.cam0IsUw,
                        candidateTsNs = uwRing,
                        candidateCount = uwRing.size,
                        tdUwMinusWideNs = tdDiffNs,
                        maxGapNs = maxGapNs,
                        lastClaimedTsNs = lastClaimedTsNs,
                    )
                    if (idx >= 0) {
                        val uTs = uwRing[idx]
                        val pairTs = if (sc.cam0IsUw) uTs else ev.expNs
                        if (lastClaimedTsNs < 0L || (pairTs - lastClaimedTsNs) >= cadenceNs) {
                            lastClaimedTsNs = pairTs
                            dispatched.add(pairTs)
                            maxObservedPairGapNs = maxOf(
                                maxObservedPairGapNs,
                                FrameProcessor.trueStereoExposureGapNs(uTs, ev.expNs, tdDiffNs),
                            )
                        }
                    }
                }
            }

            val steady = dispatched.filter { it >= 1_000_000_000L }
            val rateHz = steady.size / 59.0
            var worstDtMs = 0.0
            for (i in 1 until steady.size) {
                val dtNs = steady[i] - steady[i - 1]
                assertTrue("Dispatched stereo timestamps must stay strictly monotonic ($sc)", dtNs > 0L)
                worstDtMs = maxOf(worstDtMs, dtNs / 1e6)
            }
            assertTrue(
                "Expected continuous ~30 Hz pairing across 60s beat cycle for $sc, got %.2f Hz".format(rateHz),
                rateHz >= 29.0,
            )
            assertTrue(
                "Expected zero anti-phase blackout (worst dt <= 70 ms) for $sc, got %.1f ms".format(worstDtMs),
                worstDtMs <= 70.0,
            )
            assertTrue(
                "Max true exposure gap must stay within threshold for $sc",
                maxObservedPairGapNs <= maxGapNs,
            )
        }
    }

    @Test
    fun simulated60HzVioInterleavedNpuAndKltLocksExact60Hz() {
        assertEquals(30, AppSettings.normalizeVioTargetHz(30))
        assertEquals(60, AppSettings.normalizeVioTargetHz(60))
        assertEquals(VioRunner.VISUAL_FRAME_MIN_DT_SEC, VioRunner.minVisualDtForHz(30), 1e-12)
        assertEquals(VioRunner.VISUAL_FRAME_MIN_DT_60HZ_SEC, VioRunner.minVisualDtForHz(60), 1e-12)

        // Simulate 3.0 s of 60 Hz camera ticks (180 frames, dt = 16.6667 ms) where:
        //  - Full NPU RaCo+LighterGlue frames take 26.0 ms (overlapping into the next tick by 9.3 ms)
        //  - Up to 2 interleaved 1920x1440 Gyro/3D-seeded PyrLK + Stereo PyrLK + PoseLib + Ceres frames take 4.0 ms
        // With 1-slot pending rescue + 1:2 NPU/KLT interleaving, all 180 camera frames in 3.0 s
        // process cleanly (60 NPU + 120 KLT = 60.0 Hz)!
        val tickSec = 1.0 / 60.0
        val minDt60 = VioRunner.minVisualDtForHz(60)
        var lastDispatch = -1.0
        var lastNpuTs = -1.0
        var kltStreak = 0
        var busyUntil = 0.0
        var pendingTs = -1.0
        var pendingEnq = -1.0
        var npuFrames = 0
        var kltFrames = 0

        assertEquals(200, VioRunner.DEFAULT_VIO_MAX_FEATURES)
        assertEquals(200, VioRunner.DEFAULT_VIO_MAX_TRACKS)
        assertEquals(2, VioRunner.MAX_INTERLEAVED_KLT_FRAMES_60HZ)
        assertEquals(75, VioRunner.minTracksFor60HzKlt(200))
        assertEquals(45, VioRunner.minTracksFor60HzKlt(120))

        fun processFrame(ts: Double, startWall: Double): Double {
            val useKlt = VioRunner.shouldUseInterleavedKltFrame(
                targetHz = 60,
                isInitialized = true,
                prevTrackedCount = 150,
                lastNpuTsSec = lastNpuTs,
                candidateTsSec = ts,
                nearLoopSnapshot = false,
                kltSinceLastNpu = kltStreak,
                detectorMode = VioDetectorMode.RACO_COV,
            )
            return if (useKlt) {
                kltFrames++
                kltStreak++
                startWall + 0.004
            } else {
                npuFrames++
                lastNpuTs = ts
                kltStreak = 0
                startWall + 0.026
            }
        }

        for (k in 0 until 180) {
            val now = k * tickSec
            if (pendingTs >= 0.0 && busyUntil <= now) {
                val ageMs = (busyUntil - pendingEnq) * 1000.0
                val pTs = pendingTs
                pendingTs = -1.0
                if (VioRunner.shouldRescuePendingPair(lastDispatch, pTs, ageMs, targetHz = 60)) {
                    lastDispatch = pTs
                    busyUntil = processFrame(pTs, busyUntil)
                }
            }
            val due = lastDispatch < 0.0 || (now - lastDispatch) >= minDt60
            if (!due) continue
            if (now >= busyUntil) {
                lastDispatch = now
                busyUntil = processFrame(now, now)
            } else if (now > pendingTs) {
                pendingTs = now
                pendingEnq = now
            }
        }
        // Drain trailing rescued tick finishing right after k=179
        if (pendingTs >= 0.0) {
            val ageMs = (busyUntil - pendingEnq) * 1000.0
            if (VioRunner.shouldRescuePendingPair(lastDispatch, pendingTs, ageMs, targetHz = 60)) {
                lastDispatch = pendingTs
                busyUntil = processFrame(pendingTs, busyUntil)
            }
        }

        assertEquals("Expected exact 180 frames (60.0 Hz over 3.0 s)", 180, npuFrames + kltFrames)
        assertEquals("Expected 60 full NPU anchor frames (20.0 Hz)", 60, npuFrames)
        assertEquals("Expected 120 interleaved 1920x1440 KLT+Stereo+Ceres frames (40.0 Hz)", 120, kltFrames)

        // Also simulate measured Fold5 1920x1440 timings (46.0 ms full NPU + 11.0 ms KLT) over 3.0 s:
        // must achieve ~44-45 Hz with exact 1:2 NPU:KLT alternation (vs 18 Hz without KLT).
        run {
            var fLastDispatch = -1.0
            var fLastNpuTs = -1.0
            var fKltStreak = 0
            var fBusyUntil = 0.0
            var fPendingTs = -1.0
            var fPendingEnq = -1.0
            var fNpu = 0
            var fKlt = 0
            fun runFold5Frame(ts: Double, startWall: Double): Double {
                val useKlt = VioRunner.shouldUseInterleavedKltFrame(
                    targetHz = 60,
                    isInitialized = true,
                    prevTrackedCount = 115,
                    lastNpuTsSec = fLastNpuTs,
                    candidateTsSec = ts,
                    nearLoopSnapshot = false,
                    kltSinceLastNpu = fKltStreak,
                    detectorMode = VioDetectorMode.RACO_COV,
                )
                return if (useKlt) {
                    fKlt++
                    fKltStreak++
                    startWall + 0.011
                } else {
                    fNpu++
                    fLastNpuTs = ts
                    fKltStreak = 0
                    startWall + 0.046
                }
            }
            for (k in 0 until 180) {
                val now = k * tickSec
                while (fPendingTs >= 0.0 && fBusyUntil <= now) {
                    val ageMs = (fBusyUntil - fPendingEnq) * 1000.0
                    val pTs = fPendingTs
                    fPendingTs = -1.0
                    if (VioRunner.shouldRescuePendingPair(fLastDispatch, pTs, ageMs, targetHz = 60)) {
                        fLastDispatch = pTs
                        fBusyUntil = runFold5Frame(pTs, fBusyUntil)
                    }
                }
                val due = fLastDispatch < 0.0 || (now - fLastDispatch) >= minDt60
                if (!due) continue
                if (now >= fBusyUntil) {
                    fLastDispatch = now
                    fBusyUntil = runFold5Frame(now, now)
                } else if (now > fPendingTs) {
                    fPendingTs = now
                    fPendingEnq = now
                }
            }
            val totalFold5 = fNpu + fKlt
            assertTrue("Expected >= 124 VIO frames (~41+ Hz) in 3.0 s on 46ms/11ms Fold5 profile, got $totalFold5 ($fNpu NPU + $fKlt KLT)", totalFold5 >= 124)
            assertTrue("Expected ~2 KLT frames per NPU cycle ($fNpu NPU vs $fKlt KLT)", kotlin.math.abs(fNpu * 2 - fKlt) <= 2)
        }

        // Guardrails for RaCo calibration mode: cap at 2 KLT frames, >145 ms stale gap, uninitialized, low tracks (<75), near loop KF:
        assertTrue(VioRunner.shouldUseInterleavedKltFrame(60, true, 115, 1.000, 1.050, false, kltSinceLastNpu = 0, detectorMode = VioDetectorMode.RACO_COV))
        assertTrue(VioRunner.shouldUseInterleavedKltFrame(60, true, 115, 1.000, 1.100, false, kltSinceLastNpu = 1, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(60, true, 115, 1.000, 1.117, false, kltSinceLastNpu = 2, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(60, true, 115, 1.000, 1.160, false, kltSinceLastNpu = 0, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(60, false, 150, 1.000, 1.0167, false, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(60, true, 50, 1.000, 1.0167, false, detectorMode = VioDetectorMode.RACO_COV))
        assertTrue(VioRunner.shouldUseInterleavedKltFrame(60, true, 150, 1.000, 1.0167, true, kltSinceLastNpu = 0, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(60, true, 150, 1.000, 1.067, true, kltSinceLastNpu = 1, detectorMode = VioDetectorMode.RACO_COV))
        assertTrue(VioRunner.shouldUseInterleavedKltFrame(30, true, 150, 1.000, 1.0333, false, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(30, true, 150, 1.000, 1.240, false, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(15, true, 150, 1.000, 1.0333, false, detectorMode = VioDetectorMode.RACO_COV))

        // Live VIO / Laser Capture (default XFEAT, RaCo OFF) NEVER runs interleaved KLT frames:
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(60, true, 180, 1.000, 1.0167, false))
        assertFalse(VioRunner.shouldUseInterleavedKltFrame(30, true, 180, 1.000, 1.0333, false))
    }

    @Test
    fun `async vio-npu pipeline sustains 55 to 60 Hz with strictly monotonic anchor alignment`() {
        val tickSec = 1.0 / 60.0
        val minDt60 = VioRunner.minVisualDtForHz(60)
        var lastDispatch = -1.0
        var visBusyUntil = 0.0
        var npuBusyUntil = 0.0
        var npuInFlightDetTs = -1.0
        var readyDetTs = -1.0
        var lastNpuConsumeTs = 0.0
        var lastNpuLaunchTs = -1.0
        var asyncNpuConsumed = 0
        var kltTracked = 0

        for (k in 1..180) {
            val now = k * tickSec
            if (npuInFlightDetTs > 0.0 && now >= npuBusyUntil) {
                readyDetTs = npuInFlightDetTs
                npuInFlightDetTs = -1.0
            }
            val due = lastDispatch < 0.0 || (now - lastDispatch) >= minDt60
            if (!due || now < visBusyUntil) continue
            lastDispatch = now

            if (readyDetTs > 0.0 && readyDetTs < now - 2e-4 &&
                (now - readyDetTs) <= VioRunner.MAX_NPU_REFRESH_GAP_60HZ_SEC
            ) {
                assertTrue("Expected strictly positive forward warp delta", now > readyDetTs)
                readyDetTs = -1.0
                lastNpuConsumeTs = now
                asyncNpuConsumed++
                visBusyUntil = now + 0.0115
            } else {
                val canAsync = VioRunner.shouldPipelineAsyncNpu(
                    targetHz = 60,
                    isInitialized = true,
                    prevTrackedCount = 135,
                    lastNpuTsSec = lastNpuConsumeTs,
                    candidateTsSec = now,
                    detectorMode = VioDetectorMode.RACO_COV,
                )
                assertTrue("Expected continuous non-blocking async pipeline at tick $k", canAsync)
                if (VioRunner.shouldLaunchAsyncNpuJob(
                        npuBusy = (npuInFlightDetTs > 0.0),
                        hasReadyAsync = (readyDetTs > 0.0),
                        lastLaunchTsSec = lastNpuLaunchTs,
                        candidateTsSec = now,
                    )
                ) {
                    npuInFlightDetTs = now
                    lastNpuLaunchTs = now
                    npuBusyUntil = now + 0.0285 // ~28.5 ms RaCo + XFeatDesc on Hexagon HTP
                }
                kltTracked++
                visBusyUntil = now + 0.0102
            }
        }

        val totalFrames = asyncNpuConsumed + kltTracked
        assertTrue("Expected 180/180 frames (60.0 Hz) in 3.0 s, got $totalFrames", totalFrames == 180)
        assertTrue("Expected ~60 async NPU replenishments (20 Hz), got $asyncNpuConsumed", asyncNpuConsumed in 55..65)

        // Guardrails for RaCo calibration mode:
        assertTrue(VioRunner.shouldPipelineAsyncNpu(30, true, 140, 1.000, 1.0333, detectorMode = VioDetectorMode.RACO_COV))
        assertTrue(VioRunner.shouldPipelineAsyncNpu(30, true, 140, 1.000, 1.200, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldPipelineAsyncNpu(30, true, 140, 1.000, 1.230, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldPipelineAsyncNpu(15, true, 140, 1.000, 1.0333, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldPipelineAsyncNpu(60, false, 140, 1.000, 1.0167, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldPipelineAsyncNpu(60, true, 55, 1.000, 1.0167, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldPipelineAsyncNpu(60, true, 140, 1.000, 1.160, detectorMode = VioDetectorMode.RACO_COV))
        assertFalse(VioRunner.shouldLaunchAsyncNpuJob(true, false, 1.000, 1.0167))
        assertFalse(VioRunner.shouldLaunchAsyncNpuJob(false, true, 1.000, 1.0167))
        assertFalse(VioRunner.shouldLaunchAsyncNpuJob(false, false, 1.0167, 1.0167))

        // Live VIO / Laser Capture (default XFEAT, RaCo OFF) NEVER pipelines async NPU or KLT:
        assertFalse(VioRunner.shouldPipelineAsyncNpu(60, true, 180, 1.000, 1.0167))
        assertFalse(VioRunner.shouldPipelineAsyncNpu(30, true, 180, 1.000, 1.0333))

        // 30 Hz wall-clock verification in RaCo calibration mode under heavy 52 ms NPU load:
        run {
            val tick30 = 1.0 / 30.0
            val minDt30 = VioRunner.minVisualDtForHz(30)
            var lastDisp30 = -1.0
            var visBusy30 = 0.0
            var npuBusy30 = 0.0
            var npuDetTs30 = -1.0
            var readyTs30 = -1.0
            var lastNpuTs30 = 0.0
            var lastLaunch30 = -1.0
            var npu30 = 0
            var klt30 = 0
            for (k in 1..90) {
                val now = k * tick30
                if (npuDetTs30 > 0.0 && now >= npuBusy30) {
                    readyTs30 = npuDetTs30
                    npuDetTs30 = -1.0
                }
                val due = lastDisp30 < 0.0 || (now - lastDisp30) >= minDt30
                if (!due || now < visBusy30) continue
                lastDisp30 = now
                val gap30 = VioRunner.maxNpuRefreshGapSecForHz(30)
                if (readyTs30 > 0.0 && readyTs30 < now - 2e-4 && (now - readyTs30) <= gap30) {
                    readyTs30 = -1.0
                    lastNpuTs30 = now
                    npu30++
                    if (VioRunner.shouldLaunchAsyncNpuJob(npuDetTs30 > 0.0, readyTs30 > 0.0, lastLaunch30, now)) {
                        npuDetTs30 = now
                        lastLaunch30 = now
                        npuBusy30 = now + 0.052
                    }
                    visBusy30 = now + 0.0125
                } else {
                    assertTrue(VioRunner.shouldPipelineAsyncNpu(30, true, 135, lastNpuTs30, now, detectorMode = VioDetectorMode.RACO_COV))
                    if (VioRunner.shouldLaunchAsyncNpuJob(npuDetTs30 > 0.0, readyTs30 > 0.0, lastLaunch30, now)) {
                        npuDetTs30 = now
                        lastLaunch30 = now
                        npuBusy30 = now + 0.052
                    }
                    klt30++
                    visBusy30 = now + 0.0105
                }
            }
            assertEquals("Expected exact 90/90 frames (30.0 Hz wall-clock over 3.0 s) even under 52 ms NPU load", 90, npu30 + klt30)
            assertTrue("Expected >= 40 async NPU anchor updates in 3.0 s, got $npu30", npu30 >= 40)
        }

        // Pure 60 Hz NPU XFeat + LighterGlue + PoseLib verification (RaCo OFF, ~9.8 ms/frame):
        // 180 / 180 frames at 60.0 Hz are synchronous NPU frames with ZERO interleaved KLT frames!
        run {
            val tick60 = 1.0 / 60.0
            val minDt = VioRunner.minVisualDtForHz(60)
            var lastDisp = -1.0
            var busy = 0.0
            var syncNpu60 = 0
            var klt60 = 0
            var lastNpu = -1.0
            for (k in 0 until 180) {
                val now = k * tick60
                val due = lastDisp < 0.0 || (now - lastDisp) >= minDt
                if (!due || now < busy) continue
                lastDisp = now
                val useKlt = VioRunner.shouldPipelineAsyncNpu(60, true, 180, lastNpu, now) ||
                    VioRunner.shouldUseInterleavedKltFrame(60, true, 180, lastNpu, now, false, 0)
                if (useKlt) {
                    klt60++
                } else {
                    syncNpu60++
                    lastNpu = now
                }
                busy = now + 0.0098 // XFeat (~4.1 ms) + LighterGlue (~5.0 ms) + PoseLib (~0.7 ms)
            }
            assertEquals("Expected 180/180 synchronous 60.0 Hz NPU frames over 3.0 s", 180, syncNpu60)
            assertEquals("Expected ZERO interleaved KLT frames when RaCo is OFF", 0, klt60)
        }
    }

    @Test
    fun widePreviewCapsToVioResolutionWithoutExceedingAnalysis() {
        val fold5Textures = listOf(
            4080 to 3060, 4000 to 3000, 3648 to 2736,
            1920 to 1440, 1440 to 1080, 960 to 720, 640 to 480, 320 to 240,
            1920 to 1080, 1280 to 720,
        )
        assertEquals(960 to 720, CameraInfo.choosePreviewDims(4000, 3000, fold5Textures, maxLongSide = 960))
        assertEquals(960 to 720, CameraInfo.choosePreviewDims(4080, 3060, fold5Textures, maxLongSide = 960))
        assertEquals(960 to 720, CameraInfo.choosePreviewDims(1920, 1440, fold5Textures, maxLongSide = 960))
        assertEquals(640 to 480, CameraInfo.choosePreviewDims(4000, 3000, fold5Textures, maxLongSide = 640))
        // Galaxy A23 safeguard: never exceed analysis size even if VIO cap is larger.
        assertEquals(640 to 480, CameraInfo.choosePreviewDims(640, 480, fold5Textures, maxLongSide = 960))
        assertEquals(1920 to 1440, CameraInfo.choosePreviewDims(4000, 3000, fold5Textures, maxLongSide = 1920))
    }
}
