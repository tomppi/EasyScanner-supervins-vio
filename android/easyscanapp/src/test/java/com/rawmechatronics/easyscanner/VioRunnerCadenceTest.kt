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
}
