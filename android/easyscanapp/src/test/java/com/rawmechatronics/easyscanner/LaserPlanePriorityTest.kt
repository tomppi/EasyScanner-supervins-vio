package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ActivePlaneSource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LaserPlanePriorityTest {

    @Test
    fun validBoardPlaneAlwaysWinsOverStereoAutoPlane() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = true,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.BOARD_CALIB, d.source)
        assertTrue(d.useBoardPlane)
        assertFalse(d.shouldInjectAutoPlane)
        assertFalse(d.boardStaleFallback)
    }

    @Test
    fun explicitStereoDirectOverridesBoardPlane() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = true,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = true,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.AUTO_PLANE, d.source)
        assertFalse(d.useBoardPlane)
        assertTrue(d.shouldInjectAutoPlane)
        assertFalse(d.boardStaleFallback)
    }

    @Test
    fun staleBoardPlaneReportsExplicitStaleFallback() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = false,
            enginePlaneStale = true,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.AUTO_PLANE, d.source)
        assertFalse(d.useBoardPlane)
        assertTrue(d.shouldInjectAutoPlane)
        assertTrue(d.boardStaleFallback)
    }

    @Test
    fun staleBoardPlaneWithoutAutoPlaneStillFlagsStaleFallback() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = false,
            enginePlaneStale = true,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.NONE, d.source)
        assertFalse(d.useBoardPlane)
        assertTrue(d.shouldInjectAutoPlane)
        assertTrue(d.boardStaleFallback)
    }

    @Test
    fun uncalibratedStereoUsesAutoPlaneWhenLocked() {
        val locked = FrameProcessor.selectActivePlane(
            hasCalibFile = false,
            enginePlaneOk = false,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.AUTO_PLANE, locked.source)
        assertFalse(locked.useBoardPlane)
        assertTrue(locked.shouldInjectAutoPlane)
        assertFalse(locked.boardStaleFallback)

        val unlocked = FrameProcessor.selectActivePlane(
            hasCalibFile = false,
            enginePlaneOk = false,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.NONE, unlocked.source)
        assertFalse(unlocked.useBoardPlane)
        assertTrue(unlocked.shouldInjectAutoPlane)
        assertFalse(unlocked.boardStaleFallback)
    }

    @Test
    fun singleCameraModeUsesBoardPlaneWhenValid() {
        val ok = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = true,
            enginePlaneStale = false,
            stereoLaserEnabled = false,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.BOARD_CALIB, ok.source)
        assertTrue(ok.useBoardPlane)
        assertFalse(ok.shouldInjectAutoPlane)
        assertFalse(ok.boardStaleFallback)

        val none = FrameProcessor.selectActivePlane(
            hasCalibFile = false,
            enginePlaneOk = false,
            enginePlaneStale = false,
            stereoLaserEnabled = false,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.NONE, none.source)
        assertFalse(none.useBoardPlane)
        assertFalse(none.shouldInjectAutoPlane)
        assertFalse(none.boardStaleFallback)
    }

    @Test
    fun boardFreeRefitKeepsLiveLaserAfActiveWithoutLockingAutoPlane() {
        val samplePlane = AutoLaserPlane.PlaneModel(
            nx = 0.9659258,
            ny = 0.0,
            nz = 0.2588190,
            dMm = -70.0,
            residualMadMm = 0.65,
            inlierCount = 240,
            totalPoints = 260,
            zSpanMm = 220.0,
            framesAccepted = 12,
            source = AutoLaserPlane.SOURCE_STEREO,
        )

        // 1. Cold install (no active plane, no prior GOOD plane, no refit AF plane yet):
        //    epipolar stereo seed runs so Live Laser AF gets 3D points from Frame 1.
        assertTrue(
            FrameProcessor.shouldRunRefitAfStereoSeed(
                showPlaneRefitMarks = true,
                activeAutoPlane = null,
                priorGoodPlane = null,
                refitAfPlane = null,
            ),
        )

        // 2. As soon as refitAfPlane (preserved from prior stereo/VIO plane or locked after ~5 frames)
        //    is available, epipolar stereo shuts off while selectRefitAfFallbackPlane supplies LASER_CAM
        //    for Live Laser AF without locking autoLaserPlane.
        assertFalse(
            FrameProcessor.shouldRunRefitAfStereoSeed(
                showPlaneRefitMarks = true,
                activeAutoPlane = null,
                priorGoodPlane = null,
                refitAfPlane = samplePlane,
            ),
        )
        val fb = FrameProcessor.selectRefitAfFallbackPlane(
            showPlaneRefitMarks = true,
            activeAutoPlane = null,
            priorGoodPlane = null,
            refitAfPlane = samplePlane,
        )
        assertEquals(samplePlane, fb)

        // 3. End-to-end check: triangulateWidePixelsInto feeds 3D LASER_CAM points into LaserAfSpotTracker,
        //    keeping hudState.hasLaser == true and dynamically updating focus diopters during refit!
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1450.0, fy = 1450.0, cx = 960.0, cy = 720.0,
            dist = DoubleArray(5),
        )
        // Vertical laser stripe at z ~= 270 mm (`x = (70 - 0.258819*z)/0.9659258 ~= 0 -> u ~= 960`)
        val nPts = 64
        val widePx = FloatArray(nPts * 2)
        for (i in 0 until nPts) {
            widePx[i * 2] = 960f
            widePx[i * 2 + 1] = 300f + i * 12f
        }
        val triScratch = FloatArray(nPts * 3)
        val triCount = AutoLaserPlane.triangulateWidePixelsInto(fb!!, widePx, 0, nPts, cam, triScratch)
        assertEquals(nPts, triCount)

        val spot = LaserAfSpotTracker.detectObjectBreak(
            laserCamMm = triScratch,
            pointCount = triCount,
            fx = cam.fx, fy = cam.fy, cx = cam.cx, cy = cam.cy,
            frameW = cam.width, frameH = cam.height,
            maxDepthM = 1.1f,
            preferredDiopters = Double.NaN,
        )
        val tracker = LaserAfSpotTracker()
        val targetD = tracker.update(spot, nowMs = 1000L, scanning = false)
        assertTrue("Expected finite Live Laser AF diopters during board-free refit, got $targetD", targetD.isFinite() && targetD > 3.0f)
        assertTrue("Laser AF HUD must remain active during board-free refit", tracker.hudState.hasLaser)
    }

    @Test
    fun boardFreePlaneModeDefaultsToDistanceSweepAndSwitchesToVioOrbit() {
        assertEquals(
            AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP,
            AppSettings.BoardFreePlaneMode.fromPref(null),
        )
        assertEquals(
            AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP,
            AppSettings.BoardFreePlaneMode.fromPref("distance_sweep"),
        )
        assertEquals(
            AppSettings.BoardFreePlaneMode.VIO_ORBIT,
            AppSettings.BoardFreePlaneMode.fromPref("vio_orbit"),
        )
    }

    @Test
    fun wideBaselinePlaneWith34DegToeInIsAcceptedByAutoLaserPlane() {
        // Real 184.5 mm wide-baseline mount aimed at 33 cm -> yaw = +33.78 deg -> |nx| = 0.8311 (< old 0.85 cliff).
        val widePlane = AutoLaserPlane.PlaneModel(
            nx = 0.83112,
            ny = -0.01092,
            nz = 0.55598,
            dMm = -184.48,
            residualMadMm = 0.14,
            inlierCount = 6000,
            zSpanMm = 280.0,
            framesAccepted = 54,
            source = AutoLaserPlane.SOURCE_VIO_GUIDED_BA,
        )
        val ap = AutoLaserPlane()
        ap.seedPlane(widePlane)
        assertTrue("184.5 mm / 33.8 deg toe-in plane must be accepted", ap.lockedPlane != null)
        assertEquals(184.48, ap.lockedPlane!!.baselineMm, 0.05)

        // Degenerate camera-parallel plane (|nx|=0.40, |ny|=0.10, |nz|=0.91) must still be rejected.
        val apBad = AutoLaserPlane()
        apBad.seedPlane(widePlane.copy(nx = 0.40, ny = 0.10, nz = 0.911))
        assertTrue("camera-parallel degenerate plane must stay rejected", apBad.lockedPlane == null)
    }

    @Test
    fun horizonRollCalculatorHandlesPitchRollRotationsAndNadir() {
        val g = 9.81f
        // Upright level portrait -> 0 deg.
        assertEquals(0f, HorizonRollCalculator.computeRollCwDeg(0f, g, 0f, 0), 0.05f)
        // Pitched 45 deg down at desk, zero wrist roll -> still 0 deg.
        val g45 = (g * kotlin.math.cos(Math.toRadians(45.0))).toFloat()
        assertEquals(0f, HorizonRollCalculator.computeRollCwDeg(0f, g45, g45, 0), 0.05f)
        // Rolled +10 deg CW (right edge dipped -> upward reaction vector leans -X).
        val r10 = Math.toRadians(10.0)
        val gxCw = (-g45 * kotlin.math.sin(r10)).toFloat()
        val gyCw = (g45 * kotlin.math.cos(r10)).toFloat()
        assertEquals(10.0f, HorizonRollCalculator.computeRollCwDeg(gxCw, gyCw, g45, 0), 0.1f)
        // Rolled -12 deg CCW.
        val r12 = Math.toRadians(12.0)
        assertEquals(
            -12.0f,
            HorizonRollCalculator.computeRollCwDeg((g * kotlin.math.sin(r12)).toFloat(), (g * kotlin.math.cos(r12)).toFloat(), 0f, 0),
            0.1f,
        )
        // Pointing nearly straight down (nadir, inPlane < 0.22*g) -> NaN (suppressed).
        assertTrue(HorizonRollCalculator.computeRollCwDeg(0.5f, 0.5f, 9.78f, 0).isNaN())
        // Shortest-arc wrap smoothing across ±180 deg.
        val sm = HorizonRollCalculator.smoothRollDeg(178f, -178f, alpha = 0.5f)
        assertTrue("wrap smoothing must stay near ±180 (got $sm)", kotlin.math.abs(sm) >= 179.5f)
    }
}
