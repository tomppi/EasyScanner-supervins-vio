package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StereoDepthEngineTest {

    @Test
    fun segmentForegroundIsolatesNearestObjectAndComputesHarmonicFocus() {
        val w = StereoDepthEngine.W
        val h = StereoDepthEngine.H
        val depth = FloatArray(w * h) { 1.40f } // background wall at 1.40 m

        // Place foreground object in center spanning 0.30 m .. 0.36 m
        for (y in 70 until 170) {
            for (x in 110 until 210) {
                depth[y * w + x] = 0.30f + 0.06f * ((x - 110) / 100f)
            }
        }

        val fg = StereoDepthEngine.segmentForeground(depth)
        assertNotNull("Expected foreground object cluster", fg)
        fg!!
        assertTrue("zMean should be near 0.33m, got ${fg.zMeanM}", fg.zMeanM in 0.28f..0.38f)
        assertTrue("Background wall must be masked out", !fg.mask[10 * w + 10])
        assertTrue("Foreground center must be kept", fg.mask[120 * w + 160])
        // Harmonic mean of ~0.30..0.36 m is ~3.0 diopters
        assertTrue("Optimal diopters should be ~2.5..3.6D, got ${fg.optimalDiopters}", fg.optimalDiopters in 2.4f..3.8f)
    }

    @Test
    fun focusDioptersFromLaserCamIgnoresBackgroundWall() {
        // 20 points on foreground object at 300-340 mm, 20 points on wall behind at 1200 mm
        val pts = FloatArray(40 * 3)
        for (i in 0 until 20) {
            pts[i * 3 + 2] = 300f + i * 2f
        }
        for (i in 20 until 40) {
            pts[i * 3 + 2] = 1200f
        }
        val res = StereoDepthEngine.focusDioptersFromLaserCamMm(pts, 40)
        assertNotNull(res)
        val (diopters, medM) = res!!
        assertTrue("Median foreground Z should be near 0.32m, got $medM", medM in 0.28f..0.40f)
        assertTrue("Diopters should focus near 3D, got $diopters", diopters in 2.4f..3.6f)
    }

    @Test
    fun focusDioptersAlwaysTracksClosestLaserPointNotSlopedBackOrWall() {
        // Case 1: Sloped tabletop / object running continuously from 180 mm to 480 mm (300 pts).
        // Must lock onto the closest ~180–190 mm front (~5.4 D), NOT pull back to ~25 cm (~4.0 D).
        val sloped = FloatArray(300 * 3)
        for (i in 0 until 300) {
            sloped[i * 3 + 2] = 180f + i * 1.0f
        }
        val slopedRes = StereoDepthEngine.focusDioptersFromLaserCamMm(sloped, 300)
        assertNotNull(slopedRes)
        assertTrue("Expected closest point ~0.185 m, got ${slopedRes!!.second}", slopedRes.second in 0.175f..0.198f)
        assertTrue("Expected focus >= 5.05 D on closest point, got ${slopedRes.first}", slopedRes.first >= 5.05f)

        // Case 2: Tiny 5-pixel closest tip at 200 mm + 3 isolated specular glints at 95..110 mm
        // + 350 background wall points at 450 mm. Must skip glints and lock dead-on to 200 mm (5.0 D)!
        val nTiny = 3 + 5 + 350
        val tiny = FloatArray(nTiny * 3)
        tiny[0 * 3 + 2] = 95f
        tiny[1 * 3 + 2] = 105f
        tiny[2 * 3 + 2] = 110f
        for (i in 0 until 5) tiny[(3 + i) * 3 + 2] = 200f + i * 1.5f
        for (i in 0 until 350) tiny[(8 + i) * 3 + 2] = 450f + (i % 10) * 1.0f
        val tinyRes = StereoDepthEngine.focusDioptersFromLaserCamMm(tiny, nTiny)
        assertNotNull(tinyRes)
        assertTrue("Expected closest 5-pt tip ~0.203 m, got ${tinyRes!!.second}", tinyRes.second in 0.195f..0.215f)
        assertTrue("Expected ~4.9 D on closest 5-pt tip, got ${tinyRes.first}", tinyRes.first in 4.65f..5.15f)
    }

    @Test
    fun filterLaserPointsKeepsForegroundAndRejectsBackgroundAndSpecularGhosts() {
        val w = StereoDepthEngine.W
        val h = StereoDepthEngine.H
        val depth = FloatArray(w * h) { 1.50f }
        for (y in 80 until 160) {
            for (x in 120 until 200) {
                depth[y * w + x] = 0.40f
            }
        }
        val fg = StereoDepthEngine.segmentForeground(depth)!!
        val out = CreStereoRunner.FrameOutput(
            disparityPx = FloatArray(w * h),
            depthMeters = depth,
            rectLeftRgb = ByteArray(w * h * 3),
            rectifyMs = 2.0, inferMs = 78.0,
            centerDepthM = 0.40, medianDepthM = 0.40, p10DepthM = 0.38, p90DepthM = 1.50,
            validPct = 100.0, meanDispPx = 8.5,
        )
        val snap = StereoDepthEngine.DepthSnapshot(
            timestampNs = 1000L,
            capturedAtMs = System.currentTimeMillis(),
            output = out,
            rectInfo = CreStereoRunner.RectifyInfo(229.0, 0.01492, true),
            foreground = fg,
            poseAtFrame = null,
        )

        // 3 laser points in Wide camera frame (mm):
        //  0: on object center (0, 0, 400 mm) -> KEEP
        //  1: specular ghost on object center at wrong depth (0, 0, 750 mm) -> REJECT (ghost)
        //  2: background wall top-left (-350, -250, 1500 mm) -> REJECT (mask)
        val pts = floatArrayOf(
            0f, 0f, 400f,
            0f, 0f, 750f,
            -350f, -250f, 1500f,
        )
        val stats = StereoDepthEngine.filterLaserPoints(
            pointsCamMm = pts, pointCount = 3,
            wideFx = 648.0, wideFy = 648.0, wideCx = 480.0, wideCy = 360.0,
            wideW = 960, wideH = 720,
            liveFrame = snap,
            lockedVolume = null,
            worldFromCamPose = null,
            maxStereoDeltaM = 0.08f,
        )
        assertEquals(1, stats.kept)
        assertEquals(1, stats.rejectedGhost)
        assertEquals(1, stats.rejectedMask)
        assertEquals(400f, pts[2], 1e-3f)
    }

    @Test
    fun rectLPoseFromWidePreservesExactWorldCoordinates() {
        // Simulated Fold5 baseline: Wide shifted +15 mm in X relative to UW, with slight rotation.
        val info = CreStereoRunner.RectifyInfo(
            fRectPx = 229.0,
            baselineMeters = 0.015,
            leftIsUw = true,
            rWideFromRectL = doubleArrayOf(
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            ),
            tWideFromRectL = doubleArrayOf(0.015, 0.0, 0.0),
        )
        // Camera translated by (0.10, -0.05, 0.20) in world space (world-to-cam t = -R * C).
        val widePose = RigidPose(
            r = doubleArrayOf(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(-0.05, -0.10, -0.20),
        )
        val rectPose = info.rectLPoseFromWide(widePose)
        val pRectL = doubleArrayOf(0.04, -0.02, 0.35)
        // Expected point in Wide: pRectL + (0.015, 0, 0)
        val wFromWide = widePose.cameraToWorld(pRectL[0] + 0.015, pRectL[1], pRectL[2])
        val wFromRect = rectPose.cameraToWorld(pRectL[0], pRectL[1], pRectL[2])
        assertEquals(wFromWide[0], wFromRect[0], 1e-9)
        assertEquals(wFromWide[1], wFromRect[1], 1e-9)
        assertEquals(wFromWide[2], wFromRect[2], 1e-9)
    }

    @Test
    fun projectRectMaskToWideUnrotates90DegRectifiedMask() {
        val rw = StereoDepthEngine.W
        val rh = StereoDepthEngine.H
        val fgMask = BooleanArray(rw * rh)
        // Draw foreground block along +x in RectL (right of center: u in [200..260], v in [105..135]).
        for (v in 105..135) {
            for (u in 200..260) {
                fgMask[v * rw + u] = true
            }
        }
        // 90-deg CCW rotation around +Z: X_wide = R * X_rectL maps +x_rectL -> +y_wide, +y_rectL -> -x_wide.
        val rectInfo = CreStereoRunner.RectifyInfo(
            fRectPx = 220.0,
            baselineMeters = 0.015,
            leftIsUw = false,
            rWideFromRectL = doubleArrayOf(
                0.0, -1.0, 0.0,
                1.0, 0.0, 0.0,
                0.0, 0.0, 1.0,
            ),
            tWideFromRectL = doubleArrayOf(0.0, 0.0, 0.0),
        )
        val wideW = 320
        val wideH = 240
        val wideK = doubleArrayOf(220.0, 220.0, 160.0, 120.0)
        val wideMask = StereoDepthEngine.projectRectMaskToWide(fgMask, rectInfo, wideK, wideW, wideH)
        assertEquals(wideW * wideH, wideMask.size)

        // +x_rectL (u=230, v=120 -> x_r/z = +70/220) must land at bottom center of Wide (u=160, v=190).
        assertTrue("Rotated foreground must land at bottom-center in Wide", wideMask[190 * wideW + 160])
        // Original right-center pixel (u=230, v=120) must NOT remain foreground after 90-deg un-rectification.
        assertFalse("Un-rotated right-center pixel must be background in Wide", wideMask[120 * wideW + 230])
        assertFalse("Top-center pixel must be background in Wide", wideMask[50 * wideW + 160])
    }

    @Test
    fun filterLaserPointsTransformsIntoStaleSnapshotPoseAndPassesOutOfFov() {
        val w = StereoDepthEngine.W
        val h = StereoDepthEngine.H
        val depth = FloatArray(w * h) { 1.50f }
        // Foreground object centered at (0, 0, 0.40 m) in snapshot poseA (identity).
        for (y in 80 until 160) {
            for (x in 120 until 200) {
                depth[y * w + x] = 0.40f
            }
        }
        val fg = StereoDepthEngine.segmentForeground(depth)!!
        val out = CreStereoRunner.FrameOutput(
            disparityPx = FloatArray(w * h),
            depthMeters = depth,
            rectLeftRgb = ByteArray(w * h * 3),
            rectifyMs = 2.0, inferMs = 78.0,
            centerDepthM = 0.40, medianDepthM = 0.40, p10DepthM = 0.38, p90DepthM = 1.50,
            validPct = 100.0, meanDispPx = 8.5,
        )
        val poseAtSnap = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(0.0, 0.0, 0.0),
        )
        val snap = StereoDepthEngine.DepthSnapshot(
            timestampNs = 1000L,
            capturedAtMs = System.currentTimeMillis(),
            output = out,
            rectInfo = CreStereoRunner.RectifyInfo(229.0, 0.01492, false),
            foreground = fg,
            poseAtFrame = poseAtSnap,
        )

        // Camera moved +0.25 m along +X in world space: X_curr = X_world - (0.25, 0, 0) => t = (-0.25, 0, 0).
        val currPose = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(-0.25, 0.0, 0.0),
        )
        // Point 0: world (0, 0, 0.40 m) seen in currPose at (-250, 0, 400) mm -> transforms back to (0,0,0.40) -> KEEP!
        // Point 1: out-of-FOV far-right point (900, 0, 400) mm (world +1.15 m -> u >> 320 in snap) -> PASS THROUGH!
        // Point 2: background wall point in snap FOV (-0.30, -0.20, 1.50) world -> (-550, -200, 1500) mm in curr -> REJECT!
        val pts = floatArrayOf(
            -250f, 0f, 400f,
            900f, 0f, 400f,
            -550f, -200f, 1500f,
        )
        val stats = StereoDepthEngine.filterLaserPoints(
            pointsCamMm = pts, pointCount = 3,
            wideFx = 648.0, wideFy = 648.0, wideCx = 480.0, wideCy = 360.0,
            wideW = 960, wideH = 720,
            liveFrame = snap,
            lockedVolume = null,
            worldFromCamPose = currPose,
            maxStereoDeltaM = 0.08f,
        )
        assertEquals("Transformed foreground + out-of-FOV point should both be kept", 2, stats.kept)
        assertEquals("Only in-FOV background point should be rejected", 1, stats.rejectedMask)
        assertEquals(0, stats.rejectedGhost)
        assertEquals(-250f, pts[0], 1e-3f)
        assertEquals(900f, pts[3], 1e-3f)
    }

    @Test
    fun releaseGuardsExecutorAndLeavesBusyFalse() {
        val engine = StereoDepthEngine()
        engine.enabled = true
        engine.release()
        // Repeated release and submitPair after release must never throw RejectedExecutionException or stick busy=true.
        engine.release()
        val dummyUw = StereoLaserTriangulator.UwYuvFrame(
            y = ByteArray(16), u = ByteArray(8), v = ByteArray(8),
            width = 4, height = 4, yStride = 4, uvStride = 4, uvPixelStride = 2,
            timestampNs = 1000L,
        )
        engine.submitPair(
            ByteArray(16), ByteArray(8), ByteArray(8), 4, 4, 2,
            1000L, dummyUw, null, false,
        )
        assertFalse(engine.ready)
        assertFalse(engine.isBusy())
    }
}
