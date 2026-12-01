package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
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
}
