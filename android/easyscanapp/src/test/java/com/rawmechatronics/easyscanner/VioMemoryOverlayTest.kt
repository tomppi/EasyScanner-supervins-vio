package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VioMemoryOverlayTest {

    @Test
    fun shouldPreservePreScanMemory_respectsColdStartAndPreScanStates() {
        // Cold start with empty memory resets cleanly
        assertFalse(
            VioRunner.shouldPreservePreScanMemory(
                targetBoxLocked = false,
                localMapLandmarks = 0,
                localMapFrozen = 0,
                vioPointsOverlayOn = false,
                trackRoiOn = false,
                preScanVioActive = false,
            ),
        )
        // Explicit PRE-VIO pass with >= 10 landmarks preserves memory
        assertTrue(
            VioRunner.shouldPreservePreScanMemory(
                targetBoxLocked = false,
                localMapLandmarks = 12,
                localMapFrozen = 0,
                vioPointsOverlayOn = false,
                trackRoiOn = false,
                preScanVioActive = true,
            ),
        )
        // Frozen memorized points (>= 15) always preserve memory even if overlay was toggled off
        assertTrue(
            VioRunner.shouldPreservePreScanMemory(
                targetBoxLocked = false,
                localMapLandmarks = 20,
                localMapFrozen = 15,
                vioPointsOverlayOn = false,
                trackRoiOn = false,
                preScanVioActive = false,
            ),
        )
        // PTS overlay or ROI active with >= 25 landmarks preserves memory
        assertTrue(
            VioRunner.shouldPreservePreScanMemory(
                targetBoxLocked = false,
                localMapLandmarks = 25,
                localMapFrozen = 4,
                vioPointsOverlayOn = true,
                trackRoiOn = false,
                preScanVioActive = false,
            ),
        )
        // Locked 3D Scan Box always preserves memory even with 0 local map landmarks
        assertTrue(
            VioRunner.shouldPreservePreScanMemory(
                targetBoxLocked = true,
                localMapLandmarks = 0,
                localMapFrozen = 0,
                vioPointsOverlayOn = false,
                trackRoiOn = false,
                preScanVioActive = false,
            ),
        )
    }

    @Test
    fun projectIntoSlot_bucketsActiveMemObjMemBgRelockAndCullsInvalidDepths() {
        val overlay = VioMemoryOverlay()
        val pose = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920,
            height = 1440,
            fx = 1000.0,
            fy = 1000.0,
            cx = 960.0,
            cy = 720.0,
            dist = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0),
        )

        // 6 points:
        // 0: active (flags=0) at (0, 0, 0.5) -> (960, 720)
        // 1: frozen in-ROI (FLAG_FROZEN | FLAG_IN_ROI) at (0.1, -0.05, 0.5) -> (1160, 620)
        // 2: frozen background (FLAG_FROZEN) at (-0.1, 0.05, 0.5) -> (760, 820)
        // 3: relocked frozen in-ROI (FLAG_FROZEN | FLAG_IN_ROI | FLAG_RELOCKED) at (0.05, 0.05, 0.5) -> (1060, 820)
        // 4: behind camera (z = -0.2) -> culled
        // 5: beyond max depth (z = 5.0) -> culled
        val pts = floatArrayOf(
            0.0f, 0.0f, 0.5f, 0f,
            0.1f, -0.05f, 0.5f, (VioMemoryOverlay.FLAG_FROZEN or VioMemoryOverlay.FLAG_IN_ROI).toFloat(),
            -0.1f, 0.05f, 0.5f, VioMemoryOverlay.FLAG_FROZEN.toFloat(),
            0.05f, 0.05f, 0.5f, (VioMemoryOverlay.FLAG_FROZEN or VioMemoryOverlay.FLAG_IN_ROI or VioMemoryOverlay.FLAG_RELOCKED).toFloat(),
            0.0f, 0.0f, -0.2f, VioMemoryOverlay.FLAG_FROZEN.toFloat(),
            0.0f, 0.0f, 5.0f, VioMemoryOverlay.FLAG_FROZEN.toFloat(),
        )

        val dstRoiOn = VioMemoryOverlay.FrameSnapshot(16)
        overlay.projectIntoSlot(pts, 6, pose, cam, roiActive = true, dst = dstRoiOn)
        assertEquals(1, dstRoiOn.activeCount)
        assertEquals(960f, dstRoiOn.activePx[0], 1e-3f)
        assertEquals(720f, dstRoiOn.activePx[1], 1e-3f)
        assertEquals(1, dstRoiOn.memObjCount)
        assertEquals(1160f, dstRoiOn.memObjPx[0], 1e-3f)
        assertEquals(620f, dstRoiOn.memObjPx[1], 1e-3f)
        assertEquals(1, dstRoiOn.memBgCount)
        assertEquals(760f, dstRoiOn.memBgPx[0], 1e-3f)
        assertEquals(820f, dstRoiOn.memBgPx[1], 1e-3f)
        assertEquals(1, dstRoiOn.relockCount)
        assertEquals(1060f, dstRoiOn.relockPx[0], 1e-3f)
        assertEquals(820f, dstRoiOn.relockPx[1], 1e-3f)
        assertEquals(2, dstRoiOn.roiMapPts)

        // With roiActive = false, ALL frozen non-relocked points go into memObj (0 in memBg)
        val dstRoiOff = VioMemoryOverlay.FrameSnapshot(16)
        overlay.projectIntoSlot(pts, 6, pose, cam, roiActive = false, dst = dstRoiOff)
        assertEquals(1, dstRoiOff.activeCount)
        assertEquals(2, dstRoiOff.memObjCount)
        assertEquals(0, dstRoiOff.memBgCount)
        assertEquals(1, dstRoiOff.relockCount)
    }

    @Test
    fun projectIntoSlot_appliesRadialDistortionCorrectly() {
        val overlay = VioMemoryOverlay()
        val pose = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        // k1 = 0.2 -> at xn = 0.5, yn = 0, r2 = 0.25 -> rad = 1 + 0.2*0.25 = 1.05 -> xd = 0.525
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920,
            height = 1440,
            fx = 1000.0,
            fy = 1000.0,
            cx = 960.0,
            cy = 720.0,
            dist = doubleArrayOf(0.2, 0.0, 0.0, 0.0, 0.0),
        )
        val pts = floatArrayOf(0.25f, 0.0f, 0.5f, 0f)
        val dst = VioMemoryOverlay.FrameSnapshot(4)
        overlay.projectIntoSlot(pts, 1, pose, cam, roiActive = false, dst = dst)
        assertEquals(1, dst.activeCount)
        assertEquals(960f + 525f, dst.activePx[0], 1e-2f)
        assertEquals(720f, dst.activePx[1], 1e-2f)
    }

    @Test
    fun projectIntoSlot_dedupsDenseOverlappingMemoryPointsWhilePreservingActiveAndRelock() {
        val overlay = VioMemoryOverlay()
        val pose = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920,
            height = 1440,
            fx = 1000.0,
            fy = 1000.0,
            cx = 960.0,
            cy = 720.0,
            dist = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        // 500 frozen in-ROI points stacked on the exact same screen cell + 20 active + 10 relocked
        val total = 530
        val pts = FloatArray(total * 4)
        for (i in 0 until 500) {
            pts[i * 4] = 0.0f
            pts[i * 4 + 1] = 0.0f
            pts[i * 4 + 2] = 0.5f
            pts[i * 4 + 3] = (VioMemoryOverlay.FLAG_FROZEN or VioMemoryOverlay.FLAG_IN_ROI).toFloat()
        }
        for (i in 500 until 520) {
            pts[i * 4] = 0.0f
            pts[i * 4 + 1] = 0.0f
            pts[i * 4 + 2] = 0.5f
            pts[i * 4 + 3] = 0f
        }
        for (i in 520 until 530) {
            pts[i * 4] = 0.0f
            pts[i * 4 + 1] = 0.0f
            pts[i * 4 + 2] = 0.5f
            pts[i * 4 + 3] = (VioMemoryOverlay.FLAG_FROZEN or VioMemoryOverlay.FLAG_IN_ROI or VioMemoryOverlay.FLAG_RELOCKED).toFloat()
        }
        val dst = VioMemoryOverlay.FrameSnapshot(total)
        overlay.projectIntoSlot(pts, total, pose, cam, roiActive = true, dst = dst)
        // All 500 overlapping frozen object points collapse into 1 screen cell; active & relock are never thinned
        assertEquals(1, dst.memObjCount)
        assertEquals(20, dst.activeCount)
        assertEquals(10, dst.relockCount)
        assertEquals(510, dst.roiMapPts)
    }
}
