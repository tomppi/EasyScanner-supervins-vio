package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TargetTracker3DTest {

    private val identityPose = RigidPose(
        r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        t = doubleArrayOf(0.0, 0.0, 0.0),
    )

    @Test
    fun locksOntoLaserTargetIgnoresBackWallAndCropsWallIn3D() {
        val tracker = TargetTracker3D()
        val fx = 665.0; val fy = 665.0; val cx = 480.0; val cy = 360.0

        // 40 laser points on foreground box at X=+50 mm, Z=240 mm + 80 laser points on back wall at Z=630 mm.
        val pts = ArrayList<Float>()
        for (i in 0 until 40) {
            pts.add(50f)
            pts.add(-60f + i * 3f)
            pts.add(240f)
        }
        for (i in 0 until 80) {
            pts.add(60f)
            pts.add(-120f + i * 3f)
            pts.add(630f)
        }
        val camMm = pts.toFloatArray()
        val count = camMm.size / 3

        // Tap right on the foreground laser stripe: u = 665*(50/240) + 480 ≈ 618, v = 360
        val anchor = tracker.lockFromTap(
            tapU = 618f, tapV = 360f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = camMm,
            laserCount = count,
        )
        assertNotNull(anchor)
        anchor!!
        assertTrue("Expected laser target lock", anchor.isLaserTarget)
        assertEquals(0.24, anchor.wz, 0.02)

        // Update on same frame: target box hugs the foreground laser stripe at ~24 cm (~4.17 D)
        val upd = tracker.update(960, 720, fx, fy, cx, cy, identityPose, camMm, count)
        assertNotNull(upd)
        upd!!
        assertTrue(upd.laserInTarget)
        assertEquals(40, upd.laserInTargetCount)
        assertEquals(0.24, upd.distanceM, 0.015)
        assertEquals(1f / 0.24f, upd.focusDiopters, 0.3f)

        // 3D filter must keep ONLY the 40 foreground box points and drop all 80 back-wall points!
        val filtered = FloatArray(camMm.size)
        val kept = tracker.filterLaserPointsMm(camMm, 0, count, identityPose, filtered)
        assertEquals(40, kept)
        for (i in 0 until kept) {
            assertEquals(240f, filtered[i * 3 + 2], 1f)
        }
    }

    @Test
    fun tracks3DObjectTargetInSplatModeWithoutLaserAcrossCameraMotion() {
        val tracker = TargetTracker3D()
        val fx = 665.0; val fy = 665.0; val cx = 480.0; val cy = 360.0

        // Tap center of frame with no laser at 35 cm depth -> anchors at world (0, 0, 0.35).
        val anchor = tracker.lockFromTap(
            tapU = 480f, tapV = 360f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = null,
            laserCount = 0,
            fallbackDepthM = 0.35,
        )
        assertNotNull(anchor)
        assertFalse(anchor!!.isLaserTarget)
        assertEquals(0.35, anchor.wz, 1e-4)

        // Move camera 10 cm closer along +Z (so object is now 25 cm away) and 5 cm right (+X):
        // P_c = P_w - C_w => t = -C_w = (-0.05, 0, -0.10)
        val movedPose = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(-0.05, 0.0, -0.10),
        )
        var upd: TargetTracker3D.FrameUpdate? = null
        repeat(12) {
            upd = tracker.update(960, 720, fx, fy, cx, cy, movedPose, null, 0)
        }
        assertNotNull(upd)
        upd!!
        assertTrue(upd!!.visible)
        assertEquals(0.25, upd!!.distanceM, 0.015)
        assertEquals(4.0f, upd!!.focusDiopters, 0.25f)
        // Projected X should have shifted left of center (u = 480 + 665*(-0.05/0.25) = 347 px -> normCx ≈ 0.36)
        assertTrue("Expected target box shifted left after moving camera right, got normCx=${upd!!.normCx}",
            upd!!.normCx in 0.30f..0.42f)
    }
}
