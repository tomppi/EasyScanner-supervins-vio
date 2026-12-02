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
    fun placesFixed3DScanBoxEncapsulatingObjectProjects8CornersAndCropsWallStrictly() {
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

        // Even if the tap lands near the 63 cm wall projection (u=543, v=360), it must snap to
        // the 24 cm foreground object and encapsulate it inside the 24 cm 3D Scan Box!
        val upd = tracker.lockFromTap(
            tapU = 543f, tapV = 360f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = camMm,
            laserCount = count,
            boxSizeM = 0.24,
        )
        assertNotNull(upd)
        upd!!
        val anchor = tracker.anchor!!
        assertTrue("Expected laser target lock", anchor.isLaserTarget)
        assertTrue("Expected 8 projected 3D cube corners (16 floats)", upd.cornersPx != null && upd.cornersPx!!.size == 16)
        // Center is offset slightly inward (+35% of half = +4.2 cm -> ~0.282 m) so front face is at ~0.16 m
        // and the box cleanly encapsulates the front at 0.24 m + depth behind it (up to 0.40 m)!
        assertEquals(0.282, anchor.wz, 0.02)
        assertTrue(upd.laserInTarget)
        assertEquals(40, upd.laserInTargetCount)
        assertEquals(0.24, upd.distanceM, 0.015)

        // 3D AABB filter must keep ONLY the 40 foreground box points and drop all 80 back-wall points!
        val filtered = FloatArray(camMm.size)
        val kept = tracker.filterLaserPointsMm(camMm, 0, count, identityPose, filtered)
        assertEquals(40, kept)
        for (i in 0 until kept) {
            assertEquals(240f, filtered[i * 3 + 2], 1f)
        }

        // Box must NEVER drift across repeated updates!
        val wx0 = anchor.wx; val wy0 = anchor.wy; val wz0 = anchor.wz
        repeat(20) {
            tracker.update(960, 720, fx, fy, cx, cy, identityPose, camMm, count)
        }
        assertEquals(wx0, tracker.anchor!!.wx, 1e-9)
        assertEquals(wy0, tracker.anchor!!.wy, 1e-9)
        assertEquals(wz0, tracker.anchor!!.wz, 1e-9)

        // Interactive resize and Near/Far depth nudge work cleanly.
        tracker.adjustBoxSizeM(+0.06)
        assertEquals(0.30, tracker.anchor!!.sizeM, 1e-6)
        assertTrue(tracker.nudgeDepthAlongView(-0.03, identityPose))
        assertEquals(wz0 - 0.03, tracker.anchor!!.wz, 1e-6)
    }

    @Test
    fun locksImmediatelyPreVioOnLaserTapAndPromotesTo3DWhenVioStarts() {
        val tracker = TargetTracker3D()
        val fx = 665.0; val fy = 665.0; val cx = 480.0; val cy = 360.0
        val pts = FloatArray(30 * 3)
        for (i in 0 until 30) {
            pts[i * 3] = 40f
            pts[i * 3 + 1] = -45f + i * 3f
            pts[i * 3 + 2] = 260f
        }
        val preUpd = tracker.lockFromTap(
            tapU = 580f, tapV = 360f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = null,
            laserCamMm = pts,
            laserCount = 30,
        )
        assertNotNull("Expected immediate pre-VIO reticle lock", preUpd)
        assertTrue(preUpd!!.visible)
        assertTrue(preUpd.laserInTarget)
        assertFalse(preUpd.anchored3D)

        val promoted = tracker.update(960, 720, fx, fy, cx, cy, identityPose, pts, 30)
        assertNotNull(promoted)
        assertTrue("Expected automatic promotion to 3D Scan Box", promoted!!.anchored3D)
        assertNotNull(promoted.cornersPx)
        assertNotNull(tracker.anchor)
    }

    @Test
    fun tracks3DObjectTargetInSplatModeWithoutLaserAcrossCameraMotion() {
        val tracker = TargetTracker3D()
        val fx = 665.0; val fy = 665.0; val cx = 480.0; val cy = 360.0

        val initUpd = tracker.lockFromTap(
            tapU = 480f, tapV = 360f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = null,
            laserCount = 0,
            fallbackDepthM = 0.35,
        )
        assertNotNull(initUpd)
        val anchor = tracker.anchor!!
        assertFalse(anchor.isLaserTarget)
        assertEquals(0.35, anchor.wz, 1e-4)

        val movedPose = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(-0.05, 0.0, -0.10),
        )
        var upd: TargetTracker3D.FrameUpdate? = null
        repeat(12) {
            upd = tracker.update(960, 720, fx, fy, cx, cy, movedPose, null, 0)
        }
        val finalUpd = upd!!
        assertTrue(finalUpd.visible)
        assertEquals(0.25, finalUpd.distanceM, 0.015)
        assertEquals(4.0f, finalUpd.focusDiopters, 0.25f)
        assertTrue("Expected box shifted left after moving camera right, got normCx=${finalUpd.normCx}",
            finalUpd.normCx in 0.28f..0.44f)
    }
}
