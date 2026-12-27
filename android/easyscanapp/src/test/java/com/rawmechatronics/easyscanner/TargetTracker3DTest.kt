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

    @Test
    fun pureBoxAfIgnoresOffCenterLaserPointsInsideBox() {
        val fx = 720.0; val fy = 720.0; val cx = 480.0; val cy = 360.0
        val tracker = TargetTracker3D()
        tracker.setScanBox(
            TargetTracker3D.Anchor(
                wx = 0.0, wy = 0.0, wz = 0.40,
                halfX = 0.10, halfY = 0.10, halfZ = 0.10,
                isLaserTarget = true,
            ),
        )
        // Laser points strike the front-left corner of the 3D box (x=-8cm, z=32cm) instead of box center (0, 0, 40cm).
        val laserPts = FloatArray(12 * 3)
        for (i in 0 until 12) {
            laserPts[i * 3] = -80f
            laserPts[i * 3 + 1] = -30f + i * 5f
            laserPts[i * 3 + 2] = 320f
        }
        val upd = tracker.update(960, 720, fx, fy, cx, cy, identityPose, laserPts, 12)!!
        assertTrue(upd.visible)
        assertTrue(upd.laserInTarget)
        // Pure box AF fields stay locked on the 3D box center (40 cm -> 2.5 D, screen center 0.5).
        assertEquals(0.40, upd.boxCenterDepthM, 1e-4)
        assertEquals(2.5f, upd.boxFocusDiopters, 0.02f)
        assertEquals(0.5f, upd.boxNormCx, 0.02f)
        assertEquals(0.5f, upd.boxNormCy, 0.02f)
        // Meanwhile laser-weighted normCx moved left onto the laser stripe.
        assertTrue("Expected laser-weighted normCx shifted left, got ${upd.normCx}", upd.normCx < 0.40f)
    }

    @Test
    fun distortedBoxProjectionRoundTripsWithUndistortedTapRay() {
        val fx = 670.0; val fy = 670.0; val cx = 480.0; val cy = 360.0
        val dist = doubleArrayOf(0.039, -0.052, -0.0001, 0.001, 0.0)
        val uIn = 820.0; val vIn = 120.0
        val ray = TargetTracker3D.undistortPixelToRay(uIn, vIn, fx, fy, cx, cy, dist)
        val proj = TargetTracker3D.projectCamPoint(ray.first * 0.4, ray.second * 0.4, 0.4, fx, fy, cx, cy, dist)
        assertEquals(uIn.toFloat(), proj.first, 0.05f)
        assertEquals(vIn.toFloat(), proj.second, 0.05f)
        // Must differ noticeably from pinhole projection near frame corners.
        val pinhole = TargetTracker3D.projectCamPoint(ray.first * 0.4, ray.second * 0.4, 0.4, fx, fy, cx, cy, null)
        assertTrue(
            "Expected radial distortion shift near corner, got ${kotlin.math.abs(proj.first - pinhole.first)} px",
            kotlin.math.abs(proj.first - pinhole.first) > 2.0f,
        )
    }

    @Test
    fun laserOffTapSnapsToNearestMetricVioLandmarksInScreenConeInsteadOfFallback() {
        val tracker = TargetTracker3D()
        val fx = 665.0; val fy = 665.0; val cx = 480.0; val cy = 360.0

        // 5 foreground VIO landmarks near 0.62 m + 8 background wall landmarks near 1.45 m
        // inside the center tap cone, plus 4 close landmarks outside the tap cone.
        val lm = ArrayList<Float>()
        for (i in 0 until 5) {
            lm.add((-0.02f + i * 0.01f))
            lm.add((-0.01f + (i % 3) * 0.01f))
            lm.add(0.61f + (i % 3) * 0.01f)
        }
        for (i in 0 until 8) {
            lm.add((-0.04f + i * 0.01f))
            lm.add(0.02f)
            lm.add(1.45f)
        }
        for (i in 0 until 4) {
            lm.add(-0.35f)
            lm.add(-0.02f + i * 0.01f)
            lm.add(0.22f)
        }
        val landmarks = lm.toFloatArray()

        val upd = tracker.lockFromTap(
            tapU = 480f, tapV = 360f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = null,
            laserCount = 0,
            fallbackDepthM = 0.30,
            boxSizeM = 0.24,
            vioLandmarksWorldM = landmarks,
        )
        assertNotNull(upd)
        val anchor = tracker.anchor!!
        // Front landmark cluster at ~0.62 m -> center at 0.62 + 0.12 * 0.35 = 0.662 m (NOT 0.30 m fallback!).
        assertEquals(0.662, anchor.wz, 0.025)
        assertEquals(0.62, upd!!.distanceM, 0.025)

        // Tapping far outside any landmark cone cleanly falls back to fallbackDepthM (0.30 m).
        tracker.clear()
        val fb = tracker.lockFromTap(
            tapU = 880f, tapV = 660f,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = null,
            laserCount = 0,
            fallbackDepthM = 0.30,
            boxSizeM = 0.24,
            vioLandmarksWorldM = landmarks,
        )
        assertNotNull(fb)
        assertEquals(0.30, tracker.anchor!!.wz, 0.005)
    }

    @Test
    fun anchorToJsonSerializesSchemaCenterExtentsYawAndFlags() {
        val anchor = TargetTracker3D.Anchor(
            wx = 0.12, wy = -0.34, wz = 0.56,
            halfX = 0.11, halfY = 0.08, halfZ = 0.06,
            isLaserTarget = true,
            yawRad = 0.42,
        )
        val json = anchor.toJson()
        assertEquals("easyscanner.scan_box.v1", json.getString("schema"))
        assertEquals("m", json.getString("units"))
        assertEquals("z_up", json.getString("frame"))
        assertEquals(0.12, json.getDouble("wx"), 1e-9)
        assertEquals(-0.34, json.getDouble("wy"), 1e-9)
        assertEquals(0.56, json.getDouble("wz"), 1e-9)
        assertEquals(0.11, json.getDouble("half_x"), 1e-9)
        assertEquals(0.08, json.getDouble("half_y"), 1e-9)
        assertEquals(0.06, json.getDouble("half_z"), 1e-9)
        assertEquals(0.42, json.getDouble("yaw_rad"), 1e-9)
        assertTrue(json.getBoolean("is_laser_target"))
        val center = json.getJSONArray("center_m")
        assertEquals(3, center.length())
        assertEquals(0.12, center.getDouble(0), 1e-9)
        val halfs = json.getJSONArray("half_extents_m")
        assertEquals(3, halfs.length())
        assertEquals(0.06, halfs.getDouble(2), 1e-9)
    }

    @Test
    fun distortedLaserPointsAndCeilingStrideWorkNearFrameCorners() {
        val tracker = TargetTracker3D()
        val fx = 665.0; val fy = 665.0; val cx = 480.0; val cy = 360.0
        val dist = doubleArrayOf(-0.24, 0.08, 0.0, 0.0, 0.0)

        // 280 back-wall points first (exceeding cap=256) + 80 foreground corner points at (240, -180, 400 mm).
        val pts = FloatArray(360 * 3)
        for (i in 0 until 280) {
            pts[i * 3] = 0f
            pts[i * 3 + 1] = -80f + i * 0.5f
            pts[i * 3 + 2] = 950f
        }
        for (i in 280 until 360) {
            pts[i * 3] = 240f
            pts[i * 3 + 1] = -180f + (i - 280) * 0.15f
            pts[i * 3 + 2] = 400f
        }
        val cornerUv = TargetTracker3D.projectCamPoint(0.24, -0.18, 0.40, fx, fy, cx, cy, dist)
        val upd = tracker.lockFromTap(
            tapU = cornerUv.first, tapV = cornerUv.second,
            frameW = 960, frameH = 720,
            fx = fx, fy = fy, cx = cx, cy = cy,
            pose = identityPose,
            laserCamMm = pts,
            laserCount = 360,
            boxSizeM = 0.24,
            dist = dist,
        )
        assertNotNull(upd)
        assertTrue(upd!!.laserInTarget)
        assertEquals(0.40 + 0.12 * 0.35, tracker.anchor!!.wz, 0.025)
    }

    @Test
    fun resizeSyncsRoughMeshAnchorAndNullPoseKeepsAnchoredUpdate() {
        val tracker = TargetTracker3D()
        val anchor = TargetTracker3D.Anchor(0.0, 0.0, 0.40, 0.10, 0.08, 0.07, true)
        val rm = RoughMesh3D(
            surfacePtsWorldM = floatArrayOf(0f, 0f, 0.33f, 0.05f, 0f, 0.35f),
            surfaceNormalsWorld = floatArrayOf(0f, 0f, -1f, 0f, 0f, -1f),
            pointCount = 2,
            spacingM = 0.01f,
            anchor = anchor,
            viewCount = 3,
            stereoViewCount = 1,
        )
        tracker.setRoughMesh(rm)
        assertTrue(tracker.resizeAlongLocalAxis(0, +0.05))
        assertEquals(tracker.anchor, tracker.roughMesh!!.anchor)
        tracker.scaleBox(1.15)
        assertEquals(tracker.anchor, tracker.roughMesh!!.anchor)

        val hidden = tracker.update(960, 720, 665.0, 665.0, 480.0, 360.0, pose = null, laserCamMm = null, laserCount = 0)
        assertNotNull("Transient null pose must keep anchored FrameUpdate instead of null", hidden)
        assertTrue(hidden!!.locked && hidden.anchored3D)
        assertFalse(hidden.visible)
    }

    @Test
    fun laserRollingShutterUsesDistortedRowWithLensDistortion() {
        fun makeResult(): FrameResult {
            val r = FrameResult()
            val hdr = FrameResult.H.LEN
            r.data[FrameResult.H.FX] = 665f
            r.data[FrameResult.H.FY] = 665f
            r.data[FrameResult.H.CX] = 480f
            r.data[FrameResult.H.CY] = 360f
            r.data[hdr] = FrameResult.Layer.LASER_CAM.toFloat()
            r.data[hdr + 1] = 3f
            r.data[hdr + 2] = 1f
            r.data[hdr + 3] = 0f
            r.data[hdr + 4] = -150f
            r.data[hdr + 5] = 300f
            r.length = hdr + 6
            return r
        }
        val rPin = makeResult()
        val rDist = makeResult()
        val omega = doubleArrayOf(2.0, 0.0, 0.0)
        val vel = doubleArrayOf(0.0, 0.0, 0.0)
        assertEquals(1, LaserRollingShutter.unskewLaserCamInPlace(rPin, 0.015, omega, vel, 720, dist = null))
        assertEquals(1, LaserRollingShutter.unskewLaserCamInPlace(rDist, 0.015, omega, vel, 720, dist = doubleArrayOf(-0.28, 0.08, 0.0, 0.0, 0.0)))
        val yPin = rPin.data[FrameResult.H.LEN + 4]
        val yDist = rDist.data[FrameResult.H.LEN + 4]
        assertTrue(
            "Expected distorted row timing to change unskewed Y meaningfully (pin=$yPin, dist=$yDist)",
            kotlin.math.abs(yDist - yPin) > 0.15f,
        )
    }

    @Test
    fun resizeTopFaceZKeepsBottomPlanePinnedAndMovesLidOneToOne() {
        val tracker = TargetTracker3D()
        // Bottom at z = 0.05 m, height = 0.14 m -> wz = 0.12 m, halfZ = 0.07 m, top = 0.19 m
        val anchor = TargetTracker3D.Anchor(0.10, -0.05, 0.12, 0.11, 0.09, 0.07, true, yawRad = 0.3)
        tracker.setScanBox(anchor, clearMesh = true)

        assertTrue(tracker.resizeTopFaceZ(+0.08))
        val taller = tracker.anchor!!
        // Bottom stays glued to 0.05 m; top raises by +0.08 m to 0.27 m (height = 0.22 m)
        assertEquals(0.05, taller.wz - taller.halfZ, 1e-6)
        assertEquals(0.27, taller.wz + taller.halfZ, 1e-6)
        assertEquals(0.11, taller.halfZ, 1e-6)
        assertEquals(0.10, taller.wx, 1e-6)
        assertEquals(-0.05, taller.wy, 1e-6)

        // Shrinking clamps at MIN_AXIS_HALF_M * 2 while keeping bottom glued to 0.05 m
        assertTrue(tracker.resizeTopFaceZ(-0.30))
        val clamped = tracker.anchor!!
        assertEquals(0.05, clamped.wz - clamped.halfZ, 1e-6)
        assertEquals(TargetTracker3D.MIN_AXIS_HALF_M, clamped.halfZ, 1e-6)
    }
}
