package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class LaserBoxMarkerTest {

    @Test
    fun flatGroundSweepAnchorsBottomAndDefaultsHeight() {
        val marker = LaserBoxMarker()
        marker.start()

        // Sweep a 22 cm x 12 cm rectangle on a flat table at world z = 0.050 m.
        val pts = ArrayList<Double>()
        for (ix in 0..22) {
            for (iy in 0..12) {
                val x = 0.20 + ix * 0.01 // 0.20 .. 0.42 (center 0.31, span 0.22)
                val y = -0.06 + iy * 0.01 // -0.06 .. +0.06 (center 0.00, span 0.12)
                pts.add(x)
                pts.add(y)
                pts.add(0.050)
            }
        }
        val snap = marker.feedWorldPoints(pts.toDoubleArray(), pts.size / 3)
        assertTrue(snap.active)
        assertTrue(snap.pointCount > 200)
        val a = snap.anchor
        assertNotNull(a)
        a!!

        // Center should match swept table footprint.
        assertEquals(0.31, a.wx, 0.015)
        assertEquals(0.00, a.wy, 0.015)
        // Footprint dimensions: ~22 cm + 3 cm pad = ~25 cm, ~12 cm + 3 cm pad = ~15 cm.
        assertEquals(0.25, a.halfX * 2.0, 0.02)
        assertEquals(0.15, a.halfY * 2.0, 0.02)
        // Flat ground sweep uses default height (14 cm) with bottom anchored 6 mm below z = 0.050 m.
        assertEquals(LaserBoxMarker.DEFAULT_GROUND_HEIGHT_M, a.halfZ * 2.0, 1e-6)
        assertEquals(0.050 - LaserBoxMarker.GROUND_BELOW_PAD_M, a.wz - a.halfZ, 0.002)
        assertTrue(a.isLaserTarget)

        // Stopping must also expose the fitted PreScanTableSurface with 15 mm heightmap cells.
        val stopped = marker.stop()
        val tbl = stopped.tableSurface
        assertNotNull("Expected PreScanTableSurface from flat ground sweep", tbl)
        tbl!!
        assertTrue("Expected horizontal normal nz > 0.99", tbl.nz > 0.99)
        assertEquals(0.0, tbl.planeHeightMeters(0.31, 0.0, 0.050), 0.001)
        assertTrue("Expected populated heightmap cells", tbl.cells.size >= 20)
    }

    @Test
    fun rotatedFootprintRecoversGravityAlignedPcaYaw() {
        val marker = LaserBoxMarker()
        marker.start()

        val trueYaw = Math.toRadians(35.0)
        val c = cos(trueYaw)
        val s = sin(trueYaw)
        val cx = 0.10
        val cy = -0.25
        val pts = ArrayList<Double>()
        for (iu in -15..15) {
            for (iv in -5..5) {
                val u = iu * 0.01 // 30 cm long
                val v = iv * 0.01 // 10 cm wide
                pts.add(cx + c * u - s * v)
                pts.add(cy + s * u + c * v)
                pts.add(0.0)
            }
        }
        val a = marker.feedWorldPoints(pts.toDoubleArray(), pts.size / 3).anchor!!
        assertEquals(cx, a.wx, 0.015)
        assertEquals(cy, a.wy, 0.015)
        // Yaw modulo pi should align with trueYaw within 2 degrees.
        var yawDiff = abs(LaserBoxMarker.wrapAngle(a.yawRad - trueYaw))
        if (yawDiff > PI * 0.5) yawDiff = abs(yawDiff - PI)
        assertTrue("Expected yaw within 2 deg, got ${Math.toDegrees(yawDiff)} deg", yawDiff < Math.toRadians(2.0))
        // Major axis length should be ~30 cm + 3 cm pad, minor ~10 cm + 3 cm pad.
        assertEquals(0.33, a.halfX * 2.0, 0.025)
        assertEquals(0.13, a.halfY * 2.0, 0.025)
    }

    @Test
    fun sweepingOver3DObjectFitsMeasuredHeightAndRejectsFarOutliers() {
        val marker = LaserBoxMarker()
        marker.start()

        val pts = ArrayList<Double>()
        // Table base + 18 cm tall box from z = 0.00 to z = 0.18 m
        for (ix in 0..14) {
            for (iy in 0..10) {
                pts.add(ix * 0.01)
                pts.add(iy * 0.01)
                pts.add(0.00)
                pts.add(ix * 0.01)
                pts.add(iy * 0.01)
                pts.add(0.18)
            }
        }
        // Add a few stray far-wall outlier hits 1.2 m away that must be rejected.
        for (k in 0..5) {
            pts.add(1.30 + k * 0.01)
            pts.add(1.20)
            pts.add(0.95)
        }
        val a = marker.feedWorldPoints(pts.toDoubleArray(), pts.size / 3).anchor!!
        assertEquals(0.07, a.wx, 0.02)
        assertEquals(0.05, a.wy, 0.02)
        // Height should wrap 0.00..0.18 plus below/top padding (~20.1 cm), NOT blown out to 0.95 m!
        assertEquals(0.201, a.halfZ * 2.0, 0.015)
        assertEquals(-LaserBoxMarker.GROUND_BELOW_PAD_M, a.wz - a.halfZ, 0.003)
    }

    @Test
    fun dwellSpatialDeduplicationAndMinimumPointThreshold() {
        val marker = LaserBoxMarker()
        marker.start()

        // Dwelling on the exact same 3D point 100 times should deduplicate into 1 voxel (< MIN_POINTS).
        val samePts = DoubleArray(300) { idx ->
            when (idx % 3) {
                0 -> 0.123
                1 -> -0.045
                else -> 0.010
            }
        }
        val snap = marker.feedWorldPoints(samePts, 100)
        assertEquals(1, snap.pointCount)
        assertNull(snap.anchor)

        val stopped = marker.stop()
        assertFalse(stopped.active)
    }

    @Test
    fun cameraFramePointsTransformThroughPoseAndFilterDepth() {
        val marker = LaserBoxMarker()
        marker.start()

        // Identity rotation with camera center at world (0, 0, +0.40): RigidPose stores T_CW so t = -R * C = (0, 0, -0.40)
        val pose = RigidPose(
            r = doubleArrayOf(
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            ),
            t = doubleArrayOf(0.0, 0.0, -0.40),
        )
        val camMm = ArrayList<Float>()
        for (i in 0 until 20) {
            camMm.add((i * 10f) - 100f) // -100..+90 mm
            camMm.add(((i % 5) * 20f) - 40f)
            camMm.add(300f) // 0.30 m valid depth -> world z = 0.70 m
        }
        // Invalid far point (2500 mm > 1500 mm max) must be ignored
        camMm.add(0f); camMm.add(0f); camMm.add(2500f)
        val snap = marker.feedCameraLaserPoints(camMm.toFloatArray(), camMm.size / 3, pose)
        assertEquals(20, snap.pointCount)
        val a = snap.anchor!!
        assertEquals(0.70 - LaserBoxMarker.GROUND_BELOW_PAD_M, a.wz - a.halfZ, 0.002)
    }
}
