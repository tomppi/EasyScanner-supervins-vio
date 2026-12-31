package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FusionPreviewStatsTest {

    @Test
    fun tracksCapturedLaserCloudBoundsAndFraming() {
        val stats = FusionPreviewStats()
        // Empty fallback framing
        val empty = stats.computeFraming()
        assertEquals(0.35f, empty[3], 1e-4f)

        // Camera path alone frames around cameras until laser hits appear
        stats.recordCameraPosition(-0.20f, 0.0f, 0.10f, isKeyframe = true)
        stats.recordCameraPosition(0.20f, 0.0f, 0.10f, isKeyframe = true)
        assertEquals(2, stats.keyframeCount)
        val camFrame = stats.computeFraming()
        assertEquals(0.0f, camFrame[0], 1e-4f)
        assertEquals(0.10f, camFrame[2], 1e-4f)
        assertTrue("camera framing radius should cover span", camFrame[3] >= 0.22f)

        // Captured laser points take over framing around the scanned object
        val cloud = FloatArray(12 * 3)
        for (i in 0 until 12) {
            val t = i / 11f
            cloud[i * 3] = 0.10f + t * 0.20f     // [0.10..0.30]
            cloud[i * 3 + 1] = -0.05f + t * 0.10f // [-0.05..0.05]
            cloud[i * 3 + 2] = 0.40f + t * 0.10f  // [0.40..0.50]
        }
        stats.recordLaserPoints(cloud)
        assertEquals(12, stats.totalLaserPoints)
        val objFrame = stats.computeFraming()
        assertEquals(0.20f, objFrame[0], 1e-3f)
        assertEquals(0.00f, objFrame[1], 1e-3f)
        assertEquals(0.45f, objFrame[2], 1e-3f)
        assertTrue("object radius should be compact around 20cm object", objFrame[3] in 0.10f..0.25f)

        stats.reset()
        assertEquals(0, stats.totalLaserPoints)
        assertEquals(0, stats.keyframeCount)
    }

    @Test
    fun arProjectionMatchesOverlayOrientationAndDistortion() {
        val identity = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(0.0, 0.0, 0.0),
        )
        val fw = 1920
        val fh = 1440
        val k4 = doubleArrayOf(1320.0, 1320.0, 960.0, 720.0)
        val zeroDist = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0)

        // Point directly on optical axis (0, 0, 0.30) must land at exact center (0, 0) in all orientations.
        for (rot in intArrayOf(0, 90, 180, 270)) {
            val vw = if (rot % 180 == 0) 1200 else 900
            val vh = if (rot % 180 == 0) 900 else 1200
            val ndc = FusionArProjection.projectWorldToNdc(
                0.0, 0.0, 0.30, identity, k4, zeroDist, fw, fh, vw, vh, rot,
            )
            assertNotNull("center point must project for rot=$rot", ndc)
            assertEquals("rot=$rot ndcX", 0.0, ndc!![0], 1e-6)
            assertEquals("rot=$rot ndcY", 0.0, ndc[1], 1e-6)
        }

        // Sensor-right (+X) and sensor-down (+Y) off-axis point:
        // Sensor pixel (u, v) = (960 + 1320*0.2, 720 + 1320*0.1) = (1224, 852) -> su = 0.6375, sv = 0.591667.
        // For rot=90 (standard portrait Fold5 Wide): OverlayView maps (u,v) -> (fh - v, u),
        // i.e., rx = 1 - sv = 0.408333 (left of center), ry = su = 0.6375 (below center -> negative ndcY).
        val p90 = FusionArProjection.projectWorldToNdc(
            0.06, 0.03, 0.30, identity, k4, zeroDist, fw, fh, 900, 1200, 90,
        )!!
        val expectedRx90 = 1.0 - (720.0 + 1320.0 * 0.1) / fh
        val expectedRy90 = (960.0 + 1320.0 * 0.2) / fw
        assertEquals(expectedRx90 * 2.0 - 1.0, p90[0], 1e-6)
        assertEquals(1.0 - expectedRy90 * 2.0, p90[1], 1e-6)

        // Rot=270 must be exact mirror opposite around center.
        val p270 = FusionArProjection.projectWorldToNdc(
            0.06, 0.03, 0.30, identity, k4, zeroDist, fw, fh, 900, 1200, 270,
        )!!
        assertEquals(-p90[0], p270[0], 1e-6)
        assertEquals(-p90[1], p270[1], 1e-6)

        // Brown-Conrady positive barrel distortion (k1 > 0) must push off-axis point radially outward.
        val distPos = doubleArrayOf(0.18, -0.05, 0.0, 0.0, 0.0)
        val pDist = FusionArProjection.projectWorldToNdc(
            0.06, 0.03, 0.30, identity, k4, distPos, fw, fh, 900, 1200, 90,
        )!!
        val rZero = p90[0] * p90[0] + p90[1] * p90[1]
        val rDist = pDist[0] * pDist[0] + pDist[1] * pDist[1]
        assertTrue("positive k1 must expand projected radius", rDist > rZero)

        // Non-matching letterbox aspect (wide 16:9 view holding 3:4 portrait feed) preserves exact scale.
        val fit = FusionArProjection.computeScreenFit(1600, 900, fw, fh, 90)
        // Portrait 3:4 scaled to height 900 -> rw*s = 675 -> scaleX = 675/1600 = 0.421875, scaleY = 1.0
        assertEquals(675f / 1600f, fit[0], 1e-5f)
        assertEquals(1.0f, fit[1], 1e-5f)
        assertEquals((1600f - 675f) / 3200f, fit[2], 1e-5f)
        assertEquals(0.0f, fit[3], 1e-5f)
    }

    @Test
    fun arProjectionClipsBehindCameraExtremeRaysAndOrdersDepth() {
        val identity = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(0.0, 0.0, 0.0),
        )
        val k4 = doubleArrayOf(1320.0, 1320.0, 960.0, 720.0)
        val dist = doubleArrayOf(0.12, -0.45, 0.0, 0.0, 0.30)

        // Behind camera or too close (< 5 cm) must clip.
        assertNull(FusionArProjection.projectWorldToNdc(0.0, 0.0, -0.20, identity, k4, dist, 1920, 1440, 900, 1200, 90))
        assertNull(FusionArProjection.projectWorldToNdc(0.0, 0.0, 0.02, identity, k4, dist, 1920, 1440, 900, 1200, 90))
        // Extreme off-axis ray (r^2 > 4.0) must clip instead of folding back via high-order distortion.
        assertNull(FusionArProjection.projectWorldToNdc(1.20, 0.0, 0.20, identity, k4, dist, 1920, 1440, 900, 1200, 90))

        // Closer surface must have strictly smaller ndcZ so GL_LESS occludes back-side scan points.
        val nearPt = FusionArProjection.projectWorldToNdc(0.0, 0.0, 0.22, identity, k4, dist, 1920, 1440, 900, 1200, 90)!!
        val farPt = FusionArProjection.projectWorldToNdc(0.0, 0.0, 0.45, identity, k4, dist, 1920, 1440, 900, 1200, 90)!!
        assertTrue("closer surface must win GL_LESS depth test", nearPt[2] < farPt[2])
        assertTrue("near ndcZ inside [-1, 1]", nearPt[2] in -1.0..1.0)
        assertTrue("far ndcZ inside [-1, 1]", farPt[2] in -1.0..1.0)
    }

    @Test
    fun arThrottleCaps120HzVsyncToCameraCadenceAndDeduplicatesStationaryPoses() {
        // Simulate 1 second of 120 Hz Choreographer vsyncs (every 8.333 ms) at targetArFps = 30.
        val vsyncNs = 8_333_333L
        var lastTick = 0L
        var fired30 = 0
        for (i in 0 until 120) {
            val now = 1_000_000_000L + i * vsyncNs
            if (FusionArThrottle.shouldTriggerTick(now, lastTick, targetFps = 30)) {
                lastTick = now
                fired30++
            }
        }
        assertEquals("120 Hz display must draw exactly 30 AR frames/sec at 30 fps target", 30, fired30)

        // At 60 fps target, 120 Hz vsync must fire 60 times/sec (not 120).
        lastTick = 0L
        var fired60 = 0
        for (i in 0 until 120) {
            val now = 1_000_000_000L + i * vsyncNs
            if (FusionArThrottle.shouldTriggerTick(now, lastTick, targetFps = 60)) {
                lastTick = now
                fired60++
            }
        }
        assertEquals("120 Hz display must draw exactly 60 AR frames/sec at 60 fps target", 60, fired60)

        // Pose dedup skips sub-0.05 mm noise and triggers on real motion.
        val r0 = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        val t0 = doubleArrayOf(0.10, -0.05, 0.30)
        assertTrue(
            FusionArThrottle.isPoseUnchanged(
                r0, t0,
                RigidPose(r = r0.copyOf(), t = doubleArrayOf(0.10002, -0.05, 0.30)),
            ),
        )
        assertTrue(
            !FusionArThrottle.isPoseUnchanged(
                r0, t0,
                RigidPose(r = r0.copyOf(), t = doubleArrayOf(0.1005, -0.05, 0.30)),
            ),
        )
    }

    @Test
    fun coarseVoxelCloudDeduplicatesRepeatedSweepsAndPersistsForFullScan() {
        val cloud = CoarseVoxelCloud(voxelSizeM = 0.0035f, maxVoxels = 1024)
        val stage = FloatArray(1024 * 3)

        // Simulate 200 dense 4K sweeps (600,000 raw pts) back-and-forth over the same 10 cm x 3.5 cm patch.
        val patchPts = FloatArray(200 * 3)
        for (i in 0 until 200) {
            patchPts[i * 3] = -0.05f + (i / 199f) * 0.10f // 100 mm span (~29 voxels at 3.5 mm)
            patchPts[i * 3 + 1] = 0.02f
            patchPts[i * 3 + 2] = 0.30f
        }
        val firstAdded = cloud.ingest(patchPts, outNewFloats = stage)
        assertTrue("100 mm stripe at 3.5 mm pitch should produce ~29 unique voxels (got $firstAdded)", firstAdded in 28..31)
        assertEquals(firstAdded, cloud.count)
        assertEquals("first-hit world coordinates preserved", patchPts[0], cloud.pointsXyz[0], 1e-6f)
        assertEquals("staged output matches newly added voxel", patchPts[0], stage[0], 1e-6f)

        // Re-sweeping the exact same patch 200 more times with sub-mm jitter adds ZERO new voxels.
        for (pass in 0 until 200) {
            val jitter = FloatArray(patchPts.size)
            for (i in 0 until 200) {
                jitter[i * 3] = patchPts[i * 3] + 0.0001f * ((pass % 3) - 1)
                jitter[i * 3 + 1] = patchPts[i * 3 + 1] + 0.0002f
                jitter[i * 3 + 2] = patchPts[i * 3 + 2] - 0.0002f
            }
            val added = cloud.ingest(jitter, outNewFloats = stage)
            assertTrue("repeat pass $pass should add at most minor boundary voxels (got $added)", added <= 2)
        }
        assertTrue("total voxels stay tiny (~30) even after 40k+ raw points (got ${cloud.count})", cloud.count <= 35)
        assertEquals(200 * 201, cloud.totalSeenPoints)

        // Non-finite points are safely skipped; negative world coords hash cleanly.
        val badAndNeg = floatArrayOf(
            Float.NaN, 0f, 0.3f,
            Float.POSITIVE_INFINITY, 0f, 0.3f,
            -1.25f, -0.80f, -0.45f,
            -1.2505f, -0.8005f, -0.4505f, // same 3.5 mm cell as previous
        )
        val addedNeg = cloud.ingest(badAndNeg, outNewFloats = stage)
        assertEquals("only 1 unique finite negative voxel added", 1, addedNeg)
        assertEquals(-1.25f, stage[0], 1e-6f)

        // Reset clears in O(1) and allows re-inserting previously occupied voxels.
        cloud.reset()
        assertEquals(0, cloud.count)
        assertEquals(0, cloud.totalSeenPoints)
        assertEquals(firstAdded, cloud.ingest(patchPts, outNewFloats = stage))
    }

    @Test
    fun coarseVoxelCloudRespectsMaxCapacityWithoutOverwriting() {
        val cloud = CoarseVoxelCloud(voxelSizeM = 0.0035f, maxVoxels = 16)
        val pts = FloatArray(64 * 3)
        for (i in 0 until 64) {
            pts[i * 3] = i * 0.01f // 10 mm spacing -> 64 distinct voxels
            pts[i * 3 + 1] = 0f
            pts[i * 3 + 2] = 0.25f
        }
        val added = cloud.ingest(pts)
        assertEquals(16, added)
        assertEquals(16, cloud.count)
        assertEquals("earliest voxel preserved intact", 0.0f, cloud.pointsXyz[0], 1e-6f)
        // Further ingestion never exceeds cap or corrupts existing voxels.
        assertEquals(0, cloud.ingest(pts))
        assertEquals(16, cloud.count)
    }

    @Test
    fun stridedPreviewWorldProjectionCoversFull4KStripeWithoutTruncation() {
        val n4k = 3000
        val res = FrameResult(FrameResult.H.LEN + 3 + n4k * 3)
        res.data[FrameResult.H.LEN] = FrameResult.Layer.LASER_CAM.toFloat()
        res.data[FrameResult.H.LEN + 1] = 3f
        res.data[FrameResult.H.LEN + 2] = n4k.toFloat()
        val off = FrameResult.H.LEN + 3
        for (i in 0 until n4k) {
            // Stripe spans x = -120 mm .. +120 mm at z = 300 mm
            res.data[off + i * 3] = -120f + (i.toFloat() / (n4k - 1)) * 240f
            res.data[off + i * 3 + 1] = 0f
            res.data[off + i * 3 + 2] = 300f
        }
        res.length = off + n4k * 3

        val identity = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(0.0, 0.0, 0.0),
        )
        val mon = LiveLaserDriftMonitor()
        val world = mon.projectLaserWorldAndOptionallyFeedDrift(
            result = res,
            poseWorldToCam = identity,
            timestampNs = 1_000_000_000L,
            scanBox = null,
            feedDrift = false,
            wantWorldMeters = true,
            maxWorldPoints = LiveLaserDriftMonitor.MAX_PREVIEW_WORLD_PTS,
        )
        assertNotNull(world)
        val count = world!!.size / 3
        assertTrue("bounded preview count <= 320 (got $count)", count in 250..LiveLaserDriftMonitor.MAX_PREVIEW_WORLD_PTS)
        val firstX = world[0]
        val lastX = world[(count - 1) * 3]
        assertEquals("stripe start preserved", -0.12f, firstX, 0.002f)
        assertTrue("stripe end spans near +120 mm without tail truncation (got $lastX)", lastX >= 0.115f)
    }
}
