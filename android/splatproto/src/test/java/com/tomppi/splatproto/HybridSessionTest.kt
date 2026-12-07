package com.tomppi.splatproto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class HybridSessionTest {
    private fun sessionDir(): File {
        val dir = kotlin.io.path.createTempDirectory("hybrid-session-").toFile()
        File(dir, "laser").mkdirs()
        File(dir, "frames.csv").writeText(
            "frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance," +
                "reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,laser_cam_count,pose16,vio_pose16,jpeg\n" +
                "42,1000000000,1,1,36,0,0,0,0,0,0,0,0,640,480,320,240,2,2,1,2," +
                "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1,1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1,f00042.jpg\n" +
                "43,1016666666,1,1,36,0,0,0,0,0,0,0,0,640,480,320,240,2,1,1,1," +
                "1 0 0 0 0 1 0 0 0 0 1 0 10 20 30 1,1 0 0 0 0 1 0 0 0 0 1 0 0.1 0.2 0.3 1,f00043.jpg\n"
        )
        val bb = ByteBuffer.allocate(6 * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.putFloat(1f); bb.putFloat(2f); bb.putFloat(3f)
        bb.putFloat(-1f); bb.putFloat(-2f); bb.putFloat(-3f)
        File(dir, "laser/f00042.f32").writeBytes(bb.array())
        return dir
    }

    @Test
    fun findsNearestFrameAndLoadsLaser() {
        val dir = sessionDir()
        val s = HybridSession.load(dir)
        assertEquals(2, s.frames.size)
        val n = s.nearest(1_000_200_000L)
        assertNotNull(n)
        assertEquals(42, n!!.frame.index)
        assertEquals(-200_000L, n.gapNs)
        assertEquals(2, n.frame.laserPoints)
        val pts = s.readLaserPoints(n.frame)!!
        assertEquals(6, pts.size)
        assertEquals(3f, pts[2], 0f)
        assertEquals(-3f, pts[5], 0f)
    }

    @Test
    fun toleranceKeepsUnmappedStillOut() {
        val s = HybridSession.load(sessionDir())
        assertNull(s.nearest(1_200_000_000L))
        assertNotNull(s.nearest(1_010_000_000L))
    }

    @Test
    fun oldSessionWithoutFramesIsEmpty() {
        val dir = kotlin.io.path.createTempDirectory("hybrid-empty-").toFile()
        val s = HybridSession.load(dir)
        assertEquals(0, s.frames.size)
        assertNull(s.nearest(123L))
    }

    @Test
    fun boardless25ColumnVioRowKeepsVioPoseOutOfBoardPose() {
        val dir = kotlin.io.path.createTempDirectory("hybrid-vio-boardless-").toFile()
        File(dir, "frames.csv").writeText(
            "frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance," +
                "reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,laser_cam_count,pose16,vio_pose16,jpeg,focus_d\n" +
                "7,2000000000,1,0,0,0,0,0,0,0,0,0,0,1400,1400,960,720,2,42,3.5,42,," +
                "1 0 0 0.12 0 1 0 -0.25 0 0 1 0.45 0 0 0 1,f00007.jpg,3.250\n",
        )
        val s = HybridSession.load(dir)
        assertEquals(1, s.frames.size)
        val f = s.frames[0]
        assertNull("boardless VIO row must not steal vio_pose16 into boardPose", f.boardPose)
        assertNotNull("vio_pose16 must stay in vioPose", f.vioPose)
        assertEquals(0.12, f.vioPose!![3], 1e-9)
        assertEquals(-0.25, f.vioPose!![7], 1e-9)
        assertEquals(0.45, f.vioPose!![11], 1e-9)
        assertEquals(3.25, f.focusDiopters, 1e-6)
    }

    @Test
    fun legacyShiftedRowParsesBoardAndVioWithoutStealingVio() {
        val dir = kotlin.io.path.createTempDirectory("hybrid-legacy-shift-").toFile()
        File(dir, "frames.csv").writeText(
            // 23-column legacy header missing laser_cam_count; 24-column rows with extra scalar before pose16.
            "frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance," +
                "reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,pose16,vio_pose16,jpeg\n" +
                "1,1000000000,1,1,36,0,0,0,0,0,0,0,0,640,480,320,240,2,2,1.0,2," +
                "1 0 0 100 0 1 0 200 0 0 1 300 0 0 0 1,1 0 0 0.1 0 1 0 0.2 0 0 1 0.3 0 0 0 1,f00001.jpg\n" +
                "2,1033333333,1,0,0,0,0,0,0,0,0,0,0,640,480,320,240,2,2,1.0,2,," +
                "1 0 0 0.4 0 1 0 0.5 0 0 1 0.6 0 0 0 1,f00002.jpg\n",
        )
        val s = HybridSession.load(dir)
        assertEquals(2, s.frames.size)
        val f1 = s.frames[0]
        assertNotNull(f1.boardPose)
        assertEquals(100.0, f1.boardPose!![3], 1e-9)
        assertNotNull(f1.vioPose)
        assertEquals(0.1, f1.vioPose!![3], 1e-9)

        val f2 = s.frames[1]
        assertNull("boardless legacy shifted row must leave boardPose null", f2.boardPose)
        assertNotNull(f2.vioPose)
        assertEquals(0.4, f2.vioPose!![3], 1e-9)
    }
}
