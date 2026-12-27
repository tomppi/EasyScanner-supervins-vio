package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class TrackerRecorderTest {

    @get:Rule
    val tmp = TemporaryFolder()

    private fun makeLaserFrameResult(frameIdx: Int, laserPoints: Int = 5): FrameResult {
        val r = FrameResult(FrameResult.H.LEN + 3 + laserPoints * 3 + 32)
        r.data[FrameResult.H.SCAN_ON] = 1f
        r.data[FrameResult.H.DETECTED] = 1f
        r.data[FrameResult.H.LASER_STATE] = 1f
        r.data[FrameResult.H.LASER_POINTS] = laserPoints.toFloat()
        var off = FrameResult.H.LEN
        r.data[off++] = FrameResult.Layer.LASER_CAM.toFloat()
        r.data[off++] = 3f
        r.data[off++] = laserPoints.toFloat()
        for (p in 0 until laserPoints) {
            r.data[off++] = frameIdx.toFloat() + 0.1f * p
            r.data[off++] = -0.05f * p
            r.data[off++] = 0.35f + 0.001f * frameIdx
        }
        r.length = off
        r.timestampNs = 1_000_000_000L + frameIdx * 16_666_667L
        return r
    }

    @Test
    fun zeroLaserF32LossWhenJpegPoolSaturatedAndEncodesAtQuality95() {
        assertEquals(512, TrackerRecorder.META_QUEUE_CAPACITY)
        assertEquals(96, TrackerRecorder.JPEG_QUEUE_CAPACITY)
        assertEquals(3, TrackerRecorder.JPEG_POOL_THREADS)
        assertEquals(95, TrackerRecorder.MAIN_JPEG_QUALITY)
        assertEquals(95, TrackerRecorder.LASER_IMG_JPEG_QUALITY)
        assertEquals(8_000L, TrackerRecorder.STOP_DRAIN_TIMEOUT_MS)

        val dir = tmp.newFolder("tracker-decoupled")
        val releaseJpeg = CountDownLatch(1)
        val jpegWorkersEntered = CountDownLatch(3)
        val qualitiesSeen = CopyOnWriteArrayList<Int>()
        val encodedCount = AtomicInteger(0)

        val rec = TrackerRecorder.createForTest(
            targetDir = dir,
            metaJson = """{"test":true}""",
            gateOnScan = false,
            recordFrames = true,
            imageEveryN = 1,
            laserImgEveryN = 1,
            metaQueueCapacity = 512,
            jpegQueueCapacity = 4,
            jpegPoolThreads = 3,
            jpegEncoder = { nv21, _, _, quality ->
                qualitiesSeen.add(quality)
                jpegWorkersEntered.countDown()
                releaseJpeg.await(5, TimeUnit.SECONDS)
                encodedCount.incrementAndGet()
                byteArrayOf(0xFF.toByte(), 0xD8.toByte(), quality.toByte(), nv21.size.toByte(), 0xFF.toByte(), 0xD9.toByte())
            },
        )
        rec.start()

        val totalFrames = 120
        val nv21Dummy = ByteArray(16 * 16 * 3 / 2) { 0x42 }
        val laserNv21Dummy = ByteArray(8 * 8 * 3 / 2) { 0x24 }
        try {
            for (i in 0 until totalFrames) {
                val res = makeLaserFrameResult(i, laserPoints = 5)
                val status = rec.captureRaw(
                    w = 16,
                    h = 16,
                    nv21Provider = { nv21Dummy },
                    laserNv21Provider = { _, _, _ -> laserNv21Dummy },
                    r = res,
                    procMs = 2.5,
                )
                assertTrue(
                    "Frame $i must never drop metadata/.f32 even when JPEG pool is backed up, got $status",
                    status == TrackerRecorder.CaptureStatus.KEYFRAME || status == TrackerRecorder.CaptureStatus.LASER_ONLY,
                )
            }

            // Confirm all 3 JPEG worker threads are actively running in parallel.
            assertTrue("All 3 JPEG pool threads should run concurrently", jpegWorkersEntered.await(3, TimeUnit.SECONDS))

            // While ALL 3 JPEG worker threads are still blocked, metaIo MUST already finish writing
            // all 120 lossless laser .f32 files and frames.csv rows!
            val waitDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(4)
            while (rec.savedFrames < totalFrames && System.nanoTime() < waitDeadline) {
                Thread.sleep(10)
            }
            assertEquals("All 120 meta/.f32 frames must save while JPEG pool is stalled", totalFrames, rec.savedFrames)
            assertEquals("Zero lossless laser frames may be dropped", 0, rec.droppedFrames)
            assertTrue("Backed-up JPEG pool should skip excess optional JPEGs (got ${rec.droppedJpegs})", rec.droppedJpegs > 0)
        } finally {
            releaseJpeg.countDown()
            rec.stop()
        }

        // Verify all 120 laser/fNNNNN.f32 files exist with exact lossless float32 content.
        val laserDir = File(dir, "laser")
        for (i in 0 until totalFrames) {
            val f32 = File(laserDir, "f%05d.f32".format(Locale.US, i))
            assertTrue("Missing lossless laser file ${f32.name}", f32.isFile)
            val bytes = f32.readBytes()
            assertEquals(5 * 3 * 4, bytes.size)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(i.toFloat(), bb.getFloat(0), 1e-6f)
            assertEquals(0.35f + 0.001f * i, bb.getFloat(8), 1e-6f)
        }

        // Verify frames.csv has all 120 rows, and every non-empty jpeg column corresponds to a written file.
        val csvLines = File(dir, "frames.csv").readLines()
        assertEquals(totalFrames + 1, csvLines.size)
        val header = csvLines[0].split(',')
        val iFrame = header.indexOf("frame")
        val iLaserCam = header.indexOf("laser_cam_count")
        val iJpeg = header.indexOf("jpeg")
        var withJpeg = 0
        var withoutJpeg = 0
        for (i in 0 until totalFrames) {
            val cols = csvLines[i + 1].split(',')
            assertEquals(i, cols[iFrame].toInt())
            assertEquals(5, cols[iLaserCam].toInt())
            val jpg = cols[iJpeg]
            if (jpg.isNotEmpty()) {
                assertTrue("frames.csv referenced $jpg which must exist on disk", File(dir, jpg).isFile)
                withJpeg++
            } else {
                assertFalse("Skipped JPEG frame $i must not have an orphan fNNNNN.jpg", File(dir, "f%05d.jpg".format(Locale.US, i)).exists())
                withoutJpeg++
            }
        }
        assertTrue("Some JPEGs should have been written", withJpeg > 0)
        assertEquals(rec.droppedJpegs, withoutJpeg)
        assertTrue("Both main and laser_img JPEGs must encode at quality 95", qualitiesSeen.isNotEmpty() && qualitiesSeen.all { it == 95 })
        assertTrue("laser_img/info.json must be written", File(dir, "laser_img/info.json").isFile)
    }

    @Test
    fun imuLockDoesNotContendWithFramesLock() {
        val dir = tmp.newFolder("tracker-imu-lock")
        val rec = TrackerRecorder.createForTest(targetDir = dir, imageEveryN = 0)
        rec.start()
        try {
            val imuDone = CountDownLatch(1)
            synchronized(rec.framesLock) {
                val t = Thread {
                    rec.recordImuSample("g", 123456789L, 0.1f, -0.2f, 0.3f)
                    rec.recordImuSample("a", 123456790L, 0.0f, 9.81f, 0.0f)
                    imuDone.countDown()
                }
                t.start()
                assertTrue("IMU writes must not block while framesLock is held", imuDone.await(1, TimeUnit.SECONDS))
                t.join(1000)
            }
        } finally {
            rec.stop()
        }
        val imuLines = File(dir, "imu.csv").readLines()
        assertEquals(3, imuLines.size)
        assertEquals("g,123456789,0.1,-0.2,0.3", imuLines[1])
        assertEquals("a,123456790,0.0,9.81,0.0", imuLines[2])
    }

    @Test
    fun stopDrainsAllTailLaserFramesWithoutTruncation() {
        val dir = tmp.newFolder("tracker-drain")
        val rec = TrackerRecorder.createForTest(targetDir = dir, imageEveryN = 0, laserImgEveryN = 0)
        rec.start()
        val n = 200
        for (i in 0 until n) {
            val st = rec.captureRaw(
                w = 16,
                h = 16,
                nv21Provider = { ByteArray(0) },
                laserNv21Provider = { _, _, _ -> ByteArray(0) },
                r = makeLaserFrameResult(i, laserPoints = 3),
                procMs = 1.2,
            )
            assertEquals(TrackerRecorder.CaptureStatus.LASER_ONLY, st)
        }
        rec.stop()
        assertEquals(n, rec.savedFrames)
        assertEquals(0, rec.droppedFrames)
        assertEquals(n + 1, File(dir, "frames.csv").readLines().size)
        for (i in 0 until n) {
            assertTrue("Tail laser frame $i must be flushed on stop()", File(dir, "laser/f%05d.f32".format(Locale.US, i)).isFile)
        }
    }

    @Test
    fun writesQ8SidecarAndPreservesLaserImgInfoJsonWhenLaserImgEveryNIsZero() {
        val dir = tmp.newFolder("tracker-q8-no-jpg")
        val rec = TrackerRecorder.createForTest(
            targetDir = dir,
            metaJson = """{"test":true}""",
            gateOnScan = false,
            recordFrames = true,
            imageEveryN = 0,
            laserImgEveryN = 0,
        )
        rec.start()
        val q0 = byteArrayOf(25.toByte(), 128.toByte(), 200.toByte(), 240.toByte(), 255.toByte())
        val qMismatch = byteArrayOf(200.toByte(), 210.toByte()) // length != 5 -> must NOT write .q8
        try {
            rec.captureRaw(
                w = 960,
                h = 720,
                nv21Provider = { ByteArray(0) },
                laserNv21Provider = { _, _, _ -> ByteArray(0) },
                r = makeLaserFrameResult(0, laserPoints = 5),
                procMs = 1.0,
                laserQualityQ8 = q0,
            )
            rec.captureRaw(
                w = 960,
                h = 720,
                nv21Provider = { ByteArray(0) },
                laserNv21Provider = { _, _, _ -> ByteArray(0) },
                r = makeLaserFrameResult(1, laserPoints = 5),
                procMs = 1.0,
                laserQualityQ8 = qMismatch,
            )
            rec.captureRaw(
                w = 960,
                h = 720,
                nv21Provider = { ByteArray(0) },
                laserNv21Provider = { _, _, _ -> ByteArray(0) },
                r = makeLaserFrameResult(2, laserPoints = 5),
                procMs = 1.0,
                laserQualityQ8 = null,
            )
        } finally {
            rec.stop()
        }

        // Frame 0: both .f32 and exact 5-byte .q8 written.
        val f0 = File(dir, "laser/f00000.f32")
        val q0File = File(dir, "laser/f00000.q8")
        assertTrue(f0.isFile)
        assertTrue(q0File.isFile)
        assertTrue(q0.contentEquals(q0File.readBytes()))

        // Frame 1 (mismatched length) & Frame 2 (null): .f32 written, .q8 NOT written.
        assertTrue(File(dir, "laser/f00001.f32").isFile)
        assertFalse(File(dir, "laser/f00001.q8").exists())
        assertTrue(File(dir, "laser/f00002.f32").isFile)
        assertFalse(File(dir, "laser/f00002.q8").exists())

        // CRITICAL GUARDRAIL: laser_img/info.json MUST be written with src_w/src_h even when laserImgEveryN == 0,
        // and ZERO heavy laser_img/*.jpg files may be created!
        val infoFile = File(dir, "laser_img/info.json")
        assertTrue("laser_img/info.json must ALWAYS be written when laserImgEveryN == 0", infoFile.isFile)
        val infoJson = org.json.JSONObject(infoFile.readText())
        assertEquals(960, infoJson.getInt("src_w"))
        assertEquals(720, infoJson.getInt("src_h"))
        val jpgs = File(dir, "laser_img").listFiles { f -> f.name.endsWith(".jpg", ignoreCase = true) }.orEmpty()
        assertEquals("Zero laser_img/*.jpg files should be written when laserImgEveryN == 0", 0, jpgs.size)
    }
}
