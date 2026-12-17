package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class SplatCaptureV2Test {

    @get:Rule
    val tmp = TemporaryFolder()

    private fun poseAt(cx: Double, cy: Double, cz: Double, yawDeg: Double = 0.0): RigidPose {
        val rad = Math.toRadians(yawDeg)
        val c = cos(rad)
        val s = sin(rad)
        val r = doubleArrayOf(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
        // world -> camera: t = -R * C
        val t = doubleArrayOf(
            -(r[0] * cx + r[1] * cy + r[2] * cz),
            -(r[3] * cx + r[4] * cy + r[5] * cz),
            -(r[6] * cx + r[7] * cy + r[8] * cz),
        )
        return RigidPose(r, t)
    }

    private fun poseLookingAlongPlusX(cx: Double, cy: Double, cz: Double): RigidPose {
        // Camera optical axis (+Z_cam = row 2 of R) points along +X_world.
        // Row 0 (+X_cam) = (0, -1, 0), Row 1 (+Y_cam) = (0, 0, -1), Row 2 (+Z_cam) = (1, 0, 0)
        val r = doubleArrayOf(
            0.0, -1.0, 0.0,
            0.0, 0.0, -1.0,
            1.0, 0.0, 0.0,
        )
        val t = doubleArrayOf(
            -(r[0] * cx + r[1] * cy + r[2] * cz),
            -(r[3] * cx + r[4] * cy + r[5] * cz),
            -(r[6] * cx + r[7] * cy + r[8] * cz),
        )
        return RigidPose(r, t)
    }

    private fun pose16(p: RigidPose): DoubleArray = doubleArrayOf(
        p.r[0], p.r[1], p.r[2], p.t[0],
        p.r[3], p.r[4], p.r[5], p.t[1],
        p.r[6], p.r[7], p.r[8], p.t[2],
        0.0, 0.0, 0.0, 1.0,
    )

    @Test
    fun cappedExposureScalesIsoProportionallyAndClampsToHardwareLimits() {
        // Below ceiling: unchanged.
        val (e1, i1) = CameraController.computeCappedExposureIso(
            meteredExpNs = 5_000_000L,
            meteredIso = 100,
            maxShutterNs = 8_000_000L,
        )
        assertEquals(5_000_000L, e1)
        assertEquals(100, i1)

        // 2x over ceiling (16 ms vs 8 ms): exposure capped to 8 ms, ISO doubled from 200 -> 400.
        val (e2, i2) = CameraController.computeCappedExposureIso(
            meteredExpNs = 16_000_000L,
            meteredIso = 200,
            maxShutterNs = 8_000_000L,
        )
        assertEquals(8_000_000L, e2)
        assertEquals(400, i2)

        // Extreme dark scene clamps scaled ISO cleanly at sensor maxIso.
        val (e3, i3) = CameraController.computeCappedExposureIso(
            meteredExpNs = 40_000_000L,
            meteredIso = 1600,
            maxShutterNs = 4_000_000L,
            maxIso = 3200,
        )
        assertEquals(4_000_000L, e3)
        assertEquals(3200, i3)

        // maxShutterNs == 0 disables ceiling.
        val (e4, i4) = CameraController.computeCappedExposureIso(
            meteredExpNs = 25_000_000L,
            meteredIso = 125,
            maxShutterNs = 0L,
        )
        assertEquals(25_000_000L, e4)
        assertEquals(125, i4)
    }

    @Test
    fun pixelSmearFormulaMatchesLinearAndRotationalMotionPhysics() {
        // Pure linear motion: 0.10 m/s at 0.50 m depth => 0.2 rad/s. With f=1500 px and t=0.01 s => 3.0 px.
        val linSmear = SplatLuckyFrameSelector.computePixelSmearPx(
            speedMS = 0.10,
            omegaDegS = 0.0,
            exposureNs = 10_000_000L,
            focalPx = 1500.0,
            sceneDepthM = 0.50,
        )
        assertEquals(3.0, linSmear, 1e-4)

        // Closer target (0.25 m) doubles linear parallax smear.
        val closeSmear = SplatLuckyFrameSelector.computePixelSmearPx(
            speedMS = 0.10,
            omegaDegS = 0.0,
            exposureNs = 10_000_000L,
            focalPx = 1500.0,
            sceneDepthM = 0.25,
        )
        assertEquals(6.0, closeSmear, 1e-4)

        // Rotational smear adds linearly to linear smear; invalid exposure returns NaN.
        val comboSmear = SplatLuckyFrameSelector.computePixelSmearPx(
            speedMS = 0.0,
            omegaDegS = 18.0, // pi/10 rad/s
            exposureNs = 8_000_000L,
            focalPx = 1400.0,
            sceneDepthM = 0.50,
        )
        val expectedRot = Math.toRadians(18.0) * 1400.0 * 0.008
        assertEquals(expectedRot, comboSmear, 1e-4)
        assertTrue(SplatLuckyFrameSelector.computePixelSmearPx(0.1, 5.0, 0L, 1400.0).isNaN())
    }

    @Test
    fun sharpnessMetricAndLuckyBurstPickerRejectBlurAndExcessSmear() {
        val w = 160
        val h = 120
        val flat = ByteArray(w * h) { 128.toByte() }
        val sharp = ByteArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            // Crisp 4px checkerboard matching strided Laplacian sampling
            if (((x / 4) + (y / 4)) % 2 == 0) 220.toByte() else 30.toByte()
        }
        // Box-blurred copy of sharp image
        val blurred = ByteArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            var sum = 0
            var cnt = 0
            for (dy in -2..2) {
                val yy = (y + dy).coerceIn(0, h - 1)
                for (dx in -2..2) {
                    val xx = (x + dx).coerceIn(0, w - 1)
                    sum += sharp[yy * w + xx].toInt() and 0xFF
                    cnt++
                }
            }
            (sum / cnt).toByte()
        }

        val sFlat = SplatLuckyFrameSelector.computeYPlaneSharpness(flat, w, h, w, step = 4)
        val sBlur = SplatLuckyFrameSelector.computeYPlaneSharpness(blurred, w, h, w, step = 4)
        val sSharp = SplatLuckyFrameSelector.computeYPlaneSharpness(sharp, w, h, w, step = 4)
        assertEquals(0f, sFlat, 1e-4f)
        assertTrue("Sharp texture ($sSharp) must score well above blurred ($sBlur)", sSharp > sBlur * 2.5f)

        // Lucky burst picker: idx 0 unsettled AF, idx 1 high smear, idx 2 clean crisp winner, idx 3 softer.
        val win = SplatLuckyBurst.pickBestIndex(
            sharpness = floatArrayOf(9000f, 8500f, 4200f, 2600f),
            smearPx = doubleArrayOf(0.2, 2.4, 0.35, 0.2),
            focusSettled = booleanArrayOf(false, true, true, true),
            maxSmearPx = 1.5,
        )
        assertEquals(2, win)

        // When no frame is settled/low-smear, returns -1.
        val none = SplatLuckyBurst.pickBestIndex(
            sharpness = floatArrayOf(5000f, 6000f),
            smearPx = doubleArrayOf(2.1, 0.2),
            focusSettled = booleanArrayOf(true, false),
            maxSmearPx = 1.5,
        )
        assertEquals(-1, none)
    }

    @Test
    fun splatDomeTrackerMapsRingsAutoAnchorsAndPrioritizesMidLowHighZenith() {
        // Angle-to-cell mapping checks
        assertEquals(0, SplatDomeTracker.cellForAngles(80.0, 123.0)) // Zenith >= 72 deg
        assertEquals(1, SplatDomeTracker.cellForAngles(55.0, 0.0))   // High ring sector 0
        assertEquals(9, SplatDomeTracker.cellForAngles(35.0, 0.0))   // Mid ring sector 0
        assertEquals(17, SplatDomeTracker.cellForAngles(10.0, 0.0))  // Low ring sector 0
        assertEquals(11, SplatDomeTracker.cellForAngles(35.0, 90.0)) // Mid ring sector 2

        // Auto-anchor from photo #0 along optical axis (+X) at focus distance 1/2.0 D = 0.50 m.
        val dome = SplatDomeTracker()
        val p0 = poseLookingAlongPlusX(0.0, 0.0, 0.0)
        dome.updateFromPose(p0, recordShot = true, focusDiopters = 2.0f)
        val anchor = dome.currentTargetCenter()
        assertNotNull(anchor)
        assertEquals(0.50, anchor!![0], 1e-4)
        assertEquals(0.0, anchor[1], 1e-4)
        assertEquals(0.0, anchor[2], 1e-4)
        assertEquals(0.50, dome.distanceToTargetM(p0), 1e-4)

        // Explicit target center at origin: verify ring progression Mid -> Low -> High -> Zenith -> -1.
        dome.reset(doubleArrayOf(0.0, 0.0, 0.0))
        assertEquals(9, dome.snapshot().targetCell) // Starts recommending Mid ring (9..16)
        for (k in 0 until 8) {
            val az = Math.toRadians(k * 45.0)
            val elev = Math.toRadians(35.0)
            dome.updateFromPose(poseAt(cos(elev) * cos(az), cos(elev) * sin(az), sin(elev)), recordShot = true)
        }
        val afterMid = dome.snapshot()
        assertEquals(8, afterMid.midCovered)
        assertEquals(17, afterMid.targetCell) // Next recommends Low ring (17..24)

        for (k in 0 until 8) {
            val az = Math.toRadians(k * 45.0)
            val elev = Math.toRadians(10.0)
            dome.updateFromPose(poseAt(cos(elev) * cos(az), cos(elev) * sin(az), sin(elev)), recordShot = true)
        }
        assertEquals(1, dome.snapshot().targetCell) // Next recommends High ring (1..8)

        for (k in 0 until 8) {
            val az = Math.toRadians(k * 45.0)
            val elev = Math.toRadians(58.0)
            dome.updateFromPose(poseAt(cos(elev) * cos(az), cos(elev) * sin(az), sin(elev)), recordShot = true)
        }
        assertEquals(0, dome.snapshot().targetCell) // Finally recommends Zenith (0)

        dome.updateFromPose(poseAt(0.0, 0.0, 1.0), recordShot = true)
        val complete = dome.snapshot()
        assertEquals(SplatDomeTracker.TOTAL_CELLS, complete.coveredCells)
        assertEquals(-1, complete.targetCell)
        assertEquals(1.0f, complete.progressFrac, 1e-4f)
    }

    @Test
    fun sessionEnforcesAllPoseDedupAdaptiveSpacingBlurRejectionAndEnrichedManifest() {
        // Distance-adaptive spacing check
        val dClose = SplatCaptureSession.computeAdaptiveMinDistM(0.25, 10.0)
        val dFar = SplatCaptureSession.computeAdaptiveMinDistM(1.50, 10.0)
        assertTrue("Closer subject ($dClose m) should use tighter spacing than distant ($dFar m)", dClose < dFar)
        assertEquals(0.035, SplatCaptureSession.computeAdaptiveMinDistM(0.10, 8.0), 1e-4)
        assertEquals(0.35, SplatCaptureSession.computeAdaptiveMinDistM(5.0, 14.0), 1e-4)

        val dir = tmp.newFolder("splat-v2")
        val session = SplatCaptureSession(dir, maxPhotos = 20)
        session.dome.reset(doubleArrayOf(0.0, 0.0, 0.0))
        val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte())

        // Shot 0 at (0.5, 0, 0)
        val p0 = poseAt(0.5, 0.0, 0.0, yawDeg = 0.0)
        assertTrue(session.shouldAutoCapture(1000L, p0, focusSettled = true, pixelSmearPx = 0.3))
        session.recordStill(
            Still(
                jpeg = fakeJpeg, timestampNs = 1_000_000L, width = 1920, height = 1440,
                exposureNs = 8_000_000L, iso = 200, focusDiopters = 2.0f,
                sharpness = 2000f, pixelSmearPx = 0.3f, aeLocked = true, captureSource = "lucky_yuv",
            ),
            pose16(p0),
        )

        // Moving to novel pose 1, but unsettled AF or excessive smear blocks capture.
        val p1 = poseAt(0.5, 0.15, 0.0, yawDeg = 18.0)
        assertFalse(session.shouldAutoCapture(2000L, p1, focusSettled = false, pixelSmearPx = 0.2))
        assertFalse(session.shouldAutoCapture(2000L, p1, focusSettled = true, pixelSmearPx = 2.5))

        // Settled & crisp at p1 triggers cleanly.
        assertTrue(session.shouldAutoCapture(2000L, p1, focusSettled = true, pixelSmearPx = 0.4))
        session.recordStill(
            Still(
                jpeg = fakeJpeg, timestampNs = 2_000_000L, width = 1920, height = 1440,
                exposureNs = 8_000_000L, iso = 200, sharpness = 2100f, pixelSmearPx = 0.4f,
                aeLocked = true, captureSource = "lucky_yuv",
            ),
            pose16(p1),
        )

        // Shot 2 at p2 (establishes 3-shot rolling sharpness median ~2000).
        val p2 = poseAt(0.5, 0.30, 0.0, yawDeg = 35.0)
        assertTrue(session.shouldAutoCapture(3000L, p2, focusSettled = true, pixelSmearPx = 0.3))
        session.recordStill(
            Still(
                jpeg = fakeJpeg, timestampNs = 3_000_000L, width = 1920, height = 1440,
                exposureNs = 8_000_000L, iso = 200, sharpness = 1950f, pixelSmearPx = 0.3f,
                aeLocked = true, captureSource = "lucky_yuv",
            ),
            pose16(p2),
        )

        // Returning right next to p0 is blocked by 3D all-pose deduplication even though it's far from p2!
        val nearP0 = poseAt(0.505, 0.005, 0.0, yawDeg = 1.5)
        assertFalse(
            "Returning near pose #0 must be deduplicated when dedupAllPoses=true",
            session.shouldAutoCapture(4000L, nearP0, focusSettled = true, pixelSmearPx = 0.2, dedupAllPoses = true),
        )
        // Moving to a new elevation (novel in 3D) triggers immediately.
        val elevated = poseAt(0.5, 0.0, 0.35, yawDeg = 0.0)
        assertTrue(session.shouldAutoCapture(4000L, elevated, focusSettled = true, pixelSmearPx = 0.2, dedupAllPoses = true))
        session.onStillFailed()

        // Rolling-median blur rejection: 400 < 0.32 * 2000 -> rejected for auto, never rejected for manual.
        assertFalse(session.shouldRejectForBlur(400f, isManual = true))
        assertTrue(session.shouldRejectForBlur(400f, isManual = false))
        assertEquals(1, session.rejectedBlurryCount)
        assertFalse(session.shouldRejectForBlur(1800f, isManual = false))

        // Enriched manifest JSON round-trip check
        val manifest = session.writeManifest("0")
        val root = JSONObject(manifest.readText())
        assertEquals(3, root.getInt("photo_count"))
        assertTrue(root.getBoolean("photometry_locked"))
        assertEquals(1, root.getInt("rejected_blurry"))
        assertTrue(root.getInt("dome_covered_cells") >= 1)
        assertEquals(SplatDomeTracker.TOTAL_CELLS, root.getInt("dome_total_cells"))
        val img0 = root.getJSONArray("images").getJSONObject(0)
        assertEquals(8_000_000L, img0.getLong("exposure_ns"))
        assertEquals(200, img0.getInt("iso"))
        assertEquals(2000.0, img0.getDouble("sharpness"), 0.5)
        assertEquals(0.3, img0.getDouble("pixel_smear_px"), 0.05)
        assertTrue(img0.getBoolean("ae_locked"))
        assertEquals("lucky_yuv", img0.getString("capture_source"))
    }

    @Test
    fun onePixelLaplacianDetectsFine2PxTextureAndSubtleBlurWithoutAliasing() {
        val w = 160
        val h = 120
        val stride = w + 32 // padded rowStride to test non-tight Y planes
        val sharpPadded = ByteArray(h * stride)
        val sharpTight = ByteArray(w * h)
        // 2-px checkerboard: the old aliased +-4 px stencil scored 0.0 on this pattern!
        for (y in 0 until h) {
            for (x in 0 until w) {
                val v = if (((x / 2) + (y / 2)) % 2 == 0) 220.toByte() else 30.toByte()
                sharpTight[y * w + x] = v
                sharpPadded[y * stride + x] = v
            }
        }
        // Subtle 1-px radius (3x3 box) blur
        val blurPadded = ByteArray(h * stride)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var acc = 0
                var cnt = 0
                for (dy in -1..1) {
                    val yy = (y + dy).coerceIn(0, h - 1)
                    for (dx in -1..1) {
                        val xx = (x + dx).coerceIn(0, w - 1)
                        acc += sharpTight[yy * w + xx].toInt() and 0xFF
                        cnt++
                    }
                }
                blurPadded[y * stride + x] = (acc / cnt).toByte()
            }
        }

        val sharpBuf = java.nio.ByteBuffer.wrap(sharpPadded).apply { position(17) }
        val blurBuf = java.nio.ByteBuffer.wrap(blurPadded)

        val sBufSharp = SplatLuckyFrameSelector.computeYBufferSharpness(sharpBuf, w, h, stride)
        val sPlaneSharp = SplatLuckyFrameSelector.computeYPlaneSharpness(sharpPadded, w, h, stride)
        val sBufBlur = SplatLuckyFrameSelector.computeYBufferSharpness(blurBuf, w, h, stride)

        assertEquals("computeYBufferSharpness must not mutate caller ByteBuffer position", 17, sharpBuf.position())
        assertEquals("YBuffer and YPlane 1-px Laplacians must match bit-for-bit", sPlaneSharp, sBufSharp, 1e-4f)
        assertTrue("2-px checkerboard must NOT alias to 0 (got $sBufSharp)", sBufSharp > 5000f)
        assertTrue(
            "1-px Laplacian must strongly separate crisp ($sBufSharp) from 1-px blurred ($sBufBlur)",
            sBufSharp > sBufBlur * 4.0f,
        )
    }

    @Test
    fun bulkCopyYuvPlanesToNv21ProducesExactLayoutForSemiPlanarNv21Nv12AndPlanarI420() {
        val w = 16
        val h = 12
        val uvW = w / 2
        val uvH = h / 2

        fun expectedY(x: Int, y: Int): Byte = ((y * 17 + x * 3) and 0xFF).toByte()
        fun expectedU(cx: Int, cy: Int): Byte = ((10 + cy * 13 + cx * 5) and 0xFF).toByte()
        fun expectedV(cx: Int, cy: Int): Byte = ((140 + cy * 11 + cx * 7) and 0xFF).toByte()

        val expectedNv21 = ByteArray(w * h + w * h / 2)
        for (y in 0 until h) {
            for (x in 0 until w) {
                expectedNv21[y * w + x] = expectedY(x, y)
            }
        }
        var p = w * h
        for (cy in 0 until uvH) {
            for (cx in 0 until uvW) {
                expectedNv21[p++] = expectedV(cx, cy)
                expectedNv21[p++] = expectedU(cx, cy)
            }
        }

        // Padded Y buffer (rowStride = w + 8)
        val yStride = w + 8
        val yArr = ByteArray(h * yStride)
        for (y in 0 until h) {
            for (x in 0 until w) yArr[y * yStride + x] = expectedY(x, y)
        }
        val yBuf = java.nio.ByteBuffer.wrap(yArr)

        // 1) Semi-planar NV12 shared UV backing buffer with padded rowStride and exact minimal limit
        //    (verifies no U/V swap and no BufferUnderflowException on the final row!).
        val uvStrideSemi = w + 6
        val nv12Raw = ByteArray(uvH * uvStrideSemi)
        for (cy in 0 until uvH) {
            for (cx in 0 until uvW) {
                nv12Raw[cy * uvStrideSemi + cx * 2] = expectedU(cx, cy)
                nv12Raw[cy * uvStrideSemi + cx * 2 + 1] = expectedV(cx, cy)
            }
        }
        val uSemiLen = (uvH - 1) * uvStrideSemi + (uvW - 1) * 2 + 1
        val vSemiStart = 1
        val vSemiLen = (uvH - 1) * uvStrideSemi + (uvW - 1) * 2 + 1
        val uNv12Buf = java.nio.ByteBuffer.wrap(nv12Raw, 0, uSemiLen).slice()
        val vNv12Buf = java.nio.ByteBuffer.wrap(nv12Raw, vSemiStart, vSemiLen).slice()
        val scratch = ByteArray(expectedNv21.size)
        val outNv12 = SplatLuckyFrameSelector.copyYuvPlanesToNv21(
            w, h, yBuf, yStride, 1,
            uNv12Buf, uvStrideSemi, 2,
            vNv12Buf, uvStrideSemi, 2,
            scratch,
        )
        assertTrue("Scratch buffer of exact size must be reused", outNv12 === scratch)
        org.junit.Assert.assertArrayEquals("Semi-planar NV12 -> NV21 mismatch", expectedNv21, outNv12)

        // 2) Semi-planar NV21 shared UV backing buffer (V at offset 0, U at offset 1)
        val nv21Raw = ByteArray(uvH * uvStrideSemi)
        for (cy in 0 until uvH) {
            for (cx in 0 until uvW) {
                nv21Raw[cy * uvStrideSemi + cx * 2] = expectedV(cx, cy)
                nv21Raw[cy * uvStrideSemi + cx * 2 + 1] = expectedU(cx, cy)
            }
        }
        val vNv21Buf = java.nio.ByteBuffer.wrap(nv21Raw, 0, vSemiLen).slice()
        val uNv21Buf = java.nio.ByteBuffer.wrap(nv21Raw, 1, uSemiLen).slice()
        val outNv21 = SplatLuckyFrameSelector.copyYuvPlanesToNv21(
            w, h, yBuf, yStride, 1,
            uNv21Buf, uvStrideSemi, 2,
            vNv21Buf, uvStrideSemi, 2,
            null,
        )
        org.junit.Assert.assertArrayEquals("Semi-planar NV21 -> NV21 mismatch", expectedNv21, outNv21)

        // 3) Planar I420 (pixelStride = 1, padded rowStride = uvW + 4)
        val uvStridePlanar = uvW + 4
        val uPlanar = ByteArray(uvH * uvStridePlanar)
        val vPlanar = ByteArray(uvH * uvStridePlanar)
        for (cy in 0 until uvH) {
            for (cx in 0 until uvW) {
                uPlanar[cy * uvStridePlanar + cx] = expectedU(cx, cy)
                vPlanar[cy * uvStridePlanar + cx] = expectedV(cx, cy)
            }
        }
        val outPlanar = SplatLuckyFrameSelector.copyYuvPlanesToNv21(
            w, h, yBuf, yStride, 1,
            java.nio.ByteBuffer.wrap(uPlanar), uvStridePlanar, 1,
            java.nio.ByteBuffer.wrap(vPlanar), uvStridePlanar, 1,
            null,
        )
        org.junit.Assert.assertArrayEquals("Planar I420 -> NV21 mismatch", expectedNv21, outPlanar)
    }

    @Test
    fun migratePhotosAndWriteManifestMovesStagedPreScanPhotosToTargetSession() {
        val stageDir = kotlin.io.path.createTempDirectory("prescan-stage-test").toFile()
        val targetDir = kotlin.io.path.createTempDirectory("20261217-143000").toFile()
        try {
            val session = SplatCaptureSession(stageDir, maxPhotos = 20)
            val idPose = doubleArrayOf(
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.35,
                0.0, 0.0, 0.0, 1.0,
            )
            for (k in 0 until 3) {
                val still = Still(
                    jpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), k.toByte(), 0xFF.toByte(), 0xD9.toByte()),
                    timestampNs = 1_000_000_000L + k * 500_000_000L,
                    width = 1920,
                    height = 1440,
                    captureSource = "lucky_yuv",
                )
                assertNotNull(session.recordStill(still, idPose, floatArrayOf(0f, 0f, 0f)))
            }
            assertEquals(3, session.savedCount)

            val manifest = session.migratePhotosAndWriteManifest(
                targetDir = targetDir,
                cameraId = "0",
                mode = "fused",
            )
            assertTrue("Manifest must be written inside targetDir", manifest.isFile && manifest.parentFile == targetDir)
            assertFalse("Temporary staging dir must be cleaned up after migration", stageDir.exists())
            val movedPhotos = java.io.File(targetDir, "splat_photos").listFiles() ?: emptyArray()
            assertEquals("All 3 staged Pre-Scan photos must migrate cleanly", 3, movedPhotos.size)
            val json = manifest.readText()
            assertTrue("Manifest must stamp targetDir name as session_id", json.contains("\"session_id\": \"${targetDir.name}\""))
            assertTrue("Manifest must set mode=fused", json.contains("\"mode\": \"fused\""))
            assertTrue("Manifest must record photo_count=3", json.contains("\"photo_count\": 3"))
        } finally {
            stageDir.deleteRecursively()
            targetDir.deleteRecursively()
        }
    }
}
