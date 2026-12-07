package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TagTrackerTest {

    @Test
    fun a4PdfHasValidHeaderMediaBoxAndAll50UniqueIds() {
        val spec = TagSheetPdf.computeLayout(12.0)
        assertEquals(12.0, spec.tagSizeMm, 1e-6)
        assertEquals(10, spec.cols)
        assertEquals(12, spec.rows)
        assertEquals(120, spec.totalStickers)

        val bytes = TagSheetPdf.generateA4PdfBytes(12.0)
        val ascii = String(bytes, Charsets.ISO_8859_1)
        assertTrue("Missing PDF header", ascii.startsWith("%PDF-1.4\n"))
        assertTrue("Missing A4 MediaBox", ascii.contains("/MediaBox [0 0 595.276 841.890]"))
        assertTrue("Missing 100 mm scale check", ascii.contains("SCALE CHECK: verify 0-100 mm with a ruler"))
        assertTrue("Missing EOF", ascii.trimEnd().endsWith("%%EOF"))
        for (id in 0 until 50) {
            val label = String.format("#%02d", id)
            assertTrue("Missing sticker label $label", ascii.contains("($label) Tj"))
        }
    }

    @Test
    fun dict4x450CodesAreUniqueAndRotationallyDistinct() {
        val codes = TagSheetPdf.DICT_4X4_50_CODES
        assertEquals(50, codes.size)

        fun rot90(code: Int): Int {
            var out = 0
            for (r in 0 until 4) {
                for (c in 0 until 4) {
                    val srcBit = (code ushr (15 - (r * 4 + c))) and 1
                    val nr = c
                    val nc = 3 - r
                    if (srcBit == 1) out = out or (1 shl (15 - (nr * 4 + nc)))
                }
            }
            return out
        }

        val allRotations = HashSet<Int>()
        for (i in codes.indices) {
            var cur = codes[i]
            assertTrue("Code $i must not be all-black or all-white", cur != 0 && cur != 0xFFFF)
            for (rot in 0 until 4) {
                assertTrue("Collision for id=$i rot=$rot", allRotations.add(cur))
                cur = rot90(cur)
            }
        }
        assertEquals(200, allRotations.size)
    }

    @Test
    fun projectiveQuadCenterMatchesExactDiagonalIntersectionUnderPerspective() {
        // Strongly perspective-foreshortened trapezoid: top edge narrow (y=100), bottom edge wide (y=200)
        val quad = floatArrayOf(
            120f, 100f, // c0 top-left
            180f, 100f, // c1 top-right
            240f, 200f, // c2 bottom-right
            60f, 200f,  // c3 bottom-left
        )
        val (cx, cy) = TagTracker.projectiveQuadCenter(quad)
        // Symmetrical trapezoid: x = 150 exactly, but projective y is closer to top edge than 150!
        // Line c0(120,100)->c2(240,200) hits x=150 at t=(150-120)/120=0.25 -> y=125.0!
        assertEquals(150f, cx, 1e-3f)
        assertEquals(125f, cy, 1e-3f)
    }

    @Test
    fun maskLaserInPlaceRemovesPointsInsideTagAndKeepsOutside() {
        val r = FrameResult(256)
        r.data[FrameResult.H.FX] = 1000f
        r.data[FrameResult.H.FY] = 1000f
        r.data[FrameResult.H.CX] = 320f
        r.data[FrameResult.H.CY] = 240f

        var p = FrameResult.H.LEN
        // LASER_RAW (stride 2, count 3): inside (100,100), on quiet border (112,100), outside (300,300)
        r.data[p++] = FrameResult.Layer.LASER_RAW.toFloat()
        r.data[p++] = 2f
        r.data[p++] = 3f
        r.data[p++] = 100f; r.data[p++] = 100f
        r.data[p++] = 112f; r.data[p++] = 100f
        r.data[p++] = 300f; r.data[p++] = 300f

        // LASER_CAM (stride 3, count 2):
        // pt 0 projects to u = 1000*(-220/1000)+320 = 100, v = 1000*(-140/1000)+240 = 100 (INSIDE)
        // pt 1 projects to u = 1000*(0/1000)+320 = 320, v = 1000*(0/1000)+240 = 240 (OUTSIDE)
        r.data[p++] = FrameResult.Layer.LASER_CAM.toFloat()
        r.data[p++] = 3f
        r.data[p++] = 2f
        r.data[p++] = -220f; r.data[p++] = -140f; r.data[p++] = 1000f
        r.data[p++] = 0f; r.data[p++] = 0f; r.data[p++] = 1000f
        r.length = p

        val tag = TagTracker.DetectedTag(
            id = 7,
            corners = floatArrayOf(90f, 90f, 110f, 90f, 110f, 110f, 90f, 110f),
            centerX = 100f,
            centerY = 100f,
            mapState = 2,
        )
        assertTrue(TagTracker.isPointInsideTag(100f, 100f, tag))
        assertTrue(TagTracker.isPointInsideTag(112f, 100f, tag)) // inside 1.25x quiet border
        assertFalse(TagTracker.isPointInsideTag(300f, 300f, tag))

        val removed = TagTracker.maskLaserInPlace(r, listOf(tag))
        assertEquals(3, removed)

        var rawCount = 0
        var camCount = 0
        r.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW) {
                rawCount = count
                assertEquals(300f, r.data[offset], 1e-3f)
                assertEquals(300f, r.data[offset + 1], 1e-3f)
            } else if (kind == FrameResult.Layer.LASER_CAM) {
                camCount = count
                assertEquals(0f, r.data[offset], 1e-3f)
                assertEquals(0f, r.data[offset + 1], 1e-3f)
                assertEquals(1000f, r.data[offset + 2], 1e-3f)
            }
        }
        assertEquals(1, rawCount)
        assertEquals(1, camCount)
    }

    @Test
    fun hybridModeEnumAndSnapshotSourceHelpers() {
        assertEquals(TagTracker.Mode.OFF, TagTracker.Mode.fromPref(null))
        assertEquals(TagTracker.Mode.VIO_PLUS_TAGS, TagTracker.Mode.fromPref("vio_tags"))
        assertEquals(TagTracker.Mode.TAGS_ONLY, TagTracker.Mode.fromPref("tags_only"))

        // Explicit JNI mode codes must stay pinned to tag_tracker_jni.cpp (0=OFF, 1=TAGS_ONLY, 2=VIO_PLUS_TAGS).
        assertEquals(0, TagTracker.MODE_OFF)
        assertEquals(1, TagTracker.MODE_TAGS_ONLY)
        assertEquals(2, TagTracker.MODE_VIO_PLUS_TAGS)
        assertEquals(0, TagTracker.Mode.OFF.nativeCode)
        assertEquals(1, TagTracker.Mode.TAGS_ONLY.nativeCode)
        assertEquals(2, TagTracker.Mode.VIO_PLUS_TAGS.nativeCode)

        val locked = TagTracker.Snapshot(
            pose16 = DoubleArray(16),
            tags = emptyList(),
            visibleTags = 4,
            visibleMappedTags = 4,
            totalMappedTags = 8,
            reprojRmsPx = 0.32,
            detectMs = 2.1,
            frameW = 960,
            frameH = 720,
            poseSource = TagTracker.POSE_SRC_HYBRID_LOCKED,
        )
        assertTrue(locked.poseValid)
        assertTrue(locked.isHybridLocked)
        assertFalse(locked.isHybridBridging)

        val bridge = locked.copy(poseSource = TagTracker.POSE_SRC_HYBRID_BRIDGE)
        assertTrue(bridge.isHybridBridging)
        assertFalse(bridge.isHybridLocked)

        val uwSnap = locked.copy(
            pose16 = DoubleArray(16) { it.toDouble() },
            widePose16 = DoubleArray(16) { (it + 100).toDouble() },
            isUltrawide = true,
        )
        assertTrue(uwSnap.poseValid)
        assertTrue(uwSnap.isUltrawide)
        assertEquals(100.0, uwSnap.widePose16!![0], 1e-9)
    }

    @Test
    fun ensureDirectBufferCopiesHeapBuffersAndPassesThroughDirectZeroCopy() {
        val bytes = ByteArray(128) { (it * 3 + 7).toByte() }
        val heap = java.nio.ByteBuffer.wrap(bytes)
        heap.position(19) // non-zero position must still rewind cleanly
        assertFalse(heap.isDirect)

        val (dir1, scratch1) = TagTracker.ensureDirectBuffer(heap, null)
        assertTrue("Heap buffer must be copied into direct buffer for JNI", dir1.isDirect)
        assertEquals(bytes.size, dir1.remaining())
        for (i in bytes.indices) {
            assertEquals("Byte mismatch at $i", bytes[i], dir1.get(i))
        }
        assertTrue("Scratch should be cached for zero-alloc reuse", scratch1 === dir1)

        // Second heap call with same/smaller size must reuse scratch buffer without reallocating.
        val bytes2 = ByteArray(64) { (99 - it).toByte() }
        val (dir2, scratch2) = TagTracker.ensureDirectBuffer(java.nio.ByteBuffer.wrap(bytes2), scratch1)
        assertTrue(dir2.isDirect)
        assertTrue("Scratch buffer should be reused", scratch2 === scratch1)
        assertEquals(bytes2.size, dir2.remaining())
        for (i in bytes2.indices) {
            assertEquals("Byte mismatch at $i", bytes2[i], dir2.get(i))
        }

        // Direct buffer (e.g. Camera2 plane) must pass through zero-copy without touching scratch.
        val native = java.nio.ByteBuffer.allocateDirect(32)
        for (i in 0 until 32) native.put(i.toByte())
        native.position(10)
        val (dir3, scratch3) = TagTracker.ensureDirectBuffer(native, scratch2)
        assertTrue(dir3.isDirect)
        assertEquals(32, dir3.remaining())
        assertEquals(0.toByte(), dir3.get(0))
        assertTrue("Direct pass-through must not clobber scratch", scratch3 === scratch2)
    }

    private fun poseFromWC(rWC: DoubleArray, pCamW: DoubleArray): DoubleArray {
        // World -> camera = [R_WC^T, -R_WC^T * p_cam_W]
        val r00 = rWC[0]; val r10 = rWC[3]; val r20 = rWC[6]
        val r01 = rWC[1]; val r11 = rWC[4]; val r21 = rWC[7]
        val r02 = rWC[2]; val r12 = rWC[5]; val r22 = rWC[8]
        return doubleArrayOf(
            r00, r10, r20, -(r00 * pCamW[0] + r10 * pCamW[1] + r20 * pCamW[2]),
            r01, r11, r21, -(r01 * pCamW[0] + r11 * pCamW[1] + r21 * pCamW[2]),
            r02, r12, r22, -(r02 * pCamW[0] + r12 * pCamW[1] + r22 * pCamW[2]),
            0.0, 0.0, 0.0, 1.0,
        )
    }

    private fun mul3x3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (r in 0 until 3) {
            for (c in 0 until 3) {
                out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
            }
        }
        return out
    }

    private fun rotZ3(rad: Double): DoubleArray {
        val c = Math.cos(rad); val s = Math.sin(rad)
        return doubleArrayOf(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    }

    private fun rotX3(rad: Double): DoubleArray {
        val c = Math.cos(rad); val s = Math.sin(rad)
        return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
    }

    @Test
    fun hybridDrift4DoFEnforcesGravityGateAndGimbalFreeYawExtraction() {
        // Straight-down tabletop camera (where ZYX Euler angles hit gimbal lock):
        // Cam +Z points along world -Z (down), Cam +X along world +X, Cam +Y along world -Y.
        val rWC = doubleArrayOf(
            1.0,  0.0,  0.0,
            0.0, -1.0,  0.0,
            0.0,  0.0, -1.0,
        )
        val pVio = doubleArrayOf(1.5, -0.5, 0.4)
        val poseVio = poseFromWC(rWC, pVio)

        // Pure 28-deg world-Z yaw drift with zero roll/pitch error:
        // R_tag = R_vio * Rz(yaw) <=> R_WC_tag = Rz(-yaw) * R_WC_vio.
        val trueYaw = Math.toRadians(28.0)
        val rWCTagPure = mul3x3(rotZ3(-trueYaw), rWC)
        val pTag = doubleArrayOf(1.52, -0.48, 0.41)
        val poseTagPure = poseFromWC(rWCTagPure, pTag)

        val dPure = TagTracker.extractDrift4DoF(poseVio, poseTagPure)
        assertEquals("Pure yaw drift must recover exact yaw even straight-down", trueYaw, dPure[0], 1e-6)
        assertEquals("Pure yaw drift must have 0.0 deg gravity error", 0.0, dPure[4], 1e-6)
        assertTrue(dPure[4] <= TagTracker.HYBRID_GRAVITY_GATE_DEG)

        // Planar tilt of 4.2 deg (> 3.5 deg gate) must be rejected by gravityErrorDeg.
        val rWCTagTilted = mul3x3(rotX3(Math.toRadians(4.2)), rWCTagPure)
        val poseTagTilted = poseFromWC(rWCTagTilted, pTag)
        val gravErr = TagTracker.gravityErrorDeg(poseVio, poseTagTilted)
        assertEquals(4.2, gravErr, 1e-4)
        assertTrue("4.2 deg tilt must exceed 3.5 deg IMU gravity gate", gravErr > TagTracker.HYBRID_GRAVITY_GATE_DEG)
    }

    @Test
    fun pivotedDrift4DoFBlendEliminatesRadialBulgeAtDistantCameraCenter() {
        // Camera 2.0 m from world origin; VIO accumulated 30 deg yaw drift with 0 mm camera position error.
        val rWC = doubleArrayOf(
            0.0, 0.0, 1.0,
           -1.0, 0.0, 0.0,
            0.0, -1.0, 0.0,
        )
        val pCam = doubleArrayOf(2.0, 0.0, 0.35)
        val poseVio = poseFromWC(rWC, pCam)
        val measYaw = Math.toRadians(30.0)
        val rWCTag = mul3x3(rotZ3(-measYaw), rWC)
        val poseTag = poseFromWC(rWCTag, pCam)

        val extracted = TagTracker.extractDrift4DoF(poseVio, poseTag)
        assertEquals(measYaw, extracted[0], 1e-6)
        val measDt = doubleArrayOf(extracted[1], extracted[2], extracted[3])

        // At alpha = 0.5, pivoted blend must keep camera center EXACTLY at pCam (zero radial bulge!).
        // Naive world-origin blend would bulge radially by 2.0 * (1 - cos(15 deg)) = 68.1 mm.
        val blended = TagTracker.blendDrift4DoFPivoted(
            curYaw = 0.0,
            curDt3 = doubleArrayOf(0.0, 0.0, 0.0),
            measYaw = extracted[0],
            measDt3 = measDt,
            poseVio16 = poseVio,
            alpha = 0.5,
        )
        assertEquals(Math.toRadians(15.0), blended[0], 1e-6)

        // Compute corrected camera center: p_cam_corr = Rz(nextYaw)^T * (p_cam_vio - nextDt).
        val c = Math.cos(blended[0]); val s = Math.sin(blended[0])
        val dx = pCam[0] - blended[1]; val dy = pCam[1] - blended[2]; val dz = pCam[2] - blended[3]
        val camCorrX = c * dx + s * dy
        val camCorrY = -s * dx + c * dy
        val camCorrZ = dz
        assertEquals(pCam[0], camCorrX, 1e-9)
        assertEquals(pCam[1], camCorrY, 1e-9)
        assertEquals(pCam[2], camCorrZ, 1e-9)
    }

    @Test
    fun ippeSeedingGateMatchesAmbiguityAndImuGravityRules() {
        assertTrue(TagTracker.shouldAcceptIppeSeed(ambiguityRatio = 0.40, hasVio = false, gravAgreeDeg = 45.0))
        assertFalse(TagTracker.shouldAcceptIppeSeed(ambiguityRatio = 0.85, hasVio = false, gravAgreeDeg = 1.0))
        assertTrue(TagTracker.shouldAcceptIppeSeed(ambiguityRatio = 0.85, hasVio = true, gravAgreeDeg = 3.2))
        assertFalse(TagTracker.shouldAcceptIppeSeed(ambiguityRatio = 0.85, hasVio = true, gravAgreeDeg = 6.5))
    }

    @Test
    fun rollingShutterCornerUnskewRecoversMidpointPixelAndPreservesCenterRow() {
        val h = 1440
        val fx = 1400.0; val fy = 1400.0; val cx = 960.0; val cy = 720.0
        val omega = floatArrayOf(0f, 1.0f, 0f) // +1 rad/s right turn around cam +Y
        val readoutSec = 0.010 // 10 ms readout

        // Center row (v = H/2 -> dt = 0): zero shift.
        val (uc, vc) = TagTracker.unskewCornerPx(960.0, 720.0, h, fx, fy, cx, cy, omega, null, readoutSec)
        assertEquals(960.0, uc, 1e-6)
        assertEquals(720.0, vc, 1e-6)

        // Bottom row (v = H -> dt = +5 ms): camera turned right by +0.005 rad after midpoint,
        // so a star at midpoint optical center appears left by -fx*0.005 = -7.0 px; unskew shifts it back right.
        val (ub, vb) = TagTracker.unskewCornerPx(960.0 - 7.0, 1440.0, h, fx, fy, cx, cy, omega, null, readoutSec)
        assertEquals(960.0, ub, 0.05)
        assertEquals(1440.0, vb, 0.05)

        // Pure +X translation (vel = +0.5 m/s, depth = 0.5 m, dt = +5 ms -> +0.005 rad -> +7.0 px).
        val (ut, vt) = TagTracker.unskewCornerPx(
            960.0 - 7.0, 1440.0, h, fx, fy, cx, cy,
            floatArrayOf(0f, 0f, 0f), floatArrayOf(0.5f, 0f, 0f), readoutSec, depthM = 0.5,
        )
        assertEquals(960.0, ut, 0.05)
        assertEquals(1440.0, vt, 0.05)

        // Zero readoutSec is a strict no-op.
        val (u0, v0) = TagTracker.unskewCornerPx(500.0, 1200.0, h, fx, fy, cx, cy, omega, null, 0.0)
        assertEquals(500.0, u0, 1e-9)
        assertEquals(1200.0, v0, 1e-9)
    }

    @Test
    fun processFrameAcceptsBackwardCompatibleAndRollingShutterOptionalArgsWhenOff() {
        val tracker = TagTracker()
        assertEquals(TagTracker.Mode.OFF, tracker.mode)
        val buf = java.nio.ByteBuffer.allocateDirect(64)
        // Old signature (no RS args)
        assertEquals(
            null,
            tracker.processFrame(buf, 8, 8, 8, 500.0, 500.0, 4.0, 4.0, null),
        )
        // New signature with RS args
        assertEquals(
            null,
            tracker.processFrame(
                buf, 8, 8, 8, 500.0, 500.0, 4.0, 4.0, null,
                vioPose16 = null,
                isUltrawide = false,
                publishLatest = true,
                omegaCam3 = floatArrayOf(0.1f, -0.2f, 0.05f),
                velCam3 = floatArrayOf(0.0f, 0.0f, 0.0f),
                readoutSec = 0.010,
            ),
        )
    }
}
