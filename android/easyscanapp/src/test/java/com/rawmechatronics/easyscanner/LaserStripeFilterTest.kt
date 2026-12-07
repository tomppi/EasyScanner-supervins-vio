package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.exp

class LaserStripeFilterTest {

    private fun makeYuv(w: Int, h: Int, paint: (Int, Int) -> IntArray): LaserStripeFilter.YuvPlanes {
        val y = ByteArray(w * h)
        val cw = w / 2
        val ch = h / 2
        val uAcc = DoubleArray(cw * ch)
        val vAcc = DoubleArray(cw * ch)
        for (py in 0 until h) {
            for (px in 0 until w) {
                val rgb = paint(px, py)
                val r = rgb[0].toDouble(); val g = rgb[1].toDouble(); val b = rgb[2].toDouble()
                y[py * w + px] = (0.299 * r + 0.587 * g + 0.114 * b).toInt().coerceIn(0, 255).toByte()
                val ci = (py / 2) * cw + (px / 2)
                uAcc[ci] += 0.25 * (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b)
                vAcc[ci] += 0.25 * (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b)
            }
        }
        val u = ByteArray(cw * ch) { uAcc[it].toInt().coerceIn(0, 255).toByte() }
        val v = ByteArray(cw * ch) { vAcc[it].toInt().coerceIn(0, 255).toByte() }
        return LaserStripeFilter.YuvPlanes(
            width = w, height = h,
            y = ByteBuffer.wrap(y), yStride = w,
            u = ByteBuffer.wrap(u), v = ByteBuffer.wrap(v),
            uvStride = cw, uvPixelStride = 1,
        )
    }

    private fun makeResult(rawPts: List<Pair<Float, Float>>, includePoseAndCam: Boolean = true): FrameResult {
        val r = FrameResult(4096)
        r.data[FrameResult.H.FRAME_W] = 640f
        r.data[FrameResult.H.FRAME_H] = 480f
        r.data[FrameResult.H.LASER_STATE] = 2f
        r.data[FrameResult.H.LASER_POINTS] = rawPts.size.toFloat()
        r.data[FrameResult.H.LASER_PEAK] = 180f
        var p = FrameResult.H.LEN
        if (includePoseAndCam) {
            // Keep a non-laser layer before laser layers to ensure clearLaserLayers preserves it.
            r.data[p++] = FrameResult.Layer.POSE.toFloat()
            r.data[p++] = 16f
            r.data[p++] = 1f
            for (k in 0 until 16) r.data[p++] = if (k % 5 == 0) 1f else 0f
        }
        r.data[p++] = FrameResult.Layer.LASER_RAW.toFloat()
        r.data[p++] = 2f
        r.data[p++] = rawPts.size.toFloat()
        for ((x, y) in rawPts) {
            r.data[p++] = x
            r.data[p++] = y
        }
        if (includePoseAndCam) {
            r.data[p++] = FrameResult.Layer.LASER_CAM.toFloat()
            r.data[p++] = 3f
            r.data[p++] = rawPts.size.toFloat()
            for (k in rawPts.indices) {
                r.data[p++] = 10f; r.data[p++] = 20f; r.data[p++] = 400f
            }
            // Non-laser layer after laser layers to verify compaction preserves it too.
            r.data[p++] = FrameResult.Layer.CORNERS.toFloat()
            r.data[p++] = 2f
            r.data[p++] = 1f
            r.data[p++] = 100f; r.data[p++] = 120f
        }
        r.length = p
        return r
    }

    @Test
    fun acceptsRealRedLaserStripeOverWarmWoodBackground() {
        val planes = makeYuv(640, 480) { _, y ->
            val d = abs(y - 240).toDouble()
            val k = exp(-d * d / 4.0)
            // Warm wooden background + bright red laser line.
            val bg = intArrayOf(145, 110, 80)
            val laser = intArrayOf(255, 25, 45)
            IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
        }
        val pts = (60 until 580 step 4).map { it.toFloat() to 240f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertTrue("real red laser over warm wood must pass: $verdict", verdict.accepted)
        assertEquals(2f, res[FrameResult.H.LASER_STATE], 0f)
    }

    @Test
    fun acceptsOversaturatedWhiteCoreMagentaHaloLaser() {
        val planes = makeYuv(640, 480) { _, y ->
            val d = abs(y - 220)
            when {
                d <= 1 -> intArrayOf(255, 245, 250) // white-hot center
                d <= 4 -> intArrayOf(255, 40, 175)  // bright magenta halo
                else -> intArrayOf(95, 100, 96)
            }
        }
        val pts = (80 until 560 step 4).map { it.toFloat() to 220f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertTrue("oversaturated laser must pass: $verdict", verdict.accepted)
    }

    @Test
    fun rejectsFlatWarmWoodAndRedPillowFalsePositivesAndStripsLayers() {
        // Uniform saturated reddish-brown object across the scene (no physical laser).
        val planes = makeYuv(640, 480) { _, _ -> intArrayOf(190, 85, 65) }
        val pts = (60 until 580 step 4).map { it.toFloat() to 240f }
        val res = makeResult(pts, includePoseAndCam = true)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse("broad reddish surface with no laser must be rejected: $verdict", verdict.accepted)
        assertEquals(0f, res[FrameResult.H.LASER_STATE], 0f)
        assertEquals(0f, res[FrameResult.H.LASER_POINTS], 0f)

        var sawLaser = false
        var sawPose = false
        var sawCorners = false
        res.forEachLayer { kind, _, count, _ ->
            if (kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_CAM) sawLaser = true
            if (kind == FrameResult.Layer.POSE && count == 1) sawPose = true
            if (kind == FrameResult.Layer.CORNERS && count == 1) sawCorners = true
        }
        assertFalse("all laser layers must be stripped on rejection", sawLaser)
        assertTrue("non-laser POSE layer must remain intact", sawPose)
        assertTrue("non-laser CORNERS layer must remain intact", sawCorners)
    }

    @Test
    fun rejectsSharpRedObjectStepEdge() {
        // White table on top (y < 240), bright red book on bottom (y >= 240).
        val planes = makeYuv(640, 480) { _, y ->
            if (y < 240) intArrayOf(210, 210, 210) else intArrayOf(235, 35, 35)
        }
        val pts = (60 until 580 step 4).map { it.toFloat() to 241f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse("sharp red step edge must be rejected (not a narrow ridge): $verdict", verdict.accepted)
    }

    @Test
    fun acceptsRealGreenVerticalLaserStripe() {
        val planes = makeYuv(640, 480) { x, _ ->
            val d = abs(x - 320).toDouble()
            val k = exp(-d * d / 3.5)
            val bg = intArrayOf(90, 95, 90)
            val laser = intArrayOf(30, 255, 50)
            IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
        }
        val pts = (60 until 420 step 4).map { 320f to it.toFloat() }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "green")
        assertTrue("real vertical green laser must pass: $verdict", verdict.accepted)
    }

    @Test
    fun acceptsDimRedLaserOnDarkMatteSurfaceAnywhereInFrame() {
        // Faint red laser stripe (R=135) on a dark charcoal object (45,48,46) at an off-center position.
        val planes = makeYuv(640, 480) { _, y ->
            val d = abs(y - 120).toDouble()
            val k = exp(-d * d / 3.5)
            val bg = intArrayOf(45, 48, 46)
            val laser = intArrayOf(135, 42, 48)
            IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
        }
        val pts = (60 until 580 step 4).map { it.toFloat() to 120f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertTrue("faint red laser on dark matte surface must pass: $verdict", verdict.accepted)
    }

    @Test
    fun handlesTightlySizedUvBuffersWithoutOutOfBounds() {
        // Simulate Android Camera2 UV buffers whose limit omits trailing stride padding on the last row.
        val yBuf = ByteBuffer.allocate(640 * 480)
        val uBuf = ByteBuffer.allocate(320 * 239) // deliberately short of last row
        val vBuf = ByteBuffer.allocate(320 * 239)
        val planes = LaserStripeFilter.YuvPlanes(
            width = 640, height = 480,
            y = yBuf, yStride = 640,
            u = uBuf, v = vBuf,
            uvStride = 320, uvPixelStride = 1,
        )
        val pts = (20 until 620 step 8).map { it.toFloat() to 478f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse(verdict.accepted)
    }

    @Test
    fun keepsCleanLaserSegmentWhileRejectingRedBackgroundSegment() {
        // Left 20% (x in 40..160) has a crisp red laser stripe on dark gray;
        // Right 80% (x in 160..600) is a uniform bright red object (no laser ridge).
        val planes = makeYuv(640, 480) { x, y ->
            if (x < 160) {
                val d = abs(y - 240).toDouble()
                val k = exp(-d * d / 3.5)
                val bg = intArrayOf(65, 68, 66)
                val laser = intArrayOf(255, 25, 40)
                IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
            } else {
                intArrayOf(215, 55, 50)
            }
        }
        val pts = (40 until 600 step 4).map { it.toFloat() to 240f } // 30 clean + 110 red-bg points
        val res = makeResult(pts, includePoseAndCam = true)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertTrue("partial clean laser segment must be kept instead of wiping whole frame: $verdict", verdict.accepted)
        assertTrue("expected ~25..35 kept points, got ${verdict.passedPoints}", verdict.passedPoints in 20..40)

        var keptRaw = 0
        var keptCam = 0
        res.forEachLayer { kind, _, count, _ ->
            if (kind == FrameResult.Layer.LASER_RAW) keptRaw = count
            if (kind == FrameResult.Layer.LASER_CAM) keptCam = count
        }
        assertEquals(verdict.passedPoints, keptRaw)
        assertEquals(verdict.passedPoints, keptCam)
    }

    @Test
    fun rejectsPrintedRedInkStripeOnWhitePaperAndCardboard() {
        // Printed narrow red stripe (205, 35, 35) on white/beige paper (210, 200, 190):
        // strong red chroma ridge, BUT NOT self-luminous (R is not brighter than surrounding paper!).
        val planes = makeYuv(640, 480) { _, y ->
            if (abs(y - 240) <= 2) intArrayOf(205, 35, 35) else intArrayOf(210, 200, 190)
        }
        val pts = (60 until 580 step 4).map { it.toFloat() to 240f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse("printed red ink on light paper must be rejected: $verdict", verdict.accepted)
    }

    @Test
    fun stripsDetachedFalseRedBlobFarFromMainLaserStripe() {
        // Real bright vertical red laser at x = 440 (y in 40..440), plus a small bright red LED/blob
        // at x = 100 (y in 200..232) — only the dominant laser stripe at x = 440 should survive!
        val planes = makeYuv(640, 480) { x, y ->
            val dMain = abs(x - 440).toDouble()
            val dBlob = if (y in 200..232) abs(x - 100).toDouble() else 99.0
            val k = maxOf(exp(-dMain * dMain / 3.5), exp(-dBlob * dBlob / 3.5))
            val bg = intArrayOf(50, 52, 50)
            val laser = intArrayOf(255, 25, 35)
            IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
        }
        val pts = ArrayList<Pair<Float, Float>>()
        for (y in 40 until 440 step 4) pts.add(440f to y.toFloat())
        for (y in 200..232 step 4) pts.add(100f to y.toFloat())
        val res = makeResult(pts, includePoseAndCam = false)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertTrue(verdict.accepted)
        assertTrue("expected detached blob stripped (~90..102 pts), got ${verdict.passedPoints}", verdict.passedPoints in 85..102)
    }

    @Test
    fun rollingShutterUnskewRecoversExactMidpointPointUnderTranslationAndRotation() {
        // Stationary world point P = (0, 0, 500 mm) at midpoint t_mid (R=I, c=0).
        // Camera moves with velCam = (+0.20 m/s, 0, 0) and rotates yaw omegaCam = (0, +0.50 rad/s, 0).
        // Skew = 12 ms -> top row (v=0) has dt = -6 ms, bottom row (v=719) has dt = +6 ms.
        val skewSec = 0.012
        val fy = 700.0
        val cy = 360.0
        val h = 720
        val omega = doubleArrayOf(0.0, 0.50, 0.0)
        val vel = doubleArrayOf(0.20, 0.0, 0.0)

        // True midpoint camera-frame points at top (v≈0), mid (v≈360), bottom (v≈719):
        val trueMidPts = arrayOf(
            doubleArrayOf(0.0, -250.0, 500.0), // v ≈ 10 px
            doubleArrayOf(0.0, 0.0, 500.0),    // v = 360 px (dt = 0)
            doubleArrayOf(0.0, 250.0, 500.0),  // v ≈ 710 px
        )

        // Forward-simulate the skewed camera observation at t_v = t_mid + dt:
        // p_tv = exp(-omega * dt) * (p_mid - vel * dt * 1000)
        val r = FrameResult(512)
        r.data[FrameResult.H.FY] = fy.toFloat()
        r.data[FrameResult.H.CY] = cy.toFloat()
        var p = FrameResult.H.LEN
        r.data[p++] = FrameResult.Layer.LASER_CAM.toFloat()
        r.data[p++] = 3f
        r.data[p++] = trueMidPts.size.toFloat()
        for (pm in trueMidPts) {
            val v = (fy * (pm[1] / pm[2]) + cy).coerceIn(0.0, (h - 1).toDouble())
            val dt = skewSec * (v / (h - 1).toDouble() - 0.5)
            val dx = pm[0] - vel[0] * dt * 1000.0
            val dy = pm[1] - vel[1] * dt * 1000.0
            val dz = pm[2] - vel[2] * dt * 1000.0
            val ang = -omega[1] * dt
            val c = kotlin.math.cos(ang); val s = kotlin.math.sin(ang)
            val sx = c * dx + s * dz
            val sy = dy
            val sz = -s * dx + c * dz
            r.data[p++] = sx.toFloat()
            r.data[p++] = sy.toFloat()
            r.data[p++] = sz.toFloat()
        }
        r.length = p

        val adjusted = LaserRollingShutter.unskewLaserCamInPlace(r, skewSec, omega, vel, h)
        assertEquals(3, adjusted)
        val base = FrameResult.H.LEN + 3
        for (i in trueMidPts.indices) {
            val errX = abs(r.data[base + i * 3] - trueMidPts[i][0])
            val errY = abs(r.data[base + i * 3 + 1] - trueMidPts[i][1])
            val errZ = abs(r.data[base + i * 3 + 2] - trueMidPts[i][2])
            assertTrue("point $i residual too high: ($errX, $errY, $errZ) mm", errX < 0.05 && errY < 0.05 && errZ < 0.05)
        }
    }

    @Test
    fun rejectsFlatPrintedRedStickerOnBluePlastic() {
        // Real 20261205-110703 failure mode: a flat 14-px painted red sticker stripe (R=155, G=25, B=25)
        // on dark blue plastic (R=15, G=45, B=115). Subtractive red ink absorbs blue (B drops 115->25)
        // and forms a flat boxcar profile rather than a peaked Gaussian laser ridge.
        val planes = makeYuv(640, 480) { _, y ->
            if (abs(y - 240) <= 6) intArrayOf(155, 25, 25) else intArrayOf(15, 45, 115)
        }
        val pts = (120 until 520 step 4).map { it.toFloat() to 240f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse("flat printed red stripe on blue plastic must be rejected: $verdict", verdict.accepted)
    }

    @Test
    fun rejectsOrangeStickerAndWarmLitBluePlastic() {
        // Narrow orange sticker edge (H ≈ +25°) on warm-lit dark blue plastic (71, 42, 70):
        // both the orange stripe and warm-lit blue plastic must be rejected.
        val planes = makeYuv(640, 480) { _, y ->
            if (abs(y - 240) <= 2) intArrayOf(175, 92, 15) else intArrayOf(71, 42, 70)
        }
        val pts = (80 until 560 step 4).map { it.toFloat() to 240f }
        val res = makeResult(pts)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse("orange sticker over warm-lit blue plastic must be rejected: $verdict", verdict.accepted)
    }

    @Test
    fun rejectsScatteredShortFalseFragmentsAcrossFrame() {
        // 5 isolated 4-point red scraps separated by 80 px each (total 20 pts across 360 px span):
        // contiguous ridge-run filtering must strip every tiny fragment instead of summing them.
        val planes = makeYuv(640, 480) { x, y ->
            val inScrap = (0 until 5).any { k -> x in (80 + k * 90)..(90 + k * 90) }
            if (inScrap) {
                val d = abs(y - 240).toDouble()
                val k = exp(-d * d / 2.5)
                val bg = intArrayOf(40, 42, 40)
                val red = intArrayOf(180, 20, 25)
                IntArray(3) { (bg[it] * (1.0 - k) + red[it] * k).toInt() }
            } else {
                intArrayOf(40, 42, 40)
            }
        }
        val pts = ArrayList<Pair<Float, Float>>()
        for (k in 0 until 5) {
            for (dx in 0 until 4) pts.add((80 + k * 90 + dx * 2).toFloat() to 240f)
        }
        val res = makeResult(pts, includePoseAndCam = false)
        val verdict = LaserStripeFilter.filterInPlace(res, planes, "red")
        assertFalse("scattered short red fragments must be rejected: $verdict", verdict.accepted)
    }

    @Test
    fun filtersLaserInOutFitAndEmitsLaserRawBeforeLaserIn() {
        val planes = makeYuv(640, 480) { x, y ->
            if (x < 160) {
                val d = abs(y - 240).toDouble()
                val k = exp(-d * d / 3.5)
                val bg = intArrayOf(65, 68, 66)
                val laser = intArrayOf(255, 25, 40)
                IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
            } else {
                intArrayOf(215, 55, 50)
            }
        }
        val pts = (40 until 600 step 4).map { it.toFloat() to 240f }
        val r = FrameResult(8192)
        r.data[FrameResult.H.FRAME_W] = 640f
        r.data[FrameResult.H.FRAME_H] = 480f
        r.data[FrameResult.H.LASER_STATE] = 2f
        r.data[FrameResult.H.LASER_POINTS] = pts.size.toFloat()
        var p = FrameResult.H.LEN
        r.data[p++] = FrameResult.Layer.POSE.toFloat(); r.data[p++] = 16f; r.data[p++] = 1f
        for (k in 0 until 16) r.data[p++] = if (k % 5 == 0) 1f else 0f
        // Adversarial ordering: unfiltered LASER_IN, LASER_OUT, LASER_FIT before LASER_RAW.
        r.data[p++] = FrameResult.Layer.LASER_IN.toFloat(); r.data[p++] = 2f; r.data[p++] = pts.size.toFloat()
        for ((x, y) in pts) { r.data[p++] = x; r.data[p++] = y }
        val outPts = (200 until 400 step 4).map { it.toFloat() to 240f }
        r.data[p++] = FrameResult.Layer.LASER_OUT.toFloat(); r.data[p++] = 2f; r.data[p++] = outPts.size.toFloat()
        for ((x, y) in outPts) { r.data[p++] = x; r.data[p++] = y }
        r.data[p++] = FrameResult.Layer.LASER_FIT.toFloat(); r.data[p++] = 4f; r.data[p++] = 1f
        r.data[p++] = 40f; r.data[p++] = 240f; r.data[p++] = 596f; r.data[p++] = 240f
        r.data[p++] = FrameResult.Layer.LASER_RAW.toFloat(); r.data[p++] = 2f; r.data[p++] = pts.size.toFloat()
        for ((x, y) in pts) { r.data[p++] = x; r.data[p++] = y }
        r.data[p++] = FrameResult.Layer.LASER_CAM.toFloat(); r.data[p++] = 3f; r.data[p++] = pts.size.toFloat()
        for (k in pts.indices) { r.data[p++] = 10f; r.data[p++] = 20f; r.data[p++] = 400f }
        r.data[p++] = FrameResult.Layer.CORNERS.toFloat(); r.data[p++] = 2f; r.data[p++] = 1f
        r.data[p++] = 100f; r.data[p++] = 120f
        r.length = p

        val verdict = LaserStripeFilter.filterInPlace(r, planes, "red")
        assertTrue(verdict.accepted)
        assertTrue("expected ~25..35 kept points, got ${verdict.passedPoints}", verdict.passedPoints in 20..40)

        var first2dKind = -1
        var keptRaw = 0
        var keptIn = 0
        var keptOut = 0
        var keptFit = 0
        var keptCam = 0
        var sawPose = false
        var sawCorners = false
        r.forEachLayer { kind, stride, count, offset ->
            if ((kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_IN) &&
                stride == 2 && count > 0 && first2dKind < 0
            ) {
                first2dKind = kind
            }
            when (kind) {
                FrameResult.Layer.LASER_RAW -> {
                    keptRaw = count
                    for (i in 0 until count) {
                        assertTrue("LASER_RAW kept false point x=${r.data[offset + i * 2]}", r.data[offset + i * 2] < 165f)
                    }
                }
                FrameResult.Layer.LASER_IN -> {
                    keptIn = count
                    for (i in 0 until count) {
                        assertTrue("LASER_IN kept false point x=${r.data[offset + i * 2]}", r.data[offset + i * 2] < 165f)
                    }
                }
                FrameResult.Layer.LASER_OUT -> keptOut = count
                FrameResult.Layer.LASER_FIT -> keptFit = count
                FrameResult.Layer.LASER_CAM -> keptCam = count
                FrameResult.Layer.POSE -> if (count == 1) sawPose = true
                FrameResult.Layer.CORNERS -> if (count == 1) sawCorners = true
            }
        }
        assertEquals("Filtered LASER_RAW must precede LASER_IN", FrameResult.Layer.LASER_RAW, first2dKind)
        assertEquals(verdict.passedPoints, keptRaw)
        assertEquals(verdict.passedPoints, keptIn)
        assertEquals("False red-bg points in LASER_OUT must be stripped", 0, keptOut)
        assertEquals("Pre-filter LASER_FIT must be stripped", 0, keptFit)
        assertEquals(verdict.passedPoints, keptCam)
        assertTrue(sawPose)
        assertTrue(sawCorners)
    }

    @Test
    fun poseOmegaRingInterpolatesSe3AndEnforcesTimeWindows() {
        fun poseFromYawAndCenter(yawDeg: Double, cx: Double, cy: Double, cz: Double): DoubleArray {
            val a = Math.toRadians(yawDeg)
            val c = kotlin.math.cos(a)
            val s = kotlin.math.sin(a)
            val tx = -(c * cx - s * cy)
            val ty = -(s * cx + c * cy)
            val tz = -cz
            return doubleArrayOf(
                c, -s, 0.0, tx,
                s, c, 0.0, ty,
                0.0, 0.0, 1.0, tz,
                0.0, 0.0, 0.0, 1.0,
            )
        }

        val ring = PoseOmegaRing(64)
        val t0 = 1_000_000_000L
        val t1 = 1_040_000_000L
        val p0 = poseFromYawAndCenter(0.0, 1.0, 0.0, 0.0)
        val p1 = poseFromYawAndCenter(20.0, 1.0, 0.4, 0.2)
        ring.record(t0, p0, floatArrayOf(0.1f, 0.2f, 0.3f))
        ring.record(t1, p1, floatArrayOf(0.5f, 0.6f, 0.7f))

        // Exact match returns defensive copy.
        val exact = ring.query(t0)
        assertTrue(exact != null)
        assertEquals(1.0, exact!!.first[0], 1e-9)
        assertEquals(0.2f, exact.second[1], 1e-6f)
        exact.first[0] = 99.0
        assertEquals(1.0, ring.query(t0)!!.first[0], 1e-9)

        // Midpoint SE(3) interpolation (20 ms between brackets <= 150 ms): exact 10 deg yaw & midpoint camera center.
        val mid = ring.query(1_020_000_000L)
        assertTrue(mid != null)
        val midRigid = RigidPose.fromRowMajor16(mid!!.first, 1.0)
        assertTrue("Interpolated pose must be a valid SE(3) matrix", midRigid != null)
        val midCenter = midRigid!!.cameraCentre()
        assertEquals(1.0, midCenter[0], 1e-5)
        assertEquals(0.2, midCenter[1], 1e-5)
        assertEquals(0.1, midCenter[2], 1e-5)
        assertEquals(kotlin.math.cos(Math.toRadians(10.0)), mid.first[0], 1e-5)
        assertEquals(kotlin.math.sin(Math.toRadians(10.0)), mid.first[4], 1e-5)
        assertEquals(0.3f, mid.second[0], 1e-4f)
        assertEquals(0.4f, mid.second[1], 1e-4f)
        assertEquals(0.5f, mid.second[2], 1e-4f)

        // Nearest fallback within 250 ms.
        val near = ring.query(t1 + 200_000_000L)
        assertTrue(near != null)
        assertEquals(p1[0], near!!.first[0], 1e-9)
        assertEquals(0.7f, near.second[2], 1e-6f)

        // Beyond 250 ms returns null.
        assertTrue(ring.query(t1 + 300_000_000L) == null)

        // Ring wrap-around past 64 slots keeps newest entries and evicts oldest.
        for (i in 0 until 80) {
            val ts = 2_000_000_000L + i * 10_000_000L
            ring.record(ts, poseFromYawAndCenter(i.toDouble(), i * 0.01, 0.0, 0.0), floatArrayOf(i.toFloat(), 0f, 0f))
        }
        assertEquals(79f, ring.query(2_000_000_000L + 79 * 10_000_000L)!!.second[0], 1e-5f)
        assertTrue(ring.query(t0) == null)

        // Clear wipes all entries.
        ring.clear()
        assertTrue(ring.query(2_000_000_000L + 79 * 10_000_000L) == null)
    }

    @Test
    fun autoModeWhiteHotGreenLaserPassesOverWarmRedSurfaceAndRejectsFlatGreenBand() {
        // P1-35: White-hot saturated green laser (white center at d<=1, green halo at d=2..4)
        // crossing a warm red background (185, 70, 60). In MODE_AUTO, the +-2 halo rescue loop
        // must update isGreenCore=true / coreR,G,B / peakDom so green shoulder checks run cleanly.
        val greenOverRedPlanes = makeYuv(640, 480) { _, y ->
            val d = abs(y - 240)
            when {
                d <= 1 -> intArrayOf(248, 255, 248) // white-hot core
                d <= 3 -> intArrayOf(45, 255, 55)   // saturated green halo
                else -> intArrayOf(185, 70, 60)     // warm red surface
            }
        }
        val pts = (80 until 560 step 4).map { it.toFloat() to 240f }
        val resPass = makeResult(pts)
        val verdictPass = LaserStripeFilter.filterInPlace(resPass, greenOverRedPlanes, "auto")
        assertTrue("white-hot green laser in MODE_AUTO over warm red background must pass: $verdictPass", verdictPass.accepted)

        // Conversely, a flat bright-green surface with a mild white crease in the middle (high green on both
        // shoulders, luma rise < 48) must be rejected in MODE_AUTO once isGreenCore is properly updated to green.
        val flatGreenWithWhiteCrease = makeYuv(640, 480) { _, y ->
            val d = abs(y - 240)
            when {
                d <= 1 -> intArrayOf(225, 232, 225) // mild white crease (Y≈229)
                else -> intArrayOf(120, 240, 120)   // bright flat green band across both shoulders (Y≈190)
            }
        }
        val resReject = makeResult(pts)
        val verdictReject = LaserStripeFilter.filterInPlace(resReject, flatGreenWithWhiteCrease, "auto")
        assertFalse("flat green band with mild white crease must be rejected in MODE_AUTO: $verdictReject", verdictReject.accepted)
    }

    @Test
    fun compactLaserLayersMatchesDistortedEdgeLaserCamPoints() {
        val w = 640
        val h = 480
        val dist = doubleArrayOf(-0.30, 0.08, 0.0, 0.0, 0.0)
        val fx = 500.0; val fy = 500.0; val cx = w / 2.0; val cy = h / 2.0
        val camModel = StereoLaserTriangulator.CameraModel(w, h, fx, fy, cx, cy, dist)

        val zMm = 400.0
        val stripeX = 576f
        val rawPts = ArrayList<Pair<Float, Float>>()
        val camPts = ArrayList<Float>()
        val norm = DoubleArray(2)
        for (i in 0 until 25) {
            val vPx = 120.0 + i * 8.0
            StereoLaserTriangulator.undistortPixel(stripeX.toDouble(), vPx, camModel, norm)
            rawPts += stripeX to vPx.toFloat()
            camPts += (norm[0] * zMm).toFloat(); camPts += (norm[1] * zMm).toFloat(); camPts += zMm.toFloat()
        }
        assertTrue(abs((fx * (camPts[0] / zMm) + cx) - stripeX) > 15.0)

        val planes = makeYuv(w, h) { x, _ ->
            val d = abs(x - stripeX).toDouble()
            val k = exp(-d * d / 3.5)
            val bg = intArrayOf(50, 52, 50)
            val laser = intArrayOf(255, 25, 35)
            IntArray(3) { (bg[it] * (1.0 - k) + laser[it] * k).toInt() }
        }

        // Add 10 false-positive points on the opposite side so keptCount < rawCount AND LASER_CAM.count != rawCount!
        val allRaw = ArrayList<Pair<Float, Float>>(rawPts)
        for (i in 0 until 10) allRaw += 100f to (120f + i * 8f)

        val r = FrameResult(8192)
        r.data[FrameResult.H.FRAME_W] = w.toFloat()
        r.data[FrameResult.H.FRAME_H] = h.toFloat()
        r.data[FrameResult.H.FX] = fx.toFloat()
        r.data[FrameResult.H.FY] = fy.toFloat()
        r.data[FrameResult.H.CX] = cx.toFloat()
        r.data[FrameResult.H.CY] = cy.toFloat()
        r.data[FrameResult.H.LASER_STATE] = 2f
        r.data[FrameResult.H.LASER_POINTS] = allRaw.size.toFloat()
        var p = FrameResult.H.LEN
        r.data[p++] = FrameResult.Layer.LASER_RAW.toFloat(); r.data[p++] = 2f; r.data[p++] = allRaw.size.toFloat()
        for ((x, y) in allRaw) { r.data[p++] = x; r.data[p++] = y }
        r.data[p++] = FrameResult.Layer.LASER_CAM.toFloat(); r.data[p++] = 3f; r.data[p++] = (camPts.size / 3).toFloat()
        for (v in camPts) r.data[p++] = v
        r.length = p

        val verdict = LaserStripeFilter.filterInPlace(r, planes, "red", skipSpatialBand = false, dist = dist)
        assertTrue(verdict.accepted)
        assertEquals(25, verdict.passedPoints)
        var keptCam = 0
        r.forEachLayer { kind, _, count, _ ->
            if (kind == FrameResult.Layer.LASER_CAM) keptCam = count
        }
        assertEquals("Distorted edge LASER_CAM points must survive compaction", 25, keptCam)
    }
}
