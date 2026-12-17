package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

class LiveLaserCnnFilterTest {

    private val cnnW = 384
    private val cnnH = 288
    private val cnnN = cnnW * cnnH

    private fun rgbToYuvPlanes(w: Int, h: Int, rgbAt: (x: Int, y: Int) -> IntArray): LaserStripeFilter.YuvPlanes {
        val yArr = ByteArray(w * h)
        val uArr = ByteArray((w / 2) * (h / 2))
        val vArr = ByteArray((w / 2) * (h / 2))
        val rFull = IntArray(w * h)
        val gFull = IntArray(w * h)
        val bFull = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val rgb = rgbAt(x, y)
                val r = rgb[0].coerceIn(0, 255)
                val g = rgb[1].coerceIn(0, 255)
                val b = rgb[2].coerceIn(0, 255)
                val idx = y * w + x
                rFull[idx] = r; gFull[idx] = g; bFull[idx] = b
                val yv = (0.299 * r + 0.587 * g + 0.114 * b).roundToInt().coerceIn(0, 255)
                yArr[idx] = yv.toByte()
            }
        }
        val cw = w / 2
        val ch = h / 2
        for (cy in 0 until ch) {
            for (cx in 0 until cw) {
                var r = 0; var g = 0; var b = 0
                for (dy in 0..1) {
                    for (dx in 0..1) {
                        val idx = (cy * 2 + dy) * w + (cx * 2 + dx)
                        r += rFull[idx]; g += gFull[idx]; b += bFull[idx]
                    }
                }
                r /= 4; g /= 4; b /= 4
                val u = (-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).roundToInt().coerceIn(0, 255)
                val v = (0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).roundToInt().coerceIn(0, 255)
                uArr[cy * cw + cx] = u.toByte()
                vArr[cy * cw + cx] = v.toByte()
            }
        }
        return LaserStripeFilter.YuvPlanes(
            width = w,
            height = h,
            y = ByteBuffer.wrap(yArr),
            yStride = w,
            u = ByteBuffer.wrap(uArr),
            v = ByteBuffer.wrap(vArr),
            uvStride = cw,
            uvPixelStride = 1,
        )
    }

    private fun computeExcessMap(w: Int, h: Int, isGreen: Boolean, rgbAt: (x: Int, y: Int) -> IntArray): FloatArray {
        val out = FloatArray(cnnN)
        val sx = w.toFloat() / cnnW.toFloat()
        val sy = h.toFloat() / cnnH.toFloat()
        for (cy in 0 until cnnH) {
            val fy = ((cy + 0.5f) * sy - 0.5f).roundToInt().coerceIn(0, h - 1)
            for (cx in 0 until cnnW) {
                val fx = ((cx + 0.5f) * sx - 0.5f).roundToInt().coerceIn(0, w - 1)
                val rgb = rgbAt(fx, fy)
                val r = rgb[0].coerceIn(0, 255) / 255f
                val g = rgb[1].coerceIn(0, 255) / 255f
                val b = rgb[2].coerceIn(0, 255) / 255f
                val prim = if (isGreen) g else r
                val opp = if (isGreen) max(r, b) else max(g, b)
                out[cy * cnnW + cx] = max(0f, prim - opp)
            }
        }
        return out
    }

    private fun buildFrameResult(
        w: Int,
        h: Int,
        rawPts: FloatArray,
        camPts: FloatArray? = null,
        includePoseAndCorners: Boolean = true,
    ): FrameResult {
        val r = FrameResult(64 * 1024)
        r.data[FrameResult.H.FRAME_W] = w.toFloat()
        r.data[FrameResult.H.FRAME_H] = h.toFloat()
        r.data[FrameResult.H.FX] = 800f
        r.data[FrameResult.H.FY] = 800f
        r.data[FrameResult.H.CX] = w / 2f
        r.data[FrameResult.H.CY] = h / 2f
        r.data[FrameResult.H.LASER_STATE] = if (rawPts.isNotEmpty()) 2f else 1f
        r.data[FrameResult.H.LASER_POINTS] = (rawPts.size / 2).toFloat()

        var pos = FrameResult.H.LEN
        if (includePoseAndCorners) {
            r.data[pos++] = FrameResult.Layer.POSE.toFloat()
            r.data[pos++] = 16f
            r.data[pos++] = 1f
            for (i in 0 until 16) r.data[pos++] = if (i % 5 == 0) 1f else 0f

            r.data[pos++] = FrameResult.Layer.CORNERS.toFloat()
            r.data[pos++] = 2f
            r.data[pos++] = 2f
            r.data[pos++] = 10f; r.data[pos++] = 20f
            r.data[pos++] = 30f; r.data[pos++] = 40f
        }
        if (rawPts.isNotEmpty()) {
            r.data[pos++] = FrameResult.Layer.LASER_RAW.toFloat()
            r.data[pos++] = 2f
            r.data[pos++] = (rawPts.size / 2).toFloat()
            System.arraycopy(rawPts, 0, r.data, pos, rawPts.size)
            pos += rawPts.size
        }
        if (camPts != null && camPts.isNotEmpty()) {
            r.data[pos++] = FrameResult.Layer.LASER_CAM.toFloat()
            r.data[pos++] = 3f
            r.data[pos++] = (camPts.size / 3).toFloat()
            System.arraycopy(camPts, 0, r.data, pos, camPts.size)
            pos += camPts.size
        }
        r.length = pos
        return r
    }

    private fun extractLayer(r: FrameResult, targetKind: Int): FloatArray {
        var out = FloatArray(0)
        r.forEachLayer { kind, stride, count, offset ->
            if (kind == targetKind) {
                out = FloatArray(stride * count)
                System.arraycopy(r.data, offset, out, 0, out.size)
            }
        }
        return out
    }

    @Test
    fun stripsSpecularBounceAndKeepsExactStegerPrimaryStripe() {
        val w = 768
        val h = 576
        val primX = 300.25f
        val bounceX = 460.5f

        val rgbAt = { x: Int, y: Int ->
            var r = 60.0; var g = 60.0; var b = 60.0
            if (y in 100..458) {
                val dp = (x - primX) / 1.4
                r += 170.0 * exp(-0.5 * dp * dp)
            }
            if (y in 140..378) {
                val db = (x - bounceX) / 1.4
                r += 165.0 * exp(-0.5 * db * db)
            }
            intArrayOf(r.roundToInt(), g.roundToInt(), b.roundToInt())
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        // CNN outputs strong probability on primary stripe (xCnn = 150, yCnn = 50..228) and 0 on the bounce.
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..228) {
            for (cx in 147..153) {
                val dx = cx - 150f
                gateProb[cy * cnnW + cx] = exp(-0.5f * dx * dx / 1.4f)
            }
        }

        // laser.rs emits both the primary stripe (180 pts at 2-px scanlines) and the reflection bounce (60 pts).
        val raw = ArrayList<Float>()
        val cam = ArrayList<Float>()
        for (i in 0 until 180) {
            val py = 100f + i * 2f
            raw += primX; raw += py
            cam += -50f; cam += (py - h / 2f) * 0.5f; cam += 400f
        }
        for (i in 0 until 60) {
            val py = 140f + i * 4f
            raw += bounceX; raw += py
            cam += 80f; cam += (py - h / 2f) * 0.5f; cam += 400f
        }
        val fr = buildFrameResult(w, h, raw.toFloatArray(), cam.toFloatArray())

        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertTrue(verdict.accepted)
        assertEquals(180, verdict.keptPoints)
        assertEquals(60, verdict.droppedPoints)
        assertEquals(0, verdict.recoveredPoints)

        val keptRaw = extractLayer(fr, FrameResult.Layer.LASER_RAW)
        val keptCam = extractLayer(fr, FrameResult.Layer.LASER_CAM)
        assertEquals(180 * 2, keptRaw.size)
        assertEquals(180 * 3, keptCam.size)
        // Verify exact sub-pixel Steger X coordinates are preserved untouched.
        for (i in 0 until 180) {
            assertEquals(primX, keptRaw[i * 2], 1e-4f)
            assertEquals(-50f, keptCam[i * 3], 1e-4f)
        }
        // Verify POSE and CORNERS layers stayed intact.
        assertEquals(16, extractLayer(fr, FrameResult.Layer.POSE).size)
        assertEquals(4, extractLayer(fr, FrameResult.Layer.CORNERS).size)
    }

    @Test
    fun rescuesDimDarkMatteStegerPointsBelowStandaloneFloor() {
        val w = 768
        val h = 576
        val stripeX = 380.4f

        // Dim dark-charcoal surface (bg=48, above standalone dark-black shoulder cap 42) with dim
        // red laser peak R=88 (< standalone MIN_DOM_CHANNEL=95, >= CNN rescue floor 65).
        val rgbAt = { x: Int, _: Int ->
            val d = (x - stripeX) / 1.4
            val addR = 40.0 * exp(-0.5 * d * d)
            intArrayOf((48.0 + addR).roundToInt(), 48, 48)
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        val raw = FloatArray(60 * 2)
        for (i in 0 until 60) {
            raw[i * 2] = stripeX
            raw[i * 2 + 1] = 100f + i * 6f
        }

        // Confirm standalone LaserStripeFilter rejects this dim R=88 charcoal stripe.
        val standalone = LaserStripeFilter.verifyRawPoints(raw, 0, 60, planes, "red")
        assertFalse("Standalone filter should reject dim R=88 charcoal stripe", standalone.accepted)

        // CNN confidently segments the dark matte stripe at xCnn = 190.
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 40..240) {
            for (cx in 187..193) {
                val dx = cx - 190f
                gateProb[cy * cnnW + cx] = 0.92f * exp(-0.5f * dx * dx / 1.5f)
            }
        }
        val fr = buildFrameResult(w, h, raw)

        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertTrue("Live CNN filter should rescue dim dark-matte stripe", verdict.accepted)
        assertEquals(60, verdict.keptPoints)
        assertEquals(0, verdict.droppedPoints)
        assertEquals(2f, fr[FrameResult.H.LASER_STATE], 1e-4f)
    }

    @Test
    fun recoversFullResSubpixelCenterlineWhenLaserRsMissedDarkMatteStripe() {
        val w = 768
        val h = 576
        val trueX = 321.3f

        // Matte-black surface where laser.rs emitted ZERO points, but CNN detects the dim R=92 stripe.
        val rgbAt = { x: Int, y: Int ->
            var r = 12.0
            if (y in 80..480) {
                val d = (x - trueX) / 1.5
                r += 80.0 * exp(-0.5 * d * d)
            }
            intArrayOf(r.roundToInt(), 12, 12)
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        // CNN probability slightly offset by 0.6 CNN px (~1.2 full-res px) to prove full-res refinement snaps to trueX.
        val cnnCenterX = (trueX + 0.5f) * (cnnW.toFloat() / w.toFloat()) - 0.5f + 0.6f
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..230) {
            for (cx in 154..168) {
                val dx = cx - cnnCenterX
                gateProb[cy * cnnW + cx] = 0.90f * exp(-0.5f * dx * dx / 1.6f)
            }
        }

        // FrameResult starts with NO LASER_RAW layer and LASER_STATE = 1 (none found).
        val fr = buildFrameResult(w, h, FloatArray(0))
        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)

        assertTrue("Should recover missed dark matte stripe", verdict.accepted)
        assertEquals(0, verdict.keptPoints)
        assertTrue("Expected >= 100 recovered points, got ${verdict.recoveredPoints}", verdict.recoveredPoints >= 100)
        assertEquals(2f, fr[FrameResult.H.LASER_STATE], 1e-4f)
        assertEquals(verdict.recoveredPoints.toFloat(), fr[FrameResult.H.LASER_POINTS], 1e-4f)

        val outRaw = extractLayer(fr, FrameResult.Layer.LASER_RAW)
        assertEquals(verdict.recoveredPoints * 2, outRaw.size)
        var meanErr = 0.0
        for (i in 0 until verdict.recoveredPoints) {
            meanErr += abs(outRaw[i * 2] - trueX).toDouble()
        }
        meanErr /= verdict.recoveredPoints
        assertTrue("Full-res subpixel refinement mean error should be < 0.35 px, was $meanErr", meanErr < 0.35)
        // Non-laser layers preserved.
        assertEquals(16, extractLayer(fr, FrameResult.Layer.POSE).size)
        assertEquals(4, extractLayer(fr, FrameResult.Layer.CORNERS).size)
    }

    @Test
    fun rejectsFlatPaintedRedStickerOnBluePlasticEvenIfCnnFires() {
        val w = 768
        val h = 576

        // Blue plastic background (R=40, G=85, B=155) with a flat printed red sticker band (R=140, G=35, B=30).
        // Printed ink absorbs blue (coreB=30 << shoulderB=155) AND has flat top -> must be rejected!
        val rgbAt = { x: Int, y: Int ->
            if (y in 80..480 && x in 376..384) {
                intArrayOf(140, 35, 30)
            } else {
                intArrayOf(40, 85, 155)
            }
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        // Even if the CNN falsely fires high probability along the sticker:
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..230) {
            for (cx in 187..193) {
                val dx = cx - 190f
                gateProb[cy * cnnW + cx] = 0.95f * exp(-0.5f * dx * dx / 1.5f)
            }
        }

        val fr = buildFrameResult(w, h, FloatArray(0))
        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertFalse("Flat printed red ink on blue plastic must be rejected", verdict.accepted)
        assertEquals(0, verdict.keptPoints)
        assertEquals(0, verdict.recoveredPoints)
        assertEquals(0, extractLayer(fr, FrameResult.Layer.LASER_RAW).size)
    }

    @Test
    fun rejectsFlatPaintedRedBandOnNeutralWhiteEvenIfCnnFires() {
        val w = 768
        val h = 576

        // Neutral gray/white background (180,180,180) with printed red ink band (170,40,40):
        // printed ink does NOT add red photons above the surrounding white surface (dDom <= 0)
        // AND is a flat boxcar -> must be rejected!
        val rgbAt = { x: Int, y: Int ->
            if (y in 80..480 && x in 376..384) {
                intArrayOf(170, 40, 40)
            } else {
                intArrayOf(180, 180, 180)
            }
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..230) {
            for (cx in 187..193) {
                val dx = cx - 190f
                gateProb[cy * cnnW + cx] = 0.95f * exp(-0.5f * dx * dx / 1.5f)
            }
        }

        val fr = buildFrameResult(w, h, FloatArray(0))
        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertFalse("Printed red band on white surface must be rejected", verdict.accepted)
        assertEquals(0, verdict.keptPoints)
        assertEquals(0, verdict.recoveredPoints)
    }

    @Test
    fun bridgesMatteBlackGapInsideBrightPrimaryStripe() {
        val w = 768
        val h = 576
        val stripeX = 340.6f

        // Bright upper/lower stripe (y in 80..220 and 340..480) split by a matte-black band (y in 221..339)
        // where laser.rs dropped out completely, while the CNN segments the full continuous stripe.
        val rgbAt = { x: Int, y: Int ->
            val d = (x - stripeX) / 1.4
            val g = exp(-0.5 * d * d)
            if (y in 221..339) {
                intArrayOf((12.0 + 78.0 * g).roundToInt(), 12, 12)
            } else if (y in 80..480) {
                intArrayOf((65.0 + 175.0 * g).roundToInt(), 65, 65)
            } else {
                intArrayOf(65, 65, 65)
            }
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        val cnnCenterX = (stripeX + 0.5f) * (cnnW.toFloat() / w.toFloat()) - 0.5f
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 40..240) {
            for (cx in 166..176) {
                val dx = cx - cnnCenterX
                gateProb[cy * cnnW + cx] = 0.92f * exp(-0.5f * dx * dx / 1.5f)
            }
        }

        // laser.rs only emitted points on the bright upper & lower segments (none in y=221..339).
        val raw = ArrayList<Float>()
        for (y in 80..220 step 2) { raw += stripeX; raw += y.toFloat() }
        for (y in 340..480 step 2) { raw += stripeX; raw += y.toFloat() }
        val origCount = raw.size / 2
        val fr = buildFrameResult(w, h, raw.toFloatArray())

        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertTrue(verdict.accepted)
        assertEquals(origCount, verdict.keptPoints)
        assertTrue("Should recover >= 45 points across the dark matte gap, got ${verdict.recoveredPoints}", verdict.recoveredPoints >= 45)
        val outRaw = extractLayer(fr, FrameResult.Layer.LASER_RAW)
        assertEquals((origCount + verdict.recoveredPoints) * 2, outRaw.size)
        // Check recovered points lie inside the matte-black gap and accurately track stripeX.
        var gapErr = 0.0
        for (i in origCount until origCount + verdict.recoveredPoints) {
            val rx = outRaw[i * 2]
            val ry = outRaw[i * 2 + 1]
            assertTrue("Recovered y=$ry should fall inside matte-black gap", ry in 215f..345f)
            gapErr += abs(rx - stripeX).toDouble()
        }
        gapErr /= verdict.recoveredPoints
        assertTrue("Gap recovery mean X error should be < 0.35 px, was $gapErr", gapErr < 0.35)
    }

    @Test
    fun filtersLaserInOutFitAndEmitsLaserRawBeforeLaserIn() {
        val w = 768
        val h = 576
        val primX = 300.25f
        val bounceX = 460.5f

        val rgbAt = { x: Int, y: Int ->
            var r = 60.0; var g = 60.0; var b = 60.0
            if (y in 100..458) {
                val dp = (x - primX) / 1.4
                r += 170.0 * exp(-0.5 * dp * dp)
            }
            if (y in 140..378) {
                val db = (x - bounceX) / 1.4
                r += 165.0 * exp(-0.5 * db * db)
            }
            intArrayOf(r.roundToInt(), g.roundToInt(), b.roundToInt())
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..228) {
            for (cx in 147..153) {
                val dx = cx - 150f
                gateProb[cy * cnnW + cx] = exp(-0.5f * dx * dx / 1.4f)
            }
        }

        val raw = ArrayList<Float>()
        val cam = ArrayList<Float>()
        val laserIn = ArrayList<Float>()
        val laserOut = ArrayList<Float>()
        for (i in 0 until 180) {
            val py = 100f + i * 2f
            raw += primX; raw += py
            cam += -50f; cam += (py - h / 2f) * 0.5f; cam += 400f
            if (i < 160) {
                laserIn += primX; laserIn += py
            } else {
                laserOut += primX; laserOut += py
            }
        }
        for (i in 0 until 60) {
            val py = 140f + i * 4f
            raw += bounceX; raw += py
            cam += 80f; cam += (py - h / 2f) * 0.5f; cam += 400f
            if (i < 20) {
                laserIn += bounceX; laserIn += py
            } else {
                laserOut += bounceX; laserOut += py
            }
        }

        // Place unfiltered LASER_OUT, LASER_IN, and LASER_FIT BEFORE LASER_RAW to verify
        // both filtering and precedence ordering (LASER_RAW strictly precedes LASER_IN).
        val fr = FrameResult(64 * 1024)
        fr.data[FrameResult.H.FRAME_W] = w.toFloat()
        fr.data[FrameResult.H.FRAME_H] = h.toFloat()
        fr.data[FrameResult.H.FX] = 800f
        fr.data[FrameResult.H.FY] = 800f
        fr.data[FrameResult.H.CX] = w / 2f
        fr.data[FrameResult.H.CY] = h / 2f
        fr.data[FrameResult.H.LASER_STATE] = 2f
        fr.data[FrameResult.H.LASER_POINTS] = (raw.size / 2).toFloat()
        var pos = FrameResult.H.LEN
        fr.data[pos++] = FrameResult.Layer.POSE.toFloat(); fr.data[pos++] = 16f; fr.data[pos++] = 1f
        for (i in 0 until 16) fr.data[pos++] = if (i % 5 == 0) 1f else 0f
        fr.data[pos++] = FrameResult.Layer.LASER_OUT.toFloat(); fr.data[pos++] = 2f; fr.data[pos++] = (laserOut.size / 2).toFloat()
        for (v in laserOut) fr.data[pos++] = v
        fr.data[pos++] = FrameResult.Layer.LASER_IN.toFloat(); fr.data[pos++] = 2f; fr.data[pos++] = (laserIn.size / 2).toFloat()
        for (v in laserIn) fr.data[pos++] = v
        fr.data[pos++] = FrameResult.Layer.LASER_FIT.toFloat(); fr.data[pos++] = 4f; fr.data[pos++] = 1f
        fr.data[pos++] = primX; fr.data[pos++] = 100f; fr.data[pos++] = bounceX; fr.data[pos++] = 380f
        fr.data[pos++] = FrameResult.Layer.LASER_RAW.toFloat(); fr.data[pos++] = 2f; fr.data[pos++] = (raw.size / 2).toFloat()
        for (v in raw) fr.data[pos++] = v
        fr.data[pos++] = FrameResult.Layer.LASER_CAM.toFloat(); fr.data[pos++] = 3f; fr.data[pos++] = (cam.size / 3).toFloat()
        for (v in cam) fr.data[pos++] = v
        fr.data[pos++] = FrameResult.Layer.CORNERS.toFloat(); fr.data[pos++] = 2f; fr.data[pos++] = 2f
        fr.data[pos++] = 10f; fr.data[pos++] = 20f; fr.data[pos++] = 30f; fr.data[pos++] = 40f
        fr.length = pos

        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertTrue(verdict.accepted)
        assertEquals(180, verdict.keptPoints)
        assertEquals(60, verdict.droppedPoints)

        var first2dKind = -1
        fr.forEachLayer { kind, stride, count, _ ->
            if ((kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_IN) &&
                stride == 2 && count > 0 && first2dKind < 0
            ) {
                first2dKind = kind
            }
        }
        assertEquals("Filtered LASER_RAW must precede LASER_IN", FrameResult.Layer.LASER_RAW, first2dKind)

        val keptRaw = extractLayer(fr, FrameResult.Layer.LASER_RAW)
        val keptIn = extractLayer(fr, FrameResult.Layer.LASER_IN)
        val keptOut = extractLayer(fr, FrameResult.Layer.LASER_OUT)
        val keptFit = extractLayer(fr, FrameResult.Layer.LASER_FIT)
        assertEquals(180 * 2, keptRaw.size)
        assertEquals(160 * 2, keptIn.size)
        assertEquals(20 * 2, keptOut.size)
        assertEquals("Pre-filter LASER_FIT must be stripped when bounce points are dropped", 0, keptFit.size)
        for (i in 0 until keptIn.size / 2) assertEquals(primX, keptIn[i * 2], 1e-4f)
        for (i in 0 until keptOut.size / 2) assertEquals(primX, keptOut[i * 2], 1e-4f)
        assertEquals(16, extractLayer(fr, FrameResult.Layer.POSE).size)
        assertEquals(4, extractLayer(fr, FrameResult.Layer.CORNERS).size)
    }

    @Test
    fun stripsUnfilteredLaserInBounceWhenRecoveringDarkMatteStripeWithoutLaserRaw() {
        val w = 768
        val h = 576
        val trueX = 321.3f

        val rgbAt = { x: Int, y: Int ->
            var r = 12.0
            if (y in 80..480) {
                val d = (x - trueX) / 1.5
                r += 80.0 * exp(-0.5 * d * d)
            }
            intArrayOf(r.roundToInt(), 12, 12)
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)
        val cnnCenterX = (trueX + 0.5f) * (cnnW.toFloat() / w.toFloat()) - 0.5f
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..230) {
            for (cx in 154..168) {
                val dx = cx - cnnCenterX
                gateProb[cy * cnnW + cx] = 0.90f * exp(-0.5f * dx * dx / 1.6f)
            }
        }

        // Simulate classified board frame with NO LASER_RAW and an unfiltered bounce in LASER_IN.
        val fr = buildFrameResult(w, h, FloatArray(0))
        var pos = fr.length
        fr.data[pos++] = FrameResult.Layer.LASER_IN.toFloat()
        fr.data[pos++] = 2f
        fr.data[pos++] = 30f
        for (i in 0 until 30) {
            fr.data[pos++] = 520f
            fr.data[pos++] = 120f + i * 6f
        }
        fr.length = pos

        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertTrue(verdict.accepted)
        assertTrue(verdict.recoveredPoints >= 100)
        assertEquals("Unfiltered bounce in LASER_IN must be stripped", 0, extractLayer(fr, FrameResult.Layer.LASER_IN).size)
        var first2dKind = -1
        fr.forEachLayer { kind, stride, count, _ ->
            if ((kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_IN) &&
                stride == 2 && count > 0 && first2dKind < 0
            ) {
                first2dKind = kind
            }
        }
        assertEquals(FrameResult.Layer.LASER_RAW, first2dKind)
    }

    @Test
    fun recoversWhiteHotCoreCenterInsteadOfSideHalo() {
        val w = 768
        val h = 576
        val trueX = 321.4f

        // Saturated white-hot laser core (|dx| <= 1.2 px, Y≈252, chroma≈0) flanked by bright red halos
        // (1.2..3.2 px, chroma≈225). With CNN seed biased +1.2 px toward the right halo, recovery must
        // lock onto trueX rather than the +-2 px side halo (P1-29).
        val rgbAt = { x: Int, y: Int ->
            if (y in 80..480) {
                val dx = abs(x - trueX)
                when {
                    dx <= 1.25f -> intArrayOf(255, 250, 250)
                    dx <= 3.5f -> {
                        val hd = (dx - 2.0f) / 0.85f
                        val add = 225.0 * exp(-0.5 * hd * hd)
                        intArrayOf((25.0 + add).roundToInt().coerceIn(0, 255), 25, 28)
                    }
                    else -> intArrayOf(25, 25, 25)
                }
            } else {
                intArrayOf(25, 25, 25)
            }
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        // Offset CNN probability slightly toward the right halo to verify centering doesn't snap to halo.
        val cnnCenterX = (trueX + 1.2f + 0.5f) * (cnnW.toFloat() / w.toFloat()) - 0.5f
        val gateProb = FloatArray(cnnN)
        val recoverScratch = FloatArray(cnnN)
        for (cy in 50..230) {
            for (cx in 154..170) {
                val dx = cx - cnnCenterX
                gateProb[cy * cnnW + cx] = 0.92f * exp(-0.5f * dx * dx / 1.8f)
            }
        }

        val fr = buildFrameResult(w, h, FloatArray(0))
        val verdict = LiveLaserCnnFilter.applyInPlace(fr, planes, "red", gateProb, excess, recoverScratch, cnnW = cnnW, cnnH = cnnH)
        assertTrue("Should recover saturated white-hot laser stripe", verdict.accepted)
        assertTrue("Expected >= 90 recovered points, got ${verdict.recoveredPoints}", verdict.recoveredPoints >= 90)
        val outRaw = extractLayer(fr, FrameResult.Layer.LASER_RAW)
        var meanErr = 0.0
        for (i in 0 until verdict.recoveredPoints) {
            meanErr += abs(outRaw[i * 2] - trueX).toDouble()
        }
        meanErr /= verdict.recoveredPoints
        assertTrue("White-hot core recovery must center within 0.45 px of trueX (not +-2 px halo), was $meanErr", meanErr < 0.45)
    }

    @Test
    fun roughSliceSoftBouncePriorPrefersObjectRidgeAndNeverHardClips() {
        val w = 768
        val h = 576
        val objX = 280.25f    // xCnn = 140
        val bounceX = 500.5f  // xCnn = 250 (220 px away from object slice!)

        val rgbAt = { x: Int, y: Int ->
            var r = 55.0; var g = 55.0; var b = 55.0
            if (y in 120..360) {
                val d1 = (x - objX) / 1.4
                r += 175.0 * exp(-0.5 * d1 * d1)
            }
            if (y in 80..440) {
                val d2 = (x - bounceX) / 1.4
                r += 180.0 * exp(-0.5 * d2 * d2)
            }
            intArrayOf(r.roundToInt().coerceIn(0, 255), g.roundToInt(), b.roundToInt())
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)

        // Make the specular bounce LONGER (rows 50..195 = 146 rows, prob=0.95 -> base ~796, with 1.25x
        // hysteresis ~995) than the object primary stripe (rows 60..180 = 121 rows, prob=0.88 -> base ~570)
        // so standard scoring picks the bounce, while the soft 2.2x RoughMesh slice bonus around objX
        // lifts the primary (~1255 > ~995) so the real object wins cleanly!
        fun makeDualProb(): FloatArray {
            val prob = FloatArray(cnnN)
            for (cy in 60..180) {
                for (dx in -2..2) prob[cy * cnnW + (140 + dx)] = (0.88f * exp(-0.5f * dx * dx / 1.2f))
            }
            for (cy in 50..195) {
                for (dx in -2..2) prob[cy * cnnW + (250 + dx)] = (0.95f * exp(-0.5f * dx * dx / 1.2f))
            }
            return prob
        }

        val raw = ArrayList<Float>()
        for (y in 124..356 step 4) { raw += objX; raw += y.toFloat() }
        for (y in 104..384 step 4) { raw += bounceX; raw += y.toFloat() }

        // 0. Baseline without RoughMesh prior: longer/brighter mirror bounce beats shorter object stripe.
        val frNoPrior = buildFrameResult(w, h, raw.toFloatArray())
        LiveLaserCnnFilter.applyInPlace(
            result = frNoPrior,
            planes = planes,
            color = "red",
            gateProb = makeDualProb(),
            excessMap = excess,
            recoverProbScratch = FloatArray(cnnN),
            cnnW = cnnW,
            cnnH = cnnH,
        )
        val keptNoPrior = extractLayer(frNoPrior, FrameResult.Layer.LASER_RAW)
        var objNoPrior = 0
        for (i in 0 until keptNoPrior.size / 2) {
            if (abs(keptNoPrior[i * 2] - objX) < 10f) objNoPrior++
        }
        assertEquals("Without prior, longer bounce should suppress shorter primary on overlapping rows", 0, objNoPrior)

        // 1. With RoughMesh slice near objX (within +-45 full-res px): primary object stripe wins &
        //    overlapping mirror bounce rows are suppressed!
        val sliceNearObj = FloatArray(16 * 2) { idx ->
            if (idx % 2 == 0) objX + 18f else 130f + (idx / 2) * 14f
        }
        val frWithPrior = buildFrameResult(w, h, raw.toFloatArray())
        val vPrior = LiveLaserCnnFilter.applyInPlace(
            result = frWithPrior,
            planes = planes,
            color = "red",
            gateProb = makeDualProb(),
            excessMap = excess,
            recoverProbScratch = FloatArray(cnnN),
            cnnW = cnnW,
            cnnH = cnnH,
            roughSlicePx = sliceNearObj,
            roughSliceCount = 16,
        )
        assertTrue(vPrior.accepted)
        val keptPrior = extractLayer(frWithPrior, FrameResult.Layer.LASER_RAW)
        var objCount = 0
        var overlapBounceCount = 0
        for (i in 0 until keptPrior.size / 2) {
            val kx = keptPrior[i * 2]
            val ky = keptPrior[i * 2 + 1]
            if (abs(kx - objX) < 10f) objCount++
            if (abs(kx - bounceX) < 10f && ky in 124f..356f) overlapBounceCount++
        }
        assertTrue("RoughMesh slice prior must keep primary object stripe ($objCount pts)", objCount >= 45)
        assertEquals("Overlapping mirror bounce must be suppressed on object rows", 0, overlapBounceCount)

        // 2. With a stale/displaced RoughMesh slice far from ALL ridges (x = 40 px):
        // MUST NEVER hard-clip! Falls back cleanly to standard scoring and keeps the laser stripe.
        val staleSlice = FloatArray(12 * 2) { idx ->
            if (idx % 2 == 0) 40f else 120f + (idx / 2) * 16f
        }
        val singleProb = FloatArray(cnnN)
        for (cy in 60..180) {
            for (dx in -2..2) singleProb[cy * cnnW + (140 + dx)] = (0.90f * exp(-0.5f * dx * dx / 1.2f))
        }
        val objOnlyRaw = ArrayList<Float>()
        for (y in 124..356 step 4) { objOnlyRaw += objX; objOnlyRaw += y.toFloat() }
        val frStale = buildFrameResult(w, h, objOnlyRaw.toFloatArray())
        val vStale = LiveLaserCnnFilter.applyInPlace(
            result = frStale,
            planes = planes,
            color = "red",
            gateProb = singleProb,
            excessMap = excess,
            recoverProbScratch = FloatArray(cnnN),
            cnnW = cnnW,
            cnnH = cnnH,
            roughSlicePx = staleSlice,
            roughSliceCount = 12,
        )
        assertTrue("Stale roughSlice must NEVER hard-clip a real laser stripe", vStale.accepted)
        assertEquals(objOnlyRaw.size / 2, vStale.keptPoints)
    }

    @Test
    fun rewriteLaserLayersMatchesDistortedEdgeLaserCamPoints() {
        val w = 768
        val h = 576
        // Strong radial distortion k1 = -0.30 so edge pixel shifts > 15 px from pure pinhole!
        val dist = doubleArrayOf(-0.30, 0.08, 0.0, 0.0, 0.0)
        val fx = 600.0; val fy = 600.0; val cx = w / 2.0; val cy = h / 2.0
        val camModel = StereoLaserTriangulator.CameraModel(w, h, fx, fy, cx, cy, dist)

        // Build 30 real laser points on a straight distorted vertical stripe near the right edge
        // (u = 690 px) and undistort each into exact 3D LASER_CAM points. Pure pinhole reprojection
        // shifts > 20 px off u = 690 and would drop all 30 points!
        val zMm = 400.0
        val edgePxX = 690f
        val edgeRaw = ArrayList<Float>()
        val edgeCam = ArrayList<Float>()
        val norm = DoubleArray(2)
        for (i in 0 until 30) {
            val vPx = 140.0 + i * 10.0
            StereoLaserTriangulator.undistortPixel(edgePxX.toDouble(), vPx, camModel, norm)
            edgeRaw += edgePxX; edgeRaw += vPx.toFloat()
            edgeCam += (norm[0] * zMm).toFloat(); edgeCam += (norm[1] * zMm).toFloat(); edgeCam += zMm.toFloat()
        }
        // Confirm pinhole projection is > 15 px off so pinhole matching would drop all 30 LASER_CAM points.
        assertTrue(abs((fx * (edgeCam[0] / zMm) + cx) - edgePxX) > 15.0)

        // Paint real red stripe at edgePxX and add 10 bounce points in LASER_RAW (making LASER_CAM.count != LASER_RAW.count!).
        val rgbAt = { x: Int, y: Int ->
            val d = (x - edgePxX) / 1.4
            val add = if (y in 80..480) 180.0 * exp(-0.5 * d * d) else 0.0
            intArrayOf((50.0 + add).roundToInt().coerceIn(0, 255), 50, 50)
        }
        val planes = rgbToYuvPlanes(w, h, rgbAt)
        val excess = computeExcessMap(w, h, false, rgbAt)
        val edgeXCnn = ((edgePxX + 0.5f) * (cnnW.toFloat() / w.toFloat()) - 0.5f).roundToInt()
        val gateProb = FloatArray(cnnN)
        for (cy in 40..240) {
            for (dx in -3..3) {
                val xx = (edgeXCnn + dx).coerceIn(0, cnnW - 1)
                gateProb[cy * cnnW + xx] = exp(-0.5f * dx * dx / 1.4f)
            }
        }
        val allRaw = ArrayList<Float>(edgeRaw)
        for (i in 0 until 10) {
            allRaw += 180f; allRaw += 160f + i * 8f // bounce points not in edgeCam -> count mismatch!
        }

        val fr = buildFrameResult(w, h, allRaw.toFloatArray(), edgeCam.toFloatArray())
        fr.data[FrameResult.H.FX] = fx.toFloat()
        fr.data[FrameResult.H.FY] = fy.toFloat()
        fr.data[FrameResult.H.CX] = cx.toFloat()
        fr.data[FrameResult.H.CY] = cy.toFloat()

        val verdict = LiveLaserCnnFilter.applyInPlace(
            result = fr,
            planes = planes,
            color = "red",
            gateProb = gateProb,
            excessMap = excess,
            recoverProbScratch = FloatArray(cnnN),
            cnnW = cnnW,
            cnnH = cnnH,
            dist = dist,
        )
        assertTrue(verdict.accepted)
        assertEquals(30, verdict.keptPoints)
        val keptCam = extractLayer(fr, FrameResult.Layer.LASER_CAM)
        assertEquals("Distorted edge LASER_CAM points must be preserved when counts differ", 30 * 3, keptCam.size)
    }

    @Test
    fun autoLaserColorDetectionDistinguishesGreenOverWarmWoodAndRedOverGreen() {
        val bw = 192
        val bh = 144
        val intr = LaserCnnPostProcessor.IntrinsicsModel(
            fx = 600.0, fy = 600.0, cx = 480.0, cy = 360.0,
            srcW = 960, srcH = 720,
        )
        // Build 30 3D laser points projecting along vertical center line x = 96 in the 192x144 image.
        val pts = FloatArray(30 * 3)
        for (i in 0 until 30) {
            val z = 400.0
            val y = -100.0 + i * 7.0
            pts[i * 3] = 0f
            pts[i * 3 + 1] = y.toFloat()
            pts[i * 3 + 2] = z.toFloat()
        }

        // Case 1: Green laser over warm wooden background (high ambient red excess R-G=40!) -> must detect GREEN!
        val greenArgb = IntArray(bw * bh) { idx ->
            val x = idx % bw
            val r: Int; val g: Int; val b: Int
            if (abs(x - 96) <= 1) {
                r = 140; g = 245; b = 85
            } else {
                r = 145; g = 105; b = 75
            }
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        assertTrue(
            "laser_color=auto must detect GREEN laser even over warm wood",
            LaserCnnPostProcessor.detectLaserIsGreenFromArgb(greenArgb, bw, bh, pts, intr),
        )

        // Case 2: Red laser over green plastic background (high ambient green excess) -> must detect RED!
        val redArgb = IntArray(bw * bh) { idx ->
            val x = idx % bw
            val r: Int; val g: Int; val b: Int
            if (abs(x - 96) <= 1) {
                r = 245; g = 100; b = 60
            } else {
                r = 65; g = 130; b = 65
            }
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        assertFalse(
            "laser_color=auto must detect RED laser even over green background",
            LaserCnnPostProcessor.detectLaserIsGreenFromArgb(redArgb, bw, bh, pts, intr),
        )
    }
}
