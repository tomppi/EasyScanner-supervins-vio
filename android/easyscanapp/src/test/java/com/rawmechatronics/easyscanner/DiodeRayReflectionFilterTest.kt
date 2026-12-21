package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

class DiodeRayReflectionFilterTest {

    private fun fold5WideCam() = StereoLaserTriangulator.CameraModel(
        width = 960, height = 720,
        fx = 648.0, fy = 648.0, cx = 480.0, cy = 360.0,
    )

    private fun fold5UwCam1920() = StereoLaserTriangulator.CameraModel(
        width = 1920, height = 1440,
        fx = 757.8, fy = 756.8, cx = 940.0, cy = 706.0,
    )

    private fun tUwFromWideFold5() = doubleArrayOf(
        1.0, 0.0, 0.0, 0.01492,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )

    private fun makeDarkUw(w: Int, h: Int): StereoLaserTriangulator.UwYuvFrame =
        StereoLaserTriangulator.UwYuvFrame(
            w, h, 1_000_000_000L,
            ByteArray(w * h) { 30.toByte() }, w,
            ByteArray((w / 2) * (h / 2)) { 128.toByte() },
            ByteArray((w / 2) * (h / 2)) { 128.toByte() },
            w / 2, 1,
        )

    /** Paints a bright clipped-green laser dot on 1920x1440 UW (G clips at 255 while R,B bloom at center -> chroma dips at s=0!). */
    private fun paintClippedGreenDot1920(uw: StereoLaserTriangulator.UwYuvFrame, cx: Double, cy: Double) {
        val sigma = 2.55
        val rad = 9
        val x0 = (cx.roundToInt() - rad).coerceAtLeast(0)
        val x1 = (cx.roundToInt() + rad).coerceAtMost(uw.width - 1)
        val y0 = (cy.roundToInt() - 4).coerceAtLeast(0)
        val y1 = (cy.roundToInt() + 4).coerceAtMost(uw.height - 1)
        fun rgbAt(dx: Double, dy: Double): IntArray {
            val amp = 320.0 * exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            val g = (30.0 + amp).coerceIn(0.0, 255.0).roundToInt()
            val b = (30.0 + amp * 0.24 + maxOf(0.0, amp - 170.0) * 0.65).coerceIn(0.0, 255.0).roundToInt()
            val r = (30.0 + amp * 0.08 + maxOf(0.0, amp - 195.0) * 0.75).coerceIn(0.0, 255.0).roundToInt()
            return intArrayOf(r, g, b)
        }
        for (yy in y0..y1) {
            for (xx in x0..x1) {
                val rgb = rgbAt(xx - cx, yy - cy)
                val yv = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).roundToInt().coerceIn(0, 255)
                val idx = yy * uw.yStride + xx
                if ((uw.y[idx].toInt() and 0xff) < yv) uw.y[idx] = yv.toByte()
            }
        }
        val cx0 = ((x0 ushr 1) - 1).coerceAtLeast(0)
        val cx1 = ((x1 ushr 1) + 1).coerceAtMost((uw.width ushr 1) - 1)
        val cy0 = ((y0 ushr 1) - 1).coerceAtLeast(0)
        val cy1 = ((y1 ushr 1) + 1).coerceAtMost((uw.height ushr 1) - 1)
        for (uy in cy0..cy1) {
            for (ux in cx0..cx1) {
                val rgb = rgbAt((ux * 2 + 0.5) - cx, (uy * 2 + 0.5) - cy)
                val uVal = (128.0 - 0.168736 * rgb[0] - 0.331264 * rgb[1] + 0.5 * rgb[2]).roundToInt().coerceIn(0, 255)
                val vVal = (128.0 + 0.5 * rgb[0] - 0.418688 * rgb[1] - 0.081312 * rgb[2]).roundToInt().coerceIn(0, 255)
                val ci = uy * uw.uvStride + ux * uw.uvPixelStride
                if ((uw.v[ci].toInt() and 0xff) > vVal) {
                    uw.u[ci] = uVal.toByte()
                    uw.v[ci] = vVal.toByte()
                }
            }
        }
    }

    private fun buildFrameResult(widePx: FloatArray, camMm: FloatArray, cam: StereoLaserTriangulator.CameraModel): FrameResult {
        val rawN = widePx.size / 2
        val camN = camMm.size / 3
        val r = FrameResult()
        val need = FrameResult.H.LEN + 3 + rawN * 2 + 3 + camN * 3
        if (r.data.size < need) r.data = FloatArray(need)
        r.data[FrameResult.H.FX] = cam.fx.toFloat()
        r.data[FrameResult.H.FY] = cam.fy.toFloat()
        r.data[FrameResult.H.CX] = cam.cx.toFloat()
        r.data[FrameResult.H.CY] = cam.cy.toFloat()
        r.data[FrameResult.H.LASER_STATE] = 2f
        r.data[FrameResult.H.LASER_POINTS] = rawN.toFloat()
        var w = FrameResult.H.LEN
        r.data[w++] = FrameResult.Layer.LASER_RAW.toFloat()
        r.data[w++] = 2f
        r.data[w++] = rawN.toFloat()
        System.arraycopy(widePx, 0, r.data, w, rawN * 2)
        w += rawN * 2
        r.data[w++] = FrameResult.Layer.LASER_CAM.toFloat()
        r.data[w++] = 3f
        r.data[w++] = camN.toFloat()
        System.arraycopy(camMm, 0, r.data, w, camN * 3)
        w += camN * 3
        r.length = w
        return r
    }

    @Test
    fun uwv4Keeps100PercentOfClippedGreenLaserAt1920x1440WithCalibBias() {
        val wideCam = fold5WideCam()
        val uwCam = fold5UwCam1920()
        val tUw = tUwFromWideFold5()
        val uw = makeDarkUw(1920, 1440)
        val planeD = 48.5
        val biasU = 2.6 // +1.3 px @ 960 = +2.6 px @ 1920 UW calibration/sync bias!

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uv = DoubleArray(2)

        fun addPt(yMm: Double, zPlaneMm: Double, zTrueMm: Double) {
            val xMm = planeD
            val uW = (wideCam.cx + wideCam.fx * (xMm / zPlaneMm)).toFloat()
            val vW = (wideCam.cy + wideCam.fy * (yMm / zPlaneMm)).toFloat()
            wideList.add(uW); wideList.add(vW)
            camList.add(xMm.toFloat()); camList.add(yMm.toFloat()); camList.add(zPlaneMm.toFloat())
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(xMm / zPlaneMm, yMm / zPlaneMm, zTrueMm / 1000.0, tUw, uwCam, uv))
            paintClippedGreenDot1920(uw, uv[0] + biasU, uv[1])
        }

        // 50 real table pts at Z = 280 mm + 40 real foreground box pts at Z = 220 mm (both channel-clipped!)
        for (i in 0 until 50) addPt(-70.0 + i * 1.4, 280.0, 280.0)
        for (i in 0 until 40) addPt(10.0 + i * 1.4, 220.0, 220.0)
        // 35 off-plane glossy reflection pts (Z_plane = 195 mm, Z_true = 270 mm)
        for (i in 0 until 35) addPt(-40.0 + i * 1.4, 195.0, 270.0)

        val res = buildFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam, tUwFromWide = tUw,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeD, laserColor = "green",
        )
        assertTrue("UWv4 must apply on 1920x1440 clipped green laser", gate.applied)
        assertEquals("All 90 clipped real points must survive despite +2.6 px bias", 90, gate.keptCount)
        assertEquals("All 35 off-plane reflection points must be stripped", 35, gate.droppedCount)
        assertTrue("Auto-bias should track ~-2.6 px (got ${gate.sBiasPx})", abs(abs(gate.sBiasPx) - biasU) < 0.7)
    }

    @Test
    fun diodeRayV3CatchesExactPerpendicularMirrorWhereUwResidualIsZero() {
        // Exact perpendicular mirror (n_laser ⊥ n_table): virtual mirror image P_virt lies EXACTLY on
        // the laser plane X = 48.5 mm so UW sees ZERO epipolar error — ONLY DiodeRayV3 can catch it!
        val wideCam = fold5WideCam()
        val uwCam = fold5UwCam1920()
        val tUw = tUwFromWideFold5()
        val uw = makeDarkUw(1920, 1440)
        val planeD = 48.5
        val trueLy = 90.0

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uv = DoubleArray(2)

        // Tilted mirror tabletop: normal mn = (0, -cos(40°), -sin(40°)) pointing UP (-Y) and TOWARD camera (-Z),
        // passing through crease (48.5, 10, 270). Tangent along table going down/closer to diode (Ly=+90): t = (0, sin(40°), -cos(40°))?
        // Verify: mn · t = (-cos40)(sin40) + (-sin40)(-cos40) = 0!
        // With diode at (48.5, +90, 0):
        //  - Real box stands ABOVE mirror (+mn * h: y decreases toward -Y, z decreases toward camera)
        //  - Real tabletop extends IN FRONT of box (+t * s: y increases toward +Y, z decreases toward camera -> CLOSER to diode!)
        //  - Virtual mirror reflection hangs BELOW mirror (-mn * h: y increases toward +Y, z INCREASES away from camera -> BEHIND real tabletop along diode rays!)
        val pitch = Math.toRadians(40.0)
        val mny = -cos(pitch); val mnz = -sin(pitch)
        val ty = sin(pitch); val tz = -cos(pitch)
        val tabCy = 10.0; val tabCz = 270.0

        fun pushOnPlane(yMm: Double, zMm: Double) {
            val uW = (wideCam.cx + wideCam.fx * (planeD / zMm)).toFloat()
            val vW = (wideCam.cy + wideCam.fy * (yMm / zMm)).toFloat()
            wideList.add(uW); wideList.add(vW)
            camList.add(planeD.toFloat()); camList.add(yMm.toFloat()); camList.add(zMm.toFloat())
            if (StereoLaserTriangulator.projectWideRayPointToUw(planeD / zMm, yMm / zMm, zMm / 1000.0, tUw, uwCam, uv)) {
                paintClippedGreenDot1920(uw, uv[0], uv[1])
            }
        }

        // Segment 1: Real tabletop stripe in front of box (s = 0..70 mm, 70 pts)
        for (i in 0 until 70) {
            val s = i * 1.0
            pushOnPlane(tabCy + ty * s, tabCz + tz * s)
        }
        // Segment 2: Real box wall standing perpendicular ABOVE mirror (+mn * h, h = 2..42 mm, 40 pts)
        for (i in 0 until 40) {
            val h = 2.0 + i * 1.0
            pushOnPlane(tabCy + mny * h, tabCz + mnz * h)
        }
        // Segment 3: EXACT perpendicular mirror reflection BELOW mirror (-mn * h, h = 10..54 mm, 40 pts,
        // still on X = 48.5 mm -> Δs_uw == 0.00 px, strictly behind the real tabletop along diode rays from Ly=+90!)
        val reflStart = wideList.size / 2
        for (i in 0 until 40) {
            val h = 10.0 + i * 1.1
            pushOnPlane(tabCy - mny * h, tabCz - mnz * h)
        }

        val res = buildFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam, tUwFromWide = tUw,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeD,
            laserColor = "green", diodeOffsetMm = trueLy,
        )
        assertTrue(gate.applied)
        assertFalse("True Ly must NOT trigger mismatch fuse", gate.diodeMismatch)
        assertTrue("DiodeRayV3 must drop the perpendicular mirror (diodeDropped=${gate.diodeDroppedCount})", gate.diodeDroppedCount >= 32)
        assertTrue("Real box + table (110 pts) must survive >= 95% (kept=${gate.keptCount})", gate.keptCount in 105..118)
        assertEquals(110, reflStart)
    }

    @Test
    fun uwv4BridgeGateKeeps90DegStepWallAndRejectsDeadEndHorizontalTFlare() {
        val wideCam = fold5WideCam()
        val uwCam = fold5UwCam1920()
        val tUw = tUwFromWideFold5()
        val uw = makeDarkUw(1920, 1440)
        val planeD = 48.5

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uv = DoubleArray(2)

        fun addWidePt(xTrueMm: Double, yTrueMm: Double, zTrueMm: Double) {
            val dxW = xTrueMm / zTrueMm
            val dyW = yTrueMm / zTrueMm
            val zPlaneMm = planeD / dxW
            wideList.add((wideCam.cx + wideCam.fx * dxW).toFloat())
            wideList.add((wideCam.cy + wideCam.fy * dyW).toFloat())
            camList.add((dxW * zPlaneMm).toFloat()); camList.add((dyW * zPlaneMm).toFloat()); camList.add(zPlaneMm.toFloat())
        }
        fun paintUwLine(x0: Double, y0: Double, z0: Double, x1: Double, y1: Double, z1: Double, steps: Int) {
            for (k in 0..steps) {
                val t = k.toDouble() / steps.toDouble()
                val x = x0 + (x1 - x0) * t; val y = y0 + (y1 - y0) * t; val z = z0 + (z1 - z0) * t
                if (StereoLaserTriangulator.projectWideRayPointToUw(x / z, y / z, z / 1000.0, tUw, uwCam, uv)) {
                    paintClippedGreenDot1920(uw, uv[0], uv[1])
                }
            }
        }

        // 1. Real top deck (Z = 280 mm, y = -80..-20, 40 pts)
        paintUwLine(planeD, -80.0, 280.0, planeD, -20.0, 280.0, 120)
        for (i in 0 until 40) addWidePt(planeD, -80.0 + i * 1.5, 280.0)
        // 2. Real 90° vertical step wall connecting Z=280 -> Z=230 at y = -20 (parallel to epipolar line! 22 pts)
        paintUwLine(planeD, -20.0, 280.0, planeD, -20.0, 230.0, 100)
        for (i in 0 until 22) addWidePt(planeD, -20.0, 280.0 - i * (50.0 / 21.0))
        // 3. Real lower deck (Z = 230 mm, y = -20..+65, 55 pts)
        paintUwLine(planeD, -20.0, 230.0, planeD, 65.0, 230.0, 160)
        for (i in 0 until 55) addWidePt(planeD, -18.5 + i * 1.5, 230.0)
        val realTotal = wideList.size / 2
        // 4. Dead-end 90° horizontal optical T-flare sticking out in +X at y = +25, Z = 230 (x = 54..95 mm, 28 pts)
        //    Continuous smooth streak in UW running right along the epipolar line, unanchored at outer tip!
        paintUwLine(planeD + 2.0, 25.0, 230.0, planeD + 46.0, 25.0, 230.0, 160)
        for (i in 0 until 28) addWidePt(planeD + 6.0 + i * 1.4, 25.0, 230.0)

        val res = buildFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam, tUwFromWide = tUw,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeD, laserColor = "green",
        )
        assertTrue(gate.applied)
        assertTrue("Real decks + 90° step wall ($realTotal pts) must survive >= 94% (kept=${gate.keptCount})", gate.keptCount >= (realTotal * 0.94).toInt())
        assertTrue("Dead-end horizontal T-flare must be stripped (dropped=${gate.droppedCount})", gate.droppedCount >= 22)
    }

    @Test
    fun diodeOffsetEstimatorIgnoresFlatWallsLocksTrueLyFromStepEdgesAndPersists() {
        val wideCam = fold5WideCam()
        val planeD = 48.5
        val trueLy = 105.0
        val est = DiodeOffsetEstimator()

        // 1. Feed 25 flat-wall frames (Z = 280 mm constant -> zSpan = 0 < 45 mm): must NEVER lock!
        val flatPx = FloatArray(100 * 2)
        for (i in 0 until 100) {
            val yMm = -65.0 + i * 1.3
            flatPx[i * 2] = (wideCam.cx + wideCam.fx * (planeD / 280.0)).toFloat()
            flatPx[i * 2 + 1] = (wideCam.cy + wideCam.fy * (yMm / 280.0)).toFloat()
        }
        for (f in 0 until 25) {
            est.feedFrame(flatPx, 0, 100, wideCam, 1.0, 0.0, 0.0, planeD)
        }
        assertTrue("Flat-wall frames must not lock Ly", est.lockedOffsetMm.isNaN())
        assertEquals(0, est.framesObserved)

        // 1b. Feed 35 slanted flat-desk frames (Z sloping 210..310 mm -> zSpan >= 45 mm, zero step edges ->
        //     all 21 candidates have 0.0 collision rate): must NEVER false-lock -150 mm past FULL_FRAMES_TO_LOCK!
        val slantedDeskPx = FloatArray(100 * 2)
        for (i in 0 until 100) {
            val z = 210.0 + i * 1.0
            val yMm = -60.0 + i * 1.2
            slantedDeskPx[i * 2] = (wideCam.cx + wideCam.fx * (planeD / z)).toFloat()
            slantedDeskPx[i * 2 + 1] = (wideCam.cy + wideCam.fy * (yMm / z)).toFloat()
        }
        for (f in 0 until 60) {
            est.feedFrame(slantedDeskPx, 0, 100, wideCam, 1.0, 0.0, 0.0, planeD)
        }
        assertTrue("Slanted flat-desk frames with zero contrast must never false-lock Ly", est.lockedOffsetMm.isNaN())
        est.reset()

        // 2. Feed 20 synthetic oblique-shadow step-edge frames physically ray-traced from diode Ly = +105 mm!
        //    A foreground box at Z = 210 mm blocks diode rays over y_box in [-20, +25] mm, casting its exact
        //    shadow onto the table at Z = 290 mm.
        for (f in 0 until 20) {
            val zBox = 200.0 + (f % 4) * 10.0
            val zTab = 285.0 + (f % 3) * 15.0
            val yBoxLo = -25.0 + (f % 5) * 4.0
            val yBoxHi = yBoxLo + 42.0
            // Shadow angular range from diode at (48.5, trueLy, 0)
            val thLo = atan2(yBoxLo - trueLy, zBox)
            val thHi = atan2(yBoxHi - trueLy, zBox)
            val pts = ArrayList<Float>(240)
            for (k in 0 until 120) {
                val th = -0.60 + k * 0.006
                val z = if (th in thLo..thHi) zBox else zTab
                val yMm = trueLy + z * kotlin.math.tan(th)
                if (yMm !in -120.0..120.0) continue
                pts.add((wideCam.cx + wideCam.fx * (planeD / z)).toFloat())
                pts.add((wideCam.cy + wideCam.fy * (yMm / z)).toFloat())
            }
            val arr = pts.toFloatArray()
            est.feedFrame(arr, 0, arr.size / 2, wideCam, 1.0, 0.0, 0.0, planeD)
        }
        assertTrue("Estimator must lock after 20 step-edge frames", est.lockedOffsetMm.isFinite())
        assertTrue(
            "Locked Ly=${est.lockedOffsetMm} mm should match true +105 mm within 15 mm",
            abs(est.lockedOffsetMm - trueLy) <= 15.0,
        )
        assertTrue("Newly locked offset must mark dirty for persistence", est.consumeDirty())
        assertFalse(est.consumeDirty())

        // 3. Persistence round-trip
        val tmp = File.createTempFile("diode_offset_test", ".json")
        try {
            assertTrue(est.saveToFile(tmp))
            val est2 = DiodeOffsetEstimator()
            val loaded = est2.loadFromFile(tmp)
            assertEquals(est.lockedOffsetMm, loaded, 1e-3)
            assertEquals(est.lockedOffsetMm, est2.lockedOffsetMm, 1e-3)
        } finally {
            tmp.delete()
        }

        // 4. UW consistency mismatch unlock after 8 strikes
        for (s in 1..7) assertFalse(est.reportUwMismatch())
        assertTrue("8th consecutive UW mismatch strike must unlock Ly", est.reportUwMismatch())
        assertTrue(est.lockedOffsetMm.isNaN())
    }
}
