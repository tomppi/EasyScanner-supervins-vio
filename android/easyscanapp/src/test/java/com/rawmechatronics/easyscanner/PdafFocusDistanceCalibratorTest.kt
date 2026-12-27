package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class PdafFocusDistanceCalibratorTest {

    @Test
    fun extractBoardObservationComputesExactOpticalAxisIntersectionForTiltedCornerOriginBoard() {
        // ChArUco board tilted 25° around X-axis, top-left origin shifted (-90 mm, -65 mm) off optical axis.
        // True board plane intersection with camera optical axis (0, 0, Z) is EXACTLY 300.0 mm!
        val theta = Math.toRadians(25.0)
        val c = cos(theta)
        val s = sin(theta)
        // Board -> camera rotation Rx(theta): col 2 (normal) = (0, -sin, cos).
        // Choose t = (-90, -65, tz) such that n · t / nz = 300 => (-s * (-65) + c * tz) / c = 300
        // => tz = 300 - 65 * tan(25°).
        val zCenterTrueMm = 300.0
        val tx = -90.0
        val ty = -65.0
        val tz = zCenterTrueMm - (-ty) * (s / c) // Wait: (-s*ty + c*tz)/c = 300 => tz = 300 + s*ty/c = 300 - 65*tan(25°)
        val r = FrameResult(1024)
        r.data[FrameResult.H.FRAME_W] = 960f
        r.data[FrameResult.H.FRAME_H] = 720f
        r.data[FrameResult.H.DETECTED] = 1f
        r.data[FrameResult.H.DISTANCE] = 328f // corner-origin Euclidean distance is +28 mm biased!
        var idx = FrameResult.H.LEN
        // Layer.POSE: stride=16, count=1
        r.data[idx++] = FrameResult.Layer.POSE.toFloat()
        r.data[idx++] = 16f
        r.data[idx++] = 1f
        val pose = floatArrayOf(
            1f, 0f, 0f, tx.toFloat(),
            0f, c.toFloat(), (-s).toFloat(), ty.toFloat(),
            0f, s.toFloat(), c.toFloat(), tz.toFloat(),
            0f, 0f, 0f, 1f,
        )
        for (v in pose) r.data[idx++] = v
        // Layer.CORNERS: 4 corners spanning frame center (480, 360).
        r.data[idx++] = FrameResult.Layer.CORNERS.toFloat()
        r.data[idx++] = 2f
        r.data[idx++] = 4f
        val corners = floatArrayOf(300f, 200f, 660f, 200f, 300f, 520f, 660f, 520f)
        for (v in corners) r.data[idx++] = v
        r.length = idx

        val (zM, absNz, coversCenter) = PdafFocusDistanceCalibrator.extractBoardObservation(r)
        assertEquals(0.300, zM, 1e-4)
        assertEquals(c, absNz, 1e-4)
        assertTrue("Expected corners to cover frame center", coversCenter)
    }

    @Test
    fun gatesUnsettledAndMovingFramesAndAutoCompletesAcrossFourZones() {
        val cal = PdafFocusDistanceCalibrator()
        cal.start()
        var tsNs = 1_000_000_000L
        val dtNs = 50_000_000L // 20 Hz

        fun frame(
            zM: Double,
            pdafD: Double,
            settled: Boolean = true,
            coversCenter: Boolean = true,
            corners: Int = 24,
            rms: Double = 0.4,
            absNz: Double = 0.96,
        ): Boolean {
            tsNs += dtNs
            return cal.feed(
                PdafFocusDistanceCalibrator.FrameInput(
                    timestampNs = tsNs,
                    boardDetected = true,
                    cornerCount = corners,
                    reprojRmsPx = rms,
                    boardCenterZMeters = zM,
                    boardNormalAbsZ = absNz,
                    boardCoversCenter = coversCenter,
                    pdafFocusDiopters = pdafD,
                    pdafSettled = settled,
                ),
            )
        }

        // 1. Unsettled PDAF, off-center board, between-zone distances (e.g. 35.5 cm before 39 cm mark!),
        //    and steady drift (8 cm/s) must ALL be rejected (0 samples accepted).
        for (i in 0 until 10) {
            assertFalse(frame(0.31, 3.80, settled = false))
            assertFalse(frame(0.31, 3.80, settled = true, coversCenter = false))
            assertFalse("35.5 cm must NOT trigger 39 cm zone early", frame(0.355, 1.0 / 0.355 + 0.45, settled = true))
            assertFalse("44.5 cm must NOT trigger 49 cm zone early", frame(0.445, 1.0 / 0.445 + 0.45, settled = true))
        }
        // Moving steadily at 8 cm/s through 39 cm zone (0.37..0.41 m) must NOT pass hold-still gate!
        for (i in 0 until 10) {
            val zDrift = 0.372 + i * 0.004 // 0.004 m per 50 ms = 8 cm/s
            assertFalse(frame(zDrift, 1.05 * (1.0 / zDrift) + 0.45, settled = true))
        }
        assertEquals(0, cal.uiState.totalSamples)

        // 2. Steadily pause (~1.1 s each) at 5 exact marks (20, 25, 31, 39, 49 cm) with true VCM map:
        //    D_cmd = 1.05 * (1 / Z_true) + 0.45 D.
        val zoneDepths = listOf(0.200, 0.250, 0.310, 0.390, 0.490)
        var autoTriggered = false
        for (zM in zoneDepths) {
            val dCmd = 1.05 * (1.0 / zM) + 0.45
            // 7 frames (~350 ms) to satisfy quiet dwell + 18 more frames at 50 ms (>= 6 samples at 120 ms spacing).
            for (k in 0 until 26) {
                if (frame(zM, dCmd, settled = true)) {
                    autoTriggered = true
                }
            }
        }

        assertTrue("Expected auto-complete after 5 zones filled", autoTriggered)
        assertTrue("Expected >= 5 filled zones", cal.uiState.filledZones >= 5)
        assertTrue("Expected >= 30 total samples", cal.uiState.totalSamples >= 30)
        val (map, reason) = cal.solve()
        assertNotNull("Expected valid PDAF fit, got reason=$reason", map)
        map!!
        assertEquals(1.05, map.gain, 0.01)
        assertEquals(0.45, map.offsetD, 0.02)
        assertTrue("Zone bar must show checkmarks: ${cal.uiState.zoneBarText()}", cal.uiState.zoneBarText().contains("✓"))
        assertTrue("Diagnostic summary must list visited zones", cal.formatZoneDiagnostics().contains("20cm"))
    }
}
