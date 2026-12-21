package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CalibrationQualityTest {

    private fun goodWide(
        rmsPx: Double = 0.28,
        fx: Double = 670.0,
        fy: Double = 670.5,
        cx: Double = 481.0,
        cy: Double = 362.0,
        dist: DoubleArray = doubleArrayOf(0.06, -0.10, 0.0005, -0.0004, 0.0),
        coveragePct: Double = 72.0,
    ) = RigCalibrationWriter.CamIntrinsics(
        width = 960,
        height = 720,
        fx = fx,
        fy = fy,
        cx = cx,
        cy = cy,
        dist = dist,
        rmsPx = rmsPx,
        distModel = "radtan",
        coveragePct = coveragePct,
    )

    private fun goodUw(
        rmsPx: Double = 0.36,
        coveragePct: Double = 68.0,
    ) = RigCalibrationWriter.CamIntrinsics(
        width = 960,
        height = 720,
        fx = 378.0,
        fy = 378.4,
        cx = 478.0,
        cy = 359.0,
        dist = doubleArrayOf(-0.03, 0.004, 0.0002, -0.0001, 0.0),
        rmsPx = rmsPx,
        distModel = "radtan",
        coveragePct = coveragePct,
    )

    private fun identityT(tx: Double = 0.015, ty: Double = 0.0, tz: Double = 0.0) = doubleArrayOf(
        1.0, 0.0, 0.0, tx,
        0.0, 1.0, 0.0, ty,
        0.0, 0.0, 1.0, tz,
        0.0, 0.0, 0.0, 1.0,
    )

    @Test
    fun `good wide intrinsics scores GOOD with no weak reasons`() {
        val a = CalibrationQuality.assessIntrinsics(goodWide(), isUltrawide = false, priorFx960 = 665.0)
        assertEquals(CalibrationQuality.Grade.GOOD, a.grade)
        assertTrue(a.reasons.isEmpty())
    }

    @Test
    fun `flat board focal blowup scores POOR even with tiny RMS`() {
        val blown = goodWide(rmsPx = 0.22, fx = 810.0, fy = 810.0)
        val a = CalibrationQuality.assessIntrinsics(blown, isUltrawide = false, priorFx960 = 670.0)
        assertEquals(CalibrationQuality.Grade.POOR, a.grade)
        assertTrue("Expected lens prior reason, got ${a.reasons}", a.reasonsJoined.contains("prior"))
    }

    @Test
    fun `low corner coverage and high RMS degrade intrinsics accurately`() {
        val lowCov = CalibrationQuality.assessIntrinsics(goodWide(coveragePct = 28.0))
        assertEquals(CalibrationQuality.Grade.POOR, lowCov.grade)
        assertTrue(lowCov.reasonsJoined.contains("coverage"))

        val medRms = CalibrationQuality.assessIntrinsics(goodWide(rmsPx = 0.65))
        assertEquals(CalibrationQuality.Grade.FAIR, medRms.grade)

        val badRms = CalibrationQuality.assessIntrinsics(goodWide(rmsPx = 1.25))
        assertEquals(CalibrationQuality.Grade.POOR, badRms.grade)
    }

    @Test
    fun `aspect ratio skew and principal point drift are flagged`() {
        val skewed = CalibrationQuality.assessIntrinsics(goodWide(fx = 670.0, fy = 695.0))
        assertEquals(CalibrationQuality.Grade.POOR, skewed.grade)
        assertTrue(skewed.reasonsJoined.contains("skew"))

        val offCenter = CalibrationQuality.assessIntrinsics(goodWide(cx = 520.0)) // +4.2% of 960
        assertEquals(CalibrationQuality.Grade.FAIR, offCenter.grade)
        assertTrue(offCenter.reasonsJoined.contains("center drift"))
    }

    @Test
    fun `non-monotonic radial distortion blowup is caught as POOR`() {
        val wildDist = goodWide(dist = doubleArrayOf(-0.45, 0.85, 0.0, 0.0, 0.0))
        val a = CalibrationQuality.assessIntrinsics(wildDist)
        assertEquals(CalibrationQuality.Grade.POOR, a.grade)
        assertTrue(a.reasons.isNotEmpty())
    }

    @Test
    fun `stereo grading checks RMS tilt baseline drift and stereo-IMU cross check`() {
        val good = CalibrationQuality.assessStereo(
            baselineMeters = 0.0149,
            relativeAngleDeg = 0.9,
            rmsPx = 0.34,
            factoryBaselineMeters = 0.0150,
            stereoRotCheckDeg = 0.31,
            uwAssessment = CalibrationQuality.assessIntrinsics(goodUw(), isUltrawide = true),
        )
        assertEquals(CalibrationQuality.Grade.GOOD, good.grade)

        val badBaseline = CalibrationQuality.assessStereo(
            baselineMeters = 0.0195,
            relativeAngleDeg = 1.1,
            rmsPx = 0.35,
            factoryBaselineMeters = 0.0150,
        )
        assertEquals(CalibrationQuality.Grade.POOR, badBaseline.grade)
        assertTrue(badBaseline.reasonsJoined.contains("baseline"))

        val badImuCross = CalibrationQuality.assessStereo(
            baselineMeters = 0.0150,
            relativeAngleDeg = 1.0,
            rmsPx = 0.35,
            stereoRotCheckDeg = 2.6,
        )
        assertEquals(CalibrationQuality.Grade.POOR, badImuCross.grade)
        assertTrue(badImuCross.reasonsJoined.contains("stereo-IMU"))
    }

    @Test
    fun `camImu grading catches noisy rotation and implausible lever arm`() {
        val goodCi = RigCalibrationWriter.CamImuResult(
            primaryCam = "uw",
            tWideImu = identityT(0.012, 0.008, 0.003),
            tUwImu = identityT(0.025, 0.008, 0.003),
            tdWideSec = 0.002,
            tdUwSec = 0.002,
            rotRmsDeg = 0.42,
            accelRmsMps = 0.09,
            rotPairs = 120,
            accelTriples = 90,
            stereoRotCheckDeg = 0.25,
            bg = doubleArrayOf(0.0, 0.0, 0.0),
            ba = doubleArrayOf(0.0, 0.0, 0.0),
        )
        assertEquals(CalibrationQuality.Grade.GOOD, CalibrationQuality.assessCamImu(goodCi, hasStereo = true).grade)

        val badCi = goodCi.copy(rotRmsDeg = 2.8, tUwImu = identityT(0.22, 0.0, 0.0))
        val a = CalibrationQuality.assessCamImu(badCi, hasStereo = true)
        assertEquals(CalibrationQuality.Grade.POOR, a.grade)
        assertTrue(a.reasonsJoined.contains("rot RMS"))
        assertTrue(a.reasonsJoined.contains("lever arm"))
    }

    @Test
    fun `saved JSON round-trip preserves coverage and grades accurately`() {
        val wideJson = JSONObject(
            RigCalibrationWriter.formatIntrinsicsJson(
                goodWide(rmsPx = 0.31, coveragePct = 66.0),
                lensRole = "wide",
                focusDiopters = 3.8,
            ),
        )
        val wideA = CalibrationQuality.assessIntrinsicsJson(wideJson, isUltrawide = false)
        assertNotNull(wideA)
        assertEquals(CalibrationQuality.Grade.GOOD, wideA!!.grade)

        val stereo = RigCalibrationWriter.StereoResult(
            tUwFromWide = identityT(-0.0149),
            tWideFromUw = identityT(0.0149),
            baselineMeters = 0.0149,
            relativeAngleDeg = 1.2,
            rmsPx = 0.40,
        )
        val stereoJson = JSONObject(
            RigCalibrationWriter.formatStereoExtrinsicsJson(stereo, pairKey = "0:5+2"),
        )
        val stereoA = CalibrationQuality.assessStereoJson(stereoJson)
        assertNotNull(stereoA)
        assertEquals(CalibrationQuality.Grade.GOOD, stereoA!!.grade)
    }

    @Test
    fun `focus curve grading returns null without empirical stops and grades multi-stop curves`() {
        val emptyModel = FocusIntrinsicsModel(refDiopters = 3.8)
        assertNull(CalibrationQuality.assessFocusCurve(emptyModel))

        val anchors = listOf(
            FocusIntrinsicsModel.Anchor(1.6, 668.0, 668.2, 480.0, 360.0, 960.0, 720.0, 0.30, "focus_curve"),
            FocusIntrinsicsModel.Anchor(3.5, 676.0, 676.3, 480.2, 360.1, 960.0, 720.0, 0.32, "focus_curve"),
            FocusIntrinsicsModel.Anchor(5.2, 683.0, 683.2, 480.5, 360.2, 960.0, 720.0, 0.35, "focus_curve"),
        )
        val curveModel = FocusIntrinsicsModel(refDiopters = 3.5, anchors = anchors)
        val a = CalibrationQuality.assessFocusCurve(curveModel)
        assertNotNull(a)
        assertEquals(CalibrationQuality.Grade.GOOD, a!!.grade)
    }

    @Test
    fun `step 2 stereo summary handles percent signs in quality reasons without crashing`() {
        val summary = FullRigCalibController.formatStep2Summary(
            prefix = "◐ [FAIR]",
            wideGrade = "FAIR",
            wideRmsPx = 0.59,
            uwGrade = "FAIR",
            uwRmsPx = 0.57,
            stereoGrade = "GOOD",
            stereoRmsPx = 0.74,
            baselineMm = 14.92,
            reasonTail = " · coverage 52% — fill more frame edges",
        )
        assertTrue(summary.contains("14.92mm"))
        assertTrue(summary.contains("coverage 52% — fill more frame edges"))
    }
}
