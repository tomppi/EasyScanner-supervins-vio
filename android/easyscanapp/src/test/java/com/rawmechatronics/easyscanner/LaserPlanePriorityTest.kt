package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ActivePlaneSource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LaserPlanePriorityTest {

    @Test
    fun validBoardPlaneAlwaysWinsOverStereoAutoPlane() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = true,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.BOARD_CALIB, d.source)
        assertTrue(d.useBoardPlane)
        assertFalse(d.shouldInjectAutoPlane)
        assertFalse(d.boardStaleFallback)
    }

    @Test
    fun explicitStereoDirectOverridesBoardPlane() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = true,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = true,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.AUTO_PLANE, d.source)
        assertFalse(d.useBoardPlane)
        assertTrue(d.shouldInjectAutoPlane)
        assertFalse(d.boardStaleFallback)
    }

    @Test
    fun staleBoardPlaneReportsExplicitStaleFallback() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = false,
            enginePlaneStale = true,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.AUTO_PLANE, d.source)
        assertFalse(d.useBoardPlane)
        assertTrue(d.shouldInjectAutoPlane)
        assertTrue(d.boardStaleFallback)
    }

    @Test
    fun staleBoardPlaneWithoutAutoPlaneStillFlagsStaleFallback() {
        val d = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = false,
            enginePlaneStale = true,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.NONE, d.source)
        assertFalse(d.useBoardPlane)
        assertTrue(d.shouldInjectAutoPlane)
        assertTrue(d.boardStaleFallback)
    }

    @Test
    fun uncalibratedStereoUsesAutoPlaneWhenLocked() {
        val locked = FrameProcessor.selectActivePlane(
            hasCalibFile = false,
            enginePlaneOk = false,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = true,
        )
        assertEquals(ActivePlaneSource.AUTO_PLANE, locked.source)
        assertFalse(locked.useBoardPlane)
        assertTrue(locked.shouldInjectAutoPlane)
        assertFalse(locked.boardStaleFallback)

        val unlocked = FrameProcessor.selectActivePlane(
            hasCalibFile = false,
            enginePlaneOk = false,
            enginePlaneStale = false,
            stereoLaserEnabled = true,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.NONE, unlocked.source)
        assertFalse(unlocked.useBoardPlane)
        assertTrue(unlocked.shouldInjectAutoPlane)
        assertFalse(unlocked.boardStaleFallback)
    }

    @Test
    fun singleCameraModeUsesBoardPlaneWhenValid() {
        val ok = FrameProcessor.selectActivePlane(
            hasCalibFile = true,
            enginePlaneOk = true,
            enginePlaneStale = false,
            stereoLaserEnabled = false,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.BOARD_CALIB, ok.source)
        assertTrue(ok.useBoardPlane)
        assertFalse(ok.shouldInjectAutoPlane)
        assertFalse(ok.boardStaleFallback)

        val none = FrameProcessor.selectActivePlane(
            hasCalibFile = false,
            enginePlaneOk = false,
            enginePlaneStale = false,
            stereoLaserEnabled = false,
            stereoLaserDirect = false,
            hasAutoPlane = false,
        )
        assertEquals(ActivePlaneSource.NONE, none.source)
        assertFalse(none.useBoardPlane)
        assertFalse(none.shouldInjectAutoPlane)
        assertFalse(none.boardStaleFallback)
    }
}
