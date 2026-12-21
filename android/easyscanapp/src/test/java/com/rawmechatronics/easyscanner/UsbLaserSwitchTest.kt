package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UsbLaserSwitchTest {

    @Test
    fun identifySupportedArduinoSerialChips() {
        assertEquals(UsbLaserSwitch.ChipType.CH340, UsbLaserSwitch.identifyChip(0x1A86, 0x7523))
        assertEquals(UsbLaserSwitch.ChipType.FTDI, UsbLaserSwitch.identifyChip(0x0403, 0x6001))
        assertEquals(UsbLaserSwitch.ChipType.CP210X, UsbLaserSwitch.identifyChip(0x10C4, 0xEA60))
        assertEquals(UsbLaserSwitch.ChipType.CDC_ACM, UsbLaserSwitch.identifyChip(0x2341, 0x0043))
        assertEquals(UsbLaserSwitch.ChipType.CDC_ACM, UsbLaserSwitch.identifyChip(0x1234, 0x5678, hasCdcCommIface = true))
        assertNull(UsbLaserSwitch.identifyChip(0x04E8, 0x6860, hasCdcCommIface = false))
    }

    @Test
    fun ch340Baud9600MatchesLinuxCh341Driver() {
        val (factorReg, offsetReg) = UsbLaserSwitch.computeCh340BaudRegs(9600)
        assertEquals(0xB282, factorReg)
        assertEquals(0x0008, offsetReg)
    }

    @Test
    fun parseReplyHandlesRawAndFtdiModemHeader() {
        assertEquals('1', UsbLaserSwitch.parseReplyByte(byteArrayOf('1'.code.toByte()), 1, isFtdi = false))
        assertEquals('0', UsbLaserSwitch.parseReplyByte(byteArrayOf('\r'.code.toByte(), '0'.code.toByte()), 2, isFtdi = false))
        // FTDI prefixes 2 modem status bytes — byte 0 = '1' inside header must be ignored
        assertNull(UsbLaserSwitch.parseReplyByte(byteArrayOf('1'.code.toByte(), 0x60), 2, isFtdi = true))
        assertEquals('1', UsbLaserSwitch.parseReplyByte(byteArrayOf(0x01, 0x60, '1'.code.toByte()), 3, isFtdi = true))
        assertNull(UsbLaserSwitch.parseReplyByte(byteArrayOf(0x00, 0x00), 2, isFtdi = false))
    }

    @Test
    fun autoPauseLaserSearchOnlyWhenToggleOnAndAttachedSwitchNotOn() {
        // Toggle OFF never pauses laser search regardless of switch state.
        for (st in listOf(null) + UsbLaserSwitch.State.values().toList()) {
            assertFalse(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = false, state = st))
        }
        // Toggle ON: unplugged (null / DISCONNECTED) preserves normal laser detection.
        assertFalse(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = true, state = null))
        assertFalse(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = true, state = UsbLaserSwitch.State.DISCONNECTED))
        // Toggle ON: attached and ON resumes laser search.
        assertFalse(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = true, state = UsbLaserSwitch.State.ON))
        // Toggle ON: attached and OFF / CONNECTING / NEEDS_PERMISSION pauses laser search.
        assertTrue(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = true, state = UsbLaserSwitch.State.OFF))
        assertTrue(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = true, state = UsbLaserSwitch.State.CONNECTING))
        assertTrue(UsbLaserSwitch.shouldAutoPauseLaserSearch(autoPauseEnabled = true, state = UsbLaserSwitch.State.NEEDS_PERMISSION))
    }

    @Test
    fun softwareLaserDisabledAlwaysSuppressesDetectionEvenWhenUsbUnplugged() {
        for (autoPause in listOf(false, true)) {
            for (st in listOf(null) + UsbLaserSwitch.State.values().toList()) {
                assertTrue(
                    "laserEnabled=false must suppress laser search for autoPause=$autoPause state=$st",
                    UsbLaserSwitch.shouldSuppressLaserDetection(
                        laserEnabled = false,
                        autoPauseUsbSearch = autoPause,
                        usbState = st,
                    ),
                )
            }
        }
        // Software ON + unplugged -> laser search active (not suppressed).
        assertFalse(
            UsbLaserSwitch.shouldSuppressLaserDetection(
                laserEnabled = true,
                autoPauseUsbSearch = true,
                usbState = null,
            ),
        )
        assertFalse(
            UsbLaserSwitch.shouldSuppressLaserDetection(
                laserEnabled = true,
                autoPauseUsbSearch = true,
                usbState = UsbLaserSwitch.State.DISCONNECTED,
            ),
        )
        // Software ON + attached USB switch OFF + auto-pause ON -> suppressed.
        assertTrue(
            UsbLaserSwitch.shouldSuppressLaserDetection(
                laserEnabled = true,
                autoPauseUsbSearch = true,
                usbState = UsbLaserSwitch.State.OFF,
            ),
        )
        // Software ON + attached USB switch ON -> active (not suppressed).
        assertFalse(
            UsbLaserSwitch.shouldSuppressLaserDetection(
                laserEnabled = true,
                autoPauseUsbSearch = true,
                usbState = UsbLaserSwitch.State.ON,
            ),
        )
    }
}
