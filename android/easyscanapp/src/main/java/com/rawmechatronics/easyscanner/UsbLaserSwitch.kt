package com.rawmechatronics.easyscanner

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import android.os.Build
import android.util.Log
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Zero-dependency Android USB-OTG serial controller for an Arduino Nano laser ON/OFF switch.
 *
 * Supports CH340/CH341 (`1a86:7523`, etc.), FTDI (`0403:*`), CP210x (`10c4:*`), and standard
 * CDC-ACM Arduinos at `9600 8N1` using the 1-byte protocol:
 *  - TX `'1'` -> RX `'1'` (laser ON)
 *  - TX `'0'` -> RX `'0'` (laser OFF)
 *  - TX `'?'` -> RX `'1'` or `'0'` (query current state)
 *
 * Keeps the USB connection open across toggles (`< 5 ms` switch latency, no repeated Nano resets),
 * handles initial Nano bootloader startup gracefully, and forces the laser OFF on pause/destroy.
 */
class UsbLaserSwitch(
    private val context: Context,
    private val onStateChanged: (State, String) -> Unit,
) {
    enum class State {
        DISCONNECTED,
        NEEDS_PERMISSION,
        CONNECTING,
        OFF,
        ON,
    }

    enum class ChipType {
        CH340,
        FTDI,
        CP210X,
        CDC_ACM,
    }

    private val usbManager: UsbManager? =
        context.getSystemService(Context.USB_SERVICE) as? UsbManager
    private val io = Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLaserPrime("usb-laser-io", 4)
                }
            }
            r.run()
        }, "usb-laser-io").apply { isDaemon = true }
    }
    private val closed = AtomicBoolean(false)
    private var receiverRegistered = false

    private val stateLock = Any()
    @Volatile private var state: State = State.DISCONNECTED
    @Volatile private var detail: String = ""
    @Volatile private var pendingDesiredOn: Boolean? = null
    @Volatile private var activeDevice: UsbDevice? = null
    private var activeChip: ChipType? = null
    private var activeConn: UsbDeviceConnection? = null
    private var activeIfaces: List<UsbInterface> = emptyList()
    private var epOut: UsbEndpoint? = null
    private var epIn: UsbEndpoint? = null
    private var permissionRequestedForDeviceId: Int = -1

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context?, intent: Intent?) {
            if (closed.get() || intent == null) return
            when (intent.action) {
                ACTION_USB_PERMISSION -> {
                    val dev = extractUsbDevice(intent)
                    val granted = intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)
                    Log.i(TAG, "USB laser permission result: granted=$granted dev=${dev?.deviceName}")
                    if (granted && dev != null) {
                        io.execute { connectDeviceLocked(dev) }
                    } else {
                        permissionRequestedForDeviceId = -1
                        pendingDesiredOn = null
                        updateState(State.NEEDS_PERMISSION, "USB permission denied — tap to retry")
                    }
                }
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> {
                    val dev = extractUsbDevice(intent)
                    if (dev != null && identifyChip(dev) != null) {
                        Log.i(TAG, "USB laser controller attached: ${deviceTag(dev)}")
                        permissionRequestedForDeviceId = -1
                        refreshDevices(autoPromptPermission = true)
                    }
                }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> {
                    val dev = extractUsbDevice(intent)
                    io.execute {
                        synchronized(stateLock) {
                            if (dev == null || activeDevice?.deviceId == dev.deviceId) {
                                Log.i(TAG, "USB laser controller detached")
                                closeConnectionLocked(sendOffFirst = false)
                                permissionRequestedForDeviceId = -1
                                pendingDesiredOn = null
                                updateState(State.DISCONNECTED, "")
                            }
                        }
                    }
                }
            }
        }
    }

    val currentState: State get() = state
    val isLaserOn: Boolean get() = state == State.ON
    val isAttached: Boolean get() = state != State.DISCONNECTED

    /** True when a supported USB-serial Arduino laser controller is currently enumerated on USB-OTG. */
    fun hasSupportedUsbDevice(): Boolean {
        if (closed.get()) return false
        val mgr = usbManager ?: return false
        return runCatching {
            mgr.deviceList.values.any { identifyChip(it) != null }
        }.getOrDefault(false)
    }

    fun register() {
        if (closed.get() || receiverRegistered) return
        val filter = IntentFilter().apply {
            addAction(ACTION_USB_PERMISSION)
            addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
            addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
        }
        if (Build.VERSION.SDK_INT >= 33) {
            context.registerReceiver(usbReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            context.registerReceiver(usbReceiver, filter)
        }
        receiverRegistered = true
        refreshDevices(autoPromptPermission = true)
    }

    /** Scans connected USB devices (safe to call in `onResume()`). */
    fun refreshDevices(autoPromptPermission: Boolean = false) {
        if (closed.get()) return
        val mgr = usbManager ?: return
        io.execute {
            synchronized(stateLock) {
                // If already connected & device still present, keep the open handle intact.
                val cur = activeDevice
                if (cur != null && activeConn != null &&
                    mgr.deviceList.values.any { it.deviceId == cur.deviceId }
                ) {
                    return@execute
                }
                if (activeConn != null) {
                    closeConnectionLocked(sendOffFirst = false)
                }
                val match = mgr.deviceList.values.firstOrNull { identifyChip(it) != null }
                if (match == null) {
                    permissionRequestedForDeviceId = -1
                    pendingDesiredOn = null
                    updateState(State.DISCONNECTED, "")
                    return@execute
                }
                if (mgr.hasPermission(match)) {
                    connectDeviceLocked(match)
                } else {
                    activeDevice = match
                    updateState(State.NEEDS_PERMISSION, deviceTag(match))
                    if (autoPromptPermission && permissionRequestedForDeviceId != match.deviceId) {
                        permissionRequestedForDeviceId = match.deviceId
                        requestPermissionInternal(mgr, match)
                    }
                }
            }
        }
    }

    /** User tap handler: requests permission if needed, or flips ON <-> OFF. */
    fun toggle() {
        if (closed.get()) return
        val mgr = usbManager ?: return
        io.execute {
            synchronized(stateLock) {
                when (state) {
                    State.DISCONNECTED -> {
                        val match = mgr.deviceList.values.firstOrNull { identifyChip(it) != null }
                        if (match == null) {
                            updateState(State.DISCONNECTED, "No USB Arduino detected")
                            return@execute
                        }
                        if (mgr.hasPermission(match)) {
                            pendingDesiredOn = true
                            connectDeviceLocked(match)
                        } else {
                            activeDevice = match
                            pendingDesiredOn = true
                            permissionRequestedForDeviceId = match.deviceId
                            updateState(State.NEEDS_PERMISSION, deviceTag(match))
                            requestPermissionInternal(mgr, match)
                        }
                    }
                    State.NEEDS_PERMISSION -> {
                        val dev = activeDevice
                            ?: mgr.deviceList.values.firstOrNull { identifyChip(it) != null }
                        if (dev == null) {
                            updateState(State.DISCONNECTED, "")
                            return@execute
                        }
                        if (mgr.hasPermission(dev)) {
                            pendingDesiredOn = true
                            connectDeviceLocked(dev)
                        } else {
                            pendingDesiredOn = true
                            permissionRequestedForDeviceId = dev.deviceId
                            requestPermissionInternal(mgr, dev)
                        }
                    }
                    State.CONNECTING -> {
                        pendingDesiredOn = !(pendingDesiredOn ?: false)
                    }
                    State.OFF -> sendToggleLocked(true)
                    State.ON -> sendToggleLocked(false)
                }
            }
        }
    }

    /** Explicitly turns the laser OFF if currently ON (e.g. on `onPause()`). */
    fun ensureOff() {
        if (closed.get()) return
        io.execute {
            synchronized(stateLock) {
                pendingDesiredOn = null
                if (activeConn != null && (state == State.ON || state == State.CONNECTING)) {
                    sendToggleLocked(false)
                }
            }
        }
    }

    /** Safe teardown on `onDestroy()`: turns laser OFF, closes USB handle, unregisters receiver. */
    fun release() {
        if (!closed.compareAndSet(false, true)) return
        if (receiverRegistered) {
            runCatching { context.unregisterReceiver(usbReceiver) }
            receiverRegistered = false
        }
        val fut = io.submit {
            synchronized(stateLock) {
                closeConnectionLocked(sendOffFirst = true)
                updateState(State.DISCONNECTED, "")
            }
        }
        runCatching { fut.get(400L, java.util.concurrent.TimeUnit.MILLISECONDS) }
        io.shutdownNow()
    }

    private fun requestPermissionInternal(mgr: UsbManager, dev: UsbDevice) {
        val intent = Intent(ACTION_USB_PERMISSION).setPackage(context.packageName)
        val flags = if (Build.VERSION.SDK_INT >= 31) {
            PendingIntent.FLAG_MUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        } else {
            PendingIntent.FLAG_UPDATE_CURRENT
        }
        val pi = PendingIntent.getBroadcast(context, 0, intent, flags)
        runCatching { mgr.requestPermission(dev, pi) }
            .onFailure { Log.w(TAG, "USB requestPermission failed", it) }
    }

    private fun connectDeviceLocked(dev: UsbDevice) {
        val mgr = usbManager ?: return
        val chip = identifyChip(dev) ?: return
        closeConnectionLocked(sendOffFirst = false)
        activeDevice = dev
        activeChip = chip
        updateState(State.CONNECTING, deviceTag(dev))

        val conn = mgr.openDevice(dev)
        if (conn == null) {
            Log.w(TAG, "openDevice returned null for ${deviceTag(dev)}")
            updateState(State.NEEDS_PERMISSION, "Open failed — tap to retry")
            return
        }

        val claimed = mutableListOf<UsbInterface>()
        var foundOut: UsbEndpoint? = null
        var foundIn: UsbEndpoint? = null
        var controlIfaceIdx = 0

        for (i in 0 until dev.interfaceCount) {
            val iface = dev.getInterface(i)
            var iOut: UsbEndpoint? = null
            var iIn: UsbEndpoint? = null
            for (e in 0 until iface.endpointCount) {
                val ep = iface.getEndpoint(e)
                if (ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK) {
                    if (ep.direction == UsbConstants.USB_DIR_OUT && iOut == null) iOut = ep
                    else if (ep.direction == UsbConstants.USB_DIR_IN && iIn == null) iIn = ep
                }
            }
            if (iface.interfaceClass == UsbConstants.USB_CLASS_COMM) {
                controlIfaceIdx = iface.id
                if (conn.claimInterface(iface, true)) claimed.add(iface)
            }
            if (iOut != null && iIn != null && foundOut == null) {
                if (conn.claimInterface(iface, true)) {
                    claimed.add(iface)
                    foundOut = iOut
                    foundIn = iIn
                }
            }
        }

        if (foundOut == null || foundIn == null) {
            Log.w(TAG, "No bulk IN/OUT endpoints found on ${deviceTag(dev)}")
            claimed.forEach { runCatching { conn.releaseInterface(it) } }
            runCatching { conn.close() }
            updateState(State.DISCONNECTED, "Unsupported USB endpoints")
            return
        }

        val configured = when (chip) {
            ChipType.CH340 -> configureCh340(conn, BAUD_RATE)
            ChipType.FTDI -> configureFtdi(conn)
            ChipType.CP210X -> configureCp210x(conn, BAUD_RATE)
            ChipType.CDC_ACM -> configureCdcAcm(conn, controlIfaceIdx, BAUD_RATE)
        }
        if (!configured) {
            Log.w(TAG, "Serial init failed for $chip (${deviceTag(dev)})")
            claimed.forEach { runCatching { conn.releaseInterface(it) } }
            runCatching { conn.close() }
            updateState(State.DISCONNECTED, "USB init failed")
            return
        }

        activeConn = conn
        activeIfaces = claimed
        epOut = foundOut
        epIn = foundIn

        // Handshake with Nano: poll '?' up to ~3.0 s so initial power-on bootloader finishes cleanly.
        drainRxLocked(conn, foundIn)
        var ack: Char? = null
        for (attempt in 0 until 16) {
            if (closed.get()) break
            ack = exchangeCharLocked(conn, foundOut, foundIn, chip, '?', timeoutMs = 180)
            if (ack == '0' || ack == '1') break
            try {
                Thread.sleep(150L)
            } catch (_: InterruptedException) {
                break
            }
        }

        if (ack != '0' && ack != '1') {
            Log.w(TAG, "Arduino Nano on ${deviceTag(dev)} did not reply to '?' (assuming OFF)")
            updateState(State.OFF, "${chip.name} ready")
        } else {
            val isOn = (ack == '1')
            Log.i(TAG, "USB laser Nano connected (${deviceTag(dev)}, $chip), state=${if (isOn) "ON" else "OFF"}")
            updateState(if (isOn) State.ON else State.OFF, chip.name)
        }

        val queued = pendingDesiredOn
        pendingDesiredOn = null
        if (queued != null && ((queued && state != State.ON) || (!queued && state != State.OFF))) {
            sendToggleLocked(queued)
        }
    }

    private fun sendToggleLocked(turnOn: Boolean) {
        val conn = activeConn
        val out = epOut
        val inp = epIn
        val chip = activeChip
        if (conn == null || out == null || inp == null || chip == null) {
            updateState(State.DISCONNECTED, "")
            return
        }
        val cmd = if (turnOn) '1' else '0'
        drainRxLocked(conn, inp)
        var ack = exchangeCharLocked(conn, out, inp, chip, cmd, timeoutMs = 260)
        if (ack != cmd) {
            // One fast retry in case the Nano was finishing a serial flush.
            ack = exchangeCharLocked(conn, out, inp, chip, cmd, timeoutMs = 300)
        }
        if (ack == '1' || ack == '0') {
            val onNow = (ack == '1')
            Log.i(TAG, "USB laser -> ${if (onNow) "ON" else "OFF"} (ack='$ack')")
            updateState(if (onNow) State.ON else State.OFF, chip.name)
        } else {
            // Verify device didn't physically detach.
            val dev = activeDevice
            val stillPresent = dev != null &&
                usbManager?.deviceList?.values?.any { it.deviceId == dev.deviceId } == true
            if (!stillPresent) {
                closeConnectionLocked(sendOffFirst = false)
                updateState(State.DISCONNECTED, "")
            } else {
                Log.w(TAG, "USB laser cmd '$cmd' got no ack (got=$ack)")
                // Still reflect commanded state if bulk write succeeded? Safer to query '?' next tap.
                updateState(if (turnOn) State.ON else State.OFF, "${chip.name} (no ack)")
            }
        }
    }

    private fun drainRxLocked(conn: UsbDeviceConnection, inp: UsbEndpoint) {
        val trash = ByteArray(64)
        for (i in 0 until 4) {
            val n = conn.bulkTransfer(inp, trash, trash.size, 15)
            if (n <= 0) break
        }
    }

    private fun exchangeCharLocked(
        conn: UsbDeviceConnection,
        out: UsbEndpoint,
        inp: UsbEndpoint,
        chip: ChipType,
        cmd: Char,
        timeoutMs: Int,
    ): Char? {
        val tx = byteArrayOf(cmd.code.toByte())
        val wrote = conn.bulkTransfer(out, tx, 1, timeoutMs)
        if (wrote < 1) return null
        val rx = ByteArray(64)
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (System.nanoTime() < deadline) {
            val remMs = ((deadline - System.nanoTime()) / 1_000_000L).toInt().coerceIn(20, timeoutMs)
            val n = conn.bulkTransfer(inp, rx, rx.size, remMs)
            if (n > 0) {
                val parsed = parseReplyByte(rx, n, isFtdi = (chip == ChipType.FTDI))
                if (parsed != null) return parsed
            }
        }
        return null
    }

    private fun closeConnectionLocked(sendOffFirst: Boolean) {
        val conn = activeConn
        val out = epOut
        if (conn != null) {
            if (sendOffFirst && out != null) {
                runCatching { conn.bulkTransfer(out, byteArrayOf('0'.code.toByte()), 1, 150) }
            }
            activeIfaces.forEach { runCatching { conn.releaseInterface(it) } }
            runCatching { conn.close() }
        }
        activeConn = null
        activeIfaces = emptyList()
        epOut = null
        epIn = null
        activeChip = null
    }

    private fun updateState(next: State, info: String) {
        val changed = (state != next || detail != info)
        state = next
        detail = info
        if (changed) {
            val st = when (next) {
                State.ON, State.OFF -> ScanFlightLog.State.OK
                State.NEEDS_PERMISSION -> ScanFlightLog.State.WARN
                State.CONNECTING -> ScanFlightLog.State.INIT
                State.DISCONNECTED -> ScanFlightLog.State.OFF
            }
            ScanFlightLog.setStatus("USB_LASER", st, "${next.name}${if (info.isNotBlank()) " ($info)" else ""}")
            onStateChanged(next, info)
        }
    }

    private fun configureCh340(conn: UsbDeviceConnection, baudRate: Int): Boolean {
        val outType = UsbConstants.USB_TYPE_VENDOR or UsbConstants.USB_DIR_OUT  // 0x40
        val inType = UsbConstants.USB_TYPE_VENDOR or UsbConstants.USB_DIR_IN    // 0xC0
        val ver = ByteArray(2)
        conn.controlTransfer(inType, 0x5F, 0x0000, 0x0000, ver, ver.size, CTRL_TIMEOUT_MS)
        if (conn.controlTransfer(outType, 0xA1, 0x0000, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        // LCR = 8N1, RX + TX enabled (0x00C3)
        if (conn.controlTransfer(outType, 0x9A, 0x2518, 0x00C3, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        val (factorReg, offsetReg) = computeCh340BaudRegs(baudRate)
        if (conn.controlTransfer(outType, 0x9A, 0x1312, factorReg, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        if (conn.controlTransfer(outType, 0x9A, 0x0F2C, offsetReg, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        // Flow control = NONE
        if (conn.controlTransfer(outType, 0x9A, 0x2727, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        // Modem control: DTR=inactive, RTS=inactive (~0 & 0xFF = 0xFF) so already-booted Nano isn't reset.
        if (conn.controlTransfer(outType, 0xA4, 0x00FF, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        return true
    }

    private fun configureFtdi(conn: UsbDeviceConnection): Boolean {
        val outType = UsbConstants.USB_TYPE_VENDOR or UsbConstants.USB_DIR_OUT
        if (conn.controlTransfer(outType, 0x00, 0x0000, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        // 9600 baud (3 MHz / 9600 = 312.5 -> value=0x4138)
        if (conn.controlTransfer(outType, 0x03, 0x4138, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        // 8N1
        if (conn.controlTransfer(outType, 0x04, 0x0008, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        // No flow control
        if (conn.controlTransfer(outType, 0x02, 0x0000, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        return true
    }

    private fun configureCp210x(conn: UsbDeviceConnection, baudRate: Int): Boolean {
        val outType = UsbConstants.USB_TYPE_VENDOR or UsbConstants.USB_DIR_OUT
        if (conn.controlTransfer(outType, 0x00, 0x0001, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        val baudLe = byteArrayOf(
            (baudRate and 0xFF).toByte(),
            ((baudRate ushr 8) and 0xFF).toByte(),
            ((baudRate ushr 16) and 0xFF).toByte(),
            ((baudRate ushr 24) and 0xFF).toByte(),
        )
        if (conn.controlTransfer(outType, 0x1E, 0x0000, 0x0000, baudLe, 4, CTRL_TIMEOUT_MS) < 0) return false
        // 8N1
        if (conn.controlTransfer(outType, 0x03, 0x0800, 0x0000, null, 0, CTRL_TIMEOUT_MS) < 0) return false
        return true
    }

    private fun configureCdcAcm(conn: UsbDeviceConnection, ifaceIdx: Int, baudRate: Int): Boolean {
        val reqType = UsbConstants.USB_TYPE_CLASS or 0x01 or UsbConstants.USB_DIR_OUT  // 0x21
        val coding = byteArrayOf(
            (baudRate and 0xFF).toByte(),
            ((baudRate ushr 8) and 0xFF).toByte(),
            ((baudRate ushr 16) and 0xFF).toByte(),
            ((baudRate ushr 24) and 0xFF).toByte(),
            0x00, // 1 stop bit
            0x00, // no parity
            0x08, // 8 data bits
        )
        if (conn.controlTransfer(reqType, 0x20, 0x0000, ifaceIdx, coding, coding.size, CTRL_TIMEOUT_MS) < 0) {
            return false
        }
        conn.controlTransfer(reqType, 0x22, 0x0003, ifaceIdx, null, 0, CTRL_TIMEOUT_MS)
        return true
    }

    private fun extractUsbDevice(intent: Intent): UsbDevice? {
        return if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
        }
    }

    private fun deviceTag(dev: UsbDevice): String =
        String.format("%04x:%04x", dev.vendorId, dev.productId)

    companion object {
        private const val TAG = "UsbLaserSwitch"
        const val ACTION_USB_PERMISSION = "com.rawmechatronics.easyscanner.USB_LASER_PERMISSION"
        const val BAUD_RATE = 9600
        private const val CTRL_TIMEOUT_MS = 300

        /**
         * Identifies supported USB-to-serial bridges used on Arduino Nano / Mega boards.
         * Returns `null` for non-serial USB devices (e.g., audio, storage, hubs).
         */
        fun identifyChip(vendorId: Int, productId: Int, hasCdcCommIface: Boolean = false): ChipType? {
            return when (vendorId) {
                0x1A86 -> when (productId) {
                    0x7523, 0x5523, 0x7522, 0x55D4 -> ChipType.CH340
                    else -> null
                }
                0x0403 -> when (productId) {
                    0x6001, 0x6010, 0x6011, 0x6014, 0x6015 -> ChipType.FTDI
                    else -> null
                }
                0x10C4 -> when (productId) {
                    0xEA60, 0xEA70, 0xEA71 -> ChipType.CP210X
                    else -> null
                }
                0x2341, 0x2A03, 0x1B4F, 0x239A -> ChipType.CDC_ACM
                else -> if (hasCdcCommIface) ChipType.CDC_ACM else null
            }
        }

        fun identifyChip(dev: UsbDevice): ChipType? {
            var hasComm = false
            for (i in 0 until dev.interfaceCount) {
                if (dev.getInterface(i).interfaceClass == UsbConstants.USB_CLASS_COMM) {
                    hasComm = true
                    break
                }
            }
            return identifyChip(dev.vendorId, dev.productId, hasComm)
        }

        /**
         * Exact CH340/CH341 baud divisor registers `(reg_0x1312, reg_0x0F2C)` matching Linux `ch341.c`.
         * For `9600` baud: `factorReg = 0xB282` (`48 MHz / 64 / 78 = 9615.4 Hz`, 0.16% err), `offsetReg = 0x0008`.
         */
        fun computeCh340BaudRegs(baudRate: Int): Pair<Int, Int> {
            val baud = baudRate.coerceIn(300, 2_000_000).toLong()
            var factor = 1_532_620_800L / baud
            var divisor = 3
            while (factor > 0xFFF0L && divisor > 0) {
                factor = factor ushr 3
                divisor--
            }
            val raw = (0x10000L - factor).toInt()
            val factorReg = (raw and 0xFF00) or (divisor and 0x03) or 0x80
            val offsetReg = if (baudRate == 9600) 0x0008 else (raw and 0x00FF)
            return factorReg to offsetReg
        }

        /** Extracts `'0'` or `'1'` reply byte from a raw USB bulk-IN buffer (stripping 2-byte FTDI status header). */
        fun parseReplyByte(buf: ByteArray, len: Int, isFtdi: Boolean): Char? {
            val start = if (isFtdi) 2 else 0
            val end = len.coerceAtMost(buf.size)
            for (i in start until end) {
                val c = (buf[i].toInt() and 0xFF).toChar()
                if (c == '0' || c == '1') return c
            }
            return null
        }

        /**
         * Returns `true` when laser stripe searching should be automatically paused because the
         * USB laser switch is physically connected (`!= DISCONNECTED`) and currently not `ON`.
         * When unplugged (`DISCONNECTED`), normal `laser_enabled` behaviour is preserved so the
         * user is never trapped with laser search disabled behind a hidden USB switch button.
         */
        fun shouldAutoPauseLaserSearch(autoPauseEnabled: Boolean, state: State?): Boolean =
            autoPauseEnabled && state != null && state != State.DISCONNECTED && state != State.ON

        /**
         * Unified laser-off guard: suppresses live GPU/CPU laser stripe extraction whenever either
         * the software `laser_enabled` switch is OFF (including when no USB switch is plugged in)
         * or an attached USB laser switch is currently not `ON` with auto-pause enabled.
         */
        fun shouldSuppressLaserDetection(
            laserEnabled: Boolean,
            autoPauseUsbSearch: Boolean,
            usbState: State?,
        ): Boolean = !laserEnabled || shouldAutoPauseLaserSearch(autoPauseUsbSearch, usbState)
    }
}
