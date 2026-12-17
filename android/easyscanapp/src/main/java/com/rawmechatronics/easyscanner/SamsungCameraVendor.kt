package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.hardware.camera2.CaptureRequest
import android.util.Log
import android.util.Size
import java.lang.reflect.Constructor

/**
 * Samsung's Camera2 HAL accepts the standard manual exposure keys but ignores
 * them in third-party apps. The vendor camera path uses different keys; the
 * same strings work when the hidden CaptureRequest.Key constructor is reached
 * reflectively.
 *
 * These are nullable so a non-Samsung device, or a Samsung build that blocks
 * the hidden constructor, simply falls back to the standard keys.
 */
@SuppressLint("PrivateApi")
object SamsungCameraVendor {
    private const val TAG = "SamsungCameraVendor"

    private fun <T> key(name: String, type: Class<T>): CaptureRequest.Key<T>? = try {
        @Suppress("UNCHECKED_CAST")
        val ctor = CaptureRequest.Key::class.java
            .getDeclaredConstructor(String::class.java, Class::class.java) as Constructor<CaptureRequest.Key<*>>
        ctor.isAccessible = true
        @Suppress("UNCHECKED_CAST")
        ctor.newInstance(name, type) as CaptureRequest.Key<T>
    } catch (t: Throwable) {
        Log.w(TAG, "vendor key unavailable: $name", t)
        null
    }

    private val exposureTime = key("samsung.android.sensor.exposureTimeInternal", Long::class.javaObjectType)
    private val gain = key("samsung.android.sensor.gain", Int::class.javaObjectType)
    private val sensitivity = key("samsung.android.sensor.sensitivityInternal", Int::class.javaObjectType)
    private val targetPictureSize = key("samsung.android.scaler.targetPictureSize", Size::class.java)
    private val recordingMinFps = key("samsung.android.control.recordingMinFps", Int::class.javaObjectType)
    private val recordingMaxFps = key("samsung.android.control.recordingMaxFps", Int::class.javaObjectType)
    private val disableFpsLimits = key("org.quic.camera.manualExposure.disableFPSLimits", Byte::class.javaObjectType)
    private val previewFps = key("org.quic.camera2.streamBasedFPS.info.PreviewFPS", Int::class.javaObjectType)
    private val videoFps = key("org.quic.camera2.streamBasedFPS.info.VideoFPS", Int::class.javaObjectType)
    private val enableMfnr = key("org.codeaurora.qcamera3.sessionParameters.enableMFNR", Int::class.javaObjectType)
    private val enableMctfRef = key("org.codeaurora.qcamera3.sessionParameters.enableMCTFwithReferenceFrame", Byte::class.javaObjectType)
    private val enableAutoHdr = key("org.codeaurora.qcamera3.sessionParameters.EnableAutoHDR", Int::class.javaObjectType)
    private val enableMfHdr = key("org.codeaurora.qcamera3.sessionParameters.EnableMFHDR", Int::class.javaObjectType)
    private val enableVsr = key("org.codeaurora.qcamera3.sessionParameters.EnableVSR", Int::class.javaObjectType)

    @Volatile private var exposureTimeUnsupported = false
    @Volatile private var gainUnsupported = false
    @Volatile private var sensitivityUnsupported = false
    @Volatile private var targetPictureSizeUnsupported = false
    @Volatile private var recordingMinFpsUnsupported = false
    @Volatile private var recordingMaxFpsUnsupported = false
    @Volatile private var disableFpsLimitsUnsupported = false
    @Volatile private var previewFpsUnsupported = false
    @Volatile private var videoFpsUnsupported = false
    @Volatile private var enableMfnrUnsupported = false
    @Volatile private var enableMctfRefUnsupported = false
    @Volatile private var enableAutoHdrUnsupported = false
    @Volatile private var enableMfHdrUnsupported = false
    @Volatile private var enableVsrUnsupported = false

    val available: Boolean
        get() = exposureTime != null && gain != null && sensitivity != null

    private fun <T> safeSet(
        builder: CaptureRequest.Builder,
        key: CaptureRequest.Key<T>?,
        value: T,
        unsupported: Boolean,
        markUnsupported: () -> Unit,
    ) {
        if (key == null || unsupported) return
        try {
            builder.set(key, value)
        } catch (_: IllegalArgumentException) {
            markUnsupported()
            Log.i(TAG, "HAL does not advertise vendor key ${key.name}; skipping")
        }
    }

    /** Apply the vendor manual exposure beside the standard keys. */
    fun applyExposure(builder: CaptureRequest.Builder, exposureNs: Long, iso: Int) {
        safeSet(builder, exposureTime, exposureNs, exposureTimeUnsupported) { exposureTimeUnsupported = true }
        safeSet(builder, gain, iso, gainUnsupported) { gainUnsupported = true }
        safeSet(builder, sensitivity, iso, sensitivityUnsupported) { sensitivityUnsupported = true }
    }

    /**
     * Apply the vendor manual exposure specifically to [physicalCameraId] inside a Logical
     * Multi-Camera request so Wide's dark laser exposure does not clobber UW's independent
     * exposure. Returns true if at least one vendor key was accepted by the HAL.
     */
    fun applyExposurePhysical(
        builder: CaptureRequest.Builder,
        exposureNs: Long,
        iso: Int,
        physicalCameraId: String,
    ): Boolean {
        if (android.os.Build.VERSION.SDK_INT < android.os.Build.VERSION_CODES.P) return false
        var anyAccepted = false
        fun <T> setPhys(key: CaptureRequest.Key<T>?, value: T, unsupported: Boolean) {
            if (key == null || unsupported) return
            try {
                builder.setPhysicalCameraKey(key, value, physicalCameraId)
                anyAccepted = true
            } catch (_: Throwable) {
                // Physical sub-camera doesn't advertise this vendor key; caller falls back cleanly.
            }
        }
        setPhys(exposureTime, exposureNs, exposureTimeUnsupported)
        setPhys(gain, iso, gainUnsupported)
        setPhys(sensitivity, iso, sensitivityUnsupported)
        return anyAccepted
    }

    /** Tell the HAL the exact JPEG size for a still request. */
    fun applyTargetSize(builder: CaptureRequest.Builder, size: Size?) {
        if (size != null) {
            safeSet(builder, targetPictureSize, size, targetPictureSizeUnsupported) {
                targetPictureSizeUnsupported = true
            }
        }
    }

    /** Request 60 Hz sensor readout mode via Samsung session keys & QCOM manual-exposure FPS unlock. */
    fun applyHighFps(builder: CaptureRequest.Builder, targetFps: Int) {
        if (targetFps <= 30) return
        safeSet(builder, recordingMinFps, targetFps, recordingMinFpsUnsupported) {
            recordingMinFpsUnsupported = true
        }
        safeSet(builder, recordingMaxFps, targetFps, recordingMaxFpsUnsupported) {
            recordingMaxFpsUnsupported = true
        }
        safeSet(builder, disableFpsLimits, 1.toByte(), disableFpsLimitsUnsupported) {
            disableFpsLimitsUnsupported = true
        }
        safeSet(builder, previewFps, targetFps, previewFpsUnsupported) {
            previewFpsUnsupported = true
        }
        safeSet(builder, videoFps, targetFps, videoFpsUnsupported) {
            videoFpsUnsupported = true
        }
    }

    /** Disable multi-frame ISP features (MFNR/MCTF/AutoHDR/VSR) to minimize dual-camera 60 Hz pipeline latency. */
    fun applyLowLatency(builder: CaptureRequest.Builder) {
        safeSet(builder, enableMfnr, 0, enableMfnrUnsupported) { enableMfnrUnsupported = true }
        safeSet(builder, enableMctfRef, 0.toByte(), enableMctfRefUnsupported) { enableMctfRefUnsupported = true }
        safeSet(builder, enableAutoHdr, 0, enableAutoHdrUnsupported) { enableAutoHdrUnsupported = true }
        safeSet(builder, enableMfHdr, 0, enableMfHdrUnsupported) { enableMfHdrUnsupported = true }
        safeSet(builder, enableVsr, 0, enableVsrUnsupported) { enableVsrUnsupported = true }
    }
}