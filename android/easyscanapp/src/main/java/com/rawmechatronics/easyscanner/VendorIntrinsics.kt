package com.rawmechatronics.easyscanner

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/**
 * Seeds the engine's camera model from the camera's own factory calibration
 * (Camera2 LENS_INTRINSIC_CALIBRATION) so scanning does not depend on the
 * board camera-calibration step. The file is only written when no calibration
 * exists; a later board calibration (or deleting the file) replaces it.
 */
object VendorIntrinsics {
    fun ensure(ctx: Context, st: AppSettings) {
        val out = File(ctx.filesDir, "live_intrinsics.json")
        if (out.exists()) return
        val mgr = ctx.getSystemService(CameraManager::class.java) ?: return
        val id = st.cameraId.takeIf { it.isNotBlank() }
            ?: try { CameraInfo.backCameraIds(mgr).firstOrNull() } catch (_: Throwable) { null }
            ?: return
        val c = try { mgr.getCameraCharacteristics(id) } catch (_: Throwable) { return }
        val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return
        val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) ?: active
        val k = c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION) ?: return
        if (k.size < 4 || !k[0].isFinite() || !k[1].isFinite() || !k[2].isFinite() || !k[3].isFinite() ||
            k[0] <= 0f || k[1] <= 0f
        ) return
        val w = active.width()
        val h = active.height()
        if (w <= 0 || h <= 0) return
        val rawCx = k[2].toDouble() - (active.left - pre.left).toDouble()
        val rawCy = k[3].toDouble() - (active.top - pre.top).toDouble()
        val cx = if (kotlin.math.abs(rawCx - 0.5 * w) <= 0.08 * w) rawCx else 0.5 * w
        val cy = if (kotlin.math.abs(rawCy - 0.5 * h) <= 0.08 * h) rawCy else 0.5 * h
        val rawDist = c.get(CameraCharacteristics.LENS_DISTORTION)
        val dist = androidDistortionToOpenCv(rawDist)
        val (cw, ch) = RigCalibrationWriter.canonicalResolution(w, h)
        val scaled = VioRunner.scaleIntrinsicsForVio(
            k[0].toDouble(), k[1].toDouble(), cx, cy,
            w.toDouble(), h.toDouble(), cw.toDouble(), ch.toDouble(),
        )
        val json = JSONObject().apply {
            put("fx", scaled[0])
            put("fy", scaled[1])
            put("cx", scaled[2])
            put("cy", scaled[3])
            put("dist", JSONArray(dist.toList()))
            put("calibrated", false)
            put("source", "vendor")
            put("width", cw)
            put("height", ch)
            put("camera_id", id)
            put("rms_px", JSONObject.NULL)
        }
        try { out.writeText(json.toString(2)) } catch (_: Throwable) {}
    }

    /**
     * Converts Android Camera2 `LENS_DISTORTION` `[k1, k2, k3, p1, p2]` to OpenCV/Kalibr
     * Brown-Conrady order `[k1, k2, p1, p2, k3]`, guarding non-finite values.
     */
    internal fun androidDistortionToOpenCv(raw: FloatArray?): DoubleArray {
        if (raw == null || raw.size < 5) return DoubleArray(5)
        val out = doubleArrayOf(
            raw[0].toDouble(),
            raw[1].toDouble(),
            raw[3].toDouble(),
            raw[4].toDouble(),
            raw[2].toDouble(),
        )
        return if (out.all { it.isFinite() }) out else DoubleArray(5)
    }
}
