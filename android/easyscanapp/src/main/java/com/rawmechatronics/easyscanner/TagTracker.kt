package com.rawmechatronics.easyscanner

import android.util.Log
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Kotlin front-end for the native OpenCV `DICT_4X4_50` sub-pixel 3D tag constellation tracker
 * (`tag_tracker_jni.cpp` inside `libsupervins_jni.so`).
 *
 * Each detected tag supplies 4 sub-pixel corners and its exact projective center. Once >= 1 tag
 * establishes the metric world frame (using the physical [tagSizeMm], default 12.0 mm), additional
 * tags are automatically added and triangulated across camera viewpoints into a rigid 3D
 * constellation solved via `SOLVEPNP_SQPNP` + Levenberg-Marquardt refinement.
 */
class TagTracker(initialTagSizeMm: Double = TagSheetPdf.DEFAULT_TAG_SIZE_MM) {

    enum class Mode(val label: String, val prefValue: String, val nativeCode: Int) {
        OFF("VIO", "off", MODE_OFF),
        VIO_PLUS_TAGS("VIO+Tags", "vio_tags", MODE_VIO_PLUS_TAGS),
        TAGS_ONLY("Tags", "tags_only", MODE_TAGS_ONLY);

        companion object {
            fun fromPref(v: String?): Mode = when (v) {
                "vio_tags" -> VIO_PLUS_TAGS
                "tags_only" -> TAGS_ONLY
                else -> OFF
            }
        }
    }

    data class DetectedTag(
        val id: Int,
        /** 8 floats: `[c0x, c0y, c1x, c1y, c2x, c2y, c3x, c3y]` in analysis-frame pixels. */
        val corners: FloatArray,
        val centerX: Float,
        val centerY: Float,
        /** 0 = unmapped, 1 = provisional IPPE seed, 2 = multi-view triangulated landmark. */
        val mapState: Int,
    )

    data class Snapshot(
        val pose16: DoubleArray?,
        val tags: List<DetectedTag>,
        val visibleTags: Int,
        val visibleMappedTags: Int,
        val totalMappedTags: Int,
        val reprojRmsPx: Double,
        val detectMs: Double,
        val frameW: Int,
        val frameH: Int,
        /** 0 = none, 1 = tags_only, 2 = vio+tags locked, 3 = vio+tags bridging. */
        val poseSource: Int = 0,
        /** Camera pose transformed into the Wide camera frame (equals [pose16] when detected on Wide). */
        val widePose16: DoubleArray? = pose16,
        /** True when [tags] pixel coordinates come from the 120° Ultrawide fallback camera instead of Wide. */
        val isUltrawide: Boolean = false,
    ) {
        val poseValid: Boolean get() = (widePose16 ?: pose16) != null
        val isHybridLocked: Boolean get() = poseSource == POSE_SRC_HYBRID_LOCKED
        val isHybridBridging: Boolean get() = poseSource == POSE_SRC_HYBRID_BRIDGE
    }

    @Volatile var mode: Mode = Mode.OFF
    val enabled: Boolean get() = mode != Mode.OFF
    @Volatile var maskLaser: Boolean = true
    @Volatile var tagSizeMm: Double = initialTagSizeMm.coerceIn(4.0, 200.0)
        private set
    @Volatile var latest: Snapshot? = null
        private set

    private val lock = Any()
    private var handle: Long = 0L
    private val poseBuf = DoubleArray(16)
    private val detBuf = FloatArray(MAX_TAGS * DET_STRIDE)
    private val statsBuf = DoubleArray(7)
    private var directYScratch: ByteBuffer? = null
    private var lastWideTags: List<DetectedTag> = emptyList()
    private var lastWideTagsMs: Long = 0L

    fun setTagSizeMm(sizeMm: Double) {
        val clamped = sizeMm.coerceIn(4.0, 200.0)
        tagSizeMm = clamped
        synchronized(lock) {
            if (handle != 0L) {
                runCatching { NativeLib.nativeTagSetSize(handle, clamped) }
            }
        }
    }

    fun reset() {
        latest = null
        synchronized(lock) {
            lastWideTags = emptyList()
            lastWideTagsMs = 0L
            if (handle != 0L) {
                runCatching { NativeLib.nativeTagReset(handle) }
            }
        }
    }

    fun release() {
        latest = null
        synchronized(lock) {
            lastWideTags = emptyList()
            lastWideTagsMs = 0L
            directYScratch = null
            val h = handle
            handle = 0L
            if (h != 0L) {
                runCatching { NativeLib.nativeTagDestroy(h) }
            }
        }
    }

    fun publishLatest(snap: Snapshot) {
        latest = snap
    }

    /**
     * Sub-0.01 ms 60 Hz drift-apply fast path for odd frames between 30 Hz ArUco detections:
     * applies the current tag-constellation rigid drift correction (`T_corr = T_vio * T_drift`)
     * to the latest 60 Hz Wide VIO pose and carries forward recent Wide tag overlays cleanly.
     */
    fun applyVioDrift(
        vioWidePose16: DoubleArray,
        frameW: Int,
        frameH: Int,
    ): Snapshot? {
        if (mode != Mode.VIO_PLUS_TAGS || !NativeLib.hasSuperVins) return null
        val poseCopy: DoubleArray?
        val visTags: Int
        val visMapped: Int
        val totalMapped: Int
        val rms: Double
        val srcCode: Int
        val carryTags: List<DetectedTag>
        val carryUw: Boolean

        synchronized(lock) {
            if (handle == 0L) {
                handle = try {
                    NativeLib.nativeTagCreate(tagSizeMm)
                } catch (t: Throwable) {
                    Log.w(TAG, "nativeTagCreate failed", t)
                    return null
                }
            }
            if (handle == 0L) return null
            val ok = try {
                NativeLib.nativeTagApplyVioDrift(handle, vioWidePose16, poseBuf, statsBuf)
            } catch (t: Throwable) {
                Log.w(TAG, "nativeTagApplyVioDrift failed", t)
                return null
            }
            if (!ok) return null
            poseCopy = poseBuf.copyOf()
            visTags = statsBuf[1].toInt()
            visMapped = statsBuf[2].toInt()
            totalMapped = statsBuf[3].toInt()
            rms = statsBuf[4]
            srcCode = statsBuf[6].toInt()
            val nowMs = System.currentTimeMillis()
            val recentWide = lastWideTags.isNotEmpty() && (nowMs - lastWideTagsMs) <= 120L
            carryTags = if (recentWide) lastWideTags else emptyList()
            carryUw = !recentWide && (latest?.isUltrawide == true) && srcCode == POSE_SRC_HYBRID_LOCKED
        }

        val snap = Snapshot(
            pose16 = poseCopy,
            tags = carryTags,
            visibleTags = visTags,
            visibleMappedTags = visMapped,
            totalMappedTags = totalMapped,
            reprojRmsPx = rms,
            detectMs = 0.0,
            frameW = frameW,
            frameH = frameH,
            poseSource = srcCode,
            widePose16 = poseCopy,
            isUltrawide = carryUw,
        )
        latest = snap
        return snap
    }

    /**
     * Runs tag detection + constellation PnP (or Hybrid VIO + Tags SE(3) fusion when
     * [vioPose16] is non-null in [Mode.VIO_PLUS_TAGS]) on one camera Y-plane frame.
     * Non-direct [ByteBuffer] inputs (e.g. `ByteBuffer.wrap(uwBytes)`) are automatically
     * copied into a reusable direct buffer so JNI `GetDirectBufferAddress` never fails.
     * Called on [FrameProcessor]'s processing thread.
     */
    fun processFrame(
        yBuf: ByteBuffer,
        yStride: Int,
        width: Int,
        height: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        dist5: DoubleArray?,
        vioPose16: DoubleArray? = null,
        isUltrawide: Boolean = false,
        publishLatest: Boolean = true,
        omegaCam3: FloatArray? = null,
        velCam3: FloatArray? = null,
        readoutSec: Double = 0.0,
    ): Snapshot? {
        val curMode = mode
        if (curMode == Mode.OFF || !NativeLib.hasSuperVins) return null
        val feedVio = if (curMode == Mode.VIO_PLUS_TAGS) vioPose16 else null
        val validOmega = omegaCam3?.takeIf {
            it.size >= 3 && it[0].isFinite() && it[1].isFinite() && it[2].isFinite()
        }
        val validVel = velCam3?.takeIf {
            it.size >= 3 && it[0].isFinite() && it[1].isFinite() && it[2].isFinite()
        }
        val safeReadout = if (readoutSec.isFinite() && readoutSec > 0.0) readoutSec else 0.0
        val count: Int
        val poseCopy: DoubleArray?
        val tagsList: ArrayList<DetectedTag>
        val visMapped: Int
        val totalMapped: Int
        val rms: Double
        val ms: Double
        val srcCode: Int

        synchronized(lock) {
            val yDirect = ensureDirectBuffer(yBuf, directYScratch).also { directYScratch = it.second }.first
            if (handle == 0L) {
                handle = try {
                    NativeLib.nativeTagCreate(tagSizeMm)
                } catch (t: Throwable) {
                    Log.w(TAG, "nativeTagCreate failed", t)
                    return null
                }
            }
            if (handle == 0L) return null
            count = try {
                NativeLib.nativeTagProcessFrame(
                    handle, yDirect, yStride, width, height,
                    fx, fy, cx, cy, dist5,
                    curMode.nativeCode,
                    feedVio,
                    validOmega,
                    validVel,
                    safeReadout,
                    poseBuf, detBuf, statsBuf,
                )
            } catch (t: Throwable) {
                Log.w(TAG, "nativeTagProcessFrame failed", t)
                return null
            }
            val valid = statsBuf[0] > 0.5
            poseCopy = if (valid) poseBuf.copyOf() else null
            visMapped = statsBuf[2].toInt()
            totalMapped = statsBuf[3].toInt()
            rms = statsBuf[4]
            ms = statsBuf[5]
            srcCode = statsBuf[6].toInt()

            tagsList = ArrayList(count)
            for (i in 0 until count) {
                val base = i * DET_STRIDE
                val c = FloatArray(8)
                System.arraycopy(detBuf, base + 1, c, 0, 8)
                tagsList.add(
                    DetectedTag(
                        id = detBuf[base].toInt(),
                        corners = c,
                        centerX = detBuf[base + 9],
                        centerY = detBuf[base + 10],
                        mapState = detBuf[base + 11].toInt(),
                    )
                )
            }
            if (!isUltrawide) {
                lastWideTags = tagsList
                lastWideTagsMs = System.currentTimeMillis()
            } else if (tagsList.isNotEmpty()) {
                lastWideTags = emptyList()
            }
        }

        val snap = Snapshot(
            pose16 = poseCopy,
            tags = tagsList,
            visibleTags = count,
            visibleMappedTags = visMapped,
            totalMappedTags = totalMapped,
            reprojRmsPx = rms,
            detectMs = ms,
            frameW = width,
            frameH = height,
            poseSource = srcCode,
            widePose16 = if (isUltrawide) null else poseCopy,
            isUltrawide = isUltrawide,
        )
        if (publishLatest) latest = snap
        return snap
    }

    companion object {
        private const val TAG = "TagTracker"
        const val DET_STRIDE = 12
        const val MAX_TAGS = 64
        const val MODE_OFF = 0
        const val MODE_TAGS_ONLY = 1
        const val MODE_VIO_PLUS_TAGS = 2
        const val POSE_SRC_NONE = 0
        const val POSE_SRC_TAGS_ONLY = 1
        const val POSE_SRC_HYBRID_LOCKED = 2
        const val POSE_SRC_HYBRID_BRIDGE = 3
        const val HYBRID_GRAVITY_GATE_DEG = 3.5
        const val IPPE_SEED_MAX_AMB = 0.65
        const val IPPE_SEED_GRAVITY_GATE_DEG = 5.0

        internal fun wrapAngleRad(a: Double): Double {
            var x = a
            while (x > Math.PI) x -= 2.0 * Math.PI
            while (x < -Math.PI) x += 2.0 * Math.PI
            return x
        }

        /**
         * Angle (deg) between VIO world-up and Tag-PnP world-up expressed in camera frame.
         * Both 4x4 row-major poses are world -> camera (`R_WC^T`), so world `+Z` in camera frame is
         * column 2 `(p[2], p[6], p[10])`. Mirrors `gravityErrorDeg` in `tag_tracker_jni.cpp`.
         */
        internal fun gravityErrorDeg(poseVio16: DoubleArray, poseTag16: DoubleArray): Double {
            val vx = poseVio16[2]; val vy = poseVio16[6]; val vz = poseVio16[10]
            val tx = poseTag16[2]; val ty = poseTag16[6]; val tz = poseTag16[10]
            val nv = sqrt(vx * vx + vy * vy + vz * vz)
            val nt = sqrt(tx * tx + ty * ty + tz * tz)
            if (nv < 1e-9 || nt < 1e-9) return 180.0
            val c = ((vx * tx + vy * ty + vz * tz) / (nv * nt)).coerceIn(-1.0, 1.0)
            return acos(c) * (180.0 / Math.PI)
        }

        /**
         * Extracts gravity-preserving 4-DoF drift `[yawRad, dtX, dtY, dtZ, gravErrDeg]`
         * from `poseVio16` and `poseTag16` (world -> camera), preserving the exact camera center
         * `p_cam_tag = -R_tag^T * t_tag`. Mirrors `tag_tracker_jni.cpp`.
         */
        internal fun extractDrift4DoF(poseVio16: DoubleArray, poseTag16: DoubleArray): DoubleArray {
            val gravErrDeg = gravityErrorDeg(poseVio16, poseTag16)
            // dR = R_vio^T * R_tag
            fun rv(r: Int, c: Int) = poseVio16[r * 4 + c]
            fun rt(r: Int, c: Int) = poseTag16[r * 4 + c]
            var d00 = 0.0; var d01 = 0.0; var d10 = 0.0; var d11 = 0.0
            for (k in 0 until 3) {
                d00 += rv(k, 0) * rt(k, 0)
                d01 += rv(k, 0) * rt(k, 1)
                d10 += rv(k, 1) * rt(k, 0)
                d11 += rv(k, 1) * rt(k, 1)
            }
            val yaw = atan2(d10 - d01, d00 + d11)
            val pVioX = -(rv(0, 0) * poseVio16[3] + rv(1, 0) * poseVio16[7] + rv(2, 0) * poseVio16[11])
            val pVioY = -(rv(0, 1) * poseVio16[3] + rv(1, 1) * poseVio16[7] + rv(2, 1) * poseVio16[11])
            val pVioZ = -(rv(0, 2) * poseVio16[3] + rv(1, 2) * poseVio16[7] + rv(2, 2) * poseVio16[11])
            val pTagX = -(rt(0, 0) * poseTag16[3] + rt(1, 0) * poseTag16[7] + rt(2, 0) * poseTag16[11])
            val pTagY = -(rt(0, 1) * poseTag16[3] + rt(1, 1) * poseTag16[7] + rt(2, 1) * poseTag16[11])
            val pTagZ = -(rt(0, 2) * poseTag16[3] + rt(1, 2) * poseTag16[7] + rt(2, 2) * poseTag16[11])
            val cy = cos(yaw); val sy = sin(yaw)
            val dtX = pVioX - (cy * pTagX - sy * pTagY)
            val dtY = pVioY - (sy * pTagX + cy * pTagY)
            val dtZ = pVioZ - pTagZ
            return doubleArrayOf(yaw, dtX, dtY, dtZ, gravErrDeg)
        }

        /**
         * Camera-center-pivoted 4-DoF geodesic blend returning `[nextYaw, nextDtX, nextDtY, nextDtZ]`.
         * Interpolates camera center linearly from `p_cam_pred` to `p_cam_meas` with zero radial bulge
         * and preserves IMU gravity exactly. Mirrors `tag_tracker_jni.cpp`.
         */
        internal fun blendDrift4DoFPivoted(
            curYaw: Double,
            curDt3: DoubleArray,
            measYaw: Double,
            measDt3: DoubleArray,
            poseVio16: DoubleArray,
            alpha: Double,
        ): DoubleArray {
            val a = alpha.coerceIn(0.0, 1.0)
            fun rv(r: Int, c: Int) = poseVio16[r * 4 + c]
            val pVioX = -(rv(0, 0) * poseVio16[3] + rv(1, 0) * poseVio16[7] + rv(2, 0) * poseVio16[11])
            val pVioY = -(rv(0, 1) * poseVio16[3] + rv(1, 1) * poseVio16[7] + rv(2, 1) * poseVio16[11])
            val pVioZ = -(rv(0, 2) * poseVio16[3] + rv(1, 2) * poseVio16[7] + rv(2, 2) * poseVio16[11])

            // p_cam_pred = Rz(curYaw)^T * (p_cam_vio - curDt)
            val c0 = cos(curYaw); val s0 = sin(curYaw)
            val dx0 = pVioX - curDt3[0]; val dy0 = pVioY - curDt3[1]; val dz0 = pVioZ - curDt3[2]
            val predX = c0 * dx0 + s0 * dy0
            val predY = -s0 * dx0 + c0 * dy0
            val predZ = dz0

            // p_cam_meas = Rz(measYaw)^T * (p_cam_vio - measDt)
            val c1 = cos(measYaw); val s1 = sin(measYaw)
            val dx1 = pVioX - measDt3[0]; val dy1 = pVioY - measDt3[1]; val dz1 = pVioZ - measDt3[2]
            val measX = c1 * dx1 + s1 * dy1
            val measY = -s1 * dx1 + c1 * dy1
            val measZ = dz1

            val nextYaw = wrapAngleRad(curYaw + a * wrapAngleRad(measYaw - curYaw))
            val cn = cos(nextYaw); val sn = sin(nextYaw)
            val nextCamX = (1.0 - a) * predX + a * measX
            val nextCamY = (1.0 - a) * predY + a * measY
            val nextCamZ = (1.0 - a) * predZ + a * measZ

            val nextDtX = pVioX - (cn * nextCamX - sn * nextCamY)
            val nextDtY = pVioY - (sn * nextCamX + cn * nextCamY)
            val nextDtZ = pVioZ - nextCamZ
            return doubleArrayOf(nextYaw, nextDtX, nextDtY, nextDtZ)
        }

        /** Single-view IPPE seeding gate mirroring `tag_tracker_jni.cpp` (`RT-P2-04`). */
        internal fun shouldAcceptIppeSeed(
            ambiguityRatio: Double,
            hasVio: Boolean,
            gravAgreeDeg: Double,
        ): Boolean = ambiguityRatio < IPPE_SEED_MAX_AMB || (hasVio && gravAgreeDeg <= IPPE_SEED_GRAVITY_GATE_DEG)

        /**
         * Rolling-shutter corner unskew onto frame-midpoint camera frame `C(t_mid)` (pinhole mirror of
         * `tag_tracker_jni.cpp`): `dt = (v / height - 0.5) * readoutSec`,
         * `r_mid = exp([omegaCam * dt]_x) * r_tv + (velCam * dt) / depthM`.
         */
        internal fun unskewCornerPx(
            u: Double,
            v: Double,
            height: Int,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            omegaCam3: FloatArray?,
            velCam3: FloatArray?,
            readoutSec: Double,
            depthM: Double = 0.5,
        ): Pair<Double, Double> {
            if (height <= 0 || !readoutSec.isFinite() || readoutSec <= 1e-5 || readoutSec > 0.060 ||
                omegaCam3 == null || omegaCam3.size < 3
            ) {
                return u to v
            }
            var wx = omegaCam3[0].toDouble(); var wy = omegaCam3[1].toDouble(); var wz = omegaCam3[2].toDouble()
            if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) return u to v
            val wn = sqrt(wx * wx + wy * wy + wz * wz)
            if (wn > 6.0) { val s = 6.0 / wn; wx *= s; wy *= s; wz *= s }
            var vx = 0.0; var vy = 0.0; var vz = 0.0
            var hasVel = false
            if (velCam3 != null && velCam3.size >= 3 &&
                velCam3[0].isFinite() && velCam3[1].isFinite() && velCam3[2].isFinite()
            ) {
                vx = velCam3[0].toDouble(); vy = velCam3[1].toDouble(); vz = velCam3[2].toDouble()
                val vn = sqrt(vx * vx + vy * vy + vz * vz)
                if (vn > 2.5) { val s = 2.5 / vn; vx *= s; vy *= s; vz *= s }
                hasVel = vn > 1e-4 && depthM.isFinite() && depthM > 0.05
            }
            val dt = (v / height.toDouble() - 0.5) * readoutSec
            val rx = wx * dt; val ry = wy * dt; val rz = wz * dt
            val px = (u - cx) / fx; val py = (v - cy) / fy; val pz = 1.0
            val theta = sqrt(rx * rx + ry * ry + rz * rz)
            var mx: Double; var my: Double; var mz: Double
            if (theta > 1e-8) {
                val kx = rx / theta; val ky = ry / theta; val kz = rz / theta
                val s = sin(theta); val c = cos(theta); val c1 = 1.0 - c
                val kdp = kx * px + ky * py + kz * pz
                mx = px * c + (ky * pz - kz * py) * s + kx * kdp * c1
                my = py * c + (kz * px - kx * pz) * s + ky * kdp * c1
                mz = pz * c + (kx * py - ky * px) * s + kz * kdp * c1
            } else {
                mx = px + (ry * pz - rz * py)
                my = py + (rz * px - rx * pz)
                mz = pz + (rx * py - ry * px)
            }
            if (hasVel) {
                val invZ = 1.0 / depthM
                mx += vx * dt * invZ
                my += vy * dt * invZ
                mz += vz * dt * invZ
            }
            if (!mz.isFinite() || mz <= 0.1) return u to v
            return (fx * (mx / mz) + cx) to (fy * (my / mz) + cy)
        }

        /**
         * Returns a rewound direct [ByteBuffer] containing [src]'s bytes.
         * If [src] is already direct (e.g., Camera2 `Image.Plane.buffer`), returns a zero-copy
         * duplicate; otherwise copies into [scratch] (growing only if needed) so JNI
         * `GetDirectBufferAddress` always receives a valid native pointer.
         */
        internal fun ensureDirectBuffer(
            src: ByteBuffer,
            scratch: ByteBuffer?,
        ): Pair<ByteBuffer, ByteBuffer?> {
            val dup = src.duplicate()
            dup.rewind()
            if (dup.isDirect) return dup to scratch
            val need = dup.remaining()
            var dst = scratch
            if (dst == null || dst.capacity() < need) {
                dst = ByteBuffer.allocateDirect(need)
            }
            dst.clear()
            dst.put(dup)
            dst.flip()
            return dst to dst
        }

        /**
         * Exact projective center of a convex quad (intersection of diagonals c0-c2 and c1-c3).
         * Mirrors `projectiveCenter` in `tag_tracker_jni.cpp`.
         */
        fun projectiveQuadCenter(corners8: FloatArray): Pair<Float, Float> {
            val x0 = corners8[0].toDouble(); val y0 = corners8[1].toDouble()
            val x1 = corners8[2].toDouble(); val y1 = corners8[3].toDouble()
            val x2 = corners8[4].toDouble(); val y2 = corners8[5].toDouble()
            val x3 = corners8[6].toDouble(); val y3 = corners8[7].toDouble()
            val dx1 = x2 - x0; val dy1 = y2 - y0
            val dx2 = x3 - x1; val dy2 = y3 - y1
            val denom = dx1 * dy2 - dy1 * dx2
            if (abs(denom) > 1e-6) {
                val u = ((x1 - x0) * dy2 - (y1 - y0) * dx2) / denom
                if (u in 0.05..0.95) {
                    return (x0 + u * dx1).toFloat() to (y0 + u * dy1).toFloat()
                }
            }
            return (0.25 * (x0 + x1 + x2 + x3)).toFloat() to (0.25 * (y0 + y1 + y2 + y3)).toFloat()
        }

        /**
         * Returns true if pixel `(px, py)` lies inside the detected tag quad expanded radially
         * from its center by [expandScale] (e.g. `1.25f` covers the quiet border around the tag).
         */
        fun isPointInsideTag(px: Float, py: Float, tag: DetectedTag, expandScale: Float = 1.25f): Boolean {
            val c = tag.corners
            val cx = tag.centerX
            val cy = tag.centerY
            var sign = 0
            for (i in 0 until 4) {
                val j = (i + 1) and 3
                val ax = cx + (c[i * 2] - cx) * expandScale
                val ay = cy + (c[i * 2 + 1] - cy) * expandScale
                val bx = cx + (c[j * 2] - cx) * expandScale
                val by = cy + (c[j * 2 + 1] - cy) * expandScale
                val cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                if (cross > 0f) {
                    if (sign < 0) return false
                    sign = 1
                } else if (cross < 0f) {
                    if (sign > 0) return false
                    sign = -1
                }
            }
            return true
        }

        /**
         * Strips laser points that land on any detected tag sticker (plus quiet-border margin)
         * from `LASER_RAW`, `LASER_IN`, and `LASER_CAM` layers in-place.
         *
         * For `LASER_CAM` (3D camera-frame points in mm), each point is projected back to pixels
         * using `(fx, fy, cx, cy)` so sticker-surface laser hits never create depth bumps.
         */
        fun maskLaserInPlace(
            r: FrameResult,
            tags: List<DetectedTag>,
            expandScale: Float = 1.25f,
        ): Int {
            if (tags.isEmpty() || r.length <= FrameResult.H.LEN) return 0
            val fx = r[FrameResult.H.FX]
            val fy = r[FrameResult.H.FY]
            val cx = r[FrameResult.H.CX]
            val cy = r[FrameResult.H.CY]
            val hasK = fx > 10f && fy > 10f

            var removed = 0
            var read = FrameResult.H.LEN
            var write = FrameResult.H.LEN
            val data = r.data
            while (read + 3 <= r.length) {
                val kind = data[read].toInt()
                val stride = data[read + 1].toInt()
                val count = data[read + 2].toInt()
                val total = 3 + stride * count
                val is2dLaser = (kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_IN) && stride == 2
                val is3dLaser = (kind == FrameResult.Layer.LASER_CAM) && stride == 3 && hasK

                if ((is2dLaser || is3dLaser) && count > 0) {
                    val headerWrite = write
                    data[write++] = kind.toFloat()
                    data[write++] = stride.toFloat()
                    write++ // placeholder for kept count
                    var kept = 0
                    val srcBase = read + 3
                    for (i in 0 until count) {
                        val off = srcBase + i * stride
                        val px: Float
                        val py: Float
                        if (is2dLaser) {
                            px = data[off]
                            py = data[off + 1]
                        } else {
                            val lz = data[off + 2]
                            if (lz <= 1f) {
                                // Keep degenerate check consistent; skip invalid Z
                                removed++
                                continue
                            }
                            px = fx * (data[off] / lz) + cx
                            py = fy * (data[off + 1] / lz) + cy
                        }
                        var masked = false
                        for (t in tags) {
                            if (isPointInsideTag(px, py, t, expandScale)) {
                                masked = true
                                break
                            }
                        }
                        if (masked) {
                            removed++
                        } else {
                            for (k in 0 until stride) data[write++] = data[off + k]
                            kept++
                        }
                    }
                    if (kept == 0) {
                        write = headerWrite // drop empty layer cleanly
                    } else {
                        data[headerWrite + 2] = kept.toFloat()
                    }
                } else {
                    if (write != read) System.arraycopy(data, read, data, write, total)
                    write += total
                }
                read += total
            }
            r.length = write
            return removed
        }
    }
}
