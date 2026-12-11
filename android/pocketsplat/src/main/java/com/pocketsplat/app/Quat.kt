package com.pocketsplat.app

import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Unit quaternions as FloatArray(4) = (w, x, y, z), the order splatcore and the JNI use. Only what
 * the trackball camera needs; every operation that composes rotations is followed by [normalize]
 * at the call site, so rounding never accumulates into a scaled rotation.
 */
object Quat {
    fun identity() = floatArrayOf(1f, 0f, 0f, 0f)

    fun conjugate(q: FloatArray) = floatArrayOf(q[0], -q[1], -q[2], -q[3])

    /** Rotation by [angle] radians about the unit [axis]. */
    fun axisAngle(ax: Float, ay: Float, az: Float, angle: Float): FloatArray {
        val s = sin(0.5f * angle)
        return floatArrayOf(cos(0.5f * angle), ax * s, ay * s, az * s)
    }

    /** a * b: apply b first, then a. */
    fun mul(a: FloatArray, b: FloatArray) = floatArrayOf(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )

    fun normalize(q: FloatArray): FloatArray {
        val n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        return if (n > 0f) floatArrayOf(q[0] / n, q[1] / n, q[2] / n, q[3] / n) else identity()
    }

    /** The rotated vector q v q*. */
    fun rotate(q: FloatArray, vx: Float, vy: Float, vz: Float): FloatArray {
        val (w, x, y, z) = q
        // t = 2 (q.xyz x v); v' = v + w t + q.xyz x t
        val tx = 2f * (y * vz - z * vy)
        val ty = 2f * (z * vx - x * vz)
        val tz = 2f * (x * vy - y * vx)
        return floatArrayOf(
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        )
    }

    /** Shortest rotation taking unit vector [from] to unit vector [to]. */
    fun fromTo(from: FloatArray, to: FloatArray): FloatArray {
        val d = from[0] * to[0] + from[1] * to[1] + from[2] * to[2]
        if (d < -0.9999f) {  // opposite: any perpendicular axis
            val axis = if (kotlin.math.abs(from[0]) < 0.9f) floatArrayOf(0f, -from[2], from[1]) else floatArrayOf(-from[2], 0f, from[0])
            val n = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
            return floatArrayOf(0f, axis[0] / n, axis[1] / n, axis[2] / n)
        }
        val cx = from[1] * to[2] - from[2] * to[1]
        val cy = from[2] * to[0] - from[0] * to[2]
        val cz = from[0] * to[1] - from[1] * to[0]
        return normalize(floatArrayOf(1f + d, cx, cy, cz))
    }

    /** Spherical interpolation along the shorter arc, t in [0, 1]. */
    fun slerp(a: FloatArray, b: FloatArray, t: Float): FloatArray {
        var d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        val sign = if (d < 0f) -1f else 1f
        d *= sign
        if (d > 0.9995f) {  // nearly equal: linear is exact enough
            return normalize(FloatArray(4) { a[it] + t * (sign * b[it] - a[it]) })
        }
        val theta = acos(d)
        val wa = sin((1f - t) * theta) / sin(theta)
        val wb = sign * sin(t * theta) / sin(theta)
        return normalize(FloatArray(4) { wa * a[it] + wb * b[it] })
    }

    /**
     * Camera-to-world quaternion whose +z points along [back] (from pivot toward eye) and +y
     * aligns with [up] as closely as possible.
     */
    fun fromLookAt(back: FloatArray, up: FloatArray): FloatArray {
        val zn = sqrt(back[0] * back[0] + back[1] * back[1] + back[2] * back[2])
        if (zn < 1e-6f) return identity()
        val z0 = back[0] / zn; val z1 = back[1] / zn; val z2 = back[2] / zn

        var x0 = up[1] * z2 - up[2] * z1
        var x1 = up[2] * z0 - up[0] * z2
        var x2 = up[0] * z1 - up[1] * z0
        var xn = sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        if (xn < 1e-6f) {
            // up parallel to back: pick an arbitrary perpendicular axis
            val alt = if (kotlin.math.abs(z0) < 0.9f) floatArrayOf(1f, 0f, 0f) else floatArrayOf(0f, 1f, 0f)
            x0 = alt[1] * z2 - alt[2] * z1
            x1 = alt[2] * z0 - alt[0] * z2
            x2 = alt[0] * z1 - alt[1] * z0
            xn = sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        }
        x0 /= xn; x1 /= xn; x2 /= xn

        val y0 = z1 * x2 - z2 * x1
        val y1 = z2 * x0 - z0 * x2
        val y2 = z0 * x1 - z1 * x0

        // Column-major rotation matrix R = [x | y | z] -> quaternion (w, qx, qy, qz)
        val m00 = x0; val m01 = y0; val m02 = z0
        val m10 = x1; val m11 = y1; val m12 = z1
        val m20 = x2; val m21 = y2; val m22 = z2
        val trace = m00 + m11 + m22
        val q = when {
            trace > 0f -> {
                val s = 2f * sqrt(1f + trace)
                floatArrayOf(0.25f * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
            }
            m00 > m11 && m00 > m22 -> {
                val s = 2f * sqrt(1f + m00 - m11 - m22)
                floatArrayOf((m21 - m12) / s, 0.25f * s, (m01 + m10) / s, (m02 + m20) / s)
            }
            m11 > m22 -> {
                val s = 2f * sqrt(1f + m11 - m00 - m22)
                floatArrayOf((m02 - m20) / s, (m01 + m10) / s, 0.25f * s, (m12 + m21) / s)
            }
            else -> {
                val s = 2f * sqrt(1f + m22 - m00 - m11)
                floatArrayOf((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25f * s)
            }
        }
        return normalize(q)
    }
}
