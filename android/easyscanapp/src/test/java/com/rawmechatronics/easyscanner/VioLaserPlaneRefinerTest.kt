package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class VioLaserPlaneRefinerTest {

    /**
     * Generates a synthetic 90° orbit around a 7 cm × 7 cm × 15 cm upright box sitting at the origin,
     * intersects rays with the true laser plane (`trueN, trueDMm`), and then intentionally re-projects
     * those exact same camera rays onto a biased laser plane (`biasN, biasDMm`) to simulate short-baseline
     * Wide↔UW stereo OIS bias.
     */
    private fun makeBoxOrbit(
        trueNx: Double, trueNy: Double, trueNz: Double, trueDMm: Double,
        recNx: Double, recNy: Double, recNz: Double, recDMm: Double,
    ): List<VioLaserPlaneRefiner.InputFrame> {
        // Upright box corner faces in world frame (metres):
        // Face 1: x = 0, y in [0, 0.08], z in [0, 0.14]
        // Face 2: y = 0, x in [0, 0.08], z in [0, 0.14]
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        val radius = 0.28
        // 3 distinct viewpoint clusters across 80° orbit, each aiming the +75 mm laser stripe across the box corner
        val clusterYaws = listOf(-30.0, 10.0, 50.0)
        for (yawBase in clusterYaws) {
            for (sub in 0 until 14) {
                val frac = (sub - 6.5) / 6.5
                val yaw = Math.toRadians(yawBase + frac * 5.0)
                // Optical axis +Z and camera-right +X for this orbit angle
                val zx = cos(yaw); val zy = sin(yaw); val zz = 0.0
                val xx = zy; val xy = -zx; val xz = 0.0
                // Aim the camera ~7.5 cm to the left of the box so the +75 mm laser sweeps squarely across it
                val laserShift = -0.075 + frac * 0.045
                val aimX = 0.0 + laserShift * xx
                val aimY = 0.0 + laserShift * xy
                val rNow = radius + ((sub % 3) - 1) * 0.055
                val cx = aimX - rNow * zx
                val cy = aimY - rNow * zy
                val cz = 0.07 + frac * 0.01
                // Camera +Y = Z × X (points downward in OpenCV camera convention)
                val yx = zy * xz - zz * xy
                val yy = zz * xx - zx * xz
                val yz = zx * xy - zy * xx
                // R_cw has rows X, Y, Z
                val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
                val t = doubleArrayOf(
                    -(r[0] * cx + r[1] * cy + r[2] * cz),
                    -(r[3] * cx + r[4] * cy + r[5] * cz),
                    -(r[6] * cx + r[7] * cy + r[8] * cz),
                )
                val pose = RigidPose(r, t)

                // Intersect the true laser plane in world space with a 12×12 cm front V-corner centered near (0,0)
                val pts = ArrayList<Float>()
                for (hi in 0..24) {
                    val wz = hi * 0.006
                    fun hitSegment(p0: DoubleArray, p1: DoubleArray) {
                        val c0 = pose.worldToCamera(p0[0], p0[1], p0[2])
                        val c1 = pose.worldToCamera(p1[0], p1[1], p1[2])
                        val f0 = trueNx * c0[0] + trueNy * c0[1] + trueNz * c0[2] + trueDMm * 0.001
                        val f1 = trueNx * c1[0] + trueNy * c1[1] + trueNz * c1[2] + trueDMm * 0.001
                        if (f0 * f1 > 0.0 || f0 == f1) return
                        val u = f0 / (f0 - f1)
                        val xc = c0[0] + u * (c1[0] - c0[0])
                        val yc = c0[1] + u * (c1[1] - c0[1])
                        val zc = c0[2] + u * (c1[2] - c0[2])
                        if (zc < 0.08 || zc > 0.8) return
                        // Re-project that exact camera ray onto the recorded (possibly biased) plane!
                        val rx = xc / zc
                        val ry = yc / zc
                        val denom = recNx * rx + recNy * ry + recNz
                        if (denom <= 0.1) return
                        val zr = (-recDMm * 0.001) / denom
                        if (zr < 0.06 || zr > 0.9) return
                        pts.add((rx * zr).toFloat())
                        pts.add((ry * zr).toFloat())
                        pts.add(zr.toFloat())
                    }
                    hitSegment(doubleArrayOf(-0.04, -0.04, wz), doubleArrayOf(-0.04, 0.08, wz))
                    hitSegment(doubleArrayOf(-0.04, -0.04, wz), doubleArrayOf(0.08, -0.04, wz))
                }
                if (pts.size >= 60) {
                    frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts.toFloatArray()))
                }
            }
        }
        return frames
    }

    @Test
    fun recoversTrueLaserPlaneBaselineAndTiltFromBiasedStereoScan() {
        // True rigid plane: baseline 75 mm, tilt +3 deg.
        val tRad = Math.toRadians(3.0)
        val tNx = cos(tRad); val tNy = 0.0; val tNz = sin(tRad); val tD = -75.0
        // Biased stereo initial plane: baseline 50 mm (-33% OIS bias!), tilt -2 deg.
        val bRad = Math.toRadians(-2.0)
        val bNx = cos(bRad); val bNy = 0.0; val bNz = sin(bRad); val bD = -50.0

        val frames = makeBoxOrbit(tNx, tNy, tNz, tD, bNx, bNy, bNz, bD)
        assertTrue("Expected >= 20 synthetic frames, got ${frames.size}", frames.size >= 20)

        val res = VioLaserPlaneRefiner.refine(frames)
        assertNotNull("Expected VioLaserPlaneRefiner to recover biased plane", res)
        res!!
        assertEquals(75.0, res.refinedPlane.baselineMm, 3.5)
        assertTrue("Expected huge alignment improvement: ${res.initialErrorMm} -> ${res.refinedErrorMm}",
            res.refinedErrorMm < 3.0 && res.refinedErrorMm < res.initialErrorMm * 0.3)
        assertEquals(AutoLaserPlane.SOURCE_VIO_ORBIT, res.refinedPlane.source)
    }

    @Test
    fun leavesAlreadyCalibratedAccuratePlaneUntouched() {
        val tRad = Math.toRadians(3.0)
        val tNx = cos(tRad); val tNy = 0.0; val tNz = sin(tRad); val tD = -84.6
        // Recorded plane == true plane (zero bias -> already aligned!).
        val frames = makeBoxOrbit(tNx, tNy, tNz, tD, tNx, tNy, tNz, tD)
        val res = VioLaserPlaneRefiner.refine(frames)
        assertNull("Already-accurate calibrated plane must never be perturbed", res)
    }

    @Test
    fun refinesRealFold5Scan141409WhenPresent() {
        val dir = java.io.File("/tmp/scan_141409")
        org.junit.Assume.assumeTrue(dir.isDirectory && java.io.File(dir, "frames.csv").isFile)
        val laserDir = java.io.File(dir, "laser")
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        java.io.File(dir, "frames.csv").bufferedReader().use { br ->
            val hdr = br.readLine()!!.split(',')
            val iFrame = hdr.indexOf("frame")
            val iVio = hdr.indexOf("vio_pose16")
            while (true) {
                val line = br.readLine() ?: break
                val cols = line.split(',')
                val idx = cols.getOrNull(iFrame)?.trim()?.toIntOrNull() ?: continue
                val f32 = java.io.File(laserDir, "f%05d.f32".format(idx))
                if (!f32.isFile || f32.length() < 12L) continue
                val vp = cols.getOrNull(iVio)?.trim()?.split(Regex("\\s+")) ?: continue
                if (vp.size < 16) continue
                val d = DoubleArray(16) { k -> vp[k].toDouble() }
                val pose = RigidPose.fromRowMajor16(d, 1.0) ?: continue
                val raw = f32.readBytes()
                val n = raw.size / 12
                val bb = java.nio.ByteBuffer.wrap(raw).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                val pts = FloatArray(n * 3) { bb.getFloat() * 0.001f }
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts))
            }
        }
        val t0 = System.nanoTime()
        val res = VioLaserPlaneRefiner.refine(frames)
        val elapsedMs = (System.nanoTime() - t0) / 1e6
        println("Real 141409 refine in %.1f ms: %s".format(elapsedMs, res))
        assertNotNull("Expected real 141409 scan to refine", res)
        res!!
        assertTrue("Expected baseline > 56 mm on 141409, got ${res.refinedPlane.baselineMm}", res.refinedPlane.baselineMm > 56.0)
        assertTrue("Expected error cut sharply: ${res.initialErrorMm} -> ${res.refinedErrorMm}",
            res.refinedErrorMm < res.initialErrorMm * 0.65)
    }

    @Test
    fun refinesRealFold5Scan153412WhenPresent() {
        val dir = java.io.File("/tmp/scan_new")
        org.junit.Assume.assumeTrue(dir.isDirectory && java.io.File(dir, "frames.csv").isFile)
        val laserDir = java.io.File(dir, "laser")
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        java.io.File(dir, "frames.csv").bufferedReader().use { br ->
            val hdr = br.readLine()!!.split(',')
            val iFrame = hdr.indexOf("frame")
            val iVio = hdr.indexOf("vio_pose16")
            while (true) {
                val line = br.readLine() ?: break
                val cols = line.split(',')
                val idx = cols.getOrNull(iFrame)?.trim()?.toIntOrNull() ?: continue
                val f32 = java.io.File(laserDir, "f%05d.f32".format(idx))
                if (!f32.isFile || f32.length() < 12L) continue
                val vp = cols.getOrNull(iVio)?.trim()?.split(Regex("\\s+")) ?: continue
                if (vp.size < 16) continue
                val d = DoubleArray(16) { k -> vp[k].toDouble() }
                val pose = RigidPose.fromRowMajor16(d, 1.0) ?: continue
                val raw = f32.readBytes()
                val n = raw.size / 12
                val bb = java.nio.ByteBuffer.wrap(raw).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                val pts = FloatArray(n * 3) { bb.getFloat() * 0.001f }
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts))
            }
        }
        val t0 = System.nanoTime()
        val res = VioLaserPlaneRefiner.refine(frames)
        val elapsedMs = (System.nanoTime() - t0) / 1e6
        println("Real 153412 refine in %.1f ms: %s".format(elapsedMs, res))
        assertNotNull("Expected real 153412 scan to refine", res)
        res!!
        assertTrue("Expected baseline > 60 mm on 153412, got ${res.refinedPlane.baselineMm}", res.refinedPlane.baselineMm > 60.0)
        assertTrue("Expected clear error drop: ${res.initialErrorMm} -> ${res.refinedErrorMm}",
            res.refinedErrorMm < res.initialErrorMm * 0.85)
    }
}
