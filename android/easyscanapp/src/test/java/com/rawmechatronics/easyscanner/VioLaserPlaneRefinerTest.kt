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

    /**
     * Generates a synthetic Z-up tabletop + box orbit (matching SuperVINS world Z-up) with an
     * injected laser-plane roll bias (`recNy != trueNy`) while baseline `dMm` and `nz` are exact.
     */
    private fun makeTabletopRollOrbit(
        trueNx: Double, trueNy: Double, trueNz: Double, dMm: Double,
        recNx: Double, recNy: Double, recNz: Double,
        yawSpanDeg: Double = 240.0,
        nFrames: Int = 80,
        radius: Double = 0.28,
        camZBase: Double = 0.23,
        maxZ: Double = 0.70,
        ycStep: Double = 0.0045,
    ): List<VioLaserPlaneRefiner.InputFrame> {
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        for (fi in 0 until nFrames) {
            val frac = fi.toDouble() / (nFrames - 1)
            val yaw = Math.toRadians(frac * yawSpanDeg)
            val rNow = radius + 0.055 * sin(fi * 0.43)
            val cx = rNow * cos(yaw)
            val cy = rNow * sin(yaw)
            val cz = camZBase + 0.045 * cos(fi * 0.31)
            // Camera optical axis +Z points toward tabletop center (0, 0, 0), pitch down ~40°
            var zx = -cx; var zy = -cy; var zz = -cz
            val zl = sqrt(zx * zx + zy * zy + zz * zz)
            zx /= zl; zy /= zl; zz /= zl
            // Camera +X (right) = Z × worldUp(0,0,1) = (zy, -zx, 0)
            var xx = zy; var xy = -zx; var xz = 0.0
            val xl = sqrt(xx * xx + xy * xy + xz * xz)
            xx /= xl; xy /= xl; xz /= xl
            // Camera +Y (down) = Z × X
            val yx = zy * xz - zz * xy
            val yy = zz * xx - zx * xz
            val yz = zx * xy - zy * xx
            val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
            val t = doubleArrayOf(
                -(r[0] * cx + r[1] * cy + r[2] * cz),
                -(r[3] * cx + r[4] * cy + r[5] * cz),
                -(r[6] * cx + r[7] * cy + r[8] * cz),
            )
            val pose = RigidPose(r, t)

            // Sweep a vertical laser line across the flat tabletop z_world = 0 by solving the
            // intersection of the true laser plane with z_world = 0 for rays spanning camera y.
            // In camera frame, world z = cz + r02*x + r12*y + r22*z = 0 and trueN·p + dM = 0.
            val dM = dMm * 0.001
            val r02 = r[2]; val r12 = r[5]; val r22 = r[8]
            val pts = ArrayList<Float>()
            for (k in -25..25) {
                val yc = k * ycStep
                // Solve 2x2 system for (xc, zc):
                //   trueNx * xc + trueNz * zc = -dM - trueNy * yc
                //   r02    * xc + r22    * zc = -cz - r12 * yc
                val det = trueNx * r22 - trueNz * r02
                if (kotlin.math.abs(det) < 1e-6) continue
                val rhs1 = -dM - trueNy * yc
                val rhs2 = -cz - r12 * yc
                val xc = (rhs1 * r22 - trueNz * rhs2) / det
                val zc = (trueNx * rhs2 - rhs1 * r02) / det
                if (zc < 0.10 || zc > maxZ - 0.05) continue
                val rx = xc / zc
                val ry = yc / zc
                val denom = recNx * rx + recNy * ry + recNz
                if (denom <= 0.1) continue
                val zr = (-dM) / denom
                if (zr < 0.08 || zr > maxZ) continue
                pts.add((rx * zr).toFloat())
                pts.add((ry * zr).toFloat())
                pts.add(zr.toFloat())
            }
            if (pts.size >= 60) {
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts.toFloatArray()))
            }
        }
        return frames
    }

    @Test
    fun refineRollOnlyRecoversRollBiasWithExactBaselinePreserved() {
        val dMm = -64.17
        val trueNz = 0.0947
        val trueNy = -0.0300
        val trueNx = sqrt(1.0 - trueNy * trueNy - trueNz * trueNz)
        // Inject real Fold5 stereo roll bias: ny = -0.0640 (~2.0° roll error -> ~6.5° tabletop tilt!)
        val recNy = -0.0640
        val recNx = sqrt(1.0 - recNy * recNy - trueNz * trueNz)

        val frames = makeTabletopRollOrbit(trueNx, trueNy, trueNz, dMm, recNx, recNy, trueNz, yawSpanDeg = 240.0)
        assertTrue("Expected >= 40 frames, got ${frames.size}", frames.size >= 40)

        val res = VioLaserPlaneRefiner.refineRollOnly(frames)
        assertNotNull("Expected refineRollOnly to detect and fix 2° stereo roll bias", res)
        res!!
        assertEquals("Baseline dMm must be strictly preserved", 64.17, res.refinedPlane.baselineMm, 1e-4)
        assertEquals("Plane tilt nz must be strictly preserved", trueNz, res.refinedPlane.nz, 1e-4)
        assertEquals("Recovered roll ny must match ground truth", trueNy, res.refinedPlane.ny, 0.004)
        assertTrue(
            "Expected per-frame tabletop MAD to collapse (${res.initialErrorMm} -> ${res.refinedErrorMm} mm)",
            res.initialErrorMm > 2.5 && res.refinedErrorMm < 0.4,
        )
    }

    @Test
    fun refineRollOnlyLeavesFlatCalibratedPlaneUntouched() {
        val dMm = -64.17
        val trueNz = 0.0947
        val trueNy = -0.0300
        val trueNx = sqrt(1.0 - trueNy * trueNy - trueNz * trueNz)
        val frames = makeTabletopRollOrbit(trueNx, trueNy, trueNz, dMm, trueNx, trueNy, trueNz, yawSpanDeg = 240.0)
        assertNull("Already-flat calibrated plane must not be modified", VioLaserPlaneRefiner.refineRollOnly(frames))
    }

    @Test
    fun refineRollOnlyRejectsNarrowSingleViewSpan() {
        val dMm = -64.17
        val trueNz = 0.0947
        val trueNy = -0.0300
        val trueNx = sqrt(1.0 - trueNy * trueNy - trueNz * trueNz)
        val recNy = -0.0640
        val recNx = sqrt(1.0 - recNy * recNy - trueNz * trueNz)
        // Narrow 20° view span (< 45° gate): could be a tilted physical ramp, so refuse!
        val frames = makeTabletopRollOrbit(trueNx, trueNy, trueNz, dMm, recNx, recNy, trueNz, yawSpanDeg = 20.0)
        assertNull("Narrow single-angle scan must never trigger roll self-calibration", VioLaserPlaneRefiner.refineRollOnly(frames))
    }

    @Test
    fun refineRecoversWideBaselineAbove180Mm() {
        // P2-28: MAX_BASELINE_MM raised from 180 mm to 450 mm so wider handheld/rig baselines refine cleanly.
        val tRad = Math.toRadians(3.0)
        val tNx = cos(tRad); val tNy = 0.0; val tNz = sin(tRad); val tD = -280.0
        val bRad = Math.toRadians(1.0)
        val bNx = cos(bRad); val bNy = 0.0; val bNz = sin(bRad); val bD = -200.0

        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        val radius = 0.55
        val clusterYaws = listOf(-30.0, 10.0, 50.0)
        for (yawBase in clusterYaws) {
            for (sub in 0 until 14) {
                val frac = (sub - 6.5) / 6.5
                val yaw = Math.toRadians(yawBase + frac * 5.0)
                val zx = cos(yaw); val zy = sin(yaw); val zz = 0.0
                val xx = zy; val xy = -zx; val xz = 0.0
                val laserShift = -0.25 + frac * 0.08
                val aimX = laserShift * xx
                val aimY = laserShift * xy
                val rNow = radius + ((sub % 3) - 1) * 0.09
                val cx = aimX - rNow * zx
                val cy = aimY - rNow * zy
                val cz = 0.12 + frac * 0.015
                val yx = zy * xz - zz * xy
                val yy = zz * xx - zx * xz
                val yz = zx * xy - zy * xx
                val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
                val t = doubleArrayOf(
                    -(r[0] * cx + r[1] * cy + r[2] * cz),
                    -(r[3] * cx + r[4] * cy + r[5] * cz),
                    -(r[6] * cx + r[7] * cy + r[8] * cz),
                )
                val pose = RigidPose(r, t)
                val pts = ArrayList<Float>()
                for (hi in 0..24) {
                    val wz = hi * 0.010
                    fun hitSegment(p0: DoubleArray, p1: DoubleArray) {
                        val c0 = pose.worldToCamera(p0[0], p0[1], p0[2])
                        val c1 = pose.worldToCamera(p1[0], p1[1], p1[2])
                        val f0 = tNx * c0[0] + tNy * c0[1] + tNz * c0[2] + tD * 0.001
                        val f1 = tNx * c1[0] + tNy * c1[1] + tNz * c1[2] + tD * 0.001
                        if (f0 * f1 > 0.0 || f0 == f1) return
                        val u = f0 / (f0 - f1)
                        val xc = c0[0] + u * (c1[0] - c0[0])
                        val yc = c0[1] + u * (c1[1] - c0[1])
                        val zc = c0[2] + u * (c1[2] - c0[2])
                        if (zc < 0.12 || zc > 1.25) return
                        val rx = xc / zc
                        val ry = yc / zc
                        val denom = bNx * rx + bNy * ry + bNz
                        if (denom <= 0.1) return
                        val zr = (-bD * 0.001) / denom
                        if (zr < 0.10 || zr > 1.30) return
                        pts.add((rx * zr).toFloat())
                        pts.add((ry * zr).toFloat())
                        pts.add(zr.toFloat())
                    }
                    hitSegment(doubleArrayOf(-0.08, -0.08, wz), doubleArrayOf(-0.08, 0.16, wz))
                    hitSegment(doubleArrayOf(-0.08, -0.08, wz), doubleArrayOf(0.16, -0.08, wz))
                }
                if (pts.size >= 60) {
                    frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts.toFloatArray()))
                }
            }
        }
        assertTrue("Expected >= 20 wide-baseline frames, got ${frames.size}", frames.size >= 20)
        val res = VioLaserPlaneRefiner.refine(frames)
        assertNotNull("Expected refine() to recover >180 mm wide baseline", res)
        res!!
        assertEquals(280.0, res.refinedPlane.baselineMm, 8.0)
        assertTrue(
            "Expected wide-baseline alignment error to collapse (${res.initialErrorMm} -> ${res.refinedErrorMm})",
            res.refinedErrorMm < res.initialErrorMm * 0.35,
        )
    }

    @Test
    fun refineRollOnlyWorksOnCompactLiveOrbitRingAndWideBaseline() {
        // Compact 32-KF live orbit spanning 65° (simulating online FrameProcessor 140-KF ring buffer
        // right after crossing the 24-KF / 45° trigger threshold) AND 120-KF orbit at 320 mm baseline.
        val dCompact = -72.0
        val trueNz = 0.085
        val trueNy = -0.025
        val trueNx = sqrt(1.0 - trueNy * trueNy - trueNz * trueNz)
        val recNy = -0.062
        val recNx = sqrt(1.0 - recNy * recNy - trueNz * trueNz)

        val compactKfs = makeTabletopRollOrbit(
            trueNx, trueNy, trueNz, dCompact, recNx, recNy, trueNz,
            yawSpanDeg = 65.0, nFrames = 32,
        )
        assertTrue("Expected >= 24 compact live KFs, got ${compactKfs.size}", compactKfs.size >= 24)
        val compactRes = VioLaserPlaneRefiner.refineRollOnly(compactKfs)
        assertNotNull("Expected refineRollOnly to succeed on compact 32-KF / 65° live orbit", compactRes)
        compactRes!!
        assertEquals(72.0, compactRes.refinedPlane.baselineMm, 1e-4)
        assertEquals(trueNy, compactRes.refinedPlane.ny, 0.005)
        assertTrue("Expected compact orbit MAD collapse", compactRes.refinedErrorMm < 0.5)

        // Wide baseline (320 mm > old 300 mm fitInitialPlaneMm cap) in a 120-KF online ring buffer.
        val wideRecNy = -0.075
        val wideRecNx = sqrt(1.0 - wideRecNy * wideRecNy - trueNz * trueNz)
        val wideKfs = makeTabletopRollOrbit(
            trueNx, trueNy, trueNz, -320.0, wideRecNx, wideRecNy, trueNz,
            yawSpanDeg = 140.0, nFrames = 120, radius = 0.42, camZBase = 0.34, maxZ = 0.95, ycStep = 0.006,
        )
        assertTrue("Expected >= 80 wide-baseline KFs, got ${wideKfs.size}", wideKfs.size >= 80)
        val wideRes = VioLaserPlaneRefiner.refineRollOnly(wideKfs)
        assertNotNull("Expected refineRollOnly to succeed at 320 mm baseline", wideRes)
        wideRes!!
        assertEquals(320.0, wideRes.refinedPlane.baselineMm, 1e-4)
        assertEquals(trueNy, wideRes.refinedPlane.ny, 0.005)
        assertTrue("Expected wide-baseline roll MAD collapse", wideRes.refinedErrorMm < 0.5)

        // Verify AutoLaserPlane (n·X + dMm = 0) -> Rust (n·X = d) sign conversion helper.
        val nd = FrameProcessor.autoLaserPlaneToCamPlaneND(wideRes.refinedPlane)
        assertEquals(-wideRes.refinedPlane.dMm, nd[3], 1e-9)
    }
}
