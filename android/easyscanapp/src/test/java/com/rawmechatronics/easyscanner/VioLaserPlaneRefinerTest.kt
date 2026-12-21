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

    /**
     * Generates a realistic Z-up 360° orbit around a small 20×20×20 mm cube sitting on a wide
     * flat tabletop (z = 0, ±120 mm) — matching real scan 20261212-112059 where >85% of points
     * belong to the tabletop and the cube is smaller than the old 26 mm voxel grid.
     */
    private fun makeSmallCubeOnLargeTableOrbit(
        trueYawDeg: Double, trueRollDeg: Double, trueBaselineMm: Double,
        recYawDeg: Double, recRollDeg: Double, recBaselineMm: Double,
        nFrames: Int = 96,
    ): List<VioLaserPlaneRefiner.InputFrame> {
        fun planeN(yawDeg: Double, rollDeg: Double): DoubleArray {
            val yr = Math.toRadians(yawDeg); val rr = Math.toRadians(rollDeg)
            return doubleArrayOf(cos(yr) * cos(rr), sin(rr), sin(yr) * cos(rr))
        }
        val tN = planeN(trueYawDeg, trueRollDeg); val tDM = -trueBaselineMm * 0.001
        val rN = planeN(recYawDeg, recRollDeg); val rDM = -recBaselineMm * 0.001

        // 20×20×20 mm cube centered at (0, 0, 0..0.020) on flat tabletop z = 0 in [-0.11, +0.11]
        val hCube = 0.010
        val topZ = 0.020
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        for (fi in 0 until nFrames) {
            val frac = fi.toDouble() / (nFrames - 1)
            val az = Math.toRadians(frac * 360.0)
            // Vary camera distance 175..245 mm (matching real 112059 scan!)
            val dist = 0.210 + 0.035 * cos(az * 2.0)
            val camZ = 0.145 + 0.020 * sin(az * 3.0)
            val cx = dist * cos(az)
            val cy = dist * sin(az)
            var zx = -cx; var zy = -cy; var zz = 0.010 - camZ
            val zl = sqrt(zx * zx + zy * zy + zz * zz)
            zx /= zl; zy /= zl; zz /= zl
            var xx = zy; var xy = -zx; var xz = 0.0
            val xl = sqrt(xx * xx + xy * xy + xz * xz)
            xx /= xl; xy /= xl; xz /= xl
            val yx = zy * xz - zz * xy
            val yy = zz * xx - zx * xz
            val yz = zx * xy - zy * xx
            val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
            // Aim camera so the tilted true laser plane sweeps squarely across the 20 mm cube!
            val zOrigin = sqrt(cx * cx + cy * cy + (camZ - 0.010) * (camZ - 0.010))
            val xAim = (-tDM - tN[2] * zOrigin) / tN[0]
            val sweepOff = -xAim + 0.008 * sin(fi * 0.7)
            val eyeX = cx + sweepOff * xx
            val eyeY = cy + sweepOff * xy
            val eyeZ = camZ
            val t = doubleArrayOf(
                -(r[0] * eyeX + r[1] * eyeY + r[2] * eyeZ),
                -(r[3] * eyeX + r[4] * eyeY + r[5] * eyeZ),
                -(r[6] * eyeX + r[7] * eyeY + r[8] * eyeZ),
            )
            val pose = RigidPose(r, t)

            // Collect world intersections of true laser plane with tabletop + 4 cube walls + cube top.
            // Store (ry_cam, true_z, x_rec, y_rec, z_rec), keeping the closest surface per image
            // row (Z-buffer occlusion) just like a real single-stripe laser camera!
            val stripeByRow = HashMap<Int, FloatArray>()
            fun emitWorldPoint(wx: Double, wy: Double, wz: Double) {
                val c = pose.worldToCamera(wx, wy, wz)
                if (c[2] < 0.08 || c[2] > 0.75) return
                val rx = c[0] / c[2]; val ry = c[1] / c[2]
                val den = rN[0] * rx + rN[1] * ry + rN[2]
                if (den <= 0.05) return
                val zr = (-rDM) / den
                if (zr < 0.07 || zr > 0.85) return
                val rowBin = kotlin.math.round(ry * 400.0).toInt()
                val prev = stripeByRow[rowBin]
                if (prev == null || c[2].toFloat() < prev[1]) {
                    stripeByRow[rowBin] = floatArrayOf(ry.toFloat(), c[2].toFloat(), (rx * zr).toFloat(), (ry * zr).toFloat(), zr.toFloat())
                }
            }
            fun intersectSegment(p0: DoubleArray, p1: DoubleArray) {
                val c0 = pose.worldToCamera(p0[0], p0[1], p0[2])
                val c1 = pose.worldToCamera(p1[0], p1[1], p1[2])
                val f0 = tN[0] * c0[0] + tN[1] * c0[1] + tN[2] * c0[2] + tDM
                val f1 = tN[0] * c1[0] + tN[1] * c1[1] + tN[2] * c1[2] + tDM
                if (f0 * f1 > 0.0 || f0 == f1) return
                val u = f0 / (f0 - f1)
                emitWorldPoint(p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1]), p0[2] + u * (p1[2] - p0[2]))
            }
            // 4 vertical cube walls (sampled every 1.2 mm in Z -> continuous vertical stripe!)
            val visibleX = if (eyeX > 0) hCube else -hCube
            val visibleY = if (eyeY > 0) hCube else -hCube
            for (kz in 1..16) {
                val wz = kz * (topZ / 17.0)
                intersectSegment(doubleArrayOf(visibleX, -hCube, wz), doubleArrayOf(visibleX, hCube, wz))
                intersectSegment(doubleArrayOf(-hCube, visibleY, wz), doubleArrayOf(hCube, visibleY, wz))
            }
            // Cube top face
            for (ky in -6..6) {
                val wy = ky * (hCube / 6.0)
                intersectSegment(doubleArrayOf(-hCube, wy, topZ), doubleArrayOf(hCube, wy, topZ))
            }
            // Wide flat tabletop (z = 0, outside cube footprint) — exact line of intersection
            // between true laser plane and z = 0 so stripe density is uniform at all 360° azimuths.
            val nwx = r[0] * tN[0] + r[3] * tN[1] + r[6] * tN[2]
            val nwy = r[1] * tN[0] + r[4] * tN[1] + r[7] * tN[2]
            val dw = tDM + tN[0] * t[0] + tN[1] * t[1] + tN[2] * t[2]
            val n2 = nwx * nwx + nwy * nwy
            if (n2 > 1e-6) {
                val p0x = -dw * nwx / n2
                val p0y = -dw * nwy / n2
                val invN = 1.0 / sqrt(n2)
                val dxLine = -nwy * invN
                val dyLine = nwx * invN
                for (k in -32..32) {
                    val s = k * 0.0035
                    val wx = p0x + s * dxLine
                    val wy = p0y + s * dyLine
                    if (kotlin.math.abs(wx) <= 0.11 && kotlin.math.abs(wy) <= 0.11 &&
                        (kotlin.math.abs(wx) > hCube + 0.004 || kotlin.math.abs(wy) > hCube + 0.004)
                    ) {
                        emitWorldPoint(wx, wy, 0.0)
                    }
                }
            }
            val stripe = stripeByRow.values.sortedBy { it[0] }
            if (stripe.size >= 24) {
                val pts = FloatArray(stripe.size * 3)
                for (i in stripe.indices) {
                    pts[i * 3] = stripe[i][2]
                    pts[i * 3 + 1] = stripe[i][3]
                    pts[i * 3 + 2] = stripe[i][4]
                }
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts))
            }
        }
        return frames
    }

    @Test
    fun refinePostGlobalBaRecoversTruePlaneOn20mmCubeSittingOnLargeTable() {
        // Replicate 20261212-112059: 20×20×20 mm cube on large flat table, starting with -6 mm
        // baseline bias (62.8 mm vs true 69.0 mm) and -1.5° yaw bias.
        val frames = makeSmallCubeOnLargeTableOrbit(
            trueYawDeg = 18.5, trueRollDeg = -2.3, trueBaselineMm = 69.0,
            recYawDeg = 17.0, recRollDeg = -2.3, recBaselineMm = 62.8,
        )
        assertTrue("Expected >= 60 cube+table frames, got ${frames.size}", frames.size >= 60)

        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        assertNotNull("Expected continuous cross-view NN refinePostGlobalBa to recover 20mm cube plane", res)
        res!!
        assertEquals("Recovered baseline must match 69.0 mm true plane", 69.0, res.refinedPlane.baselineMm, 1.5)
        assertEquals("Recovered yaw must match 18.5 deg true plane", 18.5, res.refinedPlane.yawDeg, 0.9)
        assertTrue(
            "Expected sharp cross-view NN drop (${res.initialErrorMm} -> ${res.refinedErrorMm} mm)",
            res.refinedErrorMm < 1.2 && res.refinedErrorMm < res.initialErrorMm * 0.40,
        )
    }

    @Test
    fun refinePostGlobalBaLeavesAccurate20mmCubeUntouched() {
        val frames = makeSmallCubeOnLargeTableOrbit(
            trueYawDeg = 18.5, trueRollDeg = -2.3, trueBaselineMm = 69.0,
            recYawDeg = 18.5, recRollDeg = -2.3, recBaselineMm = 69.0,
        )
        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        assertNull("Already-accurate plane on 20mm cube must not be perturbed", res)
    }

    @Test
    fun refinePostGlobalBaRejectsFlatTabletopWithoutVerticalWalls() {
        val trueNz = 0.309; val trueNy = -0.040
        val trueNx = sqrt(1.0 - trueNy * trueNy - trueNz * trueNz)
        // Pure flat horizontal tabletop with zero vertical walls + roll bias:
        // refinePostGlobalBa MUST return null (never optimize 3-DoF baseline/yaw on a flat plane!).
        val recNy = -0.070
        val recNx = sqrt(1.0 - recNy * recNy - trueNz * trueNz)
        val frames = makeTabletopRollOrbit(
            trueNx, trueNy, trueNz, -68.8,
            recNx, recNy, trueNz,
            yawSpanDeg = 270.0, nFrames = 90,
        )
        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        assertNull("Flat tabletop without vertical walls must never run 3-DoF baseline/yaw refinement", res)
    }

    @Test
    fun refinePostGlobalBaDoesNotPoisonRealCubeScan112059WhenPresent() {
        val dir = java.io.File("/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/scratch/scan_112059")
        org.junit.Assume.assumeTrue(dir.isDirectory && java.io.File(dir, "frames.csv").isFile && java.io.File(dir, "laser").isDirectory)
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
        // Case A: real capture-time plane (~68.8 mm) must stay near ~68-70 mm (NEVER drop to 62.8 mm!).
        val t0 = System.nanoTime()
        val resCap = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        val msCap = (System.nanoTime() - t0) / 1e6
        println("Real 112059 (capture 68.8mm) refinePostGlobalBa in %.1f ms: %s".format(msCap, resCap))
        if (resCap != null) {
            assertTrue(
                "Must NEVER drag 68.8 mm baseline down to 62.8 mm! Got ${resCap.refinedPlane.baselineMm}",
                resCap.refinedPlane.baselineMm in 66.5..71.5,
            )
        }

        // Case B: poisoned 62.8 mm plane must self-heal back toward ~68-71 mm!
        val poisonedPlane = AutoLaserPlane.PlaneModel(
            nx = 0.9502, ny = -0.0407, nz = 0.3091, dMm = -62.8,
            residualMadMm = 1.0, inlierCount = 1000, zSpanMm = 200.0, source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        val poisonedFrames = frames.map { f ->
            VioLaserPlaneRefiner.InputFrame(f.pose, VioLaserPlaneRefiner.reprojectFramePointsMeters(f.pointsCamM, poisonedPlane))
        }
        val t1 = System.nanoTime()
        val resHeal = VioLaserPlaneRefiner.refinePostGlobalBa(poisonedFrames)
        val msHeal = (System.nanoTime() - t1) / 1e6
        println("Real 112059 (poisoned 62.8mm) refinePostGlobalBa in %.1f ms: %s".format(msHeal, resHeal))
        assertNotNull("Expected poisoned 62.8 mm plane on real 112059 cube to self-heal", resHeal)
        resHeal!!
        assertTrue(
            "Expected self-healed baseline near 68-71 mm, got ${resHeal.refinedPlane.baselineMm}",
            resHeal.refinedPlane.baselineMm in 66.5..72.0,
        )
        assertTrue(
            "Expected clear error reduction (${resHeal.initialErrorMm} -> ${resHeal.refinedErrorMm} mm)",
            resHeal.refinedErrorMm < resHeal.initialErrorMm * 0.85,
        )
    }

    /**
     * Generates a synthetic Z-up orbit around a 36×36×79 mm upright box sitting on a tabletop
     * (matching the real Fold5 calibration box scan), parameterized by azimuth range `[azStartDeg, azEndDeg]`.
     */
    private fun make36x36x79BoxOrbit(
        trueYawDeg: Double, trueRollDeg: Double, trueBaselineMm: Double,
        recYawDeg: Double, recRollDeg: Double, recBaselineMm: Double,
        azStartDeg: Double = 0.0,
        azEndDeg: Double = 360.0,
        nFrames: Int = 96,
        wallRows: Int = 24,
    ): List<VioLaserPlaneRefiner.InputFrame> {
        fun planeN(yawDeg: Double, rollDeg: Double): DoubleArray {
            val yr = Math.toRadians(yawDeg); val rr = Math.toRadians(rollDeg)
            return doubleArrayOf(cos(yr) * cos(rr), sin(rr), sin(yr) * cos(rr))
        }
        val tN = planeN(trueYawDeg, trueRollDeg); val tDM = -trueBaselineMm * 0.001
        val rN = planeN(recYawDeg, recRollDeg); val rDM = -recBaselineMm * 0.001
        val hBox = 0.018
        val topZ = 0.079
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        for (fi in 0 until nFrames) {
            val frac = fi.toDouble() / (nFrames - 1).coerceAtLeast(1)
            val az = Math.toRadians(azStartDeg + frac * (azEndDeg - azStartDeg))
            val dist = 0.240 + 0.030 * cos(az * 2.0)
            val camZ = 0.145 + 0.020 * sin(az * 3.0)
            val cx = dist * cos(az)
            val cy = dist * sin(az)
            var zx = -cx; var zy = -cy; var zz = 0.039 - camZ
            val zl = sqrt(zx * zx + zy * zy + zz * zz)
            zx /= zl; zy /= zl; zz /= zl
            var xx = zy; var xy = -zx; val xz = 0.0
            val xl = sqrt(xx * xx + xy * xy)
            xx /= xl; xy /= xl
            val yx = zy * xz - zz * xy
            val yy = zz * xx - zx * xz
            val yz = zx * xy - zy * xx
            val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
            val zOrigin = sqrt(cx * cx + cy * cy + (camZ - 0.039) * (camZ - 0.039))
            val xAim = (-tDM - tN[2] * zOrigin) / tN[0]
            val sweepOff = -xAim + 0.012 * sin(fi * 0.7)
            val eyeX = cx + sweepOff * xx
            val eyeY = cy + sweepOff * xy
            val eyeZ = camZ
            val t = doubleArrayOf(
                -(r[0] * eyeX + r[1] * eyeY + r[2] * eyeZ),
                -(r[3] * eyeX + r[4] * eyeY + r[5] * eyeZ),
                -(r[6] * eyeX + r[7] * eyeY + r[8] * eyeZ),
            )
            val pose = RigidPose(r, t)
            val stripeByRow = HashMap<Int, FloatArray>()
            fun emitWorldPoint(wx: Double, wy: Double, wz: Double) {
                val c = pose.worldToCamera(wx, wy, wz)
                if (c[2] < 0.08 || c[2] > 0.85) return
                val rx = c[0] / c[2]; val ry = c[1] / c[2]
                val den = rN[0] * rx + rN[1] * ry + rN[2]
                if (den <= 0.05) return
                val zr = (-rDM) / den
                if (zr < 0.07 || zr > 0.95) return
                val rowBin = kotlin.math.round(ry * 400.0).toInt()
                val prev = stripeByRow[rowBin]
                if (prev == null || c[2].toFloat() < prev[1]) {
                    stripeByRow[rowBin] = floatArrayOf(ry.toFloat(), c[2].toFloat(), (rx * zr).toFloat(), (ry * zr).toFloat(), zr.toFloat())
                }
            }
            fun intersectSegment(p0: DoubleArray, p1: DoubleArray) {
                val c0 = pose.worldToCamera(p0[0], p0[1], p0[2])
                val c1 = pose.worldToCamera(p1[0], p1[1], p1[2])
                val f0 = tN[0] * c0[0] + tN[1] * c0[1] + tN[2] * c0[2] + tDM
                val f1 = tN[0] * c1[0] + tN[1] * c1[1] + tN[2] * c1[2] + tDM
                if (f0 * f1 > 0.0 || f0 == f1) return
                val u = f0 / (f0 - f1)
                emitWorldPoint(p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1]), p0[2] + u * (p1[2] - p0[2]))
            }
            val visibleX = if (eyeX > 0) hBox else -hBox
            val visibleY = if (eyeY > 0) hBox else -hBox
            for (kz in 1..wallRows) {
                val wz = kz * (topZ / (wallRows + 1).toDouble())
                intersectSegment(doubleArrayOf(visibleX, -hBox, wz), doubleArrayOf(visibleX, hBox, wz))
                intersectSegment(doubleArrayOf(-hBox, visibleY, wz), doubleArrayOf(hBox, visibleY, wz))
            }
            for (ky in -6..6) {
                val wy = ky * (hBox / 6.0)
                intersectSegment(doubleArrayOf(-hBox, wy, topZ), doubleArrayOf(hBox, wy, topZ))
            }
            // Tabletop z = 0 outside box footprint.
            val nwx = r[0] * tN[0] + r[3] * tN[1] + r[6] * tN[2]
            val nwy = r[1] * tN[0] + r[4] * tN[1] + r[7] * tN[2]
            val dw = tDM + tN[0] * t[0] + tN[1] * t[1] + tN[2] * t[2]
            val n2 = nwx * nwx + nwy * nwy
            if (n2 > 1e-6) {
                val p0x = -dw * nwx / n2
                val p0y = -dw * nwy / n2
                val invN = 1.0 / sqrt(n2)
                val dxLine = -nwy * invN
                val dyLine = nwx * invN
                for (k in -28..28) {
                    val s = k * 0.004
                    val wx = p0x + s * dxLine
                    val wy = p0y + s * dyLine
                    if (kotlin.math.abs(wx) <= 0.12 && kotlin.math.abs(wy) <= 0.12 &&
                        (kotlin.math.abs(wx) > hBox + 0.004 || kotlin.math.abs(wy) > hBox + 0.004)
                    ) {
                        emitWorldPoint(wx, wy, 0.0)
                    }
                }
            }
            val stripe = stripeByRow.values.sortedBy { it[0] }
            if (stripe.size >= 24) {
                val pts = FloatArray(stripe.size * 3)
                for (i in stripe.indices) {
                    pts[i * 3] = stripe[i][2]
                    pts[i * 3 + 1] = stripe[i][3]
                    pts[i * 3 + 2] = stripe[i][4]
                }
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts))
            }
        }
        return frames
    }

    @Test
    fun refinePostGlobalBaRecoversFold5BoxBaselineShiftAndRespectsCaps() {
        // Replicate the real Fold5 36×36×79 mm box scan: [FAIR] 54.2 mm baseline vs true 50.5 mm.
        val frames = make36x36x79BoxOrbit(
            trueYawDeg = 14.0, trueRollDeg = -1.5, trueBaselineMm = 50.5,
            recYawDeg = 14.0, recRollDeg = -1.5, recBaselineMm = 54.2,
        )
        assertTrue("Expected >= 60 box orbit frames, got ${frames.size}", frames.size >= 60)

        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        assertNotNull("Expected refinePostGlobalBa to recover 54.2 -> 50.5 mm baseline shift", res)
        res!!
        assertEquals("Recovered baseline must snap back to 50.5 mm", 50.5, res.refinedPlane.baselineMm, 1.5)
        assertTrue(
            "Baseline delta must stay within <= 12 mm cap",
            kotlin.math.abs(res.refinedPlane.baselineMm - res.initialPlane.baselineMm) <= 12.0,
        )
        val dotN = (res.initialPlane.nx * res.refinedPlane.nx +
            res.initialPlane.ny * res.refinedPlane.ny +
            res.initialPlane.nz * res.refinedPlane.nz).coerceIn(-1.0, 1.0)
        val normalDeltaDeg = Math.toDegrees(kotlin.math.acos(dotN))
        assertTrue("Normal rotation must stay within <= 4.0 deg cap, got $normalDeltaDeg", normalDeltaDeg <= 4.0)
        assertTrue(
            "Cross-view residual must drop strictly (${res.initialErrorMm} -> ${res.refinedErrorMm} mm)",
            res.refinedErrorMm < 1.2 && res.refinedErrorMm < res.initialErrorMm * 0.45,
        )

        // Idempotence: a second pass on reprojected frames must return null.
        val reprojected = frames.map { f ->
            VioLaserPlaneRefiner.InputFrame(f.pose, VioLaserPlaneRefiner.reprojectFramePointsMeters(f.pointsCamM, res.refinedPlane))
        }
        assertNull("Already-refined box scan must not be re-perturbed", VioLaserPlaneRefiner.refinePostGlobalBa(reprojected))
    }

    @Test
    fun refinePostGlobalBaRejectsSingleFlatVerticalWallEvenAcrossWideSweep() {
        // Single flat vertical wall at x = 0 viewed across a wide 90° camera sweep (-45°..+45°):
        // all vertical surface normals are parallel, so baseline & yaw are degenerate -> must refuse!
        val tYaw = Math.toRadians(12.0); val tRoll = Math.toRadians(-1.0)
        val tNx = cos(tYaw) * cos(tRoll); val tNy = sin(tRoll); val tNz = sin(tYaw) * cos(tRoll)
        val tDM = -0.0505
        val rDM = -0.0542

        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        for (fi in 0 until 72) {
            val frac = fi.toDouble() / 71.0
            val az = Math.toRadians(-45.0 + frac * 90.0)
            val dist = 0.26 + 0.02 * sin(fi * 0.3)
            val cx = dist * cos(az)
            val cy = dist * sin(az)
            val cz = 0.07
            var zx = -cx; var zy = -cy; val zz = 0.0
            val zl = sqrt(zx * zx + zy * zy)
            zx /= zl; zy /= zl
            val xx = zy; val xy = -zx; val xz = 0.0
            val yx = 0.0; val yy = 0.0; val yz = -1.0
            val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
            val eyeY = cy + 0.04 * sin(fi * 0.5)
            val t = doubleArrayOf(
                -(r[0] * cx + r[1] * eyeY + r[2] * cz),
                -(r[3] * cx + r[4] * eyeY + r[5] * cz),
                -(r[6] * cx + r[7] * eyeY + r[8] * cz),
            )
            val pose = RigidPose(r, t)
            val pts = ArrayList<Float>()
            for (kz in 0..28) {
                val wz = 0.005 + kz * 0.0045
                val c0 = pose.worldToCamera(0.0, -0.18, wz)
                val c1 = pose.worldToCamera(0.0, 0.18, wz)
                val f0 = tNx * c0[0] + tNy * c0[1] + tNz * c0[2] + tDM
                val f1 = tNx * c1[0] + tNy * c1[1] + tNz * c1[2] + tDM
                if (f0 * f1 > 0.0 || f0 == f1) continue
                val u = f0 / (f0 - f1)
                val xc = c0[0] + u * (c1[0] - c0[0])
                val yc = c0[1] + u * (c1[1] - c0[1])
                val zc = c0[2] + u * (c1[2] - c0[2])
                if (zc < 0.08 || zc > 0.80) continue
                val rx = xc / zc; val ry = yc / zc
                val den = tNx * rx + tNy * ry + tNz
                if (den <= 0.05) continue
                val zr = (-rDM) / den
                pts.add((rx * zr).toFloat()); pts.add((ry * zr).toFloat()); pts.add(zr.toFloat())
            }
            if (pts.size >= 60) {
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts.toFloatArray()))
            }
        }
        assertTrue("Expected >= 40 flat-wall frames, got ${frames.size}", frames.size >= 40)
        assertNull(
            "Single flat vertical wall must be rejected even across a 90° camera sweep",
            VioLaserPlaneRefiner.refinePostGlobalBa(frames),
        )
    }

    @Test
    fun refinePostGlobalBaRejectsNarrowAzimuthSweepStraddlingSectorBins() {
        // 35° sweep (-32°..+3°) crosses 3 quantized 30° sector bins, but true azimuth span is < 60°!
        val frames = make36x36x79BoxOrbit(
            trueYawDeg = 14.0, trueRollDeg = -1.5, trueBaselineMm = 50.5,
            recYawDeg = 14.0, recRollDeg = -1.5, recBaselineMm = 54.2,
            azStartDeg = -32.0, azEndDeg = 3.0, nFrames = 48,
        )
        assertTrue("Expected >= 30 narrow-span frames, got ${frames.size}", frames.size >= 30)
        assertNull(
            "Narrow 35° sweep straddling 3 sector edges must be rejected by exact azimuth span gate",
            VioLaserPlaneRefiner.refinePostGlobalBa(frames),
        )
    }

    @Test
    fun refinePostGlobalBaRollsBackOrCapsExtremeUnphysicalBaselineBias() {
        // Extreme 28 mm baseline error (> 12 mm physical cap): must never emit a >12 mm jump
        // or a degraded residual — rolls back cleanly or stays strictly within physical caps.
        val frames = make36x36x79BoxOrbit(
            trueYawDeg = 14.0, trueRollDeg = -1.5, trueBaselineMm = 50.5,
            recYawDeg = 14.0, recRollDeg = -1.5, recBaselineMm = 78.5,
        )
        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        if (res != null) {
            val dDelta = kotlin.math.abs(res.refinedPlane.baselineMm - res.initialPlane.baselineMm)
            assertTrue("Baseline delta must never exceed 12 mm cap, got $dDelta", dDelta <= 12.0 + 1e-4)
            assertTrue(
                "Any accepted refinement must strictly improve cross-view residual",
                res.refinedErrorMm < res.initialErrorMm * 0.84,
            )
        }
    }

    @Test
    fun laserOnlyExporterPostBaRefinesBoardPlaneSessionOnlyWithoutTouchingDiskFile() {
        val frames = make36x36x79BoxOrbit(
            trueYawDeg = 14.0, trueRollDeg = -1.5, trueBaselineMm = 50.5,
            recYawDeg = 14.0, recRollDeg = -1.5, recBaselineMm = 54.2,
            nFrames = 84,
        )
        val tmpRoot = java.io.File.createTempFile("postba_board_purity_", "").apply { delete(); mkdirs() }
        try {
            val sessionDir = java.io.File(tmpRoot, "session").apply { mkdirs() }
            val filesDir = java.io.File(tmpRoot, "files").apply { mkdirs() }
            val laserDir = java.io.File(sessionDir, "laser").apply { mkdirs() }

            // Seed a Board-calibrated laser_plane.json matching the biased 54.2 mm capture plane.
            val yr = Math.toRadians(14.0); val rr = Math.toRadians(-1.5)
            val rNx = cos(yr) * cos(rr); val rNy = sin(rr); val rNz = sin(yr) * cos(rr)
            val boardFile = java.io.File(filesDir, "laser_plane.json")
            val boardJson = """{"normal": [$rNx, $rNy, $rNz], "d": -54.2, "rms": 0.45}"""
            boardFile.writeText(boardJson)

            val csvSb = StringBuilder(
                "frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance,reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,laser_cam_count,pose16,vio_pose16,jpeg\n",
            )
            for (fi in frames.indices) {
                val f = frames[fi]
                val r = f.pose.r; val t = f.pose.t
                val poseStr = "${r[0]} ${r[1]} ${r[2]} ${t[0]} ${r[3]} ${r[4]} ${r[5]} ${t[1]} ${r[6]} ${r[7]} ${r[8]} ${t[2]} 0 0 0 1"
                val nPts = f.pointsCamM.size / 3
                csvSb.append("$fi,${fi * 33_000_000L},1,0,0,0,0,0,0,0,0,240,0,700,700,320,240,2,$nPts,4.0,$nPts,,$poseStr,\n")
                val bb = java.nio.ByteBuffer.allocate(f.pointsCamM.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                for (v in f.pointsCamM) bb.putFloat(v * 1000f)
                java.io.File(laserDir, "f%05d.f32".format(fi)).writeBytes(bb.array())
            }
            java.io.File(sessionDir, "frames.csv").writeText(csvSb.toString())

            val res = LaserOnlyExporter.export(
                sessionDir = sessionDir,
                filesDir = filesDir,
                cnnPostProcessEnabled = false,
                planeRefinementEnabled = true,
                usingBoardCalibratedPlane = true,
                globalBaAccepted = true,
            )
            assertNotNull("Post-BA export should refine biased Board plane session-only", res.planeRefinedSummary)
            assertTrue("Summary must declare session-only", res.planeRefinedSummary!!.contains("session-only"))
            assertEquals("Expected ~-3.7 mm baseline correction", -3.7, res.planeBaselineDeltaMm, 1.5)
            assertEquals("Board laser_plane.json on disk MUST remain byte-for-byte untouched", boardJson, boardFile.readText())
        } finally {
            tmpRoot.deleteRecursively()
        }
    }

    @Test
    fun baAnchoredPostBaRefinerLocksExactBoxDepthAndEliminatesConvexCanyonBias() {
        // Coupled canyon shift (yaw -1.8° + baseline -6.0 mm): laser-only sharpness is flat along
        // this canyon on a convex box, while BA 3D landmarks pin absolute 1.000x depth uniquely!
        val trueYaw = 14.0
        val trueRoll = -1.5
        val trueBaseline = 50.5
        val frames = make36x36x79BoxOrbit(
            trueYawDeg = trueYaw, trueRollDeg = trueRoll, trueBaselineMm = trueBaseline,
            recYawDeg = 12.2, recRollDeg = -1.5, recBaselineMm = 44.5,
            nFrames = 96,
            wallRows = 120,
        )
        // Generate synthetic BA 3D surface points on the 36x36x79 mm box + tabletop with realistic
        // ±1.5 mm triangulation noise.
        val rng = java.util.Random(42L)
        val baList = ArrayList<Float>(12_000)
        val hBox = 0.018
        val topZ = 0.079
        fun addPt(x: Double, y: Double, z: Double) {
            baList.add((x + rng.nextGaussian() * 0.0012).toFloat())
            baList.add((y + rng.nextGaussian() * 0.0012).toFloat())
            baList.add((z + rng.nextGaussian() * 0.0012).toFloat())
        }
        for (kz in 0..26) {
            val z = kz * (topZ / 26.0)
            for (ks in -9..9) {
                val s = ks * (hBox / 9.0)
                addPt(hBox, s, z)
                addPt(-hBox, s, z)
                addPt(s, hBox, z)
                addPt(s, -hBox, z)
            }
        }
        for (kx in -8..8) {
            for (ky in -8..8) {
                addPt(kx * (hBox / 8.0), ky * (hBox / 8.0), topZ)
            }
        }
        for (kx in -14..14) {
            for (ky in -14..14) {
                val x = kx * 0.008; val y = ky * 0.008
                if (kotlin.math.abs(x) > hBox + 0.004 || kotlin.math.abs(y) > hBox + 0.004) {
                    addPt(x, y, 0.0)
                }
            }
        }
        val baPts = baList.toFloatArray()
        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames, baPointsWorldM = baPts)
        assertNotNull("Expected BA-anchored refiner to converge from coupled canyon bias", res)
        res!!
        assertTrue(
            "Expected >= 200 BA-laser anchors, got ${res.baAnchorHits}",
            res.baAnchorHits >= 200,
        )
        assertTrue(
            "Expected tight BA depth MAD < 3.5 mm, got ${res.baDepthMadMm}",
            res.baDepthMadMm.isFinite() && res.baDepthMadMm < 3.5,
        )
        assertEquals("Recovered baseline must lock to true 50.5 mm", trueBaseline, res.refinedPlane.baselineMm, 1.2)
        val yr = Math.toRadians(trueYaw); val rr = Math.toRadians(trueRoll)
        val tNx = cos(yr) * cos(rr); val tNy = sin(rr); val tNz = sin(yr) * cos(rr)
        val dotTrue = (tNx * res.refinedPlane.nx + tNy * res.refinedPlane.ny + tNz * res.refinedPlane.nz).coerceIn(-1.0, 1.0)
        val angErrDeg = Math.toDegrees(kotlin.math.acos(dotTrue))
        assertTrue("Recovered plane normal must match true within <= 0.5 deg (got $angErrDeg)", angErrDeg <= 0.5)
    }

    @Test
    fun readBaPointsPlyMetersParsesAsciiAndBinaryPly() {
        val tmp = java.io.File.createTempFile("ba_ply_test_", "").apply { delete(); mkdirs() }
        try {
            val ascii = java.io.File(tmp, "ascii.ply")
            val sb = StringBuilder(
                "ply\nformat ascii 1.0\nelement vertex 12\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
            )
            for (i in 0 until 12) {
                sb.append("${i * 0.1f} ${i * 0.2f} ${i * 0.3f} 0 230 255\n")
            }
            ascii.writeText(sb.toString())
            val pa = LaserOnlyExporter.readBaPointsPlyMeters(ascii)
            assertNotNull(pa)
            assertEquals(36, pa!!.size)
            assertEquals(0.5f, pa[5 * 3], 1e-5f)
            assertEquals(1.5f, pa[5 * 3 + 2], 1e-5f)

            val bin = java.io.File(tmp, "bin.ply")
            val hdr = "ply\nformat binary_little_endian 1.0\nelement vertex 12\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            val bb = java.nio.ByteBuffer.allocate(12 * 15).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until 12) {
                bb.putFloat(i * 0.1f); bb.putFloat(i * 0.2f); bb.putFloat(i * 0.3f)
                bb.put(0); bb.put(230.toByte()); bb.put(255.toByte())
            }
            bin.writeBytes(hdr.toByteArray(Charsets.US_ASCII) + bb.array())
            val pb = LaserOnlyExporter.readBaPointsPlyMeters(bin)
            assertNotNull(pb)
            assertEquals(36, pb!!.size)
            assertEquals(0.7f, pb[7 * 3], 1e-5f)
            assertEquals(2.1f, pb[7 * 3 + 2], 1e-5f)
        } finally {
            tmp.deleteRecursively()
        }
    }

    @Test
    fun baAnchoredRefinerLocksRealFold5Cube130756WhenPresent() {
        val dir = java.io.File("/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/scratch/session_20261220-130756")
        val laserDir = java.io.File(dir, "laser_sub")
        val baPly = java.io.File(dir, "ba_object_points.ply")
        org.junit.Assume.assumeTrue(
            dir.isDirectory && java.io.File(dir, "frames.csv").isFile && laserDir.isDirectory && baPly.isFile,
        )
        val baPts = LaserOnlyExporter.readBaPointsPlyMeters(baPly)
        assertNotNull("Expected real 130756 ba_object_points.ply to parse", baPts)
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
                val vp = cols.getOrNull(iVio)?.trim()?.split(Regex("[\\s;]+")) ?: continue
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
        val resRec = VioLaserPlaneRefiner.refinePostGlobalBa(frames, baPointsWorldM = baPts)
        val msRec = (System.nanoTime() - t0) / 1e6
        println("Real 130756 (recorded) BA-anchored refiner in %.1f ms: %s".format(msRec, resRec))
        if (resRec != null) {
            assertTrue("Expected >= 500 BA anchors on 130756, got ${resRec.baAnchorHits}", resRec.baAnchorHits >= 500)
            assertTrue(
                "BA-anchored baseline on 130756 must stay near ~44-47 mm (no convex bloat!), got ${resRec.refinedPlane.baselineMm}",
                resRec.refinedPlane.baselineMm in 43.5..47.5,
            )
            assertTrue("Expected BA depth MAD < 6.0 mm, got ${resRec.baDepthMadMm}", resRec.baDepthMadMm < 6.0)
        }

        // Poison initial plane along the convex-canyon direction (B = 39.5 mm, yaw shifted -1.0 deg):
        // BA-anchored refiner must pull it straight back to ~44-47 mm!
        val initP = VioLaserPlaneRefiner.fitInitialPlaneMm(frames)!!
        val aRad = Math.toRadians(-1.0)
        val e1x = -initP.nz; val e1z = initP.nx
        val e1l = sqrt(e1x * e1x + e1z * e1z)
        val pNx = cos(aRad) * initP.nx + sin(aRad) * (e1x / e1l)
        val pNy = cos(aRad) * initP.ny
        val pNz = cos(aRad) * initP.nz + sin(aRad) * (e1z / e1l)
        val pl = sqrt(pNx * pNx + pNy * pNy + pNz * pNz)
        val canyonPoisoned = AutoLaserPlane.PlaneModel(
            nx = pNx / pl, ny = pNy / pl, nz = pNz / pl, dMm = -39.5,
            residualMadMm = 1.0, inlierCount = 1000, zSpanMm = 200.0, source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        val poisonedFrames = frames.map { f ->
            VioLaserPlaneRefiner.InputFrame(f.pose, VioLaserPlaneRefiner.reprojectFramePointsMeters(f.pointsCamM, canyonPoisoned))
        }
        val t1 = System.nanoTime()
        val resHeal = VioLaserPlaneRefiner.refinePostGlobalBa(poisonedFrames, baPointsWorldM = baPts)
        val msHeal = (System.nanoTime() - t1) / 1e6
        println("Real 130756 (canyon-poisoned 39.5mm) BA-anchored refiner in %.1f ms: %s".format(msHeal, resHeal))
        assertNotNull("BA-anchored refiner must heal canyon-poisoned 39.5 mm plane on 130756", resHeal)
        resHeal!!
        assertTrue("Expected >= 500 BA anchors, got ${resHeal.baAnchorHits}", resHeal.baAnchorHits >= 500)
        assertTrue(
            "Healed baseline must snap back to ~43.5..47.5 mm (got ${resHeal.refinedPlane.baselineMm})",
            resHeal.refinedPlane.baselineMm in 43.5..47.5,
        )
        assertTrue("Expected BA depth MAD < 6.0 mm (got ${resHeal.baDepthMadMm})", resHeal.baDepthMadMm < 6.0)
    }

    @Test
    fun rollingShutterTwistInvertsAndReprojectsLaserPointsWithoutPlaneShear() {
        val twist = LaserRollingShutter.FrameTwist.create(
            skewSec = 0.0155,
            omegaX = 0.85,
            omegaY = -1.45,
            omegaZ = 0.42,
            velX = -0.22,
            velY = 0.14,
            velZ = 0.31,
            fy = 1330.4,
            cy = 725.2,
            frameHeight = 1440,
            dist = doubleArrayOf(0.08, -0.14, 0.0005, -0.0004, 0.04),
        )
        assertNotNull("Expected valid FrameTwist", twist)
        twist!!

        val yawRad = Math.toRadians(2.4)
        val plane = AutoLaserPlane.PlaneModel(
            nx = cos(yawRad),
            ny = 0.012,
            nz = sin(yawRad),
            dMm = -52.2,
            residualMadMm = 0.3,
            inlierCount = 200,
            zSpanMm = 200.0,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        val pLen = sqrt(plane.nx * plane.nx + plane.ny * plane.ny + plane.nz * plane.nz)
        val pNx = plane.nx / pLen
        val pNy = plane.ny / pLen
        val pNz = plane.nz / pLen
        val pDM = (plane.dMm / pLen) * 0.001

        val n = 40
        val midPtsM = FloatArray(n * 3)
        val fwd = DoubleArray(3)
        val inv = DoubleArray(4)
        for (i in 0 until n) {
            val ry = -0.36 + 0.72 * (i.toDouble() / (n - 1))
            val zTv = 0.24 + 0.12 * (i.toDouble() / (n - 1))
            val rx = -(pDM / zTv + pNy * ry + pNz) / pNx
            val pxTv = rx * zTv
            val pyTv = ry * zTv
            val dt = twist.rowDtFromPreRsNorm(rx, ry)
            twist.forwardPreRsToMid(pxTv, pyTv, zTv, dt, 1.0, fwd)
            assertTrue(twist.invertMidToPreRs(fwd[0], fwd[1], fwd[2], 1.0, inv))
            assertEquals("pxTv round-trip", pxTv, inv[0], 1e-6)
            assertEquals("pyTv round-trip", pyTv, inv[1], 1e-6)
            assertEquals("pzTv round-trip", zTv, inv[2], 1e-6)
            midPtsM[i * 3] = fwd[0].toFloat()
            midPtsM[i * 3 + 1] = fwd[1].toFloat()
            midPtsM[i * 3 + 2] = fwd[2].toFloat()
        }

        // Reprojecting RS-unskewed points back onto their own true plane WITH rsTwist must be an identity (< 0.02 mm),
        // whereas naive non-RS reprojection onto the same plane introduces multi-millimetre RS shear!
        val reprojWithRs = VioLaserPlaneRefiner.reprojectFramePointsMeters(midPtsM, plane, rsTwist = twist)
        val reprojNaive = VioLaserPlaneRefiner.reprojectFramePointsMeters(midPtsM, plane, rsTwist = null)
        var maxRsErrMm = 0.0
        var maxNaiveErrMm = 0.0
        for (i in 0 until n) {
            val dx = (reprojWithRs[i * 3] - midPtsM[i * 3]) * 1000.0
            val dy = (reprojWithRs[i * 3 + 1] - midPtsM[i * 3 + 1]) * 1000.0
            val dz = (reprojWithRs[i * 3 + 2] - midPtsM[i * 3 + 2]) * 1000.0
            maxRsErrMm = maxOf(maxRsErrMm, sqrt(dx * dx + dy * dy + dz * dz))

            val ndx = (reprojNaive[i * 3] - midPtsM[i * 3]) * 1000.0
            val ndy = (reprojNaive[i * 3 + 1] - midPtsM[i * 3 + 1]) * 1000.0
            val ndz = (reprojNaive[i * 3 + 2] - midPtsM[i * 3 + 2]) * 1000.0
            maxNaiveErrMm = maxOf(maxNaiveErrMm, sqrt(ndx * ndx + ndy * ndy + ndz * ndz))
        }
        assertTrue("RS-aware reprojection onto own plane must stay < 0.05 mm, got $maxRsErrMm mm", maxRsErrMm < 0.05)
        assertTrue("Naive non-RS reprojection under 1.45 rad/s yaw pan should shear > 2.0 mm, got $maxNaiveErrMm mm", maxNaiveErrMm > 2.0)

        // fitInitialPlaneMm must also invert RS twist so the fitted initial plane matches the true rigid plane!
        val identPose = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        val fitWithRs = VioLaserPlaneRefiner.fitInitialPlaneMm(
            List(4) { VioLaserPlaneRefiner.InputFrame(identPose, midPtsM, rsTwist = twist) },
        )
        assertNotNull(fitWithRs)
        assertEquals(plane.baselineMm, fitWithRs!!.baselineMm, 0.15)
        assertTrue("Expected near-zero plane fit MAD with RS inversion, got ${fitWithRs.residualMadMm}", fitWithRs.residualMadMm < 0.05)
    }
}
