package com.rawmechatronics.easyscanner

import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class LaserSweepLoopCloserTest {

    /** Look-at world->camera pose from camera position [eye] looking toward [target] with world +Y up. */
    private fun lookAtPose(eye: DoubleArray, target: DoubleArray = doubleArrayOf(0.0, 0.0, 0.0)): RigidPose {
        var zx = target[0] - eye[0]
        var zy = target[1] - eye[1]
        var zz = target[2] - eye[2]
        val zLen = sqrt(zx * zx + zy * zy + zz * zz)
        zx /= zLen; zy /= zLen; zz /= zLen
        // Right = forward x worldUp (0,1,0) -> (zy*0 - zz*1, zz*0 - zx*0, zx*1 - zy*0) = (-zz, 0, zx)
        var xx = -zz; var xy = 0.0; var xz = zx
        val xLen = sqrt(xx * xx + xy * xy + xz * xz).coerceAtLeast(1e-9)
        xx /= xLen; xy /= xLen; xz /= xLen
        // Down (camera +Y) = forward x right
        val yx = zy * xz - zz * xy
        val yy = zz * xx - zx * xz
        val yz = zx * xy - zy * xx
        val r = doubleArrayOf(
            xx, xy, xz,
            yx, yy, yz,
            zx, zy, zz,
        )
        val t = doubleArrayOf(
            -(r[0] * eye[0] + r[1] * eye[1] + r[2] * eye[2]),
            -(r[3] * eye[0] + r[4] * eye[1] + r[5] * eye[2]),
            -(r[6] * eye[0] + r[7] * eye[1] + r[8] * eye[2]),
        )
        return RigidPose(r, t)
    }

    /** A 3D box `[±hx, ±hy, ±hz]` with a recessed notch on one corner for strong 6-DoF lock. */
    private fun sampleBoxSurface(): List<Pair<DoubleArray, DoubleArray>> {
        val pts = ArrayList<Pair<DoubleArray, DoubleArray>>()
        val hx = 0.060; val hy = 0.055; val hz = 0.045
        val step = 0.005
        fun addFace(uMin: Double, uMax: Double, vMin: Double, vMax: Double, makePt: (Double, Double) -> DoubleArray, n: DoubleArray) {
            var u = uMin
            while (u <= uMax + 1e-9) {
                var v = vMin
                while (v <= vMax + 1e-9) {
                    pts.add(makePt(u, v) to n)
                    v += step
                }
                u += step
            }
        }
        // 4 vertical faces + top + bottom + a protruding ridge along +X face
        addFace(-hy, hy, -hz, hz, { y, z -> doubleArrayOf(hx, y, z) }, doubleArrayOf(1.0, 0.0, 0.0))
        addFace(-hy, hy, -hz, hz, { y, z -> doubleArrayOf(-hx, y, z) }, doubleArrayOf(-1.0, 0.0, 0.0))
        addFace(-hx, hx, -hy, hy, { x, y -> doubleArrayOf(x, y, hz) }, doubleArrayOf(0.0, 0.0, 1.0))
        addFace(-hx, hx, -hy, hy, { x, y -> doubleArrayOf(x, y, -hz) }, doubleArrayOf(0.0, 0.0, -1.0))
        addFace(-hx, hx, -hz, hz, { x, z -> doubleArrayOf(x, hy, z) }, doubleArrayOf(0.0, 1.0, 0.0))
        // Asymmetric step rib on +X/+Z corner to break 180° symmetry
        addFace(-0.025, 0.025, 0.0, 0.020, { y, d -> doubleArrayOf(hx + d, y, hz + 0.015) }, doubleArrayOf(0.0, 0.0, 1.0))
        addFace(-0.025, 0.025, 0.0, 0.015, { y, d -> doubleArrayOf(hx + 0.020, y, hz + d) }, doubleArrayOf(1.0, 0.0, 0.0))
        return pts
    }

    /** Projects visible points of [surface] in camera frame around a sweeping vertical laser slice. */
    private fun simulateLaserFrame(
        truePose: RigidPose,
        surface: List<Pair<DoubleArray, DoubleArray>>,
        sliceCenterXCam: Double,
        sliceHalfWidthM: Double = 0.022,
    ): FloatArray {
        val r = truePose.r
        val t = truePose.t
        val eye = truePose.cameraCentre()
        val buf = ArrayList<Float>()
        for ((p, n) in surface) {
            // Visible if surface normal faces camera
            val vx = eye[0] - p[0]; val vy = eye[1] - p[1]; val vz = eye[2] - p[2]
            if (vx * n[0] + vy * n[1] + vz * n[2] <= 0.02) continue
            val cx = r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + t[0]
            val cy = r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + t[1]
            val cz = r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + t[2]
            if (cz < 0.12 || cz > 0.90) continue
            if (abs(cx - sliceCenterXCam) <= sliceHalfWidthM) {
                buf.add(cx.toFloat())
                buf.add(cy.toFloat())
                buf.add(cz.toFloat())
            }
        }
        return buf.toFloatArray()
    }

    /** Injects smooth cumulative VIO drift along the trajectory (world-frame shift + small rotation). */
    private fun applyDrift(truePose: RigidPose, frac: Double, maxShiftM: DoubleArray, maxRotRad: DoubleArray): RigidPose {
        val rx = maxRotRad[0] * frac
        val ry = maxRotRad[1] * frac
        val rz = maxRotRad[2] * frac
        val th = sqrt(rx * rx + ry * ry + rz * rz)
        val dR = if (th < 1e-12) {
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        } else {
            val kx = rx / th; val ky = ry / th; val kz = rz / th
            val c = cos(th); val s = sin(th); val v = 1.0 - c
            doubleArrayOf(
                c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
                ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
                kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v,
            )
        }
        val dt = doubleArrayOf(maxShiftM[0] * frac, maxShiftM[1] * frac, maxShiftM[2] * frac)
        return LaserIcp.applyWorldCorrection(truePose, dR, dt)
    }

    private fun buildDrifted390Orbit(): Pair<List<RigidPose>, List<LaserSweepLoopCloser.InputFrame>> {
        val surface = sampleBoxSurface()
        val nFrames = 130
        val radius = 0.36
        val truePoses = ArrayList<RigidPose>(nFrames)
        val driftedFrames = ArrayList<LaserSweepLoopCloser.InputFrame>(nFrames)
        for (i in 0 until nFrames) {
            val frac = i.toDouble() / (nFrames - 1)
            val ang = Math.toRadians(frac * 410.0) // full 360° + 50° overlap revisit
            val eyeY = 0.08 + 0.025 * sin(ang * 2.0)
            val eye = doubleArrayOf(radius * cos(ang), eyeY, radius * sin(ang))
            val truePose = lookAtPose(eye)
            // Sweep laser slightly back and forth across the face as camera orbits.
            val sliceX = 0.045 * sin(i * 0.45)
            val pts = simulateLaserFrame(truePose, surface, sliceX, sliceHalfWidthM = 0.028)
            val driftedPose = applyDrift(
                truePose,
                frac,
                maxShiftM = doubleArrayOf(0.012, -0.006, 0.009), // ~16 mm cumulative 360° drift
                maxRotRad = doubleArrayOf(0.015, 0.035, -0.012), // ~2.4° cumulative drift
            )
            truePoses.add(truePose)
            driftedFrames.add(LaserSweepLoopCloser.InputFrame(driftedPose, pts))
        }
        return truePoses to driftedFrames
    }

    private fun meanCameraCentreErrorMm(poses: List<RigidPose>, truth: List<RigidPose>): Double {
        var sum = 0.0
        for (i in poses.indices) {
            sum += LaserIcp.translationDeltaM(poses[i], truth[i]) * 1000.0
        }
        return sum / poses.size
    }

    private fun meanObjectPointErrorMm(
        frames: List<LaserSweepLoopCloser.InputFrame>,
        truthPoses: List<RigidPose>,
    ): Double {
        var sum = 0.0
        var count = 0
        for (fi in frames.indices) {
            val pts = frames[fi].pointsCamM
            val pEst = frames[fi].pose
            val pTrue = truthPoses[fi]
            var k = 0
            while (k + 2 < pts.size) {
                val x = pts[k].toDouble(); val y = pts[k + 1].toDouble(); val z = pts[k + 2].toDouble()
                val wEst = pEst.cameraToWorld(x, y, z)
                val wTrue = pTrue.cameraToWorld(x, y, z)
                val dx = wEst[0] - wTrue[0]; val dy = wEst[1] - wTrue[1]; val dz = wEst[2] - wTrue[2]
                sum += sqrt(dx * dx + dy * dy + dz * dz) * 1000.0
                count++
                k += 15 // subsample every 5th point for speed
            }
        }
        return sum / max(1, count)
    }

    @Test
    fun closes360DegreeDriftSeamOnRigid3dObject() {
        val (truePoses, driftedFrames) = buildDrifted390Orbit()
        val beforeTrajErrMm = meanCameraCentreErrorMm(driftedFrames.map { it.pose }, truePoses)
        val beforeCloudErrMm = meanObjectPointErrorMm(driftedFrames, truePoses)

        val result = LaserSweepLoopCloser.refine(driftedFrames)
        assertNotNull("Expected tag-free loop closure to close 360° orbit seam", result)
        result!!
        assertTrue("Expected >= 1 loop edge, got ${result.loopEdgesAccepted}", result.loopEdgesAccepted >= 1)
        assertTrue(
            "Expected loop error to collapse (initial=${result.initialLoopErrorMm}mm, final=${result.finalLoopErrorMm}mm)",
            result.finalLoopErrorMm < 1.8 && result.finalLoopErrorMm < result.initialLoopErrorMm * 0.35,
        )

        val afterTrajErrMm = meanCameraCentreErrorMm(result.refinedFrames.map { it.pose }, truePoses)
        val afterCloudErrMm = meanObjectPointErrorMm(result.refinedFrames, truePoses)
        val beforeEndErrMm = LaserIcp.translationDeltaM(driftedFrames.last().pose, truePoses.last()) * 1000.0
        val afterEndErrMm = LaserIcp.translationDeltaM(result.refinedFrames.last().pose, truePoses.last()) * 1000.0
        assertTrue(
            "Expected 3D object surface error to drop sharply (before=${beforeCloudErrMm}mm, after=${afterCloudErrMm}mm)",
            afterCloudErrMm < beforeCloudErrMm * 0.55 && afterCloudErrMm < 4.5,
        )
        assertTrue(
            "Expected closing seam error to collapse (before=${beforeEndErrMm}mm, after=${afterEndErrMm}mm)",
            afterEndErrMm < beforeEndErrMm * 0.35,
        )
        assertTrue(
            "Expected mean trajectory error to improve (before=${beforeTrajErrMm}mm, after=${afterTrajErrMm}mm)",
            afterTrajErrMm < beforeTrajErrMm * 0.75,
        )

        // Verify smooth per-frame interpolation (no chunk-boundary discontinuities).
        var maxStepDiffMm = 0.0
        for (i in 1 until result.refinedFrames.size) {
            val origStep = LaserIcp.translationDeltaM(driftedFrames[i - 1].pose, driftedFrames[i].pose)
            val newStep = LaserIcp.translationDeltaM(result.refinedFrames[i - 1].pose, result.refinedFrames[i].pose)
            maxStepDiffMm = max(maxStepDiffMm, abs(newStep - origStep) * 1000.0)
        }
        assertTrue("Unexpected chunk-boundary jump: ${maxStepDiffMm}mm", maxStepDiffMm < 2.0)
    }

    @Test
    fun rejectsLateralSlideOnFeaturelessFlatWall() {
        // Pure flat plane z = 0 scanned in two overlapping passes with lateral X drift:
        // normal diversity gate must refuse to create a sliding loop edge.
        val wall = ArrayList<Pair<DoubleArray, DoubleArray>>()
        var x = -0.15
        while (x <= 0.15) {
            var y = -0.10
            while (y <= 0.10) {
                wall.add(doubleArrayOf(x, y, 0.0) to doubleArrayOf(0.0, 0.0, 1.0))
                y += 0.006
            }
            x += 0.006
        }
        val frames = ArrayList<LaserSweepLoopCloser.InputFrame>()
        val n = 60
        for (i in 0 until n) {
            val t = i.toDouble() / (n - 1)
            // Sweep left -> right -> left across flat wall
            val camX = -0.08 + 0.16 * (1.0 - abs(2.0 * t - 1.0))
            val truePose = lookAtPose(doubleArrayOf(camX, 0.0, 0.35), doubleArrayOf(camX, 0.0, 0.0))
            val pts = simulateLaserFrame(truePose, wall, sliceCenterXCam = 0.0, sliceHalfWidthM = 0.035)
            val driftedPose = applyDrift(truePose, t, doubleArrayOf(0.014, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 0.0))
            frames.add(LaserSweepLoopCloser.InputFrame(driftedPose, pts))
        }
        val res = LaserSweepLoopCloser.refine(frames)
        assertNull("Flat wall without 3D corners/edges should not accept sliding loop edges", res)
    }

    @Test
    fun noOpOnPartialOneSidedSweep() {
        val surface = sampleBoxSurface()
        val nFrames = 48
        val radius = 0.36
        val frames = ArrayList<LaserSweepLoopCloser.InputFrame>(nFrames)
        for (i in 0 until nFrames) {
            val frac = i.toDouble() / (nFrames - 1)
            val ang = Math.toRadians(frac * 95.0) // single 95° sweep, no revisit
            val eye = doubleArrayOf(radius * cos(ang), 0.06, radius * sin(ang))
            val pose = lookAtPose(eye)
            val pts = simulateLaserFrame(pose, surface, 0.02 * sin(i * 0.4), sliceHalfWidthM = 0.025)
            frames.add(LaserSweepLoopCloser.InputFrame(pose, pts))
        }
        val res = LaserSweepLoopCloser.refine(frames)
        assertNull("Clean single-pass partial sweep with zero drift should not be altered", res)
    }

    @Test
    fun neverSnapsFrontAndBackOfThinPlate() {
        // 12 mm thin plate with a small 3D boss on both sides, scanned from front (z > 0)
        // and back (z < 0) with 180° opposite viewing directions. Viewing-hemisphere & normal
        // orientation gates must refuse to pair the back pass onto the front pass.
        val plate = ArrayList<Pair<DoubleArray, DoubleArray>>()
        var x = -0.07
        while (x <= 0.07) {
            var y = -0.05
            while (y <= 0.05) {
                val boss = if (abs(x) < 0.025 && abs(y) < 0.025) 0.008 else 0.0
                plate.add(doubleArrayOf(x, y, 0.006 + boss) to doubleArrayOf(0.0, 0.0, 1.0))
                plate.add(doubleArrayOf(x, y, -0.006 - boss) to doubleArrayOf(0.0, 0.0, -1.0))
                y += 0.005
            }
            x += 0.005
        }
        val frames = ArrayList<LaserSweepLoopCloser.InputFrame>()
        val nHalf = 36
        // Pass 1: front hemisphere (~-25°..+25° around +Z)
        for (i in 0 until nHalf) {
            val a = Math.toRadians(-25.0 + 50.0 * i / (nHalf - 1))
            val pose = lookAtPose(doubleArrayOf(0.32 * sin(a), 0.03, 0.32 * cos(a)))
            val pts = simulateLaserFrame(pose, plate, sliceCenterXCam = 0.0, sliceHalfWidthM = 0.04)
            frames.add(LaserSweepLoopCloser.InputFrame(pose, pts))
        }
        // Pass 2: back hemisphere (~155°..205° around -Z) with 12 mm drift
        for (i in 0 until nHalf) {
            val a = Math.toRadians(155.0 + 50.0 * i / (nHalf - 1))
            val truePose = lookAtPose(doubleArrayOf(0.32 * sin(a), 0.03, 0.32 * cos(a)))
            val pts = simulateLaserFrame(truePose, plate, sliceCenterXCam = 0.0, sliceHalfWidthM = 0.04)
            val driftedPose = applyDrift(truePose, 1.0, doubleArrayOf(0.0, 0.0, 0.012), doubleArrayOf(0.0, 0.0, 0.0))
            frames.add(LaserSweepLoopCloser.InputFrame(driftedPose, pts))
        }
        val res = LaserSweepLoopCloser.refine(frames)
        assertNull("Front and back sides of a thin plate must never be falsely snapped together", res)
    }

    @Test
    fun laserOnlyExporterRespectsLoopClosureOption() {
        val (_, driftedFrames) = buildDrifted390Orbit()
        val root = java.nio.file.Files.createTempDirectory("laser-lc-test").toFile()
        try {
            val sessionDir = File(root, "session-test").apply { mkdirs() }
            val laserDir = File(sessionDir, "laser").apply { mkdirs() }
            val filesDir = File(root, "files").apply { mkdirs() }

            val csv = StringBuilder("frame,pose16,vio_pose16\n")
            driftedFrames.forEachIndexed { idx, f ->
                val p = f.pose
                val p16 = String.format(
                    Locale.US,
                    "%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f 0 0 0 1",
                    p.r[0], p.r[1], p.r[2], p.t[0],
                    p.r[3], p.r[4], p.r[5], p.t[1],
                    p.r[6], p.r[7], p.r[8], p.t[2],
                )
                csv.append("$idx,,$p16\n")
                val f32 = File(laserDir, "f%05d.f32".format(idx))
                val bb = ByteBuffer.allocate(f.pointsCamM.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                for (v in f.pointsCamM) bb.putFloat(v * 1000f) // .f32 stores millimetres
                FileOutputStream(f32).use { it.write(bb.array()) }
            }
            File(sessionDir, "frames.csv").writeText(csv.toString())

            val offRes = LaserOnlyExporter.export(sessionDir, filesDir, loopClosureEnabled = false)
            assertNull("Loop closure summary must be null when option is OFF", offRes.loopClosureSummary)
            assertNull("Destructive post-hoc plane warping must be OFF by default", offRes.planeRefinedSummary)

            val onRes = LaserOnlyExporter.export(sessionDir, filesDir, loopClosureEnabled = true)
            assertNull("Destructive post-hoc plane warping must stay OFF by default", onRes.planeRefinedSummary)
            assertNotNull("Loop closure summary must be populated when option is ON", onRes.loopClosureSummary)
            assertTrue(
                "Unexpected loop closure summary: ${onRes.loopClosureSummary}",
                onRes.loopClosureSummary!!.contains("seams closed"),
            )
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun closesLarge45mmDriftOnTabletopBoxOrbit() {
        // Simulates a real handheld 360° orbit around a small rectangular cardboard container
        // sitting on a larger flat table with ~45 mm cumulative VIO drift (mostly vertical + XY).
        // Tests dense uniform voxel downsampling, tabletop-dominated normal diversity, and 3-stage
        // normal-compatible coarse-to-fine ICP pull-in.
        val scene = ArrayList<Pair<DoubleArray, DoubleArray>>()
        val step = 0.004
        fun addFace(uMin: Double, uMax: Double, vMin: Double, vMax: Double, makePt: (Double, Double) -> DoubleArray, n: DoubleArray) {
            var u = uMin
            while (u <= uMax + 1e-9) {
                var v = vMin
                while (v <= vMax + 1e-9) {
                    scene.add(makePt(u, v) to n)
                    v += step
                }
                u += step
            }
        }
        // Flat tabletop (y = -0.045, 28 cm x 28 cm) dominates normal count, just like a real desk scan.
        addFace(-0.14, 0.14, -0.14, 0.14, { x, z -> doubleArrayOf(x, -0.045, z) }, doubleArrayOf(0.0, 1.0, 0.0))
        // Small 8 cm x 8 cm x 6 cm rectangular cardboard container sitting on the table.
        val hx = 0.040; val hz = 0.030; val yBot = -0.045; val yTop = 0.035
        addFace(yBot, yTop, -hz, hz, { y, z -> doubleArrayOf(hx, y, z) }, doubleArrayOf(1.0, 0.0, 0.0))
        addFace(yBot, yTop, -hz, hz, { y, z -> doubleArrayOf(-hx, y, z) }, doubleArrayOf(-1.0, 0.0, 0.0))
        addFace(-hx, hx, yBot, yTop, { x, y -> doubleArrayOf(x, y, hz) }, doubleArrayOf(0.0, 0.0, 1.0))
        addFace(-hx, hx, yBot, yTop, { x, y -> doubleArrayOf(x, y, -hz) }, doubleArrayOf(0.0, 0.0, -1.0))
        addFace(-hx, hx, -hz, hz, { x, z -> doubleArrayOf(x, yTop, z) }, doubleArrayOf(0.0, 1.0, 0.0))

        val nFrames = 180
        val radius = 0.30
        val truePoses = ArrayList<RigidPose>(nFrames)
        val driftedFrames = ArrayList<LaserSweepLoopCloser.InputFrame>(nFrames)
        for (i in 0 until nFrames) {
            val frac = i.toDouble() / (nFrames - 1)
            val ang = Math.toRadians(frac * 405.0) // full 360° + 45° return overlap
            val eye = doubleArrayOf(radius * cos(ang), 0.14, radius * sin(ang))
            val truePose = lookAtPose(eye, doubleArrayOf(0.0, -0.01, 0.0))
            val sliceX = 0.06 * sin(i * 0.37)
            val pts = simulateLaserFrame(truePose, scene, sliceX, sliceHalfWidthM = 0.032)
            // ~44 mm cumulative drift (vertical Y = -35 mm, X = +18 mm, Z = -20 mm) + 4.5° rotation drift
            val driftedPose = applyDrift(
                truePose,
                frac,
                maxShiftM = doubleArrayOf(0.018, -0.035, -0.020),
                maxRotRad = doubleArrayOf(0.03, 0.06, -0.03),
            )
            truePoses.add(truePose)
            driftedFrames.add(LaserSweepLoopCloser.InputFrame(driftedPose, pts))
        }

        val beforeEndErrMm = LaserIcp.translationDeltaM(driftedFrames.last().pose, truePoses.last()) * 1000.0
        val res = LaserSweepLoopCloser.refine(driftedFrames)
        assertNotNull("Expected loop closure to close 45 mm tabletop-box 360° orbit drift", res)
        res!!
        val afterEndErrMm = LaserIcp.translationDeltaM(res.refinedFrames.last().pose, truePoses.last()) * 1000.0
        assertTrue(
            "Expected closing seam residual to collapse (initial=${res.initialLoopErrorMm}mm, final=${res.finalLoopErrorMm}mm)",
            res.finalLoopErrorMm < 3.5 && res.finalLoopErrorMm < res.initialLoopErrorMm * 0.30,
        )
        assertTrue(
            "Expected 360° return pose error to drop sharply (before=${beforeEndErrMm}mm, after=${afterEndErrMm}mm)",
            afterEndErrMm < beforeEndErrMm * 0.35,
        )
    }

    @Test
    fun repairsVioTeleportJumpsAndAlignsStaggeredBoxWalls() {
        // Reproduces the real-world Fold5 failure mode on a 250° partial orbit around a small
        // 50 mm x 50 mm cardboard box on a flat desk: SuperVINS emits sudden ±15..19 mm single-frame
        // translation teleports (dt = 16.7..33.3 ms) interspersed with legitimate 140 ms frame-drop
        // gaps. Stage A must repair the teleports without flagging the slow frame-drop gaps,
        // collapse the staggered walls, and preserve true metric box dimensions with zero shrinkage.
        val scene = ArrayList<Pair<DoubleArray, DoubleArray>>()
        val step = 0.004
        fun addFace(uMin: Double, uMax: Double, vMin: Double, vMax: Double, makePt: (Double, Double) -> DoubleArray, n: DoubleArray) {
            var u = uMin
            while (u <= uMax + 1e-9) {
                var v = vMin
                while (v <= vMax + 1e-9) {
                    scene.add(makePt(u, v) to n)
                    v += step
                }
                u += step
            }
        }
        addFace(-0.13, 0.13, -0.13, 0.13, { x, z -> doubleArrayOf(x, -0.04, z) }, doubleArrayOf(0.0, 1.0, 0.0))
        val hx = 0.025; val hz = 0.025; val yBot = -0.04; val yTop = 0.03
        addFace(yBot, yTop, -hz, hz, { y, z -> doubleArrayOf(hx, y, z) }, doubleArrayOf(1.0, 0.0, 0.0))
        addFace(yBot, yTop, -hz, hz, { y, z -> doubleArrayOf(-hx, y, z) }, doubleArrayOf(-1.0, 0.0, 0.0))
        addFace(-hx, hx, yBot, yTop, { x, y -> doubleArrayOf(x, y, hz) }, doubleArrayOf(0.0, 0.0, 1.0))
        addFace(-hx, hx, yBot, yTop, { x, y -> doubleArrayOf(x, y, -hz) }, doubleArrayOf(0.0, 0.0, -1.0))
        addFace(-hx, hx, -hz, hz, { x, z -> doubleArrayOf(x, yTop, z) }, doubleArrayOf(0.0, 1.0, 0.0))

        val nFrames = 240
        val radius = 0.22
        val truePoses = ArrayList<RigidPose>(nFrames)
        val corruptedFrames = ArrayList<LaserSweepLoopCloser.InputFrame>(nFrames)
        var tSec = 0.0
        var shiftX = 0.0; var shiftY = 0.0; var shiftZ = 0.0
        for (i in 0 until nFrames) {
            // Realistic ~22 Hz laser capture (matches real Fold5 1318 frames / 60 s), with one
            // legitimate 140 ms pause gap at frame 90 (must NOT be flagged as a teleport jump)
            // and three sudden ~18 mm single-frame VIO teleports in 33 ms.
            val isTeleportFrame = (i == 55 || i == 125 || i == 185)
            tSec += when {
                i == 90 -> 0.140
                isTeleportFrame -> 0.033
                else -> 0.045
            }
            when (i) {
                55 -> { shiftX += 0.015; shiftY -= 0.008; shiftZ += 0.009 }
                125 -> { shiftX -= 0.012; shiftY += 0.012; shiftZ -= 0.011 }
                185 -> { shiftX += 0.011; shiftY -= 0.011; shiftZ += 0.013 }
            }
            val frac = i.toDouble() / (nFrames - 1)
            val ang = Math.toRadians(frac * 200.0) // 200° partial orbit (~0.83°/frame, no 360° revisit)
            val eye = doubleArrayOf(radius * cos(ang), 0.12, radius * sin(ang))
            val truePose = lookAtPose(eye, doubleArrayOf(0.0, -0.005, 0.0))
            val pts = simulateLaserFrame(truePose, scene, 0.03 * sin(i * 0.41), sliceHalfWidthM = 0.030)
            val jumpedPose = LaserIcp.applyWorldCorrection(
                truePose,
                doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                doubleArrayOf(shiftX, shiftY, shiftZ),
            )
            truePoses.add(truePose)
            corruptedFrames.add(LaserSweepLoopCloser.InputFrame(jumpedPose, pts, timestampSec = tSec))
        }

        val beforeCloudErrMm = meanObjectPointErrorMm(corruptedFrames, truePoses)
        val res = LaserSweepLoopCloser.refine(corruptedFrames)
        assertNotNull("Expected Stage A local strip alignment to repair VIO teleport jumps", res)
        res!!
        org.junit.Assert.assertEquals(
            "Expected exactly the 3 teleport jumps (not the 140 ms pause gap)",
            3,
            res.vioJumpsRepaired,
        )
        assertTrue("Expected >= 4 local strips aligned, got ${res.localStripsAligned}", res.localStripsAligned >= 4)
        assertTrue(
            "Expected wall surface alignment residual < 2.0 mm (got ${res.finalLoopErrorMm}mm)",
            res.finalLoopErrorMm < 2.0 && res.finalLoopErrorMm < res.initialLoopErrorMm * 0.35,
        )

        val afterCloudErrMm = meanObjectPointErrorMm(res.refinedFrames, truePoses)
        assertTrue(
            "Expected box wall point error to collapse (before=${beforeCloudErrMm}mm, after=${afterCloudErrMm}mm)",
            afterCloudErrMm < beforeCloudErrMm * 0.25 && afterCloudErrMm < 2.0,
        )

        // Verify true 50 mm x 50 mm box span is preserved without inward collapse/shrinkage
        // (using 3rd..97th percentiles over wall points to ignore single-point corners).
        val wallX = ArrayList<Double>()
        val wallZ = ArrayList<Double>()
        for (f in res.refinedFrames) {
            val pts = f.pointsCamM
            var k = 0
            while (k + 2 < pts.size) {
                val w = f.pose.cameraToWorld(pts[k].toDouble(), pts[k + 1].toDouble(), pts[k + 2].toDouble())
                k += 3
                if (w[1] > -0.025 && w[1] < 0.025) {
                    wallX.add(w[0] * 1000.0)
                    wallZ.add(w[2] * 1000.0)
                }
            }
        }
        wallX.sort(); wallZ.sort()
        val spanXMm = wallX[(wallX.size * 0.97).toInt()] - wallX[(wallX.size * 0.03).toInt()]
        val spanZMm = wallZ[(wallZ.size * 0.97).toInt()] - wallZ[(wallZ.size * 0.03).toInt()]
        assertTrue(
            "Expected true 50 mm box span preserved without shrinkage (got ${spanXMm}mm x ${spanZMm}mm)",
            spanXMm in 46.0..54.0 && spanZMm in 46.0..54.0,
        )
    }

    @Test
    fun doesNotFalselyClampSmoothBriskHandheldOrbit() {
        // Simulates a smooth brisk 60 Hz handheld orbit (~0.30 m/s, 5 mm/frame — above the old
        // 0.22 m/s threshold that falsely fired 38 times on Fold5 capture 162026) around a
        // 36 x 36 x 79 mm box on a large flat tabletop. Zero VIO jumps may be falsely flagged!
        val scene = ArrayList<Pair<DoubleArray, DoubleArray>>()
        val step = 0.004
        fun addFace(uMin: Double, uMax: Double, vMin: Double, vMax: Double, makePt: (Double, Double) -> DoubleArray, n: DoubleArray) {
            var u = uMin
            while (u <= uMax + 1e-9) {
                var v = vMin
                while (v <= vMax + 1e-9) {
                    scene.add(makePt(u, v) to n)
                    v += step
                }
                u += step
            }
        }
        addFace(-0.14, 0.14, -0.14, 0.14, { x, z -> doubleArrayOf(x, -0.040, z) }, doubleArrayOf(0.0, 1.0, 0.0))
        val hx = 0.018; val hz = 0.018; val yBot = -0.040; val yTop = 0.039
        addFace(yBot, yTop, -hz, hz, { y, z -> doubleArrayOf(hx, y, z) }, doubleArrayOf(1.0, 0.0, 0.0))
        addFace(yBot, yTop, -hz, hz, { y, z -> doubleArrayOf(-hx, y, z) }, doubleArrayOf(-1.0, 0.0, 0.0))
        addFace(-hx, hx, yBot, yTop, { x, y -> doubleArrayOf(x, y, hz) }, doubleArrayOf(0.0, 0.0, 1.0))
        addFace(-hx, hx, yBot, yTop, { x, y -> doubleArrayOf(x, y, -hz) }, doubleArrayOf(0.0, 0.0, -1.0))
        addFace(-hx, hx, -hz, hz, { x, z -> doubleArrayOf(x, yTop, z) }, doubleArrayOf(0.0, 1.0, 0.0))

        val nFrames = 240
        val radius = 0.24
        val dtSec = 1.0 / 60.0 // 60 Hz capture -> ~0.30 m/s smooth brisk orbit
        val truePoses = ArrayList<RigidPose>(nFrames)
        val frames = ArrayList<LaserSweepLoopCloser.InputFrame>(nFrames)
        for (i in 0 until nFrames) {
            val frac = i.toDouble() / (nFrames - 1)
            val ang = Math.toRadians(frac * 290.0) // ~5.1 mm/frame = 0.305 m/s smooth motion!
            val eye = doubleArrayOf(radius * cos(ang), 0.14, radius * sin(ang))
            val pose = lookAtPose(eye, doubleArrayOf(0.0, 0.0, 0.0))
            val pts = simulateLaserFrame(pose, scene, 0.025 * sin(i * 0.31), sliceHalfWidthM = 0.028)
            truePoses.add(pose)
            frames.add(LaserSweepLoopCloser.InputFrame(pose, pts, timestampSec = i * dtSec))
        }

        val res = LaserSweepLoopCloser.refine(frames)
        if (res != null) {
            org.junit.Assert.assertEquals(
                "Smooth brisk 0.30 m/s handheld orbit must NEVER trigger false VIO jump clamps",
                0,
                res.vioJumpsRepaired,
            )
            val afterErrMm = meanObjectPointErrorMm(res.refinedFrames, truePoses)
            assertTrue("Expected zero-drift brisk orbit to stay accurate (got ${afterErrMm}mm)", afterErrMm < 2.5)
        }
    }

    @Test
    fun verifyConvergedGeometryFailsClosedWithoutVerifiedNormals() {
        val identity = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        // Build 70 matched 3D points across a rich 3D surface (above minInliers = 50),
        // but supply zero normals on source so normalChecked == 0 (< 15).
        val n = 70
        val pts = FloatArray(n * 3)
        val targetNormals = FloatArray(n * 3)
        val zeroNormals = FloatArray(n * 3)
        for (i in 0 until n) {
            val a = i * 0.2
            pts[i * 3] = (0.05 * cos(a)).toFloat()
            pts[i * 3 + 1] = (0.05 * sin(a)).toFloat()
            pts[i * 3 + 2] = (0.25 + (i % 7) * 0.005).toFloat()
            when (i % 3) {
                0 -> { targetNormals[i * 3] = 1f }
                1 -> { targetNormals[i * 3 + 1] = 1f }
                else -> { targetNormals[i * 3 + 2] = 1f }
            }
        }
        val targetWithNormals = LaserIcp.SpatialSurface(cellSizeM = 0.03).apply {
            addPoints(pts, targetNormals, stride = 1)
        }
        val checkNoSrcNormals = LaserSweepLoopCloser.verifyConvergedGeometryForTest(
            target = targetWithNormals,
            sourceLocalPts = pts,
            sourceLocalNormals = zeroNormals,
            anchorPose = identity,
            srcPose = identity,
        )
        org.junit.Assert.assertFalse(
            "verifyConvergedGeometry must fail closed when normalChecked < 15 (P1-49)",
            checkNoSrcNormals.valid,
        )

        // Now give target NO normals so normAccumCount == 0 (< 20).
        val targetNoNormals = LaserIcp.SpatialSurface(cellSizeM = 0.03).apply {
            addPoints(pts, zeroNormals, stride = 1)
        }
        val checkNoTargetNormals = LaserSweepLoopCloser.verifyConvergedGeometryForTest(
            target = targetNoNormals,
            sourceLocalPts = pts,
            sourceLocalNormals = targetNormals,
            anchorPose = identity,
            srcPose = identity,
        )
        org.junit.Assert.assertFalse(
            "verifyConvergedGeometry must fail closed when normAccumCount < 20 (P1-49)",
            checkNoTargetNormals.valid,
        )

        // When both source and target carry diverse agreeing normals, verification must pass.
        val checkValid = LaserSweepLoopCloser.verifyConvergedGeometryForTest(
            target = targetWithNormals,
            sourceLocalPts = pts,
            sourceLocalNormals = targetNormals,
            anchorPose = identity,
            srcPose = identity,
        )
        assertTrue(
            "verifyConvergedGeometry should accept diverse agreeing normals",
            checkValid.valid && checkValid.normalCompatFrac > 0.99 && checkValid.diversityRatio > 0.2,
        )
    }

    @Test
    fun interpSe3Handles180DegreeRotationWithoutNaN() {
        val a = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        val b = RigidPose(
            doubleArrayOf(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0),
            doubleArrayOf(0.2, 0.0, 0.0),
        )
        val mid = LaserSweepLoopCloser.interpSe3(a, b, 0.5)
        assertTrue("Interpolated 180 deg rotation must stay finite (P1-39)", mid.r.all { it.isFinite() })
        assertTrue("Interpolated translation must stay finite", mid.t.all { it.isFinite() })
        org.junit.Assert.assertEquals(0.1, mid.t[0], 1e-9)
    }

    /** Symmetric round cylinder (paper roll, R=55 mm, H=110 mm) sitting on a flat tabletop (y = -0.055 m). */
    private fun sampleCylinderAndTable(): List<Pair<DoubleArray, DoubleArray>> {
        val pts = ArrayList<Pair<DoubleArray, DoubleArray>>()
        val rad = 0.055
        val yBot = -0.055
        val yTop = 0.055
        // Cylinder lateral wall (360 deg, 6 deg azimuth steps, 5 mm vertical steps)
        for (deg in 0 until 360 step 6) {
            val a = Math.toRadians(deg.toDouble())
            val nx = cos(a); val nz = sin(a)
            var y = yBot
            while (y <= yTop + 1e-9) {
                pts.add(doubleArrayOf(rad * nx, y, rad * nz) to doubleArrayOf(nx, 0.0, nz))
                y += 0.005
            }
        }
        // Tabletop around cylinder base (y = yBot, radius 0.06..0.18 m)
        var x = -0.17
        while (x <= 0.17 + 1e-9) {
            var z = -0.17
            while (z <= 0.17 + 1e-9) {
                val r = sqrt(x * x + z * z)
                if (r in 0.058..0.175) {
                    pts.add(doubleArrayOf(x, yBot, z) to doubleArrayOf(0.0, 1.0, 0.0))
                }
                z += 0.008
            }
            x += 0.008
        }
        return pts
    }

    private fun buildCylinderOrbit(
        maxShiftM: DoubleArray,
        nFrames: Int = 180,
        durSec: Double = 120.0,
    ): Pair<List<RigidPose>, List<LaserSweepLoopCloser.InputFrame>> {
        val surface = sampleCylinderAndTable()
        val radius = 0.36
        val truePoses = ArrayList<RigidPose>(nFrames)
        val frames = ArrayList<LaserSweepLoopCloser.InputFrame>(nFrames)
        for (i in 0 until nFrames) {
            val frac = i.toDouble() / (nFrames - 1)
            val ang = Math.toRadians(frac * 720.0) // two full 360 deg passes around symmetric paper roll
            val eyeY = 0.10 + 0.02 * sin(ang * 2.0)
            val eye = doubleArrayOf(radius * cos(ang), eyeY, radius * sin(ang))
            val truePose = lookAtPose(eye, doubleArrayOf(0.0, -0.01, 0.0))
            val sliceX = 0.05 * sin(i * 0.42)
            val pts = simulateLaserFrame(truePose, surface, sliceX, sliceHalfWidthM = 0.030)
            val driftedPose = applyDrift(
                truePose,
                frac,
                maxShiftM = maxShiftM,
                maxRotRad = doubleArrayOf(0.0, 0.0, 0.0), // MEMS gyro holds rotation solid
            )
            truePoses.add(truePose)
            frames.add(LaserSweepLoopCloser.InputFrame(driftedPose, pts, timestampSec = 100.0 + frac * durSec))
        }
        return truePoses to frames
    }

    @Test
    fun xyzFallbackCollapsesDriftOnSymmetricCylinderWithZeroGyroTwist() {
        // Replicate 20261212-094650 paper roll: pure VIO XYZ drift (+22 mm X, -42 mm Y/up, +16 mm Z), 0.00 deg gyro error.
        val (truePoses, driftedFrames) = buildCylinderOrbit(
            maxShiftM = doubleArrayOf(0.022, -0.042, 0.016),
            nFrames = 180,
            durSec = 120.0,
        )
        val beforeCloudErrMm = meanObjectPointErrorMm(driftedFrames, truePoses)

        val res = LaserSweepLoopCloser.refineTranslationOnly3DoF(driftedFrames)
        assertNotNull("Expected 3-DoF XYZ fallback to align drifted symmetric cylinder + table", res)
        res!!
        assertTrue("Expected translationOnly3DoF flag true", res.translationOnly3DoF)
        org.junit.Assert.assertEquals("Must lock rotation 100% to MEMS gyro", 0.0, res.maxPoseShiftDeg, 1e-12)
        for (i in driftedFrames.indices) {
            org.junit.Assert.assertArrayEquals(
                "Frame $i rotation matrix must be bit-for-bit identical (0.000 deg gyro change)",
                driftedFrames[i].pose.r,
                res.refinedFrames[i].pose.r,
                0.0,
            )
        }
        assertTrue(
            "Expected overlap error to drop sharply (${res.initialLoopErrorMm} -> ${res.finalLoopErrorMm} mm)",
            res.finalLoopErrorMm < res.initialLoopErrorMm * 0.50 && res.finalLoopErrorMm < 5.0,
        )
        val afterCloudErrMm = meanObjectPointErrorMm(res.refinedFrames, truePoses)
        assertTrue(
            "Expected 3D cylinder+table cloud error to collapse (before=$beforeCloudErrMm mm, after=$afterCloudErrMm mm)",
            afterCloudErrMm < beforeCloudErrMm * 0.45 && afterCloudErrMm < 6.0,
        )
    }

    @Test
    fun xyzFallbackNoOpOnCleanZeroDriftScan() {
        val (_, cleanFrames) = buildCylinderOrbit(
            maxShiftM = doubleArrayOf(0.0, 0.0, 0.0),
            nFrames = 180,
            durSec = 120.0,
        )
        val res = LaserSweepLoopCloser.refineTranslationOnly3DoF(cleanFrames)
        assertNull("Clean zero-drift scan must remain untouched (null)", res)
    }

    @Test
    fun xyzFallbackNoOpOnShortScanAndFlatWallLateralDrift() {
        val (_, shortFrames) = buildCylinderOrbit(
            maxShiftM = doubleArrayOf(0.010, -0.010, 0.005),
            nFrames = 24,
            durSec = 8.0,
        )
        assertNull("Short scan must not trigger 3-DoF fallback", LaserSweepLoopCloser.refineTranslationOnly3DoF(shortFrames))

        // Featureless flat wall with pure lateral X drift: must not slide along the plane.
        val wall = ArrayList<Pair<DoubleArray, DoubleArray>>()
        var x = -0.18
        while (x <= 0.18) {
            var y = -0.12
            while (y <= 0.12) {
                wall.add(doubleArrayOf(x, y, 0.0) to doubleArrayOf(0.0, 0.0, 1.0))
                y += 0.006
            }
            x += 0.006
        }
        val wallFrames = ArrayList<LaserSweepLoopCloser.InputFrame>()
        val n = 90
        for (i in 0 until n) {
            val t = i.toDouble() / (n - 1)
            val camX = -0.10 + 0.20 * (1.0 - abs(2.0 * t - 1.0))
            val truePose = lookAtPose(doubleArrayOf(camX, 0.0, 0.35), doubleArrayOf(camX, 0.0, 0.0))
            val pts = simulateLaserFrame(truePose, wall, sliceCenterXCam = 0.0, sliceHalfWidthM = 0.035)
            val driftedPose = applyDrift(truePose, t, doubleArrayOf(0.014, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 0.0))
            wallFrames.add(LaserSweepLoopCloser.InputFrame(driftedPose, pts, timestampSec = 10.0 + t * 30.0))
        }
        assertNull(
            "Pure lateral drift on a flat plane must not trigger 3-DoF fallback",
            LaserSweepLoopCloser.refineTranslationOnly3DoF(wallFrames),
        )
    }
}
