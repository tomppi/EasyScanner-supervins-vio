package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class RoughMeshBuilderTest {

    private fun lookAt(eye: DoubleArray, target: DoubleArray): RigidPose {
        var zx = target[0] - eye[0]
        var zy = target[1] - eye[1]
        var zz = target[2] - eye[2]
        val zn = sqrt(zx * zx + zy * zy + zz * zz)
        zx /= zn; zy /= zn; zz /= zn

        var xx = zy
        var xy = -zx
        val xn = sqrt(xx * xx + xy * xy)
        xx /= xn; xy /= xn

        val yx = -zz * xy
        val yy = zz * xx
        val yz = zx * xy - zy * xx

        val r = doubleArrayOf(
            xx, xy, 0.0,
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

    /** Renders exact silhouette mask AND synthetic metric depth of a 3D sphere centered at [center] with [radiusM]. */
    private fun renderSphereView(
        pose: RigidPose,
        center: DoubleArray,
        radiusM: Double,
        includeStereoDepth: Boolean = false,
        frameW: Int = 640,
        frameH: Int = 480,
        maskW: Int = 160,
        maskH: Int = 120,
    ): RoughMeshBuilder.CapturedView {
        val fx = 520.0; val fy = 520.0; val cx = frameW * 0.5; val cy = frameH * 0.5
        val mask = ByteArray(maskW * maskH)
        val sx = maskW.toDouble() / frameW.toDouble()
        val sy = maskH.toDouble() / frameH.toDouble()
        val eye = pose.cameraCentre()
        val r = pose.r

        fun raySphereT(u: Double, v: Double, fUseX: Double, fUseY: Double, cUseX: Double, cUseY: Double): Double {
            val dxc = (u - cUseX) / fUseX
            val dyc = (v - cUseY) / fUseY
            val dwx = r[0] * dxc + r[3] * dyc + r[6]
            val dwy = r[1] * dxc + r[4] * dyc + r[7]
            val dwz = r[2] * dxc + r[5] * dyc + r[8]
            val dLen = sqrt(dwx * dwx + dwy * dwy + dwz * dwz)
            val ux = dwx / dLen; val uy = dwy / dLen; val uz = dwz / dLen
            val ox = eye[0] - center[0]; val oy = eye[1] - center[1]; val oz = eye[2] - center[2]
            val b = ox * ux + oy * uy + oz * uz
            val c = ox * ox + oy * oy + oz * oz - radiusM * radiusM
            val disc = b * b - c
            if (disc < 0.0) return Double.NaN
            val tHit = -b - sqrt(disc)
            if (tHit <= 0.05) return Double.NaN
            // Return camera-frame Z depth of hit.
            return tHit / dLen
        }

        for (my in 0 until maskH) {
            val v = (my + 0.5) / sy
            for (mx in 0 until maskW) {
                val u = (mx + 0.5) / sx
                if (raySphereT(u, v, fx, fy, cx, cy).isFinite()) {
                    mask[my * maskW + mx] = 255.toByte()
                }
            }
        }

        val vm = TwoViewAutoBox.ViewMask(pose, frameW, frameH, fx, fy, cx, cy, maskW, maskH, mask)
        if (!includeStereoDepth) return RoughMeshBuilder.CapturedView(vm)

        val stW = CreStereoRunner.WIDTH
        val stH = CreStereoRunner.HEIGHT
        val fRect = fx * (stW.toDouble() / frameW.toDouble())
        val depthM = FloatArray(CreStereoRunner.PIXELS) { Float.NaN }
        for (y in 0 until stH) {
            for (x in 0 until stW) {
                val z = raySphereT(x.toDouble(), y.toDouble(), fRect, fRect, stW * 0.5, stH * 0.5)
                if (z.isFinite()) depthM[y * stW + x] = z.toFloat()
            }
        }
        val rectInfo = CreStereoRunner.RectifyInfo(fRectPx = fRect, baselineMeters = 0.0155, leftIsUw = false)
        return RoughMeshBuilder.CapturedView(vm, depthM, rectInfo)
    }

    @Test
    fun sixViewHybridMeshFocusesOnFrontSurfaceWhereLaserPlaneSlicesNotBoxCenter() {
        // Large 24 cm diameter object centered at (0, 0, 0.12) m.
        // Camera at 42 cm from center -> box center is 0.42 m (2.38 D), while FRONT surface is at
        // 0.30 m (3.33 D)! Laser-plane x rough-mesh AF must focus on the ~0.30 m front surface.
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val radius = 0.12
        val views = (0 until 6).map { k ->
            val ang = Math.toRadians(k * 60.0)
            val eye = doubleArrayOf(0.42 * cos(ang), 0.42 * sin(ang), 0.20)
            renderSphereView(lookAt(eye, center), center, radius, includeStereoDepth = (k % 2 == 0))
        }

        val res = RoughMeshBuilder.solve(views)
        assertTrue("Expected RoughMeshBuilder.Success, got $res", res is RoughMeshBuilder.SolveResult.Success)
        val mesh = (res as RoughMeshBuilder.SolveResult.Success).mesh
        assertEquals(6, mesh.viewCount)
        assertEquals(3, mesh.stereoViewCount)
        assertTrue("Expected rich surface point cloud, got ${mesh.pointCount}", mesh.pointCount >= 200)
        assertEquals(center[0], mesh.anchor.wx, 0.018)
        assertEquals(center[1], mesh.anchor.wy, 0.018)
        assertEquals(center[2], mesh.anchor.wz, 0.018)

        // Evaluate live focus from a camera at X = +0.42 m looking straight at center (0, 0, 0.12).
        // Vertical laser plane X_cam = 0 passes directly through the front pole at Z_cam = 0.30 m!
        val livePose = lookAt(doubleArrayOf(0.42, 0.0, 0.12), center)
        val verticalLaserPlane = doubleArrayOf(1.0, 0.0, 0.0, 0.0) // x_cam = 0 mm
        val slice = mesh.evaluateLaserPlaneFocus(
            pose = livePose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = verticalLaserPlane,
        )
        assertTrue("Expected valid laser-plane slice", slice.valid && slice.onLaserPlane)
        assertFalse("No live laser points supplied yet", slice.liveLaserTrimmed)
        assertTrue("Expected projected slice points", slice.sliceCount >= 6)
        // Front surface along x=0 spans Z in [0.30, ~0.37] m (NOT box center 0.42 m!).
        assertTrue(
            "Expected front-surface focus depth ~0.30..0.36 m (much closer than 0.42 m center), got ${slice.surfaceDepthM}",
            slice.surfaceDepthM in 0.29..0.37,
        )

        // Now add live laser points on the exact front surface (0.305 m) PLUS distant wall noise (0.90 m).
        // Hybrid trim must lock onto the 0.305 m surface and completely ignore the 0.90 m wall!
        val livePts = FloatArray((20 + 40) * 3)
        for (i in 0 until 20) {
            livePts[i * 3] = 0f
            livePts[i * 3 + 1] = (-40f + i * 4f)
            livePts[i * 3 + 2] = 305f
        }
        for (i in 0 until 40) {
            val b = (20 + i) * 3
            livePts[b] = 0f
            livePts[b + 1] = (-100f + i * 5f)
            livePts[b + 2] = 900f
        }
        val trimmed = mesh.evaluateLaserPlaneFocus(
            pose = livePose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = verticalLaserPlane,
            liveLaserCamMm = livePts,
            liveLaserCount = 60,
        )
        assertTrue("Expected live laser trim to activate on surface hits", trimmed.liveLaserTrimmed)
        assertEquals(0.308, trimmed.surfaceDepthM, 0.025)
    }

    @Test
    fun fallsBackToFrontSurfaceWhenLaserPlaneMissesMesh() {
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val views = listOf(0.0, 75.0, 150.0).map { deg ->
            val rad = Math.toRadians(deg)
            renderSphereView(lookAt(doubleArrayOf(0.40 * cos(rad), 0.40 * sin(rad), 0.18), center), center, 0.10)
        }
        val mesh = (RoughMeshBuilder.solve(views) as RoughMeshBuilder.SolveResult.Success).mesh
        val livePose = lookAt(doubleArrayOf(0.40, 0.0, 0.12), center)
        // Laser plane shifted 250 mm off to the side -> completely misses the 10 cm radius sphere.
        val missPlane = doubleArrayOf(1.0, 0.0, 0.0, 250.0)
        val res = mesh.evaluateLaserPlaneFocus(
            pose = livePose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = missPlane,
        )
        assertTrue("Expected valid front-surface fallback", res.valid)
        assertFalse("Laser plane missed mesh", res.onLaserPlane)
        assertTrue("Front-surface fallback should be ~0.30..0.36 m, got ${res.surfaceDepthM}", res.surfaceDepthM in 0.29..0.37)
    }

    @Test
    fun closerForegroundLaserSafeguardPreventsDefocusWhileStillRejectingFarWalls() {
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val views = (0 until 4).map { k ->
            val rad = Math.toRadians(k * 90.0)
            renderSphereView(lookAt(doubleArrayOf(0.42 * cos(rad), 0.42 * sin(rad), 0.18), center), center, 0.10)
        }
        val mesh = (RoughMeshBuilder.solve(views) as RoughMeshBuilder.SolveResult.Success).mesh
        val verticalPlane = doubleArrayOf(1.0, 0.0, 0.0, 0.0)

        // 1) Simulate VIO backing away to 0.80 m (mesh front at ~0.70 m) while real object laser
        //    stripe sits right at 0.28 m: closer-foreground safeguard must keep focus near ~0.30 m!
        val driftedPose = lookAt(doubleArrayOf(0.80, 0.0, 0.12), center)
        val closeLaser = FloatArray(24 * 3)
        for (i in 0 until 24) {
            closeLaser[i * 3] = 0f
            closeLaser[i * 3 + 1] = -40f + i * 3.5f
            closeLaser[i * 3 + 2] = 280f + (i % 4) * 3f
        }
        val saved = mesh.evaluateLaserPlaneFocus(
            pose = driftedPose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = verticalPlane,
            liveLaserCamMm = closeLaser,
            liveLaserCount = 24,
        )
        assertTrue("Expected closer-foreground safeguard to trim AF", saved.valid && saved.liveLaserTrimmed)
        assertTrue("Expected AF rescued near ~0.28..0.34 m, got ${saved.surfaceDepthM}", saved.surfaceDepthM in 0.27..0.35)

        // 2) Conversely, if only a FAR 0.90 m background wall hits the laser while mesh is at ~0.32 m,
        //    the far wall must still be completely ignored!
        val normalPose = lookAt(doubleArrayOf(0.42, 0.0, 0.12), center)
        val wallLaser = FloatArray(30 * 3)
        for (i in 0 until 30) {
            wallLaser[i * 3] = 0f
            wallLaser[i * 3 + 1] = -60f + i * 4f
            wallLaser[i * 3 + 2] = 900f
        }
        val wallIgnored = mesh.evaluateLaserPlaneFocus(
            pose = normalPose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = verticalPlane,
            liveLaserCamMm = wallLaser,
            liveLaserCount = 30,
        )
        assertTrue("Expected valid mesh slice", wallIgnored.valid)
        assertFalse("Far wall must NOT trigger live laser trim", wallIgnored.liveLaserTrimmed)
        assertTrue("Focus must remain on ~0.32..0.38 m mesh, got ${wallIgnored.surfaceDepthM}", wallIgnored.surfaceDepthM in 0.30..0.40)
    }

    @Test
    fun streamingPoseGateAndOrbitCoverageWorkAcrossFull360Orbit() {
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val radius = 0.10
        val captured = ArrayList<RoughMeshBuilder.CapturedView>()

        // Walk 360 deg in 5-deg increments (72 poses) and let shouldAcceptStreamPose select keyframes.
        for (deg in 0 until 360 step 5) {
            val rad = Math.toRadians(deg.toDouble())
            val pose = lookAt(doubleArrayOf(0.40 * cos(rad), 0.40 * sin(rad), 0.20), center)
            // Fast motion-blur pose must be rejected even if novel.
            assertFalse(
                RoughMeshBuilder.shouldAcceptStreamPose(pose, captured, center, speedMps = 0.9, omegaRadps = 0.2),
            )
            val estCenter = if (captured.size >= 2) center else null
            if (RoughMeshBuilder.shouldAcceptStreamPose(pose, captured, estCenter, speedMps = 0.12, omegaRadps = 0.3)) {
                captured += renderSphereView(pose, center, radius, includeStereoDepth = (captured.size % 2 == 0))
            }
        }

        // Should have auto-collected ~16..18 well-spaced views covering >= 240 deg.
        assertTrue("Expected 12..18 streamed views, got ${captured.size}", captured.size in 12..RoughMeshBuilder.STREAM_MAX_VIEWS)
        val res = RoughMeshBuilder.solve(captured)
        assertTrue("Expected streamed solve success, got $res", res is RoughMeshBuilder.SolveResult.Success)
        val ok = res as RoughMeshBuilder.SolveResult.Success
        assertTrue("Expected wide orbit coverage >= 240 deg, got ${ok.orbitCoverageDeg}", ok.orbitCoverageDeg >= 240)
        assertEquals(center[0], ok.mesh.anchor.wx, 0.015)
        assertEquals(center[1], ok.mesh.anchor.wy, 0.015)
        assertEquals(center[2], ok.mesh.anchor.wz, 0.015)
    }

    @Test
    fun strayOffTargetViewIsRejectedByRayConsistencyGuard() {
        val objectCenter = doubleArrayOf(0.0, 0.0, 0.12)
        val laundryBasketCenter = doubleArrayOf(0.0, 0.35, 0.12) // 35 cm to the side!
        val v1 = renderSphereView(lookAt(doubleArrayOf(0.40, 0.0, 0.18), objectCenter), objectCenter, 0.05)
        val v2 = renderSphereView(lookAt(doubleArrayOf(0.28, 0.28, 0.18), objectCenter), objectCenter, 0.05)
        val base = RoughMeshBuilder.solve(listOf(v1, v2))
        assertTrue("Expected initial 2-view solve success", base is RoughMeshBuilder.SolveResult.Success)
        val anchor = (base as RoughMeshBuilder.SolveResult.Success).mesh.anchor

        // View 3 accidentally segments a background object 35 cm off to the side.
        val strayV3 = renderSphereView(
            lookAt(doubleArrayOf(0.40, 0.0, 0.18), objectCenter),
            laundryBasketCenter,
            0.09,
        )
        val rejected = RoughMeshBuilder.solve(
            views = listOf(v1, v2, strayV3),
            expectedCenterWorld = doubleArrayOf(anchor.wx, anchor.wy, anchor.wz),
        )
        assertTrue("Stray off-target view must be rejected", rejected is RoughMeshBuilder.SolveResult.Failure)
        assertTrue("Existing good views must be preserved", (rejected as RoughMeshBuilder.SolveResult.Failure).keepExistingViews)
    }

    @Test
    fun autoLaserPlaneNonZeroBaselineConversionSlicesRealFrontSurfaceInsteadOfMirrorPlane() {
        // 24 cm diameter sphere centered at (0, 0, 0.12) m; from (0.42, 0, 0.12), front pole sits
        // at camera-frame (0, 0, 300 mm).
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val radius = 0.12
        val views = (0 until 6).map { k ->
            val ang = Math.toRadians(k * 60.0)
            val eye = doubleArrayOf(0.42 * cos(ang), 0.42 * sin(ang), 0.20)
            renderSphereView(lookAt(eye, center), center, radius, includeStereoDepth = (k % 2 == 0))
        }
        val mesh = (RoughMeshBuilder.solve(views) as RoughMeshBuilder.SolveResult.Success).mesh
        val livePose = lookAt(doubleArrayOf(0.42, 0.0, 0.12), center)

        // Realistic phone-mounted laser at +100 mm X baseline aimed inward through front pole (0, 0, 300 mm):
        // AutoLaserPlane.PlaneModel stores n·X + dMm = 0 with dMm < 0 (~ -94.87 mm).
        val normLen = sqrt(300.0 * 300.0 + 100.0 * 100.0)
        val nx = 300.0 / normLen
        val nz = 100.0 / normLen
        val dMm = -nx * 100.0
        val autoPlane = AutoLaserPlane.PlaneModel(
            nx = nx,
            ny = 0.0,
            nz = nz,
            dMm = dMm,
            residualMadMm = 0.5,
            inlierCount = 120,
            zSpanMm = 120.0,
        )
        assertTrue("AutoLaserPlane stores negative dMm", autoPlane.dMm < -50.0)

        // Fixed conversion negates dMm -> n·X = -dMm (+94.87 mm) expected by evaluateLaserPlaneFocus.
        val convertedND = FrameProcessor.autoLaserPlaneToCamPlaneND(autoPlane)
        assertEquals(-autoPlane.dMm, convertedND[3], 1e-9)
        val slice = mesh.evaluateLaserPlaneFocus(
            pose = livePose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = convertedND,
        )
        assertTrue("Converted non-zero-baseline AutoLaserPlane must slice the front surface", slice.valid && slice.onLaserPlane)
        assertTrue("Expected projected slice points, got ${slice.sliceCount}", slice.sliceCount >= 6)
        assertTrue(
            "Expected front-surface focus depth ~0.29..0.37 m, got ${slice.surfaceDepthM}",
            slice.surfaceDepthM in 0.29..0.37,
        )

        // Regression proof: passing un-negated autoPlane.dMm places a phantom mirror plane
        // ~190 mm on the wrong side of the optical axis and misses the sphere completely.
        val unnegatedND = doubleArrayOf(autoPlane.nx, autoPlane.ny, autoPlane.nz, autoPlane.dMm)
        val mirrorMiss = mesh.evaluateLaserPlaneFocus(
            pose = livePose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = unnegatedND,
        )
        assertFalse("Un-negated AutoLaserPlane dMm must miss the sphere (mirror-plane bug)", mirrorMiss.onLaserPlane)
        assertEquals(0, mirrorMiss.sliceCount)
    }

    @Test
    fun writeRoughMeshPlyWritesCompact27ByteBinaryLePlyWithMetreZUpHeaders() {
        val anchor = TargetTracker3D.Anchor(0.1, -0.2, 0.3, 0.08, 0.08, 0.08, true)
        val mesh = RoughMesh3D(
            surfacePtsWorldM = floatArrayOf(0.1f, -0.2f, 0.3f, 0.4f, 0.5f, 0.6f, Float.NaN, 0f, 0f),
            surfaceNormalsWorld = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f),
            pointCount = 3,
            spacingM = 0.01f,
            anchor = anchor,
            viewCount = 4,
            stereoViewCount = 2,
        )
        val tmpDir = java.nio.file.Files.createTempDirectory("rough-mesh-ply-test").toFile()
        try {
            val plyFile = File(tmpDir, "rough_mesh.ply")
            assertTrue("Expected writeRoughMeshPly to succeed", RoughMeshBuilder.writeRoughMeshPly(mesh, plyFile))
            val bytes = plyFile.readBytes()
            val marker = "end_header\n".toByteArray(Charsets.US_ASCII)
            var headerEnd = -1
            outer@ for (i in 0..(bytes.size - marker.size)) {
                for (j in marker.indices) if (bytes[i + j] != marker[j]) continue@outer
                headerEnd = i + marker.size
                break
            }
            assertTrue("Missing end_header in PLY", headerEnd > 0)
            val header = String(bytes, 0, headerEnd, Charsets.US_ASCII)
            assertTrue("Expected binary_little_endian", header.contains("format binary_little_endian 1.0"))
            assertTrue("Expected metre units comment", header.contains("comment units m"))
            assertTrue("Expected z_up frame comment", header.contains("comment frame z_up"))
            assertTrue("Expected NaN point filtered to 2 vertices", header.contains("element vertex 2"))
            assertEquals("Expected exact 27-byte stride per vertex", 2 * 27, bytes.size - headerEnd)

            val bb = ByteBuffer.wrap(bytes, headerEnd, bytes.size - headerEnd).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(0.1f, bb.float, 1e-6f)
            assertEquals(-0.2f, bb.float, 1e-6f)
            assertEquals(0.3f, bb.float, 1e-6f)
            assertEquals(1.0f, bb.float, 1e-6f)
            assertEquals(0.0f, bb.float, 1e-6f)
            assertEquals(0.0f, bb.float, 1e-6f)
            val r0 = bb.get().toInt() and 0xFF
            val g0 = bb.get().toInt() and 0xFF
            val b0 = bb.get().toInt() and 0xFF
            assertTrue("Expected valid RGB bytes", r0 in 0..255 && g0 in 0..255 && b0 in 0..255)

            assertEquals(0.4f, bb.float, 1e-6f)
            assertEquals(0.5f, bb.float, 1e-6f)
            assertEquals(0.6f, bb.float, 1e-6f)
            assertEquals(0.0f, bb.float, 1e-6f)
            assertEquals(1.0f, bb.float, 1e-6f)
            assertEquals(0.0f, bb.float, 1e-6f)

            // Also verify empty mesh fails cleanly.
            val emptyMesh = RoughMesh3D(FloatArray(0), FloatArray(0), 0, 0.01f, anchor, 0, 0)
            assertFalse(RoughMeshBuilder.writeRoughMeshPly(emptyMesh, File(tmpDir, "empty.ply")))
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun stereoCarvingDoesNotCarveThroughObjectWhenClippedViewMissesMask() {
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val radius = 0.10
        val views = (0 until 6).map { k ->
            val ang = Math.toRadians(k * 60.0)
            val eye = doubleArrayOf(0.42 * cos(ang), 0.42 * sin(ang), 0.18)
            val base = renderSphereView(lookAt(eye, center), center, radius, includeStereoDepth = (k % 2 == 0))
            if (k == 0) {
                // Simulate a clipped U2-Net silhouette on View 0 (upper half missing) paired with
                // far-behind stereo depth in that clipped region: P1-42 must NOT carve the sphere!
                val clippedMask = base.viewMask.mask.copyOf()
                for (my in 0 until base.viewMask.maskH / 2) {
                    val row = my * base.viewMask.maskW
                    for (mx in 0 until base.viewMask.maskW) clippedMask[row + mx] = 0
                }
                val poisonedDepth = base.stereoDepthM!!.copyOf()
                for (y in 0 until CreStereoRunner.HEIGHT / 2) {
                    val row = y * CreStereoRunner.WIDTH
                    for (x in 0 until CreStereoRunner.WIDTH) poisonedDepth[row + x] = 0.41f
                }
                RoughMeshBuilder.CapturedView(
                    viewMask = base.viewMask.copy(mask = clippedMask),
                    stereoDepthM = poisonedDepth,
                    stereoRectInfo = base.stereoRectInfo,
                )
            } else base
        }
        val res = RoughMeshBuilder.solve(views)
        assertTrue("Expected solve success despite clipped view 0, got $res", res is RoughMeshBuilder.SolveResult.Success)
        val mesh = (res as RoughMeshBuilder.SolveResult.Success).mesh
        var maxZ = Float.NEGATIVE_INFINITY
        for (i in 0 until mesh.pointCount) {
            val z = mesh.surfacePtsWorldM[i * 3 + 2]
            if (z > maxZ) maxZ = z
        }
        assertTrue("Upper sphere half must NOT be carved away by masked-out view 0 (maxZ=$maxZ)", maxZ >= 0.185f)
        assertEquals(center[2], mesh.anchor.wz, 0.025)
    }

    @Test
    fun distortedViewMaskProjectsAndUnprojectsAccurately() {
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val radius = 0.08
        val dist = doubleArrayOf(-0.22, 0.06, 0.001, -0.001, 0.0)
        val frameW = 640; val frameH = 480; val maskW = 160; val maskH = 120
        val fx = 520.0; val fy = 520.0; val cx = frameW * 0.5; val cy = frameH * 0.5
        val sx = maskW.toDouble() / frameW.toDouble()
        val sy = maskH.toDouble() / frameH.toDouble()

        val views = (0 until 6).map { k ->
            val ang = Math.toRadians(k * 60.0)
            val eye = doubleArrayOf(0.42 * cos(ang), 0.42 * sin(ang), 0.22)
            // Aim slightly below the sphere center so the sphere sits off-axis where distortion is strong.
            val pose = lookAt(eye, doubleArrayOf(0.0, 0.0, 0.02))
            val mask = ByteArray(maskW * maskH)
            val r = pose.r
            for (my in 0 until maskH) {
                val v = (my + 0.5) / sy
                for (mx in 0 until maskW) {
                    val u = (mx + 0.5) / sx
                    val ray = TargetTracker3D.undistortPixelToRay(u, v, fx, fy, cx, cy, dist)
                    val dwx = r[0] * ray.first + r[3] * ray.second + r[6]
                    val dwy = r[1] * ray.first + r[4] * ray.second + r[7]
                    val dwz = r[2] * ray.first + r[5] * ray.second + r[8]
                    val dLen = sqrt(dwx * dwx + dwy * dwy + dwz * dwz)
                    val ux = dwx / dLen; val uy = dwy / dLen; val uz = dwz / dLen
                    val ox = eye[0] - center[0]; val oy = eye[1] - center[1]; val oz = eye[2] - center[2]
                    val b = ox * ux + oy * uy + oz * uz
                    val c = ox * ox + oy * oy + oz * oz - radius * radius
                    if (b * b - c >= 0.0 && (-b - sqrt(b * b - c)) > 0.05) {
                        mask[my * maskW + mx] = 255.toByte()
                    }
                }
            }
            RoughMeshBuilder.CapturedView(
                TwoViewAutoBox.ViewMask(pose, frameW, frameH, fx, fy, cx, cy, maskW, maskH, mask, dist = dist),
            )
        }

        val res = RoughMeshBuilder.solve(views)
        assertTrue("Expected distorted visual-hull solve success, got $res", res is RoughMeshBuilder.SolveResult.Success)
        val anchor = (res as RoughMeshBuilder.SolveResult.Success).mesh.anchor
        assertEquals(center[0], anchor.wx, 0.018)
        assertEquals(center[1], anchor.wy, 0.018)
        assertEquals(center[2], anchor.wz, 0.018)
    }

    @Test
    fun trimWithLiveLaserCeilingStrideCoversLowerHalfOfStripe() {
        val center = doubleArrayOf(0.0, 0.0, 0.12)
        val views = (0 until 6).map { k ->
            val ang = Math.toRadians(k * 60.0)
            renderSphereView(lookAt(doubleArrayOf(0.42 * cos(ang), 0.42 * sin(ang), 0.20), center), center, 0.12)
        }
        val mesh = (RoughMeshBuilder.solve(views) as RoughMeshBuilder.SolveResult.Success).mesh
        val livePose = lookAt(doubleArrayOf(0.42, 0.0, 0.12), center)
        val verticalPlane = doubleArrayOf(1.0, 0.0, 0.0, 0.0)

        // 400 points (in 257..511 where old floor stride 400/256 == 1 filled cap=256 from top half
        // alone and completely missed the lower 144 closer object points!).
        val livePts = FloatArray(400 * 3)
        for (i in 0 until 256) {
            livePts[i * 3] = 0f
            livePts[i * 3 + 1] = -80f + i * 0.3f
            livePts[i * 3 + 2] = 390f
        }
        for (i in 256 until 400) {
            livePts[i * 3] = 0f
            livePts[i * 3 + 1] = (i - 256) * 0.5f
            livePts[i * 3 + 2] = 250f
        }
        val trimmed = mesh.evaluateLaserPlaneFocus(
            pose = livePose,
            fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0,
            frameW = 640, frameH = 480,
            laserPlaneCamMm = verticalPlane,
            liveLaserCamMm = livePts,
            liveLaserCount = 400,
        )
        assertTrue("Expected live laser trim to activate", trimmed.valid && trimmed.liveLaserTrimmed)
        assertTrue(
            "Ceiling stride must include lower-half 250 mm points (got ${trimmed.surfaceDepthM} m)",
            trimmed.surfaceDepthM < 0.335,
        )
    }
}
