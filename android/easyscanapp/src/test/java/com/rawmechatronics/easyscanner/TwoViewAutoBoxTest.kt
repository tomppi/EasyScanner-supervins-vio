package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class TwoViewAutoBoxTest {

    /** Builds a world->camera lookAt RigidPose where +Z_cam points from [eye] toward [target] and world +Z is up. */
    private fun lookAt(eye: DoubleArray, target: DoubleArray): RigidPose {
        var zx = target[0] - eye[0]
        var zy = target[1] - eye[1]
        var zz = target[2] - eye[2]
        val zn = sqrt(zx * zx + zy * zy + zz * zz)
        zx /= zn; zy /= zn; zz /= zn

        // World up = (0, 0, 1); cam +X = normalize(z x up) = (zy, -zx, 0)
        var xx = zy
        var xy = -zx
        var xz = 0.0
        val xn = sqrt(xx * xx + xy * xy + xz * xz)
        xx /= xn; xy /= xn; xz /= xn

        // cam +Y = z x x (points downward in standard OpenCV image coordinates)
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

    /** Renders an exact synthetic foreground mask of an upright rotated 3D box into a [TwoViewAutoBox.ViewMask]. */
    private fun renderBoxMask(
        pose: RigidPose,
        box: TargetTracker3D.Anchor,
        frameW: Int = 640,
        frameH: Int = 480,
        maskW: Int = 160,
        maskH: Int = 120,
    ): TwoViewAutoBox.ViewMask {
        val fx = 520.0; val fy = 520.0; val cx = frameW * 0.5; val cy = frameH * 0.5
        val mask = ByteArray(maskW * maskH)
        val cosY = cos(box.yawRad); val sinY = sin(box.yawRad)
        val sx = maskW.toDouble() / frameW.toDouble()
        val sy = maskH.toDouble() / frameH.toDouble()

        // Exact solid ray-box silhouette rendering for every mask pixel (zero discretization holes).
        val eye = pose.cameraCentre()
        val r = pose.r
        for (my in 0 until maskH) {
            val v = (my + 0.5) / sy
            for (mx in 0 until maskW) {
                val u = (mx + 0.5) / sx
                val dxc = (u - cx) / fx
                val dyc = (v - cy) / fy
                val dzc = 1.0
                val dwx = r[0] * dxc + r[3] * dyc + r[6] * dzc
                val dwy = r[1] * dxc + r[4] * dyc + r[7] * dzc
                val dwz = r[2] * dxc + r[5] * dyc + r[8] * dzc

                // Transform ray origin & direction into local upright box space (slab intersection test).
                val ox = eye[0] - box.wx
                val oy = eye[1] - box.wy
                val oz = eye[2] - box.wz
                val lox = cosY * ox + sinY * oy
                val loy = -sinY * ox + cosY * oy
                val ldx = cosY * dwx + sinY * dwy
                val ldy = -sinY * dwx + cosY * dwy

                var tMin = 0.05
                var tMax = 10.0
                fun clipAxis(o: Double, d: Double, half: Double): Boolean {
                    if (abs(d) < 1e-9) return abs(o) <= half
                    val t1 = (-half - o) / d
                    val t2 = (half - o) / d
                    val lo = minOf(t1, t2)
                    val hi = maxOf(t1, t2)
                    if (lo > tMin) tMin = lo
                    if (hi < tMax) tMax = hi
                    return tMin <= tMax
                }
                if (clipAxis(lox, ldx, box.halfX) &&
                    clipAxis(loy, ldy, box.halfY) &&
                    clipAxis(oz, dwz, box.halfZ)
                ) {
                    mask[my * maskW + mx] = 255.toByte()
                }
            }
        }
        return TwoViewAutoBox.ViewMask(pose, frameW, frameH, fx, fy, cx, cy, maskW, maskH, mask)
    }

    @Test
    fun solvesRotatedRectangularCartonFromLongAndWideViews() {
        // Real rectangular carton: 22 cm long x 9 cm wide x 14 cm tall, sitting rotated 35 deg on a table!
        val yaw = Math.toRadians(35.0)
        val trueBox = TargetTracker3D.Anchor(
            wx = 0.12, wy = -0.05, wz = 0.07,
            halfX = 0.11, halfY = 0.045, halfZ = 0.07,
            isLaserTarget = true,
            yawRad = yaw,
        )
        val target = doubleArrayOf(trueBox.wx, trueBox.wy, trueBox.wz)

        // View 1: Facing the LONG side (camera along local -Y axis at 42 cm distance, slightly elevated).
        val dist = 0.42
        val eye1 = doubleArrayOf(
            trueBox.wx + sin(yaw) * dist,
            trueBox.wy - cos(yaw) * dist,
            trueBox.wz + 0.06,
        )
        // View 2: Moved ~82 deg to the WIDE side (camera along local +X axis at 40 cm distance).
        val yaw2 = yaw + Math.toRadians(82.0)
        val eye2 = doubleArrayOf(
            trueBox.wx + sin(yaw2) * 0.40,
            trueBox.wy - cos(yaw2) * 0.40,
            trueBox.wz + 0.05,
        )

        val v1 = renderBoxMask(lookAt(eye1, target), trueBox)
        val v2 = renderBoxMask(lookAt(eye2, target), trueBox)

        val res = TwoViewAutoBox.solve(v1, v2, marginM = 0.015)
        assertTrue("Expected success, got $res", res is TwoViewAutoBox.Result.Success)
        val ok = res as TwoViewAutoBox.Result.Success
        val a = ok.anchor

        // Center accuracy within 1.0 cm on every axis.
        assertEquals("anchor=$a sep=${ok.separationDeg} vox=${ok.voxelCount} miss=${ok.rayMissMm}", trueBox.wx, a.wx, 0.012)
        assertEquals(trueBox.wy, a.wy, 0.012)
        assertEquals(trueBox.wz, a.wz, 0.012)

        // Full dimensions should match true (22 x 9 x 14 cm) + 3 cm (1.5 cm margin per side) within 2 cm!
        assertEquals(0.22 + 0.03, a.halfX * 2.0, 0.022)
        assertEquals(0.09 + 0.03, a.halfY * 2.0, 0.022)
        assertEquals(0.14 + 0.03, a.halfZ * 2.0, 0.022)
        assertTrue("Fitted box should be non-cubic: ${a.dimsLabelCm()}", a.isNonCubic)
        assertTrue("Separation angle should be ~82 deg, got ${ok.separationDeg}", ok.separationDeg in 70.0..90.0)

        // Every corner of the true carton MUST be contained inside the fitted Anchor, and a wall 20 cm behind MUST be outside!
        val cosY = cos(yaw); val sinY = sin(yaw)
        for (sx in listOf(-1.0, 1.0)) for (sy in listOf(-1.0, 1.0)) for (sz in listOf(-1.0, 1.0)) {
            val px = trueBox.wx + cosY * (sx * trueBox.halfX) - sinY * (sy * trueBox.halfY)
            val py = trueBox.wy + sinY * (sx * trueBox.halfX) + cosY * (sy * trueBox.halfY)
            val pz = trueBox.wz + sz * trueBox.halfZ
            assertTrue("True corner ($sx,$sy,$sz) must sit inside fitted box", a.contains(px, py, pz))
        }
        // Wall point 25 cm behind object along View 1 sightline must be strictly excluded!
        assertFalse(
            "Background wall behind object must be outside box",
            a.contains(trueBox.wx - sin(yaw) * 0.25, trueBox.wy + cos(yaw) * 0.25, trueBox.wz),
        )
    }

    @Test
    fun solvesBottleFrom65DegreeViews() {
        // Tall cylinder / bottle: diameter 8 cm (r=0.04 m), height 18 cm (halfZ=0.09 m)
        val cx0 = -0.08; val cy0 = 0.10; val cz0 = 0.09
        val radius = 0.04; val halfZ = 0.09
        val target = doubleArrayOf(cx0, cy0, cz0)

        fun renderCylinderMask(pose: RigidPose): TwoViewAutoBox.ViewMask {
            val frameW = 640; val frameH = 480; val maskW = 160; val maskH = 120
            val fx = 520.0; val fy = 520.0; val cx = 320.0; val cy = 240.0
            val sx = maskW.toDouble() / frameW; val sy = maskH.toDouble() / frameH
            val mask = ByteArray(maskW * maskH)
            val eye = pose.cameraCentre()
            val r = pose.r
            for (my in 0 until maskH) {
                val v = (my + 0.5) / sy
                for (mx in 0 until maskW) {
                    val u = (mx + 0.5) / sx
                    val dxc = (u - cx) / fx; val dyc = (v - cy) / fy
                    val dwx = r[0] * dxc + r[3] * dyc + r[6]
                    val dwy = r[1] * dxc + r[4] * dyc + r[7]
                    val dwz = r[2] * dxc + r[5] * dyc + r[8]
                    val ox = eye[0] - cx0; val oy = eye[1] - cy0; val oz = eye[2] - cz0
                    // Intersect ray with finite upright cylinder (x^2 + y^2 <= r^2, |z| <= halfZ)
                    val a = dwx * dwx + dwy * dwy
                    val b = 2.0 * (ox * dwx + oy * dwy)
                    val c = ox * ox + oy * oy - radius * radius
                    val disc = b * b - 4.0 * a * c
                    if (disc >= 0.0 && a > 1e-9) {
                        val sd = sqrt(disc)
                        val t0 = (-b - sd) / (2.0 * a)
                        val t1 = (-b + sd) / (2.0 * a)
                        val z0 = oz + t0 * dwz; val z1 = oz + t1 * dwz
                        if (t1 > 0.05 && maxOf(minOf(z0, z1), -halfZ) <= minOf(maxOf(z0, z1), halfZ)) {
                            mask[my * maskW + mx] = 255.toByte()
                        }
                    }
                }
            }
            return TwoViewAutoBox.ViewMask(pose, frameW, frameH, fx, fy, cx, cy, maskW, maskH, mask)
        }

        val v1 = renderCylinderMask(lookAt(doubleArrayOf(cx0, cy0 - 0.38, cz0 + 0.04), target))
        val a2 = Math.toRadians(65.0)
        val v2 = renderCylinderMask(lookAt(doubleArrayOf(cx0 + sin(a2) * 0.36, cy0 - cos(a2) * 0.36, cz0 + 0.03), target))

        val res = TwoViewAutoBox.solve(v1, v2, marginM = 0.015)
        assertTrue("Expected success on cylinder, got $res", res is TwoViewAutoBox.Result.Success)
        val a = (res as TwoViewAutoBox.Result.Success).anchor
        assertEquals(cx0, a.wx, 0.015)
        assertEquals(cy0, a.wy, 0.015)
        assertEquals(cz0, a.wz, 0.015)
        // Width/depth ~8 cm + 3 cm margin = 11 cm; Height ~18 cm + 3 cm margin = 21 cm
        assertEquals(0.08 + 0.03, a.halfX * 2.0, 0.025)
        assertEquals(0.08 + 0.03, a.halfY * 2.0, 0.025)
        assertEquals(0.18 + 0.03, a.halfZ * 2.0, 0.025)
        assertTrue("Top of bottle must be inside box", a.contains(cx0, cy0, cz0 + halfZ))
        assertTrue("Bottom of bottle must be inside box", a.contains(cx0, cy0, cz0 - halfZ))
    }

    @Test
    fun rejectsViewsThatAreTooCloseInAngle() {
        val trueBox = TargetTracker3D.Anchor(0.0, 0.0, 0.0, 0.08, 0.08, 0.08, true)
        val target = doubleArrayOf(0.0, 0.0, 0.0)
        val v1 = renderBoxMask(lookAt(doubleArrayOf(0.0, -0.40, 0.0), target), trueBox)
        val v2 = renderBoxMask(lookAt(doubleArrayOf(0.05, -0.40, 0.0), target), trueBox) // ~7 deg apart

        val res = TwoViewAutoBox.solve(v1, v2)
        assertTrue("Expected failure for 7 deg separation, got $res", res is TwoViewAutoBox.Result.Failure)
        assertTrue((res as TwoViewAutoBox.Result.Failure).keepFirstView)
    }

    @Test
    fun proportionalResizeKeepsRectangularProportions() {
        val tracker = TargetTracker3D()
        tracker.setScanBox(
            TargetTracker3D.Anchor(
                wx = 0.0, wy = 0.0, wz = 0.0,
                halfX = 0.12, halfY = 0.06, halfZ = 0.08,
                isLaserTarget = true, yawRad = 0.4,
            ),
        )
        tracker.scaleBox(1.25)
        val a = tracker.anchor!!
        assertEquals(0.15, a.halfX, 1e-4)
        assertEquals(0.075, a.halfY, 1e-4)
        assertEquals(0.10, a.halfZ, 1e-4)
        assertEquals(0.4, a.yawRad, 1e-6)
    }

    @Test
    fun xyzGizmoTranslatesAlongOrientedLocalAxesAndProjectsHandles() {
        val tracker = TargetTracker3D()
        val yaw = Math.toRadians(30.0)
        tracker.setScanBox(
            TargetTracker3D.Anchor(
                wx = 0.0, wy = 0.0, wz = 0.10,
                halfX = 0.10, halfY = 0.06, halfZ = 0.08,
                isLaserTarget = true, yawRad = yaw,
            ),
        )
        // Translate +5 cm along local X, -3 cm along local Y, +4 cm along world Z.
        assertTrue(tracker.translateAlongLocalAxis(0, +0.05))
        assertTrue(tracker.translateAlongLocalAxis(1, -0.03))
        assertTrue(tracker.translateAlongLocalAxis(2, +0.04))
        val a = tracker.anchor!!
        assertEquals(cos(yaw) * 0.05 - sin(yaw) * (-0.03), a.wx, 1e-6)
        assertEquals(sin(yaw) * 0.05 + cos(yaw) * (-0.03), a.wy, 1e-6)
        assertEquals(0.14, a.wz, 1e-6)

        // Verify projected gizmo handles are emitted in front of camera.
        val pose = lookAt(doubleArrayOf(0.0, -0.50, 0.25), doubleArrayOf(a.wx, a.wy, a.wz))
        val upd = tracker.update(640, 480, 520.0, 520.0, 320.0, 240.0, pose, null, 0)!!
        assertTrue("Gizmo handles should be projected", upd.gizmoAxesPx != null && upd.gizmoAxesPx.size == 12)
        assertTrue("Gizmo stem lengths should be positive", upd.gizmoStemLenM != null && upd.gizmoStemLenM.all { it > 0.04f })

        // Verify per-axis resize adjusts only the targeted half-extent without moving center or yaw.
        assertTrue(tracker.resizeAlongLocalAxis(0, +0.03))
        assertTrue(tracker.resizeAlongLocalAxis(1, -0.01))
        assertTrue(tracker.resizeAlongLocalAxis(2, +0.02))
        val resized = tracker.anchor!!
        assertEquals(0.13, resized.halfX, 1e-6)
        assertEquals(0.05, resized.halfY, 1e-6)
        assertEquals(0.10, resized.halfZ, 1e-6)
        assertEquals(a.wx, resized.wx, 1e-6)
        assertEquals(a.wy, resized.wy, 1e-6)
        assertEquals(a.wz, resized.wz, 1e-6)
        assertEquals(yaw, resized.yawRad, 1e-6)
    }

    @Test
    fun live60HzReprojectionMatchesUpdateAndClipsCloseUp3DEdges() {
        val tracker = TargetTracker3D()
        val anchor = TargetTracker3D.Anchor(
            wx = 0.05, wy = -0.02, wz = 0.10,
            halfX = 0.11, halfY = 0.06, halfZ = 0.08,
            isLaserTarget = true, yawRad = Math.toRadians(22.0),
        )
        tracker.setScanBox(anchor, clearMesh = true)
        val dist = doubleArrayOf(-0.08, 0.04, 0.001, -0.001, 0.0)
        val corners = FloatArray(16)
        val clipped = FloatArray(48)
        val isTop = BooleanArray(12)
        val gizmo = FloatArray(12)
        val lens = FloatArray(3)

        // 1. Normal viewing distance: all 8 corners in front, bit-exact match with TargetTracker3D.update().
        val poseFar = lookAt(doubleArrayOf(0.05, -0.45, 0.22), doubleArrayOf(anchor.wx, anchor.wy, anchor.wz))
        val upd = tracker.update(640, 480, 520.0, 520.0, 320.0, 240.0, poseFar, null, 0, dist = dist)!!
        val flagsFar = TargetTracker3D.projectAnchorLive60Hz(
            anchor, poseFar, 520.0, 520.0, 320.0, 240.0, dist,
            corners, clipped, isTop, gizmo, lens,
        )
        assertTrue("Expected all 8 corners valid at 45 cm", (flagsFar and 1) != 0)
        assertTrue("Expected gizmo handles valid at 45 cm", (flagsFar and 2) != 0)
        val refCorners = upd.cornersPx!!
        for (i in 0 until 16) {
            assertEquals("Corner[$i] mismatch", refCorners[i], corners[i], 1e-3f)
        }

        // 2. Close-up: camera sits right inside the near face so near corners go behind z=0.05 m while
        //    far corners stay in front -> emits exact near-plane-clipped 3D edges instead of 2D collapse!
        val poseClose = lookAt(doubleArrayOf(0.05, -0.06, 0.10), doubleArrayOf(anchor.wx, anchor.wy + 0.20, anchor.wz))
        val flagsClose = TargetTracker3D.projectAnchorLive60Hz(
            anchor, poseClose, 520.0, 520.0, 320.0, 240.0, dist,
            corners, clipped, isTop, gizmo, lens,
        )
        assertEquals("Not all 8 corners should be in front when close-up", 0, flagsClose and 1)
        val edgeCount = (flagsClose ushr 8) and 0xFF
        assertTrue("Close-up should still emit clipped 3D wireframe edges, got $edgeCount", edgeCount in 4..12)
        for (i in 0 until edgeCount * 4) {
            assertTrue("Clipped edge coord[$i] must be finite", clipped[i].isFinite())
        }

        // 3. Camera turned 180 deg away: box completely behind camera -> flags == 0 (no stale 2D draw).
        val poseBehind = lookAt(doubleArrayOf(0.05, -0.45, 0.10), doubleArrayOf(0.05, -1.0, 0.10))
        val flagsBehind = TargetTracker3D.projectAnchorLive60Hz(
            anchor, poseBehind, 520.0, 520.0, 320.0, 240.0, dist,
            corners, clipped, isTop, gizmo, lens,
        )
        assertEquals("Box behind camera must return flags=0", 0, flagsBehind)
    }
}
