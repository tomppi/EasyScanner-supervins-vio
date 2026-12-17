package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class LaserReflectionCleanerTest {

    @Test
    fun killsBelowTableMirrorReflectionAndFloatingWhiskerWhilePreservingTableAndBoxWalls() {
        val xyz = ArrayList<Float>()
        val cam = ArrayList<Float>()
        val fids = ArrayList<Int>()
        val tags = ArrayList<Int>() // 0=table, 1=boxWall, 2=mirrorBelowTable, 3=airWhisker

        fun add(wx: Double, wy: Double, wz: Double, cx: Double, cy: Double, cz: Double, fid: Int, tag: Int) {
            xyz.add(wx.toFloat()); xyz.add(wy.toFloat()); xyz.add(wz.toFloat())
            cam.add(cx.toFloat()); cam.add(cy.toFloat()); cam.add(cz.toFloat())
            fids.add(fid)
            tags.add(tag)
        }

        // Simulate 60 orbiting frames around a solid 40x40x50 mm box sitting on a 120x120 mm flat table (z=0).
        for (f in 0 until 60) {
            val fid = f * 5 // spans 30 sweep buckets (div=10)
            val ang = f * (2.0 * Math.PI / 60.0)
            val cx = 0.22 * cos(ang)
            val cy = 0.22 * sin(ang)
            val cz = 0.18

            // Real solid flat table (z = 0, continuous 2 mm laser sweep across [-50..+50 mm]),
            // respecting physical line-of-sight against the opaque x=+0.02 box wall.
            for (ix in -24..24) {
                for (iy in -24..24 step 2) {
                    val tx = ix * 0.002
                    val ty = iy * 0.002 + (f % 2) * 0.002
                    // Skip synthetic rays that would physically pass through the opaque box wall at x=+0.02.
                    if ((tx - 0.020) * (cx - 0.020) < 0.0) {
                        val tHit = (0.020 - tx) / (cx - tx)
                        val yHit = ty + tHit * (cy - ty)
                        val zHit = tHit * cz
                        if (kotlin.math.abs(yHit) <= 0.022 && zHit in 0.002..0.052) continue
                    }
                    add(tx, ty, 0.0, cx, cy, cz, fid, 0)
                }
            }
            // Real solid box wall facing the camera (x = +0.02, y in [-0.02..0.02], z in [0.004..0.050])
            if (cx > 0.04) {
                for (iy in -8..8) {
                    for (iz in 2..20 step 2) {
                        add(0.020, iy * 0.0025, iz * 0.0025, cx, cy, cz, fid, 1)
                    }
                }
            }
            // Glossy mirror reflection BELOW the opaque table (z = -0.022, seen from camera ABOVE table!)
            if (f in 10..28) {
                for (k in 0 until 10) {
                    add(0.015 + k * 0.002, -0.010 + k * 0.002, -0.022, cx, cy, cz, fid, 2)
                }
            }
            // Floating corner specular whisker in empty air above table (seen only in 1 sweep!)
            if (f == 5) {
                for (k in 0 until 12) {
                    add(0.040 + k * 0.001, 0.0, 0.025 + k * 0.001, cx, cy, cz, fid, 3)
                }
            }
        }

        val n = fids.size
        val xyzArr = xyz.toFloatArray()
        val camArr = cam.toFloatArray()
        val fidArr = fids.toIntArray()
        val res = LaserReflectionCleaner.cleanInPlace(xyzArr, camArr, fidArr, n)

        assertTrue("Cleaner should apply: ${res.summary()}", res.applied)

        // Count surviving points by ground-truth region from coordinates
        var keptTable = 0
        var keptWall = 0
        var keptMirror = 0
        var keptWhisker = 0
        for (i in 0 until res.keptCount) {
            val x = xyzArr[i * 3]
            val z = xyzArr[i * 3 + 2]
            when {
                z < -0.010f -> keptMirror++
                x > 0.032f && z > 0.012f -> keptWhisker++
                z > 0.003f -> keptWall++
                else -> keptTable++
            }
        }
        val origTable = tags.count { it == 0 }
        val origWall = tags.count { it == 1 }
        val origMirror = tags.count { it == 2 }

        assertTrue("Real flat table must stay >= 95% intact ($keptTable/$origTable)", keptTable >= (origTable * 0.95).toInt())
        assertTrue("Real box wall must stay >= 95% intact ($keptWall/$origWall)", keptWall >= (origWall * 0.95).toInt())
        assertTrue("Below-table mirror ghost must be >= 95% removed ($keptMirror/$origMirror)", keptMirror <= origMirror / 20)
        assertEquals("Floating single-sweep air whisker must be 100% removed", 0, keptWhisker)
    }

    @Test
    fun inferLaserEmitterCamMetersRecoversBaselinePlane() {
        // Synthetic camera-frame laser points lying on x = +0.0522 m (Fold5 laser plane)
        val frames = ArrayList<FloatArray>()
        for (f in 0 until 10) {
            val pts = FloatArray(30 * 3)
            for (i in 0 until 30) {
                pts[i * 3] = 0.0522f
                pts[i * 3 + 1] = -0.08f + i * 0.005f
                pts[i * 3 + 2] = 0.22f + f * 0.02f
            }
            frames.add(pts)
        }
        val emitter = LaserReflectionCleaner.inferLaserEmitterCamMeters(frames)
        assertNotNull(emitter)
        assertEquals(0.0522f, emitter!![0], 0.001f)
        assertEquals(0.0f, emitter[1], 0.001f)
        assertEquals(0.0f, emitter[2], 0.001f)
    }
}
