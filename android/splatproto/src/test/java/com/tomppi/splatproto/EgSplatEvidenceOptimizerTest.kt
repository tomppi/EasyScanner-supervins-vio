package com.tomppi.splatproto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sin
import kotlin.math.sqrt

class EgSplatEvidenceOptimizerTest {

    /** Build an inward-looking orbital camera around the origin at radius `radius`, looking at (0, 0, 0). */
    private fun orbitalView(
        angleRad: Double,
        radius: Double = 0.60,
        elev: Double = 0.15,
        maskFn: ((u: Int, v: Int, w: Int, h: Int) -> Boolean)? = null,
    ): EgSplatEvidenceOptimizer.SupportView {
        val cx = radius * cos(angleRad)
        val cy = radius * sin(angleRad)
        val cz = elev

        // Forward +Z camera axis points from camera C toward origin (0, 0, 0).
        val fxv = -cx; val fyv = -cy; val fzv = -cz
        val fn = sqrt(fxv * fxv + fyv * fyv + fzv * fzv)
        val zx = fxv / fn; val zy = fyv / fn; val zz = fzv / fn

        // World up (0, 0, 1) -> camera right = normalize(forward x up)
        val rx0 = zy * 1.0 - zz * 0.0
        val ry0 = zz * 0.0 - zx * 1.0
        val rz0 = 0.0
        val rn = sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0)
        val xx = rx0 / rn; val xy = ry0 / rn; val xz = rz0 / rn

        // Camera down (+Y in OpenCV) = Z x X
        val yx = zy * xz - zz * xy
        val yy = zz * xx - zx * xz
        val yz = zx * xy - zy * xx

        val r = doubleArrayOf(
            xx, xy, xz,
            yx, yy, yz,
            zx, zy, zz,
        )
        val t = doubleArrayOf(
            -(r[0] * cx + r[1] * cy + r[2] * cz),
            -(r[3] * cx + r[4] * cy + r[5] * cz),
            -(r[6] * cx + r[7] * cy + r[8] * cz),
        )
        val w = 320; val h = 240
        val mask = maskFn?.let { fnMask ->
            ByteArray(w * h) { idx ->
                val u = idx % w
                val v = idx / w
                if (fnMask(u, v, w, h)) 1 else 0
            }
        }
        return EgSplatEvidenceOptimizer.SupportView(
            r = r, t = t, cx = cx, cy = cy, cz = cz,
            fx = 320.0, fy = 320.0, ppx = 160.0, ppy = 120.0,
            w = w, h = h, mask = mask, maskW = if (mask != null) w else 0, maskH = if (mask != null) h else 0,
        )
    }

    private data class TestGaussian(
        val x: Float, val y: Float, val z: Float,
        val alpha: Float,
        val sx: Float, val sy: Float, val sz: Float,
    )

    private fun write3dgsPly(file: File, items: List<TestGaussian>) {
        val header = buildString {
            append("ply\n")
            append("format binary_little_endian 1.0\n")
            append("element vertex ${items.size}\n")
            append("property float x\nproperty float y\nproperty float z\n")
            append("property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n")
            append("property float opacity\n")
            append("property float scale_0\nproperty float scale_1\nproperty float scale_2\n")
            append("property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n")
            append("end_header\n")
        }
        val bb = ByteBuffer.allocate(14 * 4).order(ByteOrder.LITTLE_ENDIAN)
        BufferedOutputStream(FileOutputStream(file)).use { os ->
            os.write(header.toByteArray(Charsets.US_ASCII))
            for (g in items) {
                val c = g.alpha.coerceIn(1e-4f, 1f - 1e-4f)
                val logit = ln(c / (1f - c))
                bb.clear()
                bb.putFloat(g.x); bb.putFloat(g.y); bb.putFloat(g.z)
                bb.putFloat(0.2f); bb.putFloat(0.2f); bb.putFloat(0.2f)
                bb.putFloat(logit)
                bb.putFloat(ln(g.sx)); bb.putFloat(ln(g.sy)); bb.putFloat(ln(g.sz))
                bb.putFloat(1f); bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
                os.write(bb.array())
            }
        }
    }

    @Test
    fun angularSupportSeparatesHighParallaxSurfaceFromSingleViewAndMaskFloaters() {
        // 12 views orbiting a 10 cm radius foreground sphere at the origin (mask foreground inside r <= 65 px).
        val views = (0 until 12).map { k ->
            orbitalView(k * (2.0 * Math.PI / 12.0), radius = 0.60) { u, v, _, _ ->
                val du = u - 160.0
                val dv = v - 120.0
                du * du + dv * dv <= 65.0 * 65.0
            }
        }

        // 1. Well-supported surface point right on the object at (0.04, 0.02, 0.01)
        val surf = EgSplatEvidenceOptimizer.computeAngularSupport(0.04, 0.02, 0.01, views, scaffoldDist = 0.002, scaffoldSigma = 0.015)
        assertTrue("Well-supported surface must have high support >= 0.75, got ${surf.score}", surf.score >= 0.75f)
        assertEquals(0, surf.bgContradictions)
        assertTrue("High parallax expected, got ${surf.robustParallaxDeg}", surf.robustParallaxDeg > 60f)

        // 2. Mid-air floater sitting outside the object silhouette at (0.28, 0.25, 0.05) -> contradicted by masks!
        val floater = EgSplatEvidenceOptimizer.computeAngularSupport(0.28, 0.25, 0.05, views, scaffoldDist = Double.POSITIVE_INFINITY, scaffoldSigma = 0.015)
        assertTrue("Mask-contradicted floater must have very low support <= 0.10, got ${floater.score}", floater.score <= 0.10f)
        assertTrue("Floater must accumulate background contradictions", floater.bgContradictions >= 2)

        // 3. Narrow-baseline low-parallax point seen by only 2 very close cameras (2 deg apart)
        val narrowViews = listOf(
            orbitalView(0.0, radius = 0.60),
            orbitalView(2.0 * Math.PI / 180.0, radius = 0.60),
        )
        val narrow = EgSplatEvidenceOptimizer.computeAngularSupport(0.0, 0.0, 0.0, narrowViews)
        assertTrue("Narrow 2-deg baseline must score much lower than wide parallax: ${narrow.score}", narrow.score < 0.15f)
    }

    @Test
    fun prunesFloatersAndBillboardsWhilePreservingCleanObjectSurfaceAndAttenuatingBorderline() {
        val dir = Files.createTempDirectory("egsplat-test").toFile()
        try {
            val views = (0 until 12).map { k ->
                orbitalView(k * (2.0 * Math.PI / 12.0), radius = 0.60) { u, v, _, _ ->
                    val du = u - 160.0
                    val dv = v - 120.0
                    du * du + dv * dv <= 60.0 * 60.0
                }
            }

            // Build a 10 cm scaffold cloud on the object surface.
            val scafCount = 400
            val scafXyz = FloatArray(scafCount * 6)
            for (i in 0 until scafCount) {
                val th = (i.toDouble() / scafCount) * 2.0 * Math.PI
                val z = ((i % 20) - 10) * 0.005
                scafXyz[i * 6] = (0.05 * cos(th)).toFloat()
                scafXyz[i * 6 + 1] = (0.05 * sin(th)).toFloat()
                scafXyz[i * 6 + 2] = z.toFloat()
                scafXyz[i * 6 + 3] = cos(th).toFloat()
                scafXyz[i * 6 + 4] = sin(th).toFloat()
                scafXyz[i * 6 + 5] = 0f
            }
            val scafCloud = LaserMvsFusion.DenseCloud(scafXyz, ByteArray(scafCount * 3), scafCount, true)
            val scaffold = LaserMvsFusion.SurfaceIndex.fromClouds(scafCloud, null, cellM = 0.01, maxPoints = scafCount)

            val items = ArrayList<TestGaussian>()
            // 300 clean well-supported surface Gaussians
            for (i in 0 until 300) {
                val th = (i.toDouble() / 300.0) * 2.0 * Math.PI
                items += TestGaussian(
                    (0.05 * cos(th)).toFloat(), (0.05 * sin(th)).toFloat(), 0f,
                    alpha = 0.85f, sx = 0.002f, sy = 0.002f, sz = 0.002f,
                )
            }
            // 60 mid-air mask-contradicted floaters
            for (i in 0 until 60) {
                val th = (i.toDouble() / 60.0) * 2.0 * Math.PI
                items += TestGaussian(
                    (0.26 * cos(th)).toFloat(), (0.26 * sin(th)).toFloat(), 0.02f,
                    alpha = 0.70f, sx = 0.003f, sy = 0.003f, sz = 0.003f,
                )
            }
            // 20 huge paper-thin stretched billboards off-scaffold
            for (i in 0 until 20) {
                items += TestGaussian(
                    0.0f, 0.0f, 0.14f,
                    alpha = 0.65f, sx = 0.08f, sy = 0.08f, sz = 0.0005f,
                )
            }

            val srcPly = File(dir, "trained.ply")
            val dstPly = File(dir, "audited.ply")
            write3dgsPly(srcPly, items)

            val stats = EgSplatEvidenceOptimizer.processBinary3dgsPly(
                srcPly = srcPly,
                dstPly = dstPly,
                views = views,
                scaffold = scaffold,
                sceneSpan = 0.20,
            )
            assertNotNull(stats)
            assertEquals(380, stats!!.inputCount)
            assertEquals("All 300 surface Gaussians should survive", 300, stats.keptCount)
            assertEquals("All 60 mid-air floaters should be pruned", 60, stats.prunedFloaters)
            assertEquals("All 20 stretched billboards should be pruned", 20, stats.prunedBillboards)
            assertTrue("Audited PLY must convert cleanly to Cross3DGS D3GSCHK1 checkpoint",
                Cross3dgsCheckpoint.fromPlyCount(dstPly, File(dir, "polish.d3gs")) == 300)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun deadOpacityCleanupStripsTransparentSplatsAndPreservesOpaqueOnes() {
        val dir = Files.createTempDirectory("egsplat-dead-test").toFile()
        try {
            val ply = File(dir, "final.ply")
            val items = ArrayList<TestGaussian>()
            for (i in 0 until 150) items += TestGaussian(0f, 0f, 0f, alpha = 0.80f, sx = 0.002f, sy = 0.002f, sz = 0.002f)
            for (i in 0 until 40) items += TestGaussian(0.1f, 0f, 0f, alpha = 0.004f, sx = 0.002f, sy = 0.002f, sz = 0.002f)
            write3dgsPly(ply, items)

            val removed = EgSplatEvidenceOptimizer.pruneDeadOpacityPly(ply, minAlpha = 0.015f)
            assertEquals(40, removed)
            assertEquals(150, Cross3dgsCheckpoint.fromPlyCount(ply, File(dir, "check.d3gs")))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun readColmapPosesSkipsPoints2dLinesAndFiltersPrimaryCameraId() {
        val dir = Files.createTempDirectory("egsplat-colmap-parse").toFile()
        try {
            val imagesTxt = File(dir, "images.txt")
            // Realistic 2-line-per-image COLMAP file where POINTS2D[] rows have >= 12 numeric tokens
            // AND mixed camera_id=1 (Wide) / camera_id=2 (Ultrawide) entries.
            imagesTxt.writeText(
                "# Image list with two lines of data per image\n" +
                    "1 1 0 0 0 0.1 0.2 0.3 1 s0000.jpg\n" +
                    "10.5 20.5 1 30.5 40.5 2 50.5 60.5 3 70.5 80.5 4\n" +
                    "2 1 0 0 0 0.4 0.5 0.6 2 s0000_c1.jpg\n" +
                    "11.5 21.5 5 31.5 41.5 6 51.5 61.5 7 71.5 81.5 8\n" +
                    "3 1 0 0 0 0.7 0.8 0.9 1 s0001.jpg\n" +
                    "12.5 22.5 9 32.5 42.5 10 52.5 62.5 11 72.5 82.5 12\n",
            )

            val allPoses = LaserMvsFusion.readColmapPoses(imagesTxt)!!
            assertEquals("POINTS2D lines must never be parsed as fake poses", 3, allPoses.size)
            assertTrue(allPoses.containsKey("s0000.jpg"))
            assertTrue(allPoses.containsKey("s0000_c1.jpg"))
            assertTrue(allPoses.containsKey("s0001.jpg"))

            val primaryOnly = LaserMvsFusion.readColmapPoses(imagesTxt, onlyCameraId = 1)!!
            assertEquals("onlyCameraId=1 must exclude Ultrawide camera_id=2 views", 2, primaryOnly.size)
            assertTrue(primaryOnly.containsKey("s0000.jpg"))
            assertTrue(primaryOnly.containsKey("s0001.jpg"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun checkpointRoundTripPreservesEgSplatAttenuatedLowOpacity() {
        val dir = Files.createTempDirectory("egsplat-ckpt-opac").toFile()
        try {
            val ply = File(dir, "audited.ply")
            val ckpt = File(dir, "polish.d3gs")
            write3dgsPly(
                ply,
                listOf(
                    TestGaussian(0f, 0f, 0f, alpha = 0.02f, sx = 0.002f, sy = 0.002f, sz = 0.002f),
                    TestGaussian(0.1f, 0f, 0f, alpha = 0.85f, sx = 0.002f, sy = 0.002f, sz = 0.002f),
                ),
            )
            assertEquals(2, Cross3dgsCheckpoint.fromPlyCount(ply, ckpt))
            val bb = ByteBuffer.wrap(ckpt.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            // Skip magic(8) + count(8) + 2*means(32) = 48 bytes -> scales_opac[0] = (sx, sy, sz, alpha)
            bb.position(16 + 2 * 16)
            bb.float; bb.float; bb.float
            val alpha0 = bb.float
            bb.float; bb.float; bb.float
            val alpha1 = bb.float
            assertEquals("Attenuated alpha=0.02 must survive checkpoint conversion without 0.05 floor resurrection", 0.02f, alpha0, 1e-4f)
            assertEquals(0.85f, alpha1, 1e-4f)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun nearCameraFloaterAndPhotometricallyInconsistentFogAreRejectedWhileUnmaskedBackgroundSurvives() {
        // 8 unmasked cameras looking toward the origin from radius 0.60 m.
        // Background in every camera is warm beige (210, 195, 175).
        val w = 320; val h = 240
        val beigeRgb = ByteArray(w * h * 3)
        for (k in 0 until w * h) {
            beigeRgb[k * 3] = 210.toByte()
            beigeRgb[k * 3 + 1] = 195.toByte()
            beigeRgb[k * 3 + 2] = 175.toByte()
        }
        val views = (0 until 8).map { k ->
            val v = orbitalView(k * (Math.PI / 16.0), radius = 0.60, elev = 0.15)
            v.copy(rgb = beigeRgb, rgbW = w, rgbH = h)
        }

        // 1. Near-camera floater 4 cm in front of camera 0 (previously rewarded with huge baseline/depth!)
        val c0 = views[0]
        val nearCam = EgSplatEvidenceOptimizer.computeAngularSupport(
            wx = c0.cx * 0.94, wy = c0.cy * 0.94, wz = c0.cz * 0.94,
            views = views,
            rG = 0.82f, gG = 0.76f, bG = 0.69f,
        )
        assertTrue("Near-camera floater must trigger nearCameraViolation", nearCam.nearCameraViolation)
        assertEquals("Near-camera floater must score 0.0, never rewarded", 0f, nearCam.score, 1e-6f)

        // 2. Photometrically inconsistent dark-blue mid-air floater seen by all 8 beige views
        val badColor = EgSplatEvidenceOptimizer.computeAngularSupport(
            wx = 0.0, wy = 0.0, wz = 0.0,
            views = views,
            rG = 0.05f, gG = 0.10f, bG = 0.90f,
        )
        assertEquals("Zero views should match dark-blue over beige", 0, badColor.photoConsistentViews)
        assertEquals("Photometrically contradicted floater must score 0.0", 0f, badColor.score, 1e-6f)

        // 3. Real distant background wall point at small baseline/depth, matching beige across views
        val bgWall = EgSplatEvidenceOptimizer.computeAngularSupport(
            wx = -2.0, wy = -0.3, wz = -0.5,
            views = views,
            rG = 210f / 255f, gG = 195f / 255f, bG = 175f / 255f,
        )
        assertTrue("Background wall must match >= 3 views photometrically (got ${bgWall.photoConsistentViews})", bgWall.photoConsistentViews >= 3)
        assertTrue(
            "Photometrically consistent background wall must survive pruning (> ${EgSplatEvidenceOptimizer.PRUNE_SUPPORT_THRESH}), got ${bgWall.score}",
            bgWall.score > EgSplatEvidenceOptimizer.PRUNE_SUPPORT_THRESH,
        )
    }
}
