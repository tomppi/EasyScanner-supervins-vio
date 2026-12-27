package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.abs
import kotlin.math.sin

class PreScanTableSurfaceTest {

    @Test
    fun fitsBowedTableHeightmapAndRoundTripsJson() {
        // Synthesize a bowed 24x24 cm wooden table at z ≈ 0.050 m with ±2.5 mm sinusoidal bow.
        val xs = ArrayList<Double>()
        val ys = ArrayList<Double>()
        val zs = ArrayList<Double>()
        for (ix in -12..12) {
            for (iy in -12..12) {
                val x = ix * 0.01
                val y = iy * 0.01
                val bow = 0.0025 * sin(x * 22.0)
                xs.add(x)
                ys.add(y)
                zs.add(0.050 + bow)
            }
        }
        val surface = PreScanTableSurface.fitFromWorldPoints(
            xs.toDoubleArray(), ys.toDoubleArray(), zs.toDoubleArray(), xs.size,
        )
        assertNotNull("Expected valid table surface fit", surface)
        surface!!
        assertTrue("Expected near-horizontal normal nz > 0.99, got ${surface.nz}", surface.nz > 0.99)
        assertTrue("Expected populated 15 mm heightmap cells, got ${surface.cells.size}", surface.cells.size >= 40)

        // Local 2D heightmap must cancel the ±2.5 mm bow to well under 0.5 mm!
        val hLocal = surface.localHeightMeters(0.07, 0.00, 0.050 + 0.0025 * sin(0.07 * 22.0))
        assertTrue("Expected bowed table local residual < 0.8 mm, got ${abs(hLocal) * 1000.0} mm", abs(hLocal) < 0.0008)

        // JSON persistence round-trip
        val dir = Files.createTempDirectory("es_table_test").toFile()
        try {
            val file = File(dir, PreScanTableSurface.FILE_NAME)
            assertTrue(surface.saveToFile(file))
            val loaded = PreScanTableSurface.loadFromFile(file)
            assertNotNull(loaded)
            loaded!!
            assertEquals(surface.nx, loaded.nx, 1e-6)
            assertEquals(surface.ny, loaded.ny, 1e-6)
            assertEquals(surface.nz, loaded.nz, 1e-6)
            assertEquals(surface.d, loaded.d, 1e-6)
            assertEquals(surface.cells.size, loaded.cells.size)
            assertEquals(
                surface.localHeightMeters(0.07, 0.0, 0.060),
                loaded.localHeightMeters(0.07, 0.0, 0.060),
                1e-4,
            )
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun twoStageFootprintSubtractionRemovesBowedTableWhilePreservingBottomSeam() {
        // 1. Pre-scan sweep of bowed wooden table (±2.2 mm bow across 24 cm).
        val preX = ArrayList<Double>()
        val preY = ArrayList<Double>()
        val preZ = ArrayList<Double>()
        for (ix in -24..24) {
            for (iy in -24..24) {
                val x = ix * 0.005
                val y = iy * 0.005
                preX.add(x)
                preY.add(y)
                preZ.add(0.020 + 0.0022 * sin(x * 24.0))
            }
        }
        val surface = PreScanTableSurface.fitFromWorldPoints(
            preX.toDoubleArray(), preY.toDoubleArray(), preZ.toDoubleArray(), preX.size,
        )!!

        // 2. Scan cloud: dense bowed table points + 36x36x70 mm box sitting on table (including 1.2..3 mm bottom seam!).
        val cloud = ArrayList<Float>(16000 * 3)
        var tablePts = 0
        var boxPts = 0
        var bottomSeamPts = 0
        val isTable = ArrayList<Boolean>()
        val isBox = ArrayList<Boolean>()
        val isBottomSeam = ArrayList<Boolean>()

        // Bowed table points across 20x20 cm with ±0.4 mm sensor noise
        var rng = 1234567L
        fun nextNoiseMm(): Double {
            rng = rng * 6364136223846793005L + 1442695040888963407L
            return (((rng ushr 33).toDouble() / Int.MAX_VALUE.toDouble()) - 0.5) * 0.8
        }
        for (ix in -40..40) {
            for (iy in -40..40) {
                val x = ix * 0.0025
                val y = iy * 0.0025
                if (abs(x) <= 0.019 && abs(y) <= 0.019) continue
                val z = 0.020 + 0.0022 * sin(x * 24.0) + nextNoiseMm() * 0.001
                cloud.add(x.toFloat()); cloud.add(y.toFloat()); cloud.add(z.toFloat())
                isTable.add(true); isBox.add(false); isBottomSeam.add(false)
                tablePts++
            }
        }
        // Box walls from h = 1.2 mm up to 70 mm (4 walls, dense sampling)
        for (ih in 0 until 70) {
            val h = 0.0012 + ih * 0.001
            val isBot = h in 0.0010..0.0030
            for (s in -9..9) {
                val u = s * 0.002
                val walls = arrayOf(
                    doubleArrayOf(-0.018, u),
                    doubleArrayOf(0.018, u),
                    doubleArrayOf(u, -0.018),
                    doubleArrayOf(u, 0.018),
                )
                for (w in walls) {
                    val x = w[0]; val y = w[1]
                    val zTbl = 0.020 + 0.0022 * sin(x * 24.0)
                    cloud.add(x.toFloat()); cloud.add(y.toFloat()); cloud.add((zTbl + h).toFloat())
                    isTable.add(false); isBox.add(true); isBottomSeam.add(isBot)
                    boxPts++
                    if (isBot) bottomSeamPts++
                }
            }
        }

        val anchor = TargetTracker3D.Anchor(
            wx = 0.0, wy = 0.0, wz = 0.070,
            halfX = 0.08, halfY = 0.08, halfZ = 0.07,
            isLaserTarget = true,
        )
        val total = cloud.size / 3
        val iso = surface.computeObjectOnlyMask(cloud.toFloatArray(), total, anchor = anchor)

        var keptTable = 0
        var keptBox = 0
        var keptBot = 0
        for (i in 0 until total) {
            if (!iso.keepMask[i]) continue
            if (isTable[i]) keptTable++
            if (isBox[i]) keptBox++
            if (isBottomSeam[i]) keptBot++
        }
        val tableRemovedPct = 100.0 * (1.0 - keptTable.toDouble() / tablePts)
        val boxKeptPct = 100.0 * keptBox / boxPts
        val botKeptPct = 100.0 * keptBot / bottomSeamPts

        assertTrue("Expected >99% table removed, got $tableRemovedPct%", tableRemovedPct >= 99.0)
        assertTrue("Expected >99% box kept, got $boxKeptPct%", boxKeptPct >= 99.0)
        assertTrue("Expected >85% bottom 1-3mm seam kept, got $botKeptPct%", botKeptPct >= 85.0)
    }
}
