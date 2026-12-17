package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class NativePoissonMesherTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun depthForVoxel_clampsToMobileSafeRange() {
        // 200mm object @ 0.5mm target -> padded 230mm / 0.5mm = 460 -> ceil(log2(460)) = 9
        assertEquals(9, NativePoissonMesher.depthForVoxel(0.20f, 0.0005f, minDepth = 7, maxDepth = 10))
        // Very fine target on large span clamps at maxDepth
        assertEquals(10, NativePoissonMesher.depthForVoxel(1.50f, 0.0004f, minDepth = 7, maxDepth = 10))
        // Coarse target on tiny object clamps at minDepth
        assertEquals(7, NativePoissonMesher.depthForVoxel(0.05f, 0.005f, minDepth = 7, maxDepth = 10))
    }

    @Test
    fun depthForVoxel_supportsSubQuarterMmAndDepth12() {
        // 150mm object @ 0.15mm target -> padded 172.5mm / 0.15mm = 1150 -> ceil(log2(1150)) = 11
        // (would be 10 if silently clamped at 0.25mm!)
        assertEquals(11, NativePoissonMesher.depthForVoxel(0.15f, 0.00015f, minDepth = 7, maxDepth = 12))
        // 500mm object @ 0.15mm target -> padded 575mm / 0.15mm = 3833 -> ceil(log2(3833)) = 12
        assertEquals(12, NativePoissonMesher.depthForVoxel(0.50f, 0.00015f, minDepth = 7, maxDepth = 12))
        // Default maxDepth allows 11 without clamping to 10
        assertEquals(11, NativePoissonMesher.depthForVoxel(0.50f, 0.0003f))
    }

    @Test
    fun effectiveCellMm_matchesOctreeResolution() {
        // span = 0.20m -> padded = 230mm; depth 8 -> 230 / 256 = 0.8984mm
        val cell8 = NativePoissonMesher.effectiveCellMm(0.20f, 8)
        assertEquals(230f / 256f, cell8, 1e-4f)
        // depth 9 halves cell width
        val cell9 = NativePoissonMesher.effectiveCellMm(0.20f, 9)
        assertEquals(cell8 * 0.5f, cell9, 1e-4f)
        assertTrue(cell9 > 0f)
    }

    @Test
    fun packExtraParams_clampsAllSixSlotsAndDefaultsToDegree2() {
        val defaults = NativePoissonMesher.packExtraParams()
        assertEquals(6, defaults.size)
        assertEquals(2f, defaults[2], 1e-5f)

        val packed = NativePoissonMesher.packExtraParams(
            scale = 3.0f,
            holeFillRatio = -0.1f,
            degree = 5,
            boundaryType = NativePoissonMesher.BOUNDARY_DIRICHLET,
            normalRadiusScale = 2.5f,
            normalSmoothPasses = 9,
        )
        assertEquals(6, packed.size)
        assertEquals(2.5f, packed[0], 1e-5f)
        assertEquals(0f, packed[1], 1e-5f)
        assertEquals(2f, packed[2], 1e-5f)
        assertEquals(1f, packed[3], 1e-5f)
        assertEquals(2.5f, packed[4], 1e-5f)
        assertEquals(6f, packed[5], 1e-5f)
    }

    @Test
    fun laserOnlyExporter_workstationPoissonDefaultsAndDepth12Cap() {
        // Standard 0.8mm preference -> spanDivisor=1024, maxDepth=11, C1 quadratic degree=2
        val stdCfg = LaserOnlyExporter.resolvePoissonConfig(spanM = 0.30f, preferredVoxelMm = 0.8f)
        assertEquals(1024.0, stdCfg.spanDivisor, 1e-6)
        assertEquals(11, stdCfg.maxDepth)
        assertEquals(2, stdCfg.degree)
        assertEquals(2f, stdCfg.extraParams[2], 1e-5f)
        assertEquals(1.35f, stdCfg.samplesPerNode, 1e-5f)
        assertEquals(0.45f, stdCfg.trimLevel, 1e-5f)
        assertEquals(0.005f, stdCfg.islandAreaRatio, 1e-5f)

        // Small fine scan (<=150mm, 0.4mm preferred) -> spanDivisor=1536, maxDepth=11
        val smallFine = LaserOnlyExporter.resolvePoissonConfig(spanM = 0.10f, preferredVoxelMm = 0.4f)
        assertEquals(1536.0, smallFine.spanDivisor, 1e-6)
        assertEquals(11, smallFine.maxDepth)

        // Large scan (>150mm, <=0.5mm preferred) -> maxDepth=12
        val largeFine = LaserOnlyExporter.resolvePoissonConfig(spanM = 0.40f, preferredVoxelMm = 0.5f)
        assertEquals(1536.0, largeFine.spanDivisor, 1e-6)
        assertEquals(12, largeFine.maxDepth)

        // Ultra-fine (<=0.35mm preferred) -> 0.15mm floor honoured and depth strictly <= 12
        val ultraCfg = LaserOnlyExporter.resolvePoissonConfig(spanM = 0.12f, preferredVoxelMm = 0.15f)
        assertEquals(0.15f, ultraCfg.targetVoxelMm, 1e-4f)
        assertEquals(12, ultraCfg.maxDepth)
        assertEquals(10, ultraCfg.depth)

        val giantCfg = LaserOnlyExporter.resolvePoissonConfig(spanM = 2.0f, preferredVoxelMm = 0.15f)
        assertEquals(12, giantCfg.maxDepth)
        assertTrue("Depth must stay <= 12 for mobile RAM safety", giantCfg.depth <= 12)
    }

    @Test
    fun laserOnlyExporter_readLaserPointsMetersAdmitsMacroAndTwoMetreRange() {
        val f32 = File(tmp.root, "range.f32")
        val rawMm = floatArrayOf(
            0f, 0f, 30f,     // 0.03 m -> dropped (<= 0.04 m)
            1f, 2f, 50f,     // 0.05 m -> kept (macro < 8 cm)
            3f, 4f, 400f,    // 0.40 m -> kept
            5f, 6f, 1650f,   // 1.65 m -> kept (1.1..2.0 m)
            7f, 8f, 2100f,   // 2.10 m -> dropped (> 2.00 m)
        )
        val bb = ByteBuffer.allocate(rawMm.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in rawMm) bb.putFloat(v)
        f32.writeBytes(bb.array())

        val pts = LaserOnlyExporter.readLaserPointsMeters(f32)
        assertEquals(9, pts.size)
        assertEquals(0.05f, pts[2], 1e-5f)
        assertEquals(0.40f, pts[5], 1e-5f)
        assertEquals(1.65f, pts[8], 1e-5f)
    }
}
