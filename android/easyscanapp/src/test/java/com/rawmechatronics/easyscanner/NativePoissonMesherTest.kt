package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NativePoissonMesherTest {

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
    fun packExtraParams_clampsAllSixSlots() {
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
}
