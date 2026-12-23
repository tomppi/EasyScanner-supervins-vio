package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.cos
import kotlin.math.sin

class RaCoSelfTestTest {

    private fun resolveAsset(name: String): File {
        val candidates = listOf(
            File("src/main/assets/$name"),
            File("easyscanapp/src/main/assets/$name"),
        )
        return candidates.firstOrNull { it.isFile }
            ?: throw AssertionError("Expected bundled asset $name")
    }

    private fun assertValidTflite(name: String, minBytes: Long) {
        val model = resolveAsset(name)
        assertTrue("$name size should be > $minBytes (was ${model.length()})", model.length() > minBytes)
        val header = ByteArray(8)
        RandomAccessFile(model, "r").use { it.readFully(header) }
        val magic = String(header, 4, 4, Charsets.US_ASCII)
        assertEquals("Expected TFL3 FlatBuffer magic in $name", "TFL3", magic)
    }

    @Test
    fun allRaCoVariantAssetsExistWithValidTfliteMagic() {
        assertValidTflite("raco.tflite", 400_000L)
        assertValidTflite("raco_fast.tflite", 300_000L)
        assertValidTflite("raco_ranker.tflite", 50_000L)
        assertValidTflite("xfeat_desc.tflite", 500_000L)
        assertValidTflite("lighterglue.tflite", 4_000_000L)
        assertValidTflite("lighterglue_w8a16.tflite", 1_000_000L)
    }

    @Test
    fun detectorModesReferenceValidAssetsAndVariants() {
        for (mode in VioDetectorMode.values()) {
            if (mode == VioDetectorMode.XFEAT) {
                assertEquals(-1, mode.racoVariant)
            } else {
                assertTrue("Variant must be in 0..2 for $mode", mode.racoVariant in 0..2)
                assertNotNull("Asset name required for $mode", mode.assetName)
                assertTrue("Asset must exist for $mode", resolveAsset(mode.assetName!!).isFile)
            }
        }
    }

    @Test
    fun covarianceDecomposeRecoversRotatedEllipseAxesAndAngle() {
        val theta = Math.toRadians(35.0)
        val c = cos(theta)
        val s = sin(theta)
        val sigMajor = 3.0
        val sigMinor = 0.8
        val l1 = sigMajor * sigMajor
        val l2 = sigMinor * sigMinor
        val sxx = (l1 * c * c + l2 * s * s).toFloat()
        val sxy = ((l1 - l2) * s * c).toFloat()
        val syy = (l1 * s * s + l2 * c * c).toFloat()

        val e = RaCoCovarianceMath.decompose(sxx, sxy, syy)
        assertEquals(sigMajor.toFloat(), e.sigmaMajorPx, 1e-4f)
        assertEquals(sigMinor.toFloat(), e.sigmaMinorPx, 1e-4f)
        assertEquals(35.0f, e.angleDeg, 1e-3f)
    }

    @Test
    fun covarianceDecomposeHandlesIsotropicAndNonFiniteGracefully() {
        val iso = RaCoCovarianceMath.decompose(4.0f, 0.0f, 4.0f)
        assertEquals(2.0f, iso.sigmaMajorPx, 1e-5f)
        assertEquals(2.0f, iso.sigmaMinorPx, 1e-5f)

        val bad = RaCoCovarianceMath.decompose(Float.NaN, Float.POSITIVE_INFINITY, -1.0f)
        assertEquals(0.0f, bad.sigmaMajorPx, 1e-5f)
        assertEquals(0.0f, bad.sigmaMinorPx, 1e-5f)
    }

    @Test
    fun superVinsDefaultsToPureXFeatAndUsesRaCoCovForCalibration() {
        assertEquals(VioDetectorMode.XFEAT, VioRunner.DEFAULT_DETECTOR_MODE)
        assertEquals(-1, VioRunner.DEFAULT_DETECTOR_MODE.racoVariant)
        assertEquals(VioDetectorMode.RACO_COV, VioRunner.CALIBRATION_DETECTOR_MODE)
        assertEquals(2, VioRunner.CALIBRATION_DETECTOR_MODE.racoVariant)
        assertEquals(0, VioRunner.CALIBRATION_DETECTOR_MODE.mergeMode)
        assertEquals("raco.tflite", VioRunner.CALIBRATION_DETECTOR_MODE.assetName)
        assertTrue(VioRunner.RACO_DISK_PREFIX.startsWith("v8_w8a16"))
    }

    @Test
    fun medianRmsSigmaComputesExactMedian() {
        val covs = floatArrayOf(
            9f, 0f, 9f,
            1f, 0f, 1f,
            4f, 0.5f, 4f,
        )
        assertEquals(2.0, RaCoCovarianceMath.medianRmsSigmaPx(covs, 3), 1e-6)
        assertEquals(0.0, RaCoCovarianceMath.medianRmsSigmaPx(null, 0), 1e-6)
    }
}
