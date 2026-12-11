package com.tomppi.splatproto

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.io.path.createTempDirectory

class ParallaxUpgradeTest {

    @Test
    fun splatImportCapPreservesUpTo240PhotosAndPrefersSharpLowSmearWhenDecimating() {
        assertEquals(240, EasyScanImport.MAX_SPLAT_KEYFRAMES)

        // 160 photos fit completely under the 240 cap with zero dropped frames.
        val dome160 = (0 until 160).map { i ->
            JSONObject()
                .put("file", "splat_photos/s%04d.jpg".format(i))
                .put("sharpness", 1500.0 + i)
                .put("pixel_smear_px", 0.3)
        }
        val kept160 = EasyScanImport.selectSplatEntries(dome160, EasyScanImport.MAX_SPLAT_KEYFRAMES)
        assertEquals(160, kept160.size)

        // When a session exceeds cap (12 photos -> cap 4 -> 4 strata of 3 photos each),
        // sharpness/smear-aware decimation must pick the crispest low-smear photo in every stratum.
        val raw = listOf(
            // Stratum 0: idx 1 is sharpest & crisp
            JSONObject().put("file", "s00.jpg").put("sharpness", 800.0).put("pixel_smear_px", 0.4),
            JSONObject().put("file", "s01.jpg").put("sharpness", 2400.0).put("pixel_smear_px", 0.2),
            JSONObject().put("file", "s02.jpg").put("sharpness", 1100.0).put("pixel_smear_px", 0.8),
            // Stratum 1: idx 4 has high raw sharpness BUT heavy 3.0px smear -> idx 5 (crisp) wins!
            JSONObject().put("file", "s03.jpg").put("sharpness", 900.0).put("pixel_smear_px", 0.5),
            JSONObject().put("file", "s04.jpg").put("sharpness", 2000.0).put("pixel_smear_px", 3.0),
            JSONObject().put("file", "s05.jpg").put("sharpness", 1800.0).put("pixel_smear_px", 0.1),
            // Stratum 2: idx 8 is sharpest
            JSONObject().put("file", "s06.jpg").put("sharpness", 700.0).put("pixel_smear_px", 0.3),
            JSONObject().put("file", "s07.jpg").put("sharpness", 900.0).put("pixel_smear_px", 0.3),
            JSONObject().put("file", "s08.jpg").put("sharpness", 2100.0).put("pixel_smear_px", 0.2),
            // Stratum 3: idx 9 is sharpest
            JSONObject().put("file", "s09.jpg").put("sharpness", 2600.0).put("pixel_smear_px", 0.1),
            JSONObject().put("file", "s10.jpg").put("sharpness", 1200.0).put("pixel_smear_px", 0.2),
            JSONObject().put("file", "s11.jpg").put("sharpness", 1000.0).put("pixel_smear_px", 0.4),
        )
        val picked = EasyScanImport.selectSplatEntries(raw, maxGroups = 4).map { it.getString("file") }
        assertEquals(listOf("s01.jpg", "s05.jpg", "s08.jpg", "s09.jpg"), picked)
    }

    @Test
    fun scanStoreRoundTripsSplatV2TelemetryAndLoadsLegacyJson() {
        val dir = createTempDirectory("scan-v2-telemetry-").toFile()
        try {
            val scan = Scan(dir)
            val cam = ScanCamera(
                index = 0,
                label = "Wide",
                cameraId = "0",
                physicalId = null,
                sensorOrientation = 90,
                intr = Intrinsics(1920, 1440, 1400.0, 1400.0, 960.0, 720.0, 0.0, 0.0, 0.0, 0.0, 0.0, true),
                position = null,
            )
            val imgV2 = ScanImage(
                file = "s0000.jpg",
                camera = 0,
                rig = -1,
                up = floatArrayOf(0f, -1f, 0f),
                timestampNs = 123_456_789L,
                exposureNs = 8_000_000L,
                iso = 250,
                focusDiopters = 2.0f,
                torch = false,
                rsSkewNs = 12_000_000L,
                sharpness = 1842.5f,
                pixelSmearPx = 0.34f,
                aeLocked = true,
                captureSource = "lucky_yuv",
            )
            val imgLegacy = ScanImage(
                file = "s0001.jpg",
                camera = 0,
                rig = -1,
                up = floatArrayOf(0f, -1f, 0f),
                timestampNs = 223_456_789L,
                exposureNs = 0L,
                iso = 0,
                focusDiopters = 0f,
                torch = false,
            )
            scan.write(listOf(cam), listOf(imgV2, imgLegacy))

            val loaded = scan.load()
            assertNotNull(loaded)
            assertEquals(2, loaded!!.images.size)

            val r0 = loaded.images[0]
            assertEquals(8_000_000L, r0.exposureNs)
            assertEquals(250, r0.iso)
            assertEquals(1842.5f, r0.sharpness, 0.1f)
            assertEquals(0.34f, r0.pixelSmearPx, 0.01f)
            assertTrue(r0.aeLocked)
            assertEquals("lucky_yuv", r0.captureSource)

            val r1 = loaded.images[1]
            assertTrue(r1.sharpness.isNaN())
            assertTrue(r1.pixelSmearPx.isNaN())
            assertFalse(r1.aeLocked)
            assertEquals("hd_jpeg", r1.captureSource)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun pipelineSettingsPacksFeatureModeIntoNativeOptions() {
        val hybrid = PipelineSettings(sfmFeatureMode = PipelineSettings.FEATURE_MODE_HYBRID).toNativeOptions()
        assertEquals(PipelineSettings.OPT_COUNT, hybrid.size)
        assertEquals(PipelineSettings.FEATURE_MODE_HYBRID, hybrid[PipelineSettings.OPT_FEATURE_MODE])

        val neural = PipelineSettings(sfmFeatureMode = PipelineSettings.FEATURE_MODE_NEURAL_ONLY).toNativeOptions()
        assertEquals(PipelineSettings.FEATURE_MODE_NEURAL_ONLY, neural[PipelineSettings.OPT_FEATURE_MODE])

        val sift = PipelineSettings(sfmFeatureMode = PipelineSettings.FEATURE_MODE_SIFT_ONLY).toNativeOptions()
        assertEquals(PipelineSettings.FEATURE_MODE_SIFT_ONLY, sift[PipelineSettings.OPT_FEATURE_MODE])
    }
}
