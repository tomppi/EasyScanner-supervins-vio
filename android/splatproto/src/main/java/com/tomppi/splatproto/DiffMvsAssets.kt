package com.tomppi.splatproto

import android.content.Context
import android.util.Log
import com.rawmechatronics.easyscanner.AssetCopy
import java.io.File

/**
 * Stages the 6 lightweight CasDiffMVS_MVG TFLite sub-models (~3.5 MB total, Apache-2.0) from
 * APK assets to app-private files storage once and passes their path + `nativeLibraryDir`
 * (for Qualcomm QNN Hexagon HTP acceleration) to `libparallaxcore.so`.
 */
object DiffMvsAssets {
    private const val TAG = "DiffMvsAssets"
    internal val MODEL_FILES = listOf(
        "diffmvs_feature.tflite",
        "diffmvs_context.tflite",
        "diffmvs_viewwt.tflite",
        "diffmvs_costreg.tflite",
        "diffmvs_update2.tflite",
        "diffmvs_update3.tflite",
    )

    @Volatile private var configured = false

    fun ensureAndConfigure(context: Context): Boolean {
        val dir = File(context.filesDir, "diffmvs")
        val libDir = context.applicationInfo.nativeLibraryDir ?: ""
        if (configured && MODEL_FILES.all { File(dir, it).let { f -> f.isFile && f.length() > 256L } }) {
            NativeCore.setDiffMvsPaths(dir.absolutePath, libDir)
            return true
        }
        return runCatching {
            dir.mkdirs()
            for (name in MODEL_FILES) {
                AssetCopy.ensure(context, "diffmvs/$name", File(dir, name))
            }
            NativeCore.setDiffMvsPaths(dir.absolutePath, libDir)
            configured = true
            Log.i(TAG, "CasDiffMVS models staged at ${dir.absolutePath}")
            true
        }.onFailure { err ->
            Log.w(TAG, "CasDiffMVS assets unavailable; classic PatchMatch fallback will run", err)
        }.getOrDefault(false)
    }
}
