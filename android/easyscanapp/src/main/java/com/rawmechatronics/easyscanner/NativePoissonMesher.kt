package com.rawmechatronics.easyscanner

import android.util.Log
import kotlin.math.ceil
import kotlin.math.ln

/**
 * JNI bridge to `libpoisson_jni.so` — native on-device Screened Poisson Surface Reconstruction
 * (mkazhdan/PoissonRecon v18.76, MIT) with Kazhdan SurfaceTrimmer density trimming and native
 * C++ multi-threaded camera-oriented PCA normal estimation.
 *
 * Replaces TSDF Dual Contouring across all cloud-to-STL export pipelines while keeping
 * [NativeLiveTsdf] intact for real-time incremental live mesh streaming during capture.
 */
object NativePoissonMesher {
    private const val TAG = "NativePoissonMesher"

    val available: Boolean = runCatching {
        System.loadLibrary("poisson_jni")
        true
    }.getOrElse { e ->
        runCatching { Log.i(TAG, "poisson_jni unavailable (JVM host test): " + e.message) }
        false
    }

    /**
     * Reconstructs a Screened Poisson triangle mesh with Kazhdan SurfaceTrimmer density trimming
     * from oriented 3D points `[x, y, z, nx, ny, nz]` (6 floats per point, in metres).
     *
     * @param xyzNxyz packed oriented points (6 * [count] floats)
     * @param rgb optional packed unsigned RGB bytes (3 * [count] bytes) for colored `.ply` output
     * @param weights optional per-point confidence weights ([count] floats, e.g. Laser=4.5 / MVS=2.5 / Splat=1.0)
     * @param count number of input points
     * @param depth max octree depth (typically 8=Coarse, 9=Medium, 10=Fine, 11=High, 12=Ultra; clamped 5..12)
     * @param samplesPerNode Kazhdan `--samplesPerNode` (1.5f clean, 2.0f–3.0f noisier clouds)
     * @param pointWeight Kazhdan `--pointWeight` screening interpolation strength (default 4.0f)
     * @param trimLevel `<= 0f` disables trimming (watertight); `(0, 1]` adaptive relative-depth
     *        trimming (`0.50f` balanced, `0.65f–0.75f` firm for open scans); `> 1f` explicit Kazhdan `--trim` value
     * @param islandAreaRatio remove disconnected floating components below this fraction of area (default 0.005f)
     * @param outStlPath output binary little-endian `.stl` path (empty string to skip)
     * @param outPlyPath optional output colored binary `.ply` path (`null` or empty to skip)
     * @param toMillimetres `true` to scale metre coordinates by 1000 into mm
     * @param outStats5 optional `FloatArray(5)` filled with `[rawTris, keptTris, densMin, densP75, trimThresh]`
     * @return emitted STL triangle count (`> 0` on success, `<= 0` on error/empty)
     */
    const val BOUNDARY_NEUMANN = 0
    const val BOUNDARY_DIRICHLET = 1

    /**
     * Packs optional advanced Poisson solver & trimmer parameters for `extraParams`:
     * `[scale, holeFillRatio, degree, boundaryType, normalRadiusScale, normalSmoothPasses]`.
     */
    fun packExtraParams(
        scale: Float = 1.15f,
        holeFillRatio: Float = 0.001f,
        degree: Int = 2,
        boundaryType: Int = BOUNDARY_NEUMANN,
        normalRadiusScale: Float = 1.0f,
        normalSmoothPasses: Int = 1,
    ): FloatArray = floatArrayOf(
        scale.coerceIn(1.05f, 2.5f),
        holeFillRatio.coerceIn(0f, 0.25f),
        degree.coerceIn(1, 2).toFloat(),
        boundaryType.coerceIn(0, 1).toFloat(),
        normalRadiusScale.coerceIn(0.4f, 4.0f),
        normalSmoothPasses.coerceIn(0, 6).toFloat(),
    )

    @JvmStatic external fun nativeReconstructOriented(
        xyzNxyz: FloatArray,
        rgb: ByteArray?,
        weights: FloatArray?,
        count: Int,
        depth: Int,
        samplesPerNode: Float,
        pointWeight: Float,
        trimLevel: Float,
        islandAreaRatio: Float,
        outStlPath: String,
        outPlyPath: String?,
        toMillimetres: Boolean,
        extraParams: FloatArray?,
        outStats5: FloatArray?,
    ): Int

    /**
     * Reconstructs a Screened Poisson mesh with density trimming from unoriented world points
     * plus each point's capturing camera center (computing smooth camera-oriented PCA normals
     * in native C++ before running Screened Poisson + SurfaceTrimmer).
     */
    @JvmStatic external fun nativeReconstructFromCameraPoints(
        worldXyz: FloatArray,
        camCenters: FloatArray,
        rgb: ByteArray?,
        weights: FloatArray?,
        count: Int,
        depth: Int,
        samplesPerNode: Float,
        pointWeight: Float,
        trimLevel: Float,
        islandAreaRatio: Float,
        outStlPath: String,
        outPlyPath: String?,
        toMillimetres: Boolean,
        extraParams: FloatArray?,
        outStats5: FloatArray?,
    ): Int

    /**
     * Computes a mobile-safe Poisson octree depth matching [targetVoxelM] across [spanM],
     * clamped to `[minDepth, maxDepth]`.
     */
    fun depthForVoxel(
        spanM: Float,
        targetVoxelM: Float,
        minDepth: Int = 7,
        maxDepth: Int = 11,
        scale: Float = 1.15f,
    ): Int {
        val paddedSpan = spanM.coerceAtLeast(0.01f) * scale.coerceIn(1.05f, 2.5f)
        val cell = targetVoxelM.coerceAtLeast(0.0001f)
        val raw = ceil(ln((paddedSpan / cell).toDouble()) / ln(2.0)).toInt()
        return raw.coerceIn(minDepth, maxDepth)
    }

    /** Returns the effective finest octree cell width in mm for reporting in UI / Result. */
    fun effectiveCellMm(spanM: Float, depth: Int, scale: Float = 1.15f): Float {
        val d = depth.coerceIn(5, 12)
        return (spanM.coerceAtLeast(0.01f) * scale.coerceIn(1.05f, 2.5f) * 1000f) / (1 shl d).toFloat()
    }
}
