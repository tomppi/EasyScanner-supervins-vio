package com.tomppi.splatproto

import android.content.Context
import kotlin.math.roundToInt

/** User-tunable pipeline settings: Parallax SfM + U2Net NPU masking + Cross3DGS training. */
data class PipelineSettings(
    val sfmFeatureSide: Int = 1600,
    val sfmMaxFeatures: Int = 6000,
    val sfmMatchWindow: Int = 10,
    val sfmRatio: Float = 0.8f,
    val sfmMaxReproj: Float = 4f,
    val sfmMinTriAngle: Float = 1.5f,
    val sfmDense: Boolean = true,
    val sfmDenseMaxSide: Int = 1280,
    val sfmDenseMaxImages: Int = 64,
    val sfmRollingShutter: Boolean = false,
    /** Feature frontend: 0 = Hybrid (SIFT + XFeat/LighterGlue NPU), 1 = XFeat+LighterGlue Fast (NPU), 2 = SIFT Classic. */
    val sfmFeatureMode: Int = FEATURE_MODE_HYBRID,
    /** Experimental: enable optical image stabilisation while capturing. */
    val ois: Boolean = false,
    val sfmMarkerMm: Float = 0f,
    // Cross3DGS Vulkan trainer parameters.
    val trainSteps: Int = 4_000,
    val maxSplats: Int = 300_000,
    val maxResolution: Int = 960,
    val shDegree: Int = 3,
    /** When true, U2Net masks composite background pixels to pure black for Cross3DGS. */
    val useMasks: Boolean = true,
    val ssimWeight: Float = 0.2f,
    /** Cross3DGS density strategy: "mcmc" or "fixed". */
    val densityStrategy: String = "mcmc",
    val mcmcCloneOffset: Float = 0.5f,
    val mcmcGradientSampling: Float = 1.5f,
    /** EGSplat-style multiview Angular Support pruning, opacity attenuation & fixed-topology polish. */
    val egsplatEvidenceGuided: Boolean = true,
    /** U2Net NPU masking knobs; defaults are tuned on captured scans. */
    val maskTta: Boolean = true,
    val maskTwoPass: Boolean = true,
    val maskCropMargin: Float = 1.35f,
    val maskThreshold: Float = 0.55f,
    val maskGuidedRadius: Int = 8,
    val maskClosePx: Int = 3,
    /** Target finest octree cell width (mm) for post-process Laser + Dense MVS Poisson STL fusion. */
    val fusionVoxelMm: Float = 0.5f,
    /** Max Screened Poisson octree depth (5..12) for Fusion STL meshing (matches Laser-Only). */
    val poissonMaxDepth: Int = 11,
    /** Adaptive density trimming level: 0.0 = watertight / close all holes; 0.01..1.0 = SurfaceTrimmer strength. */
    val poissonTrimLevel: Float = 0.55f,
    /** Kazhdan --samplesPerNode smoothness (1.0 crisp .. 40.0 ultra smooth). */
    val poissonSamplesPerNode: Float = 1.35f,
    /** Kazhdan --pointWeight screening fidelity (0.0 unscreened smooth .. 16.0 tight lock). */
    val poissonPointWeight: Float = 5.0f,
    /** B-spline FEM degree: 1 = Linear (fast), 2 = Quadratic (C1 smooth, matches Laser-Only). */
    val poissonDegree: Int = 2,
    /** Boundary condition: 0 = Neumann (natural close), 1 = Dirichlet (tight closed shell). */
    val poissonBoundary: Int = 0,
    /** Bounding cube padding scale factor (1.05..2.00). */
    val poissonScale: Float = 1.15f,
    /** Trimmed hole merge ratio (0.0..0.05). */
    val poissonHoleFillRatio: Float = 0.001f,
    /** Disconnected floating island prune ratio (0.0..0.10). */
    val poissonIslandRatio: Float = 0.005f,
) {
    companion object {
        private const val PREFS = "pipeline_settings"

        // Option array slot layout shared with NativeCore.reconstruct() and jni_bridge.cpp (P2-16).
        const val OPT_DENSE = 0
        const val OPT_FEATURE_MAX_SIDE = 1
        const val OPT_MAX_FEATURES = 2
        const val OPT_DENSE_MAX_SIDE = 3
        const val OPT_MAX_DENSE_IMAGES = 4
        const val OPT_MARKER_SIZE_MM = 5
        const val OPT_MATCH_WINDOW = 6
        const val OPT_RATIO_TEST_MILLI = 7
        const val OPT_MAX_REPROJ_MILLI = 8
        const val OPT_MIN_TRI_ANGLE_MILLI = 9
        const val OPT_ROLLING_SHUTTER_MODE = 10
        const val OPT_FEATURE_MODE = 11
        const val OPT_COUNT = 12

        const val SFM_FLOAT_SCALE = 1000
        const val ROLLING_SHUTTER_DEFAULT = 0
        const val ROLLING_SHUTTER_OFF = 1
        const val ROLLING_SHUTTER_ON = 2

        /** 0 = Hybrid SIFT + XFeat/LighterGlue (NPU), 1 = XFeat+LighterGlue Fast (NPU), 2 = SIFT Classic. */
        const val FEATURE_MODE_HYBRID = 0
        const val FEATURE_MODE_NEURAL_ONLY = 1
        const val FEATURE_MODE_SIFT_ONLY = 2

        /**
         * Packs all Parallax SfM/MVS parameters into the `IntArray` consumed by `NativeCore.reconstruct`
         * and `jni_bridge.cpp`. Non-positive numeric slots (`<= 0`) preserve `parallax::Options` defaults.
         */
        fun packNativeOptions(
            dense: Boolean = true,
            featureMaxSide: Int = 0,
            maxFeatures: Int = 0,
            denseMaxSide: Int = 0,
            maxDenseImages: Int = 0,
            markerSizeMm: Int = 0,
            matchWindow: Int = 0,
            ratioTest: Float = 0f,
            maxReprojError: Float = 0f,
            minTriAngleDeg: Float = 0f,
            rollingShutter: Boolean? = null,
            featureMode: Int = FEATURE_MODE_HYBRID,
        ): IntArray = intArrayOf(
            if (dense) 1 else 0,
            featureMaxSide.coerceAtLeast(0),
            maxFeatures.coerceAtLeast(0),
            denseMaxSide.coerceAtLeast(0),
            maxDenseImages.coerceAtLeast(0),
            markerSizeMm.coerceAtLeast(0),
            matchWindow.coerceAtLeast(0),
            if (ratioTest.isFinite() && ratioTest > 0f) (ratioTest * SFM_FLOAT_SCALE).roundToInt() else 0,
            if (maxReprojError.isFinite() && maxReprojError > 0f) (maxReprojError * SFM_FLOAT_SCALE).roundToInt() else 0,
            if (minTriAngleDeg.isFinite() && minTriAngleDeg > 0f) (minTriAngleDeg * SFM_FLOAT_SCALE).roundToInt() else 0,
            when (rollingShutter) {
                null -> ROLLING_SHUTTER_DEFAULT
                false -> ROLLING_SHUTTER_OFF
                true -> ROLLING_SHUTTER_ON
            },
            featureMode.coerceIn(FEATURE_MODE_HYBRID, FEATURE_MODE_SIFT_ONLY),
        )

        fun load(context: Context): PipelineSettings {
            val p = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val d = PipelineSettings()
            // One-time migration for untouched legacy coarse Fusion defaults (depth 9 + linear degree 1)
            // up to full accuracy-first depth 11 + quadratic C1 B-splines matching Laser-Only.
            val rawDepth = p.getInt("poissonMaxDepth", d.poissonMaxDepth)
            val rawDegree = p.getInt("poissonDegree", d.poissonDegree)
            val needsPoissonUpgrade = !p.getBoolean("fusion_poisson_v2_migrated", false) &&
                rawDepth <= 9 && rawDegree == 1
            val effDepth = if (needsPoissonUpgrade) d.poissonMaxDepth else rawDepth
            val effDegree = if (needsPoissonUpgrade) d.poissonDegree else rawDegree
            val effSpn = if (needsPoissonUpgrade) d.poissonSamplesPerNode else p.getFloat("poissonSamplesPerNode", d.poissonSamplesPerNode)
            val effPw = if (needsPoissonUpgrade) d.poissonPointWeight else p.getFloat("poissonPointWeight", d.poissonPointWeight)
            if (!p.getBoolean("fusion_poisson_v2_migrated", false)) {
                p.edit()
                    .putBoolean("fusion_poisson_v2_migrated", true)
                    .putInt("poissonMaxDepth", effDepth.coerceIn(5, 12))
                    .putInt("poissonDegree", effDegree.coerceIn(1, 2))
                    .putFloat("poissonSamplesPerNode", effSpn.coerceIn(1f, 40f))
                    .putFloat("poissonPointWeight", effPw.coerceIn(0f, 16f))
                    .apply()
            }
            return PipelineSettings(
                sfmFeatureSide = p.getInt("sfmFeatureSide", d.sfmFeatureSide),
                sfmMaxFeatures = p.getInt("sfmMaxFeatures", d.sfmMaxFeatures),
                sfmMatchWindow = p.getInt("sfmMatchWindow", d.sfmMatchWindow),
                sfmRatio = p.getFloat("sfmRatio", d.sfmRatio),
                sfmMaxReproj = p.getFloat("sfmMaxReproj", d.sfmMaxReproj),
                sfmMinTriAngle = p.getFloat("sfmMinTriAngle", d.sfmMinTriAngle),
                sfmDense = p.getBoolean("sfmDense", d.sfmDense),
                sfmDenseMaxSide = p.getInt("sfmDenseMaxSide", d.sfmDenseMaxSide),
                sfmDenseMaxImages = p.getInt("sfmDenseMaxImages", d.sfmDenseMaxImages),
                sfmRollingShutter = p.getBoolean("sfmRollingShutter", d.sfmRollingShutter),
                sfmFeatureMode = p.getInt("sfmFeatureMode", d.sfmFeatureMode).coerceIn(FEATURE_MODE_HYBRID, FEATURE_MODE_SIFT_ONLY),
                ois = p.getBoolean("ois", d.ois),
                sfmMarkerMm = p.getFloat("sfmMarkerMm", d.sfmMarkerMm),
                trainSteps = p.getInt("trainSteps", d.trainSteps),
                maxSplats = p.getInt("maxSplats", d.maxSplats),
                maxResolution = p.getInt("maxResolution", d.maxResolution),
                shDegree = p.getInt("shDegree", d.shDegree),
                useMasks = p.getBoolean("useMasks", d.useMasks),
                ssimWeight = p.getFloat("ssimWeight", d.ssimWeight),
                densityStrategy = p.getString("densityStrategy", d.densityStrategy) ?: d.densityStrategy,
                mcmcCloneOffset = p.getFloat("mcmcCloneOffset", d.mcmcCloneOffset),
                mcmcGradientSampling = p.getFloat("mcmcGradientSampling", d.mcmcGradientSampling),
                egsplatEvidenceGuided = p.getBoolean("egsplatEvidenceGuided", d.egsplatEvidenceGuided),
                maskTta = p.getBoolean("maskTta", d.maskTta),
                maskTwoPass = p.getBoolean("maskTwoPass", d.maskTwoPass),
                maskCropMargin = p.getFloat("maskCropMargin", d.maskCropMargin),
                maskThreshold = p.getFloat("maskThreshold", d.maskThreshold),
                maskGuidedRadius = p.getInt("maskGuidedRadius", d.maskGuidedRadius),
                maskClosePx = p.getInt("maskClosePx", d.maskClosePx),
                fusionVoxelMm = p.getFloat("fusionVoxelMm", d.fusionVoxelMm).coerceIn(0.15f, 6.0f),
                poissonMaxDepth = effDepth.coerceIn(5, 12),
                poissonTrimLevel = p.getFloat("poissonTrimLevel", d.poissonTrimLevel).coerceIn(0f, 1f),
                poissonSamplesPerNode = effSpn.coerceIn(1f, 40f),
                poissonPointWeight = effPw.coerceIn(0f, 16f),
                poissonDegree = effDegree.coerceIn(1, 2),
                poissonBoundary = p.getInt("poissonBoundary", d.poissonBoundary).coerceIn(0, 1),
                poissonScale = p.getFloat("poissonScale", d.poissonScale).coerceIn(1.05f, 2.0f),
                poissonHoleFillRatio = p.getFloat("poissonHoleFillRatio", d.poissonHoleFillRatio).coerceIn(0f, 0.05f),
                poissonIslandRatio = p.getFloat("poissonIslandRatio", d.poissonIslandRatio).coerceIn(0f, 0.10f),
            )
        }
    }

    /**
     * Converts this settings snapshot into the full 11-slot `options` array forwarded through
     * `ReconstructionService` -> `NativeCore.reconstruct` -> `jni_bridge.cpp` -> `parallax::Options`.
     */
    fun toNativeOptions(markerSizeMm: Int = 0): IntArray = packNativeOptions(
        dense = sfmDense,
        featureMaxSide = sfmFeatureSide,
        maxFeatures = sfmMaxFeatures,
        denseMaxSide = sfmDenseMaxSide,
        maxDenseImages = sfmDenseMaxImages,
        markerSizeMm = markerSizeMm,
        matchWindow = sfmMatchWindow,
        ratioTest = sfmRatio,
        maxReprojError = sfmMaxReproj,
        minTriAngleDeg = sfmMinTriAngle,
        rollingShutter = sfmRollingShutter,
        featureMode = sfmFeatureMode,
    )

    fun save(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putInt("sfmFeatureSide", sfmFeatureSide)
            .putInt("sfmMaxFeatures", sfmMaxFeatures)
            .putInt("sfmMatchWindow", sfmMatchWindow)
            .putFloat("sfmRatio", sfmRatio)
            .putFloat("sfmMaxReproj", sfmMaxReproj)
            .putFloat("sfmMinTriAngle", sfmMinTriAngle)
            .putBoolean("sfmDense", sfmDense)
            .putInt("sfmDenseMaxSide", sfmDenseMaxSide)
            .putInt("sfmDenseMaxImages", sfmDenseMaxImages)
            .putBoolean("sfmRollingShutter", sfmRollingShutter)
            .putInt("sfmFeatureMode", sfmFeatureMode.coerceIn(FEATURE_MODE_HYBRID, FEATURE_MODE_SIFT_ONLY))
            .putBoolean("ois", ois)
            .putFloat("sfmMarkerMm", sfmMarkerMm)
            .putInt("trainSteps", trainSteps)
            .putInt("maxSplats", maxSplats)
            .putInt("maxResolution", maxResolution)
            .putInt("shDegree", shDegree)
            .putBoolean("useMasks", useMasks)
            .putFloat("ssimWeight", ssimWeight)
            .putString("densityStrategy", densityStrategy)
            .putFloat("mcmcCloneOffset", mcmcCloneOffset)
            .putFloat("mcmcGradientSampling", mcmcGradientSampling)
            .putBoolean("egsplatEvidenceGuided", egsplatEvidenceGuided)
            .putBoolean("maskTta", maskTta)
            .putBoolean("maskTwoPass", maskTwoPass)
            .putFloat("maskCropMargin", maskCropMargin)
            .putFloat("maskThreshold", maskThreshold)
            .putInt("maskGuidedRadius", maskGuidedRadius)
            .putInt("maskClosePx", maskClosePx)
            .putFloat("fusionVoxelMm", fusionVoxelMm.coerceIn(0.15f, 6.0f))
            .putInt("poissonMaxDepth", poissonMaxDepth.coerceIn(5, 12))
            .putFloat("poissonTrimLevel", poissonTrimLevel.coerceIn(0f, 1f))
            .putFloat("poissonSamplesPerNode", poissonSamplesPerNode.coerceIn(1f, 40f))
            .putFloat("poissonPointWeight", poissonPointWeight.coerceIn(0f, 16f))
            .putInt("poissonDegree", poissonDegree.coerceIn(1, 2))
            .putInt("poissonBoundary", poissonBoundary.coerceIn(0, 1))
            .putFloat("poissonScale", poissonScale.coerceIn(1.05f, 2.0f))
            .putFloat("poissonHoleFillRatio", poissonHoleFillRatio.coerceIn(0f, 0.05f))
            .putFloat("poissonIslandRatio", poissonIslandRatio.coerceIn(0f, 0.10f))
            .apply()
    }
}
