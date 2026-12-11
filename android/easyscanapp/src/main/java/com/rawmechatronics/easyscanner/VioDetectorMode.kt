package com.rawmechatronics.easyscanner

/**
 * Selectable VIO feature detector / hybrid mode for live A/B comparison on the QNN HTP NPU.
 * Every mode pairs with EasyScanner's single XFeat dense 64-D descriptor grid,
 * LighterGlue matcher (`lighterglue.tflite`), and PoseLib LO-RANSAC solver.
 */
enum class VioDetectorMode(
    val shortLabel: String,
    val menuLabel: String,
    val assetName: String?,
    val racoVariant: Int,
    val mergeMode: Int,
    val needsXFeatCandidates: Boolean,
) {
    XFEAT(
        shortLabel = "XFeat",
        menuLabel = "XFeat (baseline · 3.7ms)",
        assetName = null,
        racoVariant = -1,
        mergeMode = -1,
        needsXFeatCandidates = false,
    ),
    XFEAT_RACO_RANKER(
        shortLabel = "XF+Rank",
        menuLabel = "XFeat + RaCo Ranker (Opt B · W8A16)",
        assetName = "raco_ranker.tflite",
        racoVariant = 1,
        mergeMode = 1,
        needsXFeatCandidates = true,
    ),
    RACO_FAST(
        shortLabel = "RaCo-A",
        menuLabel = "RaCo Fast · No Cov (Opt A · W8A16)",
        assetName = "raco_fast.tflite",
        racoVariant = 0,
        mergeMode = 0,
        needsXFeatCandidates = false,
    ),
    RACO_XFEAT_UNION(
        shortLabel = "Union-A",
        menuLabel = "RaCo + XFeat Union → Ranker (Opt A · W8A16)",
        assetName = "raco_fast.tflite",
        racoVariant = 0,
        mergeMode = 2,
        needsXFeatCandidates = true,
    ),
    RACO_XFEAT_MIX(
        shortLabel = "Mix-A",
        menuLabel = "Mix 200 RaCo + 200 XFeat (Opt A · W8A16)",
        assetName = "raco_fast.tflite",
        racoVariant = 0,
        mergeMode = 3,
        needsXFeatCandidates = true,
    ),
    RACO_COV(
        shortLabel = "RaCo-C",
        menuLabel = "RaCo + 2×2 Cov Ellipses (Opt C · W8A16)",
        assetName = "raco.tflite",
        racoVariant = 2,
        mergeMode = 0,
        needsXFeatCandidates = false,
    ),
}
