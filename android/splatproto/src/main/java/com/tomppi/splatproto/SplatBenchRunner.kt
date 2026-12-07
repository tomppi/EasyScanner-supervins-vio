package com.tomppi.splatproto

import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Isolated on-device Vulkan Cross3DGS tuning harness invoked via debug ADB intent
 * (`EXTRA_ACTION = "bench"`). Runs strictly into `<scan>/bench_runs/<tag>/`, leaving the user's
 * production `exports/` directory and `PipelineSettings` preferences completely untouched.
 */
object SplatBenchRunner {
    private const val TAG = "SplatBench"

    fun runFromJson(
        scansRoot: File,
        configJson: String,
        onStatus: (String) -> Unit,
    ): String {
        val cfg = JSONObject(configJson)
        val scanName = cfg.getString("scan")
        val tag = cfg.optString("tag", "run_${System.currentTimeMillis()}")
        val scanDir = File(scansRoot, scanName)
        if (!scanDir.isDirectory) {
            val err = JSONObject().put("tag", tag).put("error", "scan dir not found: ${scanDir.absolutePath}").toString()
            Log.e(TAG, "SPLAT_BENCH_DONE $err")
            return err
        }

        val runDir = File(File(scanDir, "bench_runs"), tag).apply {
            if (exists()) deleteRecursively()
            mkdirs()
        }
        val outDir = File(runDir, "exports").apply { mkdirs() }

        val initMode = cfg.optString("initMode", "laser_init")
        val trainSteps = cfg.optInt("trainSteps", 2000)
        val maxSplats = cfg.optInt("maxSplats", 300_000)
        val maxRes = cfg.optInt("maxResolution", 960)
        val shDegree = cfg.optInt("shDegree", 3)
        val useMasks = cfg.optBoolean("useMasks", true)
        val ssimWeight = cfg.optDouble("ssimWeight", 0.2).toFloat()
        val densityStrategy = cfg.optString("densityStrategy", "mcmc")
        val mcmcCloneOffset = cfg.optDouble("mcmcCloneOffset", 0.5).toFloat()
        val mcmcGradientSampling = cfg.optDouble("mcmcGradientSampling", 1.5).toFloat()
        val egsplatTwoStage = cfg.optBoolean("egsplatTwoStage", true)
        val dampInit = cfg.optBoolean("dampInit", true)
        val postPruneDead = cfg.optBoolean("postPruneDead", false)
        val viewOrder = cfg.optString("viewOrder", "random")
        val adamMoments = cfg.optString("adamMoments", "fp32")
        val fullImageSsim = cfg.optBoolean("fullImageSsim", true)
        val schedule = Cross3dgsTrainer.ScheduleOverrides(
            maxSteps = cfg.optInt("maxSteps", 0),
            mcmcRefineStart = cfg.optInt("mcmcRefineStart", 0),
            mcmcRefineStop = cfg.optInt("mcmcRefineStop", 0),
            mcmcRefineEvery = cfg.optInt("mcmcRefineEvery", 0),
            mcmcGrowFactor = cfg.optDouble("mcmcGrowFactor", 0.0).toFloat(),
            mcmcOpacityDecay = cfg.optDouble("mcmcOpacityDecay", 0.0).toFloat(),
            mcmcOpacityDecayStop = cfg.optInt("mcmcOpacityDecayStop", 0),
            scalesLrFinal = cfg.optDouble("scalesLrFinal", 0.0).toFloat(),
            scaleRegularizer = cfg.optDouble("scaleRegularizer", -1.0).toFloat(),
            opacityRegularizer = cfg.optDouble("opacityRegularizer", -1.0).toFloat(),
            enableMip3dFilter = cfg.optBoolean("enableMip3dFilter", false),
            fullDepthSort = cfg.optBoolean("fullDepthSort", false),
            enableEgSplatGpu = cfg.optBoolean("enableEgSplatGpu", false),
            egSupportMode = when (cfg.opt("egSupportMode")?.toString()?.lowercase(Locale.US)) {
                "0", "paper" -> 0
                else -> 1
            },
            egLambdaPrior = cfg.optDouble("egLambdaPrior", 0.1).toFloat(),
            egAnisotropyBeta = cfg.optDouble("egAnisotropyBeta", 0.1).toFloat(),
            egAnisotropyKappa = cfg.optDouble("egAnisotropyKappa", 4.0).toFloat(),
            egEtaMin = cfg.optDouble("egEtaMin", 0.0).toFloat(),
            egPruneOpacity = cfg.optDouble("egPruneOpacity", 0.02).toFloat(),
            egDepthTolScale = cfg.optDouble("egDepthTolScale", 0.5).toFloat(),
            egSupportEvery = cfg.optInt("egSupportEvery", 250),
            egAttenuateEps = cfg.optDouble("egAttenuateEps", 0.1).toFloat(),
            egAttenuateGamma = cfg.optDouble("egAttenuateGamma", 2.0).toFloat(),
        )
        val initCap = cfg.optInt("initCap", (maxSplats / 3).coerceIn(20_000, 120_000))

        val initOpts = LaserInit.Options(
            laserInitAlpha = cfg.optDouble("laserAlpha", 0.25).toFloat(),
            mvsInitAlpha = cfg.optDouble("mvsAlpha", 0.12).toFloat(),
            sparseInitAlpha = cfg.optDouble("sparseAlpha", 0.12).toFloat(),
            includeSparse = cfg.optBoolean("includeSparse", true),
            includeDense = initMode != "laser_only" && cfg.optBoolean("includeDense", true),
            preferLaserOverDense = initMode == "laser_only" || cfg.optBoolean("preferLaserOverDense", false),
            includeLaser = initMode != "dense_only" && cfg.optBoolean("includeLaser", true),
            minCamClearanceM = cfg.optDouble("minCamClearanceM", 0.08),
            minCamMedianFrac = cfg.optDouble("minCamMedianFrac", 0.40),
            maxCamClearanceM = cfg.optDouble("maxCamClearanceM", 0.14),
            laserBudgetFrac = cfg.optDouble("laserBudgetFrac", 0.55).toFloat(),
            laserScaleM = cfg.optDouble("laserScaleM", 0.0014),
            mvsScaleM = cfg.optDouble("mvsScaleM", 0.0028),
            sparseDepthScaleFactor = cfg.optDouble("sparseDepthScaleFactor", 0.0075),
        )

        val settings = PipelineSettings(
            trainSteps = trainSteps,
            maxSplats = maxSplats,
            maxResolution = maxRes,
            shDegree = shDegree,
            useMasks = useMasks,
            ssimWeight = ssimWeight,
            densityStrategy = densityStrategy,
            mcmcCloneOffset = mcmcCloneOffset,
            mcmcGradientSampling = mcmcGradientSampling,
            egsplatEvidenceGuided = egsplatTwoStage,
        )

        val t0 = System.nanoTime()
        onStatus("Bench [$tag]: building init ($initMode)…")
        val scan = Scan(scanDir)
        var initChkPath = ""
        var initGaussians = 0
        if (initMode != "sparse") {
            val initPly = File(runDir, "init.ply")
            val built = LaserInit.build(scan, initPly, maxGaussians = initCap, useMasks = useMasks, options = initOpts)
            if (built && dampInit) {
                runCatching { EgSplatEvidenceOptimizer.dampInitPly(scan, initPly, useMasks) }
            }
            val ckpt = File(runDir, "init.chk")
            if (built) {
                initGaussians = Cross3dgsCheckpoint.fromPlyCount(initPly, ckpt)
                if (initGaussians > 0) initChkPath = ckpt.absolutePath
            }
        }
        val initMs = (System.nanoTime() - t0) * 1e-6

        onStatus("Bench [$tag]: training Cross3DGS ($trainSteps steps)…")
        val res = Cross3dgsTrainer.train(
            scanDir = scanDir,
            outputDir = outDir,
            initCheckpoint = initChkPath,
            settings = settings,
            useMasks = useMasks,
            viewOrder = viewOrder,
            adamMoments = adamMoments,
            fullImageSsim = fullImageSsim,
            schedule = schedule,
            legacyTwoStage = egsplatTwoStage,
        ) { iter, total, loss, elapsed ->
            if (iter % 250 == 0 || iter == total) {
                Log.i(TAG, String.format(Locale.US, "[%s] iter=%d/%d l1=%.4f t=%.1fs", tag, iter, total, loss, elapsed))
                onStatus(String.format(Locale.US, "Bench [%s]: %d/%d L1=%.4f (%.0fs)", tag, iter, total, loss, elapsed))
            }
            true
        }

        if (res.exitCode == 0 && postPruneDead && !egsplatTwoStage) {
            val ply = File(outDir, "splat.ply")
            if (ply.isFile) runCatching { EgSplatEvidenceOptimizer.pruneDeadOpacityPly(ply, minAlpha = 0.015f) }
        }

        val wallSec = (System.nanoTime() - t0) * 1e-9
        val summary = JSONObject()
            .put("tag", tag)
            .put("scan", scanName)
            .put("initMode", initMode)
            .put("initGaussians", initGaussians)
            .put("initMs", initMs)
            .put("exitCode", res.exitCode)
            .put("message", res.message)
            .put("egsplatSummary", res.egsplatSummary ?: "")
            .put("totalWallSec", wallSec)
            .put("config", cfg)

        val benchFile = File(outDir, "bench.json")
        if (benchFile.isFile) {
            runCatching {
                val b = JSONObject(benchFile.readText())
                summary.put("evaluation_psnr", b.optDouble("evaluation_psnr", Double.NaN))
                summary.put("evaluation_mean_view_psnr", b.optDouble("evaluation_mean_view_psnr", Double.NaN))
                summary.put("evaluation_mean_l1", b.optDouble("evaluation_mean_l1", Double.NaN))
                summary.put("last_training_view_l1", b.optDouble("last_training_view_l1", Double.NaN))
                summary.put("initial_gaussian_count", b.optInt("initial_gaussian_count", 0))
                summary.put("gaussian_count", b.optInt("gaussian_count", 0))
                summary.put("completed_iterations", b.optInt("completed_iterations", 0))
                summary.put("density_strategy", b.optString("density_strategy", ""))
                summary.put("median_step_ms", b.optDouble("median_step_ms", 0.0))
                summary.put("total_train_seconds", b.optDouble("total_train_seconds", 0.0))
                summary.put("evaluation_views", b.optJSONArray("evaluation_views"))
            }
        }
        val outStr = summary.toString()
        runCatching { File(runDir, "summary.json").writeText(summary.toString(2)) }
        Log.i(TAG, "SPLAT_BENCH_DONE $outStr")
        onStatus("Bench [$tag] DONE: PSNR=${String.format(Locale.US, "%.2f", summary.optDouble("evaluation_psnr", 0.0))} dB")
        return outStr
    }
}
