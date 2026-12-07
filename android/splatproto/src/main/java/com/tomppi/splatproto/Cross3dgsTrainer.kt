package com.tomppi.splatproto

import android.util.Log
import org.unclearness.cross3dgs.NativeBridge
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Runs Cross3DGS's Vulkan trainer on one scan.
 *
 * When `settings.egsplatEvidenceGuided` is enabled with `mcmc` densification (`trainSteps >= 800`),
 * splits training into EGSplat's two-stage schedule:
 *   1. Main `mcmc` densification (`80%` of steps),
 *   2. Multiview Angular Support audit (`EgSplatEvidenceOptimizer.pruneAndAttenuatePly`) stripping
 *      low-parallax floaters & grazing billboards and attenuating borderline opacity,
 *   3. Final `strategy = "fixed"` fixed-topology appearance polish (`20%` of steps) so colors/SH
 *      re-converge cleanly with zero new floater cloning/splitting, followed by dead-opacity cleanup.
 */
object Cross3dgsTrainer {
    data class Result(
        val exitCode: Int,
        val message: String,
        val plyPath: String,
        val egsplatSummary: String? = null,
    )

    data class ScheduleOverrides(
        val maxSteps: Int = 0,
        val mcmcRefineStart: Int = 0,
        val mcmcRefineStop: Int = 0,
        val mcmcRefineEvery: Int = 0,
        val mcmcGrowFactor: Float = 0f,
        val mcmcOpacityDecay: Float = 0f,
        val mcmcOpacityDecayStop: Int = 0,
        val scalesLrFinal: Float = 0f,
        val scaleRegularizer: Float = -1f,
        val opacityRegularizer: Float = -1f,
        val enableMip3dFilter: Boolean = false,
        val fullDepthSort: Boolean = false,
        // True in-loop GPU EGSplat (arXiv:2612.05541v1, Eqs. 1-11 + Algorithm 1).
        val enableEgSplatGpu: Boolean = false,
        val egSupportMode: Int = 1, // 0=paper (Q20/Q50+baseline/d), 1=absolute (distance-invariant)
        val egLambdaPrior: Float = 0.1f,
        val egAnisotropyBeta: Float = 0.1f,
        val egAnisotropyKappa: Float = 4.0f,
        val egEtaMin: Float = 0.0f,
        val egPruneOpacity: Float = 0.02f,
        val egDepthTolScale: Float = 0.5f,
        val egSupportEvery: Int = 250,
        val egAttenuateEps: Float = 0.1f,
        val egAttenuateGamma: Float = 2.0f,
    )

    fun train(
        scanDir: File,
        outputDir: File,
        initCheckpoint: String,
        settings: PipelineSettings,
        useMasks: Boolean = settings.useMasks,
        viewOrder: String = "random",
        adamMoments: String = "fp32",
        fullImageSsim: Boolean = true,
        schedule: ScheduleOverrides? = null,
        legacyTwoStage: Boolean = false,
        onProgress: (iter: Int, total: Int, loss: Float, elapsedSeconds: Double) -> Boolean,
    ): Result {
        val totalIters = settings.trainSteps.coerceAtLeast(100)
        val useInLoopGpuEgSplat = schedule == null &&
            settings.egsplatEvidenceGuided &&
            settings.densityStrategy != "fixed" &&
            !legacyTwoStage
        val resolvedSchedule = schedule ?: if (useInLoopGpuEgSplat) {
            val refineStart = minOf(500, maxOf(200, totalIters / 6))
            val refineStop = maxOf(refineStart + 200, (totalIters * 0.85f).toInt())
            ScheduleOverrides(
                maxSteps = 30_000,
                mcmcRefineStart = refineStart,
                mcmcRefineStop = refineStop,
                mcmcRefineEvery = 100,
                mcmcGrowFactor = 1.06f,
                enableEgSplatGpu = true,
                egSupportMode = 1,
                egLambdaPrior = 0.15f,
                egAnisotropyBeta = 0.08f,
                egAnisotropyKappa = 6.0f,
                egEtaMin = 0.0f,
                egPruneOpacity = 0.02f,
                egDepthTolScale = 0.22f,
                egSupportEvery = 250,
                egAttenuateEps = 0.10f,
                egAttenuateGamma = 2.0f,
            )
        } else {
            ScheduleOverrides(maxSteps = 30_000)
        }

        val wantTwoStage = legacyTwoStage &&
            settings.egsplatEvidenceGuided &&
            settings.densityStrategy != "fixed" &&
            totalIters >= 800

        if (!wantTwoStage) {
            val res = trainSingleStage(
                scanDir = scanDir,
                outputDir = outputDir,
                initCheckpoint = initCheckpoint,
                settings = settings,
                useMasks = useMasks,
                strategyOverride = null,
                iterationsOverride = totalIters,
                viewOrder = viewOrder,
                adamMoments = adamMoments,
                fullImageSsim = fullImageSsim,
                schedule = resolvedSchedule,
                onProgress = onProgress,
            )
            if (res.exitCode == 0 && useInLoopGpuEgSplat) {
                val finalPly = res.plyPath.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.isFile }
                    ?: File(outputDir, "splat.ply").takeIf { it.isFile }
                val deadPruned = if (finalPly != null) {
                    runCatching { EgSplatEvidenceOptimizer.pruneDeadOpacityPly(finalPly, minAlpha = 0.01f) }.getOrDefault(0)
                } else 0
                val summary = if (deadPruned > 0) {
                    "GPU EGSplat v3 (in-loop) · -$deadPruned dead"
                } else {
                    "GPU EGSplat v3 (in-loop)"
                }
                return res.copy(egsplatSummary = summary)
            }
            return res
        }

        val polishSteps = (totalIters * 0.20f).toInt().coerceIn(250, 1200)
        val mainSteps = (totalIters - polishSteps).coerceAtLeast(400)
        var userCancelled = false

        val stage1 = trainSingleStage(
            scanDir = scanDir,
            outputDir = outputDir,
            initCheckpoint = initCheckpoint,
            settings = settings,
            useMasks = useMasks,
            strategyOverride = "mcmc",
            iterationsOverride = mainSteps,
            viewOrder = viewOrder,
            adamMoments = adamMoments,
            fullImageSsim = fullImageSsim,
            schedule = resolvedSchedule,
            onProgress = { iter, _, loss, elapsed ->
                val keepGoing = onProgress(iter, totalIters, loss, elapsed)
                if (!keepGoing) userCancelled = true
                keepGoing
            },
        )
        if (stage1.exitCode != 0 || userCancelled) return stage1

        val stage1Ply = stage1.plyPath.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.isFile }
            ?: File(outputDir, "splat.ply").takeIf { it.isFile }
            ?: return stage1

        val egDir = if (outputDir.parentFile == scanDir && outputDir.name == "exports") {
            File(scanDir, "egsplat")
        } else {
            File(outputDir, "egsplat")
        }.apply { mkdirs() }
        val auditedPly = File(egDir, "egsplat_audited.ply")
        val polishCkpt = File(egDir, "egsplat_polish.d3gs")
        val auditStats = runCatching {
            EgSplatEvidenceOptimizer.pruneAndAttenuatePly(Scan(scanDir), stage1Ply, auditedPly, useMasks)
        }.onFailure { e ->
            Log.w("Cross3dgs", "EGSplat mid-audit failed; returning stage-1 splat", e)
        }.getOrNull()

        if (auditStats == null || !auditedPly.isFile || !Cross3dgsCheckpoint.fromPly(auditedPly, polishCkpt)) {
            return stage1
        }

        Log.i("Cross3dgs", "Starting EGSplat fixed-topology polish ($polishSteps steps): ${auditStats.summary()}")
        val stage2 = trainSingleStage(
            scanDir = scanDir,
            outputDir = outputDir,
            initCheckpoint = polishCkpt.absolutePath,
            settings = settings,
            useMasks = useMasks,
            strategyOverride = "fixed",
            iterationsOverride = polishSteps,
            viewOrder = viewOrder,
            adamMoments = adamMoments,
            fullImageSsim = fullImageSsim,
            schedule = resolvedSchedule,
            onProgress = { iter, _, loss, elapsed ->
                onProgress((mainSteps + iter).coerceAtMost(totalIters), totalIters, loss, elapsed)
            },
        )
        if (stage2.exitCode != 0) {
            Log.w("Cross3dgs", "EGSplat fixed-topology polish failed (code=${stage2.exitCode}); keeping audited PLY")
            auditedPly.copyTo(stage1Ply, overwrite = true)
            return stage1.copy(egsplatSummary = auditStats.summary())
        }

        val finalPly = stage2.plyPath.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.isFile }
            ?: File(outputDir, "splat.ply").takeIf { it.isFile }
        val deadPruned = if (finalPly != null) {
            runCatching { EgSplatEvidenceOptimizer.pruneDeadOpacityPly(finalPly, minAlpha = 0.015f) }.getOrDefault(0)
        } else 0

        val summary = if (deadPruned > 0) {
            "${auditStats.summary()} · fixed-polish -$deadPruned dead"
        } else {
            "${auditStats.summary()} · fixed-polish OK"
        }
        return stage2.copy(egsplatSummary = summary)
    }

    private fun trainSingleStage(
        scanDir: File,
        outputDir: File,
        initCheckpoint: String,
        settings: PipelineSettings,
        useMasks: Boolean,
        strategyOverride: String?,
        iterationsOverride: Int,
        viewOrder: String = "random",
        adamMoments: String = "fp32",
        fullImageSsim: Boolean = true,
        schedule: ScheduleOverrides = ScheduleOverrides(),
        onProgress: (iter: Int, total: Int, loss: Float, elapsedSeconds: Double) -> Boolean,
    ): Result {
        val sparseDir = File(scanDir, "sparse/0")
        // Always train Cross3DGS strictly on the sharp autofocused primary Wide camera (camera_id = 1);
        // secondary fixed-focus Ultrawide frames are only for VIO/stereo stability, never Splat detail.
        val trainSparseRel = "cross3dgs/sparse/0"
        val trainSparseDir = File(scanDir, trainSparseRel)
        val sparseCount = ColmapBinaryWriter.ensureBinaryWithCount(
            sparseDir = sparseDir,
            preserveCameraModel = false,
            outDir = trainSparseDir,
            onlyCameraId = 1,
        )
        if (sparseCount < 0) {
            return Result(1, "Could not convert COLMAP model to binary", "")
        }
        val checkpointCount = if (initCheckpoint.isNotEmpty()) {
            Cross3dgsCheckpoint.readCount(File(initCheckpoint))
        } else 0
        val initialCount = if (initCheckpoint.isNotEmpty()) checkpointCount else sparseCount
        if (initialCount <= 0) {
            return Result(1, "No sparse 3D points or checkpoint to initialize Cross3DGS", "")
        }
        if (!Cross3dgsUndistort.ensure(Scan(scanDir), settings.maxResolution, useMasks, primaryCameraOnly = true)) {
            return Result(1, "Could not prepare undistorted training images", "")
        }

        val strategy = strategyOverride ?: when (settings.densityStrategy) {
            "fixed" -> "fixed"
            "igs" -> "igs"
            else -> "mcmc"
        }
        // Cross3DGS throws if capacity < initialCount, or if dynamic densification has capacity == initialCount.
        val resolvedCapacity = if (strategy == "mcmc" || strategy == "igs") {
            maxOf(settings.maxSplats, initialCount + 4096, (initialCount * 1.25).toInt())
        } else {
            maxOf(settings.maxSplats, initialCount)
        }
        val shDegree = settings.shDegree.coerceIn(0, 3)
        val ssimWeight = settings.ssimWeight.coerceIn(0f, 1f)
        val iterations = iterationsOverride.coerceAtLeast(100)

        Log.i(
            "Cross3dgs",
            "startTraining steps=$iterations init=$initialCount cap=$resolvedCapacity " +
                "sh=$shDegree strategy=$strategy ssim=$ssimWeight res=${settings.maxResolution} " +
                "masks=$useMasks checkpoint='${initCheckpoint.substringAfterLast('/')}'",
        )
        val latch = CountDownLatch(1)
        var result = Result(1, "Training did not finish", "")
        val listener = object : NativeBridge.Listener {
            override fun onLog(line: String) {
                Log.i("Cross3dgs", line)
            }

            override fun onProgress(iteration: Int, total: Int, loss: Float, elapsedSeconds: Double) {
                if (!onProgress(iteration, total, loss, elapsedSeconds)) NativeBridge.requestStop()
            }

            override fun onFinished(exitCode: Int, message: String, plyPath: String) {
                result = Result(exitCode, message, plyPath)
                latch.countDown()
            }
        }
        NativeBridge.setListener(listener)
        NativeBridge.setTrainingViewSeed(42)
        NativeBridge.setInitSeed(42)
        NativeBridge.setTileBinCapacity(2048)
        NativeBridge.setTrainingSchedule(
            schedule.maxSteps,
            schedule.mcmcRefineStart,
            schedule.mcmcRefineStop,
            schedule.mcmcRefineEvery,
            schedule.mcmcGrowFactor,
            schedule.mcmcOpacityDecay,
            schedule.mcmcOpacityDecayStop,
            schedule.scalesLrFinal,
            schedule.scaleRegularizer,
            schedule.opacityRegularizer,
            schedule.enableMip3dFilter,
            schedule.fullDepthSort,
        )
        NativeBridge.setEgSplatConfig(
            schedule.enableEgSplatGpu,
            schedule.egSupportMode,
            schedule.egLambdaPrior,
            schedule.egAnisotropyBeta,
            schedule.egAnisotropyKappa,
            schedule.egEtaMin,
            schedule.egPruneOpacity,
            schedule.egDepthTolScale,
            schedule.egSupportEvery,
            schedule.egAttenuateEps,
            schedule.egAttenuateGamma,
        )
        val resolvedViewOrder = when (viewOrder) {
            "cyclic" -> "cyclic"
            "epoch-shuffle" -> "epoch-shuffle"
            else -> "random"
        }
        val started = try {
            NativeBridge.startTraining(
                scanDir.absolutePath,
                outputDir.absolutePath,
                "cross3dgs/images",
                trainSparseRel,
                iterations,
                0,
                maxOf(1, iterations / 100),
                0,
                ssimWeight,
                initCheckpoint,
                shDegree,
                strategy,
                resolvedCapacity,
                resolvedViewOrder,
                if (adamMoments == "bf16") "bf16" else "fp32",
                fullImageSsim,
                settings.mcmcCloneOffset.coerceIn(0.05f, 2.0f),
                settings.mcmcGradientSampling.coerceIn(0.1f, 5.0f),
                false,
                "auto",
            )
        } catch (t: Throwable) {
            Log.e("Cross3dgs", "startTraining failed", t)
            NativeBridge.setListener(null)
            return Result(1, t.message ?: t.javaClass.simpleName, "")
        }
        if (!started) {
            NativeBridge.setListener(null)
            return Result(2, "Cross3DGS is already running", "")
        }
        while (!latch.await(1, TimeUnit.SECONDS)) {
            if (!NativeBridge.isRunning() && latch.count == 1L) {
                break
            }
        }
        NativeBridge.setListener(null)
        return result
    }
}
