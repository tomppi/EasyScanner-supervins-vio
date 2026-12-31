package com.rawmechatronics.easyscanner

import java.nio.ByteBuffer

/**
 * JNI surface of the Rust core (`core/android/src/lib.rs`). Every call for one
 * handle must come from the same thread — [FrameProcessor]'s processing thread.
 */
internal object NativeLib {
    val hasSuperVins: Boolean

    init {
        // Load the current Rust core built from easyscan-core (exports both package
        // prefixes and emits freehand LASER_CAM points without requiring a board).
        System.loadLibrary("easyscanner_core")
        // Optional for lightweight tools like :imucalib that exclude VIO/QNN native libs.
        hasSuperVins = try {
            System.loadLibrary("supervins_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    @JvmStatic external fun nativeVioSetCaps(maxTracks: Int, minDist: Float)
    @JvmStatic external fun nativeFlightLogSetFile(path: String?)
    @JvmStatic external fun nativeFlightLogDrainEvents(afterSeq: Long): String?
    @JvmStatic external fun nativeFlightLogGetStatuses(): String?
    @JvmStatic external fun nativePinCurrentThreadToPrime(tag: String): Int
    @JvmStatic external fun nativePinCurrentThreadToBig(tag: String): Int
    @JvmStatic external fun nativePinCurrentThreadToLaserPrime(tag: String, niceVal: Int): Int
    @JvmStatic external fun nativePinCurrentThreadToBigVio(tag: String, niceVal: Int): Int
    @JvmStatic external fun nativePinCurrentThreadToBigVioPrime(tag: String, niceVal: Int): Int
    @JvmStatic external fun nativePinCurrentThreadToLittle(tag: String, niceVal: Int): Int
    @JvmStatic external fun nativePinCurrentThreadToDrainIo(tag: String, niceVal: Int): Int
    @JvmStatic external fun nativeUnpinCurrentThread(tag: String): Int
    @JvmStatic external fun nativeAdpfSetTargetHz(hz: Int)
    @JvmStatic external fun nativeAdpfReportVisualFrameNs(durationNs: Long)
    @JvmStatic external fun nativeSetVioVisNpuBusy(busy: Boolean)
    @JvmStatic external fun nativeSetGpuLaserOffload(enabled: Boolean)
    @JvmStatic external fun nativeSetLaserSuppressed(suppressed: Boolean)
    @JvmStatic external fun nativeVioPrecomputeStereo(handle: Long, gray0: ByteArray, gray1: ByteArray?, timestampSec: Double, eagerMono: Boolean): Boolean
    @JvmStatic external fun nativeVioSetReacq(enabled: Int)
    @JvmStatic external fun nativeVioLightGlueInit(libDir: String, modelPath: String): Int
    @JvmStatic external fun nativeVioLightGlueReady(): Boolean
    @JvmStatic external fun nativeVioSetLightGlue(enabled: Int)
    @JvmStatic external fun nativeVioSetLightGlueThreshold(vio: Float, loop: Float)
    @JvmStatic external fun nativeVioSetKltFallback(enabled: Int)
    @JvmStatic external fun nativeVioLightGlueMatch(kp0: FloatArray, d0: FloatArray, kp1: FloatArray, d1: FloatArray): IntArray?
    @JvmStatic external fun nativeLoopLightGlueInit(libDir: String, modelPath: String): Int
    @JvmStatic external fun nativeLoopLightGlueReady(): Boolean
    @JvmStatic external fun nativeLoopLightGlueMatch(kp0: FloatArray, d0: FloatArray, kp1: FloatArray, d1: FloatArray): IntArray?

    // cvg/RaCo HTP-optimized variants (0=Fast Opt A, 1=Ranker Opt B, 2=Cov Opt C) & PoseLib LO-RANSAC (in libsupervins_jni.so).
    @JvmStatic external fun nativeRaCoInit(libDir: String, modelPath: String): Int
    @JvmStatic external fun nativeRaCoInitVariant(variant: Int, libDir: String, modelPath: String): Int
    @JvmStatic external fun nativeRaCoReady(): Boolean
    @JvmStatic external fun nativeRaCoVariantReady(variant: Int): Boolean
    @JvmStatic external fun nativeRaCoBackend(): String
    @JvmStatic external fun nativeRaCoVariantBackend(variant: Int): String
    @JvmStatic external fun nativeRaCoRelease()
    @JvmStatic external fun nativeRaCoDetectVariantYuv(
        variant: Int,
        y: ByteArray, u: ByteArray?, v: ByteArray?,
        yStride: Int, uvStride: Int, uvPixStride: Int,
        srcW: Int, srcH: Int, maxKp: Int,
        extraKpsXY: FloatArray?, extraCount: Int, mergeMode: Int,
    ): FloatArray?
    @JvmStatic external fun nativeRaCoDetectVariantYuvCrop(
        variant: Int,
        y: ByteArray, u: ByteArray?, v: ByteArray?,
        yStride: Int, uvStride: Int, uvPixStride: Int,
        srcW: Int, srcH: Int, maxKp: Int,
        extraKpsXY: FloatArray?, extraCount: Int, mergeMode: Int,
        cropFrac: Float,
    ): FloatArray?
    @JvmStatic external fun nativeRaCoDetectRgb640(rgb640: ByteArray, maxKp: Int): FloatArray?
    @JvmStatic external fun nativePoseLibVerifyMatches(
        kp0: FloatArray, kp1: FloatArray, pairs: IntArray,
        fx: Double, fy: Double, cx: Double, cy: Double,
        dist4: DoubleArray?, ransacPx: Double,
    ): FloatArray?
    @JvmStatic external fun nativeVioSetLoopClosure(handle: Long, enabled: Boolean)
    @JvmStatic external fun nativeVioSetKeyframeSpacing(handle: Long, distMm: Float, angleDeg: Float, heartbeatSec: Float)
    @JvmStatic external fun nativeVioSetImuAndLaserTrust(
        handle: Long,
        accScale: Float,
        gyrScale: Float,
        laserEnabled: Boolean,
        laserSigmaMinMm: Float,
        laserSigmaRel: Float,
        laserHostRel: Float,
        laserCauchyDelta: Float,
    )
    @JvmStatic external fun nativeVioSetStereoLkLevels(handle: Long, maxLevel: Int)
    @JvmStatic external fun nativeVioSetStereoEpiPx(handle: Long, maxEpiPx: Float)
    @JvmStatic external fun nativeVioSetCameraIso(handle: Long, cam0Iso: Int, cam1Iso: Int)
    @JvmStatic external fun nativeVioResetLoopMap(handle: Long)
    @JvmStatic external fun nativeVioGetLoopStatus(handle: Long, out6: FloatArray): Boolean
    @JvmStatic external fun nativeVioGetPreScanBaLockStatus(handle: Long, out2: IntArray): Boolean
    @JvmStatic external fun nativeVioLockPreScanBa(
        handle: Long,
        outMeta2: Array<String?>?,
        outCounts2: IntArray?,
    ): Int
    @JvmStatic external fun nativeVioExportPreScanSnapshot(
        handle: Long,
        outSnapshotPath: String,
        outGuard2: LongArray,
    ): Int
    @JvmStatic external fun nativeVioApplyExternalPreScanBaLock(
        handle: Long,
        lockBlob: ByteArray,
        expectedEpoch: Long,
        expectedLoopGen: Long,
        pcSummary: String?,
        outCounts2: IntArray?,
    ): Int
    @JvmStatic external fun nativeVioIsNearLoopSnapshot(handle: Long): Boolean
    @JvmStatic external fun nativeVioGetPoseGraphDeltas(handle: Long): DoubleArray?
    @JvmStatic external fun nativeVioGetPoseGraphDeltas6DoF(handle: Long): DoubleArray?
    @JvmStatic external fun nativeConfigureOfflineFp16Models(
        libDir: String,
        racoModelPath: String,
        alikedModelPath: String,
        lgModelPath: String,
        xfeatDescModelPath: String,
    )
    @JvmStatic external fun nativeOfflineFp16Benchmark(): String
    @JvmStatic external fun nativeVioSnapshotGlobalBa(handle: Long): Long
    @JvmStatic external fun nativeGlobalBaSolveFastAndFree(snapHandle: Long, outMeta2: Array<String?>?): DoubleArray?
    @JvmStatic external fun nativeGlobalBaSolveFastWithPointsAndFree(
        snapHandle: Long,
        outMeta2: Array<String?>?,
        outPointsHolder1: Array<FloatArray?>?,
    ): DoubleArray?
    @JvmStatic external fun nativeGlobalBaSolveAndFree(snapHandle: Long, outMeta2: Array<String?>?): DoubleArray?
    @JvmStatic external fun nativeGlobalBaSolveAndFreeWithPly(
        snapHandle: Long,
        outMeta2: Array<String?>?,
        outPlyPath: String?,
    ): DoubleArray?
    @JvmStatic external fun nativeGlobalBaSolveAndFreeWithLaser(
        snapHandle: Long,
        outMeta2: Array<String?>?,
        outPlyPath: String?,
        sessionDirPath: String?,
        wideToVioTdShiftSec: Double,
        preferCnnLaser: Boolean,
        preserveVisualScaleForLaser: Boolean,
    ): DoubleArray?
    @JvmStatic external fun nativeRefineLaserCrossSweepP2Pl(
        sessionDirPath: String,
        preferCnnLaser: Boolean,
        wideToVioTdShiftSec: Double,
        overridePlane4: DoubleArray?,
        outMeta2: Array<String?>?,
    ): DoubleArray?
    @JvmStatic external fun nativeGlobalBaFree(snapHandle: Long)
    @JvmStatic external fun nativeSaveGlobalBaSnapshotAndFree(snapHandle: Long, outPath: String): Boolean
    @JvmStatic external fun nativeVioGetLoopEventsJson(handle: Long): String?
    @JvmStatic external fun nativeVioGetLoopDiagJson(handle: Long): String?
    @JvmStatic external fun nativeVioGetLoopTraceBytes(handle: Long): ByteArray?
    @JvmStatic external fun nativeVioSetZuptConfig(
        handle: Long,
        enabled: Boolean,
        autoAdjust: Boolean,
        maxMeanGyroRadps: Double,
        maxPeakGyroRadps: Double,
        maxAccStdMps2: Double,
        maxGravErrMps2: Double,
        maxFlowCohRatePxps: Double,
        maxFlowMedRatePxps: Double,
        maxFlowP75RatePxps: Double,
        sigmaVelMps: Double,
        sigmaPosM: Double,
    )
    @JvmStatic external fun nativeVioGetMotionMetrics(handle: Long, out8: DoubleArray): Boolean
    @JvmStatic external fun nativeVioZuptTuneStartRecord(handle: Long)
    @JvmStatic external fun nativeVioZuptTuneStopRecord(handle: Long): IntArray
    @JvmStatic external fun nativeVioZuptTuneCancel(handle: Long)
    @JvmStatic external fun nativeVioZuptTuneGetProgress(handle: Long): IntArray
    @JvmStatic external fun nativeVioZuptTuneRun(
        handle: Long,
        gtTs: DoubleArray,
        gtXyz: DoubleArray,
        curEnabled: Boolean,
        curAutoAdjust: Boolean,
        curFlowCoh: Double,
        curFlowMed: Double,
        curFlowP75: Double,
        curMeanGyro: Double,
        curPeakGyro: Double,
        curAccStd: Double,
        curSigmaVel: Double,
        curSigmaPos: Double,
        outResult24: DoubleArray,
    ): Boolean
    @JvmStatic external fun nativeVioImuTrustTuneRun(
        handle: Long,
        gtTs: DoubleArray,
        gtXyz: DoubleArray,
        curAccScale: Double,
        curGyrScale: Double,
        outResult22: DoubleArray,
    ): Boolean
    @JvmStatic external fun nativeDownsampleGray(
        src: ByteArray, srcStride: Int, srcW: Int, srcH: Int,
        dst: ByteArray, dstW: Int, dstH: Int,
    ): Boolean
    @JvmStatic external fun nativeDownsampleGrayBuffer(
        src: ByteBuffer, srcStride: Int, srcW: Int, srcH: Int,
        dst: ByteArray, dstW: Int, dstH: Int,
    ): Boolean
    @JvmStatic external fun nativeVioSetLaserBand(handle: Long, cx: Double, cy: Double, nx: Double, ny: Double, hw: Double, on: Boolean)
    @JvmStatic external fun nativeVioSetObjectScanBox(
        handle: Long,
        wx: Double, wy: Double, wz: Double,
        hx: Double, hy: Double, hz: Double,
        yawRad: Double,
        quotaFrac: Float,
        gateEnabled: Boolean,
        active: Boolean,
    )
    @JvmStatic external fun nativeVioUpdateScanBoxRoiAt(handle: Long, timestampSec: Double)
    @JvmStatic external fun nativeVioSyncTrackPriorsAt(handle: Long, timestampSec: Double)
    @JvmStatic external fun nativeVioGetStableTrackedKp640(handle: Long, minAge: Int, outKpXy: FloatArray): Int
    @JvmStatic external fun nativeVioGetObjectGateStats(handle: Long, out4: IntArray): Boolean
    @JvmStatic external fun nativeVioSetUserTrackRoi(
        x0: Float, y0: Float, x1: Float, y1: Float,
        quotaFrac: Float, active: Boolean,
    )
    // One-shot Qualcomm AI Hub FastSAM-S W8A16 tap-to-mask for 2-Angle 3D Scan Box (in libsupervins_jni.so).
    @JvmStatic external fun nativeFastSamInit(libDir: String, modelPath: String): Int
    @JvmStatic external fun nativeFastSamReady(): Boolean
    @JvmStatic external fun nativeFastSamBackend(): String
    @JvmStatic external fun nativeFastSamClose()
    @JvmStatic external fun nativeFastSamSegmentTapYuv(
        y: ByteArray, u: ByteArray?, v: ByteArray?,
        yStride: Int, uvStride: Int, uvPixStride: Int, srcW: Int, srcH: Int,
        tapU: Float, tapV: Float,
        strictTapOnly: Boolean,
        outMask160x120: ByteArray,
    ): FloatArray?
    @JvmStatic external fun nativeVioFeedLaserPoints(handle: Long, timestampSec: Double, xyzMm: FloatArray, count: Int)
    @JvmStatic external fun nativeVioFeedLaserPointsWithTransform(
        handle: Long, timestampSec: Double, xyzMm: FloatArray, count: Int, tUwFromWide16: DoubleArray?,
    )
    @JvmStatic external fun nativeVioCreate(configDir: String): Long
    @JvmStatic external fun nativeVioDestroy(handle: Long)
    @JvmStatic external fun nativeVioFeedImu(handle: Long, ax: Float, ay: Float, az: Float, gx: Float, gy: Float, gz: Float, timestampSec: Double)
    @JvmStatic external fun nativeVioMarkAsyncDetAnchor(handle: Long, anchorTsSec: Double)
    @JvmStatic external fun nativeVioFeedFrame(
        handle: Long, gray: ByteArray, timestampSec: Double,
        cam0FxScale: Double, cam0FyScale: Double, cam0DCxPx: Double, cam0DCyPx: Double,
        cam0ReadoutSec: Double,
        kp: FloatArray, desc: FloatArray, cov: FloatArray?,
        detTsSec: Double,
    ): Boolean
    @JvmStatic external fun nativeVioInitialized(handle: Long): Boolean
    @JvmStatic external fun nativeVioInitReadyToMove(handle: Long): Boolean
    @JvmStatic external fun nativeVioGetPoseAtFrame(
        handle: Long, timestampSec: Double, position: DoubleArray, quaternion: DoubleArray,
    ): Boolean
    @JvmStatic external fun nativeVioGetPoseAtFrameReadOnly(
        handle: Long, timestampSec: Double, position: DoubleArray, quaternion: DoubleArray,
    ): Boolean
    @JvmStatic external fun nativeVioGetPoseAndTwistAtFrame(
        handle: Long, timestampSec: Double,
        position: DoubleArray, quaternion: DoubleArray,
        omegaCam: DoubleArray, velCam: DoubleArray,
    ): Boolean
    @JvmStatic external fun nativeVioGetDiagnostics(handle: Long, out8: DoubleArray): Boolean
    @JvmStatic external fun nativeVioGetLandmarksWorld(handle: Long, outXyz: FloatArray, maxPts: Int): Int
    @JvmStatic external fun nativeVioGetLandmarksWorldWithCov(handle: Long, outXyz: FloatArray, outCov6: FloatArray, maxPts: Int): Int
    @JvmStatic external fun nativeVioGetLiveLandmarksWorld(handle: Long, outXyz: FloatArray, maxPts: Int): Int
    @JvmStatic external fun nativeVioGetLoopAnchorPointsWorld(handle: Long, outXyz: FloatArray, maxPts: Int): Int
    @JvmStatic external fun nativeVioGetState(handle: Long, pos: DoubleArray, vel: DoubleArray, bg: DoubleArray, ba: DoubleArray, quat: DoubleArray): Boolean
    @JvmStatic external fun nativeVioFeedStereoFrame(
        handle: Long,
        gray0: ByteArray,
        gray1: ByteArray,
        tsSec: Double,
        cam1DtSec: Double,
        cam0FxScale: Double,
        cam0FyScale: Double,
        cam0DCxPx: Double,
        cam0DCyPx: Double,
        cam1FxScale: Double,
        cam1FyScale: Double,
        cam1DCxPx: Double,
        cam1DCyPx: Double,
        cam0ReadoutSec: Double,
        cam1ReadoutSec: Double,
        kp: FloatArray,
        desc: FloatArray,
        cov: FloatArray?,
        gray1Full: ByteArray?,
        g1FullStride: Int,
        g1FullW: Int,
        g1FullH: Int,
        detTsSec: Double,
    ): Boolean

    // Sub-pixel ArUco (DICT_4X4_50) 3D tag constellation tracker (in libsupervins_jni.so).
    @JvmStatic external fun nativeTagCreate(tagSizeMm: Double): Long
    @JvmStatic external fun nativeTagDestroy(handle: Long)
    @JvmStatic external fun nativeTagReset(handle: Long)
    @JvmStatic external fun nativeTagSetSize(handle: Long, tagSizeMm: Double)
    @JvmStatic external fun nativeTagProcessFrame(
        handle: Long,
        y: ByteBuffer, yStride: Int, width: Int, height: Int,
        fx: Double, fy: Double, cx: Double, cy: Double,
        dist5: DoubleArray?,
        mode: Int,
        vioPose16: DoubleArray?,
        omegaCam3: FloatArray?,
        velCam3: FloatArray?,
        readoutSec: Double,
        outPose16: DoubleArray,
        outDetections: FloatArray,
        outStats: DoubleArray,
    ): Int
    @JvmStatic external fun nativeTagApplyVioDrift(
        handle: Long,
        vioPose16: DoubleArray,
        outPose16: DoubleArray,
        outStats: DoubleArray,
    ): Boolean

    // Native C++ on-phone full Stereo + Camera-IMU Rig Calibrator (in libsupervins_jni.so).
    @JvmStatic external fun nativeRigCalibCreate(
        squaresX: Int, squaresY: Int, squareMm: Float, markerMm: Float, dictId: Int,
    ): Long
    @JvmStatic external fun nativeRigCalibDestroy(handle: Long)
    @JvmStatic external fun nativeRigCalibClear(handle: Long, clearStereo: Boolean, clearMotion: Boolean)
    @JvmStatic external fun nativeRigCalibFeedStereoPair(
        handle: Long,
        wideY: ByteBuffer, wideStride: Int, wideW: Int, wideH: Int, wideGuess4: DoubleArray?,
        uwY: ByteArray?, uwStride: Int, uwW: Int, uwH: Int, uwGuess4: DoubleArray?,
        recordView: Boolean,
        outCamPosMm3: FloatArray?,
    ): IntArray
    @JvmStatic external fun nativeRigCalibSolveStereo(
        handle: Long,
        wideGuess4: DoubleArray?,
        uwGuess4: DoubleArray?,
        fixedBaselineMeters: Double = 0.0,
    ): String
    @JvmStatic external fun nativeRigCalibFeedMotionFrame(
        handle: Long,
        tsWideSec: Double, wideY: ByteBuffer?, wideStride: Int, wideW: Int, wideH: Int,
        tsUwSec: Double, uwY: ByteArray?, uwStride: Int, uwW: Int, uwH: Int,
        outPoseRpy3: FloatArray?,
        outCamPosMm3: FloatArray?,
    ): Int
    @JvmStatic external fun nativeRigCalibSolveCamImu(
        handle: Long,
        imuFlat7: DoubleArray,
        sampleCount: Int,
        bgInit3: DoubleArray?,
    ): String
    @JvmStatic external fun nativeRigCalibSolveCamImuWithStaticAccel(
        handle: Long,
        imuFlat7: DoubleArray,
        sampleCount: Int,
        bgInit3: DoubleArray?,
        staticAccelFlat3: DoubleArray?,
    ): String
    @JvmStatic external fun nativeRigCalibGetLiveOverlay(
        handle: Long,
        outWideNormXY: FloatArray?,
        outUwNormXY: FloatArray?,
        outStats6: IntArray,
    )

    // Native C++ epipolar stereo laser triangulator (in libsupervins_jni.so).
    @JvmStatic external fun nativeStereoLaserTriangulate(
        widePx: FloatArray, wideOffset: Int, wideCount: Int,
        wideCam11: DoubleArray,
        uwY: ByteArray, uwU: ByteArray, uwV: ByteArray,
        uwW: Int, uwH: Int, uwYStride: Int, uwUvStride: Int, uwUvPixStride: Int,
        uwCam11: DoubleArray,
        tUwFromWide16: DoubleArray,
        tWideFromUw16: DoubleArray,
        mode: Int,
        zMinM: Double, zMaxM: Double,
        outPtsMm: FloatArray,
        outWideIdx: IntArray?,
    ): Int

    // Native C++ direct-buffer per-pixel LaserStripeFilter ridge classifier (in libsupervins_jni.so).
    @JvmStatic external fun nativeClassifyLaserRidgePoints(
        yBuf: ByteBuffer, uBuf: ByteBuffer, vBuf: ByteBuffer,
        yLimit: Int, uvLimit: Int,
        width: Int, height: Int, yStride: Int, uvStride: Int, uvPixelStride: Int,
        coords: FloatArray, offset: Int, count: Int,
        mode: Int,
        outCodes: ByteArray,
    ): Boolean

    // High-resolution (> 2048) fused native ridge classifier + post-filter + O(N) layer compactor.
    @JvmStatic external fun nativeFilterLaserRidgeAndCompactHi(
        frameData: FloatArray, frameLength: Int,
        yBuf: ByteBuffer, uBuf: ByteBuffer, vBuf: ByteBuffer,
        yLimit: Int, uvLimit: Int,
        width: Int, height: Int, yStride: Int, uvStride: Int, uvPixelStride: Int,
        mode: Int, skipSpatialBand: Boolean,
        dist5: DoubleArray?,
        outDiag13: IntArray,
    ): Boolean

    // High-resolution (> 2048) bit-exact native C++ port of LaserAfSpotTracker.detectObjectBreak.
    @JvmStatic external fun nativeDetectLaserAfBreakHi(
        laserCamMm: FloatArray, pointCount: Int,
        fx: Double, fy: Double, cx: Double, cy: Double,
        frameW: Int, frameH: Int,
        maxDiopters: Float, maxDepthM: Float,
        preferredDiopters: Double,
        hasWorldPose: Boolean, worldPoseR9: DoubleArray?, worldPoseT3: DoubleArray?,
        hasScanBox: Boolean,
        boxWx: Double, boxWy: Double, boxWz: Double,
        boxHalfX: Double, boxHalfY: Double, boxHalfZ: Double,
        boxYawRad: Double,
        hasPreScanTable: Boolean,
        tblNx: Double, tblNy: Double, tblNz: Double, tblD: Double,
        hasOnlinePlane: Boolean,
        plNx: Double, plNy: Double, plNz: Double, plD: Double,
        allowFlatFallbackWhenBoxEmpty: Boolean,
        outFloats9: FloatArray, outWorld3: DoubleArray, outInts3: IntArray,
    ): Boolean

    // Native C++ cached-Wide-YUV per-point laser stripe quality (Q8) scorer (in libsupervins_jni.so).
    @JvmStatic external fun nativeComputeLaserQualityQ8(
        yBuf: ByteBuffer, uBuf: ByteBuffer, vBuf: ByteBuffer,
        yLimit: Int, uLimit: Int, vLimit: Int,
        width: Int, height: Int, yStride: Int, uvStride: Int, uvPixelStride: Int,
        coords: FloatArray, offset: Int, count: Int,
        mode: Int,
        uwFactor: Float,
        outQ8: ByteArray,
    ): Boolean

    // ---------------- Native C++ Module 1: Live 30 fps Pipeline & HUD Projection ----------------
    @JvmStatic external fun nativeUwPlaneGatePhase2AndPrune(
        frameData: FloatArray,
        frameLength: Int,
        wideCam11: DoubleArray,
        uwY: ByteArray, uwU: ByteArray, uwV: ByteArray,
        uwW: Int, uwH: Int, uwYStride: Int, uwUvStride: Int, uwUvPixStride: Int,
        uwCam11: DoubleArray,
        tUwFromWide16: DoubleArray,
        planeNx: Double, planeNy: Double, planeNz: Double, planeDMm: Double,
        mode: Int,
        dtSec: Double,
        omegaWide3: DoubleArray?,
        velWide3: DoubleArray?,
        wideSkewSec: Double,
        uwSkewSec: Double,
        compactDist5: DoubleArray?,
        wideYBuf: ByteBuffer?, wideUBuf: ByteBuffer?, wideVBuf: ByteBuffer?,
        wideYLimit: Int, wideUvLimit: Int,
        wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        diodeOffsetMm: Double,
        calibratedPlaneHint: Boolean,
        estBins42: LongArray?,
        estState6: DoubleArray?,
        outCounts11: IntArray,
        outStats: DoubleArray,
    ): Boolean

    @JvmStatic external fun nativeDiodeRayFilterInPlace(
        frameData: FloatArray,
        frameLength: Int,
        wideCam11: DoubleArray,
        planeNx: Double, planeNy: Double, planeNz: Double, planeDMm: Double,
        diodeOffsetMm: Double,
        mode: Int,
        wideYBuf: ByteBuffer?, wideUBuf: ByteBuffer?, wideVBuf: ByteBuffer?,
        wideYLimit: Int, wideUvLimit: Int,
        wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        compactDist5: DoubleArray?,
        estBins42: LongArray?,
        estState6: DoubleArray?,
        outKeepMask: ByteArray?,
        outCounts5: IntArray,
    ): Boolean

    @JvmStatic external fun nativeDriftMonitorCreate(): Long
    @JvmStatic external fun nativeDriftMonitorReset(handle: Long)
    @JvmStatic external fun nativeDriftMonitorDestroy(handle: Long)
    @JvmStatic external fun nativeDriftMonitorGetSnapshot(handle: Long, outMetrics8: DoubleArray): Boolean
    @JvmStatic external fun nativeDriftMonitorFeedStereoDelta(
        handle: Long,
        deltaMedianMm: Double,
        deltaMadMm: Double,
        comparedCount: Int,
        outMetrics8: DoubleArray?,
    ): Boolean

    @JvmStatic external fun nativeClipLaserCamByDepth(
        frameData: FloatArray,
        frameLength: Int,
        minMm: Float,
        maxMm: Float,
    ): Int

    @JvmStatic external fun nativeProjectLaserWorldAndFeedDrift(
        handle: Long,
        frameData: FloatArray,
        frameLength: Int,
        camOffset: Int,
        camCount: Int,
        clipMinMm: Float,
        clipMaxMm: Float,
        poseR9: DoubleArray?,
        poseT3: DoubleArray?,
        timestampNs: Long,
        scanBox7: DoubleArray?,
        feedDrift: Boolean,
        outWorldMeters: FloatArray?,
        outMetrics9: DoubleArray?,
    ): Int

    @JvmStatic external fun nativeProjectWorldPointsToScreen(
        worldPts: FloatArray,
        inOffset: Int,
        pointCount: Int,
        inStride: Int,
        poseR9: DoubleArray?,
        poseT3: DoubleArray?,
        fx: Double, fy: Double, cx: Double, cy: Double,
        dist5: DoubleArray?,
        frameW: Int, frameH: Int,
        minZ: Float, maxZ: Float,
        sensorRotDeg: Int,
        viewScale: Float, viewOffsetX: Float, viewOffsetY: Float,
        clipToFrame: Boolean,
        outStride: Int,
        compactValid: Boolean,
        outScreen: FloatArray,
    ): Int

    @JvmStatic external fun nativeProjectVioMemoryBuckets(
        worldXyzw: FloatArray,
        count: Int,
        poseR9: DoubleArray,
        poseT3: DoubleArray,
        fx: Double, fy: Double, cx: Double, cy: Double,
        dist5: DoubleArray?,
        frameW: Int, frameH: Int,
        roiActive: Boolean,
        sensorRotDeg: Int,
        viewScale: Float, viewOffsetX: Float, viewOffsetY: Float,
        outMemBgPx: FloatArray,
        outMemObjPx: FloatArray,
        outActivePx: FloatArray,
        outRelockPx: FloatArray,
        outCounts5: IntArray,
    ): Boolean

    @JvmStatic external fun nativeUnskewLaserCamInPlace(
        frameData: FloatArray,
        offset: Int,
        count: Int,
        skewSec: Double,
        omX: Double, omY: Double, omZ: Double,
        velXMps: Double, velYMps: Double, velZMps: Double,
        fy: Double, cy: Double, frameHeight: Int,
        k1: Double, k2: Double, p1: Double, p2: Double, k3: Double,
    ): Int

    @JvmStatic external fun nativeProjectLaserCamToUwPixels(
        camMm: FloatArray,
        count: Int,
        tUwFromWide16: DoubleArray,
        fx: Double, fy: Double, cx: Double, cy: Double,
        k1: Double, k2: Double, p1: Double, p2: Double, k3: Double,
        uwW: Int, uwH: Int, step: Int,
        outUwPx: FloatArray,
    ): Int

    // ---------------- Native C++ Module 2: 6-DoF Cross-Sweep Laser ICP & Pose-Graph Loop Closer ----------------
    @JvmStatic external fun nativeLaserSweepLoopClose(
        frameCount: Int,
        poses12: DoubleArray,
        timestampsSec: DoubleArray,
        allPointsCamM: FloatArray,
        framePointOffsets: IntArray,
        framePointCounts: IntArray,
        outPoses12: DoubleArray,
        outStatsInt4: IntArray,
        outStatsDouble4: DoubleArray,
    ): Boolean

    // ---------------- Native C++ Module 3: 3-DoF Laser Plane Refiner, RS Reprojection & Plane Calibrators ----------------
    @JvmStatic external fun nativeLaserPlaneRefinePostBa(
        numFrames: Int,
        framePoses12: DoubleArray,
        allPointsCamM: FloatArray,
        framePointCounts: IntArray,
        frameTwists15: DoubleArray?,
        baPointsWorldM: FloatArray?,
        mode: Int,
        outResult26: DoubleArray,
        outDiag1: Array<String?>?,
    ): Boolean

    @JvmStatic external fun nativeLaserPlaneRefineOrbit(
        numFrames: Int,
        framePoses12: DoubleArray,
        allPointsCamM: FloatArray,
        framePointCounts: IntArray,
        frameTwists15: DoubleArray?,
        rollOnly: Boolean,
        outResult26: DoubleArray,
    ): Boolean

    @JvmStatic external fun nativeReprojectLaserFramesRs(
        numFrames: Int,
        allPointsCamM: FloatArray,
        framePointCounts: IntArray,
        frameTwists15: DoubleArray?,
        planeNx: Double, planeNy: Double, planeNz: Double, planeDMm: Double,
        zMinM: Float, zMaxM: Float,
        outPointsCamM: FloatArray,
        outFramePointCounts: IntArray,
    ): Int

    @JvmStatic external fun nativeVioSurfaceFitLocalPlaneRansac(
        xsMm: DoubleArray, ysMm: DoubleArray, zsMm: DoubleArray,
        count: Int,
        camWxMm: Double, camWyMm: Double, camWzMm: Double,
        seedPlane4: DoubleArray?,
        outPlane12: DoubleArray,
    ): Int

    @JvmStatic external fun nativeVioSurfaceSolveGlobalPlaneIrls(
        xsMm: DoubleArray, ysMm: DoubleArray, zsMm: DoubleArray,
        rayCell: IntArray,
        deskA: DoubleArray, deskDcMm: DoubleArray,
        totalPoints: Int,
        numBins: Int,
        azQuadrants: Int,
        nStoredFrames: Int,
        nDeskFrames: Int,
        outModel18: DoubleArray,
        outReason1: Array<String?>?,
    ): Boolean

    @JvmStatic external fun nativeVioOrbitSolvePlane(
        numFrames: Int,
        framePoses12: DoubleArray,
        frameTimestampsSec: DoubleArray,
        allRaysRx: FloatArray,
        allRaysRy: FloatArray,
        frameRayCounts: IntArray,
        frameTwists15: DoubleArray?,
        seedPlane4: DoubleArray?,
        deltas6DoF8: DoubleArray?,
        baPointsWorldM: FloatArray?,
        allowWideBootstrap: Boolean,
        outResult26: DoubleArray,
        outDiag1: Array<String?>?,
    ): Int

    // ---------------- Native C++ Module 4: Laser CNN Post-Gate, Reflection Cleaner & Session Exporter ----------------
    @JvmStatic external fun nativeLaserCnnPrepareInputAndExcess(
        jpegPath: String?,
        argb: IntArray?,
        srcW: Int, srcH: Int,
        cnnW: Int, cnnH: Int,
        isGreen: Boolean,
        outArgbCnn: IntArray?,
        outInputTensor: FloatArray?,
        outExcess: FloatArray?,
        outDecodedSize2: IntArray?,
    ): Boolean

    @JvmStatic external fun nativeLaserCnnAutoColorAccumulate(
        jpegPath: String,
        f32Path: String?,
        intr11: DoubleArray?,
        outScores4: DoubleArray,
    ): Boolean

    @JvmStatic external fun nativeLaserCnnPrepareMaps(
        gateProb: FloatArray,
        excessMap: FloatArray,
        cnnW: Int, cnnH: Int,
        recoverProb: FloatArray,
        minRidgeContrast: Float,
        roi4: IntArray?,
        roughSlicePx: FloatArray?,
        roughSliceCount: Int,
        roughSliceSrcW: Int,
        roughSliceSrcH: Int,
    ): Boolean

    @JvmStatic external fun nativeLaserCnnGateAndRecoverFrame(
        probMap: FloatArray,
        excessMap: FloatArray?,
        cnnW: Int, cnnH: Int,
        pointsMmIn: FloatArray?,
        inF32Path: String?,
        intr11: DoubleArray?,
        plane4: DoubleArray?,
        rsTwist9: DoubleArray?,
        roi4: IntArray?,
        roughSlicePx: FloatArray?,
        roughSliceMeta3: IntArray?,
        outF32Path: String?,
        outStats: IntArray?,
        outAuxHolders2: Array<FloatArray?>?,
    ): FloatArray?

    @JvmStatic external fun nativeLaserCnnTriangulateRecovery(
        pixelsCnn2d: FloatArray,
        existingKeptMm: FloatArray?,
        cnnW: Int, cnnH: Int,
        intr11: DoubleArray,
        plane4: DoubleArray,
        rsTwist9: DoubleArray?,
        outF32Path: String?,
    ): FloatArray?

    @JvmStatic external fun nativeLaserCnnFitVerifiedPlane(
        pointsMm: FloatArray,
        pointCount: Int,
    ): DoubleArray?

    @JvmStatic external fun nativeLoadSessionLaserFrames(
        sessionDirPath: String,
        preferCnnLaser: Boolean,
        zMinM: Float, zMaxM: Float,
        outPosesHolder: Array<DoubleArray?>,
        outTimestampsHolder: Array<DoubleArray?>?,
        outTwistsHolder: Array<DoubleArray?>?,
        outOffsetsHolder: Array<IntArray?>,
        outCountsHolder: Array<IntArray?>,
        outMeta4: IntArray?,
    ): FloatArray?

    @JvmStatic external fun nativeInferLaserEmitterCamMeters(
        pointsCamM: FloatArray,
        offsets: IntArray,
        counts: IntArray,
        frameCount: Int,
    ): FloatArray?

    @JvmStatic external fun nativeCleanLaserReflections(
        worldXyzM: FloatArray,
        worldCamM: FloatArray,
        frameIds: IntArray,
        count: Int,
        worldEmitterM: FloatArray?,
        voxelMm: Float,
        sweepBucketFrames: Int,
        outStats7: IntArray?,
        outReason1: Array<String?>?,
    ): Boolean

    @JvmStatic external fun nativeVoxelExportPlyAndSplat(
        poses12: DoubleArray,
        pointsCamM: FloatArray,
        offsets: IntArray,
        counts: IntArray,
        frameCount: Int,
        zMinM: Float, zMaxM: Float,
        voxelMm: Float,
        cleanReflections: Boolean,
        cleanVoxelMm: Float,
        sweepBucketFrames: Int,
        plyOutPath: String?,
        splatOutPath: String?,
        returnMode: Int,
        outCounts3: IntArray?,
        outBounds4: FloatArray?,
        outCleanStats7: IntArray?,
        outCleanReason1: Array<String?>?,
        outAuxHolder1: Array<FloatArray?>?,
    ): FloatArray?

    @JvmStatic external fun nativeCreate(filesDir: String): Long
    @JvmStatic external fun nativeDestroy(handle: Long)
    @JvmStatic external fun nativeConfigure(handle: Long, json: String)
    @JvmStatic external fun nativeCommand(handle: Long, code: Int, arg: String?): String
    @JvmStatic external fun nativeMessages(handle: Long): String
    /** One-shot external laser ROI hint for the next nativeProcess/nativeProcessAr call (x0 < 0 clears; x1 <= x0 skips). */
    @JvmStatic external fun nativeSetLaserRoi(handle: Long, x0: Int, y0: Int, x1: Int, y1: Int)
    @JvmStatic external fun nativeSetLaserRoiDepthMm(handle: Long, zMinMm: Double, zMaxMm: Double)
    /** Per-frame focus-dependent K(D) override applied atop `k_base.for_frame(w, h)` without mutating `k_base`. */
    @JvmStatic external fun nativeSetLiveIntrinsics(
        handle: Long,
        fxScale: Double,
        fyScale: Double,
        dCxPx: Double,
        dCyPx: Double,
        active: Boolean,
    )
    /** Dynamic laser plane override (`n·X = d`, camera frame mm; pass `dMm = -plane.dMm` from AutoLaserPlane). */
    @JvmStatic external fun nativeSetLaserPlane(
        handle: Long,
        nx: Double,
        ny: Double,
        nz: Double,
        dMm: Double,
        active: Boolean,
    )

    /** Suppresses stale saved `laser_plane.json` ROI/triangulation fallback during Board-Free calibration. */
    @JvmStatic external fun nativeSetSuppressSavedLaserPlane(
        handle: Long,
        suppress: Boolean,
    )

    /** Process one YUV frame with an external (ARCore) camera pose + intrinsics. */
    @JvmStatic external fun nativeProcessAr(
        handle: Long,
        y: ByteBuffer, yStride: Int,
        u: ByteBuffer, v: ByteBuffer, uvStride: Int, uvPixelStride: Int,
        width: Int, height: Int, timestampNs: Long,
        pose: DoubleArray, intrinsics: DoubleArray, upSign: Double,
        out: FloatArray,
    ): Int

    /**
     * Process one YUV_420_888 frame in place ([timestampNs]: its sensor
     * timestamp). Returns the number of floats written to [out], or `-needed`
     * when [out] is too small.
     */
    @JvmStatic external fun nativeProcess(
        handle: Long,
        y: ByteBuffer, yStride: Int,
        u: ByteBuffer, v: ByteBuffer, uvStride: Int, uvPixelStride: Int,
        width: Int, height: Int, timestampNs: Long,
        out: FloatArray,
    ): Int
}

/** Engine commands; codes mirror `engine::cmd`. */
enum class Cmd(val code: Int) {
    CALIB_START(1), CALIB_STOP(2), CALIB_CAPTURE(3), CALIB_RESET(4),
    PLANE_START(5), PLANE_STOP(6), PLANE_FORCE(7),
    SCAN_START(8), SCAN_STOP(9), CLOUD_CLEAR(10), EXPORT_PLY(11),
    FORGET_INTRINSICS(12), FORGET_PLANE(13),
    PHOTOS_START(14), PHOTOS_STOP(15), PHOTO_SNAP(16), PHOTO_ADD(17), PHOTO_FAILED(18),
    CHECKPOINT(19), PHOTOS_OFF(20), AR_MODE(21), SKIP_BOARD(22),
}
