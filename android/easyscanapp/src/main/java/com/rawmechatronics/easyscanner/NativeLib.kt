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
    @JvmStatic external fun nativePinCurrentThreadToPrime(tag: String): Int
    @JvmStatic external fun nativePinCurrentThreadToBig(tag: String): Int
    @JvmStatic external fun nativePinCurrentThreadToLittle(tag: String, niceVal: Int): Int
    @JvmStatic external fun nativeUnpinCurrentThread(tag: String): Int
    @JvmStatic external fun nativeSetVioVisNpuBusy(busy: Boolean)
    @JvmStatic external fun nativeSetGpuLaserOffload(enabled: Boolean)
    @JvmStatic external fun nativeVioPrecomputeStereo(handle: Long, gray0: ByteArray, gray1: ByteArray?, timestampSec: Double): Boolean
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
    @JvmStatic external fun nativeVioIsNearLoopSnapshot(handle: Long): Boolean
    @JvmStatic external fun nativeVioGetLocalMapStats(handle: Long, out5: IntArray): Boolean
    @JvmStatic external fun nativeVioGetLocalMapReportJson(handle: Long): String?
    @JvmStatic external fun nativeVioGetPoseGraphDeltas(handle: Long): DoubleArray?
    @JvmStatic external fun nativeConfigureOfflineFp16Models(
        libDir: String,
        racoModelPath: String,
        alikedModelPath: String,
        lgModelPath: String,
        xfeatDescModelPath: String,
    )
    @JvmStatic external fun nativeOfflineFp16Benchmark(): String
    @JvmStatic external fun nativeVioSnapshotGlobalBa(handle: Long): Long
    @JvmStatic external fun nativeVioLockPreScanBa(handle: Long, outMeta2: Array<String?>?): Int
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
    ): DoubleArray?
    @JvmStatic external fun nativeRefineLaserCrossSweepP2Pl(
        sessionDirPath: String,
        preferCnnLaser: Boolean,
        wideToVioTdShiftSec: Double,
        overridePlane4: DoubleArray?,
        outMeta2: Array<String?>?,
    ): DoubleArray?
    @JvmStatic external fun nativeGlobalBaFree(snapHandle: Long)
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
    @JvmStatic external fun nativeVioCreate(configDir: String): Long
    @JvmStatic external fun nativeVioDestroy(handle: Long)
    @JvmStatic external fun nativeVioFeedImu(handle: Long, ax: Float, ay: Float, az: Float, gx: Float, gy: Float, gz: Float, timestampSec: Double)
    @JvmStatic external fun nativeVioFeedFrame(
        handle: Long, gray: ByteArray, timestampSec: Double,
        cam0FxScale: Double, cam0FyScale: Double, cam0DCxPx: Double, cam0DCyPx: Double,
        cam0ReadoutSec: Double,
        kp: FloatArray, desc: FloatArray, cov: FloatArray?,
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
    @JvmStatic external fun nativeVioGetLoopAnchorPointsWorld(handle: Long, outXyz: FloatArray, maxPts: Int): Int
    @JvmStatic external fun nativeVioGetPersistentMapPoints(handle: Long, outXyzFlags4: FloatArray, maxPts: Int): Int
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

    @JvmStatic external fun nativeCreate(filesDir: String): Long
    @JvmStatic external fun nativeDestroy(handle: Long)
    @JvmStatic external fun nativeConfigure(handle: Long, json: String)
    @JvmStatic external fun nativeCommand(handle: Long, code: Int, arg: String?): String
    @JvmStatic external fun nativeMessages(handle: Long): String
    /** One-shot external laser ROI hint for the next nativeProcess/nativeProcessAr call (x0 < 0 clears; x1 <= x0 skips). */
    @JvmStatic external fun nativeSetLaserRoi(handle: Long, x0: Int, y0: Int, x1: Int, y1: Int)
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
