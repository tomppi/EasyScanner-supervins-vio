package com.rawmechatronics.easyscanner

/** The guided flow's steps: unified calibration followed by the three capture modes (legacy substeps kept for compatibility). */
enum class Step { CALIBRATE, BOARD, FOCUS, CAMERA, LASER, FUSION, LASER_ONLY, SPLAT, DONE }

/** What the guided flow needs to know, refreshed from every frame result. */
data class Readiness(
    /** The board in the settings is the one the user confirmed in view. */
    val boardConfirmed: Boolean,
    /** The lens focus is locked, or the camera has no manual focus to lock. */
    val focusLocked: Boolean,
    /** A camera calibration taken at this focus is saved. */
    val calibrated: Boolean,
    /** A laser plane fitted with this calibration is saved. */
    val planeReady: Boolean,
) {
    fun done(s: Step) = when (s) {
        Step.CALIBRATE -> focusLocked && planeReady
        Step.BOARD -> boardConfirmed
        Step.FOCUS -> focusLocked
        Step.CAMERA -> calibrated
        Step.LASER -> planeReady
        Step.FUSION, Step.LASER_ONLY, Step.SPLAT, Step.DONE -> false
    }

    /** The first step still to do: everything before it holds (defaults to FUSION once ready). */
    val firstOpen: Step
        get() = when {
            !boardConfirmed -> Step.BOARD
            !focusLocked -> Step.FOCUS
            !calibrated -> Step.CAMERA
            !planeReady -> Step.LASER
            else -> Step.FUSION
        }

    fun isCaptureStep(s: Step) = s == Step.FUSION || s == Step.LASER_ONLY || s == Step.SPLAT

    fun isCalibStep(s: Step) = s == Step.CALIBRATE || s == Step.BOARD || s == Step.FOCUS || s == Step.CAMERA || s == Step.LASER
}

/**
 * The step on screen. It follows the scanner's state — a step that becomes
 * done moves on, one whose prerequisite breaks (a new focus invalidates the
 * calibration) moves back — except while the user re-does a finished step,
 * or explicitly chose `SPLAT` (which needs no laser calibration) or `LASER_ONLY`.
 * Pure logic, no Android calls.
 */
class Wizard {
    var step = Step.BOARD
        private set

    /** The user opened a finished step or chose an alternate capture mode (LASER_ONLY / SPLAT). */
    private var userSelected = false

    fun update(r: Readiness): Step {
        if (step == Step.DONE) return step
        // Capture modes (Fusion, Laser Only, Splat) are always accessible without forcing
        // focus lock or single-camera laser plane calibration (stereo rig handles triangulation).
        if (r.isCaptureStep(step)) return step
        if (userSelected) {
            return step
        }
        step = r.firstOpen
        return step
    }

    /**
     * The user tapped [s]: all capture modes (`FUSION`, `LASER_ONLY`, `SPLAT`) and optional
     * setup steps (`FOCUS`, `LASER`) are directly accessible without calibration locks.
     */
    fun open(s: Step, r: Readiness): Boolean {
        if (s == Step.DONE) return false
        if (r.isCaptureStep(s) || s == Step.CALIBRATE) {
            step = s
            userSelected = true
            return true
        }
        val first = r.firstOpen
        val allowed = s <= first || s == Step.FOCUS || s == Step.LASER
        if (!allowed) return false
        step = s
        userSelected = s != first
        return true
    }

    /** The step on screen did what it is for (confirmed, locked, saved). */
    fun completed(r: Readiness) {
        userSelected = false
        update(r)
    }

    /** The scan is finished and saved. */
    fun finished() {
        step = Step.DONE
        userSelected = false
    }

    /** Leave the result for a new scan, returning directly to [returnTo]. */
    fun newScan(r: Readiness, returnTo: Step = Step.FUSION) {
        step = Step.FUSION
        userSelected = false
        if (r.isCaptureStep(returnTo)) {
            open(returnTo, r)
        } else {
            update(r)
        }
    }
}
