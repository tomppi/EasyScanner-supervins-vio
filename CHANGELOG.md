# Changelog

## [1.6.69] - 2027-01-01

### Fixed
- **Qualcomm Adreno 740 (`E031.50.14.00`) 75% Chunk-Drop Bug in PocketSplat (`splat_chunk_cull.comp`, `splat_renderer.cpp`)**:
  - `splat_chunk_cull.comp` was the only 256-thread compute shader declaring `layout(local_size_x = 256) in;` without `local_size_x_id = 0`, causing `glslc --target-env=vulkan1.3` to emit `OpExecutionModeId LocalSizeId` with a plain `OpConstant`. Qualcomm's Adreno 740 shader compiler miscompiled `gl_NumSubgroups` to `1` (instead of `4`) and `gl_SubgroupSize` to `0`, causing the subgroup prefix sum to keep only Subgroup 0 (`64/256` chunks) and drop/overwrite Subgroups 1–3 (**75% of Morton chunks**) whenever the scene straddled the camera frustum — producing missing checkerboard tiles on `.splat` point clouds and Gaussians popping in/out with zoom on 3DGS scenes.
  - Switched `splat_chunk_cull.comp` to `layout(local_size_x_id = 0, local_size_x = 256) in;` with `cull_info.workgroup_size = kWorkgroupSize` (`VkSpecializationInfo`), matching all other 256-thread compute pipelines.
- **Loop-End Shared-Memory Barrier Race in `splat_chunk_cull.comp`**:
  - Replaced `subgroupBarrier()` with `barrier()` at the end of each 256-chunk iteration so subgroups cannot race on `s_sg_counts[]` across iterations.

### Added
- **Straddling-Frustum Chunk-Cull Conformance Gate (`conformance.h`, `conformance.cpp`, `conformance_probe.cpp`)**:
  - Added `RenderSpec::chunk_cull` and a permanent close-orbit `overlap-close-cull` vs `overlap-close-nocull` PSNR gate (`>= 50 dB`) to `pocketsplat-probe` (`98.92 dB` on Galaxy Z Fold 5 Adreno 740; `99.0 dB` with `0` Vulkan validation messages on Intel UHD 630).

## [1.6.68] - 2027-01-01

### Added
- **PocketSplat Hardware-Depth Opaque Point-Cloud Fast Path & Direct C++ 16 B/pt PLY Loader (`scene_load.cpp`, `pack.h/.cpp`, `splat_renderer.cpp`, `point_cloud.vert/.frag`, `point_pick.comp`, `android_host.cpp`, `SplatViewerActivity.kt`)**:
  - Replaced Kotlin's PLY→`.splat` preview converter, temp flash I/O, and `DEFAULT_PLY_MAX_POINTS = 1,000,000` stride cap with a direct C++ binary-LE + ASCII streaming PLY loader (`16 B/pt` Morton-ordered `PointCloudPack` + 256-pt chunk AABBs), keeping **100% of points visible** while preserving exact `SplatPlyCropper` 3D OBB crop coordinates.
  - Added a dedicated Vulkan 1.3 opaque hardware-depth point renderer using a lazily allocated GMEM depth attachment (`LOAD_OP_CLEAR`, `STORE_OP_DONT_CARE`), front-to-back chunk bucket sorting for Adreno Early-Z, multi-segment SSBOs (removing the 4.19M visible cap), adaptive `>= 1.5 px` point sizing (fixing distant laser-point fade-out), and GPU double-tap picking — bypassing `splat_preprocess`, `m_records`, and `RadixSort` completely.
- **Heavy Zero-Point-Drop 3DGS Vulkan 1.3 GPU Pipeline Overhaul (`splat_renderer.cpp`, `radix_sort.cpp`, `splat_preprocess*.comp`, `splat_reproject.comp`, `splat.vert`, `splat.frag`, `radix_*16.comp`, `radix_spine.comp`, `splat_chunk_cull.comp`)**:
  - Packed `RenderSplat` (`m_records`) from `32 B → 16 B` (`uvec4`: `snorm16` NDC center + `half2` NDC axes + `RGBA8`), halving record R/W bandwidth and **doubling Adreno's visible cap (`4.19M → 8.38M`)**.
  - Added native `uint16_t` 16-bit log-depth radix sort (`storageBuffer16BitAccess`) with pass-0 identity `values[]` elision, 2-barrier `subgroupInclusiveAdd` scans (replacing 16-barrier Hillis-Steele scans), and removal of the duplicate post-sort barrier.
  - Upgraded `splat_preprocess.comp` with subgroup/workgroup compaction (1 global atomic per 256-thread workgroup, preserving Morton locality), 2×3 EWA covariance (`-70%` ALU), `8 B` direct SH1 (`-33%` bandwidth), and 100%-visibility alpha/extent floors when `min_contribution == 0`.
  - Upgraded `splat.frag` to `mediump` FP16 with exact unit-circle discard before `exp2()`.
  - Added **view-direction-gated sort reuse** (`splat_reproject.comp`): skips `chunk_cull`, `preprocess`, `prepare`, and all `RadixSort` passes on pan, pinch-zoom, roll, and `< 1.5°` orbit when all chunks are in-frustum.
  - Double-buffered compute→draw handoff (`m_records[2]`, `m_values[2]`, `m_draw_cmd[2]`), skipped `chunk_cull` when all 8 scene AABB corners are in-frustum, gated `BOTTOM_OF_PIPE` GPU timestamps behind HUD/bench/adaptive-active, and dropped `TRANSFER_SRC_BIT` on Android swapchain images to preserve UBWC.
- **Persistent `VkPipelineCache`, UMA Direct Upload, Off-Thread Cancellable Loader & Lossless Render Loop (`vk_context.cpp`, `vk_buffer.cpp`, `vk_pipeline.cpp`, `cleaning.cpp`, `spz_io.cpp`, `quality_controller.h/.cpp`, `android_host.cpp`, `jni_bridge.cpp`, `RenderEngine.kt`, `SplatSurfaceView.kt`, `SplatViewerActivity.kt`)**:
  - Persisted `VkPipelineCache` in `cacheDir/vk_pipeline_cache.bin`, moved alternate draw modes/probes to lazy pipeline creation, and added UMA direct zero-copy buffer uploads (`UploadBatch`, eliminating staging RAM and per-buffer `vkQueueWaitIdle()`).
  - Replaced `std::stable_sort` in Morton ordering with a 3-pass 10-bit LSD radix sort fused directly into parallel `build_morton_pack` (eliminating the duplicate `SplatCloud` copy), moved `.spz` arrays zero-copy with `shrink_to_fit()`, and streamed `.pspk` directly into `GpuPack`.
  - Split scene loading into off-thread cancellable CPU prep + fast render-thread commit (eliminating UI-thread ANRs on rotation/Back), replaced `QualityController` contribution culling with **lossless dynamic resolution scaling** (`0.85 → 0.75 → 0.65 → 0.55`), dropped `SETTLE_FRAMES` `3 → 1`, coalesced 2-finger pan/zoom/roll into 1 JNI call per event, polled atomic `Stats` lock-free, and scoped Compose `cameraState` inside Crop Mode.

### Fixed
- **Live Use-After-Clear Segfault in `subset_pack` (`pack.cpp`)**: Fixed `imp = {}` clearing importance weights before the chunk-rebuild loop indexed `imp[i]`.

## [1.6.67] - 2026-12-31

### Added
- **4K (`4000×3000`) Full-Resolution Vulkan 1.3 GPU Normal-Steger Laser Pipeline (`laser_*_hi.comp`, `gpu_laser.rs`, `laser.rs`, `laser_pass1_spv.rs`, `high_res_laser_af.h`, `high_res_laser_pool.h`, `high_res_uw_gate_cpu.h`, `rust_wide_yuv_cache.h`, `neon_gray_downsample.h`, `CameraController.kt`, `FrameProcessor.kt`, `FrameProcessorStereoLaser.kt`)**:
  - Dedicated 4K (`4000×3000`) Vulkan compute laser shaders (`pass1`, `row_peaks`, `col_peaks`, `col_reduce`, `col_sat_find`, `ridge`, `steger_1d`) preserving full sensor detail without downsampling Wide frames, paired with NEON gray downsampling for VIO, zero-copy YUV caching, dedicated high-res frame pooling, and CPU/GPU Ultrawide epipolar gating (`uwGate`).
- **Focus Stability Gate & Pre-Scan Desk-Lock AF Guard (`FocusStabilityGate.kt`, `FocusStabilityGateTest.kt`, `LaserAfSpotTracker.kt`, `CameraController.kt`, `FrameProcessor.kt`)**:
  - Automatically skips laser triangulation frames during sudden lens focus jumps until focus settles, preventing blurred stripes from entering the cloud, and locks out false background tabletop refocusing once a Pre-Scan Desk-Lock plane is established.
- **Full-Screen AR Minimap with Live Coarse Laser Trail & Horizontal Roll-Lock Indicator (`FusionPreviewView.kt`, `OverlayLaserGuidesRenderer.kt`, `OverlayView.kt`, `MainActivity*.kt`, `TargetTracker3D.kt`)**:
  - Projects a lightweight persistent coarse 3D laser coverage trail straight into the full-screen AR minimap during sweeps so missed zones are visible live, paired with an on-screen horizontal roll-lock indicator to keep wide-baseline sweeps and plane calibration level.
- **Live PC-CUDA Pre-Scan 6-DoF BA Anchor Lock (`prescan_ba_lock_io.h`, `vio_offline_ba_jni.cpp`, `MainActivityRoiAndPreScanFlow.kt`, `PcOffloadClient.kt`, `pc-worker/server.py`, `pc-worker/pipeline.py`)**:
  - Adds optional live PC-worker offload (`/prescan_ba`) for the Pre-Scan 6-DoF BA anchor constellation, delivering stronger multi-view anchor locking before laser sweeping starts.
- **1-Fits-All PC-CUDA Industrial Laser-Microscope Stack (`pc-worker/trajectory.py`, `pc-worker/pipeline.py`, `pc-worker/native/pc_worker_core.cpp`, `pc-worker/models.py`)**:
  - **Global-Desk Brown-Conrady 4K Lens Self-Calibration** (`dk1, dk2, dp1, dp2` + 3-DoF plane, `fx` locked `1.0`, strictly improvement-gated): cuts full-sensor radial lens bow `31×` (`+464 → +15 µm`, Desk MAD `147 → 77 µm` / `37 µm` local).
  - **`S1+WB` Null-Space Per-Frame 6-DoF Micro-Lock**: translation-only true-null-space guard (`<1.5%` eig) + inverse-`dt` `18–20 fps` temporal coupling (`25.4 µm` median residual).
  - **3D Keyence-NCC Tangential Sweep Stitching**: locks continuous passes via 3D relief cross-correlation (`2.4×` tighter cross-arc lock, `-25%` tangential blur) with laser-intensity (`|∇q8|`) ink-edge suppression and 1-step P2Pl normal re-lock.
  - **1-Fits-All Scale-Invariant Local-Density ISO 16610-31 Tukey-Biweight AnisoMLS**: auto-measures each scan's sampling pitch `d_k5` and noise floor `σ_raw` (`< 0.4 s`) to auto-scale every anisotropic kernel globally and per-cell locally with zero pre-scan switches (`10.3 µm` flat-wall noise; preserves `1.20 mm` pit, `146 µm` shallow `V` at `SNR 14.2`, and `-101 µm` `0.25 mm` middle seam at `SNR 4.2` from `~29 cm` freehand).
  - **Uniform `~36 µm` Direct Micro-Displacement Meshing + Bilateral Normal Polish**: watertight, pinhole-free Poisson base (`d10`) with uniform manifold subdivision and direct ISO 16610-31 quadratic proxy projection (`4.72M` tris, `0` non-manifold edges, `0` pinholes, wired into Live Mesh Studio). Strictly preserves `<= 2048` standard pipeline invariance.
- **Wide-Baseline Side-Drop Fold 5 Mount & 4K Showcase (`hardware/fold5_laser_mount/`, `docs/images/scan_showcase_4k_industrial.png`, `README.md`, `pc-worker/README.md`)**:
  - Updated printable Fold 5 mount (`30 mm` side arm + `100 mm` downward pin + triangular brace, `~173.5 mm` baseline) and updated documentation with freehand `~29 cm` 4K metrology showcase.

## [1.6.54] - 2026-12-24

### Added
- **Full Vulkan 1.3 (SPIR-V 1.6) Upgrade Across All GPU Compute Pipelines (`gpu_laser.rs`, `laser_*.comp`, `vk_compute_hub.cpp`, `bilat_q8.comp`, `stereo_rect_pyr.comp`, `pyr_down.comp`, `laser_ridge_filter.comp`, `uw_plane_gate.comp`, `voxel_normals.comp`, `voxel_normals_smooth.comp`, `resplat_vulkan.cpp`, `resplat_*.comp`, `splat_*.comp`)**:
  - Upgraded `GpuLaserPass1`, `VkComputeHub` (VIO stereo pyramids, GPU MNN64/MNN128, ZNCC, `GpuLaserRidge`, `uwGate`), `splatproto` (`Cross3DGS` / `ReSplat`), and post-scan laser normal estimation to Vulkan 1.3 with `synchronization2`, `computeFullSubgroups`, `maintenance4`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`, `shaderInt16`, `shaderFloat16`, `timelineSemaphore`, `VkPipelineCache`, and `DEVICE_LOCAL` VRAM / `HOST_CACHED` readback buffers.
  - Eliminated `stereo_src_img` staging copies and image barriers in VIO stereo pyramids via direct `uint8_t` / `uint16_t` Q8.8 SSBO access + FP16/INT16 shared-memory tiles, added `subgroupAny`/`subgroupAdd` reductions in `splatproto`, and offloaded post-scan voxel camera-normal estimation + bilateral crease-preserving smoothing onto Vulkan 1.3 compute shaders.
- **GPU Offload for `LaserStripeFilter` (`GpuLaserRidge`) & `uwGate` + Auto-Chunked GPU MNN (`vk_compute_hub.cpp`, `vk_mnn_batch_planner.h`, `stereo_laser_jni.cpp`, `offline_global_raco_ba.h`)**:
  - Decoupled the `VkComputeHub` laser queue from VIO pyramid contention, moved live laser ridge filtering and reflection gating onto Vulkan compute, removed silent GPU/NPU CPU fallbacks on Android (fail-loudly diagnostics), and removed the root GPU 730 MHz clock-lock workaround.
- **Modular Architecture Cleanup (`MainActivity*.kt`, `FrameProcessor*.kt`, `VioRunner*.kt`, `Overlay*.kt`, `vio_*.cpp`)**:
  - Split monolithic `MainActivity`, `FrameProcessor`, `VioRunner`, `OverlayView`, and `vio_jni.cpp` into cohesive flow/pipeline modules and preserved camera exposure/ISO across USB laser toggles (`CaptureModePolicy`).

### Fixed
- **Wide Keyframe Attachment at `1920×1440` & `960×720` (`vio_jni.cpp`, `vio_system_jni.cpp`)**:
  - Fixed `g1FullW > st->pyr_w` evaluating false whenever Wide resolution matched stereo pyramid resolution (`1920 == 1920` or `960 == 960`), which dropped ~55% of Wide keyframes while moving via stale `near_kf_snapshot` checks. Switched to `g1FullW >= st->pyr_w` with zero-copy `saved_g1_pre` reuse on both precompute and fallback-kick paths, and raised `pre_gray_pool` capacity from `8` to `16`.

## [1.6.53] - 2026-12-23

### Added
- **100%-GPU Vulkan 1.0 Sub-Pixel Normal-Steger Laser Pipeline (`laser_pass1.comp`, `laser_row_peaks.comp`, `laser_col_peaks.comp`, `laser_col_sat_apply.comp`, `laser_steger_1d.comp`, `gpu_laser.rs`, `laser.rs`, `engine.rs`)**:
  - Moved live laser peak extraction, blooming saturated-core recovery, calibrated epipolar plane corridor clipping, and 1D normal-Steger sub-pixel centroiding (`~0.03–0.05 px`) 100% onto Vulkan 1.0 compute shaders with zero CPU Rayon laser worker wakeups when GPU offload is active, while preserving all reflection-rejection defenses (6-peak narrow-ridge, Viterbi DP continuity, 2D `+`/`T` cross-glare guard, and Stereo UW `uwGate`).
- **60 Hz Pure-NPU `XFeat + LighterGlue` Live Tracking + Zero-Copy `1920×1440` Sub-Pixel Refinement (`VioRunner.kt`, `sp_tflite.cpp`, `supervins_frontend.cpp`, `vk_compute_hub.cpp`, `vio_jni.cpp`)**:
  - Runs Hexagon HTP `XFeat + LighterGlue` + `PoseLib` on every live VIO / laser capture frame (`0` interleaved KLT frames; `RaCo` kept exclusively for Board-Free Laser Calibration and Post-Scan Global BA), with 1-to-1 track-prior hysteresis (`age >= 2`) + primary-only `age == 1` tie-breaking, rolling-shutter-safe 480 Hz IMU rigid static-scene gating, and 1-level `8`-iter forward-backward `1920×1440` PyrLK + `11×11` `cornerSubPix` refinement directly on the zero-copy Vulkan `stereo0` pyramid (`CERES_MAX_FEATURES = 180`).
- **Unlimited VIO Keyframes, Adjustable Capture Spacing & Knot-Reduced `O(M)` 6-DoF Loop Closure (`vio_loop_closure.h`, `offline_global_raco_ba.h`, `AppSettings.kt`, `SettingsActivity.kt`, `MainActivity.kt`, `VioMemoryOverlay.kt`, `VioKfSpacingTest.kt`, `vio_loop_6dof_test.cpp`)**:
  - Removed all artificial keyframe caps across live loop closure and offline Global BA, added user-adjustable keyframe density presets (`Auto Laser` `10 mm / 2.5°`, `Super-Tight` `4 mm / 1.0°`, `Tight`, `Normal`, `Custom`) plus an on-screen **`KF`** pill (`tap` = Super-Tight toggle, `long-press` = live tuner), tightened saved 3D map anchor deduplication to `6.25 mm` voxels (`up to 6,000` overlay points), and added physical-travel loop candidate diversity + knot-reduced `O(M)` 6-DoF pose-graph optimization (`2,000`-KF orbit solves in `< 3 ms`).
- **Thermal-Headroom No-Prime Core Partitioning & Adaptive Ceres Cap (`cpu_topology.h`, `parallel_pyrlk.h`, `optical_flow_pyr_pool.h`, `estimator.cpp`)**:
  - Parks `PRIME` (`cpu7` Cortex-X3) idle during sustained live scanning to eliminate `95°C` `cpuss` thermal throttling, isolates `vio-vis` + `vio-lk-0` on `BIG_LASER` (`cpu3..4` Cortex-A715) away from `vio-stereo` + `vio-st-match` on `BIG_VIO` (`cpu5..6` Cortex-A710), spans `vio-backend` across `BIG` (`cpu3..6`) with an adaptive live nonlinear iteration cap, and fences Camera2/IMU/NPU helper I/O onto `LITTLE` (`cpu0..2`).

### Fixed
- **Post-Ceres Live & Saved 3D Landmark Gate Recovery (`vio_jni.cpp`, `VioMemoryOverlay.kt`, `VioRunner.kt`, `MainActivity.kt`, `OverlayView.kt`)**:
  - Fixed a `~95%` post-Ceres landmark drop where along-ray $Z^2/(fB)$ stereo depth convergence triggered a `4.5–10 mm` 3D Euclidean jump reset (`stable_solves = 1`) and `0.85 m` / `3`-hit stereo caps filtered out valid solved features. Decomposed landmark stability into tight cross-ray lateral screen stability vs physical $Z^2/(fB)$ along-ray depth convergence (keeping strict `≥ 3.5°` parallax for `VioSurfaceLaserCalibrator`), enabled automatic AE release when `Laser OFF` / `Pre-Scan VIO` is active, and lifted the bottom-left `VIO POINTS` card cleanly above the bottom quick-pill bar.

## [1.6.52] - 2026-12-21

### Added
- **Switchable Board-Free Laser Plane Calibration (`12–56 cm` Distance Meter & `3D Orbit`) (`AppSettings.kt`, `FrameProcessor.kt`, `OverlayView.kt`, `MainActivity.kt`, `LaserPlanePriorityTest.kt`)**:
  - Added a 1-tap **`Mode: 12–56cm` / `Mode: 3D Orbit`** toggle on the Board-Free Calibrate card so both calibration workflows are always available: **`12–56 cm` Distance Sweep** (`VioSurfaceLaserCalibrator` with the live 22-bin `12cm [████████] 56cm` autofocus-range progress meter) and **`3D Orbit`** (`VioOrbitLaserCalibrator`).
- **30.0 Hz Wall-Clock Async NPU + Interleaved KLT Parity in `30 Hz` VIO Mode (`VioRunner.kt`, `CameraController.kt`, `FrameProcessor.kt`, `VioRunnerCadenceTest.kt`)**:
  - Enabled background `vio-npu` Hexagon HTP pipelining, interleaved KLT optical-flow frames (`maxNpuRefreshGapSec = 220 ms`), immediate async NPU relaunch, and `DRAIN_IO` camera/IMU thread pinning in `30 Hz` VIO mode so `30 Hz` locks cleanly to `30.0 Hz` wall-clock instead of stalling at `~22 Hz` on serial HTP + PyrLK, while preserving `100%` full-resolution `1920×1440` stereo on every frame.

### Fixed
- **Ultrawide Laser-Plane Gate (`uwGate`) Foreground 3D Object Preservation Under Unlocked-Z Offsets (`StereoLaserTriangulator.kt`, `native_live_pipeline_jni.cpp`, `StereoLaserTriangulatorTest.kt`)**:
  - Fixed `uwGate` dropping protruding closer 3D objects (and starving Live Laser AF of foreground depth steps) when an unlocked-Z mount or board-free plane carries a residual baseline/yaw offset. Scales expected UW epipolar bias smoothly with `1/Z_plane` relative to the bias-cluster reference depth and protects coherent closer foreground segments (`invZ_seg >= 1.08 * invZ_ref`) while preserving 100% of glossy specular reflection rejection.
- **Strict `wide_focus_curve.json` Persistence Guard (`FocusIntrinsicsModel.kt`, `RigCalibrationWriter.kt`, `MainActivity.kt`, `FocusIntrinsicsModelTest.kt`, `RigCalibrationWriterTest.kt`)**:
  - Removed automatic `wide_focus_curve.json` deletion/rejection during rig saves and load-time linearity checks (`isCurveStaleAgainstBase`), and gated saving strictly on `completed == true` so an empirical Wide focus curve is never deleted or overwritten unless Focus Curve Calibration completes all stops.
- **Live Orbit Fast 6-DoF BA Handheld Gravity-Tilt Gate (`vio_jni.cpp`)**:
  - Relaxed `max_grav_delta_deg` from `4.0°` to `15.0°` in `solveFastLiveGlobalBaSnapshot` so converged (`< 1 px` RMS) camera-frame 3D orbit BA solves are applied instead of discarded due to handheld VIO initialization tilt.

## [1.6.50] - 2026-12-21

### Added
- **60 Hz `1920×1440` Concurrent Stereo-VIO + 55–60 fps Hybrid GPU/CPU Laser Pipeline (`vio_jni.cpp`, `supervins_frontend.cpp`, `optical_flow_pyr_pool.h`, `parallel_pyrlk.h`, `cpu_topology.h`, `gpu_laser.rs`, `laser.rs`, `VioRunner.kt`, `FrameProcessor.kt`, `CameraController.kt`)**:
  - Unlocked selectable **30 / 60 Hz** VIO and **30 / 60 fps** concurrent `1920×1440` (`Ultrawide` + `Wide`) streaming and laser capture (`59.2 / 60 Hz` VIO-only peak; `55–59 fps` live laser tracking concurrent with `1440p` Stereo-VIO).
  - Split laser stripe extraction into a **Hybrid Vulkan GPU + CPU** pipeline: Vulkan Pass 1 (`GpuLaserHybridP1`, cached host-visible staging buffers) computes per-pixel chroma response on Adreno GPU (`~2.5 ms`), while vectorized 2-thread Rayon CPU Phase 2 (`laser.rs`) runs subpixel centroiding, blooming saturated-core recovery, and 2D glare/stepped-ledge tracking on dedicated `BIG_LASER` cores (`5.2–13.3 ms`, zero extra GPU contention).
  - Built **`PyramidSlabPool`** zero-allocation refcount-safe optical-flow slabs with **on-demand 16-wide ARM NEON Scharr derivative tiles** (`~0.1 ms` L2/L3-hot vs `~7.5 ms` full-frame DRAM writes, 100% bit-exact), dropped the redundant 3rd `mono` pyramid in stereo mode (`stereo0` + `stereo1` only), tuned live VIO Hexagon HTP `LighterGlue` to `K=200` (leaving post-scan BA FP16/FP32 models untouched), and optimized Stage-2 full-resolution `1920×1440` Stereo PyrLK (`seeded_lk_lvl = 1` forward + unified `level 0` backward verification around `pts_r0[k]`, cutting `st` from `27–37 ms` to `17–19 ms`).
  - Partitioned heterogeneous Snapdragon 8-core clusters dynamically (`PRIME {7}` for `vio-vis`, `BIG_VIO {5,6}` for frontend/stereo PyrLK, `BIG_VIO_PRIME {5,6,7}` for `vio-npu` + Laser-ON 1-thread `fastLMl`, `BIG_LASER {3,4}` isolated for `es-proc` + Rayon laser, and `LITTLE {0,1,2}` for 60 Hz Camera2 drains, 480 Hz IMU, and loop closure).
- **Board-Free 3D VIO-Orbit Laser Plane Self-Calibration (`VioOrbitLaserCalibrator.kt`, `native_laser_plane_solvers.cpp`, `fixed_baseline_stereo_ba.h`, `VioLaserPlaneRefiner.kt`, `FrameProcessor.kt`, `MainActivity.kt`)**:
  - Added multi-view 3D VIO-orbit laser-plane self-calibration (`SOURCE_VIO_ORBIT`) solving directly from fixed-baseline Stereo-UW-VIO camera poses and undistorted Wide laser rays across `≥3` viewing sectors (`≥60°` azimuth span), with optional 1-tap Global BA polish (`Solve BA`) and baseline-shift protection.
- **Native C++ Live Pipeline, 6-DoF Laser Sweep Loop Closer & PLY/Splat Exporter (`native_live_pipeline_jni.cpp`, `native_laser_sweep_loop_closer.cpp`, `native_laser_exporter.cpp`, `stereo_laser_jni.cpp`, `shaders/bilat_q8.comp`)**:
  - Ported live laser filtering, 6-DoF laser-sweep loop closure, bilateral Q8 depth filtering, and post-scan `.ply`/`.splat` point-cloud export to native C++/NEON (`0` `GetPrimitiveArrayCritical` GC locks, `O(N)` pre-projected `computePlaneDeltas` & monotonic local-window stripe filtering, and pooled zero-LOS scratch buffers on `es-proc`).

### Fixed
- **Live Laser Autofocus Continuity During Board-Free Laser Calibration (`FrameProcessor.kt`, `AutoLaserPlane.kt`, `LaserPlanePriorityTest.kt`)**:
  - Fixed a bug where starting board-free laser calibration cleared `autoLaserPlane.lockedPlane` while `skipStereoDuringVioRefit` simultaneously suppressed epipolar stereo (`cam=0` in `laserDiag`), starving `LaserAfSpotTracker` and freezing autofocus. Preserves a private AF-only depth plane (`refitAfStereoPlane` / `priorGoodAutoPlane`) with zero-allocation `< 0.03 ms` ray-plane triangulation (or a ~5-frame cold-install stereo seed) so Live Laser AF stays active at 60 Hz without locking `autoLaserPlane` or feeding VIO.
- **Laser-OFF Suppression Guard (`MainActivity.kt`, `UsbLaserSwitch.kt`, `FrameProcessor.kt`)**:
  - Fixed the software laser switch guard so turning the laser toggle OFF reliably suppresses live laser stripe search and switches `vio-backend` cleanly onto dedicated `BIG_LASER` cores even when no USB-OTG serial switch is attached.

## [1.6.11] - 2026-12-19

### Added
- **GPU FP32 `896×672` Offline 6-DoF Global BA Stack (`offline_raco_aliked_lg.cpp/.h`, `raco_offline_fp16.tflite`, `aliked_desc_fp16.tflite`)**:
  - Upgraded post-scan offline feature extraction to **FP32 `896×672` `RaCo` + `ALIKED`** on GPU (keeping `FP64` BA math and lightweight live/pre-scan VIO untouched) with `2,048` keypoints and expanded LightGlue+ pair coverage (`24` neighbors, `1,200` max pairs).
- **Translucent Full-Screen AR Scan Overlay & Thumb-Reach Bottom Controls (`FusionPreviewView.kt`, `MainActivity.kt`, `activity_main.xml`, `bg_autobox_pill.xml`, `ic_3d_box_mask.xml`)**:
  - Added a toggleable full-screen translucent **AR Scan Overlay** projecting scanned laser lines directly over the live camera viewfinder alongside the translucent top VIO minimap/telemetry pill, single-tap **3D Box** auto-mask pill, and bottom-anchored primary capture controls for 3D-printed jig ergonomics.
- **Scan Finished Banner + One-Tap Open Cloud (`MainActivity.kt`, `activity_main.xml`, `bg_done_card.xml`, `strings.xml`)**:
  - Shows a clear obsidian **"Scan finished processing"** card with an **Open Cloud** button (plus dismiss) as soon as post-scan BA/P2Pl export completes, opening the newly exported `.ply`/`.splat` directly in CloudView/PocketSplat.

### Fixed
- **Post-Scan Global BA & Cross-Sweep P2Pl Accuracy Fixes (`offline_global_raco_ba.h`, `laser_post_ba_refiner.h`, `vio_loop_closure.h`, `vio_jni.cpp`, `VioLoopTrajectoryPolisher.kt`, `VioRunner.kt`, `LaserOnlyExporter.kt`)**:
  - Fixed OpenCV TFLite/QNN FP32 `896×672` GPU delegate fallback and exact keyframe coordinate scaling, plus unified Wide-to-UW laser depth matching.
  - Wired **post-ZNCC full-scan laser depth re-matching** (`+45.7%` laser depth factors: `30,582 → 44,546` on session `20261211-211846`), exact **IRLS Huber `1/|r|`** weighting for laser-depth & 2D prior residuals, true **Levenberg-Marquardt damping** & `δ` step-acceptance in Cross-Sweep P2Pl, **honest neutral surfel gating** (preventing overfit residual collapse), **3-DoF rotation-only ZNCC/pre-BA interpolation** fixes, and consistent Wide intrinsics/timestamp coupling across BA and P2Pl.
- **Live Laser Autofocus Default & Tab-Switch VIO Reset (`AppSettings.kt`, `CameraController.kt`, `LaserAfSpotTracker.kt`, `MainActivity.kt`)**:
  - Restored **Live Laser Autofocus** as the default focus mode with explicit user-visible failure alerts (never silently falling back to locked focus), and cleanly stops VIO when switching between tabs so long-running drift never leaks into a new capture.

## [1.6.5] - 2026-12-18

### Added
- **Obsidian UI Redesign, Launcher Icon & Calibration Quality Rating (`MainActivity.kt`, `SettingsActivity.kt`, `CalibrationActivity.kt`, `SplatLibraryActivity.kt`, `PipelineActivity.kt`, `themes.xml`)**:
  - Redesigned live HUD, Settings, Calibration, and Library screens with cohesive obsidian styling, adaptive launcher icon, non-limiting thermal/FPS/loop-closure status telemetry, and quantitative intrinsics/stereo calibration quality ratings.

## [1.5.97] - 2026-12-17

### Added
- **Offline FP16 6-DoF Global BA Stack (`offline_raco_aliked_lg.cpp/.h`, `offline_global_raco_ba.h`, `raco_offline_fp16.tflite`, `aliked_desc_fp16.tflite`, `lightglue_plus_fp16.tflite`)**:
  - Upgraded post-capture Global 6-DoF Bundle Adjustment to full-precision **FP16 Hexagon HTP** models (`RaCo-FP16` + `ALIKED-FP16` + `LightGlue+-FP16`, `~1,536 kp/kf`) combined with `960×720` GPU ZNCC photometric patch refinement, Wide-camera observations, and `12k+` laser-depth metric factors — while keeping live VIO and Pre-Scan Lock fast on lightweight W8A16 models.
- **2-Stage Cross-Sweep Laser Point-to-Plane Trajectory Refiner (`laser_post_ba_refiner.h`, `VioLoopTrajectoryPolisher.kt`, `vio_jni.cpp`)**:
  - Runs post-BA spline-knot point-to-plane alignment directly across overlapping laser sweeps (`0.94 → 0.14 mm` median residual in `8.3 s` on `1.60M` pts), cutting measured box-wall MAD in half (`0.59–0.78 mm` → **`0.31–0.46 mm`**).
- **Vulkan GPU Compute Hub & GPU Laser Stripe Detector (`vk_compute_hub.cpp/.h`, `shaders/*.comp`, `gpu_laser.rs`, `laser_pass1.comp`, `laser_row_peaks.comp`, `laser_col_peaks.comp`, `laser_col_reduce.comp`, `RootGpuClockLocker.kt`)**:
  - Offloaded `1920×1440` laser stripe extraction, stereo rectification pyramids (`stereo_rect_pyr.comp`), image downsampling (`pyr_down.comp`), batch ZNCC (`zncc_batch.comp`), and `mnn64`/`mnn128` descriptor matching to Vulkan compute shaders on Adreno GPU, plus an optional rooted GPU clock-lock pill (`GPU: 730M`) in the HUD.
- **Live Reflection Suppression & Optional On-Demand Post-BA Reflection Cleaner (`laser.rs`, `StereoLaserTriangulator.kt`, `LaserStripeFilter.kt`, `LaserReflectionCleaner.kt`, `LaserOnlyExporter.kt`, `SplatLibraryActivity.kt`, `SplatLibrary.kt`)**:
  - Added a **ray-extrapolated 2D `+`/`T`-cross glare guard** in `laser.rs` that strips vertical specular spikes above glossy surfaces while preserving genuine L/Z ledges.
  - Added a **live zero-copy Ultrawide stereo laser-plane epipolar gate** (`0.3–1.1 ms/frame`, locked `30.0 fps`) with pure-chroma shoulder contrast, edge-pinned peak rejection, and occlusion-notch bridging.
  - Added an **optional on-demand `Clean Reflections` button** in **Scans & Splats** (Files & Sessions tabs) running the post-BA multi-view dual-ray (`Camera + Laser Emitter`) visibility cleaner into a **non-destructive separate copy** (`laser-cleaned.ply` + `laser-cleaned-<session>.splat`), leaving default raw exports 100% untouched.
- **Unified All-in-One Fusion Mode & Laser-Preserving Color/MVS Pipeline (`MainActivity.kt`, `LaserMvsFusion.kt`, `PipelineActivity.kt`, `PipelineSettings.kt`)**:
  - Merged `Laser Only` and `Fusion` into a single **Fusion** workflow: orbit during Pre-Scan (`PRE-VIO` / `3D Box`) to lock BA anchors and automatically capture clean laser-OFF `1920×1440` Lucky-Frame HD photos (with a live `· Np` count badge and `350 ms` laser-OFF settle guard), then sweep with the laser.
  - Added **Laser-Paint** (photo-colors laser points without dropping a single laser point) and **Full Laser + MVS Gap-Fill** modes in `LaserMvsFusion.kt`, removed automatic U2Net masking from Fusion, and made STL meshing strictly on-demand (`Make STL`).
- **Dark-Room Torch Control, Diagnostics & Fold5 15 mm Mount (`MainActivity.kt`, `CameraController.kt`, `UwLivePreviewRenderer.kt`, `LiveLaserDriftMonitor.kt`, `LaserLineStraightnessAnalyzer.kt`, `hardware/fold5_laser_mount/`)**:
  - Added a live **`TORCH: ON/OFF`** HUD toggle for dark-room VIO/photo scanning, live Ultrawide preview (`UwLivePreviewRenderer`), live laser straightness & drift diagnostics, and CAD/STL files for the updated Fold5 15 mm breadboard laser mount.

### Fixed
- **3D-Box Pre-Scan HD Photo Capture (`MainActivity.kt`)**: Locking `3D Box` (`Box 2/2`) or tapping `PRE-VIO` / `Keep` when VIO is already tracking now reliably turns the USB laser OFF, starts `1920×1440` Lucky-Frame photo capture centered on the locked 3D box, and shows the live saved photo count on the top pill.
- **Dark-Surface & Steep-Wall Green Laser Detection (`laser.rs`, `laser_pass1.comp`, `laser_row_peaks.comp`, `laser_col_peaks.comp`)**: Fixed threshold/ridge dropouts on dim matte boxes and fixed a GPU pass scheduling slowdown without reducing search accuracy.
- **Pre-Scan Lock VIO Stability (`MainActivity.kt`, `VioRunner.kt`, `vio_jni.cpp`)**: Prevented FastSAM/offline heavy models from starving live VIO during locking by keeping live lock on lightweight models and reserving full FP16 models for post-capture BA.

## [1.5.46] - 2026-12-14

### Added
- **In-App USB-OTG Arduino Nano Laser Switch (`UsbLaserSwitch.kt`, `MainActivity`, `activity_main.xml`, `hardware/usb_laser_switch/`)**:
  - Added a zero-dependency native Android `UsbManager` serial controller supporting **CH340/CH341 (`1a86:7523`)**, **FTDI**, **CP210x**, and **CDC-ACM** Arduino Nanos at `9600 8N1` (`'1'` = ON, `'0'` = OFF, `'?'` = query).
  - Automatically displays a **`LASER: OFF` / `LASER: ON`** HUD pill whenever a supported Arduino Nano is attached over USB-C OTG (`< 5 ms` switch latency with persistent open handle) and automatically commands the laser **OFF** on app pause, lock, or exit.
  - Added DIY hardware guide, tested Arduino Nano sketch (`hardware/usb_laser_switch/laser_switch/laser_switch.ino`), and breadboard wiring diagram (`hardware/usb_laser_switch/nano_laser_breadboard_guide.png`).
- **Multi-View `960×720` Photometric Patch Alignment in 6-DoF Global BA (`offline_global_raco_ba.h`, `vio_loop_closure.h`, `vio_jni.cpp`)**:
  - Captures compact `15×15` bilinear-centered `960×720` grayscale patches around keypoints exclusively on `5 cm / 10°` keyframes (zero live NPU/VIO FPS impact, bounded `<= 36 MB` RAM cap via uniform non-anchor thinning past 400 KFs).
  - Runs inverse-compositional ZNCC Gauss-Newton alignment on a rotationally-invariant 37-px circular template between Pass 1 and Pass 2 using exact Pass-1 local `2×2` fronto-parallel affine warps + Brown–Conrady distortion Jacobians, strict 2D cornerness gating, and monotonic ZNCC acceptance checks — overcoming RaCo-C `384×288` detector quantization (`7.7×` lower reprojection RMS and `2.1×` tighter 3D surface depth error in host orbital BA benchmarks).
- **Strict Multi-View Pre-Scan 6-DoF BA Lock & Dynamic Spatial Bucketing (`offline_global_raco_ba.h`, `vio_jni.cpp`, `vio_loop_closure.h`, `persistent_vio_map.h`)**:
  - Added exact per-landmark triangulation parallax (`max_parallax_deg`) and reprojection RMS (`rms_reproj_px`) filtering (`obs >= 3`, `parallax >= 6.0°`, `rms <= 1.8 px`, strict no-fallback lock gate requiring `>= 20` verified anchors) so noisy 2-view / narrow-angle depth-tail points are excluded from the frozen 6-DoF Pre-Scan lock constellation.
  - Added dynamic spatial bucket sizing in `PersistentVioMap` for 3D-Scan-Box captures and parallax/reprojection-weighted landmark selection.
- **2-Angle FastSAM-S W8A16 Tap-to-Mask 3D Scan Box & 3D-Box Laser ROI (`fastsam_tflite.cpp`, `fastsam_selector.h`, `AutoBoxMasker`, `TwoViewAutoBox`, `FrameProcessor`, `MainActivity`, `OverlayView`)**:
  - Integrated Qualcomm AI Hub **FastSAM-S W8A16** on Hexagon HTP for direct tap-on-object 2-angle (Long 1/2 + Wide 2/2) 3D Scan Box creation with immediate View-2 placement/lock and a brief camera-move-dismissed silhouette confirmation flash (`700 ms` / `> 3°` or `> 1.5 cm`).
  - Wired the locked 3D Scan Box to both the RaCo-C tracking point gate (`Box XX%`, adjustable up to 95%) and the Wide laser ROI crop (cutting live laser processing from `~50–70 ms` to `~5–10 ms` while keeping 60 Hz tracking cool).
- **W8A16 LighterGlue HTP, Parallel PyrLK & PoseLib Optimizations (`lg_tflite.cpp`, `parallel_pyrlk.h`, `thirdparty/poselib`)**:
  - Switched LighterGlue to quantized W8A16 (`400` keypoints) on Hexagon HTP and optimized PyrLK optical flow and PoseLib robust estimators without accuracy loss.

### Removed
- Removed the experimental **2-World Splat World Lock** subsystem (`SplatWorldLock`, `SplatLockEngine`, `SplatLockVulkan`, `SfmAnchorMap`, `SplatLiveRefineQueue`, `ResplatLiveRefiner`, and Vulkan lock shaders) in favor of the unified Pre-Scan 6-DoF Global BA + Persistent VIO Map workflow.

### Fixed
- Resolved 32 audited bugs across SuperVINS VIO, marginalization, loop closure, FastSAM tap masking, laser ROI intrinsics lookup (`arK`), and `OverlayView` SAM mask preview lifecycle (ensuring masks never linger after 3D box placement).

## [1.5.10] - 2026-12-12

### Fixed
- **Restored `v1.5.0` Visual Loop-Closure & Global 6-DoF RaCo-C BA Stack (`vio_jni.cpp`, `vio_loop_closure.h`, `offline_global_raco_ba.h`, `LaserSweepLoopCloser`, `LaserOnlyExporter`, `MainActivity`)**:
  - Restored neural QNN Adreno GPU FP16 LighterGlue (`sp_loop_lightglue_match` / `sp_loop_lightglue_ready`) for live `VioLoopCloser` instead of `matchMnn64`, together with `v1.5.0`'s keyframe queue (`6`) and `PRIME` `nice +10` worker loop.
  - Restored `v1.5.0`'s Global 6-DoF RaCo-C + LighterGlue BA rotation prior (`odom_rot_base_rad = 0.008`, `odom_rot_rel = 0.04`, Huber `kPriorHuber = 2.5`) and removed the overly restrictive post-`v1.5.0` `sparse_kf_gap`, `pair_yaw`, `odom_twist_exceeded`, and `total_rot_exceeded` rejection gates.
  - Removed the 3-DoF XYZ fallback (`refineTranslationOnly3DoF` / `xyzDriftFallbackEnabled`) from `LaserSweepLoopCloser` and `LaserOnlyExporter`.
  - Kept all `v1.5.9` improvements intact: high-res Wide (`1920×1440` / `4080×3060`) capture & coarse warm-wood laser pre-filter, `PRIME` `vio-vis` / 4-core `BIG` `es-proc` + `es-laser-0..2` CPU pinning, post-capture viewfinder freeze + auto-resume, 512 MB export OOM fix, and board-free multi-angle `AutoLaserPlane` calibration.

## [1.5.9] - 2026-12-12

### Added
- **High-Resolution Wide Laser Capture (`1920×1440` & `4080×3060`) & Coarse-to-Fine Detector (`laser.rs`, `engine.rs`, `CameraController`, `FrameProcessor`, `FrameResult`, `VioRunner`, `vio_jni.cpp`, `AppSettings`)**:
  - Added zero-copy native direct-`ByteBuffer` Wide Y downsampling (`nativeDownsampleGrayBuffer`) with zero-copy `960×720` pass-through for VIO, cutting per-frame JVM heap copy traffic `18×` at 4K (`0.2–0.4 ms` at `1920×1440`).
  - Added a lossless 64-bucket `u64` criss-cross coarse chroma pre-filter with exact warm-wood/orange half-space rejection (`laser.rs`), resolution-scaled `halo_r` and Rayon-parallel multi-scale Steger Hessian refinement (`rad <= 12`), and resolution-scaled `tracked_roi` corridor tracking (`engine.rs`).
  - Capped viewfinder preview `<= 1920`, sized 12 MP Wide YUV Gralloc buffers (`wideYuvMaxImages = 4`) with clean 30 fps low-latency controls (`MFNR`/`MCTF`/`AutoHDR`/`VSR`/`NR`/`Edge` off), bumped default `FrameResult` capacity to `48K` floats, and added the **Laser STL Mesh Detail** setting (`laser_stl_voxel_mm`: `Auto` scales `0.4 mm @ 4K` / `0.5 mm @ 1920` / `0.8 mm @ 960`, plus `0.3–1.2 mm` presets).
- **Post-Capture Viewfinder Freeze & Auto-Resume (`MainActivity`)**:
  - Added `ViewfinderFreezeGate` to close Camera2 streams and freeze the last frame on the `TextureView` while post-capture background export runs (`finishLaserOnlyScan`, `finishScan`, `finishSplatScan`), freeing ISP/FrameProcessor CPU and Gralloc YUV buffers for Global BA and Screened Poisson meshing, then automatically reopening the live viewfinder once background processing completes (or on `New scan`).
- **Board-Free Multi-Angle `AutoLaserPlane` Calibration & Global BA Refinements (`VioSurfaceLaserCalibrator`, `VioLaserPlaneRefiner`, `AutoLaserPlane`, `offline_global_raco_ba.h`, `LaserSweepLoopCloser`)**:
  - Upgraded board-free `VioSurfaceLaserCalibrator` to fuse accumulated VIO landmarks into one full-desk world plane, stratify raw rays across 2D `(depth × 90° azimuth)` cells with multi-angle completion gating and loop-settle filtering (`LOOP_SETTLE_FRAMES = 8`), and polish `(n, d)` with analytical 3-DoF Huber Gauss-Newton.
  - Added guarded 3-DoF gyro-locked XYZ fallback alignment in `LaserSweepLoopCloser`, improved multi-view `VioLaserPlaneRefiner`, added host C++ Global BA regression tests (`offline_global_raco_ba_test.cpp`), and moved optional laser CNN refinement strictly to post-processing (live CNN disabled).

### Fixed
- **Heterogeneous 8-Core CPU Pinning (`vio_jni.cpp`, `VioRunner`, `FrameProcessor`, `NativeLib`, `laser.rs`)**:
  - Dedicated the `PRIME` core (`cpu7`) exclusively to `vio-vis` (`nice -8`) and moved `es-proc` (plus its 3 Rayon laser workers, named `es-laser-0..2`) and `vio-stereo` onto the 4-core `BIG` cluster (`cpu3..6`), eliminating 4-on-1 `PRIME` Rayon self-thrashing while keeping `vio-backend` (1-thread Fast Schur-LM), `vio-loop`, `vio-imu`, and camera drains on `LITTLE` (`cpu0..2`).
- **512 MB ART Heap OOM on Large High-Res Laser Exports (`LaserOnlyExporter`, `SplatExporter`)**:
  - Replaced boxed `ArrayList<Float>` / `ArrayList<Int>` and per-point `DoubleArray(3)` allocations with exact-size primitive `FloatArray` / `IntArray` buffers and zero-copy streaming `.splat` export (`SplatExporter.writeHeightColoredSplatMm`), cutting 2M-point export heap from `> 512 MB` down to `~52 MB` (verified on 2,089-frame / 1.80M-point `1920×1440` Fold5 scans).

## [1.5.0] - 2026-12-11

### Added
- **RaCo-C NPU Frontend, Anisotropic Covariance & 3-Pillar RaCo Integration (`raco_tflite.cpp`, `RaCoFrontend`, `RaCoCovarianceMath`, `raco_object_roi.h`, `NeuralFeatureBridge`)**:
  - Added Hexagon HTP W8A16 RaCo-C keypoint/covariance detection + `xfeat_desc` descriptors across live SuperVINS VIO, offline Splat SfM/BA (`features.cpp`, `sfm.cpp`, `ba.cpp` with eigen-clamped 2×2 Cholesky covariance whitening), and a **3D-Scan-Box RaCo Feature Quota** prioritizing tracks on the scanned object.
  - Added **Offline Global 6-DoF RaCo-C + LighterGlue Bundle Adjustment** (`offline_global_raco_ba.h`) with Sparse Schur-Complement LM, PoseLib 5-pt LO-RANSAC pair verification, anisotropic RaCo covariance, relative VIO odometry & gravity priors, 2-World fixed-anchor pinning, and full 6-DoF SE(3) quaternion SLERP trajectory polishing (`VioLoopTrajectoryPolisher`) across Laser-Only, Fusion, and Splat finish paths.
- **Fast Schur-Complement VIO Backend, Rolling-Shutter Stereo & IMU Trust Calibration (`fast_schur_lm.h`, `ImuTrustCalibration`, `imu_trust_autotune.h`, `RigCalibrationWriter`)**:
  - Replaced heavy live sliding-window Ceres solves with a dedicated custom **Fast Schur-Complement LM** solver featuring Triggs/Huber robust loss and LITTLE-core offloading.
  - Unified canonical `960×720` stereo intrinsics & PyrLK resolution, enabled per-row rolling-shutter compensation, added central-FOV Ultrawide feature cropping, exposed `STEREO_LK_LEVELS` and stereo epipolar tolerances in Settings, tightened laser-depth factors (`laser_depth_factor.h`), and added guided known-distance **IMU Trust Calibration**.
- **2-World Splat World Lock, Native PocketSplat Vulkan Viewer & ReSplat/DiffMVS (`splat_lock_engine.cpp`, `splat_lock_vulkan.cpp`, `android/pocketsplat`, `resplat`, `diffmvs.cpp`, `thirdparty/poselib`)**:
  - Added zero-stall **2-World Splat World Lock** with pose-guided 64-D XFeat Mutual-NN SfM anchor snapping, Vulkan Gaussian render-and-match, cross-world loop closure & drift recovery, and a Settings toggle for 2-World loop closure.
  - Replaced the legacy WebView (`aholo`) splat viewer with the native Vulkan **PocketSplat** renderer (`SplatViewerActivity`), integrated **PoseLib** LO-RANSAC, **DiffMVS** dense stereo, **ReSplat** Vulkan live refinement, and dome-guided lucky-frame Splat capture (`SplatDomeTracker`, `SplatLuckyFrameSelector`).
- **Auto Laser Plane Quality Diagnostics, Live Depth-Bin HUD & Post-Global-BA 3-DoF Self-Calibration (`AutoLaserPlane`, `VioSurfaceLaserCalibrator`, `VioLaserPlaneRefiner`, `OverlayView`, `LaserOnlyExporter`, `CalibrationActivity`)**:
  - Exposed live and persisted plane quality grading (`GOOD` / `FAIR` / `BAD`), baseline/yaw/roll geometry, tangent-plane Fisher uncertainties (`σYaw`, `σRoll`, `@30cm ±mm`), near/mid/far depth-third bias, vertical stripe span, weak-metric hints, and a 22-bin (`12–56 cm`) depth-coverage bar on the Refit HUD and Calibration Diagnostics screen.
  - Added orientation-balanced dual-phase multi-view voxel planarity **Post-Global-BA 3-DoF Laser Plane Self-Calibration** (`VioLaserPlaneRefiner.refinePostGlobalBa`).

### Fixed
- **VIO Tracking & Calibration Bugs**: Removed hidden double-scaled IMU acceleration weighting, resolved duplicate tracking/loop-closure conflicts, and fixed `VioSurfaceLaserCalibrator` live `zSpanMm` reporting (`Z90 − Z10`).
- **Stale Board Plane Guard (`LaserOnlyExporter`)**: Verified whether `laser_plane.json` was actually active (and matches recorded laser points within `1.5° / 3 mm`) so a stale `laser_plane.json` on disk no longer blocks auto-plane self-calibration; updated `hybrid.json` to record `files/auto_laser_plane.json` when auto-plane is active.

## [1.4.1] - 2026-12-08

### Fixed
- **Strict Stereo+IMU VIO Initialization & Clean Rollback (`estimator.cpp`, `estimator.h`, `vio_jni.cpp`, `VioRunner`)**:
  - Removed the silent monocular `initialStructure()` fallback when Stereo VIO is enabled so stereo initialization failures are surfaced explicitly instead of silently dropping to mono.
  - Fixed a `last_marginalization_info` leak whenever a trial Stereo+IMU `optimization()` failed its bias/velocity check (previously poisoning later init attempts and causing immediate post-init `big IMU acc bias` reboots); deferred attempts now delete the trial prior and restore full window poses, velocities, biases, extrinsics, `td`, depths, and pre-integrations cleanly.
  - Guarded against noisy short-baseline stereo PnP gyro-bias spikes (`|bg| >= 0.08 rad/s`) before cold-start optimization, expanded the one-time `INITIAL` Ceres budget (15 iterations / 80 ms), validated all window frames (`0..WINDOW_SIZE`), and exposed live `stereoObsCount` during init so `STEREO VIO FAILED` / `STEREO VIO INIT FAILED` banners clearly report low stereo matches or delayed convergence.
- **Splat-Only `Track VIO` Button & Tab Switching (`MainActivity`)**:
  - Kept the loaded SuperVINS/XFeat/LightGlue NPU session alive when switching between scan tabs (`Fusion`, `Laser Only`, `Splat Only`), reserving full teardown for Calibrate and Done (`shouldKeepVioStopped()`).
  - Added `vioStarting` UI state (`Starting VIO…` / `VIO starting…`, disabled against double-taps), fixed the potential retry recursion if VIO creation fails, and surfaced an explicit Toast on startup error.
- **Heterogeneous CPU Affinity Fallback (`cpu_topology.h`)**:
  - Added automatic `PRIME → BIG+PRIME` fallback when Android/vendor cpuset policies temporarily gate CPU 7 (`EINVAL`), keeping `vio-vis` and `vio-stereo` off LITTLE cores.

## [1.4.0] - 2026-12-08

### Added
- **Native On-Device Screened Poisson Surface Reconstruction & Density Trimming (`libpoisson_jni.so`, `poisson_mesher.h`, `NativePoissonMesher`)**:
  - Replaced TSDF Dual Contouring across all four cloud-to-STL exporters (`PointCloudToMeshConverter`, `LaserOnlyExporter`, `LaserMvsFusion.fuse`, `LaserMvsFusion.meshFromCloudPly`) with vendored MIT-licensed Kazhdan `PoissonRecon` v18.76 (`SANITIZED_PR` ARM64-safe atomics & Clang fix) and Kazhdan `SurfaceTrimmer` edge-splitting density trimming, keeping `NativeLiveTsdf` intact for real-time live mesh streaming.
  - Added multi-threaded strided PCA normal estimation with multi-pass edge-preserving bilateral normal smoothing, `Degree 1 (Linear)` / `Degree 2 (Quadratic)` B-spline solvers, `Neumann` / `Dirichlet` boundary conditions, hole-fill & floating-island cleanup, and automatic multi-stage extraction fallback.
  - Expanded both the **Convert to STL** dialog (`SplatLibraryActivity`) and **Pipeline Settings** (`PipelineActivity`, `PipelineSettings`) with full live controls: Octree Depth (`5–12`), Density Trim (`0.00–1.00`), Samples/Node (`1–40`), Point Weight (`0–16`), Boundary (`Neumann` / `Dirichlet`), B-Spline Degree (`1` / `2`), Bounding Scale (`1.05–2.00`), Hole-Fill Ratio (`0–5%`), Island Area Ratio (`0–10%`), Normal Radius (`0.5–3.0×`), Bilateral Smooth Passes (`0–5`), Floater Removal toggle, and one-tap **Reset**.
- **SuperVINS 400-Keypoint LightGlue, 4-Thread Ceres & 3-Cluster CPU Pinning (`cpu_topology.h`, `supervins_frontend.cpp`, `estimator.cpp`, `marginalization_factor.cpp`, `vio_jni.cpp`, `FrameProcessor`)**:
  - Upgraded SuperVINS frontend to 400-keypoint LightGlue tracking with a 4-thread Ceres + marginalization backend (`4T`), boosting tracked feature age and stereo observations ~3× while cutting raw VIO drift.
  - Added dynamic heterogeneous CPU topology pinning: `PRIME` core dedicated to `es-proc` (laser tracking), `vio-vis`, and `vio-stereo` (1T OpenCV); `BIG` cluster dedicated to 4T Ceres/marginalization `vio-backend`; `LITTLE` cluster dedicated to background 3T XNNPACK `LoopMatcher` and `nice=+10` `VioLoopCloser`.
- **Fusion Capture & Splat Pipeline Parity (`Parallax`, `Cross3dgsUndistort`, `EasyScanImport`, `SplatCaptureSession`, `CameraController`)**:
  - End-to-end per-frame `FocusIntrinsicsModel` `K(D)` propagated into Parallax C++ SfM, bundle adjustment, dense MVS, and `Cross3dgsUndistort`.
  - Two-pass Fusion `"laser_frames"` Sim(3) z-buffered depth seeding in `dense.cpp`, motion-blur sharpness gate on HD auto-capture, loop-closure & laser CNN summary reporting on Fusion completion, and `EasyScanImport` forwarding of loop/CNN reports and focus curves.

### Fixed
- **Fusion & Splat Capture Reliability**: Eliminated Ultrawide frame dropouts during `setStills()`, reset `highFpsRefused` cleanly across sessions, stopped VIO cleanly after finished Fusion scans, prevented `Fuse Only` from loading stale `splat.ply`, replaced root-dependent masking with root-free GrabCut masking, aligned STL export and `SplatViewer` 90° Z-up orientation, and brought Splat/Fusion settings dialogs into parity.

## [1.3.0] - 2026-12-07

### Added
- **Universal VIO Virtual-Anchor Loop Closure & Adaptive DCS Pose-Graph Solver (`vio_loop_closure.h`, `VioLoopTrajectoryPolisher`)**:
  - Dense 5 cm XFeat + LighterGlue virtual-anchor loop closure across Laser-Only, Fusion, and Splat modes with bidirectional 6-DoF PnP, epipolar verification boost, and retroactive full-session trajectory polishing.
  - Time- and distance-aware calibrated-IMU yaw/position drift gates so slow tabletop scans close reliably while blocking short-duration ultrawide PnP yaw hallucinations.
  - Tight graph-confirmation (`16 mm / 0.85°`) and trial-solve consensus guards (`8.5 mm / 1.0°`) paired with an **Adaptive Empirical-Bayes + Dynamic Covariance Scaling (DCS)** 4-DoF pose-graph solver (`2.5 mm` base, automatically adapting `2.0–4.8 mm` per scan).
- **SuperVINS ZUPT Anti-Snap & Guided ChArUco ZUPT Auto-Tune (`zupt_factor.h`, `zupt_autotune.h`, `ZuptCalibration`)**:
  - Visual-flow-gated Zero-Velocity Update (ZUPT) Ceres factor in SuperVINS cutting slow-speed trajectory snaps dramatically without introducing odometry deadbands.
  - Interactive 2-step Staging → Guided 40 s ChArUco ZUPT Auto-Tune with 3 s countdown, `"→ Next"` move lookahead cues, live color-coded optical speed coach (`cm/s`), 4-thread parallel Ceres replay solver, and clean post-solve VIO handoff.
- **On-Device Live Laser CNN Stripe Segmenter (`laser_stripe_seg.tflite`, `LaserCnnNpu`, `LiveLaserCnnFilter`)**:
  - Embedded 660 KB TFLite/NPU laser stripe segmentation model with post-processing and live stripe filtering.
- **Full Rig Calibration, Focus Intrinsics, Live TSDF / Rough Mesh & Dome Coverage**:
  - Native rig calibration solver (`rig_calib_jni.cpp`, `FullRigCalibController`, `VioSurfaceLaserCalibrator`, `RigCalibrationWriter`), per-focus-distance intrinsics model (`FocusIntrinsicsModel`), live TSDF/MVS rough mesh preview (`RoughMeshBuilder`, `live_tsdf.h`, `live_mvs.h`), laser AF spot tracking (`LaserAfSpotTracker`), and dome coverage HUD (`DomeCoverageTracker`).
- **EG-Splat Evidence Optimizer & SplatProto Upgrades (`EgSplatEvidenceOptimizer`, `LaserMvsFusion`, `NpuMasker`)**:
  - Evidence-guided Gaussian Splatting configuration (`setEgSplatConfig`, `setTrainingSchedule` via `splatproto-payload-v3`), improved Laser-MVS fusion, and enhanced NPU masking.

## [1.2.3] - 2026-12-03

### Added
- **Timestamp-Exact `LENS_FOCUS_DISTANCE` Matching (`FocusHistory`)**: Matches each frame's `SENSOR_TIMESTAMP` to its exact physical Wide `TotalCaptureResult` focus distance (with interpolation and bounded 1-frame extrapolation), eliminating 1-frame focus lag and forward/reverse Focus Sweep seams.
- **Dynamic On-the-Fly Optical DOF Sharpness Gate**: Automatically computes each lens's physical thin-lens DOF (`f`, aperture `N`, sensor width, analysis resolution) and adapts live to VIO hand speed, sweep-speed frame-to-frame overlap, and detected depth span, with live `±<dof>D` HUD readout.

### Fixed
- **Physical Stereo Viewfinder Switching**: Pinned the stereo preview `OutputConfiguration` to the selected primary physical camera (`setPhysicalCameraId(rig.widePhysicalId)`, with automatic fallback if a HAL refuses physical preview) so switching stereo pairs (e.g. `Logical 20: Tele 52 + Ultrawide 58`) switches both the viewfinder and analysis stream to the chosen physical lens.

## [1.2.2] - 2026-12-02

### Added
- **Stereo Camera Pair Selector (`Settings → Stereo Rig → Stereo camera pair`)**: Enumerates every valid physical camera pair across all back-facing `LOGICAL_MULTI_CAMERA` sensors on the device (with `Auto` picking the best Wide + Ultrawide pair), allows pairing even when a vendor HAL omits factory `LENS_POSE_*` extrinsics (using Kalibr `stereo_extrinsics.json`), and cleanly restarts SuperVINS VIO when switching pairs.
- **Clearer Back Camera Selector (`Settings → Camera → Back camera`)**: Labels every back camera dynamically with its lens role (`Ultrawide`, `Wide`, `Tele`, `Super-Tele`, `(multi)`), focal length in mm, and native resolution.

## [1.2.1] - 2026-12-02

### Added
- **Stereo VIO Toggle Inside 3D Scan Box (`Pause Wide stereo VIO inside 3D box`)**: Added a persisted toggle in both the **Band / Focus dialog** and **Settings → Stereo Rig** so you can choose between pausing Wide (`cam1`) while the laser is inside the 3D Scan Box (`UW-VIO (in box)`, default) or keeping full **Stereo-UW-VIO (`UW + Wide`)** active continuously while laser-focusing.

## [1.2.0] - 2026-12-02

### Added
- **Wide + Ultrawide Stereo Rig & Stereo SuperVINS**:
  - Simultaneous logical multi-camera Wide + Ultrawide pipeline with paired Stereo+IMU SuperVINS, one-tap stereo Kalibr calibration loader, and Ultrawide digital-crop intrinsics handling.
  - **Automatic Wide VIO pause inside the 3D Scan Box**: seamlessly drops to fixed-focus mono Ultrawide + IMU (`UW-VIO (in box)`) whenever the laser hits inside the active 3D Scan Box and switches back to full `Stereo-UW-VIO` on the next frame (~33 ms) outside the box with zero reset — preventing focus-breathing VIO drift while scanning.
- **Calibration-Free Native Stereo Laser & Online AutoLaserPlane**:
  - Native C++ JNI epipolar Wide + Ultrawide stereo laser triangulator with rolling-shutter laser un-skew, saturated-core luma centroid, and 1D stripe median / ridge filtering.
  - Calibration-free online `AutoLaserPlane` RANSAC + VIO-orbit self-calibration (`VioLaserPlaneRefiner`) supporting inward-angled mounts and wide orbits, automatically frozen during active recording.
- **3D AR Scan Box, 2-Angle NPU Auto Box & Interactive XYZ Gizmo**:
  - World-space 3D wireframe AR Scan Box with strict 3D AABB background-wall crop, pinch resize, Near/Far depth nudge, instant pre-VIO tap-to-lock with automatic 3D promotion, and a **Lock / Unlock** toggle.
  - **2-Angle NPU Auto Box (Long + Wide)**: builds a tight yaw-aligned 3D bounding box directly from two masked views using Qualcomm Hexagon HTP `u2net.bin` (with GrabCut fallback) and 8-corner perspective refinement.
  - **Draggable external X / Y / Z gizmo dots**: drag any colored axis dot to shift the 3D box along that local axis, or hold still for 3 seconds to resize that axis interactively.
- **Live Laser AF, Laser-Coupled Multi-Depth Focus Sweep & `AF: Box` Switch**:
  - Full 30 Hz **Live Laser AF** with thin-lens focus-breathing compensation so multi-depth slices stay aligned.
  - **Laser-Coupled Multi-Depth Focus Sweep** with adjustable Near / Far / Speed sliders and an optical DOF sharpness gate (stays idle without laser and holds steady single-depth AF on flat surfaces).
  - One-tap **`AF: Box` / `AF: Laser`** switch on the floating Scan Box bar (and in the Band dialog) to focus strictly on the 3D Scan Box center instead of the laser.
- **Hybrid 12 mm ArUco Tags, Unified Fusion & 3D Crop Box**:
  - 12 mm `DICT_4X4_50` ArUco constellation tracker with printable A4 sticker sheet PDF, synchronous live tag anchoring, and SE(3) VIO + Tags hybrid tracking.
  - Unified 1-button Fusion pipeline (HD Wide stills + 30 Hz laser + loop-closed incremental SfM + Cross3DGS + TSDF STL) and interactive 3D bounding-box crop editor for `.splat` and `.ply` files.

### Fixed
- **Memory & Throughput**: Pooled `NativeTsdfVolume` blocks into 256-block slabs to prevent Scudo VMA exhaustion, pooled YUV buffers, removed the 1200-frame / laser-point cutoffs, and unlocked uncapped 30 FPS capture.
- **Tracking & Laser Reliability**: Fixed uninitialized `last_P`/`last_R` VIO jump, eliminated 14 Hz `LASER_CAM` flicker on Ultrawide lag, rejected printed red ink and impossible diagonal planes, and guarded `lateinit liveMesh` during `onCreate`.

## [1.1.0] - 2026-11-28

### Added
- **One-tap PC Dataset Export (COLMAP + Photos)**:
  - **Splat Pipeline (`Export PC (COLMAP)` / `Export PC`)**: Packages any scan into a standard COLMAP `.zip` (`easyscanner-<scan>-colmap.zip` or `easyscanner-<scan>-photos.zip`) saved to `Download/EasyScanner/` with Android Share sheet support. Includes `images/*.jpg`, U2Net `masks/*.png`, both text and exact-distortion binary `sparse/0/{cameras,images,points3D}.{txt,bin}`, `dense.ply`, `sparse.ply`, laser/mesh exports, `scan.json`, and a quick-start `README.txt` for Postshot, LichtFeld Studio, Brush, gsplat, Nerfstudio, COLMAP, RealityCapture, CloudCompare, MeshLab, and Blender.
  - **High-Res Splat Capture (`Export to PC`)**: Copies captured `splat_photos/*.jpg` and `splat_session.json` directly into `Download/EasyScanner/<session>/` for immediate USB transfer to PC splat/photogrammetry software.

### Fixed
- **Board selection & mismatch warning in Laser calibration**: Shows the configured ChArUco board, live corner count (or a `⚠ N markers seen, 0 corners — tap Change board` warning when the board preset does not match your printed sheet), and adds a one-tap **Change board** button directly on the Focus and Laser calibration steps.

## [1.0.0] - 2026-11-28

First standalone release of the extended EasyScanner Android app (forked from
[RawMechatronicsOrg/EasyScanner](https://github.com/RawMechatronicsOrg/EasyScanner) `v0.3.1`).

### Added
- **Four on-device capture workflows**:
  - **Laser Only**: Fast pure-laser ChArUco scan with direct Z-up `.ply` + Dual Contouring `.stl` export.
  - **Fusion Capture**: Synchronized laser stripe + posed keyframes + SuperVINS VIO, followed by bundle adjustment, dense MVS, laser-plane metric scaling, and fused native C++ TSDF `.stl` export.
  - **High-Res Splat Capture**: Dedicated laser-off capture mode with resolution picker and no laser focus-range gate, feeding Parallax SfM, U2Net NPU object masking, and **Cross3DGS Vulkan** on-device 3D Gaussian Splatting training.
  - **Live Mesh (Board-Free)**: Real-time SuperVINS VIO + Depth Anything 3 (DA3) NPU depth + Marching Cubes / Dual Contouring TSDF meshing without a printed ChArUco board.
- **SuperVINS VIO + NPU Feature Tracking + Loop Closure**:
  - Embedded SuperVINS / VINS-Fusion C++ backend (`libsupervins_jni.so`), XFeat + LighterGlue NPU TFLite delegate (`QNN HTP`), DBoW3 loop closure & pose-graph drift correction, and multi-SoC Snapdragon HTP runtime (`v68`, `v69`, `v73`, `v75`, `v79`, `v81`).
  - Calibration profile import from standalone [tomppi/imucalib](https://github.com/tomppi/imucalib).
- **Scans & Splats Library, Aholo Viewer & On-Device STL Conversion**:
  - Offline **Aholo WebGL2** 3D Gaussian Splat & PLY viewer (`SplatViewerActivity`) plus native OpenGL `CloudView` (`LaserCloudViewerActivity`).
  - One-tap **Make STL** converter (`PointCloudToMeshConverter`) turning `.ply` / `.splat` point clouds and 3DGS splats (using companion dense MVS surfaces or tangent-disk surfel sampling + PCA normals + Dual Contouring) into printable binary `.stl` meshes with Coarse / Medium / Fine presets and floater filtering.
  - Direct **Save & Share STL / PLY** to `Download/EasyScanner/` via `MediaStore.Downloads` + Android Share sheet.
- **Camera & UX Improvements**:
  - Automatic laser focus-range pause/resume with live distance indicator.
  - Samsung Camera2 manual exposure vendor controls (`SamsungCameraVendor`) for clean laser-stripe isolation.
  - Reproducible GitHub Actions CI build with pinned SHA-256 native dependency payloads (`easyscan-deps-v1`, `splatproto-payload-v2`).
