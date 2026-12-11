# Third-Party Notices

EasyScanner (standalone Android release `tomppi/EasyScanner`) combines upstream EasyScanner with
on-device visual-inertial odometry, NPU depth estimation, photogrammetry, Vulkan 3D Gaussian
Splatting, and WebGL2 splat viewing. Because the combined application links and distributes
`AGPL-3.0-only` / `AGPL-3.0-or-later` and `GPL-3.0` components alongside Apache-2.0 and permissive
libraries, the combined application is distributed under the **GNU Affero General Public License
v3.0 (`AGPL-3.0-only`)** (see [LICENSE](LICENSE)), while retaining every upstream license notice
and Apache-2.0 §4(b) modification record below.

## Upstream EasyScanner

- **Project**: `RawMechatronicsOrg/EasyScanner` — https://github.com/RawMechatronicsOrg/EasyScanner
- **Base version**: `v0.3.1` (`32323edf`)
- **License**: Apache License 2.0, Copyright (c) 2026 EasyScanner contributors — full upstream text
  preserved at [LICENSE-Apache-2.0](LICENSE-Apache-2.0) and `android/easyscanapp/LICENSE.txt`.
- **Hardware & board assets**: `cad/` (`CERN-OHL-S-2.0`), `cad/phone-clamp/` and `docs/images/`
  (`CC BY-NC-SA 4.0`), `charuco/` (`Apache-2.0`) remain under their original licenses.
- **Notice of modifications (Apache-2.0 §4(b))**: This fork (`tomppi/EasyScanner`) restructures the
  Android project into `:app`, `:easyscanapp`, and `:splatproto` and adds SuperVINS visual-inertial
  odometry, XFeat/SuperPoint + LighterGlue NPU feature tracking, DBoW3 loop closure and pose-graph
  drift correction, Depth Anything 3 (DA3) NPU monocular depth, live TSDF Marching Cubes / Dual
  Contouring meshing (`liblivemesh_jni.so`), separated Splat / Laser-Only / Fusion / Live Mesh
  capture modes, capture resolution picker, automatic focus-range pause/resume, Samsung Camera2
  manual exposure vendor controls, Parallax SfM + Dense MVS, U2Net NPU object masking, Cross3DGS
  Vulkan 3D Gaussian Splatting training, Aholo WebGL2 splat viewing, on-device point-cloud/splat to
  binary STL meshing, and calibration import from standalone
  [tomppi/imucalib](https://github.com/tomppi/imucalib).

## Cross3DGS (Vulkan 3D Gaussian Splatting trainer)

- **Project**: `unclearness/cross3dgs` — https://github.com/unclearness/cross3dgs
- **Pinned source commit**: `d69f79e` (Hiroyuki Sato & Yusuke Takimoto, WACV 2027)
- **License**: GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)
- **Artifact**: `lib/arm64-v8a/libcross3dgs_android.so` (distributed in release asset
  `splatproto-payload-v2`, staged by `scripts/fetch-splatproto-payload-android.sh`). License text
  ships in `assets/masker/LICENSES/LICENSE-Cross3DGS-AGPL-3.0.txt`.

## Parallax (SfM & Dense MVS reconstruction core)

- **Project**: `Foadsf/parallax` — https://github.com/Foadsf/parallax
- **Pinned source commit**: `a1bc267fd621ee18227343b103df279acff271ce`
- **License**: GNU General Public License v3.0 or later (`GPL-3.0-or-later`)
- **Artifact**: Vendored C++ core in `android/splatproto/src/main/cpp/parallax/`, built into
  `libparallaxcore.so` with modifications in `sfm.cpp`, `dense.cpp`, and `internal.hpp` for VIO
  pose seeding and dense oriented MVS output. Combined under AGPLv3 §13 while retaining GPLv3 terms.

## SuperVINS / VINS-Fusion (Visual-Inertial Odometry)

- **Projects**: `HKUST-Aerial-Robotics/VINS-Fusion` and `luohongk/SuperVINS`
- **License**: GNU General Public License v3.0 (`GPL-3.0`)
- **Copyright**: Aerial Robotics Group, HKUST, and SuperVINS contributors
- **Artifact**: Vendored source under `android/easyscanapp/src/main/cpp/supervins/`, built into
  `libsupervins_jni.so`. Combined under AGPLv3 §13 while retaining GPL-3.0 headers.

## DBoW3 (Loop-Closure Bag-of-Words)

- **Project**: `rmsalinas/DBow3` (based on DBoW2 by Dorian Galvez-Lopez)
- **License**: BSD-style — Copyright (c) 2016 Rafael Muñoz-Salinas; Copyright (c) 2011 Dorian
  Galvez-Lopez (`android/easyscanapp/src/main/cpp/dbow3/LICENSE.txt`).

## PocketSplat (Native Android Vulkan 1.3 Gaussian Splat Viewer)

- **Project**: `Artemarius/pocketsplat` — https://github.com/Artemarius/pocketsplat
- **License**: MIT License, Copyright (c) 2026 Artem Shamsuarov — full upstream text preserved at
  `android/pocketsplat/upstream/LICENSE` and transitive dependency notices at
  `android/pocketsplat/upstream/THIRD_PARTY.md` (`glm` MIT, `nianticlabs/spz` MIT, `volk` MIT,
  `VulkanMemoryAllocator` MIT, `vk-bootstrap` MIT, `Vulkan-Headers` Apache-2.0/MIT, `zstd` BSD-3,
  `zlib` zlib).
- **Artifact**: Vendored into `:pocketsplat` (`libpocketsplat.so`) with modifications for Android
  `minSdk 29` `dlsym` thermal/frame-rate loading, native 32-byte `.splat` loading, background color
  and quality controls, and robust AABB export for the EasyScanner 3D crop editor.

## Depth Anything 3 (DA3 Monocular Depth)

- **Project**: `ByteDance-Seed/Depth-Anything-3` — https://github.com/ByteDance-Seed/Depth-Anything-3
- **License**: Apache License 2.0 (`Apache-2.0`)
- **Artifact**: `assets/masker/models/da3_depth_fp16.bin` (QAIRT HTP FP16 context binary) and
  `assets/masker/bin/da3-worker` in release asset `splatproto-payload-v2`.

## DiffMVS / CasDiffMVS (Confidence-Aware Diffusion Multi-View Stereo)

- **Project**: `cvg/diffmvs` — https://github.com/cvg/diffmvs
- **Authors**: Fangjinhua Wang, Qingshan Xu, Yew-Soon Ong, Marc Pollefeys (ETH Zurich CVG,
  IEEE TPAMI 2025, `arXiv:2509.15220`)
- **License**: Apache License 2.0 (`Apache-2.0`)
- **Artifact**: Pretrained `CasDiffMVS_MVG` weights exported to 6 NHWC TFLite sub-models under
  `android/splatproto/src/main/assets/diffmvs/`, executed on-device in
  `android/splatproto/src/main/cpp/parallax/core/diffmvs.cpp` via TFLite + Qualcomm QNN HTP.

## PoseLib (Minimal Geometric Solvers & LO-RANSAC)

- **Project**: `PoseLib/PoseLib` — https://github.com/PoseLib/PoseLib
- **Pinned release**: `v2.0.5` (Viktor Larsson and contributors, ETH Zurich CVG)
- **License**: BSD 3-Clause License (`BSD-3-Clause`, full text at
  `android/splatproto/src/main/cpp/thirdparty/poselib/LICENSE`)
- **Artifact**: Vendored C++ library compiled statically into `libparallaxcore.so` (Parallax SfM)
  and `libsupervins_jni.so` (SuperVINS VIO + 360° laser loop closure) for calibrated two-view
  relative pose, homography, and PnP LO-RANSAC + Cauchy non-linear refinement.

## U2Net-Segmentation (Object Masking)

- **Original project**: `xuebinqin/U-2-Net` (`Apache-2.0`)
- **Packaging**: Qualcomm AI Hub Models v0.66.0 `u2net_segmentation` (`BSD-3-Clause`, Copyright
  2025 Qualcomm Technologies, Inc.)
- **Artifact**: `assets/masker/models/u2net.bin` in release asset `splatproto-payload-v2`.

## XFeat, LighterGlue, RaCo, and SuperPoint (Feature Extraction & Matching)

- **RaCo (Ranking and Covariance for Practical Learned Keypoints)**: `cvg/RaCo` — https://github.com/cvg/RaCo
  (Abhiram Shenoi, Philipp Lindenberger, Paul-Edouard Sarlin, Marc Pollefeys, ETH Zurich CVG, 3DV 2026),
  Apache License 2.0 (`Apache-2.0`). Pretrained `raco.pth` exported to NHWC TFLite variants
  (`android/easyscanapp/src/main/assets/raco.tflite`, `raco_fast.tflite`, `raco_ranker.tflite`)
  and executed on-device via TFLite + Qualcomm QNN HTP in `android/easyscanapp/src/main/cpp/raco_tflite.cpp`.
- **XFeat & LighterGlue**: `verlab/accelerated_features` — Apache License 2.0, Copyright VeRLab
  (Universidade Federal de Minas Gerais) and contributors (`xfeat.tflite`, `lighterglue.tflite`).
- **SuperPoint**: pre-converted TFLite / QNN context assets (`superpoint.tflite`,
  `superpoint_matmul.tflite`, `sp_context.bin`).

## Qualcomm AI Runtime (QAIRT / QNN)

- **Runtime**: Qualcomm AI Runtime SDK (`libQnnHtp.so`, `libQnnHtpPrepare.so`,
  `libQnnHtpNetRunExtensions.so`, `libQnnSystem.so`, `libQnnTFLiteDelegate.so`, `libQnnGpu.so`,
  `qnn-net-run`, and multi-SoC Snapdragon HTP stubs/skeletons `V68`, `V69`, `V73`, `V75`, `V79`,
  `V81`).
- **License**: Qualcomm AI Stack License (object-code redistribution as part of an application only;
  license and QTI notices ship in `assets/masker/LICENSES/`). Copyright Qualcomm Technologies, Inc.

## Ceres Solver, Eigen, OpenCV, and AndroidX

- **Ceres Solver 2.0.0** — BSD-3-Clause, Copyright Google Inc. (`easyscan-deps-v1`).
- **Eigen 3.3.7** — Mozilla Public License 2.0 (`MPL-2.0`), Copyright Eigen contributors
  (`easyscan-deps-v1`).
- **OpenCV 4.14.0** — Apache License 2.0 (`org.opencv:opencv:4.14.0` + `libopencv_vio4.so`).
- **Google ARCore SDK (`com.google.ar:core:1.49.0`)** — Apache License 2.0.
- **AndroidX (Core, AppCompat, Compose, CameraX, WebKit, Lifecycle, Preference)** — Apache License 2.0.
- **Rust crates** (`easyscanner-core` in `android/core/Cargo.lock`) — MIT / Apache-2.0.
