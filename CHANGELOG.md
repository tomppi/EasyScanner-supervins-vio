# Changelog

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
