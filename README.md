# EasyScanner

An all-in-one, **100% on-device Android 3D scanner** combining **board-free handheld laser-line
scanning**, **SuperVINS Stereo-VIO** (RaCo-C NPU frontend + Fast Schur-LM backend + 6-DoF Global
RaCo-C Bundle Adjustment with `960×720` multi-view photometric patch refinement), **Pre-Scan 6-DoF
BA Anchor Lock**, **2-Angle FastSAM-S 3D Scan Box**, multi-view photogrammetry (**Parallax SfM
+ PoseLib + DiffMVS**), **Cross3DGS Vulkan 3D Gaussian Splatting**, native **PocketSplat
Vulkan** viewing, **USB-OTG Arduino Nano laser switching**, and direct **Screened Poisson binary STL / PLY export**.

Forked from [RawMechatronicsOrg/EasyScanner](https://github.com/RawMechatronicsOrg/EasyScanner)
(`v0.3.1`) and expanded with the full standalone scanning, NPU depth, and Gaussian Splatting stack
originally developed alongside [TrioSlicer](https://github.com/tomppi/trioslicer).

## Current Scan Quality (`v1.5.0` Showcase)

![EasyScanner v1.5.0 board-free handheld laser + 6-DoF RaCo-C Global BA scan](docs/images/scan_showcase_v150.png)

**100% on-device, board-free handheld laser scan** captured on a Samsung Galaxy Z Fold5 (`v1.5.0`,
session `20261211-211846`) with **no printed ChArUco board** — using a board-free VIO-surface
`AutoLaserPlane` calibration, 60 Hz Wide + Ultrawide Stereo-VIO with RaCo-C NPU features, offline
**6-DoF Global RaCo-C + LighterGlue Bundle Adjustment**, and **QNN-GPU FP16 laser CNN** stripe
cleanup:

| Metric | Measured (`20261211-211846`) | Ground Truth / Notes |
|---|---:|---|
| **Target Object** | `38.1 × 37.9 mm` (base) / `38.9 × 38.7 mm` (full) | `36.0 × 36.0 × 79.0 mm` open-lid cardboard box |
| **Box Height** | **`79.1 mm`** (`p95`) | `79.0 mm` rim (+ splayed open lid flaps resolved above) |
| **Box Wall Crispness (MAD)** | **`0.59 mm`** base · **`0.66 mm`** mid · **`0.78 mm`** full | Sub-millimeter across all 4 walls, zero loop seam |
| **Tabletop / Backdrop Wall MAD** | **`1.26 mm`** floor · **`1.52 mm`** backdrop | Single crisp plane across full 360° freehand orbit |
| **Point Cloud & Orbit** | **`1,275,303` points** (`3,248` sweeps, `82.7 s`, `3.51 m`) | `0` trajectory jumps `> 10 mm` (`0.85 mm` median step) |
| **6-DoF Global RaCo-C BA** | **`3.94 → 1.00 px`** RMS (`88.3 ms` BA, `3.52 s` total) | `257 / 306` (`84%`) verified pairs, **`0.9978`** scale ratio |
| **Board-Free `AutoLaserPlane`** | `B = 75.6 mm` · `Yaw = +8.10°` · `Roll = -1.72°` | `< 0.1°` roll & `~0.2°` yaw accuracy without a board |

## Features

- **Board-Free & ChArUco Laser-Only Scan** — Freehand 360° handheld laser line scanning powered by
  **SuperVINS Stereo-VIO** (RaCo-C NPU + Fast Schur-LM), board-free VIO-surface `AutoLaserPlane`
  with live quality grading & depth-bin HUD, offline **6-DoF Global RaCo-C + LighterGlue BA**,
  post-BA 3-DoF laser plane self-calibration, on-device QNN laser CNN stripe cleanup, and direct
  Z-up `.ply` + Screened Poisson binary `.stl` export.
- **Fusion Scan (Laser + Dense MVS / Splat)** — Two-pass capture combining laser-free HD photos and
  60 Hz laser sweeps, then running RaCo-C + PoseLib **Parallax SfM/BA**, optional U2Net NPU masking,
  laser-plane metric scale locking, and **Screened Poisson** meshing into a metric `.stl`.
- **High-Res 3D Gaussian Splatting** — Dome-guided lucky-frame orbital capture assisted by
  **SuperVINS VIO**, **Cross3DGS** Vulkan splat training, and **DiffMVS** dense stereo.
- **2-Angle FastSAM-S 3D Scan Box & Pre-Scan 6-DoF BA Lock** — Tap the target object from two
  angles using Hexagon HTP **FastSAM-S W8A16** to lock a world-fixed 3D Scan Box, gate VIO &
  laser processing onto the object, and freeze a strict multi-view `960×720`-refined 6-DoF BA
  anchor constellation before sweeping.
- **USB-OTG Software Laser Switch** — Plug a flashed Arduino Nano (`CH340`/`FTDI`/`CP210x`/`CDC`)
  into the phone's USB-C port to toggle your 5 V line laser from the HUD (`LASER: ON/OFF`) with
  automatic shut-off on app pause/exit; full DIY sketch and breadboard diagram in
  [`hardware/usb_laser_switch/`](hardware/usb_laser_switch/README.md).
- **Board-Free Live Mesh** — SuperVINS visual-inertial odometry fused with **Depth Anything 3 (DA3)**
  NPU depth into a live TSDF mesh — no printed ChArUco board required.
- **Scans & Splats Library + Native Vulkan 3D Viewers** — Browse all trained splats, laser clouds,
  live meshes, and sessions; inspect in the native Vulkan **PocketSplat** viewer or OpenGL
  **CloudView**; convert any `.ply` or `.splat` to a printable binary `.stl` on-device via native
  **Screened Poisson** (`PoissonRecon` + `SurfaceTrimmer`); and **Save & Share** directly to
  `Download/EasyScanner/`.
- **PC Photogrammetry & Splat Export** — Export raw high-res Splat photo sessions directly to
  `Download/EasyScanner/<session>/`, or tap **Export PC (COLMAP)** in the Splat Pipeline to write a
  ready-to-import COLMAP `.zip` (`images/`, U2Net `masks/`, `sparse/0/` in both `.txt` and exact
  `.bin`, `dense.ply`, `exports/*.ply`, and `scan.json`) for **Postshot**, **LichtFeld Studio**,
  **Brush**, **gsplat**, **Nerfstudio**, **COLMAP**, **RealityCapture**, **CloudCompare**, and
  **Blender**.
- **Camera-IMU Calibration Support** — Import device VIO calibration profiles generated by
  [tomppi/imucalib](https://github.com/tomppi/imucalib).
- **Hardware Kit & Printable ChArUco Boards** — Includes the original CadQuery / STEP / STL laser
  mount & phone clamp designs in [`cad/`](cad/README.md) and true-scale printable A4–A0 ChArUco
  PDFs in [`charuco/boards/`](charuco/boards).

## Install

Download the latest `EasyScanner-<version>.apk` from
[GitHub Releases](https://github.com/tomppi/EasyScanner/releases) and install on an **arm64-v8a**
Android 10+ (API 29+) device.

> **Snapdragon NPU acceleration**: QAIRT Hexagon HTP skeletons for `v68`, `v69`, `v73`, `v75`,
> `v79`, and `v81` are bundled for accelerated XFeat/LighterGlue, U2Net masking, and Depth Anything 3
> depth inference. Non-Snapdragon arm64 devices can still run laser scanning, CPU/GPU paths, and
> Vulkan Cross3DGS training.

## Required Hardware (for Laser Scanning)

![How a scan works: the phone looks down at the ChArUco board, the laser draws a line across the board and the object](docs/images/scan_schematic.jpg)

| Side | From above | From below |
|---|---|---|
| ![Side view of the scanner](docs/images/assembly_side.jpg) | ![The scanner from above](docs/images/assembly_top.jpg) | ![The scanner from below](docs/images/assembly_under.jpg) |

For laser-line and Fusion scanning:
- An Android 10+ (API 29+) `arm64-v8a` phone.
- A Ø12 mm line laser module (red or green, rod or Powell lens) — optionally switched & powered from
  the phone's USB-C port via the DIY Arduino Nano switch in
  [`hardware/usb_laser_switch/`](hardware/usb_laser_switch/README.md).
- A 16 × 13 × 1.5 mm aluminium U profile (~120 mm) and an M5 × 25 SHCS + M5 tap.
- The printed parts from [`cad/`](cad/README.md) (PLA is fine).
- A flat printed ChArUco board from [`charuco/boards/`](charuco/boards).

*(High-Res Splat capture and Board-Free Live Mesh work with just the phone — no laser or board
required.)*

## ChArUco Boards

Ready-to-print vector PDFs at true scale in [`charuco/boards/`](charuco/boards) (`DICT_5X5_100`):

| Paper | Squares (X × Y) | Square | Marker | File |
|---|---|---|---|---|
| A4 | 4 × 6 | 45 mm | 33.3 mm | [charuco_A4_4x6_45mm.pdf](charuco/boards/charuco_A4_4x6_45mm.pdf) |
| A3 | 6 × 8 | 45 mm | 33.3 mm | [charuco_A3_6x8_45mm.pdf](charuco/boards/charuco_A3_6x8_45mm.pdf) |
| A2 | 8 × 10 | 45 mm | 33.3 mm | [charuco_A2_8x10_45mm.pdf](charuco/boards/charuco_A2_8x10_45mm.pdf) |
| A1 | 9 × 13 | 60 mm | 44.4 mm | [charuco_A1_9x13_60mm.pdf](charuco/boards/charuco_A1_9x13_60mm.pdf) |
| A0 | 10 × 14 | 80 mm | 59.2 mm | [charuco_A0_10x14_80mm.pdf](charuco/boards/charuco_A0_10x14_80mm.pdf) |

Print at **100% ("Actual size")** and glue flat onto a rigid backing. Custom boards can be
generated with [`charuco/make_board.py`](charuco/make_board.py).

## Building from Source

Prerequisites: JDK 17, Android SDK (`compileSdk 36`, NDK `28.2.13676358`, CMake `3.22.1`), Rust
with `aarch64-linux-android` target, and `libclang` (`libclang-dev`).

```bash
# 1. Stage pinned prebuilt native payloads (verified by SHA-256)
./scripts/fetch-easyscan-deps-android.sh
./scripts/fetch-splatproto-payload-android.sh

# 2. Configure local.properties (sdk.dir and libclang.dir) inside android/
cd android
./gradlew :app:testDebugUnitTest :easyscanapp:testDebugUnitTest :splatproto:testDebugUnitTest
./gradlew :app:assembleRelease
```

The release APK is written to `android/app/build/outputs/apk/release/app-release.apk`. If
`KEYSTORE_PATH` / `KEYSTORE_PASSWORD` / `KEY_ALIAS` / `KEY_PASSWORD` (or `keystore.properties`) are
provided, it signs with that release keystore; otherwise it signs with the debug key so local builds
install immediately.

## Repository Map

```text
EasyScanner/
├── README.md
├── CHANGELOG.md
├── LICENSE                    ← AGPL-3.0-only (combined application)
├── LICENSE-Apache-2.0         ← Preserved upstream EasyScanner license
├── THIRD_PARTY_NOTICES.md     ← Full third-party & Apache-2.0 §4(b) notices
├── scripts/                   ← SHA-256-verified native payload fetchers
├── android/
│   ├── app/                   ← Standalone app shell, Splat Library, Screened Poisson STL converter
│   ├── pocketsplat/           ← Native Vulkan 3D Gaussian Splatting viewer
│   ├── easyscanapp/           ← Laser scanner, SuperVINS VIO (RaCo-C + Fast Schur-LM), 6-DoF Global BA, 2-World Lock, Live TSDF, DA3 NPU
│   ├── splatproto/            ← Parallax SfM/MVS (RaCo-C + PoseLib + DiffMVS), ReSplat, U2Net NPU masking, Cross3DGS Vulkan trainer
│   └── core/                  ← Rust OpenCV ChArUco & laser triangulation core
├── cad/                       ← Printable laser mount, assembly (CERN-OHL-S-2.0), clamp (CC BY-NC-SA 4.0)
├── charuco/                   ← ChArUco board generator and printable PDFs (A4–A0)
└── docs/images/               ← Hardware and scan visuals
```

## License

| Component | License |
|---|---|
| Combined Android application (`android/`, `scripts/`) | [GNU AGPL-3.0-only](LICENSE) |
| Upstream EasyScanner base (`RawMechatronicsOrg/EasyScanner`) | [Apache-2.0](LICENSE-Apache-2.0) |
| Third-party engines, models, and runtimes | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| Hardware designs in `cad/` (excluding phone clamp) | [CERN-OHL-S-2.0](cad/LICENSE) |
| Phone clamp in `cad/phone-clamp/` and renders in `docs/images/` | [CC BY-NC-SA 4.0](cad/phone-clamp/LICENSE) |
