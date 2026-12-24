# EasyScanner

An all-in-one, **100% on-device Android 3D scanner** combining **board-free handheld laser-line
scanning** (Vulkan GPU stripe extraction + live Ultrawide epipolar & 2D cross-glare rejection),
**SuperVINS Stereo-VIO** (RaCo-C NPU frontend + Fast Schur-LM backend), offline **FP32 `896×672`
6-DoF Global Bundle Adjustment** (`RaCo-FP32 + ALIKED-FP32 + LightGlue+-FP16` with `960×720` GPU
ZNCC photometric patch refinement & post-ZNCC full-scan laser-depth factors) + **Honest LM
Cross-Sweep Laser Point-to-Plane alignment**, **Pre-Scan 6-DoF BA Anchor Lock**, **2-Angle
FastSAM-S 3D Scan Box**, translucent **AR Scan Overlay**, **Live Laser Autofocus**, unified
**Laser + HD Photo Fusion** (Parallax SfM + PoseLib + DiffMVS), **Cross3DGS Vulkan 3D Gaussian
Splatting**, native **PocketSplat Vulkan** viewing, **USB-OTG Arduino Nano laser switching**, and
direct **Screened Poisson binary STL / PLY export**.

Forked from [RawMechatronicsOrg/EasyScanner](https://github.com/RawMechatronicsOrg/EasyScanner)
(`v0.3.1`) and expanded with the full standalone scanning, NPU depth, and Gaussian Splatting stack
originally developed alongside [TrioSlicer](https://github.com/tomppi/trioslicer).

## Current Scan Quality (`v1.6.11` Showcase)

![EasyScanner v1.6.11 board-free handheld laser + FP32 896x672 Global BA and Honest LM P2Pl scan](docs/images/scan_showcase_v1611.png)

> **[Open Interactive 3D PLY Point Cloud Viewer (1.20M raw points, WebGL)](https://tomppi.github.io/EasyScanner-supervins-vio/)** — orbit, pan, and zoom the full raw `v1.6.11` point cloud directly in your browser with **Top (Box Axis · 4.0°)** & cross-section ortho presets, toggleable **`36 × 36 × 79 mm`** wireframe guide, and one-click raw `.ply` download.

**100% on-device, board-free handheld laser scan** captured on a Samsung Galaxy Z Fold5
(session `20261211-211846`) with **no printed ChArUco board** — using board-free VIO-surface
`AutoLaserPlane` calibration, 30 fps Vulkan GPU laser extraction, offline **GPU FP32 `896×672`
`RaCo + ALIKED + LightGlue+` 6-DoF Global BA** (with `960×720` GPU ZNCC patches, post-ZNCC
full-scan laser-depth coupling, and fixed Huber/damping math), and **2-Stage Cross-Sweep Laser
Point-to-Plane** alignment with honest LM damping and neutral surfel gating.

> **Target note**: The scanned object is a nominal **`36.0 × 36.0 × 79.0 mm`** thin open-top
> cardboard box. Because the cardboard is thin and open at the top, its physical walls are not
> perfectly straight or square (leaning `1.4°–4.6°` and slightly squeezed/bowed by `~2 mm`), which
> is faithfully captured in the cross-sections above without artificial smoothing.

| Metric | Measured (`20261211-211846`, `v1.6.11`) | Ground Truth / Notes |
|---|---:|---|
| **Target Cross-Section & Scale** | `38.1 × 34.2 mm` (base) · **`144.7 mm`** perimeter | `36.0 × 36.0 × 79.0 mm` nominal (`144.0 mm` perimeter, **`+0.5%`** scale; thin cardboard not perfectly straight) |
| **Box Height** | **`78.3 mm`** (`p95`) · `80.6 mm` (`p98`) | `79.0 mm` rim (+ splayed open top flaps cleanly resolved up to `~84 mm`) |
| **Box Wall Crispness (3D-Plane MAD)** | **`0.19 – 0.39 mm`** full height (`0.15–0.22 mm` flat walls) | Accounts for physical `1.4°–4.6°` cardboard wall lean — zero double walls or loop seams |
| **Unseen Cross-Sweep Alignment** | **`0.128 mm`** box gap (`0.408 mm` thickness) | `0.160 mm` overall median gap · **`81.1%`** of surface points `< 0.8 mm` |
| **Tabletop & Backdrop Wall MAD** | **`0.75 mm`** tabletop (`609,964` pts) · **`0.76 mm`** wall (`232,476` pts) | Single crisp plane across the full desk and vertical backdrop |
| **Point Cloud & Orbit** | **`1,203,442` raw points** (`3,220` sweeps, `82.7 s`, `3.51 m`) | `3,248` VIO frames, **`0` jumps `> 10 mm`** (`0.85 mm` median step) |
| **FP32 `896×672` 6-DoF Global BA** | **`6.20 → 1.09 px`** RMS (`6,940` 3D tracks, **`44,546`** laser terms) | `21,953` ZNCC UW refinements, **`0.9880`** scale ratio, `1.00°` max gravity delta |
| **Honest LM Cross-Sweep P2Pl** | **`0.551 → 0.162 mm`** neutral surfel gap (`8.4 s`) | `55,674 / 27,912` surfel pairs across `238` spline knots (max `6.37 mm / 1.35°`) |
| **Board-Free `AutoLaserPlane`** | `B = 75.7 mm` · `Yaw = +8.12°` · `Roll = -1.66°` | Fit MAD `0.016 mm` — 100% board-free VIO-surface calibration |

## Features

- **Unified Board-Free & ChArUco Fusion / Laser Scan** — Single streamlined workflow: orbit during
  Pre-Scan (`PRE-VIO` / `3D Box`) to lock a 6-DoF BA anchor map and capture clean laser-OFF
  `1920×1440` HD photos, then sweep with the laser at **30 / 60 fps** via **100%-GPU Vulkan 1.3
  Normal-Steger** sub-pixel stripe detection concurrent with **30 / 60 Hz Pure-NPU (`XFeat +
  LighterGlue`) + `1920×1440` Vulkan 1.3 Sub-Pixel SuperVINS Stereo-VIO** and **unlimited adjustable keyframe
  capture (`KF: Auto / 4mm`)**,
  switchable board-free **`12–56 cm` Distance-Meter & `3D VIO-Orbit` laser-plane self-calibration**, live **Ultrawide epipolar & 2D
  cross-glare rejection**, **Live Laser Autofocus**, translucent **AR Scan Overlay**, offline
  **GPU FP32 `896×672` `RaCo + ALIKED + LightGlue+` 6-DoF Global BA**, and **Honest LM
  Cross-Sweep Laser Point-to-Plane** alignment. Export raw laser `.ply`/`.splat` via native C++
  exporter with one-tap **Open Cloud** when finished, run **Laser-Paint** (photorealistic vertex
  colorization without dropping a single laser point) or **Laser + Dense MVS Gap-Fill**, and
  convert to binary `.stl` on demand.
- **Optional Non-Destructive Reflection Cleanup** — Raw exports preserve 100% of captured laser
  points; tap **Clean Reflections** afterwards in **Scans & Splats** to run the post-BA dual-ray
  (`Camera + Laser Emitter`) visibility filter and write a separate `laser-cleaned.ply` / `.splat`
  copy.
- **High-Res 3D Gaussian Splatting** — Dome-guided lucky-frame orbital capture assisted by
  **SuperVINS VIO**, **Cross3DGS** Vulkan splat training, and **DiffMVS** dense stereo.
- **2-Angle FastSAM-S 3D Scan Box, Pre-Scan 6-DoF BA Lock & Torch Control** — Tap the target object
  from two angles using Hexagon HTP **FastSAM-S W8A16** to lock a world-fixed 3D Scan Box, gate VIO
  & laser processing onto the object, freeze a strict multi-view `960×720`-refined 6-DoF BA anchor
  constellation while automatically capturing laser-OFF HD photos, and toggle the camera **Torch**
  (`TORCH: ON/OFF`) for clean dark-room tracking.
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
├── hardware/                  ← DIY USB-OTG Arduino Nano laser switch & Fold5 15 mm laser mount CAD/STL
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
