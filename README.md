# EasyScanner

An all-in-one **Android 3D laser & photogrammetry scanner** with an optional **PC-CUDA Industrial
Reconstruction Worker (`pc-worker/`)** — combining **4K (`4000×3000`) & `1920×1440` Vulkan 1.3 GPU
Normal-Steger laser scanning**, **SuperVINS Stereo-VIO** (`XFeat + LighterGlue` on Hexagon HTP +
zero-copy `1920×1440` Vulkan PyrLK + Fast Schur-LM), **Focus Stability Gate & Pre-Scan Desk-Lock AF
Guard**, a **full-screen AR minimap with live coarse laser coverage trail & horizontal roll-lock
indicator**, **2-Angle FastSAM-S 3D Scan Box**, **Pre-Scan 6-DoF BA Anchor Lock** (on-device or live
on PC), **USB-OTG Arduino Nano laser switching**, **High-Res 3D Gaussian Splatting** (on-device
Vulkan **Cross3DGS** or PC **gsplat**), native **PocketSplat Vulkan / CloudView** viewers, and a
**1-Fits-All PC-CUDA Industrial Laser-Microscope Stack** (`RaCo + ALIKED + LightGlue+` 6-DoF Global
BA, 480 Hz IMU MAP de-teleporter, Global-Desk Brown-Conrady 4K lens self-calibration, `S1+WB`
Null-Space per-frame Micro-Lock, 3D Keyence-NCC tangential sweep stitching, scale-invariant
local-density ISO 16610-31 Tukey-Biweight AnisoMLS, `~36 µm` uniform Direct Micro-Displacement
meshing, and **Live Mesh / Live Cloud Studio** streaming back to the phone).

Forked from [RawMechatronicsOrg/EasyScanner](https://github.com/RawMechatronicsOrg/EasyScanner)
(`v0.3.1`) and expanded with the full standalone scanning, NPU depth, PC-CUDA reconstruction, and
Gaussian Splatting stack originally developed alongside [TrioSlicer](https://github.com/tomppi/trioslicer).

## Current Scan Quality — 4K Wide-Baseline Industrial Showcase

![EasyScanner 4K wide-baseline handheld laser scan vs 50 MP physical reference photo](docs/images/scan_showcase_4k_industrial.png)

**100% freehand, board-free handheld 4K laser scan** captured on a **Samsung Galaxy Z Fold 5**
(session `20261231-144622`) at **`~29 cm` scan distance** (`27–31 cm` p5–p95) using our
**`173.5 mm` wide-baseline side-drop mount**
([`hardware/fold5_laser_mount/`](hardware/fold5_laser_mount/)), **4K (`4000×3000`) Vulkan 1.3 GPU
Normal-Steger laser extraction**, and reconstructed via the **1-Fits-All PC-CUDA Industrial Stack**
on an RTX 3060 Ti (`pc-worker/`).

> **Freehand Handheld Reminder**: Every frame in this scan was captured **strictly freehand** from
> **`~29 cm` away** with a handheld smartphone — **no tripod, no turntable, no motorized rail, and
> no fiducial markers**. That means real **hand shake, micro-jitter, and inconsistent manual sweep
> speeds/angles** across every pass, which the PC-CUDA pipeline (`Global BA` + `480 Hz IMU MAP` +
> `S1+WB Null-Space Micro-Lock` + `3D Keyence-NCC Sweep Stitching`) absorbs automatically.

> **Target & Metrology Note**: The test target is a **`40.0 × 40.0 × 44.7 mm`** 3D-printed
> marble-PLA cube. The large black `'Y'` in the center is **flat Sharpie ink (`0 mm` physical
> emboss)** and is **never scored or tuned for**. Every metric below measures strictly **real
> physical 3D micro-features** visible in the 50 MP reference photo: the lower-right **scratched
> `'Y'`** (`1.20 mm` deep stem pit + `146 µm` shallow `V` arms), the **`~0.25 mm` horizontal middle
> seam** across both scanned walls, and real horizontal FDM layer banding.

| Metric | Measured (`20261231-144622`, 4K Industrial) | Notes |
|---|---:|---|
| **Capture Optics & Scan Distance** | **`4000×3000` · `173.5 mm` baseline · `~29 cm` dist** | `29.0 cm` median (`27.1–30.7 cm` p5–p95) · `1,672` laser sweeps · `552,877` object pts · `71.4 µm` median NN spacing |
| **Global-Desk 4K Lens Self-Calib** | **`31×` flatter radial bow** (`+464 → +15 µm`) | Brown-Conrady `(dk1, dk2, dp1, dp2)` + 3-DoF plane (`fx` locked `1.0`) · Desk MAD `147 → 77 µm` (`37 µm` local) |
| **`S1+WB` Null-Space Micro-Lock** | **`25.4 µm`** median residual (`45 µm` Cauchy) | Translation-only null-space guard (`<1.5%` eig) + inverse-`dt` `18–20 fps` coupling |
| **3D Keyence-NCC Sweep Stitcher** | **`2.4×` tighter cross-arc lock** (`+792 → +326 µm`) | `StemFr` tangential blur `-25%` (`591 → 444 µm`) · 1-step P2Pl normal re-lock + `q8` ink-edge guard |
| **1-Fits-All ISO 16610-31 Denoiser** | **`10.3 µm`** flat-wall noise (`Y_sp04`, `AUTO 1.0×`) | Zero hardcoded mm: auto-derived from `(d_k5 = 117 µm, σ = 31 µm)` → `proxy 72 µm · acr 84 µm · Tukey 144 µm` + per-cell local density adaptation |
| **Uniform Direct Micro-Displacement** | **`~36 µm` cell · `4,721,740` tris** | **`0` non-manifold edges · `0` surface pinholes** (`51 µm` median edge) · `2×` faster than Poisson Depth-11 · zero contour terracing |
| **Real Scratched `'Y'` (Lower-Right)** | **`1,201 µm`** stem pit · **`146 µm`** shallow `V` (`SNR 14.2`) | Matches 50 MP photo 1:1 (deep pit, vertical stem, both shallow `V` arms & tip burr); `CRISP 0.75×` reaches `152 µm` |
| **Real `0.25 mm` Middle Seam (`Y & X`)** | **`-101 µm`** (`X`-wall 9 mm band, `SNR 4.2`) · **`55 / 55 µm`** (`Y / X` full) | Single clean V-trough on the un-inked `X`-wall (`23.8 µm` flank RMS, `-151 µm` peak strip) plus continuous seam across both side walls |

<details>
<summary>Previous 100% On-Device Benchmark (`v1.6.11` · Interactive WebGL Point Cloud Viewer)</summary>

> **[Open Interactive 3D PLY Point Cloud Viewer (1.20M raw points, WebGL)](https://tomppi.github.io/EasyScanner-supervins-vio/)** — orbit, pan, and zoom the full raw `v1.6.11` on-device point cloud directly in your browser with ortho presets, toggleable `36 × 36 × 79 mm` wireframe guide, and one-click raw `.ply` download.

![EasyScanner v1.6.11 board-free handheld laser + FP32 896x672 Global BA and Honest LM P2Pl scan](docs/images/scan_showcase_v1611.png)

</details>

---

## Features

### On-Device Android Capture & Live VIO Stack
- **4K (`4000×3000`) & `1920×1440` Vulkan 1.3 GPU Normal-Steger Laser Pipeline** — Runs full-frame
  laser chroma extraction, saturated-core recovery, calibrated epipolar plane corridor clipping,
  and 1D Normal-Steger sub-pixel centroiding (`~0.03–0.05 px`) directly on Adreno Vulkan 1.3
  compute shaders (`DEVICE_LOCAL` VRAM, `storageBuffer8BitAccess` / `FP16`), backed by live
  Ultrawide epipolar gating (`uwGate`) and 2D `+`/`T` cross-glare rejection.
- **30 / 60 Hz Pure-NPU SuperVINS Stereo-VIO** — Hexagon HTP `XFeat + LighterGlue` + `PoseLib`
  live tracking refined on zero-copy `1920×1440` Vulkan stereo pyramids (`PyrLK` + `cornerSubPix`),
  custom **Fast Schur-Complement LM** backend, unlimited adjustable keyframe capture (`Auto Laser`,
  `Super-Tight 4 mm`), knot-reduced `O(M)` 6-DoF loop closure, and no-Prime thermal-headroom
  heterogeneous core pinning (`PRIME` parked idle to eliminate `95°C` throttling).
- **Live Laser Autofocus, Focus Stability Gate & Pre-Scan Desk-Lock AF Guard** — Continuously tracks
  laser spot depth to drive exact per-frame `LENS_FOCUS_DISTANCE` with timestamp-matched
  `FocusIntrinsicsModel` `K(D)`. Automatically skips laser frames during sudden focus transitions
  until lens focus settles (`FocusStabilityGate`), and rejects false refocusing onto the background
  tabletop once a Pre-Scan Desk-Lock plane is set.
- **Full-Screen AR Minimap, Coarse Live Laser Trail & Roll-Lock Indicator** — Projects a lightweight
  persistent coarse 3D laser trail directly into the full-screen AR minimap so you see live surface
  coverage while sweeping, paired with an on-screen horizontal roll-lock guide for straight
  wide-baseline laser sweeps and calibration.
- **2-Angle FastSAM-S 3D Scan Box & Pre-Scan 6-DoF BA Lock** — Tap the target object from two angles
  with Hexagon HTP **FastSAM-S W8A16** to lock a world-fixed 3D Scan Box, gate VIO & laser ROI onto
  the object, capture clean laser-OFF `1920×1440` Lucky-Frame HD photos, and freeze a strict
  multi-view 6-DoF BA anchor constellation (solved on-device or offloaded live to the PC worker via
  `/prescan_ba`).
- **Board-Free & Guided Laser-Plane Self-Calibration** — Supports `12–56 cm` Distance-Meter VIO
  calibration, `3D VIO-Orbit` calibration, Guided PC-CUDA plane calibration (`/calibrate_plane`),
  and classic ChArUco calibration, with live Fisher uncertainty diagnostics (`σYaw`, `σRoll`, depth
  bins).
- **USB-OTG Software Laser Switch** — Plug a flashed Arduino Nano (`CH340`/`FTDI`/`CP210x`/`CDC`)
  into USB-C to toggle your 5 V line laser from the HUD (`LASER: ON/OFF`) with automatic shut-off
  on pause/exit; full DIY sketch & wiring diagram in
  [`hardware/usb_laser_switch/`](hardware/usb_laser_switch/README.md).
- **High-Res 3DGS, Live DA3 Mesh & Native Viewers** — Includes dome-guided Splat capture, Vulkan
  **Cross3DGS** + **DiffMVS**, board-free **Depth Anything 3 (DA3)** Live TSDF Mesh, native Vulkan
  **PocketSplat** & OpenGL **CloudView** viewers, on-device **Screened Poisson** binary STL/PLY
  export, and ready-to-import **PC COLMAP `.zip`** export.

### Optional PC-CUDA Industrial Reconstruction Worker (`pc-worker/`)
Offload heavy post-scan reconstruction to a CUDA GPU PC (e.g., RTX 3060 Ti over LAN/Tailscale,
with optional Raspberry Pi Wake-on-LAN relay) while preserving raw `frames_raw.csv` so any session
can be **reprocessed on PC** in one tap:
- **CUDA Full-Resolution `RaCo + ALIKED + LightGlue+` 6-DoF Global BA** — Exact-4:3 `1536×1152`
  FP32 on Wide keyframes + zero-resample `960×720` UW keyframes, pure all-pairs LightGlue+, GPU ZNCC
  photometric patch refinement, and full-scan laser-depth coupling.
- **480 Hz IMU MAP Pose De-Teleporter** — Smooths frame-to-frame VIO jump teleports using raw
  480 Hz IMU data while staying anchored to Global BA poses.
- **C4 Plane Refinement, 2-Stage Cross-Sweep P2Pl & Wall-Balanced Submap Align** — Locks session
  laser baseline against BA landmarks (`C4`) and aligns multi-pass walls against flat desk planes
  without inward wall bowing.
- **Global-Desk Brown-Conrady 4K Lens Self-Calibration** — Automatically calibrates residual
  full-sensor `(dk1, dk2, dp1, dp2)` distortion + 3-DoF laser plane against the scan's flat desk
  (`fx` strictly locked `1.0`), eliminating radial bow `31×` (`+464 → +15 µm`).
- **`S1+WB` Null-Space Per-Frame Micro-Lock & 3D Keyence-NCC Tangential Sweep Stitching** — Cancels
  residual per-frame VIO wobble (`25.4 µm`) without sliding single-wall frames sideways
  (translation-only null-space guard), then locks continuous passes tangentially via 3D relief NCC
  with laser-intensity (`|∇q8|`) ink-edge suppression and 1-step P2Pl normal re-lock.
- **1-Fits-All Scale-Invariant Local-Density ISO 16610-31 Tukey-Biweight AnisoMLS** — Measures each
  cloud's own physical sampling pitch `d_k5` and depth noise floor `σ_raw` (`< 0.4 s`) to auto-scale
  every anisotropic kernel and Tukey biweight cutoff (`4.685 · σ_raw`) globally *and* per-cell
  locally — automatically tightening down to `~36–40 µm` when you move closer for macro zones and
  opening smoothly on larger `45 cm` objects with **no pre-scan switch required**.
- **Watertight-Surface Direct Micro-Displacement Meshing (`~36 µm`) & Live Mesh / Cloud Studio** —
  Builds a pinhole-free Poisson base mesh (`d10`), applies automatic uniform manifold 1-to-4
  subdivision where warranted, projects every vertex directly onto the ISO 16610-31 quadratic proxy
  surfaces, finishes with feature-preserving bilateral normal polish, and streams live tuned meshes
  & clouds straight back to the phone viewer (with optional Z-buffered Fusion photo RGB coloring and
  `gsplat` CUDA 3DGS training).

---

## Install

Download the latest `EasyScanner-<version>.apk` from
[GitHub Releases](https://github.com/tomppi/EasyScanner-supervins-vio/releases) and install on an
**arm64-v8a** Android 10+ (API 29+) device.

> **Snapdragon NPU acceleration**: QAIRT Hexagon HTP skeletons for `v68`, `v69`, `v73`, `v75`,
> `v79`, and `v81` are bundled for accelerated XFeat/LighterGlue, FastSAM-S, U2Net masking, and
> Depth Anything 3 inference. Non-Snapdragon arm64 devices can still run laser scanning, CPU/GPU
> paths, PC-CUDA offload, and Vulkan Cross3DGS training.

For the optional PC-CUDA worker, see [`pc-worker/README.md`](pc-worker/README.md).

## Required Hardware (for Laser Scanning)

![How a scan works: the phone looks down at the ChArUco board, the laser draws a line across the board and the object](docs/images/scan_schematic.jpg)

| Side | From above | From below |
|---|---|---|
| ![Side view of the scanner](docs/images/assembly_side.jpg) | ![The scanner from above](docs/images/assembly_top.jpg) | ![The scanner from below](docs/images/assembly_under.jpg) |

For laser-line and Fusion scanning:
- An Android 10+ (API 29+) `arm64-v8a` phone.
- A Ø12 mm focusable line laser module (red or green, rod or Powell lens) — optionally switched &
  powered from the phone's USB-C port via the DIY Arduino Nano switch in
  [`hardware/usb_laser_switch/`](hardware/usb_laser_switch/README.md).
- **Wide-Baseline Mount (recommended for 4K micro-detail):** Printable Fold 5 side-drop mount in
  [`hardware/fold5_laser_mount/`](hardware/fold5_laser_mount/) (`30 mm` side arm + `100 mm`
  downward pin with triangular brace, rigid no-spring breadboard plate, and Z-lock hooks →
  `~173.5 mm` baseline), or the original aluminium U-profile + phone clamp kit in
  [`cad/`](cad/README.md).
- Optional ChArUco board from [`charuco/boards/`](charuco/boards) *(board-free VIO-surface &
  3D-orbit calibration work with no printed board)*.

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
│   ├── app/                   ← Standalone app shell, Splat Library, Live Mesh/Cloud Studio, Screened Poisson STL
│   ├── pocketsplat/           ← Native Vulkan 3D Gaussian Splatting viewer
│   ├── easyscanapp/           ← 4K/1440p Vulkan laser, SuperVINS VIO, FocusStabilityGate, AR minimap, 6-DoF BA, DA3 NPU
│   ├── splatproto/            ← Parallax SfM/MVS (RaCo-C + PoseLib + DiffMVS), ReSplat, U2Net NPU masking, Cross3DGS Vulkan
│   └── core/                  ← Rust Vulkan 1.3 Normal-Steger GPU laser shaders & OpenCV ChArUco core
├── pc-worker/                 ← PC-CUDA Industrial Reconstruction Server (RaCo+ALIKED+LG+ BA, 480 Hz IMU MAP,
│                                4K lens self-calib, S1+WB Micro-Lock, 3D Keyence-NCC, 1-Fits-All ISO-16610 AnisoMLS,
│                                ~36 µm Direct Micro-Displacement mesher, Live Mesh/Cloud Studio, gsplat 3DGS)
├── cad/                       ← Original printable laser mount, assembly (CERN-OHL-S-2.0), clamp (CC BY-NC-SA 4.0)
├── hardware/                  ← DIY USB-OTG Arduino Nano laser switch & Fold5 wide-baseline side-drop mount CAD/STL
├── charuco/                   ← ChArUco board generator and printable PDFs (A4–A0)
└── docs/images/               ← Hardware and scan showcase visuals
```

## License

| Component | License |
|---|---|
| Combined Android application & PC worker (`android/`, `pc-worker/`, `scripts/`) | [GNU AGPL-3.0-only](LICENSE) |
| Upstream EasyScanner base (`RawMechatronicsOrg/EasyScanner`) | [Apache-2.0](LICENSE-Apache-2.0) |
| Third-party engines, models, and runtimes | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| Hardware designs in `cad/` (excluding phone clamp) | [CERN-OHL-S-2.0](cad/LICENSE) |
| Phone clamp in `cad/phone-clamp/` and renders in `docs/images/` | [CC BY-NC-SA 4.0](cad/phone-clamp/LICENSE) |
