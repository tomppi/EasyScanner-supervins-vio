# EasyScanner

An all-in-one **Android 3D laser & photogrammetry scanner** with an optional **PC Industrial
Reconstruction Worker (`pc-worker/`)** — combining **4K (`4000×3000`) & `1920×1440` Vulkan 1.3 GPU
Normal-Steger laser scanning**, **SuperVINS Stereo-VIO** (Hexagon HTP **Unified Single-Pass
Distilled `RaCo`** with anisotropic 2×2 covariance + 64-D descriptors, **`LighterGlue Tier-2
FP16`**, **`PoseLib`**, VRAM-resident `960×720` up to `1920×1440` Vulkan `PyrLK`, and **Fast
Schur-LM**), **Focus Stability Gate & Pre-Scan Desk-Lock AF Guard**, a **full-screen camera-locked
AR coverage overlay (`3.5 mm` live coarse laser trail) & horizontal roll-lock indicator**,
**Laser-Sweep 3D Scan Box**, **Pre-Scan 6-DoF BA Anchor Lock** (on-device `RaCo + ALIKED +
LightGlue+` or live on PC), **USB-OTG Arduino Nano laser switching**, **High-Res 3D Gaussian
Splatting** (on-device Vulkan **Cross3DGS** or PC **gsplat**), native **PocketSplat (Vulkan 1.3)**,
**Live Mesh / Cloud Studio (GLES 3.0)** & **CloudView (GLES 2.0)** viewers, and a **1-Fits-All PC
Industrial Laser-Microscope Stack** (CUDA `RaCo + ALIKED-n16 + LightGlue+` + CPU C++ 6-DoF Global
BA, 480 Hz IMU MAP de-teleporter, Global-Desk Brown-Conrady 4K lens self-calibration, `S1+WB`
Null-Space per-frame Micro-Lock, 3D Keyence-NCC tangential sweep stitching, scale-invariant
local-density ISO 16610-31 Tukey-Biweight AnisoMLS, and uniform Direct Micro-Displacement meshing
streamed back to the phone).

Forked from [RawMechatronicsOrg/EasyScanner](https://github.com/RawMechatronicsOrg/EasyScanner)
(`v0.3.1`) and expanded with the full standalone scanning, NPU/Vulkan reconstruction, PC offload, and
Gaussian Splatting stack originally developed alongside [TrioSlicer](https://github.com/tomppi/trioslicer).

## Current Scan Quality — 4K Wide-Baseline Industrial Showcase

![EasyScanner 4K wide-baseline handheld laser scan vs 50 MP physical reference photo](docs/images/scan_showcase_4k_industrial.png)

**100% freehand, board-free handheld 4K laser scan** captured on a **Samsung Galaxy Z Fold 5**
(session `20261231-144622`) at **`~29 cm` scan distance** (`27–31 cm` p5–p95) using our
**`173.5 mm` wide-baseline side-drop mount**
([`hardware/fold5_laser_mount/`](hardware/fold5_laser_mount/)), **4K (`4000×3000`) Vulkan 1.3 GPU
Normal-Steger laser extraction**, and reconstructed via the **1-Fits-All PC Industrial Stack**
(`pc-worker/`, RTX 3060 Ti + multi-core CPU).

> **Freehand Handheld Reminder**: Every frame in this scan was captured **strictly freehand** from
> **`~29 cm` away** with a handheld smartphone — **no tripod, no turntable, no motorized rail, and
> no fiducial markers**. That means real **hand shake, micro-jitter, and inconsistent manual sweep
> speeds/angles** across every pass, which the PC pipeline (`Global BA` + `480 Hz IMU MAP` +
> `S1+WB Null-Space Micro-Lock` + `3D Keyence-NCC Sweep Stitching`) absorbs automatically.

> **Target & Metrology Note**: The test target is a **`40.0 × 40.0 × 44.7 mm`** 3D-printed
> marble-PLA cube. The large black `'Y'` / `'X'` markings in the center are **flat Sharpie ink
> (`0 mm` physical emboss)** and are **never scored or tuned for**. Every metric below measures
> strictly **real physical 3D micro-features** verified against 50 MP reference photos: the
> lower-right **scratched `'Y'`** (`1.20 mm` median / `-1.38 mm` peak stem pit + `146 µm` shallow
> `V` arms), the **`~0.25 mm` horizontal middle seam** across both scanned walls, and real
> horizontal FDM layer banding.

| Metric | Measured (`20261231-144622`, 4K Industrial) | Notes |
|---|---:|---|
| **Capture Optics & Scan Distance** | **`4000×3000` · `173.5 mm` baseline · `~29 cm` dist** | `29.0 cm` median (`27.1–30.7 cm` p5–p95) · `1,672` laser sweeps · `552,877` object pts · `71.4 µm` median NN spacing |
| **Global-Desk 4K Lens Self-Calib** | **`31×` flatter radial bow** (`+464 → +15 µm`) | Brown-Conrady `(dk1, dk2, dp1, dp2)` + 3-DoF plane (`fx` locked `1.0`) · Desk MAD `147 → 77 µm` (`37 µm` local) |
| **`S1+WB` Null-Space Micro-Lock** | **`25.4 µm`** median residual (`45 µm` Cauchy) | Translation-only null-space guard (`<1.5%` eig) + inverse-`dt` `18–20 fps` coupling |
| **3D Keyence-NCC Sweep Stitcher** | **`2.4×` tighter cross-arc lock** (`+792 → +326 µm`) | `StemFr` tangential blur `-25%` (`591 → 444 µm`) · 1-step P2Pl normal re-lock + `|∇q8|` ink-edge guard |
| **1-Fits-All ISO 16610-31 Denoiser** | **`10.3 µm`** flat-wall noise (`Y_sp04`, `AUTO 1.0×`) | Scale-invariant auto-derived from `(d_k5 = 117 µm, σ = 31 µm)` → `proxy 72 µm · acr 84 µm · Tukey 144 µm` + per-cell local density adaptation |
| **Uniform Direct Micro-Displacement** | **`~36 µm` cell · `4,721,740` tris** | **`0` non-manifold edges · `0` surface pinholes** (`51 µm` median edge on the 45 mm cube) · zero contour terracing |
| **Real Scratched `'Y'` (Lower-Right)** | **`1.20 mm`** pit (`-1.38 mm` peak `S2`) · **`146 µm`** `V` (`SNR 14.2`) | Matches 50 MP photo 1:1 (deep pit, vertical stem, symmetric `S1` arms `-105 / -96 µm`, tip burr) |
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
  and 1D Normal-Steger sub-pixel centroiding directly on Vulkan 1.3 compute shaders (`DEVICE_LOCAL`
  VRAM, `storageBuffer8BitAccess` / `storageBuffer16BitAccess` / `synchronization2` / compute
  subgroups; FP32 math), backed by live Ultrawide epipolar gating (`uwGate` on GPU at `<= 1440p` or
  3-thread non-PRIME BIG CPU in 4K to avoid GPU queue contention), CPU 2D `+`/`T` cross-glare
  rejection, and default-on post-scan **`960×720` Hexagon HTP Laser Stripe Segmentation CNN**
  (`laser_stripe_seg.tflite`) for on-device exports.
- **30 / 60 Hz Pure-NPU SuperVINS Stereo-VIO** — Hexagon HTP **Unified Single-Pass Distilled `RaCo`**
  (dense score peaks, learned 3D-stability rank, learned 2×2 anisotropic Cholesky covariance, and
  64-D descriptors in a single HTP invoke — zero XFeat detector) + **`LighterGlue Tier-2 FP16`** +
  **`PoseLib`**, refined on VRAM-resident **`960×720`** (configurable up to `1920×1440`) Vulkan
  stereo pyramids (zero-readback GPU `PyrLK` + isotropic `cornerSubPix`), custom **Fast
  Schur-Complement LM** backend, unlimited adjustable keyframe capture (`Auto Laser`,
  `Super-Tight 4 mm`), knot-reduced `O(M)` 6-DoF loop closure, and no-Prime thermal-headroom
  heterogeneous core pinning (`PRIME` parked idle during live scanning).
- **On-Device Offline `896×672` `RaCo + ALIKED + LightGlue+` 6-DoF Global BA** — Bundles FP16/FP32
  `RaCo`, `ALIKED-n16`, and `LightGlue+` models for full on-phone 6-DoF Global BA and Pre-Scan BA
  Lock without requiring a PC.
- **Live Laser Autofocus, Focus Stability Gate & Pre-Scan Desk-Lock AF Guard** — Continuously tracks
  laser spot depth to drive exact per-frame `LENS_FOCUS_DISTANCE` with timestamp-matched
  `FocusIntrinsicsModel` `K(D)`. Automatically skips recording laser frames during sudden focus
  transitions until lens focus settles (`FocusStabilityGate`), and rejects false refocusing onto the
  background tabletop once a `PreScanTableSurface` desk plane is locked.
- **Full-Screen Camera-Locked AR Coverage Overlay & Roll-Lock Indicator** — Suspends the corner 3D
  orbit minimap during active laser capture and projects a persistent **`3.5 mm` voxel-deduplicated
  coarse 3D laser trail** directly onto the live camera feed (with optional black-canvas preview
  skip), paired with an on-screen horizontal roll-lock guide (`±1.5°` emerald lock) for straight
  wide-baseline sweeps and calibration.
- **Laser-Sweep 3D Scan Box & Pre-Scan 6-DoF BA Anchor Lock** — Sweep the live laser across the
  target footprint and tabletop (`LaserBoxMarker`) to lock a world-fixed 3D Scan Box plus
  `PreScanTableSurface` heightmap and adjust height with `↕Z`. Then run Pre-Scan VIO (`PRE-VIO`) to
  capture clean laser-OFF full-resolution Wide (`4000×3000` or `1920×1440`) Lucky-Frame HD photos
  and freeze a multi-view 6-DoF BA anchor constellation (on-device or offloaded live to the PC worker
  via `POST /prescan_ba`).
- **Guided Board-Free Plane Calibration, Full On-Phone Rig Calibration & ArUco Tags** — Interactive
  **Guided Laser-Plane Calibration** across **8 depth zones (`14–54 cm`) × 4 viewing-angle
  quadrants** solved via **on-phone 6-DoF Global BA** or **PC offload (`/calibrate_plane`)** with
  post-solve Fisher diagnostics (`σYaw`, `σRoll`); classic **ChArUco** calibration; full on-phone
  **IMU + Half-Ball Stereo + 6-DoF Cam-IMU Rig Calibration**; **`20–60 cm` multi-focus `K(D)` &
  15 s Dual-Pixel PDAF calibration**; and printable **12 mm ArUco 3D Tag Constellation / Turntable
  tracking** ([`docs/easyscanner-aruco-12mm-a4.pdf`](docs/easyscanner-aruco-12mm-a4.pdf)).
- **USB-OTG Software Laser Switch** — Plug a flashed Arduino Nano (`CH340`/`FTDI`/`CP210x`/`CDC`,
  `9600 8N1`) into USB-C to toggle your 5 V line laser from the HUD with automatic shut-off on
  pause/exit; full DIY sketch & wiring diagram in
  [`hardware/usb_laser_switch/`](hardware/usb_laser_switch/README.md).
- **High-Res 3DGS, Live TSDF Mesh & Native Viewers** — Includes dome-guided Splat capture, Vulkan
  **Cross3DGS** + **DiffMVS**, board-free **Live TSDF Mesh** (defaulting to root-free native
  **Coarse Plane-Sweep MVS + TSDF** with optional on-demand **CREStereo** hybrid depth, plus
  optional **Depth Anything 3 (DA3)** on rooted Snapdragon 8 Gen 2 / HTP `v73`), native **PocketSplat
  (Vulkan 1.3)** (zero-point-drop direct C++ `16 B/pt` hardware-depth point-cloud fast path + `16 B`
  record / `uint16_t` 16-bit radix-sort / sort-reuse 3DGS viewer with lossless dynamic resolution
  scaling), **Live Mesh / Cloud Studio (`LiveMeshView`, GLES 3.0)** & **CloudView (GLES 2.0)**
  viewers, on-device **Screened Poisson** binary STL/PLY export, and ready-to-import **PC COLMAP
  `.zip`** export.

### Optional PC Industrial Reconstruction Worker (`pc-worker/`)
Offload heavy post-scan reconstruction to a Linux CUDA GPU PC (e.g., RTX 3060 Ti over LAN/Tailscale,
with direct LAN UDP Wake-on-LAN or optional Raspberry Pi HTTP WoL relay) while preserving raw
`frames_raw.csv` so any session can be **reprocessed on PC** in one tap:
- **CUDA `RaCo + ALIKED-n16` (FP32) + `LightGlue+` (FP16) + Multi-Threaded C++ 6-DoF Global BA** —
  Extracts `1536×1152` Wide + `960×720` UW (reflect-padded `960×736`) on 4K (`>2048`) laser
  sessions (`960×720` on `/prescan_ba`; `896×672` FP32 on `<=2048`, `/calibrate_plane`, and pure
  Splat sessions), routes all discovered sequential + revisit candidate pairs through `LightGlue+`,
  and runs C++ Schur-LM Global BA with multi-threaded CPU ZNCC refinement and laser-depth coupling.
- **480 Hz IMU MAP Pose De-Teleporter** — Smooths frame-to-frame VIO jump teleports using raw
  480 Hz IMU data while staying anchored to Global BA poses.
- **C4 Plane Refinement, 2-Stage Cross-Sweep P2Pl & Wall-Balanced Submap Align** — Locks session
  laser baseline against BA landmarks (`C4`) and aligns multi-pass walls against flat desk planes
  without inward wall bowing.
- **Global-Desk Brown-Conrady 4K Lens Self-Calibration** — Automatically calibrates residual
  full-sensor `(dk1, dk2, dp1, dp2)` distortion + 3-DoF laser plane against the scan's flat desk
  (`fx` strictly locked `1.0`, strictly improvement-gated), eliminating radial bow `31×`
  (`+464 → +15 µm`).
- **`S1+WB` Null-Space Per-Frame Micro-Lock & 3D Keyence-NCC Tangential Sweep Stitching** — On 4K
  wide-baseline (`>= 100 mm`) or low-residual captures, cancels per-frame VIO wobble (`25.4 µm`)
  without sliding single-wall frames sideways (translation-only null-space guard), then locks
  continuous passes tangentially via 3D relief NCC with `|∇q8|` ink-edge suppression and 1-step
  P2Pl normal re-lock.
- **1-Fits-All Scale-Invariant Local-Density ISO 16610-31 Tukey-Biweight AnisoMLS** — Measures each
  cloud's own physical sampling pitch `d_k5` and noise floor `σ_raw` (`< 0.4 s`) to auto-scale
  every anisotropic kernel and Tukey cutoff (`4.685 · σ_raw`) globally *and* per-cell locally —
  tightening automatically on close-range macro zones and opening cleanly on larger objects with no
  pre-scan switch required. (Standard `<= 2048` scans stay strictly on the existing `1D Stripe +
  QuadMLS-Ray` + Screened Poisson pipeline.)
- **Watertight Direct Micro-Displacement Meshing & Live Mesh / Cloud Studio** — Builds a
  pinhole-free Poisson base mesh (`d10`), conditionally applies uniform manifold 1-to-4 subdivision
  when warranted by point pitch (`~36 µm` on the 45 mm test cube), projects every vertex directly
  onto the ISO 16610-31 quadratic proxy surfaces, finishes with bilateral normal polish, and streams
  interactive meshes & clouds back to the phone viewer (with optional Z-buffered Fusion photo RGB
  coloring and `gsplat` CUDA 3DGS training).

---

## Install & Hardware Requirements

Download the latest `EasyScanner-<version>.apk` from
[GitHub Releases](https://github.com/tomppi/EasyScanner-supervins-vio/releases) and install on an
**arm64-v8a** Android device (`minSdk 29`, Android 13+ typically required in practice for Vulkan 1.3
drivers).

> **GPU & Snapdragon NPU Requirements**:
> - **Vulkan 1.3 required (no CPU fallback on Android):** Live laser scanning, VIO stereo pyramids,
>   and `PocketSplat` require **Vulkan 1.3** (`storageBuffer8BitAccess`, `storageBuffer16BitAccess`,
>   `synchronization2`, compute subgroups; `shaderFloat16`/`shaderInt16` for `VkComputeHub`). All
>   silent CPU fallbacks are intentionally disabled on Android.
> - **Qualcomm Snapdragon + QNN (HTP or Adreno GPU) required for VIO & on-device BA:** Bundled QAIRT
>   Hexagon HTP skeletons (`v68`, `v69`, `v73`, `v75`, `v79`, `v81`) accelerate the root-free TFLite
>   QNN Delegate models (Unified `RaCo+Desc`, `LighterGlue Tier-2 FP16`, `Laser Stripe CNN`, and
>   on-device `RaCo + ALIKED + LightGlue+` Offline BA).
> - **Optional `U2Net` & `DA3` binaries are `v73`-only + root (`su`):** Pre-compiled `u2net.bin` and
>   `da3_depth_fp16.bin` target **Snapdragon 8 Gen 2 (SM8550 / HTP `v73`)** and execute via `su`
>   (without root/`v73`, Splat masking falls back to OpenCV GrabCut and Live Mesh uses its root-free
>   native **Coarse Plane-Sweep MVS + TSDF** default).
> - **Non-Snapdragon arm64 devices with Vulkan 1.3** can run ChArUco/ArUco-tag laser scanning,
>   Parallax RootSIFT + DiffMVS + Vulkan Cross3DGS training, PocketSplat viewing, and PC offload,
>   but **not** SuperVINS VIO or QNN NPU features.

For the optional PC reconstruction worker, see [`pc-worker/README.md`](pc-worker/README.md).

## Required Hardware (for Laser Scanning)

*The four photos below show the legacy upstream aluminium U-profile + ChArUco board assembly in
[`cad/`](cad/README.md); for 4K freehand micro-detail, use the printable wide-baseline side-drop
mount in [`hardware/fold5_laser_mount/`](hardware/fold5_laser_mount/).*

![How a scan works: the phone looks down at the ChArUco board, the laser draws a line across the board and the object](docs/images/scan_schematic.jpg)

| Side | From above | From below |
|---|---|---|
| ![Side view of the scanner](docs/images/assembly_side.jpg) | ![The scanner from above](docs/images/assembly_top.jpg) | ![The scanner from below](docs/images/assembly_under.jpg) |

For laser-line and Fusion scanning:
- An `arm64-v8a` Android phone with **Vulkan 1.3** (Qualcomm Snapdragon required for board-free
  SuperVINS VIO).
- A Ø12 mm focusable line laser module (red or green, rod or Powell lens) — optionally switched &
  powered from the phone's USB-C port via the DIY Arduino Nano switch in
  [`hardware/usb_laser_switch/`](hardware/usb_laser_switch/README.md).
- **Wide-Baseline Mount (recommended for 4K micro-detail):** Printable Fold 5 side-drop mount in
  [`hardware/fold5_laser_mount/`](hardware/fold5_laser_mount/) (`30 mm` side arm + `100 mm`
  downward pin with triangular brace, rigid no-spring breadboard plate, and Z-lock hooks →
  `~173.5 mm` calibrated baseline with Ø12 mm clamp), or the original aluminium U-profile + phone
  clamp kit in [`cad/`](cad/README.md).
- Optional ChArUco board from [`charuco/boards/`](charuco/boards) or printable 12 mm ArUco tag sheet
  ([`docs/easyscanner-aruco-12mm-a4.pdf`](docs/easyscanner-aruco-12mm-a4.pdf)) *(Guided board-free
  plane calibration works with no printed board)*.

*(High-Res Splat capture and Board-Free Live MVS Mesh work with just the phone — no laser or board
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

Prerequisites: **Linux `x86_64` host** (CMake invokes NDK `shader-tools/linux-x86_64/glslc`),
JDK 17, Android SDK (`compileSdk 36`, NDK `28.2.13676358`, CMake `3.22.1`), `python3` (for SPIR-V
shader embedding), Rust `>= 1.85` (edition 2024) with `aarch64-linux-android` target, `clang`, and
`libclang` (`libclang-dev`).

```bash
# 1. Stage pinned prebuilt native payloads (verified by SHA-256)
./scripts/fetch-easyscan-deps-android.sh
./scripts/fetch-splatproto-payload-android.sh

# 2. Configure android/local.properties (sdk.dir and libclang.dir), then test & build
cd android
./gradlew :app:testDebugUnitTest :easyscanapp:testDebugUnitTest :splatproto:testDebugUnitTest
./gradlew :app:assembleRelease
```

The release APK is written to `android/app/build/outputs/apk/release/app-release.apk`. Signing uses
environment variables `KEYSTORE_PATH` / `KEYSTORE_PASSWORD` / `KEY_ALIAS` / `KEY_PASSWORD` or a
**repo-root** `keystore.properties` (`storeFile`, `storePassword`, `keyAlias`, `keyPassword`); when
unset, it signs with the debug key so local builds install immediately.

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
│   ├── app/                   ← Standalone app shell, Splat Library, Live Mesh/Cloud Studio UI, STL export wrapper
│   ├── pocketsplat/           ← Native Vulkan 1.3 3DGS & hardware-depth 16 B/pt point-cloud viewer (zero-drop, 16-bit sort, sort reuse)
│   ├── easyscanapp/           ← SuperVINS VIO (Unified RaCo+Desc + LighterGlue), VkComputeHub, FocusStabilityGate,
│   │                            AR coverage overlay, Laser CNN, on-device RaCo+ALIKED+LG+ BA, NativePoissonMesher,
│   │                            LiveMeshView (GLES 3.0), CloudView (GLES 2.0), Live MVS/CREStereo/DA3 Mesh, ArUco tags
│   ├── splatproto/            ← Parallax SfM/MVS (RaCo-C + PoseLib + DiffMVS), U2Net (v73+root) / GrabCut masking,
│   │                            Cross3DGS Vulkan, ReSplat runtime (weights sideloaded separately)
│   ├── core/                  ← Rust Vulkan 1.3 4K/1440p Normal-Steger GPU laser shaders & OpenCV ChArUco core
│   └── tools/                 ← Helper scripts (`pull-scans.ps1`)
├── pc-worker/                 ← PC Industrial Reconstruction Server (CUDA RaCo+ALIKED+LG+, CPU C++ 6-DoF BA/ZNCC/P2Pl,
│                                480 Hz IMU MAP, 4K lens self-calib, S1+WB Micro-Lock, 3D Keyence-NCC, 1-Fits-All
│                                ISO-16610 AnisoMLS, Direct Micro-Displacement mesher, Live Studio, gsplat 3DGS, WoL)
├── cad/                       ← Legacy aluminium U-profile laser mount (CERN-OHL-S-2.0) & clamp (CC BY-NC-SA 4.0)
├── hardware/                  ← DIY USB-OTG Arduino Nano laser switch & Fold5 wide-baseline side-drop mount CAD/STL
├── charuco/                   ← ChArUco board generator and printable PDFs (A4–A0)
└── docs/                      ← Showcase/hardware images (`images/`), WebGL PLY viewer (`index.html`, `scans/`),
                                 and printable 12 mm ArUco tag sheet (`easyscanner-aruco-12mm-a4.pdf`)
```

## License

| Component | License |
|---|---|
| Combined Android application & PC worker (`android/`, `pc-worker/`, `scripts/`) | [GNU AGPL-3.0-only](LICENSE) |
| Upstream EasyScanner base (`RawMechatronicsOrg/EasyScanner`) & `charuco/` | [Apache-2.0](LICENSE-Apache-2.0) |
| Third-party engines, models, and runtimes | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| Hardware designs in `cad/` (excluding phone clamp) | [CERN-OHL-S-2.0](cad/LICENSE) |
| Phone clamp in `cad/phone-clamp/` & legacy hardware renders in `docs/images/` | [CC BY-NC-SA 4.0](cad/phone-clamp/LICENSE) |
| `hardware/` (`usb_laser_switch/` & `fold5_laser_mount/` remix of Printables `#934616`) | See `hardware/` sources & upstream model terms |
