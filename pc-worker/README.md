# EasyScanner PC Reconstruction Worker (`pc-worker/`)

Offloads heavy post-scan reconstruction, Live Pre-Scan 6-DoF BA Lock (`POST /prescan_ba`), Guided
Laser-Plane Calibration (`POST /calibrate_plane`), and interactive **Live Mesh / Live Cloud Studio**
streaming (`POST /jobs/{id}/remesh`, `POST /jobs/{id}/reclean_cloud`) from the phone to a Linux
CUDA GPU PC (default port `8785`, with built-in HTML Session Manager at `GET /`), while preserving
raw unpolished poses (`frames_raw.csv` / `splat_session_raw.json`) for one-tap in-place
**Reprocess on PC** (`POST /jobs/{id}/reprocess`).

## Pipeline Stages (CUDA Neural + Multi-Core CPU Geometry)

CUDA/PyTorch runs neural feature extraction, `LightGlue+` matching, and `gsplat` 3DGS training;
Global BA, multi-threaded ZNCC refinement, IMU MAP, P2Pl, 4K lens self-calibration, Micro-Lock,
3D Keyence-NCC, AnisoMLS, Direct Micro-Displacement, and Screened Poisson run on multi-threaded CPU
(C++ / NumPy / SciPy).

- **Laser-Only & Fusion modes (`pipeline.py`, `trajectory.py`, `native/pc_worker_core.cpp`):**
  1. Loads lossless `ba_snapshot.bin` exported by the phone (`100%` of UW + Wide keyframes).
  2. Runs CUDA `RaCo + ALIKED-n16` (FP32) + `LightGlue+` (`raco_aliked_lightglue.pth`, FP16 autocast
     with early exit) over all discovered sequential + revisit candidate pairs:
     - **4K (`> 2048`) laser sessions:** `1536×1152` Wide + `960×720` UW (reflect-padded to `960×736`).
     - **Live `/prescan_ba`:** `960×720` Wide/UW.
     - **Standard `<= 2048` & `/calibrate_plane`:** `896×672` FP32.
  3. Runs EasyScanner's C++ 6-DoF Global BA (`offline_global_raco_ba.h`) + Full-Scan Laser Depth
     Coupling + multi-threaded **CPU** full-image ZNCC refinement, then applies 6-DoF SE(3) residual
     knots.
  4. Runs the **480 Hz IMU MAP Pose De-Teleporter** (`imu_deteleport_frames_csv`) to remove
     frame-to-frame VIO jump teleports while staying anchored to Global BA poses.
  5. Runs session-only **C4 Laser Plane Refinement**, 2-stage coarse→fine **Cross-Sweep Laser P2Pl**,
     and **Wall-Balanced Per-Sweep Submap Alignment**.
  6. *(4K `> 2048` laser)* Runs **Global-Desk Brown-Conrady Lens Self-Calibration** (`dk1, dk2, dp1,
     dp2` + 3-DoF plane, `fx` locked `1.0`, strictly improvement-gated) to eliminate full-sensor
     radial lens bow.
  7. Runs **Per-Frame 6-DoF Rigid Micro-Lock** (`S1+WB` 5-step `45 µm` schedule on 4K wide-baseline
     `>= 100 mm` or low-residual `< 120 µm` captures, with translation-only true-null-space guard &
     inverse-`dt` `18–20 fps` temporal coupling; `<= 2048` keeps the standard `S1+` schedule) and
     exports reflection-cleaned metric binary `.ply` (`laser-only.ply` / `fusion-cloud.ply`) +
     `mesh_cache/`.
  8. *(When `pre_scan_table.json` is present)* Isolates the object via adaptive tabletop subtraction
     and selects one of three regimes:
     - **4K Industrial (`> 2048` + `baseline >= 100 mm` or `desk MAD < 80 µm`):** Runs **3D
       Keyence-NCC Tangential Sweep Stitching** (with `|∇q8|` ink-edge guard + 1-step P2Pl normal
       re-lock) before writing `object-only.ply`, then runs **1-Fits-All Scale-Invariant
       Local-Density ISO 16610-31 Tukey-Biweight AnisoMLS** (`object-clean.ply`), and **Uniform
       Direct Micro-Displacement + Bilateral Normal Polish** meshing (`d10` base + conditional
       1-to-4 manifold subdivision when warranted by point pitch; runs interactively via Live Mesh
       Studio `POST /jobs/{id}/remesh`, or in batch when `export_poisson_mesh: true` is set).
     - **4K Non-Industrial (`> 2048`, narrow baseline & `desk MAD >= 80 µm`):** Runs `QuadMLS-Ray`
       (`r = 1.10 mm`, `floater_cull = 0.45 mm`) and Screened Poisson (`d10–11`).
     - **Standard `<= 2048` (strictly invariant):** Runs **1D Stripe + `QuadMLS-Ray`**
       (`floater_cull = 0.60 mm`) and Screened Poisson meshing.
     - *(Note: interactive Live Cloud Studio `/reclean_cloud` currently runs `QuadMLS-Ray` for live
       slider previews.)*
- **Splat mode (`splat_trainer.py`):**
  1. Runs `896×672` FP32 `RaCo + ALIKED-n16` + `LightGlue+` 6-DoF Global BA (plus 480 Hz IMU MAP
     when `imu.csv` + `vio_loop_trace.bin` are present) to polish `splat_session.json`.
  2. Trains 3D Gaussian Splatting on CUDA via `gsplat` (using laser-seeded `RGB+ED` depth
     supervision when `>= 500` laser points cover `>= 3` views, otherwise RGB-only), exporting both
     `splat.ply` and `scene.splat`.

## Install & Run on Linux GPU Box

Prerequisites:
- First run `./scripts/fetch-easyscan-deps-android.sh` from the **repo root** (populates Eigen
  headers used by `native/build.sh`).
- System tools: `g++` (C++17), `systemd --user`, `curl`.
- Python environment (`PYTHON_BIN`, auto-detects `$HOME/worldmirror/venv/bin/python`,
  `$HOME/da3-venv/bin/python`, or `python3`):
  - **Required:** `torch` (CUDA), `numpy`, `scipy`, `Pillow`.
  - **Optional / mode-specific:** `gsplat` (for Splat training), `torchvision`, `opencv-python`.

```bash
cd pc-worker
chmod +x native/build.sh install_gpu_box.sh
PYTHON_BIN=/path/to/venv/bin/python ./install_gpu_box.sh
```

Required weights in `pc-worker/weights/` (or `--weights-dir` / `EASYSCANNER_WEIGHTS_DIR`):
- `raco.pth`
- `aliked-n16.pth`
- `raco_aliked_lightglue.pth`

## Optional Wake-on-LAN Relay (Raspberry Pi)

The Android app supports direct LAN UDP Wake-on-LAN out of the box. For routed/Tailscale networks
where UDP broadcast cannot cross subnets, run `pi_wol_relay.py` on an always-on LAN host:

```bash
python3 pi_wol_relay.py --port 8786 --mac <GPU_BOX_MAC> --broadcast <LAN_BROADCAST_IP> --iface "" --iface-cidr ""
```

*(Pass `--iface "" --iface-cidr ""` unless you explicitly want the relay to add a static fallback IP
on `eth0` before broadcasting.)*
