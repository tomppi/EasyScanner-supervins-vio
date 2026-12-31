# EasyScanner PC CUDA Worker (`pc-worker/`)

Offloads heavy post-scan reconstruction, Live Pre-Scan 6-DoF BA Lock (`/prescan_ba`), Guided
Laser-Plane Calibration (`/calibrate_plane`), and interactive **Live Mesh / Live Cloud Studio**
streaming from the phone to a CUDA GPU PC (default port `8785`), while preserving raw unpolished
poses (`frames_raw.csv`) for one-tap **Reprocess on PC**.

## Pipeline Stages (CUDA)

- **Laser-Only & Fusion modes (`pipeline.py`, `trajectory.py`, `native/pc_worker_core.cpp`):**
  1. Loads lossless `ba_snapshot.bin` exported by the phone (`100%` of UW + Wide keyframes).
  2. Runs FP32 `RaCo + ALIKED-n16` (`1536×1152` Wide + zero-resample `960×720` UW on 4K sessions) +
     **Pure ALL-pairs LightGlue+** (`raco_aliked_lightglue.pth`) on CUDA.
  3. Runs EasyScanner's C++ 6-DoF Global BA (`offline_global_raco_ba.h`) + Full-Scan Laser Depth
     Coupling + full-image ZNCC refinement, then applies 6-DoF SE(3) residual knots.
  4. Runs the **480 Hz IMU MAP Pose De-Teleporter** (`imu_deteleport_frames_csv`) to remove
     frame-to-frame VIO jump teleports while staying anchored to Global BA poses.
  5. Runs session-only **C4 Laser Plane Refinement**, 2-stage coarse→fine **Cross-Sweep Laser P2Pl**,
     and **Wall-Balanced Per-Sweep Submap Alignment**.
  6. *(4K `> 2048` laser)* Runs **Global-Desk Brown-Conrady Lens Self-Calibration** (`dk1, dk2, dp1,
     dp2` + 3-DoF plane, `fx` locked `1.0`, strictly improvement-gated) to eliminate full-sensor
     radial lens bow.
  7. Runs **`S1+WB` Per-Frame 6-DoF Rigid Micro-Lock** (with translation-only true-null-space guard
     & inverse-`dt` `18–20 fps` temporal coupling on 4K captures) and exports reflection-cleaned
     metric binary `.ply` (`laser-only.ply` / `fusion-cloud.ply`) + `mesh_cache/`.
  8. Isolates clean `object-only.ply` (adaptive tabletop subtraction), then runs:
     - *(4K Industrial regime)* **3D Keyence-NCC Tangential Sweep Stitching** (with `|∇q8|`
       albedo-edge guard + 1-step P2Pl normal re-lock), **1-Fits-All Scale-Invariant Local-Density
       ISO 16610-31 Tukey-Biweight AnisoMLS** (`object-clean.ply`), and **Uniform `~36 µm` Direct
       Micro-Displacement + Bilateral Normal Polish** meshing (`object-mesh.ply` & Live Mesh Studio).
     - *(`<= 2048` standard regime — strictly invariant)* Zero-drop **1D Stripe + QuadMLS-Ray**
       denoising and **Screened Poisson** meshing.
- **Splat mode (`splat_trainer.py`):**
  1. Runs the same CUDA 6-DoF Global BA to polish `splat_session.json`.
  2. Trains 3D Gaussian Splatting on CUDA via `gsplat` (laser-seeded RGB+ED depth supervision),
     exporting both `splat.ply` and `scene.splat`.

## Install & Run on GPU Box

```bash
chmod +x native/build.sh install_gpu_box.sh
./install_gpu_box.sh
```

Required weights in `pc-worker/weights/`:
- `raco.pth`
- `aliked-n16.pth`
- `raco_aliked_lightglue.pth`

## Optional Wake-on-LAN Relay (Raspberry Pi)

```bash
python3 pi_wol_relay.py --port 8786 --mac b4:2e:99:f2:6a:35 --broadcast 10.42.0.255
```
