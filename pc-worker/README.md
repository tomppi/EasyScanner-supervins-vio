# EasyScanner PC CUDA Worker (`pc-worker/`)

Offloads all heavy post-scan reconstruction from the phone to a CUDA PC (default: TOMPPIX RTX 3060 Ti at `http://192.168.3.18:8785`) while keeping an instant raw VIO laser preview on the phone.

## Pipeline Stages (CUDA)

- **Laser-Only & Fusion modes:**
  1. Loads lossless `ba_snapshot.bin` exported by the phone (100% of UW/Wide keyframes, zero KF thinning).
  2. Runs FP32 `896x672` RaCo + ALIKED-n16 extraction + **Pure ALL-pairs LightGlue+** (`raco_aliked_lightglue.pth`) on CUDA.
  3. Runs EasyScanner's exact C++ 6-DoF Global BA (`offline_global_raco_ba.h`) + Full-Scan Laser Depth Coupling (Upgrade #1) + full-image ZNCC refinement.
  4. Applies 6-DoF SE(3) residual knots to `frames.csv` & `splat_session.json`.
  5. Runs session-only 3-DoF rigid laser plane refinement anchored to BA 3D landmarks.
  6. Runs EasyScanner's exact C++ 2-stage coarse→fine Cross-Sweep Laser P2Pl (`laser_post_ba_refiner.h`).
  7. Exports crisp metric binary `.ply` (`laser-only.ply` / `fusion-cloud.ply` with HD photo RGB coloring in Fusion mode).
- **Splat mode:**
  1. Runs the same CUDA 6-DoF Global BA to polish `splat_session.json`.
  2. Trains 3D Gaussian Splatting on CUDA via `gsplat`, exporting both `splat.ply` and `scene.splat`.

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
