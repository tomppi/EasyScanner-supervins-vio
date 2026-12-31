"""
CUDA-accelerated PyTorch inference for EasyScanner PC Worker:
  1. RaCo (cvg/RaCo) at 896x672 FP32 + vectorized GPU 3x3 NMS, subpixel softmax, and Cholesky 2x2 covariance
  2. ALIKED-n16 (Shiaoming/ALIKED) at 896x672 FP32 with exact DeformConv2d + SDDH sparse descriptors
  3. LightGlue+ (cvg/LightGlue raco_aliked_lightglue.pth) 9-layer 256-D 4-head transformer on CUDA FP16
     with dynamic unpadded N0 x N1 SDPA (FlashAttention / MemEfficient on RTX 3060 Ti: ~2-3 ms/pair!)

Never hides device state: exposes explicit `.device_label` (e.g. "CUDA: NVIDIA GeForce RTX 3060 Ti").
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.ops as tv_ops
    HAS_TV_DEFORM = hasattr(tv_ops, "deform_conv2d")
except Exception:
    tv_ops = None
    HAS_TV_DEFORM = False


# ==============================================================================
# Exact Zero-Border Bilinear Gather (matches export_offline_models.py & torchvision)
# ==============================================================================
def bilinear_sample_zero_border_nchw(
    feat: torch.Tensor,  # [1, C, H, W]
    px: torch.Tensor,    # [1, M] pixel coords in [0, W-1]
    py: torch.Tensor,    # [1, M] pixel coords in [0, H-1]
) -> torch.Tensor:
    _, C, H, W = feat.shape
    Hp = H + 3
    Wp = W + 3
    fp = F.pad(feat, (1, 2, 1, 2), mode="constant", value=0.0)
    fp_flat = fp[0].permute(1, 2, 0).reshape(Hp * Wp, C)

    sx = torch.clamp(px[0] + 1.0, 0.0, float(W + 1))
    sy = torch.clamp(py[0] + 1.0, 0.0, float(H + 1))

    x0_f = torch.floor(sx)
    y0_f = torch.floor(sy)
    wx = (sx - x0_f).unsqueeze(-1)
    wy = (sy - y0_f).unsqueeze(-1)

    x0 = x0_f.to(torch.long)
    y0 = y0_f.to(torch.long)
    x1 = x0 + 1
    y1 = y0 + 1

    v00 = fp_flat.index_select(0, y0 * Wp + x0)
    v01 = fp_flat.index_select(0, y0 * Wp + x1)
    v10 = fp_flat.index_select(0, y1 * Wp + x0)
    v11 = fp_flat.index_select(0, y1 * Wp + x1)

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return (top * (1.0 - wy) + bot * wy).unsqueeze(0)


# ==============================================================================
# 1. RaCo Backbone + Score + Cholesky Covariance Head (896x672 FP32)
# ==============================================================================
class RaCoConvBlockFused(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.selu(self.conv2(F.selu(self.conv1(x))))


class RaCoResBlockFused(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=True)
        self.match_dims = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(F.selu(self.conv1(x)))
        return F.selu(out + self.match_dims(x))


class ReflectConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, pad: int = 1, bias: bool = False):
        super().__init__()
        self.pad = pad
        self.conv = nn.Conv2d(in_c, out_c, k, 1, 0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return self.conv(x)


class RaCoNet(nn.Module):
    def __init__(self, H: int = 672, W: int = 896):
        super().__init__()
        assert H % 32 == 0 and W % 32 == 0
        self.H = H
        self.W = W
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.pool2 = nn.AvgPool2d(2, 2)
        self.pool4 = nn.AvgPool2d(4, 4)

        self.block1 = RaCoConvBlockFused(3, 16)
        self.block2 = RaCoResBlockFused(16, 32)
        self.block3 = RaCoResBlockFused(32, 64)
        self.block4 = RaCoResBlockFused(64, 128)

        self.conv1 = nn.Conv2d(16, 32, 1, 1, 0, bias=False)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1, bias=False)
        self.conv3 = nn.Conv2d(64, 32, 3, 1, 1, bias=False)
        self.conv4 = nn.Conv2d(128, 32, 3, 1, 1, bias=False)

        self.score_head = nn.Sequential(
            nn.Conv2d(128, 8, 1, 1, 0, bias=False),
            nn.SELU(),
            nn.Conv2d(8, 4, 3, 1, 1, bias=False),
            nn.SELU(),
            nn.Conv2d(4, 4, 3, 1, 1, bias=False),
            nn.SELU(),
            nn.Conv2d(4, 1, 3, 1, 1, bias=False),
        )

        self.cov_c0 = ReflectConv2d(128, 64, 3, 1, bias=False)
        self.cov_c1 = ReflectConv2d(64, 32, 3, 1, bias=False)
        self.cov_c2 = ReflectConv2d(32, 32, 3, 1, bias=False)
        self.cov_c3 = nn.Conv2d(32, 3, 1, 1, 0, bias=True)

        # RaCo ranker_head.0..9: 9 BN-fused ResBlocks (3->12, then 8x 12->12) + 5x5 reflect conv.
        # Takes ImageNet-normalized RGB input `x` (NOT x1234).
        self.rank_blocks = nn.ModuleList(
            [RaCoResBlockFused(3, 12)] + [RaCoResBlockFused(12, 12) for _ in range(8)]
        )
        self.rank_out = nn.Conv2d(12, 1, kernel_size=5, stride=1, padding=0, bias=True)
        self.has_ranker = False

    def load_checkpoint(self, ckpt_path: Path):
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        clean = {}
        for k, v in sd.items():
            parts = k.split(".")
            while parts and parts[0] in {"module", "_orig_mod", "extractor", "model"}:
                parts.pop(0)
            clean[".".join(parts)] = v

        def fuse_into(dst_conv: nn.Conv2d, prefix_c: str, prefix_bn: str):
            w = clean[f"{prefix_c}.weight"].float()
            b = clean.get(f"{prefix_c}.bias", torch.zeros(w.shape[0])).float()
            mean = clean[f"{prefix_bn}.running_mean"].float()
            var = clean[f"{prefix_bn}.running_var"].float()
            gamma = clean[f"{prefix_bn}.weight"].float()
            beta = clean[f"{prefix_bn}.bias"].float()
            scale = gamma / torch.sqrt(var + 1e-5)
            dst_conv.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
            dst_conv.bias.data.copy_((b - mean) * scale + beta)

        fuse_into(self.block1.conv1, "block1.conv1", "block1.bn1")
        fuse_into(self.block1.conv2, "block1.conv2", "block1.bn2")
        for bname in ("block2", "block3", "block4"):
            blk = getattr(self, bname)
            fuse_into(blk.conv1, f"{bname}.conv1", f"{bname}.bn1")
            fuse_into(blk.conv2, f"{bname}.conv2", f"{bname}.bn2")
            blk.match_dims.weight.data.copy_(clean[f"{bname}.match_dims.weight"])
            blk.match_dims.bias.data.copy_(clean[f"{bname}.match_dims.bias"])
        for cname in ("conv1", "conv2", "conv3", "conv4"):
            getattr(self, cname).weight.data.copy_(clean[f"{cname}.weight"])
        for idx in (0, 2, 4, 6):
            self.score_head[idx].weight.data.copy_(clean[f"score_head.{idx}.weight"])
        self.cov_c0.conv.weight.data.copy_(clean["covariance_estimator_head.0.weight"])
        self.cov_c1.conv.weight.data.copy_(clean["covariance_estimator_head.2.weight"])
        self.cov_c2.conv.weight.data.copy_(clean["covariance_estimator_head.4.weight"])
        self.cov_c3.weight.data.copy_(clean["covariance_estimator_head.6.weight"])
        self.cov_c3.bias.data.copy_(clean["covariance_estimator_head.6.bias"])

        if "ranker_head.0.conv1.weight" in clean and "ranker_head.9.weight" in clean:
            for i in range(9):
                blk = self.rank_blocks[i]
                fuse_into(blk.conv1, f"ranker_head.{i}.conv1", f"ranker_head.{i}.bn1")
                fuse_into(blk.conv2, f"ranker_head.{i}.conv2", f"ranker_head.{i}.bn2")
                blk.match_dims.weight.data.copy_(clean[f"ranker_head.{i}.match_dims.weight"])
                mb = clean.get(
                    f"ranker_head.{i}.match_dims.bias",
                    torch.zeros(blk.match_dims.out_channels, dtype=torch.float32),
                )
                blk.match_dims.bias.data.copy_(mb)
            self.rank_out.weight.data.copy_(clean["ranker_head.9.weight"])
            self.rank_out.bias.data.copy_(clean["ranker_head.9.bias"])
            self.has_ranker = True
        else:
            self.has_ranker = False

    def forward_with_rank(
        self, x_nchw: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        # x_nchw: [1, 3, H, W] in [0, 1] (H, W multiples of 32)
        H, W = int(x_nchw.shape[2]), int(x_nchw.shape[3])
        x = (x_nchw - self.mean) / self.std
        x1 = self.block1(x)
        x2 = self.block2(self.pool2(x1))
        x3 = self.block3(self.pool4(x2))
        x4 = self.block4(self.pool4(x3))

        f1 = F.selu(self.conv1(x1))
        f2 = F.selu(self.conv2(x2))
        f3 = F.selu(self.conv3(x3))
        f4 = F.selu(self.conv4(x4))
        del x1, x2, x3, x4

        f2_up = F.interpolate(f2, size=(H, W), mode="bilinear", align_corners=True)
        f3_up = F.interpolate(f3, size=(H, W), mode="bilinear", align_corners=True)
        f4_up = F.interpolate(f4, size=(H, W), mode="bilinear", align_corners=True)
        x1234 = torch.cat([f1, f2_up, f3_up, f4_up], dim=1)
        del f1, f2, f3, f4, f2_up, f3_up, f4_up

        raw_score = self.score_head(x1234)  # [1, 1, H, W]
        c = F.leaky_relu(self.cov_c0(x1234), 0.01)
        del x1234
        c = F.leaky_relu(self.cov_c1(c), 0.01)
        c = F.leaky_relu(self.cov_c2(c), 0.01)
        chol_raw = self.cov_c3(c)
        del c
        l11 = F.softplus(chol_raw[:, 0:1])
        l21 = chol_raw[:, 1:2]
        l22 = F.softplus(chol_raw[:, 2:3])
        chol = torch.cat([l11, l21, l22], dim=1)  # [1, 3, H, W]

        rank_map: Optional[torch.Tensor] = None
        if self.has_ranker:
            # Ranker head takes normalized RGB input `x`, NOT `x1234`.
            r = x
            for blk in self.rank_blocks:
                r = blk(r)
            rank_map = self.rank_out(F.pad(r, (2, 2, 2, 2), mode="reflect"))
        return raw_score, chol, rank_map

    def forward(self, x_nchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_nchw: [1, 3, H, W] in [0, 1] (H, W multiples of 32)
        H, W = int(x_nchw.shape[2]), int(x_nchw.shape[3])
        x = (x_nchw - self.mean) / self.std
        x1 = self.block1(x)
        x2 = self.block2(self.pool2(x1))
        x3 = self.block3(self.pool4(x2))
        x4 = self.block4(self.pool4(x3))

        f1 = F.selu(self.conv1(x1))
        f2 = F.selu(self.conv2(x2))
        f3 = F.selu(self.conv3(x3))
        f4 = F.selu(self.conv4(x4))
        del x1, x2, x3, x4

        f2_up = F.interpolate(f2, size=(H, W), mode="bilinear", align_corners=True)
        f3_up = F.interpolate(f3, size=(H, W), mode="bilinear", align_corners=True)
        f4_up = F.interpolate(f4, size=(H, W), mode="bilinear", align_corners=True)
        x1234 = torch.cat([f1, f2_up, f3_up, f4_up], dim=1)
        del f1, f2, f3, f4, f2_up, f3_up, f4_up

        raw_score = self.score_head(x1234)  # [1, 1, H, W]
        c = F.leaky_relu(self.cov_c0(x1234), 0.01)
        del x1234
        c = F.leaky_relu(self.cov_c1(c), 0.01)
        c = F.leaky_relu(self.cov_c2(c), 0.01)
        chol_raw = self.cov_c3(c)
        l11 = F.softplus(chol_raw[:, 0:1])
        l21 = chol_raw[:, 1:2]
        l22 = F.softplus(chol_raw[:, 2:3])
        chol = torch.cat([l11, l21, l22], dim=1)  # [1, 3, H, W]
        return raw_score, chol


# ==============================================================================
# 2. ALIKED-n16 Descriptor Network (896x672 FP32, exact DeformConv2d + SDDH)
# ==============================================================================
class DeformConv3x3(nn.Module):
    def __init__(self, in_c: int, out_c: int, H: int, W: int):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.H = H
        self.W = W
        self.max_offset = max(H, W) / 4.0
        self.offset_conv = nn.Conv2d(in_c, 18, kernel_size=3, stride=1, padding=1, bias=True)
        self.regular_weight = nn.Parameter(torch.empty(out_c, in_c, 3, 3))
        self.regular_bias = nn.Parameter(torch.zeros(out_c))

        # Precompute fallback grid if torchvision.ops.deform_conv2d is unavailable.
        ys = torch.arange(H, dtype=torch.float32)
        xs = torch.arange(W, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_y = [gy + float(ky) for ky in (-1, 0, 1) for kx in (-1, 0, 1)]
        base_x = [gx + float(kx) for ky in (-1, 0, 1) for kx in (-1, 0, 1)]
        self.register_buffer("base_y", torch.stack(base_y, dim=0).reshape(1, 9 * H * W))
        self.register_buffer("base_x", torch.stack(base_x, dim=0).reshape(1, 9 * H * W))

    def load_from_dcn_bn(self, sd: dict, dcn_prefix: str, bn_prefix: str):
        self.offset_conv.weight.data.copy_(sd[f"{dcn_prefix}.offset_conv.weight"])
        self.offset_conv.bias.data.copy_(sd[f"{dcn_prefix}.offset_conv.bias"])
        w_reg = sd[f"{dcn_prefix}.regular_conv.weight"].float()
        b_reg = sd.get(f"{dcn_prefix}.regular_conv.bias", torch.zeros(self.out_c)).float()
        mean = sd[f"{bn_prefix}.running_mean"].float()
        var = sd[f"{bn_prefix}.running_var"].float()
        gamma = sd[f"{bn_prefix}.weight"].float()
        beta = sd[f"{bn_prefix}.bias"].float()
        scale = gamma / torch.sqrt(var + 1e-5)
        self.regular_weight.data.copy_(w_reg * scale.view(-1, 1, 1, 1))
        self.regular_bias.data.copy_((b_reg - mean) * scale + beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H_cur, W_cur = int(x.shape[2]), int(x.shape[3])
        max_off = max(H_cur, W_cur) / 4.0
        off = self.offset_conv(x).clamp(-max_off, max_off)
        if HAS_TV_DEFORM:
            return tv_ops.deform_conv2d(x, off, self.regular_weight, self.regular_bias, padding=1)
        if H_cur == self.H and W_cur == self.W:
            base_x, base_y = self.base_x, self.base_y
        else:
            ys = torch.arange(H_cur, dtype=torch.float32, device=x.device)
            xs = torch.arange(W_cur, dtype=torch.float32, device=x.device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            base_y = torch.stack([gy + float(ky) for ky in (-1, 0, 1) for kx in (-1, 0, 1)], dim=0).reshape(1, 9 * H_cur * W_cur)
            base_x = torch.stack([gx + float(kx) for ky in (-1, 0, 1) for kx in (-1, 0, 1)], dim=0).reshape(1, 9 * H_cur * W_cur)
        dy = off[:, 0::2].reshape(1, 9 * H_cur * W_cur)
        dx = off[:, 1::2].reshape(1, 9 * H_cur * W_cur)
        sampled = bilinear_sample_zero_border_nchw(x, base_x + dx, base_y + dy)
        sampled = sampled.reshape(1, 9, H_cur, W_cur, self.in_c).permute(0, 1, 4, 2, 3).reshape(
            1, 9 * self.in_c, H_cur, W_cur
        )
        w1 = self.regular_weight.reshape(self.out_c, self.in_c, 9).permute(0, 2, 1).reshape(
            self.out_c, 9 * self.in_c, 1, 1
        )
        return F.conv2d(sampled, w1, self.regular_bias)


class AlikedDcnResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, H: int, W: int):
        super().__init__()
        self.conv1 = DeformConv3x3(in_c, out_c, H, W)
        self.conv2 = DeformConv3x3(out_c, out_c, H, W)
        self.downsample = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=True)

    def load_from_sd(self, sd: dict, prefix: str):
        self.conv1.load_from_dcn_bn(sd, f"{prefix}.conv1", f"{prefix}.bn1")
        self.conv2.load_from_dcn_bn(sd, f"{prefix}.conv2", f"{prefix}.bn2")
        self.downsample.weight.data.copy_(sd[f"{prefix}.downsample.weight"])
        self.downsample.bias.data.copy_(sd[f"{prefix}.downsample.bias"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(F.selu(self.conv1(x)))
        return F.selu(out + self.downsample(x))


class AlikedDescNet(nn.Module):
    def __init__(self, H: int = 672, W: int = 896):
        super().__init__()
        assert H % 32 == 0 and W % 32 == 0
        self.H = H
        self.W = W
        self.dim = 128
        self.max_offset = max(H, W) / 4.0

        self.pool2 = nn.AvgPool2d(2, 2)
        self.pool4 = nn.AvgPool2d(4, 4)

        self.block1 = RaCoConvBlockFused(3, 16)
        self.block2 = RaCoResBlockFused(16, 32)
        self.block3 = AlikedDcnResBlock(32, 64, H // 8, W // 8)
        self.block4 = AlikedDcnResBlock(64, 128, H // 32, W // 32)

        self.conv1 = nn.Conv2d(16, 32, 1, 1, 0, bias=False)
        self.conv2 = nn.Conv2d(32, 32, 1, 1, 0, bias=False)
        self.conv3 = nn.Conv2d(64, 32, 1, 1, 0, bias=False)
        self.conv4 = nn.Conv2d(128, 32, 1, 1, 0, bias=False)

        self.sddh_off1 = nn.Linear(9 * 128, 32, bias=True)
        self.sddh_off2 = nn.Linear(32, 32, bias=True)
        self.sddh_sf = nn.Linear(128, 128, bias=False)
        self.sddh_agg = nn.Linear(16 * 128, 128, bias=False)

        p_dx = [dx for dy in (0, 1, 2) for dx in (0, 1, 2)]
        p_dy = [dy for dy in (0, 1, 2) for dx in (0, 1, 2)]
        self.register_buffer("patch_dx", torch.tensor(p_dx, dtype=torch.long).view(1, 9))
        self.register_buffer("patch_dy", torch.tensor(p_dy, dtype=torch.long).view(1, 9))

    def load_checkpoint(self, ckpt_path: Path):
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

        def fuse_into(dst_conv: nn.Conv2d, prefix_c: str, prefix_bn: str):
            w = sd[f"{prefix_c}.weight"].float()
            b = sd.get(f"{prefix_c}.bias", torch.zeros(w.shape[0])).float()
            mean = sd[f"{prefix_bn}.running_mean"].float()
            var = sd[f"{prefix_bn}.running_var"].float()
            gamma = sd[f"{prefix_bn}.weight"].float()
            beta = sd[f"{prefix_bn}.bias"].float()
            scale = gamma / torch.sqrt(var + 1e-5)
            dst_conv.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
            dst_conv.bias.data.copy_((b - mean) * scale + beta)

        fuse_into(self.block1.conv1, "block1.conv1", "block1.bn1")
        fuse_into(self.block1.conv2, "block1.conv2", "block1.bn2")
        fuse_into(self.block2.conv1, "block2.conv1", "block2.bn1")
        fuse_into(self.block2.conv2, "block2.conv2", "block2.bn2")
        self.block2.match_dims.weight.data.copy_(sd["block2.downsample.weight"])
        self.block2.match_dims.bias.data.copy_(sd["block2.downsample.bias"])
        self.block3.load_from_sd(sd, "block3")
        self.block4.load_from_sd(sd, "block4")
        for cname in ("conv1", "conv2", "conv3", "conv4"):
            getattr(self, cname).weight.data.copy_(sd[f"{cname}.weight"])

        w_off1 = sd["desc_head.offset_conv.0.weight"].float()
        self.sddh_off1.weight.data.copy_(w_off1.reshape(32, 128, 9).permute(0, 2, 1).reshape(32, 9 * 128))
        self.sddh_off1.bias.data.copy_(sd["desc_head.offset_conv.0.bias"].float())
        self.sddh_off2.weight.data.copy_(sd["desc_head.offset_conv.2.weight"].float().reshape(32, 32))
        self.sddh_off2.bias.data.copy_(sd["desc_head.offset_conv.2.bias"].float())
        self.sddh_sf.weight.data.copy_(sd["desc_head.sf_conv.weight"].float().reshape(128, 128))
        agg = sd["desc_head.agg_weights"].float()
        self.sddh_agg.weight.data.copy_(agg.permute(2, 0, 1).reshape(128, 16 * 128))

    def forward(self, x_nchw: torch.Tensor, kpts_xy: torch.Tensor) -> torch.Tensor:
        # x_nchw: [1, 3, H, W] in [0, 1] (H, W multiples of 32), kpts_xy: [K, 2]
        K = kpts_xy.shape[0]
        if K == 0:
            return torch.empty((0, self.dim), device=x_nchw.device, dtype=torch.float32)

        H, W = int(x_nchw.shape[2]), int(x_nchw.shape[3])
        max_off = max(H, W) / 4.0

        x1 = self.block1(x_nchw)
        x2 = self.block2(self.pool2(x1))
        x3 = self.block3(self.pool4(x2))
        x4 = self.block4(self.pool4(x3))

        f1 = F.selu(self.conv1(x1))
        f2 = F.selu(self.conv2(x2))
        f3 = F.selu(self.conv3(x3))
        f4 = F.selu(self.conv4(x4))
        del x1, x2, x3, x4

        f2_up = F.interpolate(f2, size=(H, W), mode="bilinear", align_corners=True)
        f3_up = F.interpolate(f3, size=(H, W), mode="bilinear", align_corners=True)
        f4_up = F.interpolate(f4, size=(H, W), mode="bilinear", align_corners=True)
        x1234 = torch.cat([f1, f2_up, f3_up, f4_up], dim=1)
        del f1, f2, f3, f4, f2_up, f3_up, f4_up
        feat_map = x1234 / torch.sqrt(torch.sum(x1234 * x1234, dim=1, keepdim=True) + 1e-12)
        del x1234

        kx_int = torch.floor(kpts_xy[:, 0]).to(torch.long)
        ky_int = torch.floor(kpts_xy[:, 1]).to(torch.long)
        cx = torch.clamp(kx_int - 1, 0, W - 4).unsqueeze(1)
        cy = torch.clamp(ky_int - 1, 0, H - 4).unsqueeze(1)
        idx_3x3 = ((cy + self.patch_dy) * W + (cx + self.patch_dx)).reshape(K * 9)

        fm_flat = feat_map[0].permute(1, 2, 0).reshape(H * W, self.dim)
        patches = fm_flat.index_select(0, idx_3x3).reshape(K, 9 * self.dim)

        off = torch.clamp(self.sddh_off2(F.selu(self.sddh_off1(patches))), -max_off, max_off)
        sample_x = (kpts_xy[:, 0:1] + off[:, 0:16]).reshape(1, K * 16)
        sample_y = (kpts_xy[:, 1:2] + off[:, 16:32]).reshape(1, K * 16)
        sampled = bilinear_sample_zero_border_nchw(feat_map, sample_x, sample_y).reshape(K, 16, self.dim)
        del feat_map, fm_flat

        sf = F.selu(self.sddh_sf(sampled))
        descs = self.sddh_agg(sf.reshape(K, 16 * self.dim))
        return descs / torch.sqrt(torch.sum(descs * descs, dim=-1, keepdim=True) + 1e-12)


# ==============================================================================
# 3. Dynamic-Length CUDA LightGlue+ (9-layer 256-D 4-head with SDPA)
# ==============================================================================
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    b, h, k, d = x.shape
    xr = x.reshape(b, h, k, d // 2, 2)
    return torch.stack((-xr[..., 1], xr[..., 0]), dim=-1).reshape(b, h, k, d)


class LGSelfBlock(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.Wqkv = nn.Linear(dim, 3 * dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.ffn = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim),
            nn.LayerNorm(2 * dim, elementwise_affine=True),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x: torch.Tensor, cos_e: torch.Tensor, sin_e: torch.Tensor) -> torch.Tensor:
        B, K, _ = x.shape
        qkv = self.Wqkv(x).reshape(B, K, self.heads, self.head_dim, 3).permute(0, 2, 1, 3, 4)
        q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]
        q = q * cos_e + _rotate_half(q) * sin_e
        k = k * cos_e + _rotate_half(k) * sin_e
        ctx = F.scaled_dot_product_attention(q, k, v)
        msg = self.out_proj(ctx.permute(0, 2, 1, 3).reshape(B, K, self.dim))
        return x + self.ffn(torch.cat([x, msg], dim=-1))


class LGCrossBlock(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.to_qk = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.ffn = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim),
            nn.LayerNorm(2 * dim, elementwise_affine=True),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K0, _ = x0.shape
        K1 = x1.shape[1]
        qk0 = self.to_qk(x0).reshape(B, K0, self.heads, self.head_dim).permute(0, 2, 1, 3)
        qk1 = self.to_qk(x1).reshape(B, K1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v0 = self.to_v(x0).reshape(B, K0, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v1 = self.to_v(x1).reshape(B, K1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        m0 = self.to_out(F.scaled_dot_product_attention(qk0, qk1, v1).permute(0, 2, 1, 3).reshape(B, K0, self.dim))
        m1 = self.to_out(F.scaled_dot_product_attention(qk1, qk0, v0).permute(0, 2, 1, 3).reshape(B, K1, self.dim))
        return x0 + self.ffn(torch.cat([x0, m0], dim=-1)), x1 + self.ffn(torch.cat([x1, m1], dim=-1))


class LightGluePlusNet(nn.Module):
    def __init__(self, n_layers: int = 9, input_dim: int = 128, dim: int = 256, heads: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.dim = dim
        self.input_proj = nn.Linear(input_dim, dim, bias=True)
        self.self_blocks = nn.ModuleList([LGSelfBlock(dim, heads) for _ in range(n_layers)])
        self.cross_blocks = nn.ModuleList([LGCrossBlock(dim, heads) for _ in range(n_layers)])
        self.final_projs = nn.ModuleList([nn.Linear(dim, dim, bias=True) for _ in range(n_layers)])
        self.matchabilities = nn.ModuleList([nn.Linear(dim, 1, bias=True) for _ in range(n_layers)])
        self.token_confs = nn.ModuleList([nn.Linear(dim, 1, bias=True) for _ in range(n_layers - 1)])
        self.inv_d_quarter = float(dim ** -0.25)
        self.register_buffer("wr", torch.zeros(32, 2))
        self.register_buffer(
            "conf_thresholds",
            torch.tensor([0.8 + 0.1 * math.exp(-4.0 * i / n_layers) for i in range(n_layers)], dtype=torch.float32),
        )
        self.has_adaptive_heads = False
        self.last_stop_layer = n_layers

    @property
    def final_proj(self) -> nn.Linear:
        return self.final_projs[-1]

    @property
    def matchability(self) -> nn.Linear:
        return self.matchabilities[-1]

    def load_checkpoint(self, ckpt_path: Path):
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        for i in range(self.n_layers):
            sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn"): v for k, v in sd.items()}
            sd = {k.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
        self.input_proj.weight.data.copy_(sd["input_proj.weight"])
        self.input_proj.bias.data.copy_(sd["input_proj.bias"])
        all_adaptive = True
        for i in range(self.n_layers):
            sb = self.self_blocks[i]
            sp = f"transformers.{i}.self_attn"
            sb.Wqkv.weight.data.copy_(sd[f"{sp}.Wqkv.weight"])
            sb.Wqkv.bias.data.copy_(sd[f"{sp}.Wqkv.bias"])
            sb.out_proj.weight.data.copy_(sd[f"{sp}.out_proj.weight"])
            sb.out_proj.bias.data.copy_(sd[f"{sp}.out_proj.bias"])
            for fi in (0, 1, 3):
                sb.ffn[fi].weight.data.copy_(sd[f"{sp}.ffn.{fi}.weight"])
                sb.ffn[fi].bias.data.copy_(sd[f"{sp}.ffn.{fi}.bias"])
            cb = self.cross_blocks[i]
            cp = f"transformers.{i}.cross_attn"
            cb.to_qk.weight.data.copy_(sd[f"{cp}.to_qk.weight"])
            cb.to_qk.bias.data.copy_(sd[f"{cp}.to_qk.bias"])
            cb.to_v.weight.data.copy_(sd[f"{cp}.to_v.weight"])
            cb.to_v.bias.data.copy_(sd[f"{cp}.to_v.bias"])
            cb.to_out.weight.data.copy_(sd[f"{cp}.to_out.weight"])
            cb.to_out.bias.data.copy_(sd[f"{cp}.to_out.bias"])
            for fi in (0, 1, 3):
                cb.ffn[fi].weight.data.copy_(sd[f"{cp}.ffn.{fi}.weight"])
                cb.ffn[fi].bias.data.copy_(sd[f"{cp}.ffn.{fi}.bias"])
            if f"log_assignment.{i}.final_proj.weight" in sd:
                self.final_projs[i].weight.data.copy_(sd[f"log_assignment.{i}.final_proj.weight"])
                self.final_projs[i].bias.data.copy_(sd[f"log_assignment.{i}.final_proj.bias"])
                self.matchabilities[i].weight.data.copy_(sd[f"log_assignment.{i}.matchability.weight"])
                self.matchabilities[i].bias.data.copy_(sd[f"log_assignment.{i}.matchability.bias"])
            else:
                all_adaptive = False
            if i < self.n_layers - 1:
                if f"token_confidence.{i}.token.0.weight" in sd:
                    self.token_confs[i].weight.data.copy_(sd[f"token_confidence.{i}.token.0.weight"])
                    self.token_confs[i].bias.data.copy_(sd[f"token_confidence.{i}.token.0.bias"])
                else:
                    all_adaptive = False
        last = self.n_layers - 1
        if f"log_assignment.{last}.final_proj.weight" in sd:
            self.final_projs[last].weight.data.copy_(sd[f"log_assignment.{last}.final_proj.weight"])
            self.final_projs[last].bias.data.copy_(sd[f"log_assignment.{last}.final_proj.bias"])
            self.matchabilities[last].weight.data.copy_(sd[f"log_assignment.{last}.matchability.weight"])
            self.matchabilities[last].bias.data.copy_(sd[f"log_assignment.{last}.matchability.bias"])
        self.wr.data.copy_(sd["posenc.Wr.weight"].float())
        if "confidence_thresholds" in sd:
            self.conf_thresholds.data.copy_(sd["confidence_thresholds"].float())
        self.has_adaptive_heads = all_adaptive

    def _rope(self, kpts_xy: torch.Tensor, W: int, H: int) -> Tuple[torch.Tensor, torch.Tensor]:
        shift = torch.tensor([W * 0.5, H * 0.5], device=kpts_xy.device, dtype=torch.float32)
        scale = float(max(W, H)) * 0.5
        # Pixel-center (0..W-1) -> LightGlue corner-origin (+0.5) matching OfflineRacoAlikedLg.
        kn = (kpts_xy + 0.5 - shift) / scale
        proj = kn @ self.wr.t()  # [N, 32]
        cos_v = torch.cos(proj).repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(0)  # [1, 1, N, 64]
        sin_v = torch.sin(proj).repeat_interleave(2, dim=-1).unsqueeze(0).unsqueeze(0)
        return cos_v, sin_v

    def match_pair(
        self,
        kp0: torch.Tensor,    # [N0, 2]
        desc0: torch.Tensor,  # [N0, 128]
        kp1: torch.Tensor,    # [N1, 2]
        desc1: torch.Tensor,  # [N1, 128]
        W: int,
        H: int,
        thresh: float = 0.10,
        use_fp16: bool = True,
        depth_confidence: float = 0.78,
        width_confidence: float = -1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        m, n = kp0.shape[0], kp1.shape[0]
        cos0, sin0 = self._rope(kp0, W, H)
        cos1, sin1 = self._rope(kp1, W, H)
        # Early-exit ONLY by default (width_confidence=-1.0); point pruning is 27% slower on RTX 3060 Ti.
        do_early = self.has_adaptive_heads and depth_confidence > 0.0
        do_prune = self.has_adaptive_heads and width_confidence > 0.0
        ind0 = torch.arange(m, device=kp0.device) if do_prune else None
        ind1 = torch.arange(n, device=kp1.device) if do_prune else None
        prune_min = 256

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if (use_fp16 and desc0.is_cuda)
            else torch.amp.autocast("cpu", enabled=False)
        )
        stop_layer = self.n_layers - 1
        with amp_ctx:
            x0 = self.input_proj(desc0.unsqueeze(0))
            x1 = self.input_proj(desc1.unsqueeze(0))
            for i in range(self.n_layers):
                if x0.shape[1] == 0 or x1.shape[1] == 0:
                    stop_layer = i
                    break
                x0 = self.self_blocks[i](x0, cos0, sin0)
                x1 = self.self_blocks[i](x1, cos1, sin1)
                x0, x1 = self.cross_blocks[i](x0, x1)
                if i == self.n_layers - 1:
                    stop_layer = i
                    break
                tok0 = tok1 = None
                if do_early:
                    tok0 = torch.sigmoid(self.token_confs[i](x0)[0, :, 0]).float()
                    tok1 = torch.sigmoid(self.token_confs[i](x1)[0, :, 0]).float()
                    th_i = float(self.conf_thresholds[i].item())
                    n_not_conf = int((tok0 < th_i).sum().item() + (tok1 < th_i).sum().item())
                    ratio_conf = 1.0 - n_not_conf / float(m + n)
                    if ratio_conf > depth_confidence:
                        stop_layer = i
                        break
                if do_prune and ind0 is not None and ind1 is not None:
                    th_i = float(self.conf_thresholds[i].item())
                    if x0.shape[1] > prune_min:
                        sc0 = torch.sigmoid(self.matchabilities[i](x0)[0, :, 0]).float()
                        keep0 = sc0 > (1.0 - width_confidence)
                        if tok0 is not None:
                            keep0 = keep0 | (tok0 <= th_i)
                        k0_idx = torch.where(keep0)[0]
                        if k0_idx.numel() < x0.shape[1]:
                            ind0 = ind0.index_select(0, k0_idx)
                            x0 = x0.index_select(1, k0_idx)
                            cos0 = cos0.index_select(2, k0_idx)
                            sin0 = sin0.index_select(2, k0_idx)
                    if x1.shape[1] > prune_min:
                        sc1 = torch.sigmoid(self.matchabilities[i](x1)[0, :, 0]).float()
                        keep1 = sc1 > (1.0 - width_confidence)
                        if tok1 is not None:
                            keep1 = keep1 | (tok1 <= th_i)
                        k1_idx = torch.where(keep1)[0]
                        if k1_idx.numel() < x1.shape[1]:
                            ind1 = ind1.index_select(0, k1_idx)
                            x1 = x1.index_select(1, k1_idx)
                            cos1 = cos1.index_select(2, k1_idx)
                            sin1 = sin1.index_select(2, k1_idx)

            self.last_stop_layer = stop_layer + 1
            if x0.shape[1] == 0 or x1.shape[1] == 0:
                return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)

            head_idx = stop_layer if self.has_adaptive_heads else (self.n_layers - 1)
            m0 = self.final_projs[head_idx](x0) * self.inv_d_quarter
            m1 = self.final_projs[head_idx](x1) * self.inv_d_quarter
            sim = torch.matmul(m0, m1.transpose(-1, -2))[0].float()  # [N0, N1]
            z0 = self.matchabilities[head_idx](x0)[0, :, 0].float()   # [N0]
            z1 = self.matchabilities[head_idx](x1)[0, :, 0].float()   # [N1]

        # Exact FP32 log-double-softmax + mutual-NN filter + 2nd-best margin score on GPU.
        ls0 = F.log_softmax(sim, dim=1)
        ls1 = F.log_softmax(sim, dim=0)
        log_p = ls0 + ls1 + F.logsigmoid(z0).unsqueeze(1) + F.logsigmoid(z1).unsqueeze(0)
        m0_idx = torch.argmax(log_p, dim=1)
        m1_idx = torch.argmax(log_p, dim=0)
        arange0 = torch.arange(log_p.shape[0], device=log_p.device)
        scores0 = torch.exp(log_p[arange0, m0_idx])
        mutual = (m1_idx[m0_idx] == arange0) & (scores0 >= thresh)
        idx0 = arange0[mutual]
        idx1 = m0_idx[mutual]
        if idx0.numel() == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)

        sc = scores0[mutual]
        if log_p.shape[0] >= 2 and log_p.shape[1] >= 2:
            top2_row = torch.topk(log_p.index_select(0, idx0), k=2, dim=1).values
            top2_col = torch.topk(log_p.index_select(1, idx1), k=2, dim=0).values
            p2 = torch.maximum(torch.exp(top2_row[:, 1]), torch.exp(top2_col[1, :]))
            rel_margin = (sc - p2) / torch.clamp(sc, min=1e-6)
            margin_boost = torch.clamp(rel_margin, 0.4, 1.0)
            sc_eff = sc * margin_boost
        else:
            sc_eff = sc

        # Sort descending by effective confidence score (unlocks PoseLib PROSAC).
        order = torch.argsort(sc_eff, descending=True)
        o0 = idx0[order]
        o1 = idx1[order]
        if do_prune and ind0 is not None and ind1 is not None:
            o0 = ind0.index_select(0, o0)
            o1 = ind1.index_select(0, o1)
        pairs = torch.stack([o0, o1], dim=1).to(torch.int32).cpu().numpy()
        return pairs, sc_eff[order].to(torch.float32).cpu().numpy()


# ==============================================================================
# High-Level CUDA Engine Wrapper
# ==============================================================================
class CudaOfflineBaModels:
    IMG_W = 896
    IMG_H = 672

    def __init__(self, weights_dir: Path, device: Optional[str] = None):
        self.weights_dir = Path(weights_dir)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            idx = self.device.index or 0
            props = torch.cuda.get_device_properties(idx)
            self.gpu_name = props.name
            self.vram_gb = round(props.total_memory / (1024 ** 3), 2)
            self.device_label = f"CUDA: {self.gpu_name}"
        else:
            self.gpu_name = "CPU"
            self.vram_gb = 0.0
            self.device_label = "CPU (no CUDA GPU)"

        self.raco_path = self.weights_dir / "raco.pth"
        self.aliked_path = self.weights_dir / "aliked-n16.pth"
        self.lg_path = self.weights_dir / "raco_aliked_lightglue.pth"
        self._loaded = False
        self.raco: Optional[RaCoNet] = None
        self.aliked: Optional[AlikedDescNet] = None
        self.lg: Optional[LightGluePlusNet] = None
        self.lg_depth_confidence: float = 0.78
        self.lg_width_confidence: float = -1.0  # Keep disabled: pruning is 27% slower on RTX 3060 Ti.
        self.ranker_pool_size: int = 2048

    def weights_exist(self) -> bool:
        return self.raco_path.is_file() and self.aliked_path.is_file() and self.lg_path.is_file()

    def ensure_loaded(self):
        if self._loaded:
            return
        if not self.weights_exist():
            raise FileNotFoundError(
                f"Missing PyTorch weights in {self.weights_dir} "
                "(need raco.pth, aliked-n16.pth, raco_aliked_lightglue.pth)"
            )
        raco = RaCoNet(H=self.IMG_H, W=self.IMG_W)
        raco.load_checkpoint(self.raco_path)
        raco.eval().to(self.device)

        aliked = AlikedDescNet(H=self.IMG_H, W=self.IMG_W)
        aliked.load_checkpoint(self.aliked_path)
        aliked.eval().to(self.device)

        lg = LightGluePlusNet()
        lg.load_checkpoint(self.lg_path)
        lg.eval().to(self.device)

        self.raco = raco
        self.aliked = aliked
        self.lg = lg
        self._loaded = True

    def unload(self):
        self.raco = None
        self.aliked = None
        self.lg = None
        self._loaded = False
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def extract_keyframe(
        self,
        luma_u8: np.ndarray,
        max_kp: int = 1536,
        border: int = 4,
        return_ranks: bool = False,
        ranker_pool: Optional[int] = None,
        target_wh: Optional[Tuple[int, int]] = None,
        reflect_pad_exact: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]:
        """
        Extracts up to `max_kp` RaCo keypoints + 2x2 covariances + 128-D ALIKED descriptors
        at `target_wh` (default 896x672 FP32; supports exact-4:3 1536x1152 for 1920x1440 Wide KFs
        and zero-resample reflect-padded 960x720->960x736 for UW KFs on hi-res >2048 scans),
        re-ranked with RaCo's `ranker_head` (when present in checkpoint), mapped cleanly to
        canonical 640x480 coordinates matching EasyScanner's C++ BA.
        """
        self.ensure_loaded()
        assert self.raco is not None and self.aliked is not None

        # Upload Y8 -> float32 [1, 1, Hsrc, Wsrc].
        t_gray = torch.from_numpy(luma_u8).to(self.device, dtype=torch.float32) * (1.0 / 255.0)
        t_gray = t_gray.unsqueeze(0).unsqueeze(0)
        H_src, W_src = int(t_gray.shape[2]), int(t_gray.shape[3])

        if target_wh is not None:
            W_eff, H_eff = int(target_wh[0]), int(target_wh[1])
        else:
            W_eff, H_eff = self.IMG_W, self.IMG_H

        if reflect_pad_exact and H_src == H_eff and W_src == W_eff:
            # Zero-resample native pixel grid: reflect-pad bottom/right only to next multiple of 32.
            W_net = ((W_eff + 31) // 32) * 32
            H_net = ((H_eff + 31) // 32) * 32
            if W_net != W_eff or H_net != H_eff:
                t_gray = F.pad(t_gray, (0, W_net - W_eff, 0, H_net - H_eff), mode="reflect")
        else:
            W_net = max(32, ((W_eff + 16) // 32) * 32)
            H_net = max(32, ((H_eff + 16) // 32) * 32)
            W_eff, H_eff = W_net, H_net
            if H_src != H_net or W_src != W_net:
                t_gray = F.interpolate(t_gray, size=(H_net, W_net), mode="bilinear", align_corners=False)

        x_rgb = t_gray.expand(1, 3, H_net, W_net).contiguous()

        score_map, chol_map, rank_map = self.raco.forward_with_rank(x_rgb)  # [1,1,Hn,Wn], [1,3,Hn,Wn], opt [1,1,Hn,Wn]

        # Vectorized GPU 3x3 NMS + optional ranker_head 2-stage selection + 3x3 temp=0.5 softmax sub-pixel!
        eff_border = max(int(border), int(round(border * W_eff / 896.0)))
        mx = F.max_pool2d(score_map, kernel_size=3, stride=1, padding=1)
        is_peak = (score_map == mx)[0, 0]
        is_peak[:eff_border, :] = False
        is_peak[H_eff - eff_border:, :] = False
        is_peak[:, :eff_border] = False
        is_peak[:, W_eff - eff_border:] = False

        ys, xs = torch.nonzero(is_peak, as_tuple=True)
        n_peaks = ys.numel()
        if n_peaks == 0:
            empty = (
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 128), dtype=np.float32),
            )
            return (*empty, np.empty((0,), dtype=np.float32)) if return_ranks else empty

        sc = score_map[0, 0, ys, xs]
        pool_target = self.ranker_pool_size if ranker_pool is None else int(ranker_pool)
        if rank_map is not None and pool_target > 0:
            pool_k = min(n_peaks, max(max_kp, pool_target))
            if n_peaks > pool_k:
                _, pool_i = torch.topk(sc, pool_k, sorted=False)
                ys = ys[pool_i]
                xs = xs[pool_i]
            rk = rank_map[0, 0, ys, xs]
            if ys.numel() > max_kp:
                _, top_r = torch.topk(rk, max_kp, sorted=True)
                ys = ys[top_r]
                xs = xs[top_r]
            else:
                ord_r = torch.argsort(rk, descending=True)
                ys = ys[ord_r]
                xs = xs[ord_r]
        else:
            if n_peaks > max_kp:
                _, top_i = torch.topk(sc, max_kp, sorted=True)
                ys = ys[top_i]
                xs = xs[top_i]
            else:
                order = torch.argsort(sc, descending=True)
                ys = ys[order]
                xs = xs[order]
        N = ys.numel()

        # Gather 3x3 patches for all N peaks at once on GPU.
        offs = torch.tensor([-1, 0, 1], device=self.device, dtype=torch.long)
        dy_g, dx_g = torch.meshgrid(offs, offs, indexing="ij")
        py3 = ys.unsqueeze(1) + dy_g.reshape(1, 9)  # [N, 9]
        px3 = xs.unsqueeze(1) + dx_g.reshape(1, 9)  # [N, 9]
        patches = score_map[0, 0, py3, px3].double()  # [N, 9]
        patches = patches - patches.max(dim=1, keepdim=True).values
        w = torch.exp(patches / 0.5)
        w = w / w.sum(dim=1, keepdim=True)
        w33 = w.reshape(N, 3, 3)
        sub_dx = (w33[:, :, 2] - w33[:, :, 0]).sum(dim=1).float()
        sub_dy = (w33[:, 2, :] - w33[:, 0, :]).sum(dim=1).float()
        fx = xs.float() + sub_dx
        fy = ys.float() + sub_dy
        kpts_hi = torch.stack([fx, fy], dim=1)  # [N, 2] in 896x672

        # Bilinear sample Cholesky covariance map at (fx, fy) on GPU.
        c_samp = bilinear_sample_zero_border_nchw(
            chol_map, fx.unsqueeze(0), fy.unsqueeze(0)
        )[0]  # [N, 3] -> l11, l21, l22
        l11, l21, l22 = c_samp[:, 0], c_samp[:, 1], c_samp[:, 2]
        sxx = l11 * l11
        sxy = l11 * l21
        syy = l21 * l21 + l22 * l22

        # Exact ALIKED-n16 descriptors at (fx, fy) in 896x672!
        descs = self.aliked(x_rgb, kpts_hi)  # [N, 128]

        # Pixel-center map (W_eff x H_eff) -> canonical 640x480 (exact match to OfflineRacoAlikedLg).
        sx = 640.0 / float(W_eff)
        sy = 480.0 / float(H_eff)
        kp_640 = torch.stack([(fx + 0.5) * sx - 0.5, (fy + 0.5) * sy - 0.5], dim=1)
        cov_640 = torch.stack([sxx * (sx * sx), sxy * (sx * sy), syy * (sy * sy)], dim=1)

        kp_np = kp_640.contiguous().cpu().numpy().astype(np.float32)
        cov_np = cov_640.contiguous().cpu().numpy().astype(np.float32)
        desc_np = descs.contiguous().cpu().numpy().astype(np.float32)
        if not return_ranks:
            return kp_np, cov_np, desc_np

        if rank_map is not None:
            rk_sub = bilinear_sample_zero_border_nchw(
                rank_map, fx.unsqueeze(0), fy.unsqueeze(0)
            )[0, :, 0]
            ranks = torch.sigmoid(rk_sub)
        else:
            ranks = torch.ones((N,), device=self.device, dtype=torch.float32)
        ranks_np = ranks.contiguous().cpu().numpy().astype(np.float32)
        return kp_np, cov_np, desc_np, ranks_np

    @torch.inference_mode()
    def extract_keyframe_with_ranks(
        self,
        luma_u8: np.ndarray,
        max_kp: int = 1536,
        border: int = 4,
        target_wh: Optional[Tuple[int, int]] = None,
        reflect_pad_exact: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extracts keypoints, covariances, ALIKED descriptors, and RaCo stability weights (`sigmoid(rank)`)."""
        res = self.extract_keyframe(
            luma_u8,
            max_kp=max_kp,
            border=border,
            return_ranks=True,
            target_wh=target_wh,
            reflect_pad_exact=reflect_pad_exact,
        )
        return res  # type: ignore[return-value]

    @torch.inference_mode()
    def match_lightglue_plus_with_scores(
        self,
        kp0: np.ndarray,
        desc0: np.ndarray,
        kp1: np.ndarray,
        desc1: np.ndarray,
        cam_w: int = 640,
        cam_h: int = 480,
        thresh: float = 0.10,
        depth_confidence: Optional[float] = None,
        width_confidence: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Adaptive LightGlue+ matching on CUDA (early-exit enabled, pruning disabled by default).
        Returns `(pairs [M, 2] int32, scores [M] float32)` sorted descending by score for PROSAC.
        """
        self.ensure_loaded()
        assert self.lg is not None
        if len(kp0) < 4 or len(kp1) < 4:
            return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)
        dc = self.lg_depth_confidence if depth_confidence is None else float(depth_confidence)
        wc = self.lg_width_confidence if width_confidence is None else float(width_confidence)
        t_kp0 = torch.from_numpy(np.ascontiguousarray(kp0, dtype=np.float32)).to(self.device)
        t_d0 = torch.from_numpy(np.ascontiguousarray(desc0, dtype=np.float32)).to(self.device)
        t_kp1 = torch.from_numpy(np.ascontiguousarray(kp1, dtype=np.float32)).to(self.device)
        t_d1 = torch.from_numpy(np.ascontiguousarray(desc1, dtype=np.float32)).to(self.device)
        return self.lg.match_pair(
            t_kp0,
            t_d0,
            t_kp1,
            t_d1,
            W=cam_w,
            H=cam_h,
            thresh=thresh,
            use_fp16=True,
            depth_confidence=dc,
            width_confidence=wc,
        )

    @torch.inference_mode()
    def match_lightglue_plus(
        self,
        kp0: np.ndarray,
        desc0: np.ndarray,
        kp1: np.ndarray,
        desc1: np.ndarray,
        cam_w: int = 640,
        cam_h: int = 480,
        thresh: float = 0.10,
    ) -> np.ndarray:
        """Pure LightGlue+ matching on CUDA; returns [M, 2] int32 index pairs sorted descending by score."""
        pairs, _ = self.match_lightglue_plus_with_scores(
            kp0, desc0, kp1, desc1, cam_w=cam_w, cam_h=cam_h, thresh=thresh
        )
        return pairs


def resolve_weights_dir(explicit: Optional[str] = None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("EASYSCANNER_WEIGHTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    here = Path(__file__).resolve().parent
    candidates.append(here / "weights")
    candidates.append(Path.home() / "easyscanner-pc-worker" / "weights")
    for p in candidates:
        if (p / "raco.pth").is_file() and (p / "aliked-n16.pth").is_file() and (p / "raco_aliked_lightglue.pth").is_file():
            return p
    return candidates[0] if candidates else (here / "weights")
