#!/usr/bin/env python3
"""Strictly parameter-matched k_max=5 classical control heads & wrappers for the k=5 spectrum audit.

Imports shared primitives (ChiralGate, GrappaGPS, GrappaGPS3DLite, fourier_basis,
layer_param_breakdown) directly from the core model modules in this directory.

Exact parameter budgets (latent_dim=32, num_harmonics=5 -> 10 Fourier outputs):
  - BoundedClassicalFourierHeadK5(mode='global', hidden=18): 1,149 params (+8 vs 1,141; +10 vs QFH 2-scalar 1,139)
  - BoundedClassicalFourierHeadK5(mode='dynamp', hidden=17): 1,152 params (+9 vs 1,143; +9 vs QFH DynAmp 1,143)
  - FourierMLPHeadK5(hidden=18):                             1,147 params (+8 vs 1,139; +4 vs QFH DynAmp 1,143)
  - FourierMLPHeadK5(hidden=17, sensitivity ablation):       1,103 params (-36 vs 1,139; same hidden width as k=6)
  - ClassicDynAmpFourierHeadK5(hidden=17):                   1,152 params (+9 vs 1,143)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_MODELS = Path(__file__).resolve().parent
BENCH_DIR = SRC_MODELS.parent
V2_SRC = SRC_MODELS / "v2_3dlite"

for p in (SRC_MODELS, V2_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from heads import ChiralGate
from model_3dlite import GrappaGPS3DLite
from models import GrappaGPS, fourier_basis
from rebuttal_models import layer_param_breakdown


class BoundedClassicalFourierHeadK5(nn.Module):
    """Classical K5 series before tanh (higher output orders possible) (global or dynamp)."""

    def __init__(
        self,
        latent_dim: int = 32,
        mode: str = "dynamp",
        num_harmonics: int = 5,
        hidden: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert mode in ("global", "dynamp")
        assert num_harmonics == 5, f"Expected num_harmonics=5, got {num_harmonics}"
        self.mode = mode
        self.num_harmonics = num_harmonics
        self.z_norm = nn.LayerNorm(latent_dim)

        if mode == "global":
            h = 18 if hidden is None else hidden
            # 64 + (32*18+18 + 18 + 18*10+10) + 2 + 281 = 1,149 params
            self.fc1 = nn.Linear(latent_dim, h)
            self.rms = nn.RMSNorm(h)
            self.fc2 = nn.Linear(h, 2 * num_harmonics)
            self.energy_scale = nn.Parameter(torch.tensor([20.0, 20.0], dtype=torch.float32))
            self.amp_proj = None
        else:
            h = 17 if hidden is None else hidden
            # 64 + (32*17+17 + 17*10+10) + 66 + 281 = 1,152 params
            self.fc1 = nn.Linear(latent_dim, h)
            self.rms = None
            self.fc2 = nn.Linear(h, 2 * num_harmonics)
            self.energy_scale = None
            self.amp_proj = nn.Linear(latent_dim, 2)
            nn.init.normal_(self.amp_proj.weight, mean=0.0, std=0.05)
            nn.init.constant_(self.amp_proj.bias, 18.0)

        self.hidden = h
        self.gate_net = ChiralGate(latent_dim, hidden=8)

    def param_groups(self, circuit_lr: float = 3e-3, amp_gate_lr: float = 1e-2) -> List[dict]:
        body = list(self.z_norm.parameters()) + list(self.fc1.parameters()) + list(self.fc2.parameters())
        if self.rms is not None:
            body += list(self.rms.parameters())
        scale_gate = (
            [self.energy_scale] if self.mode == "global" else list(self.amp_proj.parameters())
        ) + list(self.gate_net.parameters())
        assert len(body) + len(scale_gate) == len(list(self.parameters()))
        return [
            {"params": body, "lr": circuit_lr},
            {"params": scale_gate, "lr": amp_gate_lr},
        ]

    def forward(
        self, z_m: torch.Tensor, chiral_flag: torch.Tensor, angles_rad: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        h = self.fc1(z)
        if self.rms is not None:
            h = self.rms(h)
        raw_c = self.fc2(F.silu(h))  # [B, 10]

        b_pos = fourier_basis(angles_rad, self.num_harmonics)
        b_neg = fourier_basis(-angles_rad, self.num_harmonics)
        f_pos = torch.tanh(torch.einsum("bc,bcp->bp", raw_c, b_pos))
        f_neg = torch.tanh(torch.einsum("bc,bcp->bp", raw_c, b_neg))

        if self.mode == "global":
            amp_even = self.energy_scale[0]
            amp_odd = self.energy_scale[1]
            amp = None
        else:
            amp = F.softplus(self.amp_proj(z)) + 0.5
            amp_even = amp[:, 0:1]
            amp_odd = amp[:, 1:2]

        e_even = 0.5 * (f_pos + f_neg) * amp_even
        e_odd = 0.5 * (f_pos - f_neg) * amp_odd
        gate = self.gate_net(z, chiral_flag)
        pred_raw = e_even + gate * e_odd
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": None, "amp": amp}


class FourierMLPHeadK5(nn.Module):
    """Unbounded classical MLP outputting 5 even + gated 5 odd Fourier coefficients (k_max=5)."""

    def __init__(self, latent_dim: int = 32, num_harmonics: int = 5, hidden: int = 18) -> None:
        super().__init__()
        assert num_harmonics == 5, f"Expected num_harmonics=5, got {num_harmonics}"
        self.num_harmonics = num_harmonics
        self.hidden = hidden
        self.z_norm = nn.LayerNorm(latent_dim)
        # hidden=18 -> 64 + (32*18+18 + 18 + 18*10+10) + 281 = 1,147 params
        # hidden=17 -> 64 + (32*17+17 + 17 + 17*10+10) + 281 = 1,103 params
        self.fc1 = nn.Linear(latent_dim, hidden)
        self.rms = nn.RMSNorm(hidden)
        self.fc2 = nn.Linear(hidden, 2 * num_harmonics)
        self.gate_net = ChiralGate(latent_dim, hidden=8)

    def param_groups(self, circuit_lr: float = 3e-3, amp_gate_lr: float = 1e-2) -> List[dict]:
        body = (
            list(self.z_norm.parameters())
            + list(self.fc1.parameters())
            + list(self.rms.parameters())
            + list(self.fc2.parameters())
        )
        gate = list(self.gate_net.parameters())
        assert len(body) + len(gate) == len(list(self.parameters()))
        return [
            {"params": body, "lr": circuit_lr},
            {"params": gate, "lr": amp_gate_lr},
        ]

    def forward(
        self, z_m: torch.Tensor, chiral_flag: torch.Tensor, angles_rad: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        h = F.silu(self.rms(self.fc1(z)))
        raw_c = self.fc2(h)
        c_even, c_odd = raw_c[:, : self.num_harmonics], raw_c[:, self.num_harmonics :]
        gate = self.gate_net(z, chiral_flag)
        coeffs = torch.cat([c_even, gate * c_odd], dim=-1)
        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": coeffs}


class ClassicDynAmpFourierHeadK5(nn.Module):
    """Parameter-matched (1,152 params) classical dynamic-amplitude Fourier head with k_max=5 exact."""

    def __init__(self, latent_dim: int = 32, num_harmonics: int = 5, hidden: int = 17) -> None:
        super().__init__()
        assert num_harmonics == 5
        self.num_harmonics = num_harmonics
        self.hidden = hidden
        self.z_norm = nn.LayerNorm(latent_dim)
        # 64 + (32*17+17 + 17*10+10) + 66 + 281 = 1,152 params
        self.fc1 = nn.Linear(latent_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2 * num_harmonics)
        self.amp_proj = nn.Linear(latent_dim, 2)
        nn.init.normal_(self.amp_proj.weight, mean=0.0, std=0.05)
        nn.init.constant_(self.amp_proj.bias, 18.0)
        self.gate_net = ChiralGate(latent_dim, hidden=8)

    def param_groups(self, circuit_lr: float = 3e-3, amp_gate_lr: float = 1e-2) -> List[dict]:
        body = list(self.z_norm.parameters()) + list(self.fc1.parameters()) + list(self.fc2.parameters())
        amp_gate = list(self.amp_proj.parameters()) + list(self.gate_net.parameters())
        assert len(body) + len(amp_gate) == len(list(self.parameters()))
        return [
            {"params": body, "lr": circuit_lr},
            {"params": amp_gate, "lr": amp_gate_lr},
        ]

    def forward(
        self, z_m: torch.Tensor, chiral_flag: torch.Tensor, angles_rad: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        raw_c = self.fc2(F.silu(self.fc1(z)))
        ce_raw, co_raw = raw_c[:, : self.num_harmonics], raw_c[:, self.num_harmonics :]
        ce_dir = ce_raw / ce_raw.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        co_dir = co_raw / co_raw.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        amp = F.softplus(self.amp_proj(z)) + 0.5
        gate = self.gate_net(z, chiral_flag)
        coeffs = torch.cat([amp[:, 0:1] * ce_dir, gate * amp[:, 1:2] * co_dir], dim=-1)
        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": coeffs, "amp": amp}


class GrappaGPSWithFourierMLPK5(nn.Module):
    """From-scratch E2E GrappaGPS + FourierMLPHeadK5 wrapper identical to Phase 2 GrappaGPSWithHead."""

    def __init__(self, hidden: int = 18, dropout: float = 0.05) -> None:
        super().__init__()
        self.head_name = f"FourierMLPHead_k5_h{hidden}"
        self.backbone = GrappaGPS(
            node_dim=32, edge_dim=10, hidden=64, dmpnn_layers=3, gps_layers=2,
            num_heads=4, latent_dim=32, num_harmonics=6, dropout=dropout,
        )
        for p in self.backbone.head_even.parameters():
            p.requires_grad = False
        for p in self.backbone.head_odd.parameters():
            p.requires_grad = False
        for p in self.backbone.gate_net.parameters():
            p.requires_grad = False

        self.head = FourierMLPHeadK5(latent_dim=32, num_harmonics=5, hidden=hidden)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        z_m = self.backbone(batch)["z_m"]
        out = self.head(z_m, batch["meta"][:, 1:2], batch["angles_rad"])
        out["z_m"] = z_m
        return out


class GrappaGPS3DLiteClassDynK5(nn.Module):
    """V2.0 GrappaGPS-3D-Lite replacing classical 2D linear base with ClassicDynAmpFourierHeadK5 (1,152 params)."""

    def __init__(
        self,
        feat_mean: Optional[torch.Tensor] = None,
        feat_std: Optional[torch.Tensor] = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.v2_net = GrappaGPS3DLite(
            radar_dim=38, radar_hidden=48, fourier_ch=16, num_harmonics=6,
            dropout=dropout, feat_mean=feat_mean, feat_std=feat_std,
        )
        for p in self.v2_net.backbone.head_even.parameters():
            p.requires_grad = False
        for p in self.v2_net.backbone.head_odd.parameters():
            p.requires_grad = False
        self.dyn_head = ClassicDynAmpFourierHeadK5(latent_dim=32, num_harmonics=5, hidden=17)
        self._backbone_frozen = False

    def load_v2_checkpoint(self, ckpt_path: Path) -> Dict[str, object]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.v2_net.feat_mean.copy_(ckpt["feat_mean"].float())
        self.v2_net.feat_std.copy_(ckpt["feat_std"].float().clamp(min=1e-3))
        self.v2_net.load_state_dict(ckpt["model_state_dict"], strict=True)
        return ckpt

    def freeze_backbone_for_stage_a(self) -> int:
        for p in self.v2_net.parameters():
            p.requires_grad = False
        for p in self.dyn_head.parameters():
            p.requires_grad = True
        self._backbone_frozen = True
        n_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert n_tr == 1152, f"Expected 1,152 trainable params in ClassDynK5 Stage A, got {n_tr}"
        return n_tr

    def unfreeze_for_stage_b(self) -> int:
        for p in self.v2_net.parameters():
            p.requires_grad = True
        for p in self.v2_net.backbone.head_even.parameters():
            p.requires_grad = False
        for p in self.v2_net.backbone.head_odd.parameters():
            p.requires_grad = False
        for p in self.dyn_head.parameters():
            p.requires_grad = True
        self._backbone_frozen = False
        n_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert n_tr == 244461, f"Expected 244,461 active trainable params in ClassDynK5 Stage B, got {n_tr}"
        return n_tr

    def stage_b_param_groups(self, backbone_lr: float = 3e-4, head_lr: float = 2e-3) -> List[dict]:
        unused = set(self.v2_net.backbone.head_even.parameters()) | set(self.v2_net.backbone.head_odd.parameters())
        bb_params = [p for p in self.v2_net.parameters() if p not in unused and p.requires_grad]
        head_params = [p for p in self.dyn_head.parameters() if p.requires_grad]
        return [{"params": bb_params, "lr": backbone_lr}, {"params": head_params, "lr": head_lr}]

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        v2 = self.v2_net
        z_m = v2.backbone(batch)["z_m"]
        angles_rad = batch["angles_rad"]
        has_chiral = batch["meta"][:, 1:2]
        radar = batch["radar_3d"]
        split_valid = batch["split_valid"].to(radar.dtype).unsqueeze(-1)

        r_std = ((radar - v2.feat_mean.view(1, 1, -1)) / v2.feat_std.view(1, 1, -1)).clamp(-8.0, 8.0)
        r_norm = v2.radar_in_norm(r_std) * split_valid.unsqueeze(-1)
        z_ctx = v2.z_ctx_proj(z_m).unsqueeze(1).expand(-1, radar.shape[1], -1)
        h_3d = v2.radar_enc(torch.cat([r_norm, z_ctx], dim=-1)) * split_valid.unsqueeze(-1)

        basis = fourier_basis(angles_rad, v2.num_harmonics)
        cos_b, sin_b = basis[:, : v2.num_harmonics, :], basis[:, v2.num_harmonics :, :]
        f_h = v2.harm_feat(h_3d)
        proj_cos = torch.einsum("bkp,bpc->bkc", cos_b, f_h) * (2.0 / 24.0)
        proj_sin = torch.einsum("bkp,bpc->bkc", sin_b, f_h) * (2.0 / 24.0)
        dc_even = v2.cos_proj_head(proj_cos).squeeze(-1) * split_valid
        dc_odd = v2.sin_proj_head(proj_sin).squeeze(-1) * split_valid

        odd_strength_3d = proj_sin.abs().mean(dim=(1, 2)).unsqueeze(-1) * split_valid
        gate_3d = torch.sigmoid(v2.gate_3d_net(torch.cat([z_m, has_chiral, odd_strength_3d, split_valid], dim=-1)))
        c_odd_3d = (gate_3d + v2.odd_3d_direct_scale * has_chiral * split_valid) * dc_odd
        e_3d_harm = torch.einsum("bc,bcp->bp", torch.cat([dc_even, c_odd_3d], dim=-1), basis)

        h_pool = h_3d.mean(dim=1)
        pw_gate = torch.sigmoid(v2.pointwise_gate_net(torch.cat([z_m, h_pool], dim=-1)))
        delta_e_3d = v2.pointwise_head(h_3d).squeeze(-1)
        de_ctr = delta_e_3d - delta_e_3d.mean(dim=-1, keepdim=True)
        basis11 = fourier_basis(angles_rad, 11)
        cos11, sin11 = basis11[:, :11, :], basis11[:, 11:, :]
        delta_even = torch.einsum("bk,bkp->bp", torch.einsum("bkp,bp->bk", cos11, de_ctr) * (2.0 / 24.0), cos11)
        delta_odd = torch.einsum("bk,bkp->bp", torch.einsum("bkp,bp->bk", sin11, de_ctr) * (2.0 / 24.0), sin11)
        e_3d_corr = e_3d_harm + (split_valid * pw_gate * v2.pointwise_scale) * (delta_even + gate_3d * delta_odd)

        hd_out = self.dyn_head(z_m, has_chiral, angles_rad)
        pred_raw = hd_out["pred_raw"] + e_3d_corr
        gate_reg = hd_out["gate"] if self._backbone_frozen else 0.5 * (hd_out["gate"] + gate_3d)
        return {"pred_raw": pred_raw, "z_m": z_m, "gate": gate_reg, "coeffs": None}


def verify_k5_param_alignment() -> Dict[str, Dict[str, int]]:
    """Print and assert strict parameter alignment (within +/-15 of 1,139-1,143) for all matched k=5 heads."""
    specs = {
        "BoundedClassical_Global_k5": (BoundedClassicalFourierHeadK5(32, mode="global", num_harmonics=5, hidden=18), 1141),
        "BoundedClassical_DynAmp_k5": (BoundedClassicalFourierHeadK5(32, mode="dynamp", num_harmonics=5, hidden=17), 1143),
        "FourierMLP_k5_h18": (FourierMLPHeadK5(32, num_harmonics=5, hidden=18), 1139),
        "ClassicDynAmp_k5_h17": (ClassicDynAmpFourierHeadK5(32, num_harmonics=5, hidden=17), 1143),
    }
    audit: Dict[str, Dict[str, int]] = {}
    for name, (mod, ref) in specs.items():
        bd = layer_param_breakdown(mod)
        diff = bd["TOTAL"] - ref
        assert abs(diff) <= 15, f"{name} param count {bd['TOTAL']} deviates from {ref} by {diff} (>15)"
        audit[name] = bd
    # Also record sensitivity head (same hidden=17 as k=6 -> 1,103 params)
    audit["FourierMLP_k5_h17_sensitivity"] = layer_param_breakdown(FourierMLPHeadK5(32, num_harmonics=5, hidden=17))
    return audit


if __name__ == "__main__":
    aud = verify_k5_param_alignment()
    for k, v in aud.items():
        print(f"{k:32s}: TOTAL={v['TOTAL']}")
