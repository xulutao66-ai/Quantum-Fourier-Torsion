#!/usr/bin/env python3
"""Hybrid Architecture: GrappaGPS-3D-Lite + SymPhysQFHHeadDynAmp.

Replaces V2.0's classical 2D linear Fourier base head (backbone.head_even / head_odd,
396 params, ~83% of PES span) with SymPhysQFHHeadDynAmp (1,143 params: 4-qubit, 2-layer,
six-encoding, reachable k_max=5 data-reuploading quantum Fourier circuit + molecule-conditioned positive
dynamic amplitude softplus(amp_proj(z_m)) + 0.5), while strictly preserving V2.0's:
  - 2D GrappaGPS backbone (z_m [B, 32])
  - 3D-Lite 24-angle rigid-rotation steric/chiral radar correction E_3d_corr(phi)
  - Achiral protection (has_chiral * split_valid direct odd gating & k=1..11 residual split)
  - Graceful 2D quantum fallback when split_valid == 0 (macrocycles)
  - Exact axis-reversal symmetry (< 1e-4) and historical FFT leakage at bins 7..12 (< 1e-5).

Strict redlines:
- Read-only reuse of V2.0 checkpoints and caches; never modifies V1 or V2.0 files.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

QFH_DIR = Path(__file__).resolve().parent
SRC_DIR = QFH_DIR.parent
BENCH_DIR = SRC_DIR.parent
V2_DIR = SRC_DIR / "v2_3dlite"
for p in (SRC_DIR, V2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from heads import SymPhysQFHHeadDynAmp
from model_3dlite import GrappaGPS3DLite, reverse_batch_3dlite
from models import fourier_basis


class GrappaGPS3DLiteQFHDynAmp(nn.Module):
    """V2.0 GrappaGPS-3D-Lite backbone coupled with SymPhysQFHHeadDynAmp quantum Fourier base."""

    def __init__(
        self,
        feat_mean: Optional[torch.Tensor] = None,
        feat_std: Optional[torch.Tensor] = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.v2_net = GrappaGPS3DLite(
            radar_dim=38,
            radar_hidden=48,
            fourier_ch=16,
            num_harmonics=6,
            dropout=dropout,
            feat_mean=feat_mean,
            feat_std=feat_std,
        )
        # Unused classical 2D linear Fourier heads (replaced by SymPhysQFHHeadDynAmp)
        for p in self.v2_net.backbone.head_even.parameters():
            p.requires_grad = False
        for p in self.v2_net.backbone.head_odd.parameters():
            p.requires_grad = False

        # Exact unmodified SymPhysQFHHeadDynAmp (1,143 params, generator bound 6, reachable k_max=5)
        self.qfh_head = SymPhysQFHHeadDynAmp(latent_dim=32, bottleneck=12)
        self._backbone_frozen = False

    def load_v2_checkpoint(self, ckpt_path: Path) -> Dict[str, object]:
        """Strictly load frozen V2.0 56k checkpoint weights and train_full standardization buffers."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.v2_net.feat_mean.copy_(ckpt["feat_mean"].float())
        self.v2_net.feat_std.copy_(ckpt["feat_std"].float().clamp(min=1e-3))
        self.v2_net.load_state_dict(ckpt["model_state_dict"], strict=True)
        return ckpt

    def freeze_backbone_for_stage_a(self) -> int:
        """Freeze entire V2.0 backbone + 3D-Lite encoder; train ONLY SymPhysQFHHeadDynAmp (1,143 params)."""
        for p in self.v2_net.parameters():
            p.requires_grad = False
        for p in self.qfh_head.parameters():
            p.requires_grad = True
        self._backbone_frozen = True
        n_tr = self.count_trainable_params()
        assert n_tr == 1143, f"Expected 1,143 trainable params in Stage A, got {n_tr}"
        return n_tr

    def unfreeze_for_stage_b(self) -> int:
        """Unfreeze all active V2.0 backbone + 3D-Lite + QFH params (excluding unused classical head_even/odd)."""
        for p in self.v2_net.parameters():
            p.requires_grad = True
        for p in self.v2_net.backbone.head_even.parameters():
            p.requires_grad = False
        for p in self.v2_net.backbone.head_odd.parameters():
            p.requires_grad = False
        for p in self.qfh_head.parameters():
            p.requires_grad = True
        self._backbone_frozen = False
        n_tr = self.count_trainable_params()
        assert n_tr == 244452, f"Expected 244,452 active trainable params in Stage B, got {n_tr}"
        return n_tr

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_active_params(self) -> int:
        unused = set(self.v2_net.backbone.head_even.parameters()) | set(self.v2_net.backbone.head_odd.parameters())
        return sum(p.numel() for p in self.parameters() if p not in unused)

    def stage_b_param_groups(
        self, backbone_lr: float = 3e-4, head_lr: float = 2e-3
    ) -> list[dict]:
        unused = set(self.v2_net.backbone.head_even.parameters()) | set(self.v2_net.backbone.head_odd.parameters())
        bb_params = [p for p in self.v2_net.parameters() if p not in unused and p.requires_grad]
        head_params = [p for p in self.qfh_head.parameters() if p.requires_grad]
        return [
            {"params": bb_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ]

    def extract_3d_corr_and_latent(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 2D GrappaGPS backbone + V2.0 3D-Lite steric/chiral correction pathways.

        Returns:
          z_m      : [B, 32] strictly axis-reversal-invariant molecular latent
          e_3d_corr: [B, 24] 3D harmonic + k=1..11 pointwise steric correction (0 when split_valid==0)
          gate_3d  : [B, 1]  V2.0 3D-aware chiral gate
        """
        v2 = self.v2_net
        bb_out = v2.backbone(batch)
        z_m = bb_out["z_m"]                  # [B, 32]
        angles_rad = batch["angles_rad"]     # [B, 24]
        has_chiral = batch["meta"][:, 1:2]   # [B, 1]

        radar = batch["radar_3d"]            # [B, 24, 38]
        split_valid = batch["split_valid"].to(radar.dtype).unsqueeze(-1)  # [B, 1]

        # Standardize & encode 3D-Lite radar (masked to 0 when split_valid == 0)
        r_std = ((radar - v2.feat_mean.view(1, 1, -1)) / v2.feat_std.view(1, 1, -1)).clamp(-8.0, 8.0)
        r_norm = v2.radar_in_norm(r_std) * split_valid.unsqueeze(-1)

        z_ctx = v2.z_ctx_proj(z_m).unsqueeze(1).expand(-1, radar.shape[1], -1)  # [B, 24, 32]
        h_3d = v2.radar_enc(torch.cat([r_norm, z_ctx], dim=-1)) * split_valid.unsqueeze(-1)  # [B, 24, H]

        # Pathway (a): 3D-Lite k=1..6 harmonic correction
        basis = fourier_basis(angles_rad, v2.num_harmonics)
        cos_b = basis[:, : v2.num_harmonics, :]
        sin_b = basis[:, v2.num_harmonics :, :]

        f_h = v2.harm_feat(h_3d)  # [B, 24, C]
        proj_cos = torch.einsum("bkp,bpc->bkc", cos_b, f_h) * (2.0 / 24.0)
        proj_sin = torch.einsum("bkp,bpc->bkc", sin_b, f_h) * (2.0 / 24.0)

        dc_even = v2.cos_proj_head(proj_cos).squeeze(-1) * split_valid
        dc_odd = v2.sin_proj_head(proj_sin).squeeze(-1) * split_valid

        odd_strength_3d = proj_sin.abs().mean(dim=(1, 2)).unsqueeze(-1) * split_valid
        gate_3d = torch.sigmoid(
            v2.gate_3d_net(torch.cat([z_m, has_chiral, odd_strength_3d, split_valid], dim=-1))
        )

        # Achiral-safe odd-harmonic 3D correction (direct bypass strictly gated by has_chiral * split_valid)
        c_odd_3d = (gate_3d + v2.odd_3d_direct_scale * has_chiral * split_valid) * dc_odd
        e_3d_harm = torch.einsum("bc,bcp->bp", torch.cat([dc_even, c_odd_3d], dim=-1), basis)

        # Pathway (b): High-order pointwise residual with k=1..11 even/odd symmetry split
        h_pool = h_3d.mean(dim=1)
        pw_gate = torch.sigmoid(v2.pointwise_gate_net(torch.cat([z_m, h_pool], dim=-1)))
        delta_e_3d = v2.pointwise_head(h_3d).squeeze(-1)

        de_ctr = delta_e_3d - delta_e_3d.mean(dim=-1, keepdim=True)
        basis11 = fourier_basis(angles_rad, 11)
        cos11, sin11 = basis11[:, :11, :], basis11[:, 11:, :]
        a_even11 = torch.einsum("bkp,bp->bk", cos11, de_ctr) * (2.0 / 24.0)
        b_odd11 = torch.einsum("bkp,bp->bk", sin11, de_ctr) * (2.0 / 24.0)
        delta_even = torch.einsum("bk,bkp->bp", a_even11, cos11)
        delta_odd = torch.einsum("bk,bkp->bp", b_odd11, sin11)
        delta_e_sym = delta_even + gate_3d * delta_odd

        e_3d_corr = e_3d_harm + (split_valid * pw_gate * v2.pointwise_scale) * delta_e_sym
        return z_m, e_3d_corr, gate_3d

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        z_m, e_3d_corr, gate_3d = self.extract_3d_corr_and_latent(batch)
        has_chiral = batch["meta"][:, 1:2]
        angles_rad = batch["angles_rad"]

        qfh_out = self.qfh_head(z_m, has_chiral, angles_rad)
        pred_qfh = qfh_out["pred_raw"]
        gate_qfh = qfh_out["gate"]
        amp = qfh_out["amp"]

        pred_raw = pred_qfh + e_3d_corr
        gate_reg_target = gate_qfh if self._backbone_frozen else 0.5 * (gate_qfh + gate_3d)
        return {
            "pred_raw": pred_raw,
            "pred_qfh": pred_qfh,
            "e_3d_corr": e_3d_corr,
            "z_m": z_m,
            "gate": gate_reg_target,
            "gate_qfh": gate_qfh,
            "gate_3d": gate_3d,
            "amp": amp,
            "coeffs": None,
        }


@torch.no_grad()
def verify_qfh_fft_and_axis_symmetry(
    model: GrappaGPS3DLiteQFHDynAmp,
    sym_batch: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """Mandatory preflight guardrails:
      1. End-to-end axis-reversal invariance (i,j,k,l) <-> (l,k,j,i) < 1e-4 kJ/mol.
      2. Quantum Fourier head 24-pt uniform-grid FFT cutoff: k=7..12 leakage < 1e-5.
    """
    was_training = model.training
    model.eval()

    # 1. End-to-end axis-reversal check
    out_fwd = model(sym_batch)
    out_rev = model(reverse_batch_3dlite(sym_batch))
    err_pred = float((out_fwd["pred_raw"] - out_rev["pred_raw"]).abs().max().item())
    err_qfh = float((out_fwd["pred_qfh"] - out_rev["pred_qfh"]).abs().max().item())
    err_3d = float((out_fwd["e_3d_corr"] - out_rev["e_3d_corr"]).abs().max().item())
    err_z = float((out_fwd["z_m"] - out_rev["z_m"]).abs().max().item())
    max_axis_err = max(err_pred, err_qfh, err_3d, err_z)
    assert max_axis_err < 1e-4, f"Axis-reversal check FAILED: max_err={max_axis_err:.2e} >= 1e-4"

    # 2. Quantum circuit 24-point uniform-grid FFT preflight (aggregate 1..6 and leakage 7..12 only)
    z_m = out_fwd["z_m"][: min(16, out_fwd["z_m"].shape[0])]
    uniform_angles = torch.linspace(-math.pi, math.pi, 25)[:-1].unsqueeze(0).expand(z_m.shape[0], 24)
    raw_q_curve = model.qfh_head.eval_circuit_raw(z_m, uniform_angles)  # [B, 24]
    fft_mag = torch.fft.rfft(raw_q_curve, dim=-1).abs() / 24.0          # k = 0..12
    fft_k1_6 = float(fft_mag[:, 1:7].max().item())
    fft_k7_12 = float(fft_mag[:, 7:].max().item())
    assert fft_k1_6 > 1e-4, f"QFH k=1..6 signal unexpectedly tiny: {fft_k1_6:.2e}"
    assert fft_k7_12 < 1e-5, f"QFH spectral leakage at k=7..12 FAILED: {fft_k7_12:.2e} >= 1e-5"

    if was_training:
        model.train()

    rep = {
        "axis_rev_pred_err": float(f"{err_pred:.2e}"),
        "axis_rev_qfh_err": float(f"{err_qfh:.2e}"),
        "axis_rev_3d_err": float(f"{err_3d:.2e}"),
        "axis_rev_z_err": float(f"{err_z:.2e}"),
        "qfh_fft_max_k1_6": round(fft_k1_6, 6),
        "qfh_fft_max_k7_12": float(f"{fft_k7_12:.2e}"),
    }
    print(
        f"[PREFLIGHT PASS GrappaGPS3DLiteQFHDynAmp] axis_err={err_pred:.2e} (<1e-4), "
        f"FFT k1..6={fft_k1_6:.6f}, k7..12={fft_k7_12:.2e} (<1e-5)",
        flush=True,
    )
    return rep
