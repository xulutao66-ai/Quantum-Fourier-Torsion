#!/usr/bin/env python3
"""GrappaGPS-3D-Lite: 2D GrappaGPS backbone + 24-angle rigid-rotation 3D-Lite radar fusion.

Two lightweight 3D-Lite fusion pathways (both strictly axis-reversal invariant):
  (a) Native-angle Fourier projection fusion (k=1..6): projects encoded 24-point
      3D-Lite radar features onto the exact native cos/sin harmonic basis [12, 24]
      and fuses with 2D GrappaGPS Fourier coefficients, using 3D odd-harmonic
      asymmetry to modulate the soft chiral gate (resolving 2D chiral phase ambiguity).
  (b) Smooth gated pointwise residual pathway DeltaE_3d(phi_m): captures sharp
      high-barrier steric spikes beyond k=6 while maintaining Zero-Gauge alignment.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR.parent
BENCH_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import GrappaGPS, fourier_basis, reverse_batch_axis


def reverse_batch_3dlite(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Axis-reversal transform for a 2D + 3D-Lite batch.

    Reverses 2D torsion indices, torsion bonds, and side_id (0 <-> 1);
    radar_3d and split_valid are already strictly invariant (and verified
    at extraction time from reversed torsion indices on the 3D conformer).
    """
    return reverse_batch_axis(batch)


class GrappaGPS3DLite(nn.Module):
    """2D GrappaGPS backbone fused with 24-angle rigid-rotation 3D-Lite radar."""

    def __init__(
        self,
        radar_dim: int = 38,
        radar_hidden: int = 48,
        fourier_ch: int = 16,
        num_harmonics: int = 6,
        dropout: float = 0.05,
        feat_mean: Optional[torch.Tensor] = None,
        feat_std: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.radar_dim = radar_dim
        self.num_harmonics = num_harmonics

        # 2D GrappaGPS backbone (identical architecture to V1)
        self.backbone = GrappaGPS(
            node_dim=32,
            edge_dim=10,
            hidden=64,
            dmpnn_layers=3,
            gps_layers=2,
            num_heads=4,
            latent_dim=32,
            num_harmonics=num_harmonics,
            dropout=dropout,
        )

        # Train-only feature standardization buffers (frozen, non-trainable)
        self.register_buffer(
            "feat_mean",
            torch.zeros(radar_dim, dtype=torch.float32) if feat_mean is None else feat_mean.clone().float(),
        )
        self.register_buffer(
            "feat_std",
            torch.ones(radar_dim, dtype=torch.float32) if feat_std is None else feat_std.clone().float().clamp(min=1e-3),
        )

        # Shared per-angle 3D-Lite encoder conditioned on molecular 2D latent z_m
        self.z_ctx_proj = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.SiLU())
        self.radar_in_norm = nn.LayerNorm(radar_dim)
        self.radar_enc = nn.Sequential(
            nn.Linear(radar_dim + 32, radar_hidden),
            nn.LayerNorm(radar_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(radar_hidden, radar_hidden),
            nn.LayerNorm(radar_hidden),
            nn.SiLU(),
        )

        # Pathway (a): Native-angle Fourier projection fusion (k = 1..6)
        self.harm_feat = nn.Linear(radar_hidden, fourier_ch)
        self.cos_proj_head = nn.Sequential(
            nn.Linear(fourier_ch, fourier_ch),
            nn.SiLU(),
            nn.Linear(fourier_ch, 1),
        )
        self.sin_proj_head = nn.Sequential(
            nn.Linear(fourier_ch, fourier_ch),
            nn.SiLU(),
            nn.Linear(fourier_ch, 1),
        )
        # 3D-aware chiral / phase-asymmetry gate combining z_m, has_chiral, 3D odd strength, split_valid
        self.gate_3d_net = nn.Sequential(
            nn.Linear(32 + 1 + 2, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.odd_3d_direct_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Pathway (b): Smooth gated pointwise residual branch DeltaE_3d(phi_m) for >k=6 sharp steric spikes
        self.pointwise_head = nn.Sequential(
            nn.Linear(radar_hidden, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.pointwise_gate_net = nn.Sequential(
            nn.Linear(32 + radar_hidden, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        # Initialize residual scale small so training smoothly builds on Fourier backbone
        self.pointwise_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        bb_out = self.backbone(batch)
        z_m = bb_out["z_m"]                  # [B, 32]
        bb_coeffs = bb_out["coeffs"]         # [B, 12] (c_even_2d, bb_gate * c_odd_2d)
        angles_rad = batch["angles_rad"]     # [B, 24]
        has_chiral = batch["meta"][:, 1:2]   # [B, 1]

        radar = batch["radar_3d"]            # [B, 24, 38]
        split_valid = batch["split_valid"].to(radar.dtype).unsqueeze(-1)  # [B, 1]

        # Standardize & clamp bounded 3D-Lite features
        r_std = ((radar - self.feat_mean.view(1, 1, -1)) / self.feat_std.view(1, 1, -1)).clamp(-8.0, 8.0)
        r_norm = self.radar_in_norm(r_std) * split_valid.unsqueeze(-1)

        z_ctx = self.z_ctx_proj(z_m).unsqueeze(1).expand(-1, radar.shape[1], -1)  # [B, 24, 32]
        h_3d = self.radar_enc(torch.cat([r_norm, z_ctx], dim=-1)) * split_valid.unsqueeze(-1)  # [B, 24, H]

        # Exact native-angle Fourier basis [B, 12, 24]
        basis = fourier_basis(angles_rad, self.num_harmonics)
        cos_b = basis[:, : self.num_harmonics, :]  # [B, 6, 24]
        sin_b = basis[:, self.num_harmonics :, :]  # [B, 6, 24]

        # Pathway (a): Project encoded 3D radar onto k=1..6 cos & sin harmonics
        f_h = self.harm_feat(h_3d)  # [B, 24, C]
        proj_cos = torch.einsum("bkp,bpc->bkc", cos_b, f_h) * (2.0 / 24.0)  # [B, 6, C]
        proj_sin = torch.einsum("bkp,bpc->bkc", sin_b, f_h) * (2.0 / 24.0)  # [B, 6, C]

        dc_even = self.cos_proj_head(proj_cos).squeeze(-1) * split_valid  # [B, 6]
        dc_odd = self.sin_proj_head(proj_sin).squeeze(-1) * split_valid   # [B, 6]

        # 3D odd-harmonic asymmetry indicator feeds the soft chiral gate
        odd_strength_3d = proj_sin.abs().mean(dim=(1, 2)).unsqueeze(-1) * split_valid  # [B, 1]
        gate_3d = torch.sigmoid(
            self.gate_3d_net(torch.cat([z_m, has_chiral, odd_strength_3d, split_valid], dim=-1))
        )  # [B, 1]

        # Fuse 2D backbone harmonics + 3D-Lite Fourier projections
        # Direct 3D odd-harmonic bypass is restricted to chiral molecules (has_chiral == 1);
        # achiral molecules stay strictly regulated by soft gate_3d to prevent single-conformer mirror noise.
        c_even_2d = self.backbone.head_even(z_m)
        c_odd_2d = self.backbone.head_odd(z_m)
        c_even = c_even_2d + dc_even
        c_odd = gate_3d * (c_odd_2d + dc_odd) + (self.odd_3d_direct_scale * has_chiral * split_valid) * dc_odd
        coeffs = torch.cat([c_even, c_odd], dim=-1)  # [B, 12]

        pred_fourier = torch.einsum("bc,bcp->bp", coeffs, basis)  # [B, 24]

        # Pathway (b): Smooth gated pointwise residual DeltaE_3d(phi_m) with k=1..11 even/odd decomposition
        h_pool = h_3d.mean(dim=1)  # [B, H]
        pw_gate = torch.sigmoid(self.pointwise_gate_net(torch.cat([z_m, h_pool], dim=-1)))  # [B, 1]
        delta_e_3d = self.pointwise_head(h_3d).squeeze(-1)  # [B, 24]

        de_ctr = delta_e_3d - delta_e_3d.mean(dim=-1, keepdim=True)
        basis11 = fourier_basis(angles_rad, 11)  # [B, 22, 24]
        cos11, sin11 = basis11[:, :11, :], basis11[:, 11:, :]
        a_even11 = torch.einsum("bkp,bp->bk", cos11, de_ctr) * (2.0 / 24.0)
        b_odd11 = torch.einsum("bkp,bp->bk", sin11, de_ctr) * (2.0 / 24.0)
        delta_even = torch.einsum("bk,bkp->bp", a_even11, cos11)
        delta_odd = torch.einsum("bk,bkp->bp", b_odd11, sin11)
        delta_e_sym = delta_even + gate_3d * delta_odd

        pred_raw = pred_fourier + (split_valid * pw_gate * self.pointwise_scale) * delta_e_sym

        return {
            "pred_raw": pred_raw,
            "pred_fourier": pred_fourier,
            "delta_e_3d": delta_e_sym,
            "coeffs": coeffs,
            "z_m": z_m,
            "gate": gate_3d,
            "bb_coeffs": bb_coeffs,
        }
