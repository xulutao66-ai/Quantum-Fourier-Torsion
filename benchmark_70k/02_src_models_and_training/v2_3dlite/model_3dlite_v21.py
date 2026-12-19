#!/usr/bin/env python3
"""GrappaGPS-3D-Lite V2.1: Multi-Conformer Soft-Min Steric Envelope + 3D Chiral Pseudoscalars.

Upgrades V2.0 (GrappaGPS3DLite) while strictly preserving every symmetry safeguard:
  1. radar_dim upgraded from 38 -> 44 (19 soft-min envelope + 19 zero-gauge rel + 6 conf spread).
  2. global_3d[:, 4:] (8D even 3D scalars) fused with z_m into z_ctx to condition 3D radar & residual.
  3. global_3d[:, :4] (4D chiral pseudoscalars, mean=0 RMS-scaled):
       - |g_pseudo| feeds gate_3d_net (mirror-invariant chiral magnitude cue).
       - signed g_pseudo drives a bilinear chiral odd-harmonic head:
           dc_odd_chiral = einsum("bkd,bd->bk", W(z_ctx_mol), g_pseudo)
         which is strictly 0 when g_pseudo == 0, flips sign exactly for R/S enantiomers,
         and is jointly gated by (has_chiral * split_valid) * gate_3d so achiral molecules
         never receive spurious odd noise.
  4. Inherits V2.0's achiral-safe direct odd bypass (restricted to has_chiral * split_valid)
     and k=1..11 discrete Fourier even/odd decomposition of the pointwise residual DeltaE_3d.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR.parent
BENCH_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import GrappaGPS, fourier_basis, reverse_batch_axis


def reverse_batch_3dlite_v21(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Axis-reversal transform for a 2D + V2.1 3D-Lite batch.

    Reverses 2D torsion indices, torsion bonds, and side_id (0 <-> 1);
    radar_3d [B, 24, 44], global_3d [B, 12], and split_valid [B] are strictly
    axis-reversal invariant (verified directly from reversed 3D torsion indices).
    """
    return reverse_batch_axis(batch)


class GrappaGPS3DLiteV21(nn.Module):
    """2D GrappaGPS backbone fused with V2.1 multi-conformer radar & 3D chiral pseudoscalars."""

    def __init__(
        self,
        radar_dim: int = 44,
        global_dim: int = 12,
        radar_hidden: int = 48,
        fourier_ch: int = 16,
        num_harmonics: int = 6,
        dropout: float = 0.05,
        feat_mean: Optional[torch.Tensor] = None,
        feat_std: Optional[torch.Tensor] = None,
        global_mean: Optional[torch.Tensor] = None,
        global_std: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        assert global_dim == 12, f"Expected global_dim=12 (4 pseudoscalars + 8 even scalars), got {global_dim}"
        self.radar_dim = radar_dim
        self.global_dim = global_dim
        self.num_harmonics = num_harmonics

        # 2D GrappaGPS backbone (identical architecture to V1 / V2.0)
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

        # Train-only standardization buffers (frozen, non-trainable)
        self.register_buffer(
            "feat_mean",
            torch.zeros(radar_dim, dtype=torch.float32) if feat_mean is None else feat_mean.clone().float(),
        )
        self.register_buffer(
            "feat_std",
            torch.ones(radar_dim, dtype=torch.float32) if feat_std is None else feat_std.clone().float().clamp(min=1e-3),
        )
        g_mean = torch.zeros(global_dim, dtype=torch.float32) if global_mean is None else global_mean.clone().float()
        # Strictly enforce zero-centering on chiral pseudoscalars [:4]
        g_mean[:4] = 0.0
        self.register_buffer("global_mean", g_mean)
        self.register_buffer(
            "global_std",
            torch.ones(global_dim, dtype=torch.float32) if global_std is None else global_std.clone().float().clamp(min=1e-3),
        )

        # Fuse z_m [32] + global_3d[:, 4:] (8D even 3D scalars) into molecular context z_ctx_mol [32]
        self.z_ctx_proj = nn.Sequential(
            nn.Linear(32 + 8, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )

        # Shared per-angle 3D-Lite radar encoder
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

        # 3D-aware chiral gate: z_m (32) + has_chiral (1) + odd_strength_3d (1) + split_valid (1) + |g_pseudo| (4)
        self.gate_3d_net = nn.Sequential(
            nn.Linear(32 + 1 + 2 + 4, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.odd_3d_direct_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Bilinear chiral pseudoscalar odd-harmonic correction branch:
        # outputs W_chiral [B, num_harmonics, 4] contracted linearly with signed g_pseudo [B, 4]
        self.chiral_odd_head = nn.Sequential(
            nn.Linear(32, 24),
            nn.SiLU(),
            nn.Linear(24, num_harmonics * 4),
        )

        # Pathway (b): Smooth gated pointwise residual DeltaE_3d(phi_m) with k=1..11 even/odd split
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
        self.pointwise_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        bb_out = self.backbone(batch)
        z_m = bb_out["z_m"]                  # [B, 32]
        bb_coeffs = bb_out["coeffs"]         # [B, 12]
        angles_rad = batch["angles_rad"]     # [B, 24]
        has_chiral = batch["meta"][:, 1:2]   # [B, 1]

        radar = batch["radar_3d"]            # [B, 24, 44]
        global_3d = batch["global_3d"]       # [B, 12]
        split_valid = batch["split_valid"].to(radar.dtype).unsqueeze(-1)  # [B, 1]

        # Standardize & clamp bounded 3D-Lite radar & global features
        r_std = ((radar - self.feat_mean.view(1, 1, -1)) / self.feat_std.view(1, 1, -1)).clamp(-8.0, 8.0)
        r_norm = self.radar_in_norm(r_std) * split_valid.unsqueeze(-1)

        g_std = ((global_3d - self.global_mean.view(1, -1)) / self.global_std.view(1, -1)).clamp(-8.0, 8.0)
        g_pseudo = g_std[:, :4] * split_valid  # [B, 4] signed chiral pseudoscalars (0-centered)
        g_even = g_std[:, 4:] * split_valid    # [B, 8] even 3D geometric scalars

        # Fuse z_m with 8D even 3D scalars into z_ctx
        z_ctx_mol = self.z_ctx_proj(torch.cat([z_m, g_even], dim=-1))  # [B, 32]
        z_ctx = z_ctx_mol.unsqueeze(1).expand(-1, radar.shape[1], -1)  # [B, 24, 32]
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

        # 3D chiral gate driven by 3D odd strength + |g_pseudo| (mirror-invariant magnitude)
        odd_strength_3d = proj_sin.abs().mean(dim=(1, 2)).unsqueeze(-1) * split_valid  # [B, 1]
        gate_3d = torch.sigmoid(
            self.gate_3d_net(
                torch.cat([z_m, has_chiral, odd_strength_3d, split_valid, g_pseudo.abs()], dim=-1)
            )
        )  # [B, 1]

        # Chiral pseudoscalar odd-harmonic refinement (jointly protected by has_chiral*split_valid & gate_3d)
        w_chiral = self.chiral_odd_head(z_ctx_mol).view(-1, self.num_harmonics, 4)  # [B, 6, 4]
        dc_odd_chiral_raw = torch.einsum("bkd,bd->bk", w_chiral, g_pseudo)          # [B, 6]
        chiral_mask = has_chiral * split_valid                                       # [B, 1]
        dc_odd_chiral = chiral_mask * gate_3d * dc_odd_chiral_raw                    # [B, 6]

        # Fuse 2D backbone harmonics + 3D-Lite Fourier projections + chiral pseudoscalar correction
        c_even_2d = self.backbone.head_even(z_m)
        c_odd_2d = self.backbone.head_odd(z_m)
        c_even = c_even_2d + dc_even
        c_odd = (
            gate_3d * (c_odd_2d + dc_odd)
            + (self.odd_3d_direct_scale * chiral_mask) * dc_odd
            + dc_odd_chiral
        )
        coeffs = torch.cat([c_even, c_odd], dim=-1)  # [B, 12]

        pred_fourier = torch.einsum("bc,bcp->bp", coeffs, basis)  # [B, 24]

        # Pathway (b): Smooth gated pointwise residual DeltaE_3d(phi_m) with k=1..11 even/odd decomposition
        h_pool = h_3d.mean(dim=1)  # [B, H]
        pw_gate = torch.sigmoid(self.pointwise_gate_net(torch.cat([z_ctx_mol, h_pool], dim=-1)))  # [B, 1]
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
