#!/usr/bin/env python3
"""Control heads and hybrid wrappers for npj Quantum Information Reviewer Rebuttal Suite.

Implements strictly parameter-matched, symmetry-verified controls:
  1. SymPhysQFHHeadSingleScalar (1,138 params): exact 1-scalar shared global scale QFH.
  2. BoundedClassicalFourierHead (mode='global': 1,141 params; mode='dynamp': 1,143 params):
     classical K6 pre-tanh series with a bounded response, compared with SymPhysQFHHead /
     SymPhysQFHHeadDynAmp (directly isolates bounded-readout calibration vs quantum ansatz).
  3. ClassicDynAmpFourierHead (1,143 params): unconstrained unit-normalized classical
     molecule-conditioned dynamic-amplitude Fourier head for Exp 2B V2.0-ClassDyn-Control.
  4. GrappaGPSWithHead: End-to-end from-scratch wrapper for Phase 2 Few-Shot (N=50..1000).
  5. GrappaGPS3DLiteClassDyn: V2.0 3D-Lite wrapper replacing 2D base head with
     ClassicDynAmpFourierHead (1,143 params) for Exp 2B fair continuation control.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
BENCH_DIR = SRC_DIR.parent
V2_DIR = SRC_DIR / "v2_3dlite"
QFH_DIR = SRC_DIR / "v2_3dlite_qfh"
for p in (SRC_DIR, V2_DIR, QFH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from heads import (
    ChiralGate,
    FourierMLPHead,
    SymPhysQFHHead,
    SymPhysQFHHeadDynAmp,
    _build_4qubit_tables,
)
from model_3dlite import GrappaGPS3DLite, reverse_batch_3dlite
from models import GrappaGPS, fourier_basis, reverse_batch_axis


class SymPhysQFHHeadSingleScalar(SymPhysQFHHead):
    """Exact 1-scalar shared global scale variant of SymPhysQFHHead (1,138 params).

    Uses a single learnable scalar `s` for both even and odd channels so the physical
    span upper bound of <O>(phi) in [-1, 1] is strictly <= 2|s| (for pure even/odd).
    """

    def __init__(self, latent_dim: int = 32) -> None:
        nn.Module.__init__(self)
        self.z_norm = nn.LayerNorm(latent_dim)
        self.angle_proj = nn.Linear(latent_dim, 24)
        self.energy_scale = nn.Parameter(torch.tensor([20.0], dtype=torch.float32))
        self.gate_net = ChiralGate(latent_dim, hidden=8)

        z_signs, flips, cnot_inv_perm = _build_4qubit_tables()
        self.register_buffer("z_signs_t", z_signs.T.contiguous())
        self.register_buffer("flips", flips)
        self.register_buffer("cnot_inv_perm", cnot_inv_perm)
        self.register_buffer("o_diag", z_signs.mean(dim=1))
        self.register_buffer("z_sum_l1", z_signs[:, 0] + z_signs[:, 1] + z_signs[:, 2])
        self.register_buffer("z_sum_l2", z_signs[:, 1] + z_signs[:, 2] + z_signs[:, 3])

    def param_groups(self, circuit_lr: float = 3e-3, amp_gate_lr: float = 1e-2) -> List[dict]:
        circuit_params = list(self.z_norm.parameters()) + list(self.angle_proj.parameters())
        amp_gate_params = [self.energy_scale] + list(self.gate_net.parameters())
        assert len(circuit_params) + len(amp_gate_params) == len(list(self.parameters()))
        return [
            {"params": circuit_params, "lr": circuit_lr},
            {"params": amp_gate_params, "lr": amp_gate_lr},
        ]

    def forward(
        self, z_m: torch.Tensor, chiral_flag: torch.Tensor, angles_rad: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        npts = angles_rad.shape[1]
        both_angles = torch.cat([angles_rad, -angles_rad], dim=1)
        both_exp = self.eval_circuit_raw(z_m, both_angles)
        f_pos, f_neg = both_exp[:, :npts], both_exp[:, npts:]
        s = self.energy_scale[0]
        e_even = 0.5 * (f_pos + f_neg) * s
        e_odd = 0.5 * (f_pos - f_neg) * s
        gate = self.gate_net(self.z_norm(z_m), chiral_flag)
        pred_raw = e_even + gate * e_odd
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": None}


def qfh_two_scalar_param_groups(
    head: SymPhysQFHHead, circuit_lr: float = 3e-3, amp_gate_lr: float = 1e-2
) -> List[dict]:
    """Grouped LR matching SymPhysQFHHeadDynAmp for fair 100-epoch comparison."""
    circuit_params = list(head.z_norm.parameters()) + list(head.angle_proj.parameters())
    amp_gate_params = [head.energy_scale] + list(head.gate_net.parameters())
    assert len(circuit_params) + len(amp_gate_params) == len(list(head.parameters()))
    return [
        {"params": circuit_params, "lr": circuit_lr},
        {"params": amp_gate_params, "lr": amp_gate_lr},
    ]


class BoundedClassicalFourierHead(nn.Module):
    """Historical classical K6 series before tanh. The bounded signal may contain higher orders.

    Produces f(phi) = tanh(sum_{k=1..6} [a_k cos(k*phi) + b_k sin(k*phi)]) in [-1, 1],
    then applies identical parity decomposition 0.5*(f(phi) +/- f(-phi)) and either:
      - mode='global' (1,141 params): global learnable scalars [s_even, s_odd]
      - mode='dynamp' (1,143 params): molecule-conditioned softplus(W z + b) + 0.5
    """

    def __init__(self, latent_dim: int = 32, mode: str = "dynamp", num_harmonics: int = 6) -> None:
        super().__init__()
        assert mode in ("global", "dynamp")
        self.mode = mode
        self.num_harmonics = num_harmonics
        self.z_norm = nn.LayerNorm(latent_dim)

        if mode == "global":
            # 64 + (32*17+17 + 17 + 17*12+12) + 2 + 281 = 1,141 params
            self.fc1 = nn.Linear(latent_dim, 17)
            self.rms = nn.RMSNorm(17)
            self.fc2 = nn.Linear(17, 2 * num_harmonics)
            self.energy_scale = nn.Parameter(torch.tensor([20.0, 20.0], dtype=torch.float32))
            self.amp_proj = None
        else:
            # 64 + (32*16+16 + 16*12+12) + 66 + 281 = 1,143 params (EXACT match to SymPhysQFHHeadDynAmp!)
            self.fc1 = nn.Linear(latent_dim, 16)
            self.rms = None
            self.fc2 = nn.Linear(16, 2 * num_harmonics)
            self.energy_scale = None
            self.amp_proj = nn.Linear(latent_dim, 2)
            nn.init.normal_(self.amp_proj.weight, mean=0.0, std=0.05)
            nn.init.constant_(self.amp_proj.bias, 18.0)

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
        raw_c = self.fc2(F.silu(h))  # [B, 12]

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


class ClassicDynAmpFourierHead(nn.Module):
    """Exact 1,143-param classical molecule-conditioned dynamic-amplitude Fourier head (historical classical K6).

    Separates unit-norm classical Fourier shape from molecule-conditioned positive amplitude
    amp(z_m) = softplus(amp_proj(z_m)) + 0.5 without tanh peak clipping, serving as the strongest
    fair classical parameter-matched control for Exp 2B (V2.0-ClassDyn-Control).
    """

    def __init__(self, latent_dim: int = 32, num_harmonics: int = 6) -> None:
        super().__init__()
        self.num_harmonics = num_harmonics
        self.z_norm = nn.LayerNorm(latent_dim)
        # 64 + (32*16+16 + 16*12+12) + 66 + 281 = 1,143 params exact
        self.fc1 = nn.Linear(latent_dim, 16)
        self.fc2 = nn.Linear(16, 2 * num_harmonics)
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

        amp = F.softplus(self.amp_proj(z)) + 0.5  # [B, 2]
        gate = self.gate_net(z, chiral_flag)
        coeffs = torch.cat([amp[:, 0:1] * ce_dir, gate * amp[:, 1:2] * co_dir], dim=-1)
        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": coeffs, "amp": amp}


class GrappaGPSWithHead(nn.Module):
    """From-scratch E2E GrappaGPS + replaceable head wrapper for Phase 2 Few-Shot (N=50..1000)."""

    def __init__(self, head_name: str, dropout: float = 0.05) -> None:
        super().__init__()
        self.head_name = head_name
        self.backbone = GrappaGPS(
            node_dim=32, edge_dim=10, hidden=64, dmpnn_layers=3, gps_layers=2,
            num_heads=4, latent_dim=32, num_harmonics=6, dropout=dropout,
        )
        # Freeze unused default linear head in backbone so all models have exact clean param count
        for p in self.backbone.head_even.parameters():
            p.requires_grad = False
        for p in self.backbone.head_odd.parameters():
            p.requires_grad = False
        for p in self.backbone.gate_net.parameters():
            p.requires_grad = False

        if head_name == "FourierMLPHead":
            self.head = FourierMLPHead(latent_dim=32)
        elif head_name == "SymPhysQFHHead":
            self.head = SymPhysQFHHead(latent_dim=32)
        elif head_name == "SymPhysQFHHeadDynAmp":
            self.head = SymPhysQFHHeadDynAmp(latent_dim=32, bottleneck=12)
        else:
            raise ValueError(f"Unknown few-shot head: {head_name}")

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        z_m = self.backbone(batch)["z_m"]
        out = self.head(z_m, batch["meta"][:, 1:2], batch["angles_rad"])
        out["z_m"] = z_m
        return out


class GrappaGPS3DLiteClassDyn(nn.Module):
    """V2.0 GrappaGPS-3D-Lite replacing classical 2D linear base with ClassicDynAmpFourierHead (1,143 params)."""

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
        self.dyn_head = ClassicDynAmpFourierHead(latent_dim=32, num_harmonics=6)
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
        assert n_tr == 1143, f"Expected 1,143 trainable params in ClassDyn Stage A, got {n_tr}"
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
        assert n_tr == 244452, f"Expected 244,452 active trainable params in ClassDyn Stage B, got {n_tr}"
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


def layer_param_breakdown(module: nn.Module) -> Dict[str, int]:
    """Return exact per-submodule trainable parameter breakdown for reviewer audit."""
    out: Dict[str, int] = {}
    for name, p in module.named_parameters():
        if p.requires_grad:
            out[name] = int(p.numel())
    out["TOTAL"] = sum(out.values())
    return out


@torch.no_grad()
def verify_model_axis_and_fft(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    is_3dlite: bool = False,
    qfh_module: Optional[SymPhysQFHHead] = None,
) -> Dict[str, float]:
    """Verify axis-reversal invariance < 1e-4 and (if quantum) FFT k=7..12 leakage < 1e-5."""
    was_train = model.training
    model.eval()
    out_f = model(batch)
    out_r = model(reverse_batch_3dlite(batch) if is_3dlite else reverse_batch_axis(batch))
    err_pred = float((out_f["pred_raw"] - out_r["pred_raw"]).abs().max().item())
    assert err_pred < 1e-4, f"Axis-reversal check FAILED: {err_pred:.2e} >= 1e-4"

    rep: Dict[str, float] = {"axis_rev_pred_err": float(f"{err_pred:.2e}")}
    if qfh_module is not None:
        z = out_f["z_m"][: min(16, out_f["z_m"].shape[0])]
        u_ang = torch.linspace(-math.pi, math.pi, 25)[:-1].unsqueeze(0).expand(z.shape[0], 24)
        raw_q = qfh_module.eval_circuit_raw(z, u_ang)
        fft_m = torch.fft.rfft(raw_q, dim=-1).abs() / 24.0
        k1_6 = float(fft_m[:, 1:7].max().item())
        k7_12 = float(fft_m[:, 7:].max().item())
        assert k1_6 > 1e-4 and k7_12 < 1e-5, f"QFH FFT check FAILED: k1..6={k1_6:.2e}, k7..12={k7_12:.2e}"
        rep["qfh_fft_max_k1_6"] = round(k1_6, 6)
        rep["qfh_fft_max_k7_12"] = float(f"{k7_12:.2e}")
    if was_train:
        model.train()
    return rep
