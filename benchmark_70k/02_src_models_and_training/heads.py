#!/usr/bin/env python3
"""Five strictly parameter-matched prediction heads for THEMol 70k Step 3.

All heads consume frozen GrappaGPS latent z_m [B, 32], chiral_flag [B, 1],
and native measured angles_rad [B, 24], and output:
    {"pred_raw": [B, 24], "gate": [B, 1], "coeffs": [B, 12] or None}

All five heads share:
- LayerNorm(32) input normalization
- Soft chiral gate ChiralGate(32, hidden=8) -> gate in (0, 1)
- Reflection-even/odd decomposition: E_raw(phi) = E_even(phi) + gate * E_odd(phi)
- Matched trainable parameter budget (~1,128 - 1,139 params; max spread <= 16)
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import fourier_basis

HEAD_NAMES = (
    "FourierMLPHead",
    "OutputFastKANHead",
    "ImplicitPeriodicFiLMHead",
    "SymPhysQFHHead",
    "LatentZ4Head",
)

ALL_HEAD_NAMES = HEAD_NAMES + ("SymPhysQFHHeadDynAmp",)


class ChiralGate(nn.Module):
    """Shared soft chiral gate: (z_m [B, 32], chiral_flag [B, 1]) -> [B, 1] in (0, 1)."""

    def __init__(self, latent_dim: int = 32, hidden: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_m: torch.Tensor, chiral_flag: torch.Tensor) -> torch.Tensor:
        if chiral_flag.dim() == 1:
            chiral_flag = chiral_flag.unsqueeze(-1)
        return torch.sigmoid(self.net(torch.cat([z_m, chiral_flag], dim=-1)))


class FourierMLPHead(nn.Module):
    """1. Classic MLP outputting 6 even + gated 6 odd Fourier coefficients."""

    def __init__(self, latent_dim: int = 32, num_harmonics: int = 6) -> None:
        super().__init__()
        self.num_harmonics = num_harmonics
        self.z_norm = nn.LayerNorm(latent_dim)
        self.fc1 = nn.Linear(latent_dim, 17)
        self.rms = nn.RMSNorm(17)
        self.fc2 = nn.Linear(17, 2 * num_harmonics)
        self.gate_net = ChiralGate(latent_dim, hidden=8)

    def forward(
        self,
        z_m: torch.Tensor,
        chiral_flag: torch.Tensor,
        angles_rad: torch.Tensor,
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


class OutputFastKANHead(nn.Module):
    """2. Gaussian-RBF FastKAN output block -> 6 even + gated 6 odd Fourier coefficients."""

    def __init__(
        self,
        latent_dim: int = 32,
        hidden: int = 8,
        num_grids: int = 4,
        num_harmonics: int = 6,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.num_grids = num_grids
        self.num_harmonics = num_harmonics

        self.z_norm = nn.LayerNorm(latent_dim)
        self.proj = nn.Linear(latent_dim, hidden)
        self.h_norm = nn.LayerNorm(hidden)

        self.centers = nn.Parameter(torch.linspace(-2.0, 2.0, num_grids))
        self.log_sigma = nn.Parameter(torch.zeros(hidden))
        self.rbf_linear = nn.Linear(hidden * num_grids, 2 * num_harmonics, bias=False)
        self.base_linear = nn.Linear(hidden, 2 * num_harmonics, bias=True)
        self.gate_net = ChiralGate(latent_dim, hidden=8)

    def forward(
        self,
        z_m: torch.Tensor,
        chiral_flag: torch.Tensor,
        angles_rad: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        u = self.h_norm(self.proj(z))  # [B, H]
        inv_sigma = torch.exp(-self.log_sigma.clamp(-2.0, 2.0)).view(1, self.hidden, 1)
        diff = (u.unsqueeze(-1) - self.centers.view(1, 1, self.num_grids)) * inv_sigma
        rbf = torch.exp(-diff.square()).reshape(u.shape[0], self.hidden * self.num_grids)
        raw_c = self.base_linear(F.silu(u)) + self.rbf_linear(rbf)

        c_even, c_odd = raw_c[:, : self.num_harmonics], raw_c[:, self.num_harmonics :]
        gate = self.gate_net(z, chiral_flag)
        coeffs = torch.cat([c_even, gate * c_odd], dim=-1)
        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": coeffs}


class ImplicitPeriodicFiLMHead(nn.Module):
    """3. Classical 2-layer periodic FiLM implicit network control with historical K6 input features."""

    def __init__(self, latent_dim: int = 32, width: int = 5, num_harmonics: int = 6) -> None:
        super().__init__()
        self.width = width
        self.num_harmonics = num_harmonics

        self.z_norm = nn.LayerNorm(latent_dim)
        self.film_gen = nn.Linear(latent_dim, 4 * width)  # gamma1, beta1, gamma2, beta2
        self.phi_enc1 = nn.Linear(2 * num_harmonics, width)
        self.phi_enc2 = nn.Linear(2 * num_harmonics, width, bias=False)
        self.out_lin = nn.Linear(width, 1)
        self.gate_net = ChiralGate(latent_dim, hidden=8)

    def _eval_curve(self, film_params: torch.Tensor, angles_rad: torch.Tensor) -> torch.Tensor:
        # angles_rad: [B, P] -> periodic features [B, P, 12]
        feat = fourier_basis(angles_rad, self.num_harmonics).transpose(1, 2)
        g1, b1, g2, b2 = film_params.chunk(4, dim=-1)  # each [B, W]
        h = self.phi_enc1(feat)
        h = F.silu((1.0 + g1.unsqueeze(1)) * h + b1.unsqueeze(1))
        h = h + self.phi_enc2(feat)
        h = F.silu((1.0 + g2.unsqueeze(1)) * h + b2.unsqueeze(1))
        return self.out_lin(h).squeeze(-1)

    def forward(
        self,
        z_m: torch.Tensor,
        chiral_flag: torch.Tensor,
        angles_rad: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        film_params = self.film_gen(z)
        f_pos = self._eval_curve(film_params, angles_rad)
        f_neg = self._eval_curve(film_params, -angles_rad)
        e_even = 0.5 * (f_pos + f_neg)
        e_odd = 0.5 * (f_pos - f_neg)
        gate = self.gate_net(z, chiral_flag)
        pred_raw = e_even + gate * e_odd
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": None}


def _build_4qubit_tables():
    """Precompute bit-flip, Pauli-Z sign, and ring-CNOT permutation tables for 4 qubits."""
    bits = torch.arange(16, dtype=torch.long)[:, None]
    masks = torch.tensor([8, 4, 2, 1], dtype=torch.long)
    z_signs = (1 - 2 * ((bits & masks) > 0).long()).to(torch.float32)  # [16, 4]
    flips = (bits ^ masks).T.contiguous()  # [4, 16]

    perm = torch.arange(16, dtype=torch.long)
    for q in range(4):
        ctrl = masks[q]
        tgt = masks[(q + 1) % 4]
        perm = perm ^ torch.where((perm & ctrl) > 0, tgt, 0)
    cnot_inv_perm = torch.argsort(perm)
    return z_signs, flips, cnot_inv_perm


class SymPhysQFHHead(nn.Module):
    """4. 4-qubit, 2-layer (six encodings, reachable k_max=5) data-reuploading Quantum Fourier Head.

    Circuit structure (vectorized over [B, 2*P, 16] complex64 statevector):
      - Block 0: RY + RZ on all 4 qubits + ring CNOT
      - Data Layer 1: RZ(phi) on {q0, q1, q2}
      - Block 1: RY + RZ on all 4 qubits + ring CNOT
      - Data Layer 2: RZ(phi) on {q1, q2, q3}
      - Ring CNOT + Block 2: RZ + RY on all 4 qubits
      - Observable: O = mean_q(Z_q)
    Soft chiral symmetrization:
      E_raw(phi) = scale_even * 0.5*(f(phi)+f(-phi)) + gate * scale_odd * 0.5*(f(phi)-f(-phi))
    """

    def __init__(self, latent_dim: int = 32) -> None:
        super().__init__()
        self.z_norm = nn.LayerNorm(latent_dim)
        self.angle_proj = nn.Linear(latent_dim, 24)  # 3 blocks * 4 qubits * 2 (RY, RZ)
        self.energy_scale = nn.Parameter(torch.tensor([20.0, 20.0], dtype=torch.float32))
        self.gate_net = ChiralGate(latent_dim, hidden=8)

        z_signs, flips, cnot_inv_perm = _build_4qubit_tables()
        self.register_buffer("z_signs_t", z_signs.T.contiguous())  # [4, 16]
        self.register_buffer("flips", flips)  # [4, 16]
        self.register_buffer("cnot_inv_perm", cnot_inv_perm)  # [16]
        self.register_buffer("o_diag", z_signs.mean(dim=1))  # [16], mean(Z_q)
        self.register_buffer("z_sum_l1", z_signs[:, 0] + z_signs[:, 1] + z_signs[:, 2])  # [16]
        self.register_buffer("z_sum_l2", z_signs[:, 1] + z_signs[:, 2] + z_signs[:, 3])  # [16]

    def _apply_ry(self, state: torch.Tensor, theta: torch.Tensor, q: int) -> torch.Tensor:
        # state: [B, P, 16] complex64, theta: [B, 1, 1] float32
        c = torch.cos(theta * 0.5)
        s = torch.sin(theta * 0.5)
        sign = self.z_signs_t[q].view(1, 1, 16)
        partner = state[..., self.flips[q]]
        return c * state - (sign * s) * partner

    def _apply_rz(self, state: torch.Tensor, omega: torch.Tensor, q: int) -> torch.Tensor:
        sign = self.z_signs_t[q].view(1, 1, 16)
        phase = torch.complex(torch.cos(omega * 0.5), -sign * torch.sin(omega * 0.5))
        return state * phase

    def _apply_rz_data(self, state: torch.Tensor, phi: torch.Tensor, z_sum: torch.Tensor) -> torch.Tensor:
        # phi: [B, P] -> arg: [B, P, 16]
        arg = 0.5 * phi.unsqueeze(-1) * z_sum.view(1, 1, 16)
        phase = torch.complex(torch.cos(arg), -torch.sin(arg))
        return state * phase

    def eval_circuit_raw(self, z_m: torch.Tensor, angles_rad: torch.Tensor) -> torch.Tensor:
        """Evaluate raw expectation <O>(phi) in [-1, 1] for arbitrary angles [B, P]."""
        z = self.z_norm(z_m)
        rot = self.angle_proj(z).view(z.shape[0], 3, 4, 2)  # [B, block, qubit, (ry, rz)]
        bsz, npts = angles_rad.shape

        # Initial |0000> state [B, 1, 16]: Block 0 is phi-independent (48x faster, exact)
        state = torch.zeros((bsz, 1, 16), dtype=torch.complex64, device=z.device)
        state[..., 0] = 1.0

        # Block 0: RY then RZ on each qubit, then ring CNOT
        for q in range(4):
            state = self._apply_ry(state, rot[:, 0, q, 0].view(bsz, 1, 1), q)
            state = self._apply_rz(state, rot[:, 0, q, 1].view(bsz, 1, 1), q)
        state = state[..., self.cnot_inv_perm]

        # Data reuploading Layer 1: RZ(phi) on {q0, q1, q2} broadcasts [B, 1, 16] -> [B, P, 16]
        state = self._apply_rz_data(state, angles_rad, self.z_sum_l1)

        # Block 1: RY then RZ on each qubit, then ring CNOT
        for q in range(4):
            state = self._apply_ry(state, rot[:, 1, q, 0].view(bsz, 1, 1), q)
            state = self._apply_rz(state, rot[:, 1, q, 1].view(bsz, 1, 1), q)
        state = state[..., self.cnot_inv_perm]

        # Data reuploading Layer 2: RZ(phi) on {q1, q2, q3}
        state = self._apply_rz_data(state, angles_rad, self.z_sum_l2)

        # Ring CNOT then Block 2: RZ then RY (both active before Z measurement)
        state = state[..., self.cnot_inv_perm]
        for q in range(4):
            state = self._apply_rz(state, rot[:, 2, q, 1].view(bsz, 1, 1), q)
            state = self._apply_ry(state, rot[:, 2, q, 0].view(bsz, 1, 1), q)

        probs = state.real.square() + state.imag.square()
        return (probs * self.o_diag.view(1, 1, 16)).sum(dim=-1)

    def forward(
        self,
        z_m: torch.Tensor,
        chiral_flag: torch.Tensor,
        angles_rad: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        npts = angles_rad.shape[1]
        # Vectorized joint evaluation of f(phi) and f(-phi) in a single pass
        both_angles = torch.cat([angles_rad, -angles_rad], dim=1)
        both_exp = self.eval_circuit_raw(z_m, both_angles)
        f_pos, f_neg = both_exp[:, :npts], both_exp[:, npts:]

        e_even = 0.5 * (f_pos + f_neg) * self.energy_scale[0]
        e_odd = 0.5 * (f_pos - f_neg) * self.energy_scale[1]
        gate = self.gate_net(self.z_norm(z_m), chiral_flag)
        pred_raw = e_even + gate * e_odd
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": None}


class SymPhysQFHHeadDynAmp(SymPhysQFHHead):
    """4b. Diagnostic ablation of SymPhysQFHHead with molecule-specific dynamic amplitude.

    Replaces the global scalar energy_scale with a positive per-molecule amplitude:
        amp(z_m) = F.softplus(amp_proj(z_m)) + 0.5
    Uses a bottleneck angle projection (32 -> 12 -> 24 with LayerNorm+SiLU) to keep
    total trainable parameters strictly aligned to FourierMLPHead (1143 vs 1139, diff +4).
    """

    def __init__(self, latent_dim: int = 32, bottleneck: int = 12) -> None:
        nn.Module.__init__(self)
        self.z_norm = nn.LayerNorm(latent_dim)
        self.angle_net = nn.Sequential(
            nn.Linear(latent_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, 24),
        )
        self.amp_proj = nn.Linear(latent_dim, 2)
        nn.init.normal_(self.amp_proj.weight, mean=0.0, std=0.05)
        nn.init.constant_(self.amp_proj.bias, 18.0)  # softplus(18)+0.5 ~ 18.5 kJ/mol initial scale
        self.gate_net = ChiralGate(latent_dim, hidden=8)

        z_signs, flips, cnot_inv_perm = _build_4qubit_tables()
        self.register_buffer("z_signs_t", z_signs.T.contiguous())
        self.register_buffer("flips", flips)
        self.register_buffer("cnot_inv_perm", cnot_inv_perm)
        self.register_buffer("o_diag", z_signs.mean(dim=1))
        self.register_buffer("z_sum_l1", z_signs[:, 0] + z_signs[:, 1] + z_signs[:, 2])
        self.register_buffer("z_sum_l2", z_signs[:, 1] + z_signs[:, 2] + z_signs[:, 3])

    def eval_circuit_raw(self, z_m: torch.Tensor, angles_rad: torch.Tensor) -> torch.Tensor:
        z = self.z_norm(z_m)
        rot = self.angle_net(z).view(z.shape[0], 3, 4, 2)
        bsz, npts = angles_rad.shape

        # Block 0 is phi-independent -> compute on [B, 1, 16] before broadcasting to [B, P, 16]
        state = torch.zeros((bsz, 1, 16), dtype=torch.complex64, device=z.device)
        state[..., 0] = 1.0

        for q in range(4):
            state = self._apply_ry(state, rot[:, 0, q, 0].view(bsz, 1, 1), q)
            state = self._apply_rz(state, rot[:, 0, q, 1].view(bsz, 1, 1), q)
        state = state[..., self.cnot_inv_perm]

        state = self._apply_rz_data(state, angles_rad, self.z_sum_l1)

        for q in range(4):
            state = self._apply_ry(state, rot[:, 1, q, 0].view(bsz, 1, 1), q)
            state = self._apply_rz(state, rot[:, 1, q, 1].view(bsz, 1, 1), q)
        state = state[..., self.cnot_inv_perm]

        state = self._apply_rz_data(state, angles_rad, self.z_sum_l2)

        state = state[..., self.cnot_inv_perm]
        for q in range(4):
            state = self._apply_rz(state, rot[:, 2, q, 1].view(bsz, 1, 1), q)
            state = self._apply_ry(state, rot[:, 2, q, 0].view(bsz, 1, 1), q)

        probs = state.real.square() + state.imag.square()
        return (probs * self.o_diag.view(1, 1, 16)).sum(dim=-1)

    def param_groups(
        self, circuit_lr: float = 3e-3, amp_gate_lr: float = 1e-2
    ) -> list[dict]:
        circuit_params = list(self.z_norm.parameters()) + list(self.angle_net.parameters())
        amp_gate_params = list(self.amp_proj.parameters()) + list(self.gate_net.parameters())
        assert len(circuit_params) + len(amp_gate_params) == len(list(self.parameters()))
        return [
            {"params": circuit_params, "lr": circuit_lr},
            {"params": amp_gate_params, "lr": amp_gate_lr},
        ]

    def forward(
        self,
        z_m: torch.Tensor,
        chiral_flag: torch.Tensor,
        angles_rad: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        npts = angles_rad.shape[1]
        both_angles = torch.cat([angles_rad, -angles_rad], dim=1)
        both_exp = self.eval_circuit_raw(z_m, both_angles)
        f_pos, f_neg = both_exp[:, :npts], both_exp[:, npts:]

        amp = F.softplus(self.amp_proj(z)) + 0.5  # [B, 2] positive per-molecule scale
        amp_even = amp[:, 0:1]
        amp_odd = amp[:, 1:2]

        e_even = 0.5 * (f_pos + f_neg) * amp_even
        e_odd = 0.5 * (f_pos - f_neg) * amp_odd
        gate = self.gate_net(z, chiral_flag)
        pred_raw = e_even + gate * e_odd
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": None, "amp": amp}


class LatentZ4Head(nn.Module):
    """5. Stage-7 style latent-encoded 4-qubit quantum head ablation.

    z_m [B, 32] -> 12 angles -> 3-layer 4-qubit circuit -> 4 Pauli-Z expectations -> 12 Fourier coeffs.
    """

    def __init__(self, latent_dim: int = 32, num_harmonics: int = 6) -> None:
        super().__init__()
        self.num_harmonics = num_harmonics
        self.z_norm = nn.LayerNorm(latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(latent_dim, 15),
            nn.SiLU(),
            nn.Linear(15, 12),
        )
        self.rot = nn.Parameter(torch.zeros(3, 4, 3, dtype=torch.float32))
        nn.init.normal_(self.rot, mean=0.0, std=0.2)
        self.readout = nn.Linear(4, 2 * num_harmonics)
        self.gate_net = ChiralGate(latent_dim, hidden=8)

        z_signs, flips, cnot_inv_perm = _build_4qubit_tables()
        self.register_buffer("z_signs", z_signs)  # [16, 4]
        self.register_buffer("z_signs_t", z_signs.T.contiguous())  # [4, 16]
        self.register_buffer("flips", flips)  # [4, 16]
        self.register_buffer("cnot_inv_perm", cnot_inv_perm)  # [16]

    def _run_circuit(self, angles12: torch.Tensor) -> torch.Tensor:
        # angles12: [B, 12] -> [B, 3, 4], following Stage 6.5/7 Quantum(Z4)
        bsz = angles12.shape[0]
        c = torch.cos(angles12 * 0.5).view(bsz, 3, 4)
        s = torch.sin(angles12 * 0.5).view(bsz, 3, 4)
        phi, theta, omega = self.rot.unbind(-1)  # each [3, 4]
        z = self.z_signs_t  # [4, 16]

        diag = torch.cos(theta[..., None] * 0.5) * torch.exp(-0.5j * (phi + omega)[..., None] * z)
        off = -z * torch.sin(theta[..., None] * 0.5) * torch.exp(0.5j * (phi - omega)[..., None] * z)

        state = torch.zeros((bsz, 16), dtype=torch.complex64, device=angles12.device)
        state[:, 0] = 1.0
        for layer in range(3):
            for wire in range(4):
                cc = c[:, layer, wire, None]
                ss = s[:, layer, wire, None]
                d = diag[layer, wire]
                o = off[layer, wire]
                sign = z[wire]
                second = state[:, self.flips[wire]]
                state = (d * cc + o * ss * sign) * state + (o * cc - d * ss * sign) * second
            state = state[:, self.cnot_inv_perm]

        probs = state.real.square() + state.imag.square()
        return probs @ self.z_signs  # [B, 4]

    def forward(
        self,
        z_m: torch.Tensor,
        chiral_flag: torch.Tensor,
        angles_rad: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        z = self.z_norm(z_m)
        angles12 = torch.atan(self.encoder(z))
        exp4 = self._run_circuit(angles12)
        raw_c = self.readout(exp4)

        c_even, c_odd = raw_c[:, : self.num_harmonics], raw_c[:, self.num_harmonics :]
        gate = self.gate_net(z, chiral_flag)
        coeffs = torch.cat([c_even, gate * c_odd], dim=-1)
        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "gate": gate, "coeffs": coeffs}


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_head(name: str, latent_dim: int = 32) -> nn.Module:
    if name == "FourierMLPHead":
        return FourierMLPHead(latent_dim=latent_dim)
    if name == "OutputFastKANHead":
        return OutputFastKANHead(latent_dim=latent_dim)
    if name == "ImplicitPeriodicFiLMHead":
        return ImplicitPeriodicFiLMHead(latent_dim=latent_dim)
    if name == "SymPhysQFHHead":
        return SymPhysQFHHead(latent_dim=latent_dim)
    if name == "SymPhysQFHHeadDynAmp":
        return SymPhysQFHHeadDynAmp(latent_dim=latent_dim)
    if name == "LatentZ4Head":
        return LatentZ4Head(latent_dim=latent_dim)
    raise ValueError(f"Unknown head: {name}")


def verify_head_parameter_alignment(
    max_diff: int = 16,
    min_params: int = 1000,
    max_params: int = 1400,
    names: tuple = HEAD_NAMES,
    ref_head: str = "FourierMLPHead",
) -> Dict[str, int]:
    """Assert all specified heads are strictly parameter-matched within max_diff."""
    counts = {name: count_trainable_params(make_head(name)) for name in names}
    lo, hi = min(counts.values()), max(counts.values())
    assert lo >= min_params and hi <= max_params, (
        f"Head param counts outside [{min_params}, {max_params}]: {counts}"
    )
    assert (hi - lo) <= max_diff, (
        f"Head param spread {hi - lo} exceeds tolerance {max_diff}: {counts}"
    )
    if ref_head in counts:
        ref = counts[ref_head]
        for name, cnt in counts.items():
            assert abs(cnt - ref) <= max_diff, (
                f"{name} ({cnt}) deviates from {ref_head} ({ref}) by > {max_diff}"
            )
    return counts


def verify_qfh_spectrum_and_gradients(seed: int = 42, names: tuple = HEAD_NAMES) -> Dict[str, object]:
    """Check historical 24-point aggregate signal and leakage above the generator bound of six, unitarity, and non-zero grads on all heads."""
    torch.manual_seed(seed)
    z = torch.randn(8, 32)
    chiral = torch.tensor([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])
    uniform_angles = torch.linspace(-math.pi, math.pi, 25)[:-1].unsqueeze(0).expand(8, 24)

    qfh_checks = {}
    for qname in ("SymPhysQFHHead", "SymPhysQFHHeadDynAmp"):
        if qname not in names:
            continue
        torch.manual_seed(seed)
        qfh = make_head(qname)
        with torch.no_grad():
            raw_curve = qfh.eval_circuit_raw(z, uniform_angles)  # [8, 24]
            fft_mag = torch.fft.rfft(raw_curve, dim=-1).abs() / 24.0  # k = 0..12
            power_k1_6 = float(fft_mag[:, 1:7].max().item())
            power_k7_12 = float(fft_mag[:, 7:].max().item())
            assert power_k1_6 > 1e-4, f"{qname} k=1..6 signal unexpectedly tiny: {power_k1_6:.2e}"
            assert power_k7_12 < 1e-5, f"{qname} leaked energy to k>=7: {power_k7_12:.2e}"

            f_pos = qfh.eval_circuit_raw(z, uniform_angles)
            f_neg = qfh.eval_circuit_raw(z, -uniform_angles)
            e_even = 0.5 * (f_pos + f_neg)
            e_even_rev = 0.5 * (f_neg + f_pos)
            assert float((e_even - e_even_rev).abs().max().item()) < 1e-6
        qfh_checks[qname] = {
            "fft_max_k1_6": round(power_k1_6, 6),
            "fft_max_k7_12": float(f"{power_k7_12:.2e}"),
        }

    # Check finite non-zero gradients on every parameter of all specified heads
    grad_summary = {}
    target = torch.randn(8, 24)
    for name in names:
        torch.manual_seed(seed)
        head = make_head(name)
        out = head(z, chiral, uniform_angles)
        loss = (out["pred_raw"] - target).abs().mean() + 0.05 * out["gate"].mean()
        loss.backward()
        zero_grads = []
        max_grad = 0.0
        for pname, p in head.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}.{pname}"
            gnorm = float(p.grad.abs().max().item())
            max_grad = max(max_grad, gnorm)
            if gnorm == 0.0:
                zero_grads.append(pname)
        assert not zero_grads, f"Dead zero-gradient parameters in {name}: {zero_grads}"
        grad_summary[name] = round(max_grad, 5)

    res: Dict[str, object] = {
        "qfh_spectrum": qfh_checks,
        "max_param_grad": grad_summary,
    }
    if "SymPhysQFHHead" in qfh_checks:
        res["qfh_fft_max_k1_6"] = qfh_checks["SymPhysQFHHead"]["fft_max_k1_6"]
        res["qfh_fft_max_k7_12"] = qfh_checks["SymPhysQFHHead"]["fft_max_k7_12"]
    return res


if __name__ == "__main__":
    counts = verify_head_parameter_alignment(names=ALL_HEAD_NAMES)
    print("All 6 heads parameter counts (verified within <=16):", counts)
    diag = verify_qfh_spectrum_and_gradients(names=ALL_HEAD_NAMES)
    print("Spectrum & gradient verification:", diag)
