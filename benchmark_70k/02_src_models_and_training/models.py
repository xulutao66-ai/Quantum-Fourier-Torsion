#!/usr/bin/env python3
"""Backbone models for THEMol 70k torsion PES direct prediction.

Implements:
1. LegacyAxisGNN: 2-layer 32-dim mean-aggregation GNN baseline with axis-reversal
   symmetric readout.
2. GrappaGPS: 3-layer residual directed-edge D-MPNN (hidden=64) + 2-layer
   SPD-biased lightweight Graph Transformer (4 heads, hidden=64) + Grappa-style
   axis-reversal symmetric readout & 1-4 cross-axis steric pooling -> 32-dim
   latent z_m -> soft chiral-gated even/odd Fourier head.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def fourier_basis(angles_rad: torch.Tensor, num_harmonics: int = 6) -> torch.Tensor:
    """Build native measured-angle Fourier basis [B, 2*K, P].

    First K rows are cos(k * phi) for k=1..K; next K rows are sin(k * phi).
    """
    k = torch.arange(1, num_harmonics + 1, device=angles_rad.device, dtype=angles_rad.dtype)
    k_phi = angles_rad.unsqueeze(1) * k.view(1, num_harmonics, 1)
    return torch.cat([torch.cos(k_phi), torch.sin(k_phi)], dim=1)


def align_zero_gauge(pred_raw: torch.Tensor, tau: float = 0.0) -> torch.Tensor:
    """Zero-gauge minimum-energy baseline alignment.

    When tau > 1e-4, uses shift-equivariant Boltzmann softmin:
        sum_p softmax(-E / tau)_p * E_p
    which smoothly anneals to exact min(E) as tau -> 0 without log(P) bias.
    """
    if tau > 1e-4:
        w = torch.softmax(-pred_raw / tau, dim=-1)
        base = (w * pred_raw).sum(dim=-1, keepdim=True)
    else:
        base = pred_raw.amin(dim=-1, keepdim=True)
    return pred_raw - base


def reverse_batch_axis(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return a shallow copy of batch with torsion axis (i,j,k,l) -> (l,k,j,i)."""
    rev = dict(batch)
    rev["torsion_global"] = batch["torsion_global"].flip(1)
    rev["torsion_bonds"] = batch["torsion_bonds"].flip(1)
    side = batch["side_id"]
    rev["side_id"] = torch.where(
        side == 0,
        torch.ones_like(side),
        torch.where(side == 1, torch.zeros_like(side), side),
    )
    return rev


class LegacyAxisGNN(nn.Module):
    """2-layer 32-dim residual mean-aggregation GNN with axis-reversal symmetry."""

    def __init__(
        self,
        node_dim: int = 32,
        edge_dim: int = 10,
        hidden: int = 32,
        num_layers: int = 2,
        num_harmonics: int = 6,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.num_harmonics = num_harmonics

        self.base = nn.Sequential(nn.Linear(node_dim, hidden), nn.SiLU())
        self.messages = nn.ModuleList(
            nn.Linear(hidden + edge_dim, hidden) for _ in range(num_layers)
        )
        self.updates = nn.ModuleList(
            nn.Linear(2 * hidden, hidden) for _ in range(num_layers)
        )
        readout_in = 5 * hidden + 4 * edge_dim
        self.readout_hidden = nn.Sequential(nn.Linear(readout_in, hidden), nn.SiLU())
        self.out_head = nn.Linear(hidden, 2 * num_harmonics)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        x = batch["x"]
        edge_index = batch["edge_index"]
        edge_attr = batch["edge_attr"]
        q = batch["torsion_global"]
        tb = batch["torsion_bonds"]
        batch_idx = batch["batch_idx"]
        node_counts = batch["node_counts"].to(x.dtype).unsqueeze(1)
        angles_rad = batch["angles_rad"]

        num_nodes = x.shape[0]
        num_graphs = q.shape[0]

        h = self.base(x)
        src, dst = edge_index[0], edge_index[1]
        deg = torch.bincount(dst, minlength=num_nodes).clamp(min=1).to(h.dtype).unsqueeze(1)

        for msg_lin, upd_lin in zip(self.messages, self.updates):
            msg = F.silu(msg_lin(torch.cat([h[src], edge_attr], dim=1)))
            nei = h.new_zeros((num_nodes, self.hidden)).index_add_(0, dst, msg) / deg
            h = h + F.silu(upd_lin(torch.cat([h, nei], dim=1)))

        pool = h.new_zeros((num_graphs, self.hidden)).index_add_(0, batch_idx, h) / node_counts
        edge_graph = batch_idx[dst]
        edge_deg = torch.bincount(edge_graph, minlength=num_graphs).clamp(min=1).to(h.dtype).unsqueeze(1)
        edge_pool = h.new_zeros((num_graphs, edge_attr.shape[1])).index_add_(0, edge_graph, edge_attr) / edge_deg

        def encode_dir(path: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
            feat = torch.cat([h[path].flatten(start_dim=1), pool, bonds.flatten(start_dim=1), edge_pool], dim=1)
            return self.readout_hidden(feat)

        z_fwd = encode_dir(q, tb)
        z_rev = encode_dir(q.flip(1), tb.flip(1))
        z_m = 0.5 * (z_fwd + z_rev)
        coeffs = 0.5 * (self.out_head(z_fwd) + self.out_head(z_rev))

        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "coeffs": coeffs, "z_m": z_m, "gate": None}


class SPDTransformerLayer(nn.Module):
    """Lightweight pre-LN Graph Transformer layer with shortest-path-distance bias."""

    def __init__(
        self,
        hidden: int = 64,
        num_heads: int = 4,
        max_spd: int = 8,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert hidden % num_heads == 0
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.spd_bias = nn.Embedding(max_spd + 1, num_heads)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h_pad: torch.Tensor,
        spd_pad: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        # h_pad: [B, Nmax, D], spd_pad: [B, Nmax, Nmax], pad_mask: [B, Nmax] bool
        bsz, nmax, dim = h_pad.shape
        x = self.ln1(h_pad)
        qkv = self.qkv(x).view(bsz, nmax, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, Nmax, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        bias = self.spd_bias(spd_pad).permute(0, 3, 1, 2)  # [B, H, Nmax, Nmax]
        logits = logits + bias
        logits = logits.masked_fill(~pad_mask[:, None, None, :], -1e9)

        attn = torch.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, nmax, dim)
        h_pad = h_pad + self.resid_drop(self.proj(out))
        h_pad = h_pad * pad_mask.unsqueeze(-1)

        h_pad = h_pad + self.ffn(self.ln2(h_pad))
        h_pad = h_pad * pad_mask.unsqueeze(-1)
        return h_pad


class GrappaGPS(nn.Module):
    """3-layer residual D-MPNN + 2-layer SPD-biased Graph Transformer + Grappa readout."""

    def __init__(
        self,
        node_dim: int = 32,
        edge_dim: int = 10,
        hidden: int = 64,
        dmpnn_layers: int = 3,
        gps_layers: int = 2,
        num_heads: int = 4,
        latent_dim: int = 32,
        num_harmonics: int = 6,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.latent_dim = latent_dim
        self.num_harmonics = num_harmonics

        # 1. Input encoders
        self.node_enc = nn.Sequential(nn.Linear(node_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.edge_init = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.SiLU())

        # 2. 3-layer residual directed-edge D-MPNN
        self.dmpnn_upd = nn.ModuleList(nn.Linear(3 * hidden, hidden) for _ in range(dmpnn_layers))
        self.dmpnn_norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(dmpnn_layers))
        self.node_dmpnn_upd = nn.Linear(2 * hidden, hidden)
        self.node_dmpnn_norm = nn.LayerNorm(hidden)

        # 3. 2-layer SPD-biased lightweight Graph Transformer
        self.gps_layers = nn.ModuleList(
            SPDTransformerLayer(hidden=hidden, num_heads=num_heads, max_spd=8, dropout=dropout)
            for _ in range(gps_layers)
        )
        self.post_gps_norm = nn.LayerNorm(hidden)

        # 4. 1-4 cross-axis steric pooling (1-2 hop neighborhoods on j/k sides)
        self.hop_emb = nn.Embedding(7, 16)
        self.steric_proj = nn.Sequential(
            nn.Linear(hidden + 16, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.steric_weight = nn.Linear(hidden, 1)
        self.steric_side_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.steric_interact_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # 5. Grappa-style axis-reversal symmetric readout -> 32-dim z_m
        # [h_i, h_j, h_k, h_l, u_j, u_k, h_steric, h_graph, b_ij, b_jk, b_kl, formal_charge]
        readout_in = 8 * hidden + 3 * edge_dim + 1
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        )

        # 6. Soft chiral-gated even/odd Fourier head
        self.head_even = nn.Linear(latent_dim, num_harmonics)
        self.head_odd = nn.Linear(latent_dim, num_harmonics)
        self.gate_net = nn.Sequential(
            nn.Linear(latent_dim + 1, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def _pool_steric_side(
        self,
        h_s: torch.Tensor,
        w_s: torch.Tensor,
        mask: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        m = mask.to(h_s.dtype).unsqueeze(1)
        cnt = h_s.new_zeros((num_graphs, 1)).index_add_(0, batch_idx, m).clamp(min=1.0)
        mean_pool = h_s.new_zeros((num_graphs, self.hidden)).index_add_(0, batch_idx, h_s * m) / cnt
        bulk_pool = h_s.new_zeros((num_graphs, self.hidden)).index_add_(0, batch_idx, (h_s * w_s) * m) / 4.0
        return self.steric_side_mlp(torch.cat([mean_pool, bulk_pool], dim=1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        x = batch["x"]
        edge_index = batch["edge_index"]
        edge_attr = batch["edge_attr"]
        side_id = batch["side_id"]
        hop_to_axis = batch["hop_to_axis"]
        q = batch["torsion_global"]
        tb = batch["torsion_bonds"]
        meta = batch["meta"]
        angles_rad = batch["angles_rad"]
        batch_idx = batch["batch_idx"]
        node_local_idx = batch["node_local_idx"]
        node_counts = batch["node_counts"].to(x.dtype).unsqueeze(1)
        spd_pad = batch["spd_padded"]
        pad_mask = batch["pad_mask"]

        num_nodes = x.shape[0]
        num_edges = edge_index.shape[1]
        num_graphs = q.shape[0]

        # 1. Encode nodes and directed edges
        h0 = self.node_enc(x)
        e0 = self.edge_enc(edge_attr)
        src, dst = edge_index[0], edge_index[1]
        rev_idx = torch.arange(num_edges, device=x.device, dtype=torch.long) ^ 1
        deg = torch.bincount(dst, minlength=num_nodes).to(h0.dtype).unsqueeze(1)
        deg_minus_1 = (deg[src] - 1.0).clamp(min=1.0)

        m_e = self.edge_init(torch.cat([h0[src], e0], dim=1))

        # 2. 3-layer residual D-MPNN (non-backtracking directed message passing)
        for upd_lin, norm in zip(self.dmpnn_upd, self.dmpnn_norm):
            agg_node = h0.new_zeros((num_nodes, self.hidden)).index_add_(0, dst, m_e)
            msg_in = (agg_node[src] - m_e[rev_idx]) / deg_minus_1
            m_e = m_e + F.silu(norm(upd_lin(torch.cat([m_e, msg_in, e0], dim=1))))

        agg_in = h0.new_zeros((num_nodes, self.hidden)).index_add_(0, dst, m_e) / deg.clamp(min=1.0)
        h = h0 + F.silu(self.node_dmpnn_norm(self.node_dmpnn_upd(torch.cat([h0, agg_in], dim=1))))

        # 3. 2-layer SPD-biased Graph Transformer
        nmax = pad_mask.shape[1]
        h_pad = h.new_zeros((num_graphs, nmax, self.hidden))
        h_pad[batch_idx, node_local_idx] = h
        for layer in self.gps_layers:
            h_pad = layer(h_pad, spd_pad, pad_mask)
        h = self.post_gps_norm(h_pad[batch_idx, node_local_idx])

        # 4. 1-4 cross-axis steric pooling (1-2 hop neighborhoods on j and k sides)
        h_s = self.steric_proj(torch.cat([h, self.hop_emb(hop_to_axis.clamp(0, 6))], dim=1))
        w_s = torch.sigmoid(self.steric_weight(h_s))
        near_mask = (hop_to_axis >= 1) & (hop_to_axis <= 2)
        mask_j = (side_id == 0) & near_mask
        mask_k = (side_id == 1) & near_mask

        u_j = self._pool_steric_side(h_s, w_s, mask_j, batch_idx, num_graphs)
        u_k = self._pool_steric_side(h_s, w_s, mask_k, batch_idx, num_graphs)
        h_steric = self.steric_interact_mlp(
            torch.cat([u_j + u_k, u_j * u_k, (u_j - u_k).abs()], dim=1)
        )

        # 5. Grappa-style axis-reversal symmetric readout -> z_m [B, 32]
        h_graph = h.new_zeros((num_graphs, self.hidden)).index_add_(0, batch_idx, h) / node_counts
        q_h = h[q]  # [B, 4, hidden]
        q_charge = meta[:, 0:1]

        in_fwd = torch.cat(
            [q_h.flatten(1), u_j, u_k, h_steric, h_graph, tb.flatten(1), q_charge],
            dim=1,
        )
        in_rev = torch.cat(
            [q_h.flip(1).flatten(1), u_k, u_j, h_steric, h_graph, tb.flip(1).flatten(1), q_charge],
            dim=1,
        )
        z_m = 0.5 * (self.readout_mlp(in_fwd) + self.readout_mlp(in_rev))

        # 6. Soft chiral-gated even/odd Fourier head
        c_even = self.head_even(z_m)
        c_odd = self.head_odd(z_m)
        has_chiral = meta[:, 1:2]
        gate = torch.sigmoid(self.gate_net(torch.cat([z_m, has_chiral], dim=1)))
        coeffs = torch.cat([c_even, gate * c_odd], dim=1)

        basis = fourier_basis(angles_rad, self.num_harmonics)
        pred_raw = torch.einsum("bc,bcp->bp", coeffs, basis)
        return {"pred_raw": pred_raw, "coeffs": coeffs, "z_m": z_m, "gate": gate}
