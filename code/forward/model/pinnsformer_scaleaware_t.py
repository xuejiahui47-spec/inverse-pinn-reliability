"""Temporal-only ablation of SNAPE.

This removes the absolute x Fourier encoding and keeps only the
pseudo-sequence-relative temporal phase.  It is a diagnostic for the first
pilot, where the combined x+t encoding was much worse than the baseline on
k=5/dt=1e-4.
"""

import math

import torch
import torch.nn as nn

from model.pinnsformer import PINNsformer


class ScaleAwareTPINNsformer(PINNsformer):
    def __init__(self, d_out, d_model, d_hidden, N, heads):
        super().__init__(d_out, d_model, d_hidden, N, heads)
        self.pos_proj = nn.Linear(2, d_model, bias=False)
        self.pe_scale = nn.Parameter(torch.tensor(-3.0))

    def forward(self, x, t):
        src = self.linear_emb(torch.cat((x, t), dim=-1))

        t0 = t[:, :1, :]
        t1 = t[:, -1:, :]
        rel_t = (t - t0) / (t1 - t0).clamp_min(1e-8)

        pe = torch.cat(
            (torch.sin(math.pi * rel_t), torch.cos(math.pi * rel_t)),
            dim=-1,
        )
        src = src + torch.sigmoid(self.pe_scale) * self.pos_proj(pe)

        e_outputs = self.encoder(src)
        d_output = self.decoder(src, e_outputs)
        return self.linear_out(d_output)
