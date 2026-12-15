"""Scale-aware anisotropic positional encoding for PINNsFormer (pilot).

This is a deliberately small prototype of the "scale-aware positional
encoding" idea, not the final paper method.  It keeps the PINNsFormer
backbone unchanged and adds a Fourier positional encoding before the
encoder:

- x: absolute spatial phase with a learnable spatial bandwidth;
- t: phase relative to the local pseudo-sequence window,
  ``(t - t[0]) / (t[-1] - t[0])``, so the token pattern is normalized by
  the sequence span instead of the absolute dt.

The temporal branch is therefore invariant to the choice of dt for a fixed
k, while the original (x, t) embedding still carries absolute time.  The
encoding is anisotropic because x and t use different coordinate systems.
"""

import math

import torch
import torch.nn as nn

from model.pinnsformer import PINNsformer


class ScaleAwarePINNsformer(PINNsformer):
    def __init__(self, d_out, d_model, d_hidden, N, heads):
        super().__init__(d_out, d_model, d_hidden, N, heads)
        # 4 Fourier features (sin/cos for x and relative t) -> d_model.
        self.pos_proj = nn.Linear(4, d_model, bias=False)
        self.log_bw_x = nn.Parameter(torch.tensor(0.0))  # exp(0) = 1
        # Start as a small correction to the original embedding; the scale
        # is learned during training.
        self.pe_scale = nn.Parameter(torch.tensor(-6.0))

    def forward(self, x, t):
        src = self.linear_emb(torch.cat((x, t), dim=-1))

        # Absolute spatial phase: x is in [0, 2*pi], bw_x is learnable.
        bw_x = torch.exp(self.log_bw_x)
        px = x * bw_x

        # Relative temporal phase inside each pseudo-sequence.  This maps
        # k=5/dt=1e-4 and k=3/dt=1e-2 to the same normalized token pattern.
        t0 = t[:, :1, :]
        t1 = t[:, -1:, :]
        rel_t = (t - t0) / (t1 - t0).clamp_min(1e-8)

        pe = torch.cat(
            (
                torch.sin(px),
                torch.cos(px),
                torch.sin(math.pi * rel_t),
                torch.cos(math.pi * rel_t),
            ),
            dim=-1,
        )
        src = src + torch.sigmoid(self.pe_scale) * self.pos_proj(pe)

        e_outputs = self.encoder(src)
        d_output = self.decoder(src, e_outputs)
        return self.linear_out(d_output)
