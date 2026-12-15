"""External PINN and PINNMamba baselines used by the benchmark scripts."""
import sys
from pathlib import Path

import torch.nn as nn

# The PINNMamba repository sits next to the pinnsformer package.
_PINNMAMBA = Path(__file__).resolve().parents[2] / "PINNMamba"
if str(_PINNMAMBA) not in sys.path:
    sys.path.insert(0, str(_PINNMAMBA))

from models.PINN import Model as _PINN  # noqa: E402
from models.PINNMamba import Model as _PINNMamba  # noqa: E402


class PINNBaseline(nn.Module):
    def __init__(self, d_out=1, d_hidden=512, d_model=32, N=1, heads=2):
        super().__init__()
        self.net = _PINN(
            in_dim=2, hidden_dim=d_hidden, out_dim=d_out, num_layer=4
        )

    def forward(self, x, t):
        return self.net(x, t)


class PINNMambaBaseline(nn.Module):
    def __init__(self, d_out=1, d_hidden=512, d_model=32, N=1, heads=2):
        super().__init__()
        self.net = _PINNMamba(
            in_dim=2, out_dim=d_out, hidden_dim=d_model,
            num_layer=N, heads=heads,
        )

    def forward(self, x, t):
        return self.net(x, t)
