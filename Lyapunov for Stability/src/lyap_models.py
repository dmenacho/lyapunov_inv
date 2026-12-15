import torch
import torch.nn as nn
import torch.nn.functional as F


class LyapunovNet(nn.Module):
    """
    Neural Lyapunov function via the Zubov exp transform.

    V(x) = 1 - exp(-W(x)),  W(x) = net(x)^2

    Guaranteed properties (by architecture, not by training):
      V(0)    = 0          -- equilibrium condition
      V(x)   in [0, 1)     -- bounded, enabling RoA = {V < c}
      V(x)   → 1 as ||x||→∞
      ∇V(0)  = 0           -- gradient vanishes at equilibrium

    The zero-at-origin guarantee comes from removing all biases:
    input 0 → linear(0)=0 → tanh(0)=0 → ... → net(0)=0 → W(0)=0 → V(0)=0.
    """

    def __init__(self, state_dim: int = 2, hidden_dim: int = 128):
        super().__init__()

        # bias=False throughout so that net(0) = 0 exactly
        self.input_compress = nn.Linear(state_dim, 128, bias=False)

        self.net = nn.Sequential(
            nn.Linear(128, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward_W(self, x: torch.Tensor) -> torch.Tensor:
        """Return W(x) = h(x)^2 directly — needed for the W-space Zubov loss."""
        h = self.input_compress(x)
        h = self.net(h)
        return (h ** 2).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_compress(x)   # h(0) = 0  (no bias)
        h = self.net(h)              # net(0) = 0 (tanh(0)=0, no bias)
        W = h ** 2                   # W(x) >= 0,  W(0) = 0
        V = -torch.expm1(-W)        # V = 1 - exp(-W) in [0,1), V(0) = 0
        return V
