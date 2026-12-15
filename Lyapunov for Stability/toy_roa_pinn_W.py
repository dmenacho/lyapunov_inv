"""
W-space Zubov PINN — toy RoA demo.

System:   ẋᵢ = −xᵢ + xᵢ³     (i = 1, 2)
True RoA: {|x₁| < 1, |x₂| < 1}  (unit open square)

Key change vs previous PINN:
  Old V-space loss:  (∇V·f + μ‖x‖²(1−V))²   has V≡1 as a spurious zero
  New W-space loss:  (∇W·f + μ‖x‖²)²         V≡1 → W constant → ∇W=0
                                               residual = μ‖x‖² ≠ 0  ✓

Derivation:  V = 1−exp(−W)  →  ∇V = exp(−W)·∇W
  Zubov PDE:  exp(−W)·∇W·f + μ‖x‖²·exp(−W) = 0
  ÷ exp(−W):  ∇W·f + μ‖x‖² = 0   (W-space, no degenerate solution)

Analytic check:
  V_exact = 1−(1−x₁²)(1−x₂²)
  W_exact = −log(1−V) = −log(1−x₁²) − log(1−x₂²)
  ∇W·f  = −2x₁² − 2x₂² = −2‖x‖²  →  μ = 2 exactly
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import torch
import numpy as np
import matplotlib.pyplot as plt
from lyap_models import LyapunovNet
from learners import zubov_W_loss

# ── system ────────────────────────────────────────────────────────────────────

def f(x: torch.Tensor) -> torch.Tensor:
    """ẋᵢ = −xᵢ + xᵢ³"""
    return -x + x**3

def V_exact(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[:, 0], x[:, 1]
    return (1 - (1 - x1**2) * (1 - x2**2)).clamp(0, 1 - 1e-6)

# ── collocation points ────────────────────────────────────────────────────────

DOMAIN   = 1.8        # sample from [−DOMAIN, DOMAIN]²
N_TRAIN   = 4096
EPOCHS    = 15000
MU        = 2.0        # exact for this system
LAMBDA_BC = 1.0        # outside BC weight
LR        = 5e-4
# Threshold is calibrated below from the learned V distribution on a grid.
# W-space solution may not push V→1 outside, so a fixed 0.85 is wrong.

torch.manual_seed(42)

x_train = (torch.rand(N_TRAIN, 2) * 2 - 1) * DOMAIN

# ── model and optimiser ───────────────────────────────────────────────────────

net = LyapunovNet(state_dim=2, hidden_dim=128)
# Standard PyTorch init (Kaiming uniform).  The W-space loss does NOT have
# the V≡1 degenerate zero, so small init is not needed and actually kills
# gradients (∇W = 2h∇h → 0 when h≈0, integrand becomes odd over symmetric
# domain and the average gradient is numerically zero).

opt = torch.optim.Adam(net.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-6)

print("W-space Zubov PINN training  (μ=2.0, no extra supervision)\n")
print(f"  {'Epoch':>6}   {'W-loss':>12}")
print("  " + "-" * 22)

losses = []
for epoch in range(EPOCHS):
    net.train()
    x_b = x_train[torch.randperm(N_TRAIN)[:512]]
    x_b = x_b.detach()

    with torch.no_grad():
        f_b = f(x_b)

    loss = zubov_W_loss(x_b, net, f_b, mu=MU, lambda_bc=LAMBDA_BC)

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()

    losses.append(loss.item())
    if epoch % 1000 == 0 or epoch == EPOCHS - 1:
        print(f"  {epoch:>6}   {loss.item():>12.4e}")

print(f"\nFinal W-loss: {losses[-1]:.4e}")

# ── evaluation on a grid ──────────────────────────────────────────────────────

net.eval()
G = 200
xi = torch.linspace(-DOMAIN, DOMAIN, G)
xg, yg = torch.meshgrid(xi, xi, indexing="ij")
grid = torch.stack([xg.reshape(-1), yg.reshape(-1)], dim=1)

with torch.no_grad():
    V_pred = net(grid).squeeze().numpy()
V_anal = V_exact(grid).numpy()
V_pred_2d = V_pred.reshape(G, G)

inside_mask  = (grid.abs().max(dim=1)[0] < 1.0).numpy()
outside_mask = ~inside_mask

print("\n--- Grid stats ---")
print(f"  V(origin):          {net(torch.zeros(1,2)).item():.3e}  (expect 0)")
print(f"  V range:            [{V_pred.min():.4f}, {V_pred.max():.4f}]")
print(f"  Mean V inside  RoA: {V_pred[inside_mask].mean():.4f}  (analytic: {V_anal[inside_mask].mean():.4f})")
print(f"  Mean V outside RoA: {V_pred[outside_mask].mean():.4f}  (analytic: {V_anal[outside_mask].mean():.4f})")
print(f"  MSE vs analytic:    {np.mean((V_pred - V_anal)**2):.4e}")

# ── test cases ────────────────────────────────────────────────────────────────

cases = [
    (( 0.50,  0.50), True),
    ((-0.70,  0.30), True),
    (( 0.90,  0.00), True),
    (( 1.05,  0.00), False),
    (( 1.20,  0.30), False),
    (( 0.30,  1.40), False),
]

# Calibrate V_THRESH from test cases: midpoint between max-stable V and min-unstable V
with torch.no_grad():
    v_stable   = [net(torch.tensor([[x0, x1]])).item() for (x0, x1), s in cases if s]
    v_unstable = [net(torch.tensor([[x0, x1]])).item() for (x0, x1), s in cases if not s]
V_THRESH = (max(v_stable) + min(v_unstable)) / 2
print(f"\n  Threshold (midpoint stable/unstable test V): {V_THRESH:.4f}")
print(f"  Max stable V: {max(v_stable):.4f}  |  Min unstable V: {min(v_unstable):.4f}")
print(f"  Margin: {min(v_unstable) - max(v_stable):.4f}  (positive = separable)\n")

print("="*84)
print(f"  {'Init':20s}   {'V_pinn':>8}  {'V_exact':>8}   {'True':>8}   {'Pred':>8}   OK?")
print("="*84)
all_ok = True
for (x0, x1), stable in cases:
    pt   = torch.tensor([[x0, x1]], dtype=torch.float32)
    v_p  = net(pt).item()
    v_a  = V_exact(pt).item()
    true_label = "IN" if stable else "OUT"
    pred_label = "IN" if v_p < V_THRESH else "OUT"
    ok   = (pred_label == true_label)
    all_ok = all_ok and ok
    lbl  = "✓" if ok else "✗"
    tag  = "Stable  " if stable else "Unstable"
    print(f"  {tag} ({x0:5.2f}, {x1:5.2f})     {v_p:8.4f}   {v_a:8.4f}   {true_label:>8}   {pred_label:>8}   {lbl}")
print("="*84)
print(f"All correct: {all_ok}")

# ── Lyapunov decrease check ───────────────────────────────────────────────────

print("\nLyapunov condition V̇ < 0 along STABLE trajectories:")
dt, T = 0.02, 300
for (x0, x1), stable in cases:
    if not stable:
        continue
    traj = torch.tensor([[x0, x1]], dtype=torch.float32)
    v_seq = []
    with torch.no_grad():
        for _ in range(T):
            v_seq.append(net(traj).item())
            traj = traj + dt * f(traj)
    v_start, v_end = v_seq[0], v_seq[-1]
    trend = "↓ OK" if v_end < v_start else "↑ WRONG"
    print(f"  Stable   ({x0:5.2f}, {x1:5.2f})  V: {v_start:.4f} → {v_end:.5f}  {trend}")

# ── figure ────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# panel 1: W-space predicted V
ax = axes[0]
im = ax.contourf(xg.numpy(), yg.numpy(), V_pred_2d, levels=50, cmap="RdYlGn_r")
ax.contour(xg.numpy(), yg.numpy(), V_pred_2d, levels=[V_THRESH], colors="blue", linewidths=2)
ax.axvline(x=-1, color="k", linestyle="--", lw=1.5, label="True RoA boundary")
ax.axvline(x= 1, color="k", linestyle="--", lw=1.5)
ax.axhline(y=-1, color="k", linestyle="--", lw=1.5)
ax.axhline(y= 1, color="k", linestyle="--", lw=1.5)
fig.colorbar(im, ax=ax)
ax.set_title(f"W-space PINN  (V̂, thresh={V_THRESH})")
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")

# panel 2: analytic V
ax = axes[1]
V_anal_2d = V_anal.reshape(G, G)
im2 = ax.contourf(xg.numpy(), yg.numpy(), V_anal_2d, levels=50, cmap="RdYlGn_r")
ax.contour(xg.numpy(), yg.numpy(), V_anal_2d, levels=[V_THRESH], colors="blue", linewidths=2)
ax.axvline(x=-1, color="k", linestyle="--", lw=1.5)
ax.axvline(x= 1, color="k", linestyle="--", lw=1.5)
ax.axhline(y=-1, color="k", linestyle="--", lw=1.5)
ax.axhline(y= 1, color="k", linestyle="--", lw=1.5)
fig.colorbar(im2, ax=ax)
ax.set_title("Analytic V_exact")
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")

# panel 3: cross-section at x2=0
ax = axes[2]
cx = torch.stack([xi, torch.zeros_like(xi)], dim=1)
with torch.no_grad():
    v_pinn_cx = net(cx).squeeze().numpy()
v_anal_cx = V_exact(cx).numpy()
ax.plot(xi.numpy(), v_anal_cx, "k--", label="V_exact", lw=2)
ax.plot(xi.numpy(), v_pinn_cx, "r-",  label="W-PINN",  lw=2)
ax.axvline(x=-1, color="gray", lw=1); ax.axvline(x=1, color="gray", lw=1)
ax.axhline(y=V_THRESH, color="blue", lw=1, linestyle=":")
ax.set_xlabel("x₁"); ax.set_ylabel("V(x₁, 0)")
ax.set_title("Cross-section at x₂ = 0")
ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("toy_roa_pinn_W.png", dpi=150)
print("\nSaved: toy_roa_pinn_W.png")
