"""
toy_roa_pinn.py
---------------
PURE PINN (Zubov PDE) approach to learning the Lyapunov function.
No analytic target is used — only:
  1. Zubov PDE residual (physics)
  2. V(0) = 0  (architecture — bias-free + exp transform)
  3. V = 1 on ∂Ω  (domain boundary condition)

This is the correct formulation from LyZNet.
The Zubov PDE is a BOUNDARY VALUE PROBLEM:
  without (3) the loss has a degenerate zero at V≡1.
  with    (3) the problem is well-posed and has a unique solution.

SYSTEM    ẋᵢ = −xᵢ + xᵢ³     True RoA = unit square {|xᵢ|<1}
ANALYTIC  V = 1−(1−x₁²)(1−x₂²)   satisfies Zubov PDE with μ=2
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.lyap_models import LyapunovNet


# ── system ────────────────────────────────────────────────────────────────────

def f_system(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[:, 0], x[:, 1]
    return torch.stack([-x1 + x1 ** 3, -x2 + x2 ** 3], dim=1)

def V_analytic(x: torch.Tensor) -> torch.Tensor:
    """Ground truth for comparison only — NOT used in training."""
    x1, x2 = x[:, 0], x[:, 1]
    return (1 - (1 - x1**2) * (1 - x2**2)).clamp(0, 1-1e-6)

def simulate(x0, n=500, dt=0.02):
    traj = [x0.copy()]
    x = x0.copy()
    for _ in range(n):
        x = x + dt * np.array([-x[0]+x[0]**3, -x[1]+x[1]**3])
        traj.append(x.copy())
        if np.linalg.norm(x) > 25: break
    return np.array(traj)


# ── PINN loss: Zubov PDE + domain boundary condition ─────────────────────────

def pinn_loss(x_in: torch.Tensor,
              f_in: torch.Tensor,
              net: torch.nn.Module,
              mu: float = 2.0,
              w_pde: float = 1.0,
              w_bc: float = 10.0,
              bc_radius: float = 1.5):
    """
    Proper Zubov PINN loss.

    Term 1 — PDE residual (Zubov):
        (∇V·f  +  μ‖x‖²(1−V))²  averaged over interior collocation points.
        μ=2 is the exact value for this system.

    Term 2 — Domain boundary condition (Dirichlet):
        (1 − V(x))²  for points near the edge of the training domain |x|∞ > bc_radius.
        These points lie OUTSIDE the true RoA (unit square), so V should be ≈ 1.
        This anchors the BVP and prevents the degenerate V≡1 everywhere solution.

    Term 3 — V(0)=0  is guaranteed by the bias-free architecture + exp transform.
    """
    # PDE residual
    x = x_in.detach().requires_grad_(True)
    V = net(x).squeeze()
    V_grad = torch.autograd.grad(
        outputs=V.sum(), inputs=x, create_graph=True, retain_graph=True
    )[0]
    V_dot    = (V_grad * f_in).sum(dim=1)
    norm_sq  = (x ** 2).sum(dim=1)
    residual = V_dot + mu * norm_sq * (1.0 - V)
    pde_l    = residual.pow(2).mean()

    # Domain boundary condition
    V_b   = net(x_in.detach()).squeeze()
    on_bc = (x_in.detach().abs().max(dim=1)[0] > bc_radius)
    bc_l  = (1.0 - V_b[on_bc]).pow(2).mean() if on_bc.any() else torch.tensor(0.0)

    return w_pde * pde_l + w_bc * bc_l, pde_l.item(), bc_l.item()


# ── setup ─────────────────────────────────────────────────────────────────────

torch.manual_seed(0); np.random.seed(0)

DOMAIN = 1.8
N      = 15_000
MU     = 2.0      # exact Zubov coefficient for this system
W_PDE  = 1.0
W_BC   = 10.0     # boundary condition weight
BC_R   = 1.5      # |x|∞ > 1.5  →  outer shell, definitely outside RoA

def sample(n):
    x = torch.FloatTensor(n, 2).uniform_(-DOMAIN, DOMAIN)
    return x, f_system(x).detach()

x_tr, f_tr = sample(N)

net = LyapunovNet(state_dim=2, hidden_dim=128)

# Small-weight init is CRITICAL:
# starts V≈0 everywhere so the optimizer first "feels" the PDE gradient
# correctly, rather than collapsing to the degenerate V≡1 fixed-point.
with torch.no_grad():
    for p in net.parameters():
        p.data.mul_(0.05)

optimizer = optim.Adam(net.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8000, eta_min=5e-5)

EPOCHS = 8000
losses_total, losses_pde, losses_bc = [], [], []

print(f"Pure PINN training  —  Zubov PDE (μ={MU}) + domain BC")
print(f"w_pde={W_PDE}  w_bc={W_BC}  BC shell |x|∞>{BC_R}")
print(f"{'Epoch':>6}  {'Total':>10}  {'PDE':>10}  {'BC×w':>10}")
print("-" * 44)

for epoch in tqdm(range(EPOCHS), desc="Training"):
    if epoch % 500 == 0 and epoch > 0:
        x_tr, f_tr = sample(N)

    optimizer.zero_grad()
    loss, pde_v, bc_v = pinn_loss(
        x_tr, f_tr, net,
        mu=MU, w_pde=W_PDE, w_bc=W_BC, bc_radius=BC_R
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    losses_total.append(loss.item())
    losses_pde.append(pde_v)
    losses_bc.append(bc_v)

    if epoch % 1000 == 0:
        tqdm.write(f"{epoch:>6}  {loss.item():>10.4e}  "
                   f"{pde_v:>10.4e}  {W_BC*bc_v:>10.4e}")

print("-" * 44)
print(f"Final loss: {losses_total[-1]:.4e}")


# ── evaluation ────────────────────────────────────────────────────────────────

net.eval()

# Grid
RES = 280
gs  = torch.linspace(-DOMAIN, DOMAIN, RES)
GX, GY = torch.meshgrid(gs, gs, indexing='ij')
grid   = torch.stack([GX.flatten(), GY.flatten()], dim=1)

with torch.no_grad():
    V_pinn = net(grid).squeeze().reshape(RES, RES).numpy()
V_ref  = V_analytic(grid).reshape(RES, RES).numpy()

gn, gm = GX.numpy(), GY.numpy()
inside_mask  = (grid.abs().max(dim=1)[0] < 1.0).numpy()
outside_mask = ~inside_mask

mse_vs_analytic = ((V_pinn.flatten() - V_ref.flatten())**2).mean()

print(f"\n--- Grid stats ---")
print(f"  V(origin):              {net(torch.zeros(1,2)).item():.3e}  (expect 0)")
print(f"  V range:                [{V_pinn.min():.4f}, {V_pinn.max():.4f}]")
print(f"  Mean V inside  RoA:     {V_pinn.flatten()[inside_mask].mean():.4f}"
      f"  (analytic: {V_ref.flatten()[inside_mask].mean():.4f})")
print(f"  Mean V outside RoA:     {V_pinn.flatten()[outside_mask].mean():.4f}"
      f"  (analytic: {V_ref.flatten()[outside_mask].mean():.4f})")
print(f"  MSE vs analytic:        {mse_vs_analytic:.4e}")

# Trajectories
V_THRESH = 0.85
test_cases = [
    (np.array([ 0.50,  0.50]), "tab:green",  "-",  "Stable   ( 0.50,  0.50)"),
    (np.array([-0.70,  0.30]), "limegreen",  "-",  "Stable   (-0.70,  0.30)"),
    (np.array([ 0.90,  0.00]), "gold",       "-",  "Stable   ( 0.90,  0.00)"),
    (np.array([ 1.05,  0.00]), "tab:orange", "--", "Unstable ( 1.05,  0.00)"),
    (np.array([ 1.20,  0.30]), "tab:red",    "--", "Unstable ( 1.20,  0.30)"),
    (np.array([ 0.30,  1.40]), "crimson",    "--", "Unstable ( 0.30,  1.40)"),
]

results = []
for x0, c, ls, lbl in test_cases:
    traj  = simulate(x0)
    traj_t = torch.tensor(traj, dtype=torch.float32)
    x0_t   = torch.tensor(x0,  dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        V_traj  = net(traj_t).squeeze().numpy()
        v_init  = net(x0_t).item()
        v_exact = V_analytic(x0_t).item()
    inside = abs(x0[0]) < 1 and abs(x0[1]) < 1
    results.append((lbl, x0, c, ls, traj, V_traj, v_init, v_exact, inside))


# ── figure ────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 4, figsize=(26, 6.5))
fig.suptitle(
    "Pure PINN  —  Zubov PDE  +  Domain Boundary Condition  (no analytic target used)\n"
    "System: ẋ = −x + x³  |  V(0)=0 by architecture  |  V=1 enforced at |x|∞ > 1.5",
    fontsize=10.5, fontweight='bold'
)

# loss
ax = axes[0]
ax.semilogy(losses_total, color='navy',      lw=1.5, label='Total')
ax.semilogy(losses_pde,   color='steelblue', lw=1.2, alpha=0.8, label='PDE')
ax.semilogy([W_BC*v for v in losses_bc],
                          color='tomato',    lw=1.2, alpha=0.8, label='BC×w')
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log)")
ax.set_title("Training convergence\nZubov PDE + domain BC")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# analytic reference
ax = axes[1]
cf = ax.contourf(gn, gm, V_ref, levels=50, cmap='RdYlGn_r', vmin=0, vmax=1)
plt.colorbar(cf, ax=ax, label='V_analytic')
for v in [-1,1]: ax.axvline(v,color='white',ls='--',lw=2,alpha=0.85)
for v in [-1,1]: ax.axhline(v,color='white',ls='--',lw=2,alpha=0.85)
ax.set_xlim(-DOMAIN,DOMAIN); ax.set_ylim(-DOMAIN,DOMAIN)
ax.set_aspect('equal'); ax.set_title("Analytic V\n(ground truth for comparison)", fontsize=10)
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")

# learned
ax = axes[2]
cf = ax.contourf(gn, gm, V_pinn, levels=50, cmap='RdYlGn_r', vmin=0, vmax=1)
plt.colorbar(cf, ax=ax, label='V_PINN(x) ∈ [0,1)')
cs = ax.contour(gn, gm, V_pinn, levels=[V_THRESH],
                colors=['dodgerblue'], linewidths=[2.5])
ax.clabel(cs, fmt={V_THRESH: f"V={V_THRESH}"}, fontsize=8, colors='dodgerblue')
for v in [-1,1]: ax.axvline(v,color='white',ls='--',lw=2,alpha=0.85)
for v in [-1,1]: ax.axhline(v,color='white',ls='--',lw=2,alpha=0.85)
for lbl, x0, c, ls, traj, _, _, _, _ in results:
    n = min(len(traj), 80)
    ax.plot(traj[:n,0], traj[:n,1], color=c, lw=1.8, alpha=0.85, ls=ls)
    ax.scatter([x0[0]], [x0[1]], color=c, s=70, zorder=6, edgecolors='k', lw=0.5)
ax.axvspan( 1.5,  1.8, alpha=0.15, color='dodgerblue')
ax.axvspan(-1.8, -1.5, alpha=0.15, color='dodgerblue')
ax.axhspan( 1.5,  1.8, alpha=0.15, color='dodgerblue')
ax.axhspan(-1.8, -1.5, alpha=0.15, color='dodgerblue')
ax.text(0.02, 0.97, "White dashed = true RoA (|x|=1)",
        transform=ax.transAxes, color='white', fontsize=7.5, va='top')
ax.text(0.02, 0.91, f"Blue contour = V={V_THRESH} (learned boundary)",
        transform=ax.transAxes, color='dodgerblue', fontsize=7.5, va='top')
ax.text(0.02, 0.85, "Blue shading = BC region |x|∞>1.5",
        transform=ax.transAxes, color='dodgerblue', fontsize=7.5, va='top')
ax.text(0.50, 0.04, f"MSE vs analytic = {mse_vs_analytic:.2e}",
        transform=ax.transAxes, fontsize=8, ha='center',
        bbox=dict(boxstyle='round', fc='white', alpha=0.7))
ax.set_xlim(-DOMAIN,DOMAIN); ax.set_ylim(-DOMAIN,DOMAIN)
ax.set_aspect('equal')
ax.set_title("Learned V — PURE PINN\n(Zubov PDE + BC, NO analytic target)", fontsize=10)
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")

# trajectories
ax = axes[3]
for lbl, x0, c, ls, traj, V_traj, v_init, v_exact, inside in results:
    t = np.arange(len(V_traj)) * 0.02
    tag = "[S]" if inside else "[U]"
    ax.plot(t, V_traj, color=c, lw=2.0, ls=ls,
            label=f"{tag} {lbl[9:].strip()}  V₀={v_init:.2f}|Vex={v_exact:.2f}")
ax.axhline(V_THRESH, color='dodgerblue', ls=':', lw=1.5, alpha=0.9,
           label=f'threshold V={V_THRESH}')
ax.set_xlabel("Time (s)"); ax.set_ylabel("V(x(t))")
ax.set_title("V along trajectories\n[S] stable: V↓0   [U] unstable: V≈1", fontsize=10)
ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3)
ax.set_ylim(-0.03, 1.07)

plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'toy_roa_pinn.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")


# ── classification table ──────────────────────────────────────────────────────

print("\n" + "=" * 84)
print(f"{'Initialization':<35} {'V_pinn':>7}  {'V_exact':>7}  "
      f"{'True':>8}  {'Predicted':>10}  {'OK?':>5}")
print("=" * 84)
all_ok = True
for lbl, x0, c, ls, traj, V_traj, v_init, v_exact, inside in results:
    pred = v_init < V_THRESH
    ok   = (pred == inside)
    all_ok = all_ok and ok
    print(f"{lbl:<35} {v_init:>7.4f}  {v_exact:>7.4f}"
          f"  {'IN':>8}  {'INSIDE' if pred else 'OUTSIDE':>10}  {'✓' if ok else '✗':>5}"
          if inside else
          f"{lbl:<35} {v_init:>7.4f}  {v_exact:>7.4f}"
          f"  {'OUT':>8}  {'INSIDE' if pred else 'OUTSIDE':>10}  {'✓' if ok else '✗':>5}")
print("=" * 84)
print(f"All correct: {all_ok}")

print("\nLyapunov decrease check (V̇ < 0 along stable traj.):")
for lbl, x0, c, ls, traj, V_traj, v_init, v_exact, inside in results:
    if inside:
        vf = V_traj[-1]
        ok = vf < v_init - 1e-4
        print(f"  {lbl}  {v_init:.4f} → {vf:.5f}  {'↓ OK' if ok else '≈ flat'}")
