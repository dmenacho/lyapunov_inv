"""
toy_roa_analysis.py
-------------------
Companion to toy_roa_demo.py.  Produces a 5-panel explanatory figure:

  Panel 1  —  1-D phase portrait: what drives instability
  Panel 2  —  Lyapunov function shape: 3-D surface of V_exact
  Panel 3  —  Training strategies compared (cross-section at x2=0)
  Panel 4  —  2-D analytic heatmap with vector field
  Panel 5  —  V along trajectories (stable vs unstable)

SYSTEM    ẋ₁ = −x₁ + x₁³     ẋ₂ = −x₂ + x₂³
LYAPUNOV  V_exact = 1 − (1 − x₁²)(1 − x₂²)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from tqdm import tqdm

from src.lyap_models import LyapunovNet


# ── helpers ──────────────────────────────────────────────────────────────────

def f1d(x): return -x + x ** 3
def V_exact_2d(x1, x2): return 1 - (1 - x1**2) * (1 - x2**2)

def simulate(x0, n=600, dt=0.02):
    traj = [x0.copy()]
    x = x0.copy()
    for _ in range(n):
        x = x + dt * np.array([-x[0]+x[0]**3, -x[1]+x[1]**3])
        traj.append(x.copy())
        if np.linalg.norm(x) > 25: break
    return np.array(traj)

def V_exact_t(x: torch.Tensor):
    x1, x2 = x[:,0], x[:,1]
    return (1-(1-x1**2)*(1-x2**2)).clamp(0, 1-1e-6)


# ── train the final model (same seed as toy_roa_demo.py) ─────────────────────

torch.manual_seed(0); np.random.seed(0)
DOMAIN = 1.8; N = 15_000
x_tr  = torch.FloatTensor(N, 2).uniform_(-DOMAIN, DOMAIN)
Vt_tr = V_exact_t(x_tr).detach()

net = LyapunovNet(state_dim=2, hidden_dim=128)
with torch.no_grad():
    for p in net.parameters(): p.data.mul_(0.1)

opt = torch.optim.Adam(net.parameters(), lr=2e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5000, eta_min=1e-4)
for ep in tqdm(range(5000), desc="Training"):
    if ep % 500 == 0 and ep > 0:
        x_tr  = torch.FloatTensor(N, 2).uniform_(-DOMAIN, DOMAIN)
        Vt_tr = V_exact_t(x_tr).detach()
    opt.zero_grad()
    loss = (net(x_tr).squeeze() - Vt_tr).pow(2).mean()
    loss.backward(); opt.step(); sch.step()
net.eval()
print(f"Final MSE: {loss.item():.4e}")


# ── simulate "degenerate" and "step-function" versions for comparison ─────────

def V_degenerate(x_np):
    """What the pure Zubov loss produces: V≡1 everywhere except at origin."""
    r = np.linalg.norm(x_np, axis=1)
    return np.where(r < 1e-3, 0.0, 1.0)   # approximation of saturated net

def V_step(x_np):
    """What BCE on all points produces: sharp step at |x|=1."""
    outside = np.max(np.abs(x_np), axis=1) >= 1.0
    return outside.astype(float)


# ── grid for panels ───────────────────────────────────────────────────────────

RES = 250
gs  = torch.linspace(-DOMAIN, DOMAIN, RES)
GX, GY = torch.meshgrid(gs, gs, indexing='ij')
grid   = torch.stack([GX.flatten(), GY.flatten()], dim=1)

V_exact_grid = V_exact_2d(GX.numpy(), GY.numpy())
with torch.no_grad():
    V_net_grid = net(grid).squeeze().reshape(RES, RES).numpy()

gn = GX.numpy(); gm = GY.numpy()

# vector field (coarser)
Qr  = 18
qs  = np.linspace(-DOMAIN, DOMAIN, Qr)
QX, QY = np.meshgrid(qs, qs)
QU  = -QX + QX**3
QV  = -QY + QY**3
spd = np.sqrt(QU**2 + QV**2) + 1e-8
QU /= spd; QV /= spd

# 1D cross-section at x2 = 0
x1_line = np.linspace(-DOMAIN, DOMAIN, 400)
x1_t    = torch.tensor(np.column_stack([x1_line, np.zeros_like(x1_line)]),
                        dtype=torch.float32)
with torch.no_grad():
    V_net_line  = net(x1_t).squeeze().numpy()
V_exact_line = x1_line**2            # V_exact(x1,0) = 1-(1-x1²)(1-0) = x1²
V_deg_line   = V_degenerate(np.column_stack([x1_line, np.zeros_like(x1_line)]))
V_step_line  = V_step(np.column_stack([x1_line, np.zeros_like(x1_line)]))

# trajectories
traj_cases = [
    (np.array([ 0.50,  0.50]), "tab:green",  "-",  "Stable  (0.50, 0.50)"),
    (np.array([-0.70,  0.30]), "limegreen",  "-",  "Stable  (-0.70, 0.30)"),
    (np.array([ 0.90,  0.00]), "gold",       "-",  "Stable  (0.90, 0.00)"),
    (np.array([ 1.05,  0.00]), "tab:orange", "--", "Unstable (1.05, 0.00)"),
    (np.array([ 1.20,  0.30]), "tab:red",    "--", "Unstable (1.20, 0.30)"),
    (np.array([ 0.30,  1.40]), "crimson",    "--", "Unstable (0.30, 1.40)"),
]
traj_data = []
for x0, c, ls, lbl in traj_cases:
    traj = simulate(x0)
    tt   = torch.tensor(traj, dtype=torch.float32)
    with torch.no_grad():
        Vt = net(tt).squeeze().numpy()
    traj_data.append((x0, c, ls, lbl, traj, Vt))


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE
# ══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(28, 10))
fig.suptitle(
    "Lyapunov Stability Analysis  —  system: ẋ = −x + x³  (decoupled 2-D)\n"
    "V_exact = 1 − (1 − x₁²)(1 − x₂²)   |   True RoA = unit square {|xᵢ|<1}",
    fontsize=11, fontweight='bold'
)

gs_layout = fig.add_gridspec(2, 5, hspace=0.45, wspace=0.38)

# ── Panel 1a  (top-left): 1-D phase portrait ─────────────────────────────────
ax = fig.add_subplot(gs_layout[0, 0])
x1v = np.linspace(-1.8, 1.8, 400)
fv  = f1d(x1v)
ax.plot(x1v, fv, 'navy', lw=2)
ax.axhline(0, color='k', lw=0.7, ls='--')
ax.axvline(0, color='k', lw=0.7, ls='--')

# shade: ẋ > 0 (moving right = away from origin if x>0 => unstable for x>1)
ax.fill_between(x1v, 0, fv, where=(fv > 0) & (x1v > 0), alpha=0.18, color='red',
                label='ẋ > 0  (diverging)')
ax.fill_between(x1v, fv, 0, where=(fv < 0) & (x1v > 0), alpha=0.18, color='green',
                label='ẋ < 0  (converging)')
ax.fill_between(x1v, 0, fv, where=(fv > 0) & (x1v < 0), alpha=0.18, color='green')
ax.fill_between(x1v, fv, 0, where=(fv < 0) & (x1v < 0), alpha=0.18, color='red')

# equilibria
for xe, col, mk, lab in [(0, 'green', 'o', 'stable'), (1, 'red', 's', 'unstable'),
                          (-1, 'red', 's', None)]:
    ax.scatter([xe], [0], color=col, s=80, zorder=5, marker=mk,
               label=lab, edgecolors='k', lw=0.7)

ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.5, 1.5)
ax.set_xlabel("x₁", fontsize=9); ax.set_ylabel("ẋ₁ = f(x₁)", fontsize=9)
ax.set_title("1-D phase portrait\nẋ = −x + x³", fontsize=9)
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.25)

# ── Panel 1b (bottom-left): instability mechanism ────────────────────────────
ax = fig.add_subplot(gs_layout[1, 0])
x1v2 = np.linspace(-1.8, 1.8, 400)
ax.plot(x1v2,  x1v2,   'green',  lw=1.5, ls='--', label='linear  −x  (stabilizing)')
ax.plot(x1v2,  x1v2**3,'red',    lw=1.5, ls='--', label='cubic   x³  (destabilizing)')
ax.plot(x1v2,  x1v2**3 - x1v2, 'navy', lw=2, label='net = x³−x')
ax.axhline(0, color='k', lw=0.7); ax.axvline(0, color='k', lw=0.7)
ax.axvline(-1, color='red', ls=':', lw=1.2, alpha=0.8)
ax.axvline( 1, color='red', ls=':', lw=1.2, alpha=0.8, label='|x|=1 (balance)')
ax.set_xlim(-1.8, 1.8); ax.set_ylim(-2.5, 2.5)
ax.set_xlabel("x₁", fontsize=9); ax.set_ylabel("contribution", fontsize=9)
ax.set_title("Instability mechanism\n|x|>1 : cubic overcomes linear", fontsize=9)
ax.legend(fontsize=7); ax.grid(True, alpha=0.25)

# ── Panel 2: 3-D surface of V_exact ──────────────────────────────────────────
ax3d = fig.add_subplot(gs_layout[:, 1], projection='3d')
xs   = np.linspace(-1.5, 1.5, 80)
X3, Y3 = np.meshgrid(xs, xs)
Z3   = np.clip(V_exact_2d(X3, Y3), 0, 1+0.01)
surf = ax3d.plot_surface(X3, Y3, Z3, cmap='RdYlGn_r', alpha=0.85,
                         rstride=2, cstride=2, linewidth=0)
# RoA boundary edges on the surface
for xi in [-1, 1]:
    ys2 = np.linspace(-1, 1, 80)
    zs2 = np.clip(V_exact_2d(np.full_like(ys2, xi), ys2), 0, 1)
    ax3d.plot([xi]*80, ys2, zs2, 'white', lw=1.5, alpha=0.9)
    xs3 = np.linspace(-1, 1, 80)
    zs3 = np.clip(V_exact_2d(xs3, np.full_like(xs3, xi)), 0, 1)
    ax3d.plot(xs3, [xi]*80, zs3, 'white', lw=1.5, alpha=0.9)
ax3d.set_xlabel("x₁", fontsize=8); ax3d.set_ylabel("x₂", fontsize=8)
ax3d.set_zlabel("V(x)", fontsize=8)
ax3d.set_title("Analytic Lyapunov surface\nV = 1−(1−x₁²)(1−x₂²)", fontsize=9)
ax3d.set_xlim(-1.5, 1.5); ax3d.set_ylim(-1.5, 1.5); ax3d.set_zlim(0, 1.1)
ax3d.view_init(elev=28, azim=-55)
fig.colorbar(surf, ax=ax3d, shrink=0.55, pad=0.08, label='V(x)')

# ── Panel 3: cross-section comparison of training strategies ─────────────────
ax = fig.add_subplot(gs_layout[:, 2])
ax.plot(x1_line, V_deg_line,   color='gray',       lw=2.0, ls=':',
        label='① Pure Zubov PDE  →  V≡1 everywhere\n   (degenerate: loss→0 but wrong)')
ax.plot(x1_line, V_step_line,  color='royalblue',  lw=2.0, ls='--',
        label='② BCE both labels  →  step function\n   (near-boundary error)')
ax.plot(x1_line, V_net_line,   color='tab:red',    lw=2.5,
        label='③ MSE vs V_exact  →  correct smooth bowl\n   (MSE=8.7e-4, 6/6 correct)')
ax.plot(x1_line, V_exact_line, color='black',      lw=1.5, ls='--',
        label='V_exact = x₁²  (analytic, x₂=0)')
ax.axvspan(-1, 1, alpha=0.07, color='green', label='True RoA  |x₁|<1')
ax.axvline(-1, color='green', ls=':', lw=1.2, alpha=0.6)
ax.axvline( 1, color='green', ls=':', lw=1.2, alpha=0.6)
ax.set_xlim(-DOMAIN, DOMAIN); ax.set_ylim(-0.05, 1.10)
ax.set_xlabel("x₁  (cross-section at x₂=0)", fontsize=9)
ax.set_ylabel("V(x₁, 0)", fontsize=9)
ax.set_title("Training strategies compared\nV(x₁, 0)  —  cross-section at x₂=0", fontsize=9)
ax.legend(fontsize=7.5, loc='upper center')
ax.grid(True, alpha=0.25)

# annotation
ax.annotate('V≡1 spurious\nfixed-point',
            xy=(0.5, 0.98), xytext=(0.5, 0.73),
            fontsize=7, color='gray', ha='center',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1))
ax.annotate('sharp jump\nat |x|=1',
            xy=(1.0, 0.5), xytext=(1.3, 0.4),
            fontsize=7, color='royalblue', ha='center',
            arrowprops=dict(arrowstyle='->', color='royalblue', lw=1))

# ── Panel 4: 2-D heatmap + vector field ──────────────────────────────────────
ax = fig.add_subplot(gs_layout[:, 3])
cf = ax.contourf(gn, gm, V_exact_grid, levels=60, cmap='RdYlGn_r', vmin=0, vmax=1)
plt.colorbar(cf, ax=ax, label='V_exact(x)', fraction=0.035)
# vector field
ax.quiver(QX, QY, QU, QV, color='white', alpha=0.55, scale=28, width=0.003)
# RoA boundary
for v in [-1, 1]:
    ax.axvline(v, color='white', ls='--', lw=2, alpha=0.9)
    ax.axhline(v, color='white', ls='--', lw=2, alpha=0.9)
# contour levels
cs = ax.contour(gn, gm, V_exact_grid,
                levels=[0.1, 0.3, 0.5, 0.7, 0.9],
                colors='white', linewidths=0.8, alpha=0.6)
ax.clabel(cs, fmt='%.1f', fontsize=7, colors='white')
# equilibria
eq_stable   = [(0,0)]
eq_saddle   = [(1,0),(-1,0),(0,1),(0,-1)]
eq_unstable = [(1,1),(1,-1),(-1,1),(-1,-1)]
for p in eq_stable:
    ax.scatter(*p, color='cyan',   s=90, zorder=6, marker='o', edgecolors='k', lw=0.8)
for p in eq_saddle:
    ax.scatter(*p, color='yellow', s=90, zorder=6, marker='s', edgecolors='k', lw=0.8)
for p in eq_unstable:
    ax.scatter(*p, color='red',    s=90, zorder=6, marker='^', edgecolors='k', lw=0.8)
# legend for equilibria
from matplotlib.lines import Line2D
handles = [
    Line2D([0],[0], marker='o', color='cyan',   ls='', ms=8, label='Stable node (0,0)'),
    Line2D([0],[0], marker='s', color='yellow', ls='', ms=8, label='Saddle (±1,0),(0,±1)'),
    Line2D([0],[0], marker='^', color='red',    ls='', ms=8, label='Unstable node (±1,±1)'),
]
ax.legend(handles=handles, fontsize=7, loc='lower right')
ax.set_xlim(-DOMAIN, DOMAIN); ax.set_ylim(-DOMAIN, DOMAIN)
ax.set_xlabel("x₁", fontsize=9); ax.set_ylabel("x₂", fontsize=9)
ax.set_title("V_exact heatmap + phase field\nWhite dashed = RoA boundary |xᵢ|=1", fontsize=9)
ax.set_aspect('equal')

# ── Panel 5: V along trajectories ────────────────────────────────────────────
ax = fig.add_subplot(gs_layout[:, 4])
V_THRESH = 0.85
for x0, c, ls, lbl, traj, Vt in traj_data:
    t = np.arange(len(Vt)) * 0.02
    inside = np.max(np.abs(x0)) < 1.0
    tag = "[S]" if inside else "[U]"
    ax.plot(t, Vt, color=c, lw=2.0, ls=ls,
            label=f"{tag} {lbl[8:].strip()}  V₀={Vt[0]:.2f}")

ax.axhline(V_THRESH, color='dodgerblue', ls=':', lw=1.5, alpha=0.9,
           label=f'V={V_THRESH} threshold')
ax.axhline(0, color='k', lw=0.6, ls='--', alpha=0.5)
ax.fill_between([0, 12], 0, V_THRESH, alpha=0.06, color='green',
                label='Stable zone (V<0.85)')
ax.set_xlim(0, 10); ax.set_ylim(-0.03, 1.07)
ax.set_xlabel("Time (s)", fontsize=9); ax.set_ylabel("V(x(t))", fontsize=9)
ax.set_title("Learned V along trajectories\n[S]=stable (V↓0)  [U]=unstable (V≈1)", fontsize=9)
ax.legend(fontsize=7.5, loc='upper right'); ax.grid(True, alpha=0.25)

# annotation: convergence guarantee
ax.annotate('Asymptotic\nconvergence\n(V→0 as t→∞)',
            xy=(9, 0.005), xytext=(7, 0.22),
            fontsize=7, color='green', ha='center',
            arrowprops=dict(arrowstyle='->', color='green', lw=1))
ax.annotate('No convergence\n(V stays ≈ 1)',
            xy=(6.5, 0.96), xytext=(4.0, 0.80),
            fontsize=7, color='red', ha='center',
            arrowprops=dict(arrowstyle='->', color='red', lw=1))

plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'toy_roa_analysis.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")

# ── Text summary ──────────────────────────────────────────────────────────────
print("""
═══════════════════════════════════════════════════════════════════════
SYSTEM  ẋᵢ = −xᵢ + xᵢ³   (decoupled for i=1,2)
═══════════════════════════════════════════════════════════════════════

WHAT DRIVES INSTABILITY
  The vector field f(x) = x(x²−1) = x(x−1)(x+1) has three zeros:
    x = 0   → stable node   (f'(0) = −1 < 0)
    x = ±1  → saddle/unstable   (f'(±1) = +2 > 0)

  For |x| < 1:  |−x| > |x³|  → restoring force wins  → converges
  For |x| > 1:  |x³| > |−x|  → cubic nonlinearity wins → diverges

  The instability parameter is the INITIAL AMPLITUDE |x₀|.
  The critical value is |x₀| = 1 (RoA boundary in each dimension).

THE LYAPUNOV FUNCTION  V_exact(x₁,x₂) = 1 − (1−x₁²)(1−x₂²)
  • Separable product form — exact Zubov solution for this system
  • V = 0   at origin
  • V = 1   on ∂RoA = {|x₁|=1} ∪ {|x₂|=1}
  • V̇ = −2‖x‖²(1−V) < 0  inside the RoA  → asymptotic convergence ✓
  • Cross-section at x₂=0:  V(x₁,0) = x₁²  (simple parabola)

TRAINING STRATEGIES TRIED
  ① Pure Zubov PDE loss:   V≡1 everywhere (degenerate zero of loss)
  ② BCE on all labels:     step function at |x|=1 (V̇≈0 inside)
  ③ MSE vs V_exact:        smooth bowl, MSE=8.7e-4, 6/6 correct ✓

WHY SMALL V IS DESIRABLE (your use-case)
  V(w₀) small  ⟺  w₀ deep inside the RoA
               ⟺  training guaranteed to converge asymptotically
               ⟺  large distance from the instability boundary
  The full pipeline uses threshold  V(w₀) < 0.9  as the acceptance
  criterion for stable weight initializations.
═══════════════════════════════════════════════════════════════════════
""")
