"""2.py — CN partícula libre: evolución, norma y convergencia O(Δx²+Δt²)."""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

os.makedirs("figuras", exist_ok=True)

# ---------- utilidades ----------
def gaussian(x, x0, s0, k0):
    A = (1.0/(2*np.pi*s0**2))**0.25
    return A*np.exp(-(x-x0)**2/(4*s0**2) + 1j*k0*(x-x0))

def psi_mod2_analitica(x, t, x0, s0, k0):
    """|ψ(x,t)|² exacta para paquete libre (ℏ=m=1)."""
    tau     = t/(2*s0**2)
    st2     = s0**2 * (1 + tau**2)
    xc      = x0 + k0*t
    return (2*np.pi*st2)**-0.5 * np.exp(-(x-xc)**2/(2*st2))

def cn_step_free(psi, alpha, N):
    ab = np.zeros((3, N-2), dtype=complex)
    ab[0, 1:]  = -alpha
    ab[1, :]   =  1 + 2*alpha
    ab[2, :-1] = -alpha
    rhs = alpha*psi[:-2] + (1 - 2*alpha)*psi[1:-1] + alpha*psi[2:]
    out = np.zeros(N, dtype=complex)
    out[1:-1] = solve_banded((1, 1), ab, rhs)
    return out

def sigma_x(psi, x, dx):
    p = np.abs(psi)**2
    n = np.sum(p)*dx
    p = p/n
    m1 = np.sum(x*p)*dx
    m2 = np.sum(x**2*p)*dx
    return np.sqrt(max(m2 - m1**2, 0.0))

# ---------- parámetros base ----------
L, x0, s0, k0 = 40.0, -8.0, 1.2, 3.0
t_end = 4.0
N, dt = 512, 0.02
x  = np.linspace(-L/2, L/2, N)
dx = x[1] - x[0]
alpha = 1j*dt/(4*dx**2)
print(f"α (N={N}, dt={dt}) = {alpha:.4e} i")

psi  = gaussian(x, x0, s0, k0)
psi /= np.sqrt(np.sum(np.abs(psi)**2)*dx)
psi0 = psi.copy()

nsteps = int(round(t_end/dt))
sigma_num = np.zeros(nsteps+1); sigma_num[0] = sigma_x(psi, x, dx)
Pmax = 0.0
for i in range(nsteps):
    psi = cn_step_free(psi, alpha, N)
    P = np.sum(np.abs(psi)**2)*dx
    Pmax = max(Pmax, abs(P - 1.0))
    sigma_num[i+1] = sigma_x(psi, x, dx)
t_arr = np.linspace(0, t_end, nsteps+1)
sigma_teo = s0*np.sqrt(1 + (t_arr/(2*s0**2))**2)
print(f"máx|P-1| = {Pmax:.2e}")
print(f"σ(4) = {sigma_num[-1]:.4f}  vs  σ_teo(4) = {sigma_teo[-1]:.4f}")

# ---------- figura del panel doble ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(x, np.abs(psi0)**2, 'b-',  lw=2, label="$t=0$")
axes[0].plot(x, np.abs(psi)**2, 'r-',  lw=2, label="$t=4$ (num)")
axes[0].plot(x, psi_mod2_analitica(x, t_end, x0, s0, k0),
             'k--', lw=1.2, label="$t=4$ (analítico)")
axes[0].set_xlabel("x"); axes[0].set_ylabel(r"$|\psi|^2$")
axes[0].set_title("(a) Densidad de probabilidad")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(t_arr, sigma_num, 'b-',  lw=2, label="num (CN)")
axes[1].plot(t_arr, sigma_teo, 'r--', lw=2, label="teórico")
axes[1].set_xlabel("t"); axes[1].set_ylabel(r"$\sigma(t)$")
axes[1].set_title("(b) Anchura temporal")
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figuras/ej2_panel.png", dpi=150, bbox_inches='tight')
plt.close()

# ---------- estudio de convergencia ----------
print("\nConvergencia CN vs analítico en t=4:")
casos = [(256, 0.04), (512, 0.02), (1024, 0.01)]
errs = []
for Nc, dtc in casos:
    xc = np.linspace(-L/2, L/2, Nc)
    dxc = xc[1] - xc[0]
    ac  = 1j*dtc/(4*dxc**2)
    p   = gaussian(xc, x0, s0, k0)
    p  /= np.sqrt(np.sum(np.abs(p)**2)*dxc)
    for _ in range(int(round(t_end/dtc))):
        p = cn_step_free(p, ac, Nc)
    mod2_num = np.abs(p)**2
    mod2_an  = psi_mod2_analitica(xc, t_end, x0, s0, k0)
    err = np.sqrt(np.sum((mod2_num - mod2_an)**2)*dxc)
    errs.append(err)
    print(f"  N={Nc:4d}, dt={dtc:.3f}:  || |ψ|² - |ψ_an|² ||_L² = {err:.3e}")

for i in range(1, len(errs)):
    r = errs[i-1]/errs[i]
    print(f"  Refinamiento {i}: razón = {r:.2f},  orden p = {np.log2(r):.2f}")

print("\nFigura: figuras/ej2_panel.png")
