import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

os.makedirs("figuras", exist_ok=True)

def gaussian(x, x0, s0, k0):
    A = (1.0/(2*np.pi*s0**2))**0.25
    return A*np.exp(-(x-x0)**2/(4*s0**2) + 1j*k0*(x-x0))

def cn_step(psi, alpha, V, dt, N):
    gamma = 0.5j*dt*V[1:-1]
    ab = np.zeros((3, N-2), dtype=complex)
    ab[0, 1:]  = -alpha
    ab[1, :]   =  1 + 2*alpha + gamma
    ab[2, :-1] = -alpha
    rhs = alpha*psi[:-2] + (1 - 2*alpha - gamma)*psi[1:-1] + alpha*psi[2:]
    out = np.zeros(N, dtype=complex)
    out[1:-1] = solve_banded((1, 1), ab, rhs)
    return out

def euler_step(psi, V, dt, dx):
    Hpsi = np.zeros_like(psi)
    Hpsi[1:-1] = -(psi[2:] - 2*psi[1:-1] + psi[:-2])/(2*dx**2) + V[1:-1]*psi[1:-1]
    return psi - 1j*dt*Hpsi

def stats(psi, x, dx):
    """norma, <x>, σx, σp."""
    p = np.abs(psi)**2
    n = np.sum(p)*dx
    p = p/n
    m1x = np.sum(x*p)*dx
    m2x = np.sum(x**2*p)*dx
    sx  = np.sqrt(max(m2x - m1x**2, 0))

    d1 = np.zeros_like(psi)
    d1[1:-1] = (psi[2:] - psi[:-2])/(2*dx)
    p1 = -1j*np.sum(np.conj(psi)*d1)*dx
    p1 = p1.real

    d2 = np.zeros_like(psi)
    d2[1:-1] = (psi[2:] - 2*psi[1:-1] + psi[:-2])/dx**2
    p2 = -np.sum(np.conj(psi)*d2)*dx
    p2 = p2.real
    sp = np.sqrt(max(p2 - p1**2, 0.0))
    return n, m1x, sx, sp

# Parte (a): estado coherente — CN vs Euler
L, N = 24.0, 512
x  = np.linspace(-L/2, L/2, N)
dx = x[1] - x[0]
V  = 0.5*x**2
x0_coh, s0_coh, k0_coh = -4.0, 1.0/np.sqrt(2), 0.0
dt, t_end = 0.005, 4*np.pi
nsteps = int(round(t_end/dt))
alpha = 1j*dt/(4*dx**2)

psi_cn = gaussian(x, x0_coh, s0_coh, k0_coh); psi_cn /= np.sqrt(np.sum(np.abs(psi_cn)**2)*dx)
psi_eu = psi_cn.copy()

t_arr   = np.zeros(nsteps+1)
norm_cn = np.zeros(nsteps+1); norm_cn[0] = 1.0
norm_eu = np.zeros(nsteps+1); norm_eu[0] = 1.0
xc_cn   = np.zeros(nsteps+1); xc_cn[0] = x0_coh
xc_eu   = np.zeros(nsteps+1); xc_eu[0] = x0_coh

eu_blown = False
for i in range(nsteps):
    psi_cn = cn_step(psi_cn, alpha, V, dt, N)
    if not eu_blown:
        psi_eu = euler_step(psi_eu, V, dt, dx)

    _, m1c, _, _ = stats(psi_cn, x, dx)
    _, m1e, _, _ = stats(psi_eu, x, dx)
    n_cn = np.sum(np.abs(psi_cn)**2)*dx
    n_eu = np.sum(np.abs(psi_eu)**2)*dx
    norm_cn[i+1] = n_cn
    norm_eu[i+1] = n_eu
    xc_cn[i+1]   = m1c
    xc_eu[i+1]   = m1e
    t_arr[i+1]   = (i+1)*dt

    if not eu_blown and n_eu > 1e10:
        eu_blown = True
        print(f"[Euler] inestabilidad visible en t={i*dt:.3f} (||ψ||²>1e10)")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].semilogy(t_arr, norm_cn, 'b-',  lw=2, label="Crank–Nicolson")
axes[0].semilogy(t_arr, np.maximum(norm_eu, 1e-30), 'r-', lw=1.5, label="Euler explícito")
axes[0].axhline(1.0, color='k', ls=':', alpha=0.5)
axes[0].set_xlabel("t"); axes[0].set_ylabel(r"$P(t)=\|\psi\|^2$")
axes[0].set_title("(a) Norma probabilística")
axes[0].legend(); axes[0].grid(alpha=0.3, which='both')

axes[1].plot(t_arr, xc_cn, 'b-',  lw=2, label="CN")
axes[1].plot(t_arr, xc_eu, 'r-', lw=1.2, label="Euler")
axes[1].plot(t_arr, x0_coh*np.cos(t_arr), 'k--', lw=1.5, label=r"$-4\cos(t)$ (clásico)")
axes[1].set_xlabel("t"); axes[1].set_ylabel(r"$\langle x(t)\rangle$")
axes[1].set_title("(b) Centroide")
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figuras/ej4a_cn_euler.png", dpi=150, bbox_inches='tight')
plt.close()

# Parte (b): estado comprimido
s0_sq = 0.35
psi_sq = gaussian(x, 0.0, s0_sq, 0.0)
psi_sq /= np.sqrt(np.sum(np.abs(psi_sq)**2)*dx)

t_end_sq  = 2*np.pi
nsteps_sq = int(round(t_end_sq/dt))
t_sq  = np.zeros(nsteps_sq+1)
sx_n  = np.zeros(nsteps_sq+1)
sp_n  = np.zeros(nsteps_sq+1)
_, _, sx_n[0], sp_n[0] = stats(psi_sq, x, dx)

for i in range(nsteps_sq):
    psi_sq = cn_step(psi_sq, alpha, V, dt, N)
    _, _, sx_n[i+1], sp_n[i+1] = stats(psi_sq, x, dx)
    t_sq[i+1] = (i+1)*dt

sx_t = np.sqrt(s0_sq**2*np.cos(t_sq)**2 + (1.0/(2*s0_sq))**2*np.sin(t_sq)**2)
sp_t = np.sqrt((1.0/(2*s0_sq))**2*np.cos(t_sq)**2 + s0_sq**2*np.sin(t_sq)**2)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_sq, sx_n, 'b-',  lw=2, label=r"$\sigma_x$ num")
ax.plot(t_sq, sx_t, 'b--', lw=1.5, label=r"$\sigma_x$ teo")
ax.plot(t_sq, sp_n, 'r-',  lw=2, label=r"$\sigma_p$ num")
ax.plot(t_sq, sp_t, 'r--', lw=1.5, label=r"$\sigma_p$ teo")
ax.plot(t_sq, sx_n*sp_n, 'k:', lw=1.5, label=r"$\sigma_x\sigma_p$ num")
ax.axhline(0.5, color='gray', ls=':', alpha=0.7, label=r"$\hbar/2 = 0.5$")
ax.set_xlabel("t"); ax.set_ylabel("σ")
ax.set_title(f"Ej4b: Estado comprimido ($\\sigma_0={s0_sq}<1/\\sqrt{{2}}$) — breathing $2\\omega$")
ax.legend(); ax.grid(alpha=0.3)
plt.savefig("figuras/ej4b_squeezed.png", dpi=150, bbox_inches='tight')
plt.close()

print("\nProducto mínimo σx·σp (num)  mín =", (sx_n*sp_n).min(), " máx =", (sx_n*sp_n).max())
print("\nFiguras: figuras/ej4a_cn_euler.png, figuras/ej4b_squeezed.png")
