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

L, N = 40.0, 1024
x0, s0, k0 = -8.0, 1.2, 3.0
V0, a_b, b_b = 5.0, 0.0, 1.0
dt, t_end = 0.01, 5.0
E0 = 0.5*k0**2

x  = np.linspace(-L/2, L/2, N)
dx = x[1] - x[0]
V  = np.where((x >= a_b) & (x <= b_b), V0, 0.0)
alpha = 1j*dt/(4*dx**2)
print(f"α = {alpha:.4e} i")
print(f"E0 = {E0}   V0 = {V0}   ancho = {b_b - a_b}")

# Teórica para onda plana con E = E0
kap   = np.sqrt(2*(V0 - E0))
T_th  = 1.0/(1 + V0**2*np.sinh(kap*(b_b-a_b))**2/(4*E0*(V0-E0)))
print(f"T teórico (onda plana, E0) = {T_th:.4f}")

psi = gaussian(x, x0, s0, k0)
psi /= np.sqrt(np.sum(np.abs(psi)**2)*dx)

snap_times = [0.0, 2.7, 5.0]
snapshots  = {0.0: np.abs(psi)**2}

nsteps = int(round(t_end/dt))
Pmax = 0.0
snap_idx = 1
t_cur = 0.0
for i in range(nsteps):
    psi = cn_step(psi, alpha, V, dt, N)
    t_cur += dt
    P = np.sum(np.abs(psi)**2)*dx
    Pmax = max(Pmax, abs(P - 1.0))
    if snap_idx < len(snap_times) and t_cur >= snap_times[snap_idx] - dt/2:
        snapshots[snap_times[snap_idx]] = np.abs(psi)**2
        snap_idx += 1

print(f"máx|P-1| = {Pmax:.2e}")

R = np.sum(np.abs(psi[x < a_b])**2)*dx
T = np.sum(np.abs(psi[x > b_b])**2)*dx
print(f"R = {R:.4f}   T = {T:.4f}   R+T = {R+T:.4f}")
print("(note: hay pequeña densidad dentro de la barrera en t=5)")

# ---------- figura ----------
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(x, V/V0 * 0.5, 'k--', lw=1, alpha=0.5,
        label=f"V(x)/V0·escala (V0={V0})")
ax.axvspan(a_b, b_b, color='gray', alpha=0.10)
colors = {0.0:'b', 2.7:'orange', 5.0:'r'}
labels = {0.0:'$t=0$ (paquete inicial)',
          2.7:'$t=2.7$ (interacción)',
          5.0:'$t=5$ (dispersión)'}
for tv in snap_times:
    ax.plot(x, snapshots[tv], color=colors[tv], lw=1.8, label=labels[tv])
ax.set_xlabel("x"); ax.set_ylabel(r"$|\psi(x,t)|^2$")
ax.set_title(f"Ej3: Efecto túnel ($E_0={E0}$ < $V_0={V0}$).  $R={R:.3f}$, $T={T:.3f}$, $R+T={R+T:.3f}$")
ax.set_xlim(-15, 15)
ax.legend(); ax.grid(alpha=0.3)
plt.savefig("figuras/ej3_panel.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nFigura: figuras/ej3_panel.png")
