import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
os.makedirs("figuras", exist_ok=True)

a, V0, Lcaja = 2.0, 10.0, 2.5

def Vfun(x):
    return np.where(np.abs(x) <= a / 2, 0.0, V0)

def f_var(x, Y, E):
    psi, dpsi, w, dw = Y
    Vx = Vfun(x)
    return np.array([dpsi, 2 * (Vx - E) * psi, dw, 2 * (Vx - E) * w - 2 * psi])

def rk4_step(f, x, Y, h, E):
    k1 = h * f(x, Y, E)
    k2 = h * f(x + h / 2, Y + k1 / 2, E)
    k3 = h * f(x + h / 2, Y + k2 / 2, E)
    k4 = h * f(x + h, Y + k3, E)
    return Y + (k1 + 2 * k2 + 2 * k3 + k4) / 6

def integrate(x_grid, Y0, E):
    Y = Y0.copy()
    traj = [Y.copy()]
    for i in range(len(x_grid) - 1):
        h = x_grid[i + 1] - x_grid[i]
        Y = rk4_step(f_var, x_grid[i], Y, h, E)
        traj.append(Y.copy())
    return np.array(traj)

E_man, h_man = 0.80, 0.10
Y0 = np.array([1.0, 0.0, 0.0, 0.0])
k1 = h_man * f_var(0.0, Y0, E_man)
k2 = h_man * f_var(h_man / 2, Y0 + k1 / 2, E_man)
k3 = h_man * f_var(h_man / 2, Y0 + k2 / 2, E_man)
k4 = h_man * f_var(h_man, Y0 + k3, E_man)
Y1 = Y0 + (k1 + 2 * k2 + 2 * k3 + k4) / 6
print("Manual RK4 (E=0.8, h=0.1):")
print(f"  k1 = {k1}")
print(f"  k2 = {k2}")
print(f"  [psi, psi'](0.10) = [{Y1[0]:.6f}, {Y1[1]:.6f}]")

Nhalf = 1001
xhalf = np.linspace(0.0, Lcaja, Nhalf)

def newton(E_guess, parity, tol=1e-12, maxit=50):
    Y0 = np.array([1, 0, 0, 0], float) if parity == 'even' \
         else np.array([0, 1, 0, 0], float)
    E = E_guess
    hist = []
    for _ in range(maxit):
        traj = integrate(xhalf, Y0, E)
        dE = -traj[-1, 0] / traj[-1, 2]
        hist.append(abs(dE))
        E += dE
        if abs(dE) < tol:
            break
    return E, hist

def secante(E0, E1, parity, tol=1e-12, maxit=50):
    Y0 = np.array([1, 0, 0, 0]) if parity == 'even' \
         else np.array([0, 1, 0, 0])
    Ea, Eb = E0, E1
    fa = integrate(xhalf, Y0, Ea)[-1, 0]
    fb = integrate(xhalf, Y0, Eb)[-1, 0]
    hist = []
    for _ in range(maxit):
        if abs(fb - fa) < 1e-30:
            break
        Ec = Eb - fb * (Eb - Ea) / (fb - fa)
        hist.append(abs(Ec - Eb))
        Ea, fa = Eb, fb
        Eb = Ec
        fb = integrate(xhalf, Y0, Eb)[-1, 0]
        if abs(Eb - Ea) < tol:
            break
    return Eb, hist

estados = [(0.80, 'even', 'n=1'),
           (3.00, 'odd',  'n=2'),
           (7.00, 'even', 'n=3')]

results = []
for E_g, par, lab in estados:
    E_nr, h_nr = newton(E_g, par)
    E_sc, h_sc = secante(E_g, E_g + 0.05, par)
    results.append((lab, E_nr, E_sc, h_nr, h_sc, par))
    print(f"{lab} ({par}): Newton={E_nr:.6f}  Secante={E_sc:.6f}")

kmax = np.sqrt(2 * V0)
def ec_even(k):  return k * np.tan(k) - np.sqrt(max(2 * V0 - k**2, 0))
def ec_odd(k):   return -k / np.tan(k) - np.sqrt(max(2 * V0 - k**2, 0))

k_ev1 = brentq(ec_even, 0.01, np.pi / 2 - 0.01)
k_od1 = brentq(ec_odd, np.pi / 2 + 0.01, np.pi - 0.01)
k_ev2 = brentq(ec_even, np.pi + 0.01, kmax - 0.01)

E_exact = sorted([k_ev1**2 / 2, k_od1**2 / 2, k_ev2**2 / 2])
E_num = [r[1] for r in results]
E_inf = [n**2 * np.pi**2 / (2 * a**2) for n in (1, 2, 3)]
print(f"\nE_exact = {[f'{e:.6f}' for e in E_exact]}")
print(f"E_num   = {[f'{e:.6f}' for e in E_num]}")
print(f"E_inf   = {[f'{e:.4f}' for e in E_inf]}")

x_full = np.linspace(-Lcaja, Lcaja, 2 * Nhalf - 1)
psi_list = []
for lab, E, _, _, _, par in results:
    Y0 = np.array([1, 0, 0, 0]) if par == 'even' \
         else np.array([0, 1, 0, 0])
    traj = integrate(xhalf, Y0, E)
    psi_half = traj[:, 0]
    if par == 'even':
        psi_full = np.concatenate([psi_half[::-1], psi_half[1:]])
    else:
        psi_full = np.concatenate([-psi_half[::-1], psi_half[1:]])
    norm = np.sqrt(trapz(psi_full**2, x_full))
    psi_list.append(psi_full / norm)

# --- Figura panel doble ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(x_full, Vfun(x_full) / V0, 'k-', lw=2, label="$V(x)/V_0$")
for (lab, E, _, _, _, _), psi in zip(results, psi_list):
    axes[0].plot(x_full, E / V0 + 0.15 * psi, lw=1.5, label=f"$E={E:.3f}$")
axes[0].axhline(1.0, color='gray', ls=':', alpha=0.5)
axes[0].set_xlabel("x"); axes[0].set_ylabel(r"$V/V_0$, $E/V_0+0.15\psi$")
axes[0].set_title("(a) Potencial y autofunciones")
axes[0].legend(); axes[0].grid(alpha=0.3)

for (lab, E, _, h_nr, h_sc, _) in results:
    axes[1].semilogy(h_nr, 'o-', label=f"NR E={E:.3f}")
    axes[1].semilogy(h_sc, 's--', label=f"Secante")
axes[1].set_xlabel("k"); axes[1].set_ylabel(r"$|\Delta E^{(k)}|$")
axes[1].set_title("(b) Convergencia")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')
plt.tight_layout()
plt.savefig("figuras/ej2_pozo.png", dpi=150, bbox_inches='tight')
plt.close()

# --- Ortogonalidad y nodos ---
print("\nOrtogonalidad:")
for i in range(len(psi_list)):
    for j in range(i + 1, len(psi_list)):
        ov = trapz(psi_list[i] * psi_list[j], x_full)
        print(f"  <{i+1}|{j+1}> = {ov:+.3e}")

print("\nNodos interiores:")
for i, psi in enumerate(psi_list):
    mask = np.abs(psi) > 1e-2 * np.max(np.abs(psi))
    signs = np.sign(psi[mask])
    nodos = int(np.sum(np.diff(signs) != 0))
    print(f"  estado {i+1}: {nodos} nodos")

print("\nFigura: figuras/ej2_pozo.png")
