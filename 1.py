import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figuras", exist_ok=True)

hbar = 1.054571817e-34
h    = 6.62607015e-34
me   = 9.1093837e-31
eV   = 1.602176634e-19
c    = 2.99792458e8

a = 1.0e-9
coef = np.pi**2 * hbar**2 / (2 * me * a**2)
print(f"hbar^2/(2me a^2)      = {hbar**2/(2*me*a**2):.6e} J")
print(f"pi^2 hbar^2/(2me a^2) = {coef:.6e} J")
for n in (1, 2, 3):
    E = n**2 * coef
    print(f"  E{n} = {E:.6e} J = {E/eV:.4f} eV")

dE = coef * 3
lam = h * c / dE
print(f"Delta E(2->1) = {dE:.6e} J")
print(f"lambda foton  = {lam:.6e} m = {lam*1e6:.4f} um")

V0 = 10.0
E1 = 12.0
k1 = np.sqrt(2 * E1)
k2 = np.sqrt(2 * (E1 - V0))
R = ((k1 - k2) / (k1 + k2))**2
T = 4 * k1 * k2 / (k1 + k2)**2
print(f"\nE={E1} > V0={V0}:")
print(f"  k1 = {k1:.4f},  k2 = {k2:.4f}")
print(f"  R  = {R:.4f},  T  = {T:.4f},  R+T = {R+T:.6f}")

E2 = 6.0
kappa = np.sqrt(2 * (V0 - E2))
delta = 1 / kappa
print(f"\nE={E2} < V0={V0}:")
print(f"  kappa = {kappa:.4f},  delta = {delta:.4f}")

Es = np.linspace(0.1, 25.0, 1000)
Rs = np.zeros_like(Es)
Ts = np.zeros_like(Es)
for i, Ei in enumerate(Es):
    if Ei <= V0:
        Rs[i], Ts[i] = 1.0, 0.0
    else:
        kk1 = np.sqrt(2 * Ei)
        kk2 = np.sqrt(2 * (Ei - V0))
        Rs[i] = ((kk1 - kk2) / (kk1 + kk2))**2
        Ts[i] = 4 * kk1 * kk2 / (kk1 + kk2)**2

err = np.max(np.abs(Rs + Ts - 1))
print(f"\nmax|R+T-1| = {err:.2e}")

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(Es, Rs, 'r-', lw=2, label="R(E)")
ax.plot(Es, Ts, 'b-', lw=2, label="T(E)")
ax.axvline(V0, color='k', ls=':', label=f"$V_0={V0}$")
ax.set_xlabel("E"); ax.set_ylabel("R(E), T(E)")
ax.set_title(f"Escalon $V_0={V0}$  (max$|R+T-1|={err:.2e}$)")
ax.legend(); ax.grid(alpha=0.3)
ax.set_xlim(0, 25); ax.set_ylim(-0.02, 1.05)
plt.savefig("figuras/ej1_panel.png", dpi=150, bbox_inches='tight')
plt.close()
print("Figura: figuras/ej1_panel.png")
