import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figuras", exist_ok=True)

V0 = 10.0
b_default = 0.8
Nb = 801

def f_barrier(x, Y, E, b):
    psi, dpsi = Y
    Vx = V0 if 0 <= x <= b else 0.0
    return np.array([dpsi, 2 * (Vx - E) * psi], dtype=complex)

def rk4_c(f, x, Y, h, E, b):
    k1 = h * f(x, Y, E, b)
    k2 = h * f(x + h / 2, Y + k1 / 2, E, b)
    k3 = h * f(x + h / 2, Y + k2 / 2, E, b)
    k4 = h * f(x + h, Y + k3, E, b)
    return Y + (k1 + 2 * k2 + 2 * k3 + k4) / 6

def transmission(E, b):
    k = np.sqrt(2 * E)
    Y = np.array([1.0 + 0j, 1j * k])              # psi(b)=1, psi'(b)=ik
    xs = np.linspace(b, 0.0, Nb)                  # disparo inverso
    h = xs[1] - xs[0]                              # negativo
    psi_arr = np.zeros(Nb, dtype=complex)
    psi_arr[0] = Y[0]
    for i in range(Nb - 1):
        Y = rk4_c(f_barrier, xs[i], Y, h, E, b)
        psi_arr[i + 1] = Y[0]
    psi0, dpsi0 = Y
    A = 0.5 * (psi0 + dpsi0 / (1j * k))
    B = 0.5 * (psi0 - dpsi0 / (1j * k))
    T = 1.0 / abs(A)**2
    R = abs(B)**2 / abs(A)**2
    return T, R, A, B, psi_arr, xs

E_test = 5.0
T_num, R_num, A, B, _, _ = transmission(E_test, b_default)
kappa = np.sqrt(2 * (V0 - E_test))
T_ex = 1.0 / (1 + V0**2 * np.sinh(kappa * b_default)**2
                 / (4 * E_test * (V0 - E_test)))
T_ap = np.exp(-2 * kappa * b_default)

print(f"E={E_test}, b={b_default}:")
print(f"  kappa     = {kappa:.4f}")
print(f"  T_num     = {T_num:.6f}")
print(f"  T_exacto  = {T_ex:.6f}")
print(f"  T_aprox   = {T_ap:.6f}")
print(f"  R_num     = {R_num:.6f}")
print(f"  R + T     = {R_num + T_num:.6f}")

E_res1 = V0 + np.pi**2 / (2 * b_default**2)
T_res, *_ = transmission(E_res1, b_default)
print(f"\nE_res,1 = {E_res1:.4f}")
print(f"  T(E_res,1) = {T_res:.6f}")

# --- Sweep E ---
Es = np.linspace(0.5, 18.5, 400)
Ts = np.zeros_like(Es); Rs = np.zeros_like(Es); Tex = np.zeros_like(Es)
for i, Ei in enumerate(Es):
    T, R, *_ = transmission(Ei, b_default)
    Ts[i], Rs[i] = T, R
    if Ei < V0:
        kp = np.sqrt(2 * (V0 - Ei))
        Tex[i] = 1.0 / (1 + V0**2 * np.sinh(kp * b_default)**2
                            / (4 * Ei * (V0 - Ei)))
    else:
        kp = np.sqrt(2 * (Ei - V0))
        Tex[i] = 1.0 / (1 + V0**2 * np.sin(kp * b_default)**2
                            / (4 * Ei * (Ei - V0)))

print(f"\nmax|R+T-1| = {np.max(np.abs(Rs + Ts - 1)):.2e}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(Es, Ts, 'b-', lw=2, label="$T_{\\rm num}$")
axes[0].plot(Es, Tex, 'r--', lw=1.5, label="$T_{\\rm exacto}$")
axes[0].axvline(V0, color='k', ls=':', label=f"$V_0={V0}$")
axes[0].axhline(1.0, color='gray', ls=':', alpha=0.5)
for n in range(1, 3):
    Er = V0 + n**2 * np.pi**2 / (2 * b_default**2)
    if Er < Es[-1]:
        axes[0].axvline(Er, color='green', ls=':', alpha=0.4)
axes[0].set_xlabel("E"); axes[0].set_ylabel("T(E)")
axes[0].set_title("(a) Espectro de transmision")
axes[0].legend(); axes[0].grid(alpha=0.3)

def perfil(E):
    k = np.sqrt(2 * E)
    _, _, A, B, psi_in, xs_in = transmission(E, b_default)
    x_left = np.linspace(-2.0, 0.0, 400)
    x_right = np.linspace(b_default, 2.0, 400)
    psi_L = A * np.exp(1j * k * x_left) + B * np.exp(-1j * k * x_left)
    psi_R = np.exp(1j * k * (x_right - b_default))
    x_all = np.concatenate([x_left, xs_in[::-1], x_right])
    psi_all = np.concatenate([psi_L, psi_in[::-1], psi_R])
    mod2 = np.abs(psi_all)**2
    mod2 /= np.max(mod2) if E > V0 else abs(A)**2
    return x_all, mod2

x1, p1 = perfil(E_test)
x2, p2 = perfil(E_res1)

axes[1].plot(x1, p1, 'b-', lw=2, label=f"$E={E_test}$ (tunel, T={T_num:.4f})")
axes[1].plot(x2, p2, 'r-', lw=2, label=f"$E_{{res,1}}={E_res1:.2f}$")
axes[1].axvspan(0, b_default, color='gray', alpha=0.15)
axes[1].set_xlabel("x"); axes[1].set_ylabel(r"$|\psi|^2$ (norm.)")
axes[1].set_title("(b) Perfiles")
axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figuras/ej3_barrera.png", dpi=150, bbox_inches='tight')
plt.close()

print("\nAtenuacion vs espesor (E=5):")
for b_test in [0.4, 0.8, 1.2, 1.6]:
    T_t, *_ = transmission(E_test, b_test)
    kp = np.sqrt(2 * (V0 - E_test))
    print(f"  b={b_test:.1f}: T={T_t:.4e}  exp(-2*kappa*b)={np.exp(-2*kp*b_test):.4e}")

print("\nFigura: figuras/ej3_barrera.png")
