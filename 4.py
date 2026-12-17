import os
import numpy as np
import matplotlib.pyplot as plt

trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
os.makedirs("figuras", exist_ok=True)

Lcaja = 6.0
Nhalf = 1501
xhalf = np.linspace(0.0, Lcaja, Nhalf)

def Vfun(x):
    return 0.5 * x**2

def f_var(x, Y, E):
    psi, dpsi, w, dw = Y
    Vx = Vfun(x)
    return np.array([dpsi, 2 * (Vx - E) * psi, dw,
                     2 * (Vx - E) * w - 2 * psi])

def rk4_step(f, x, Y, h, E):
    k1 = h * f(x, Y, E)
    k2 = h * f(x + h / 2, Y + k1 / 2, E)
    k3 = h * f(x + h / 2, Y + k2 / 2, E)
    k4 = h * f(x + h, Y + k3, E)
    return Y + (k1 + 2 * k2 + 2 * k3 + k4) / 6

def integrate(E, parity):
    Y0 = np.array([1, 0, 0, 0], float) if parity == 'even' \
         else np.array([0, 1, 0, 0], float)
    Y = Y0.copy()
    traj = [Y.copy()]
    for i in range(Nhalf - 1):
        h = xhalf[i + 1] - xhalf[i]
        Y = rk4_step(f_var, xhalf[i], Y, h, E)
        traj.append(Y.copy())
    return np.array(traj)

def newton(E0, parity, tol=1e-12, maxit=80):
    E = E0
    for _ in range(maxit):
        traj = integrate(E, parity)
        dE = -traj[-1, 0] / traj[-1, 2]
        E += dE
        if abs(dE) < tol:
            break
    return E

# --- 5 niveles ---
niveles = [(0, 0.5, 'even'), (1, 1.5, 'odd'), (2, 2.5, 'even'),
           (3, 3.5, 'odd'), (4, 4.5, 'even')]

autoval = []
for n, E_guess, par in niveles:
    E = newton(E_guess, par)
    autoval.append((n, E, par))
    print(f"n={n} ({par}):  E_num={E:.10f}   E_exacto={n + 0.5:.1f}")

x_full = np.linspace(-Lcaja, Lcaja, 2 * Nhalf - 1)
psi_list = []
for n, E, par in autoval:
    traj = integrate(E, par)
    psi_half = traj[:, 0]
    if par == 'even':
        psi_full = np.concatenate([psi_half[::-1], psi_half[1:]])
    else:
        psi_full = np.concatenate([-psi_half[::-1], psi_half[1:]])
    norm = np.sqrt(trapz(psi_full**2, x_full))
    psi_list.append(psi_full / norm)

# --- Tabla ---
print("\n n |  E_num      |  E_exacto  |  x_ret=sqrt(2E) | nodos")
print("---+-------------+------------+-----------------+------")
for (n, E, _), psi in zip(autoval, psi_list):
    x_ret = np.sqrt(2 * E)
    mask = np.abs(psi) > 1e-2 * np.max(np.abs(psi))
    signs = np.sign(psi[mask])
    nodos = int(np.sum(np.diff(signs) != 0))
    print(f" {n} | {E:.8f}  |  {n + 0.5:4.1f}      |   {x_ret:.4f}        | {nodos:3d}")
print("---+-------------+------------+-----------------+------")

# --- Figura panel doble ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

x_par = np.linspace(-Lcaja, Lcaja, 400)
axes[0].plot(x_par, 0.5 * x_par**2, 'k-', lw=1.5,
             label=r"$V(x)=\frac{1}{2}x^2$")

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
for (n, E, _), psi, col in zip(autoval, psi_list, colors):
    axes[0].plot(x_full, E + 0.6 * psi, color=col, lw=1.3,
                 label=f"$n={n}$ ($E={E:.2f}$)")
    x_ret = np.sqrt(2 * E)
    for xs in (-x_ret, x_ret):
        axes[0].axvline(xs, color=col, ls=':', alpha=0.3)
axes[0].set_xlabel("x")
axes[0].set_ylabel(r"$E_n + 0.6\,\psi_n(x)$")
axes[0].set_title(r"(a) Autofunciones sobre $V(x)=\frac{1}{2}x^2$")
axes[0].legend(loc='upper center', ncol=3, fontsize=8)
axes[0].grid(alpha=0.25)
axes[0].set_xlim(-Lcaja, Lcaja)
axes[0].set_ylim(0, 6.5)

for (n, E, _), psi, col in zip(autoval, psi_list, colors):
    axes[1].semilogy(x_full, np.abs(psi)**2 + 1e-30, color=col, lw=1.2,
                     label=f"$n={n}$")
axes[1].set_xlabel("x")
axes[1].set_ylabel(r"$|\psi_n(x)|^2$")
axes[1].set_title("(b) Densidades de probabilidad (penetración)")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3, which='both')
axes[1].set_xlim(-Lcaja, Lcaja)

plt.tight_layout()
plt.savefig("figuras/ej4_oscilador.png", dpi=150, bbox_inches='tight')
plt.close()

print("\nFigura: figuras/ej4_oscilador.png")
