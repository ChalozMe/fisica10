import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figuras", exist_ok=True)

# Constantes
hbar = 1.054571817e-34
h    = 2*np.pi*hbar
me   = 9.1093837e-31
e    = 1.602176634e-19
c    = 2.99792458e8

#1.1
V0 = 150.0
K  = e*V0
p  = np.sqrt(2*me*K)
lam = h/p
k   = 2*np.pi/lam
vf  = p/(2*me)
vg  = p/me
print(f"K   = {K:.4e} J = {K/e:.1f} eV")
print(f"p   = {p:.4e} kg·m/s")
print(f"λ   = {lam:.4e} m = {lam*1e9:.4f} nm")
print(f"k   = {k:.4e} m⁻¹")
print(f"vf  = {vf:.4e} m/s   vg = {vg:.4e} m/s  (vg = 2vf ✓)")

#1.2
sigma0 = 1.0e-9
sig_p  = hbar/(2*sigma0)
sig_k  = sig_p/hbar
t_d    = np.sqrt(3)*2*me*sigma0**2/hbar
print(f"\nσp  = {sig_p:.4e} kg·m/s")
print(f"σk  = {sig_k:.4e} m⁻¹")
print(f"t_d = {t_d:.4e} s  ({t_d*1e15:.2f} fs)")

#1.3
t = np.linspace(0, 4*t_d, 400)
def sigma_q(t, s0):
    return np.sqrt(s0**2 + (hbar*t/(2*me*s0))**2)

# Clásico: usar D tal que a t_d reproduzca 2σ0 (referencia visual)
s0a = sigma0
s0b = sigma0/2
D_a = (sigma_q(t_d, s0a)**2 - s0a**2)/(2*t_d)

sq_a = sigma_q(t, s0a)
sq_b = sigma_q(t, s0b)
sc_a = np.sqrt(s0a**2 + 2*D_a*t)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t*1e15, sq_a*1e9, 'b-',  lw=2, label=r"Cuántico $\sigma_0=1$ nm")
ax.plot(t*1e15, sq_b*1e9, 'b--', lw=2, label=r"Cuántico $\sigma_0=0.5$ nm")
ax.plot(t*1e15, sc_a*1e9, 'r-',  lw=2, label=r"Clásico $\sigma_0=1$ nm ($2Dt$)")
ax.axhline(2*s0a*1e9, color='k', ls=':', label="$2\\sigma_0$")
ax.axvline(t_d*1e15,  color='gray', ls=':')
ax.set_xlabel("t (fs)"); ax.set_ylabel("σ(t) (nm)")
ax.set_title("Ej1: Ensanchamiento cuántico (superdiffusivo) vs clásico (difusivo)")
ax.legend(); ax.grid(alpha=0.3)
plt.savefig("figuras/ej1_dispersion.png", dpi=150, bbox_inches='tight')
plt.close()
print("\nFigura: figuras/ej1_dispersion.png")
