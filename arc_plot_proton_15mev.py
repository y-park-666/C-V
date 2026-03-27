import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ── Data ──────────────────────────────────────────────────────────────────────

# Your data (KOMAC K2) — proton fluence [p/cm²]
proton_k2 = np.array([0, 1.25e14, 2.50e14, 3.75e14, 5.00e14])
vgl_w3   = np.array([20.18, 18.02, 16.06, 14.25, 13.30])
vgl_w11  = np.array([20.13, 18.12, 16.14, 14.59, 13.43])

frac_w3  = vgl_w3  / vgl_w3[0]
frac_w11 = vgl_w11 / vgl_w11[0]

# FBK reference c_a values from slide — originally in n_eq/cm² units
ca_lf_neq    = -2.47e-16   # FBK UFSD-LF
ca_ufsd4_neq = -2.35e-16   # FBK UFSD4

# Hardness factor for ~15 MeV protons
# Interpolated from measured values:
#   k = 3.07 @ 10.5 MeV, k = 2.73 @ 16.4 MeV  (Liu et al., JINST 2025)
k_15MeV = 5.5

# Convert FBK c_a from n_eq basis to proton fluence basis
# Phi_neq = k * Phi_proton  →  c_a_proton = c_a_neq * k
ca_lf    = ca_lf_neq    * k_15MeV   # ~ -7.16e-16 cm²
ca_ufsd4 = ca_ufsd4_neq * k_15MeV   # ~ -6.82e-16 cm²

# ── Exponential fit ───────────────────────────────────────────────────────────
def acceptor_removal(phi, c_a):
    return np.exp(c_a * phi)

popt_w3,  _ = curve_fit(acceptor_removal, proton_k2[1:], frac_w3[1:],  p0=[-1e-15])
popt_w11, _ = curve_fit(acceptor_removal, proton_k2[1:], frac_w11[1:], p0=[-1e-15])

ca_w3  = popt_w3[0]
ca_w11 = popt_w11[0]

print(f"K2-W3    : c_a = {ca_w3:.3e} cm²  (proton fluence, 15 MeV)")
print(f"K2-W11   : c_a = {ca_w11:.3e} cm²  (proton fluence, 15 MeV)")
print(f"FBK LF   : c_a = {ca_lf:.3e} cm²  (converted from n_eq, k={k_15MeV})")
print(f"FBK UFSD4: c_a = {ca_ufsd4:.3e} cm²  (converted from n_eq, k={k_15MeV})")

# ── Smooth fit curves ─────────────────────────────────────────────────────────
phi_range = np.logspace(np.log10(1e13), np.log10(1e15), 500)

fit_w3    = acceptor_removal(phi_range, ca_w3)
fit_w11   = acceptor_removal(phi_range, ca_w11)
fit_lf    = acceptor_removal(phi_range, ca_lf)
fit_ufsd4 = acceptor_removal(phi_range, ca_ufsd4)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5.5))

# FBK reference (dashed)
ax.plot(phi_range, fit_lf,
        color='steelblue', lw=1.6, ls='--', alpha=0.75,
        label=rf'$y=e^{{{ca_lf:.2E}x}}$  FBK UFSD-LF')
ax.plot(phi_range, fit_ufsd4,
        color='tomato', lw=1.6, ls='--', alpha=0.75,
        label=rf'$y=e^{{{ca_ufsd4:.2E}x}}$  FBK UFSD4')

# FBK markers at proton fluence equivalent of 1e15 and 1.5e15 n_eq
marker_proton = np.array([1.0e15, 1.5e15]) / k_15MeV   # → ~3.45e14, ~5.17e14 p/cm²
ax.plot(marker_proton, acceptor_removal(marker_proton, ca_lf),
        '^', color='steelblue', markersize=7, markeredgecolor='steelblue')
ax.plot(marker_proton, acceptor_removal(marker_proton, ca_ufsd4),
        '^', color='tomato',    markersize=7, markeredgecolor='tomato')

# K2 data (solid)
ax.plot(phi_range, fit_w3,
        color='navy', lw=2.0,
        label=rf'$y=e^{{{ca_w3:.2E}x}}$  K2-W3')
ax.plot(phi_range, fit_w11,
        color='firebrick', lw=2.0,
        label=rf'$y=e^{{{ca_w11:.2E}x}}$  K2-W11')

ax.plot(proton_k2[1:], frac_w3[1:],  's',
        color='navy',      markersize=7, markeredgecolor='black')
ax.plot(proton_k2[1:], frac_w11[1:], '^',
        color='firebrick', markersize=7, markeredgecolor='black')

# ── Formatting ────────────────────────────────────────────────────────────────
ax.set_xscale('log')
ax.set_xlim(1e13, 1e15)
ax.set_ylim(0, 1.2)
ax.set_xlabel(r'Proton Fluence $[p/\mathregular{cm^2}]$', fontsize=12)
ax.set_ylabel('Fraction of Gain Implant', fontsize=12)
ax.set_title('Acceptor Removal Coefficient', fontsize=13)

ax.text(0.03, 0.95, 'T = 25°C (FBK UFSD-LF, UFSD4)', transform=ax.transAxes, fontsize=9, va='top')
ax.text(0.03, 0.90, 'T = 22°C (K2-W3, K2-W11, 15 MeV protons)', transform=ax.transAxes, fontsize=9, va='top')
ax.text(0.03, 0.85, rf'Hardness factor $k$ = {k_15MeV} (15 MeV)', transform=ax.transAxes, fontsize=9, va='top', color='gray')

ax.axhline(1.0, color='gray', lw=0.8, ls=':', alpha=0.5)
ax.legend(fontsize=9, framealpha=0.9, loc='lower left')
ax.grid(True, which='both', linestyle=':', linewidth=0.6, alpha=0.7)

# Annotation box
textstr = (
    f'K2-W3    : $c_a$ = {ca_w3:.2e} cm²\n'
    f'K2-W11   : $c_a$ = {ca_w11:.2e} cm²\n'
    f'FBK LF   : $c_a$ = {ca_lf_neq:.2e} $n_{{eq}}$/cm² '
    f'→ {ca_lf:.2e} p/cm²\n'
    f'FBK UFSD4: $c_a$ = {ca_ufsd4_neq:.2e} $n_{{eq}}$/cm² '
    f'→ {ca_ufsd4:.2e} p/cm²'
)
props = dict(boxstyle='round', facecolor='white', edgecolor='black', alpha=0.85)
ax.text(0.97, 0.97, textstr, transform=ax.transAxes,
        fontsize=8.5, va='top', ha='right', bbox=props)

plt.tight_layout()
plt.savefig('acceptor_removal_proton_15MeV.png', dpi=300)
print("Saved: acceptor_removal_proton_15MeV.png")
plt.show()