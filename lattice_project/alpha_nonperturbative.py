#!/usr/bin/env python3
"""Non-perturbative vacuum polarisation correction to alpha on FCC."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, os
from datetime import datetime

pi = np.pi
phi = (1 + np.sqrt(5)) / 2
OBSERVED = 137.035999084
alpha_0 = pi / 432
alpha_0_inv = 432 / pi
ia_1loop = 861.0 / (2 * pi)

def log(msg): print(msg, flush=True)

def build_fcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    nn = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box); nd = a / np.sqrt(2)
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]: L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box, nbs

log("=" * 65)
log("NON-PERTURBATIVE ALPHA CORRECTION ON FCC")
log("=" * 65)
os.makedirs("results", exist_ok=True)

# ===================================================================
log("\nSTEP 1: FCC EIGENVALUE SPECTRUM")
log("=" * 50)

log("Building FCC N=10...", )
L, pos, nn, box, nbs = build_fcc(10)
log(f"  {nn} nodes, computing ALL eigenvalues (dense)...")

L_dense = -L.toarray()  # -L is positive semidefinite
evals_all = np.linalg.eigvalsh(L_dense)
evals_all = np.sort(evals_all)
log(f"  {len(evals_all)} eigenvalues computed")
log(f"  Range: [{evals_all[0]:.6f}, {evals_all[-1]:.6f}]")
log(f"  Zero modes: {np.sum(np.abs(evals_all) < 1e-10)}")

omega_all = np.sqrt(np.maximum(evals_all, 0))
omega_nz = omega_all[omega_all > 1e-10]
log(f"  Nonzero omega: {len(omega_nz)}")
log(f"  omega range: [{omega_nz.min():.6f}, {omega_nz.max():.6f}]")

# Cumulative vacuum energy
E_per_mode = 0.5 * omega_nz
E_total = np.sum(E_per_mode) / nn  # per atom
log(f"  E_total per atom = {E_total:.6f}")

E_cum = np.cumsum(E_per_mode) / nn
frac_cum = E_cum / E_total

log(f"\n  Cumulative vacuum energy distribution:")
log(f"  {'% modes':>10} {'% energy':>10} {'omega_max':>12}")
log(f"  {'-'*35}")
for pct in [1, 5, 10, 20, 30, 50, 75, 90, 100]:
    idx = min(int(pct / 100 * len(omega_nz)) - 1, len(omega_nz) - 1)
    idx = max(idx, 0)
    log(f"  {pct:>9}% {frac_cum[idx]*100:>9.4f}% {omega_nz[idx]:>12.6f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 2: INFRARED FRACTION")
log("=" * 50)

log(f"  The gap between 861/(2pi)=137.032 and 137.036 is {OBSERVED - ia_1loop:.6f}")
log(f"  This corresponds to a fractional correction of {(OBSERVED - ia_1loop)/ia_1loop:.8f}")

# The eigenvalue spectrum has a gap: smallest nonzero eigenvalue
omega_min = omega_nz.min()
omega_max = omega_nz.max()
log(f"\n  Smallest nonzero omega: {omega_min:.6f}")
log(f"  Largest omega: {omega_max:.6f}")
log(f"  Ratio max/min: {omega_max/omega_min:.2f}")

# Density of states
n_bins = 50
hist, bin_edges = np.histogram(omega_nz, bins=n_bins)
bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
log(f"\n  Density of states (first 10 bins):")
for i in range(min(10, len(hist))):
    log(f"    omega=[{bin_edges[i]:.3f},{bin_edges[i+1]:.3f}]: {hist[i]} modes")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 3: EFFECTIVE ANGLE CORRECTION")
log("=" * 50)

theta_0 = pi / 3  # 60 degrees
log(f"  theta_0 = pi/3 = {theta_0:.10f}")
log(f"  1/alpha_0 = 48*pi/theta_0^2 = {48*pi/theta_0**2:.6f}")
log(f"  Check: 48*pi/(pi/3)^2 = 48*pi*9/pi^2 = 432/pi = {432/pi:.6f}  OK")

# Need sigma_eff such that:
# 1/alpha_eff = 1/alpha_1loop * (1 + 3*sigma^2/theta_0^2) = 137.036
# => 1 + 3*sigma^2/theta_0^2 = 137.036 / 137.032
# => 3*sigma^2/theta_0^2 = 137.036/137.032 - 1
ratio = OBSERVED / ia_1loop
correction_factor = ratio - 1
sigma_eff_sq = correction_factor * theta_0**2 / 3
sigma_eff = np.sqrt(sigma_eff_sq)

log(f"\n  Required: 1/alpha_1loop * (1 + 3*sigma^2/theta_0^2) = {OBSERVED:.6f}")
log(f"  137.036 / 137.032 = {ratio:.10f}")
log(f"  Correction factor = {correction_factor:.10f}")
log(f"  3*sigma^2/theta_0^2 = {correction_factor:.10f}")
log(f"  sigma_eff^2 = {sigma_eff_sq:.10f}")
log(f"  sigma_eff = {sigma_eff:.10f} rad = {np.degrees(sigma_eff):.6f} deg")

# What fraction of total angular variance does this correspond to?
# Total angular variance from vacuum energy:
# sigma_total^2 = 2 * E_vac_per_triangle / k_angular
# k_angular = beta_gauge (coupling constant in the plaquette action)
# For our theory: k ~ 1/alpha_0 ~ 432/pi
k_angular = alpha_0_inv
sigma_total_sq = 2 * E_total / k_angular
sigma_total = np.sqrt(sigma_total_sq)
log(f"\n  Total angular variance:")
log(f"    sigma_total^2 = 2*E_vac/k_angular = 2*{E_total:.6f}/{k_angular:.4f} = {sigma_total_sq:.8f}")
log(f"    sigma_total = {sigma_total:.8f} rad")

f_IR = sigma_eff_sq / sigma_total_sq
log(f"\n  Infrared fraction:")
log(f"    f_IR = sigma_eff^2 / sigma_total^2 = {f_IR:.8f}")
log(f"    = {f_IR*100:.4f}%")

# Compare to geometric constants
log(f"\n  Compare f_IR to geometric constants:")
log(f"    1/(24*phi^2) = {1/(24*phi**2):.8f} (ratio: {f_IR/(1/(24*phi**2)):.6f})")
log(f"    1/(4*pi^2)   = {1/(4*pi**2):.8f} (ratio: {f_IR/(1/(4*pi**2)):.6f})")
log(f"    alpha_0/pi   = {alpha_0/pi:.8f} (ratio: {f_IR/(alpha_0/pi):.6f})")
log(f"    1/(48*pi)    = {1/(48*pi):.8f} (ratio: {f_IR/(1/(48*pi)):.6f})")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 4: DIRECT LATTICE VACUUM POLARISATION")
log("=" * 50)

log("""  Computing Pi(0) on FCC from eigenvalue spectrum.

  The vacuum polarisation at zero external momentum:
    Pi(0) = (alpha_0 / N) * sum_k V(k) / (omega_k^2 + m^2)

  For a scalar field with mass m^2 = 0.1:
    Pi(0) = alpha_0 * (1/N) * sum_n [V_n / (lambda_n + m^2)]

  where lambda_n are eigenvalues of -L and V_n is the vertex factor.

  For triangular plaquettes, the vertex factor at each eigenmode
  depends on the eigenvector structure. In the simplest approximation:
    V_n = 1 (all modes contribute equally)

  Then: Pi(0) = alpha_0 * <1/(lambda + m^2)>
""")

m_sq = 0.1
evals_pos = evals_all[evals_all > 1e-10]

# Sum 1/(lambda + m^2)
sum_prop = np.sum(1.0 / (evals_pos + m_sq))
mean_prop = sum_prop / nn
Pi_0_simple = alpha_0 * mean_prop

log(f"  m^2 = {m_sq}")
log(f"  sum 1/(lambda+m^2) = {sum_prop:.6f}")
log(f"  <1/(lambda+m^2)> = {mean_prop:.8f}")
log(f"  Pi(0) = alpha_0 * <1/(lambda+m^2)> = {Pi_0_simple:.8f}")

# The correction to 1/alpha:
# 1/alpha_phys = 1/alpha_bare + Pi(0) * (geometric_factor)
# The geometric factor depends on normalisation convention.

# In standard lattice QED: 1/alpha = beta_lattice * normalisation
# The vacuum polarisation shifts 1/alpha by:
# delta(1/alpha) = Pi(0) / (4*pi*alpha_0^2) * alpha_0 = Pi(0)/(4*pi*alpha_0)
# Actually simpler: delta(1/alpha) = Pi(0) / alpha_0^2
# since Pi has one factor of alpha already

delta_ia_simple = Pi_0_simple / alpha_0
log(f"\n  delta(1/alpha) = Pi(0)/alpha_0 = {delta_ia_simple:.6f}")
log(f"  This is huge -- the raw integral needs a subtraction.")

# The RENORMALISED vacuum polarisation is Pi(0) - Pi_UV
# where Pi_UV is the divergent (lattice-cutoff-dependent) part.
# Pi_UV = alpha_0 * <1/lambda> (the mass-independent part)
sum_prop_massless = np.sum(1.0 / evals_pos)
Pi_UV = alpha_0 * sum_prop_massless / nn
Pi_renormalised = Pi_0_simple - Pi_UV

log(f"\n  Subtracted (renormalised) vacuum polarisation:")
log(f"    Pi_UV = alpha_0 * <1/lambda> = {Pi_UV:.8f}")
log(f"    Pi_ren = Pi(m^2) - Pi(0) = {Pi_renormalised:.8f}")

# The finite shift
delta_ia_ren = Pi_renormalised / alpha_0
log(f"    delta(1/alpha)_ren = {delta_ia_ren:.8f}")

# This should give: 1/alpha = 861/(2*pi) + delta_ia_ren
ia_with_vp = ia_1loop + delta_ia_ren
log(f"\n  1/alpha = 861/(2*pi) + delta = {ia_1loop:.6f} + {delta_ia_ren:.6f} = {ia_with_vp:.6f}")
log(f"  Observed: {OBSERVED:.6f}")
log(f"  Error: {ia_with_vp - OBSERVED:+.6f}")

# Alternative: use Pi directly
# The physical coupling receives the finite VP correction proportional to m^2
# Pi_finite = -alpha_0 * m^2 * sum 1/(lambda*(lambda+m^2)) / N
sum_finite = np.sum(m_sq / (evals_pos * (evals_pos + m_sq)))
Pi_finite = -alpha_0 * sum_finite / nn
delta_finite = Pi_finite / alpha_0

log(f"\n  Alternative (finite VP from mass insertion):")
log(f"    Pi_finite = -alpha_0 * m^2 * <1/(lambda*(lambda+m^2))> = {Pi_finite:.8f}")
log(f"    delta(1/alpha) = {delta_finite:.8f}")
log(f"    1/alpha = {ia_1loop + delta_finite:.6f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 5: COMPARISON AND FINAL RESULT")
log("=" * 50)

log(f"\n  All approximations to 1/alpha:")
log(f"  {'Method':>35} {'Value':>12} {'Error':>10} {'ppm':>8}")
log(f"  {'-'*68}")

methods = [
    ("Bare: 432/pi", alpha_0_inv),
    ("One-loop: 861/(2*pi)", ia_1loop),
    ("+ Schwinger 2-loop", ia_1loop + 1/(864*pi)),
    ("+ VP (subtracted)", ia_with_vp),
    ("+ VP (mass insertion)", ia_1loop + delta_finite),
    ("20*phi^4", 20*phi**4),
]

for name, val in methods:
    err = val - OBSERVED
    ppm = abs(err) / OBSERVED * 1e6
    log(f"  {name:>35} {val:>12.6f} {err:>+10.6f} {ppm:>8.0f}")
log(f"  {'OBSERVED':>35} {OBSERVED:>12.6f} {'0':>10} {'0':>8}")

# The gap
gap = OBSERVED - ia_1loop
log(f"\n  THE GAP: 137.036 - 861/(2*pi) = {gap:.6f}")
log(f"  This is {gap/ia_1loop*100:.6f}% of 1/alpha")
log(f"  = {gap*1e6/OBSERVED:.0f} ppm")
log(f"")
log(f"  The gap {gap:.6f} has approximate representations:")
for name, val in [("pi^2/2744", pi**2/2744),
                  ("1/278", 1/278),
                  ("3/(2*pi*137)", 3/(2*pi*137)),
                  ("alpha_0 * 0.4941", alpha_0 * 0.4941),
                  ("3*alpha_0 * ln(3/2)", 3*alpha_0*np.log(3/2)),
                  ("alpha_0 * pi/(2*e)", alpha_0*pi/(2*np.e)),
                  ("1/(2*pi*phi^4)", 1/(2*pi*phi**4))]:
    err = val - gap
    log(f"    {name:>25} = {val:.6f} (diff from gap: {err:+.6f})")

# Save
output = {
    "metadata": {"date": datetime.now().isoformat()},
    "spectrum": {
        "n_eigenvalues": len(evals_all),
        "n_nonzero": int(len(omega_nz)),
        "omega_min": float(omega_nz.min()),
        "omega_max": float(omega_nz.max()),
        "E_total_per_atom": float(E_total),
    },
    "infrared_fraction": {
        "sigma_eff": float(sigma_eff),
        "f_IR": float(f_IR),
    },
    "vacuum_polarisation": {
        "Pi_simple": float(Pi_0_simple),
        "Pi_UV": float(Pi_UV),
        "Pi_renormalised": float(Pi_renormalised),
        "Pi_finite": float(Pi_finite),
    },
    "results": {
        "bare": float(alpha_0_inv),
        "one_loop": float(ia_1loop),
        "two_loop_schwinger": float(ia_1loop + 1/(864*pi)),
        "with_VP": float(ia_with_vp),
        "observed": OBSERVED,
        "gap": float(gap),
        "gap_ppm": float(gap * 1e6 / OBSERVED),
    },
}
with open("results/alpha_nonperturbative.json", "w") as f:
    json.dump(output, f, indent=2)
log("\nSaved to results/alpha_nonperturbative.json")
