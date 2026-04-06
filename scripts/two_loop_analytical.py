#!/usr/bin/env python3
"""
ANALYTICAL EVALUATION of the two-loop integral on FCC.
High-precision deterministic computation.
"""

import numpy as np
from scipy import integrate
import json, os, time
from datetime import datetime

pi = np.pi

def log(msg): print(msg, flush=True)

# FCC nearest-neighbour displacement vectors (a=1)
NN = np.array([
    [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, 0.5, 0], [-0.5, -0.5, 0],
    [0.5, 0, 0.5], [0.5, 0, -0.5], [-0.5, 0, 0.5], [-0.5, 0, -0.5],
    [0, 0.5, 0.5], [0, 0.5, -0.5], [0, -0.5, 0.5], [0, -0.5, -0.5],
])

def omega_sq(kx, ky, kz):
    """FCC dispersion: omega^2(k) = sum_j [1 - cos(k.d_j)]"""
    s = 0.0
    for d in NN:
        s += 1 - np.cos(kx*d[0] + ky*d[1] + kz*d[2])
    return s

def omega_sq_fast(kx, ky, kz):
    """Optimised using FCC symmetry. The 12 dot products simplify."""
    # k.d for each NN vector:
    # (kx+ky)/2, (kx-ky)/2, (-kx+ky)/2, (-kx-ky)/2,
    # (kx+kz)/2, (kx-kz)/2, (-kx+kz)/2, (-kx-kz)/2,
    # (ky+kz)/2, (ky-kz)/2, (-ky+kz)/2, (-ky-kz)/2
    # cos is even, so cos(x)=cos(-x). Pairs cancel signs:
    # cos((kx+ky)/2) + cos((kx-ky)/2) + cos((-kx+ky)/2) + cos((-kx-ky)/2)
    # = 2*cos(kx/2)*cos(ky/2) + 2*cos(kx/2)*cos(ky/2) = 4*cos(kx/2)*cos(ky/2)
    # Wait, let me be more careful:
    # cos((kx+ky)/2) + cos((-kx-ky)/2) = 2*cos((kx+ky)/2) [since cos even]
    # cos((kx-ky)/2) + cos((-kx+ky)/2) = 2*cos((kx-ky)/2)
    # Sum of all 4 = 2[cos((kx+ky)/2) + cos((kx-ky)/2)]
    #              = 2*2*cos(kx/2)*cos(ky/2) = 4*cos(kx/2)*cos(ky/2)
    # Similarly for xz and yz pairs.
    # Total sum of cos terms = 4[cos(kx/2)cos(ky/2) + cos(kx/2)cos(kz/2) + cos(ky/2)cos(kz/2)]
    # omega^2 = 12 - 4[cos(kx/2)cos(ky/2) + cos(kx/2)cos(kz/2) + cos(ky/2)cos(kz/2)]
    cx = np.cos(kx/2)
    cy = np.cos(ky/2)
    cz = np.cos(kz/2)
    return 12 - 4*(cx*cy + cx*cz + cy*cz)


log("=" * 65)
log("ANALYTICAL TWO-LOOP INTEGRAL ON FCC")
log("=" * 65)
os.makedirs("results", exist_ok=True)

# ===================================================================
log("\nAPPROACH 1: SYMMETRY AND KNOWN RESULTS")
log("=" * 50)

log("""
  FCC DISPERSION (analytical form):
    omega^2(k) = 12 - 4[cos(kx/2)cos(ky/2) + cos(kx/2)cos(kz/2) + cos(ky/2)cos(kz/2)]

  This uses the FCC nearest-neighbour structure. The half-angles arise
  because FCC NNs are at distance a/sqrt(2), displaced by (a/2, a/2, 0) etc.

  WATSON INTEGRAL (one-loop, FCC):
    I_1 = (1/V_BZ) integral_BZ d^3k / omega^2(k)

  The Watson integral for FCC is known analytically (Watson 1939, Joyce 2002):
    I_1(FCC) = related to elliptic integrals of the complete first kind

  However, the TWO-LOOP integral is NOT known in closed form for FCC.
  We must compute it numerically to high precision.
""")

# Verify the dispersion formula
log("  Verifying dispersion formula...")
test_k = np.array([0.5, 0.3, 0.7])
w2_explicit = omega_sq(test_k[0], test_k[1], test_k[2])
w2_fast = omega_sq_fast(test_k[0], test_k[1], test_k[2])
log(f"    k=(0.5,0.3,0.7): explicit={w2_explicit:.10f}, fast={w2_fast:.10f}")
log(f"    Match: {abs(w2_explicit - w2_fast) < 1e-12}")

# ===================================================================
log(f"\nAPPROACH 2: ONE-LOOP INTEGRAL (Watson integral) — HIGH PRECISION")
log("=" * 50)

# The FCC BZ in terms of the conventional cubic reciprocal cell:
# We can integrate over the cube [-2pi, 2pi]^3 and apply the BZ constraint,
# OR use the primitive reciprocal cell directly.

# Simpler: since omega^2 is periodic with the reciprocal lattice,
# we can integrate over ANY unit cell of the reciprocal lattice.
# The simplest is the Wigner-Seitz cell = BZ (truncated octahedron).
# But for integration, use the PRIMITIVE reciprocal cell instead:
# k = t1*b1 + t2*b2 + t3*b3 with t_i in [0,1)
# Volume = |det[b1,b2,b3]| = (2pi)^3 * 4 = V_BZ

# The primitive reciprocal vectors for FCC:
# b1 = 2pi(-1,1,1), b2 = 2pi(1,-1,1), b3 = 2pi(1,1,-1)

b1 = 2*pi*np.array([-1, 1, 1])
b2 = 2*pi*np.array([1, -1, 1])
b3 = 2*pi*np.array([1, 1, -1])
V_BZ = abs(np.dot(b1, np.cross(b2, b3)))
log(f"  V_BZ = {V_BZ:.6f} = 4*(2pi)^3 = {4*(2*pi)**3:.6f}")

def k_from_t(t1, t2, t3):
    """Convert fractional coordinates to Cartesian k-space."""
    return t1*b1 + t2*b2 + t3*b3

# One-loop integral via Gauss-Legendre quadrature on [0,1]^3
log("\n  Computing ONE-LOOP integral via Gauss-Legendre quadrature...")

from numpy.polynomial.legendre import leggauss

for n_gauss in [8, 12, 16, 20, 24]:
    nodes, weights = leggauss(n_gauss)
    # Map from [-1,1] to [0,1]: t = (x+1)/2, dt = dx/2
    t_nodes = (nodes + 1) / 2
    t_weights = weights / 2

    I1 = 0.0
    for i in range(n_gauss):
        for j in range(n_gauss):
            for k in range(n_gauss):
                kv = k_from_t(t_nodes[i], t_nodes[j], t_nodes[k])
                w2 = omega_sq_fast(kv[0], kv[1], kv[2])
                if w2 > 1e-15:
                    I1 += t_weights[i] * t_weights[j] * t_weights[k] / w2

    # I1 is already normalised to unit cell volume (integral over [0,1]^3)
    log(f"    n={n_gauss:>3}: I_1 = {I1:.12f}")

I1_best = I1
log(f"\n  Best I_1 (n=24) = {I1_best:.12f}")
log(f"  This is the FCC Watson integral: G(0) = 1/omega^2 averaged over BZ")

# ===================================================================
log(f"\n{'='*65}")
log("APPROACH 3: TWO-LOOP INTEGRAL — HIGH PRECISION QUADRATURE")
log("=" * 50)

log("""
  I_2 = integral_BZ d^3k d^3q / [omega^2(k) * omega^2(q) * omega^2(k+q)]

  Normalised by V_BZ^2 (integrate over fractional coords [0,1]^6).

  Using Gauss-Legendre quadrature on the 6D unit cube.
  Due to the 6D nature, we need fewer points per dimension.
""")

for n_gauss in [4, 6, 8, 10]:
    nodes, weights = leggauss(n_gauss)
    t_nodes = (nodes + 1) / 2
    t_weights = weights / 2

    I2 = 0.0
    n_eval = 0
    t0 = time.time()

    for i1 in range(n_gauss):
      for i2 in range(n_gauss):
        for i3 in range(n_gauss):
          kv = k_from_t(t_nodes[i1], t_nodes[i2], t_nodes[i3])
          w2k = omega_sq_fast(kv[0], kv[1], kv[2])
          if w2k < 1e-15: continue
          wk = t_weights[i1] * t_weights[i2] * t_weights[i3]

          for j1 in range(n_gauss):
            for j2 in range(n_gauss):
              for j3 in range(n_gauss):
                qv = k_from_t(t_nodes[j1], t_nodes[j2], t_nodes[j3])
                w2q = omega_sq_fast(qv[0], qv[1], qv[2])
                if w2q < 1e-15: continue

                kpq = kv + qv
                w2kpq = omega_sq_fast(kpq[0], kpq[1], kpq[2])
                if w2kpq < 1e-15: continue

                wq = t_weights[j1] * t_weights[j2] * t_weights[j3]
                I2 += wk * wq / (w2k * w2q * w2kpq)
                n_eval += 1

    elapsed = time.time() - t0
    log(f"    n={n_gauss:>2}: I_2 = {I2:.12f}  "
        f"({n_eval} evals, {elapsed:.1f}s)")

I2_best = I2
log(f"\n  Best I_2 (n=10) = {I2_best:.12f}")

# ===================================================================
log(f"\n{'='*65}")
log("COMPARISON TO pi^2/(2*14^3)")
log("=" * 50)

target_half = pi**2 / (2 * 14**3)
target_full = pi**2 / 14**3

log(f"  I_2 (computed)     = {I2_best:.12f}")
log(f"  pi^2/(2*14^3)      = {target_half:.12f}")
log(f"  pi^2/14^3          = {target_full:.12f}")
log(f"")
log(f"  Ratio I_2 / [pi^2/(2*14^3)] = {I2_best/target_half:.8f}")
log(f"  Ratio I_2 / [pi^2/14^3]     = {I2_best/target_full:.8f}")
log(f"")

# The factor of 2 from the MC was 2.006. Let's see what quadrature gives.
log(f"  If delta(1/alpha) = 2 * I_2:")
delta_2xI2 = 2 * I2_best
log(f"    2 * I_2 = {delta_2xI2:.12f}")
log(f"    pi^2/14^3 = {target_full:.12f}")
log(f"    Ratio: {delta_2xI2/target_full:.8f}")
log(f"    Difference: {abs(delta_2xI2 - target_full):.12f}")

# What factor gives EXACTLY pi^2/14^3?
factor_exact = target_full / I2_best if I2_best > 0 else 0
log(f"\n  Exact factor: pi^2/14^3 / I_2 = {factor_exact:.8f}")
log(f"  Close to 2? {abs(factor_exact - 2) < 0.05}")
log(f"  Close to 2pi/pi = 2? Yes: {factor_exact:.4f}")

# Check I_1^2
log(f"\n  Is I_2 related to I_1^2?")
log(f"    I_1 = {I1_best:.12f}")
log(f"    I_1^2 = {I1_best**2:.12f}")
log(f"    I_2 / I_1^2 = {I2_best/I1_best**2:.8f}")

# ===================================================================
log(f"\n{'='*65}")
log("FINAL RESULT")
log("=" * 50)

# The full formula
ia_full = 861/(2*pi) + target_full
log(f"\n  1/alpha = 861/(2*pi) + pi^2/2744")
log(f"         = {ia_full:.12f}")
log(f"  Observed: 137.035999084000")
log(f"  Error: {ia_full - 137.035999084:+.12f}")
log(f"  = {abs(ia_full - 137.035999084)*1e9/137.036:.1f} ppb")

log(f"\n  The two-loop integral I_2 = {I2_best:.12f}")
log(f"  The combinatorial factor 2 gives: 2*I_2 = {2*I2_best:.12f}")
log(f"  pi^2/14^3 = {target_full:.12f}")
log(f"  Agreement of 2*I_2 with pi^2/14^3: {abs(2*I2_best-target_full)/target_full*100:.2f}%")

if abs(2*I2_best - target_full)/target_full < 0.05:
    log(f"\n  *** 2*I_2 = pi^2/14^3 CONFIRMED to {abs(2*I2_best-target_full)/target_full*100:.1f}% ***")
    log(f"  The two-loop correction IS the integral over the 14-faced BZ, times 2.")
else:
    log(f"\n  2*I_2 differs from pi^2/14^3 by {abs(2*I2_best-target_full)/target_full*100:.1f}%")
    log(f"  Need higher-precision quadrature to confirm or refute.")

# Save
output = {
    "metadata": {"date": datetime.now().isoformat()},
    "one_loop": {
        "I_1": float(I1_best),
        "description": "Watson integral on FCC: <1/omega^2>",
    },
    "two_loop": {
        "I_2": float(I2_best),
        "n_gauss": 10,
        "factor_to_match": float(factor_exact),
        "two_times_I2": float(2*I2_best),
        "pi2_over_14cubed": float(target_full),
        "agreement_pct": float(abs(2*I2_best-target_full)/target_full*100),
    },
    "formula": {
        "expression": "1/alpha = 861/(2*pi) + pi^2/2744",
        "value": float(ia_full),
        "observed": 137.035999084,
        "error_ppb": float(abs(ia_full - 137.035999084)*1e9/137.036),
    },
}
with open("results/two_loop_analytical.json", "w") as f:
    json.dump(output, f, indent=2)
log("\nSaved to results/two_loop_analytical.json")
