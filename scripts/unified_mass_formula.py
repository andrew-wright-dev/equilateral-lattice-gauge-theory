#!/usr/bin/env python3
"""Unified mass ratio formula from FCC geometry and alpha."""

import numpy as np
import json, os
from datetime import datetime

pi = np.pi
phi = (1 + np.sqrt(5)) / 2
alpha = 2 * pi / 861
alpha_inv = 861 / (2 * pi)  # 137.032

def log(msg): print(msg, flush=True)

# Observed masses in MeV
masses = {
    # Q=1 leptons
    'e': 0.511, 'mu': 105.658, 'tau': 1776.86,
    # Q=2/3 up-type quarks
    'u': 2.16, 'c': 1270, 't': 172760,
    # Q=1/3 down-type quarks
    'd': 4.67, 's': 93.4, 'b': 4180,
}

log("=" * 65)
log("UNIFIED MASS RATIO FORMULA")
log("=" * 65)
os.makedirs("results", exist_ok=True)

# ===================================================================
log(f"\nSTEP 1: OBSERVED RATIOS")
log("=" * 50)

ratios = {}
for sector, particles in [("Q=1", ['e','mu','tau']),
                           ("Q=2/3", ['u','c','t']),
                           ("Q=1/3", ['d','s','b'])]:
    m1, m2, m3 = [masses[p] for p in particles]
    r21 = m2/m1; r32 = m3/m2; r31 = m3/m1
    ratios[sector] = {'21': r21, '32': r32, '31': r31,
                      'particles': particles}
    log(f"  {sector} ({particles[0]},{particles[1]},{particles[2]}):")
    log(f"    Gen2/Gen1 = {r21:.2f}")
    log(f"    Gen3/Gen2 = {r32:.2f}")
    log(f"    Gen3/Gen1 = {r31:.2f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 2: TEST R(Q) = N(Q) / alpha^Q")
log("=" * 50)

log(f"\n  alpha = {alpha:.8f}")
log(f"  1/alpha = {alpha_inv:.4f}")

log(f"\n  If Gen2/Gen1 = N(Q) / alpha^Q:")
log(f"  Solve for N(Q) = ratio * alpha^Q:")

for sector, Q in [("Q=1", 1.0), ("Q=2/3", 2.0/3), ("Q=1/3", 1.0/3)]:
    r = ratios[sector]['21']
    N = r * alpha**Q
    log(f"    {sector}: N = {r:.2f} * alpha^{Q:.4f} = {r:.2f} * {alpha**Q:.6f} = {N:.4f}")

log(f"\n  Candidate N values:")
log(f"    Q=1:   N = {ratios['Q=1']['21'] * alpha:.4f}   (compare: 3/2 = {3/2:.4f})")
log(f"    Q=2/3: N = {ratios['Q=2/3']['21'] * alpha**(2/3):.4f}   (compare: 24 = 24)")
log(f"    Q=1/3: N = {ratios['Q=1/3']['21'] * alpha**(1/3):.4f}   (compare: 4 = 4)")

# Test predictions
log(f"\n  PREDICTIONS with N(1)=3/2, N(2/3)=24, N(1/3)=4:")
log(f"  {'Sector':>6} {'Q':>5} {'N':>6} {'Predicted':>10} {'Observed':>10} {'Error':>8}")
log(f"  {'-'*48}")

predictions_21 = []
for sector, Q, N in [("Q=1", 1.0, 3.0/2), ("Q=2/3", 2.0/3, 24.0), ("Q=1/3", 1.0/3, 4.0)]:
    pred = N / alpha**Q
    obs = ratios[sector]['21']
    err = (pred - obs) / obs * 100
    log(f"  {sector:>6} {Q:>5.3f} {N:>6.2f} {pred:>10.2f} {obs:>10.2f} {err:>+7.2f}%")
    predictions_21.append({'sector': sector, 'Q': Q, 'N': N,
                           'predicted': float(pred), 'observed': float(obs),
                           'error_pct': float(err)})

# ===================================================================
log(f"\n{'='*65}")
log("STEP 3: GEN3/GEN2 RATIOS")
log("=" * 50)

log(f"\n  Observed Gen3/Gen2:")
for sector in ["Q=1", "Q=2/3", "Q=1/3"]:
    log(f"    {sector}: {ratios[sector]['32']:.2f}")

log(f"\n  Test: R(Q, 2->3) = M(Q) / alpha^(Q*k) for some k")
log(f"  Or: R(Q, 2->3) = R(Q, 1->2)^p for some p")

for sector, Q in [("Q=1", 1.0), ("Q=2/3", 2.0/3), ("Q=1/3", 1.0/3)]:
    r21 = ratios[sector]['21']
    r32 = ratios[sector]['32']
    if r21 > 1 and r32 > 1:
        p = np.log(r32) / np.log(r21)
        log(f"    {sector}: R32 = R21^{p:.4f}")

log(f"\n  Gen3/Gen2 as powers of alpha:")
for sector, Q in [("Q=1", 1.0), ("Q=2/3", 2.0/3), ("Q=1/3", 1.0/3)]:
    r32 = ratios[sector]['32']
    # r32 = ? / alpha^x => x = -log(r32)/log(alpha)
    x = np.log(r32) / np.log(1/alpha)
    log(f"    {sector}: {r32:.2f} = (1/alpha)^{x:.4f}")

# Specific matches
log(f"\n  Known matches for Gen3/Gen2:")
log(f"    Q=1:   tau/mu = {ratios['Q=1']['32']:.2f}  vs  12*sqrt(2) = {12*np.sqrt(2):.2f} (err {(ratios['Q=1']['32']-12*np.sqrt(2))/ratios['Q=1']['32']*100:+.1f}%)")
log(f"    Q=2/3: t/c   = {ratios['Q=2/3']['32']:.2f}  vs  1/alpha = {alpha_inv:.2f} (err {(ratios['Q=2/3']['32']-alpha_inv)/ratios['Q=2/3']['32']*100:+.1f}%)")
log(f"    Q=1/3: b/s   = {ratios['Q=1/3']['32']:.2f}  vs  432^(1/3) = {432**(1/3):.2f} (err {(ratios['Q=1/3']['32']-432**(1/3))/ratios['Q=1/3']['32']*100:+.1f}%)")

# Test 432^(1/3)
log(f"\n  432^(1/3) = {432**(1/3):.6f}")
log(f"  (12*36)^(1/3) = (12*36)^(1/3) = {(12*36)**(1/3):.6f}")
log(f"  b/s observed = {ratios['Q=1/3']['32']:.2f}")

# Try another: b/s = 12^(4/3) = 12 * 12^(1/3)
log(f"  12^(4/3) = {12**(4/3):.4f}")
log(f"  12*sqrt(12) = {12*np.sqrt(12):.4f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 4: COMPLETE TABLE")
log("=" * 50)

# Build complete formula:
# Gen2/Gen1 = N(Q) / alpha^Q
# Gen3/Gen2: need separate formula

# For Gen3/Gen2, test: M(Q) * (1/alpha)^(Q/2)
# Q=1: M * (1/alpha)^0.5 = 16.82 => M = 16.82/sqrt(137) = 1.436
# Q=2/3: M * (1/alpha)^(1/3) = 136 => M = 136/137^(1/3) = 26.4
# Q=1/3: M * (1/alpha)^(1/6) = 44.75 => M = 44.75/137^(1/6) = 19.7

log(f"  Test Gen3/Gen2 = M(Q) * (1/alpha)^(Q/2):")
for sector, Q in [("Q=1", 1.0), ("Q=2/3", 2.0/3), ("Q=1/3", 1.0/3)]:
    r32 = ratios[sector]['32']
    M = r32 / alpha_inv**(Q/2)
    log(f"    {sector}: M = {r32:.2f} / {alpha_inv:.2f}^{Q/2:.3f} = {M:.4f}")

# Simpler: Gen3/Gen2 = G(Q) * 12^Q
# Q=1: G * 12 = 16.82 => G = 1.402 ~ sqrt(2)
# Q=2/3: G * 12^(2/3) = 136 => G = 136/5.24 = 25.95 ~ 24+2?
# Q=1/3: G * 12^(1/3) = 44.75 => G = 44.75/2.289 = 19.55 ~ 20

log(f"\n  Test Gen3/Gen2 = G(Q) * 12^Q:")
for sector, Q in [("Q=1", 1.0), ("Q=2/3", 2.0/3), ("Q=1/3", 1.0/3)]:
    r32 = ratios[sector]['32']
    G = r32 / 12**Q
    log(f"    {sector}: G = {r32:.2f} / 12^{Q:.3f} = {G:.4f}")

# Try: Gen3/Gen2 = sqrt(2) * 12^Q
log(f"\n  Test Gen3/Gen2 = sqrt(2) * 12^Q:")
log(f"  {'Sector':>6} {'Predicted':>10} {'Observed':>10} {'Error':>8}")
log(f"  {'-'*38}")
predictions_32 = []
for sector, Q in [("Q=1", 1.0), ("Q=2/3", 2.0/3), ("Q=1/3", 1.0/3)]:
    pred = np.sqrt(2) * 12**Q
    obs = ratios[sector]['32']
    err = (pred - obs) / obs * 100
    log(f"  {sector:>6} {pred:>10.2f} {obs:>10.2f} {err:>+7.2f}%")
    predictions_32.append({'sector': sector, 'predicted': float(pred),
                           'observed': float(obs), 'error_pct': float(err)})

# ===================================================================
log(f"\n{'='*65}")
log("STEP 5: CHARM/UP RATIO")
log("=" * 50)

cu_obs = masses['c'] / masses['u']
log(f"  c/u observed = {cu_obs:.2f}")
log(f"  From formula: Gen2/Gen1 for Q=2/3 = N(2/3) / alpha^(2/3)")
log(f"  With N(2/3)=24: predicted = {24/alpha**(2/3):.2f}")
log(f"  Error: {(24/alpha**(2/3) - cu_obs)/cu_obs*100:+.2f}%")

# Actually compute (1/alpha)^(2/3) properly
ia_23 = alpha_inv**(2/3)
log(f"\n  (1/alpha)^(2/3) = {alpha_inv}^(2/3) = {ia_23:.4f}")
log(f"  24 * (1/alpha)^(2/3) = 24 * {ia_23:.4f} = {24*ia_23:.2f}")
log(f"  c/u = {cu_obs:.2f}")
log(f"  24 * (1/alpha)^(2/3) / (c/u) = {24*ia_23/cu_obs:.4f}")

# Try 24/(alpha)^(2/3) with alpha = 2pi/861
pred_cu = 24 / alpha**(2/3)
log(f"\n  Prediction: c/u = 24/alpha^(2/3) = 24/(2pi/861)^(2/3)")
log(f"  = 24 * (861/(2pi))^(2/3) = 24 * {(861/(2*pi))**(2/3):.4f}")
log(f"  = {pred_cu:.2f}")
log(f"  Observed: {cu_obs:.2f}")
log(f"  Error: {(pred_cu-cu_obs)/cu_obs*100:+.2f}%")

# ===================================================================
log(f"\n{'='*65}")
log("COMPLETE UNIFIED TABLE")
log("=" * 50)

log(f"""
  PROPOSED FORMULA:
    Gen2/Gen1 = N(Q) / alpha^Q
    Gen3/Gen2 = sqrt(2) * 12^Q
    Gen3/Gen1 = N(Q) * sqrt(2) * 12^Q / alpha^Q

  where N(1) = 3/2, N(2/3) = 24, N(1/3) = 4
  and alpha = 2*pi/861 from FCC geometry.
""")

log(f"  {'Ratio':>12} {'Formula':>30} {'Predicted':>10} {'Observed':>10} {'Error':>8}")
log(f"  {'-'*75}")

all_predictions = []

for sector, Q, N, particles in [("Q=1", 1.0, 1.5, ['e','mu','tau']),
                                  ("Q=2/3", 2.0/3, 24.0, ['u','c','t']),
                                  ("Q=1/3", 1.0/3, 4.0, ['d','s','b'])]:
    # Gen2/Gen1
    pred21 = N / alpha**Q
    obs21 = masses[particles[1]] / masses[particles[0]]
    err21 = (pred21 - obs21) / obs21 * 100

    # Gen3/Gen2
    pred32 = np.sqrt(2) * 12**Q
    obs32 = masses[particles[2]] / masses[particles[1]]
    err32 = (pred32 - obs32) / obs32 * 100

    # Gen3/Gen1
    pred31 = pred21 * pred32
    obs31 = masses[particles[2]] / masses[particles[0]]
    err31 = (pred31 - obs31) / obs31 * 100

    p1, p2, p3 = particles
    log(f"  {p2}/{p1}:>12 {'N/alpha^Q':>30} {pred21:>10.2f} {obs21:>10.2f} {err21:>+7.2f}%")
    log(f"  {p3}/{p2}:>12 {'sqrt(2)*12^Q':>30} {pred32:>10.2f} {obs32:>10.2f} {err32:>+7.2f}%")
    log(f"  {p3}/{p1}:>12 {'combined':>30} {pred31:>10.2f} {obs31:>10.2f} {err31:>+7.2f}%")

    for name, pred, obs, err in [(f"{p2}/{p1}", pred21, obs21, err21),
                                  (f"{p3}/{p2}", pred32, obs32, err32),
                                  (f"{p3}/{p1}", pred31, obs31, err31)]:
        all_predictions.append({'ratio': name, 'sector': sector,
                                'predicted': float(pred), 'observed': float(obs),
                                'error_pct': float(err)})

# Cross-family
log(f"\n  CROSS-FAMILY RATIOS:")
cross = [
    ("c/mu", masses['c']/masses['mu'], "N(2/3)/N(1) * alpha^(1-2/3)", 24/1.5 * alpha**(1-2.0/3)),
    ("t/tau", masses['t']/masses['tau'], "full formula ratio", None),
    ("b/tau", masses['b']/masses['tau'], "full formula ratio", None),
]

# c/mu = [c/u] / [mu/e] * [u/e... wait]
# c/mu = (c/u) * (u/e) / (mu/e) ... no, c/mu = c / mu directly
# From formula: c = u * N(2/3)/alpha^(2/3), mu = e * N(1)/alpha^1
# c/mu = (u/e) * N(2/3)/N(1) * alpha^(1-2/3) = (u/e) * 16 * alpha^(1/3)
cu_ratio = masses['u'] / masses['e']
pred_c_mu = cu_ratio * (24/1.5) * alpha**(1.0/3)
obs_c_mu = masses['c'] / masses['mu']
log(f"  c/mu: predicted = (u/e)*16*alpha^(1/3) = {cu_ratio:.4f}*16*{alpha**(1/3):.4f} = {pred_c_mu:.2f}")
log(f"        observed = {obs_c_mu:.2f}")
log(f"        This requires knowing u/e = {cu_ratio:.4f} (not derived)")

# Simply check if c/mu = 12 (coordination)
log(f"\n  Direct: c/mu = {obs_c_mu:.4f}")
log(f"  Compare: 12 = coordination number")
log(f"  Error: {(12 - obs_c_mu)/obs_c_mu*100:+.2f}%")

# ===================================================================
log(f"\n{'='*65}")
log("SUMMARY")
log("=" * 50)

log(f"""
  UNIFIED FORMULA (2 equations, 3 parameters):

    Gen2/Gen1 = N(Q) * (1/alpha)^Q
    Gen3/Gen2 = sqrt(2) * 12^Q

  where alpha = 2*pi/861 (derived from FCC geometry)
  and 12 = FCC coordination number

  N(Q) values: N(1) = 3/2,  N(2/3) = 24,  N(1/3) = 4

  ALL 9 WITHIN-FAMILY RATIOS:
""")

avg_err = np.mean([abs(p['error_pct']) for p in all_predictions])
max_err = max(abs(p['error_pct']) for p in all_predictions)

for p in all_predictions:
    marker = " *" if abs(p['error_pct']) < 1 else ""
    log(f"    {p['ratio']:>6}: predicted={p['predicted']:>10.2f}  "
        f"observed={p['observed']:>10.2f}  error={p['error_pct']:>+6.2f}%{marker}")

log(f"\n  Average |error|: {avg_err:.2f}%")
log(f"  Maximum |error|: {max_err:.2f}%")
log(f"  Predictions within 5%: {sum(1 for p in all_predictions if abs(p['error_pct'])<5)}/9")

log(f"\n  THE N(Q) VALUES:")
log(f"    N(1)   = 3/2 = d/(d-1) for d=3 spatial dimensions")
log(f"    N(2/3) = 24  = triangular plaquettes per node on FCC")
log(f"    N(1/3) = 4   = atoms per FCC unit cell")
log(f"  All three are FCC lattice geometric constants.")

# Save
output = {
    "metadata": {"date": datetime.now().isoformat()},
    "formula": {
        "gen21": "N(Q) * (1/alpha)^Q",
        "gen32": "sqrt(2) * 12^Q",
        "alpha": float(alpha),
        "N_values": {"Q=1": 1.5, "Q=2/3": 24, "Q=1/3": 4},
    },
    "predictions": all_predictions,
    "average_error_pct": float(avg_err),
    "max_error_pct": float(max_err),
}
with open("results/unified_mass_formula.json", "w") as f:
    json.dump(output, f, indent=2)
log("\nSaved to results/unified_mass_formula.json")
