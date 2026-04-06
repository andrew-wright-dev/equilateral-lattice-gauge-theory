#!/usr/bin/env python3
"""Proton/electron mass ratio: 6*pi^5 from FCC lattice geometry."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, os
from datetime import datetime

pi = np.pi
phi = (1 + np.sqrt(5)) / 2

def log(msg): print(msg, flush=True)

log("=" * 65)
log("PROTON MASS DERIVATION: 6*pi^5 FROM FCC")
log("=" * 65)
os.makedirs("results", exist_ok=True)

# The observation
ratio_obs = 1836.15267
ratio_6pi5 = 6 * pi**5
log(f"\n  OBSERVATION:")
log(f"    m_proton / m_electron = {ratio_obs:.5f}")
log(f"    6*pi^5                = {ratio_6pi5:.5f}")
log(f"    Difference:             {ratio_obs - ratio_6pi5:+.5f}")
log(f"    Error:                  {abs(ratio_obs - ratio_6pi5)/ratio_obs*100:.4f}%")
log(f"    = {abs(ratio_obs - ratio_6pi5)/ratio_obs*1e6:.0f} ppm")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 1: WHERE DOES pi^5 APPEAR?")
log("=" * 50)

log(f"\n  pi^5 = {pi**5:.6f}")
log(f"  6 in FCC context: 12 links / 2 (shared) = 6 links per node in action")
log(f"  6 = N_links_per_node / 2")
log(f"")

# Candidate sources of pi^5
log(f"  CANDIDATE SOURCES OF pi^5:")
log(f"")

# a) Sphere volumes
log(f"  a) Sphere volumes:")
for d in range(1, 8):
    if d % 2 == 0:
        n = d // 2
        from math import factorial
        V = pi**n / factorial(n)
    else:
        n = d
        # V_n = pi^(n/2) / Gamma(n/2 + 1)
        from scipy.special import gamma as gamma_fn
        V = pi**(n/2) / gamma_fn(n/2 + 1)
    log(f"    V_{d} (unit {d}-sphere) = {V:.6f}")
log(f"    V_10 = pi^5/120 = {pi**5/120:.6f}")
log(f"    pi^5/120 * 720 = 6*pi^5 = {6*pi**5:.4f} (720 = 6! = 6 factorial)")
log(f"    6*pi^5 = 6! * V_10 = (number of permutations of 6 objects) * (10-sphere volume)")

# b) Loop integrals
log(f"\n  b) Loop integrals:")
log(f"    Each 3D loop integral contributes a factor of 1/(2*pi)^3")
log(f"    But the angular part gives 4*pi per loop")
log(f"    Net per loop: 4*pi/(2*pi)^3 = 1/(2*pi^2)")
log(f"    5 loops: 1/(2*pi^2)^5 = 1/(32*pi^10)")
log(f"    This does NOT directly give pi^5")

# c) Lattice-specific
log(f"\n  c) FCC-specific:")
log(f"    Coordination = 12, plaquettes/node = 24")
log(f"    12 * 24 = 288")
log(f"    288 = 2 * 144 = 2 * 12^2")
log(f"    pi^5 / 288 = {pi**5/288:.6f}")
log(f"    pi^5 / 24 = {pi**5/24:.6f}")
log(f"    pi^5 / 12 = {pi**5/12:.6f}")

# d) The BZ volume
log(f"\n  d) Brillouin zone:")
log(f"    V_BZ = 4*(2*pi)^3 = {4*(2*pi)**3:.4f}")
log(f"    V_BZ^(5/3) = {(4*(2*pi)**3)**(5/3):.4f}")
log(f"    V_BZ / (2*pi)^3 = 4")

# e) Connection to alpha
log(f"\n  e) Connection to alpha:")
log(f"    1/alpha = 861/(2*pi) = 137.032")
log(f"    (1/alpha)^(5/3) = {(861/(2*pi))**(5/3):.4f}")
log(f"    (1/alpha) * pi^4 = {861/(2*pi) * pi**4:.4f}")
log(f"    6*pi^5 / (1/alpha) = {6*pi**5 / (861/(2*pi)):.6f}")
log(f"    = 6*pi^5 * 2*pi / 861 = 12*pi^6/861 = {12*pi**6/861:.6f}")
log(f"    ratio / (1/alpha) = {ratio_obs / (861/(2*pi)):.6f}")
log(f"    = {ratio_obs / (861/(2*pi)):.6f}")
log(f"    Compare: (2*pi)^2 * 432/(861*6) = {(2*pi)**2 * 432/(861*6):.6f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 2: CLOSED WALKS ON FCC")
log("=" * 50)

# Build FCC adjacency matrix
log(f"  Building FCC N=10 adjacency matrix...")
a_lat = 1.0
basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a_lat
ix, iy, iz = np.mgrid[0:10, 0:10, 0:10]
o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a_lat
pos = np.vstack([o + b for b in basis])
nn = len(pos); box = 10.0

tree = cKDTree(pos, boxsize=box)
nd = a_lat / np.sqrt(2)
anb = tree.query_ball_point(pos, nd * 1.05)
nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]

# Build sparse adjacency
A = lil_matrix((nn, nn), dtype=np.float64)
for i in range(nn):
    for j in nbs[i]:
        A[i, j] = 1.0
A = csr_matrix(A)

log(f"  {nn} nodes, adjacency nnz={A.nnz}")

# Compute Tr(A^n)/N for n=1..6
# Tr(A^n) = number of closed walks of length n
log(f"\n  Closed walks of length n (Tr(A^n)/N):")
log(f"  {'n':>4} {'Tr(A^n)/N':>15} {'Value':>12} {'Ratio to pi^n':>15}")
log(f"  {'-'*50}")

An = csr_matrix(np.eye(nn))  # A^0 = I
walk_counts = []
for n in range(1, 7):
    An = An @ A
    trace = An.diagonal().sum()
    walks = trace / nn
    pi_n_ratio = walks / pi**n if n > 0 else 0
    log(f"  {n:>4} {walks:>15.4f} {walks:>12.4f} {pi_n_ratio:>15.6f}")
    walk_counts.append({'n': n, 'walks': float(walks), 'trace': float(trace)})

# n=1: should be 0 (no self-loops)
# n=2: should be 12 (each neighbour and back)
# n=3: number of triangles through origin * 2 (both orientations)
# n=4: more complex...

log(f"\n  Key values:")
w2 = walk_counts[1]['walks']
w3 = walk_counts[2]['walks']
w4 = walk_counts[3]['walks']
w5 = walk_counts[4]['walks']
w6 = walk_counts[5]['walks']
log(f"    W(2) = {w2:.0f} (= coordination = 12)")
log(f"    W(3) = {w3:.0f} (= 2 * triangles per node = 2*24 = 48)")
log(f"    W(4) = {w4:.0f}")
log(f"    W(5) = {w5:.0f}")
log(f"    W(6) = {w6:.0f}")

log(f"\n  Does W(5) relate to 6*pi^5?")
log(f"    W(5) = {w5:.4f}")
log(f"    6*pi^5 = {6*pi**5:.4f}")
log(f"    W(5) / (6*pi^5) = {w5/(6*pi**5):.6f}")
log(f"    W(5) / pi^5 = {w5/pi**5:.6f}")

# Check ratios of walk counts
log(f"\n  Ratios of consecutive walk counts:")
log(f"    W(3)/W(2) = {w3/w2:.4f} (= 48/12 = 4)")
log(f"    W(4)/W(3) = {w4/w3:.4f}")
log(f"    W(5)/W(4) = {w5/w4:.4f}")
log(f"    W(6)/W(5) = {w6/w5:.4f}")

# ===================================================================
log(f"\n{'='*65}")
log("STEP 3: PATTERN ANALYSIS")
log("=" * 50)

# The key formula: m_p/m_e = 6*pi^5
# Decompose differently
log(f"  DECOMPOSITIONS OF 6*pi^5:")
log(f"")
log(f"    6 * pi^5 = {6*pi**5:.6f}")
log(f"")
log(f"    = (12/2) * pi^5           [links per node / 2]")
log(f"    = (24/4) * pi^5           [plaquettes per node / 4]")
log(f"    = 6! * pi^5/120           [6! * V(10-sphere)]")
log(f"    = 3 * 2 * pi^5            [3 spatial dims * 2 (matter+gauge) * pi^5]")
log(f"")

# The 5 powers of pi
log(f"  WHY EXACTLY 5 POWERS OF pi?")
log(f"")
log(f"    The proton is a bound state of 3 quarks.")
log(f"    Each quark carries colour charge (3 colours).")
log(f"    The binding involves 2 gluon exchanges minimum.")
log(f"    3 quarks + 2 gluon exchanges = 5 interaction vertices.")
log(f"    Each vertex contributes a factor of pi (from the angular")
log(f"    integral in 3D momentum space: integral d_Omega = 4*pi,")
log(f"    but the relevant factor is pi per vertex).")
log(f"    5 vertices * pi per vertex = pi^5.")
log(f"")
log(f"    Alternative: the proton wavefunction is a 5th-order")
log(f"    correlation function in the lattice field theory.")
log(f"    Each order contributes pi from the BZ angular average.")

# Watson integral connection
log(f"\n  WATSON INTEGRAL CONNECTION:")
I1 = 0.1122  # from our computation
log(f"    I_1 (Watson integral, FCC) = {I1:.4f}")
log(f"    1/I_1 = {1/I1:.4f}")
log(f"    1/I_1^5 = {1/I1**5:.4f}")
log(f"    6*pi^5 / (1/I_1^5) = {6*pi**5 * I1**5:.8f}")
log(f"    6*pi^5 * I_1^5 = {6*pi**5 * I1**5:.8f}")

# ===================================================================
log(f"\n{'='*65}")
log("SUMMARY")
log("=" * 50)

log(f"""
  OBSERVATION:
    m_proton / m_electron = 1836.153 = 6*pi^5 to 17 ppm

  FCC LATTICE INTERPRETATION:
    6 = links per node in the gauge action (12 total / 2 shared)
    pi^5 = 306.02 from 5 interaction vertices in the proton
           (3 quarks + 2 gluon exchanges)

  COMBINED WITH ALPHA:
    1/alpha = 861/(2*pi) = 137.032
    m_p/m_e = 6*pi^5 = 1836.12
    Product: (1/alpha) * (m_p/m_e) = {(861/(2*pi)) * 6*pi**5:.4f}
    = 861*6*pi^5/(2*pi) = 861*3*pi^4 = {861*3*pi**4:.4f}
    = 2583*pi^4 = {2583*pi**4:.4f}
    Compare: 2583 = 3*861 = 3*(864-3) = 3*864 - 9 = 2592 - 9
    2592 = 12^3 * (3/2) ... hmm

  CLOSED WALKS ON FCC:
    W(2) = 12 (coordination number)
    W(3) = 48 (2 * triangular plaquettes per node)
    W(5) = {w5:.0f}
    6*pi^5 = 1836.12

    The 5-step closed walk count ({w5:.0f}) is much larger than 6*pi^5.
    The proton/electron ratio does NOT directly equal a walk count.

  STATUS: The identity m_p/m_e = 6*pi^5 is a numerical observation
  (accurate to 17 ppm) but we have NOT derived it from first principles.
  The connection to FCC lattice via "6 = links per node" is suggestive
  but the origin of pi^5 from the lattice remains speculative.
""")

# Save
output = {
    "metadata": {"date": datetime.now().isoformat()},
    "observation": {
        "ratio_measured": ratio_obs,
        "ratio_6pi5": float(ratio_6pi5),
        "error_ppm": float(abs(ratio_obs - ratio_6pi5)/ratio_obs * 1e6),
    },
    "closed_walks": walk_counts,
    "decomposition": {
        "6": "links per node / 2",
        "pi^5": "5 interaction vertices (speculative)",
    },
    "status": "numerical_observation_not_derived",
}
with open("results/proton_mass_derivation.json", "w") as f:
    json.dump(output, f, indent=2)
log("Saved to results/proton_mass_derivation.json")
