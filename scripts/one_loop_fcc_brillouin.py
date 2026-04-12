#!/usr/bin/env python3
"""
One-loop vacuum polarisation on FCC Brillouin zone
===================================================
Computes the one-loop correction to the photon propagator (vacuum polarisation)
for scalar QED on the FCC lattice, using numerical integration over the
BCC Brillouin zone (reciprocal of FCC).

Goal: Check whether the one-loop integral gives delta(1/alpha) = -3/(2pi) ~ -0.4775,
which would correct tree-level 1/alpha = 432/pi ~ 137.51
to the target 861/(2pi) ~ 137.032.

Methodology:
  - FCC Bravais lattice (primitive cell, 1 atom/cell), 12 nearest neighbours
  - Dispersion: omega^2(k) = sum_d (1 - cos(k.d))
  - Free propagator: G(k) = 1/omega^2(k)
  - BZ sampling: k = t1*b1 + t2*b2 + t3*b3 with t_i in [0,1)
  - Scalar QED vertex: V_mu(k) = sin(k.d_mu), seagull S_mu(k) = cos(k.d_mu)
  - Self-energy: Pi_mu(q) = (1/N) sum_k [V_mu(k+q) V_mu(k) G(k) G(k+q) - S_mu(k) G(k)]

Assumptions documented:
  - Single-band (primitive cell) description of FCC
  - Vertex factors from expanding covariant Laplacian to O(A^2)
  - Sum over all 12 link directions (6 pairs of +/- d)
  - Zero mode excluded from BZ sum; integral is IR convergent in 3D
"""

import numpy as np
import json
import os
import time
from datetime import datetime


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# FCC LATTICE CONSTANTS
# =====================================================================

# 12 nearest-neighbour vectors (conventional lattice constant a = 1)
NN_VECS = np.array([
    [ 1,  1,  0], [ 1, -1,  0], [-1,  1,  0], [-1, -1,  0],
    [ 1,  0,  1], [ 1,  0, -1], [-1,  0,  1], [-1,  0, -1],
    [ 0,  1,  1], [ 0,  1, -1], [ 0, -1,  1], [ 0, -1, -1],
], dtype=np.float64) / 2.0

# 6 independent forward directions (one from each +/- pair)
NN_FWD = NN_VECS[:6]  # first 6 are the "positive" representatives

# FCC primitive lattice vectors
A1 = np.array([0, 1, 1], dtype=np.float64) / 2.0
A2 = np.array([1, 0, 1], dtype=np.float64) / 2.0
A3 = np.array([1, 1, 0], dtype=np.float64) / 2.0

# Reciprocal lattice vectors (BCC)
VOL_PRIM = np.dot(A1, np.cross(A2, A3))   # 1/4
B1 = 2 * np.pi * np.cross(A2, A3) / VOL_PRIM   # 2pi(-1, 1, 1)
B2 = 2 * np.pi * np.cross(A3, A1) / VOL_PRIM   # 2pi( 1,-1, 1)
B3 = 2 * np.pi * np.cross(A1, A2) / VOL_PRIM   # 2pi( 1, 1,-1)

# Precompute b_i . d_mu   (3 x 12 matrix)
BD = np.zeros((3, 12))
for i, b in enumerate([B1, B2, B3]):
    for mu in range(12):
        BD[i, mu] = np.dot(b, NN_VECS[mu])

# Target values
TREE_LEVEL = 432.0 / np.pi                   # 137.5099...
TARGET     = 861.0 / (2.0 * np.pi)           # 137.0324...
DELTA_REQ  = TARGET - TREE_LEVEL              # -3/(2pi) = -0.47746...


# =====================================================================
# ENUMERATE FCC TRIANGULAR PLAQUETTES
# =====================================================================

def find_triangles():
    """
    Find all triangular plaquettes on FCC: triples (a, b, c) of NN vector
    indices such that d_a + d_b + d_c = 0 and all three are NN vectors.
    Returns list of sorted index triples (a < b < c).
    """
    nn_map = {}
    for mu in range(12):
        key = tuple(np.round(NN_VECS[mu] * 2).astype(int))
        nn_map[key] = mu

    tris = []
    for a in range(12):
        for b in range(a + 1, 12):
            dc = -(NN_VECS[a] + NN_VECS[b])
            key = tuple(np.round(dc * 2).astype(int))
            if key in nn_map:
                c = nn_map[key]
                if c > b:
                    tris.append((a, b, c))
    return tris

TRIANGLES = find_triangles()


# =====================================================================
# CORE COMPUTATION
# =====================================================================

def compute_on_grid(N_grid):
    """Full one-loop computation on an N^3 k-grid."""

    t_total = time.time()
    N_total = N_grid ** 3
    log(f"  Grid {N_grid}^3 = {N_total:,} k-points")

    # ── Build reduced-coordinate grid ──────────────────────────────
    t = np.arange(N_grid, dtype=np.float64) / N_grid
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    t1 = T1.ravel(); t2 = T2.ravel(); t3 = T3.ravel()
    del T1, T2, T3

    # Exclude zero mode
    nz = ~((t1 == 0) & (t2 == 0) & (t3 == 0))
    t1 = t1[nz]; t2 = t2[nz]; t3 = t3[nz]
    N_k = len(t1)

    # ── omega^2(k) ─────────────────────────────────────────────────
    log(f"  Computing omega^2(k) ...")
    t0 = time.time()
    w2 = np.zeros(N_k)
    kd_all = np.empty((12, N_k))          # cache k.d for all 12 dirs
    for mu in range(12):
        kd = t1 * BD[0, mu] + t2 * BD[1, mu] + t3 * BD[2, mu]
        kd_all[mu] = kd
        w2 += 1.0 - np.cos(kd)
    log(f"    omega^2 in [{w2.min():.6f}, {w2.max():.6f}]  ({time.time()-t0:.1f}s)")

    # ── Propagator ─────────────────────────────────────────────────
    G  = 1.0 / w2
    G2 = G * G

    # ── Watson integral I1 = (1/N) sum' 1/omega^2 ─────────────────
    I1 = np.sum(G) / N_total
    log(f"  Watson integral I1 = {I1:.12f}  (expected ~ 0.112)")

    # ── I2 = (1/N) sum' 1/omega^4 ─────────────────────────────────
    I2 = np.sum(G2) / N_total
    log(f"  I2 = (1/N) sum 1/omega^4 = {I2:.12f}")

    # ==============================================================
    # METHOD 1: Scalar QED vertex  V = sin(k.d), S = cos(k.d)
    # ==============================================================
    log(f"  [Method 1] Scalar QED vertex: V=sin(k.d), S=cos(k.d) ...")
    t0 = time.time()
    bub1 = 0.0; tad1 = 0.0
    per_dir = []
    for mu in range(12):
        kd = kd_all[mu]
        sk = np.sin(kd)
        ck = np.cos(kd)
        b = np.sum(sk * sk * G2) / N_total
        td = -np.sum(ck * G)    / N_total
        bub1 += b;  tad1 += td
        per_dir.append((b, td))
    Pi1 = bub1 + tad1
    log(f"    bubble  = {bub1:.12f}")
    log(f"    tadpole = {tad1:.12f}")
    log(f"    Pi(0)   = {Pi1:.12f}")
    # Tadpole check: should equal -12*I1 + (N_k/N_total)
    tad_check = -12.0 * I1 + N_k / N_total
    log(f"    tadpole check: computed={tad1:.12f} expected={tad_check:.12f} diff={abs(tad1-tad_check):.2e}")
    log(f"    ({time.time()-t0:.1f}s)")

    # ==============================================================
    # METHOD 2: |Dphi|^2 vertex  V = 2sin(k.d), S = cos(k.d)
    #   (factor-of-2 ambiguity from forward-link convention)
    # ==============================================================
    log(f"  [Method 2] |Dphi|^2 vertex: V=2sin(k.d), seagull same ...")
    bub2 = 4.0 * bub1       # (2sin)^2 = 4 sin^2
    tad2 = tad1              # same seagull
    Pi2 = bub2 + tad2
    log(f"    bubble  = {bub2:.12f}")
    log(f"    tadpole = {tad2:.12f}")
    log(f"    Pi(0)   = {Pi2:.12f}")

    # ==============================================================
    # METHOD 3: Lattice-momentum vertex  V = 2sin(k.d/2)
    #   (standard lattice derivative)
    # ==============================================================
    log(f"  [Method 3] Lattice-momentum vertex: V=2sin(k.d/2) ...")
    t0 = time.time()
    bub3 = 0.0
    for mu in range(12):
        v = 2.0 * np.sin(kd_all[mu] / 2.0)
        bub3 += np.sum(v * v * G2) / N_total
    tad3 = tad1          # same seagull
    Pi3 = bub3 + tad3
    log(f"    bubble  = {bub3:.12f}")
    log(f"    Pi(0)   = {Pi3:.12f}")
    # Note: sum_mu 4sin^2(kd/2) = 2*omega^2, so bubble = 2*I1
    log(f"    bubble check: should ~ 2*I1 = {2*I1:.12f}  diff = {abs(bub3-2*I1):.2e}")
    log(f"    ({time.time()-t0:.1f}s)")

    # ==============================================================
    # METHOD 4: Gauge (Wilson plaquette) vertex from triangles
    # ==============================================================
    log(f"  [Method 4] Gauge vertex from {len(TRIANGLES)} triangular plaquettes ...")
    t0 = time.time()
    # For each triangle (a,b,c), the plaquette flux vertex involves
    # cross-terms between link directions. Compute the off-diagonal
    # bubble contribution.
    pi_gauge_diag = bub1   # diagonal part is the same as method 1
    pi_gauge_cross = 0.0
    for a, b, c in TRIANGLES:
        sa = np.sin(kd_all[a]); sb = np.sin(kd_all[b]); sc = np.sin(kd_all[c])
        pi_gauge_cross += np.sum((sa*sb + sb*sc + sc*sa) * G2) / N_total
    Pi4 = pi_gauge_diag + 2.0 * pi_gauge_cross + tad1
    log(f"    diag    = {pi_gauge_diag:.12f}")
    log(f"    cross   = {pi_gauge_cross:.12f}")
    log(f"    Pi_gauge= {Pi4:.12f}")
    log(f"    ({time.time()-t0:.1f}s)")

    # ==============================================================
    # METHOD 5: Pure Cartesian projection
    # ==============================================================
    # Pi_ij(0) = sum_mu d_mu^i d_mu^j Pi_mu(0)
    # By cubic symmetry: Pi_ij = (Pi_total * |d|^2 / 3) delta_ij
    # Since |d|^2 = 1/2 for all NN vecs and sum d^i d^j = 2*delta_ij:
    #   Pi_Cart = Pi_total / 6   (per Cartesian component)
    Pi_cart1 = Pi1 / 6.0
    log(f"  Cartesian projection: Pi_Cart = Pi1/6 = {Pi_cart1:.12f}")

    # ==============================================================
    # FINITE-q: Compute Pi(q) for small q along b1
    # ==============================================================
    log(f"  Computing Pi(q) at finite q along b1 direction ...")
    t0 = time.time()
    q_results = []
    for n_eps in [1, 2, 4, 8]:
        eps = float(n_eps) / N_grid

        # omega^2(k+q)  where q = eps*b1
        w2q = np.zeros(N_k)
        kqd_arr = np.empty((12, N_k))
        for mu in range(12):
            kqd = (t1 + eps) * BD[0, mu] + t2 * BD[1, mu] + t3 * BD[2, mu]
            kqd_arr[mu] = kqd
            w2q += 1.0 - np.cos(kqd)

        # Exclude modes where k+q ~ 0 (IR divergence of shifted propagator)
        # These are the k-points where omega^2(k+q) < cutoff
        ir_cut = 1e-10
        safe = w2q > ir_cut
        n_unsafe = int(np.sum(~safe))
        if n_unsafe > 0:
            log(f"    eps={eps:.6f}: excluding {n_unsafe} IR-divergent shifted modes")
        Gq = np.where(safe, 1.0 / np.maximum(w2q, 1e-30), 0.0)

        # Method 1 at finite q
        bq = 0.0; tq = 0.0
        for mu in range(12):
            bq += np.sum(np.sin(kqd_arr[mu]) * np.sin(kd_all[mu]) * G * Gq) / N_total
            tq -= np.sum(np.cos(kd_all[mu]) * G) / N_total
        piq = bq + tq

        # lattice q^2 = omega^2 at the q point
        q2_lat = 0.0
        for mu in range(12):
            q2_lat += 1.0 - np.cos(eps * BD[0, mu])

        dPi = piq - Pi1
        q_results.append({
            'n_eps': n_eps, 'eps': eps,
            'q2_lat': float(q2_lat),
            'Pi_q': float(piq),
            'dPi': float(dPi),
            'dPi_over_q2': float(dPi / q2_lat) if q2_lat > 1e-30 else 0.0,
        })
        log(f"    eps={eps:.6f} q2_lat={q2_lat:.6f} Pi(q)={piq:.10f} "
            f"dPi={dPi:.10f} dPi/q2={dPi/q2_lat:.10f}" if q2_lat > 1e-30 else
            f"    eps={eps:.6f} q2_lat=0")

    # Best estimate of dPi/dq^2 from smallest q
    dPi_dq2 = q_results[0]['dPi_over_q2'] if q_results else 0.0
    log(f"    dPi/dq^2 (smallest q) = {dPi_dq2:.12f}")
    log(f"    ({time.time()-t0:.1f}s)")

    # ==============================================================
    # COUPLING CORRECTION CANDIDATES
    # ==============================================================
    log(f"\n  === Coupling correction candidates ===")
    log(f"  Required delta(1/alpha) = {DELTA_REQ:.12f}")
    log(f"  {'Label':>35s}  {'Value':>18s}  {'Ratio':>12s}")
    log(f"  {'-'*35}  {'-'*18}  {'-'*12}")

    candidates = [
        # Method 1 key variations (scalar QED vertex)
        ("*** 2 * Pi1  (complex scalar)",  2.0 * Pi1),
        ("Pi1 (scalar QED)",               Pi1),
        ("Pi1 / (4pi)",                    Pi1 / (4*np.pi)),
        ("Pi1 / (2pi)",                    Pi1 / (2*np.pi)),
        ("Pi1 / 6  (Cartesian)",           Pi1 / 6),

        # Method 2 variations
        ("Pi2 (|Dphi|^2 vertex)",          Pi2),
        ("Pi2 / (4pi)",                    Pi2 / (4*np.pi)),

        # Method 3 variations
        ("Pi3 (lat-mom)",                  Pi3),

        # Method 4
        ("Pi4 (gauge vertex)",             Pi4),
        ("2/3 * Pi4",                      2.0/3.0 * Pi4),
        ("Pi4 / (4pi)",                    Pi4 / (4*np.pi)),

        # q-derivative
        ("dPi/dq2",                        dPi_dq2),
        ("-dPi/dq2 / (4pi)",              -dPi_dq2 / (4*np.pi)),

        # Watson-based
        ("-(12*I1 - 1)",                  -(12*I1 - float(N_k)/N_total)),
        ("I1",                             I1),

        # Combined
        ("Pi1 * pi",                       Pi1 * np.pi),
        ("Pi1 * 3",                        Pi1 * 3),
        ("4pi * Pi1/6 (Cart coupling)",    4*np.pi * Pi1 / 6),
    ]

    best_ratio = None
    best_label = None
    for label, val in candidates:
        if abs(DELTA_REQ) > 1e-15 and abs(val) > 1e-15:
            ratio = val / DELTA_REQ
            log(f"  {label:>35s}  {val:>+18.10f}  {ratio:>12.6f}")
            if best_ratio is None or abs(ratio - 1.0) < abs(best_ratio - 1.0):
                best_ratio = ratio
                best_label = label

    if best_label:
        log(f"\n  >>> Closest match: {best_label}")
        log(f"  >>> Ratio to required: {best_ratio:.8f}")
        log(f"  >>> Match within 1%: {'YES' if abs(best_ratio - 1.0) < 0.01 else 'NO'}")
        log(f"  >>> Match within 5%: {'YES' if abs(best_ratio - 1.0) < 0.05 else 'NO'}")
        log(f"  >>> Match within 10%: {'YES' if abs(best_ratio - 1.0) < 0.10 else 'NO'}")

    elapsed = time.time() - t_total
    log(f"\n  Total for N={N_grid}: {elapsed:.1f}s")

    return {
        'N_grid': N_grid,
        'N_total': N_total,
        'N_k': N_k,
        'watson_I1': float(I1),
        'I2': float(I2),
        'w2_min': float(w2.min()),
        'w2_max': float(w2.max()),
        'method1_bubble': float(bub1),
        'method1_tadpole': float(tad1),
        'method1_Pi': float(Pi1),
        'method2_Pi': float(Pi2),
        'method3_bubble': float(bub3),
        'method3_Pi': float(Pi3),
        'method4_Pi': float(Pi4),
        'Pi_cartesian': float(Pi_cart1),
        'q_results': q_results,
        'dPi_dq2': float(dPi_dq2),
        'best_label': best_label,
        'best_ratio': float(best_ratio) if best_ratio else None,
        'per_direction': [{'mu': mu, 'bubble': float(b), 'tadpole': float(td)}
                          for mu, (b, td) in enumerate(per_dir)],
        'n_triangles': len(TRIANGLES),
        'elapsed': elapsed,
    }


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("ONE-LOOP VACUUM POLARISATION ON FCC BRILLOUIN ZONE")
    log("=" * 72)
    log(f"\nPhysical targets:")
    log(f"  Tree-level:  1/alpha_0 = 432/pi      = {TREE_LEVEL:.8f}")
    log(f"  Target:      1/alpha   = 861/(2pi)    = {TARGET:.8f}")
    log(f"  Required:    delta(1/alpha) = -3/(2pi) = {DELTA_REQ:.8f}")

    log(f"\nFCC lattice:")
    log(f"  12 NN vectors (a = 1 conventional)")
    log(f"  Primitive cell volume = {VOL_PRIM}")
    log(f"  Reciprocal: b1 = 2pi(-1,1,1)  b2 = 2pi(1,-1,1)  b3 = 2pi(1,1,-1)")
    log(f"  {len(TRIANGLES)} triangular plaquettes per primitive cell")

    # Verify
    log(f"\nSanity checks:")
    w2_zero = sum(1.0 - np.cos(np.dot(np.zeros(3), d)) for d in NN_VECS)
    log(f"  omega^2(k=0) = {w2_zero:.15e}  (should be 0)")

    # Sum d_i d_j should give 2*delta_ij
    D = np.zeros((3, 3))
    for d in NN_VECS:
        D += np.outer(d, d)
    log(f"  sum d_i d_j = {D[0,0]:.4f} {D[0,1]:.4f} {D[0,2]:.4f}")
    log(f"               {D[1,0]:.4f} {D[1,1]:.4f} {D[1,2]:.4f}")
    log(f"               {D[2,0]:.4f} {D[2,1]:.4f} {D[2,2]:.4f}")
    log(f"  (should be 2*I_3)")

    # BD matrix
    log(f"\n  b.d matrix / pi:")
    for mu in range(12):
        log(f"    d_{mu:2d} = {NN_VECS[mu]}  b.d/pi = [{BD[0,mu]/np.pi:+.0f}, "
            f"{BD[1,mu]/np.pi:+.0f}, {BD[2,mu]/np.pi:+.0f}]")

    # Triangles
    log(f"\n  Triangles (index triples):")
    for i, (a, b, c) in enumerate(TRIANGLES):
        s = NN_VECS[a] + NN_VECS[b] + NN_VECS[c]
        log(f"    {i}: ({a},{b},{c})  sum = {s}  {'OK' if np.allclose(s,0) else 'FAIL'}")

    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'One-loop vacuum polarisation on FCC Brillouin zone',
            'tree_level': TREE_LEVEL,
            'target': TARGET,
            'required_delta': DELTA_REQ,
            'assumptions': [
                'Single-band FCC (primitive cell, 1 atom)',
                'Vertex V_mu(k) = sin(k.d_mu) from covariant Laplacian expansion',
                'Seagull S_mu(k) = cos(k.d_mu)',
                'Sum over all 12 link directions',
                'Zero mode excluded from BZ sum',
            ],
        },
        'lattice': {
            'nn_vectors': NN_VECS.tolist(),
            'B1': B1.tolist(), 'B2': B2.tolist(), 'B3': B3.tolist(),
            'vol_prim': VOL_PRIM,
            'n_triangles': len(TRIANGLES),
            'triangles': TRIANGLES,
        },
        'grid_results': {},
    }

    # ── Run each grid size ──────────────────────────────────────────
    grid_sizes = [64, 128, 256]
    for N_grid in grid_sizes:
        log(f"\n{'='*72}")
        log(f"N_grid = {N_grid}")
        log(f"{'='*72}")
        gr = compute_on_grid(N_grid)
        results['grid_results'][str(N_grid)] = gr

    # ── Convergence table ───────────────────────────────────────────
    log(f"\n{'='*72}")
    log("CONVERGENCE TABLE")
    log(f"{'='*72}")
    log(f"  {'N':>6}  {'I1':>14}  {'Pi1':>14}  {'Pi2':>14}  {'Pi3':>14}  {'dPi/dq2':>14}")
    log(f"  {'-'*6}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*14}")
    for N in grid_sizes:
        g = results['grid_results'][str(N)]
        log(f"  {N:>6d}  {g['watson_I1']:>14.10f}  {g['method1_Pi']:>14.10f}  "
            f"{g['method2_Pi']:>14.10f}  {g['method3_Pi']:>14.10f}  "
            f"{g['dPi_dq2']:>14.10f}")

    # ── Richardson extrapolation ───────────────────────────────────
    # Convergence is O(1/N) from the IR region near k=0
    g1 = results['grid_results'][str(grid_sizes[-3])]
    g2 = results['grid_results'][str(grid_sizes[-2])]
    g3 = results['grid_results'][str(grid_sizes[-1])]

    # Extrapolate Pi1 assuming Pi1(N) = Pi1_inf + A/N
    # From two finest grids:
    N_a, N_b = grid_sizes[-2], grid_sizes[-1]
    Pi_a, Pi_b = g2['method1_Pi'], g3['method1_Pi']
    A_rich = (Pi_b - Pi_a) * N_a * N_b / (N_a - N_b)
    Pi1_inf = Pi_b - A_rich / N_b

    I1_a, I1_b = g2['watson_I1'], g3['watson_I1']
    A_I1 = (I1_b - I1_a) * N_a * N_b / (N_a - N_b)
    I1_inf = I1_b - A_I1 / N_b

    results['extrapolation'] = {
        'Pi1_inf': float(Pi1_inf),
        'I1_inf': float(I1_inf),
        'two_Pi1_inf': float(2.0 * Pi1_inf),
        'method': 'Richardson 1/N from two finest grids',
    }

    # ── Final summary ───────────────────────────────────────────────
    finest = g3

    log(f"\n{'='*72}")
    log("FINAL SUMMARY")
    log(f"{'='*72}")

    log(f"\n  Watson integral I1 = {finest['watson_I1']:.12f}")
    log(f"  Richardson I1(inf) = {I1_inf:.12f}")
    log(f"  Expected: ~ 0.112")
    diff_I1 = abs(I1_inf - 0.112)
    log(f"  |I1_inf - 0.112| = {diff_I1:.6f}")
    log(f"  Match: {'YES' if diff_I1 < 0.005 else 'NO'}")

    log(f"\n  One-loop vacuum polarisation Pi(0) at N={grid_sizes[-1]}:")
    log(f"    Method 1 (sin vertex, 12 dirs):  {finest['method1_Pi']:+.12f}")
    log(f"    Method 2 (2sin vertex, 12 dirs): {finest['method2_Pi']:+.12f}")
    log(f"    Method 3 (lat-mom vertex):       {finest['method3_Pi']:+.12f}")
    log(f"    Method 4 (gauge/triangle):       {finest['method4_Pi']:+.12f}")

    log(f"\n  Richardson extrapolation Pi1(inf) = {Pi1_inf:+.12f}")

    log(f"\n  q-derivative: dPi/dq^2 = {finest['dPi_dq2']:+.12f}")

    log(f"\n  Required delta(1/alpha) = {DELTA_REQ:+.12f}")

    # ── KEY RESULT: 2 * Pi1 ──
    log(f"\n  {'='*50}")
    log(f"  KEY RESULT: 2 * Pi1  (complex scalar factor)")
    log(f"  {'='*50}")
    two_Pi1_N = 2.0 * finest['method1_Pi']
    two_Pi1_inf = 2.0 * Pi1_inf
    ratio_N = two_Pi1_N / DELTA_REQ
    ratio_inf = two_Pi1_inf / DELTA_REQ
    log(f"  2*Pi1 at N={grid_sizes[-1]}:  {two_Pi1_N:+.12f}  ratio = {ratio_N:.6f}")
    log(f"  2*Pi1 extrapolated:    {two_Pi1_inf:+.12f}  ratio = {ratio_inf:.6f}")
    log(f"  Required:              {DELTA_REQ:+.12f}")
    log(f"  Discrepancy at N={grid_sizes[-1]}: {abs(1-ratio_N)*100:.2f}%")
    log(f"  Discrepancy extrap:    {abs(1-ratio_inf)*100:.2f}%")
    log(f"  MATCH within 1%: {'YES' if abs(1-ratio_inf) < 0.01 else 'NO'}")
    log(f"  MATCH within 2%: {'YES' if abs(1-ratio_inf) < 0.02 else 'NO'}")
    log(f"  MATCH within 5%: {'YES' if abs(1-ratio_inf) < 0.05 else 'NO'}")

    results['key_result'] = {
        'quantity': '2 * Pi1 (complex scalar one-loop)',
        'value_at_finest': float(two_Pi1_N),
        'value_extrapolated': float(two_Pi1_inf),
        'required': float(DELTA_REQ),
        'ratio_at_finest': float(ratio_N),
        'ratio_extrapolated': float(ratio_inf),
    }

    if finest['best_label']:
        log(f"\n  Closest match from candidates: '{finest['best_label']}'")
        log(f"  Ratio to required: {finest['best_ratio']:.8f}")

    # ── Per-direction breakdown ─────────────────────────────────────
    log(f"\n  Per-direction breakdown (Method 1, N={grid_sizes[-1]}):")
    log(f"  {'mu':>3} {'d_mu':>18} {'bubble':>14} {'tadpole':>14} {'total':>14}")
    for item in finest['per_direction']:
        mu = item['mu']
        d = NN_VECS[mu]
        log(f"  {mu:>3} ({d[0]:+.1f},{d[1]:+.1f},{d[2]:+.1f})  "
            f"{item['bubble']:>14.10f} {item['tadpole']:>14.10f} "
            f"{item['bubble']+item['tadpole']:>14.10f}")

    # ── Save ────────────────────────────────────────────────────────
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [jsonify(x) for x in obj]
        if isinstance(obj, tuple):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    save_path = os.path.join('lattice_project', 'results', 'one_loop_brillouin.json')
    with open(save_path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)
    log(f"\n  Saved: {save_path}")

    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
