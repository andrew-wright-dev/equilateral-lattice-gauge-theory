#!/usr/bin/env python3
"""
Two-loop vacuum polarisation on FCC Brillouin zone
===================================================
Computes the two-loop correction to 1/alpha from the nested bubble diagram
(scalar self-energy insertion into the one-loop vacuum polarisation).

Strategy A: FFT-based factorisation (N = 32..128)
  1. Compute scalar self-energy Sigma(k) via FFT convolution
  2. Dress the scalar propagator: G(k) = 1/(w2(k) + e^2 Sigma(k))
  3. Evaluate one-loop VP with dressed propagator
  4. Two-loop correction = dressed VP - bare VP

Strategy B: Direct summation validation (N = 16..32)
  Validate FFT results at specific k-points via brute-force sum.

Physics:
  - Midpoint lattice vertex: V^2 = sin^2((k - q/2).d) from |D_mu phi|^2
  - Self-energy: Sigma_bub(k) + Sigma_tad(k)
    Sigma_bub = sum_mu (1/N^3) sum_q sin^2((k-q/2).d_mu) / [w2(k-q) w2(q)]
    Sigma_tad = sum_mu cos(k.d_mu) * I1 = (12 - w2(k)) * I1
  - Coupling: e^2 = pi^2/108 (from lattice geometry)
  - Complex scalar factor: delta(1/alpha) = 2 * delta_Pi
"""

import numpy as np
import json
import os
import time
from datetime import datetime


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# FCC LATTICE CONSTANTS (same as one_loop_fcc_brillouin.py)
# =====================================================================
NN_VECS = np.array([
    [ 1,  1,  0], [ 1, -1,  0], [-1,  1,  0], [-1, -1,  0],
    [ 1,  0,  1], [ 1,  0, -1], [-1,  0,  1], [-1,  0, -1],
    [ 0,  1,  1], [ 0,  1, -1], [ 0, -1,  1], [ 0, -1, -1],
], dtype=np.float64) / 2.0

A1 = np.array([0, 1, 1], dtype=np.float64) / 2.0
A2 = np.array([1, 0, 1], dtype=np.float64) / 2.0
A3 = np.array([1, 1, 0], dtype=np.float64) / 2.0
VOL_PRIM = np.dot(A1, np.cross(A2, A3))       # 1/4
B1 = 2 * np.pi * np.cross(A2, A3) / VOL_PRIM  # 2pi(-1,1,1)
B2 = 2 * np.pi * np.cross(A3, A1) / VOL_PRIM  # 2pi(1,-1,1)
B3 = 2 * np.pi * np.cross(A1, A2) / VOL_PRIM  # 2pi(1,1,-1)

BD = np.zeros((3, 12))
for _i, _b in enumerate([B1, B2, B3]):
    for _mu in range(12):
        BD[_i, _mu] = np.dot(_b, NN_VECS[_mu])


# =====================================================================
# PHYSICAL CONSTANTS
# =====================================================================
E_SQ = np.pi**2 / 108                        # coupling e^2
TREE = 432.0 / np.pi                         # tree-level 1/alpha
ONE_LOOP_1A = 861.0 / (2 * np.pi)            # 1/alpha after one-loop
ALPHA_EXP = 137.035999177                     # experimental 1/alpha
CONJ_DELTA2 = np.pi**2 / 14**3               # conjectured delta_2 = 0.003597
REQUIRED_DELTA2 = ALPHA_EXP - ONE_LOOP_1A    # needed delta_2 = 0.003593


# =====================================================================
# GRID CONSTRUCTION
# =====================================================================
def build_grid(N):
    """Build N^3 k-grid and lattice functions."""
    t = np.arange(N, dtype=np.float64) / N
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')

    kd = np.zeros((12, N, N, N))
    for mu in range(12):
        kd[mu] = T1 * BD[0, mu] + T2 * BD[1, mu] + T3 * BD[2, mu]

    w2 = np.sum(1 - np.cos(kd), axis=0)

    G0 = np.zeros_like(w2)
    nz = w2 > 0
    G0[nz] = 1.0 / w2[nz]

    I1 = np.sum(G0) / N**3
    I2 = np.sum(G0**2) / N**3

    return kd, w2, G0, I1, I2


# =====================================================================
# ONE-LOOP VP WITH ARBITRARY MASS (scalar or k-dependent array)
# =====================================================================
def compute_vp(N, kd, w2, m2):
    """
    Pi = (1/N^3) sum_k [sum_mu sin^2(k.d)/(w2+m2)^2 - sum_mu cos(k.d)/(w2+m2)]
    """
    denom = w2 + m2
    mask = denom > 1e-30
    G = np.where(mask, 1.0 / denom, 0.0)
    G2 = G * G

    bub = np.zeros_like(w2)
    tad = np.zeros_like(w2)
    for mu in range(12):
        bub += np.sin(kd[mu])**2 * G2
        tad -= np.cos(kd[mu]) * G

    Pi = np.sum(bub + tad) / N**3
    return Pi, float(np.sum(bub) / N**3), float(np.sum(tad) / N**3)


# =====================================================================
# STRATEGY A: SELF-ENERGY VIA FFT (MIDPOINT VERTEX)
# =====================================================================
def compute_self_energy_fft(N, kd, w2, G0, I1):
    """
    Sigma_bub(k) via FFT convolution of the midpoint vertex.

    sin^2((k-q/2).d) = (1/2)[1 - cos(2k.d)cos(q.d) - sin(2k.d)sin(q.d)]

    Each term is a convolution G0*G0, (cos.G0)*G0, (sin.G0)*G0.
    """
    N3 = N**3
    FFT_G0 = np.fft.fftn(G0)

    # F0(k) = [G0 conv G0](k) / N^3
    F0 = np.fft.ifftn(FFT_G0 * FFT_G0).real / N3

    Sig_bub = np.zeros((N, N, N))
    for mu in range(12):
        fc = np.cos(kd[mu]) * G0
        fs = np.sin(kd[mu]) * G0
        Fc = np.fft.ifftn(np.fft.fftn(fc) * FFT_G0).real / N3
        Fs = np.fft.ifftn(np.fft.fftn(fs) * FFT_G0).real / N3
        Sig_bub += 0.5 * (F0 - np.cos(2 * kd[mu]) * Fc
                             - np.sin(2 * kd[mu]) * Fs)

    # Seagull: + sum_mu cos(k.d_mu) * I1 = (12 - w2) * I1
    Sig_tad = (12.0 - w2) * I1

    return Sig_bub, Sig_tad, F0


# =====================================================================
# STRATEGY B: DIRECT SELF-ENERGY AT SPECIFIC k-POINTS
# =====================================================================
def compute_self_energy_direct(N, kd, w2, G0, I1, k_list):
    """Validate FFT at selected k-points by brute-force summation."""
    N3 = N**3
    q_idx = np.arange(N)
    results = []

    for ki1, ki2, ki3 in k_list:
        i1s = (ki1 - q_idx) % N
        i2s = (ki2 - q_idx) % N
        i3s = (ki3 - q_idx) % N
        w2_shift = w2[np.ix_(i1s, i2s, i3s)]
        safe = (w2 > 1e-30) & (w2_shift > 1e-30)

        k_dot_d = np.array([
            ki1 / N * BD[0, mu] + ki2 / N * BD[1, mu] + ki3 / N * BD[2, mu]
            for mu in range(12)
        ])

        sb = 0.0
        for mu in range(12):
            angle = k_dot_d[mu] - kd[mu] / 2.0
            sb += np.sum(np.where(safe, np.sin(angle)**2 / (w2 * w2_shift), 0.0))
        sb /= N3

        w2_k = sum(1 - np.cos(k_dot_d[mu]) for mu in range(12))
        st = (12 - w2_k) * I1

        results.append({
            'k': (ki1, ki2, ki3),
            'bub': float(sb), 'tad': float(st), 'total': float(sb + st),
        })
    return results


# =====================================================================
# SUNSET INTEGRAL  I_sun = (1/N^3) sum_k G0(k) * [G0 conv G0](k) / N^3
# =====================================================================
def compute_sunset(N, G0, F0):
    return float(np.sum(G0 * F0) / N**3)


# =====================================================================
# FULL TWO-LOOP COMPUTATION
# =====================================================================
def compute_two_loop(N_grid):
    t_start = time.time()
    N = N_grid
    N3 = N**3

    log(f"\n{'='*65}")
    log(f"  GRID N = {N}  ({N3:,} k-points)")
    log(f"{'='*65}")

    # --- build grid -------------------------------------------------
    kd, w2, G0, I1, I2 = build_grid(N)
    log(f"  I1 = {I1:.12f}   I2 = {I2:.12f}")

    # --- one-loop cross-check ---------------------------------------
    Pi1, bub1, tad1 = compute_vp(N, kd, w2, 0.0)
    two_Pi1 = 2 * Pi1
    log(f"  One-loop VP: Pi1={Pi1:.12f}  2*Pi1={two_Pi1:.12f}")

    # --- self-energy via FFT ----------------------------------------
    t0 = time.time()
    Sig_bub, Sig_tad, F0 = compute_self_energy_fft(N, kd, w2, G0, I1)
    Sig = Sig_bub + Sig_tad
    t_fft = time.time() - t0

    log(f"  Self-energy FFT ({t_fft:.1f}s):")
    log(f"    Sig_bub(0) = {Sig_bub[0,0,0]:.12f}  (expect I1/2 = {I1/2:.12f})")
    log(f"    Sig_tad(0) = {Sig_tad[0,0,0]:.12f}  (expect 12*I1 = {12*I1:.12f})")
    log(f"    Sig(0)     = {Sig[0,0,0]:.12f}")
    log(f"    Sig mean   = {np.mean(Sig):.12f}")
    log(f"    Sig range  = [{np.min(Sig):.6f}, {np.max(Sig):.6f}]")

    m2_k0 = E_SQ * Sig[0, 0, 0]
    log(f"    e^2*Sig(0) = {m2_k0:.8f}  (scalar mass^2)")

    # --- direct validation (small N only) ---------------------------
    if N <= 48:
        pts = [(0,0,0), (1,0,0), (1,1,0), (1,1,1),
               (N//4, 0, 0), (N//4, N//4, 0)]
        dv = compute_self_energy_direct(N, kd, w2, G0, I1, pts)
        log(f"  Direct validation:")
        max_err = 0.0
        for d in dv:
            ki = d['k']
            fv = Sig[ki[0], ki[1], ki[2]]
            err = abs(d['total'] - fv)
            max_err = max(max_err, err)
            log(f"    k={ki}: direct={d['total']:.10f} FFT={fv:.10f} err={err:.2e}")
        log(f"    Max absolute error = {max_err:.2e}")

    # --- sunset integral --------------------------------------------
    I_sun = compute_sunset(N, G0, F0)
    log(f"  Sunset integral = {I_sun:.12f}   I1^2 = {I1**2:.12f}  ratio = {I_sun/I1**2:.6f}")

    # ================================================================
    # TWO-LOOP CORRECTIONS
    # ================================================================
    log(f"\n  --- Two-loop corrections ---")

    # (A) Resummed: dress propagator with FULL Sigma(k)
    m2_full = E_SQ * Sig
    Pi_full, bf, tf = compute_vp(N, kd, w2, m2_full)
    d2_full = 2.0 * (Pi_full - Pi1)

    log(f"  [A] Resummed (full Sig, k-dep mass):")
    log(f"      Pi_dressed  = {Pi_full:.12f}")
    log(f"      delta_2     = {d2_full:+.12f}")

    # (B) Bubble-only (seagull cancelled by mass counterterm)
    m2_bub = E_SQ * Sig_bub
    Pi_bub, _, _ = compute_vp(N, kd, w2, m2_bub)
    d2_bub = 2.0 * (Pi_bub - Pi1)

    log(f"  [B] Bubble-only (no seagull):")
    log(f"      e^2*Sig_bub(0)= {E_SQ*Sig_bub[0,0,0]:.8f}")
    log(f"      delta_2       = {d2_bub:+.12f}")

    # (C) Perturbative: first-order expansion delta_Pi = e^2 * Sig * dI/dm^2
    nz_mask = w2 > 1e-30
    G03 = np.where(nz_mask, G0**3, 0.0)
    G02 = np.where(nz_mask, G0**2, 0.0)
    dI_dm2 = np.zeros_like(w2)
    for mu in range(12):
        dI_dm2 += -2.0 * np.sin(kd[mu])**2 * G03 + np.cos(kd[mu]) * G02

    d2_pert_full = 2.0 * E_SQ * np.sum(Sig * dI_dm2) / N3
    d2_pert_bub = 2.0 * E_SQ * np.sum(Sig_bub * dI_dm2) / N3
    dSig = Sig - Sig[0, 0, 0]
    d2_pert_kdep = 2.0 * E_SQ * np.sum(dSig * dI_dm2) / N3

    log(f"  [C] Perturbative (1st order in e^2*Sig):")
    log(f"      Full Sigma:  {d2_pert_full:+.12f}")
    log(f"      Bubble only: {d2_pert_bub:+.12f}")
    log(f"      k-dep only:  {d2_pert_kdep:+.12f}")
    log(f"      (IR-sensitive: grows with N)")

    # (D) Small-coupling linear coefficient
    eps_small = 0.001
    Pi_eps, _, _ = compute_vp(N, kd, w2, eps_small * E_SQ * Sig)
    d2_eps = 2.0 * (Pi_eps - Pi1)
    d2_linear = d2_eps / eps_small

    log(f"  [D] Linear coefficient (eps={eps_small}):")
    log(f"      d(delta_2)/d(eps) = {d2_linear:.10f}")
    log(f"      Perturbative d2   = {d2_linear:.10f}")
    log(f"      Resummed d2       = {d2_full:.10f}")

    # (E) Best two-loop estimate: e^2 * perturbative coefficient
    #     (one e^2 implicit in VP, one explicit from SE loop)
    d2_best = E_SQ * d2_linear
    log(f"  [E] Order-e^4 estimate (e^2 * pert coeff):")
    log(f"      delta_2 = {d2_best:+.12f}")
    log(f"      Ratio to conj: {d2_best/CONJ_DELTA2:.6f}" if abs(CONJ_DELTA2) > 1e-30 else "")

    # (F) Uniform mass only (for decomposition)
    Pi_uni, _, _ = compute_vp(N, kd, w2, m2_k0)
    d2_uni = 2.0 * (Pi_uni - Pi1)
    d2_mdep = d2_full - d2_uni

    log(f"  [F] Decomposition of resummed:")
    log(f"      Uniform mass:  {d2_uni:+.12f}")
    log(f"      k-dep part:    {d2_mdep:+.12f}")
    log(f"      Total:         {d2_full:+.12f}")

    # ================================================================
    # PART 5: ITERATED vs GENUINE
    # ================================================================
    # Iterated one-loop: (2*Pi1)^2 / tree  [from expanding 1/alpha in powers of Pi]
    iterated = two_Pi1**2 / TREE
    genuine = d2_full - iterated

    log(f"\n  Decomposition:")
    log(f"    Iterated (2Pi1)^2/(1/a0)  = {iterated:.12f}")
    log(f"    Genuine two-loop          = {genuine:.12f}")
    log(f"    Sum                       = {iterated+genuine:.12f}")

    # ================================================================
    # CUMULATIVE 1/alpha
    # ================================================================
    a1 = TREE + two_Pi1
    a2 = a1 + d2_full
    e1 = a1 - ALPHA_EXP
    e2 = a2 - ALPHA_EXP
    closer = abs(e2) < abs(e1)

    log(f"\n  Cumulative 1/alpha:")
    log(f"    Tree-level:  {TREE:.10f}")
    log(f"    After 1-loop:{a1:.10f}  error {e1:+.8f}")
    log(f"    After 2-loop:{a2:.10f}  error {e2:+.8f}")
    log(f"    Experiment:  {ALPHA_EXP:.10f}")
    log(f"    Required d2: {REQUIRED_DELTA2:.10f}")
    log(f"    Conjectured: {CONJ_DELTA2:.10f}")
    log(f"    Computed d2:  {d2_full:.10f}")
    if abs(CONJ_DELTA2) > 1e-30:
        log(f"    Ratio d2/conj: {d2_full/CONJ_DELTA2:.6f}")
    log(f"    Error (ppb):  {abs(e2)*1e9/ALPHA_EXP:.1f}")
    log(f"    CLOSER to experiment: {'YES' if closer else 'NO'}")

    elapsed = time.time() - t_start
    log(f"  Total: {elapsed:.1f}s")

    return {
        'N': N,
        'I1': float(I1), 'I2': float(I2),
        'Pi1': float(Pi1), 'two_Pi1': float(two_Pi1),
        'Sig_bub_k0': float(Sig_bub[0,0,0]),
        'Sig_tad_k0': float(Sig_tad[0,0,0]),
        'Sig_k0': float(Sig[0,0,0]),
        'Sig_mean': float(np.mean(Sig)),
        'Sig_min': float(np.min(Sig)),
        'Sig_max': float(np.max(Sig)),
        'e2_Sig_k0': float(m2_k0),
        'I_sunset': float(I_sun),
        'delta2_resummed': float(d2_full),
        'delta2_bubble_only': float(d2_bub),
        'delta2_perturbative': float(d2_pert_full),
        'delta2_pert_bub': float(d2_pert_bub),
        'delta2_linear_coeff': float(d2_linear),
        'delta2_e4_estimate': float(d2_best),
        'delta2_uniform': float(d2_uni),
        'delta2_mdep': float(d2_mdep),
        'iterated': float(iterated),
        'genuine': float(genuine),
        'alpha_1loop': float(a1),
        'alpha_2loop': float(a2),
        'error_1loop': float(e1),
        'error_2loop': float(e2),
        'error_ppb': float(abs(e2) * 1e9 / ALPHA_EXP),
        'closer': closer,
        'ratio_to_conj': float(d2_full / CONJ_DELTA2) if abs(CONJ_DELTA2) > 1e-30 else None,
        'elapsed': elapsed,
    }


# =====================================================================
# RICHARDSON EXTRAPOLATION
# =====================================================================
def richardson(vals, Ns, order=1):
    """Extrapolate to N->inf assuming error ~ A/N^order."""
    if len(vals) < 2:
        return vals[-1]
    n1, n2 = Ns[-2], Ns[-1]
    v1, v2 = vals[-2], vals[-1]
    r = (n1 / n2) ** order
    return (v2 * r - v1) / (r - 1)


# =====================================================================
# MAIN
# =====================================================================
def main():
    log("=" * 65)
    log("TWO-LOOP VACUUM POLARISATION ON FCC BRILLOUIN ZONE")
    log("=" * 65)

    log(f"\nPhysical constants:")
    log(f"  e^2 = pi^2/108           = {E_SQ:.10f}")
    log(f"  Tree-level 1/alpha       = {TREE:.10f}")
    log(f"  1-loop 1/alpha = 861/2pi = {ONE_LOOP_1A:.10f}")
    log(f"  Experiment               = {ALPHA_EXP}")
    log(f"  Required delta_2         = {REQUIRED_DELTA2:.10f}")
    log(f"  Conjectured pi^2/14^3    = {CONJ_DELTA2:.10f}")
    log(f"  pi^2/(2*14^3)            = {np.pi**2/(2*14**3):.10f}")
    log(f"  14 = 2*7, 14^3 = {14**3}")
    log(f"  BCC BZ has 14 faces (8 hex + 6 square)")

    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    # --- Run at multiple grid sizes ---------------------------------
    grid_sizes = [32, 48, 64, 96, 128]
    all_results = {}
    for N in grid_sizes:
        r = compute_two_loop(N)
        all_results[str(N)] = r

    # ================================================================
    # CONVERGENCE TABLE
    # ================================================================
    log(f"\n{'='*65}")
    log("CONVERGENCE TABLE")
    log(f"{'='*65}")
    log(f"  {'N':>5} | {'2*Pi1':>12} | {'d2 resum':>12} | {'d2 bub':>12} | "
        f"{'d2 pert':>12} | {'d2 e4':>12} | {'d2 linear':>12}")
    log(f"  {'-'*5}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}-+-"
        f"{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    for N in grid_sizes:
        r = all_results[str(N)]
        log(f"  {N:>5} | {r['two_Pi1']:>+12.8f} | {r['delta2_resummed']:>+12.8f} | "
            f"{r['delta2_bubble_only']:>+12.8f} | {r['delta2_perturbative']:>+12.6f} | "
            f"{r['delta2_e4_estimate']:>+12.10f} | {r['delta2_linear_coeff']:>+12.8f}")

    # ================================================================
    # RICHARDSON EXTRAPOLATION
    # ================================================================
    log(f"\n{'='*65}")
    log("RICHARDSON EXTRAPOLATION (assuming O(1/N) convergence)")
    log(f"{'='*65}")

    Ns = grid_sizes
    d2_vals = [all_results[str(N)]['delta2_resummed'] for N in Ns]
    d2_bub_vals = [all_results[str(N)]['delta2_bubble_only'] for N in Ns]
    d2_e4_vals = [all_results[str(N)]['delta2_e4_estimate'] for N in Ns]
    Pi1_vals = [all_results[str(N)]['two_Pi1'] for N in Ns]

    # From two finest grids
    d2_inf = richardson(d2_vals, Ns, order=1)
    d2_bub_inf = richardson(d2_bub_vals, Ns, order=1)
    d2_e4_inf = richardson(d2_e4_vals, Ns, order=1)
    Pi1_inf = richardson(Pi1_vals, Ns, order=1)

    a1_inf = TREE + Pi1_inf
    a2_inf = a1_inf + d2_inf
    e2_inf = a2_inf - ALPHA_EXP

    log(f"  2*Pi1 extrapolated        = {Pi1_inf:.12f}")
    log(f"  delta_2 resummed extrap   = {d2_inf:.12f}")
    log(f"  delta_2 bubble-only extrap= {d2_bub_inf:.12f}")
    log(f"  delta_2 e^4 estimate extrap= {d2_e4_inf:.12f}")
    log(f"  1/alpha (resummed) extrap = {a2_inf:.12f}")
    log(f"  Error vs experiment       = {e2_inf:+.10f}")
    log(f"  Error (ppb)               = {abs(e2_inf)*1e9/ALPHA_EXP:.1f}")
    if abs(CONJ_DELTA2) > 1e-30:
        log(f"  d2_resummed / conj  = {d2_inf/CONJ_DELTA2:.6f}")
        log(f"  d2_bub_only / conj  = {d2_bub_inf/CONJ_DELTA2:.6f}")
        log(f"  d2_e4_est / conj    = {d2_e4_inf/CONJ_DELTA2:.6f}")

    # ================================================================
    # PART 4: CHECK FACTOR OF 14
    # ================================================================
    log(f"\n{'='*65}")
    log("FACTOR ANALYSIS")
    log(f"{'='*65}")
    log(f"  delta_2 computed (N=128) = {d2_vals[-1]:.12f}")
    log(f"  delta_2 extrapolated     = {d2_inf:.12f}")
    log(f"\n  Candidate formulae:")
    candidates = [
        ("pi^2 / 14^3",             np.pi**2 / 14**3),
        ("pi^2 / (2*14^3)",         np.pi**2 / (2 * 14**3)),
        ("pi^2 / 2744",             np.pi**2 / 2744),
        ("pi^2 / (2*2744)",         np.pi**2 / 5488),
        ("2 * pi^2 / 14^3",         2 * np.pi**2 / 14**3),
        ("I1^2",                     all_results[str(Ns[-1])]['I1']**2),
        ("I_sunset",                 all_results[str(Ns[-1])]['I_sunset']),
        ("2 * I_sunset",             2 * all_results[str(Ns[-1])]['I_sunset']),
        ("E_SQ * I1",               E_SQ * all_results[str(Ns[-1])]['I1']),
        ("(2Pi1)^2 / TREE",          Pi1_vals[-1]**2 / TREE),
    ]
    log(f"  {'Formula':>25s}  {'Value':>14s}  {'Ratio d2/val':>12s}")
    log(f"  {'-'*25}  {'-'*14}  {'-'*12}")
    for label, val in candidates:
        ratio = d2_inf / val if abs(val) > 1e-30 else 0
        log(f"  {label:>25s}  {val:>+14.10f}  {ratio:>12.6f}")

    # Does the computation produce a factor of 14?
    # Check if delta_2 = pi^2 / n^3 for some integer n
    if d2_inf > 0:
        n_cubed = np.pi**2 / d2_inf
        n_val = n_cubed ** (1/3)
        log(f"\n  If delta_2 = pi^2/n^3: n^3 = {n_cubed:.4f}, n = {n_val:.4f}")
        log(f"  Closest integer n = {round(n_val)}, giving pi^2/{round(n_val)**3} = "
            f"{np.pi**2/round(n_val)**3:.10f}")

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    r_best = all_results[str(Ns[-1])]

    log(f"\n{'='*65}")
    log("FINAL SUMMARY")
    log(f"{'='*65}")
    log(f"\n  One-loop result (confirmed):")
    log(f"    2*Pi1 = {r_best['two_Pi1']:.10f}  (target: -3/(2pi) = {-3/(2*np.pi):.10f})")
    log(f"    1/alpha = {r_best['alpha_1loop']:.10f}")

    log(f"\n  Two-loop result (N={Ns[-1]}):")
    log(f"    Resummed (full SE):    {r_best['delta2_resummed']:+.10f}")
    log(f"    Bubble-only (no tad):  {r_best['delta2_bubble_only']:+.10f}")
    log(f"    Perturbative 1st ord:  {r_best['delta2_perturbative']:+.10f}")
    log(f"    e^4 estimate:          {r_best['delta2_e4_estimate']:+.10f}")
    log(f"    Iterated (Pi1^2/a0):   {r_best['iterated']:+.10f}")

    log(f"\n  Extrapolated (Richardson):")
    log(f"    Resummed:    {d2_inf:+.10f}")
    log(f"    Bubble-only: {d2_bub_inf:+.10f}")
    log(f"    e^4 estimate:{d2_e4_inf:+.10f}")

    log(f"\n  Cumulative:")
    log(f"    Tree:       1/alpha = {TREE:.10f}")
    log(f"    + 1-loop:   1/alpha = {a1_inf:.10f}")
    log(f"    + 2-loop:   1/alpha = {a2_inf:.10f}")
    log(f"    Experiment: 1/alpha = {ALPHA_EXP}")
    log(f"    Residual error: {e2_inf:+.10f} ({abs(e2_inf)*1e9/ALPHA_EXP:.1f} ppb)")

    log(f"\n  Key comparison:")
    log(f"    Computed delta_2      = {d2_inf:+.10f}")
    log(f"    pi^2/14^3             = {CONJ_DELTA2:+.10f}")
    log(f"    Required for exp.     = {REQUIRED_DELTA2:+.10f}")
    if abs(CONJ_DELTA2) > 1e-30:
        log(f"    Agreement with conj.: {abs(d2_inf - CONJ_DELTA2)/CONJ_DELTA2*100:.2f}%")

    log(f"\n  Two-loop brings 1/alpha {'CLOSER to' if abs(e2_inf) < abs(a1_inf - ALPHA_EXP) else 'FURTHER from'} experiment")

    # ================================================================
    # SAVE
    # ================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Two-loop vacuum polarisation on FCC BZ (nested bubble)',
            'vertex': 'midpoint sin^2((k-q/2).d) from lattice |D_mu phi|^2',
            'coupling': f'e^2 = pi^2/108 = {E_SQ}',
            'tree_level': TREE,
            'one_loop_1alpha': ONE_LOOP_1A,
            'experiment': ALPHA_EXP,
            'conjectured_delta2': CONJ_DELTA2,
            'required_delta2': REQUIRED_DELTA2,
        },
        'grid_results': all_results,
        'extrapolation': {
            'method': 'Richardson O(1/N) from two finest grids',
            'two_Pi1_inf': float(Pi1_inf),
            'delta2_inf': float(d2_inf),
            'alpha_2loop_inf': float(a2_inf),
            'error_2loop_inf': float(e2_inf),
            'error_ppb_inf': float(abs(e2_inf) * 1e9 / ALPHA_EXP),
            'ratio_to_conjectured': float(d2_inf / CONJ_DELTA2) if abs(CONJ_DELTA2) > 1e-30 else None,
        },
    }

    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            v = float(obj)
            return None if np.isnan(v) else v
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    save_path = os.path.join('lattice_project', 'results', 'two_loop_fcc.json')
    with open(save_path, 'w') as f:
        json.dump(jsonify(output), f, indent=2)
    log(f"\n  Saved: {save_path}")

    log(f"\n{'='*65}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*65}")


if __name__ == '__main__':
    main()
