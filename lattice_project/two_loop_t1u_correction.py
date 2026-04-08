#!/usr/bin/env python3
"""
Two-loop T1u correction to matter field self-energy on FCC lattice
===================================================================

Computes the two-loop rainbow diagram contribution to the matter field
self-energy, projected onto O_h irreducible representations.

The rainbow diagram inserts the one-loop self-energy Sigma_1(k) onto the
internal matter propagator of the one-loop self-energy diagram.  The inner
loop (Sigma_1(k) at ALL k simultaneously) is computed via FFT-based
convolutions, turning the O(N^6) double-BZ sum into O(N^3 log N).

Key physics:
  - The rainbow DECREASES the self-energy (negative sign from Dyson eq.)
  - Gerade channels (A1g, Eg, T2g) have EXACTLY zero bubble at all orders
  - Therefore the rainbow reduces R_T1u = m(T1u)/m(gerade)

Physical goal: determine whether two-loop corrections shift R_T1u from
~1.065 toward ~1.035 needed for m_e = 0.511 MeV.
"""

import numpy as np
import json
import time
import os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# FCC LATTICE CONSTANTS
# =====================================================================
NN_VECS = np.array([
    [ 1,  1,  0], [ 1, -1,  0], [-1,  1,  0], [-1, -1,  0],
    [ 1,  0,  1], [ 1,  0, -1], [-1,  0,  1], [-1,  0, -1],
    [ 0,  1,  1], [ 0,  1, -1], [ 0, -1,  1], [ 0, -1, -1],
], dtype=np.float64) / 2.0

A1 = np.array([0, 1, 1], dtype=np.float64) / 2.0
A2 = np.array([1, 0, 1], dtype=np.float64) / 2.0
A3 = np.array([1, 1, 0], dtype=np.float64) / 2.0
VOL_PRIM = np.dot(A1, np.cross(A2, A3))   # = 1/4
B1 = 2 * np.pi * np.cross(A2, A3) / VOL_PRIM
B2 = 2 * np.pi * np.cross(A3, A1) / VOL_PRIM
B3 = 2 * np.pi * np.cross(A1, A2) / VOL_PRIM

BD = np.zeros((3, 12))
for _i, _b in enumerate([B1, B2, B3]):
    for _mu in range(12):
        BD[_i, _mu] = np.dot(_b, NN_VECS[_mu])

G_SQ = np.pi**2 / 108          # g^2 = pi^2/108

IRREP_ORDER = ['A1g', 'T1u', 'Eg', 'T2g', 'T2u']
IRREP_DIM   = {'A1g': 1, 'T1u': 3, 'Eg': 2, 'T2g': 3, 'T2u': 3}


# =====================================================================
# O_h PROJECTORS  (Kubic harmonics on 12 NN directions)
# =====================================================================
def build_projectors():
    x, y, z = NN_VECS[:, 0], NN_VECS[:, 1], NN_VECS[:, 2]
    bases = {
        'A1g': [np.ones(12)],
        'T1u': [x, y, z],
        'Eg':  [x**2 - y**2, 2*z**2 - x**2 - y**2],
        'T2g': [x*y, y*z, x*z],
        'T2u': [x*(y**2 - z**2), y*(z**2 - x**2), z*(x**2 - y**2)],
    }
    projectors = {}
    for name, vecs in bases.items():
        Q = np.column_stack(vecs).astype(float)
        Q, _ = np.linalg.qr(Q)
        projectors[name] = Q @ Q.T
    return projectors


def project_matrix(M, projectors):
    """Project a 12x12 matrix onto each O_h irrep."""
    return {name: float(np.trace(projectors[name] @ M) / IRREP_DIM[name])
            for name in IRREP_ORDER}


# =====================================================================
# 3D BZ GRID
# =====================================================================
def build_grid(N):
    """Build omega^2(k) and k.d arrays on the N^3 BZ grid."""
    t = np.arange(N, dtype=np.float64) / N
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    kd = np.empty((12, N, N, N))
    w2 = np.zeros((N, N, N))
    for mu in range(12):
        kd[mu] = T1 * BD[0, mu] + T2 * BD[1, mu] + T3 * BD[2, mu]
        w2 += 1.0 - np.cos(kd[mu])
    return w2, kd


# =====================================================================
# CORE: compute everything at a given grid size N
# =====================================================================
def compute_at_N(N, projectors, verbose=True):
    """
    At grid size N, compute:
      1. One-loop self-energy (bare propagator, m0^2 = 0)
      2. Two-loop rainbow via FFT inner loop
      3. Self-consistent dressed one-loop

    The rainbow contributes with a MINUS sign (from Dyson equation):
      m^2(Gamma) = g^2 [bub1(Gamma) + I1] - g^4 bub2(Gamma)

    Returns dict with all projected quantities.
    """
    t0 = time.time()
    N_tot = N**3
    g2, g4 = G_SQ, G_SQ**2

    if verbose:
        log(f"  N = {N}  ({N_tot:,} k-points)")

    # -- Build grid ------------------------------------------------
    w2, kd = build_grid(N)
    mask = w2 > 0                                 # exclude zero mode

    with np.errstate(divide='ignore'):
        D  = np.where(mask, 1.0 / w2, 0.0)       # photon propagator
    I1 = float(np.sum(D)) / N_tot                 # Watson integral

    m1_sq = g2 * I1                               # one-loop gerade mass^2

    G0_bare    = D.copy()                          # matter at m0=0: G0 = D
    G0_massive = np.where(mask, 1.0 / (m1_sq + w2), 0.0)

    I1_massive = float(np.sum(G0_massive)) / N_tot

    # Vertex V_mu(0,k) = sin(k.d_mu / 2)
    V      = np.sin(kd / 2.0)                     # (12, N, N, N)
    V_flat = V.reshape(12, -1)                     # (12, N_tot)

    # == 1) ONE-LOOP (bare propagator) ================================
    wt_bare = (G0_bare * D).ravel()                # 1/omega^4
    M1 = (V_flat * wt_bare) @ V_flat.T / N_tot
    bub1 = project_matrix(M1, projectors)

    # == 2) DRESSED ONE-LOOP (self-consistent, m1^2 in propagator) ====
    wt_dressed = (G0_massive * D).ravel()
    M_dressed = (V_flat * wt_dressed) @ V_flat.T / N_tot
    bub_dressed = project_matrix(M_dressed, projectors)

    # == 3) TWO-LOOP RAINBOW via FFT ==================================
    #
    # Inner loop: sigma1_bub(k)/g^2 for all k, using
    #   sigma1_bub(k) = 6 C0(k) - 1/2 sum_rho cos(k.d_rho) Cc_rho(k)
    #                             + 1/2 sum_rho sin(k.d_rho) Cs_rho(k)
    # where C0, Cc, Cs are cyclic convolutions of G0 with D.
    #
    # Derivation:
    #   V_rho(k,q)^2 = sin^2((k+q).d_rho/2) = [1 - cos(k.d + q.d)]/2
    #   cos(k.d + q.d) = cos(k.d)cos(q.d) - sin(k.d)sin(q.d)
    #   Sum over rho and convolve with D(k-q).

    D_fft = np.fft.rfftn(D)
    _ax = (0, 1, 2)
    C0 = np.fft.irfftn(np.fft.rfftn(G0_massive) * D_fft,
                        s=(N, N, N), axes=_ax) / N_tot

    sigma1_bub = 6.0 * C0
    del C0

    for rho in range(12):
        ck = np.cos(kd[rho])
        sk = np.sin(kd[rho])
        Cc = np.fft.irfftn(
            np.fft.rfftn(ck * G0_massive) * D_fft,
            s=(N, N, N), axes=_ax) / N_tot
        Cs = np.fft.irfftn(
            np.fft.rfftn(sk * G0_massive) * D_fft,
            s=(N, N, N), axes=_ax) / N_tot
        sigma1_bub -= 0.5 * ck * Cc
        sigma1_bub += 0.5 * sk * Cs

    del D_fft

    # Verification: sigma1_bub(k=0) should equal I1(m1^2)/2 exactly
    sig0        = float(sigma1_bub[0, 0, 0])
    sig0_expect = I1_massive / 2.0
    sig0_err    = abs(sig0 - sig0_expect)

    # Full scalar self-energy / g^2  (bubble + tadpole)
    sigma1_full = sigma1_bub + I1
    del sigma1_bub

    # Rainbow matrix: M2_mn = (1/N) sum_k V_m V_n G0^2 D sigma1_full
    rainbow_wt = (G0_massive**2 * D * sigma1_full).ravel()
    del sigma1_full
    M2 = (V_flat * rainbow_wt) @ V_flat.T / N_tot
    bub2 = project_matrix(M2, projectors)          # POSITIVE values

    # == DERIVED QUANTITIES ============================================
    # Perturbative mass (MINUS sign from Dyson eq.):
    #   m^2(G) = g^2 [bub1(G) + I1] - g^4 bub2(G)
    m2_T1u_1L   = g2 * (bub1['T1u'] + I1)
    m2_A1g_1L   = g2 * (bub1['A1g'] + I1)         # bub1(A1g) ~ 0
    R_1L        = float(np.sqrt(m2_T1u_1L / m2_A1g_1L))

    m2_T1u_pert = g2 * (bub1['T1u'] + I1) - g4 * bub2['T1u']
    m2_A1g_pert = g2 * (bub1['A1g'] + I1) - g4 * bub2['A1g']
    R_pert      = float(np.sqrt(m2_T1u_pert / m2_A1g_pert))

    # Self-consistent R
    m2_T1u_SC = g2 * (bub_dressed['T1u'] + I1)
    m2_A1g_SC = g2 * (bub_dressed['A1g'] + I1)
    R_SC      = float(np.sqrt(m2_T1u_SC / m2_A1g_SC))

    elapsed = time.time() - t0

    if verbose:
        log(f"    I1 = {I1:.10f}   m1^2 = {m1_sq:.8f}")
        log(f"    sig1_bub(0) check: {sig0:.8e} vs {sig0_expect:.8e} "
            f"(err {sig0_err:.2e})")
        log(f"    bub1(T1u) = {bub1['T1u']:+.10f}   "
            f"bub2(T1u) = {bub2['T1u']:+.10f}")
        log(f"    R_1L = {R_1L:.6f}   R_pert = {R_pert:.6f}   "
            f"R_SC = {R_SC:.6f}")
        log(f"    dR_pert = {R_pert - R_1L:+.6f}   "
            f"dR_SC = {R_SC - R_1L:+.6f}   ({elapsed:.1f}s)")

    return {
        'N': N, 'I1': I1, 'I1_massive': I1_massive, 'm1_sq': m1_sq,
        'sig0_check': sig0, 'sig0_expected': sig0_expect,
        'bub1': bub1, 'bub2': bub2, 'bub_dressed': bub_dressed,
        'R_1L': R_1L, 'R_pert': R_pert, 'R_SC': R_SC,
        'M1': M1, 'M2': M2, 'M_dressed': M_dressed,
        'elapsed': elapsed,
    }


# =====================================================================
# MAIN
# =====================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("TWO-LOOP T1u CORRECTION TO MATTER SELF-ENERGY ON FCC")
    log("=" * 72)
    log(f"g^2  = pi^2/108 = {G_SQ:.10f}")
    log(f"g^4  = {G_SQ**2:.12f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    projectors = build_projectors()

    # Verify projectors
    total = sum(projectors[n] for n in IRREP_ORDER)
    proj_err = np.max(np.abs(total - np.eye(12)))
    ranks = {n: int(round(np.trace(projectors[n]))) for n in IRREP_ORDER}
    log(f"Projector sum-to-identity error: {proj_err:.2e}")
    log(f"Ranks: {ranks}")

    results = {'metadata': {
        'date': datetime.now().isoformat(),
        'description': 'Two-loop rainbow + self-consistent correction to T1u',
        'g_sq': float(G_SQ), 'g4': float(G_SQ**2),
        'projector_error': float(proj_err),
    }}

    # ==============================================================
    # PART 1: ONE-LOOP SELF-ENERGY (reproduce at N=128)
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 1: ONE-LOOP SELF-ENERGY (REPRODUCE AT N=128)")
    log(f"{'='*72}")

    r128 = compute_at_N(128, projectors)

    b1 = r128['bub1']
    I1 = r128['I1']
    log(f"\n  Verification:")
    log(f"    Gerade bubbles -> 0: A1g={b1['A1g']:.2e}  "
        f"Eg={b1['Eg']:.2e}  T2g={b1['T2g']:.2e}")
    log(f"    T1u/T2u = {b1['T1u']/b1['T2u']:.6f}  "
        f"(expected 4.0: {'PASS' if abs(b1['T1u']/b1['T2u'] - 4.0) < 0.02 else 'FAIL'})")

    log(f"\n  One-loop masses (m0^2=0, N=128):")
    log(f"  {'Irrep':>5s}  {'bub/g2':>12s}  {'Sig/g2':>12s}  "
        f"{'m^2':>12s}  {'m':>10s}  {'ratio':>8s}")
    log(f"  {'-'*5}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*10}  {'-'*8}")
    m_vals = {}
    for name in IRREP_ORDER:
        b = b1[name]
        stot = b + I1
        msq = G_SQ * stot
        m = float(np.sqrt(abs(msq)))
        m_vals[name] = m
        log(f"  {name:>5s}  {b:>+12.8f}  {stot:>12.8f}  "
            f"{msq:>12.8f}  {m:>10.8f}")
    m_min = min(m_vals.values())
    for name in IRREP_ORDER:
        ratio = m_vals[name] / m_min if m_min > 0 else 0
        # (print ratios inline)
    log(f"\n  R_T1u (1-loop) = {r128['R_1L']:.6f}  (expected ~1.065)")
    log(f"  m1^2 (gerade) = {r128['m1_sq']:.10f}")

    # ==============================================================
    # PART 2: DIAGRAM IDENTIFICATION
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 2: TWO-LOOP DIAGRAM IDENTIFICATION")
    log(f"{'='*72}")
    log("""
  (a) RAINBOW (computed here):
      One-loop Sigma_1(k) inserted on the internal matter propagator.
      Inner loop evaluated at all k via FFT convolutions.
      Sign: NEGATIVE (from Dyson equation G ~ G0 - G0^2 Sigma G0).

  (b) VERTEX CORRECTION (not computed):
      One-loop correction to the scalar-photon vertex inside the
      self-energy. Triple momentum structure, complex on lattice.

  (c) TWO-PHOTON EXCHANGE / SUNRISE (not computed):
      Two simultaneous photon exchanges.

  SELECTION RULE (exact at all loop orders):
    Gerade channels (A1g, Eg, T2g) have zero bubble contribution.
    Reason: V_mu(0,k) = sin(k.d_mu/2) is ODD under d_mu -> -d_mu,
    while gerade projectors are EVEN. The product V_mu V_nu is
    invariant, so gerade projections vanish identically regardless
    of the (even) scalar weight function.""")

    # ==============================================================
    # PARTS 3-5: RAINBOW + O_h PROJECTION + R_T1u
    # ==============================================================
    log(f"\n{'='*72}")
    log("PARTS 3-5: TWO-LOOP RAINBOW RESULTS (N=128)")
    log(f"{'='*72}")

    b2 = r128['bub2']
    log(f"\n  Rainbow self-energy bub2(Gamma)/g^4 per channel:")
    log(f"  (These are POSITIVE; the physical correction SUBTRACTS them)")
    for name in IRREP_ORDER:
        log(f"    {name}: {b2[name]:+.12f}")

    gmax = max(abs(b2['A1g']), abs(b2['Eg']), abs(b2['T2g']))
    log(f"\n  Gerade |bub2| max = {gmax:.2e}  -> "
        f"{'HOLDS' if gmax < 1e-8 else 'CHECK'}")

    if abs(b2['T2u']) > 1e-15:
        log(f"  T1u/T2u at 2-loop: {b2['T1u']/b2['T2u']:.4f}")

    # Perturbative correction
    log(f"\n  Perturbative (1-loop - g^2 * rainbow):")
    log(f"    R_T1u (1-loop):              {r128['R_1L']:.6f}")
    log(f"    R_T1u (1-loop + rainbow):    {r128['R_pert']:.6f}")
    dR_pert = r128['R_pert'] - r128['R_1L']
    log(f"    Delta R = {dR_pert:+.6f} ({dR_pert/r128['R_1L']*100:+.4f}%)")

    # Self-consistent
    bd = r128['bub_dressed']
    log(f"\n  Self-consistent (dressed one-loop, m1^2 in propagator):")
    log(f"    bub_dressed(T1u) = {bd['T1u']:+.10f}  "
        f"(bare: {b1['T1u']:+.10f})")
    log(f"    R_T1u (self-consistent):     {r128['R_SC']:.6f}")
    dR_SC = r128['R_SC'] - r128['R_1L']
    log(f"    Delta R = {dR_SC:+.6f} ({dR_SC/r128['R_1L']*100:+.4f}%)")

    # IR convergence check
    log(f"\n  IR finiteness check (N=64 vs N=128):")
    r64 = compute_at_N(64, projectors)
    log(f"    bub2(T1u): N=64 = {r64['bub2']['T1u']:+.10f}  "
        f"N=128 = {b2['T1u']:+.10f}")
    log(f"    Converging: {'YES' if abs(b2['T1u'] - r64['bub2']['T1u']) < abs(b2['T1u']) * 0.5 else 'CHECK'}")

    # ==============================================================
    # PART 6: CONVERGENCE AND RICHARDSON EXTRAPOLATION
    # ==============================================================
    log(f"\n{'='*72}")
    log("PART 6: CONVERGENCE AT N = 32, 64, 96, 128")
    log(f"{'='*72}")

    grid_sizes = [32, 64, 96, 128]
    all_r = {}
    for N in grid_sizes:
        if N == 128:
            all_r[N] = r128
        elif N == 64:
            all_r[N] = r64
        else:
            all_r[N] = compute_at_N(N, projectors)

    # Store for JSON
    results['grid_results'] = {}
    for N in grid_sizes:
        r = all_r[N]
        results['grid_results'][str(N)] = {
            'I1': r['I1'], 'm1_sq': r['m1_sq'],
            'bub1': r['bub1'], 'bub2': r['bub2'],
            'bub_dressed': r['bub_dressed'],
            'R_1L': r['R_1L'], 'R_pert': r['R_pert'], 'R_SC': r['R_SC'],
            'sig0_check': r['sig0_check'],
            'sig0_expected': r['sig0_expected'],
        }

    # Convergence table
    log(f"\n  {'N':>5s}  {'I1':>10s}  {'bub1_T1u':>11s}  "
        f"{'bub2_T1u':>13s}  {'R_1L':>8s}  {'R_pert':>8s}  {'R_SC':>8s}")
    log(f"  {'-'*5}  {'-'*10}  {'-'*11}  "
        f"{'-'*13}  {'-'*8}  {'-'*8}  {'-'*8}")
    for N in grid_sizes:
        r = all_r[N]
        log(f"  {N:>5d}  {r['I1']:>10.6f}  {r['bub1']['T1u']:>11.8f}  "
            f"{r['bub2']['T1u']:>+13.8f}  {r['R_1L']:>8.6f}  "
            f"{r['R_pert']:>8.6f}  {r['R_SC']:>8.6f}")

    # Richardson extrapolation (use last two grids)
    Na, Nb = grid_sizes[-2], grid_sizes[-1]

    def richardson(val_a, val_b, Na, Nb, order=2):
        """Extrapolate assuming error ~ 1/N^order."""
        return (Nb**order * val_b - Na**order * val_a) / (Nb**order - Na**order)

    R_pert_inf2 = richardson(all_r[Na]['R_pert'], all_r[Nb]['R_pert'], Na, Nb, 2)
    R_pert_inf1 = richardson(all_r[Na]['R_pert'], all_r[Nb]['R_pert'], Na, Nb, 1)
    R_pert_err  = abs(R_pert_inf2 - R_pert_inf1)

    R_SC_inf2 = richardson(all_r[Na]['R_SC'], all_r[Nb]['R_SC'], Na, Nb, 2)
    R_SC_inf1 = richardson(all_r[Na]['R_SC'], all_r[Nb]['R_SC'], Na, Nb, 1)
    R_SC_err  = abs(R_SC_inf2 - R_SC_inf1)

    R_1L_inf2 = richardson(all_r[Na]['R_1L'], all_r[Nb]['R_1L'], Na, Nb, 2)

    log(f"\n  Richardson extrapolation (N={Na}, {Nb}):")
    log(f"    R_1L  (N->inf): {R_1L_inf2:.6f}")
    log(f"    R_pert(N->inf): {R_pert_inf2:.6f} +/- {R_pert_err:.6f}")
    log(f"    R_SC  (N->inf): {R_SC_inf2:.6f} +/- {R_SC_err:.6f}")

    results['extrapolation'] = {
        'R_1L_inf': float(R_1L_inf2),
        'R_pert_inf': float(R_pert_inf2), 'R_pert_err': float(R_pert_err),
        'R_SC_inf': float(R_SC_inf2), 'R_SC_err': float(R_SC_err),
    }

    # ==============================================================
    # FINAL SUMMARY TABLE
    # ==============================================================
    log(f"\n{'='*72}")
    log("FINAL SUMMARY")
    log(f"{'='*72}")

    R_1L_val    = r128['R_1L']
    R_pert_val  = r128['R_pert']
    R_SC_val    = r128['R_SC']
    R_pert_ext  = R_pert_inf2
    R_SC_ext    = R_SC_inf2

    MASS_1L = 0.526      # MeV from tree-level + one-loop

    def mass(R):
        return MASS_1L * R / R_1L_val

    def disc(m):
        return (m - 0.511) / 0.511 * 100

    log(f"\n  | {'Method':>24s} | {'R_T1u':>10s} | {'Mass (MeV)':>12s} | "
        f"{'vs 0.511':>10s} |")
    log(f"  | {'-'*24} | {'-'*10} | {'-'*12} | {'-'*10} |")

    rows = [
        ('1-loop (N=128)',          R_1L_val),
        ('+ rainbow (N=128)',       R_pert_val),
        ('+ rainbow (extrap)',      R_pert_ext),
        ('self-consist (N=128)',    R_SC_val),
        ('self-consist (extrap)',   R_SC_ext),
    ]
    for label, R in rows:
        m = mass(R)
        log(f"  | {label:>24s} | {R:>10.6f} | {m:>12.6f} | "
            f"{disc(m):>+9.2f}% |")

    results['summary'] = {
        'R_1L':             float(R_1L_val),
        'R_pert_N128':      float(R_pert_val),
        'R_pert_extrap':    float(R_pert_ext),
        'R_SC_N128':        float(R_SC_val),
        'R_SC_extrap':      float(R_SC_ext),
        'mass_1L_MeV':      MASS_1L,
        'mass_pert_N128':   mass(R_pert_val),
        'mass_pert_extrap': mass(R_pert_ext),
        'mass_SC_N128':     mass(R_SC_val),
        'mass_SC_extrap':   mass(R_SC_ext),
        'target_MeV':       0.511,
    }

    # ==============================================================
    # PHYSICAL INTERPRETATION
    # ==============================================================
    log(f"\n{'='*72}")
    log("PHYSICAL INTERPRETATION")
    log(f"{'='*72}")
    log(f"""
  The two-loop RAINBOW correction enters with a MINUS sign (from the
  Dyson equation expansion G ~ G0 - G0^2 Sigma1 G0 + ...).  This
  DECREASES the T1u self-energy while leaving gerade channels at zero,
  thereby REDUCING R_T1u.

  The SELF-CONSISTENT approach (using m1^2 in the matter propagator)
  resums rainbow-type corrections to all orders.  It provides the IR-
  finite, non-perturbative mass ratio.

  Diagrams NOT computed here (vertex correction, sunrise/sunset) could
  give additional O(g^4) contributions.  The VP correction to the
  photon propagator would also modify the self-energy weight.

  For the mass to reach 0.511 MeV exactly, R_T1u must decrease from
  {R_1L_val:.4f} to {0.511/0.526 * R_1L_val:.4f}.""")

    # ==============================================================
    # SAVE
    # ==============================================================
    # Include the 12x12 matrices for N=128 only
    results['matrices_N128'] = {
        'M1':       r128['M1'].tolist(),
        'M2':       r128['M2'].tolist(),
        'M_dressed': r128['M_dressed'].tolist(),
    }

    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, np.floating):
            v = float(obj)
            return None if np.isnan(v) else v
        if isinstance(obj, float):
            return None if np.isnan(obj) else obj
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    outpath = os.path.join(RESULTS_DIR, 'two_loop_t1u_correction.json')
    with open(outpath, 'w') as f:
        json.dump(jsonify(results), f, indent=2)
    log(f"\n  Saved: {outpath}")

    elapsed = time.time() - t_global
    log(f"\n{'='*72}")
    log(f"TOTAL WALL TIME: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
