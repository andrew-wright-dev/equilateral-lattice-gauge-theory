#!/usr/bin/env python3
"""
Matter field spectrum on FCC lattice
======================================
One-loop self-energy of a charged scalar field on FCC, projected onto
each O_h irreducible representation.

The self-energy in each symmetry channel is different because the
scalar-photon vertex couples through the 12 link directions, and the
O_h projectors weight those directions differently.

Physics:
  - Scalar QED on FCC (primitive cell, 12 NN links)
  - Coupling g^2 = pi^2/108
  - Vertex V_mu(p,k) = sin((p+k)·d_mu / 2)
  - Photon propagator D(q) = 1/w^2(q)
  - Free matter propagator G_0(k) = 1/(m_0^2 + w^2(k))
  - Self-energy bubble: Sig_munu(0) = (1/N) Sig_k V_mu V_nu G_0(k) D(k)
  - Tadpole:  Sig_tad = I1 = (1/N) Sig_k 1/w^2(k)   (isotropic, same for all irreps)
  - Projected: Sig_Gamma = g^2 x (Tr(P_Gamma M) / d_Gamma + I1)
  - Physical mass: m_Gamma^2 = m_0^2 + Sig_Gamma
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


# ===================================================================
# FCC LATTICE CONSTANTS  (same conventions as one_loop_fcc_brillouin.py)
# ===================================================================
NN_VECS = np.array([
    [ 1,  1,  0], [ 1, -1,  0], [-1,  1,  0], [-1, -1,  0],
    [ 1,  0,  1], [ 1,  0, -1], [-1,  0,  1], [-1,  0, -1],
    [ 0,  1,  1], [ 0,  1, -1], [ 0, -1,  1], [ 0, -1, -1],
], dtype=np.float64) / 2.0

A1 = np.array([0, 1, 1], dtype=np.float64) / 2.0
A2 = np.array([1, 0, 1], dtype=np.float64) / 2.0
A3 = np.array([1, 1, 0], dtype=np.float64) / 2.0
VOL_PRIM = np.dot(A1, np.cross(A2, A3))  # 1/4
B1 = 2 * np.pi * np.cross(A2, A3) / VOL_PRIM
B2 = 2 * np.pi * np.cross(A3, A1) / VOL_PRIM
B3 = 2 * np.pi * np.cross(A1, A2) / VOL_PRIM

BD = np.zeros((3, 12))
for i, b in enumerate([B1, B2, B3]):
    for mu in range(12):
        BD[i, mu] = np.dot(b, NN_VECS[mu])


# ===================================================================
# PHYSICAL CONSTANTS
# ===================================================================
G_SQ      = np.pi**2 / 108
M_PLANCK  = 2.176e-8    # kg
M_ELECTRON = 9.109e-31  # kg
M_MUON    = 1.884e-28   # kg
M_TAU     = 3.167e-27   # kg  (1.777 GeV)
M_PROTON  = 1.673e-27   # kg

M0_SQ_VALUES = [0.0, 0.0001, 0.01, 0.25, 1.0, 4.0]
M0_LABELS    = ['0', '0.01', '0.1', '0.5', '1.0', '2.0']

IRREP_INFO = {
    'A1g': {'dim': 1, 'C2': 0},
    'T1u': {'dim': 3, 'C2': 2},
    'Eg':  {'dim': 2, 'C2': 6},
    'T2g': {'dim': 3, 'C2': 6},
    'T2u': {'dim': 3, 'C2': 6},
}
IRREP_ORDER = ['A1g', 'T1u', 'Eg', 'T2g', 'T2u']

KNOWN_PARTICLES = [
    ('electron', M_ELECTRON),
    ('muon',     M_MUON),
    ('tau',      M_TAU),
    ('proton',   M_PROTON),
]


# ===================================================================
# O_h PROJECTION OPERATORS  (Kubic harmonics, matching NN_VECS order)
# ===================================================================
def build_projectors():
    """Build 12x12 O_h projectors from Kubic harmonic basis functions."""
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


def verify_projectors(projectors):
    """Quick sanity check."""
    total = sum(projectors[n] for n in IRREP_ORDER)
    err = np.max(np.abs(total - np.eye(12)))
    ranks = {n: int(round(np.trace(projectors[n]))) for n in IRREP_ORDER}
    return err, ranks


# ===================================================================
# SELF-ENERGY COMPUTATION
# ===================================================================
def compute_self_energy_grid(N_grid, m0_sq_values, projectors):
    """Compute the one-loop matter self-energy on an N^3 k-grid.

    Returns a dict keyed by m_0^2 with irrep-projected self-energies.
    """
    t0 = time.time()
    N_total = N_grid ** 3
    log(f"  Grid {N_grid}^3 = {N_total:,} k-points")

    # -- Build reduced-coordinate grid -----------------------------
    t_arr = np.arange(N_grid, dtype=np.float64) / N_grid
    T1, T2, T3 = np.meshgrid(t_arr, t_arr, t_arr, indexing='ij')
    t1 = T1.ravel(); t2 = T2.ravel(); t3 = T3.ravel()
    del T1, T2, T3

    nz = ~((t1 == 0) & (t2 == 0) & (t3 == 0))
    t1 = t1[nz]; t2 = t2[nz]; t3 = t3[nz]
    N_k = len(t1)
    log(f"  {N_k} non-zero k-points")

    # -- w^2(k) and k·d_mu ------------------------------------------
    log(f"  Computing dispersion and vertices ...")
    w2 = np.zeros(N_k)
    kd_all = np.empty((12, N_k))
    for mu in range(12):
        kd = t1 * BD[0, mu] + t2 * BD[1, mu] + t3 * BD[2, mu]
        kd_all[mu] = kd
        w2 += 1.0 - np.cos(kd)

    # Vertex: V_mu(k) = sin(k·d_mu / 2)
    V = np.sin(kd_all / 2.0)   # (12, N_k)

    # Photon propagator
    D_k = 1.0 / w2

    # Watson integral
    I1 = float(np.sum(D_k) / N_total)
    log(f"  Watson I1 = {I1:.10f}")

    # -- Per-m_0 computation ----------------------------------------
    all_results = {}

    for m0_sq in m0_sq_values:
        m0_label = f"{np.sqrt(m0_sq):.4g}" if m0_sq > 0 else "0"
        log(f"\n  --- m_0^2 = {m0_sq} (m_0 = {m0_label}) ---")

        # Matter propagator
        G0 = 1.0 / (m0_sq + w2)

        # Weight: G_0(k) x D(k)
        weight = G0 * D_k

        # 12x12 bubble matrix: M_munu = (1/N) Sig_k V_mu V_nu x weight
        Vw = V * weight[np.newaxis, :]        # (12, N_k)
        M = (Vw @ V.T) / N_total             # (12, 12)

        # Diagnostics
        M_trace = float(np.trace(M))
        M_diag  = float(M[0, 0])
        log(f"    M diagonal = {M_diag:.10f}  (all 12 identical by O_h)")
        log(f"    Tr(M) = {M_trace:.10f}")

        # Check: all diagonal elements should be identical
        diag_spread = float(np.max(M.diagonal()) - np.min(M.diagonal()))
        log(f"    Diagonal spread = {diag_spread:.2e}")

        # Off-diagonal structure
        offdiag = M.copy()
        np.fill_diagonal(offdiag, 0)
        log(f"    Off-diagonal: min={offdiag.min():.6e}, max={offdiag.max():.6e}")

        # Project onto each irrep
        irrep_results = {}
        for name in IRREP_ORDER:
            P   = projectors[name]
            dim = IRREP_INFO[name]['dim']

            Sigma_bub = float(np.trace(P @ M) / dim)
            Sigma_tad = I1
            Sigma_tot = G_SQ * (Sigma_bub + Sigma_tad)

            m_sq = m0_sq + Sigma_tot
            m_val = float(np.sqrt(abs(m_sq)))

            irrep_results[name] = {
                'Sigma_bub': Sigma_bub,
                'Sigma_tad': Sigma_tad,
                'Sigma_total_over_gsq': Sigma_bub + Sigma_tad,
                'Sigma_total': Sigma_tot,
                'm_sq': m_sq,
                'm': m_val,
            }

            log(f"    {name:>4s}: Sig_bub/g^2={Sigma_bub:+.8f}  "
                f"Sig/g^2={Sigma_bub+Sigma_tad:+.8f}  "
                f"m^2={m_sq:+.8f}  m={m_val:.8f}")

        # Find lightest and compute ratios
        m_vals = {n: irrep_results[n]['m'] for n in IRREP_ORDER}
        m_lightest = min(m_vals.values())
        for name in IRREP_ORDER:
            ratio = m_vals[name] / m_lightest if m_lightest > 1e-30 else 0
            irrep_results[name]['ratio_to_lightest'] = float(ratio)

        all_results[str(m0_sq)] = {
            'm0_sq': float(m0_sq),
            'I1': I1,
            'M_diag': M_diag,
            'M_trace': M_trace,
            'M_matrix': M.tolist(),
            'irreps': irrep_results,
            'm_lightest': float(m_lightest),
        }

    elapsed = time.time() - t0
    log(f"\n  Grid N={N_grid} total: {elapsed:.1f}s")
    return all_results, elapsed


# ===================================================================
# MASS SPLITTING ANALYSIS
# ===================================================================
def analyse_splittings(results_by_m0, m0_sq):
    """Analyse the mass splittings for a specific m_0^2."""
    key = str(m0_sq)
    if key not in results_by_m0:
        return None

    data = results_by_m0[key]
    irreps = data['irreps']

    # Collect self-energy bubble contributions
    bubs = {n: irreps[n]['Sigma_bub'] for n in IRREP_ORDER}

    # The SPLITTING is determined by differences in Sigma_bub
    # (tadpole is the same for all channels)
    bub_vals = np.array([bubs[n] for n in IRREP_ORDER])
    bub_min = bub_vals.min()
    bub_max = bub_vals.max()
    splitting = bub_max - bub_min

    return {
        'bub_values': {n: bubs[n] for n in IRREP_ORDER},
        'bub_min': float(bub_min),
        'bub_max': float(bub_max),
        'splitting': float(splitting),
        'splitting_over_mean': float(splitting / np.mean(bub_vals))
                               if np.mean(bub_vals) != 0 else 0,
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  MATTER FIELD SPECTRUM ON FCC LATTICE")
    log("  One-loop scalar self-energy in each O_h channel")
    log("=" * 72)
    log(f"  g^2 = pi^2/108 = {G_SQ:.8f}")
    log(f"  m_0^2 values: {M0_SQ_VALUES}")
    log(f"  m_Planck = {M_PLANCK:.4e} kg")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # -- Build & verify projectors --------------------------------
    log(f"\n  Building O_h projectors ...")
    projectors = build_projectors()
    err, ranks = verify_projectors(projectors)
    log(f"  Sum-to-identity error: {err:.2e}")
    for n in IRREP_ORDER:
        log(f"    P_{n}: rank = {ranks[n]}  (expected {IRREP_INFO[n]['dim']})")

    # -- Main computation: N = 128 --------------------------------
    log(f"\n{'='*72}")
    log(f"  MAIN COMPUTATION: N_grid = 128")
    log(f"{'='*72}")
    results_128, t_128 = compute_self_energy_grid(128, M0_SQ_VALUES, projectors)

    # -- Convergence check: N = 256 (selected m_0^2 only) ----------
    log(f"\n{'='*72}")
    log(f"  CONVERGENCE CHECK: N_grid = 256")
    log(f"{'='*72}")
    check_m0 = [0.0, 0.01, 1.0]
    results_256, t_256 = compute_self_energy_grid(256, check_m0, projectors)

    # -- Convergence table ----------------------------------------
    log(f"\n{'='*72}")
    log("  CONVERGENCE: N=128 vs N=256")
    log(f"{'='*72}")
    for m0_sq in check_m0:
        key = str(m0_sq)
        r128 = results_128.get(key)
        r256 = results_256.get(key)
        if r128 and r256:
            log(f"\n  m_0^2 = {m0_sq}:")
            log(f"  {'Irrep':>5s}  {'Sig_bub (128)':>14s}  {'Sig_bub (256)':>14s}  "
                f"{'Diff':>12s}  {'m (128)':>12s}  {'m (256)':>12s}")
            log(f"  {'-'*5}  {'-'*14}  {'-'*14}  {'-'*12}  {'-'*12}  {'-'*12}")
            for n in IRREP_ORDER:
                s128 = r128['irreps'][n]['Sigma_bub']
                s256 = r256['irreps'][n]['Sigma_bub']
                m128 = r128['irreps'][n]['m']
                m256 = r256['irreps'][n]['m']
                diff = s256 - s128
                log(f"  {n:>5s}  {s128:>+14.8f}  {s256:>+14.8f}  "
                    f"{diff:>+12.6f}  {m128:>12.8f}  {m256:>12.8f}")

    # -- Splitting analysis ---------------------------------------
    log(f"\n{'='*72}")
    log("  SPLITTING ANALYSIS")
    log(f"{'='*72}")
    for m0_sq in M0_SQ_VALUES:
        sp = analyse_splittings(results_128, m0_sq)
        if sp:
            log(f"\n  m_0^2 = {m0_sq}:  splitting = {sp['splitting']:.6e}  "
                f"({sp['splitting_over_mean']*100:.2f}% of mean)")

    # ==============================================================
    # SUMMARY TABLE  (m_0 = 0)
    # ==============================================================
    log(f"\n{'='*72}")
    log("  MASS SPECTRUM SUMMARY  (m_0 = 0, N = 128)")
    log(f"{'='*72}\n")

    r0 = results_128['0.0']
    m_lightest = r0['m_lightest']

    hdr = (f"  {'Irrep':>5s} | {'Dim':>3s} | {'C2':>3s} | "
           f"{'m^2 (lattice)':>14s} | {'m (lattice)':>12s} | "
           f"{'Ratio':>8s} | {'m_phys (kg)':>14s} | {'Nearest':>10s}")
    log(hdr)
    log(f"  {'-'*len(hdr)}")

    for name in IRREP_ORDER:
        info = IRREP_INFO[name]
        ir = r0['irreps'][name]
        m_phys = ir['m'] * M_PLANCK
        ratio = ir['ratio_to_lightest']

        # Find nearest particle
        best_name, best_log_ratio = '---', 1e30
        for pname, pmass in KNOWN_PARTICLES:
            lr = abs(np.log10(m_phys / pmass)) if m_phys > 0 and pmass > 0 else 1e30
            if lr < best_log_ratio:
                best_log_ratio = lr
                best_name = pname

        log(f"  {name:>5s} | {info['dim']:>3d} | {info['C2']:>3d} | "
            f"{ir['m_sq']:>+14.8f} | {ir['m']:>12.8f} | "
            f"{ratio:>8.4f} | {m_phys:>14.4e} | {best_name:>10s}")

    # -- Bare mass scan -------------------------------------------
    log(f"\n{'='*72}")
    log("  BARE MASS SCAN: mass ratios vs m_0")
    log(f"{'='*72}")
    cols = "  ".join([f"{'m_'+n:>10s}" for n in IRREP_ORDER])
    log(f"\n  {'m_0':>6s}  {'m_0^2':>8s}  {cols}  {'Ratio max/min':>14s}")
    log(f"  {'-'*6}  {'-'*8}  " + "  ".join(['-'*10]*5) + f"  {'-'*14}")

    for m0_sq, m0_lbl in zip(M0_SQ_VALUES, M0_LABELS):
        key = str(m0_sq)
        r = results_128.get(key)
        if not r:
            continue
        masses = [r['irreps'][n]['m'] for n in IRREP_ORDER]
        m_min = min(masses)
        m_max = max(masses)
        ratio = m_max / m_min if m_min > 1e-30 else 0

        mcols = "  ".join([f"{m:>10.6f}" for m in masses])
        log(f"  {m0_lbl:>6s}  {m0_sq:>8.4f}  {mcols}  {ratio:>14.6f}")

    # -- Physical mass comparison ---------------------------------
    log(f"\n{'='*72}")
    log("  PHYSICAL MASS COMPARISON")
    log(f"{'='*72}")
    log(f"  Planck mass:    {M_PLANCK:.4e} kg")
    log(f"  Electron mass:  {M_ELECTRON:.4e} kg  = {M_ELECTRON/M_PLANCK:.4e} m_Pl")
    log(f"  Muon mass:      {M_MUON:.4e} kg  = {M_MUON/M_PLANCK:.4e} m_Pl")
    log(f"  Proton mass:    {M_PROTON:.4e} kg  = {M_PROTON/M_PLANCK:.4e} m_Pl")

    # For m_0 = 0: the lightest channel mass
    if m_lightest > 0:
        m_phys_light = m_lightest * M_PLANCK
        log(f"\n  Lightest channel (m_0=0, N=128):")
        log(f"    m_lattice = {m_lightest:.8f}")
        log(f"    m_phys    = {m_phys_light:.4e} kg")
        log(f"    m / m_e   = {m_phys_light / M_ELECTRON:.4e}")
        log(f"    m / m_Pl  = {m_lightest:.4e}")

    # -- Key mass ratios ------------------------------------------
    log(f"\n  MASS RATIOS between irreps (m_0=0, N=128):")
    for i, n1 in enumerate(IRREP_ORDER):
        for n2 in IRREP_ORDER[i+1:]:
            m1 = r0['irreps'][n1]['m']
            m2 = r0['irreps'][n2]['m']
            if m1 > 1e-30:
                log(f"    m({n2}) / m({n1}) = {m2/m1:.6f}")

    log(f"\n  Known ratios for comparison:")
    log(f"    m_muon / m_electron = {M_MUON/M_ELECTRON:.2f}")
    log(f"    m_tau / m_electron  = {M_TAU/M_ELECTRON:.2f}")
    log(f"    m_proton / m_electron = {M_PROTON/M_ELECTRON:.2f}")

    # -- Energy hierarchy from gauge excitations ------------------
    try:
        oh_path = os.path.join(RESULTS_DIR, 'oh_excitation_spectrum.json')
        with open(oh_path) as f:
            oh_data = json.load(f)
        log(f"\n  Gauge excitation energy ratios (from oh_excitation_spectrum.json):")
        log(f"  A_0=0.5, N=10:")
        h_vals = {}
        for name in IRREP_ORDER:
            key = f"N10_{name}_A0.5"
            if key in oh_data.get('runs', {}):
                h_vals[name] = oh_data['runs'][key].get('H_initial', 0)
        if h_vals:
            h_min = min(h_vals.values())
            for n in IRREP_ORDER:
                if n in h_vals and h_min > 0:
                    log(f"    H({n}) / H(A1g) = {h_vals[n] / h_vals.get('A1g', 1):.4f}")
    except Exception:
        pass

    elapsed = time.time() - t_global
    log(f"\n{'='*72}")
    log(f"  Total wall time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log(f"{'='*72}")

    # ==============================================================
    # SAVE
    # ==============================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'One-loop matter self-energy on FCC in each O_h channel',
            'g_sq': float(G_SQ),
            'm0_sq_values': M0_SQ_VALUES,
            'm_planck_kg': M_PLANCK,
            'm_electron_kg': M_ELECTRON,
        },
        'projector_check': {
            'sum_to_identity_error': float(err),
            'ranks': ranks,
        },
        'grid_128': results_128,
        'grid_256': results_256,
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
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    outpath = os.path.join(RESULTS_DIR, 'matter_field_spectrum.json')
    with open(outpath, 'w') as f:
        json.dump(jsonify(output), f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
