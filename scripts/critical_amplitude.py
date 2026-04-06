#!/usr/bin/env python3
"""
CRITICAL AMPLITUDE — Radiation/matter phase transition.
Find the exact amplitude threshold where excitations become localised.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
N_WORKERS = 14; N_STEPS = 10000

_L_d = None; _L_i = None; _L_p = None; _L_s = None; _pos = None; _nn = None
def _init(Ld, Li, Lp, Ls, pos, nn):
    global _L_d, _L_i, _L_p, _L_s, _pos, _nn
    _L_d = Ld; _L_i = Li; _L_p = Lp; _L_s = Ls; _pos = pos; _nn = nn
def _get_L(): return csr_matrix((_L_d, _L_i, _L_p), shape=_L_s)

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def build_fcc(N):
    a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis]); nn = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box); nd = a / np.sqrt(2)
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]: L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box


def run_excitation(params):
    """Evolve single-node excitation and measure localisation."""
    amp = params['amplitude']
    lam = params.get('lam', -8.005)
    mu = params.get('mu', 0.00582)
    n_comp = params.get('n_comp', 1)
    label = params['label']

    L = _get_L(); pos = _pos; Nn = _nn
    box = np.max(pos[:, 0]) + 0.5
    ci = Nn // 2
    dt2 = DT * DT

    # Initialise
    u = [np.zeros(Nn) for _ in range(n_comp)]
    u[0][ci] = amp  # excite x-component at centre
    u_prev = [c.copy() for c in u]

    # Pre-compute distances from centre
    centre = pos[ci]
    dx = pos - centre
    dx -= box * np.round(dx / box)
    r_from_centre = np.sqrt(np.sum(dx**2, axis=1))

    # Initial energy
    u_sq_0 = sum(c**2 for c in u)
    PE_nl_0 = lam/4 * np.sum(u_sq_0**2) + mu/6 * np.sum(u_sq_0**3)
    PE_h_0 = -0.5 * COUPLING * u[0].dot(L.dot(u[0]))
    E_total_0 = PE_h_0 + PE_nl_0  # KE=0 at t=0

    for step in range(N_STEPS):
        u_sq = sum(c*c for c in u)
        u4 = u_sq * u_sq
        nl_factor = lam * u_sq + mu * u4

        u_next = []
        for c in range(n_comp):
            lap = L.dot(u[c])
            acc = COUPLING * lap + nl_factor * u[c]
            u_n = 2*u[c] - u_prev[c] + dt2*acc - DAMPING*(u[c] - u_prev[c])
            u_next.append(u_n)
        u_prev = u; u = u_next

        if step > 0 and step % 2000 == 0:
            mx = max(np.max(np.abs(c)) for c in u)
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label, 'amplitude': amp,
                        'lam': lam, 'n_comp': n_comp, 'step': step}

    # Final measurements
    fmag = np.sqrt(sum(c**2 for c in u))
    total_energy = float(np.sum(fmag**2))
    peak_centre = float(fmag[ci])
    max_anywhere = float(np.max(fmag))

    # r50: radius containing 50% energy
    order = np.argsort(r_from_centre)
    cum_E = np.cumsum(fmag[order]**2)
    if total_energy > 1e-30:
        half_idx = np.searchsorted(cum_E, 0.5 * total_energy)
        r50 = float(r_from_centre[order[min(half_idx, len(order)-1)]])
    else:
        r50 = box / 2

    # Energy within 2 lattice spacings
    within_2 = r_from_centre < 2.0
    E_within_2 = float(np.sum(fmag[within_2]**2))
    frac_within_2 = E_within_2 / total_energy if total_energy > 1e-30 else 0

    localised = frac_within_2 > 0.25

    return {
        'status': 'ok', 'label': label, 'amplitude': amp,
        'lam': lam, 'mu': mu, 'n_comp': n_comp,
        'peak_centre': peak_centre,
        'peak_retained': peak_centre / amp if amp > 0 else 0,
        'max_anywhere': max_anywhere,
        'r50': r50,
        'frac_within_2': float(frac_within_2),
        'total_energy': total_energy,
        'E_total_0': float(E_total_0),
        'localised': bool(localised),
    }


def main():
    log("=" * 65)
    log("CRITICAL AMPLITUDE — RADIATION/MATTER TRANSITION")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    L, pos, nn, box = build_fcc(10)
    log(f"FCC N=10: {nn} nodes")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 1: Fine sweep
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 1: FINE AMPLITUDE SWEEP (O(1) scalar, lam=-8.005)")
    log(f"{'='*65}")

    amps_step1 = [0.05*i for i in range(1, 21)]  # 0.05 to 1.00
    items = [{'amplitude': a, 'label': f'S1_A={a:.2f}', 'n_comp': 1} for a in amps_step1]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    results_s1 = sorted(pool.imap_unordered(run_excitation, items),
                        key=lambda r: r.get('amplitude', 0))
    pool.close(); pool.join()

    log(f"\n  {'Amp':>6} {'Peak%':>7} {'r50':>6} {'f<2':>6} {'Local':>6}")
    log(f"  {'-'*35}")

    threshold_found = None
    for r in results_s1:
        if r['status'] != 'ok': continue
        ret = r['peak_retained'] * 100
        loc = 'YES' if r['localised'] else 'no'
        log(f"  {r['amplitude']:>6.2f} {ret:>6.1f}% {r['r50']:>6.2f} "
            f"{r['frac_within_2']:>6.3f} {loc:>6}")
        if r['localised'] and threshold_found is None:
            threshold_found = r['amplitude']

    if threshold_found:
        log(f"\n  CRITICAL AMPLITUDE A_c = {threshold_found:.2f}")
        # Find the last non-localised
        last_spread = max((r['amplitude'] for r in results_s1
                          if r['status'] == 'ok' and not r['localised']),
                         default=0)
        log(f"  Transition between {last_spread:.2f} and {threshold_found:.2f}")
    else:
        log(f"\n  No localisation threshold found in range 0.05-1.00")
        threshold_found = 1.0

    # ═══════════════════════════════════════════════════════════════════
    # STEP 2: Convert to physical units
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 2: PHYSICAL UNITS")
    log(f"{'='*65}")

    # Find the critical excitation
    critical = [r for r in results_s1 if r['status'] == 'ok'
                and abs(r['amplitude'] - threshold_found) < 0.01]
    if critical:
        E_c = critical[0]['E_total_0']
    else:
        E_c = 0

    E_PLANCK_GEV = 1.221e19  # GeV
    M_PLANCK_KG = 2.176e-8   # kg

    log(f"  Critical amplitude: A_c = {threshold_found:.2f} (lattice units)")
    log(f"  Energy of critical excitation: E_c = {E_c:.6f} (lattice units)")

    if E_c != 0:
        E_c_GeV = abs(E_c) * E_PLANCK_GEV
        E_c_MeV = E_c_GeV * 1000
        log(f"  E_c = {E_c_GeV:.4e} GeV = {E_c_MeV:.4e} MeV")

        log(f"\n  Comparison to known particles:")
        known = [
            ("Electron", 5.11e-4),
            ("Muon", 0.1057),
            ("Pion", 0.135),
            ("Proton", 0.9383),
            ("W boson", 80.4),
            ("Higgs", 125.1),
            ("Top quark", 173.0),
        ]
        log(f"  {'Particle':>12} {'Mass (GeV)':>12} {'E_c/m':>12}")
        log(f"  {'-'*38}")
        for name, m in known:
            ratio = E_c_GeV / m
            log(f"  {name:>12} {m:>12.4e} {ratio:>12.4e}")

        # What the critical amplitude MEANS:
        # A_c is in units where the Planck field amplitude = 1
        # So A_c = 0.XX means the critical field strength is XX% of Planck
        log(f"\n  A_c = {threshold_found:.2f} Planck field amplitudes")
        log(f"  = {threshold_found * 100:.0f}% of the Planck field strength")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 3: Threshold at different lambda
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 3: THRESHOLD vs LAMBDA")
    log(f"{'='*65}")

    # Test 5 amplitudes near the threshold for each lambda
    bracket_low = max(0.05, threshold_found - 0.2)
    bracket_high = min(2.0, threshold_found + 0.3)
    amps_bracket = np.linspace(bracket_low, bracket_high, 10)

    lambdas_test = [-6.0, -7.0, -9.0, -9.772]
    threshold_vs_lam = {-8.005: threshold_found}

    for lam in lambdas_test:
        mu_scaled = 0.005 * lam / (-6.875)
        items = [{'amplitude': a, 'lam': lam, 'mu': mu_scaled, 'n_comp': 1,
                  'label': f'S3_lam={lam}_A={a:.2f}'} for a in amps_bracket]
        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                              L.shape, pos.copy(), nn))
        res = sorted(pool.imap_unordered(run_excitation, items),
                     key=lambda r: r.get('amplitude', 0))
        pool.close(); pool.join()

        thresh = None
        for r in res:
            if r['status'] == 'ok' and r['localised'] and thresh is None:
                thresh = r['amplitude']

        threshold_vs_lam[lam] = thresh
        log(f"  lam={lam:>7.3f}: threshold = {thresh if thresh else '>'+str(bracket_high)}")

    log(f"\n  THRESHOLD vs LAMBDA:")
    log(f"  {'lambda':>8} {'A_c':>8}")
    log(f"  {'-'*18}")
    for lam in sorted(threshold_vs_lam.keys()):
        ac = threshold_vs_lam[lam]
        log(f"  {lam:>8.3f} {ac:>8.2f}" if ac else f"  {lam:>8.3f}     >2.0")

    # Fit: A_c vs |lambda|
    valid_lam = [(abs(l), t) for l, t in threshold_vs_lam.items() if t is not None]
    if len(valid_lam) >= 3:
        from numpy.polynomial.polynomial import polyfit
        lam_arr = np.array([v[0] for v in valid_lam])
        ac_arr = np.array([v[1] for v in valid_lam])
        # Try power law: A_c = C * |lam|^D
        log_l = np.log(lam_arr); log_a = np.log(ac_arr)
        p = polyfit(log_l, log_a, 1)
        D_exp = float(p[1]); C_coeff = float(np.exp(p[0]))
        log(f"\n  Power law: A_c = {C_coeff:.4f} * |lam|^{D_exp:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 4: O(2) complex field
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 4: O(2) COMPLEX FIELD THRESHOLD")
    log(f"{'='*65}")

    items_o2 = [{'amplitude': a, 'n_comp': 2, 'label': f'S4_O2_A={a:.2f}'}
                for a in amps_step1]
    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    results_o2 = sorted(pool.imap_unordered(run_excitation, items_o2),
                        key=lambda r: r.get('amplitude', 0))
    pool.close(); pool.join()

    log(f"\n  {'Amp':>6} {'Peak%':>7} {'r50':>6} {'f<2':>6} {'Local':>6}")
    log(f"  {'-'*35}")

    threshold_o2 = None
    for r in results_o2:
        if r['status'] != 'ok': continue
        ret = r['peak_retained'] * 100
        loc = 'YES' if r['localised'] else 'no'
        log(f"  {r['amplitude']:>6.2f} {ret:>6.1f}% {r['r50']:>6.2f} "
            f"{r['frac_within_2']:>6.3f} {loc:>6}")
        if r['localised'] and threshold_o2 is None:
            threshold_o2 = r['amplitude']

    log(f"\n  O(2) threshold: {threshold_o2 if threshold_o2 else '>1.0'}")
    log(f"  O(1) threshold: {threshold_found}")
    if threshold_o2 and threshold_found:
        log(f"  Ratio O(2)/O(1): {threshold_o2/threshold_found:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")
    log(f"  Critical amplitude O(1): A_c = {threshold_found:.2f}")
    log(f"  Critical amplitude O(2): A_c = {threshold_o2 if threshold_o2 else '>1.0'}")
    log(f"  Below A_c: excitations SPREAD (radiation)")
    log(f"  Above A_c: excitations LOCALISE (matter/oscillons)")
    log(f"  This is the lattice RADIATION/MATTER phase transition")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'critical_amplitude'},
        'step1_fine_sweep': [{k: v for k, v in r.items()} for r in results_s1],
        'step1_threshold': threshold_found,
        'step2_physical': {
            'E_c_lattice': float(E_c),
            'E_c_GeV': float(E_c_GeV) if E_c != 0 else None,
            'A_c': threshold_found,
        },
        'step3_lambda_dependence': {str(k): v for k, v in threshold_vs_lam.items()},
        'step4_O2': {
            'threshold': threshold_o2,
            'results': [{k: v for k, v in r.items()} for r in results_o2],
        },
    }
    with open('results/critical_amplitude.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("Saved to results/critical_amplitude.json")


if __name__ == '__main__':
    main()
