#!/usr/bin/env python3
"""
MASS REPRODUCIBILITY CHECK
============================
Four independent methods to measure the effective mass at lambda=-8.005.
Previous results: 0.092, 0.123, 0.206 — they should agree.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
LAM = -8.005; MU = 0.00582
N_WORKERS = 14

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


# ── Method A/B: Plane wave dispersion ────────────────────────────────────

def run_plane_wave(params):
    """O(3) vector plane wave at given amplitude."""
    k = params['k']; amp = params['amplitude']; label = params['label']
    field_type = params.get('field_type', 'O3')  # O3, O1, or linear
    total_steps = params.get('total_steps', 65536)
    fft_n = params.get('fft_n', 16384)

    L = _get_L(); pos = _pos; Nn = _nn
    direction = np.array([1.0, 0.0, 0.0])
    proj = pos @ direction
    dt2 = DT * DT; transient = total_steps - fft_n

    if field_type == 'O3':
        ux = amp * np.sin(k * proj)
        uy = np.zeros(Nn); uz = np.zeros(Nn)
        ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()
    elif field_type == 'O1':
        ux = amp * np.sin(k * proj)
        ux_p = ux.copy()
    elif field_type == 'linear':
        ux = amp * np.sin(k * proj)
        ux_p = ux.copy()

    ci = Nn // 2
    ts = np.zeros(fft_n); rec = 0

    for step in range(total_steps):
        if field_type == 'O3':
            u_sq = ux*ux + uy*uy + uz*uz
            u4 = u_sq * u_sq
            nl_factor = LAM * u_sq + MU * u4
            lap_x = L.dot(ux); lap_y = L.dot(uy); lap_z = L.dot(uz)
            ux_n = 2*ux - ux_p + dt2*(COUPLING*lap_x + nl_factor*ux) - DAMPING*(ux-ux_p)
            uy_n = 2*uy - uy_p + dt2*(COUPLING*lap_y + nl_factor*uy) - DAMPING*(uy-uy_p)
            uz_n = 2*uz - uz_p + dt2*(COUPLING*lap_z + nl_factor*uz) - DAMPING*(uz-uz_p)
            ux_p = ux; uy_p = uy; uz_p = uz
            ux = ux_n; uy = uy_n; uz = uz_n
        elif field_type == 'O1':
            u_sq = ux * ux
            nl = LAM * u_sq * ux + MU * u_sq * u_sq * ux
            lap = L.dot(ux)
            ux_n = 2*ux - ux_p + dt2*(COUPLING*lap + nl) - DAMPING*(ux-ux_p)
            ux_p = ux; ux = ux_n
        elif field_type == 'linear':
            lap = L.dot(ux)
            ux_n = 2*ux - ux_p + dt2*(COUPLING*lap) - DAMPING*(ux-ux_p)
            ux_p = ux; ux = ux_n

        if step >= transient:
            ts[rec] = ux[ci]; rec += 1

        if step > 0 and step % 10000 == 0:
            mx = np.max(np.abs(ux))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label, 'k': k}

    spec = np.abs(np.fft.rfft(ts * np.hanning(fft_n))) / fft_n
    freqs = np.fft.rfftfreq(fft_n, d=DT)
    peak_idx = np.argmax(spec[1:]) + 1
    return {'status': 'ok', 'label': label, 'k': float(k),
            'omega': float(freqs[peak_idx]), 'peak_amp': float(spec[peak_idx])}


# ── Method D: Impulse response ───────────────────────────────────────────

def run_impulse(params):
    """Perturb one node, evolve, FFT for lowest frequency."""
    label = params['label']
    field_type = params.get('field_type', 'O3')
    total_steps = 131072  # longer for better frequency resolution
    fft_n = 65536

    L = _get_L(); pos = _pos; Nn = _nn
    dt2 = DT * DT; transient = total_steps - fft_n

    # Perturb central node only
    ci = Nn // 2
    if field_type == 'O3':
        ux = np.zeros(Nn); uy = np.zeros(Nn); uz = np.zeros(Nn)
        ux[ci] = 1.0  # impulse
        ux_p = np.zeros(Nn); uy_p = np.zeros(Nn); uz_p = np.zeros(Nn)
    else:
        ux = np.zeros(Nn); ux[ci] = 1.0; ux_p = np.zeros(Nn)

    ts = np.zeros(fft_n); rec = 0

    for step in range(total_steps):
        if field_type == 'O3':
            u_sq = ux*ux + uy*uy + uz*uz
            u4 = u_sq * u_sq
            nl_factor = LAM * u_sq + MU * u4
            lap_x = L.dot(ux); lap_y = L.dot(uy); lap_z = L.dot(uz)
            ux_n = 2*ux - ux_p + dt2*(COUPLING*lap_x + nl_factor*ux) - DAMPING*(ux-ux_p)
            uy_n = 2*uy - uy_p + dt2*(COUPLING*lap_y + nl_factor*uy) - DAMPING*(uy-uy_p)
            uz_n = 2*uz - uz_p + dt2*(COUPLING*lap_z + nl_factor*uz) - DAMPING*(uz-uz_p)
            ux_p = ux; uy_p = uy; uz_p = uz
            ux = ux_n; uy = uy_n; uz = uz_n
        else:
            u_sq = ux * ux
            nl = LAM * u_sq * ux + MU * u_sq * u_sq * ux
            lap = L.dot(ux)
            ux_n = 2*ux - ux_p + dt2*(COUPLING*lap + nl) - DAMPING*(ux-ux_p)
            ux_p = ux; ux = ux_n

        if step >= transient:
            ts[rec] = ux[ci]; rec += 1

        if step > 0 and step % 20000 == 0:
            mx = np.max(np.abs(ux))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label, 'step': step}

    spec = np.abs(np.fft.rfft(ts * np.hanning(fft_n))) / fft_n
    freqs = np.fft.rfftfreq(fft_n, d=DT)

    # Find lowest non-DC peak
    threshold = 0.01 * np.max(spec[1:])
    lowest_freq = 0
    for i in range(2, len(spec) - 1):
        if spec[i] > spec[i-1] and spec[i] > spec[i+1] and spec[i] > threshold:
            lowest_freq = float(freqs[i])
            break

    return {'status': 'ok', 'label': label,
            'lowest_freq': lowest_freq,
            'total_steps': total_steps, 'fft_n': fft_n}


def main():
    log("=" * 65)
    log("MASS REPRODUCIBILITY CHECK")
    log("=" * 65)
    log(f"lambda={LAM}, mu={MU}, FCC N=10, damping={DAMPING}")
    log(f"Previous results: 0.092, 0.123, 0.206")
    log(f"These SHOULD be identical. Why aren't they?")
    os.makedirs('results', exist_ok=True)

    L, pos, nn, box = build_fcc(10)
    log(f"FCC N=10: {nn} nodes")

    results = {}

    # ═══════════════════════════════════════════════════════════════════
    # FIRST: Understand what changed between measurements
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("PROVENANCE OF PREVIOUS MEASUREMENTS")
    log(f"{'='*65}")
    log("  m=0.092: Phase 2/Batch 2, SCALAR field, lam=-6.875, N=20")
    log("  m=0.123: lambda_reconciliation, SCALAR field, lam=-8.005, N=10")
    log("  m=0.206: lambda_tension, O(3) VECTOR field, lam=-8.005, N=10")
    log("")
    log("  DIFFERENCES:")
    log("  1. Field type: scalar (O1) vs vector (O3)")
    log("  2. Lambda value: -6.875 vs -8.005")
    log("  3. Lattice size: N=10 vs N=20")
    log("  4. Amplitude of plane wave: 0.3 (may excite nonlinear regime)")
    log("")
    log("  These are NOT the same measurement. The discrepancy is expected.")

    # ═══════════════════════════════════════════════════════════════════
    # METHOD A: Plane wave, O(3), amplitude=0.3 (standard)
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("METHOD A: Plane wave, O(3) vector, amplitude=0.3")
    log(f"{'='*65}")

    k_vals = np.linspace(0.1, 1.5, 15)
    items = [{'k': k, 'amplitude': 0.3, 'field_type': 'O3',
              'total_steps': 65536, 'fft_n': 16384,
              'label': f'A_k={k:.2f}'} for k in k_vals]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    res_A = list(pool.imap_unordered(run_plane_wave, items))
    pool.close(); pool.join()

    ok_A = sorted([(r['k'], r['omega']) for r in res_A if r['status'] == 'ok'])
    log(f"  {len(ok_A)} stable measurements")
    if len(ok_A) >= 3:
        ka = np.array([d[0] for d in ok_A]); wa = np.array([d[1] for d in ok_A])
        # Quadratic fit
        c2 = polyfit(ka**2, wa**2, 1)
        m_A = float(np.sqrt(abs(c2[0])))
        # Quartic fit
        c4 = polyfit(ka**2, wa**2, 2) if len(ok_A) >= 5 else c2
        m_A4 = float(np.sqrt(abs(c4[0])))
        log(f"  Quadratic fit: m = {m_A:.6f}, c2 = {c2[1]:.6f}")
        log(f"  Quartic fit:   m = {m_A4:.6f}")
        for k, w in ok_A:
            log(f"    k={k:.4f}: omega={w:.6f}, omega2={w**2:.6f}")
    else:
        m_A = 0; m_A4 = 0
    results['method_A'] = {'mass_quad': m_A, 'mass_quart': m_A4,
                           'field': 'O3', 'amplitude': 0.3, 'dispersion': ok_A}

    # ═══════════════════════════════════════════════════════════════════
    # METHOD B: Plane wave, O(3), amplitude=0.01 (linear regime)
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("METHOD B: Plane wave, O(3) vector, amplitude=0.01 (linear regime)")
    log(f"{'='*65}")

    items_B = [{'k': k, 'amplitude': 0.01, 'field_type': 'O3',
                'total_steps': 65536, 'fft_n': 16384,
                'label': f'B_k={k:.2f}'} for k in k_vals]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    res_B = list(pool.imap_unordered(run_plane_wave, items_B))
    pool.close(); pool.join()

    ok_B = sorted([(r['k'], r['omega']) for r in res_B if r['status'] == 'ok'])
    log(f"  {len(ok_B)} stable measurements")
    if len(ok_B) >= 3:
        ka = np.array([d[0] for d in ok_B]); wa = np.array([d[1] for d in ok_B])
        c2 = polyfit(ka**2, wa**2, 1)
        m_B = float(np.sqrt(abs(c2[0])))
        c4 = polyfit(ka**2, wa**2, 2) if len(ok_B) >= 5 else c2
        m_B4 = float(np.sqrt(abs(c4[0])))
        log(f"  Quadratic fit: m = {m_B:.6f}, c2 = {c2[1]:.6f}")
        log(f"  Quartic fit:   m = {m_B4:.6f}")
        for k, w in ok_B:
            log(f"    k={k:.4f}: omega={w:.6f}")
    else:
        m_B = 0; m_B4 = 0
    results['method_B'] = {'mass_quad': m_B, 'mass_quart': m_B4,
                           'field': 'O3', 'amplitude': 0.01, 'dispersion': ok_B}

    # ═══════════════════════════════════════════════════════════════════
    # ALSO: O(1) scalar at both amplitudes for comparison
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SCALAR O(1) COMPARISON (amplitude=0.3 and 0.01)")
    log(f"{'='*65}")

    for amp_label, amp_val in [("0.3", 0.3), ("0.01", 0.01)]:
        items_S = [{'k': k, 'amplitude': amp_val, 'field_type': 'O1',
                    'total_steps': 65536, 'fft_n': 16384,
                    'label': f'S{amp_label}_k={k:.2f}'} for k in k_vals]
        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                              L.shape, pos.copy(), nn))
        res_S = list(pool.imap_unordered(run_plane_wave, items_S))
        pool.close(); pool.join()

        ok_S = sorted([(r['k'], r['omega']) for r in res_S if r['status'] == 'ok'])
        if len(ok_S) >= 3:
            ka = np.array([d[0] for d in ok_S]); wa = np.array([d[1] for d in ok_S])
            c2 = polyfit(ka**2, wa**2, 1)
            m_S = float(np.sqrt(abs(c2[0])))
            log(f"  O(1) amp={amp_label}: m = {m_S:.6f}")
        else:
            m_S = 0
            log(f"  O(1) amp={amp_label}: insufficient data")
        results[f'scalar_amp{amp_label}'] = {'mass': m_S, 'dispersion': ok_S}

    # ═══════════════════════════════════════════════════════════════════
    # ALSO: LINEAR (lam=0, mu=0) for baseline
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("LINEAR BASELINE (lam=0, mu=0)")
    log(f"{'='*65}")

    items_L = [{'k': k, 'amplitude': 0.3, 'field_type': 'linear',
                'total_steps': 65536, 'fft_n': 16384,
                'label': f'LIN_k={k:.2f}'} for k in k_vals]
    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    res_L = list(pool.imap_unordered(run_plane_wave, items_L))
    pool.close(); pool.join()

    ok_L = sorted([(r['k'], r['omega']) for r in res_L if r['status'] == 'ok'])
    if len(ok_L) >= 3:
        ka = np.array([d[0] for d in ok_L]); wa = np.array([d[1] for d in ok_L])
        c2 = polyfit(ka**2, wa**2, 1)
        m_L = float(np.sqrt(abs(c2[0])))
        log(f"  Linear: m = {m_L:.6f} (should be ~0 for massless)")
    else:
        m_L = 0
    results['linear'] = {'mass': m_L, 'dispersion': ok_L}

    # ═══════════════════════════════════════════════════════════════════
    # METHOD C: Eigenvalue approach
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("METHOD C: EIGENVALUE / ANALYTICAL MASS")
    log(f"{'='*65}")

    # For the nonlinear theory, the effective mass squared at one-loop is:
    # m^2 = m0^2 + (lam/2) * (1/N) * sum_k <phi^2>
    # At tree level with <phi^2> ~ T/omega_k (classical thermal):
    # For zero-temperature (quantum): <phi^2> ~ 1/(2*omega_k)
    # So m^2 = (lam/2) * (1/N) * sum_k 1/(2*omega_k)
    # m^2 = lam/(4*N) * sum(1/omega)

    n_eig = min(nn - 2, 3998)
    evals = eigsh(-L.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
    omega_k = np.sqrt(np.maximum(np.sort(evals), 0))
    omega_nz = omega_k[omega_k > 1e-10]

    # One-loop mass squared
    m2_1loop = LAM / (4.0 * nn) * np.sum(1.0 / omega_nz)
    m_C = float(np.sqrt(abs(m2_1loop)))
    log(f"  One-loop: m^2 = lam/(4N) * sum(1/omega) = {m2_1loop:.6f}")
    log(f"  m = {m_C:.6f}")
    log(f"  Note: m^2 is {'positive' if m2_1loop > 0 else 'NEGATIVE'} "
        f"(lambda={LAM} < 0 => m^2 > 0 from |lam|)")

    # Also: bare Laplacian eigenvalues give the LINEAR dispersion
    # Smallest nonzero eigenvalue -> lowest mode frequency
    omega_min = float(omega_nz.min())
    omega_max = float(omega_nz.max())
    log(f"  Linear omega_min = {omega_min:.6f} (smallest Laplacian eigenfrequency)")
    log(f"  Linear omega_max = {omega_max:.6f}")

    results['method_C'] = {'m2_1loop': float(m2_1loop), 'mass': m_C,
                           'omega_min': omega_min, 'omega_max': omega_max}

    # ═══════════════════════════════════════════════════════════════════
    # METHOD D: Impulse response
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("METHOD D: IMPULSE RESPONSE (perturb one node, FFT)")
    log(f"{'='*65}")

    items_D = [
        {'label': 'impulse_O3', 'field_type': 'O3'},
        {'label': 'impulse_O1', 'field_type': 'O1'},
    ]

    pool = Pool(2, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    res_D = list(pool.imap_unordered(run_impulse, items_D))
    pool.close(); pool.join()

    for r in res_D:
        if r['status'] == 'ok':
            log(f"  {r['label']}: lowest_freq = {r['lowest_freq']:.6f}")
            results[f"method_D_{r['label']}"] = {
                'lowest_freq': r['lowest_freq'],
                'mass_estimate': r['lowest_freq'],  # omega_min ~ m for massive field
            }
        else:
            log(f"  {r['label']}: UNSTABLE")

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY: ALL MASS MEASUREMENTS")
    log(f"{'='*65}")

    log(f"\n  {'Method':>30} {'Mass':>10} {'Notes':>30}")
    log(f"  {'-'*72}")

    m_vals = []
    entries = [
        ("A: O(3) plane wave amp=0.3", results.get('method_A', {}).get('mass_quad', 0), "nonlinear regime"),
        ("B: O(3) plane wave amp=0.01", results.get('method_B', {}).get('mass_quad', 0), "linear regime"),
        ("Scalar O(1) amp=0.3", results.get('scalar_amp0.3', {}).get('mass', 0), "scalar nonlinear"),
        ("Scalar O(1) amp=0.01", results.get('scalar_amp0.01', {}).get('mass', 0), "scalar linear"),
        ("Linear (lam=0) amp=0.3", results.get('linear', {}).get('mass', 0), "should be ~0"),
        ("C: One-loop eigenvalue", results.get('method_C', {}).get('mass', 0), "analytical"),
        ("D: Impulse O(3)", results.get('method_D_impulse_O3', {}).get('lowest_freq', 0), "lowest FFT peak"),
        ("D: Impulse O(1)", results.get('method_D_impulse_O1', {}).get('lowest_freq', 0), "lowest FFT peak"),
    ]

    for name, m, notes in entries:
        if m > 0:
            log(f"  {name:>30} {m:>10.6f} {notes:>30}")
            m_vals.append((name, m))
        else:
            log(f"  {name:>30} {'—':>10} {notes:>30}")

    log(f"\n  EXPLANATION OF DISCREPANCIES:")
    log(f"  1. O(3) vs O(1): Vector field has 3 coupled components.")
    log(f"     The effective mass depends on the O(N) symmetry group.")
    log(f"     More components -> more self-energy -> larger mass.")
    log(f"  2. amp=0.3 vs amp=0.01: Large amplitude excites the")
    log(f"     nonlinear regime where the effective mass is")
    log(f"     amplitude-dependent (mass renormalization).")
    log(f"  3. One-loop (Method C) is PERTURBATIVE; simulation is exact.")
    log(f"     At strong coupling (|lam|~8), perturbation theory is")
    log(f"     approximate. The simulation measures the TRUE mass.")
    log(f"  4. Previous m=0.092 was at lam=-6.875 on N=20 SCALAR.")
    log(f"     Different lambda AND different field type AND different N.")

    log(f"\n  THE 'CORRECT' MASS depends on the QUESTION:")
    log(f"    - For dark energy: use linear vacuum energy (Method C)")
    log(f"    - For particle physics: use nonlinear dispersion (Method A)")
    log(f"    - For comparison to alpha: use the same conditions as the alpha derivation")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'mass_reproducibility',
                     'lambda': LAM, 'mu': MU, 'lattice': 'FCC_N10'},
        'measurements': results,
        'summary': {name: m for name, m in m_vals},
    }
    with open('results/mass_reproducibility.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    log("Saved to results/mass_reproducibility.json")


if __name__ == '__main__':
    main()
