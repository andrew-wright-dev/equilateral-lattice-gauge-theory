#!/usr/bin/env python3
"""
SPINOR/VECTOR MASS RATIO STABILITY
====================================
Is the O(3)/SU(2) mass ratio constant across lambda values?
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
TOTAL_STEPS = 65536; FFT_N = 16384; N_WORKERS = 14
PHI = (1 + np.sqrt(5)) / 2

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


def run_vector(params):
    """O(3) vector field dispersion."""
    k = params['k']; lam = params['lam']; mu = params['mu']
    direction = np.array(params['direction'], dtype=float)
    direction /= np.linalg.norm(direction)
    label = params['label']; amp = 0.3

    L = _get_L(); pos = _pos; Nn = _nn
    proj = pos @ direction; dt2 = DT * DT
    transient = TOTAL_STEPS - FFT_N

    ux = amp * np.sin(k * proj)
    uy = np.zeros(Nn); uz = np.zeros(Nn)
    ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()

    ci = Nn // 2; ts = np.zeros(FFT_N); rec = 0

    for step in range(TOTAL_STEPS):
        u_sq = ux*ux + uy*uy + uz*uz
        u4 = u_sq * u_sq
        nl = lam * u_sq + mu * u4
        lap_x = L.dot(ux); lap_y = L.dot(uy); lap_z = L.dot(uz)
        ux_n = 2*ux - ux_p + dt2*(COUPLING*lap_x + nl*ux) - DAMPING*(ux-ux_p)
        uy_n = 2*uy - uy_p + dt2*(COUPLING*lap_y + nl*uy) - DAMPING*(uy-uy_p)
        uz_n = 2*uz - uz_p + dt2*(COUPLING*lap_z + nl*uz) - DAMPING*(uz-uz_p)
        ux_p = ux; uy_p = uy; uz_p = uz
        ux = ux_n; uy = uy_n; uz = uz_n
        if step >= transient: ts[rec] = ux[ci]; rec += 1
        if step > 0 and step % 10000 == 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label}

    spec = np.abs(np.fft.rfft(ts * np.hanning(FFT_N))) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    return {'status': 'ok', 'label': label, 'k': float(k),
            'omega': float(freqs[np.argmax(spec[1:])+1]),
            'field': 'O3', 'lam': lam}


def run_spinor(params):
    """SU(2) spinor field dispersion — 2-component complex = 4 real."""
    k = params['k']; lam = params['lam']; mu = params['mu']
    direction = np.array(params['direction'], dtype=float)
    direction /= np.linalg.norm(direction)
    label = params['label']; amp = 0.3

    L = _get_L(); pos = _pos; Nn = _nn
    proj = pos @ direction; dt2 = DT * DT
    transient = TOTAL_STEPS - FFT_N

    # 2-component complex: psi1 = p1r + i*p1i, psi2 = p2r + i*p2i
    p1r = amp * np.sin(k * proj); p1i = np.zeros(Nn)
    p2r = np.zeros(Nn); p2i = amp * np.cos(k * proj)
    p1r_p = p1r.copy(); p1i_p = p1i.copy()
    p2r_p = p2r.copy(); p2i_p = p2i.copy()

    ci = Nn // 2; ts = np.zeros(FFT_N); rec = 0

    for step in range(TOTAL_STEPS):
        psi_sq = p1r*p1r + p1i*p1i + p2r*p2r + p2i*p2i
        nl = lam * psi_sq  # |psi|^2 coupling

        Lp1r = L.dot(p1r); Lp1i = L.dot(p1i)
        Lp2r = L.dot(p2r); Lp2i = L.dot(p2i)

        p1r_n = 2*p1r - p1r_p + dt2*(COUPLING*Lp1r + nl*p1r) - DAMPING*(p1r-p1r_p)
        p1i_n = 2*p1i - p1i_p + dt2*(COUPLING*Lp1i + nl*p1i) - DAMPING*(p1i-p1i_p)
        p2r_n = 2*p2r - p2r_p + dt2*(COUPLING*Lp2r + nl*p2r) - DAMPING*(p2r-p2r_p)
        p2i_n = 2*p2i - p2i_p + dt2*(COUPLING*Lp2i + nl*p2i) - DAMPING*(p2i-p2i_p)

        p1r_p = p1r; p1i_p = p1i; p2r_p = p2r; p2i_p = p2i
        p1r = p1r_n; p1i = p1i_n; p2r = p2r_n; p2i = p2i_n

        if step >= transient: ts[rec] = p1r[ci]; rec += 1
        if step > 0 and step % 10000 == 0:
            mx = max(np.max(np.abs(p1r)), np.max(np.abs(p1i)),
                     np.max(np.abs(p2r)), np.max(np.abs(p2i)))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label}

    spec = np.abs(np.fft.rfft(ts * np.hanning(FFT_N))) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    return {'status': 'ok', 'label': label, 'k': float(k),
            'omega': float(freqs[np.argmax(spec[1:])+1]),
            'field': 'SU2', 'lam': lam}


def fit_mass(results, field_type):
    """Extract mass from dispersion results."""
    ok = sorted([(r['k'], r['omega']) for r in results
                 if r['status'] == 'ok' and r['field'] == field_type])
    if len(ok) < 5:
        return 0.0, ok
    ka = np.array([d[0] for d in ok])
    wa = np.array([d[1] for d in ok])
    c = polyfit(ka**2, wa**2, 2)  # quartic fit
    m = float(np.sqrt(abs(c[0])))
    return m, ok


def main():
    log("=" * 65)
    log("SPINOR/VECTOR MASS RATIO STABILITY")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    L, pos, nn, box = build_fcc(10)
    log(f"FCC N=10: {nn} nodes")

    k_vals = np.linspace(0.3, 1.2, 15)
    lambdas = [-6.0, -7.0, -8.005, -9.0, -9.772]

    # ═══════════════════════════════════════════════════════════════════
    # STEPS 1-3: Mass ratio vs lambda along [100]
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("MASS RATIO vs LAMBDA (along [100])")
    log(f"{'='*65}")

    all_data = []

    for lam in lambdas:
        mu = 0.005 * lam / (-6.875)
        log(f"\n  lambda={lam}, mu={mu:.5f}")

        # Build items for both field types
        items = []
        for k in k_vals:
            items.append({'k': k, 'lam': lam, 'mu': mu, 'direction': [1,0,0],
                          'label': f'V_lam={lam}_k={k:.2f}'})
        for k in k_vals:
            items.append({'k': k, 'lam': lam, 'mu': mu, 'direction': [1,0,0],
                          'label': f'S_lam={lam}_k={k:.2f}'})

        # Run vector and spinor together
        # Split into two pools to use correct worker function
        v_items = [i for i in items if i['label'].startswith('V_')]
        s_items = [i for i in items if i['label'].startswith('S_')]

        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                              L.shape, pos.copy(), nn))
        v_res = list(pool.imap_unordered(run_vector, v_items))
        pool.close(); pool.join()

        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                              L.shape, pos.copy(), nn))
        s_res = list(pool.imap_unordered(run_spinor, s_items))
        pool.close(); pool.join()

        m_vec, _ = fit_mass(v_res, 'O3')
        m_spin, _ = fit_mass(s_res, 'SU2')

        ratio = m_vec / m_spin if m_spin > 0 else 0
        log(f"    m_vector = {m_vec:.6f}")
        log(f"    m_spinor = {m_spin:.6f}")
        log(f"    ratio    = {ratio:.6f}")

        all_data.append({
            'lam': lam, 'mu': mu,
            'm_vector': m_vec, 'm_spinor': m_spin,
            'ratio': ratio,
        })

    # ═══════════════════════════════════════════════════════════════════
    # STEP 4: Ratio analysis
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("RATIO ANALYSIS")
    log(f"{'='*65}")

    log(f"\n  {'lambda':>8} {'m_vec':>10} {'m_spin':>10} {'ratio':>10}")
    log(f"  {'-'*42}")
    ratios = []
    for d in all_data:
        if d['ratio'] > 0:
            log(f"  {d['lam']:>8.3f} {d['m_vector']:>10.6f} {d['m_spinor']:>10.6f} "
                f"{d['ratio']:>10.6f}")
            ratios.append(d['ratio'])

    if ratios:
        mean_ratio = float(np.mean(ratios))
        std_ratio = float(np.std(ratios))
        cv = std_ratio / mean_ratio * 100
        log(f"\n  Mean ratio: {mean_ratio:.6f} +/- {std_ratio:.6f}")
        log(f"  CV (coefficient of variation): {cv:.1f}%")
        log(f"  {'CONSTANT' if cv < 5 else 'VARIABLE'} across lambda values")

        # Compare to geometric predictions
        pred_1 = np.sqrt(3) / np.sqrt(PHI**2 + 1)
        pred_2 = 3.0 / np.pi
        pred_3 = PHI / 2
        pred_4 = np.sqrt(3) / 2
        pred_5 = 2.0 / (1 + PHI)

        log(f"\n  COMPARISON TO GEOMETRIC CONSTANTS:")
        log(f"    Measured ratio:                   {mean_ratio:.6f}")
        log(f"    sqrt(3)/sqrt(phi^2+1) = {pred_1:.6f}  "
            f"(err={abs(mean_ratio-pred_1)/mean_ratio*100:.2f}%)")
        log(f"    3/pi = {pred_2:.6f}  "
            f"(err={abs(mean_ratio-pred_2)/mean_ratio*100:.2f}%)")
        log(f"    phi/2 = {pred_3:.6f}  "
            f"(err={abs(mean_ratio-pred_3)/mean_ratio*100:.2f}%)")
        log(f"    sqrt(3)/2 = {pred_4:.6f}  "
            f"(err={abs(mean_ratio-pred_4)/mean_ratio*100:.2f}%)")
        log(f"    2/(1+phi) = 1/phi = {pred_5:.6f}  "
            f"(err={abs(mean_ratio-pred_5)/mean_ratio*100:.2f}%)")
        log(f"    3/4 = {0.75:.6f}  "
            f"(err={abs(mean_ratio-0.75)/mean_ratio*100:.2f}%)")
        log(f"    N_vec/N_spin = 3/4 = 0.75  (component count ratio)")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 5: Direction dependence at lambda=-8.005
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("DIRECTION DEPENDENCE (lambda=-8.005)")
    log(f"{'='*65}")

    lam_dir = -8.005; mu_dir = 0.00582
    directions = {"[100]": [1,0,0], "[110]": [1,1,0], "[111]": [1,1,1]}
    dir_data = []

    for dir_name, dir_vec in directions.items():
        v_items = [{'k': k, 'lam': lam_dir, 'mu': mu_dir, 'direction': dir_vec,
                    'label': f'V_{dir_name}_k={k:.2f}'} for k in k_vals]
        s_items = [{'k': k, 'lam': lam_dir, 'mu': mu_dir, 'direction': dir_vec,
                    'label': f'S_{dir_name}_k={k:.2f}'} for k in k_vals]

        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                              L.shape, pos.copy(), nn))
        v_res = list(pool.imap_unordered(run_vector, v_items))
        pool.close(); pool.join()

        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                              L.shape, pos.copy(), nn))
        s_res = list(pool.imap_unordered(run_spinor, s_items))
        pool.close(); pool.join()

        m_v, _ = fit_mass(v_res, 'O3')
        m_s, _ = fit_mass(s_res, 'SU2')
        ratio = m_v / m_s if m_s > 0 else 0
        log(f"  {dir_name}: m_vec={m_v:.6f}, m_spin={m_s:.6f}, ratio={ratio:.6f}")
        dir_data.append({'direction': dir_name, 'm_vector': m_v,
                         'm_spinor': m_s, 'ratio': ratio})

    if dir_data:
        dir_ratios = [d['ratio'] for d in dir_data if d['ratio'] > 0]
        if dir_ratios:
            log(f"\n  Direction ratios: {[f'{r:.4f}' for r in dir_ratios]}")
            log(f"  Mean: {np.mean(dir_ratios):.6f}, Std: {np.std(dir_ratios):.6f}")
            log(f"  Direction-{'INDEPENDENT' if np.std(dir_ratios)/np.mean(dir_ratios) < 0.05 else 'DEPENDENT'}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'mass_ratio_stability'},
        'lambda_sweep': all_data,
        'ratio_analysis': {
            'mean': float(mean_ratio) if ratios else 0,
            'std': float(std_ratio) if ratios else 0,
            'cv_percent': float(cv) if ratios else 0,
            'is_constant': cv < 5 if ratios else False,
        },
        'direction_dependence': dir_data,
    }
    with open('results/mass_ratio_stability.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/mass_ratio_stability.json")


if __name__ == '__main__':
    main()
