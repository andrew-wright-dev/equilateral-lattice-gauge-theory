#!/usr/bin/env python3
"""
Fine Lambda Sweep
=================
Fine sweep around lambda=-8.0 on FCC lattice to find exact lambda where
effective mass matches m_target = pi/(5*phi^4).

Sweep: lambda from -7.90 to -8.30 in steps of 0.005 (81 values)
Method: identical to alpha_lambda_derivation.py
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json
import math
import time
import os
from datetime import datetime

# ======================================================================
# CONSTANTS
# ======================================================================

PHI = (1 + np.sqrt(5)) / 2
PHI4 = PHI ** 4
M_TARGET = np.pi / (5 * PHI4)

# ======================================================================
# SIMULATION PARAMETERS (copied from alpha_lambda_derivation.py)
# ======================================================================

N_CELLS = 10
DT = 0.005
C_SQ = 1.0
DAMPING = 5e-6
AMP_RANDOM = 0.01
AMP_WAVE = 0.3
TOTAL_STEPS = 65536
FFT_N = 16384
N_SAMPLE = 50
N_K = 10
N_WORKERS = 14
PW_STEPS = 65536

LAMBDA_VALUES = np.linspace(-7.90, -8.30, 81)
RESULTS_DIR = os.path.join("lattice_project", "results")

# ======================================================================
# MULTIPROCESSING GLOBALS
# ======================================================================

_w = {}

def _init_worker(Ld, Li, Lp, Ls, pos, si, Nn):
    _w['L'] = csr_matrix((Ld, Li, Lp), shape=Ls)
    _w['pos'] = pos
    _w['si'] = si
    _w['Nn'] = Nn

# ======================================================================
# LATTICE
# ======================================================================

def build_fcc_lattice(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N * a
    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)
    return positions, neighbours, N_nodes

def build_laplacian(neighbours, N_nodes):
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)

# ======================================================================
# FREQUENCY MEASUREMENT
# ======================================================================

def measure_freq(signal, dt):
    """Dominant frequency (cycles/time) from FFT."""
    N = len(signal)
    window = np.hanning(N)
    spec = np.abs(np.fft.rfft(signal * window)) / N
    freqs = np.fft.rfftfreq(N, d=dt)  # cycles/time (NOT angular)
    peak_idx = np.argmax(spec[1:]) + 1
    if spec[peak_idx] < 1e-20:
        return float('nan')
    if 1 < peak_idx < len(spec) - 1:
        a = np.log(max(spec[peak_idx-1], 1e-30))
        b = np.log(spec[peak_idx])
        c = np.log(max(spec[peak_idx+1], 1e-30))
        d = a - 2*b + c
        p = 0.5*(a - c)/d if abs(d) > 1e-30 else 0.0
        f_peak = freqs[peak_idx] + p*(freqs[1] - freqs[0])
    else:
        f_peak = freqs[peak_idx]
    return float(f_peak)

# ======================================================================
# WORKER
# ======================================================================

def process_lambda(lam):
    L = _w['L']; pos = _w['pos']; si = _w['si']; Nn = _w['Nn']
    dt2 = DT*DT
    mu = 0.005 * lam / (-6.875)
    t0 = time.time()

    # -- THERMAL RUN --
    rng = np.random.RandomState(int(abs(lam)*10000) + 42)
    ux = rng.randn(Nn)*AMP_RANDOM
    uy = rng.randn(Nn)*AMP_RANDOM
    uz = rng.randn(Nn)*AMP_RANDOM
    ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()

    M = len(si); transient = TOTAL_STEPS - FFT_N
    ts = np.zeros((3, M, FFT_N)); rec = 0

    for step in range(TOTAL_STEPS):
        u_sq = ux*ux + uy*uy + uz*uz
        nl = lam*u_sq + mu*(u_sq*u_sq)
        ux_n = 2*ux - ux_p + dt2*(C_SQ*L.dot(ux) + nl*ux) - DAMPING*(ux - ux_p)
        uy_n = 2*uy - uy_p + dt2*(C_SQ*L.dot(uy) + nl*uy) - DAMPING*(uy - uy_p)
        uz_n = 2*uz - uz_p + dt2*(C_SQ*L.dot(uz) + nl*uz) - DAMPING*(uz - uz_p)
        ux_p, ux = ux, ux_n; uy_p, uy = uy, uy_n; uz_p, uz = uz, uz_n
        if step >= transient:
            ts[0,:,rec] = ux[si]; ts[1,:,rec] = uy[si]; ts[2,:,rec] = uz[si]
            rec += 1
        if step % 10000 == 0 and step > 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            if np.isnan(mx) or mx > 1e6:
                return {'lambda': float(lam), 'status': 'thermal_unstable',
                        'mass': None, 'mass_squared': None, 'c_eff_squared': None}

    thermal_freqs = []
    for comp in range(3):
        for k in range(M):
            f = measure_freq(ts[comp, k, :], DT)
            if not np.isnan(f) and f > 0:
                thermal_freqs.append(float(f))
    rms = float(np.sqrt(np.mean(ux**2 + uy**2 + uz**2)))

    del ts

    # -- PLANE WAVE DISPERSION --
    box = float(N_CELLS)
    k_vals = [2*np.pi*n/box for n in range(1, N_K+1)]
    omegas = []

    for k_val in k_vals:
        ux = AMP_WAVE * np.sin(k_val * pos[:,0])
        uy = np.zeros(Nn); uz = np.zeros(Nn)
        ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()

        sig = np.abs(np.sin(k_val * pos[:,0]))
        ci = int(np.argmax(sig))
        transient_pw = PW_STEPS - FFT_N
        ts_pw = np.zeros(FFT_N); rec_pw = 0; unstable = False

        for step in range(PW_STEPS):
            u_sq = ux*ux + uy*uy + uz*uz
            nl = lam*u_sq + mu*(u_sq*u_sq)
            ux_n = 2*ux - ux_p + dt2*(C_SQ*L.dot(ux) + nl*ux) - DAMPING*(ux - ux_p)
            uy_n = 2*uy - uy_p + dt2*(C_SQ*L.dot(uy) + nl*uy) - DAMPING*(uy - uy_p)
            uz_n = 2*uz - uz_p + dt2*(C_SQ*L.dot(uz) + nl*uz) - DAMPING*(uz - uz_p)
            ux_p, ux = ux, ux_n; uy_p, uy = uy, uy_n; uz_p, uz = uz, uz_n
            if step >= transient_pw:
                ts_pw[rec_pw] = ux[ci]; rec_pw += 1
            if step % 10000 == 0 and step > 0:
                mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
                if np.isnan(mx) or mx > 1e6:
                    unstable = True; break

        if unstable:
            omegas.append(None); continue

        f = measure_freq(ts_pw, DT)
        omegas.append(f if not np.isnan(f) and f > 0 else None)

    # -- FIT DISPERSION f^2 = m^2 + c2*k^2 + c4*k^4 --
    N_K_FIT = 7
    k_arr = np.array(k_vals[:N_K_FIT])
    f_arr = np.array([o if o is not None else np.nan for o in omegas[:N_K_FIT]])
    valid = ~np.isnan(f_arr) & (f_arr > 0)

    mass = None; m_sq = None; c_eff_sq = None; fit_r2 = None; c4 = None

    if np.sum(valid) >= 4:
        k_v = k_arr[valid]; f_v = f_arr[valid]
        f2 = f_v**2; k2 = k_v**2
        try:
            coeffs = np.polyfit(k2, f2, 2)  # [c4_coeff, c2_coeff, m2_coeff]
            c4 = float(coeffs[0])
            c_eff_sq = float(coeffs[1])
            m_sq = float(coeffs[2])
            mass = float(np.sqrt(max(0, m_sq)))
            pred = np.polyval(coeffs, k2)
            ss_res = np.sum((f2 - pred)**2)
            ss_tot = np.sum((f2 - np.mean(f2))**2)
            fit_r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else 0.0
        except Exception:
            pass

    elapsed = time.time() - t0
    disp = [(float(k), o) for k, o in zip(k_vals, omegas)]

    return {
        'lambda': float(lam), 'mu': float(mu), 'status': 'ok',
        'mass': mass, 'mass_squared': m_sq,
        'c_eff_squared': c_eff_sq, 'c4': c4, 'fit_r2': fit_r2,
        'dispersion': disp,
        'thermal_n_peaks': len(thermal_freqs),
        'thermal_freq_min': float(min(thermal_freqs)) if thermal_freqs else None,
        'thermal_freq_median': float(np.median(thermal_freqs)) if thermal_freqs else None,
        'rms_amplitude': rms,
        'elapsed_seconds': round(elapsed, 1),
    }

# ======================================================================
# JSON HELPERS
# ======================================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return super().default(obj)

def clean_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    return obj

def log(msg):
    print("[%s] %s" % (datetime.now().strftime('%H:%M:%S'), msg), flush=True)

# ======================================================================
# MAIN
# ======================================================================

def main():
    log("=" * 70)
    log("FINE LAMBDA SWEEP")
    log("=" * 70)
    log("phi = %.10f,  phi^4 = %.10f" % (PHI, PHI4))
    log("m_target = pi/(5*phi^4) = %.6f" % M_TARGET)
    log("Lambda sweep: %.3f to %.3f, %d values (step=0.005)" % (
        LAMBDA_VALUES[0], LAMBDA_VALUES[-1], len(LAMBDA_VALUES)))
    log("FCC N=%d, %d nodes, %d workers" % (N_CELLS, 4*N_CELLS**3, N_WORKERS))
    log("Thermal: %d steps, amp=%.3f" % (TOTAL_STEPS, AMP_RANDOM))
    log("Plane waves: %d steps, amp=%.1f, %d k-values" % (PW_STEPS, AMP_WAVE, N_K))
    log("")

    # Build lattice
    log("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes = build_fcc_lattice(N_CELLS)
    log("  %d nodes, %.1fs" % (N_nodes, time.time()-t0))

    log("Building Laplacian...")
    t0 = time.time()
    L = build_laplacian(neighbours, N_nodes)
    log("  nnz=%d, %.1fs" % (L.nnz, time.time()-t0))

    rng = np.random.default_rng(42)
    interior = [i for i in range(N_nodes) if len(neighbours[i]) == 12]
    sample_idx = np.array(rng.choice(interior, size=min(N_SAMPLE, len(interior)),
                                     replace=False))
    log("  Sample nodes: %d" % len(sample_idx))
    log("")

    # ================================================================
    # LAMBDA SWEEP
    # ================================================================
    log("=" * 70)
    log("RUNNING FINE LAMBDA SWEEP")
    log("=" * 70)

    n_total = len(LAMBDA_VALUES)

    pool = Pool(processes=N_WORKERS, initializer=_init_worker,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, positions.copy(), sample_idx.copy(), N_nodes))

    results = []
    t_start = time.time()

    for result in pool.imap_unordered(process_lambda, LAMBDA_VALUES):
        results.append(result)
        n = len(results)
        lam = result['lambda']
        if result['status'] == 'ok' and result['mass'] is not None:
            m = result['mass']
            err = abs(m - M_TARGET)/M_TARGET*100
            star = " ***" if err < 2 else ""
            log("  [%2d/%d] lam=%8.3f: m=%.6f c2=%.4f R2=%.4f err=%.2f%%%s" % (
                n, n_total, lam, m, result['c_eff_squared'], result['fit_r2'], err, star))
        else:
            log("  [%2d/%d] lam=%8.3f: %s" % (n, n_total, lam, result['status']))
        if n % N_WORKERS == 0 and n < n_total:
            el = time.time() - t_start
            log("    ETA: %.0fs" % ((n_total-n)*el/n))

    pool.close(); pool.join()
    sweep_time = time.time() - t_start
    log("")
    log("Sweep complete: %.1fs" % sweep_time)

    results.sort(key=lambda r: r['lambda'])
    ok = [r for r in results if r['status'] == 'ok' and r['mass'] is not None]
    if not ok:
        log("ERROR: No valid results!")
        return

    best = min(ok, key=lambda r: abs(r['mass'] - M_TARGET))
    lam_opt = best['lambda']
    m_best = best['mass']
    m_err = abs(m_best - M_TARGET) / M_TARGET

    # ================================================================
    # RESULTS
    # ================================================================
    log("")
    log("=" * 70)
    log("FINE LAMBDA SWEEP RESULTS")
    log("=" * 70)
    log("")
    log("Target mass:    m_target = %.6f" % M_TARGET)
    log("Optimal lambda: %.3f" % lam_opt)
    log("Mass at optimum: %.6f" % m_best)
    log("Error vs target: %.4f%%" % (m_err * 100))
    log("c_eff^2 at opt:  %.6f" % best['c_eff_squared'])
    log("R^2 at opt:      %.6f" % best['fit_r2'])
    log("")

    offset = lam_opt - (-8.000)
    if abs(offset) < 0.001:
        log("The optimum IS lambda = -8.000 (offset = %.4f)" % offset)
    else:
        log("The optimum is OFFSET from -8.000 by %.3f (lambda_opt = %.3f)" % (
            offset, lam_opt))

    log("")
    log("--- Mass vs lambda near optimum ---")
    for r in ok:
        if abs(r['lambda'] - lam_opt) <= 0.06:
            err_pct = abs(r['mass'] - M_TARGET) / M_TARGET * 100
            marker = " <-- BEST" if abs(r['lambda'] - lam_opt) < 0.001 else ""
            log("  lam=%8.3f  m=%.6f  err=%.3f%%%s" % (
                r['lambda'], r['mass'], err_pct, marker))

    # ================================================================
    # SAVE
    # ================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'experiment': 'fine_lambda_sweep',
            'lattice': 'FCC', 'N_cells': N_CELLS, 'N_nodes': N_nodes,
            'dt': DT, 'c_sq': C_SQ, 'damping': DAMPING,
            'steps_thermal': TOTAL_STEPS, 'steps_pw': PW_STEPS,
            'amp_random': AMP_RANDOM, 'amp_wave': AMP_WAVE,
            'n_k': N_K, 'n_workers': N_WORKERS,
            'sweep_time_s': round(sweep_time, 1),
            'lambda_range': [float(LAMBDA_VALUES[0]), float(LAMBDA_VALUES[-1])],
            'lambda_step': 0.005,
            'n_lambda_values': len(LAMBDA_VALUES),
        },
        'target': {
            'phi': float(PHI),
            'phi4': float(PHI4),
            'm_target': float(M_TARGET),
            'formula': 'pi/(5*phi^4)',
        },
        'optimal': {
            'lambda': float(lam_opt),
            'mass': float(m_best),
            'mass_error_pct': float(m_err * 100),
            'c_eff_squared': float(best['c_eff_squared']),
            'c4': best.get('c4'),
            'fit_r2': float(best['fit_r2']),
            'mu': float(best['mu']),
            'offset_from_minus8': float(offset),
            'is_exactly_minus8': bool(abs(offset) < 0.001),
        },
        'all_results': results,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'fine_lambda_sweep.json')
    with open(path, 'w') as f:
        json.dump(clean_for_json(output), f, indent=2, cls=NumpyEncoder)
    log("")
    log("Results saved to %s" % path)
    log("Done.")


if __name__ == '__main__':
    main()
