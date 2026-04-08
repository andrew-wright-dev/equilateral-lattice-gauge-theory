#!/usr/bin/env python3
"""
Alpha-Lambda Derivation Experiment
====================================
Derive coupling constant λ from fine structure constant using icosahedral geometry.
Check if the same λ predicts dark energy.

Hypothesis: 1/α = 20×φ⁴  →  g² = 4πα = π/(5φ⁴) ≈ 0.091674
Find λ where FCC lattice effective mass along [100] = g²
Then compute vacuum energy and predict dark energy density.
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

# ═══════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════

PHI = (1 + np.sqrt(5)) / 2
PHI4 = PHI ** 4
M_TARGET = np.pi / (5 * PHI4)
ALPHA_PREDICTED = 1 / (20 * PHI4)
ALPHA_ACTUAL = 1 / 137.036

E_PLANCK = 1.956e9
L_PLANCK = 1.616e-35
V_PLANCK = L_PLANCK ** 3
L_UNIVERSE = 4.4e26
OBSERVED_DE = 5.96e-10

# ═══════════════════════════════════════════════════════════════════════
# SIMULATION PARAMETERS
# ═══════════════════════════════════════════════════════════════════════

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

LAMBDA_VALUES = np.linspace(-6.0, -8.0, 41)
RESULTS_DIR = os.path.join("lattice_project", "results")

# ═══════════════════════════════════════════════════════════════════════
# MULTIPROCESSING GLOBALS
# ═══════════════════════════════════════════════════════════════════════

_w = {}

def _init_worker(Ld, Li, Lp, Ls, pos, si, Nn):
    _w['L'] = csr_matrix((Ld, Li, Lp), shape=Ls)
    _w['pos'] = pos
    _w['si'] = si
    _w['Nn'] = Nn

# ═══════════════════════════════════════════════════════════════════════
# LATTICE
# ═══════════════════════════════════════════════════════════════════════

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

# ═══════════════════════════════════════════════════════════════════════
# FREQUENCY MEASUREMENT
# ═══════════════════════════════════════════════════════════════════════

def measure_freq(signal, dt):
    """Dominant frequency (cycles/time) from FFT. Matches verification_tests.py convention."""
    N = len(signal)
    window = np.hanning(N)
    spec = np.abs(np.fft.rfft(signal * window)) / N
    freqs = np.fft.rfftfreq(N, d=dt)  # cycles/time (NOT angular)
    # Peak = strongest above DC
    peak_idx = np.argmax(spec[1:]) + 1
    if spec[peak_idx] < 1e-20:
        return float('nan')
    # Parabolic interpolation for sub-bin accuracy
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

# ═══════════════════════════════════════════════════════════════════════
# WORKER
# ═══════════════════════════════════════════════════════════════════════

def process_lambda(lam):
    L = _w['L']; pos = _w['pos']; si = _w['si']; Nn = _w['Nn']
    dt2 = DT*DT
    mu = 0.005 * lam / (-6.875)
    t0 = time.time()

    # ── THERMAL RUN ──────────────────────────────────────────────────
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

    # Thermal peaks
    thermal_freqs = []
    for comp in range(3):
        for k in range(M):
            f = measure_freq(ts[comp, k, :], DT)
            if not np.isnan(f) and f > 0:
                thermal_freqs.append(float(f))
    rms = float(np.sqrt(np.mean(ux**2 + uy**2 + uz**2)))

    del ts  # free memory

    # ── PLANE WAVE DISPERSION ────────────────────────────────────────
    box = float(N_CELLS)
    k_vals = [2*np.pi*n/box for n in range(1, N_K+1)]
    omegas = []

    for k_val in k_vals:
        ux = AMP_WAVE * np.sin(k_val * pos[:,0])
        uy = np.zeros(Nn); uz = np.zeros(Nn)
        ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()

        # Record at single best node (strongest initial signal), last FFT_N steps
        sig = np.abs(np.sin(k_val * pos[:,0]))
        ci = int(np.argmax(sig))  # node with max |sin(k*x)|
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

    # ── FIT DISPERSION f^2 = m^2 + c2*k^2 + c4*k^4 ────────────────
    # Use first 7 k points (avoid BZ folding). Quadratic in k^2 accounts
    # for lattice dispersion curvature (matches verification_tests approach).
    N_K_FIT = 7
    k_arr = np.array(k_vals[:N_K_FIT])
    f_arr = np.array([o if o is not None else np.nan for o in omegas[:N_K_FIT]])
    valid = ~np.isnan(f_arr) & (f_arr > 0)

    mass = None; m_sq = None; c_eff_sq = None; fit_r2 = None; c4 = None

    if np.sum(valid) >= 4:
        k_v = k_arr[valid]; f_v = f_arr[valid]
        f2 = f_v**2; k2 = k_v**2
        try:
            # Quadratic: f^2 = c4*k^4 + c2*k^2 + m^2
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
        'c_eff_squared': c_eff_sq, 'fit_r2': fit_r2,
        'dispersion': disp,
        'thermal_n_peaks': len(thermal_freqs),
        'thermal_freq_min': float(min(thermal_freqs)) if thermal_freqs else None,
        'thermal_freq_median': float(np.median(thermal_freqs)) if thermal_freqs else None,
        'rms_amplitude': rms,
        'elapsed_seconds': round(elapsed, 1),
    }

# ═══════════════════════════════════════════════════════════════════════
# JSON HELPERS
# ═══════════════════════════════════════════════════════════════════════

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
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    log("=" * 70)
    log("ALPHA-LAMBDA DERIVATION EXPERIMENT")
    log("=" * 70)
    log(f"phi = {PHI:.10f},  phi^4 = {PHI4:.10f}")
    log(f"m_target = pi/(5*phi^4) = {M_TARGET:.6f}")
    log(f"alpha_predicted = 1/(20*phi^4) = {ALPHA_PREDICTED:.8f}")
    log(f"alpha_actual    = 1/137.036    = {ALPHA_ACTUAL:.8f}")
    log(f"alpha error = {abs(ALPHA_PREDICTED-ALPHA_ACTUAL)/ALPHA_ACTUAL:.4%}")
    log(f"Lambda sweep: {LAMBDA_VALUES[0]:.2f} to {LAMBDA_VALUES[-1]:.2f}, "
        f"{len(LAMBDA_VALUES)} values")
    log(f"FCC N={N_CELLS}, {4*N_CELLS**3} nodes, {N_WORKERS} workers")
    log(f"Thermal: {TOTAL_STEPS} steps, amp={AMP_RANDOM}")
    log(f"Plane waves: {PW_STEPS} steps, amp={AMP_WAVE}, {N_K} k-values")
    log("")

    # Build lattice
    log("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes = build_fcc_lattice(N_CELLS)
    log(f"  {N_nodes:,} nodes, {time.time()-t0:.1f}s")

    log("Building Laplacian...")
    t0 = time.time()
    L = build_laplacian(neighbours, N_nodes)
    log(f"  nnz={L.nnz:,}, {time.time()-t0:.1f}s")

    rng = np.random.default_rng(42)
    interior = [i for i in range(N_nodes) if len(neighbours[i]) == 12]
    sample_idx = np.array(rng.choice(interior, size=min(N_SAMPLE, len(interior)),
                                     replace=False))
    log(f"  Sample nodes: {len(sample_idx)}")
    log("")

    # ══════════════════════════════════════════════════════════════════
    # STEP 1: LAMBDA SWEEP
    # ══════════════════════════════════════════════════════════════════
    log("=" * 70)
    log("STEP 1: LAMBDA SWEEP")
    log("=" * 70)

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
            star = " ***" if err < 5 else ""
            log(f"  [{n:2d}/41] lam={lam:7.3f}: m={m:.6f} c2={result['c_eff_squared']:.4f}"
                f" R2={result['fit_r2']:.4f} err={err:.1f}%{star}")
        else:
            log(f"  [{n:2d}/41] lam={lam:7.3f}: {result['status']}")
        if n % N_WORKERS == 0 and n < 41:
            el = time.time() - t_start
            log(f"    ETA: {(41-n)*el/n:.0f}s")

    pool.close(); pool.join()
    sweep_time = time.time() - t_start
    log(f"\nSweep complete: {sweep_time:.1f}s")

    results.sort(key=lambda r: r['lambda'])
    ok = [r for r in results if r['status'] == 'ok' and r['mass'] is not None]
    if not ok:
        log("ERROR: No valid results!"); return

    best = min(ok, key=lambda r: abs(r['mass'] - M_TARGET))
    lam_a = best['lambda']
    m_best = best['mass']
    m_err = abs(m_best - M_TARGET)/M_TARGET

    log(f"\nBEST: lambda_alpha = {lam_a:.4f}")
    log(f"  m_target = {M_TARGET:.6f}")
    log(f"  m_best   = {m_best:.6f}")
    log(f"  error    = {m_err:.4%}")
    log(f"  c_eff^2  = {best['c_eff_squared']:.6f}")
    log(f"  R^2      = {best['fit_r2']:.6f}")

    # ══════════════════════════════════════════════════════════════════
    # STEP 2: VACUUM ENERGY
    # ══════════════════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("STEP 2: VACUUM ENERGY")
    log("=" * 70)

    log("Computing eigenvalues of -L...")
    t0 = time.time()
    neg_L = -L.toarray()
    eigs = np.linalg.eigvalsh(neg_L)
    eigs = np.sort(eigs)
    log(f"  {len(eigs)} eigenvalues in {time.time()-t0:.1f}s")
    log(f"  Range: [{eigs[0]:.6f}, {eigs[-1]:.6f}]")

    # 2000 smallest as requested
    eigs_2000 = eigs[:2000]
    pos_2000 = eigs_2000[eigs_2000 > 1e-10]
    E_vac_2000 = float(np.sum(0.5 * np.sqrt(pos_2000)) / N_nodes)

    # All eigenvalues for comparison
    pos_all = eigs[eigs > 1e-10]
    E_vac_all = float(np.sum(0.5 * np.sqrt(pos_all)) / N_nodes)

    log(f"  Positive eigs (2000 smallest): {len(pos_2000)}")
    log(f"  E_vac/atom (2000 lowest): {E_vac_2000:.6f}")
    log(f"  E_vac/atom (all modes):   {E_vac_all:.6f}")

    E_vac = E_vac_2000  # Use 2000 as specified

    # ══════════════════════════════════════════════════════════════════
    # STEP 3: DARK ENERGY PREDICTION
    # ══════════════════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("STEP 3: DARK ENERGY PREDICTION")
    log("=" * 70)

    predicted_DE = (E_vac * E_PLANCK / V_PLANCK) * (L_PLANCK / L_UNIVERSE)**2
    de_ratio = predicted_DE / OBSERVED_DE

    log(f"  E_vac/atom        = {E_vac:.6f}")
    log(f"  (L_p/L_u)^2       = {(L_PLANCK/L_UNIVERSE)**2:.3e}")
    log(f"  Predicted DE       = {predicted_DE:.4e} J/m^3")
    log(f"  Observed DE        = {OBSERVED_DE:.4e} J/m^3")
    log(f"  Ratio (pred/obs)   = {de_ratio:.4f}")

    # ══════════════════════════════════════════════════════════════════
    # STEP 4: SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("STEP 4: SUMMARY")
    log("=" * 70)

    hdr = f"  {'Quantity':<35s} {'Predicted':>15s} {'Target/Actual':>15s} {'Match':>10s}"
    div = f"  {'-'*35} {'-'*15} {'-'*15} {'-'*10}"
    log(hdr); log(div)
    log(f"  {'m = pi/(5*phi^4)':<35s} {M_TARGET:>15.6f} {'(target)':>15s} {'':>10s}")
    log(f"  {'m_best at lambda_alpha':<35s} {m_best:>15.6f} {M_TARGET:>15.6f} "
        f"{m_err:>9.2%}")
    log(f"  {'lambda_alpha':<35s} {lam_a:>15.4f} {'':>15s} {'':>10s}")
    log(f"  {'alpha = 1/(20*phi^4)':<35s} {ALPHA_PREDICTED:>15.8f} "
        f"{ALPHA_ACTUAL:>15.8f} "
        f"{abs(ALPHA_PREDICTED-ALPHA_ACTUAL)/ALPHA_ACTUAL:>9.2%}")
    log(f"  {'1/alpha':<35s} {1/ALPHA_PREDICTED:>15.3f} {137.036:>15.3f} {'':>10s}")
    log(f"  {'Dark energy (J/m^3)':<35s} {predicted_DE:>15.4e} "
        f"{OBSERVED_DE:>15.4e} {'x'+format(de_ratio,'.2f'):>10s}")
    log(div)

    mass_ok = m_err < 0.05
    de_ok = 0.1 < de_ratio < 10
    both = mass_ok and de_ok

    log(f"\n  Mass within 5%:          {'YES' if mass_ok else 'NO'}")
    log(f"  Dark energy within x10:  {'YES' if de_ok else 'NO'}")
    log(f"  BOTH from one framework: {'YES' if both else 'NO'}")

    if both:
        log("\n  VERDICT: POSITIVE")
        log("  Icosahedral geometry connects alpha to dark energy via single lambda.")
    elif mass_ok or de_ok:
        log("\n  VERDICT: PARTIAL MATCH")
    else:
        log("\n  VERDICT: NEGATIVE")
    log("")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'experiment': 'alpha_lambda_derivation',
            'lattice': 'FCC', 'N_cells': N_CELLS, 'N_nodes': N_nodes,
            'dt': DT, 'c_sq': C_SQ, 'damping': DAMPING,
            'steps_thermal': TOTAL_STEPS, 'steps_pw': PW_STEPS,
            'amp_random': AMP_RANDOM, 'amp_wave': AMP_WAVE,
            'n_k': N_K, 'n_workers': N_WORKERS,
            'sweep_time_s': round(sweep_time, 1),
        },
        'theory': {
            'phi': float(PHI), 'phi4': float(PHI4),
            'm_target': float(M_TARGET), 'g_squared': float(M_TARGET),
            'alpha_predicted': float(ALPHA_PREDICTED),
            'alpha_actual': float(ALPHA_ACTUAL),
            'alpha_error_pct': float(abs(ALPHA_PREDICTED-ALPHA_ACTUAL)/ALPHA_ACTUAL*100),
            'inv_alpha_predicted': float(1/ALPHA_PREDICTED),
        },
        'step1_sweep': {
            'lambda_range': [float(LAMBDA_VALUES[0]), float(LAMBDA_VALUES[-1])],
            'n_values': len(LAMBDA_VALUES),
            'results': results,
            'lambda_alpha': float(lam_a),
            'mass_best': float(m_best),
            'mass_error_pct': float(m_err*100),
        },
        'step2_vacuum': {
            'n_eigs_2000_positive': int(len(pos_2000)),
            'E_vac_2000': E_vac_2000,
            'E_vac_all': E_vac_all,
        },
        'step3_dark_energy': {
            'predicted_Jm3': float(predicted_DE),
            'observed_Jm3': OBSERVED_DE,
            'ratio': float(de_ratio),
        },
        'verdict': {
            'mass_ok': bool(mass_ok), 'de_ok': bool(de_ok),
            'both': bool(both),
            'label': 'POSITIVE' if both else ('PARTIAL' if (mass_ok or de_ok) else 'NEGATIVE'),
        },
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'alpha_lambda_derivation.json')
    with open(path, 'w') as f:
        json.dump(clean_for_json(output), f, indent=2, cls=NumpyEncoder)
    log(f"Results saved to {path}")


if __name__ == '__main__':
    main()
