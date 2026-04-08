#!/usr/bin/env python3
"""
STOCHASTIC QUANTISATION TEST v2
================================
Tests whether adding zero-point quantum noise AS A FORCE TERM affects
the particle mass ratio matches.

Noise enters the Verlet acceleration (not the position):
    eta = sqrt(hbar_eff / dt) * randn(N_nodes)
    u_next = 2*u - u_prev + dt²*(c²*L@u + nl + eta) - damping*(u - u_prev)

Uses stable Region 1 parameters: lam=-6.875, mu=0.005.
Tests hbar_eff = [0, 0.001, 0.01, 0.1] with 3 seeds each.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json
import time
import os
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────

N = 50
DT = 0.005
COUPLING = 1.0
DAMPING = 5e-6
AMPLITUDE = 0.5
TOTAL_STEPS = 65536
FFT_N = 16384
M_SAMPLE = 400
NODE_THRESHOLD = 0.10
N_WORKERS = 14

LAM = -6.875
MU = 0.005

HBAR_VALUES = [0.0, 0.001, 0.01, 0.1]
N_SEEDS = 3

TARGET_RATIOS = {
    "down/up": 2.136,
    "Higgs/W": 1.556,
    "bottom/charm": 3.266,
    "inv_muon/pion": 1.321,
}

# ── Globals for multiprocessing ───────────────────────────────────────────

_L_data = None
_L_indices = None
_L_indptr = None
_L_shape = None
_sample_idx = None
_N_nodes = None


def _init_worker(L_data, L_indices, L_indptr, L_shape, sample_idx, N_nodes):
    global _L_data, _L_indices, _L_indptr, _L_shape, _sample_idx, _N_nodes
    _L_data = L_data
    _L_indices = L_indices
    _L_indptr = L_indptr
    _L_shape = L_shape
    _sample_idx = sample_idx
    _N_nodes = N_nodes


def _get_L():
    return csr_matrix((_L_data, _L_indices, _L_indptr), shape=_L_shape)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Worker: single simulation with stochastic force ──────────────────────

def run_single(params):
    """Run one vector field simulation with optional quantum noise force."""
    hbar_eff = params['hbar_eff']
    seed = params['seed']
    label = params['label']

    L = _get_L()
    sample = _sample_idx
    Nn = _N_nodes
    Mm = len(sample)
    transient = TOTAL_STEPS - FFT_N
    dt2 = DT * DT

    # Noise amplitude for force term: eta_scale = sqrt(hbar_eff / dt)
    # So the force contribution is: eta_scale * randn(N_nodes)
    # And position change is: dt² * eta_scale * randn = dt² * sqrt(hbar_eff/dt) * randn
    eta_scale = np.sqrt(hbar_eff / DT) if hbar_eff > 0 else 0.0

    # Initialise vector field (SAME seeds for same initial conditions)
    # Use a base seed that's the same across hbar values for direct comparison
    base_seed = params['base_seed']
    rng_init = np.random.RandomState(base_seed)
    ux = rng_init.randn(Nn) * AMPLITUDE
    uy = rng_init.randn(Nn) * AMPLITUDE
    uz = rng_init.randn(Nn) * AMPLITUDE
    ux_p, uy_p, uz_p = ux.copy(), uy.copy(), uz.copy()

    # Separate RNG for noise (different from initial conditions)
    rng_noise = np.random.RandomState(seed)

    ts = np.zeros((3, Mm, FFT_N), dtype=np.float64)
    rec = 0

    t0 = time.time()

    for step in range(TOTAL_STEPS):
        u_sq = ux * ux + uy * uy + uz * uz
        lap_x = L.dot(ux)
        lap_y = L.dot(uy)
        lap_z = L.dot(uz)
        u4 = u_sq * u_sq
        nl = LAM * u_sq + MU * u4

        # Deterministic acceleration
        acc_x = COUPLING * lap_x + nl * ux
        acc_y = COUPLING * lap_y + nl * uy
        acc_z = COUPLING * lap_z + nl * uz

        # Add stochastic FORCE (noise in acceleration, not position)
        if eta_scale > 0:
            acc_x = acc_x + eta_scale * rng_noise.randn(Nn)
            acc_y = acc_y + eta_scale * rng_noise.randn(Nn)
            acc_z = acc_z + eta_scale * rng_noise.randn(Nn)

        # Verlet step
        ux_n = 2*ux - ux_p + dt2*acc_x - DAMPING*(ux - ux_p)
        uy_n = 2*uy - uy_p + dt2*acc_y - DAMPING*(uy - uy_p)
        uz_n = 2*uz - uz_p + dt2*acc_z - DAMPING*(uz - uz_p)

        ux_p, ux = ux, ux_n
        uy_p, uy = uy, uy_n
        uz_p, uz = uz, uz_n

        if step >= transient:
            ts[0, :, rec] = ux[sample]
            ts[1, :, rec] = uy[sample]
            ts[2, :, rec] = uz[sample]
            rec += 1

        if step > 0 and step % 5000 == 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            if np.isnan(mx) or mx > 1e6:
                return {
                    'status': 'unstable', 'hbar_eff': hbar_eff,
                    'seed': seed, 'base_seed': base_seed,
                    'label': label, 'step': step,
                    'time_seconds': round(time.time() - t0, 1),
                    'max_u': float(mx) if not np.isnan(mx) else 'NaN',
                }

    elapsed = time.time() - t0

    # FFT analysis
    consistent = _analyse_vector_fft(ts, Mm)
    freqs = sorted([f for f, a, c in consistent if f > 0.001])

    # Ratio matching — find best match for each target
    matches = {}
    for name, target in TARGET_RATIOS.items():
        best_err = float('inf')
        best_ratio = None
        best_f1 = None
        best_f2 = None
        for i in range(len(freqs)):
            for j in range(i + 1, len(freqs)):
                ratio = freqs[j] / freqs[i]
                err = abs(ratio - target) / target
                if err < best_err:
                    best_err = err
                    best_ratio = ratio
                    best_f1 = freqs[i]
                    best_f2 = freqs[j]
        if best_err < 0.10:
            matches[name] = {
                'target': float(target), 'measured': float(best_ratio),
                'error': float(best_err),
                'f1': float(best_f1), 'f2': float(best_f2),
            }

    return {
        'status': 'ok',
        'hbar_eff': hbar_eff,
        'seed': seed,
        'base_seed': base_seed,
        'label': label,
        'time_seconds': round(elapsed, 1),
        'n_modes': len(consistent),
        'freq_range': [float(freqs[0]), float(freqs[-1])] if freqs else [0, 0],
        'matches': matches,
        'n_matches': len(matches),
    }


def _analyse_vector_fft(ts, M):
    """FFT on 3-component time series, return consistent peaks."""
    freqs_fft = np.fft.rfftfreq(FFT_N, d=DT)
    df = freqs_fft[1] - freqs_fft[0]
    window = np.hanning(FFT_N)

    all_entries = []
    for comp in range(3):
        for k in range(M):
            spec = np.abs(np.fft.rfft(ts[comp, k, :] * window)) / FFT_N
            if len(spec) < 3:
                continue
            max_amp = np.max(spec[1:])
            if max_amp < 1e-15:
                continue
            thresh = 0.03 * max_amp
            for i in range(2, len(spec) - 1):
                if spec[i] > spec[i-1] and spec[i] > spec[i+1] and spec[i] > thresh:
                    alpha = np.log(spec[i-1] + 1e-30)
                    beta = np.log(spec[i] + 1e-30)
                    gamma = np.log(spec[i+1] + 1e-30)
                    denom = alpha - 2*beta + gamma
                    p = 0.5*(alpha - gamma)/denom if abs(denom) > 1e-30 else 0
                    true_f = freqs_fft[i] + p * df
                    if true_f > 0.01:
                        all_entries.append((true_f, float(spec[i]), k))

    if not all_entries:
        return []

    all_entries.sort()
    clusters = []
    cur = [all_entries[0]]
    for i in range(1, len(all_entries)):
        center = np.mean([e[0] for e in cur])
        if center > 1e-10 and abs(all_entries[i][0] - center)/center < 0.005:
            cur.append(all_entries[i])
        else:
            clusters.append(cur)
            cur = [all_entries[i]]
    clusters.append(cur)

    min_nodes = NODE_THRESHOLD * M
    consistent = []
    for cl in clusters:
        uniq = len(set(e[2] for e in cl))
        if uniq >= min_nodes:
            consistent.append((
                float(np.mean([e[0] for e in cl])),
                float(np.mean([e[1] for e in cl])),
                float(uniq / M),
            ))
    consistent.sort()
    return consistent


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("STOCHASTIC QUANTISATION TEST v2 (noise as force)")
    log("=" * 65)
    log(f"N={N}, lam={LAM}, mu={MU}, damping={DAMPING}")
    log(f"Noise: eta = sqrt(hbar_eff / dt) * randn  [FORCE term]")
    log(f"hbar_eff values: {HBAR_VALUES}")
    log(f"Seeds per hbar: {N_SEEDS}, Workers: {N_WORKERS}")
    log(f"Same initial conditions across hbar values (base_seed matched)")
    log("")

    # Build lattice
    log("Building FCC lattice N=50...")
    t_build = time.time()
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N * a

    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)
    nb_lists = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        nb_lists.append(nbs)

    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L[i, i] = -len(nb_lists[i])
        for j in nb_lists[i]:
            L[i, j] = 1.0
    L = csr_matrix(L)
    log(f"Lattice: {N_nodes:,} nodes, nnz={L.nnz:,}, {time.time()-t_build:.1f}s")

    rng_sample = np.random.default_rng(42)
    interior = [i for i in range(N_nodes) if len(nb_lists[i]) == 12]
    sample_idx = np.array(rng_sample.choice(interior, size=min(M_SAMPLE, len(interior)),
                                            replace=False))
    del nb_lists, all_nbs, positions, origins

    # Prepare work items — same base_seed across hbar values for matched comparison
    base_seeds = [1001, 2002, 3003]
    work_items = []
    for hbar in HBAR_VALUES:
        for s_idx, base_seed in enumerate(base_seeds):
            # noise_seed varies with hbar so noise streams differ
            noise_seed = base_seed + int(hbar * 1e6) + 7777
            work_items.append({
                'hbar_eff': hbar,
                'seed': noise_seed,
                'base_seed': base_seed,
                'label': f"hbar={hbar}, base={base_seed}",
            })

    total = len(work_items)
    log(f"Dispatching {total} runs ({len(HBAR_VALUES)} hbar x {N_SEEDS} seeds)")
    log(f"All 12 runs fit in 1 batch on {N_WORKERS} workers")
    log("")

    # Launch pool
    pool = Pool(processes=N_WORKERS,
                initializer=_init_worker,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, sample_idx.copy(), N_nodes))

    all_results = []
    completed = 0
    t0 = time.time()

    for result in pool.imap_unordered(run_single, work_items):
        completed += 1
        lbl = result['label']
        if result['status'] == 'ok':
            log(f"  [{completed}/{total}] {lbl}: {result['n_modes']} modes, "
                f"{result['n_matches']} matches, {result['time_seconds']:.0f}s")
        else:
            log(f"  [{completed}/{total}] {lbl}: UNSTABLE step {result.get('step')} "
                f"max|u|={result.get('max_u')}")
        all_results.append(result)

    pool.close()
    pool.join()
    elapsed = time.time() - t0

    # ── Aggregate by hbar_eff ──
    log("")
    log("=" * 65)
    log("RESULTS BY HBAR_EFF")
    log("=" * 65)

    summary = []

    for hbar in HBAR_VALUES:
        runs = [r for r in all_results if abs(r['hbar_eff'] - hbar) < 1e-15]
        ok_runs = [r for r in runs if r['status'] == 'ok']

        hbar_label = "CLASSICAL (baseline)" if hbar == 0 else f"hbar_eff={hbar}"
        log(f"\n{hbar_label}: {len(ok_runs)}/{len(runs)} runs OK")

        if not ok_runs:
            summary.append({
                'hbar_eff': hbar, 'status': 'all_unstable',
                'n_ok': 0, 'n_total': len(runs),
            })
            continue

        avg_modes = np.mean([r['n_modes'] for r in ok_runs])
        freq_ranges = [(r['freq_range'][0], r['freq_range'][1]) for r in ok_runs
                       if r['freq_range'][1] > 0]
        log(f"  Avg modes: {avg_modes:.0f}")

        ratio_summary = {}
        for name in TARGET_RATIOS:
            errors = []
            for r in ok_runs:
                if name in r['matches']:
                    errors.append(r['matches'][name]['error'])
            if errors:
                avg_err = np.mean(errors)
                std_err = np.std(errors) if len(errors) > 1 else 0
                ratio_summary[name] = {
                    'avg_error': float(avg_err),
                    'std_error': float(std_err),
                    'best_error': float(min(errors)),
                    'n_found': len(errors),
                }
                log(f"  {name:>20s}: avg={avg_err:.4%} +/- {std_err:.4%} "
                    f"(best={min(errors):.4%}, {len(errors)}/{len(ok_runs)} runs)")
            else:
                ratio_summary[name] = {'avg_error': None, 'n_found': 0}
                log(f"  {name:>20s}: NOT FOUND")

        summary.append({
            'hbar_eff': hbar, 'status': 'ok',
            'n_ok': len(ok_runs), 'n_total': len(runs),
            'avg_modes': float(avg_modes),
            'ratios': ratio_summary,
        })

    # ── Comparison table ──
    log("")
    log("=" * 65)
    log("COMPARISON TABLE")
    log("=" * 65)
    log(f"{'hbar_eff':>12} {'modes':>6} {'d/u err':>12} {'b/c err':>12} "
        f"{'H/W err':>12} {'m/p err':>12}")
    log("-" * 72)

    baseline_errors = {}
    for s in summary:
        hbar = s['hbar_eff']
        tag = "BASELINE" if hbar == 0 else f"{hbar}"
        if s['status'] != 'ok':
            log(f"{tag:>12} {'--':>6} {'UNSTABLE':>12} {'':>12} {'':>12} {'':>12}")
            continue

        modes = f"{s['avg_modes']:.0f}"
        cols = []
        for name in ["down/up", "bottom/charm", "Higgs/W", "inv_muon/pion"]:
            r = s['ratios'].get(name, {})
            if r.get('avg_error') is not None:
                cols.append(f"{r['avg_error']:.4%}")
                if hbar == 0:
                    baseline_errors[name] = r['avg_error']
            else:
                cols.append("n/a")
        log(f"{tag:>12} {modes:>6} {cols[0]:>12} {cols[1]:>12} "
            f"{cols[2]:>12} {cols[3]:>12}")

    # ── Shift analysis ──
    log("")
    log("=" * 65)
    log("SHIFT FROM BASELINE")
    log("=" * 65)

    max_shift = 0
    for s in summary:
        hbar = s['hbar_eff']
        if hbar == 0 or s['status'] != 'ok':
            continue

        log(f"\nhbar_eff={hbar}:")
        for name in TARGET_RATIOS:
            r = s['ratios'].get(name, {})
            base = baseline_errors.get(name)
            if r.get('avg_error') is not None and base is not None:
                shift = abs(r['avg_error'] - base)
                max_shift = max(max_shift, shift)
                direction = "+" if r['avg_error'] > base else "-"
                log(f"  {name:>20s}: shift={direction}{shift:.4%} "
                    f"(baseline={base:.4%}, noisy={r['avg_error']:.4%})")
            elif r.get('avg_error') is None:
                log(f"  {name:>20s}: LOST (present in baseline, absent with noise)")
                max_shift = 1.0  # treat loss as major shift

    # ── Conclusion ──
    log("")
    log("=" * 65)
    log("CONCLUSION")
    log("=" * 65)

    threshold = 0.0001  # 0.01%
    if max_shift < threshold:
        log(f"Maximum shift across all ratios and noise levels: {max_shift:.4%}")
        log(f"Threshold: {threshold:.4%}")
        log("RESULT: RATIOS ARE STABLE UNDER STOCHASTIC QUANTISATION.")
        log("Classical simulation results are robust to zero-point quantum noise.")
        verdict = "STABLE"
    elif max_shift < 0.001:  # 0.1%
        log(f"Maximum shift: {max_shift:.4%} (above 0.01% but below 0.1%)")
        log("RESULT: RATIOS SHOW MINOR SENSITIVITY to quantum noise.")
        log("Classical results are approximately valid.")
        verdict = "MINOR_SENSITIVITY"
    else:
        log(f"Maximum shift: {max_shift:.4%}")
        log("RESULT: RATIOS ARE SENSITIVE TO QUANTUM NOISE.")
        log("Stochastic quantisation changes the mass spectrum significantly.")
        verdict = "SENSITIVE"

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'stochastic_quantisation_v2',
            'noise_method': 'force_term: eta = sqrt(hbar_eff/dt) * randn',
            'N': N, 'lambda': LAM, 'mu': MU, 'damping': DAMPING,
            'hbar_values': HBAR_VALUES, 'n_seeds': N_SEEDS,
            'total_steps': TOTAL_STEPS, 'fft_n': FFT_N,
            'base_seeds': base_seeds,
            'elapsed_hours': round(elapsed / 3600, 2),
        },
        'summary': summary,
        'baseline_errors': baseline_errors,
        'max_shift': float(max_shift),
        'verdict': verdict,
        'all_runs': [{
            'hbar_eff': r['hbar_eff'], 'seed': r.get('seed'),
            'base_seed': r.get('base_seed'),
            'status': r['status'], 'n_modes': r.get('n_modes', 0),
            'n_matches': r.get('n_matches', 0),
            'matches': r.get('matches', {}),
            'time_seconds': r.get('time_seconds', 0),
            'freq_range': r.get('freq_range', [0, 0]),
        } for r in all_results],
    }

    out_path = 'results/stochastic_quantisation_v2.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
