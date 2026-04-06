#!/usr/bin/env python3
"""
Phase 3 Vector Field Simulation
=================================
N=50 FCC lattice with 3-component vector displacement field.
O(3)-symmetric nonlinear wave equation.
Damping=5e-6 (optimal from sweep). 6 parallel workers via multiprocessing.

Equation per component:
    d²u_i/dt² = c² * L @ u_i + λ * |u|² * u_i + μ * |u|⁴ * u_i - γ * du_i/dt

where |u|² = u_x² + u_y² + u_z² couples the three components.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool, cpu_count
from itertools import combinations
import json
import time
import os
import sys
from datetime import datetime


# ─── Configuration ────────────────────────────────────────────────────────

N = 50
DT = 0.005
COUPLING = 1.0
DAMPING = 5e-6
AMPLITUDE = 0.5
TOTAL_STEPS = 65536
FFT_N = 16384
M_SAMPLE = 400
N_RUNS = 3
N_WORKERS = 14
NODE_THRESHOLD = 0.10
RAM_LIMIT_GB = 32
RESULTS_DIR = "results"
RESULTS_FILE = "phase3_vector_results.json"
INTERMEDIATE_FILE = "phase3_vector_intermediate.json"

# Parameter grid: 18 combos from two regions
PARAM_GRID = []
# Region 1: lambda ~ -6.25
for lam in [-6.875, -6.25, -5.625]:
    for mu in [0.005, 0.01, 0.02]:
        PARAM_GRID.append((lam, mu))
# Region 2: lambda ~ -1.5
for lam in [-1.75, -1.5, -1.25]:
    for mu in [0.25, 0.5, 0.65]:
        PARAM_GRID.append((lam, mu))

TARGET_RATIOS = {
    "down/up": 2.136,
    "Higgs/W": 1.556,
    "bottom/charm": 3.266,
    "inv_muon/pion": 1.321,
}

KOIDE_TARGET = 2.0 / 3.0


# ─── Multiprocessing globals ─────────────────────────────────────────────

_L_data = None
_L_indices = None
_L_indptr = None
_L_shape = None
_sample_idx = None
_N_nodes = None


def _init_worker(L_data, L_indices, L_indptr, L_shape, sample_idx, N_nodes):
    """Initialise each worker with the shared sparse Laplacian."""
    global _L_data, _L_indices, _L_indptr, _L_shape, _sample_idx, _N_nodes
    _L_data = L_data
    _L_indices = L_indices
    _L_indptr = L_indptr
    _L_shape = L_shape
    _sample_idx = sample_idx
    _N_nodes = N_nodes


def _get_L():
    return csr_matrix((_L_data, _L_indices, _L_indptr), shape=_L_shape)


# ─── Lattice construction ────────────────────────────────────────────────

def build_fcc_lattice(N_cells):
    """Build FCC lattice with periodic boundaries. Returns positions, neighbours, N_nodes."""
    a = 1.0
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
    ix, iy, iz = np.mgrid[0:N_cells, 0:N_cells, 0:N_cells]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N_cells * a

    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)

    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)

    return positions, neighbours, N_nodes


def build_laplacian(neighbours, N_nodes):
    """Build sparse Laplacian in CSR format."""
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


# ─── Single simulation (worker function) ─────────────────────────────────

def run_single(params):
    """
    Run one vector-field simulation. Called by Pool workers.
    Returns dict with peaks or unstable status.
    """
    lam = params['lambda']
    mu = params['mu']
    seed = params['seed']
    combo_label = params['label']

    L = _get_L()
    sample = _sample_idx
    Nn = _N_nodes
    Mm = len(sample)
    transient = TOTAL_STEPS - FFT_N

    # Initialise 3-component vector field
    rng = np.random.RandomState(seed)
    ux = rng.randn(Nn) * AMPLITUDE
    uy = rng.randn(Nn) * AMPLITUDE
    uz = rng.randn(Nn) * AMPLITUDE
    ux_p = ux.copy()
    uy_p = uy.copy()
    uz_p = uz.copy()

    # Pre-allocate time series: (3, M, fft_n)
    ts = np.zeros((3, Mm, FFT_N), dtype=np.float64)
    rec = 0
    dt2 = DT * DT

    t0 = time.time()

    for step in range(TOTAL_STEPS):
        # |u|² at each node
        u_sq = ux * ux + uy * uy + uz * uz

        # Sparse Laplacian for each component
        lap_x = L.dot(ux)
        lap_y = L.dot(uy)
        lap_z = L.dot(uz)

        # O(3)-symmetric nonlinear: λ|u|²u + μ|u|⁴u
        u4 = u_sq * u_sq
        nl_factor = lam * u_sq + mu * u4
        nl_x = nl_factor * ux
        nl_y = nl_factor * uy
        nl_z = nl_factor * uz

        # Verlet integration with damping
        ux_n = 2 * ux - ux_p + dt2 * (COUPLING * lap_x + nl_x) - DAMPING * (ux - ux_p)
        uy_n = 2 * uy - uy_p + dt2 * (COUPLING * lap_y + nl_y) - DAMPING * (uy - uy_p)
        uz_n = 2 * uz - uz_p + dt2 * (COUPLING * lap_z + nl_z) - DAMPING * (uz - uz_p)

        ux_p, ux = ux, ux_n
        uy_p, uy = uy, uy_n
        uz_p, uz = uz, uz_n

        # Record time series
        if step >= transient:
            ts[0, :, rec] = ux[sample]
            ts[1, :, rec] = uy[sample]
            ts[2, :, rec] = uz[sample]
            rec += 1

        # Stability check every 5000 steps
        if step > 0 and step % 5000 == 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            if np.isnan(mx) or mx > 1e6:
                return {
                    'status': 'unstable', 'step': step, 'seed': seed,
                    'lambda': lam, 'mu': mu, 'label': combo_label,
                    'time_seconds': round(time.time() - t0, 1),
                }

    elapsed = time.time() - t0

    # ── FFT analysis on all 3 components ──
    consistent = _analyse_vector_fft(ts, Mm)

    return {
        'status': 'ok',
        'seed': seed,
        'lambda': lam,
        'mu': mu,
        'label': combo_label,
        'time_seconds': round(elapsed, 1),
        'n_consistent_peaks': len(consistent),
        'consistent_peaks': consistent,  # list of (freq, amp, consistency)
    }


def _analyse_vector_fft(ts, M):
    """
    FFT analysis on 3-component time series.
    ts shape: (3, M, fft_n)
    Returns consistent peaks: list of (freq, amp, consistency).
    """
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    df = freqs[1] - freqs[0]
    window = np.hanning(FFT_N)

    # Collect peaks from all nodes and all components
    all_entries = []  # (freq, amp, node_idx)

    for comp in range(3):
        for k in range(M):
            signal = ts[comp, k, :]
            spec = np.abs(np.fft.rfft(signal * window)) / FFT_N

            if len(spec) < 3:
                continue
            max_amp = np.max(spec[1:])
            if max_amp < 1e-15:
                continue
            threshold = 0.03 * max_amp

            for i in range(2, len(spec) - 1):
                if (spec[i] > spec[i - 1] and
                        spec[i] > spec[i + 1] and
                        spec[i] > threshold):
                    # Parabolic interpolation
                    alpha = np.log(spec[i - 1] + 1e-30)
                    beta = np.log(spec[i] + 1e-30)
                    gamma = np.log(spec[i + 1] + 1e-30)
                    denom = alpha - 2.0 * beta + gamma
                    p = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-30 else 0.0
                    true_freq = freqs[i] + p * df
                    if true_freq > 0.01:
                        all_entries.append((true_freq, float(spec[i]), k))

    if not all_entries:
        return []

    # Cluster by frequency (±0.5%)
    all_entries.sort()
    clusters = []
    cur = [all_entries[0]]

    for i in range(1, len(all_entries)):
        center = np.mean([e[0] for e in cur])
        if center > 1e-10 and abs(all_entries[i][0] - center) / center < 0.005:
            cur.append(all_entries[i])
        else:
            clusters.append(cur)
            cur = [all_entries[i]]
    clusters.append(cur)

    # Consistency: fraction of unique NODES with this peak (any component)
    min_nodes = NODE_THRESHOLD * M
    consistent = []
    for cl in clusters:
        unique_nodes = len(set(e[2] for e in cl))
        if unique_nodes >= min_nodes:
            avg_f = float(np.mean([e[0] for e in cl]))
            avg_a = float(np.mean([e[1] for e in cl]))
            cons = float(unique_nodes / M)
            consistent.append((avg_f, avg_a, cons))

    consistent.sort()
    return consistent


# ─── Analysis functions ───────────────────────────────────────────────────

def find_stable_modes(runs_peaks, min_runs=2, freq_tolerance=0.01):
    """Find modes stable across runs (≥min_runs of N_RUNS)."""
    all_modes = []
    for run_idx, peaks in enumerate(runs_peaks):
        for f, a, c in peaks:
            all_modes.append((f, a, c, run_idx))

    if not all_modes:
        return []

    all_modes.sort()
    clusters = []
    cur = [all_modes[0]]
    for i in range(1, len(all_modes)):
        center = np.mean([m[0] for m in cur])
        if center > 1e-10 and abs(all_modes[i][0] - center) / center < freq_tolerance:
            cur.append(all_modes[i])
        else:
            clusters.append(cur)
            cur = [all_modes[i]]
    clusters.append(cur)

    stable = []
    for cl in clusters:
        runs_present = set(m[3] for m in cl)
        if len(runs_present) >= min_runs:
            avg_f = float(np.mean([m[0] for m in cl]))
            avg_a = float(np.mean([m[1] for m in cl]))
            avg_c = float(np.mean([m[2] for m in cl]))
            stable.append((avg_f, avg_a, avg_c))
    stable.sort()
    return stable


def analyse_spacing(freqs):
    """Compute coefficient of variation of consecutive mode spacings."""
    if len(freqs) < 3:
        return {'n_modes': len(freqs), 'spacing_cv': 0, 'has_structure': False}
    spacings = np.diff(freqs)
    mean_sp = np.mean(spacings)
    std_sp = np.std(spacings)
    cv = float(std_sp / mean_sp) if mean_sp > 0 else 0
    return {
        'n_modes': len(freqs),
        'freq_min': float(freqs[0]),
        'freq_max': float(freqs[-1]),
        'max_ratio': float(freqs[-1] / freqs[0]) if freqs[0] > 0 else 0,
        'mean_spacing': float(mean_sp),
        'std_spacing': float(std_sp),
        'spacing_cv': cv,
        'has_structure': cv > 0.3,
    }


def score_ratios(stable_modes, targets=None):
    """Find best match for each target ratio among all mode pairs."""
    if targets is None:
        targets = TARGET_RATIOS
    freqs = sorted([f for f, a, c in stable_modes if f > 0.001])
    matches = []
    seen = set()
    for i in range(len(freqs)):
        for j in range(i + 1, len(freqs)):
            ratio = freqs[j] / freqs[i]
            for name, target in targets.items():
                error = abs(ratio - target) / target
                if error < 0.10:
                    if name not in seen or error < next(
                            m['error'] for m in matches if m['name'] == name):
                        if name in seen:
                            matches = [m for m in matches if m['name'] != name]
                        matches.append({
                            'name': name, 'target': float(target),
                            'measured': float(ratio), 'error': float(error),
                            'f1': float(freqs[i]), 'f2': float(freqs[j]),
                        })
                        seen.add(name)
    matches.sort(key=lambda m: m['error'])
    return matches


def check_koide(stable_modes, tolerance=0.01):
    """Check all frequency triplets for Koide formula: (f1+f2+f3)/(√f1+√f2+√f3)² = 2/3."""
    freqs = sorted([f for f, a, c in stable_modes if f > 0.001])
    if len(freqs) < 3:
        return []

    results = []
    for f1, f2, f3 in combinations(freqs, 3):
        sqrt_sum = np.sqrt(f1) + np.sqrt(f2) + np.sqrt(f3)
        if sqrt_sum < 1e-15:
            continue
        koide = (f1 + f2 + f3) / (sqrt_sum ** 2)
        error = abs(koide - KOIDE_TARGET)
        if error < tolerance:
            results.append({
                'f1': float(f1), 'f2': float(f2), 'f3': float(f3),
                'koide': float(koide), 'error': float(error),
            })
    results.sort(key=lambda k: k['error'])
    return results[:20]  # top 20


# ─── JSON encoder ────────────────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ─── Logging helper ──────────────────────────────────────────────────────

def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ─── Main ─────────────────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("PHASE 3 VECTOR FIELD SIMULATION")
    log("=" * 65)
    log(f"N={N}, nodes={4*N**3:,}, vector field (3 components)")
    log(f"Damping={DAMPING}, dt={DT}, steps={TOTAL_STEPS}, fft_n={FFT_N}")
    log(f"Sample nodes={M_SAMPLE}, threshold={NODE_THRESHOLD:.0%}")
    log(f"Workers={N_WORKERS}, runs/combo={N_RUNS}")
    log(f"Parameter grid: {len(PARAM_GRID)} combos, {len(PARAM_GRID)*N_RUNS} total runs")
    log(f"RAM limit: {RAM_LIMIT_GB} GB")

    # ── Build lattice ──
    log("")
    log("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes = build_fcc_lattice(N)
    log(f"Lattice: {N_nodes:,} nodes, all 12 neighbours, {time.time()-t0:.1f}s")

    log("Building sparse Laplacian...")
    t0 = time.time()
    L = build_laplacian(neighbours, N_nodes)
    log(f"Laplacian: nnz={L.nnz:,}, {time.time()-t0:.1f}s")

    # Select sample nodes
    rng = np.random.default_rng(42)
    interior = [i for i in range(N_nodes) if len(neighbours[i]) == 12]
    sample_idx = np.array(rng.choice(interior, size=min(M_SAMPLE, len(interior)),
                                     replace=False))
    log(f"Sample nodes: {len(sample_idx)}")

    del neighbours, positions  # free memory

    # ── Prepare work items ──
    work_items = []
    for combo_idx, (lam, mu) in enumerate(PARAM_GRID):
        for run in range(N_RUNS):
            seed = combo_idx * 1000 + run * 13 + 777
            work_items.append({
                'lambda': lam, 'mu': mu, 'seed': seed,
                'dt': DT, 'coupling': COUPLING, 'damping': DAMPING,
                'amplitude': AMPLITUDE, 'total_steps': TOTAL_STEPS,
                'fft_n': FFT_N,
                'label': f"lam={lam},mu={mu},run={run+1}",
            })

    log(f"\nDispatching {len(work_items)} simulations to {N_WORKERS} workers...")
    log(f"Estimated time: ~{len(work_items)/N_WORKERS * 98/60:.0f} hours")
    log("")

    # ── Run with multiprocessing Pool ──
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pool = Pool(
        processes=N_WORKERS,
        initializer=_init_worker,
        initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                  L.shape, sample_idx.copy(), N_nodes),
    )

    # Process results as they complete
    all_run_results = []
    completed = 0
    total = len(work_items)
    scan_start = time.time()

    for result in pool.imap_unordered(run_single, work_items):
        completed += 1
        lbl = result['label']
        if result['status'] == 'ok':
            log(f"  [{completed}/{total}] {lbl}: "
                f"{result['n_consistent_peaks']} peaks, "
                f"{result['time_seconds']:.0f}s")
        else:
            log(f"  [{completed}/{total}] {lbl}: UNSTABLE at step {result.get('step')}")

        all_run_results.append(result)

        # Intermediate save every 3 combos worth of runs (9 runs)
        if completed % (3 * N_RUNS) == 0:
            _save_intermediate(all_run_results, scan_start)

        # ETA
        if completed % N_WORKERS == 0:
            elapsed = time.time() - scan_start
            rate = elapsed / completed
            eta = (total - completed) * rate
            log(f"    ETA: {eta/3600:.1f} hrs remaining")

    pool.close()
    pool.join()

    scan_elapsed = time.time() - scan_start
    log(f"\nAll simulations complete: {scan_elapsed/3600:.1f} hours")

    # ── Aggregate results per parameter set ──
    log("\n" + "=" * 65)
    log("AGGREGATING RESULTS")
    log("=" * 65)

    combo_results = []
    for lam, mu in PARAM_GRID:
        # Gather runs for this combo
        runs = [r for r in all_run_results
                if abs(r['lambda'] - lam) < 1e-10 and abs(r['mu'] - mu) < 1e-10]

        ok_runs = [r for r in runs if r['status'] == 'ok']
        log(f"\nlam={lam}, mu={mu}: {len(ok_runs)}/{len(runs)} runs OK")

        if len(ok_runs) < 2:
            combo_results.append({
                'lambda': lam, 'mu': mu,
                'status': 'insufficient_runs',
                'n_ok_runs': len(ok_runs),
                'stable_modes': [], 'ratios': [], 'koide_triplets': [],
                'spacing': {}, 'score': 0, 'n_matches': 0,
                'n_stable_modes': 0,
            })
            continue

        # Cross-run consistency
        runs_peaks = [r['consistent_peaks'] for r in ok_runs]
        stable = find_stable_modes(runs_peaks, min_runs=2)
        log(f"  Stable modes (>=2 runs): {len(stable)}")

        # Spacing analysis
        stable_freqs = [f for f, a, c in stable]
        spacing = analyse_spacing(stable_freqs)
        if spacing.get('freq_min') and spacing.get('freq_max'):
            log(f"  Freq range: {spacing['freq_min']:.4f} - {spacing['freq_max']:.4f}, "
                f"max ratio: {spacing['max_ratio']:.3f}")
            log(f"  Spacing CV: {spacing['spacing_cv']:.3f} "
                f"({'STRUCTURED' if spacing['has_structure'] else 'uniform'})")

        # Ratio matching
        matches = score_ratios(stable)
        score = sum(1.0 / max(m['error'], 0.0001) for m in matches)
        log(f"  Ratio matches: {len(matches)}, score={score:.1f}")
        for m in matches:
            log(f"    {m['name']:>20s}: target={m['target']:.3f}, "
                f"measured={m['measured']:.4f}, error={m['error']:.4%}")

        # Koide check
        koide = check_koide(stable)
        if koide:
            log(f"  *** KOIDE: {len(koide)} triplets within 1% ***")
            for k in koide[:3]:
                log(f"    ({k['f1']:.4f}, {k['f2']:.4f}, {k['f3']:.4f}) "
                    f"-> {k['koide']:.6f}, err={k['error']:.6f}")

        combo_results.append({
            'lambda': float(lam), 'mu': float(mu),
            'status': 'ok',
            'n_ok_runs': len(ok_runs),
            'runs': [{
                'seed': r['seed'], 'status': r['status'],
                'time_seconds': r.get('time_seconds', 0),
                'n_consistent_peaks': r.get('n_consistent_peaks', 0),
            } for r in runs],
            'stable_modes': [
                {'frequency': f, 'amplitude': a, 'consistency': c}
                for f, a, c in stable
            ],
            'spacing': spacing,
            'ratios': matches,
            'koide_triplets': koide,
            'score': float(score),
            'n_matches': len(matches),
            'n_stable_modes': len(stable),
        })

    # ── Final summary ──
    log("\n" + "=" * 65)
    log("FINAL RESULTS")
    log("=" * 65)

    best = max(combo_results, key=lambda r: r.get('score', 0)) if combo_results else None

    if best and best['score'] > 0:
        log(f"BEST: lam={best['lambda']}, mu={best['mu']}")
        log(f"  Score: {best['score']:.1f}, Matches: {best['n_matches']}, "
            f"Modes: {best['n_stable_modes']}")
        for m in best.get('ratios', []):
            log(f"    {m['name']}: {m['measured']:.4f} "
                f"(target {m['target']:.3f}, error {m['error']:.4%})")

    if best and best['n_matches'] >= 5:
        verdict = "POSITIVE"
    elif best and best['n_matches'] >= 3:
        verdict = "WEAK_POSITIVE"
    elif best and best['n_matches'] >= 1:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NEGATIVE"

    log(f"VERDICT: {verdict}")

    # Top 5
    top5 = sorted(combo_results, key=lambda r: r.get('score', 0), reverse=True)[:5]
    log("\nTOP 5:")
    for i, r in enumerate(top5):
        log(f"  {i+1}. lam={r['lambda']}, mu={r['mu']}: "
            f"score={r.get('score',0):.1f}, matches={r.get('n_matches',0)}, "
            f"modes={r.get('n_stable_modes',0)}")

    # ── Save final results ──
    output = {
        'metadata': {
            'version': '3.0-vector',
            'date': datetime.now().isoformat(),
            'lattice_type': 'FCC',
            'lattice_N': N,
            'total_nodes': N_nodes,
            'field_type': 'vector_O3',
            'components': 3,
            'dt': DT,
            'damping': DAMPING,
            'coupling': COUPLING,
            'amplitude': AMPLITUDE,
            'total_steps': TOTAL_STEPS,
            'fft_n': FFT_N,
            'sample_nodes': M_SAMPLE,
            'node_threshold': NODE_THRESHOLD,
            'n_workers': N_WORKERS,
            'n_runs_per_combo': N_RUNS,
            'elapsed_hours': round(scan_elapsed / 3600, 2),
        },
        'parameter_scan': combo_results,
        'best_parameters': {
            'lambda': best['lambda'] if best else None,
            'mu': best['mu'] if best else None,
            'score': best['score'] if best else 0,
            'n_matches': best['n_matches'] if best else 0,
        },
        'verdict': verdict,
    }

    out_path = os.path.join(RESULTS_DIR, RESULTS_FILE)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)
    log(f"\nResults saved to {out_path}")
    log("Phase 3 vector simulation complete.")


def _save_intermediate(results, scan_start):
    """Save intermediate results."""
    path = os.path.join(RESULTS_DIR, INTERMEDIATE_FILE)
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'status': 'in_progress',
            'runs_completed': len(results),
            'elapsed_hours': round((time.time() - scan_start) / 3600, 2),
        },
        'runs': [{
            'lambda': r['lambda'], 'mu': r['mu'], 'seed': r.get('seed'),
            'status': r['status'],
            'n_peaks': r.get('n_consistent_peaks', 0),
            'time': r.get('time_seconds', 0),
        } for r in results],
    }
    with open(path, 'w') as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)


if __name__ == '__main__':
    main()
