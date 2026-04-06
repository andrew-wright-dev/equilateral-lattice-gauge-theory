#!/usr/bin/env python3
"""
ESSENTIAL INGREDIENT TESTS
============================
Four ablation tests to determine which components of the simulation
are necessary for the 4 ratio matches.

Test A: O(2) field (2 components instead of 3)
Test B: phi-4 only (mu=0, no quintic stabilisation)
Test C: O(1) scalar field (single component, no vector coupling)
Test D: 2D square lattice (N=50, 2500 nodes) with O(3) field

All use simple cubic (or square) lattice for speed.
Compare against baseline: 3D cubic N=10, O(3), lam=-6.875, mu=0.005.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json
import time
from datetime import datetime

# ── Shared configuration ─────────────────────────────────────────────────

DT = 0.005
COUPLING = 1.0
DAMPING = 5e-6
AMPLITUDE = 0.5
TOTAL_STEPS = 65536
FFT_N = 16384
M_SAMPLE = 200
NODE_THRESHOLD = 0.10
N_WORKERS = 14
N_SEEDS = 3
SEEDS = [1001, 2002, 3003]

TARGET_RATIOS = {
    "down/up": 2.136,
    "Higgs/W": 1.556,
    "bottom/charm": 3.266,
    "inv_muon/pion": 1.321,
}

# ── Globals ───────────────────────────────────────────────────────────────

_L_data = None
_L_indices = None
_L_indptr = None
_L_shape = None
_sample_idx = None
_N_nodes = None
_test_config = None  # dict with n_components, lam, mu


def _init_worker(L_data, L_indices, L_indptr, L_shape, sample_idx, N_nodes, config):
    global _L_data, _L_indices, _L_indptr, _L_shape, _sample_idx, _N_nodes, _test_config
    _L_data = L_data
    _L_indices = L_indices
    _L_indptr = L_indptr
    _L_shape = L_shape
    _sample_idx = sample_idx
    _N_nodes = N_nodes
    _test_config = config


def _get_L():
    return csr_matrix((_L_data, _L_indices, _L_indptr), shape=_L_shape)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Lattice builders ─────────────────────────────────────────────────────

def build_cubic_3d(N):
    """Simple cubic N^3 with periodic boundaries, coord=6."""
    positions = []
    for ix in range(N):
        for iy in range(N):
            for iz in range(N):
                positions.append([float(ix), float(iy), float(iz)])
    positions = np.array(positions)
    N_nodes = len(positions)
    tree = cKDTree(positions, boxsize=float(N))
    all_nbs = tree.query_ball_point(positions, 1.05)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:6]
        neighbours.append(nbs)
    return neighbours, N_nodes


def build_square_2d(N):
    """2D square lattice N^2 with periodic boundaries, coord=4."""
    positions = []
    for ix in range(N):
        for iy in range(N):
            positions.append([float(ix), float(iy)])
    positions = np.array(positions)
    N_nodes = len(positions)
    tree = cKDTree(positions, boxsize=float(N))
    all_nbs = tree.query_ball_point(positions, 1.05)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:4]
        neighbours.append(nbs)
    return neighbours, N_nodes


def build_laplacian(neighbours, N_nodes):
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


# ── Generic simulation worker ────────────────────────────────────────────

def run_single(params):
    """Run simulation with variable number of field components."""
    seed = params['seed']
    label = params['label']

    L = _get_L()
    sample = _sample_idx
    Nn = _N_nodes
    Mm = len(sample)
    n_comp = _test_config['n_components']
    lam = _test_config['lam']
    mu = _test_config['mu']
    transient = TOTAL_STEPS - FFT_N
    dt2 = DT * DT

    rng = np.random.RandomState(seed)

    # Initialise field: shape (n_comp, N_nodes)
    u = [rng.randn(Nn) * AMPLITUDE for _ in range(n_comp)]
    u_prev = [c.copy() for c in u]

    # Time series: (n_comp, M, fft_n)
    ts = np.zeros((n_comp, Mm, FFT_N), dtype=np.float64)
    rec = 0
    t0 = time.time()

    for step in range(TOTAL_STEPS):
        # |u|^2 = sum of squares across components
        u_sq = np.zeros(Nn)
        for c in range(n_comp):
            u_sq += u[c] * u[c]

        # Nonlinear factor: lam * |u|^2 + mu * |u|^4
        u4 = u_sq * u_sq
        nl = lam * u_sq + mu * u4

        # Update each component
        u_next = []
        for c in range(n_comp):
            lap = L.dot(u[c])
            acc = COUPLING * lap + nl * u[c]
            u_n = 2*u[c] - u_prev[c] + dt2*acc - DAMPING*(u[c] - u_prev[c])
            u_next.append(u_n)

        u_prev = u
        u = u_next

        # Record
        if step >= transient:
            for c in range(n_comp):
                ts[c, :, rec] = u[c][sample]
            rec += 1

        # Stability
        if step > 0 and step % 5000 == 0:
            mx = max(np.max(np.abs(u[c])) for c in range(n_comp))
            if np.isnan(mx) or mx > 1e6:
                return {
                    'status': 'unstable', 'seed': seed, 'label': label,
                    'step': step, 'time_seconds': round(time.time()-t0, 1),
                }

    elapsed = time.time() - t0

    # FFT analysis across all components
    consistent = _analyse_fft(ts, Mm, n_comp)
    freqs = sorted([f for f, a, c in consistent if f > 0.001])

    # Spacing
    spacing = {}
    if len(freqs) >= 3:
        sp = np.diff(freqs)
        cv = float(np.std(sp) / np.mean(sp))
        spacing = {
            'n_modes': len(freqs),
            'freq_min': float(freqs[0]), 'freq_max': float(freqs[-1]),
            'max_ratio': float(freqs[-1]/freqs[0]) if freqs[0] > 0 else 0,
            'spacing_cv': cv, 'has_structure': cv > 0.3,
        }

    # Ratio matching
    matches = {}
    for name, target in TARGET_RATIOS.items():
        best_err = float('inf')
        best_r = None
        for i in range(len(freqs)):
            for j in range(i+1, len(freqs)):
                r = freqs[j] / freqs[i]
                err = abs(r - target) / target
                if err < best_err:
                    best_err = err
                    best_r = r
        if best_err < 0.10:
            matches[name] = {'target': float(target), 'measured': float(best_r),
                             'error': float(best_err)}

    return {
        'status': 'ok', 'seed': seed, 'label': label,
        'time_seconds': round(elapsed, 1),
        'n_modes': len(freqs), 'spacing': spacing,
        'matches': matches, 'n_matches': len(matches),
        'freq_range': [float(freqs[0]), float(freqs[-1])] if freqs else [0, 0],
    }


def _analyse_fft(ts, M, n_comp):
    """FFT analysis across all components."""
    freqs_fft = np.fft.rfftfreq(FFT_N, d=DT)
    df = freqs_fft[1] - freqs_fft[0]
    window = np.hanning(FFT_N)

    all_entries = []
    for comp in range(n_comp):
        for k in range(M):
            spec = np.abs(np.fft.rfft(ts[comp, k, :] * window)) / FFT_N
            if len(spec) < 3:
                continue
            max_amp = np.max(spec[1:])
            if max_amp < 1e-15:
                continue
            thresh = 0.03 * max_amp
            for i in range(2, len(spec)-1):
                if spec[i] > spec[i-1] and spec[i] > spec[i+1] and spec[i] > thresh:
                    alpha = np.log(spec[i-1]+1e-30)
                    beta = np.log(spec[i]+1e-30)
                    gamma = np.log(spec[i+1]+1e-30)
                    denom = alpha - 2*beta + gamma
                    p = 0.5*(alpha-gamma)/denom if abs(denom) > 1e-30 else 0
                    true_f = freqs_fft[i] + p*df
                    if true_f > 0.01:
                        all_entries.append((true_f, float(spec[i]), k))

    if not all_entries:
        return []

    all_entries.sort()
    clusters = []
    cur = [all_entries[0]]
    for i in range(1, len(all_entries)):
        center = np.mean([e[0] for e in cur])
        if center > 1e-10 and abs(all_entries[i][0]-center)/center < 0.005:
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
                float(uniq / M)))
    consistent.sort()
    return consistent


# ── Run a single test ─────────────────────────────────────────────────────

def run_test(test_name, description, neighbours, N_nodes, config):
    """Run one ablation test with 3 seeds."""
    log(f"\n{'='*65}")
    log(f"TEST {test_name}: {description}")
    log(f"{'='*65}")
    log(f"  Nodes: {N_nodes}, Components: {config['n_components']}, "
        f"lam={config['lam']}, mu={config['mu']}")

    L = build_laplacian(neighbours, N_nodes)
    rng_s = np.random.default_rng(42)
    sample_idx = np.array(rng_s.choice(N_nodes, size=min(M_SAMPLE, N_nodes), replace=False))

    work_items = [{'seed': s, 'label': f"{test_name}_seed={s}"} for s in SEEDS]

    pool = Pool(processes=min(N_WORKERS, N_SEEDS),
                initializer=_init_worker,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, sample_idx.copy(), N_nodes, config))

    results = []
    for result in pool.imap_unordered(run_single, work_items):
        if result['status'] == 'ok':
            log(f"  {result['label']}: {result['n_modes']} modes, "
                f"{result['n_matches']} matches, {result['time_seconds']:.0f}s")
            for name, m in result['matches'].items():
                log(f"    {name:>20s}: {m['measured']:.4f} err={m['error']:.4%}")
        else:
            log(f"  {result['label']}: UNSTABLE step {result.get('step')}")
        results.append(result)

    pool.close()
    pool.join()

    # Aggregate
    ok = [r for r in results if r['status'] == 'ok']
    summary = {'test': test_name, 'description': description,
               'config': config, 'n_nodes': N_nodes,
               'n_ok': len(ok), 'n_total': len(results)}

    if ok:
        avg_modes = np.mean([r['n_modes'] for r in ok])
        summary['avg_modes'] = float(avg_modes)

        # Per-ratio: how many seeds found each ratio
        ratio_agg = {}
        for name in TARGET_RATIOS:
            errors = [r['matches'][name]['error'] for r in ok if name in r['matches']]
            if errors:
                ratio_agg[name] = {
                    'found_in': len(errors), 'out_of': len(ok),
                    'avg_error': float(np.mean(errors)),
                    'best_error': float(min(errors)),
                }
            else:
                ratio_agg[name] = {'found_in': 0, 'out_of': len(ok)}
        summary['ratios'] = ratio_agg
        summary['n_ratios_found'] = sum(1 for v in ratio_agg.values() if v['found_in'] > 0)

        log(f"\n  SUMMARY: {avg_modes:.0f} modes, "
            f"{summary['n_ratios_found']}/4 ratios matched")
        for name, ra in ratio_agg.items():
            if ra['found_in'] > 0:
                log(f"    {name:>20s}: {ra['found_in']}/{ra['out_of']} seeds, "
                    f"best={ra['best_error']:.4%}")
            else:
                log(f"    {name:>20s}: NOT FOUND")
    else:
        summary['avg_modes'] = 0
        summary['ratios'] = {}
        summary['n_ratios_found'] = 0
        log(f"  ALL RUNS UNSTABLE")

    summary['runs'] = [{
        'seed': r.get('seed'), 'status': r['status'],
        'n_modes': r.get('n_modes', 0), 'n_matches': r.get('n_matches', 0),
        'matches': r.get('matches', {}), 'spacing': r.get('spacing', {}),
        'time_seconds': r.get('time_seconds', 0),
    } for r in results]

    return summary


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("ESSENTIAL INGREDIENT TESTS")
    log("=" * 65)
    log("Ablation study: which components are necessary for 4 ratio matches?")
    log(f"Baseline: 3D cubic N=10, O(3), lam=-6.875, mu=0.005")
    log(f"Workers: {N_WORKERS}, Seeds per test: {N_SEEDS}")
    log("")

    t_start = time.time()
    all_summaries = []

    # ── Baseline: 3D cubic, O(3), full params ──
    log("Building 3D cubic N=10 lattice...")
    nbs_3d, nn_3d = build_cubic_3d(10)
    log(f"  {nn_3d} nodes, coord={len(nbs_3d[0])}")

    baseline_config = {'n_components': 3, 'lam': -6.875, 'mu': 0.005}
    baseline = run_test("BASELINE", "3D cubic N=10, O(3), lam=-6.875, mu=0.005",
                        nbs_3d, nn_3d, baseline_config)
    all_summaries.append(baseline)

    # ── Test A: O(2) — 2 components ──
    config_a = {'n_components': 2, 'lam': -6.875, 'mu': 0.005}
    test_a = run_test("A_O2", "O(2) field: 2 components instead of 3",
                      nbs_3d, nn_3d, config_a)
    all_summaries.append(test_a)

    # ── Test B: phi-4 only (mu=0) ──
    config_b = {'n_components': 3, 'lam': -6.875, 'mu': 0.0}
    test_b = run_test("B_PHI4", "phi-4 only: mu=0 (no quintic term), O(3)",
                      nbs_3d, nn_3d, config_b)
    all_summaries.append(test_b)

    # ── Test C: Scalar O(1) ──
    config_c = {'n_components': 1, 'lam': -6.875, 'mu': 0.005}
    test_c = run_test("C_SCALAR", "Scalar O(1): single component, no vector coupling",
                      nbs_3d, nn_3d, config_c)
    all_summaries.append(test_c)

    # ── Test D: 2D square lattice, O(3) ──
    log("\nBuilding 2D square N=50 lattice...")
    nbs_2d, nn_2d = build_square_2d(50)
    log(f"  {nn_2d} nodes, coord={len(nbs_2d[0])}")

    config_d = {'n_components': 3, 'lam': -6.875, 'mu': 0.005}
    test_d = run_test("D_2D", "2D square N=50 (2500 nodes), O(3) vector field",
                      nbs_2d, nn_2d, config_d)
    all_summaries.append(test_d)

    elapsed = time.time() - t_start

    # ── Final comparison table ──
    log(f"\n{'='*65}")
    log("COMPARISON TABLE")
    log(f"{'='*65}")
    log(f"{'Test':>12} {'Desc':>35} {'Modes':>6} {'d/u':>6} {'H/W':>6} "
        f"{'b/c':>6} {'m/p':>6} {'Total':>6}")
    log("-" * 95)

    for s in all_summaries:
        modes = f"{s['avg_modes']:.0f}" if s['avg_modes'] else "--"
        cols = []
        for name in ["down/up", "Higgs/W", "bottom/charm", "inv_muon/pion"]:
            ra = s.get('ratios', {}).get(name, {})
            if ra.get('found_in', 0) > 0:
                cols.append(f"{ra['best_error']:.2%}")
            else:
                cols.append("  --")
        desc = s['description'][:35]
        total = s.get('n_ratios_found', 0)
        log(f"{s['test']:>12} {desc:>35} {modes:>6} "
            f"{cols[0]:>6} {cols[1]:>6} {cols[2]:>6} {cols[3]:>6} "
            f"  {total}/4")

    # ── Verdict ──
    log(f"\n{'='*65}")
    log("ABLATION VERDICT")
    log(f"{'='*65}")

    baseline_n = baseline.get('n_ratios_found', 0)
    for s in all_summaries[1:]:  # skip baseline
        n = s.get('n_ratios_found', 0)
        if n >= baseline_n:
            log(f"  {s['test']}: {n}/4 matches — NOT ESSENTIAL (removing it didn't help)")
        elif n >= baseline_n - 1:
            log(f"  {s['test']}: {n}/4 matches — MINOR CONTRIBUTION (lost 1 ratio)")
        elif n >= 1:
            log(f"  {s['test']}: {n}/4 matches — PARTIAL CONTRIBUTION (lost {baseline_n-n} ratios)")
        else:
            log(f"  {s['test']}: {n}/4 matches — ESSENTIAL (all ratios lost)")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'essential_ingredients_ablation',
            'elapsed_minutes': round(elapsed / 60, 1),
        },
        'tests': all_summaries,
    }

    out_path = 'results/essential_ingredients.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")
    log(f"Total time: {elapsed/60:.1f} min")


if __name__ == '__main__':
    main()
