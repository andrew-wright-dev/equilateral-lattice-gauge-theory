#!/usr/bin/env python3
"""
DIFFERENT DYNAMICS CONTROL TEST
=================================
Tests whether the 4 mass ratios are specific to phi-4 coupling
or universal to ALL nonlinear coupled oscillator systems.

Test 1: QUADRATIC (phi-3): lam * |u| * u  (odd power → asymmetric potential)
Test 2: DUFFING array: -omega^2*u - beta*u^3 + coupling*L@u  (textbook nonlinear osc)
Test 3: SINE-GORDON: coupling*L@u - sin(u)  (topological field theory, scalar)

All on cubic N=10 (1000 nodes) for speed. Same FFT analysis pipeline.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json
import time
from datetime import datetime

# ── Shared config ─────────────────────────────────────────────────────────

DT = 0.005
COUPLING = 1.0
DAMPING = 5e-6
AMPLITUDE = 0.5
TOTAL_STEPS = 65536
FFT_N = 16384
M_SAMPLE = 200
NODE_THRESHOLD = 0.10
N_WORKERS = 14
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


# ── Lattice ───────────────────────────────────────────────────────────────

def build_cubic(N):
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
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L[i, i] = -len(neighbours[i])
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L), N_nodes


# ── Three dynamics models ────────────────────────────────────────────────

def run_phi3(params):
    """Test 1: Quadratic nonlinearity (phi-3). O(2) field.
    Force = coupling*L@u + lam * |u| * u  (NOT |u|^2 * u)
    """
    return _run_generic(params, dynamics='phi3', n_comp=2,
                        lam=-6.875, extra={})


def run_duffing(params):
    """Test 2: Coupled Duffing oscillators. O(2) field.
    Force = -omega^2*u - beta*u^3 + coupling*L@u
    """
    return _run_generic(params, dynamics='duffing', n_comp=2,
                        lam=0, extra={'omega': 1.0, 'beta': 0.5})


def run_sine_gordon(params):
    """Test 3: Sine-Gordon equation. Scalar field.
    Force = coupling*L@u - sin(u)
    """
    return _run_generic(params, dynamics='sine_gordon', n_comp=1,
                        lam=0, extra={})


def run_baseline(params):
    """Baseline: phi-4 + phi-6 (mu via u^4 hardcoded), O(2)."""
    return _run_generic(params, dynamics='phi4_baseline', n_comp=2,
                        lam=-6.875, extra={})


def _run_generic(params, dynamics, n_comp, lam, extra):
    """Generic simulation with pluggable dynamics."""
    seed = params['seed']
    label = params['label']

    L = _get_L()
    sample = _sample_idx
    Nn = _N_nodes
    Mm = len(sample)
    transient = TOTAL_STEPS - FFT_N
    dt2 = DT * DT

    rng = np.random.RandomState(seed)
    u = [rng.randn(Nn) * AMPLITUDE for _ in range(n_comp)]
    u_prev = [c.copy() for c in u]

    ts = np.zeros((n_comp, Mm, FFT_N), dtype=np.float64)
    rec = 0
    t0 = time.time()

    for step in range(TOTAL_STEPS):
        u_next = []

        if dynamics == 'phi4_baseline':
            # Standard phi-4: lam * |u|^2 * u_i (same as Phase 3 without mu term)
            u_sq = np.zeros(Nn)
            for c in range(n_comp):
                u_sq += u[c] * u[c]
            nl_factor = lam * u_sq + 0.005 * u_sq * u_sq  # include mu=0.005

            for c in range(n_comp):
                lap = L.dot(u[c])
                acc = COUPLING * lap + nl_factor * u[c]
                u_n = 2*u[c] - u_prev[c] + dt2*acc - DAMPING*(u[c] - u_prev[c])
                u_next.append(u_n)

        elif dynamics == 'phi3':
            # |u| = sqrt(u1^2 + u2^2), force = lam * |u| * u_i
            u_sq = np.zeros(Nn)
            for c in range(n_comp):
                u_sq += u[c] * u[c]
            u_mag = np.sqrt(u_sq + 1e-30)  # avoid div by zero

            for c in range(n_comp):
                lap = L.dot(u[c])
                nl = lam * u_mag * u[c]
                acc = COUPLING * lap + nl
                u_n = 2*u[c] - u_prev[c] + dt2*acc - DAMPING*(u[c] - u_prev[c])
                u_next.append(u_n)

        elif dynamics == 'duffing':
            # Coupled Duffing: -omega^2*u - beta*u^3 + coupling*L@u
            omega = extra['omega']
            beta = extra['beta']
            u_sq = np.zeros(Nn)
            for c in range(n_comp):
                u_sq += u[c] * u[c]

            for c in range(n_comp):
                lap = L.dot(u[c])
                # Duffing: linear restoring + cubic hardening + coupling
                acc = -omega*omega*u[c] - beta*u_sq*u[c] + COUPLING*lap
                u_n = 2*u[c] - u_prev[c] + dt2*acc - DAMPING*(u[c] - u_prev[c])
                u_next.append(u_n)

        elif dynamics == 'sine_gordon':
            # Sine-Gordon: coupling*L@u - sin(u)
            for c in range(n_comp):
                lap = L.dot(u[c])
                acc = COUPLING * lap - np.sin(u[c])
                u_n = 2*u[c] - u_prev[c] + dt2*acc - DAMPING*(u[c] - u_prev[c])
                u_next.append(u_n)

        u_prev = u
        u = u_next

        if step >= transient:
            for c in range(n_comp):
                ts[c, :, rec] = u[c][sample]
            rec += 1

        if step > 0 and step % 5000 == 0:
            mx = max(np.max(np.abs(u[c])) for c in range(n_comp))
            if np.isnan(mx) or mx > 1e6:
                return {
                    'status': 'unstable', 'seed': seed, 'label': label,
                    'dynamics': dynamics, 'step': step,
                    'time_seconds': round(time.time()-t0, 1),
                }

    elapsed = time.time() - t0

    # FFT analysis
    consistent = _analyse_fft(ts, Mm, n_comp)
    freqs = sorted([f for f, a, c in consistent if f > 0.001])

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
        'dynamics': dynamics, 'n_components': n_comp,
        'time_seconds': round(elapsed, 1),
        'n_modes': len(freqs), 'spacing': spacing,
        'matches': matches, 'n_matches': len(matches),
        'freq_range': [float(freqs[0]), float(freqs[-1])] if freqs else [0, 0],
    }


def _analyse_fft(ts, M, n_comp):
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
                    beta_v = np.log(spec[i]+1e-30)
                    gamma = np.log(spec[i+1]+1e-30)
                    denom = alpha - 2*beta_v + gamma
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


# ── Run one test suite ────────────────────────────────────────────────────

def run_test(test_name, description, worker_fn, L, N_nodes, sample_idx):
    log(f"\n{'='*65}")
    log(f"TEST {test_name}: {description}")
    log(f"{'='*65}")

    work_items = [{'seed': s, 'label': f"{test_name}_seed={s}"} for s in SEEDS]

    pool = Pool(processes=min(N_WORKERS, len(SEEDS)),
                initializer=_init_worker,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, sample_idx.copy(), N_nodes))

    results = []
    for result in pool.imap_unordered(worker_fn, work_items):
        if result['status'] == 'ok':
            log(f"  {result['label']}: {result['n_modes']} modes, "
                f"{result['n_matches']} matches, {result['time_seconds']:.0f}s")
            for name, m in result['matches'].items():
                log(f"    {name:>20s}: {m['measured']:.4f} err={m['error']:.4%}")
            if result['n_matches'] < 4:
                missing = [n for n in TARGET_RATIOS if n not in result['matches']]
                if missing:
                    log(f"    MISSING: {', '.join(missing)}")
        else:
            log(f"  {result['label']}: UNSTABLE step {result.get('step')}")
        results.append(result)

    pool.close()
    pool.join()

    ok = [r for r in results if r['status'] == 'ok']
    summary = {
        'test': test_name, 'description': description,
        'dynamics': results[0].get('dynamics') if results else '',
        'n_components': results[0].get('n_components', 0) if results else 0,
        'n_ok': len(ok), 'n_total': len(results),
    }

    if ok:
        summary['avg_modes'] = float(np.mean([r['n_modes'] for r in ok]))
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

        log(f"\n  SUMMARY: {summary['avg_modes']:.0f} modes, "
            f"{summary['n_ratios_found']}/4 ratios")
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
        log("  ALL UNSTABLE")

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
    log("DIFFERENT DYNAMICS CONTROL TEST")
    log("=" * 65)
    log("Does the choice of nonlinear dynamics matter?")
    log("All tests: cubic N=10, 1000 nodes, same FFT pipeline")
    log("")

    t_start = time.time()

    # Build lattice once
    log("Building cubic N=10...")
    L, N_nodes = build_cubic(10)
    log(f"  {N_nodes} nodes, nnz={L.nnz}")

    rng_s = np.random.default_rng(42)
    sample_idx = np.array(rng_s.choice(N_nodes, size=min(M_SAMPLE, N_nodes), replace=False))

    all_summaries = []

    # ── Baseline: phi-4 + phi-6, O(2) ──
    baseline = run_test("BASELINE", "phi-4 + phi-6, O(2), lam=-6.875",
                        run_baseline, L, N_nodes, sample_idx)
    all_summaries.append(baseline)

    # ── Test 1: phi-3 (quadratic nonlinearity) ──
    test1 = run_test("1_PHI3",
                     "phi-3: lam*|u|*u (quadratic NL), O(2)",
                     run_phi3, L, N_nodes, sample_idx)
    all_summaries.append(test1)

    # ── Test 2: Duffing ──
    test2 = run_test("2_DUFFING",
                     "Duffing: -w^2*u - beta*u^3 + L@u, O(2)",
                     run_duffing, L, N_nodes, sample_idx)
    all_summaries.append(test2)

    # ── Test 3: Sine-Gordon ──
    test3 = run_test("3_SINE_GORDON",
                     "Sine-Gordon: L@u - sin(u), scalar",
                     run_sine_gordon, L, N_nodes, sample_idx)
    all_summaries.append(test3)

    elapsed = time.time() - t_start

    # ── Comparison ──
    log(f"\n{'='*65}")
    log("COMPARISON TABLE")
    log(f"{'='*65}")
    log(f"{'Test':>15} {'Dynamics':>20} {'Comp':>5} {'Modes':>6} "
        f"{'d/u':>7} {'H/W':>7} {'b/c':>7} {'m/p':>7} {'Tot':>5}")
    log("-" * 90)

    for s in all_summaries:
        modes = f"{s['avg_modes']:.0f}" if s.get('avg_modes') else "--"
        nc = s.get('n_components', '?')
        cols = []
        for name in ["down/up", "Higgs/W", "bottom/charm", "inv_muon/pion"]:
            ra = s.get('ratios', {}).get(name, {})
            if ra.get('found_in', 0) > 0:
                cols.append(f"{ra['best_error']:.3%}")
            else:
                cols.append("   --")
        total = s.get('n_ratios_found', 0)
        dyn = s.get('dynamics', s['test'])[:20]
        log(f"{s['test']:>15} {dyn:>20} {nc:>5} {modes:>6} "
            f"{cols[0]:>7} {cols[1]:>7} {cols[2]:>7} {cols[3]:>7} "
            f"  {total}/4")

    # ── Verdict ──
    log(f"\n{'='*65}")
    log("VERDICT")
    log(f"{'='*65}")

    baseline_n = all_summaries[0].get('n_ratios_found', 0)
    all_match = all(s.get('n_ratios_found', 0) >= baseline_n for s in all_summaries[1:])
    any_fail = any(s.get('n_ratios_found', 0) < baseline_n for s in all_summaries[1:])

    if all_match:
        log("ALL DYNAMICS PRODUCE THE SAME RATIOS.")
        log("The ratios are universal to coupled nonlinear oscillator systems,")
        log("independent of the specific form of the nonlinearity.")
        verdict = "UNIVERSAL"
    elif any_fail:
        for s in all_summaries[1:]:
            n = s.get('n_ratios_found', 0)
            if n < baseline_n:
                log(f"  {s['test']}: {n}/{baseline_n} — dynamics MATTERS for this form")
            else:
                log(f"  {s['test']}: {n}/{baseline_n} — same as baseline")
        verdict = "DYNAMICS_DEPENDENT"
    else:
        verdict = "INCONCLUSIVE"

    log(f"\nVerdict: {verdict}")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'different_dynamics_control',
            'lattice': 'cubic_N10',
            'n_nodes': N_nodes,
            'elapsed_minutes': round(elapsed / 60, 1),
        },
        'tests': all_summaries,
        'verdict': verdict,
    }

    out_path = 'results/different_dynamics_control.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
