#!/usr/bin/env python3
"""
CUBIC LATTICE CONTROL EXPERIMENT
==================================
Critical geometry test: does a SIMPLE CUBIC lattice (coordination 6)
produce the same 4 particle mass ratio matches as FCC (coordination 12)?

If cubic FAILS: equilateral/triangular geometry is essential.
If cubic MATCHES: the geometry argument needs revision.

Simple cubic lattice:
- 1 atom per unit cell (vs 4 for FCC)
- 6 nearest neighbours (vs 12 for FCC)
- N=50 gives 125,000 nodes (vs 500,000 for FCC)

All other parameters identical to Phase 3 vector:
- Vector O(3) field, lam=-6.875, mu=0.005
- damping=5e-6, dt=0.005, 65536 steps
- 400 sample nodes, 10% consistency threshold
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
N_SEEDS = 3

LAM = -6.875
MU = 0.005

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


# ── Simple cubic lattice construction ─────────────────────────────────────

def build_simple_cubic_lattice(N_cells):
    """
    Build simple cubic lattice with periodic boundaries.
    1 atom per unit cell, 6 nearest neighbours per node.
    Total nodes = N^3.
    """
    a = 1.0
    ix, iy, iz = np.mgrid[0:N_cells, 0:N_cells, 0:N_cells]
    positions = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a
    N_nodes = len(positions)
    box = N_cells * a

    # Find 6 nearest neighbours using periodic KDTree
    tree = cKDTree(positions, boxsize=box)
    nn_dist = a  # simple cubic NN distance = lattice constant
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)

    neighbours = []
    nb_counts = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:6]
        neighbours.append(nbs)
        nb_counts.append(len(nbs))

    return positions, neighbours, N_nodes, nb_counts


def build_laplacian(neighbours, N_nodes):
    """Build sparse Laplacian for the cubic lattice."""
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


# ── Worker function ───────────────────────────────────────────────────────

def run_single(params):
    """Run one vector field simulation on the cubic lattice."""
    seed = params['seed']
    label = params['label']

    L = _get_L()
    sample = _sample_idx
    Nn = _N_nodes
    Mm = len(sample)
    transient = TOTAL_STEPS - FFT_N
    dt2 = DT * DT

    rng = np.random.RandomState(seed)
    ux = rng.randn(Nn) * AMPLITUDE
    uy = rng.randn(Nn) * AMPLITUDE
    uz = rng.randn(Nn) * AMPLITUDE
    ux_p, uy_p, uz_p = ux.copy(), uy.copy(), uz.copy()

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

        ux_n = 2*ux - ux_p + dt2*(COUPLING*lap_x + nl*ux) - DAMPING*(ux - ux_p)
        uy_n = 2*uy - uy_p + dt2*(COUPLING*lap_y + nl*uy) - DAMPING*(uy - uy_p)
        uz_n = 2*uz - uz_p + dt2*(COUPLING*lap_z + nl*uz) - DAMPING*(uz - uz_p)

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
                    'status': 'unstable', 'seed': seed, 'label': label,
                    'step': step, 'time_seconds': round(time.time() - t0, 1),
                }

    elapsed = time.time() - t0

    # FFT analysis
    consistent = _analyse_vector_fft(ts, Mm)
    freqs = sorted([f for f, a, c in consistent if f > 0.001])

    # Spacing analysis
    spacing = {}
    if len(freqs) >= 3:
        spacings = np.diff(freqs)
        mean_sp = np.mean(spacings)
        std_sp = np.std(spacings)
        cv = float(std_sp / mean_sp) if mean_sp > 0 else 0
        spacing = {
            'n_modes': len(freqs),
            'freq_min': float(freqs[0]),
            'freq_max': float(freqs[-1]),
            'max_ratio': float(freqs[-1] / freqs[0]) if freqs[0] > 0 else 0,
            'mean_spacing': float(mean_sp),
            'std_spacing': float(std_sp),
            'spacing_cv': cv,
            'has_structure': cv > 0.3,
        }

    # Ratio matching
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
        'seed': seed,
        'label': label,
        'time_seconds': round(elapsed, 1),
        'n_modes': len(freqs),
        'freq_range': [float(freqs[0]), float(freqs[-1])] if freqs else [0, 0],
        'spacing': spacing,
        'matches': matches,
        'n_matches': len(matches),
        'all_freqs': [float(f) for f in freqs],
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
    log("CUBIC LATTICE CONTROL EXPERIMENT")
    log("=" * 65)
    log("QUESTION: Does simple cubic (coord 6) produce the same")
    log("4 ratio matches as FCC (coord 12)?")
    log("")
    log(f"Lattice: SIMPLE CUBIC, N={N}, nodes={N**3:,}")
    log(f"Coordination number: 6 (vs FCC: 12)")
    log(f"Parameters: lam={LAM}, mu={MU}, damping={DAMPING}")
    log(f"Field: vector O(3), dt={DT}, steps={TOTAL_STEPS}")
    log(f"Seeds: {N_SEEDS}, Workers: {N_WORKERS}")
    log("")

    # Build cubic lattice
    log("Building simple cubic lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes, nb_counts = build_simple_cubic_lattice(N)
    log(f"Lattice: {N_nodes:,} nodes, {time.time()-t0:.1f}s")
    log(f"Neighbour counts: min={min(nb_counts)}, max={max(nb_counts)}, "
        f"all_6={sum(1 for c in nb_counts if c == 6)}/{N_nodes}")

    log("Building sparse Laplacian...")
    t0 = time.time()
    L = build_laplacian(neighbours, N_nodes)
    log(f"Laplacian: nnz={L.nnz:,}, {time.time()-t0:.1f}s")
    log(f"Row sum check: min={L.sum(axis=1).min():.1e}, max={L.sum(axis=1).max():.1e}")

    # FCC comparison stats
    log("")
    log("GEOMETRY COMPARISON:")
    log(f"  Simple cubic: {N_nodes:,} nodes, coord=6, nnz={L.nnz:,}")
    log(f"  FCC (Phase 3): 500,000 nodes, coord=12, nnz=6,500,000")
    log(f"  Node ratio: {N_nodes/500000:.2f}x")
    log(f"  Coordination ratio: 6/12 = 0.5x")
    log("")

    # Sample nodes
    rng_sample = np.random.default_rng(42)
    interior = [i for i in range(N_nodes) if len(neighbours[i]) == 6]
    sample_idx = np.array(rng_sample.choice(interior,
                          size=min(M_SAMPLE, len(interior)), replace=False))
    log(f"Sample nodes: {len(sample_idx)}")
    del neighbours, positions

    # Prepare work items (same base seeds as stochastic test for consistency)
    seeds = [1001, 2002, 3003]
    work_items = [{'seed': s, 'label': f"seed={s}"} for s in seeds]

    log(f"Dispatching {len(work_items)} runs to {N_WORKERS} workers...")
    log("")

    # Run
    pool = Pool(processes=N_WORKERS,
                initializer=_init_worker,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, sample_idx.copy(), N_nodes))

    all_results = []
    t_start = time.time()
    for result in pool.imap_unordered(run_single, work_items):
        lbl = result['label']
        if result['status'] == 'ok':
            log(f"  {lbl}: {result['n_modes']} modes, "
                f"{result['n_matches']} matches, {result['time_seconds']:.0f}s")
            if result['spacing']:
                log(f"    Range: {result['freq_range'][0]:.4f}-{result['freq_range'][1]:.4f}, "
                    f"max ratio: {result['spacing']['max_ratio']:.3f}, "
                    f"CV: {result['spacing']['spacing_cv']:.3f}")
            for name, m in result['matches'].items():
                log(f"    {name:>20s}: {m['measured']:.6f} (target {m['target']:.3f}) "
                    f"err={m['error']:.4%}")
        else:
            log(f"  {lbl}: UNSTABLE at step {result.get('step')}")
        all_results.append(result)

    pool.close()
    pool.join()
    elapsed = time.time() - t_start

    # ── Aggregate ──
    log("")
    log("=" * 65)
    log("AGGREGATE RESULTS (across 3 seeds)")
    log("=" * 65)

    ok_runs = [r for r in all_results if r['status'] == 'ok']
    log(f"Stable runs: {len(ok_runs)}/{len(all_results)}")

    if ok_runs:
        avg_modes = np.mean([r['n_modes'] for r in ok_runs])
        log(f"Average modes: {avg_modes:.0f}")

        # Cross-seed stable modes
        if len(ok_runs) >= 2:
            all_freqs_tagged = []
            for ri, r in enumerate(ok_runs):
                for f in r['all_freqs']:
                    all_freqs_tagged.append((f, ri))
            all_freqs_tagged.sort()

            clusters = []
            cur = [all_freqs_tagged[0]]
            for i in range(1, len(all_freqs_tagged)):
                center = np.mean([e[0] for e in cur])
                if center > 1e-10 and abs(all_freqs_tagged[i][0] - center)/center < 0.01:
                    cur.append(all_freqs_tagged[i])
                else:
                    clusters.append(cur)
                    cur = [all_freqs_tagged[i]]
            clusters.append(cur)

            stable = []
            for cl in clusters:
                runs_present = set(e[1] for e in cl)
                if len(runs_present) >= 2:
                    avg_f = np.mean([e[0] for e in cl])
                    stable.append(float(avg_f))
            stable.sort()

            log(f"Cross-seed stable modes (>=2/3 seeds): {len(stable)}")
            if len(stable) >= 2:
                log(f"Stable freq range: {stable[0]:.4f} - {stable[-1]:.4f}")
                log(f"Stable max ratio: {stable[-1]/stable[0]:.3f}")
                spacings = np.diff(stable)
                cv = float(np.std(spacings) / np.mean(spacings))
                log(f"Stable spacing CV: {cv:.3f} "
                    f"({'STRUCTURED' if cv > 0.3 else 'UNIFORM'})")

            # Ratio matching on stable modes
            log("")
            log("RATIO MATCHING ON CROSS-SEED STABLE MODES:")
            n_matches_stable = 0
            for name, target in TARGET_RATIOS.items():
                best_err = float('inf')
                best_ratio = None
                for i in range(len(stable)):
                    for j in range(i + 1, len(stable)):
                        ratio = stable[j] / stable[i]
                        err = abs(ratio - target) / target
                        if err < best_err:
                            best_err = err
                            best_ratio = ratio
                if best_err < 0.10:
                    n_matches_stable += 1
                    log(f"  {name:>20s}: target={target:.3f}, measured={best_ratio:.6f}, "
                        f"error={best_err:.4%}  ** MATCH **")
                else:
                    log(f"  {name:>20s}: target={target:.3f}, best={best_ratio:.6f}, "
                        f"error={best_err:.2%}  (no match)")

        # Per-ratio summary across individual runs
        log("")
        log("PER-RATIO AVERAGES (individual run matching):")
        for name in TARGET_RATIOS:
            errors = [r['matches'][name]['error'] for r in ok_runs if name in r['matches']]
            if errors:
                log(f"  {name:>20s}: avg={np.mean(errors):.4%}, "
                    f"best={min(errors):.4%}, found in {len(errors)}/{len(ok_runs)} runs")
            else:
                log(f"  {name:>20s}: NOT FOUND in any run")

    # ── FCC comparison ──
    log("")
    log("=" * 65)
    log("FCC vs CUBIC COMPARISON")
    log("=" * 65)
    log(f"{'':>20} {'FCC (Phase 3)':>15} {'CUBIC (this)':>15}")
    log(f"{'Coordination':>20} {'12':>15} {'6':>15}")
    log(f"{'Nodes':>20} {'500,000':>15} {f'{N_nodes:,}':>15}")
    log(f"{'Avg modes':>20} {'65-83':>15} {f'{avg_modes:.0f}' if ok_runs else 'n/a':>15}")
    if ok_runs:
        cubic_matches = max(r['n_matches'] for r in ok_runs)
        log(f"{'Matches (best run)':>20} {'4/4':>15} {f'{cubic_matches}/4':>15}")

    # ── Verdict ──
    log("")
    log("=" * 65)
    log("VERDICT")
    log("=" * 65)

    if not ok_runs:
        verdict = "CUBIC_UNSTABLE"
        log("Cubic lattice is UNSTABLE with these parameters.")
        log("Cannot compare — different stability regime.")
    elif n_matches_stable >= 4:
        verdict = "CUBIC_ALSO_MATCHES"
        log("CUBIC LATTICE ALSO PRODUCES 4/4 MATCHES.")
        log("The geometry argument needs revision — results are NOT specific")
        log("to equilateral/FCC geometry.")
    elif n_matches_stable >= 2:
        verdict = "CUBIC_PARTIAL"
        log(f"Cubic produces {n_matches_stable}/4 matches (partial).")
        log("Some ratios are geometry-dependent, others are not.")
    else:
        verdict = "CUBIC_FAILS"
        log(f"Cubic produces only {n_matches_stable}/4 matches.")
        log("EQUILATERAL GEOMETRY IS ESSENTIAL for the full mass ratio spectrum.")
        log("The FCC coordination number 12 produces fundamentally different")
        log("resonance structure than cubic coordination 6.")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'cubic_lattice_control',
            'lattice_type': 'SIMPLE_CUBIC',
            'coordination': 6,
            'N': N, 'total_nodes': N_nodes,
            'lambda': LAM, 'mu': MU, 'damping': DAMPING,
            'field_type': 'vector_O3',
            'n_seeds': N_SEEDS,
            'elapsed_hours': round(elapsed / 3600, 2),
        },
        'fcc_comparison': {
            'fcc_coordination': 12,
            'fcc_nodes': 500000,
            'fcc_matches': 4,
            'cubic_coordination': 6,
            'cubic_nodes': N_nodes,
        },
        'runs': [{
            'seed': r.get('seed'), 'status': r['status'],
            'n_modes': r.get('n_modes', 0), 'n_matches': r.get('n_matches', 0),
            'matches': r.get('matches', {}),
            'spacing': r.get('spacing', {}),
            'freq_range': r.get('freq_range', [0, 0]),
            'time_seconds': r.get('time_seconds', 0),
        } for r in all_results],
        'cross_seed_stable_modes': stable if ok_runs and len(ok_runs) >= 2 else [],
        'n_stable_matches': n_matches_stable if ok_runs else 0,
        'verdict': verdict,
    }

    out_path = 'results/cubic_control.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
