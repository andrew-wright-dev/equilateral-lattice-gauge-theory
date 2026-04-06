#!/usr/bin/env python3
"""
DISORDERED LATTICE CONTROL EXPERIMENT
=======================================
Critical universality test: do the 4 ratio matches arise from ANY
network of coupled oscillators, or do they require lattice regularity?

Construction:
- 125,000 Poisson-distributed random points in periodic cubic box
- Each point connected to its 6 nearest neighbours (same as cubic)
- Irregular spacing, no translational symmetry, no crystal structure

If disordered MATCHES: ratios are properties of the O(3) nonlinear
field equation itself, independent of ANY lattice structure.

If disordered FAILS: lattice regularity (periodic structure) matters,
even though specific geometry (FCC vs cubic) doesn't.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json
import time
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────

N_POINTS = 125000
N_NEIGHBOURS = 6
BOX_SIZE = 50.0  # same box as cubic N=50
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


# ── Disordered point cloud construction ───────────────────────────────────

def build_disordered_network(n_points, box_size, n_neighbours, rng_seed=12345):
    """
    Build a disordered network:
    - n_points random positions in [0, box_size)^3
    - Each point connected to its n_neighbours nearest neighbours
    - Periodic boundary conditions via cKDTree boxsize
    - Connections are symmetrised (if i->j then j->i)

    Returns positions, neighbour lists, N_nodes, neighbour count stats.
    """
    rng = np.random.RandomState(rng_seed)
    positions = rng.uniform(0, box_size, size=(n_points, 3))
    N_nodes = n_points

    # Find nearest neighbours with periodic boundaries
    tree = cKDTree(positions, boxsize=box_size)
    # Query n_neighbours+1 because the closest is the point itself
    distances, indices = tree.query(positions, k=n_neighbours + 1)

    # Build symmetric neighbour lists
    nb_sets = [set() for _ in range(N_nodes)]
    for i in range(N_nodes):
        for j_idx in range(1, n_neighbours + 1):  # skip self (index 0)
            j = indices[i, j_idx]
            nb_sets[i].add(j)
            nb_sets[j].add(i)  # symmetrise

    neighbours = [sorted(s) for s in nb_sets]
    nb_counts = [len(nb) for nb in neighbours]

    # Distance statistics
    nn_dists = distances[:, 1]  # nearest neighbour distances

    return positions, neighbours, N_nodes, nb_counts, nn_dists


def build_laplacian(neighbours, N_nodes):
    """Build sparse Laplacian from neighbour lists."""
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


# ── Worker function ───────────────────────────────────────────────────────

def run_single(params):
    """Run one vector field simulation on disordered network."""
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
        spacings_arr = np.diff(freqs)
        mean_sp = np.mean(spacings_arr)
        std_sp = np.std(spacings_arr)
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
    log("DISORDERED LATTICE CONTROL EXPERIMENT")
    log("=" * 65)
    log("QUESTION: Do the 4 ratio matches arise from ANY network")
    log("of coupled oscillators, or do they require lattice regularity?")
    log("")
    log(f"Points: {N_POINTS:,} random (Poisson) in [{0},{BOX_SIZE}]^3")
    log(f"Neighbours: {N_NEIGHBOURS} nearest (same count as cubic)")
    log(f"Parameters: lam={LAM}, mu={MU}, damping={DAMPING}")
    log(f"Field: vector O(3), dt={DT}, steps={TOTAL_STEPS}")
    log(f"Seeds: {N_SEEDS}, Workers: {N_WORKERS}")
    log("")

    # Build disordered network
    log("Generating random point cloud and finding neighbours...")
    t0 = time.time()
    positions, neighbours, N_nodes, nb_counts, nn_dists = \
        build_disordered_network(N_POINTS, BOX_SIZE, N_NEIGHBOURS)
    log(f"Network: {N_nodes:,} nodes, {time.time()-t0:.1f}s")
    log(f"Neighbour counts: min={min(nb_counts)}, max={max(nb_counts)}, "
        f"mean={np.mean(nb_counts):.1f}, median={np.median(nb_counts):.0f}")
    log(f"  (note: symmetrisation gives some nodes > {N_NEIGHBOURS} neighbours)")
    log(f"NN distances: min={np.min(nn_dists):.4f}, max={np.max(nn_dists):.4f}, "
        f"mean={np.mean(nn_dists):.4f}, std={np.std(nn_dists):.4f}")

    log("Building sparse Laplacian...")
    t0 = time.time()
    L = build_laplacian(neighbours, N_nodes)
    log(f"Laplacian: nnz={L.nnz:,}, {time.time()-t0:.1f}s")
    log(f"Row sum check: min={L.sum(axis=1).min():.1e}, max={L.sum(axis=1).max():.1e}")

    # Comparison
    log("")
    log("GEOMETRY COMPARISON:")
    log(f"  Disordered:     {N_nodes:,} nodes, avg coord={np.mean(nb_counts):.1f}, "
        f"nnz={L.nnz:,}")
    log(f"  Simple cubic:   125,000 nodes, coord=6, nnz=875,000")
    log(f"  FCC (Phase 3):  500,000 nodes, coord=12, nnz=6,500,000")
    log(f"  KEY DIFFERENCE: No translational symmetry, no crystal structure")
    log("")

    # Sample nodes
    rng_sample = np.random.default_rng(42)
    sample_idx = np.array(rng_sample.choice(N_nodes, size=min(M_SAMPLE, N_nodes),
                                            replace=False))
    log(f"Sample nodes: {len(sample_idx)}")
    del positions  # free memory

    # Prepare work items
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
            if result['n_matches'] < 4:
                missing = [n for n in TARGET_RATIOS if n not in result['matches']]
                log(f"    MISSING: {', '.join(missing)}")
        else:
            log(f"  {lbl}: UNSTABLE at step {result.get('step')}")
        all_results.append(result)

    pool.close()
    pool.join()
    elapsed = time.time() - t_start

    # ── Aggregate ──
    log("")
    log("=" * 65)
    log("AGGREGATE RESULTS")
    log("=" * 65)

    ok_runs = [r for r in all_results if r['status'] == 'ok']
    log(f"Stable runs: {len(ok_runs)}/{len(all_results)}")

    n_matches_stable = 0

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
                    stable.append(float(np.mean([e[0] for e in cl])))
            stable.sort()

            log(f"Cross-seed stable modes (>=2/3 seeds): {len(stable)}")
            if len(stable) >= 2:
                log(f"Stable freq range: {stable[0]:.4f} - {stable[-1]:.4f}")
                log(f"Stable max ratio: {stable[-1]/stable[0]:.3f}")
                sp = np.diff(stable)
                cv = float(np.std(sp) / np.mean(sp))
                log(f"Stable spacing CV: {cv:.3f} "
                    f"({'STRUCTURED' if cv > 0.3 else 'UNIFORM'})")

            # Ratio matching on stable modes
            log("")
            log("RATIO MATCHING ON CROSS-SEED STABLE MODES:")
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
                        f"error={best_err:.2%}  (NO MATCH)")
    else:
        avg_modes = 0
        stable = []

    # ── Three-way comparison ──
    log("")
    log("=" * 65)
    log("THREE-WAY COMPARISON: FCC vs CUBIC vs DISORDERED")
    log("=" * 65)
    log(f"{'':>20} {'FCC':>12} {'Cubic':>12} {'Disordered':>12}")
    log(f"{'Coordination':>20} {'12':>12} {'6':>12} {f'{np.mean(nb_counts):.1f}':>12}")
    log(f"{'Regularity':>20} {'crystal':>12} {'crystal':>12} {'random':>12}")
    log(f"{'Nodes':>20} {'500,000':>12} {'125,000':>12} {f'{N_nodes:,}':>12}")
    log(f"{'Avg modes':>20} {'65-83':>12} {'128':>12} "
        f"{f'{avg_modes:.0f}' if ok_runs else 'n/a':>12}")
    if ok_runs:
        log(f"{'Matches':>20} {'4/4':>12} {'4/4':>12} "
            f"{f'{n_matches_stable}/4':>12}")

    # ── Verdict ──
    log("")
    log("=" * 65)
    log("VERDICT")
    log("=" * 65)

    if not ok_runs:
        verdict = "DISORDERED_UNSTABLE"
        log("Disordered network is UNSTABLE with these parameters.")
    elif n_matches_stable >= 4:
        verdict = "DISORDERED_ALSO_MATCHES"
        log("DISORDERED NETWORK ALSO PRODUCES 4/4 MATCHES.")
        log("The ratios are a property of the O(3) nonlinear field equation")
        log("ITSELF — independent of any lattice structure whatsoever.")
        log("This is a mathematical property, not a geometric one.")
    elif n_matches_stable >= 2:
        verdict = "DISORDERED_PARTIAL"
        log(f"Disordered produces {n_matches_stable}/4 matches (partial).")
        log("Some ratios survive disorder, others require regularity.")
    else:
        verdict = "DISORDERED_FAILS"
        log(f"Disordered produces only {n_matches_stable}/4 matches.")
        log("LATTICE REGULARITY IS ESSENTIAL.")
        log("The ratios require periodic crystal structure, even though")
        log("they don't require a specific crystal type (FCC vs cubic).")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'disordered_lattice_control',
            'network_type': 'POISSON_RANDOM',
            'n_points': N_POINTS,
            'n_neighbours_target': N_NEIGHBOURS,
            'actual_avg_coord': float(np.mean(nb_counts)),
            'actual_max_coord': int(max(nb_counts)),
            'box_size': BOX_SIZE,
            'lambda': LAM, 'mu': MU, 'damping': DAMPING,
            'field_type': 'vector_O3',
            'n_seeds': N_SEEDS,
            'elapsed_hours': round(elapsed / 3600, 2),
        },
        'network_stats': {
            'nn_dist_mean': float(np.mean(nn_dists)),
            'nn_dist_std': float(np.std(nn_dists)),
            'nn_dist_min': float(np.min(nn_dists)),
            'nn_dist_max': float(np.max(nn_dists)),
            'coord_mean': float(np.mean(nb_counts)),
            'coord_std': float(np.std(nb_counts)),
        },
        'three_way_comparison': {
            'fcc': {'coord': 12, 'nodes': 500000, 'matches': 4, 'regularity': 'crystal'},
            'cubic': {'coord': 6, 'nodes': 125000, 'matches': 4, 'regularity': 'crystal'},
            'disordered': {'coord': float(np.mean(nb_counts)), 'nodes': N_nodes,
                          'matches': n_matches_stable, 'regularity': 'random'},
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
        'n_stable_matches': n_matches_stable,
        'verdict': verdict,
    }

    out_path = 'results/disordered_control.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
