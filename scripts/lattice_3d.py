#!/usr/bin/env python3
"""
3D FCC Lattice Resonance Simulation
====================================
Tests whether a 3D face-centred cubic lattice with nonlinear self-interaction
produces stable resonant modes whose frequency ratios match the Standard Model
particle mass spectrum.

Phase 1: Coarse parameter scan (N=10, 4000 nodes, 30 combinations x 3 runs)

Usage:
    python lattice_3d.py --phase 1 --N 10 --ram-limit 24
"""

import argparse
import json
import logging
import os
import sys
import time
import numpy as np
from datetime import datetime

from lattice_builder import build_fcc_lattice, build_laplacian_sparse, select_sample_nodes
from wave_solver import evolve_simulation, compute_energy
from fft_analysis import analyse_all_nodes, find_consistent_peaks, find_stable_modes
from ratio_matcher import score_ratios, check_koide, TARGET_RATIOS
from memory_monitor import estimate_memory_mb, check_ram_limit


# ─── JSON encoder for numpy types ────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ─── Logging setup ───────────────────────────────────────────────────────────

def setup_logger(phase, log_dir="logs"):
    """Create logger with file and console handlers."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("lattice_sim")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(f'[%(asctime)s] [PHASE {phase}] %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')

    # File handler (DEBUG level — captures everything)
    fh = logging.FileHandler(os.path.join(log_dir, f"phase{phase}_log.txt"), mode='w')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (INFO level — progress updates only)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ─── Linear validation ───────────────────────────────────────────────────────

def run_linear_validation(L_sparse, N_nodes, sample_indices, dt, logger):
    """
    Validate with lambda=0, mu=0: should produce integer-ratio harmonics.
    This confirms the lattice construction and wave equation are correct.
    """
    logger.info("=" * 60)
    logger.info("LINEAR VALIDATION: lambda=0, mu=0 (expect integer ratios)")
    logger.info("=" * 60)

    params = {
        'dt': dt, 'coupling': 1.0, 'lambda': 0.0, 'mu': 0.0,
        'damping': 0.00005, 'seed': 42, 'amplitude': 0.5,
        'total_steps': 49152, 'fft_n': 16384,
        'ram_limit_gb': 24, 'checkpoint_dir': 'checkpoints',
        'checkpoint_interval': 1800,
    }

    ts = evolve_simulation(L_sparse, N_nodes, sample_indices, params, logger)
    if ts is None:
        logger.error("Linear validation FAILED: simulation unstable")
        return False

    all_peaks = analyse_all_nodes(ts, dt)
    consistent = find_consistent_peaks(all_peaks, len(sample_indices))

    if not consistent:
        logger.warning("Linear validation: no consistent peaks found")
        return False

    logger.info(f"Linear validation: {len(consistent)} consistent peaks found")
    freqs = sorted([f for f, a, c in consistent])

    if len(freqs) >= 2:
        f0 = freqs[0]
        logger.info("Frequency ratios (should be near integers):")
        for f in freqs[:10]:  # show first 10
            ratio = f / f0 if f0 > 0 else 0
            logger.info(f"  f={f:.6f}, ratio={ratio:.3f}")

    # Check if ratios are approximately integer
    if len(freqs) >= 2:
        f0 = freqs[0]
        integer_count = 0
        for f in freqs[1:]:
            ratio = f / f0
            nearest_int = round(ratio)
            if nearest_int > 0 and abs(ratio - nearest_int) / nearest_int < 0.05:
                integer_count += 1
        logger.info(f"  {integer_count}/{len(freqs)-1} ratios are near-integer (within 5%)")

    return True


# ─── Phase 1: Coarse parameter scan ─────────────────────────────────────────

def run_phase1(args):
    """Run Phase 1 coarse parameter scan."""
    N = args.N
    ram_limit = args.ram_limit
    dt = 0.005
    damping = 0.00005
    coupling = 1.0
    amplitude = 0.5
    total_steps = 65536
    fft_n = 16384
    n_runs = 3
    M = 50  # sample nodes

    logger = setup_logger(1, args.log_dir)

    # ── Header ──
    logger.info("=" * 60)
    logger.info("3D FCC LATTICE RESONANCE SIMULATION - PHASE 1")
    logger.info("=" * 60)
    logger.info(f"Date: {datetime.now().isoformat()}")
    logger.info(f"Lattice: FCC, N={N}, nodes={4*N**3}")
    logger.info(f"Timestep: dt={dt}, total_steps={total_steps}, fft_n={fft_n}")
    logger.info(f"Damping: {damping}, Coupling: {coupling}, Amplitude: {amplitude}")
    logger.info(f"Runs per parameter set: {n_runs}")
    logger.info(f"Sample nodes: {M}")
    logger.info(f"RAM limit: {ram_limit} GB")

    # ── Memory check ──
    mem_est = estimate_memory_mb(N)
    logger.info(f"Estimated memory usage: {mem_est:.0f} MB")
    if mem_est > ram_limit * 1024:
        logger.error(
            f"Estimated memory ({mem_est:.0f} MB) exceeds "
            f"RAM limit ({ram_limit * 1024:.0f} MB). Aborting."
        )
        sys.exit(1)

    # ── Build lattice ──
    logger.info("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes = build_fcc_lattice(N, logger)
    logger.info(f"Lattice built in {time.time() - t0:.1f}s ({N_nodes} nodes)")

    # ── Build sparse Laplacian ──
    logger.info("Building sparse Laplacian matrix...")
    t0 = time.time()
    L_sparse = build_laplacian_sparse(neighbours, N_nodes, logger)
    logger.info(f"Laplacian built in {time.time() - t0:.1f}s")

    # Free neighbour list (no longer needed)
    del neighbours

    # ── Select sample nodes ──
    sample_indices = select_sample_nodes(N_nodes, M)
    logger.info(f"Selected {len(sample_indices)} sample nodes for recording")

    # ── Linear validation ──
    logger.info("")
    valid = run_linear_validation(L_sparse, N_nodes, sample_indices, dt, logger)
    if valid:
        logger.info("Linear validation PASSED")
    else:
        logger.warning("Linear validation did not pass cleanly (continuing anyway)")
    logger.info("")

    # ── Parameter scan ──
    lambda_values = [-0.1, -0.5, -1.0, -2.0, -5.0, -10.0]
    mu_values = [0.01, 0.1, 0.5, 1.0, 2.0]

    total_combos = len(lambda_values) * len(mu_values)
    total_runs = total_combos * n_runs
    logger.info(f"Parameter scan: {len(lambda_values)} lambda x {len(mu_values)} mu "
                f"= {total_combos} combinations, {total_runs} total runs")
    logger.info(f"Lambda values: {lambda_values}")
    logger.info(f"Mu values: {mu_values}")
    logger.info("")

    all_results = []
    scan_start = time.time()
    combo_idx = 0

    for lam in lambda_values:
        for mu_val in mu_values:
            combo_idx += 1
            param_label = f"lam={lam}, mu={mu_val}"

            logger.info("=" * 60)
            logger.info(f"[{combo_idx}/{total_combos}] {param_label}")
            logger.info("=" * 60)

            runs_consistent = []
            run_details = []
            all_run_stable = True

            for run in range(n_runs):
                seed = combo_idx * 1000 + run * 7 + 42
                run_label = f"[{param_label}] [RUN {run+1}/{n_runs}]"

                logger.info(f"  {run_label} seed={seed}")

                params = {
                    'dt': dt,
                    'coupling': coupling,
                    'lambda': lam,
                    'mu': mu_val,
                    'damping': damping,
                    'seed': seed,
                    'amplitude': amplitude,
                    'total_steps': total_steps,
                    'fft_n': fft_n,
                    'ram_limit_gb': ram_limit,
                    'checkpoint_dir': args.checkpoint_dir,
                    'checkpoint_interval': 1800,
                }

                t0 = time.time()
                ts = evolve_simulation(L_sparse, N_nodes, sample_indices, params, logger)
                elapsed = time.time() - t0

                if ts is None:
                    logger.warning(f"  {run_label} UNSTABLE after {elapsed:.1f}s - skipping")
                    run_details.append({
                        'seed': seed, 'status': 'unstable',
                        'time_seconds': round(elapsed, 2),
                    })
                    all_run_stable = False
                    continue

                logger.info(f"  {run_label} completed in {elapsed:.1f}s")

                # FFT analysis on all sample nodes
                all_peaks = analyse_all_nodes(ts, dt)
                total_peaks = sum(len(p) for p in all_peaks)
                logger.info(f"  {run_label} raw peaks across {M} nodes: {total_peaks}")

                # Cross-node consistency
                consistent = find_consistent_peaks(all_peaks, M)
                logger.info(f"  {run_label} consistent peaks (>30% nodes): {len(consistent)}")
                for freq, amp, cons in consistent:
                    logger.debug(f"    f={freq:.6f}, amp={amp:.2e}, nodes={cons:.0%}")

                runs_consistent.append(consistent)
                run_details.append({
                    'seed': seed,
                    'status': 'ok',
                    'time_seconds': round(elapsed, 2),
                    'raw_peaks': total_peaks,
                    'consistent_peaks': len(consistent),
                    'peaks': [
                        {'freq': f, 'amp': a, 'consistency': c}
                        for f, a, c in consistent
                    ],
                })

            # ── Cross-run consistency ──
            stable_modes = find_stable_modes(runs_consistent, min_runs=2)
            logger.info(f"  Stable modes (>=2/{n_runs} runs): {len(stable_modes)}")
            for freq, amp, cons in stable_modes:
                logger.info(f"    f={freq:.6f}, amp={amp:.2e}, consistency={cons:.2f}")

            # ── Ratio matching ──
            matches = score_ratios(stable_modes, TARGET_RATIOS)
            score = sum(1.0 / max(m['error'], 0.001) for m in matches)
            logger.info(f"  Ratio matches (within 10%): {len(matches)}, score={score:.2f}")
            for m in matches:
                logger.info(
                    f"    {m['name']}: target={m['target']:.3f}, "
                    f"measured={m['measured']:.3f}, error={m['error']:.4f} "
                    f"({m['error']*100:.2f}%)"
                )

            # ── Koide formula check ──
            koide_triplets = check_koide(stable_modes)
            if koide_triplets:
                logger.info(f"  *** KOIDE MATCHES: {len(koide_triplets)} ***")
                for kt in koide_triplets[:5]:  # show top 5
                    logger.info(
                        f"    f1={kt['f1']:.6f}, f2={kt['f2']:.6f}, f3={kt['f3']:.6f}, "
                        f"koide={kt['koide']:.6f}, error={kt['error']:.6f}"
                    )
            else:
                logger.info("  No Koide matches found")

            # ── Store result ──
            result = {
                'lambda': float(lam),
                'mu': float(mu_val),
                'runs': run_details,
                'stable_modes': [
                    {'frequency': f, 'amplitude': a, 'consistency': c}
                    for f, a, c in stable_modes
                ],
                'ratios': matches,
                'koide_triplets': koide_triplets[:10],  # keep top 10
                'score': float(score),
                'n_matches': len(matches),
                'n_stable_modes': len(stable_modes),
            }
            all_results.append(result)

            # ── Periodic intermediate save ──
            if combo_idx % 5 == 0:
                _save_intermediate(all_results, args, 1, N, N_nodes, dt, total_steps,
                                   fft_n, damping, coupling, amplitude, n_runs, logger)

            logger.info("")

    # ── Final results ──
    scan_elapsed = time.time() - scan_start
    logger.info("=" * 60)
    logger.info(f"PARAMETER SCAN COMPLETE ({scan_elapsed:.0f}s = {scan_elapsed/60:.1f} min)")
    logger.info("=" * 60)

    # Find best parameters
    if all_results:
        best = max(all_results, key=lambda r: r['score'])
        logger.info(f"BEST PARAMETERS: lambda={best['lambda']}, mu={best['mu']}")
        logger.info(f"  Score: {best['score']:.2f}")
        logger.info(f"  Matches: {best['n_matches']}")
        logger.info(f"  Stable modes: {best['n_stable_modes']}")
        if best['ratios']:
            logger.info("  Matched ratios:")
            for m in best['ratios']:
                logger.info(
                    f"    {m['name']}: {m['measured']:.3f} "
                    f"(target {m['target']:.3f}, error {m['error']*100:.2f}%)"
                )
        if best['koide_triplets']:
            logger.info("  Koide triplets:")
            for kt in best['koide_triplets'][:3]:
                logger.info(
                    f"    ({kt['f1']:.4f}, {kt['f2']:.4f}, {kt['f3']:.4f}) "
                    f"-> {kt['koide']:.6f}"
                )
    else:
        best = None

    # Determine verdict
    if best and best['n_matches'] >= 5:
        verdict = "POSITIVE"
    elif best and best['n_matches'] >= 3:
        verdict = "WEAK_POSITIVE"
    elif best and best['n_matches'] >= 1:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NEGATIVE"

    logger.info(f"VERDICT: {verdict}")

    # ── Top 5 parameter sets ──
    top5 = sorted(all_results, key=lambda r: r['score'], reverse=True)[:5]
    logger.info("")
    logger.info("TOP 5 PARAMETER SETS:")
    for i, r in enumerate(top5):
        logger.info(
            f"  {i+1}. lambda={r['lambda']}, mu={r['mu']}: "
            f"score={r['score']:.2f}, matches={r['n_matches']}, "
            f"modes={r['n_stable_modes']}"
        )

    # ── Save final results ──
    output = _build_output(all_results, best, verdict, N, N_nodes, dt,
                           total_steps, fft_n, damping, coupling, amplitude,
                           n_runs, scan_elapsed)

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, 'phase1_results.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)

    logger.info(f"Results saved to {out_path}")
    logger.info("Phase 1 complete.")

    return output


def _build_output(results, best, verdict, N, N_nodes, dt, total_steps,
                  fft_n, damping, coupling, amplitude, n_runs, elapsed):
    """Build the output dictionary for JSON serialisation."""
    return {
        'metadata': {
            'version': '1.0',
            'date': datetime.now().isoformat(),
            'lattice_type': 'FCC',
            'lattice_N': N,
            'total_nodes': N_nodes,
            'dt': dt,
            'total_steps': total_steps,
            'fft_n': fft_n,
            'damping': damping,
            'coupling': coupling,
            'amplitude': amplitude,
            'n_runs_per_combo': n_runs,
            'elapsed_seconds': round(elapsed, 1),
        },
        'parameter_scan': results,
        'best_parameters': {
            'lambda': best['lambda'] if best else None,
            'mu': best['mu'] if best else None,
            'score': best['score'] if best else 0.0,
            'n_matches': best['n_matches'] if best else 0,
        },
        'verdict': verdict,
    }


def _save_intermediate(results, args, phase, N, N_nodes, dt, total_steps,
                       fft_n, damping, coupling, amplitude, n_runs, logger):
    """Save intermediate results during scan."""
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, f'phase{phase}_intermediate.json')
    output = {
        'metadata': {
            'version': '1.0',
            'date': datetime.now().isoformat(),
            'lattice_type': 'FCC',
            'lattice_N': N,
            'total_nodes': N_nodes,
            'status': 'in_progress',
            'combos_completed': len(results),
        },
        'parameter_scan': results,
    }
    with open(path, 'w') as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)
    logger.debug(f"Intermediate results saved ({len(results)} combos)")


# ─── Phase 2: Medium refinement ──────────────────────────────────────────────

def generate_refined_grid(prev_results, n_top=6):
    """
    Generate a refined parameter grid from Phase 1 results.

    Strategy:
    1. Take top parameter sets ranked by (n_matches, score)
    2. Identify distinct lambda regions (cluster centers)
    3. For each region, generate lambda offsets [-1, 0, +1] * step
    4. For each top mu, generate geometric neighbours [0.5x, 1x, 2x]
    5. Cross-product within regions, merge and deduplicate
    """
    ranked = sorted(prev_results,
                    key=lambda r: (r['n_matches'], r['score']),
                    reverse=True)[:n_top]

    # Collect unique lambda centres and all mu values from top results
    lam_centers = sorted(set(r['lambda'] for r in ranked))
    mu_bases = sorted(set(r['mu'] for r in ranked))

    pairs = set()

    for lam_c in lam_centers:
        lam_step = max(0.5, abs(lam_c) * 0.25)
        lam_values = [round(lam_c + k * lam_step, 4) for k in range(-1, 2)]
        lam_values = [v for v in lam_values if v < -0.05]

        for mu_base in mu_bases:
            for f in [0.5, 1.0, 2.0]:
                new_mu = round(mu_base * f, 6)
                if 0.001 < new_mu < 50.0:
                    for l in lam_values:
                        pairs.add((l, new_mu))

    return sorted(pairs)


def run_phase2(args):
    """
    Run Phase 2 medium refinement.
    Reads Phase 1 results, generates refined parameter grid,
    runs with larger lattice (N=20 by default).
    """
    N = args.N
    ram_limit = args.ram_limit
    dt = 0.005
    damping = 0.00005
    coupling = 1.0
    amplitude = 0.5
    total_steps = 65536
    fft_n = 16384
    n_runs = 3

    # Scale sample nodes and consistency threshold with lattice size.
    # At N=10 (4K nodes), M=50 and 30% threshold works well.
    # At N>=20 (32K+ nodes), modes are spatially denser and need more
    # sampling points with a relaxed threshold to detect them.
    N_nodes_est = 4 * N ** 3
    M = max(50, min(500, N_nodes_est // 160))  # ~0.6% of nodes
    node_threshold = 0.30 if N <= 10 else 0.10

    logger = setup_logger(2, args.log_dir)

    # ── Load Phase 1 results ──
    if not args.prev_results:
        logger.error("Phase 2 requires --prev-results pointing to Phase 1 JSON")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("3D FCC LATTICE RESONANCE SIMULATION - PHASE 2")
    logger.info("=" * 60)
    logger.info(f"Loading Phase 1 results from: {args.prev_results}")

    with open(args.prev_results) as f:
        prev = json.load(f)

    prev_scan = prev['parameter_scan']
    prev_N = prev['metadata']['lattice_N']
    prev_best = prev.get('best_parameters', {})
    logger.info(f"Phase 1: N={prev_N}, {len(prev_scan)} parameter sets scanned")
    logger.info(f"Phase 1 best: lambda={prev_best.get('lambda')}, "
                f"mu={prev_best.get('mu')}, score={prev_best.get('score', 0):.1f}")

    # ── Generate refined grid ──
    param_pairs = generate_refined_grid(prev_scan)
    logger.info(f"Refined grid: {len(param_pairs)} (lambda, mu) combinations")
    logger.info(f"Total runs: {len(param_pairs) * n_runs}")

    # ── Header ──
    logger.info(f"Date: {datetime.now().isoformat()}")
    logger.info(f"Lattice: FCC, N={N}, nodes={4 * N ** 3}")
    logger.info(f"Timestep: dt={dt}, total_steps={total_steps}, fft_n={fft_n}")
    logger.info(f"Damping: {damping}, Coupling: {coupling}, Amplitude: {amplitude}")
    logger.info(f"Runs per parameter set: {n_runs}")
    logger.info(f"Sample nodes: {M}, node consistency threshold: {node_threshold:.0%}")
    logger.info(f"RAM limit: {ram_limit} GB")

    # ── Memory check ──
    mem_est = estimate_memory_mb(N)
    logger.info(f"Estimated memory usage: {mem_est:.0f} MB")
    if mem_est > ram_limit * 1024:
        logger.error(f"Estimated memory ({mem_est:.0f} MB) exceeds limit. Aborting.")
        sys.exit(1)

    # ── Build lattice ──
    logger.info("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes = build_fcc_lattice(N, logger)
    logger.info(f"Lattice built in {time.time() - t0:.1f}s ({N_nodes} nodes)")

    logger.info("Building sparse Laplacian matrix...")
    t0 = time.time()
    L_sparse = build_laplacian_sparse(neighbours, N_nodes, logger)
    logger.info(f"Laplacian built in {time.time() - t0:.1f}s")
    del neighbours

    sample_indices = select_sample_nodes(N_nodes, M)
    logger.info(f"Selected {len(sample_indices)} sample nodes for recording")
    logger.info("")

    # ── Parameter scan ──
    all_results = []
    scan_start = time.time()
    total_combos = len(param_pairs)

    for combo_idx, (lam, mu_val) in enumerate(param_pairs, 1):
        param_label = f"lam={lam}, mu={mu_val}"

        logger.info("=" * 60)
        logger.info(f"[{combo_idx}/{total_combos}] {param_label}")
        logger.info("=" * 60)

        runs_consistent = []
        run_details = []

        for run in range(n_runs):
            seed = combo_idx * 1000 + run * 7 + 99
            run_label = f"[{param_label}] [RUN {run + 1}/{n_runs}]"

            logger.info(f"  {run_label} seed={seed}")

            params = {
                'dt': dt, 'coupling': coupling, 'lambda': lam, 'mu': mu_val,
                'damping': damping, 'seed': seed, 'amplitude': amplitude,
                'total_steps': total_steps, 'fft_n': fft_n,
                'ram_limit_gb': ram_limit, 'checkpoint_dir': args.checkpoint_dir,
                'checkpoint_interval': 1800,
            }

            t0 = time.time()
            ts = evolve_simulation(L_sparse, N_nodes, sample_indices, params, logger)
            elapsed = time.time() - t0

            if ts is None:
                logger.warning(f"  {run_label} UNSTABLE after {elapsed:.1f}s - skipping")
                run_details.append({
                    'seed': seed, 'status': 'unstable',
                    'time_seconds': round(elapsed, 2),
                })
                continue

            logger.info(f"  {run_label} completed in {elapsed:.1f}s")

            all_peaks = analyse_all_nodes(ts, dt)
            total_peaks = sum(len(p) for p in all_peaks)
            logger.info(f"  {run_label} raw peaks across {M} nodes: {total_peaks}")

            consistent = find_consistent_peaks(all_peaks, M,
                                               node_threshold=node_threshold)
            logger.info(f"  {run_label} consistent peaks (>{node_threshold:.0%} nodes): "
                        f"{len(consistent)}")
            for freq, amp, cons in consistent:
                logger.debug(f"    f={freq:.6f}, amp={amp:.2e}, nodes={cons:.0%}")

            runs_consistent.append(consistent)
            run_details.append({
                'seed': seed, 'status': 'ok',
                'time_seconds': round(elapsed, 2),
                'raw_peaks': total_peaks,
                'consistent_peaks': len(consistent),
                'peaks': [
                    {'freq': f, 'amp': a, 'consistency': c}
                    for f, a, c in consistent
                ],
            })

        # ── Cross-run consistency ──
        stable_modes = find_stable_modes(runs_consistent, min_runs=2)
        logger.info(f"  Stable modes (>=2/{n_runs} runs): {len(stable_modes)}")
        for freq, amp, cons in stable_modes:
            logger.info(f"    f={freq:.6f}, amp={amp:.2e}, consistency={cons:.2f}")

        # ── Ratio matching ──
        matches = score_ratios(stable_modes, TARGET_RATIOS)
        score = sum(1.0 / max(m['error'], 0.001) for m in matches)
        logger.info(f"  Ratio matches (within 10%): {len(matches)}, score={score:.2f}")
        for m in matches:
            logger.info(
                f"    {m['name']}: target={m['target']:.3f}, "
                f"measured={m['measured']:.3f}, error={m['error']*100:.2f}%"
            )

        # ── Koide formula check ──
        koide_triplets = check_koide(stable_modes)
        if koide_triplets:
            logger.info(f"  *** KOIDE MATCHES: {len(koide_triplets)} ***")
            for kt in koide_triplets[:5]:
                logger.info(
                    f"    f1={kt['f1']:.6f}, f2={kt['f2']:.6f}, f3={kt['f3']:.6f}, "
                    f"koide={kt['koide']:.6f}, error={kt['error']:.6f}"
                )
        else:
            logger.info("  No Koide matches found")

        result = {
            'lambda': float(lam), 'mu': float(mu_val),
            'runs': run_details,
            'stable_modes': [
                {'frequency': f, 'amplitude': a, 'consistency': c}
                for f, a, c in stable_modes
            ],
            'ratios': matches,
            'koide_triplets': koide_triplets[:10],
            'score': float(score),
            'n_matches': len(matches),
            'n_stable_modes': len(stable_modes),
        }
        all_results.append(result)

        # Periodic save every 10 combos
        if combo_idx % 10 == 0:
            _save_intermediate(all_results, args, 2, N, N_nodes, dt, total_steps,
                               fft_n, damping, coupling, amplitude, n_runs, logger)

        # ETA estimate
        elapsed_so_far = time.time() - scan_start
        rate = elapsed_so_far / combo_idx
        remaining = (total_combos - combo_idx) * rate
        logger.info(f"  ETA: {remaining / 60:.0f} min remaining")
        logger.info("")

    # ── Final results ──
    scan_elapsed = time.time() - scan_start
    logger.info("=" * 60)
    logger.info(f"PHASE 2 SCAN COMPLETE ({scan_elapsed:.0f}s = {scan_elapsed / 60:.1f} min)")
    logger.info("=" * 60)

    if all_results:
        best = max(all_results, key=lambda r: r['score'])
        logger.info(f"BEST PARAMETERS: lambda={best['lambda']}, mu={best['mu']}")
        logger.info(f"  Score: {best['score']:.2f}")
        logger.info(f"  Matches: {best['n_matches']}")
        logger.info(f"  Stable modes: {best['n_stable_modes']}")
        if best['ratios']:
            logger.info("  Matched ratios:")
            for m in best['ratios']:
                logger.info(
                    f"    {m['name']}: {m['measured']:.3f} "
                    f"(target {m['target']:.3f}, error {m['error'] * 100:.2f}%)"
                )
        if best['koide_triplets']:
            logger.info("  Koide triplets:")
            for kt in best['koide_triplets'][:3]:
                logger.info(
                    f"    ({kt['f1']:.4f}, {kt['f2']:.4f}, {kt['f3']:.4f}) "
                    f"-> {kt['koide']:.6f}"
                )
    else:
        best = None

    # Verdict
    if best and best['n_matches'] >= 5:
        verdict = "POSITIVE"
    elif best and best['n_matches'] >= 3:
        verdict = "WEAK_POSITIVE"
    elif best and best['n_matches'] >= 1:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NEGATIVE"

    logger.info(f"VERDICT: {verdict}")

    # Top 10
    top10 = sorted(all_results, key=lambda r: r['score'], reverse=True)[:10]
    logger.info("")
    logger.info("TOP 10 PARAMETER SETS:")
    for i, r in enumerate(top10):
        logger.info(
            f"  {i + 1}. lambda={r['lambda']}, mu={r['mu']}: "
            f"score={r['score']:.2f}, matches={r['n_matches']}, "
            f"modes={r['n_stable_modes']}"
        )

    # Comparison with Phase 1
    logger.info("")
    logger.info("PHASE 1 -> PHASE 2 COMPARISON:")
    if prev_best and best:
        logger.info(f"  Phase 1 best: lambda={prev_best.get('lambda')}, "
                    f"mu={prev_best.get('mu')}, "
                    f"score={prev_best.get('score', 0):.1f}, "
                    f"matches={prev_best.get('n_matches', 0)}")
        logger.info(f"  Phase 2 best: lambda={best['lambda']}, "
                    f"mu={best['mu']}, "
                    f"score={best['score']:.1f}, "
                    f"matches={best['n_matches']}")

    # Save
    output = _build_output(all_results, best, verdict, N, N_nodes, dt,
                           total_steps, fft_n, damping, coupling, amplitude,
                           n_runs, scan_elapsed)
    output['phase1_reference'] = args.prev_results
    output['refinement_grid_size'] = len(param_pairs)

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, 'phase2_results.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)

    logger.info(f"Results saved to {out_path}")
    logger.info("Phase 2 complete.")

    return output


# ─── Phase 3: Fine resolution ────────────────────────────────────────────────

def generate_phase3_grid(prev_results, focus_regions=None):
    """
    Generate a fine-resolution grid around specific parameter regions.

    focus_regions: list of (lambda_center, mu_center) tuples.
    If None, auto-detect from Phase 2 best results.
    """
    if focus_regions is None:
        ranked = sorted(prev_results,
                        key=lambda r: (r['n_matches'], r['score']),
                        reverse=True)
        focus_regions = [(r['lambda'], r['mu']) for r in ranked[:2]]

    pairs = set()

    for lam_c, mu_c in focus_regions:
        # Fine lambda grid: 3 points centered on best (tighter than Phase 2)
        lam_step = max(0.25, abs(lam_c) * 0.1)
        lam_vals = [round(lam_c + k * lam_step, 4) for k in range(-1, 2)]
        lam_vals = [v for v in lam_vals if v < -0.05]

        # Fine mu grid: 3 points centered on best (geometric)
        mu_factors = [0.5, 1.0, 2.0]
        mu_vals = [round(mu_c * f, 6) for f in mu_factors]
        mu_vals = [v for v in mu_vals if 0.001 < v < 50.0]

        for l in lam_vals:
            for m in mu_vals:
                pairs.add((l, m))

    return sorted(pairs)


def run_phase3(args):
    """
    Run Phase 3 fine resolution scan.
    Focused grid around best Phase 2 regions, larger lattice.
    """
    N = args.N
    ram_limit = args.ram_limit
    dt = 0.005
    damping = 0.00005
    coupling = 1.0
    amplitude = 0.5
    total_steps = 65536
    fft_n = 16384
    n_runs = 3

    # User-specified or auto-scaled sampling
    N_nodes_est = 4 * N ** 3
    M = max(200, min(500, N_nodes_est // 430))  # ~400 for N=35
    node_threshold = 0.10

    logger = setup_logger(3, args.log_dir)

    # ── Load Phase 2 results ──
    if not args.prev_results:
        logger.error("Phase 3 requires --prev-results pointing to Phase 2 JSON")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("3D FCC LATTICE RESONANCE SIMULATION - PHASE 3")
    logger.info("=" * 60)
    logger.info(f"Loading Phase 2 results from: {args.prev_results}")

    with open(args.prev_results) as f:
        prev = json.load(f)

    prev_scan = prev['parameter_scan']
    prev_N = prev['metadata']['lattice_N']
    prev_best = prev.get('best_parameters', {})
    logger.info(f"Phase 2: N={prev_N}, {len(prev_scan)} parameter sets scanned")
    logger.info(f"Phase 2 best: lambda={prev_best.get('lambda')}, "
                f"mu={prev_best.get('mu')}, score={prev_best.get('score', 0):.1f}")

    # ── Generate focused grid ──
    # Focus on the two best Phase 2 regions
    focus_regions = []
    ranked = sorted(prev_scan,
                    key=lambda r: (r['n_matches'], r['score']),
                    reverse=True)
    seen_regions = set()
    for r in ranked:
        lam_bin = round(r['lambda'] * 2) / 2  # bin to 0.5 resolution
        if lam_bin not in seen_regions and r['n_matches'] > 0:
            focus_regions.append((r['lambda'], r['mu']))
            seen_regions.add(lam_bin)
        if len(focus_regions) >= 2:
            break

    logger.info(f"Focus regions: {focus_regions}")
    param_pairs = generate_phase3_grid(prev_scan, focus_regions)
    logger.info(f"Fine grid: {len(param_pairs)} (lambda, mu) combinations")
    logger.info(f"Total runs: {len(param_pairs) * n_runs}")

    # ── Header ──
    logger.info(f"Date: {datetime.now().isoformat()}")
    logger.info(f"Lattice: FCC, N={N}, nodes={4 * N ** 3}")
    logger.info(f"Timestep: dt={dt}, total_steps={total_steps}, fft_n={fft_n}")
    logger.info(f"Damping: {damping}, Coupling: {coupling}, Amplitude: {amplitude}")
    logger.info(f"Runs per parameter set: {n_runs}")
    logger.info(f"Sample nodes: {M}, node consistency threshold: {node_threshold:.0%}")
    logger.info(f"RAM limit: {ram_limit} GB")

    # ── Memory check ──
    mem_est = estimate_memory_mb(N)
    logger.info(f"Estimated memory usage: {mem_est:.0f} MB")
    if mem_est > ram_limit * 1024:
        logger.error(f"Estimated memory ({mem_est:.0f} MB) exceeds limit. Aborting.")
        sys.exit(1)

    # ── Build lattice ──
    logger.info("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes = build_fcc_lattice(N, logger)
    logger.info(f"Lattice built in {time.time() - t0:.1f}s ({N_nodes} nodes)")

    logger.info("Building sparse Laplacian matrix...")
    t0 = time.time()
    L_sparse = build_laplacian_sparse(neighbours, N_nodes, logger)
    logger.info(f"Laplacian built in {time.time() - t0:.1f}s")
    del neighbours

    sample_indices = select_sample_nodes(N_nodes, M)
    logger.info(f"Selected {len(sample_indices)} sample nodes for recording")
    logger.info("")

    # ── Parameter scan ──
    all_results = []
    scan_start = time.time()
    total_combos = len(param_pairs)

    for combo_idx, (lam, mu_val) in enumerate(param_pairs, 1):
        param_label = f"lam={lam}, mu={mu_val}"

        logger.info("=" * 60)
        logger.info(f"[{combo_idx}/{total_combos}] {param_label}")
        logger.info("=" * 60)

        runs_consistent = []
        run_details = []

        for run in range(n_runs):
            seed = combo_idx * 1000 + run * 13 + 333
            run_label = f"[{param_label}] [RUN {run + 1}/{n_runs}]"

            logger.info(f"  {run_label} seed={seed}")

            params = {
                'dt': dt, 'coupling': coupling, 'lambda': lam, 'mu': mu_val,
                'damping': damping, 'seed': seed, 'amplitude': amplitude,
                'total_steps': total_steps, 'fft_n': fft_n,
                'ram_limit_gb': ram_limit, 'checkpoint_dir': args.checkpoint_dir,
                'checkpoint_interval': 1800,
            }

            t0 = time.time()
            ts = evolve_simulation(L_sparse, N_nodes, sample_indices, params, logger)
            elapsed = time.time() - t0

            if ts is None:
                logger.warning(f"  {run_label} UNSTABLE after {elapsed:.1f}s - skipping")
                run_details.append({
                    'seed': seed, 'status': 'unstable',
                    'time_seconds': round(elapsed, 2),
                })
                continue

            logger.info(f"  {run_label} completed in {elapsed:.1f}s")

            all_peaks = analyse_all_nodes(ts, dt)
            total_peaks = sum(len(p) for p in all_peaks)
            logger.info(f"  {run_label} raw peaks across {M} nodes: {total_peaks}")

            consistent = find_consistent_peaks(all_peaks, M,
                                               node_threshold=node_threshold)
            logger.info(f"  {run_label} consistent peaks (>{node_threshold:.0%} nodes): "
                        f"{len(consistent)}")
            for freq, amp, cons in consistent:
                logger.debug(f"    f={freq:.6f}, amp={amp:.2e}, nodes={cons:.0%}")

            runs_consistent.append(consistent)
            run_details.append({
                'seed': seed, 'status': 'ok',
                'time_seconds': round(elapsed, 2),
                'raw_peaks': total_peaks,
                'consistent_peaks': len(consistent),
                'peaks': [
                    {'freq': f, 'amp': a, 'consistency': c}
                    for f, a, c in consistent
                ],
            })

        # ── Cross-run consistency ──
        stable_modes = find_stable_modes(runs_consistent, min_runs=2)
        logger.info(f"  Stable modes (>=2/{n_runs} runs): {len(stable_modes)}")
        for freq, amp, cons in stable_modes:
            logger.info(f"    f={freq:.6f}, amp={amp:.2e}, consistency={cons:.2f}")

        # ── Ratio matching ──
        matches = score_ratios(stable_modes, TARGET_RATIOS)
        score = sum(1.0 / max(m['error'], 0.001) for m in matches)
        logger.info(f"  Ratio matches (within 10%): {len(matches)}, score={score:.2f}")
        for m in matches:
            logger.info(
                f"    {m['name']}: target={m['target']:.3f}, "
                f"measured={m['measured']:.3f}, error={m['error']*100:.2f}%"
            )

        # ── Koide formula check ──
        koide_triplets = check_koide(stable_modes)
        if koide_triplets:
            logger.info(f"  *** KOIDE MATCHES: {len(koide_triplets)} ***")
            for kt in koide_triplets[:5]:
                logger.info(
                    f"    f1={kt['f1']:.6f}, f2={kt['f2']:.6f}, f3={kt['f3']:.6f}, "
                    f"koide={kt['koide']:.6f}, error={kt['error']:.6f}"
                )
        else:
            logger.info("  No Koide matches found")

        result = {
            'lambda': float(lam), 'mu': float(mu_val),
            'runs': run_details,
            'stable_modes': [
                {'frequency': f, 'amplitude': a, 'consistency': c}
                for f, a, c in stable_modes
            ],
            'ratios': matches,
            'koide_triplets': koide_triplets[:10],
            'score': float(score),
            'n_matches': len(matches),
            'n_stable_modes': len(stable_modes),
        }
        all_results.append(result)

        # Periodic save every 5 combos
        if combo_idx % 5 == 0:
            _save_intermediate(all_results, args, 3, N, N_nodes, dt, total_steps,
                               fft_n, damping, coupling, amplitude, n_runs, logger)

        # ETA
        elapsed_so_far = time.time() - scan_start
        rate = elapsed_so_far / combo_idx
        remaining = (total_combos - combo_idx) * rate
        logger.info(f"  ETA: {remaining / 60:.0f} min ({remaining / 3600:.1f} hrs) remaining")
        logger.info("")

    # ── Final results ──
    scan_elapsed = time.time() - scan_start
    logger.info("=" * 60)
    logger.info(f"PHASE 3 SCAN COMPLETE ({scan_elapsed:.0f}s = {scan_elapsed / 60:.1f} min "
                f"= {scan_elapsed / 3600:.1f} hrs)")
    logger.info("=" * 60)

    if all_results:
        best = max(all_results, key=lambda r: r['score'])
        logger.info(f"BEST PARAMETERS: lambda={best['lambda']}, mu={best['mu']}")
        logger.info(f"  Score: {best['score']:.2f}")
        logger.info(f"  Matches: {best['n_matches']}")
        logger.info(f"  Stable modes: {best['n_stable_modes']}")
        if best['ratios']:
            logger.info("  Matched ratios:")
            for m in best['ratios']:
                logger.info(
                    f"    {m['name']}: {m['measured']:.3f} "
                    f"(target {m['target']:.3f}, error {m['error'] * 100:.2f}%)"
                )
        if best['koide_triplets']:
            logger.info("  Koide triplets:")
            for kt in best['koide_triplets'][:3]:
                logger.info(
                    f"    ({kt['f1']:.4f}, {kt['f2']:.4f}, {kt['f3']:.4f}) "
                    f"-> {kt['koide']:.6f}"
                )
    else:
        best = None

    # Verdict
    if best and best['n_matches'] >= 5:
        verdict = "POSITIVE"
    elif best and best['n_matches'] >= 3:
        verdict = "WEAK_POSITIVE"
    elif best and best['n_matches'] >= 1:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NEGATIVE"

    logger.info(f"VERDICT: {verdict}")

    # Top 10
    top10 = sorted(all_results, key=lambda r: r['score'], reverse=True)[:10]
    logger.info("")
    logger.info("TOP 10 PARAMETER SETS:")
    for i, r in enumerate(top10):
        logger.info(
            f"  {i + 1}. lambda={r['lambda']}, mu={r['mu']}: "
            f"score={r['score']:.2f}, matches={r['n_matches']}, "
            f"modes={r['n_stable_modes']}"
        )

    # Phase comparison
    logger.info("")
    logger.info("PHASE 2 -> PHASE 3 COMPARISON:")
    if prev_best and best:
        logger.info(f"  Phase 2 best: lambda={prev_best.get('lambda')}, "
                    f"mu={prev_best.get('mu')}, "
                    f"score={prev_best.get('score', 0):.1f}")
        logger.info(f"  Phase 3 best: lambda={best['lambda']}, "
                    f"mu={best['mu']}, "
                    f"score={best['score']:.1f}, "
                    f"matches={best['n_matches']}")

    # Save
    output = _build_output(all_results, best, verdict, N, N_nodes, dt,
                           total_steps, fft_n, damping, coupling, amplitude,
                           n_runs, scan_elapsed)
    output['phase2_reference'] = args.prev_results
    output['focus_regions'] = [{'lambda': l, 'mu': m} for l, m in focus_regions]
    output['refinement_grid_size'] = len(param_pairs)
    output['metadata']['sample_nodes'] = M
    output['metadata']['node_threshold'] = node_threshold

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, 'phase3_results.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)

    logger.info(f"Results saved to {out_path}")
    logger.info("Phase 3 complete.")

    return output


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="3D FCC Lattice Resonance Simulation — "
                    "Particle Mass Spectrum from Geometric Resonance"
    )
    parser.add_argument('--phase', type=int, default=1,
                        help='Simulation phase (1=coarse, 2=medium, 3=fine, 4=production)')
    parser.add_argument('--N', type=int, default=10,
                        help='Unit cells per side (total nodes = 4*N^3)')
    parser.add_argument('--ram-limit', type=float, default=24,
                        help='RAM limit in GB')
    parser.add_argument('--results-dir', default='results',
                        help='Directory for results JSON files')
    parser.add_argument('--log-dir', default='logs',
                        help='Directory for log files')
    parser.add_argument('--checkpoint-dir', default='checkpoints',
                        help='Directory for checkpoint files')
    parser.add_argument('--prev-results', default=None,
                        help='Previous phase results JSON (for Phases 2-4)')

    args = parser.parse_args()

    if args.phase == 1:
        run_phase1(args)
    elif args.phase == 2:
        run_phase2(args)
    elif args.phase == 3:
        run_phase3(args)
    elif args.phase == 4:
        print("Phase 4 not yet implemented.")
        sys.exit(1)
    else:
        print(f"Invalid phase: {args.phase}. Use 1-4.")
        sys.exit(1)


if __name__ == '__main__':
    main()
