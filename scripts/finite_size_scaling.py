#!/usr/bin/env python3
"""
Finite-Size Eigenvalue Scaling Analysis
========================================
Verify that delta_E(N) = E_vac_open - E_vac_periodic scales as N^(-p).
The dark energy prediction requires p = 2 (epsilon^2 scaling).

Parts:
  1. E_vac convergence with periodic boundaries (FCC)
  2. E_vac with open/free boundaries (FCC)
  3. Finite-size correction scaling analysis
  4. Cubic lattice comparison
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import eigvalsh
from scipy.optimize import curve_fit
import json, time, os, sys
from datetime import datetime


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════
# LATTICE BUILDERS
# ═══════════════════════════════════════════════════════════════════════

def fcc_positions(N):
    """FCC lattice: 4 atoms per unit cell, N cells per side."""
    a = 1.0
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                     dtype=np.float64) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    cells = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a
    return np.vstack([cells + b for b in basis]), a


def cubic_positions(N):
    """Simple cubic lattice: 1 atom per unit cell."""
    a = 1.0
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    return np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a, a


def find_neighbours(positions, nn_dist, N, a, periodic):
    """
    Find nearest neighbours via cKDTree.
    periodic=True uses boxsize for wrapping; False gives open boundaries.
    """
    tol = nn_dist * 1.1
    kwargs = {'boxsize': N * a} if periodic else {}
    tree = cKDTree(positions, **kwargs)
    all_nbs = tree.query_ball_point(positions, tol)
    neighbours = []
    for i in range(len(positions)):
        nbs = sorted(j for j in all_nbs[i] if j != i)
        neighbours.append(nbs)
    return neighbours


def build_graph_laplacian(neighbours, N_nodes):
    """
    Standard graph Laplacian (positive semi-definite).
    L[i,i] = degree(i),  L[i,j] = -1 if neighbours,  0 otherwise.
    Built in Fortran order so eigvalsh can overwrite in-place.
    """
    # Flatten neighbour lists for vectorised construction
    rows, cols = [], []
    for i, nbs in enumerate(neighbours):
        rows.extend([i] * len(nbs))
        cols.extend(nbs)
    rows = np.array(rows, dtype=np.intp)
    cols = np.array(cols, dtype=np.intp)

    L = np.zeros((N_nodes, N_nodes), dtype=np.float64, order='F')
    L[rows, cols] = -1.0
    degrees = np.array([len(nb) for nb in neighbours], dtype=np.float64)
    np.fill_diagonal(L, degrees)
    return L


def compute_vacuum_energy(eigenvalues, N_nodes):
    """
    E_vac = (1/N_nodes) * sum_{k>0} (1/2) * sqrt(lambda_k)
    Excludes zero eigenvalue (uniform / constant mode).
    """
    pos = eigenvalues[eigenvalues > 1e-10]
    E_vac = float(np.sum(0.5 * np.sqrt(pos)) / N_nodes)
    return E_vac, len(pos)


# ═══════════════════════════════════════════════════════════════════════
# SCALING FITS
# ═══════════════════════════════════════════════════════════════════════

def power_law(N, A, p):
    return A * np.power(N, -p)


def fit_scaling(N_vals, delta_E_vals):
    """
    Fit delta_E = A * N^(-p).
    Returns free-parameter fit plus fixed p = 1, 2, 3.
    Also includes log-log linear fit and local exponents.
    """
    N_arr = np.array(N_vals, dtype=float)
    dE_arr = np.array(delta_E_vals, dtype=float)
    results = {}

    # ── Free two-parameter fit ────────────────────────────────────────
    # Try multiple initial guesses to avoid local minima / divergence
    best_free = None
    for p0_guess in [[dE_arr[0] * N_arr[0], 1.0], [1.0, 2.0], [-1.0, 1.0]]:
        try:
            popt, pcov = curve_fit(power_law, N_arr, dE_arr, p0=p0_guess,
                                   bounds=([-np.inf, 0.01], [np.inf, 10.0]),
                                   maxfev=10000)
            A, p = popt
            fitted = power_law(N_arr, A, p)
            ss_res = float(np.sum((dE_arr - fitted) ** 2))
            if best_free is None or ss_res < best_free['chi2']:
                ss_tot = float(np.sum((dE_arr - np.mean(dE_arr)) ** 2))
                R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
                perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) \
                       else np.array([np.inf, np.inf])
                best_free = {
                    'A': float(A), 'p': float(p),
                    'A_err': float(perr[0]), 'p_err': float(perr[1]),
                    'R2': R2, 'chi2': ss_res,
                }
        except Exception:
            pass
    if best_free:
        results['free_fit'] = best_free
    else:
        results['free_fit'] = {'error': 'all initial guesses failed'}

    # ── Fixed-p fits (p = 1, 2, 3) ───────────────────────────────────
    for p_fixed in [1, 2, 3]:
        try:
            model = lambda N, A, _p=p_fixed: A * np.power(N, -_p)
            popt, pcov = curve_fit(model, N_arr, dE_arr, p0=[1.0], maxfev=10000)
            A_fit = float(popt[0])
            fitted = model(N_arr, A_fit)
            ss_res = float(np.sum((dE_arr - fitted) ** 2))
            ss_tot = float(np.sum((dE_arr - np.mean(dE_arr)) ** 2))
            R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            results[f'p={p_fixed}'] = {
                'A': A_fit, 'p': p_fixed,
                'A_err': float(np.sqrt(pcov[0, 0])),
                'R2': R2, 'chi2': ss_res,
            }
        except Exception as e:
            results[f'p={p_fixed}'] = {'error': str(e)}

    # ── Log-log linear fit (robust for data spanning orders of mag) ──
    try:
        sign = np.sign(dE_arr[0]) if dE_arr[0] != 0 else 1.0
        if np.all(np.sign(dE_arr) == sign):
            log_N = np.log(N_arr)
            log_dE = np.log(np.abs(dE_arr))
            coeffs = np.polyfit(log_N, log_dE, 1)
            p_ll = -coeffs[0]
            A_ll = float(np.exp(coeffs[1]) * sign)
            fitted = A_ll * N_arr ** (-p_ll)
            ss_res = float(np.sum((dE_arr - fitted) ** 2))
            ss_tot = float(np.sum((dE_arr - np.mean(dE_arr)) ** 2))
            R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            results['log_log_fit'] = {
                'p': float(p_ll), 'A': A_ll, 'R2': R2, 'chi2': ss_res,
            }
    except Exception:
        pass

    # ── Local exponents between consecutive points ────────────────────
    local_p = []
    for i in range(len(N_arr) - 1):
        if dE_arr[i] != 0 and dE_arr[i + 1] != 0 and \
           np.sign(dE_arr[i]) == np.sign(dE_arr[i + 1]):
            p_loc = -(np.log(abs(dE_arr[i + 1]) / abs(dE_arr[i])) /
                      np.log(N_arr[i + 1] / N_arr[i]))
            local_p.append({
                'N1': int(N_arr[i]), 'N2': int(N_arr[i + 1]),
                'p_local': float(p_loc),
            })
    if local_p:
        results['local_exponents'] = local_p

    return results


# ═══════════════════════════════════════════════════════════════════════
# CORE COMPUTATION
# ═══════════════════════════════════════════════════════════════════════

def compute_energies(lattice_type, N_periodic, N_open, coord_number):
    """Run periodic + open eigenvalue computations for one lattice type."""

    if lattice_type == 'FCC':
        build_pos = fcc_positions
        nn_dist_fn = lambda a: a / np.sqrt(2)    # FCC nn distance
    else:  # cubic
        build_pos = cubic_positions
        nn_dist_fn = lambda a: a                  # cubic nn distance

    data = {'periodic': {}, 'open': {}}

    for bc, N_list in [('periodic', N_periodic), ('open', N_open)]:
        periodic = (bc == 'periodic')
        log(f"\n{'=' * 70}")
        log(f"{lattice_type} — {bc.upper()} BOUNDARIES")
        log(f"{'=' * 70}")

        for N in N_list:
            positions, a = build_pos(N)
            N_nodes = len(positions)
            nn_dist = nn_dist_fn(a)
            mem_gb = N_nodes ** 2 * 8 / 1e9

            log(f"\n  N={N}, N_nodes={N_nodes}, matrix~{mem_gb:.2f} GB")

            # Safety: skip if matrix would exceed ~10 GB
            if mem_gb > 10:
                log(f"    SKIPPING — dense matrix too large for available RAM")
                continue

            t0 = time.time()

            # 1. Neighbours
            neighbours = find_neighbours(positions, nn_dist, N, a, periodic)
            nb_counts = np.array([len(nb) for nb in neighbours])
            log(f"    Coordination: min={nb_counts.min()}, max={nb_counts.max()}, "
                f"mean={nb_counts.mean():.2f}")

            if periodic and nb_counts.min() < coord_number:
                n_bad = int(np.sum(nb_counts < coord_number))
                log(f"    WARNING: {n_bad} nodes below full coordination {coord_number}!")

            # 2. Graph Laplacian (dense, Fortran order)
            log(f"    Building {N_nodes}x{N_nodes} Laplacian...")
            L = build_graph_laplacian(neighbours, N_nodes)
            del neighbours, positions   # free memory before eigvalsh

            # 3. Eigenvalues
            log(f"    Computing eigenvalues (eigvalsh, overwrite_a=True)...")
            t_eig = time.time()
            eigenvalues = eigvalsh(L, overwrite_a=True)
            eig_s = time.time() - t_eig
            # L is destroyed by overwrite; explicitly delete reference
            del L

            # 4. Vacuum energy
            E_vac, n_pos = compute_vacuum_energy(eigenvalues, N_nodes)
            total_s = time.time() - t0

            log(f"    E_vac = {E_vac:.8f}  "
                f"({n_pos} positive eigs, eigvalsh {eig_s:.1f}s, total {total_s:.1f}s)")
            log(f"    Eigenvalue range: [{eigenvalues[0]:.6f}, {eigenvalues[-1]:.6f}]")

            entry = {
                'N': N, 'N_nodes': N_nodes, 'E_vac': E_vac,
                'n_positive': n_pos, 'n_zero': N_nodes - n_pos,
                'eig_min': float(eigenvalues[0]),
                'eig_max': float(eigenvalues[-1]),
                'time_s': round(total_s, 1),
                'coord_min': int(nb_counts.min()),
                'coord_max': int(nb_counts.max()),
                'coord_mean': round(float(nb_counts.mean()), 2),
            }

            if not periodic:
                n_surface = int(np.sum(nb_counts < coord_number))
                entry['n_surface'] = n_surface
                entry['n_bulk'] = N_nodes - n_surface
                entry['surface_fraction'] = round(n_surface / N_nodes, 4)

            data[bc][N] = entry
            del eigenvalues

    # ── Finite-size corrections ───────────────────────────────────────
    N_common = sorted(set(data['periodic'].keys()) & set(data['open'].keys()))
    data['corrections'] = {}

    log(f"\n{'=' * 70}")
    log(f"{lattice_type} — FINITE-SIZE CORRECTIONS")
    log(f"{'=' * 70}")

    for N in N_common:
        Ep = data['periodic'][N]['E_vac']
        Eo = data['open'][N]['E_vac']
        dE = Eo - Ep
        data['corrections'][N] = {
            'N': N, 'delta_E': dE,
            'E_periodic': Ep, 'E_open': Eo,
        }
        log(f"  N={N:3d}: delta_E = {dE:+.8f}  "
            f"(open={Eo:.8f}, periodic={Ep:.8f})")

    # ── Scaling fit ───────────────────────────────────────────────────
    data['scaling'] = {}
    if len(N_common) >= 3:
        N_fit = list(N_common)
        dE_fit = [data['corrections'][N]['delta_E'] for N in N_fit]
        data['scaling'] = fit_scaling(N_fit, dE_fit)

        ff = data['scaling'].get('free_fit', {})
        if 'p' in ff:
            log(f"\n  Free fit: p = {ff['p']:.4f} +/- {ff['p_err']:.4f}, "
                f"A = {ff['A']:.6f}, R^2 = {ff['R2']:.6f}")
        for pf in [1, 2, 3]:
            s = data['scaling'].get(f'p={pf}', {})
            if 'R2' in s:
                log(f"  Fixed p={pf}: A = {s['A']:.6f}, "
                    f"R^2 = {s['R2']:.6f}, chi^2 = {s['chi2']:.2e}")

        lp = data['scaling'].get('local_exponents', [])
        if lp:
            log(f"\n  Local exponents (consecutive pairs):")
            for e in lp:
                log(f"    N={e['N1']}->{e['N2']}: p_local = {e['p_local']:.4f}")

    return data


# ═══════════════════════════════════════════════════════════════════════
# TABLES AND OUTPUT
# ═══════════════════════════════════════════════════════════════════════

def print_tables(fcc, cubic):
    """Print summary tables to stdout."""

    # ── Table 1: Convergence ──────────────────────────────────────────
    log(f"\n{'=' * 70}")
    log("TABLE 1: VACUUM ENERGY CONVERGENCE (PERIODIC BOUNDARIES)")
    log(f"{'=' * 70}")
    hdr = f"  {'N':>4s} {'N_FCC':>7s} {'E_vac_FCC':>14s}  {'N_cub':>7s} {'E_vac_cubic':>14s}"
    log(hdr)
    log(f"  {'-' * 4} {'-' * 7} {'-' * 14}  {'-' * 7} {'-' * 14}")

    all_N = sorted(set(list(fcc['periodic']) + list(cubic['periodic'])))
    for N in all_N:
        f = fcc['periodic'].get(N)
        c = cubic['periodic'].get(N)
        fs = f"{f['N_nodes']:>7d} {f['E_vac']:>14.8f}" if f else f"{'--':>7s} {'--':>14s}"
        cs = f"{c['N_nodes']:>7d} {c['E_vac']:>14.8f}" if c else f"{'--':>7s} {'--':>14s}"
        log(f"  {N:>4d} {fs}  {cs}")

    # -- Table 2: Corrections
    log(f"\n{'=' * 70}")
    log("TABLE 2: FINITE-SIZE CORRECTIONS  (delta_E = E_open - E_periodic)")
    log(f"{'=' * 70}")
    log(f"  {'N':>4s} {'delta_E_FCC':>16s} {'delta_E_cubic':>16s}")
    log(f"  {'-' * 4} {'-' * 16} {'-' * 16}")

    all_Nc = sorted(set(list(fcc['corrections']) + list(cubic['corrections'])))
    for N in all_Nc:
        f = fcc['corrections'].get(N)
        c = cubic['corrections'].get(N)
        fs = f"{f['delta_E']:>+16.8f}" if f else f"{'--':>16s}"
        cs = f"{c['delta_E']:>+16.8f}" if c else f"{'--':>16s}"
        log(f"  {N:>4d} {fs} {cs}")

    # -- Table 3: Scaling fits
    log(f"\n{'=' * 70}")
    log("TABLE 3: SCALING FITS   delta_E = A * N^(-p)")
    log(f"{'=' * 70}")
    log(f"  {'Lattice':>7s} {'Fit':>10s} {'p':>10s} {'A':>14s} "
        f"{'R^2':>10s} {'chi^2':>12s} {'p~2?':>6s}")
    log(f"  {'-' * 7} {'-' * 10} {'-' * 10} {'-' * 14} "
        f"{'-' * 10} {'-' * 12} {'-' * 6}")

    for name, d in [('FCC', fcc), ('cubic', cubic)]:
        sc = d.get('scaling', {})
        for key in ['free_fit', 'p=1', 'p=2', 'p=3']:
            s = sc.get(key, {})
            if 'error' in s or 'p' not in s:
                continue
            pv = s['p']
            ps = f"{pv:.4f}" if isinstance(pv, float) else str(pv)
            p2 = "YES" if abs(pv - 2) < 0.5 else "no"
            log(f"  {name:>7s} {key:>10s} {ps:>10s} {s['A']:>14.6f} "
                f"{s['R2']:>10.6f} {s['chi2']:>12.2e} {p2:>6s}")

        ll = sc.get('log_log_fit', {})
        if 'p' in ll:
            pv = ll['p']
            ps = f"{pv:.4f}"
            p2 = "YES" if abs(pv - 2) < 0.5 else "no"
            log(f"  {name:>7s} {'log-log':>10s} {ps:>10s} {ll['A']:>14.6f} "
                f"{ll['R2']:>10.6f} {ll['chi2']:>12.2e} {p2:>6s}")

    # -- Conclusions
    log(f"\n{'=' * 70}")
    log("CONCLUSIONS")
    log(f"{'=' * 70}")

    for name, d in [('FCC', fcc), ('cubic', cubic)]:
        ff = d.get('scaling', {}).get('free_fit', {})
        if 'error' in ff or 'p' not in ff:
            log(f"  {name}: scaling fit failed")
            continue

        p, pe = ff['p'], ff['p_err']
        log(f"  {name}: best-fit p = {p:.4f} +/- {pe:.4f},  R^2 = {ff['R2']:.6f}")

        within_2sigma = abs(p - 2) < 2 * pe
        within_broad = abs(p - 2) < 0.5

        if within_2sigma:
            log(f"    -> CONSISTENT with p=2 within 2sigma "
                f"(dark energy eps^2 scaling SUPPORTED)")
        elif within_broad:
            log(f"    -> MARGINALLY consistent with p=2 "
                f"(deviates by {abs(p - 2) / pe:.1f} sigma)")
        else:
            log(f"    -> NOT consistent with p=2 "
                f"(deviates by {abs(p - 2) / pe:.1f} sigma)")
            if p < 1.5:
                log(f"    -> Suggests p~1: surface/volume scaling")
            elif p > 2.5:
                log(f"    -> Suggests p>{p:.0f}: faster-than-quadratic decay")


def serialise(obj):
    """Make nested dict JSON-serialisable (string keys, native types)."""
    if isinstance(obj, dict):
        return {str(k): serialise(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, list):
        return [serialise(x) for x in obj]
    return obj


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    log("=" * 70)
    log("FINITE-SIZE EIGENVALUE SCALING ANALYSIS")
    log(f"Date: {datetime.now().isoformat()}")
    log("=" * 70)

    RESULTS_DIR = os.path.join("lattice_project", "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Part 1–3: FCC lattice ─────────────────────────────────────────
    fcc = compute_energies(
        'FCC',
        N_periodic=[4, 6, 8, 10, 12, 14, 16],
        N_open=[6, 8, 10, 12, 14, 16],
        coord_number=12,
    )

    # ── Part 4: Cubic lattice (control) ───────────────────────────────
    cubic = compute_energies(
        'cubic',
        N_periodic=[4, 6, 8, 10, 12, 14, 20],
        N_open=[6, 8, 10, 12, 14, 20],
        coord_number=6,
    )

    # ── Tables ────────────────────────────────────────────────────────
    print_tables(fcc, cubic)

    # ── Save JSON ─────────────────────────────────────────────────────
    for name, d in [('fcc', fcc), ('cubic', cubic)]:
        out = {
            'metadata': {
                'date': datetime.now().isoformat(),
                'lattice': name.upper(),
                'description': 'Finite-size eigenvalue scaling analysis',
                'formula': 'E_vac = (1/N_nodes) * sum_{k>0} (1/2) * sqrt(lambda_k)',
            },
            **serialise(d),
        }
        path = os.path.join(RESULTS_DIR, f'finite_size_scaling_{name}.json')
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        log(f"  Saved: {path}")

    log(f"\n{'=' * 70}")
    log("COMPUTATION COMPLETE")
    log(f"{'=' * 70}")


if __name__ == '__main__':
    main()
