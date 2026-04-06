#!/usr/bin/env python3
"""
TEST 1: Exact vacuum energies for BCC and HCP (eigenvalue sums).
TEST 2: Planck saturation — energy spread from single-node excitation.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
LAM = -8.005; MU = 0.00582

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def build_and_analyse(name, pos, boxsize, nn_dist_factor, max_coord):
    """Build lattice, Laplacian, compute eigenvalues, vacuum energy, plaquettes."""
    nn = len(pos)
    tree = cKDTree(pos, boxsize=boxsize)
    anb = tree.query_ball_point(pos, nn_dist_factor)
    nbs = [sorted(j for j in anb[i] if j != i)[:max_coord] for i in range(nn)]
    nb_counts = [len(nb) for nb in nbs]

    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]: L[i, j] = 1.0
    L = csr_matrix(L)

    # Count triangular plaquettes
    nb_sets = [set(nb) for nb in nbs]
    n_triangles = 0
    for i in range(nn):
        for j in nbs[i]:
            if j <= i: continue
            common = nb_sets[i] & nb_sets[j]
            for k in common:
                if k > j:
                    n_triangles += 1

    # Count square plaquettes (4-cycles without diagonals)
    n_squares = 0
    for i in range(min(nn, 500)):  # sample for speed
        for j in nbs[i]:
            if j <= i: continue
            for k in nbs[j]:
                if k == i or k in nb_sets[i]: continue
                for l in nbs[k]:
                    if l == i and l != j and l not in nb_sets[j]:
                        n_squares += 1
    n_squares = n_squares * nn // min(nn, 500) // 2  # extrapolate and correct double-counting

    # Eigenvalues
    log(f"  Computing eigenvalues for {name} ({nn} nodes)...")
    t0 = time.time()
    if nn <= 4000:
        # Dense eigensolver for small matrices
        L_dense = L.toarray()
        evals_all = np.linalg.eigvalsh(-L_dense)
    else:
        n_eig = min(nn - 2, 3998)
        evals_all = eigsh(-L.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
        evals_all = np.sort(evals_all)

    omega = np.sqrt(np.maximum(evals_all, 0))
    omega_nz = omega[omega > 1e-10]
    E_per_atom = float(0.5 * np.sum(omega_nz) / nn)
    elapsed = time.time() - t0

    log(f"    {len(evals_all)} eigenvalues ({len(omega_nz)} nonzero) in {elapsed:.1f}s")
    log(f"    omega range: [{omega_nz.min():.4f}, {omega_nz.max():.4f}]")
    log(f"    E/atom = {E_per_atom:.6f}")
    log(f"    Coord: min={min(nb_counts)}, max={max(nb_counts)}, "
        f"all_{max_coord}={sum(1 for c in nb_counts if c == max_coord)}/{nn}")
    log(f"    Triangles: {n_triangles} ({n_triangles*3/nn:.1f} per node)")
    log(f"    Squares (est): {n_squares}")

    return {
        'name': name, 'nodes': nn, 'coordination': max_coord,
        'coord_min': min(nb_counts), 'coord_max': max(nb_counts),
        'n_triangles': n_triangles, 'tri_per_node': float(n_triangles * 3 / nn),
        'n_squares_est': n_squares,
        'n_eigenvalues': len(evals_all), 'n_nonzero': len(omega_nz),
        'omega_min': float(omega_nz.min()), 'omega_max': float(omega_nz.max()),
        'E_per_atom': E_per_atom,
    }, L, pos, nn


def main():
    log("=" * 65)
    log("VACUUM ENERGIES AND PLANCK SATURATION")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    N = 10; a = 1.0

    # ═══════════════════════════════════════════════════════════════════
    # TEST 1: VACUUM ENERGIES
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 1: EXACT VACUUM ENERGIES")
    log(f"{'='*65}")

    results_vac = {}

    # ── FCC ──
    log("\nFCC N=10:")
    basis_fcc = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos_fcc = np.vstack([o + b for b in basis_fcc])
    r_fcc, L_fcc, pos_fcc, nn_fcc = build_and_analyse(
        "FCC", pos_fcc, N * a, a / np.sqrt(2) * 1.05, 12)
    results_vac['FCC'] = r_fcc

    # ── BCC ──
    log("\nBCC N=10:")
    basis_bcc = np.array([[0,0,0],[.5,.5,.5]]) * a
    pos_bcc = np.vstack([o + b for b in basis_bcc])
    r_bcc, _, _, _ = build_and_analyse(
        "BCC", pos_bcc, N * a, np.sqrt(3)/2 * a * 1.05, 8)
    results_vac['BCC'] = r_bcc

    # ── Simple Cubic ──
    log("\nSimple Cubic N=10:")
    pos_cub = np.array([[float(x),float(y),float(z)]
                        for x in range(N) for y in range(N) for z in range(N)])
    r_cub, _, _, _ = build_and_analyse(
        "Cubic", pos_cub, float(N), a * 1.05, 6)
    results_vac['Cubic'] = r_cub

    # ── HCP ──
    log("\nHCP N=10:")
    # Ideal HCP: c/a = sqrt(8/3)
    c_hcp = a * np.sqrt(8.0/3.0)
    # Hexagonal basis vectors
    a1 = np.array([a, 0, 0])
    a2 = np.array([a/2, a*np.sqrt(3)/2, 0])
    # Two atoms per cell: (0,0,0) and (1/3, 2/3, 1/2) in fractional
    # In Cartesian: second atom at a1/3 + 2*a2/3 + c/2*z_hat
    shift_B = a1/3 + 2*a2/3 + np.array([0, 0, c_hcp/2])
    # Actually use simpler shift that gives correct 12 coordination:
    shift_B = np.array([a/2, a*np.sqrt(3)/6, c_hcp/2])

    Nx, Ny, Nz = N, N, N
    pos_hcp = []
    for iz2 in range(Nz):
        for iy2 in range(Ny):
            for ix2 in range(Nx):
                pA = ix2*a1 + iy2*a2 + np.array([0, 0, iz2*c_hcp])
                pos_hcp.append(pA)
                pos_hcp.append(pA + shift_B)
    pos_hcp = np.array(pos_hcp)
    bx = Nx*a; by = Ny*a*np.sqrt(3)/2; bz = Nz*c_hcp
    boxsize_hcp = np.array([bx, by, bz])
    for d in range(3): pos_hcp[:, d] = pos_hcp[:, d] % boxsize_hcp[d]

    r_hcp, _, _, _ = build_and_analyse(
        "HCP", pos_hcp, boxsize_hcp, a * 1.15, 12)
    results_vac['HCP'] = r_hcp

    # ── Summary table ──
    log(f"\n{'='*65}")
    log("VACUUM ENERGY COMPARISON")
    log(f"{'='*65}")
    log(f"  {'Lattice':>8} {'Coord':>6} {'Nodes':>7} {'E/atom':>10} "
        f"{'Tri/node':>9} {'Sq(est)':>8}")
    log(f"  {'-'*55}")
    for name in ['Cubic', 'BCC', 'FCC', 'HCP']:
        r = results_vac[name]
        log(f"  {name:>8} {r['coordination']:>6} {r['nodes']:>7} {r['E_per_atom']:>10.6f} "
            f"{r['tri_per_node']:>9.1f} {r['n_squares_est']:>8}")

    # Dark energy predictions
    E_PLANCK = 1.956e9; L_PLANCK = 1.616e-35; V_PLANCK = L_PLANCK**3
    L_UNIVERSE = 4.4e26; SCALING = (L_PLANCK/L_UNIVERSE)**2; RHO_OBS = 5.96e-10

    log(f"\n  DARK ENERGY PREDICTIONS (tree-level, 1 component):")
    log(f"  {'Lattice':>8} {'E/atom':>10} {'rho_pred':>14} {'ratio':>8}")
    log(f"  {'-'*45}")
    for name in ['Cubic', 'BCC', 'FCC', 'HCP']:
        r = results_vac[name]
        rho = r['E_per_atom'] * E_PLANCK / V_PLANCK * SCALING
        ratio = rho / RHO_OBS
        log(f"  {name:>8} {r['E_per_atom']:>10.6f} {rho:>14.4e} {ratio:>8.4f}")

    # Energy hierarchy
    log(f"\n  ENERGY HIERARCHY (E/atom ratios relative to cubic):")
    E_cubic = results_vac['Cubic']['E_per_atom']
    for name in ['Cubic', 'BCC', 'FCC', 'HCP']:
        r = results_vac[name]
        log(f"  {name:>8}: E/E_cubic = {r['E_per_atom']/E_cubic:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 2: PLANCK SATURATION
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 2: PLANCK SATURATION (single-node excitation)")
    log(f"{'='*65}")

    # Use FCC N=10
    log(f"FCC N=10: {nn_fcc} nodes, lam={LAM}, mu={MU}")

    amplitudes_test = [0.001, 0.1, 1.0]
    dt2 = DT * DT
    saturation_results = []

    for amp in amplitudes_test:
        log(f"\n  Amplitude = {amp}")

        # Initialise: zero everywhere except central node
        ci = nn_fcc // 2
        ux = np.zeros(nn_fcc); ux[ci] = amp
        uy = np.zeros(nn_fcc); uz = np.zeros(nn_fcc)
        ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()

        # Initial energy
        v = (ux - ux_p) / DT
        KE0 = 0.5 * np.sum(v**2)
        PE_h = -0.5 * COUPLING * ux.dot(L_fcc.dot(ux))
        u_sq = ux**2 + uy**2 + uz**2
        PE_nl = LAM/4 * np.sum(u_sq**2) + MU/6 * np.sum(u_sq**3)
        E_total_0 = KE0 + PE_h + PE_nl
        log(f"    E_total(0) = {E_total_0:.6f} (KE={KE0:.6f}, PE_h={PE_h:.6f}, PE_nl={PE_nl:.6f})")

        # Track energy spread
        checkpoints = [0, 100, 500, 1000, 5000, 10000]
        snapshots = []
        peak_history = []

        for step in range(10001):
            u_sq = ux*ux + uy*uy + uz*uz
            u4 = u_sq * u_sq
            nl_factor = LAM * u_sq + MU * u4
            lap_x = L_fcc.dot(ux); lap_y = L_fcc.dot(uy); lap_z = L_fcc.dot(uz)
            ux_n = 2*ux - ux_p + dt2*(COUPLING*lap_x + nl_factor*ux) - DAMPING*(ux-ux_p)
            uy_n = 2*uy - uy_p + dt2*(COUPLING*lap_y + nl_factor*uy) - DAMPING*(uy-uy_p)
            uz_n = 2*uz - uz_p + dt2*(COUPLING*lap_z + nl_factor*uz) - DAMPING*(uz-uz_p)
            ux_p = ux; uy_p = uy; uz_p = uz
            ux = ux_n; uy = uy_n; uz = uz_n

            if step in checkpoints:
                fmag = np.sqrt(ux**2 + uy**2 + uz**2)
                total_energy_field = np.sum(fmag**2)

                # Radius containing 50% of energy
                centre = pos_fcc[ci]
                box_fcc = N * a
                dx = pos_fcc - centre
                dx -= box_fcc * np.round(dx / box_fcc)
                r = np.sqrt(np.sum(dx**2, axis=1))

                # Sort by distance, find r containing 50% of energy
                order = np.argsort(r)
                cumulative_E = np.cumsum(fmag[order]**2)
                if total_energy_field > 1e-30:
                    half_idx = np.searchsorted(cumulative_E, 0.5 * total_energy_field)
                    r50 = float(r[order[min(half_idx, len(order)-1)]])
                else:
                    r50 = 0

                peak = float(fmag[ci])  # amplitude at central node

                snapshots.append({
                    'step': step, 'r50': r50,
                    'peak_centre': peak, 'max_anywhere': float(np.max(fmag)),
                    'total_field_energy': float(total_energy_field),
                })
                log(f"    step={step:>5}: r50={r50:.2f}, peak={peak:.6f}, "
                    f"max={np.max(fmag):.6f}")

            if step % 1000 == 0:
                peak_history.append({'step': step,
                                     'peak': float(np.sqrt(ux[ci]**2+uy[ci]**2+uz[ci]**2))})

                mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
                if np.isnan(mx) or mx > 1e6:
                    log(f"    UNSTABLE at step {step}")
                    break

        # Classify behaviour
        if len(snapshots) >= 2:
            r50_0 = snapshots[0]['r50']
            r50_f = snapshots[-1]['r50']
            peak_0 = snapshots[0]['peak_centre']
            peak_f = snapshots[-1]['peak_centre']

            if r50_f < 3 and peak_f > 0.3 * peak_0:
                behaviour = "LOCALISED (soliton/oscillon)"
            elif r50_f > 5:
                behaviour = "SPREADING (wave propagation)"
            else:
                behaviour = "PARTIAL SPREAD"

            log(f"    Behaviour: {behaviour}")
            log(f"    r50: {r50_0:.2f} -> {r50_f:.2f}")
            log(f"    Peak: {peak_0:.6f} -> {peak_f:.6f} "
                f"({peak_f/max(peak_0,1e-30)*100:.1f}% retained)")
        else:
            behaviour = "UNKNOWN"

        saturation_results.append({
            'amplitude': amp, 'behaviour': behaviour,
            'snapshots': snapshots, 'peak_history': peak_history,
            'E_total_0': float(E_total_0),
        })

    # ── Saturation summary ──
    log(f"\n  SATURATION SUMMARY:")
    log(f"  {'Amplitude':>10} {'r50(0)':>8} {'r50(10K)':>10} {'Peak ret':>10} {'Behaviour':>20}")
    log(f"  {'-'*62}")
    for sr in saturation_results:
        if sr['snapshots']:
            s0 = sr['snapshots'][0]; sf = sr['snapshots'][-1]
            ret = sf['peak_centre'] / max(s0['peak_centre'], 1e-30)
            log(f"  {sr['amplitude']:>10.3f} {s0['r50']:>8.2f} {sf['r50']:>10.2f} "
                f"{ret:>10.4f} {sr['behaviour']:>20}")

    # Save
    with open('results/lattice_vacuum_comparison.json', 'w') as f:
        json.dump({'metadata': {'date': datetime.now().isoformat()},
                   'vacuum_energies': results_vac}, f, indent=2)
    with open('results/planck_saturation.json', 'w') as f:
        json.dump({'metadata': {'date': datetime.now().isoformat(),
                                'lambda': LAM, 'mu': MU},
                   'saturation': [{k: v for k, v in sr.items() if k != 'peak_history'}
                                  for sr in saturation_results]}, f, indent=2)
    log("\nSaved to results/lattice_vacuum_comparison.json and results/planck_saturation.json")


if __name__ == '__main__':
    main()
