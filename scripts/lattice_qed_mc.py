#!/usr/bin/env python3
"""
U(1) LATTICE QED — Monte Carlo approach.
Pure gauge MC + quenched matter field on FCC and Cubic.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, time, os
from datetime import datetime

BETA = 5.0
N_THERM = 2000
N_MEAS = 8000
MEAS_INTERVAL = 10

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_gauge_lattice(lattice_type, N):
    """Build lattice with links and plaquettes."""
    if lattice_type == 'FCC':
        a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
        ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
        o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
        pos = np.vstack([o + b for b in basis])
        nn_dist = a / np.sqrt(2); max_coord = 12; box = N * a
    elif lattice_type == 'Cubic':
        pos = np.array([[float(x), float(y), float(z)]
                        for x in range(N) for y in range(N) for z in range(N)])
        nn_dist = 1.0; max_coord = 6; box = float(N)

    N_nodes = len(pos)
    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:max_coord] for i in range(N_nodes)]
    nb_sets = [set(nb) for nb in neighbours]

    # Links (i<j)
    link_list = []
    link_idx = {}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx
    N_links = len(link_list)

    # Plaquettes
    if lattice_type == 'FCC':
        plaquettes = []
        plaq_set = set()
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j <= i: continue
                for k in (nb_sets[i] & nb_sets[j]):
                    if k <= j: continue
                    tri = (i, j, k)
                    if tri not in plaq_set:
                        plaq_set.add(tri)
                        plaquettes.append(tri)
        plaq_size = 3
    else:
        # Cubic: build square plaquettes explicitly from 3 planes
        plaquettes = []
        # For each node, each pair of axes defines a plaquette
        for i in range(N_nodes):
            xi, yi, zi = pos[i]
            for d1 in range(3):
                for d2 in range(d1 + 1, 3):
                    # Find j = i + e_d1, k = i + e_d1 + e_d2, l = i + e_d2
                    target_j = pos[i].copy(); target_j[d1] = (target_j[d1] + 1) % box
                    target_k = target_j.copy(); target_k[d2] = (target_k[d2] + 1) % box
                    target_l = pos[i].copy(); target_l[d2] = (target_l[d2] + 1) % box

                    j = _find_node(pos, target_j, box)
                    k = _find_node(pos, target_k, box)
                    l = _find_node(pos, target_l, box)
                    if j >= 0 and k >= 0 and l >= 0:
                        plaquettes.append((i, j, k, l))
        plaq_size = 4

    # Pre-compute plaquette link data
    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for idx_p in range(len(nodes)):
            a_node = nodes[idx_p]
            b_node = nodes[(idx_p + 1) % len(nodes)]
            li = link_idx.get((a_node, b_node))
            if li is None:
                links = []
                break
            sign = 1.0 if link_list[li] == (min(a_node, b_node), max(a_node, b_node)) and a_node < b_node else -1.0
            links.append((li, sign))
        if len(links) == plaq_size:
            plaq_links.append(links)

    # For each link: which plaquettes contain it
    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': neighbours, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaq_links': plaq_links, 'plaq_size': plaq_size,
        'N_plaq': len(plaq_links),
        'link_plaquettes': link_plaquettes,
        'lattice_type': lattice_type,
    }


def _find_node(pos, target, box):
    """Find node index closest to target position (with PBC)."""
    dx = pos - target
    dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1)
    idx = np.argmin(r2)
    if r2[idx] < 0.01:
        return int(idx)
    return -1


def compute_plaquette_flux(theta, plaq_links_entry):
    """Compute the flux (sum of oriented phases) around one plaquette."""
    flux = 0.0
    for li, sign in plaq_links_entry:
        flux += sign * theta[li]
    return flux


# ═══════════════════════════════════════════════════════════════════════════
# PURE GAUGE MONTE CARLO
# ═══════════════════════════════════════════════════════════════════════════

def run_gauge_mc(lat, beta, n_therm, n_meas, meas_interval):
    """Pure gauge U(1) Monte Carlo with Metropolis updates."""
    Nl = lat['N_links']
    plaq_links = lat['plaq_links']
    link_plaquettes = lat['link_plaquettes']

    rng = np.random.RandomState(42)
    theta = rng.uniform(-np.pi, np.pi, Nl)  # hot start
    step_size = 0.5

    measurements = []
    n_accept = 0; n_total = 0

    total_sweeps = n_therm + n_meas
    t0 = time.time()

    for sweep in range(total_sweeps):
        # Sweep all links
        for li in range(Nl):
            # Compute action contribution from plaquettes containing this link
            old_S = 0.0
            for pi, sign in link_plaquettes[li]:
                flux = compute_plaquette_flux(theta, plaq_links[pi])
                old_S -= beta * np.cos(flux)

            # Propose update
            old_theta = theta[li]
            theta[li] += rng.uniform(-step_size, step_size)
            theta[li] = (theta[li] + np.pi) % (2 * np.pi) - np.pi

            new_S = 0.0
            for pi, sign in link_plaquettes[li]:
                flux = compute_plaquette_flux(theta, plaq_links[pi])
                new_S -= beta * np.cos(flux)

            dS = new_S - old_S
            if dS < 0 or rng.random() < np.exp(-dS):
                n_accept += 1
            else:
                theta[li] = old_theta
            n_total += 1

        # Tune step size during thermalisation
        if sweep < n_therm and sweep > 0 and sweep % 200 == 0:
            acc_rate = n_accept / n_total
            if acc_rate > 0.55:
                step_size *= 1.1
            elif acc_rate < 0.35:
                step_size *= 0.9
            n_accept = 0; n_total = 0

        # Measure
        if sweep >= n_therm and (sweep - n_therm) % meas_interval == 0:
            plaq_sum = 0.0
            for pl in plaq_links:
                flux = compute_plaquette_flux(theta, pl)
                plaq_sum += np.cos(flux)
            avg_plaq = plaq_sum / len(plaq_links) if plaq_links else 0
            measurements.append(float(avg_plaq))

        if sweep % 1000 == 0:
            elapsed = time.time() - t0
            eta = elapsed / max(sweep, 1) * (total_sweeps - sweep)
            phase = "THERM" if sweep < n_therm else "MEAS"
            log(f"    Sweep {sweep}/{total_sweeps} [{phase}] "
                f"step={step_size:.3f} ({elapsed:.0f}s, ETA {eta:.0f}s)")

    final_acc = n_accept / n_total if n_total > 0 else 0
    elapsed = time.time() - t0

    return {
        'theta': theta,
        'measurements': measurements,
        'avg_plaq': float(np.mean(measurements)),
        'std_plaq': float(np.std(measurements)),
        'acceptance': float(final_acc),
        'step_size': float(step_size),
        'elapsed': elapsed,
    }


# ═══════════════════════════════════════════════════════════════════════════
# GAUGE-COVARIANT LAPLACIAN
# ═══════════════════════════════════════════════════════════════════════════

def build_covariant_laplacian(lat, theta):
    """Build the gauge-covariant Laplacian D^2 with link phases."""
    N = lat['N_nodes']
    neighbours = lat['neighbours']
    link_list = lat['link_list']
    link_idx = lat['link_idx']

    # D^2 is a complex NxN matrix
    # D^2_ii = -coordination (same as plain Laplacian)
    # D^2_ij = U_ij = exp(i * theta_ij) for neighbours
    D2_re = lil_matrix((N, N), dtype=np.float64)
    D2_im = lil_matrix((N, N), dtype=np.float64)

    for i in range(N):
        D2_re[i, i] = -len(neighbours[i])
        for j in neighbours[i]:
            li = link_idx.get((i, j))
            if li is None: continue
            # Phase: +theta if i<j (forward), -theta if i>j (backward)
            sign = 1.0 if i < j else -1.0
            phase = sign * theta[li]
            D2_re[i, j] = np.cos(phase)
            D2_im[i, j] = np.sin(phase)

    return csr_matrix(D2_re), csr_matrix(D2_im)


def compute_covariant_eigenvalues(lat, theta, n_eig=50):
    """Compute eigenvalues of -D^2 (gauge-covariant Laplacian).
    Since D^2 is complex, we use the trick: eigenvalues of -D^2
    equal eigenvalues of the Hermitian matrix H = -Re(D^2) when
    the imaginary part is small (weak coupling).
    For exact treatment, form the 2N x 2N real representation."""
    N = lat['N_nodes']
    D2_re, D2_im = build_covariant_laplacian(lat, theta)

    # Form the 2N x 2N real matrix:
    # H = [[-D2_re, D2_im], [-D2_im, -D2_re]]
    # Eigenvalues of this give the spectrum of -D^2
    # Actually for Hermitian: H = -D2_re (the real part of -D^2)
    # works when the gauge field is weak (theta << 1)

    # More correct: |D^2 phi|^2 = phi^dag (-D^2)^dag (-D^2) phi
    # The mass^2 is the smallest eigenvalue of (-D^2)^dag (-D^2)
    # But that's a 4th order operator. For the mass, use -D^2 directly.

    # Simple approach: eigenvalues of -Re(D^2) (Hermitian part)
    H = -D2_re
    n_eig_actual = min(n_eig, N - 2)
    evals = eigsh(H.astype(float), k=n_eig_actual, which='SM', return_eigenvectors=False)
    return np.sort(evals)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log("=" * 65)
    log("U(1) LATTICE QED — MONTE CARLO")
    log("=" * 65)
    log(f"beta={BETA}, therm={N_THERM}, meas={N_MEAS}")
    os.makedirs('results', exist_ok=True)

    results_all = {}

    for lattice_type, N_lat in [('FCC', 8), ('Cubic', 10)]:
        log(f"\n{'='*65}")
        log(f"{lattice_type} N={N_lat}")
        log(f"{'='*65}")

        t0 = time.time()
        lat = build_gauge_lattice(lattice_type, N_lat)
        log(f"  Nodes: {lat['N_nodes']}, Links: {lat['N_links']}, "
            f"Plaquettes: {lat['N_plaq']} (size {lat['plaq_size']})")
        log(f"  Build: {time.time()-t0:.1f}s")

        if lat['N_plaq'] == 0:
            log(f"  NO PLAQUETTES — skipping MC")
            results_all[lattice_type] = {'status': 'no_plaquettes'}
            continue

        # ── STEP 1: Pure gauge MC ──
        log(f"\n  STEP 1: PURE GAUGE MONTE CARLO")
        mc = run_gauge_mc(lat, BETA, N_THERM, N_MEAS, MEAS_INTERVAL)
        log(f"  Done: {mc['elapsed']:.0f}s")
        log(f"  <plaq> = {mc['avg_plaq']:.6f} +/- {mc['std_plaq']:.6f}")
        log(f"  Acceptance: {mc['acceptance']:.1%}")

        # ── STEP 2: Extract coupling ──
        log(f"\n  STEP 2: GAUGE COUPLING")
        avg_plaq = mc['avg_plaq']

        # For U(1): in weak coupling, <plaq> = 1 - C/beta
        # where C depends on plaquette geometry
        one_minus_plaq = 1.0 - avg_plaq
        g_sq = 2.0 * one_minus_plaq  # standard U(1) relation
        alpha_lat = g_sq / (4 * np.pi)
        log(f"  1 - <plaq> = {one_minus_plaq:.6f}")
        log(f"  g^2 = 2(1-<plaq>) = {g_sq:.6f}")
        log(f"  alpha = g^2/(4pi) = {alpha_lat:.6f}")
        log(f"  1/alpha = {1/alpha_lat:.2f}" if alpha_lat > 0 else "  1/alpha = inf")

        # ── STEP 3: Quenched matter field ──
        log(f"\n  STEP 3: QUENCHED MATTER (gauge-covariant Laplacian)")

        # Eigenvalues of plain Laplacian (uncharged)
        L_plain = lil_matrix((lat['N_nodes'], lat['N_nodes']), dtype=np.float64)
        for i in range(lat['N_nodes']):
            L_plain[i, i] = -len(lat['neighbours'][i])
            for j in lat['neighbours'][i]:
                L_plain[i, j] = 1.0
        L_plain = csr_matrix(L_plain)

        n_eig = 20
        evals_plain = eigsh(-L_plain.astype(float), k=n_eig, which='SM',
                            return_eigenvectors=False)
        evals_plain = np.sort(evals_plain)
        m_uncharged = float(np.sqrt(max(evals_plain[evals_plain > 0.01].min(), 0)))
        log(f"  Uncharged mass (plain Laplacian): m = {m_uncharged:.6f}")
        log(f"  Smallest eigenvalues: {evals_plain[:5]}")

        # Eigenvalues of gauge-covariant Laplacian (charged)
        evals_charged = compute_covariant_eigenvalues(lat, mc['theta'], n_eig=n_eig)
        m_charged = float(np.sqrt(max(evals_charged[evals_charged > 0.01].min(), 0)))
        log(f"  Charged mass (covariant Laplacian): m = {m_charged:.6f}")
        log(f"  Smallest eigenvalues: {evals_charged[:5]}")

        dm = m_charged - m_uncharged
        log(f"  Mass shift (EM self-energy): delta_m = {dm:.6f}")
        log(f"  Relative shift: {dm/max(m_uncharged,1e-10)*100:.2f}%")

        results_all[lattice_type] = {
            'nodes': lat['N_nodes'], 'links': lat['N_links'],
            'plaquettes': lat['N_plaq'], 'plaq_size': lat['plaq_size'],
            'avg_plaq': mc['avg_plaq'], 'std_plaq': mc['std_plaq'],
            'acceptance': mc['acceptance'],
            'g_sq': g_sq, 'alpha': alpha_lat,
            'one_over_alpha': 1.0 / alpha_lat if alpha_lat > 0 else 0,
            'm_uncharged': m_uncharged, 'm_charged': m_charged,
            'mass_shift': dm,
            'elapsed': mc['elapsed'],
        }

    # ── Comparison ──
    log(f"\n{'='*65}")
    log("COMPARISON: FCC vs CUBIC")
    log(f"{'='*65}")

    if 'FCC' in results_all and isinstance(results_all['FCC'], dict) and 'avg_plaq' in results_all['FCC']:
        rf = results_all['FCC']
        log(f"\n  {'':>20} {'FCC (tri)':>12} ", end="")
        if 'Cubic' in results_all and isinstance(results_all['Cubic'], dict) and 'avg_plaq' in results_all['Cubic']:
            rc = results_all['Cubic']
            log(f"{'Cubic (sq)':>12}")
            log(f"  {'Plaquettes':>20} {rf['plaquettes']:>12} {rc['plaquettes']:>12}")
            log(f"  {'<plaq>':>20} {rf['avg_plaq']:>12.6f} {rc['avg_plaq']:>12.6f}")
            log(f"  {'g^2':>20} {rf['g_sq']:>12.6f} {rc['g_sq']:>12.6f}")
            log(f"  {'1/alpha':>20} {rf['one_over_alpha']:>12.2f} {rc['one_over_alpha']:>12.2f}")
            log(f"  {'m_uncharged':>20} {rf['m_uncharged']:>12.6f} {rc['m_uncharged']:>12.6f}")
            log(f"  {'m_charged':>20} {rf['m_charged']:>12.6f} {rc['m_charged']:>12.6f}")
            log(f"  {'mass_shift':>20} {rf['mass_shift']:>12.6f} {rc['mass_shift']:>12.6f}")
        else:
            log("")
            for k, v in rf.items():
                if isinstance(v, float):
                    log(f"  {k:>20}: {v:.6f}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'lattice_qed_montecarlo',
                     'beta': BETA, 'n_therm': N_THERM, 'n_meas': N_MEAS},
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'theta'}
                    if isinstance(v, dict) else v
                    for k, v in results_all.items()},
    }
    with open('results/lattice_qed_montecarlo.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/lattice_qed_montecarlo.json")


if __name__ == '__main__':
    main()
