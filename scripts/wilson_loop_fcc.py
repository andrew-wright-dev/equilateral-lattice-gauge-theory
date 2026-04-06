#!/usr/bin/env python3
"""
WILSON LOOP ON FCC — U(1) lattice gauge theory with triangular plaquettes.
Measures the gauge coupling from FCC geometry.
"""

import numpy as np
from scipy.spatial import cKDTree
from multiprocessing import Pool
import json, time, os
from datetime import datetime

N_LATTICE = 10
N_WORKERS = 14
PHI = (1 + np.sqrt(5)) / 2

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: ENUMERATE FCC PLAQUETTES
# ═══════════════════════════════════════════════════════════════════════════

def build_fcc_with_bonds(N):
    """Build FCC lattice and enumerate all bonds and triangular plaquettes."""
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    nn = len(pos); box = N * a

    tree = cKDTree(pos, boxsize=box)
    nd = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(pos, nd * 1.05)

    # Build neighbour lists
    neighbours = []
    for i in range(nn):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(set(nbs))

    # Enumerate bonds (unordered pairs)
    bonds = set()
    bond_list = []
    for i in range(nn):
        for j in neighbours[i]:
            if i < j:
                bonds.add((i, j))
                bond_list.append((i, j))

    # Bond index lookup
    bond_idx = {}
    for idx, (i, j) in enumerate(bond_list):
        bond_idx[(i, j)] = idx
        bond_idx[(j, i)] = idx

    # Enumerate TRIANGULAR plaquettes: (i,j,k) where all three are mutual neighbours
    triangles = []
    triangle_set = set()
    for i in range(nn):
        for j in neighbours[i]:
            if j <= i: continue
            # Find common neighbours of i and j
            common = neighbours[i] & neighbours[j]
            for k in common:
                if k <= j: continue
                tri = tuple(sorted([i, j, k]))
                if tri not in triangle_set:
                    triangle_set.add(tri)
                    triangles.append(tri)

    # Enumerate SQUARE plaquettes: (i,j,k,l) where i-j-k-l-i all nearest neighbours
    # and NO diagonals (i-k and j-l NOT nearest neighbours)
    squares = []
    square_set = set()
    for i in range(nn):
        for j in neighbours[i]:
            if j <= i: continue
            for k in neighbours[j]:
                if k <= i or k == i: continue
                if k in neighbours[i]: continue  # would be triangle
                for l in neighbours[k]:
                    if l == i and l != j:
                        if l in neighbours[i]:  # close the loop
                            sq = tuple(sorted([i, j, k, l]))
                            if sq not in square_set:
                                square_set.add(sq)
                                squares.append((i, j, k, l))

    return pos, nn, box, neighbours, bond_list, bond_idx, triangles, squares


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2-3: U(1) GAUGE THEORY WITH METROPOLIS
# ═══════════════════════════════════════════════════════════════════════════

def run_gauge_mc(params):
    """Run U(1) gauge theory MC at given beta, measure Wilson loops."""
    beta = params['beta']
    label = params['label']
    bond_list = params['bond_list']
    triangles = params['triangles']
    bond_idx = params['bond_idx']
    n_bonds = len(bond_list)
    n_therm = 5000
    n_meas = 10000
    meas_interval = 5

    rng = np.random.RandomState(int(beta * 1000) + 42)

    # Link variables: theta[bond] in [-pi, pi]
    theta = rng.uniform(-np.pi, np.pi, n_bonds)

    # Pre-compute which triangles each bond participates in
    # and the orientation (sign) of each bond in each triangle
    tri_bonds = []  # for each triangle: list of (bond_idx, sign)
    for tri in triangles:
        i, j, k = tri
        # Triangle path: i->j->k->i
        # Bond indices and orientations
        b_ij = bond_idx.get((i, j))
        b_jk = bond_idx.get((j, k))
        b_ki = bond_idx.get((k, i))
        if b_ij is None or b_jk is None or b_ki is None:
            continue
        # Signs: +1 if bond is (small, large) matching path direction
        s_ij = 1 if (i, j) in bond_idx and bond_list[b_ij] == (i, j) else -1
        s_jk = 1 if (j, k) in bond_idx and bond_list[b_jk] == (j, k) else -1
        s_ki = 1 if (k, i) in bond_idx and bond_list[b_ki] == (k, i) else -1
        tri_bonds.append((b_ij, s_ij, b_jk, s_jk, b_ki, s_ki))

    # Build lookup: for each bond, which triangles contain it
    bond_triangles = [[] for _ in range(n_bonds)]
    for ti, tb in enumerate(tri_bonds):
        b1, s1, b2, s2, b3, s3 = tb
        bond_triangles[b1].append(ti)
        bond_triangles[b2].append(ti)
        bond_triangles[b3].append(ti)

    def compute_plaquette_sum(bond_id):
        """Sum of cos(flux) for all triangles containing this bond."""
        s = 0.0
        for ti in bond_triangles[bond_id]:
            b1, s1, b2, s2, b3, s3 = tri_bonds[ti]
            flux = s1*theta[b1] + s2*theta[b2] + s3*theta[b3]
            s += np.cos(flux)
        return s

    # Metropolis updates
    step_size = 0.5
    n_accept = 0; n_total = 0

    # Thermalisation
    for sweep in range(n_therm):
        for b in range(n_bonds):
            old_theta = theta[b]
            old_action = -beta * compute_plaquette_sum(b)
            theta[b] += rng.uniform(-step_size, step_size)
            # Wrap to [-pi, pi]
            theta[b] = (theta[b] + np.pi) % (2*np.pi) - np.pi
            new_action = -beta * compute_plaquette_sum(b)
            dS = new_action - old_action
            if dS < 0 or rng.random() < np.exp(-dS):
                n_accept += 1
            else:
                theta[b] = old_theta
            n_total += 1

        # Tune step size
        if sweep > 0 and sweep % 500 == 0:
            acc_rate = n_accept / n_total
            if acc_rate > 0.5:
                step_size *= 1.1
            elif acc_rate < 0.3:
                step_size *= 0.9
            n_accept = 0; n_total = 0

    # Measurement
    W_tri_measurements = []
    n_accept = 0; n_total = 0

    for sweep in range(n_meas):
        for b in range(n_bonds):
            old_theta = theta[b]
            old_action = -beta * compute_plaquette_sum(b)
            theta[b] += rng.uniform(-step_size, step_size)
            theta[b] = (theta[b] + np.pi) % (2*np.pi) - np.pi
            new_action = -beta * compute_plaquette_sum(b)
            dS = new_action - old_action
            if dS < 0 or rng.random() < np.exp(-dS):
                n_accept += 1
            else:
                theta[b] = old_theta
            n_total += 1

        if sweep % meas_interval == 0:
            # Measure average plaquette
            W_sum = 0.0
            for tb in tri_bonds:
                b1, s1, b2, s2, b3, s3 = tb
                flux = s1*theta[b1] + s2*theta[b2] + s3*theta[b3]
                W_sum += np.cos(flux)
            W_avg = W_sum / len(tri_bonds) if tri_bonds else 0
            W_tri_measurements.append(W_avg)

    acc_rate = n_accept / n_total if n_total > 0 else 0
    W_mean = float(np.mean(W_tri_measurements))
    W_std = float(np.std(W_tri_measurements)) / np.sqrt(len(W_tri_measurements))

    return {
        'beta': beta, 'label': label,
        'W_triangle': W_mean, 'W_err': W_std,
        'acceptance': float(acc_rate),
        'n_triangles': len(tri_bonds),
        'n_bonds': n_bonds,
        'step_size': float(step_size),
    }


def main():
    log("=" * 65)
    log("WILSON LOOP ON FCC — U(1) LATTICE GAUGE THEORY")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    # ═══════════════════════════════════════════════════════════════════
    # STEP 1: ENUMERATE PLAQUETTES
    # ═══════════════════════════════════════════════════════════════════
    log("\nSTEP 1: ENUMERATE FCC PLAQUETTES")
    log("-" * 40)

    t0 = time.time()
    pos, nn, box, neighbours, bond_list, bond_idx, triangles, squares = \
        build_fcc_with_bonds(N_LATTICE)

    n_bonds = len(bond_list)
    n_tri = len(triangles)
    n_sq = len(squares)

    log(f"  Nodes: {nn}")
    log(f"  Bonds (links): {n_bonds}")
    log(f"  Triangular plaquettes: {n_tri}")
    log(f"  Square plaquettes: {n_sq}")
    log(f"  Triangles per node: {n_tri * 3 / nn:.1f}")
    log(f"  Triangles per bond: {n_tri * 3 / n_bonds:.1f}")
    log(f"  Build time: {time.time()-t0:.1f}s")

    # Verify triangle geometry
    a = 1.0
    nn_dist = a / np.sqrt(2)
    tri_areas = []
    for tri in triangles[:100]:
        i, j, k = tri
        dr1 = pos[j] - pos[i]; dr1 -= box * np.round(dr1/box)
        dr2 = pos[k] - pos[i]; dr2 -= box * np.round(dr2/box)
        area = 0.5 * np.linalg.norm(np.cross(dr1, dr2))
        tri_areas.append(area)
    mean_area = np.mean(tri_areas)
    expected_area = np.sqrt(3)/4 * nn_dist**2

    log(f"\n  Triangle geometry:")
    log(f"    Bond length (NN distance): {nn_dist:.6f}")
    log(f"    Mean triangle area: {mean_area:.6f}")
    log(f"    Expected (sqrt(3)/4 * a_nn^2): {expected_area:.6f}")
    log(f"    Area ratio tri/square: {mean_area / nn_dist**2:.6f}")
    log(f"    (sqrt(3)/4 = {np.sqrt(3)/4:.6f})")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 2-3: GAUGE MC AT MULTIPLE BETA
    # ═══════════════════════════════════════════════════════════════════
    log(f"\nSTEP 2-3: U(1) GAUGE MC")
    log("-" * 40)

    # Use smaller lattice for MC (N=10 has 24000 bonds — each sweep is slow)
    # Actually let's use a smaller N for the MC part
    log("  Building FCC N=4 for MC (faster)...")
    pos4, nn4, box4, nb4, bl4, bi4, tri4, sq4 = build_fcc_with_bonds(4)
    log(f"  N=4: {nn4} nodes, {len(bl4)} bonds, {len(tri4)} triangles")

    # Serialise bond_idx for worker
    bi4_serial = {f"{k[0]}_{k[1]}": v for k, v in bi4.items()}

    betas = np.concatenate([
        np.linspace(0.5, 2.0, 4),
        np.linspace(2.5, 5.0, 6),
        np.linspace(6.0, 10.0, 5),
        np.linspace(12.0, 20.0, 5),
    ])

    # Can't easily use multiprocessing here due to complex data structures
    # Run sequentially but it's fast for N=4
    log(f"  Sweeping {len(betas)} beta values...")

    mc_results = []
    for beta in betas:
        t0 = time.time()
        r = run_gauge_mc({
            'beta': float(beta), 'label': f'beta={beta:.1f}',
            'bond_list': bl4, 'triangles': tri4, 'bond_idx': bi4,
        })
        elapsed = time.time() - t0
        log(f"    beta={beta:>5.1f}: <W_tri>={r['W_triangle']:.6f} +/- {r['W_err']:.6f}, "
            f"acc={r['acceptance']:.1%}, {elapsed:.0f}s")
        mc_results.append(r)

    # ═══════════════════════════════════════════════════════════════════
    # STEP 4: EXTRACT GEOMETRIC COUPLING
    # ═══════════════════════════════════════════════════════════════════
    log(f"\nSTEP 4: EXTRACT GEOMETRIC COUPLING")
    log("-" * 40)

    log(f"\n  Plaquette expectation values:")
    log(f"  {'beta':>8} {'g2=2/beta':>10} {'<W_tri>':>10} {'1-<W>':>10}")
    log(f"  {'-'*42}")

    for r in mc_results:
        beta = r['beta']
        g2 = 2.0 / beta
        one_minus_W = 1.0 - r['W_triangle']
        log(f"  {beta:>8.1f} {g2:>10.4f} {r['W_triangle']:>10.6f} {one_minus_W:>10.6f}")

    # In weak coupling (large beta): <W> -> 1 - dim/(2*beta)
    # For U(1) in d=3: <W> -> 1 - 1/(2*beta) per plaquette link
    # The continuum limit is beta -> infinity
    # The coupling constant g^2 = 2/beta

    # Geometric correction for triangular vs square plaquettes:
    # Standard Wilson action uses SQUARE plaquettes with area a^2
    # Triangular plaquettes have area sqrt(3)/4 * a_nn^2
    # The relation: g^2_phys = g^2_lattice * (a_plaq)^(d-4)  (d=4 for 4D, =1 for 3D+1)
    # In 3D (our case): g^2 is dimensionful, [g^2] = length
    # The triangular area factor modifies the coupling:
    # g^2_tri = g^2_sq * sqrt(3)/4

    area_ratio = np.sqrt(3) / 4  # triangle/square area ratio

    # At large beta, extract the effective coupling
    # Use the last few (large beta) points
    large_beta = [(r['beta'], r['W_triangle']) for r in mc_results if r['beta'] >= 10]
    if large_beta:
        betas_l = np.array([b for b, w in large_beta])
        W_l = np.array([w for b, w in large_beta])
        one_minus_W = 1.0 - W_l

        # Fit: 1 - <W> = C / beta (weak coupling prediction)
        from numpy.polynomial.polynomial import polyfit
        # 1-W = C/beta => (1-W)*beta = C
        C_values = one_minus_W * betas_l
        C_mean = float(np.mean(C_values))
        C_std = float(np.std(C_values))
        log(f"\n  Weak coupling fit: 1-<W> = C/beta")
        log(f"  C = {C_mean:.6f} +/- {C_std:.6f}")
        log(f"  (For U(1) on squares: C = 0.5 per dimension)")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 5: COMPARE TO ALPHA
    # ═══════════════════════════════════════════════════════════════════
    log(f"\nSTEP 5: INTERPRETATION AND ALPHA")
    log("-" * 40)

    # FCC geometry facts
    n_triangles_per_node = n_tri * 3 / nn  # each triangle has 3 nodes
    n_bonds_per_node = 12  # FCC coordination

    log(f"\n  FCC GEOMETRIC CONSTANTS:")
    log(f"    Coordination number: 12")
    log(f"    Triangles per node: {n_triangles_per_node:.1f}")
    log(f"    Triangle area (in units of nn_dist^2): {area_ratio:.6f}")
    log(f"    = sqrt(3)/4 = {np.sqrt(3)/4:.6f}")

    # The geometric alpha from FCC
    # In lattice gauge theory: alpha = g^2 / (4*pi)
    # The FCC triangular plaquette introduces a factor of sqrt(3)/4 relative to square
    # Additionally, the NUMBER of plaquettes per node matters

    # Key geometric quantities:
    # 1. Plaquette area ratio: sqrt(3)/4
    # 2. Number of triangles per node: ~24 for FCC
    # 3. The "geometric coupling" from the plaquette count:
    #    On a cubic lattice: 3 square plaquettes per node per orientation = 3 planes
    #    On FCC: 24 triangular plaquettes per node

    # The ratio of FCC to cubic Wilson action per node:
    # R = (n_tri_per_node * area_tri) / (n_sq_per_node * area_sq)
    # For cubic: 3 plaquettes * a^2 = 3
    # For FCC: 24 triangles * sqrt(3)/4 * (a/sqrt(2))^2 = 24 * sqrt(3)/4 * 1/2 = 24*sqrt(3)/8

    R_fcc = n_triangles_per_node * area_ratio * nn_dist**2
    R_cubic = 3 * 1.0  # 3 square plaquettes per node, area a^2=1

    log(f"\n  PLAQUETTE ACTION COMPARISON:")
    log(f"    FCC: {n_triangles_per_node:.0f} tri * {area_ratio:.4f} * {nn_dist**2:.4f} = {R_fcc:.4f}")
    log(f"    Cubic: 3 sq * 1.0 * 1.0 = {R_cubic:.4f}")
    log(f"    Ratio FCC/Cubic = {R_fcc/R_cubic:.6f}")

    # Alpha from geometry:
    # The FCC "geometric coupling" g^2_geo = 2 / (beta * n_plaq_factor)
    # where n_plaq_factor accounts for the different plaquette structure
    # At the continuum limit: alpha_FCC = g^2/(4*pi) with the geometric correction

    # The key formula connecting FCC geometry to alpha:
    # alpha = 1 / (4*pi * beta_eff)
    # where beta_eff accounts for the triangular plaquette geometry

    # From the MC data: at large beta, C = 0.5 * (something geometric)
    if C_mean > 0:
        # C relates to the number of degrees of freedom per plaquette
        # For U(1): C = 1/(2*n_links_per_plaquette) = 1/(2*3) = 1/6 for triangles
        # vs C = 1/(2*4) = 1/8 for squares
        C_tri_theory = 1.0 / 6.0
        C_sq_theory = 1.0 / 8.0
        log(f"\n  Measured C = {C_mean:.6f}")
        log(f"  Theory (triangular): C = 1/6 = {C_tri_theory:.6f}")
        log(f"  Theory (square):     C = 1/8 = {C_sq_theory:.6f}")
        log(f"  Ratio measured/tri_theory = {C_mean/C_tri_theory:.4f}")

    # The coupling from the plaquette measurement
    # alpha = <1-W> / (beta * some_geometric_factor)
    # At the continuum limit, alpha_EM involves the plaquette area
    # On FCC: the minimal plaquette has area sqrt(3)/4 * (a/sqrt(2))^2 = sqrt(3)/8
    # The coupling per unit area: alpha ~ C / area_plaq

    area_plaq = np.sqrt(3) / 8  # in units of lattice constant a
    alpha_geometric = C_mean / area_plaq if area_plaq > 0 else 0
    one_over_alpha = 1.0 / alpha_geometric if alpha_geometric > 0 else 0

    log(f"\n  ALPHA FROM FCC GEOMETRY:")
    log(f"    Triangular plaquette area: sqrt(3)/8 = {area_plaq:.6f}")
    log(f"    C / area = {alpha_geometric:.6f}")
    log(f"    1/alpha = {one_over_alpha:.2f}")

    # Andrew's prediction
    alpha_andrew = 1.0 / (20 * PHI**4)
    log(f"\n  COMPARISONS:")
    log(f"    1/alpha (this calculation): {one_over_alpha:.2f}")
    log(f"    1/alpha (observed):         137.036")
    log(f"    1/alpha (Andrew: 1/(20*phi^4)): {1/alpha_andrew:.4f}")
    log(f"    20 * phi^4 = {20*PHI**4:.4f}")

    # What geometric factor gives 137?
    # alpha = C / (area * X) = 1/137 => X = 137 * C / area
    X_needed = 137.036 * C_mean / area_plaq if area_plaq > 0 else 0
    log(f"\n  Factor needed for alpha = 1/137: {X_needed:.4f}")
    log(f"  20 * phi^4 = {20*PHI**4:.4f}")
    log(f"  Ratio: {X_needed/(20*PHI**4):.4f}")

    # Also: what about the number of triangles?
    # If alpha = 1 / (n_tri_per_node * area_factor * correction)
    log(f"\n  TRIANGLE COUNT APPROACH:")
    log(f"    n_triangles per node = {n_triangles_per_node:.0f}")
    log(f"    If alpha = 1 / (n_tri * factor):")
    log(f"    factor needed = {137.036 / n_triangles_per_node:.4f}")
    log(f"    Compare: phi^4 * sqrt(3)/4 = {PHI**4 * np.sqrt(3)/4:.4f}")
    log(f"    Compare: pi * phi = {np.pi * PHI:.4f}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'wilson_loop_fcc'},
        'step1_geometry': {
            'N': N_LATTICE, 'nodes': nn, 'bonds': n_bonds,
            'triangles': n_tri, 'squares': n_sq,
            'triangles_per_node': n_triangles_per_node,
            'triangle_area': float(mean_area),
            'expected_area': float(expected_area),
            'area_ratio_tri_sq': float(area_ratio),
        },
        'step23_mc': [{'beta': r['beta'], 'W_triangle': r['W_triangle'],
                       'W_err': r['W_err'], 'acceptance': r['acceptance']}
                      for r in mc_results],
        'step4_coupling': {
            'C_weak_coupling': C_mean if 'C_mean' in dir() else 0,
            'area_plaquette': float(area_plaq),
            'alpha_geometric': float(alpha_geometric) if alpha_geometric else 0,
            'one_over_alpha': float(one_over_alpha) if one_over_alpha else 0,
        },
        'step5_comparison': {
            'alpha_observed': 1.0/137.036,
            'alpha_andrew': float(alpha_andrew),
            'one_over_alpha_observed': 137.036,
            'one_over_alpha_andrew': float(1/alpha_andrew),
        },
    }

    with open('results/wilson_loop_fcc.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/wilson_loop_fcc.json")


if __name__ == '__main__':
    main()
