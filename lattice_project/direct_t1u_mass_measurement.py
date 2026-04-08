#!/usr/bin/env python3
"""
Direct T1u mass measurement via Monte Carlo on FCC lattice
============================================================

Measures the O_h-projected gauge field propagator in compact U(1) MC
at beta = 21.89.  The key observable is the momentum-space two-point
function G_Gamma(k) = <|theta_Gamma(k)|^2>, projected onto each O_h
irreducible representation.

At k=0, G_Gamma(0) probes the mass gap for channel Gamma:
  G ~ 1/m^2  (massive) or  G ~ Volume (massless)

The T1u/T2u mass-squared ratio from the one-loop self-energy is
predicted to be 4:1 (parity selection rule). This MC measurement
tests that prediction non-perturbatively.

NOTE: The absolute mass gap is exp(-S0/2) ~ 10^{-24} in lattice units
and is unresolvable on any feasible lattice. What we measure is the
PERTURBATIVE mass structure — the O_h splitting of the gauge propagator,
which is O(g^2) ~ 0.09 in lattice units.
"""

import numpy as np
import json
import time
import os
from datetime import datetime
from scipy.spatial import cKDTree

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ     = np.pi**2 / 108
BETA_FCC = 2.0 / G_SQ   # 21.885

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================
# FCC LATTICE CONSTANTS
# =====================================================================
NN_VECS = np.array([
    [ 1,  1,  0], [ 1, -1,  0], [-1,  1,  0], [-1, -1,  0],
    [ 1,  0,  1], [ 1,  0, -1], [-1,  0,  1], [-1,  0, -1],
    [ 0,  1,  1], [ 0,  1, -1], [ 0, -1,  1], [ 0, -1, -1],
], dtype=np.float64) / 2.0

IRREP_ORDER = ['A1g', 'T1u', 'Eg', 'T2g', 'T2u']
IRREP_DIM   = {'A1g': 1, 'T1u': 3, 'Eg': 2, 'T2g': 3, 'T2u': 3}


# =====================================================================
# PART 1: O_h PROJECTION OPERATORS
# =====================================================================
def build_projectors():
    x, y, z = NN_VECS[:, 0], NN_VECS[:, 1], NN_VECS[:, 2]
    bases = {
        'A1g': [np.ones(12)],
        'T1u': [x, y, z],
        'Eg':  [x**2 - y**2, 2*z**2 - x**2 - y**2],
        'T2g': [x*y, y*z, x*z],
        'T2u': [x*(y**2-z**2), y*(z**2-x**2), z*(x**2-y**2)],
    }
    projectors = {}
    for name, vecs in bases.items():
        Q = np.column_stack(vecs).astype(float)
        Q, _ = np.linalg.qr(Q)
        projectors[name] = Q @ Q.T
    return projectors


def verify_projectors(proj):
    total = sum(proj[n] for n in IRREP_ORDER)
    err = np.max(np.abs(total - np.eye(12)))
    for n in IRREP_ORDER:
        P = proj[n]
        idem = np.max(np.abs(P @ P - P))
        assert idem < 1e-12, f"P_{n} not idempotent: {idem}"
    for i, n1 in enumerate(IRREP_ORDER):
        for n2 in IRREP_ORDER[i+1:]:
            ortho = np.max(np.abs(proj[n1] @ proj[n2]))
            assert ortho < 1e-12, f"P_{n1} P_{n2} not orthogonal: {ortho}"
    return err


# =====================================================================
# LATTICE CONSTRUCTION (from lattice_qed_mc.py)
# =====================================================================
def build_fcc_lattice(N):
    """Build FCC lattice with N^3 conventional cells."""
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    nn_dist = a / np.sqrt(2)
    box = N * a
    N_nodes = len(pos)

    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:12] for i in range(N_nodes)]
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

    # Triangular plaquettes
    plaq_set = set()
    plaquettes = []
    for i in range(N_nodes):
        for j in neighbours[i]:
            if j <= i:
                continue
            for k in (nb_sets[i] & nb_sets[j]):
                if k <= j:
                    continue
                tri = (i, j, k)
                if tri not in plaq_set:
                    plaq_set.add(tri)
                    plaquettes.append(tri)

    # Pre-compute plaquette link data
    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for idx_p in range(3):
            a_node = nodes[idx_p]
            b_node = nodes[(idx_p + 1) % 3]
            li = link_idx.get((a_node, b_node))
            if li is None:
                links = []
                break
            sign = 1.0 if a_node < b_node else -1.0
            links.append((li, sign))
        if len(links) == 3:
            plaq_links.append(links)
    N_plaq = len(plaq_links)

    # For each link: which plaquettes contain it
    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    # Pre-compute as arrays for fast access
    max_plaq_per_link = max(len(lp) for lp in link_plaquettes)
    lp_idx   = np.zeros((N_links, max_plaq_per_link), dtype=np.intp)
    lp_sign  = np.zeros((N_links, max_plaq_per_link))
    lp_count = np.array([len(lp) for lp in link_plaquettes], dtype=np.intp)
    for li, lp in enumerate(link_plaquettes):
        for j, (pi, s) in enumerate(lp):
            lp_idx[li, j] = pi
            lp_sign[li, j] = s

    # Pre-compute plaquette links as arrays (3 links per triangle)
    pl_links = np.zeros((N_plaq, 3), dtype=np.intp)
    pl_signs = np.zeros((N_plaq, 3))
    for pi, pl in enumerate(plaq_links):
        for j, (li, s) in enumerate(pl):
            pl_links[pi, j] = li
            pl_signs[pi, j] = s

    # Pre-compute node→link mapping (for O_h projection)
    # For each node i, find which neighbor corresponds to which NN_VEC direction
    node_link_idx  = np.zeros((N_nodes, 12), dtype=np.intp)
    node_link_sign = np.zeros((N_nodes, 12))
    node_mapped    = np.zeros((N_nodes, 12), dtype=bool)

    for i in range(N_nodes):
        for j in neighbours[i]:
            dx = pos[j] - pos[i]
            dx -= box * np.round(dx / box)
            for mu in range(12):
                if np.sum((dx - NN_VECS[mu])**2) < 0.01:
                    li = link_idx[(i, j)]
                    s = 1.0 if i < j else -1.0
                    node_link_idx[i, mu] = li
                    node_link_sign[i, mu] = s
                    node_mapped[i, mu] = True
                    break

    assert np.all(node_mapped), "Not all node-direction mappings found"

    log(f"  FCC N={N}: {N_nodes} nodes, {N_links} links, {N_plaq} plaquettes")
    log(f"  Max plaquettes per link: {max_plaq_per_link}")

    return {
        'N': N, 'pos': pos, 'box': box,
        'N_nodes': N_nodes, 'N_links': N_links, 'N_plaq': N_plaq,
        'neighbours': neighbours,
        'link_list': link_list, 'link_idx': link_idx,
        'plaq_links': plaq_links,
        'pl_links': pl_links, 'pl_signs': pl_signs,
        'lp_idx': lp_idx, 'lp_sign': lp_sign, 'lp_count': lp_count,
        'node_link_idx': node_link_idx, 'node_link_sign': node_link_sign,
    }


# =====================================================================
# PART 2: MONTE CARLO WITH INCREMENTAL FLUX UPDATES
# =====================================================================
def mc_sweep(theta, beta, fluxes, lat, rng, step_size):
    """Single Metropolis sweep with incremental flux updates."""
    N_links = lat['N_links']
    lp_idx   = lat['lp_idx']
    lp_sign  = lat['lp_sign']
    lp_count = lat['lp_count']
    n_accept = 0

    for li in range(N_links):
        n_p = lp_count[li]
        pis   = lp_idx[li, :n_p]
        signs = lp_sign[li, :n_p]

        # Staples = plaquette flux minus this link's contribution
        staples = fluxes[pis] - signs * theta[li]

        # Old action
        old_S = -beta * np.sum(np.cos(signs * theta[li] + staples))

        # Propose
        old_val = theta[li]
        new_val = old_val + rng.uniform(-step_size, step_size)
        new_val = (new_val + np.pi) % (2 * np.pi) - np.pi

        # New action
        new_S = -beta * np.sum(np.cos(signs * new_val + staples))

        dS = new_S - old_S
        if dS < 0 or rng.random() < np.exp(min(dS, 0) - dS):
            # Accept: update theta and fluxes
            theta[li] = new_val
            fluxes[pis] += signs * (new_val - old_val)
            n_accept += 1

    return n_accept


def compute_fluxes(theta, lat):
    """Compute all plaquette fluxes (vectorized)."""
    return np.sum(lat['pl_signs'] * theta[lat['pl_links']], axis=1)


# =====================================================================
# PART 2b: LINK FIELD AND MEASUREMENTS
# =====================================================================
def get_link_field(theta, lat):
    """Get 12-component link field at each node, ordered by NN_VECS."""
    return lat['node_link_sign'] * theta[lat['node_link_idx']]


def measure_propagator_k0(link_field, projectors):
    """Measure O_h-projected propagator at k=0."""
    # Mean link field over all nodes
    mean_lf = np.mean(link_field, axis=0)   # (12,)
    N_nodes = link_field.shape[0]

    # 12x12 correlator matrix at k=0
    G_matrix = N_nodes * np.outer(mean_lf, mean_lf)

    # Project
    result = {}
    for name in IRREP_ORDER:
        P = projectors[name]
        dim = IRREP_DIM[name]
        result[name] = float(np.trace(P @ G_matrix) / dim)
    return result, G_matrix


def measure_propagator_finite_k(link_field, pos, k_vec, projectors):
    """Measure O_h-projected propagator at finite k."""
    N_nodes = link_field.shape[0]

    # Fourier transform: theta_mu(k) = (1/N) sum_x theta_mu(x) exp(-ik.x)
    phases = np.exp(-1j * pos @ k_vec)   # (N_nodes,)
    theta_k = (link_field.T @ phases) / N_nodes   # (12,) complex

    # Correlator
    G_matrix = N_nodes * np.outer(theta_k, theta_k.conj()).real

    result = {}
    for name in IRREP_ORDER:
        P = projectors[name]
        dim = IRREP_DIM[name]
        result[name] = float(np.trace(P @ G_matrix) / dim)
    return result


# =====================================================================
# MAIN
# =====================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("DIRECT T1u MASS MEASUREMENT VIA MONTE CARLO")
    log("=" * 72)
    log(f"beta = 2/g^2 = {BETA_FCC:.4f}")
    log(f"g^2 = pi^2/108 = {G_SQ:.6f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Part 1: Projectors ───────────────────────────────────────
    log(f"\n{'='*72}")
    log("PART 1: O_h PROJECTION OPERATORS")
    log(f"{'='*72}")

    projectors = build_projectors()
    proj_err = verify_projectors(projectors)
    log(f"  Projectors verified: sum-to-identity error = {proj_err:.2e}")
    for name in IRREP_ORDER:
        log(f"    P_{name}: rank = {int(round(np.trace(projectors[name])))}")

    results = {'metadata': {
        'date': datetime.now().isoformat(),
        'description': 'Direct T1u mass measurement from MC on FCC',
        'beta': float(BETA_FCC), 'g_sq': float(G_SQ),
    }}

    # ── Part 2: Monte Carlo ──────────────────────────────────────
    log(f"\n{'='*72}")
    log("PART 2: MONTE CARLO AT beta = 21.89")
    log(f"{'='*72}")

    N_lat = 8
    N_therm = 500
    N_configs = 1000
    meas_spacing = 20
    N_meas_sweeps = N_configs * meas_spacing
    total_sweeps = N_therm + N_meas_sweeps

    log(f"  Lattice: FCC N={N_lat}")
    lat = build_fcc_lattice(N_lat)

    log(f"  Thermalization: {N_therm} sweeps")
    log(f"  Measurement: {N_configs} configs x {meas_spacing} sweeps = {N_meas_sweeps}")
    log(f"  Total sweeps: {total_sweeps}")

    # Initialize
    rng = np.random.RandomState(2024)
    theta = rng.uniform(-np.pi, np.pi, lat['N_links'])
    fluxes = compute_fluxes(theta, lat)
    step_size = 0.3

    # Accumulators for propagators
    G_k0_accum = {name: 0.0 for name in IRREP_ORDER}
    G_k0_sq_accum = {name: 0.0 for name in IRREP_ORDER}
    plaq_history = []

    # k-vectors for finite-k measurement
    # Use primitive reciprocal vectors
    A1 = np.array([0, 1, 1], dtype=np.float64) / 2.0
    A2 = np.array([1, 0, 1], dtype=np.float64) / 2.0
    A3 = np.array([1, 1, 0], dtype=np.float64) / 2.0
    vol = np.dot(A1, np.cross(A2, A3))
    B1 = 2 * np.pi * np.cross(A2, A3) / vol
    B2 = 2 * np.pi * np.cross(A3, A1) / vol
    B3 = 2 * np.pi * np.cross(A1, A2) / vol

    k_vectors = []
    k_labels  = []
    for n in [1, 2, 3, 4]:
        k_vectors.append(n * B1 / N_lat)
        k_labels.append(f"n={n} along b1")
    G_k_accum = [{name: 0.0 for name in IRREP_ORDER} for _ in k_vectors]

    config_count = 0
    t_mc = time.time()

    for sweep in range(total_sweeps):
        n_acc = mc_sweep(theta, BETA_FCC, fluxes, lat, rng, step_size)

        # Step size tuning during thermalization
        if sweep < N_therm and sweep > 0 and sweep % 100 == 0:
            acc_rate = n_acc / lat['N_links']
            if acc_rate > 0.55:
                step_size *= 1.1
            elif acc_rate < 0.35:
                step_size *= 0.9

        # Measurement
        if sweep >= N_therm and (sweep - N_therm) % meas_spacing == 0:
            # Plaquette average
            avg_plaq = float(np.mean(np.cos(fluxes)))
            plaq_history.append(avg_plaq)

            # Link field
            lf = get_link_field(theta, lat)

            # k=0 propagator
            g_k0, _ = measure_propagator_k0(lf, projectors)
            for name in IRREP_ORDER:
                G_k0_accum[name] += g_k0[name]
                G_k0_sq_accum[name] += g_k0[name]**2

            # Finite-k propagators
            for ik, kv in enumerate(k_vectors):
                g_k = measure_propagator_finite_k(lf, lat['pos'], kv, projectors)
                for name in IRREP_ORDER:
                    G_k_accum[ik][name] += g_k[name]

            config_count += 1

        # Progress
        if sweep % 2000 == 0:
            elapsed = time.time() - t_mc
            rate = elapsed / max(sweep, 1)
            eta = rate * (total_sweeps - sweep)
            phase = "THERM" if sweep < N_therm else f"MEAS ({config_count}/{N_configs})"
            log(f"    Sweep {sweep}/{total_sweeps} [{phase}] "
                f"step={step_size:.3f} ({elapsed:.0f}s, ETA {eta:.0f}s)")

    elapsed_mc = time.time() - t_mc
    log(f"  MC completed: {config_count} configs in {elapsed_mc:.0f}s "
        f"({elapsed_mc/config_count:.2f}s/config)")
    log(f"  <plaq> = {np.mean(plaq_history):.6f} +/- {np.std(plaq_history):.6f}")
    log(f"  Expected at beta={BETA_FCC:.2f}: <plaq> = 1 - 1/(2*beta*z) "
        f"~ {1 - 1/(2*BETA_FCC*4):.6f} (z=4 links/plaq)")

    # ── Part 3: Extract masses ───────────────────────────────────
    log(f"\n{'='*72}")
    log("PART 3-4: EXTRACT O_h-PROJECTED PROPAGATORS")
    log(f"{'='*72}")

    # Average over configs
    G_k0_mean = {name: G_k0_accum[name] / config_count for name in IRREP_ORDER}
    G_k0_err  = {name: np.sqrt((G_k0_sq_accum[name]/config_count - G_k0_mean[name]**2)
                                / max(config_count - 1, 1))
                 for name in IRREP_ORDER}

    G_k_mean = [{name: G_k_accum[ik][name] / config_count for name in IRREP_ORDER}
                for ik in range(len(k_vectors))]

    # Report k=0 propagators
    log(f"\n  G_Gamma(k=0) — gauge field propagator at zero momentum:")
    log(f"  {'Channel':>6s}  {'dim':>3s}  {'G(0)':>14s}  {'err':>12s}  {'1/G(0)':>14s}")
    log(f"  {'-'*6}  {'-'*3}  {'-'*14}  {'-'*12}  {'-'*14}")
    for name in IRREP_ORDER:
        g = G_k0_mean[name]
        e = G_k0_err[name]
        inv = 1.0/g if abs(g) > 1e-30 else 0
        log(f"  {name:>6s}  {IRREP_DIM[name]:>3d}  {g:>14.6f}  {e:>12.6f}  {inv:>14.6f}")

    # Report finite-k propagators
    log(f"\n  G_Gamma(k) along b1 direction:")
    log(f"  {'k':>12s}  {'A1g':>10s}  {'T1u':>10s}  {'Eg':>10s}  {'T2g':>10s}  {'T2u':>10s}")
    log(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    # k=0 first
    log(f"  {'k=0':>12s}  " + "  ".join(f"{G_k0_mean[n]:>10.4f}" for n in IRREP_ORDER))
    for ik, kl in enumerate(k_labels):
        gk = G_k_mean[ik]
        log(f"  {kl:>12s}  " + "  ".join(f"{gk[n]:>10.6f}" for n in IRREP_ORDER))

    # ── Part 5: Mass ratios ──────────────────────────────────────
    log(f"\n{'='*72}")
    log("PART 5: T1u/T2u RATIO AND MASS STRUCTURE")
    log(f"{'='*72}")

    # At k=0, G ~ 1/m^2 for massive modes, G ~ N_nodes/beta for massless
    # Massless threshold: G ~ N_nodes / beta ~ 2048/21.89 ~ 93.6
    massless_threshold = lat['N_nodes'] / (2 * BETA_FCC)

    log(f"\n  Massless threshold: G(0) > {massless_threshold:.1f}")
    log(f"  (modes with G(0) >> threshold are effectively massless on this lattice)")

    for name in IRREP_ORDER:
        g = G_k0_mean[name]
        status = "massless" if g > massless_threshold * 0.5 else "MASSIVE"
        log(f"    {name}: G(0) = {g:.4f}  -> {status}")

    # Mass-squared from 1/G(0)
    log(f"\n  Mass^2 from 1/G(0):")
    m2_vals = {}
    for name in IRREP_ORDER:
        g = G_k0_mean[name]
        m2 = 1.0 / g if g > 1e-10 else 0
        m2_vals[name] = m2
        log(f"    m^2({name}) = {m2:.6f}")

    # T1u / T2u ratio
    if abs(m2_vals['T2u']) > 1e-10:
        ratio_T1u_T2u = m2_vals['T1u'] / m2_vals['T2u']
    else:
        ratio_T1u_T2u = 0

    log(f"\n  m^2(T1u) / m^2(T2u) = {ratio_T1u_T2u:.4f}  (one-loop prediction: 4.0)")

    # Gerade vs ungerade
    gerade_m2 = [m2_vals[n] for n in ['A1g', 'Eg', 'T2g']]
    ungerade_m2 = [m2_vals[n] for n in ['T1u', 'T2u']]
    log(f"\n  Gerade channels (A1g, Eg, T2g) m^2: "
        f"{gerade_m2[0]:.6f}, {gerade_m2[1]:.6f}, {gerade_m2[2]:.6f}")
    log(f"  Ungerade channels (T1u, T2u) m^2: "
        f"{ungerade_m2[0]:.6f}, {ungerade_m2[1]:.6f}")

    gerade_heavier = all(g > u for g in gerade_m2 for u in ungerade_m2)
    gerade_lighter = all(g < u for g in gerade_m2 for u in ungerade_m2)
    log(f"  Gerade lighter than ungerade: {gerade_lighter}")
    log(f"  (Expected: YES — gerade channels have zero bubble self-energy)")

    # Effective mass from k-dependence
    log(f"\n  Effective mass from dispersion G(k) at n=1:")
    if len(G_k_mean) > 0:
        for name in IRREP_ORDER:
            g0 = G_k0_mean[name]
            g1 = G_k_mean[0][name]
            if g1 > 1e-30 and g0 > 1e-30:
                # G(k) = 1/(m^2 + omega^2(k)), G(0) = 1/m^2
                # m^2 = 1/G(0)
                # omega^2(k1) = 1/G(k1) - 1/G(0)
                omega2 = 1.0/g1 - 1.0/g0
                log(f"    {name}: omega^2(k1) = {omega2:.6f}  "
                    f"G(0)/G(k1) = {g0/g1:.4f}")

    # ── Part 6: Summary ─────────────────────────────────────────
    log(f"\n{'='*72}")
    log("PART 6: SUMMARY")
    log(f"{'='*72}")

    log(f"\n  | {'Channel':>7s} | {'G(k=0)':>12s} | {'m^2 (lat)':>12s} | "
        f"{'Massless?':>10s} | {'Status':>20s} |")
    log(f"  | {'-'*7} | {'-'*12} | {'-'*12} | {'-'*10} | {'-'*20} |")
    for name in IRREP_ORDER:
        g = G_k0_mean[name]
        m2 = m2_vals[name]
        massless = "YES" if g > massless_threshold * 0.5 else "no"
        if name in ('A1g', 'Eg', 'T2g'):
            expected = "gerade (light)"
        elif name == 'T1u':
            expected = "ungerade (heaviest)"
        else:
            expected = "ungerade"
        log(f"  | {name:>7s} | {g:>12.4f} | {m2:>12.6f} | "
            f"{massless:>10s} | {expected:>20s} |")

    log(f"\n  T1u/T2u mass ratio from MC = {ratio_T1u_T2u:.4f} "
        f"vs one-loop prediction = 4.0")

    gerade_massless = all(G_k0_mean[n] > massless_threshold * 0.3
                          for n in ['A1g', 'Eg', 'T2g'])
    log(f"  Gerade channels massless: {'YES' if gerade_massless else 'NO'}")

    # Save results
    results['mc_params'] = {
        'N_lat': N_lat, 'N_nodes': lat['N_nodes'],
        'N_links': lat['N_links'], 'N_plaq': lat['N_plaq'],
        'N_therm': N_therm, 'N_configs': config_count,
        'meas_spacing': meas_spacing,
        'step_size': float(step_size),
        'avg_plaq': float(np.mean(plaq_history)),
        'elapsed_s': elapsed_mc,
    }
    results['G_k0'] = {name: {
        'mean': float(G_k0_mean[name]),
        'err': float(G_k0_err[name]),
        'm_sq': float(m2_vals[name]),
    } for name in IRREP_ORDER}
    results['G_k_finite'] = [{
        'label': k_labels[ik],
        'values': {name: float(G_k_mean[ik][name]) for name in IRREP_ORDER}
    } for ik in range(len(k_vectors))]
    results['mass_ratios'] = {
        'T1u_over_T2u': float(ratio_T1u_T2u),
        'one_loop_prediction': 4.0,
        'gerade_massless': gerade_massless,
    }

    outpath = os.path.join(RESULTS_DIR, 'direct_t1u_mass_measurement.json')
    with open(outpath, 'w') as f:
        json.dump(results, f, indent=2)
    log(f"\n  Saved: {outpath}")

    elapsed_total = time.time() - t_global
    log(f"\n{'='*72}")
    log(f"TOTAL WALL TIME: {elapsed_total:.0f}s ({elapsed_total/60:.1f} min)")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
