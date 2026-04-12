#!/usr/bin/env python3
"""
Monopole-instanton action on FCC lattice (exact numerical computation).

Constructs an explicit Dirac monopole on the FCC lattice, relaxes it to
the minimum-action configuration via cooling, and measures the monopole
action S_0.  If S_0 yields alpha_s = 1.602, the electron mass is derived
from FCC geometry with no free parameters.

Physics:
  - Compact U(1) with Wilson action S = beta * sum_P (1 - cos(F_P))
  - Monopole = topological defect where sum of fluxes around a 3-cell = 2pi
  - Cooling = iterative local minimisation holding topology fixed
  - S_monopole = S_config - S_vacuum = action cost of one monopole
"""

import numpy as np
from scipy.spatial import cKDTree
import json
import time
import os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ = np.pi**2 / 108
BETA_FCC = 2.0 / G_SQ           # 21.885
BETA_CUBIC = 6.70               # matched plaquette coupling for cubic
TWO_PI_OVER_GSQ = 2 * np.pi / G_SQ
ALPHA_S_ELECTRON = 1.602017     # from mass_derivation.json
M_PLANCK_GEV = 1.221e19
M_ELECTRON_MEV = 0.511


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# LATTICE CONSTRUCTION  (from lattice_qed_mc.py)
# ===================================================================
def _find_node(pos, target, box):
    dx = pos - target
    dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1)
    idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1


def build_gauge_lattice(lattice_type, N):
    """Build lattice with links and plaquettes."""
    if lattice_type == 'FCC':
        a = 1.0
        basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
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
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:max_coord]
                  for i in range(N_nodes)]
    nb_sets = [set(nb) for nb in neighbours]

    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx
    N_links = len(link_list)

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
                        plaq_set.add(tri); plaquettes.append(tri)
        plaq_size = 3
    else:
        plaquettes = []
        for i in range(N_nodes):
            for d1 in range(3):
                for d2 in range(d1+1, 3):
                    tj = pos[i].copy(); tj[d1] = (tj[d1]+1) % box
                    tk = tj.copy();     tk[d2] = (tk[d2]+1) % box
                    tl = pos[i].copy(); tl[d2] = (tl[d2]+1) % box
                    j = _find_node(pos, tj, box)
                    k = _find_node(pos, tk, box)
                    l = _find_node(pos, tl, box)
                    if j >= 0 and k >= 0 and l >= 0:
                        plaquettes.append((i, j, k, l))
        plaq_size = 4

    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for idx_p in range(len(nodes)):
            a_n = nodes[idx_p]; b_n = nodes[(idx_p+1) % len(nodes)]
            li = link_idx.get((a_n, b_n))
            if li is None: links = []; break
            sign = 1.0 if a_n < b_n else -1.0
            links.append((li, sign))
        if len(links) == plaq_size:
            plaq_links.append(links)

    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': neighbours, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaq_links': plaq_links, 'plaq_size': plaq_size,
        'N_plaq': len(plaq_links), 'link_plaquettes': link_plaquettes,
        'lattice_type': lattice_type,
    }


# ===================================================================
# PLAQUETTE FLUX & ACTION
# ===================================================================
def compute_flux(theta, plaq_links_entry):
    flux = 0.0
    for li, sign in plaq_links_entry:
        flux += sign * theta[li]
    return flux


def compute_action(theta, plaq_links, beta):
    S = 0.0
    for pl in plaq_links:
        F = compute_flux(theta, pl)
        S += beta * (1.0 - np.cos(F))
    return S


def compute_topological_charge(theta, plaq_links, lat):
    """Compute total topological charge (number of monopoles).
    For each 3-cell (tetrahedron on FCC, cube on cubic), sum the
    compact fluxes.  Deviation from 0 mod 2pi = monopole charge.
    """
    total_charge = 0.0
    for pl in plaq_links:
        F_raw = compute_flux(theta, pl)
        F_compact = F_raw - 2*np.pi * round(F_raw / (2*np.pi))
        total_charge += (F_raw - F_compact)
    return total_charge / (2 * np.pi)


# ===================================================================
# MONOPOLE CONSTRUCTION VIA DIRAC STRING ON TETRAHEDRON
# ===================================================================
def find_tetrahedron(lat, centre_idx):
    """Find 4 mutually-NN nodes forming a tetrahedron near centre_idx."""
    nbs = lat['neighbours']
    nb_sets = [set(n) for n in nbs]
    ci = centre_idx

    for a in nbs[ci]:
        for b in nbs[ci]:
            if b <= a:
                continue
            if b not in nb_sets[a]:
                continue
            for c in nbs[ci]:
                if c <= b:
                    continue
                if c not in nb_sets[a] or c not in nb_sets[b]:
                    continue
                return sorted([ci, a, b, c])
    return None


def find_tet_face_plaquettes(lat, tet_nodes):
    """Find the plaquette indices for the 4 faces of a tetrahedron."""
    link_idx = lat['link_idx']
    plaq_links = lat['plaq_links']

    faces = []
    for skip in range(4):
        face_nodes = sorted([tet_nodes[j] for j in range(4) if j != skip])
        # Edges of this face
        edges = set()
        for a in range(3):
            for b in range(a+1, 3):
                li = link_idx.get((face_nodes[a], face_nodes[b]))
                if li is None:
                    li = link_idx.get((face_nodes[b], face_nodes[a]))
                if li is not None:
                    edges.add(li)

        # Find matching plaquette
        found = -1
        for pi, pl in enumerate(plaq_links):
            pl_edges = set(li for li, _ in pl)
            if pl_edges == edges:
                found = pi
                break
        faces.append(found)
    return faces


def construct_monopole(lat, centre_idx, delta=0.1):
    """Place a unit monopole inside a tetrahedron near centre_idx.

    Method: set link angles on ONE triangular face so raw flux = pi + delta.
    This creates compact flux wrapping: one plaquette has n=1 topological charge.
    All other plaquettes remain in the trivial sector.
    """
    tet = find_tetrahedron(lat, centre_idx)
    if tet is None:
        return None, None, None

    face_pis = find_tet_face_plaquettes(lat, tet)
    if face_pis[0] < 0:
        return None, None, None

    theta = np.zeros(lat['N_links'])

    # Use the first face as the Dirac string puncture
    target_pi = face_pis[0]
    pl = lat['plaq_links'][target_pi]
    target_flux = np.pi + delta

    for li, sign in pl:
        theta[li] = sign * target_flux / len(pl)

    return theta, tet, face_pis


# ===================================================================
# COOLING (LOCAL ACTION MINIMISATION)
# ===================================================================
def cooling_sweep(theta, plaq_links, link_plaquettes, beta, frozen=None):
    """One cooling sweep: update each link to minimise local action.

    For U(1), the optimal link angle is theta_l = arg(staple)
    where staple = sum_P exp(-i * s_l * Omega_P)
    and Omega_P is the flux of P excluding link l.
    Links in `frozen` set are skipped (topology preservation).
    """
    if frozen is None:
        frozen = set()
    N_links = len(theta)
    for li in range(N_links):
        if li in frozen:
            continue
        if not link_plaquettes[li]:
            continue

        # Compute staple
        sr = 0.0
        si = 0.0
        for pi, sign_l in link_plaquettes[li]:
            omega = 0.0
            for lj, sj in plaq_links[pi]:
                if lj != li:
                    omega += sj * theta[lj]
            sr += np.cos(sign_l * omega)
            si -= np.sin(sign_l * omega)

        theta[li] = np.arctan2(si, sr)


def cool_and_measure(theta, lat, beta, frozen_links=None,
                     max_sweeps=5000, tol=1e-12):
    """Cool configuration to minimum action.
    Links in frozen_links are held fixed to preserve topology.
    """
    plaq_links = lat['plaq_links']
    link_plaquettes = lat['link_plaquettes']
    frozen = set(frozen_links) if frozen_links else set()

    S_prev = compute_action(theta, plaq_links, beta)
    Q_init = compute_topological_charge(theta, plaq_links, lat)

    history = [{'sweep': 0, 'S': float(S_prev), 'Q': float(Q_init)}]

    for sweep in range(1, max_sweeps + 1):
        cooling_sweep(theta, plaq_links, link_plaquettes, beta, frozen)
        S = compute_action(theta, plaq_links, beta)
        Q = compute_topological_charge(theta, plaq_links, lat)

        if sweep <= 10 or sweep % 200 == 0 or sweep == max_sweeps:
            history.append({'sweep': sweep, 'S': float(S), 'Q': float(Q)})

        if abs(Q - Q_init) > 0.5:
            log(f"    WARNING: topology changed at sweep {sweep}! "
                f"Q={Q:.2f} vs Q_init={Q_init:.2f}")
            break

        if abs(S - S_prev) < tol * abs(S_prev + 1e-30):
            history.append({'sweep': sweep, 'S': float(S), 'Q': float(Q)})
            break
        S_prev = S

    return float(S), history


# ===================================================================
# MONOPOLE MEASUREMENT ON ONE LATTICE
# ===================================================================
def construct_cubic_monopole(lat, centre_idx, delta=0.1):
    """Place a monopole on cubic lattice via Dirac string.

    On cubic: one square plaquette with raw flux > pi creates a monopole
    in the cube containing that plaquette.
    """
    nbs = lat['neighbours']
    link_idx = lat['link_idx']
    plaq_links = lat['plaq_links']

    theta = np.zeros(lat['N_links'])

    # Find a plaquette touching the centre node
    for pi, pl in enumerate(plaq_links):
        nodes = set()
        for li, _ in pl:
            a, b = lat['link_list'][li]
            nodes.add(a); nodes.add(b)
        if centre_idx in nodes:
            target_flux = np.pi + delta
            for li, sign in pl:
                theta[li] = sign * target_flux / len(pl)
            break

    return theta


def measure_monopole_action(lattice_type, N, beta):
    """Full monopole action measurement on one lattice."""
    t0 = time.time()

    lat = build_gauge_lattice(lattice_type, N)
    log(f"    Built: {lat['N_nodes']} nodes, {lat['N_links']} links, "
        f"{lat['N_plaq']} plaq (size {lat['plaq_size']})")

    # Choose centre node near middle of lattice
    centre_pos = np.array([lat['box']/2]*3)
    dists = np.sqrt(np.sum((lat['pos'] - centre_pos)**2, axis=1))
    centre_idx = int(np.argmin(dists))
    centre = lat['pos'][centre_idx]
    log(f"    Centre: node {centre_idx} at {centre}")

    # Construct monopole via tetrahedron (FCC) or plaquette (cubic)
    if lattice_type == 'FCC':
        theta, tet, face_pis = construct_monopole(lat, centre_idx, delta=0.1)
        if theta is None:
            log(f"    ERROR: Could not find tetrahedron!")
            return {'error': 'no tetrahedron', 'N': N}
        log(f"    Tetrahedron: {tet}")
        log(f"    Face plaquettes: {face_pis}")
    else:
        theta = construct_cubic_monopole(lat, centre_idx, delta=0.1)

    S_init = compute_action(theta, lat['plaq_links'], beta)
    Q_init = compute_topological_charge(theta, lat['plaq_links'], lat)
    log(f"    Pre-cool: S = {S_init:.6f}, Q = {Q_init:.4f}")

    if abs(Q_init) < 0.5:
        log(f"    WARNING: Q ~ 0 -- monopole not created properly!")

    # Identify the core links to freeze (the 3 links of the Dirac string face)
    frozen_links = []
    if lattice_type == 'FCC' and face_pis[0] >= 0:
        for li, _ in lat['plaq_links'][face_pis[0]]:
            frozen_links.append(li)
    elif lattice_type == 'Cubic':
        # Find the plaquette that carries the string (has |flux| > pi)
        for pi, pl in enumerate(lat['plaq_links']):
            F = compute_flux(theta, pl)
            if abs(F) > np.pi:
                for li, _ in pl:
                    frozen_links.append(li)
                break

    log(f"    Frozen links: {len(frozen_links)} (core)")

    # Cool to minimum action
    log(f"    Cooling ...")
    S_cooled, history = cool_and_measure(
        theta, lat, beta, frozen_links=frozen_links)
    Q_final = compute_topological_charge(theta, lat['plaq_links'], lat)

    elapsed = time.time() - t0
    log(f"    Cooled:  S = {S_cooled:.6f}, Q = {Q_final:.4f}  "
        f"({len(history)} entries, {elapsed:.1f}s)")

    return {
        'lattice_type': lattice_type,
        'N': N,
        'beta': float(beta),
        'N_nodes': lat['N_nodes'],
        'N_links': lat['N_links'],
        'N_plaq': lat['N_plaq'],
        'S_initial': float(S_init),
        'Q_initial': float(Q_init),
        'S_cooled': float(S_cooled),
        'Q_final': float(Q_final),
        'elapsed_s': elapsed,
        'history_abridged': history[::max(1, len(history)//20)],
    }


# ===================================================================
# ALPHA_S FINE SCAN + CLEAN EXPRESSION CHECK
# ===================================================================
def compute_T1u_mass_mev(alpha_s, R_T1u=1.0646):
    """Compute T1u mass for given alpha_s using Polyakov formula."""
    S0 = alpha_s * TWO_PI_OVER_GSQ
    prefactor = (8.0/np.pi**2) * (2*np.pi*BETA_FCC)**(3.0/4.0)
    m_planck = prefactor * np.exp(-S0 / 2.0) * R_T1u
    return m_planck * M_PLANCK_GEV * 1000.0


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  MONOPOLE-INSTANTON ACTION ON FCC LATTICE")
    log("=" * 72)
    log(f"  g^2 = pi^2/108 = {G_SQ:.8f}")
    log(f"  beta_FCC = {BETA_FCC:.4f}")
    log(f"  2*pi/g^2 = {TWO_PI_OVER_GSQ:.4f}")
    log(f"  alpha_s needed for electron = {ALPHA_S_ELECTRON:.6f}")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # PARTS 1-2: CONSTRUCT AND MEASURE MONOPOLE ON FCC
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PARTS 1-2: MONOPOLE ACTION ON FCC")
    log(f"{'='*72}")

    fcc_results = {}
    for N in [8, 10, 12]:
        log(f"\n  FCC N={N} ({4*N**3} nodes):")
        result = measure_monopole_action('FCC', N, BETA_FCC)
        fcc_results[N] = result

    # ==================================================================
    # PART 4: CUBIC COMPARISON
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 4: MONOPOLE ACTION ON CUBIC")
    log(f"{'='*72}")

    log(f"\n  Cubic N=14 ({14**3} nodes), beta={BETA_CUBIC}:")
    cubic_result = measure_monopole_action('Cubic', 14, BETA_CUBIC)

    # ==================================================================
    # PART 3 & 5: EXTRACT ALPHA_S AND CROSS-CHECKS
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PARTS 3 & 5: ANALYSIS")
    log(f"{'='*72}")

    # Use the largest FCC lattice for the best estimate
    best_N = max(fcc_results.keys())
    best = fcc_results[best_N]
    S0_measured = best['S_cooled']
    Q_measured = best['Q_final']

    alpha_s_measured = S0_measured * G_SQ / (2 * np.pi)

    # Coulomb estimate from Watson integral
    I1_FCC = 0.11170   # from mass_derivation
    S0_coulomb = 4 * np.pi**2 * I1_FCC / G_SQ
    S0_coulomb_alt = 2 * np.pi * I1_FCC * TWO_PI_OVER_GSQ  # same thing
    core_energy = S0_measured - S0_coulomb

    log(f"\n  Best FCC estimate (N={best_N}):")
    log(f"    S_0 (measured/cooled) = {S0_measured:.6f}")
    log(f"    Q (topological charge) = {Q_measured:.4f}")
    log(f"    alpha_s = S_0 * g^2/(2pi) = {alpha_s_measured:.6f}")
    log(f"\n  Coulomb estimate:")
    log(f"    S_0 (Coulomb) = 4*pi^2*I1/g^2 = {S0_coulomb:.6f}")
    log(f"    alpha_s (Coulomb) = {S0_coulomb * G_SQ / (2*np.pi):.6f}")
    log(f"\n  Core energy:")
    log(f"    Delta S = S_measured - S_Coulomb = {core_energy:.6f}")
    log(f"    Delta alpha_s = {core_energy * G_SQ / (2*np.pi):.6f}")

    # Physical mass from measured S0
    m_T1u_mev = compute_T1u_mass_mev(alpha_s_measured)
    log(f"\n  Physical mass from measured S_0:")
    log(f"    T1u mass = {m_T1u_mev:.4e} MeV")
    log(f"    Electron mass = {M_ELECTRON_MEV} MeV")
    if m_T1u_mev > 0:
        log(f"    Ratio = {m_T1u_mev / M_ELECTRON_MEV:.4e}")

    # Finite-size check
    log(f"\n  Finite-size check:")
    log(f"  {'N':>4s}  {'S_0':>12s}  {'Q':>8s}  {'alpha_s':>10s}")
    log(f"  {'-'*4}  {'-'*12}  {'-'*8}  {'-'*10}")
    for N in sorted(fcc_results.keys()):
        r = fcc_results[N]
        a_s = r['S_cooled'] * G_SQ / (2*np.pi)
        log(f"  {N:>4d}  {r['S_cooled']:>12.6f}  {r['Q_final']:>8.4f}  {a_s:>10.6f}")

    # Cubic comparison
    log(f"\n  Cubic comparison:")
    S0_cubic = cubic_result['S_cooled']
    alpha_s_cubic = S0_cubic * G_SQ / (2*np.pi)
    log(f"    S_0 (cubic, measured) = {S0_cubic:.6f}")
    log(f"    alpha_s (cubic) = {alpha_s_cubic:.6f}")
    log(f"    Ratio S0_FCC/S0_cubic = {S0_measured/S0_cubic:.6f}"
        if S0_cubic > 0 else "")

    # ==================================================================
    # PART 6: DECOMPOSITION TABLE
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 6: ACTION DECOMPOSITION")
    log(f"{'='*72}")

    log(f"\n  {'Component':>25s} | {'Value':>12s} | {'Method':>30s}")
    log(f"  {'-'*25} | {'-'*12} | {'-'*30}")
    log(f"  {'Coulomb self-energy':>25s} | {S0_coulomb:>12.4f} | "
        f"{'4*pi^2 * I1 / g^2':>30s}")
    log(f"  {'Core energy':>25s} | {core_energy:>12.4f} | "
        f"{'Relaxed - Coulomb':>30s}")
    log(f"  {'Total S_0 (measured)':>25s} | {S0_measured:>12.4f} | "
        f"{'Cooled monopole action':>30s}")
    log(f"  {'alpha_s (measured)':>25s} | {alpha_s_measured:>12.6f} | "
        f"{'S_0 * g^2 / (2*pi)':>30s}")
    log(f"  {'alpha_s (electron)':>25s} | {ALPHA_S_ELECTRON:>12.6f} | "
        f"{'From mass_derivation.json':>30s}")
    match_pct = abs(alpha_s_measured - ALPHA_S_ELECTRON) / ALPHA_S_ELECTRON * 100
    log(f"  {'Match?':>25s} | {match_pct:>11.2f}% | "
        f"{'|measured - needed| / needed':>30s}")

    # ==================================================================
    # PART 7: GOLDEN RATIO AND CLEAN EXPRESSIONS
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 7: CLEAN EXPRESSION CHECK")
    log(f"{'='*72}")

    # Fine scan alpha_s = 1.55 to 1.65
    log(f"\n  Fine scan alpha_s = 1.55 to 1.65:")
    log(f"  {'alpha_s':>10s}  {'S_0':>10s}  {'T1u (MeV)':>12s}  {'Notes':>20s}")
    log(f"  {'-'*10}  {'-'*10}  {'-'*12}  {'-'*20}")

    candidates = {
        'phi = (1+sqrt(5))/2':    (1+np.sqrt(5))/2,
        '8/5':                    8.0/5.0,
        'ln(5)':                  np.log(5),
        'sqrt(8/pi)':             np.sqrt(8.0/np.pi),
        '48/pi^3':                48.0/np.pi**3,
        'pi/2':                   np.pi/2,
        'sqrt(e)':                np.sqrt(np.e),
    }

    for a_s in np.arange(1.550, 1.651, 0.001):
        S0 = a_s * TWO_PI_OVER_GSQ
        m = compute_T1u_mass_mev(a_s)
        notes = ""
        for name, val in candidates.items():
            if abs(a_s - val) < 0.001:
                notes = f"<-- {name} = {val:.4f}"
        if abs(m - M_ELECTRON_MEV) < 0.05:
            notes += " *** ELECTRON"
        log(f"  {a_s:>10.4f}  {S0:>10.2f}  {m:>12.6f}  {notes}")

    # Check ratio alpha_s_needed / C_FCC
    C_FCC = 2 * np.pi * I1_FCC
    ratio_needed = ALPHA_S_ELECTRON / C_FCC
    log(f"\n  Ratio alpha_s(electron) / C_FCC = {ALPHA_S_ELECTRON:.6f} / {C_FCC:.6f}"
        f" = {ratio_needed:.6f}")

    ratio_candidates = {
        '2*pi/e':         2*np.pi/np.e,
        'sqrt(pi+2)':     np.sqrt(np.pi + 2),
        'sqrt(2)*phi':    np.sqrt(2) * (1+np.sqrt(5))/2,
        '3*sqrt(2/pi)':   3*np.sqrt(2/np.pi),
        '12/P * sqrt(2)': 12.0/8.0 * np.sqrt(2),   # 12/P_action * sqrt(2)
        'pi * sqrt(pi/6)':np.pi * np.sqrt(np.pi/6),
        'e^(pi/4)':       np.exp(np.pi/4),
        'phi + 1/phi':    (1+np.sqrt(5))/2 + 2/(1+np.sqrt(5)),
    }

    log(f"\n  Matches for ratio {ratio_needed:.6f}:")
    log(f"  {'Expression':>25s}  {'Value':>10s}  {'Diff %':>8s}")
    log(f"  {'-'*25}  {'-'*10}  {'-'*8}")
    for name, val in sorted(ratio_candidates.items(), key=lambda x: abs(x[1]-ratio_needed)):
        pct = abs(val - ratio_needed) / ratio_needed * 100
        marker = " <-- MATCH" if pct < 2.0 else ""
        log(f"  {name:>25s}  {val:>10.6f}  {pct:>7.2f}%{marker}")

    # Also check: does the MEASURED alpha_s match any clean expression?
    log(f"\n  Does measured alpha_s = {alpha_s_measured:.6f} match any expression?")
    log(f"  {'Expression':>25s}  {'Value':>10s}  {'Diff %':>8s}")
    log(f"  {'-'*25}  {'-'*10}  {'-'*8}")
    all_candidates = {**candidates, **{
        '2*C_FCC':       2*C_FCC,
        '3*C_FCC':       3*C_FCC,
        'pi*C_FCC':      np.pi*C_FCC,
        'e*C_FCC':       np.e*C_FCC,
        'sqrt(2)*C_FCC': np.sqrt(2)*C_FCC,
        '4*I1':          4*I1_FCC,
        '12*I1':         12*I1_FCC,
        '2*pi*I1':       2*np.pi*I1_FCC,
        '4*pi*I1':       4*np.pi*I1_FCC,
    }}
    for name, val in sorted(all_candidates.items(),
                            key=lambda x: abs(x[1]-alpha_s_measured) if alpha_s_measured > 0 else 1e30):
        pct = abs(val - alpha_s_measured) / max(alpha_s_measured, 1e-30) * 100
        marker = " <-- MATCH" if pct < 2.0 else ""
        log(f"  {name:>25s}  {val:>10.6f}  {pct:>7.2f}%{marker}")
        if pct > 50:
            break  # stop listing after poor matches

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================
    elapsed = time.time() - t_global
    log(f"\n{'='*72}")
    log("  FINAL SUMMARY")
    log(f"{'='*72}")
    log(f"  Monopole action S_0 = {S0_measured:.4f}  (FCC N={best_N})")
    log(f"  alpha_s = {alpha_s_measured:.6f}")
    log(f"  alpha_s(electron) = {ALPHA_S_ELECTRON:.6f}")
    log(f"  Discrepancy = {match_pct:.2f}%")
    log(f"  T1u mass at measured alpha_s = {m_T1u_mev:.4e} MeV")
    log(f"  Electron mass = {M_ELECTRON_MEV} MeV")
    log(f"  Total wall time: {elapsed:.1f}s")
    log(f"{'='*72}")

    # ==================================================================
    # SAVE
    # ==================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Monopole-instanton action on FCC (exact numerical)',
            'g_sq': float(G_SQ), 'beta_fcc': float(BETA_FCC),
            'two_pi_over_gsq': float(TWO_PI_OVER_GSQ),
        },
        'fcc_results': {str(N): r for N, r in fcc_results.items()},
        'cubic_result': cubic_result,
        'analysis': {
            'S0_measured': float(S0_measured),
            'Q_measured': float(Q_measured),
            'alpha_s_measured': float(alpha_s_measured),
            'S0_coulomb': float(S0_coulomb),
            'core_energy': float(core_energy),
            'alpha_s_electron': float(ALPHA_S_ELECTRON),
            'match_pct': float(match_pct),
            'm_T1u_mev': float(m_T1u_mev),
        },
    }

    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            v = float(obj); return None if np.isnan(v) else v
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    outpath = os.path.join(RESULTS_DIR, 'monopole_action_fcc.json')
    with open(outpath, 'w') as f:
        json.dump(jsonify(output), f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
