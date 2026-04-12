#!/usr/bin/env python3
"""
O_h Excitation Spectrum on FCC Lattice
========================================
Compute the energy of self-trapped excitations in each O_h symmetry channel.

The O_h symmetry group decomposes the 12 FCC nearest-neighbour links into
5 irreducible representations:
    A1g (dim 1, C2=0)  —  s-wave singlet
    Eg  (dim 2, C2=6)  —  d-wave doublet
    T1u (dim 3, C2=2)  —  p-wave triplet
    T2g (dim 3, C2=6)  —  d-wave triplet
    T2u (dim 3, C2=6)  —  f-wave triplet

Each irrep hosts excitations with distinct angular structure and trapping
threshold, corresponding to different particle masses.

Field equation:  d²φ/dt² = L·φ + λ·φ³   where λ = -π²
(discrete nonlinear Klein–Gordon on the FCC graph, Verlet integration)
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json
import time
import os
import itertools
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ===================================================================
# CONSTANTS
# ===================================================================
LAMBDA    = -np.pi**2      # nonlinear coupling (phi^3)
MU        = 0.007          # stabilising phi^5 coupling (scaled from critical_amplitude.py)
DAMPING   = 5e-6           # small radiative damping (same as critical_amplitude.py)
M_PLANCK  = 2.176e-8       # kg
M_ELECTRON = 9.109e-31     # kg
M_MUON    = 1.884e-28      # kg
M_PROTON  = 1.673e-27      # kg

DT        = 0.01           # timestep
T_TOTAL   = 500.0          # total evolution time
N_STEPS   = int(T_TOTAL / DT)   # 50 000
SIGMA     = 2.0            # Gaussian width (lattice spacings)
AMPLITUDES = [0.5, 0.7, 0.9, 1.0, 1.2, 1.5]

MEASURE_INTERVAL = 500     # measure every 500 steps → 100 data points

IRREP_INFO = {
    'A1g': {'dim': 1, 'C2': 0, 'ell': 0, 'label': 's-wave singlet'},
    'T1u': {'dim': 3, 'C2': 2, 'ell': 1, 'label': 'p-wave triplet'},
    'Eg':  {'dim': 2, 'C2': 6, 'ell': 2, 'label': 'd-wave doublet'},
    'T2g': {'dim': 3, 'C2': 6, 'ell': 2, 'label': 'd-wave triplet'},
    'T2u': {'dim': 3, 'C2': 6, 'ell': 3, 'label': 'f-wave triplet'},
}
IRREP_ORDER = ['A1g', 'T1u', 'Eg', 'T2g', 'T2u']

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# FCC LATTICE CONSTRUCTION
# ===================================================================
def build_fcc(N):
    """Build FCC lattice with periodic boundaries.  Returns (L_sparse, pos, N_nodes, box, neighbours)."""
    a = 1.0
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]], dtype=float) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([origins + b for b in basis])
    N_nodes = len(pos)
    box = float(N) * a

    tree = cKDTree(pos, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:12] for i in range(N_nodes)]

    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0

    return csr_matrix(L), pos, N_nodes, box, neighbours


# ===================================================================
# O_h GROUP — 48 SIGNED PERMUTATION MATRICES
# ===================================================================
def build_Oh_elements():
    """Generate all 48 elements of O_h as 3×3 matrices."""
    elements = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, perm[i]] = signs[i]
            elements.append(M)
    return elements


def classify_Oh_element(M):
    """Return the conjugacy class index (0–9) for a 3×3 O_h element.

    Class ordering:
        0: E        (1)    1: 8C3      (8)    2: 3C2     (3)
        3: 6C2'     (6)    4: 6C4      (6)    5: i       (1)
        6: 8S6      (8)    7: 3sigma_h (3)    8: 6sigma_d(6)
        9: 6S4      (6)
    """
    tr  = round(np.trace(M))
    det = 1 if np.linalg.det(M) > 0 else -1

    if tr == 3  and det ==  1: return 0   # E
    if tr == 0  and det ==  1: return 1   # 8C3
    if tr == 1  and det ==  1: return 4   # 6C4
    if tr == -3 and det == -1: return 5   # i
    if tr == 0  and det == -1: return 6   # 8S6
    if tr == -1 and det == -1: return 9   # 6S4

    # Ambiguous cases: need to check axis / normal type
    MpI = M + np.eye(3) if det == 1 else M - np.eye(3)
    # Count how many COLUMNS of MpI are nonzero
    col_norms = np.sqrt(np.sum(MpI**2, axis=0))
    n_nonzero = int(np.sum(col_norms > 0.1))

    if tr == -1 and det == 1:   # 3C2 vs 6C2'
        return 2 if n_nonzero <= 1 else 3
    if tr == 1 and det == -1:   # 3sigma_h vs 6sigma_d
        return 7 if n_nonzero <= 1 else 8

    return -1  # should never happen


# O_h character table (rows = irreps, cols = classes 0-9)
OH_CHARACTERS = {
    'A1g': [ 1,  1,  1,  1,  1,  1,  1,  1,  1,  1],
    'A2g': [ 1,  1,  1, -1, -1,  1,  1,  1, -1, -1],
    'Eg':  [ 2, -1,  2,  0,  0,  2, -1,  2,  0,  0],
    'T1g': [ 3,  0, -1, -1,  1,  3,  0, -1, -1,  1],
    'T2g': [ 3,  0, -1,  1, -1,  3,  0, -1,  1, -1],
    'A1u': [ 1,  1,  1,  1,  1, -1, -1, -1, -1, -1],
    'A2u': [ 1,  1,  1, -1, -1, -1, -1, -1,  1,  1],
    'Eu':  [ 2, -1,  2,  0,  0, -2,  1, -2,  0,  0],
    'T1u': [ 3,  0, -1, -1,  1, -3,  0,  1,  1, -1],
    'T2u': [ 3,  0, -1,  1, -1, -3,  0,  1, -1,  1],
}

OH_CLASS_SIZES = [1, 8, 3, 6, 6, 1, 8, 3, 6, 6]


# ===================================================================
# NEAREST-NEIGHBOUR SHELL REPRESENTATION & PROJECTORS
# ===================================================================
def build_nn_vectors():
    """The 12 FCC nearest-neighbour direction vectors."""
    vecs = []
    for zero_coord in range(3):
        for s1 in [+0.5, -0.5]:
            for s2 in [+0.5, -0.5]:
                v = [0.0, 0.0, 0.0]
                axes = [a for a in range(3) if a != zero_coord]
                v[axes[0]] = s1
                v[axes[1]] = s2
                vecs.append(v)
    return np.array(vecs)


def build_nn_rep_matrices(oh_elements, nn_vecs):
    """Build the 12×12 permutation representation for each O_h element."""
    n = len(nn_vecs)
    rep = []
    for g in oh_elements:
        P = np.zeros((n, n))
        for k in range(n):
            gv = g @ nn_vecs[k]
            for l in range(n):
                if np.allclose(gv, nn_vecs[l], atol=1e-10):
                    P[l, k] = 1.0
                    break
        rep.append(P)
    return rep


def build_nn_projectors_group(oh_elements, rep_matrices):
    """Build 12×12 projectors from group-theoretic formula:
       P_Γ = (d_Γ/|G|) Σ_g χ_Γ(g) R(g)
    """
    classes = [classify_Oh_element(g) for g in oh_elements]
    projectors = {}
    for name in IRREP_ORDER:
        dim = IRREP_INFO[name]['dim']
        chars = OH_CHARACTERS[name]
        P = np.zeros((12, 12))
        for g_idx in range(48):
            chi = chars[classes[g_idx]]
            P += chi * rep_matrices[g_idx]
        P *= dim / 48.0
        projectors[name] = P
    return projectors


def build_nn_projectors_harmonics(nn_vecs):
    """Build 12×12 projectors from Kubic harmonic basis functions."""
    x, y, z = nn_vecs[:, 0], nn_vecs[:, 1], nn_vecs[:, 2]

    bases = {
        'A1g': [np.ones(12)],
        'T1u': [x, y, z],
        'Eg':  [x**2 - y**2, 2*z**2 - x**2 - y**2],
        'T2g': [x*y, y*z, x*z],
        'T2u': [x*(y**2 - z**2), y*(z**2 - x**2), z*(x**2 - y**2)],
    }

    projectors = {}
    for name, vecs in bases.items():
        Q = np.column_stack(vecs).astype(float)
        Q, _ = np.linalg.qr(Q)
        projectors[name] = Q @ Q.T

    return projectors


def verify_projectors(projectors):
    """Check: sum to identity, idempotent, mutually orthogonal."""
    names = list(projectors.keys())
    total = sum(projectors[n] for n in names)
    id_err = np.max(np.abs(total - np.eye(12)))

    results = {'sum_to_identity_error': float(id_err), 'idempotent': {}, 'orthogonal': {}}

    for n in names:
        P = projectors[n]
        results['idempotent'][n] = float(np.max(np.abs(P @ P - P)))

    for i, n1 in enumerate(names):
        for n2 in names[i+1:]:
            err = float(np.max(np.abs(projectors[n1] @ projectors[n2])))
            results['orthogonal'][f'{n1}_{n2}'] = err

    ok = id_err < 1e-10 and all(v < 1e-10 for v in results['idempotent'].values())
    ok = ok and all(v < 1e-10 for v in results['orthogonal'].values())
    results['all_passed'] = ok
    return results


# ===================================================================
# FULL-LATTICE O_h ACTION
# ===================================================================
def compute_oh_permutations(pos, centre_idx, box, oh_elements):
    """For each O_h element, compute the permutation of ALL lattice nodes."""
    centre = pos[centre_idx]
    dx = pos - centre
    dx -= box * np.round(dx / box)

    tree = cKDTree(pos, boxsize=box)
    perms = []
    for g in oh_elements:
        new_dx = (g @ dx.T).T
        new_pos = centre + new_dx
        dists, indices = tree.query(new_pos)
        max_d = np.max(dists)
        if max_d > 0.05:
            log(f"  WARNING: O_h mapping error {max_d:.4f} (should be ~0)")
        perms.append(indices.astype(np.int32))
    return perms


# ===================================================================
# INITIAL CONDITIONS
# ===================================================================
def create_initial_condition(pos, centre_idx, irrep_name, amplitude, sigma, box):
    """Create initial condition with angular symmetry of irrep × Gaussian envelope."""
    N = len(pos)
    dx = pos - pos[centre_idx]
    dx -= box * np.round(dx / box)
    r = np.sqrt(np.sum(dx**2, axis=1))
    x, y, z = dx[:, 0], dx[:, 1], dx[:, 2]

    envelope = np.exp(-r**2 / sigma**2)

    if irrep_name == 'A1g':
        angular = np.ones(N)
    elif irrep_name == 'T1u':
        angular = x
    elif irrep_name == 'Eg':
        angular = x**2 - y**2
    elif irrep_name == 'T2g':
        angular = x * y
    elif irrep_name == 'T2u':
        angular = x * (y**2 - z**2)
    else:
        angular = np.ones(N)

    phi = envelope * angular
    max_val = np.max(np.abs(phi))
    if max_val > 1e-30:
        phi *= amplitude / max_val

    return phi


def project_field(phi, irrep_name, oh_perms, oh_classes):
    """Apply full-lattice O_h projection to a field."""
    dim = IRREP_INFO[irrep_name]['dim']
    chars = OH_CHARACTERS[irrep_name]

    phi_proj = np.zeros_like(phi)
    for g_idx in range(48):
        chi = chars[oh_classes[g_idx]]
        phi_proj += chi * phi[oh_perms[g_idx]]
    phi_proj *= dim / 48.0
    return phi_proj


def check_irrep_purity(phi, irrep_name, oh_perms, oh_classes):
    """What fraction of |phi|^2 is in the intended irrep?"""
    norm_sq = np.sum(phi**2)
    if norm_sq < 1e-30:
        return 0.0
    phi_proj = project_field(phi, irrep_name, oh_perms, oh_classes)
    proj_sq = np.sum(phi_proj**2)
    return float(proj_sq / norm_sq)


# ===================================================================
# VERLET EVOLUTION
# ===================================================================
def evolve(phi0, L_sparse, dt, n_steps, lam, mu=MU, damping=DAMPING,
           measure_interval=MEASURE_INTERVAL):
    """Störmer–Verlet evolution with phi^5 stabiliser and small damping.

    Equation:  d²φ/dt² = L·φ + λ·φ³ + μ·φ⁵ − γ·dφ/dt

    The Hamiltonian (conserved when γ=0) is:
        H = KE + PE_harm + V_nl
    where V_nl = -(lam/4) sum(phi^4) - (mu/6) sum(phi^6).
    """
    phi = phi0.copy()
    phi_prev = phi0.copy()   # zero initial velocity
    N = len(phi0)
    dt2 = dt * dt

    measurements = []
    for step in range(n_steps + 1):
        # Measure
        if step % measure_interval == 0:
            v = (phi - phi_prev) / dt
            KE = 0.5 * np.sum(v * v)
            PE_harm = -0.5 * np.dot(phi, L_sparse.dot(phi))
            phi2 = phi * phi
            sum_phi4 = np.sum(phi2 * phi2)
            sum_phi6 = np.sum(phi2 * phi2 * phi2)
            V_nl = -(lam / 4.0) * sum_phi4 - (mu / 6.0) * sum_phi6
            H = KE + PE_harm + V_nl

            s2 = np.sum(phi2)
            PR = (s2 * s2) / (N * sum_phi4) if sum_phi4 > 1e-30 else 1.0

            measurements.append({
                't':       float(step * dt),
                'H':       float(H),
                'KE':      float(KE),
                'PE_harm': float(PE_harm),
                'V_nl':    float(V_nl),
                'PR':      float(PR),
                'max_phi': float(np.max(np.abs(phi))),
            })

            # Blowup check
            if np.max(np.abs(phi)) > 1e6 or np.any(np.isnan(phi)):
                return measurements, 'blowup'

        # Verlet step (skip after last measurement)
        if step < n_steps:
            lap = L_sparse.dot(phi)
            phi_sq = phi * phi
            acc = lap + lam * phi_sq * phi + mu * phi_sq * phi_sq * phi
            phi_next = 2.0 * phi - phi_prev + dt2 * acc - damping * (phi - phi_prev)
            phi_prev = phi
            phi = phi_next

    return measurements, 'ok'


# ===================================================================
# TRAPPING ANALYSIS
# ===================================================================
def analyse_trapping(measurements, status):
    """Determine whether the excitation self-trapped."""
    if status == 'blowup':
        return {
            'trapped': False,
            'dispersed': False,
            'blowup': True,
            'blowup_time': measurements[-1]['t'] if measurements else 0,
            'H_initial': measurements[0]['H'] if measurements else None,
            'H_final':   None,
            'PR_final':  None,
        }

    n = len(measurements)
    tail_start = max(0, n - n // 5)   # last 20%
    tail = measurements[tail_start:]
    PR_avg = np.mean([m['PR'] for m in tail])
    PR_std = np.std([m['PR'] for m in tail])
    H_avg  = np.mean([m['H'] for m in tail])

    trapped  = PR_avg < 0.15
    dispersed = PR_avg > 0.4

    return {
        'trapped':   bool(trapped),
        'dispersed': bool(dispersed),
        'blowup':    False,
        'H_initial': float(measurements[0]['H']),
        'H_final':   float(H_avg),
        'PR_final':  float(PR_avg),
        'PR_std':    float(PR_std),
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 70)
    log("  O_h EXCITATION SPECTRUM ON FCC LATTICE")
    log("=" * 70)
    log(f"  lambda = -pi^2 = {LAMBDA:.4f}")
    log(f"  mu = {MU} (phi^5 stabiliser),  damping = {DAMPING}")
    log(f"  dt = {DT},  T = {T_TOTAL},  steps = {N_STEPS}")
    log(f"  sigma = {SIGMA},  amplitudes = {AMPLITUDES}")
    log("=" * 70)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # PART 1:  O_h GROUP & PROJECTION OPERATORS
    # ==================================================================
    log(f"\n{'='*70}")
    log("  PART 1: O_h SYMMETRY GROUP & PROJECTORS")
    log(f"{'='*70}")

    oh_elements = build_Oh_elements()
    log(f"  Generated {len(oh_elements)} O_h elements")

    # Classify each element
    oh_classes = [classify_Oh_element(g) for g in oh_elements]
    class_names = ['E', '8C3', '3C2', '6C2p', '6C4',
                    'i', '8S6', '3sigma_h', '6sigma_d', '6S4']
    class_counts = [oh_classes.count(c) for c in range(10)]
    for c in range(10):
        log(f"    class {c} ({class_names[c]:>10s}): {class_counts[c]:>3d}  "
            f"(expected {OH_CLASS_SIZES[c]})")
    assert class_counts == OH_CLASS_SIZES, "Class counts mismatch!"
    log("  Class counts VERIFIED")

    # Build NN-shell representation
    nn_vecs = build_nn_vectors()
    log(f"  NN vectors: {nn_vecs.shape}")
    rep_matrices = build_nn_rep_matrices(oh_elements, nn_vecs)

    # Verify representation character
    rep_chars = [int(round(np.trace(R))) for R in rep_matrices]
    chi_by_class = [0] * 10
    for g_idx in range(48):
        chi_by_class[oh_classes[g_idx]] = rep_chars[g_idx]
    log(f"  12-dim rep character by class: {chi_by_class}")
    log(f"  Expected:                      [12, 0, 0, 2, 0, 0, 0, 4, 2, 0]")

    # Decompose
    log(f"\n  Irrep decomposition (n_Gamma):")
    for name, chars in OH_CHARACTERS.items():
        n = sum(OH_CLASS_SIZES[c] * chi_by_class[c] * chars[c]
                for c in range(10)) / 48.0
        n_int = int(round(n))
        in_decomp = "  <--" if n_int > 0 else ""
        log(f"    {name:>4s}: n = {n:.4f} -> {n_int}{in_decomp}")

    # Build projectors — two methods
    proj_group = build_nn_projectors_group(oh_elements, rep_matrices)
    proj_harm  = build_nn_projectors_harmonics(nn_vecs)

    # Verify they agree
    max_diff = max(np.max(np.abs(proj_group[n] - proj_harm[n])) for n in IRREP_ORDER)
    log(f"\n  Projector agreement (group vs harmonics): max diff = {max_diff:.2e}")

    # Verify projector properties
    vr = verify_projectors(proj_group)
    log(f"  Sum to identity error: {vr['sum_to_identity_error']:.2e}")
    for n in IRREP_ORDER:
        log(f"    P_{n}^2 - P_{n} error: {vr['idempotent'][n]:.2e}  "
            f"(rank = {int(round(np.trace(proj_group[n])))})")
    log(f"  All projector checks passed: {vr['all_passed']}")

    part1_results = {
        'n_elements': 48,
        'class_counts': class_counts,
        'rep_character': chi_by_class,
        'projector_agreement': float(max_diff),
        'verification': vr,
    }

    # ==================================================================
    # PART 2–4:  BUILD LATTICE, CREATE ICs, EVOLVE, MEASURE
    # ==================================================================
    all_run_results = {}

    for N_lat in [10, 8]:
        log(f"\n{'='*70}")
        log(f"  FCC N={N_lat}")
        log(f"{'='*70}")

        t0 = time.time()
        L_sparse, pos, N_nodes, box, neighbours = build_fcc(N_lat)
        log(f"  Built: {N_nodes} nodes, box={box}  [{time.time()-t0:.1f}s]")

        # Choose centre node (near box centre)
        centre_pos = np.array([box / 2, box / 2, box / 2])
        dists_to_centre = np.sqrt(np.sum((pos - centre_pos)**2, axis=1))
        centre_idx = int(np.argmin(dists_to_centre))
        log(f"  Centre node: {centre_idx} at {pos[centre_idx]}")

        # Compute full-lattice O_h permutations
        t0 = time.time()
        oh_perms = compute_oh_permutations(pos, centre_idx, box, oh_elements)
        log(f"  O_h permutations computed [{time.time()-t0:.1f}s]")

        # Verify centre is fixed by all elements
        centre_fixed = all(p[centre_idx] == centre_idx for p in oh_perms)
        log(f"  Centre fixed by all 48 elements: {centre_fixed}")

        # Run all (irrep, amplitude) combinations
        for irrep_name in IRREP_ORDER:
            info = IRREP_INFO[irrep_name]
            log(f"\n  --- {irrep_name} (dim={info['dim']}, C2={info['C2']}, "
                f"ell={info['ell']}, {info['label']}) ---")

            for amp in AMPLITUDES:
                key = f"N{N_lat}_{irrep_name}_A{amp}"

                # Create initial condition
                phi0 = create_initial_condition(
                    pos, centre_idx, irrep_name, amp, SIGMA, box)

                # Project to ensure exact symmetry
                phi0 = project_field(phi0, irrep_name, oh_perms, oh_classes)

                # Re-normalise after projection
                max_val = np.max(np.abs(phi0))
                if max_val > 1e-30:
                    phi0 *= amp / max_val

                # Check purity
                purity = check_irrep_purity(phi0, irrep_name, oh_perms, oh_classes)

                # Compute initial Hamiltonian (KE=0 at t=0)
                PE_harm_0 = -0.5 * np.dot(phi0, L_sparse.dot(phi0))
                phi0_sq = phi0 * phi0
                V_nl_0 = (-(LAMBDA / 4.0) * np.sum(phi0_sq * phi0_sq)
                          - (MU / 6.0) * np.sum(phi0_sq * phi0_sq * phi0_sq))
                H_0 = PE_harm_0 + V_nl_0

                # Evolve
                t_run = time.time()
                measurements, status = evolve(
                    phi0, L_sparse, DT, N_STEPS, LAMBDA,
                    mu=MU, damping=DAMPING, measure_interval=MEASURE_INTERVAL)
                elapsed = time.time() - t_run

                # Analyse
                analysis = analyse_trapping(measurements, status)

                # Summary line
                if status == 'blowup':
                    flag = "BLOWUP"
                    t_blow = analysis['blowup_time']
                    log(f"    A={amp:.1f}: H0={H_0:+.4f}  "
                        f"BLOWUP at t={t_blow:.0f}  [{elapsed:.1f}s]")
                else:
                    pr = analysis['PR_final']
                    tag = "TRAPPED" if analysis['trapped'] else \
                          ("dispersed" if analysis['dispersed'] else "marginal")
                    log(f"    A={amp:.1f}: H0={H_0:+.4f}  "
                        f"PR={pr:.4f}  {tag:>10s}  "
                        f"purity={purity:.4f}  [{elapsed:.1f}s]")

                # Store
                all_run_results[key] = {
                    'N': N_lat,
                    'irrep': irrep_name,
                    'amplitude': amp,
                    'H_initial': float(H_0),
                    'PE_harm_initial': float(PE_harm_0),
                    'V_nl_initial': float(V_nl_0),
                    'purity': float(purity),
                    'status': status,
                    'analysis': analysis,
                    'elapsed_s': elapsed,
                    'measurements': measurements,
                }

    # ==================================================================
    # PART 5:  MASS SPECTRUM
    # ==================================================================
    log(f"\n{'='*70}")
    log("  PART 5: MASS SPECTRUM")
    log(f"{'='*70}")

    spectrum = {}
    for irrep_name in IRREP_ORDER:
        info = IRREP_INFO[irrep_name]

        # Find trapping threshold on N=10
        trapped_energies = []
        for amp in AMPLITUDES:
            key = f"N10_{irrep_name}_A{amp}"
            if key not in all_run_results:
                continue
            r = all_run_results[key]
            if r['analysis']['trapped']:
                trapped_energies.append((amp, r['H_initial']))

        if trapped_energies:
            trapped_energies.sort(key=lambda x: x[0])
            min_amp, min_E = trapped_energies[0]
            # Also find last non-trapped amplitude
            non_trapped = [amp for amp in AMPLITUDES if amp < min_amp
                           and f"N10_{irrep_name}_A{amp}" in all_run_results
                           and not all_run_results[f"N10_{irrep_name}_A{amp}"]['analysis']['trapped']
                           and not all_run_results[f"N10_{irrep_name}_A{amp}"]['analysis']['blowup']]
            last_dispersed = max(non_trapped) if non_trapped else None

            # Check N=8 for finite-size effect
            key8 = f"N8_{irrep_name}_A{min_amp}"
            H_N8 = None
            if key8 in all_run_results and all_run_results[key8]['analysis']['trapped']:
                H_N8 = all_run_results[key8]['H_initial']

            phys_mass = min_E * M_PLANCK   # H is non-negative
            spectrum[irrep_name] = {
                'traps': True,
                'min_amplitude': min_amp,
                'threshold_bracket': (last_dispersed, min_amp),
                'min_H_lattice': min_E,
                'H_N8': H_N8,
                'physical_mass_kg': phys_mass,
                'dim': info['dim'],
                'C2': info['C2'],
            }
        else:
            # Check if any blew up (might trap with stabiliser)
            blowups = [amp for amp in AMPLITUDES
                       if f"N10_{irrep_name}_A{amp}" in all_run_results
                       and all_run_results[f"N10_{irrep_name}_A{amp}"]['status'] == 'blowup']
            spectrum[irrep_name] = {
                'traps': False,
                'min_amplitude': None,
                'min_H_lattice': None,
                'physical_mass_kg': None,
                'dim': info['dim'],
                'C2': info['C2'],
                'blowup_amps': blowups,
            }

    # Print spectrum table
    known_particles = [
        ('electron', M_ELECTRON),
        ('muon',     M_MUON),
        ('proton',   M_PROTON),
    ]

    log(f"\n  {'Irrep':>5s} | {'Dim':>3s} | {'C2':>3s} | {'Traps?':>7s} | "
        f"{'Min A':>6s} | {'Min H (latt)':>13s} | {'Mass (kg)':>14s} | "
        f"{'Nearest':>10s}")
    log(f"  {'-'*5} | {'-'*3} | {'-'*3} | {'-'*7} | {'-'*6} | "
        f"{'-'*13} | {'-'*14} | {'-'*10}")

    for irrep_name in IRREP_ORDER:
        s = spectrum[irrep_name]
        info = IRREP_INFO[irrep_name]
        dim = info['dim']
        C2  = info['C2']

        if s['traps']:
            m_kg = s['physical_mass_kg']
            # Find nearest particle
            best_name, best_ratio = '', 1e30
            for pname, pmass in known_particles:
                ratio = m_kg / pmass if pmass > 0 else 1e30
                if abs(np.log10(ratio)) < abs(np.log10(best_ratio)):
                    best_ratio = ratio
                    best_name = pname

            log(f"  {irrep_name:>5s} | {dim:>3d} | {C2:>3d} | {'YES':>7s} | "
                f"{s['min_amplitude']:>6.1f} | {s['min_H_lattice']:>+13.6f} | "
                f"{m_kg:>14.4e} | {best_name:>10s}")
        else:
            log(f"  {irrep_name:>5s} | {dim:>3d} | {C2:>3d} | {'no':>7s} | "
                f"{'---':>6s} | {'---':>13s} | {'---':>14s} | {'---':>10s}")

    # Finite-size check
    log(f"\n  FINITE-SIZE CHECK (N=10 vs N=8):")
    for irrep_name in IRREP_ORDER:
        s = spectrum[irrep_name]
        if s['traps'] and s.get('H_N8') is not None:
            dH = abs(s['H_N8'] - s['min_H_lattice'])
            frac = dH / abs(s['min_H_lattice']) if s['min_H_lattice'] != 0 else 0
            log(f"    {irrep_name}: H(N=10) = {s['min_H_lattice']:+.6f}, "
                f"H(N=8) = {s['H_N8']:+.6f}, "
                f"diff = {frac*100:.1f}%")

    # Physical mass comparison
    log(f"\n  PHYSICAL MASS COMPARISON:")
    log(f"  m_Planck   = {M_PLANCK:.4e} kg")
    log(f"  m_electron = {M_ELECTRON:.4e} kg  =  {M_ELECTRON/M_PLANCK:.4e} m_Pl")
    log(f"  m_muon     = {M_MUON:.4e} kg  =  {M_MUON/M_PLANCK:.4e} m_Pl")
    log(f"  m_proton   = {M_PROTON:.4e} kg  =  {M_PROTON/M_PLANCK:.4e} m_Pl")
    for irrep_name in IRREP_ORDER:
        s = spectrum[irrep_name]
        if s['traps'] and s['physical_mass_kg'] is not None:
            m = s['physical_mass_kg']
            log(f"\n  {irrep_name}:  H = {s['min_H_lattice']:+.6f} latt units")
            log(f"    mass = H × m_Planck = {m:.4e} kg")
            log(f"    m / m_electron = {m/M_ELECTRON:.4e}")
            log(f"    m / m_muon     = {m/M_MUON:.4e}")
            log(f"    m / m_proton   = {m/M_PROTON:.4e}")

    # Detailed C(r) — energy in each irrep channel
    log(f"\n  ENERGY ORDERING OF IRREPS (N=10, all amplitudes):")
    for amp in AMPLITUDES:
        energies = []
        for irrep_name in IRREP_ORDER:
            key = f"N10_{irrep_name}_A{amp}"
            if key in all_run_results:
                r = all_run_results[key]
                tag = 'T' if r['analysis']['trapped'] else \
                      ('B' if r['status'] == 'blowup' else 'D')
                energies.append(f"{irrep_name}:{r['H_initial']:+.4f}({tag})")
        log(f"    A={amp:.1f}:  {', '.join(energies)}")

    elapsed = time.time() - t_global
    log(f"\n{'='*70}")
    log(f"  Total wall time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*70}")

    # ==================================================================
    # SAVE
    # ==================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'O_h excitation spectrum on FCC lattice',
            'lambda': float(LAMBDA),
            'mu': MU,
            'damping': DAMPING,
            'dt': DT,
            'T_total': T_TOTAL,
            'sigma': SIGMA,
            'amplitudes': AMPLITUDES,
            'm_planck_kg': M_PLANCK,
            'm_electron_kg': M_ELECTRON,
            'm_muon_kg': M_MUON,
            'm_proton_kg': M_PROTON,
        },
        'part1_Oh_verification': part1_results,
        'spectrum': {},
        'runs': {},
    }

    # Clean spectrum for JSON
    for name, s in spectrum.items():
        clean = {}
        for k, v in s.items():
            if isinstance(v, (np.floating,)):
                clean[k] = float(v)
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, float) and np.isnan(v):
                clean[k] = None
            else:
                clean[k] = v
        output['spectrum'][name] = clean

    # Save run results (measurements abridged — keep every 5th point)
    for key, r in all_run_results.items():
        r_clean = {k: v for k, v in r.items() if k != 'measurements'}
        # Keep abridged measurements (every 5th → ~20 points per run)
        r_clean['measurements_abridged'] = r['measurements'][::5]
        output['runs'][key] = r_clean

    # Final JSON cleaning
    def json_clean(obj):
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            return None if np.isnan(v) else v
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, dict):
            return {k: json_clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [json_clean(v) for v in obj]
        if isinstance(obj, float) and np.isnan(obj):
            return None
        return obj

    outpath = os.path.join(RESULTS_DIR, 'oh_excitation_spectrum.json')
    with open(outpath, 'w') as f:
        json.dump(json_clean(output), f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
