#!/usr/bin/env python3
"""
Polyakov prefactor on FCC lattice.

The full mass gap formula is:  m = A_pre * exp(-S_0/2)
where A_pre includes the fluctuation determinant around the monopole-instanton.

This script:
  Part 1: Computes the Hessian ratio (fluctuation determinant) numerically
  Part 2: Assembles the full Polyakov prefactor
  Part 3: Simplified analytical estimate calibrated to cubic lattice results
  Part 4: Working backwards from the electron mass
  Part 5: Direct MC monopole density measurement
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json
import time
import os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ          = np.pi**2 / 108
BETA          = 2.0 / G_SQ
S0_MEASURED   = 108.713      # from monopole_action_fcc.json (N=12)
ALPHA_S       = 1.5812       # S0 * g^2 / (2*pi)
M_PLANCK_GEV  = 1.221e19
M_PLANCK_KG   = 2.176e-8
M_ELECTRON_MEV = 0.511
M_ELECTRON_KG  = 9.109e-31
R_T1U         = 1.0646       # T1u/gerade mass ratio from one-loop


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# LATTICE, MONOPOLE, COOLING (import from monopole_action_fcc)
# ===================================================================
# Inline the minimal needed functions to keep this self-contained.

def _find_node(pos, target, box):
    dx = pos - target
    dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1)
    idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1

def build_gauge_lattice(lattice_type, N):
    if lattice_type == 'FCC':
        a = 1.0
        basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
        ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
        o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
        pos = np.vstack([o + b for b in basis])
        nn_dist = a / np.sqrt(2); max_coord = 12; box = N * a
    else:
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
        plaquettes, plaq_set = [], set()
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

def compute_flux(theta, pl):
    return sum(sign * theta[li] for li, sign in pl)

def compute_action(theta, plaq_links, beta):
    return sum(beta * (1.0 - np.cos(compute_flux(theta, pl))) for pl in plaq_links)

def compute_topological_charge(theta, plaq_links):
    Q = 0.0
    for pl in plaq_links:
        F = compute_flux(theta, pl)
        F_c = F - 2*np.pi * round(F / (2*np.pi))
        Q += (F - F_c)
    return Q / (2*np.pi)

def find_tetrahedron(lat, ci):
    nbs = lat['neighbours']
    nb_s = [set(n) for n in nbs]
    for a in nbs[ci]:
        for b in nbs[ci]:
            if b <= a or b not in nb_s[a]: continue
            for c in nbs[ci]:
                if c <= b or c not in nb_s[a] or c not in nb_s[b]: continue
                return sorted([ci, a, b, c])
    return None

def find_tet_face_plaquettes(lat, tet):
    faces = []
    for skip in range(4):
        fn = sorted([tet[j] for j in range(4) if j != skip])
        edges = set()
        for a in range(3):
            for b in range(a+1, 3):
                li = lat['link_idx'].get((fn[a], fn[b]))
                if li is None: li = lat['link_idx'].get((fn[b], fn[a]))
                if li is not None: edges.add(li)
        found = -1
        for pi, pl in enumerate(lat['plaq_links']):
            if set(li for li, _ in pl) == edges:
                found = pi; break
        faces.append(found)
    return faces

def construct_monopole(lat, ci, delta=0.1):
    tet = find_tetrahedron(lat, ci)
    if tet is None: return None, None, None
    fps = find_tet_face_plaquettes(lat, tet)
    if fps[0] < 0: return None, None, None
    theta = np.zeros(lat['N_links'])
    pl = lat['plaq_links'][fps[0]]
    target = np.pi + delta
    for li, sign in pl:
        theta[li] = sign * target / len(pl)
    return theta, tet, fps

def cooling_sweep(theta, lat, beta, frozen):
    for li in range(len(theta)):
        if li in frozen or not lat['link_plaquettes'][li]: continue
        sr, si = 0.0, 0.0
        for pi, sl in lat['link_plaquettes'][li]:
            omega = sum(sj * theta[lj] for lj, sj in lat['plaq_links'][pi] if lj != li)
            sr += np.cos(sl * omega)
            si -= np.sin(sl * omega)
        theta[li] = np.arctan2(si, sr)

def cool_monopole(lat, theta, beta, frozen_links, max_sweeps=3000):
    frozen = set(frozen_links)
    S_prev = compute_action(theta, lat['plaq_links'], beta)
    for sweep in range(1, max_sweeps+1):
        cooling_sweep(theta, lat, beta, frozen)
        S = compute_action(theta, lat['plaq_links'], beta)
        if abs(S - S_prev) < 1e-12 * abs(S_prev + 1e-30): break
        S_prev = S
    return compute_action(theta, lat['plaq_links'], beta)


# ===================================================================
# PART 1: HESSIAN & FLUCTUATION DETERMINANT
# ===================================================================
def build_hessian_sparse(theta, lat, beta):
    """Build the Hessian d^2S/dtheta_i dtheta_j as a sparse matrix.

    For Wilson action S = beta * sum_P (1 - cos(F_P)):
      d^2S/dtheta_i dtheta_j = beta * sum_{P containing both i,j}
                                 s_i * s_j * cos(F_P)

    where s_i is the sign of link i in plaquette P, and F_P is the flux.
    """
    N = lat['N_links']
    H = lil_matrix((N, N), dtype=np.float64)

    for pi, pl in enumerate(lat['plaq_links']):
        F = compute_flux(theta, pl)
        cF = np.cos(F) * beta
        links_signs = list(pl)
        for a in range(len(links_signs)):
            li_a, si_a = links_signs[a]
            for b in range(a, len(links_signs)):
                li_b, si_b = links_signs[b]
                val = si_a * si_b * cF
                H[li_a, li_b] += val
                if li_a != li_b:
                    H[li_b, li_a] += val

    return csr_matrix(H)


def compute_hessian_eigenvalues(H, n_eig=None):
    """Compute eigenvalues of the Hessian near zero using shift-invert.

    Uses sigma=0.1 shift to efficiently find the smallest NONZERO eigenvalues
    while skipping the gauge zero modes.
    """
    N = H.shape[0]
    if n_eig is None:
        n_eig = min(100, N - 2)
    try:
        # Shift-invert near sigma=0.1 to find eigenvalues around 0.1
        # This avoids the ill-conditioned zero mode region
        evals = eigsh(H, k=n_eig, sigma=0.1, which='LM',
                       return_eigenvectors=False, maxiter=5000, tol=1e-6)
        return np.sort(evals)
    except Exception as e:
        log(f"    eigsh with shift failed ({e}), trying direct SM ...")
        try:
            evals = eigsh(H, k=min(50, n_eig), which='SM',
                           return_eigenvectors=False, maxiter=2000)
            return np.sort(evals)
        except Exception as e2:
            log(f"    eigsh SM also failed ({e2})")
            return np.array([])


# ===================================================================
# PART 5: MONTE CARLO MONOPOLE DENSITY
# ===================================================================
def mc_sweep_metropolis(theta, lat, beta, step_size, rng):
    """One Metropolis sweep over all links."""
    n_accept = 0
    N_links = len(theta)
    for li in range(N_links):
        old_S = 0.0
        for pi, sign in lat['link_plaquettes'][li]:
            F = compute_flux(theta, lat['plaq_links'][pi])
            old_S += beta * (1.0 - np.cos(F))

        old_theta = theta[li]
        theta[li] += rng.uniform(-step_size, step_size)
        theta[li] = (theta[li] + np.pi) % (2*np.pi) - np.pi

        new_S = 0.0
        for pi, sign in lat['link_plaquettes'][li]:
            F = compute_flux(theta, lat['plaq_links'][pi])
            new_S += beta * (1.0 - np.cos(F))

        dS = new_S - old_S
        if dS < 0 or rng.random() < np.exp(-dS):
            n_accept += 1
        else:
            theta[li] = old_theta

    return n_accept


def count_monopoles(theta, lat):
    """Count monopoles by checking each plaquette's compact flux deviation."""
    n_plus, n_minus = 0, 0
    for pl in lat['plaq_links']:
        F_raw = compute_flux(theta, pl)
        n_wrap = round(F_raw / (2*np.pi))
        if n_wrap > 0: n_plus += n_wrap
        elif n_wrap < 0: n_minus -= n_wrap
    return n_plus, n_minus


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  POLYAKOV PREFACTOR ON FCC LATTICE")
    log("=" * 72)
    log(f"  S_0 = {S0_MEASURED:.4f}  (from monopole_action_fcc)")
    log(f"  alpha_s = {ALPHA_S:.6f}")
    log(f"  beta = {BETA:.4f},  g^2 = {G_SQ:.6f}")
    log(f"  exp(-S_0/2) = {np.exp(-S0_MEASURED/2):.6e}")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # PART 1: HESSIAN RATIO (FLUCTUATION DETERMINANT)
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 1: FLUCTUATION DETERMINANT")
    log(f"{'='*72}")

    N_lat = 8   # use N=8 for Hessian (manageable: 12288 links)
    log(f"\n  Building FCC N={N_lat} lattice ...")
    t0 = time.time()
    lat = build_gauge_lattice('FCC', N_lat)
    log(f"  Built: {lat['N_links']} links, {lat['N_plaq']} plaq  [{time.time()-t0:.1f}s]")

    # --- Vacuum Hessian ---
    log(f"\n  Computing vacuum Hessian ...")
    theta_vac = np.zeros(lat['N_links'])
    t0 = time.time()
    H_vac = build_hessian_sparse(theta_vac, lat, BETA)
    log(f"  Hessian built ({H_vac.nnz} nonzeros)  [{time.time()-t0:.1f}s]")

    log(f"  Computing vacuum eigenvalues ...")
    t0 = time.time()
    n_eig = 100
    evals_vac = compute_hessian_eigenvalues(H_vac, n_eig=n_eig)
    log(f"  {n_eig} eigenvalues computed [{time.time()-t0:.1f}s]")
    log(f"  Vacuum evals: min={evals_vac[0]:.6f}, max={evals_vac[-1]:.6f}")
    n_zero_vac = int(np.sum(np.abs(evals_vac) < 0.01))
    log(f"  Vacuum zero modes: {n_zero_vac}")

    # --- Monopole Hessian ---
    log(f"\n  Constructing and cooling monopole ...")
    centre_pos = np.array([lat['box']/2]*3)
    dists = np.sqrt(np.sum((lat['pos'] - centre_pos)**2, axis=1))
    centre_idx = int(np.argmin(dists))

    theta_mono, tet, fps = construct_monopole(lat, centre_idx)
    frozen = [li for li, _ in lat['plaq_links'][fps[0]]]
    S_mono = cool_monopole(lat, theta_mono, BETA, frozen)
    Q_mono = compute_topological_charge(theta_mono, lat['plaq_links'])
    log(f"  Monopole: S = {S_mono:.4f}, Q = {Q_mono:.4f}")

    log(f"  Computing monopole Hessian ...")
    t0 = time.time()
    H_mono = build_hessian_sparse(theta_mono, lat, BETA)
    log(f"  Hessian built ({H_mono.nnz} nonzeros)  [{time.time()-t0:.1f}s]")

    log(f"  Computing monopole eigenvalues ...")
    t0 = time.time()
    evals_mono = compute_hessian_eigenvalues(H_mono, n_eig=n_eig)
    log(f"  {n_eig} eigenvalues computed [{time.time()-t0:.1f}s]")
    log(f"  Monopole evals: min={evals_mono[0]:.6f}, max={evals_mono[-1]:.6f}")
    n_zero_mono = int(np.sum(np.abs(evals_mono) < 0.01))
    n_near_zero_mono = int(np.sum(np.abs(evals_mono) < 1.0))
    log(f"  Monopole zero modes (<0.01): {n_zero_mono}")
    log(f"  Monopole near-zero modes (<1.0): {n_near_zero_mono}")

    # --- Determinant ratio ---
    # Use only the eigenvalues we computed (lowest n_eig)
    # The ratio det(H_vac)/det'(H_mono) from these eigenvalues
    # gives the IR part of the fluctuation determinant.
    eps_zero = 0.1  # threshold for "zero mode"
    vac_nonzero = evals_vac[np.abs(evals_vac) > eps_zero]
    mono_nonzero = evals_mono[np.abs(evals_mono) > eps_zero]

    n_vac_nz = len(vac_nonzero)
    n_mono_nz = len(mono_nonzero)
    n_common = min(n_vac_nz, n_mono_nz)

    log_ratio = (np.sum(np.log(np.abs(vac_nonzero[:n_common])))
                 - np.sum(np.log(np.abs(mono_nonzero[:n_common]))))
    det_ratio = np.exp(log_ratio)
    n_extra_zeros = n_vac_nz - n_mono_nz  # monopole has MORE zero modes

    log(f"\n  Determinant ratio (lowest {n_common} non-zero eigenvalues):")
    log(f"    log(det_vac/det'_mono) = {log_ratio:.6f}")
    log(f"    det_vac/det'_mono = {det_ratio:.6e}")
    log(f"    Vacuum non-zero eigenvalues used: {n_vac_nz}")
    log(f"    Monopole non-zero eigenvalues used: {n_mono_nz}")
    log(f"    Extra zero modes in monopole: {n_zero_mono - n_zero_vac}")

    # Eigenvalue comparison (first 20)
    log(f"\n  Lowest 20 eigenvalues comparison:")
    log(f"  {'i':>4s}  {'Vacuum':>12s}  {'Monopole':>12s}  {'Ratio':>10s}")
    log(f"  {'-'*4}  {'-'*12}  {'-'*12}  {'-'*10}")
    for i in range(min(20, n_eig)):
        r = evals_vac[i] / evals_mono[i] if abs(evals_mono[i]) > 1e-10 else 0
        log(f"  {i:>4d}  {evals_vac[i]:>12.6f}  {evals_mono[i]:>12.6f}  {r:>10.4f}")

    part1 = {
        'N_lat': N_lat,
        'n_eig': n_eig,
        'S_mono_N8': float(S_mono),
        'Q_mono': float(Q_mono),
        'n_zero_vac': n_zero_vac,
        'n_zero_mono': n_zero_mono,
        'log_det_ratio': float(log_ratio),
        'det_ratio': float(det_ratio),
        'evals_vac_20': evals_vac[:20].tolist(),
        'evals_mono_20': evals_mono[:20].tolist(),
    }

    # ==================================================================
    # PART 2: FULL POLYAKOV PREFACTOR
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 2: FULL POLYAKOV PREFACTOR")
    log(f"{'='*72}")

    # Standard Polyakov formula components:
    # Monopole fugacity: zeta = (S_0/(2pi))^(3/2) * sqrt(det_ratio) * exp(-S_0/2)
    # Monopole density:  n_mono = zeta * N_sites / V
    # Debye mass:        m_D^2 = 4*pi * q_m^2 * n_mono
    #   where q_m = 2*pi/g is the magnetic charge in 3D

    S0 = S0_MEASURED

    # Zero-mode factor: integral over monopole position gives V * (S_0/(2pi))^(3/2)
    zero_mode_factor = (S0 / (2*np.pi))**(3.0/2.0)

    # Fluctuation determinant (from Part 1, using the partial ratio)
    sqrt_det = np.sqrt(abs(det_ratio))

    # Monopole fugacity per unit volume (lattice units)
    zeta = zero_mode_factor * sqrt_det * np.exp(-S0 / 2.0)

    # Magnetic charge in 3D compact U(1): q_m = 2*pi (in natural units)
    q_m = 2 * np.pi

    # Debye screening mass
    m_D_sq = 4 * np.pi * q_m**2 * zeta * G_SQ
    m_D = np.sqrt(abs(m_D_sq)) if m_D_sq > 0 else 0

    # Physical mass (with T1u correction)
    m_T1u = m_D * R_T1U
    m_T1u_mev = m_T1u * M_PLANCK_GEV * 1000

    log(f"\n  S_0 = {S0:.4f}")
    log(f"  exp(-S_0/2) = {np.exp(-S0/2):.6e}")
    log(f"  Zero-mode factor (S_0/2pi)^(3/2) = {zero_mode_factor:.6f}")
    log(f"  sqrt(det_ratio) = {sqrt_det:.6e}")
    log(f"  Fugacity zeta = {zeta:.6e}")
    log(f"  Debye mass m_D = {m_D:.6e} (lattice units)")
    log(f"  T1u mass = {m_T1u:.6e} (lattice units)")
    log(f"  T1u mass = {m_T1u_mev:.6e} MeV")
    log(f"  Electron mass = {M_ELECTRON_MEV} MeV")
    if m_T1u_mev > 0:
        log(f"  Ratio T1u/electron = {m_T1u_mev / M_ELECTRON_MEV:.4f}")

    part2 = {
        'zero_mode_factor': float(zero_mode_factor),
        'sqrt_det_ratio': float(sqrt_det),
        'fugacity': float(zeta),
        'm_D_lattice': float(m_D),
        'm_T1u_lattice': float(m_T1u),
        'm_T1u_mev': float(m_T1u_mev),
        'ratio_to_electron': float(m_T1u_mev / M_ELECTRON_MEV) if m_T1u_mev > 0 else None,
    }

    # ==================================================================
    # PART 3: SIMPLIFIED ESTIMATES
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 3: SIMPLIFIED ANALYTICAL ESTIMATES")
    log(f"{'='*72}")

    estimates = {}

    # (a) Standard Polyakov: m = C * beta^(3/2) * exp(-S0/2)
    for C_val, C_name in [(1.0, 'C=1'), (7.5, 'C=7.5 (Jersak)'),
                           (np.sqrt(8/np.pi), 'C=sqrt(8/pi)')]:
        m = C_val * BETA**(3.0/2.0) * np.exp(-S0/2) * R_T1U
        m_mev = m * M_PLANCK_GEV * 1000
        r = m_mev / M_ELECTRON_MEV if m_mev > 0 else 0
        estimates[f'Polyakov_{C_name}'] = {'m_mev': m_mev, 'ratio': r, 'C': C_val}
        log(f"  Polyakov {C_name}: m_T1u = {m_mev:.4e} MeV  "
            f"(ratio = {r:.4f})")

    # (b) Pure exponential: m = exp(-S0/2)
    m_bare = np.exp(-S0/2)
    m_bare_mev = m_bare * M_PLANCK_GEV * 1000 * R_T1U
    estimates['bare_exp'] = {'m_mev': m_bare_mev, 'ratio': m_bare_mev/M_ELECTRON_MEV}
    log(f"  Bare exp(-S/2): m_T1u = {m_bare_mev:.4e} MeV  "
        f"(ratio = {m_bare_mev/M_ELECTRON_MEV:.4f})")

    # (c) With g^2 power: m = (g^2)^a * exp(-S0/2)
    for a_exp in [0.5, 1.0, 1.5, 2.0]:
        m = G_SQ**a_exp * np.exp(-S0/2) * R_T1U
        m_mev = m * M_PLANCK_GEV * 1000
        r = m_mev / M_ELECTRON_MEV if m_mev > 0 else 0
        estimates[f'g2_power_{a_exp}'] = {'m_mev': m_mev, 'ratio': r}
        log(f"  g^{2*a_exp:.0f} * exp(-S/2): m_T1u = {m_mev:.4e} MeV  "
            f"(ratio = {r:.4f})")

    # (d) Standard textbook with explicit factors
    # m = (8/pi^2) * (2*pi*beta)^(3/4) * exp(-S0/2)
    m_text = (8.0/np.pi**2) * (2*np.pi*BETA)**(3.0/4.0) * np.exp(-S0/2) * R_T1U
    m_text_mev = m_text * M_PLANCK_GEV * 1000
    estimates['textbook'] = {'m_mev': m_text_mev,
                              'ratio': m_text_mev/M_ELECTRON_MEV}
    log(f"  Textbook (8/pi^2)(2pi*beta)^(3/4): m_T1u = {m_text_mev:.4e} MeV  "
        f"(ratio = {m_text_mev/M_ELECTRON_MEV:.4f})")

    # ==================================================================
    # PART 4: REQUIRED PREFACTOR FOR ELECTRON MASS
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 4: REQUIRED PREFACTOR FOR ELECTRON MASS")
    log(f"{'='*72}")

    exp_half = np.exp(-S0/2)
    A_needed = M_ELECTRON_MEV / (exp_half * R_T1U * M_PLANCK_GEV * 1000)

    log(f"\n  exp(-S_0/2) = {exp_half:.6e}")
    log(f"  R_T1u = {R_T1U:.6f}")
    log(f"  m_e = {M_ELECTRON_MEV} MeV")
    log(f"\n  Required: A_needed * exp(-S_0/2) * R_T1u * m_Planck = m_e")
    log(f"  A_needed = {A_needed:.6e}")
    log(f"\n  For m = A * (g^2)^a * exp(-S_0/2) * R_T1u:")
    for a_exp in [0.0, 0.5, 1.0, 1.5, 2.0]:
        A_req = A_needed / (G_SQ**a_exp)
        log(f"    a = {a_exp:.1f}: A = {A_req:.4e}  "
            f"(A = {A_req:.2f})" if abs(A_req) < 1e6 else
            f"    a = {a_exp:.1f}: A = {A_req:.4e}")

    part4 = {
        'A_needed': float(A_needed),
        'A_needed_per_gsq': {str(a): float(A_needed / G_SQ**a)
                              for a in [0, 0.5, 1, 1.5, 2]},
    }

    # ==================================================================
    # PART 5: MONTE CARLO MONOPOLE DENSITY
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 5: MONTE CARLO MONOPOLE DENSITY")
    log(f"{'='*72}")

    N_mc = 6  # small lattice for speed
    N_warmup = 1000
    N_configs = 500
    N_interval = 10

    log(f"\n  FCC N={N_mc}, beta={BETA:.4f}")
    log(f"  Warmup={N_warmup}, configs={N_configs}, interval={N_interval}")

    lat_mc = build_gauge_lattice('FCC', N_mc)
    N_nodes_mc = lat_mc['N_nodes']
    N_links_mc = lat_mc['N_links']
    log(f"  {N_nodes_mc} nodes, {N_links_mc} links, {lat_mc['N_plaq']} plaq")

    rng = np.random.RandomState(42)
    theta_mc = rng.uniform(-np.pi, np.pi, N_links_mc)
    step = 0.5

    # Warmup
    log(f"  Thermalising ...")
    t0 = time.time()
    for s in range(N_warmup):
        na = mc_sweep_metropolis(theta_mc, lat_mc, BETA, step, rng)
        if s > 0 and s % 200 == 0:
            acc = na / N_links_mc
            if acc > 0.55: step *= 1.05
            elif acc < 0.45: step *= 0.95
    log(f"  Warmup done ({time.time()-t0:.0f}s), step={step:.4f}")

    # Measure monopole density
    log(f"  Measuring monopole density ...")
    t0 = time.time()
    mono_counts = []
    plaq_avgs = []
    for c in range(N_configs):
        for _ in range(N_interval):
            mc_sweep_metropolis(theta_mc, lat_mc, BETA, step, rng)
        np_, nm_ = count_monopoles(theta_mc, lat_mc)
        mono_counts.append(np_ + nm_)
        # Also measure plaquette
        avg_p = np.mean([np.cos(compute_flux(theta_mc, pl))
                         for pl in lat_mc['plaq_links']])
        plaq_avgs.append(avg_p)

        if (c+1) % 500 == 0:
            elapsed = time.time() - t0
            log(f"    Config {c+1}/{N_configs}: "
                f"<n_mono>={np.mean(mono_counts):.2f}, "
                f"<P>={np.mean(plaq_avgs):.6f}  "
                f"[{elapsed:.0f}s]")

    elapsed_mc = time.time() - t0

    # Analysis
    n_mono_avg = float(np.mean(mono_counts))
    n_mono_std = float(np.std(mono_counts))
    avg_plaq = float(np.mean(plaq_avgs))
    V_lattice = N_mc**3   # primitive cells
    n_density = n_mono_avg / V_lattice   # monopoles per primitive cell volume

    # Debye mass from measured density
    q_m = 2 * np.pi
    m_D_mc_sq = 4 * np.pi * q_m**2 * n_density * G_SQ
    m_D_mc = np.sqrt(abs(m_D_mc_sq)) if m_D_mc_sq > 0 else 0
    m_T1u_mc = m_D_mc * R_T1U
    m_T1u_mc_mev = m_T1u_mc * M_PLANCK_GEV * 1000

    log(f"\n  Monte Carlo results ({N_configs} configs, {elapsed_mc:.0f}s):")
    log(f"    <n_monopoles> = {n_mono_avg:.4f} +/- {n_mono_std:.4f}")
    log(f"    <plaquette>   = {avg_plaq:.6f}")
    log(f"    Monopole density = {n_density:.6e} per primitive cell")
    log(f"    Debye mass m_D = {m_D_mc:.6e} (lattice units)")
    log(f"    T1u mass = {m_T1u_mc_mev:.4e} MeV")
    if m_T1u_mc_mev > 0 and M_ELECTRON_MEV > 0:
        log(f"    Ratio to electron = {m_T1u_mc_mev/M_ELECTRON_MEV:.4e}")

    # Expected monopole density from S_0
    n_expected = np.exp(-S0_MEASURED)
    log(f"\n  Expected density ~ exp(-S_0) = {n_expected:.6e}")
    log(f"  Measured density = {n_density:.6e}")
    if n_expected > 0 and n_density > 0:
        log(f"  Ratio measured/expected = {n_density/n_expected:.4f}")

    part5 = {
        'N_mc': N_mc,
        'N_configs': N_configs,
        'n_mono_avg': n_mono_avg,
        'n_mono_std': n_mono_std,
        'avg_plaq': avg_plaq,
        'n_density': float(n_density),
        'm_D_mc': float(m_D_mc),
        'm_T1u_mc_mev': float(m_T1u_mc_mev),
        'n_expected': float(n_expected),
        'elapsed_mc': elapsed_mc,
    }

    # ==================================================================
    # SUMMARY TABLE
    # ==================================================================
    log(f"\n{'='*72}")
    log("  SUMMARY TABLE")
    log(f"{'='*72}")

    methods = [
        ('Bare exp(-S/2)',         estimates['bare_exp']['m_mev']),
        ('Polyakov C=1',           estimates['Polyakov_C=1']['m_mev']),
        ('Polyakov C=7.5',         estimates['Polyakov_C=7.5 (Jersak)']['m_mev']),
        ('Textbook formula',       estimates['textbook']['m_mev']),
        ('Hessian det ratio',      m_T1u_mev),
        ('g^2 * exp(-S/2)',        estimates['g2_power_1.0']['m_mev']),
        ('MC monopole density',    m_T1u_mc_mev),
    ]

    log(f"\n  {'Method':>25s} | {'Mass (MeV)':>14s} | {'m/m_electron':>14s}")
    log(f"  {'-'*25} | {'-'*14} | {'-'*14}")
    for name, m_mev in methods:
        r = m_mev / M_ELECTRON_MEV if m_mev > 0 else 0
        log(f"  {name:>25s} | {m_mev:>14.4e} | {r:>14.4f}")
    log(f"  {'Electron mass':>25s} | {M_ELECTRON_MEV:>14.4f} | {'1.0000':>14s}")

    log(f"\n  Required prefactor A for electron mass: {A_needed:.4e}")

    # ==================================================================
    # SAVE
    # ==================================================================
    elapsed = time.time() - t_global
    log(f"\n  Total wall time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Polyakov prefactor on FCC lattice',
            'S0': S0_MEASURED, 'beta': float(BETA), 'g_sq': float(G_SQ),
        },
        'part1_hessian': part1,
        'part2_full_prefactor': part2,
        'part3_estimates': {k: {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv
                                 for kk, vv in v.items()}
                            for k, v in estimates.items()},
        'part4_required': part4,
        'part5_mc': part5,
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

    outpath = os.path.join(RESULTS_DIR, 'polyakov_prefactor_fcc.json')
    with open(outpath, 'w') as f:
        json.dump(jsonify(output), f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
