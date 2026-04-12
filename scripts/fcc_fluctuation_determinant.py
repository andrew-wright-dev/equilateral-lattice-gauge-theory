#!/usr/bin/env python3
"""
FCC Fluctuation Determinant -- Exact Prefactor Computation
===========================================================
Compute the EXACT ratio det'(H_vac)/|det'(H_mono)| for the gauge field
Hessian on FCC, to determine the Polyakov monopole prefactor and
derive the electron mass.

The Hessian of the Wilson action S = beta * sum_p (1 - cos(F_p)) is:
  H_{ij} = d^2 S / d theta_i d theta_j
         = beta * sum_{p containing i,j} cos(F_p) * s_i(p) * s_j(p)

At the vacuum: cos(F_p) = 1 for all p.
At the monopole: cos(F_p) varies near the core.

Uses sparse LU (scipy.sparse.linalg.splu) for log|det| computation.
Falls back to dense slogdet for small lattices.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import splu
import json, os, time
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# Constants
G_SQ = np.pi**2 / 108
BETA_FCC = 2.0 / G_SQ
S0_TARGET = 108.71
M_PLANCK_MEV = 1.221e22
M_ELECTRON = 0.511
T1U_FACTOR = 1.065
MU_REG = 1e-6   # regulator for gauge zero modes


# =====================================================================
# LATTICE CONSTRUCTION (from monopole_action_fcc.py)
# =====================================================================

def build_fcc_gauge(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    N_nodes = len(pos); box = N * a
    nn_dist = a / np.sqrt(2)

    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:12] for i in range(N_nodes)]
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

    plaquettes, plaq_set = [], set()
    for i in range(N_nodes):
        for j in neighbours[i]:
            if j <= i: continue
            for k in (nb_sets[i] & nb_sets[j]):
                if k <= j: continue
                tri = (i, j, k)
                if tri not in plaq_set:
                    plaq_set.add(tri); plaquettes.append(tri)

    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for idx_p in range(3):
            a_n, b_n = nodes[idx_p], nodes[(idx_p+1) % 3]
            li = link_idx.get((a_n, b_n))
            if li is None: links = []; break
            sign = 1.0 if a_n < b_n else -1.0
            links.append((li, sign))
        if len(links) == 3:
            plaq_links.append(links)

    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': neighbours, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaq_links': plaq_links, 'N_plaq': len(plaq_links),
        'link_plaquettes': link_plaquettes,
    }


# =====================================================================
# MONOPOLE CONSTRUCTION AND COOLING (from monopole_action_fcc.py)
# =====================================================================

def compute_flux(theta, pl):
    return sum(sign * theta[li] for li, sign in pl)

def compute_action(theta, plaq_links, beta):
    return sum(beta * (1.0 - np.cos(compute_flux(theta, pl))) for pl in plaq_links)

def compute_topo_charge(theta, plaq_links):
    Q = 0.0
    for pl in plaq_links:
        F = compute_flux(theta, pl)
        Fc = F - 2*np.pi * round(F / (2*np.pi))
        Q += (F - Fc)
    return Q / (2*np.pi)

def find_tetrahedron(lat, ci):
    nbs = lat['neighbours']; nb_sets = [set(n) for n in nbs]
    for a in nbs[ci]:
        for b in nbs[ci]:
            if b <= a or b not in nb_sets[a]: continue
            for c in nbs[ci]:
                if c <= b: continue
                if c in nb_sets[a] and c in nb_sets[b]:
                    return sorted([ci, a, b, c])
    return None

def find_face_plaquettes(lat, tet):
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

def construct_monopole(lat, centre_idx, delta=0.1):
    tet = find_tetrahedron(lat, centre_idx)
    if tet is None: return None, None, None
    face_pis = find_face_plaquettes(lat, tet)
    if face_pis[0] < 0: return None, None, None
    theta = np.zeros(lat['N_links'])
    pl = lat['plaq_links'][face_pis[0]]
    target = np.pi + delta
    for li, sign in pl:
        theta[li] = sign * target / 3.0
    return theta, tet, face_pis

def cooling_sweep(theta, lat, beta, frozen=set()):
    for li in range(len(theta)):
        if li in frozen or not lat['link_plaquettes'][li]: continue
        sr, si = 0.0, 0.0
        for pi, sign_l in lat['link_plaquettes'][li]:
            omega = sum(sj * theta[lj] for lj, sj in lat['plaq_links'][pi] if lj != li)
            sr += np.cos(sign_l * omega)
            si -= np.sin(sign_l * omega)
        theta[li] = np.arctan2(si, sr)

def cool_monopole(theta, lat, beta, frozen_links, max_sweeps=2000, tol=1e-12):
    frozen = set(frozen_links) if frozen_links else set()
    S_prev = compute_action(theta, lat['plaq_links'], beta)
    for sweep in range(1, max_sweeps + 1):
        cooling_sweep(theta, lat, beta, frozen)
        S = compute_action(theta, lat['plaq_links'], beta)
        if abs(S - S_prev) < tol * abs(S_prev + 1e-30): break
        S_prev = S
    Q = compute_topo_charge(theta, lat['plaq_links'])
    return S, Q


# =====================================================================
# PART 2-3: BUILD HESSIAN MATRICES
# =====================================================================

def build_hessian(lat, theta, beta):
    """Build the exact Hessian H_{ij} = d^2S/dtheta_i dtheta_j.

    H_{ij} = beta * sum_{plaq p containing links i,j} cos(F_p) * s_i(p) * s_j(p)
    """
    N_links = lat['N_links']
    H = lil_matrix((N_links, N_links), dtype=np.float64)

    for pi, pl in enumerate(lat['plaq_links']):
        F = compute_flux(theta, pl)
        cF = np.cos(F)
        # Each pair of links in this plaquette contributes
        for a_idx in range(len(pl)):
            li_a, si_a = pl[a_idx]
            for b_idx in range(len(pl)):
                li_b, si_b = pl[b_idx]
                H[li_a, li_b] += beta * cF * si_a * si_b

    H_csr = csr_matrix(H)
    return H_csr


def build_hessian_vacuum(lat, beta):
    """Hessian at vacuum: all F_p = 0, so cos(F_p) = 1."""
    theta_vac = np.zeros(lat['N_links'])
    return build_hessian(lat, theta_vac, beta)


# =====================================================================
# PART 4: LOG-DETERMINANT COMPUTATION
# =====================================================================

def compute_log_det(H_csr, mu_reg=MU_REG, label=""):
    """Compute log|det(H + mu^2 * I)| using sparse LU or dense slogdet.

    Returns: log_abs_det, n_negative (number of negative eigenvalues),
             n_zero (near-zero eigenvalues before regulation)
    """
    N = H_csr.shape[0]
    log(f"    {label}: {N}x{N} matrix, {H_csr.nnz} nonzeros")

    # Add regulator to diagonal
    H_reg = H_csr.copy()
    H_reg.setdiag(H_reg.diagonal() + mu_reg)

    # Try sparse LU first
    try:
        t0 = time.time()
        lu = splu(H_reg.tocsc())
        # log|det| = sum of log|diag(U)|
        diag_U = lu.U.diagonal()
        log_abs = np.sum(np.log(np.abs(diag_U)))
        n_neg = np.sum(diag_U < 0)
        # Correct for permutation sign
        # splu does PA = LU, so det(A) = det(P)^{-1} * prod(diag(U))
        # For log|det|, |det(P)| = 1, so no correction needed.
        log(f"      Sparse LU: {time.time()-t0:.1f}s, log|det| = {log_abs:.4f}, "
            f"n_negative = {n_neg}")
        return log_abs, int(n_neg)
    except Exception as e:
        log(f"      Sparse LU failed: {e}")

    # Fall back to dense slogdet
    if N <= 15000:
        try:
            t0 = time.time()
            H_dense = H_reg.toarray()
            sign, logdet = np.linalg.slogdet(H_dense)
            n_neg = 0 if sign > 0 else 1  # approximate
            log(f"      Dense slogdet: {time.time()-t0:.1f}s, sign={sign}, "
                f"log|det| = {logdet:.4f}")
            del H_dense
            return logdet, n_neg
        except Exception as e:
            log(f"      Dense slogdet failed: {e}")

    log(f"      FAILED to compute log|det|")
    return None, None


def count_zero_modes(H_csr, tol=1e-8):
    """Count near-zero eigenvalues of H using a few smallest eigenvalues."""
    from scipy.sparse.linalg import eigsh
    N = H_csr.shape[0]
    n_eig = min(50, N - 2)
    try:
        evals = eigsh(H_csr.astype(float), k=n_eig, which='SM',
                       return_eigenvectors=False)
        n_zero = np.sum(np.abs(evals) < tol)
        n_neg = np.sum(evals < -tol)
        log(f"      Smallest {n_eig} eigenvalues: "
            f"[{', '.join(f'{e:.6f}' for e in sorted(evals)[:10])}]")
        log(f"      Near-zero (|e|<{tol}): {n_zero}, Negative: {n_neg}")
        return int(n_zero), int(n_neg), sorted(evals.tolist())
    except Exception as e:
        log(f"      eigsh failed: {e}")
        return None, None, []


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("FCC FLUCTUATION DETERMINANT -- EXACT PREFACTOR")
    log("=" * 72)
    log(f"  beta = {BETA_FCC:.4f}, g^2 = {G_SQ:.6f}")
    log(f"  Regulator mu^2 = {MU_REG}")
    log(f"  S0 target = {S0_TARGET}")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'beta': BETA_FCC, 'g_sq': G_SQ,
            'mu_reg': MU_REG, 'S0_target': S0_TARGET,
        },
        'lattice_sizes': {},
    }

    # =========================================================
    # Run for each lattice size
    # =========================================================
    for N_lat in [6, 8]:
        log(f"\n{'='*72}")
        log(f"  LATTICE N = {N_lat}")
        log(f"{'='*72}")

        # ── Part 1: Build lattice and monopole ──
        log(f"\n  Part 1: Lattice and monopole construction")
        lat = build_fcc_gauge(N_lat)
        N_nodes = lat['N_nodes']; N_links = lat['N_links']
        N_plaq = lat['N_plaq']
        log(f"    Nodes: {N_nodes}, Links: {N_links}, Plaquettes: {N_plaq}")

        # Find centre node
        centre_pos = np.array([lat['box']/2]*3)
        dists = np.sqrt(np.sum((lat['pos'] - centre_pos)**2, axis=1))
        centre_idx = int(np.argmin(dists))

        # Construct and cool monopole
        theta_mono, tet, face_pis = construct_monopole(lat, centre_idx)
        if theta_mono is None:
            log(f"    Monopole construction failed!")
            continue

        # Frozen links = the 3 links of the Dirac string face
        frozen = [li for li, _ in lat['plaq_links'][face_pis[0]]]
        log(f"    Tetrahedron: {tet}")
        log(f"    Frozen links: {frozen}")

        Q_init = compute_topo_charge(theta_mono, lat['plaq_links'])
        S_init = compute_action(theta_mono, lat['plaq_links'], BETA_FCC)
        log(f"    Before cooling: S = {S_init:.4f}, Q = {Q_init:.4f}")

        S_cooled, Q_cooled = cool_monopole(theta_mono, lat, BETA_FCC, frozen)
        log(f"    After cooling:  S = {S_cooled:.4f}, Q = {Q_cooled:.4f}")
        log(f"    S0 = {S_cooled:.4f} (target {S0_TARGET})")

        # Store plaquette fluxes
        fluxes = np.array([compute_flux(theta_mono, pl) for pl in lat['plaq_links']])
        n_nonzero_flux = np.sum(np.abs(fluxes) > 0.01)
        log(f"    Non-zero fluxes: {n_nonzero_flux}/{N_plaq}")
        log(f"    Max |flux|: {np.max(np.abs(fluxes)):.4f}")

        # ── Part 2: Hessian at monopole ──
        log(f"\n  Part 2: Hessian at monopole")
        t0 = time.time()
        H_mono = build_hessian(lat, theta_mono, BETA_FCC)
        log(f"    Built H_mono in {time.time()-t0:.1f}s")
        # Verify symmetry
        diff = H_mono - H_mono.T
        log(f"    Symmetry check: ||H - H^T|| = {np.max(np.abs(diff)):.2e}")

        # ── Part 3: Hessian at vacuum ──
        log(f"\n  Part 3: Hessian at vacuum")
        t0 = time.time()
        H_vac = build_hessian_vacuum(lat, BETA_FCC)
        log(f"    Built H_vac in {time.time()-t0:.1f}s")

        # ── Eigenvalue analysis ──
        log(f"\n  Part 4a: Zero-mode analysis")
        log(f"    Vacuum Hessian:")
        nz_vac, nn_vac, evals_vac = count_zero_modes(H_vac)
        log(f"    Monopole Hessian:")
        nz_mono, nn_mono, evals_mono = count_zero_modes(H_mono)

        # ── Log-determinant ──
        log(f"\n  Part 4b: Log-determinant computation")
        log_det_vac, n_neg_vac = compute_log_det(H_vac, MU_REG, "H_vac")
        log_det_mono, n_neg_mono = compute_log_det(H_mono, MU_REG, "H_mono")

        if log_det_vac is not None and log_det_mono is not None:
            log_det_ratio = log_det_vac - log_det_mono
            det_ratio = np.exp(log_det_ratio)
            log(f"\n    log|det(H_vac)| = {log_det_vac:.4f}")
            log(f"    log|det(H_mono)| = {log_det_mono:.4f}")
            log(f"    log(det ratio) = {log_det_ratio:.4f}")
            log(f"    det ratio = {det_ratio:.6e}")
            log(f"    sqrt(det ratio) = {np.sqrt(det_ratio):.6e}")

            # Subtract regulator contribution from zero modes
            if nz_vac is not None and nz_mono is not None:
                # Each regulated zero mode contributes log(mu_reg)
                delta_zero = nz_vac - nz_mono
                log_det_ratio_corrected = log_det_ratio - delta_zero * np.log(MU_REG)
                log(f"\n    Zero mode correction:")
                log(f"      n_zero(vac) = {nz_vac}, n_zero(mono) = {nz_mono}")
                log(f"      delta = {delta_zero}")
                log(f"      Correction: {-delta_zero * np.log(MU_REG):.4f}")
                log(f"      Corrected log ratio = {log_det_ratio_corrected:.4f}")
                log(f"      Corrected det ratio = {np.exp(log_det_ratio_corrected):.6e}")
            else:
                log_det_ratio_corrected = log_det_ratio

            # ── Part 5: Assemble prefactor and mass ──
            log(f"\n  Part 5: Prefactor and mass")

            # The Polyakov formula for the mass gap:
            # m^2 = 8 pi g^2 * n_mono
            # n_mono = A * exp(-S0)
            # A = (S0/(2pi))^{3/2} * sqrt(det'(H_vac)/|det'(H_mono)|) * (1/(2pi))
            #   * sqrt(|lambda_neg|/(2pi))  [if there's a negative mode]
            # For compact U(1): lambda_neg ~ S0 (the unstable mode)

            sqrt_det = np.sqrt(np.exp(min(log_det_ratio_corrected, 500)))
            S0 = S_cooled

            # Translational zero modes: (S0/(2pi))^(d/2) where d=3
            trans_factor = (S0 / (2*np.pi))**(1.5)

            # Negative mode: |lambda_neg|/(2pi)
            # The negative eigenvalue (if any) from the monopole
            if nn_mono and nn_mono > 0 and evals_mono:
                neg_evals = [e for e in evals_mono if e < -1e-8]
                if neg_evals:
                    lambda_neg = abs(neg_evals[0])
                else:
                    lambda_neg = S0  # fallback: use S0 as estimate
            else:
                lambda_neg = S0

            neg_factor = np.sqrt(lambda_neg / (2*np.pi))

            # Full prefactor
            A = trans_factor * sqrt_det * neg_factor / (2*np.pi)
            log(f"    S0 = {S0:.4f}")
            log(f"    Translational factor (S0/2pi)^1.5 = {trans_factor:.4f}")
            log(f"    sqrt(det ratio) = {sqrt_det:.6e}")
            log(f"    |lambda_neg| = {lambda_neg:.4f}")
            log(f"    Negative mode factor = {neg_factor:.4f}")
            log(f"    Full prefactor A = {A:.6e}")

            # Fugacity
            fugacity = A * np.exp(-S0)
            log(f"    Fugacity = A * exp(-S0) = {fugacity:.6e}")

            # Debye mass
            m_sq = 8 * np.pi * G_SQ * 2 * fugacity
            if m_sq > 0:
                m_lat = np.sqrt(m_sq)
            else:
                m_lat = 0

            log(f"    m^2 = 8 pi g^2 * 2n = {m_sq:.6e}")
            log(f"    m (lattice units) = {m_lat:.6e}")

            # Physical mass (if a = L_Planck)
            m_phys = m_lat * M_PLANCK_MEV
            m_T1u = m_phys * T1U_FACTOR
            log(f"    m_physical = {m_phys:.6e} MeV")
            log(f"    m_T1u = {m_T1u:.6e} MeV")
            log(f"    m_T1u / m_e = {m_T1u / M_ELECTRON:.6e}")

            # What det ratio gives m_e?
            # m_e = m_lat(target) * M_Planck
            # m_lat(target) = m_e / M_Planck = 0.511 / 1.221e22 = 4.19e-23
            # m_lat^2 = 16 pi g^2 * A(target) * exp(-S0)
            # A(target) = m_lat^2 / (16 pi g^2 * exp(-S0))
            m_lat_target = M_ELECTRON / M_PLANCK_MEV
            A_target = m_lat_target**2 / (16 * np.pi * G_SQ * np.exp(-S0))
            log(f"\n    For m_e = {M_ELECTRON} MeV:")
            log(f"      Need A = {A_target:.6e}")
            log(f"      Got  A = {A:.6e}")
            log(f"      Ratio A_computed/A_needed = {A/A_target:.6e}")

        else:
            log_det_ratio = None; sqrt_det = None; A = None

        # Store results
        lat_res = {
            'N': N_lat, 'N_nodes': N_nodes, 'N_links': N_links, 'N_plaq': N_plaq,
            'S0_cooled': float(S_cooled), 'Q_cooled': float(Q_cooled),
            'n_nonzero_flux': int(n_nonzero_flux),
            'max_flux': float(np.max(np.abs(fluxes))),
            'nz_vac': nz_vac, 'nz_mono': nz_mono,
            'nn_vac': nn_vac, 'nn_mono': nn_mono,
            'evals_vac_small': evals_vac[:20] if evals_vac else [],
            'evals_mono_small': evals_mono[:20] if evals_mono else [],
            'log_det_vac': float(log_det_vac) if log_det_vac is not None else None,
            'log_det_mono': float(log_det_mono) if log_det_mono is not None else None,
            'log_det_ratio': float(log_det_ratio) if log_det_ratio is not None else None,
            'n_neg_vac': n_neg_vac, 'n_neg_mono': n_neg_mono,
            'prefactor_A': float(A) if A is not None else None,
        }
        results['lattice_sizes'][str(N_lat)] = lat_res

    # =========================================================
    # SUMMARY
    # =========================================================
    log(f"\n{'='*72}")
    log("SUMMARY")
    log(f"{'='*72}")

    log(f"\n  {'N':>4s} {'N_links':>8s} {'S0':>10s} {'n_zero_v':>9s} {'n_zero_m':>9s} "
        f"{'n_neg':>6s} {'log(R)':>10s} {'A':>12s}")
    log(f"  {'-'*4} {'-'*8} {'-'*10} {'-'*9} {'-'*9} {'-'*6} {'-'*10} {'-'*12}")

    for N_str in sorted(results['lattice_sizes'].keys(), key=int):
        r = results['lattice_sizes'][N_str]
        nzv = str(r.get('nz_vac', '?'))
        nzm = str(r.get('nz_mono', '?'))
        nnm = str(r.get('nn_mono', '?'))
        lr = f"{r['log_det_ratio']:.4f}" if r.get('log_det_ratio') is not None else '?'
        A_str = f"{r['prefactor_A']:.4e}" if r.get('prefactor_A') is not None else '?'
        log(f"  {r['N']:>4d} {r['N_links']:>8d} {r['S0_cooled']:>10.4f} "
            f"{nzv:>9s} {nzm:>9s} {nnm:>6s} {lr:>10s} {A_str:>12s}")

    # Final mass prediction from largest lattice
    keys = sorted(results['lattice_sizes'].keys(), key=int)
    final = results['lattice_sizes'][keys[-1]]
    if final.get('prefactor_A') is not None:
        A_final = final['prefactor_A']
        S0_final = final['S0_cooled']
        fug = A_final * np.exp(-S0_final)
        m2 = 16 * np.pi * G_SQ * fug
        m_lat = np.sqrt(max(m2, 0))
        m_phys = m_lat * M_PLANCK_MEV
        m_t1u = m_phys * T1U_FACTOR

        log(f"\n  BOTTOM LINE:")
        log(f"    m_T1u = {m_t1u:.6e} MeV")
        log(f"    m_T1u / m_electron = {m_t1u / M_ELECTRON:.6e}")

        if abs(m_t1u / M_ELECTRON - 1.0) < 0.1:
            log(f"    *** ELECTRON MASS DERIVED TO {abs(m_t1u/M_ELECTRON - 1)*100:.1f}% ***")
        elif abs(m_t1u / M_ELECTRON - 2.05) < 0.3:
            log(f"    Still ~2x electron mass (same as textbook)")
            log(f"    Factor needed in sqrt(det ratio): "
                f"{(M_ELECTRON/m_t1u)**2:.4f}")
        else:
            log(f"    Neither ~1x nor ~2x electron mass")
            log(f"    The prefactor gives a different mass scale")
    else:
        log(f"\n  BOTTOM LINE: determinant computation failed")

    # Save
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return jsonify(obj.tolist())
        return obj

    results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'fcc_fluctuation_determinant.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
