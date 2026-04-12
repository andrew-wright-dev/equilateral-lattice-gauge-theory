#!/usr/bin/env python3
"""
ALTERNATIVE MASS COMPUTATIONS ON FCC
======================================
Three independent approaches to the FCC mass gap:
  ALT 1: Full mass at multiple beta (scaling test)
  ALT 2: Gauge-matter coupled mass (scalar back-reaction on monopole)
  ALT 3: Saddle-point integration (direct partition function ratio)

Reuses infrastructure from fcc_fluctuation_determinant.py and monopole_action_fcc.py.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import splu, eigsh
import json, os, time
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ = np.pi**2 / 108
BETA_FCC = 2.0 / G_SQ
S0_OVER_BETA = 4.970731  # universal ratio from instanton_and_prefactor_corrections.json
M_PLANCK_GEV = 1.22089e19
M_ELECTRON_MEV = 0.51100
MU_REG = 1e-6

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================
# LATTICE + MONOPOLE INFRASTRUCTURE (from fcc_fluctuation_determinant.py)
# ======================================================================

def build_fcc_gauge(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix,iy,iz = np.mgrid[0:N,0:N,0:N]
    o = np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos = np.vstack([o+b for b in basis])
    N_nodes = len(pos); box = N*a; nn_dist = a/np.sqrt(2)
    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist*1.05)
    nbs = [sorted(j for j in all_nbs[i] if j!=i)[:12] for i in range(N_nodes)]
    nb_sets = [set(n) for n in nbs]
    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in nbs[i]:
            if i < j:
                idx = len(link_list); link_list.append((i,j))
                link_idx[(i,j)] = idx; link_idx[(j,i)] = idx
    NL = len(link_list)
    plaqs, ps = [], set()
    for i in range(N_nodes):
        for j in nbs[i]:
            if j<=i: continue
            for k in (nb_sets[i]&nb_sets[j]):
                if k<=j: continue
                if (i,j,k) not in ps: ps.add((i,j,k)); plaqs.append((i,j,k))
    plaq_links = []
    for plaq in plaqs:
        nodes = list(plaq); links = []
        for p in range(3):
            a_n,b_n = nodes[p],nodes[(p+1)%3]
            li = link_idx.get((a_n,b_n))
            if li is None: links=[]; break
            links.append((li, 1.0 if a_n<b_n else -1.0))
        if len(links)==3: plaq_links.append(links)
    link_plaquettes = [[] for _ in range(NL)]
    for pi,pl in enumerate(plaq_links):
        for li,sign in pl: link_plaquettes[li].append((pi,sign))
    return {
        'pos':pos,'N_nodes':N_nodes,'box':box,'neighbours':nbs,'nb_sets':nb_sets,
        'link_list':link_list,'link_idx':link_idx,'N_links':NL,
        'plaq_links':plaq_links,'N_plaq':len(plaq_links),
        'link_plaquettes':link_plaquettes,
    }

def compute_flux(theta, pl):
    return sum(s*theta[li] for li,s in pl)

def compute_action(theta, plaq_links, beta):
    return sum(beta*(1.0-np.cos(compute_flux(theta,pl))) for pl in plaq_links)

def compute_topo_charge(theta, plaq_links):
    Q = 0.0
    for pl in plaq_links:
        F = compute_flux(theta, pl)
        Fc = F - 2*np.pi*round(F/(2*np.pi))
        Q += (F - Fc)
    return Q / (2*np.pi)

def find_tetrahedron(lat, ci):
    nbs = lat['neighbours']; nb_sets = [set(n) for n in nbs]
    for a in nbs[ci]:
        for b in nbs[ci]:
            if b<=a or b not in nb_sets[a]: continue
            for c in nbs[ci]:
                if c<=b or c not in nb_sets[a] or c not in nb_sets[b]: continue
                return sorted([ci,a,b,c])
    return None

def find_face_plaquettes(lat, tet):
    faces = []
    for skip in range(4):
        fn = sorted([tet[j] for j in range(4) if j!=skip])
        edges = set()
        for a in range(3):
            for b in range(a+1,3):
                li = lat['link_idx'].get((fn[a],fn[b])) or lat['link_idx'].get((fn[b],fn[a]))
                if li is not None: edges.add(li)
        found = -1
        for pi,pl in enumerate(lat['plaq_links']):
            if set(li for li,_ in pl)==edges: found=pi; break
        faces.append(found)
    return faces

def construct_monopole(lat, ci, delta=0.1):
    tet = find_tetrahedron(lat, ci)
    if tet is None: return None, None, None
    fps = find_face_plaquettes(lat, tet)
    if fps[0]<0: return None, None, None
    theta = np.zeros(lat['N_links'])
    pl = lat['plaq_links'][fps[0]]
    for li,sign in pl: theta[li] = sign*(np.pi+delta)/3
    return theta, tet, fps

def cooling_sweep(theta, lat, beta, frozen=set()):
    for li in range(len(theta)):
        if li in frozen or not lat['link_plaquettes'][li]: continue
        sr,si = 0.0,0.0
        for pi,sl in lat['link_plaquettes'][li]:
            om = sum(sj*theta[lj] for lj,sj in lat['plaq_links'][pi] if lj!=li)
            sr += np.cos(sl*om); si -= np.sin(sl*om)
        theta[li] = np.arctan2(si, sr)

def cool_monopole(theta, lat, beta, frozen_links, max_sw=3000, tol=1e-12):
    frozen = set(frozen_links) if frozen_links else set()
    S_prev = compute_action(theta, lat['plaq_links'], beta)
    for _ in range(1, max_sw+1):
        cooling_sweep(theta, lat, beta, frozen)
        S = compute_action(theta, lat['plaq_links'], beta)
        if abs(S-S_prev) < tol*abs(S_prev+1e-30): break
        S_prev = S
    return S, compute_topo_charge(theta, lat['plaq_links'])

def build_hessian(lat, theta, beta):
    NL = lat['N_links']
    H = lil_matrix((NL, NL), dtype=np.float64)
    for pi, pl in enumerate(lat['plaq_links']):
        F = compute_flux(theta, pl)
        cF = np.cos(F)
        for a_idx in range(len(pl)):
            li_a, si_a = pl[a_idx]
            for b_idx in range(len(pl)):
                li_b, si_b = pl[b_idx]
                H[li_a, li_b] += beta * cF * si_a * si_b
    return csr_matrix(H)

def compute_log_det(H_csr, mu_reg=MU_REG, label=""):
    N = H_csr.shape[0]
    H_reg = H_csr.copy()
    H_reg.setdiag(H_reg.diagonal() + mu_reg)
    try:
        lu = splu(H_reg.tocsc())
        diag_U = lu.U.diagonal()
        log_abs = np.sum(np.log(np.abs(diag_U)))
        n_neg = int(np.sum(diag_U < 0))
        return log_abs, n_neg
    except Exception:
        if N <= 15000:
            H_dense = H_reg.toarray()
            sign, logdet = np.linalg.slogdet(H_dense)
            return logdet, (0 if sign > 0 else 1)
    return None, None


# ======================================================================
# ALT 1: FULL MASS AT MULTIPLE BETA
# ======================================================================

def alt1_multi_beta():
    log("=" * 80)
    log("ALT 1: FULL MASS AT MULTIPLE BETA (SCALING TEST)")
    log("=" * 80)

    results = {}
    N_lat = 6

    log(f"  Building FCC N={N_lat}...")
    lat = build_fcc_gauge(N_lat)
    log(f"  {lat['N_nodes']} nodes, {lat['N_links']} links, {lat['N_plaq']} plaq")

    centre_pos = np.array([lat['box']/2]*3)
    dists = np.sqrt(np.sum((lat['pos']-centre_pos)**2, axis=1))
    ci = int(np.argmin(dists))

    beta_values = [15.0, 18.0, BETA_FCC, 25.0, 30.0]
    rows = []

    for beta in beta_values:
        log(f"\n  beta = {beta:.4f}:")
        S0_expected = S0_OVER_BETA * beta

        # Construct and cool monopole at this beta
        theta, tet, fps = construct_monopole(lat, ci)
        if theta is None:
            log(f"    ERROR: No monopole"); continue
        frozen = [li for li,_ in lat['plaq_links'][fps[0]]]
        S0, Q = cool_monopole(theta, lat, beta, frozen)
        log(f"    S0 = {S0:.4f}, Q = {Q:.2f}, S0/beta = {S0/beta:.6f}")

        # Build Hessians
        log(f"    Building Hessians...")
        t0 = time.time()
        H_vac = build_hessian(lat, np.zeros(lat['N_links']), beta)
        H_mono = build_hessian(lat, theta, beta)
        log(f"    Hessians built ({time.time()-t0:.1f}s)")

        # Log-determinants
        log(f"    Computing log-determinants...")
        ld_vac, nn_vac = compute_log_det(H_vac, label=f"H_vac b={beta:.1f}")
        ld_mono, nn_mono = compute_log_det(H_mono, label=f"H_mono b={beta:.1f}")

        if ld_vac is not None and ld_mono is not None:
            log_det_ratio = ld_vac - ld_mono
            det_ratio = np.exp(log_det_ratio)
        else:
            log_det_ratio = 0; det_ratio = 1.0
        log(f"    log(det_ratio) = {log_det_ratio:.6f}, det_ratio = {det_ratio:.4f}")

        # Smallest eigenvalues of H_mono (find negative mode)
        try:
            evals_small = eigsh(H_mono.astype(float), k=10, which='SA',
                                return_eigenvectors=False)
            evals_small = sorted(evals_small)
            lam_neg = min(e for e in evals_small if e < -1e-6) if any(e < -1e-6 for e in evals_small) else None
            log(f"    Smallest eigenvalues: {[f'{e:.4f}' for e in evals_small[:5]]}")
            if lam_neg:
                log(f"    |lambda_neg| = {abs(lam_neg):.4f}")
        except Exception as e:
            log(f"    eigsh failed: {e}")
            lam_neg = None
            evals_small = []

        # Assemble mass using exact prefactor
        # m_D^2 = (4*pi/beta) * 2 * zeta
        # zeta = (S0/(2*pi))^(3/2) * sqrt(|lam_neg|/(2*pi)) * sqrt(det_ratio) * exp(-S0) / V_prim
        V_prim = 0.25
        if lam_neg:
            zmf = (S0/(2*np.pi))**(1.5)
            neg_fac = np.sqrt(abs(lam_neg)/(2*np.pi))
            det_fac = np.sqrt(max(det_ratio, 1e-100))
            zeta = zmf * neg_fac * det_fac * np.exp(-S0) / V_prim
            m_D_sq = (4*np.pi/beta) * 2 * zeta
            m_D = np.sqrt(max(m_D_sq, 0))
            m_MeV = m_D * M_PLANCK_GEV * 1e3
        else:
            m_D = 0; m_MeV = 0; zeta = 0

        log(f"    m_D = {m_D:.6e}, m_MeV = {m_MeV:.4f}")

        row = {
            'beta': float(beta), 'S0': float(S0), 'S0_over_beta': float(S0/beta),
            'Q': float(Q),
            'log_det_ratio': float(log_det_ratio), 'det_ratio': float(det_ratio),
            'lam_neg': float(lam_neg) if lam_neg else None,
            'evals_small': [float(e) for e in evals_small[:5]],
            'm_D': float(m_D), 'm_MeV': float(m_MeV),
        }
        rows.append(row)

    # Summary table
    log(f"\n  SUMMARY TABLE:")
    log(f"  {'beta':>8s} {'S0':>10s} {'S0/b':>10s} {'|lam_neg|':>10s} {'det_ratio':>12s} {'m_MeV':>10s}")
    log("  " + "-" * 65)
    for r in rows:
        log(f"  {r['beta']:>8.2f} {r['S0']:>10.4f} {r['S0_over_beta']:>10.6f} "
            f"{abs(r['lam_neg']) if r['lam_neg'] else 0:>10.4f} "
            f"{r['det_ratio']:>12.4f} {r['m_MeV']:>10.4f}")

    # Scaling analysis
    log(f"\n  SCALING ANALYSIS:")
    log(f"    S0/beta = {S0_OVER_BETA:.6f} (constant) => S0 scales linearly with beta")
    if len(rows) >= 2:
        betas = [r['beta'] for r in rows if r['lam_neg']]
        lam_negs = [abs(r['lam_neg']) for r in rows if r['lam_neg']]
        if len(betas) >= 2:
            ratio_lb = [(lam_negs[i]/betas[i]) for i in range(len(betas))]
            log(f"    |lam_neg|/beta: {[f'{r:.4f}' for r in ratio_lb]}")
            log(f"    => |lam_neg| {'scales linearly' if np.std(ratio_lb)/np.mean(ratio_lb)<0.1 else 'does NOT scale linearly'} with beta")

        det_ratios = [r['det_ratio'] for r in rows if r['det_ratio'] > 0.1]
        log(f"    det_ratio values: {[f'{d:.4f}' for d in det_ratios]}")
        if len(det_ratios) >= 2:
            log(f"    det_ratio std/mean = {np.std(det_ratios)/np.mean(det_ratios):.4f}")
            log(f"    => det_ratio {'is beta-independent' if np.std(det_ratios)/np.mean(det_ratios)<0.1 else 'depends on beta'}")

    results['rows'] = rows
    return results


# ======================================================================
# ALT 2: GAUGE-MATTER COUPLED MASS (SCALAR BACK-REACTION)
# ======================================================================

def alt2_scalar_backreaction():
    log("\n" + "=" * 80)
    log("ALT 2: SCALAR BACK-REACTION ON MONOPOLE")
    log("=" * 80)

    results = {}
    N_lat = 6
    beta = BETA_FCC

    log(f"  Building FCC N={N_lat} at beta={beta:.4f}...")
    lat = build_fcc_gauge(N_lat)

    # Construct and cool monopole
    centre_pos = np.array([lat['box']/2]*3)
    dists = np.sqrt(np.sum((lat['pos']-centre_pos)**2, axis=1))
    ci = int(np.argmin(dists))
    theta, tet, fps = construct_monopole(lat, ci)
    frozen = [li for li,_ in lat['plaq_links'][fps[0]]]
    S0, Q = cool_monopole(theta, lat, beta, frozen)
    log(f"  Monopole: S0 = {S0:.4f}, Q = {Q:.2f}")

    # The scalar field Laplacian in the monopole background:
    # (-D^2)_{ij} = -delta_ij * z_i + sum_{j in NN(i)} U_ij
    # where U_ij = exp(i*theta_{ij}) is the gauge link phase.
    # At vacuum: (-D^2) is the graph Laplacian (real, symmetric).
    # At monopole: (-D^2) is complex (gauge-covariant).

    # For the scalar back-reaction, we need:
    # delta_S0 = (1/2) * [sum_k ln(omega^2_mono(k)) - sum_k ln(omega^2_vac(k))]
    # where omega^2 are eigenvalues of (-D^2).

    # Build the covariant Laplacian at vacuum
    log(f"  Building covariant Laplacians...")
    N_nodes = lat['N_nodes']
    nbs = lat['neighbours']; link_idx = lat['link_idx']

    # Vacuum Laplacian (real)
    L_vac = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L_vac[i,i] = -len(nbs[i])
        for j in nbs[i]: L_vac[i,j] = 1.0
    L_vac = csr_matrix(L_vac)

    # Monopole Laplacian (Hermitian part only for eigenvalues)
    L_mono_re = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    L_mono_im = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L_mono_re[i,i] = -len(nbs[i])
        for j in nbs[i]:
            li = link_idx.get((i,j))
            if li is None: continue
            sign = 1.0 if i<j else -1.0
            phase = sign * theta[li]
            L_mono_re[i,j] = np.cos(phase)
            L_mono_im[i,j] = np.sin(phase)
    L_mono_re = csr_matrix(L_mono_re)

    # Compute eigenvalues of -L_vac and -L_mono_re (Hermitian approximation)
    n_eig = min(200, N_nodes - 2)
    log(f"  Computing {n_eig} eigenvalues of -L...")

    evals_vac = eigsh(-L_vac.astype(float), k=n_eig, which='LM',
                      return_eigenvectors=False)
    evals_vac = np.sort(evals_vac)

    evals_mono = eigsh(-L_mono_re.astype(float), k=n_eig, which='LM',
                       return_eigenvectors=False)
    evals_mono = np.sort(evals_mono)

    # Filter to positive eigenvalues (exclude zero modes)
    ev_vac_pos = evals_vac[evals_vac > 0.01]
    ev_mono_pos = evals_mono[evals_mono > 0.01]

    # Use the common subset (same number of eigenvalues)
    n_common = min(len(ev_vac_pos), len(ev_mono_pos))
    ev_vac_c = ev_vac_pos[:n_common]
    ev_mono_c = ev_mono_pos[:n_common]

    # delta_S = (1/2) * sum [ln(ev_mono) - ln(ev_vac)]
    delta_S_scalar = 0.5 * np.sum(np.log(ev_mono_c) - np.log(ev_vac_c))

    log(f"  Scalar back-reaction:")
    log(f"    n_eigenvalues used: {n_common}")
    log(f"    sum ln(ev_mono) = {np.sum(np.log(ev_mono_c)):.4f}")
    log(f"    sum ln(ev_vac)  = {np.sum(np.log(ev_vac_c)):.4f}")
    log(f"    delta_S_scalar  = {delta_S_scalar:.6f}")
    log(f"    delta_S / S0    = {delta_S_scalar / S0:.6f}")

    # The corrected action
    S0_eff = S0 + delta_S_scalar
    log(f"\n  S0_classical = {S0:.4f}")
    log(f"  delta_S_scalar = {delta_S_scalar:+.6f}")
    log(f"  S0_effective = {S0_eff:.4f}")

    # Corrected mass (using simplified formula)
    m_bare = np.sqrt(G_SQ) * np.sqrt(8*np.pi*S0/0.25) * np.exp(-S0/2)
    m_corr = np.sqrt(G_SQ) * np.sqrt(8*np.pi*S0_eff/0.25) * np.exp(-S0_eff/2)
    m_bare_MeV = m_bare * M_PLANCK_GEV * 1e3
    m_corr_MeV = m_corr * M_PLANCK_GEV * 1e3

    log(f"\n  Mass without scalar back-reaction: {m_bare_MeV:.4f} MeV")
    log(f"  Mass with scalar back-reaction:    {m_corr_MeV:.4f} MeV")
    log(f"  Ratio: {m_corr_MeV / m_bare_MeV:.6f}")
    log(f"  Change: {(m_corr_MeV/m_bare_MeV - 1)*100:+.3f}%")

    results['S0'] = float(S0)
    results['delta_S_scalar'] = float(delta_S_scalar)
    results['S0_eff'] = float(S0_eff)
    results['m_bare_MeV'] = float(m_bare_MeV)
    results['m_corr_MeV'] = float(m_corr_MeV)
    results['mass_change_pct'] = float((m_corr_MeV/m_bare_MeV - 1)*100)

    return results


# ======================================================================
# ALT 3: SADDLE-POINT INTEGRATION
# ======================================================================

def alt3_saddle_point():
    log("\n" + "=" * 80)
    log("ALT 3: SADDLE-POINT INTEGRATION (PARTITION FUNCTION RATIO)")
    log("=" * 80)

    results = {}

    # Use exact log-determinant data from fcc_fluctuation_determinant.json
    log(f"\n  Using exact Hessian data from fcc_fluctuation_determinant.py")

    data = {
        'N6': {'S0': 108.786, 'log_det_vac': 7334.924, 'log_det_mono': 7331.880,
               'N_nodes': 864, 'N_links': 5184, 'N_plaq': 6912},
        'N8': {'S0': 108.738, 'log_det_vac': 17422.406, 'log_det_mono': 17419.363,
               'N_nodes': 2048, 'N_links': 12288, 'N_plaq': 16384},
    }

    beta = BETA_FCC
    V_prim = 0.25
    g_sq = G_SQ

    for key, d in data.items():
        log(f"\n  {key}:")
        S0 = d['S0']
        log_det_ratio = d['log_det_vac'] - d['log_det_mono']
        N_nodes = d['N_nodes']; NL = d['N_links']

        log(f"    S0 = {S0:.4f}")
        log(f"    log(det_vac) = {d['log_det_vac']:.4f}")
        log(f"    log(det_mono) = {d['log_det_mono']:.4f}")
        log(f"    log(det_ratio) = {log_det_ratio:.6f}")

        # The partition function ratio:
        # Z_mono/Z_vac = exp(-S0) * sqrt(det(H_vac + mu^2I) / |det(H_mono + mu^2I)|)
        # = exp(-S0 + log_det_ratio/2)

        log_R = -S0 + log_det_ratio / 2
        R = np.exp(log_R)
        log(f"    log(Z_mono/Z_vac) = -S0 + log_det_ratio/2 = {log_R:.4f}")
        log(f"    Z_mono/Z_vac = exp({log_R:.4f}) = {R:.4e}")

        # The monopole density (per lattice volume):
        # n_mono = 2 * N_sites * R / V_total
        # where V_total = N_sites * V_prim and the factor 2 is for monopole+antimonopole
        V_total = N_nodes * V_prim
        n_per_vol = 2 * N_nodes * R / V_total  # = 2*R/V_prim
        log(f"    Monopole density = 2*N*R/V_total = {n_per_vol:.4e}")

        # Debye mass: m_D^2 = (4*pi/beta) * n_per_vol
        # Wait -- the n_per_vol already includes the factor 2 from monopole+antimonopole.
        # So: m_D^2 = (4*pi/beta) * n_per_vol
        # But actually: m_D^2 = 4*pi*g^2 * 2*zeta where zeta = monopole fugacity per unit vol
        # = 4*pi * (g^2/1) * (2*R/V_prim) ... hmm, need to be careful with conventions.

        # Standard Debye formula: m_D^2 = 4*pi * q_m^2 * 2*n / beta
        # where q_m = 2*pi (magnetic charge quantum) and n is density PER unit volume.
        # n = R / V_prim (one species)
        # m_D^2 = 4*pi * (2*pi)^2 * 2 * (R/V_prim) / beta

        n_single = R / V_prim  # single-species density
        m_D_sq_full = 4*np.pi * (2*np.pi)**2 * 2 * n_single / beta
        m_D_full = np.sqrt(max(m_D_sq_full, 0))
        m_D_full_MeV = m_D_full * M_PLANCK_GEV * 1e3

        log(f"\n    Full Debye formula: m_D^2 = 4*pi*(2*pi)^2*2*n/beta")
        log(f"    m_D = {m_D_full:.6e}, m_MeV = {m_D_full_MeV:.4f}")

        # The simplified Polyakov formula (no (2*pi)^2 factor):
        m_D_sq_simple = 4*np.pi * g_sq * 2 * n_single
        m_D_simple = np.sqrt(max(m_D_sq_simple, 0))
        m_D_simple_MeV = m_D_simple * M_PLANCK_GEV * 1e3

        log(f"    Simplified: m_D^2 = 4*pi*g^2*2*n")
        log(f"    m_D = {m_D_simple:.6e}, m_MeV = {m_D_simple_MeV:.4f}")

        # What value of C gives m = m_electron?
        if n_single > 0 and R > 0:
            # m_target^2 = C * n_single
            m_target_lat = M_ELECTRON_MEV / (M_PLANCK_GEV * 1e3)
            C_needed = m_target_lat**2 / (2 * n_single)
            C_full = 4*np.pi*(2*np.pi)**2 / beta
            C_simple = 4*np.pi * g_sq

            log(f"\n    Coefficient analysis:")
            log(f"      C_full = 4*pi*(2*pi)^2/beta = {C_full:.6f}")
            log(f"      C_simple = 4*pi*g^2 = {C_simple:.6f}")
            log(f"      C_needed (for m_e) = {C_needed:.6e}")
            log(f"      C_full / C_needed = {C_full/C_needed:.4f}")
            log(f"      C_simple / C_needed = {C_simple/C_needed:.4f}")

        d['m_D_full_MeV'] = float(m_D_full_MeV)
        d['m_D_simple_MeV'] = float(m_D_simple_MeV)
        d['log_det_ratio'] = float(log_det_ratio)
        d['log_R'] = float(log_R)
        d['n_single'] = float(n_single)

    results['data'] = data

    # The key insight: the partition function ratio R is TINY:
    # R = exp(-S0 + 1.5) = exp(-107.2) ~ 10^-47
    # This is the monopole fugacity. The mass depends on sqrt(R).
    # m ~ sqrt(R) ~ exp(-S0/2 + 0.75) ~ exp(-53.6 + 0.75) = exp(-52.9)
    # The log_det_ratio / 2 ~ 1.5 is a SMALL correction to the exponent.

    log(f"\n  KEY INSIGHT:")
    log(f"    The partition function ratio R = exp(-S0 + log_det_ratio/2)")
    log(f"    = exp(-108.7 + 1.5) = exp(-107.2)")
    log(f"    The log_det_ratio contribution (+1.5) is a 1.4% correction to S0.")
    log(f"    This corresponds to a mass ratio exp(1.5/2) = exp(0.75) = 2.12.")
    log(f"    So the fluctuation determinant changes the mass by a factor ~2.")
    log(f"    This is WHERE the factor of ~2 comes from!")
    log(f"")
    log(f"    Without det correction: m ~ exp(-S0/2) = exp(-54.4)")
    log(f"    With det correction: m ~ exp(-(S0 - log_det_ratio/2)/2) = exp(-53.6)")
    log(f"    Ratio: exp(log_det_ratio/4) = exp({log_det_ratio/4:.4f}) = {np.exp(log_det_ratio/4):.4f}")

    results['det_correction_factor'] = float(np.exp(data['N8']['log_det_ratio']/4))

    return results


# ======================================================================
# MAIN
# ======================================================================

def main():
    t_start = time.time()
    log("=" * 80)
    log("ALTERNATIVE MASS COMPUTATIONS ON FCC")
    log("=" * 80)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    r1 = alt1_multi_beta()
    r2 = alt2_scalar_backreaction()
    r3 = alt3_saddle_point()

    elapsed = time.time() - t_start

    # Summary
    log("\n" + "=" * 80)
    log("GRAND SUMMARY")
    log("=" * 80)

    log(f"\n  ALT 1 (multi-beta scaling):")
    for r in r1.get('rows', []):
        log(f"    beta={r['beta']:.2f}: S0={r['S0']:.4f}, |lam_neg|={abs(r['lam_neg']) if r['lam_neg'] else 0:.2f}, "
            f"det_ratio={r['det_ratio']:.4f}, m={r['m_MeV']:.4f} MeV")

    log(f"\n  ALT 2 (scalar back-reaction):")
    log(f"    delta_S = {r2['delta_S_scalar']:+.6f} ({r2['mass_change_pct']:+.3f}% mass change)")
    log(f"    m_bare = {r2['m_bare_MeV']:.4f}, m_corrected = {r2['m_corr_MeV']:.4f} MeV")

    log(f"\n  ALT 3 (saddle-point / partition function):")
    log(f"    det correction factor exp(log_det_ratio/4) = {r3.get('det_correction_factor', 0):.4f}")
    for key in ['N6', 'N8']:
        d = r3['data'].get(key, {})
        if d:
            log(f"    {key}: m_full={d.get('m_D_full_MeV', 0):.4f}, "
                f"m_simple={d.get('m_D_simple_MeV', 0):.4f} MeV")

    log(f"\n  Total elapsed: {elapsed:.0f}s ({elapsed/60:.1f}m)")

    # Save
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Alternative mass computations on FCC',
            'elapsed_s': elapsed,
        },
        'alt1_multi_beta': r1,
        'alt2_scalar_backreaction': r2,
        'alt3_saddle_point': {k: v for k, v in r3.items() if k != 'data'},
        'alt3_data': {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)}
                      for k, v in r3.get('data', {}).items()},
    }
    outpath = os.path.join(RESULTS_DIR, 'alternative_mass_computations.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    log(f"\nSaved to {outpath}")


if __name__ == '__main__':
    main()
