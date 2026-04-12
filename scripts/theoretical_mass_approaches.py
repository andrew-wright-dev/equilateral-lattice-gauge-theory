#!/usr/bin/env python3
"""
Theoretical Mass Approaches -- First-Principles Derivation
============================================================
Two independent approaches to derive the electron mass on FCC,
tracing every factor from first principles.

Approach 1: Analytical prefactor from the partition function ratio,
            counting every zero mode and eigenvalue explicitly.
Approach 2: Worldline formulation via the gauge-covariant Laplacian
            eigenvalue shift in the monopole background.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, os, time
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ     = np.pi**2 / 108
BETA     = 2.0 / G_SQ
R_T1U    = 1.0646
M_PLANCK = 1.221e19 * 1000  # MeV
M_E      = 0.51099895

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def planck_to_mev(m): return m * M_PLANCK


# ===================================================================
# LATTICE + MONOPOLE (from electron_mass_precision.py)
# ===================================================================
def build_fcc(N):
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    ix,iy,iz = np.mgrid[0:N,0:N,0:N]
    o = np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)
    pos = np.vstack([o+b for b in basis])
    Nn=len(pos); box=float(N)
    tree = cKDTree(pos, boxsize=box)
    anb = tree.query_ball_point(pos, 1.0/np.sqrt(2)*1.05)
    nbs = [sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    nb_s = [set(n) for n in nbs]
    ll, li = [], {}
    for i in range(Nn):
        for j in nbs[i]:
            if i<j: idx=len(ll); ll.append((i,j)); li[(i,j)]=idx; li[(j,i)]=idx
    NL = len(ll)
    pls, ps = [], set()
    for i in range(Nn):
        for j in nbs[i]:
            if j<=i: continue
            for k in (nb_s[i]&nb_s[j]):
                if k<=j: continue
                if (i,j,k) not in ps: ps.add((i,j,k)); pls.append((i,j,k))
    pl_links = []
    for plaq in pls:
        nodes=list(plaq); lks=[]
        for p in range(3):
            a,b=nodes[p],nodes[(p+1)%3]
            l=li.get((a,b))
            if l is None: lks=[]; break
            lks.append((l, 1.0 if a<b else -1.0))
        if len(lks)==3: pl_links.append(lks)
    lp=[[] for _ in range(NL)]
    for pi,pl in enumerate(pl_links):
        for l,s in pl: lp[l].append((pi,s))
    return {'pos':pos,'N_nodes':Nn,'box':box,'neighbours':nbs,'nb_sets':nb_s,
            'link_list':ll,'link_idx':li,'N_links':NL,
            'plaq_links':pl_links,'N_plaq':len(pl_links),'link_plaquettes':lp}

def flux(theta,pl): return sum(s*theta[l] for l,s in pl)
def action(theta,pls,beta): return sum(beta*(1-np.cos(flux(theta,pl))) for pl in pls)
def topo_Q(theta,pls):
    Q=0
    for pl in pls:
        F=flux(theta,pl); Q+=F-(F-2*np.pi*round(F/(2*np.pi)))
    return Q/(2*np.pi)

def build_and_cool_monopole(lat, beta):
    ci = int(np.argmin(np.sum((lat['pos']-lat['box']/2)**2,axis=1)))
    nbs=lat['neighbours']; nb_s=lat['nb_sets']
    tet=None
    for a in nbs[ci]:
        for b in nbs[ci]:
            if b<=a or b not in nb_s[a]: continue
            for c in nbs[ci]:
                if c<=b or c not in nb_s[a] or c not in nb_s[b]: continue
                tet=sorted([ci,a,b,c]); break
            if tet: break
        if tet: break
    fn=sorted([tet[j] for j in range(4) if j!=0])
    edges=set()
    for a in range(3):
        for b in range(a+1,3):
            l=lat['link_idx'].get((fn[a],fn[b]))
            if l is None: l=lat['link_idx'].get((fn[b],fn[a]))
            if l is not None: edges.add(l)
    face_pi=-1
    for pi,pl in enumerate(lat['plaq_links']):
        if set(l for l,_ in pl)==edges: face_pi=pi; break
    theta=np.zeros(lat['N_links'])
    pl=lat['plaq_links'][face_pi]; tgt=np.pi+0.1
    for l,s in pl: theta[l]=s*tgt/3
    frozen=set(l for l,_ in pl)
    Sp=action(theta,lat['plaq_links'],beta)
    for sw in range(5000):
        for l in range(lat['N_links']):
            if l in frozen or not lat['link_plaquettes'][l]: continue
            sr,si=0.0,0.0
            for pi,sl in lat['link_plaquettes'][l]:
                om=sum(sj*theta[lj] for lj,sj in lat['plaq_links'][pi] if lj!=l)
                sr+=np.cos(sl*om); si-=np.sin(sl*om)
            theta[l]=np.arctan2(si,sr)
        S=action(theta,lat['plaq_links'],beta)
        if abs(S-Sp)<1e-12*abs(Sp+1e-30): break
        Sp=S
    return theta, S, topo_Q(theta,lat['plaq_links'])

def build_hessian(theta, lat, beta):
    N=lat['N_links']; H=np.zeros((N,N))
    for pi,pl in enumerate(lat['plaq_links']):
        F=flux(theta,pl); cF=np.cos(F)*beta
        for a in range(len(pl)):
            la,sa=pl[a]; H[la,la]+=cF
            for b in range(a+1,len(pl)):
                lb,sb=pl[b]; v=sa*sb*cF; H[la,lb]+=v; H[lb,la]+=v
    return H


# ===================================================================
# APPROACH 1: ANALYTICAL PREFACTOR FROM FIRST PRINCIPLES
# ===================================================================

def approach_1(N_lat=6):
    """Derive the mass gap from explicit eigenvalue counting."""
    log(f"\n{'='*72}")
    log("APPROACH 1: ANALYTICAL PREFACTOR FROM FIRST PRINCIPLES")
    log(f"{'='*72}")

    lat = build_fcc(N_lat)
    NL = lat['N_links']; Nn = lat['N_nodes']; NP = lat['N_plaq']
    V_prim = 0.25  # primitive cell volume
    V_total = V_prim * Nn  # total volume
    log(f"  N={N_lat}: {Nn} nodes, {NL} links, {NP} plaquettes")
    log(f"  V_total = {V_total}")

    # Monopole
    log(f"\n  Step 1: Build monopole ...")
    theta_m, S0, Q = build_and_cool_monopole(lat, BETA)
    log(f"  S_0 = {S0:.6f}, Q = {Q:.4f}")

    # Hessians
    log(f"  Step 2: Build Hessians ...")
    H_mono = build_hessian(theta_m, lat, BETA)
    H_vac  = build_hessian(np.zeros(NL), lat, BETA)

    # ALL eigenvalues
    log(f"  Step 3: ALL eigenvalues ({NL}x{NL}) ...")
    t0 = time.time()
    evals_m = np.sort(np.linalg.eigvalsh(H_mono))
    evals_v = np.sort(np.linalg.eigvalsh(H_vac))
    log(f"  Done [{time.time()-t0:.1f}s]")

    # Classify with eps threshold
    eps = 1e-4 * BETA  # ~ 0.0022
    n_neg_m = int(np.sum(evals_m < -eps))
    n_zero_m = int(np.sum(np.abs(evals_m) <= eps))
    n_pos_m = int(np.sum(evals_m > eps))
    n_zero_v = int(np.sum(np.abs(evals_v) <= eps))
    n_pos_v = int(np.sum(evals_v > eps))

    neg_evals_m = evals_m[evals_m < -eps]
    lambda_neg = float(neg_evals_m[0]) if len(neg_evals_m) > 0 else None

    log(f"\n  Eigenvalue classification (eps = {eps:.4f}):")
    log(f"    Vacuum:   {n_zero_v} zero, {NL - n_zero_v} positive")
    log(f"    Monopole: {n_neg_m} neg, {n_zero_m} zero, {n_pos_m} positive")
    log(f"    lambda_neg = {lambda_neg:.6f}" if lambda_neg else "    No negative eigenvalues")

    # Expected zero modes:
    # Vacuum: n_gauge = N_nodes (one gauge DOF per node) ... but on FCC
    # The gauge zero modes of H_vac are the gradients: one per node minus 1 global
    # So n_zero_vac ~ N_nodes - 1 = Nn - 1 on non-periodic, or Nn on periodic.
    # But we measure n_zero_v from the Hessian which includes ALL modes.
    log(f"\n  Zero mode analysis:")
    log(f"    n_zero(vac) = {n_zero_v} (expect ~ N_nodes = {Nn})")
    log(f"    n_zero(mono) = {n_zero_m}")
    log(f"    Difference = {n_zero_v - n_zero_m}")
    log(f"    n_negative = {n_neg_m} (expect 1 for instanton)")

    # Translational zero modes: the monopole breaks translation to discrete
    # 3 translational zero modes appear as zero eigenvalues of H_mono
    # that are NOT zero eigenvalues of H_vac at the same k.
    n_trans = max(0, n_zero_m - (n_zero_v - n_neg_m))
    log(f"    Estimated translational modes: {n_trans}")

    # ── Step 4: Determinant ratio (excluding zeros and negatives) ──
    pos_evals_v = evals_v[evals_v > eps]
    pos_evals_m = evals_m[evals_m > eps]

    log_det_v = np.sum(np.log(pos_evals_v))
    log_det_m = np.sum(np.log(pos_evals_m))
    log_R = log_det_v - log_det_m
    R = np.exp(log_R)

    log(f"\n  Determinant ratio (positive eigenvalues only):")
    log(f"    n_positive(vac) = {len(pos_evals_v)}")
    log(f"    n_positive(mono) = {len(pos_evals_m)}")
    log(f"    log det'(vac) = {log_det_v:.6f}")
    log(f"    log |det'(mono)| = {log_det_m:.6f}")
    log(f"    log R = {log_R:.6f}")
    log(f"    R = {R:.6f}")
    log(f"    sqrt(R) = {np.sqrt(R):.6f}")

    # ── Step 5: Assemble the fugacity ──
    log(f"\n  Step 5: Assemble fugacity from first principles")

    # The partition function ratio Z_mono/Z_vac:
    # ζ = (S₀/(2π))^(d/2) × sqrt(R) × sqrt(|λ_neg|/(2π)) × V × exp(-S₀)
    # where d = 3 (translational zero modes)
    #
    # But this is the STANDARD formula. Let me derive it from scratch.
    #
    # Z_vac = integral over all fluctuations:
    #   Z_vac = (product of eigenvalues)^(-1/2) × (2π)^{n_gauge} × normalisation
    #
    # Z_mono = exp(-S₀) × (product of positive eigenvalues of H_mono)^(-1/2)
    #          × (2π)^{n_zero_mono} × sqrt(2π/|λ_neg|) × collective_coord_factor
    #
    # The collective coordinate factor for translations:
    #   Each translational zero mode contributes sqrt(S₀/(2π)) × (volume element)
    #   Total: (S₀/(2π))^{3/2} × V_lattice
    #
    # Fugacity = monopole density = Z_mono/(Z_vac × V):
    #   ζ = exp(-S₀) × sqrt(det'(vac)/|det'(mono)|) × (S₀/(2π))^{3/2}
    #       × sqrt(2π/|λ_neg|) × (gauge_mode_correction)

    # The gauge mode correction arises from the different number of zero modes:
    # The monopole has n_zero_m - 3 gauge zero modes (3 become translational)
    # The monopole also loses 1 gauge mode that becomes the negative mode
    # So: n_gauge(mono) = n_zero_v - 4 = n_zero_m - (4 - n_trans_actual)
    # This is automatically accounted for in the determinant ratio when we
    # exclude zero and negative modes from BOTH sides.

    # Standard Polyakov formula:
    abs_lam_neg = abs(lambda_neg) if lambda_neg else S0  # fallback

    trans_factor = (S0 / (2*np.pi))**1.5
    neg_mode_factor = np.sqrt(abs_lam_neg / (2*np.pi))
    sqrt_R = np.sqrt(R)

    # Fugacity per unit volume
    zeta = trans_factor * sqrt_R * neg_mode_factor * np.exp(-S0)

    log(f"    S_0 = {S0:.6f}")
    log(f"    (S_0/(2pi))^(3/2) = {trans_factor:.6f}")
    log(f"    |lambda_neg| = {abs_lam_neg:.6f}")
    log(f"    sqrt(|lam_neg|/(2pi)) = {neg_mode_factor:.6f}")
    log(f"    sqrt(R) = {sqrt_R:.6f}")
    log(f"    exp(-S_0) = {np.exp(-S0):.6e}")
    log(f"    zeta (fugacity) = {zeta:.6e}")

    # ── Step 6: Debye mass ──
    # Polyakov: m² = 4 pi e² × 2 zeta
    # where e² = g² = pi²/108
    # The factor 2 is for monopole + antimonopole
    log(f"\n  Step 6: Debye mass")

    # Convention A: Polyakov textbook
    m2_poly = 4 * np.pi * G_SQ * 2 * zeta
    m_poly = np.sqrt(max(m2_poly, 0))
    m_poly_mev = planck_to_mev(m_poly)

    log(f"    Polyakov: m² = 4*pi*g² * 2*zeta = {m2_poly:.6e}")
    log(f"    m_Polyakov (Planck) = {m_poly:.6e}")
    log(f"    m_Polyakov (MeV) = {m_poly_mev:.4f}")

    # Convention B: Gopfert-Mack
    # m²_GM = (2*pi)² * 4*pi/beta * 2*z  where z = zeta
    # The (2*pi)² comes from the magnetic charge q_m = 2*pi/e
    # and 4*pi/beta = 4*pi*g²/2 = 2*pi*g²
    m2_gm = (2*np.pi)**2 * (4*np.pi/BETA) * 2 * zeta
    m_gm = np.sqrt(max(m2_gm, 0))
    m_gm_mev = planck_to_mev(m_gm)

    log(f"\n    Gopfert-Mack: m² = (2pi)² * (4pi/beta) * 2*zeta = {m2_gm:.6e}")
    log(f"    m_GM (Planck) = {m_gm:.6e}")
    log(f"    m_GM (MeV) = {m_gm_mev:.4f}")

    # Convention C: The simplified textbook (used in electron_mass_precision.py)
    m_text = (8.0/np.pi**2) * (2*np.pi*BETA)**(3.0/4.0) * np.exp(-S0/2) * R_T1U / 2
    m_text_mev = planck_to_mev(m_text)
    log(f"\n    Simplified textbook: m = (8/pi²)(2pi*beta)^(3/4) exp(-S0/2) * R_T1u / 2")
    log(f"    m_textbook (MeV) = {m_text_mev:.4f}")

    # ── Comparison ──
    log(f"\n  Comparison of conventions:")
    log(f"    m_Polyakov  = {m_poly_mev:.4f} MeV  (ratio to m_e: {m_poly_mev/M_E:.4f})")
    log(f"    m_GM        = {m_gm_mev:.4f} MeV  (ratio to m_e: {m_gm_mev/M_E:.4f})")
    log(f"    m_textbook  = {m_text_mev:.4f} MeV  (ratio to m_e: {m_text_mev/M_E:.4f})")
    log(f"    m_electron  = {M_E:.4f} MeV")

    # ── Where does the GM/Polyakov factor come from? ──
    log(f"\n  Factor analysis:")
    log(f"    m_GM / m_Poly = {m_gm_mev/m_poly_mev:.4f}")
    log(f"    This ratio = sqrt(m2_GM/m2_poly) = sqrt((2pi)² * (4pi/beta) / (4pi*g²))")
    gm_poly_ratio = np.sqrt((2*np.pi)**2 * (4*np.pi/BETA) / (4*np.pi*G_SQ))
    log(f"    = sqrt((2pi)² / (beta * g²)) = sqrt(4pi²/2) = sqrt(2)*pi = {gm_poly_ratio:.4f}")
    log(f"    Actual ratio: {m_gm/m_poly:.4f}")
    log(f"    Reason: GM uses magnetic charge q_m=2pi, Polyakov uses e²=g²")

    results = {
        'N': N_lat, 'S0': float(S0),
        'n_zero_vac': n_zero_v, 'n_zero_mono': n_zero_m,
        'n_neg': n_neg_m,
        'lambda_neg': float(lambda_neg) if lambda_neg else None,
        'log_R': float(log_R), 'det_ratio': float(R),
        'zeta': float(zeta),
        'm_Polyakov_mev': float(m_poly_mev),
        'm_GM_mev': float(m_gm_mev),
        'm_textbook_mev': float(m_text_mev),
    }
    return results


# ===================================================================
# APPROACH 2: WORLDLINE (COVARIANT LAPLACIAN EIGENVALUES)
# ===================================================================

def approach_2(N_lat=6):
    """Compute mass from gauge-covariant Laplacian eigenvalue shift."""
    log(f"\n{'='*72}")
    log("APPROACH 2: WORLDLINE / COVARIANT LAPLACIAN")
    log(f"{'='*72}")

    lat = build_fcc(N_lat)
    Nn = lat['N_nodes']; NL = lat['N_links']
    log(f"  N={N_lat}: {Nn} nodes, {NL} links")

    # Step 1: Free Laplacian eigenvalues
    log(f"\n  Step 1: Free Laplacian ...")
    L_free = lil_matrix((Nn, Nn), dtype=np.float64)
    for i in range(Nn):
        L_free[i,i] = -len(lat['neighbours'][i])
        for j in lat['neighbours'][i]:
            L_free[i,j] = 1.0
    L_free_csr = csr_matrix(L_free)

    evals_free = np.sort(np.linalg.eigvalsh(-L_free_csr.toarray()))
    log(f"    Free Laplacian eigenvalues: [{evals_free[0]:.6f}, ..., {evals_free[-1]:.6f}]")
    log(f"    Zero modes: {np.sum(np.abs(evals_free) < 1e-8)}")
    I1_free = float(np.sum(1.0 / evals_free[evals_free > 1e-6]) / Nn)
    log(f"    I1(free) = {I1_free:.6f}")

    # Step 2: Cool monopole
    log(f"\n  Step 2: Cooled monopole ...")
    theta_m, S0, Q = build_and_cool_monopole(lat, BETA)
    log(f"    S_0 = {S0:.4f}, Q = {Q:.4f}")

    # Step 3: Covariant Laplacian in monopole background
    log(f"\n  Step 3: Covariant Laplacian ...")
    # D_cov[i,j] = U_{ij} = exp(i * theta_{ij})  for neighbours
    # D_cov[i,i] = -z_i (coordination)
    L_cov_re = lil_matrix((Nn, Nn), dtype=np.float64)
    L_cov_im = lil_matrix((Nn, Nn), dtype=np.float64)

    for i in range(Nn):
        L_cov_re[i,i] = -len(lat['neighbours'][i])
        for j in lat['neighbours'][i]:
            li = lat['link_idx'].get((i,j))
            if li is None: continue
            sign = 1.0 if i < j else -1.0
            phase = sign * theta_m[li]
            L_cov_re[i,j] = np.cos(phase)
            L_cov_im[i,j] = np.sin(phase)

    # For eigenvalues of the Hermitian operator -D_cov:
    # Use the real part (valid when imaginary part is small, i.e. weak fields)
    # Or use the full Hermitian matrix H = -(D_re + D_re^T)/2
    L_cov_re_csr = csr_matrix(L_cov_re)
    H_cov = -0.5 * (L_cov_re_csr + L_cov_re_csr.T)

    evals_cov = np.sort(np.linalg.eigvalsh(H_cov.toarray()))
    log(f"    Covariant Laplacian eigenvalues: [{evals_cov[0]:.6f}, ..., {evals_cov[-1]:.6f}]")

    n_zero_cov = np.sum(np.abs(evals_cov) < 1e-4)
    log(f"    Near-zero modes (covariant): {n_zero_cov}")
    log(f"    Near-zero modes (free): {np.sum(np.abs(evals_free) < 1e-4)}")

    # Step 4: Eigenvalue shift
    log(f"\n  Step 4: Eigenvalue shift ...")

    # Sort both spectra and compare
    # The monopole lifts the zero mode (the charged particle acquires mass)
    # The mass gap is the smallest positive eigenvalue of the covariant Laplacian
    pos_free = evals_free[evals_free > 1e-4]
    pos_cov = evals_cov[evals_cov > 1e-4]

    m2_free_gap = float(pos_free[0]) if len(pos_free) > 0 else 0
    m2_cov_gap = float(pos_cov[0]) if len(pos_cov) > 0 else 0

    log(f"    Smallest positive eigenvalue (free): {m2_free_gap:.6f}")
    log(f"    Smallest positive eigenvalue (cov):  {m2_cov_gap:.6f}")
    log(f"    Shift: {m2_cov_gap - m2_free_gap:.6f}")

    # Average eigenvalue shift
    n_common = min(len(pos_free), len(pos_cov))
    avg_shift = float(np.mean(pos_cov[:n_common] - pos_free[:n_common]))
    log(f"    Average eigenvalue shift: {avg_shift:.6f}")

    # The worldline mass gap:
    # In the monopole background, the charged particle sees an effective potential.
    # The mass shift is:
    # delta_m^2 = <monopole potential energy> = (1/V) sum_k [omega_cov(k) - omega_free(k)]
    # But this is a mass-SQUARED shift to the scalar propagator, not the Debye mass.

    # The Debye screening mass in the worldline picture:
    # m_D^2 = e^2 * sum_n (2n+1) * exp(-omega_n * beta_T)
    # In the dilute instanton gas, this simplifies to:
    # m_D^2 ~ e^2 * exp(-S_0/2)  (same as Polyakov)

    # The worldline gives the SCALAR mass gap from the covariant Laplacian:
    m_worldline_sq = m2_cov_gap  # smallest eigenvalue = mass^2 in lattice units
    m_worldline = np.sqrt(max(m_worldline_sq, 0))
    m_worldline_mev = planck_to_mev(m_worldline)

    log(f"\n  Step 5: Worldline mass gap")
    log(f"    m^2_worldline = {m_worldline_sq:.6f} (lattice units)")
    log(f"    m_worldline = {m_worldline:.6f} (lattice units)")
    log(f"    m_worldline = {m_worldline_mev:.4f} MeV (if a = L_Planck)")
    log(f"    m_worldline / m_e = {m_worldline_mev / M_E:.4f}")

    # But this is the mass of a SINGLE charged particle in a SINGLE monopole background.
    # The physical mass involves averaging over the monopole gas:
    # In the dilute gas: <m^2> = sum_{monopoles} m^2_single / V
    # = 2 * zeta * m^2_single (monopole + antimonopole)

    # Actually the smallest eigenvalue of -D_cov in the monopole background
    # is NOT the particle mass. The particle mass is zero (for a massless fermion)
    # and the Debye screening is a collective effect of the monopole gas.

    # The correct worldline observable: the Green's function decay rate
    # G(R) = <0| exp(-H*R) |0> ~ exp(-m*R)
    # where H is the covariant Laplacian plus potential.

    # For our purposes: extract the mass from the inverse propagator at k=0
    # The free propagator: G_free(k=0) = 1/m0^2 (divergent for massless)
    # The covariant propagator: G_cov(k=0) = 1/m_eff^2

    # The ratio: G_cov/G_free at the gap gives the mass shift.

    # Log-determinant ratio of the Laplacians:
    log_det_free = np.sum(np.log(pos_free))
    log_det_cov = np.sum(np.log(np.abs(pos_cov[:len(pos_free)])))
    log_det_ratio = log_det_free - log_det_cov
    log(f"\n    Log det ratio (scalar Laplacians): {log_det_ratio:.6f}")
    log(f"    det ratio: {np.exp(log_det_ratio):.6f}")

    results = {
        'N': N_lat, 'S0': float(S0),
        'n_zero_free': int(np.sum(np.abs(evals_free) < 1e-4)),
        'n_zero_cov': int(n_zero_cov),
        'm2_free_gap': float(m2_free_gap),
        'm2_cov_gap': float(m2_cov_gap),
        'avg_shift': float(avg_shift),
        'm_worldline_mev': float(m_worldline_mev),
        'log_det_ratio_scalar': float(log_det_ratio),
        'I1_free': float(I1_free),
    }
    return results


# ===================================================================
# MAIN
# ===================================================================

def main():
    t_start = time.time()
    log("=" * 72)
    log("THEORETICAL MASS APPROACHES -- FIRST PRINCIPLES")
    log("=" * 72)
    log(f"  g^2 = {G_SQ:.8f}, beta = {BETA:.4f}")
    log(f"  R_T1u = {R_T1U}, m_e = {M_E} MeV")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {'metadata': {'date': datetime.now().isoformat(),
                            'g_sq': G_SQ, 'beta': BETA}}

    # Approach 1
    a1 = approach_1(N_lat=6)
    results['approach_1'] = a1

    # Approach 2
    a2 = approach_2(N_lat=6)
    results['approach_2'] = a2

    # Summary
    log(f"\n{'='*72}")
    log("SUMMARY")
    log(f"{'='*72}")

    log(f"\n  {'Method':>30s} {'m (MeV)':>10s} {'m/m_e':>8s} {'Notes':>25s}")
    log(f"  {'-'*30} {'-'*10} {'-'*8} {'-'*25}")
    log(f"  {'Polyakov (first principles)':>30s} {a1['m_Polyakov_mev']:>10.4f} "
        f"{a1['m_Polyakov_mev']/M_E:>8.4f} {'From eigenvalue counting':>25s}")
    log(f"  {'Gopfert-Mack':>30s} {a1['m_GM_mev']:>10.4f} "
        f"{a1['m_GM_mev']/M_E:>8.4f} {'Magnetic charge q_m=2pi':>25s}")
    log(f"  {'Simplified textbook':>30s} {a1['m_textbook_mev']:>10.4f} "
        f"{a1['m_textbook_mev']/M_E:>8.4f} {'(8/pi^2)(2pi*b)^(3/4)/2':>25s}")
    log(f"  {'Worldline (gap)':>30s} {a2['m_worldline_mev']:>10.4f} "
        f"{a2['m_worldline_mev']/M_E:>8.4f} {'Covariant Laplacian gap':>25s}")
    log(f"  {'Experiment':>30s} {M_E:>10.4f} {'1.0000':>8s} {'':>25s}")

    log(f"\n  Key ratios:")
    log(f"    m_GM / m_textbook = {a1['m_GM_mev']/a1['m_textbook_mev']:.4f}")
    log(f"    m_Poly / m_textbook = {a1['m_Polyakov_mev']/a1['m_textbook_mev']:.4f}")

    log(f"\n  ASSESSMENT:")
    log(f"    The simplified textbook formula gives {a1['m_textbook_mev']:.3f} MeV (closest to m_e)")
    log(f"    The Gopfert-Mack formula gives {a1['m_GM_mev']:.3f} MeV ({a1['m_GM_mev']/M_E:.1f}x m_e)")
    log(f"    The difference is the magnetic charge convention: q_m = 2pi vs q_m = 1")
    log(f"    The factor = {a1['m_GM_mev']/a1['m_textbook_mev']:.2f}")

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
    path = os.path.join(RESULTS_DIR, 'theoretical_mass_approaches.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
