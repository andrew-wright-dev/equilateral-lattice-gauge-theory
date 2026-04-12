#!/usr/bin/env python3
"""
Electron mass at N=10 (and N=12 if feasible).

Previous results:  N=6: 0.504 MeV (1.3% below),  N=8: 0.517 MeV (1.1% above)
The experimental value 0.511 MeV is BRACKETED.

N=10: 4000 nodes, 24000 links.  Dense Hessian = 4.6 GB (too large).
Uses SPARSE Hessian + sparse LU for determinant + eigsh for lambda_neg.

Mass formula (from electron_mass_precision.py):
  m = (8/pi^2) * (2*pi*beta)^(3/4) * exp(-S0/2) * R_T1u / 2
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh, splu
from scipy.optimize import curve_fit
import json, time, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ         = np.pi**2 / 108
BETA         = 2.0 / G_SQ
R_T1U        = 1.0646
M_PLANCK_GEV = 1.221e19
M_E_EXPT     = 0.51099895

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def planck_to_mev(m):
    return m * M_PLANCK_GEV * 1000.0


# ===================================================================
# LATTICE + MONOPOLE (from electron_mass_precision.py, verbatim)
# ===================================================================
def build_fcc(N):
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    ix,iy,iz = np.mgrid[0:N,0:N,0:N]
    o = np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)
    pos = np.vstack([o+b for b in basis])
    Nn = len(pos); box = float(N)
    tree = cKDTree(pos, boxsize=box)
    anb = tree.query_ball_point(pos, 1.0/np.sqrt(2)*1.05)
    nbs = [sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    nb_s = [set(n) for n in nbs]
    ll, li = [], {}
    for i in range(Nn):
        for j in nbs[i]:
            if i<j:
                idx=len(ll); ll.append((i,j)); li[(i,j)]=idx; li[(j,i)]=idx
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
            a,b = nodes[p],nodes[(p+1)%3]
            l = li.get((a,b))
            if l is None: lks=[]; break
            lks.append((l, 1.0 if a<b else -1.0))
        if len(lks)==3: pl_links.append(lks)
    lp = [[] for _ in range(NL)]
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
        F=flux(theta,pl); Q += F-(F-2*np.pi*round(F/(2*np.pi)))
    return Q/(2*np.pi)

def build_and_cool_monopole(lat, beta, delta=0.1):
    ci = int(np.argmin(np.sum((lat['pos']-lat['box']/2)**2, axis=1)))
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
    pl=lat['plaq_links'][face_pi]; tgt=np.pi+delta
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


# ===================================================================
# SPARSE HESSIAN
# ===================================================================
def build_hessian_sparse(theta, lat, beta):
    """Build Hessian as sparse matrix."""
    NL = lat['N_links']
    H = lil_matrix((NL, NL), dtype=np.float64)
    for pi, pl in enumerate(lat['plaq_links']):
        F = flux(theta, pl)
        cF = np.cos(F) * beta
        for a in range(len(pl)):
            la, sa = pl[a]
            H[la, la] += cF
            for b in range(a+1, len(pl)):
                lb, sb = pl[b]
                v = sa * sb * cF
                H[la, lb] += v
                H[lb, la] += v
    return csr_matrix(H)


# ===================================================================
# EIGENVALUE AND DETERMINANT ANALYSIS
# ===================================================================
def analyse_hessian(H, label, eps_z):
    """Get lambda_neg, zero mode count, and log|det'| from sparse Hessian."""
    NL = H.shape[0]
    log(f"    {label}: {NL}x{NL}, nnz={H.nnz}")

    # Smallest eigenvalues (for zero modes and negative modes)
    k_eig = min(50, NL - 2)
    t0 = time.time()
    evals_small = eigsh(H, k=k_eig, which='SA', return_eigenvectors=False)
    evals_small = np.sort(evals_small)
    log(f"    Smallest {k_eig} evals in {time.time()-t0:.1f}s")
    log(f"    First 10: [{', '.join(f'{e:.6f}' for e in evals_small[:10])}]")

    n_neg = int(np.sum(evals_small < -eps_z))
    n_zero = int(np.sum(np.abs(evals_small) <= eps_z))
    neg_evals = evals_small[evals_small < -eps_z]
    lambda_neg = float(neg_evals[0]) if len(neg_evals) > 0 else None

    log(f"    n_negative = {n_neg}, n_zero = {n_zero}")
    if lambda_neg is not None:
        log(f"    lambda_neg = {lambda_neg:.6f}")

    # Log-determinant via sparse LU
    # Add small regulator to lift zero modes
    mu2 = 1e-8
    H_reg = H.copy()
    H_reg.setdiag(H_reg.diagonal() + mu2)

    t0 = time.time()
    try:
        lu = splu(H_reg.tocsc())
        diag_U = lu.U.diagonal()
        log_abs_det_reg = np.sum(np.log(np.abs(diag_U)))
        n_neg_lu = int(np.sum(diag_U < 0))
        log(f"    Sparse LU: {time.time()-t0:.1f}s")
        log(f"    log|det(H+mu2*I)| = {log_abs_det_reg:.4f}")
    except Exception as e:
        log(f"    Sparse LU failed: {e}")
        log_abs_det_reg = None
        n_neg_lu = 0

    # Correct for regulator on zero modes: subtract n_zero * log(mu2)
    if log_abs_det_reg is not None:
        log_det_prime = log_abs_det_reg - n_zero * np.log(mu2)
        # Also subtract contribution of negative eigenvalues' regulator shift
        # (small correction, neg eigenvalues are ~30, mu2=1e-8 is negligible)
        log(f"    log|det'(H)| = {log_det_prime:.4f} (corrected for {n_zero} zero modes)")
    else:
        log_det_prime = None

    return {
        'n_neg': n_neg, 'n_zero': n_zero,
        'lambda_neg': lambda_neg,
        'evals_small': evals_small[:20].tolist(),
        'log_det_prime': log_det_prime,
        'log_det_reg': log_abs_det_reg,
    }


# ===================================================================
# FULL COMPUTATION AT ONE N
# ===================================================================
def compute_at_N(N_lat):
    log(f"\n  === FCC N={N_lat} ({4*N_lat**3} nodes, {6*4*N_lat**3} links) ===")
    eps_z = 1e-4 * BETA  # threshold for "zero" eigenvalue

    t0 = time.time()
    lat = build_fcc(N_lat)
    NL = lat['N_links']
    log(f"  Built: {NL} links, {lat['N_plaq']} plaq  [{time.time()-t0:.1f}s]")

    # Monopole
    t0 = time.time()
    theta_m, S_mono, Q_mono = build_and_cool_monopole(lat, BETA)
    log(f"  Monopole: S={S_mono:.4f}, Q={Q_mono:.4f}  [{time.time()-t0:.1f}s]")

    # Sparse Hessians
    log(f"  Building sparse Hessians ...")
    t0 = time.time()
    H_mono = build_hessian_sparse(theta_m, lat, BETA)
    theta_v = np.zeros(NL)
    H_vac = build_hessian_sparse(theta_v, lat, BETA)
    log(f"  Built [{time.time()-t0:.1f}s]")

    # Analyse
    log(f"\n  Vacuum Hessian:")
    vac_info = analyse_hessian(H_vac, "H_vac", eps_z)

    log(f"\n  Monopole Hessian:")
    mono_info = analyse_hessian(H_mono, "H_mono", eps_z)

    # Determinant ratio
    if vac_info['log_det_prime'] is not None and mono_info['log_det_prime'] is not None:
        log_R = vac_info['log_det_prime'] - mono_info['log_det_prime']
        R = np.exp(log_R)
        log(f"\n  log R = {log_R:.6f}")
        log(f"  R = det'/|det'| = {R:.6f}")
    else:
        log_R = None; R = None
        log(f"\n  Determinant ratio: FAILED")

    # === MASS FORMULA ===
    S0 = S_mono
    lambda_neg = mono_info['lambda_neg']

    exp_S0_half = np.exp(-S0/2)
    m_textbook = (8.0/np.pi**2) * (2*np.pi*BETA)**(3.0/4.0) * exp_S0_half
    m_final = m_textbook * R_T1U / 2
    m_mev = planck_to_mev(m_final)

    log(f"\n  Mass formula:")
    log(f"    S_0 = {S0:.6f}")
    log(f"    exp(-S_0/2) = {exp_S0_half:.6e}")
    log(f"    (8/pi^2)*(2*pi*beta)^(3/4) = {(8/np.pi**2)*(2*np.pi*BETA)**0.75:.6f}")
    log(f"    m_textbook = {m_textbook:.6e} (Planck)")
    log(f"    x R_T1u/2 = x {R_T1U}/2")
    log(f"    m_T1u/2 (MeV) = {m_mev:.6f}")
    log(f"    m_e (expt) = {M_E_EXPT:.6f}")
    log(f"    Ratio = {m_mev/M_E_EXPT:.6f}")
    log(f"    Discrepancy = {(m_mev/M_E_EXPT - 1)*100:+.2f}%")

    return {
        'N': N_lat, 'N_links': NL, 'N_plaq': lat['N_plaq'],
        'S_mono': float(S_mono), 'Q_mono': float(Q_mono),
        'lambda_neg': float(lambda_neg) if lambda_neg else None,
        'n_neg': mono_info['n_neg'],
        'n_zero_mono': mono_info['n_zero'],
        'n_zero_vac': vac_info['n_zero'],
        'log_R': float(log_R) if log_R is not None else None,
        'det_ratio': float(R) if R is not None else None,
        'log_det_vac': vac_info['log_det_prime'],
        'log_det_mono': mono_info['log_det_prime'],
        'evals_mono_small': mono_info['evals_small'],
        'evals_vac_small': vac_info['evals_small'],
        'm_textbook_planck': float(m_textbook),
        'm_final_planck': float(m_final),
        'm_final_mev': float(m_mev),
        'ratio_to_me': float(m_mev / M_E_EXPT),
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  ELECTRON MASS: N=10 (and N=12 if feasible)")
    log("=" * 72)
    log(f"  g^2 = {G_SQ:.10f}, beta = {BETA:.6f}")
    log(f"  R_T1u = {R_T1U}, m_e(expt) = {M_E_EXPT}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Include previous results for comparison
    prev = {}
    try:
        with open(os.path.join(RESULTS_DIR, 'electron_mass_precision.json')) as f:
            d = json.load(f)
        for N_str, r in d['results_by_N'].items():
            prev[int(N_str)] = r
        log(f"  Loaded previous: N={list(prev.keys())}")
    except Exception:
        log(f"  No previous results found")

    results_by_N = dict(prev)

    # Compute N=10, then try N=12
    for N_lat in [10, 12]:
        try:
            r = compute_at_N(N_lat)
            results_by_N[N_lat] = r
        except MemoryError:
            log(f"\n  N={N_lat}: OUT OF MEMORY -- skipping")
            break
        except Exception as e:
            log(f"\n  N={N_lat}: FAILED -- {e}")
            import traceback; traceback.print_exc()
            break

    # === SUMMARY TABLE ===
    log(f"\n{'='*72}")
    log("  SUMMARY TABLE")
    log(f"{'='*72}")
    log(f"\n  {'N':>4s}  {'S_0':>10s}  {'|lam_neg|':>10s}  {'det_ratio':>10s}  "
        f"{'m (MeV)':>10s}  {'m/m_e':>8s}  {'disc':>8s}")
    log(f"  {'-'*4}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*8}")

    for N in sorted(results_by_N.keys()):
        r = results_by_N[N]
        lam = abs(r['lambda_neg']) if r.get('lambda_neg') else 0
        dr = r.get('det_ratio', 0) or 0
        disc = (r['m_final_mev']/M_E_EXPT - 1) * 100
        log(f"  {N:>4d}  {r['S_mono']:>10.4f}  {lam:>10.4f}  {dr:>10.4f}  "
            f"{r['m_final_mev']:>10.6f}  {r['m_final_mev']/M_E_EXPT:>8.4f}  "
            f"{disc:>+7.2f}%")

    # === FINITE-SIZE EXTRAPOLATION ===
    Ns = sorted(results_by_N.keys())
    if len(Ns) >= 2:
        log(f"\n  Finite-size extrapolation:")

        S_vals = [results_by_N[N]['S_mono'] for N in Ns]
        m_vals = [results_by_N[N]['m_final_mev'] for N in Ns]
        N_arr = np.array(Ns, dtype=float)

        # Fit S(N) = S_inf + c/N^3
        try:
            def s_model(N, S_inf, c):
                return S_inf + c / N**3
            popt, _ = curve_fit(s_model, N_arr, S_vals, p0=[108.7, 10])
            S_inf = popt[0]
            log(f"    S_0(N) = {S_inf:.6f} + {popt[1]:.4f}/N^3")

            # Extrapolate mass
            m_inf = (8/np.pi**2) * (2*np.pi*BETA)**0.75 * np.exp(-S_inf/2) * R_T1U / 2
            m_inf_mev = planck_to_mev(m_inf)
            log(f"    S_0(inf) = {S_inf:.6f}")
            log(f"    m(inf) = {m_inf_mev:.6f} MeV")
            log(f"    m/m_e = {m_inf_mev/M_E_EXPT:.6f}")
            log(f"    Discrepancy = {(m_inf_mev/M_E_EXPT - 1)*100:+.2f}%")
        except Exception as e:
            log(f"    S_0 fit failed: {e}")
            S_inf = S_vals[-1]
            m_inf_mev = m_vals[-1]

        # Also: direct mass extrapolation m(N) = m_inf + a/N^3
        try:
            popt_m, _ = curve_fit(s_model, N_arr, m_vals, p0=[0.511, -1])
            m_inf_direct = popt_m[0]
            log(f"\n    Direct mass fit: m(N) = {m_inf_direct:.6f} + {popt_m[1]:.4f}/N^3")
            log(f"    m(inf) = {m_inf_direct:.6f} MeV")
            log(f"    m/m_e = {m_inf_direct/M_E_EXPT:.6f}")
        except Exception:
            m_inf_direct = m_vals[-1]

    # === DEFINITIVE NUMBER ===
    log(f"\n{'='*72}")
    log("  DEFINITIVE RESULT")
    log(f"{'='*72}")

    best_N = max(results_by_N.keys())
    best = results_by_N[best_N]
    m_best = best['m_final_mev']
    disc = (m_best / M_E_EXPT - 1) * 100

    log(f"\n  Best lattice (N={best_N}):")
    log(f"    m_electron(FCC) = {m_best:.4f} MeV")
    log(f"    m_electron(expt) = {M_E_EXPT:.4f} MeV")
    log(f"    Discrepancy = {disc:+.2f}%")

    if len(Ns) >= 3:
        log(f"\n  Extrapolated (1/N^3):")
        log(f"    m(inf) = {m_inf_mev:.4f} MeV")
        log(f"    Discrepancy = {(m_inf_mev/M_E_EXPT - 1)*100:+.2f}%")

    elapsed = time.time() - t_global
    log(f"\n  Wall time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # Save
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Electron mass at N=10 (and N=12)',
        },
        'parameters': {
            'g_sq': float(G_SQ), 'beta': float(BETA),
            'R_T1u': R_T1U, 'm_e_expt': M_E_EXPT,
        },
        'results_by_N': {str(N): r for N, r in results_by_N.items()},
    }

    outpath = os.path.join(RESULTS_DIR, 'electron_mass_N10.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2,
                  default=lambda o: float(o) if isinstance(o, (np.floating,)) else None)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
