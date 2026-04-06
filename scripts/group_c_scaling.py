#!/usr/bin/env python3
"""GROUP C: Vacuum energy scaling exponent — how does E_vac scale with lattice size?"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import curve_fit
import json, time, os
from datetime import datetime

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] [SCALE] {msg}",flush=True)

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    nn=len(pos);box=float(N)
    tree=cKDTree(pos,boxsize=box);anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),nn,box

def build_fcc(N):
    a=1.0;basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]);nn=len(pos);box=N*a
    tree=cKDTree(pos,boxsize=box);nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),nn,box

def compute_vac_energy(L, nn, n_components=3):
    """Compute vacuum energy per atom from Laplacian eigenvalues."""
    n_eig = min(nn-2, max(200, nn//2))
    evals = eigsh(-L.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
    omega_k = np.sqrt(np.maximum(np.sort(evals), 0))
    omega_nz = omega_k[omega_k > 1e-10]
    # E_per_atom = (n_components / nn) × (nn/n_eig) × sum(½ω)
    E_per_atom = n_components * 0.5 * np.sum(omega_nz) * nn / n_eig / nn
    return float(E_per_atom), int(n_eig), float(omega_nz.min()), float(omega_nz.max())

def main():
    log("="*60)
    log("GROUP C: VACUUM ENERGY SCALING EXPONENT")
    log("="*60)
    os.makedirs('results',exist_ok=True)

    # ── Cubic at multiple sizes ──
    cubic_Ns = [5, 8, 10, 15, 20, 25]
    cubic_data = []

    log("\nCUBIC LATTICE:")
    for N in cubic_Ns:
        t0=time.time()
        L,nn,box=build_cubic(N)
        E,ne,wmin,wmax=compute_vac_energy(L,nn)
        elapsed=time.time()-t0
        log(f"  N={N:>3}: {nn:>6} nodes, E/atom={E:.4f}, "
            f"omega=[{wmin:.3f},{wmax:.3f}], {ne} evals, {elapsed:.1f}s")
        cubic_data.append({'N':N,'nn':nn,'E_per_atom':E,'n_eig':ne,
                          'omega_min':wmin,'omega_max':wmax})

    # ── FCC at multiple sizes ──
    fcc_Ns = [5, 8, 10, 15, 20]
    fcc_data = []

    log("\nFCC LATTICE:")
    for N in fcc_Ns:
        t0=time.time()
        L,nn,box=build_fcc(N)
        E,ne,wmin,wmax=compute_vac_energy(L,nn)
        elapsed=time.time()-t0
        log(f"  N={N:>3}: {nn:>6} nodes, E/atom={E:.4f}, "
            f"omega=[{wmin:.3f},{wmax:.3f}], {ne} evals, {elapsed:.1f}s")
        fcc_data.append({'N':N,'nn':nn,'E_per_atom':E,'n_eig':ne,
                        'omega_min':wmin,'omega_max':wmax})

    # ── Fit scaling: E(N) = A + B * N^(-alpha) ──
    log(f"\n{'='*60}")
    log("SCALING FIT: E(N) = A + B * N^(-alpha)")
    log(f"{'='*60}")

    def scaling_model(N, A, B, alpha):
        return A + B * np.power(N, -alpha)

    for lat_name, data in [("Cubic", cubic_data), ("FCC", fcc_data)]:
        Ns = np.array([d['N'] for d in data], dtype=float)
        Es = np.array([d['E_per_atom'] for d in data])

        try:
            popt, pcov = curve_fit(scaling_model, Ns, Es, p0=[Es[-1], 1.0, 2.0],
                                   maxfev=10000)
            A_fit, B_fit, alpha_fit = popt
            perr = np.sqrt(np.diag(pcov))
            residuals = Es - scaling_model(Ns, *popt)
            rms_err = np.sqrt(np.mean(residuals**2))

            log(f"\n  {lat_name}:")
            log(f"    E(N) = {A_fit:.4f} + {B_fit:.4f} × N^(-{alpha_fit:.3f})")
            log(f"    A (N→∞ limit) = {A_fit:.4f} ± {perr[0]:.4f}")
            log(f"    alpha = {alpha_fit:.3f} ± {perr[2]:.3f}")
            log(f"    RMS residual: {rms_err:.6f}")
            log(f"    Data vs fit:")
            for d in data:
                pred = scaling_model(d['N'], *popt)
                log(f"      N={d['N']:>3}: E={d['E_per_atom']:.4f}, fit={pred:.4f}, "
                    f"err={abs(d['E_per_atom']-pred):.4f}")

            data_fit = {'A': float(A_fit), 'B': float(B_fit),
                       'alpha': float(alpha_fit),
                       'A_err': float(perr[0]), 'alpha_err': float(perr[2])}
        except Exception as e:
            log(f"\n  {lat_name}: fit failed: {e}")
            A_fit = Es[-1]; alpha_fit = 2.0
            data_fit = {'A': float(A_fit), 'alpha': float(alpha_fit), 'fit_failed': True}

        if lat_name == "Cubic":
            cubic_fit = data_fit
        else:
            fcc_fit = data_fit

    # ── Dark energy prediction with different scaling exponents ──
    log(f"\n{'='*60}")
    log("DARK ENERGY vs SCALING EXPONENT")
    log(f"{'='*60}")

    E_Planck=1.956e9; L_Planck=1.616e-35; V_Planck=L_Planck**3
    L_Universe=4.4e26; rho_observed=5.96e-10
    eps=L_Planck/L_Universe  # = 3.67e-62

    # Use FCC E_infinity as base (or last measured value)
    E_inf = fcc_fit.get('A', fcc_data[-1]['E_per_atom'])
    rho_base = E_inf * E_Planck / V_Planck

    log(f"\nBase vacuum energy (FCC N→∞): E/atom = {E_inf:.4f}")
    log(f"In physical units: rho_base = {rho_base:.4e} J/m³")
    log(f"epsilon = L_p/L_u = {eps:.4e}")
    log(f"Observed rho_DE = {rho_observed:.4e} J/m³")

    alphas_test = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    log(f"\n{'alpha':>6} {'eps^alpha':>14} {'rho_pred':>14} {'rho_obs':>14} {'Ratio':>10}")
    log("-"*62)

    best_alpha = None
    best_ratio_dev = float('inf')

    for alpha in alphas_test:
        scaling_factor = eps**alpha
        rho_pred = rho_base * scaling_factor
        ratio = rho_pred / rho_observed
        log_ratio = abs(np.log10(ratio))
        log(f"{alpha:>6.1f} {scaling_factor:>14.4e} {rho_pred:>14.4e} "
            f"{rho_observed:>14.4e} {ratio:>10.4e}")
        if log_ratio < best_ratio_dev:
            best_ratio_dev = log_ratio
            best_alpha = alpha

    log(f"\nBest scaling exponent: alpha = {best_alpha}")
    log(f"Closest ratio to 1: {10**(-best_ratio_dev):.4f} to {10**(best_ratio_dev):.4f}")

    # Also check what alpha gives EXACT match
    # rho_pred = rho_base * eps^alpha = rho_obs
    # eps^alpha = rho_obs / rho_base
    # alpha = log(rho_obs/rho_base) / log(eps)
    if rho_base > 0:
        alpha_exact = np.log(rho_observed / rho_base) / np.log(eps)
        log(f"\nExact match requires alpha = {alpha_exact:.4f}")
        log(f"Our lattice scaling fit gives alpha = {fcc_fit.get('alpha', '?')}")

    # Save
    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'vacuum_scaling'},
        'cubic':{'data':cubic_data,'fit':cubic_fit},
        'fcc':{'data':fcc_data,'fit':fcc_fit},
        'dark_energy_alpha_scan':{
            'E_inf':float(E_inf),'rho_base':float(rho_base),
            'epsilon':float(eps),'rho_observed':float(rho_observed),
            'best_alpha':float(best_alpha),
            'alpha_exact':float(alpha_exact) if rho_base>0 else None,
            'alphas_tested':[{'alpha':a,
                             'ratio':float(E_inf*E_Planck/V_Planck*eps**a/rho_observed)}
                            for a in alphas_test],
        },
    }
    with open('results/vacuum_scaling_exponent.json','w') as f:
        json.dump(output,f,indent=2)
    log(f"Saved to results/vacuum_scaling_exponent.json")

if __name__=='__main__':
    main()
