#!/usr/bin/env python3
"""
STABILITY BOUNDARY MAPPING
=============================
Find the minimum amplitude for stable wave patterns at different wavelengths.
Test whether |lambda| * A_min^2 * N_pattern is a geometric constant.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6; N_STEPS = 50000; N_WORKERS = 14

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)
def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}",flush=True)

def build_fcc(N):
    a=1.0;basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]);nn=len(pos);box=N*a
    tree=cKDTree(pos,boxsize=box);nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn):L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

def run_pattern(params):
    """Evolve a localised standing wave pattern and measure stability."""
    amp=params['amplitude'];wavelength=params['wavelength']
    lam=params['lam'];mu=params['mu'];label=params['label']

    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5
    centre=np.array([box/2,box/2,box/2])
    dt2=DT*DT

    # Distance from centre (PBC)
    dx=pos-centre;dx-=box*np.round(dx/box)
    r=np.sqrt(np.sum(dx**2,axis=1))
    x_proj=dx[:,0]  # project onto [100]

    # Create localised standing wave: A*sin(2pi*x/L) within sphere of radius L/2
    pattern_radius=wavelength/2.0
    mask=r<pattern_radius
    N_pattern=int(np.sum(mask))

    u=np.zeros(Nn)
    u[mask]=amp*np.sin(2*np.pi*x_proj[mask]/wavelength)
    u_prev=u.copy()

    # Initial energy in pattern volume
    u_sq_0=u*u
    PE_nl_0=lam/4*np.sum(u_sq_0[mask]**2)+mu/6*np.sum(u_sq_0[mask]**3)
    lap_0=L.dot(u)
    PE_h_0=-0.5*COUPLING*np.sum(u[mask]*lap_0[mask])
    E_init_pattern=float(PE_h_0+PE_nl_0)
    E_init_total=float(-0.5*COUPLING*np.dot(u,lap_0)+lam/4*np.sum(u_sq_0**2)+mu/6*np.sum(u_sq_0**3))

    # Evolve
    for step in range(N_STEPS):
        u_sq=u*u
        nl=lam*u_sq*u+mu*u_sq*u_sq*u
        lap=L.dot(u)
        u_next=2*u-u_prev+dt2*(COUPLING*lap+nl)-DAMPING*(u-u_prev)
        u_prev=u;u=u_next
        if step>0 and step%10000==0:
            mx=np.max(np.abs(u))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'amplitude':amp,
                        'wavelength':wavelength,'lam':lam,'N_pattern':N_pattern}

    # Final energy in pattern volume
    u_sq_f=u*u
    E_final_pattern=float(np.sum(u_sq_f[mask]))
    E_final_total=float(np.sum(u_sq_f))
    frac_retained=E_final_pattern/E_final_total if E_final_total>1e-30 else 0
    stable=frac_retained>0.30

    # Self-interaction product
    P=abs(lam)*amp**2*N_pattern

    return {
        'status':'ok','label':label,'amplitude':amp,'wavelength':wavelength,
        'lam':lam,'mu':mu,'N_pattern':N_pattern,
        'E_init_pattern':E_init_pattern,'E_init_total':E_init_total,
        'E_final_pattern':E_final_pattern,'E_final_total':E_final_total,
        'frac_retained':float(frac_retained),'stable':bool(stable),
        'P':float(P),
    }

def main():
    log("="*65)
    log("STABILITY BOUNDARY MAPPING")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    log("Building FCC N=20...")
    L_fcc,pos_fcc,nn_fcc,box_fcc=build_fcc(20)
    log(f"  {nn_fcc} nodes, box={box_fcc}")

    LAM=-8.005;MU=0.00582

    # ═══════════════════════════════════════════════════════════════════
    # STEP 1: Standing wave stability at different wavelengths
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 1: STABILITY vs WAVELENGTH AND AMPLITUDE")
    log(f"{'='*65}")

    wavelengths=[2,3,4,5,6,8,10,15,20]
    amplitudes=[0.01,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0]

    items=[]
    for wl in wavelengths:
        for amp in amplitudes:
            items.append({'wavelength':wl,'amplitude':amp,'lam':LAM,'mu':MU,
                          'label':f'L={wl}_A={amp}'})

    log(f"  {len(wavelengths)} wavelengths x {len(amplitudes)} amplitudes = {len(items)} runs")
    t0=time.time()

    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_fcc.data.copy(),L_fcc.indices.copy(),L_fcc.indptr.copy(),
                        L_fcc.shape,pos_fcc.copy(),nn_fcc))
    results_s1=list(pool.imap_unordered(run_pattern,items))
    pool.close();pool.join()
    log(f"  Complete: {time.time()-t0:.0f}s")

    # Find A_min for each wavelength
    log(f"\n  {'L':>4} {'A_min':>6} {'N_pat':>6} {'P=|l|A^2N':>12} {'frac_ret':>10}")
    log(f"  {'-'*42}")

    boundary=[]
    for wl in wavelengths:
        wl_results=sorted([r for r in results_s1 if r.get('wavelength')==wl
                           and r['status']=='ok'],key=lambda r:r['amplitude'])
        A_min=None
        for r in wl_results:
            if r['stable']:
                A_min=r['amplitude'];break

        if A_min is not None:
            best=[r for r in wl_results if r['amplitude']==A_min][0]
            P=best['P']
            log(f"  {wl:>4} {A_min:>6.2f} {best['N_pattern']:>6} {P:>12.2f} "
                f"{best['frac_retained']:>10.3f}")
            boundary.append({'wavelength':wl,'A_min':A_min,
                             'N_pattern':best['N_pattern'],'P':P,
                             'E_init':best['E_init_total'],
                             'frac_retained':best['frac_retained']})
        else:
            log(f"  {wl:>4}    >1.0   —         —          —")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 2: Analyse the stability boundary
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 2: STABILITY BOUNDARY ANALYSIS")
    log(f"{'='*65}")

    if len(boundary)>=3:
        P_values=[b['P'] for b in boundary]
        P_mean=np.mean(P_values);P_std=np.std(P_values)
        P_cv=P_std/P_mean*100
        log(f"  P = |lambda| * A_min^2 * N_pattern:")
        log(f"  Values: {[f'{p:.1f}' for p in P_values]}")
        log(f"  Mean: {P_mean:.2f} +/- {P_std:.2f}")
        log(f"  CV: {P_cv:.1f}%")
        log(f"  {'CONSTANT' if P_cv<20 else 'VARIABLE'} across wavelengths")

        # Compare to geometric constants
        PHI=(1+np.sqrt(5))/2
        log(f"\n  Comparison to geometric constants:")
        for name,val in [("phi^4",PHI**4),("4*pi",4*np.pi),("24 (tri/node)",24),
                         ("12 (coord)",12),("8*pi",8*np.pi),("phi^4*pi",PHI**4*np.pi),
                         ("48",48),("96",96)]:
            log(f"    {name:>15} = {val:>8.3f}  (P/val = {P_mean/val:.4f})")

        # Also check A_min^2 * N (without lambda)
        AN_values=[b['A_min']**2*b['N_pattern'] for b in boundary]
        AN_mean=np.mean(AN_values)
        log(f"\n  A_min^2 * N_pattern (without lambda):")
        log(f"  Values: {[f'{v:.2f}' for v in AN_values]}")
        log(f"  Mean: {AN_mean:.2f}")
        log(f"  P/|lambda| = A^2*N = {AN_mean:.2f}")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 3: Different lambda values (3 wavelengths only)
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 3: LAMBDA DEPENDENCE")
    log(f"{'='*65}")

    test_wls=[3,8,20]
    test_lams=[-6.0,-9.772]
    step3_boundary=[]

    for lam_t in test_lams:
        mu_t=0.005*lam_t/(-6.875)
        log(f"\n  lambda={lam_t}, mu={mu_t:.5f}")
        items3=[]
        for wl in test_wls:
            for amp in amplitudes:
                items3.append({'wavelength':wl,'amplitude':amp,'lam':lam_t,'mu':mu_t,
                              'label':f'S3_lam={lam_t}_L={wl}_A={amp}'})

        pool=Pool(N_WORKERS,initializer=_init,
                  initargs=(L_fcc.data.copy(),L_fcc.indices.copy(),L_fcc.indptr.copy(),
                            L_fcc.shape,pos_fcc.copy(),nn_fcc))
        res3=list(pool.imap_unordered(run_pattern,items3))
        pool.close();pool.join()

        for wl in test_wls:
            wl_res=sorted([r for r in res3 if r.get('wavelength')==wl
                           and r['status']=='ok'],key=lambda r:r['amplitude'])
            A_min=None
            for r in wl_res:
                if r['stable']:A_min=r['amplitude'];break
            if A_min:
                best=[r for r in wl_res if r['amplitude']==A_min][0]
                P=best['P']
                AN=A_min**2*best['N_pattern']
                log(f"    L={wl}: A_min={A_min:.2f}, N={best['N_pattern']}, "
                    f"P={P:.1f}, A^2*N={AN:.2f}")
                step3_boundary.append({'lam':lam_t,'wavelength':wl,'A_min':A_min,
                                       'N_pattern':best['N_pattern'],'P':P,'AN':AN})
            else:
                log(f"    L={wl}: no stable pattern found")

    # Combine all boundary data
    all_boundary=boundary.copy()
    for s in step3_boundary:
        all_boundary.append(s)

    # Check if P/|lam| is constant
    if step3_boundary:
        all_AN=[b.get('AN',b['A_min']**2*b['N_pattern']) for b in all_boundary if 'A_min' in b]
        log(f"\n  A^2*N across ALL lambda values:")
        log(f"  Values: {[f'{v:.1f}' for v in all_AN]}")
        if all_AN:
            log(f"  Mean: {np.mean(all_AN):.1f}, Std: {np.std(all_AN):.1f}, "
                f"CV: {np.std(all_AN)/np.mean(all_AN)*100:.1f}%")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 4: Connect to dark energy
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 4: CONNECTION TO DARK ENERGY")
    log(f"{'='*65}")

    E_vac_per_node=1.7066  # from eigenvalue sum
    E_PLANCK_GEV=1.221e19

    log(f"  Vacuum energy per node: {E_vac_per_node:.4f}")
    for b in boundary:
        E_pat=b['E_init']
        E_vac_pattern=b['N_pattern']*E_vac_per_node
        E_excess=E_pat-E_vac_pattern
        E_excess_GeV=abs(E_excess)*E_PLANCK_GEV
        log(f"  L={b['wavelength']:>3}: E_pattern={E_pat:>10.2f}, E_vac={E_vac_pattern:>10.2f}, "
            f"E_excess={E_excess:>10.2f} = {E_excess_GeV:.4e} GeV")

    # ═══════════════════════════════════════════════════════════════════
    # STEP 5: Continuous lambda sweep at L=5
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("STEP 5: CONTINUOUS LAMBDA SWEEP AT L=5")
    log(f"{'='*65}")

    lam_sweep=np.arange(-4.0,-12.5,-0.5)
    step5_data=[]

    for lam_s in lam_sweep:
        mu_s=0.005*lam_s/(-6.875)
        # Binary search for A_min
        a_lo=0.01;a_hi=1.0
        for _ in range(8):  # 8 iterations of binary search
            a_mid=(a_lo+a_hi)/2
            item={'wavelength':5,'amplitude':a_mid,'lam':lam_s,'mu':mu_s,
                  'label':f'S5_lam={lam_s:.1f}_A={a_mid:.3f}'}
            # Run directly (sequential, no pool needed for single runs)
            # Actually use pool for speed
            pool=Pool(1,initializer=_init,
                      initargs=(L_fcc.data.copy(),L_fcc.indices.copy(),L_fcc.indptr.copy(),
                                L_fcc.shape,pos_fcc.copy(),nn_fcc))
            r=list(pool.imap(run_pattern,[item]))[0]
            pool.close();pool.join()

            if r['status']=='ok' and r['stable']:
                a_hi=a_mid
            else:
                a_lo=a_mid

        A_min_s=(a_lo+a_hi)/2
        product=abs(lam_s)*A_min_s**2
        log(f"  lam={lam_s:>6.1f}: A_min={A_min_s:.4f}, |lam|*A^2={product:.4f}")
        step5_data.append({'lam':float(lam_s),'A_min':float(A_min_s),
                           'product':float(product)})

    if step5_data:
        products=[d['product'] for d in step5_data]
        log(f"\n  |lambda| * A_min^2 values:")
        log(f"  Mean: {np.mean(products):.4f}, Std: {np.std(products):.4f}, "
            f"CV: {np.std(products)/np.mean(products)*100:.1f}%")
        log(f"  {'CONSTANT' if np.std(products)/np.mean(products)<0.15 else 'VARIABLE'}")

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")
    if boundary:
        log(f"  Stability boundary (lambda={LAM}):")
        log(f"  P = |lam| * A_min^2 * N: {'CONSTANT' if P_cv<20 else 'VARIABLE'} "
            f"(CV={P_cv:.0f}%)")
        log(f"  P mean = {P_mean:.1f}")
    if step5_data:
        log(f"  |lam| * A_min^2 at L=5: {'CONSTANT' if np.std(products)/np.mean(products)<0.15 else 'VARIABLE'}")
        log(f"  Mean = {np.mean(products):.4f}")

    # Save
    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'stability_boundary'},
        'step1_boundary':boundary,
        'step1_all':[{k:v for k,v in r.items()} for r in results_s1
                     if r['status']=='ok'],
        'step3_lambda':step3_boundary,
        'step5_lambda_sweep':step5_data,
    }
    with open('results/stability_boundary.json','w') as f:
        json.dump(output,f,indent=2)
    log("Saved to results/stability_boundary.json")

if __name__=='__main__':
    main()
