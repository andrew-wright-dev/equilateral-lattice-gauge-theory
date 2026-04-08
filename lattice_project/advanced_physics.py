#!/usr/bin/env python3
"""
ADVANCED PHYSICS TESTS
========================
Test 1: Multi-band dispersion (3 frequency bands × 3 directions × 2 lattices)
Test 2: Vacuum energy from dispersion (FCC vs Cubic vs Disordered)
Test 3: Analytical one-loop mass prediction vs numerical
Test 4: SU(2) spinor field dispersion and mass
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT=0.005; COUPLING=1.0; DAMPING=5e-6; LAM=-6.875; MU=0.005
TOTAL_STEPS=65536; FFT_N=16384; N_WORKERS=14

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
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box,nbs

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    nn=len(pos);box=float(N)
    tree=cKDTree(pos,boxsize=box);anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box,nbs

def build_disordered(n,box):
    rng=np.random.RandomState(12345);pos=rng.uniform(0,box,size=(n,3));nn=n
    tree=cKDTree(pos,boxsize=box);_,idx=tree.query(pos,k=7)
    nb_s=[set() for _ in range(nn)]
    for i in range(nn):
        for j in idx[i,1:]: nb_s[i].add(j);nb_s[j].add(i)
    nbs=[sorted(s) for s in nb_s]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box,nbs


# ═══════════════════════════════════════════════════════════════════════════
# TEST 1: MULTI-BAND DISPERSION
# ═══════════════════════════════════════════════════════════════════════════

def run_multiband_disp(params):
    """Evolve plane wave, extract 3 strongest frequency peaks."""
    k=params['k'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction);label=params['label'];amp=0.3

    L=_get_L();pos=_pos;Nn=_nn
    proj=pos@direction
    ux=amp*np.sin(k*proj);uy=np.zeros(Nn);uz=np.zeros(Nn)
    ux_p=ux.copy();uy_p=uy.copy();uz_p=uz.copy()

    ci=Nn//2;transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N);rec=0;dt2=DT*DT

    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux);lap_y=L.dot(uy);lap_z=L.dot(uz)
        u4=u_sq*u_sq;nl=LAM*u_sq+MU*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz;ux=ux_n;uy=uy_n;uz=uz_n
        if step>=transient:ts[rec]=ux[ci];rec+=1
        if step>0 and step%10000==0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'k':k}

    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)

    # Find 3 strongest peaks (local maxima)
    peaks=[]
    for i in range(2,len(spec)-1):
        if spec[i]>spec[i-1] and spec[i]>spec[i+1] and spec[i]>0.001*np.max(spec[1:]):
            peaks.append((float(freqs[i]),float(spec[i])))
    peaks.sort(key=lambda x:-x[1])  # sort by amplitude
    top3=peaks[:3]

    return {'status':'ok','label':label,'k':float(k),
            'direction':params['direction'],
            'peaks':[{'omega':p[0],'amp':p[1]} for p in top3],
            'n_peaks':len(peaks)}


# ═══════════════════════════════════════════════════════════════════════════
# TEST 4: SU(2) SPINOR FIELD
# ═══════════════════════════════════════════════════════════════════════════

def run_spinor_disp(params):
    """Spinor field dispersion: 2-component complex field with SU(2) coupling."""
    k=params['k'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction);label=params['label'];amp=0.3

    L=_get_L();pos=_pos;Nn=_nn
    proj=pos@direction;dt2=DT*DT

    # 2-component complex spinor: psi = (psi1, psi2), each complex
    # Represent as 4 real fields: psi1_re, psi1_im, psi2_re, psi2_im
    rng=np.random.RandomState(42)
    p1r=amp*np.sin(k*proj); p1i=np.zeros(Nn)
    p2r=np.zeros(Nn); p2i=amp*np.cos(k*proj)
    p1r_p=p1r.copy();p1i_p=p1i.copy();p2r_p=p2r.copy();p2i_p=p2i.copy()

    ci=Nn//2;transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N);rec=0

    for step in range(TOTAL_STEPS):
        # |psi|^2 = |psi1|^2 + |psi2|^2
        psi_sq=p1r*p1r+p1i*p1i+p2r*p2r+p2i*p2i

        # Laplacian of each component
        Lp1r=L.dot(p1r);Lp1i=L.dot(p1i);Lp2r=L.dot(p2r);Lp2i=L.dot(p2i)

        # SU(2) nonlinear: lambda * |psi|^2 * psi_component
        nl=LAM*psi_sq

        # Verlet for each real component
        p1r_n=2*p1r-p1r_p+dt2*(COUPLING*Lp1r+nl*p1r)-DAMPING*(p1r-p1r_p)
        p1i_n=2*p1i-p1i_p+dt2*(COUPLING*Lp1i+nl*p1i)-DAMPING*(p1i-p1i_p)
        p2r_n=2*p2r-p2r_p+dt2*(COUPLING*Lp2r+nl*p2r)-DAMPING*(p2r-p2r_p)
        p2i_n=2*p2i-p2i_p+dt2*(COUPLING*Lp2i+nl*p2i)-DAMPING*(p2i-p2i_p)

        p1r_p=p1r;p1i_p=p1i;p2r_p=p2r;p2i_p=p2i
        p1r=p1r_n;p1i=p1i_n;p2r=p2r_n;p2i=p2i_n

        if step>=transient:ts[rec]=p1r[ci];rec+=1
        if step>0 and step%10000==0:
            mx=max(np.max(np.abs(p1r)),np.max(np.abs(p1i)),
                   np.max(np.abs(p2r)),np.max(np.abs(p2i)))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'k':k}

    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    peak_idx=np.argmax(spec[1:])+1
    omega=float(freqs[peak_idx])

    return {'status':'ok','label':label,'k':float(k),
            'direction':params['direction'],'omega':omega}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log("="*65)
    log("ADVANCED PHYSICS TESTS")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    # Build lattices
    log("Building lattices...")
    L_fcc,pos_fcc,nn_fcc,box_fcc,nbs_fcc=build_fcc(20)
    log(f"  FCC N=20: {nn_fcc} nodes")
    L_cub,pos_cub,nn_cub,box_cub,nbs_cub=build_cubic(20)
    log(f"  Cubic N=20: {nn_cub} nodes")
    L_dis,pos_dis,nn_dis,box_dis,nbs_dis=build_disordered(8000,20.0)
    log(f"  Disordered: {nn_dis} nodes")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 1: MULTI-BAND DISPERSION
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 1: MULTI-BAND DISPERSION")
    log(f"{'='*65}")

    k_vals=[2*np.pi*n/20.0 for n in range(1,11)]

    lattice_configs=[
        ("FCC",L_fcc,pos_fcc,nn_fcc,
         {"[100]":[1,0,0],"[110]":[1,1,0],"[111]":[1,1,1]}),
        ("Cubic",L_cub,pos_cub,nn_cub,
         {"[100]":[1,0,0],"[111]":[1,1,1]}),
    ]

    multiband_results={}

    for lat_name,L,pos,nn,directions in lattice_configs:
        log(f"\n  {lat_name}:")
        multiband_results[lat_name]={}

        for dir_name,dir_vec in directions.items():
            items=[{'k':k,'direction':dir_vec,
                    'label':f'{lat_name}_{dir_name}_k={k:.2f}'} for k in k_vals]

            pool=Pool(N_WORKERS,initializer=_init,
                      initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                                L.shape,pos.copy(),nn))
            results=list(pool.imap_unordered(run_multiband_disp,items))
            pool.close();pool.join()

            ok=sorted([r for r in results if r['status']=='ok'],key=lambda r:r['k'])

            # Separate into bands
            bands={0:[],1:[],2:[]}
            for r in ok:
                for bi,p in enumerate(r['peaks']):
                    if bi<3: bands[bi].append((r['k'],p['omega']))

            multiband_results[lat_name][dir_name]={'bands':bands}

            # Fit mass for each band
            for bi in range(3):
                bd=sorted(bands[bi])
                if len(bd)>=3:
                    ka=np.array([d[0] for d in bd[:7]])
                    wa=np.array([d[1] for d in bd[:7]])
                    from numpy.polynomial.polynomial import polyfit
                    c=polyfit(ka**2,wa**2,1)
                    m=np.sqrt(abs(c[0]))
                    multiband_results[lat_name][f"{dir_name}_band{bi}_mass"]=float(m)
                    log(f"    {dir_name} band {bi}: m={m:.4f} (c²={c[1]:.4f})")
                else:
                    log(f"    {dir_name} band {bi}: insufficient data ({len(bd)} points)")

    # Collect all masses and compute ratios
    log(f"\n  ALL EFFECTIVE MASSES:")
    all_masses=[]
    mass_labels=[]
    for lat_name in ["FCC","Cubic"]:
        d=multiband_results.get(lat_name,{})
        for key in sorted(d.keys()):
            if '_mass' in key:
                m=d[key]
                all_masses.append(m)
                mass_labels.append(f"{lat_name}_{key.replace('_mass','')}")
                log(f"    {mass_labels[-1]}: m={m:.4f}")

    targets={"down/up":2.136,"Higgs/W":1.556,"bottom/charm":3.266,"inv_muon/pion":1.321}

    if len(all_masses)>=2:
        log(f"\n  MASS RATIOS ({len(all_masses)} masses, C({len(all_masses)},2)="
            f"{len(all_masses)*(len(all_masses)-1)//2} pairs):")
        mass_matches=[]
        for i in range(len(all_masses)):
            for j in range(i+1,len(all_masses)):
                r=all_masses[j]/all_masses[i] if all_masses[i]>0 else 0
                r_inv=all_masses[i]/all_masses[j] if all_masses[j]>0 else 0
                for rv in [r,r_inv]:
                    for name,target in targets.items():
                        err=abs(rv-target)/target
                        if err<0.10:
                            mass_matches.append({
                                'name':name,'target':target,'measured':float(rv),
                                'error':float(err),
                                'm1_label':mass_labels[i],'m2_label':mass_labels[j],
                                'm1':float(all_masses[i]),'m2':float(all_masses[j])})
                            log(f"    {mass_labels[j]}/{mass_labels[i]} = {rv:.4f} "
                                f"~ {name} (target {target:.3f}, err={err:.2%})")

        # Chance probability
        n_pairs=len(all_masses)*(len(all_masses)-1)  # both directions
        # For each pair, ratio falls in a ~0.2 window (10% of target ~2)
        # Ratio range is roughly [min/max, max/min] ~ [0.1, 10]
        # P(one match) ~ 0.2/10 = 0.02 per pair per target
        # P(at least 1 match among n_pairs for 1 target) ~ 1-(1-0.02)^n_pairs
        p_one = 1-(1-0.02)**n_pairs
        log(f"\n  Chance estimate: {n_pairs} ratio pairs, "
            f"P(1 match per target) ~ {p_one:.2%}")
        log(f"  Matches found: {len(mass_matches)}")
    else:
        mass_matches=[]

    # ═══════════════════════════════════════════════════════════════════
    # TEST 2: VACUUM ENERGY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 2: VACUUM ENERGY FROM DISPERSION")
    log(f"{'='*65}")

    # Use the linear Laplacian eigenvalues to compute vacuum energy
    # E_vac = (1/2V) sum_k omega(k) where omega(k) = sqrt(eigenvalue)
    # For the discrete Laplacian, eigenvalues are negative, so omega = sqrt(-eigenval)

    vac_results={}
    for lat_name,L,nn,box in [("FCC",L_fcc,nn_fcc,box_fcc),
                               ("Cubic",L_cub,nn_cub,box_cub),
                               ("Disordered",L_dis,nn_dis,box_dis)]:
        log(f"\n  {lat_name} ({nn} nodes):")
        # For large sparse matrices, compute a subset of eigenvalues
        # Use the Laplacian spectrum: eigenvalues of -L are >= 0
        # For small enough matrices, compute all; for large, sample
        if nn <= 10000:
            from scipy.sparse.linalg import eigsh
            # -L is positive semidefinite; get largest eigenvalues of -L
            n_eig = min(nn-2, 500)
            evals = eigsh(-L.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
            evals = np.sort(evals)
            # omega = sqrt(eigenvalue) for the harmonic part
            omega_k = np.sqrt(np.maximum(evals, 0))
            # Linear vacuum energy: E = (1/2) sum omega
            E_vac_linear = 0.5 * np.sum(omega_k)
            # With nonlinear correction: add one-loop shift
            # m² = lambda/(2N) * sum_k 1/omega(k)
            omega_nz = omega_k[omega_k > 1e-10]
            m_sq_oneloop = abs(LAM) / (2.0 * nn) * np.sum(1.0 / omega_nz)
            m_oneloop = np.sqrt(m_sq_oneloop) if m_sq_oneloop > 0 else 0

            V = box**3
            E_density = E_vac_linear / V

            log(f"    Eigenvalues computed: {n_eig}")
            log(f"    omega range: {omega_k[omega_k>0].min():.4f} to {omega_k.max():.4f}")
            log(f"    Vacuum energy (linear): E = {E_vac_linear:.2f}")
            log(f"    Vacuum energy density: {E_density:.4f}")
            log(f"    One-loop mass: m = {m_oneloop:.4f}")

            vac_results[lat_name]={
                'n_eigenvalues':int(n_eig),
                'omega_min':float(omega_k[omega_k>0].min()),
                'omega_max':float(omega_k.max()),
                'E_vac_linear':float(E_vac_linear),
                'E_density':float(E_density),
                'volume':float(V),
                'm_oneloop':float(m_oneloop),
            }
        else:
            log(f"    Skipping eigenvalue computation (N={nn} too large)")
            # Use a sample of eigenvalues
            from scipy.sparse.linalg import eigsh
            n_eig=500
            evals=eigsh(-L.astype(float),k=n_eig,which='LM',return_eigenvectors=False)
            evals=np.sort(evals)
            omega_k=np.sqrt(np.maximum(evals,0))
            # Extrapolate: total ~ n_eig/nn * sum * nn
            E_vac_est=0.5*np.sum(omega_k)*nn/n_eig
            V=box**3; E_density=E_vac_est/V
            omega_nz=omega_k[omega_k>1e-10]
            m_sq=abs(LAM)/(2.0*nn)*np.sum(1.0/omega_nz)*nn/n_eig
            m_ol=np.sqrt(m_sq) if m_sq>0 else 0
            log(f"    Sample eigenvalues: {n_eig}/{nn}")
            log(f"    Estimated E_density: {E_density:.4f}")
            log(f"    One-loop mass estimate: {m_ol:.4f}")
            vac_results[lat_name]={
                'n_eigenvalues':int(n_eig),'E_density':float(E_density),
                'volume':float(V),'m_oneloop':float(m_ol)}

    # ═══════════════════════════════════════════════════════════════════
    # TEST 3: ANALYTICAL MASS PREDICTION
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 3: ANALYTICAL vs NUMERICAL MASS")
    log(f"{'='*65}")

    for lat_name in ["FCC","Cubic","Disordered"]:
        vr=vac_results.get(lat_name,{})
        m_analytical=vr.get('m_oneloop',0)
        # Numerical mass from Batch 2 dispersion test
        numerical_masses={"FCC":0.0917,"Cubic":0.0943,"Disordered":0.0834}
        m_numerical=numerical_masses.get(lat_name,0)
        if m_analytical>0 and m_numerical>0:
            ratio=m_analytical/m_numerical
            log(f"  {lat_name}: analytical={m_analytical:.4f}, "
                f"numerical={m_numerical:.4f}, ratio={ratio:.3f}")
        else:
            log(f"  {lat_name}: insufficient data")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 4: SU(2) SPINOR FIELD
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 4: SU(2) SPINOR FIELD DISPERSION")
    log(f"{'='*65}")

    k_vals_spinor=[2*np.pi*n/20.0 for n in range(1,11)]
    items=[{'k':k,'direction':[1,0,0],
            'label':f'spinor_k={k:.2f}'} for k in k_vals_spinor]

    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_fcc.data.copy(),L_fcc.indices.copy(),L_fcc.indptr.copy(),
                        L_fcc.shape,pos_fcc.copy(),nn_fcc))
    spinor_results=[]
    for r in pool.imap_unordered(run_spinor_disp,items):
        if r['status']=='ok':
            log(f"  k={r['k']:.3f}: omega={r['omega']:.4f}")
        else:
            log(f"  k={r['k']:.3f}: UNSTABLE")
        spinor_results.append(r)
    pool.close();pool.join()

    # Fit spinor mass
    ok_sp=sorted([(r['k'],r['omega']) for r in spinor_results if r['status']=='ok'])
    spinor_mass=0
    if len(ok_sp)>=3:
        ka=np.array([d[0] for d in ok_sp[:7]])
        wa=np.array([d[1] for d in ok_sp[:7]])
        from numpy.polynomial.polynomial import polyfit
        c=polyfit(ka**2,wa**2,1)
        spinor_mass=np.sqrt(abs(c[0]))
        log(f"\n  Spinor mass: m_spinor = {spinor_mass:.4f}")
        log(f"  Vector mass: m_vector = 0.0917 (from Batch 2)")
        if spinor_mass>0:
            ratio=0.0917/spinor_mass
            log(f"  Ratio m_vector/m_spinor = {ratio:.4f}")

    # Also run vector O(3) for direct comparison on same lattice
    log("\n  Running O(3) vector for direct comparison...")
    items_vec=[{'k':k,'direction':[1,0,0],
                'label':f'vector_k={k:.2f}'} for k in k_vals_spinor]
    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_fcc.data.copy(),L_fcc.indices.copy(),L_fcc.indptr.copy(),
                        L_fcc.shape,pos_fcc.copy(),nn_fcc))
    vector_results=[]
    for r in pool.imap_unordered(run_multiband_disp,items_vec):
        if r['status']=='ok' and r['peaks']:
            vector_results.append((r['k'],r['peaks'][0]['omega']))
    pool.close();pool.join()

    vector_mass=0
    if len(vector_results)>=3:
        vr_s=sorted(vector_results)
        ka=np.array([d[0] for d in vr_s[:7]])
        wa=np.array([d[1] for d in vr_s[:7]])
        c=polyfit(ka**2,wa**2,1)
        vector_mass=np.sqrt(abs(c[0]))
        log(f"  Vector mass (this run): m_vector = {vector_mass:.4f}")
        if spinor_mass>0 and vector_mass>0:
            log(f"  m_vector/m_spinor = {vector_mass/spinor_mass:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("FINAL SUMMARY")
    log(f"{'='*65}")

    log("\n1. MULTI-BAND MASSES:")
    for lat_name in ["FCC","Cubic"]:
        d=multiband_results.get(lat_name,{})
        for key in sorted(d.keys()):
            if '_mass' in key:
                log(f"   {lat_name} {key}: {d[key]:.4f}")

    log(f"\n   Mass ratio matches: {len(mass_matches)}")
    for m in mass_matches:
        log(f"   {m['m1_label']} / {m['m2_label']} = {m['measured']:.4f} "
            f"~ {m['name']} (err={m['error']:.2%})")

    log("\n2. VACUUM ENERGY DENSITY:")
    for lat_name in ["FCC","Cubic","Disordered"]:
        vr=vac_results.get(lat_name,{})
        if 'E_density' in vr:
            log(f"   {lat_name}: E_density = {vr['E_density']:.4f}")

    log("\n3. ANALYTICAL vs NUMERICAL MASS:")
    for lat_name in ["FCC","Cubic","Disordered"]:
        vr=vac_results.get(lat_name,{})
        m_a=vr.get('m_oneloop',0)
        m_n={"FCC":0.0917,"Cubic":0.0943,"Disordered":0.0834}.get(lat_name,0)
        log(f"   {lat_name}: one-loop={m_a:.4f}, numerical={m_n:.4f}")

    log(f"\n4. SPINOR vs VECTOR MASS:")
    log(f"   Spinor (SU(2)):  m = {spinor_mass:.4f}")
    log(f"   Vector (O(3)):   m = {vector_mass:.4f}")
    if spinor_mass>0 and vector_mass>0:
        log(f"   Ratio: {vector_mass/spinor_mass:.4f}")

    # Save
    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'advanced_physics'},
        'multiband':multiband_results,
        'mass_ratio_matches':mass_matches,
        'vacuum_energy':vac_results,
        'spinor':{'dispersion':[(r['k'],r['omega']) for r in spinor_results if r['status']=='ok'],
                  'mass':float(spinor_mass)},
        'vector':{'mass':float(vector_mass)},
    }
    with open('results/multiband_dispersion.json','w') as f:
        json.dump({k:v for k,v in output.items() if k in ['metadata','multiband','mass_ratio_matches']},
                  f,indent=2,default=str)
    with open('results/vacuum_energy_from_dispersion.json','w') as f:
        json.dump({k:v for k,v in output.items() if k in ['metadata','vacuum_energy']},
                  f,indent=2,default=str)
    with open('results/analytical_mass_prediction.json','w') as f:
        json.dump({k:v for k,v in output.items() if k in ['metadata','vacuum_energy']},
                  f,indent=2,default=str)
    with open('results/spinor_test.json','w') as f:
        json.dump({k:v for k,v in output.items() if k in ['metadata','spinor','vector']},
                  f,indent=2,default=str)

    log(f"\nResults saved to results/multiband_dispersion.json, "
        f"vacuum_energy_from_dispersion.json, analytical_mass_prediction.json, "
        f"spinor_test.json")


if __name__=='__main__':
    main()
