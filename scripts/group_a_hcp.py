#!/usr/bin/env python3
"""GROUP A: HCP lattice — same local equilateral structure as FCC, different global symmetry."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT=0.005;COUPLING=1.0;DAMPING=5e-6;LAM=-6.875;MU=0.005
TOTAL_STEPS=65536;FFT_N=16384;N_WORKERS=5  # share workers across groups

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)
def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] [HCP] {msg}",flush=True)

def build_hcp(Nx, Ny, Nz):
    """
    Build HCP lattice with ABAB stacking.
    Layer A: equilateral triangular lattice
    Layer B: shifted by (a/2, a/(2*sqrt(3)))
    Vertical spacing: c = a*sqrt(2/3) for ideal HCP
    """
    a = 1.0  # nearest-neighbour distance parameter
    # In-plane basis vectors for equilateral triangular lattice
    a1 = np.array([a, 0, 0])
    a2 = np.array([a/2, a*np.sqrt(3)/2, 0])
    # Vertical spacing for ideal HCP: c = a*sqrt(8/3)
    c = a * np.sqrt(8.0/3.0)
    # Layer B shift
    shift_B = np.array([a/2, a*np.sqrt(3)/6, c/2])

    positions = []
    for iz in range(Nz):
        for iy in range(Ny):
            for ix in range(Nx):
                # Layer A
                pos_A = ix*a1 + iy*a2 + np.array([0, 0, iz*c])
                positions.append(pos_A)
                # Layer B
                pos_B = pos_A + shift_B
                positions.append(pos_B)

    positions = np.array(positions)
    N_nodes = len(positions)

    # Box dimensions for PBC
    box_x = Nx * a
    box_y = Ny * a * np.sqrt(3) / 2
    box_z = Nz * c
    boxsize = np.array([box_x, box_y, box_z])

    # Wrap positions into box
    for d in range(3):
        positions[:, d] = positions[:, d] % boxsize[d]

    # Find 12 nearest neighbours
    tree = cKDTree(positions, boxsize=boxsize)
    # HCP NN distance = a (in-plane) = a (between layers for ideal packing)
    nn_dist = a
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.15)  # slightly larger tolerance

    neighbours = []
    nb_counts = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)
        nb_counts.append(len(nbs))

    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L[i, i] = -len(neighbours[i])
        for j in neighbours[i]:
            L[i, j] = 1.0

    return csr_matrix(L), positions, N_nodes, boxsize, nb_counts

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
    return csr_matrix(L),pos,nn,box

def run_dispersion(params):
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
            if np.isnan(mx) or mx>1e6: return {'status':'unstable','label':label,'k':k}
    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    peak_idx=np.argmax(spec[1:])+1
    return {'status':'ok','label':label,'k':float(k),'direction':params['direction'],
            'omega':float(freqs[peak_idx])}

def run_soliton(params):
    amp=params['amplitude'];label=params['label']
    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5;centre=np.mean(pos,axis=0);width=3.0
    dx=pos-centre;
    for d in range(3): dx[:,d]-=np.max(pos[:,d])*np.round(dx[:,d]/max(np.max(pos[:,d]),1))
    r=np.sqrt(np.sum(dx**2,axis=1))
    profile=amp*np.exp(-r**2/(2*width**2))
    ux=profile;uy=np.zeros(Nn);uz=np.zeros(Nn)
    ux_p=ux.copy();uy_p=uy.copy();uz_p=uz.copy()
    dt2=DT*DT;t0=time.time()
    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux);lap_y=L.dot(uy);lap_z=L.dot(uz)
        u4=u_sq*u_sq;nl=LAM*u_sq+MU*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz;ux=ux_n;uy=uy_n;uz=uz_n
        if step>0 and step%5000==0:
            mx=max(np.max(np.abs(ux)),np.max(np.abs(uy)),np.max(np.abs(uz)))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'amplitude':amp,'step':step}
    fmag=np.sqrt(ux**2+uy**2+uz**2)
    fp=float(np.max(fmag));surv=fp/amp
    half=fp/2;above=fmag>half
    if np.sum(above)>0:
        te=np.sum(fmag**2)
        com=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/te if te>1e-15 else centre
        dxf=pos-com
        for d in range(3): dxf[:,d]-=np.max(pos[:,d])*np.round(dxf[:,d]/max(np.max(pos[:,d]),1))
        fw=float(np.max(np.sqrt(np.sum(dxf[above]**2,axis=1))))
    else: fw=20
    return {'status':'ok','label':label,'amplitude':amp,'survival':float(surv),
            'final_width':float(fw),'is_soliton':bool(surv>0.3 and fw<9),
            'time_seconds':round(time.time()-t0,1)}

def main():
    log("="*60)
    log("GROUP A: HCP LATTICE COMPARISON")
    log("="*60)
    os.makedirs('results',exist_ok=True)

    # Build HCP ~32000 nodes: Nx=Ny=20, Nz=40 gives 2*20*20*40=32000
    log("Building HCP lattice...")
    t0=time.time()
    # Adjust dimensions to get ~32000 nodes
    Nx,Ny,Nz=20,20,40  # 2*20*20*40 = 32000
    L_hcp,pos_hcp,nn_hcp,box_hcp,nb_hcp=build_hcp(Nx,Ny,Nz)
    log(f"HCP: {nn_hcp} nodes, nnz={L_hcp.nnz}, build={time.time()-t0:.1f}s")
    log(f"Box: [{box_hcp[0]:.2f}, {box_hcp[1]:.2f}, {box_hcp[2]:.2f}]")
    log(f"Neighbours: min={min(nb_hcp)}, max={max(nb_hcp)}, "
        f"all_12={sum(1 for c in nb_hcp if c==12)}/{nn_hcp}")
    log(f"Row sums: [{L_hcp.sum(axis=1).min():.0f}, {L_hcp.sum(axis=1).max():.0f}]")

    # Also build FCC for comparison
    L_fcc,pos_fcc,nn_fcc,box_fcc=build_fcc(20)
    log(f"FCC: {nn_fcc} nodes (for comparison)")

    results = {}

    # ── 1. Vacuum energy ──
    log("\n--- VACUUM ENERGY ---")
    for lat_name,L,nn in [("HCP",L_hcp,nn_hcp),("FCC",L_fcc,nn_fcc)]:
        log(f"  {lat_name}: computing eigenvalues...")
        t0=time.time()
        n_eig=min(nn-2,1000)
        evals=eigsh(-L.astype(float),k=n_eig,which='LM',return_eigenvectors=False)
        omega_k=np.sqrt(np.maximum(np.sort(evals),0))
        omega_nz=omega_k[omega_k>1e-10]
        E_per_atom=0.5*np.sum(omega_nz)*3*nn/n_eig/nn  # 3 for O(3), extrapolate
        log(f"  {lat_name}: E/atom={E_per_atom:.4f} ({n_eig} evals, {time.time()-t0:.0f}s)")
        results[f'{lat_name}_E_per_atom']=float(E_per_atom)

    # ── 2. Dispersion (HCP along 3 directions) ──
    log("\n--- DISPERSION ---")
    # HCP high-symmetry: [100] (Gamma-M), [120] (Gamma-K), [001] (Gamma-A)
    hcp_dirs={"[100]":[1,0,0],"[120]":[1,2,0],"[001]":[0,0,1]}
    k_vals=[2*np.pi*n/20.0 for n in range(1,8)]

    hcp_masses={}
    for dir_name,dir_vec in hcp_dirs.items():
        items=[{'k':k,'direction':dir_vec,'label':f'HCP_{dir_name}_k={k:.2f}'} for k in k_vals]
        pool=Pool(N_WORKERS,initializer=_init,
                  initargs=(L_hcp.data.copy(),L_hcp.indices.copy(),L_hcp.indptr.copy(),
                            L_hcp.shape,pos_hcp.copy(),nn_hcp))
        res=list(pool.imap_unordered(run_dispersion,items))
        pool.close();pool.join()
        ok=sorted([(r['k'],r['omega']) for r in res if r['status']=='ok'])
        if len(ok)>=3:
            ka=np.array([d[0] for d in ok]);wa=np.array([d[1] for d in ok])
            from numpy.polynomial.polynomial import polyfit
            c=polyfit(ka**2,wa**2,1)
            m=np.sqrt(abs(c[0]))
            hcp_masses[dir_name]=float(m)
            log(f"  HCP {dir_name}: m={m:.4f}, c²={c[1]:.4f}")

    # FCC comparison masses (from previous: [100]=0.0917, [110]=0.1265, [111]=0.0988)
    fcc_masses={"[100]":0.0917,"[110]":0.1265,"[111]":0.0988}

    # ── 3. Soliton ──
    log("\n--- SOLITON ---")
    amplitudes=[1.0,4.0,5.0,7.0,10.0]
    items=[{'amplitude':a,'label':f'HCP_sol_A={a}'} for a in amplitudes]
    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_hcp.data.copy(),L_hcp.indices.copy(),L_hcp.indptr.copy(),
                        L_hcp.shape,pos_hcp.copy(),nn_hcp))
    sol_results=[]
    for r in pool.imap_unordered(run_soliton,items):
        tag="SOLITON" if r.get('is_soliton') else "DISPERSED" if r['status']=='ok' else "UNSTABLE"
        log(f"  A={r.get('amplitude','?')}: {tag}, surv={r.get('survival',0):.2f}")
        sol_results.append(r)
    pool.close();pool.join()

    hcp_threshold=min((r['amplitude'] for r in sol_results
                       if r.get('is_soliton')),default=None)

    # ── Summary ──
    log(f"\n{'='*60}")
    log("HCP vs FCC COMPARISON")
    log(f"{'='*60}")

    log(f"\nVacuum energy (E/atom):")
    log(f"  HCP: {results.get('HCP_E_per_atom',0):.4f}")
    log(f"  FCC: {results.get('FCC_E_per_atom',0):.4f}")
    e_hcp=results.get('HCP_E_per_atom',0)
    e_fcc=results.get('FCC_E_per_atom',0)
    if e_fcc>0:
        log(f"  Ratio HCP/FCC: {e_hcp/e_fcc:.4f}")
        if abs(e_hcp/e_fcc-1)<0.1:
            log(f"  SAME within 10%: LOCAL equilateral structure determines vacuum energy")
        else:
            log(f"  DIFFERENT: global stacking arrangement matters")

    log(f"\nEffective masses:")
    log(f"  {'':>8} {'HCP':>8} {'FCC':>8}")
    for d in ["[100]"]:
        mh=hcp_masses.get(d,0);mf=fcc_masses.get(d,0)
        log(f"  {d:>8} {mh:>8.4f} {mf:>8.4f}")
    for d in hcp_masses:
        if d not in ["[100]"]:
            log(f"  {d:>8} {hcp_masses[d]:>8.4f}    —")

    log(f"\nSoliton threshold:")
    log(f"  HCP: A >= {hcp_threshold}")
    log(f"  FCC: A >= 4.0")

    # Save
    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'hcp_comparison'},
        'hcp':{'nodes':nn_hcp,'box':box_hcp.tolist(),
               'E_per_atom':results.get('HCP_E_per_atom'),
               'masses':hcp_masses,
               'soliton_threshold':hcp_threshold,
               'soliton_results':[{k:v for k,v in r.items()} for r in sol_results]},
        'fcc':{'nodes':nn_fcc,'E_per_atom':results.get('FCC_E_per_atom'),
               'masses':fcc_masses},
        'comparison':{'E_ratio':e_hcp/e_fcc if e_fcc>0 else None},
    }
    with open('results/hcp_comparison.json','w') as f:
        json.dump(output,f,indent=2,default=str)
    log(f"Saved to results/hcp_comparison.json")

if __name__=='__main__':
    main()
