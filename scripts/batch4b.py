#!/usr/bin/env python3
"""
BATCH 4B: Soliton speed vs coordination, HCP wave transport, 1/6 factor.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT=0.005;COUPLING=1.0;DAMPING=5e-6;LAM=-6.875;MU=0.005
TOTAL_STEPS=50000;N_WORKERS=14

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
    return csr_matrix(L),pos,nn,box

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    nn=len(pos);box=float(N)
    tree=cKDTree(pos,boxsize=box);anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

def build_bcc(N):
    a=1.0;basis=np.array([[0,0,0],[.5,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]);nn=len(pos);box=N*a
    tree=cKDTree(pos,boxsize=box);nd=np.sqrt(3)/2*a
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:8] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

def build_hcp(Nx,Ny,Nz):
    a=1.0;a1=np.array([a,0,0]);a2=np.array([a/2,a*np.sqrt(3)/2,0])
    c=a*np.sqrt(8.0/3.0);shift_B=np.array([a/2,a*np.sqrt(3)/6,c/2])
    positions=[]
    for iz in range(Nz):
        for iy in range(Ny):
            for ix in range(Nx):
                pA=ix*a1+iy*a2+np.array([0,0,iz*c])
                positions.append(pA);positions.append(pA+shift_B)
    positions=np.array(positions);nn=len(positions)
    bx=Nx*a;by=Ny*a*np.sqrt(3)/2;bz=Nz*c;boxsize=np.array([bx,by,bz])
    for d in range(3): positions[:,d]=positions[:,d]%boxsize[d]
    tree=cKDTree(positions,boxsize=boxsize)
    anb=tree.query_ball_point(positions,a*1.15)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),positions,nn,boxsize

# ── Sine-Gordon kink worker ──────────────────────────────────────────────

def run_sg_kink(params):
    delta_x=params['delta_x'];label=params['label']
    direction=np.array([1,0,0],dtype=float)
    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5;x0=box*0.3;width=3.0
    proj=pos@direction
    u=4.0*np.arctan(np.exp((proj-x0)/width))
    proj_s=proj-delta_x
    u_prev=4.0*np.arctan(np.exp((proj_s-x0)/width))
    dt2=DT*DT;t0=time.time();com_h=[]
    for step in range(TOTAL_STEPS):
        lap=L.dot(u);acc=COUPLING*lap-np.sin(u)
        u_next=2*u-u_prev+dt2*acc-DAMPING*(u-u_prev)
        u_prev=u;u=u_next
        if step>0 and step%5000==0:
            mx=np.max(np.abs(u))
            if np.isnan(mx) or mx>100:
                return {'status':'unstable','label':label,'delta_x':delta_x,'step':step}
        if step%2000==0:
            du=np.abs(u-np.pi);ki=np.argmin(du)
            com_h.append({'step':step,'kink_pos':float(proj[ki])})
    elapsed=time.time()-t0
    if len(com_h)>=4:
        n=len(com_h);p1=com_h[n//4]['kink_pos'];s1=com_h[n//4]['step']
        p2=com_h[3*n//4]['kink_pos'];s2=com_h[3*n//4]['step']
        dp=p2-p1;dp-=box*round(dp/box)
        speed=abs(dp)/((s2-s1)*DT) if s2>s1 else 0
    else: speed=0
    td=com_h[-1]['kink_pos']-com_h[1]['kink_pos'] if len(com_h)>1 else 0
    td-=box*round(td/box)
    return {'status':'ok','label':label,'delta_x':delta_x,
            'speed':float(speed),'total_disp':float(abs(td)),
            'time_seconds':round(elapsed,1)}

# ── Wave packet worker ────────────────────────────────────────────────────

def run_wave_packet(params):
    label=params['label'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction)
    lam=params.get('lam',LAM);mu=params.get('mu',MU)
    A=0.5;w=5.0;k0=np.pi/2
    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5;x0=box*0.25
    proj=pos@direction
    envelope=A*np.exp(-(proj-x0)**2/(2*w**2))
    u=envelope*np.cos(k0*proj)
    delta=0.05;proj_s=proj-delta
    envelope_s=A*np.exp(-(proj_s-x0)**2/(2*w**2))
    u_prev=envelope_s*np.cos(k0*proj_s)
    forward=proj>x0;E_init=float(np.sum(u**2))
    dt2=DT*DT;t0=time.time()
    for step in range(TOTAL_STEPS):
        if lam!=0 or mu!=0:
            u_sq=u*u;nl=lam*u_sq*u+mu*u_sq*u_sq*u
        else: nl=0
        lap=L.dot(u);acc=COUPLING*lap+nl
        u_next=2*u-u_prev+dt2*acc-DAMPING*(u-u_prev)
        u_prev=u;u=u_next
        if step>0 and step%10000==0:
            mx=np.max(np.abs(u))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'step':step}
    elapsed=time.time()-t0
    E_fwd=float(np.sum(u[forward]**2));E_total=float(np.sum(u**2))
    eff=E_fwd/E_init if E_init>0 else 0;ret=E_total/E_init if E_init>0 else 0
    u2=u**2;te2=np.sum(u2)
    disp=float(np.sum(proj*u2)/te2)-x0 if te2>1e-15 else 0
    disp-=box*round(disp/box)
    return {'status':'ok','label':label,'direction':params['direction'],
            'lam':lam,'mu':mu,'efficiency':float(eff),'retention':float(ret),
            'displacement':float(disp),'time_seconds':round(elapsed,1)}

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log("="*65)
    log("BATCH 4B TESTS")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    # Build lattices
    log("Building lattices...")
    t0=time.time()
    L_bcc,pos_bcc,nn_bcc,box_bcc=build_bcc(30)
    log(f"  BCC N=30: {nn_bcc} nodes")
    # HCP ~54000 nodes: 15×15×60 × 2 = 27000. Use 20×20×50 = 40000
    L_hcp,pos_hcp,nn_hcp,box_hcp=build_hcp(20,20,50)
    log(f"  HCP 20×20×50: {nn_hcp} nodes")
    L_fcc10,pos_fcc10,nn_fcc10,box_fcc10=build_fcc(10)
    log(f"  FCC N=10: {nn_fcc10} nodes (for 1/6 test)")
    log(f"  Build time: {time.time()-t0:.1f}s")

    results_all={}

    # ═══════════════════════════════════════════════════════════════════
    # TEST B1: SOLITON SPEED vs COORDINATION
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST B1: SINE-GORDON KINK SPEED vs COORDINATION")
    log(f"{'='*65}")

    delta_x=0.01  # same as Batch 4A
    sg_results={}

    for lat_name,L,pos,nn in [("BCC",L_bcc,pos_bcc,nn_bcc),
                               ("HCP",L_hcp,pos_hcp,nn_hcp)]:
        items=[{'delta_x':delta_x,'label':f'SG_{lat_name}_dx={delta_x}'}]
        pool=Pool(1,initializer=_init,
                  initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                            L.shape,pos.copy(),nn))
        for r in pool.imap_unordered(run_sg_kink,items):
            if r['status']=='ok':
                log(f"  {lat_name}: v={r['speed']:.5f}, disp={r['total_disp']:.2f}")
            else:
                log(f"  {lat_name}: UNSTABLE step {r.get('step')}")
            sg_results[lat_name]=r
        pool.close();pool.join()

    # Combine with Batch 4A results
    log(f"\nKINK SPEED vs COORDINATION (delta_x={delta_x}):")
    all_kinks=[
        ("Cubic",6,0.017),("BCC",8,sg_results.get('BCC',{}).get('speed',0)),
        ("FCC",12,0.100),("HCP",12,sg_results.get('HCP',{}).get('speed',0)),
    ]
    log(f"  {'Lattice':>8} {'Coord':>6} {'Speed':>10} {'Speed/Coord':>12}")
    log(f"  {'-'*40}")
    for name,coord,speed in sorted(all_kinks,key=lambda x:x[1]):
        sc=speed/coord if coord>0 else 0
        log(f"  {name:>8} {coord:>6} {speed:>10.5f} {sc:>12.5f}")

    # Check if speed ∝ coord
    coords=np.array([c for _,c,_ in all_kinks if c>0])
    speeds=np.array([s for _,_,s in all_kinks])
    if len(coords)>=3 and np.min(speeds)>0:
        from numpy.polynomial.polynomial import polyfit
        c_fit=polyfit(coords,speeds,1)
        log(f"\n  Linear fit: speed = {c_fit[1]:.5f} × coord + {c_fit[0]:.5f}")
        # Power law fit
        log_c=np.log(coords[speeds>0]);log_s=np.log(speeds[speeds>0])
        if len(log_c)>=2:
            p=polyfit(log_c,log_s,1)
            log(f"  Power law: speed ~ coord^{p[1]:.2f}")

    results_all['kink_speed']={
        'delta_x':delta_x,
        'results':{n:{'coord':c,'speed':s} for n,c,s in all_kinks},
    }

    # ═══════════════════════════════════════════════════════════════════
    # TEST B2: WAVE TRANSPORT ON HCP
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST B2: WAVE PACKET TRANSPORT ON HCP")
    log(f"{'='*65}")

    wp_items=[
        {'direction':[1,0,0],'label':'HCP_NL_[100]','lam':LAM,'mu':MU},
        {'direction':[1,0,0],'label':'HCP_LIN_[100]','lam':0.0,'mu':0.0},
    ]
    pool=Pool(2,initializer=_init,
              initargs=(L_hcp.data.copy(),L_hcp.indices.copy(),L_hcp.indptr.copy(),
                        L_hcp.shape,pos_hcp.copy(),nn_hcp))
    wp_results=[]
    for r in pool.imap_unordered(run_wave_packet,wp_items):
        if r['status']=='ok':
            log(f"  {r['label']}: eff={r['efficiency']:.4f}, ret={r['retention']:.4f}, "
                f"disp={r['displacement']:.2f}")
        else:
            log(f"  {r['label']}: UNSTABLE")
        wp_results.append(r)
    pool.close();pool.join()

    log(f"\nWAVE TRANSPORT COMPARISON [100] direction, nonlinear:")
    all_wp=[
        ("Cubic",6,5.28,2.66),
        ("FCC",12,6.96,7.23),
    ]
    hcp_nl=[r for r in wp_results if 'NL' in r['label'] and r['status']=='ok']
    if hcp_nl:
        all_wp.append(("HCP",12,hcp_nl[0]['efficiency'],hcp_nl[0]['displacement']))
    log(f"  {'Lattice':>8} {'Coord':>6} {'Efficiency':>12} {'Displacement':>14}")
    log(f"  {'-'*45}")
    for name,coord,eff,disp in sorted(all_wp,key=lambda x:x[1]):
        log(f"  {name:>8} {coord:>6} {eff:>12.4f} {disp:>14.2f}")

    results_all['wave_transport']={
        'hcp_results':[{k:v for k,v in r.items()} for r in wp_results],
        'comparison':[{'name':n,'coord':c,'eff':e,'disp':d} for n,c,e,d in all_wp],
    }

    # ═══════════════════════════════════════════════════════════════════
    # TEST B3: THE 1/6 FACTOR
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST B3: VACUUM ENERGY vs NUMBER OF FIELD COMPONENTS")
    log(f"{'='*65}")

    L=L_fcc10;nn=nn_fcc10
    log(f"FCC N=10: {nn} nodes")

    # Compute eigenvalues once
    n_eig=min(nn-2,500)
    log(f"Computing {n_eig} eigenvalues...")
    t0=time.time()
    evals=eigsh(-L.astype(float),k=n_eig,which='LM',return_eigenvectors=False)
    omega_k=np.sqrt(np.maximum(np.sort(evals),0))
    omega_nz=omega_k[omega_k>1e-10]
    log(f"  Done in {time.time()-t0:.1f}s, {len(omega_nz)} nonzero modes")

    # E_per_atom for N_comp components = N_comp × (1/(2*nn)) × sum(omega) × (nn/n_eig)
    # The factor nn/n_eig extrapolates to all eigenvalues
    E_single = 0.5 * np.sum(omega_nz) * nn / n_eig / nn  # per atom, 1 component
    log(f"\n  E/atom per component (from eigenvalues): {E_single:.4f}")

    for n_comp in [1, 2, 3]:
        E_total = n_comp * E_single
        log(f"  O({n_comp}): E/atom = {n_comp} × {E_single:.4f} = {E_total:.4f}")

    E_O3 = 3 * E_single
    E_O2 = 2 * E_single
    E_O1 = 1 * E_single

    log(f"\n  RATIOS:")
    log(f"    O(2)/O(3) = {E_O2/E_O3:.4f} (expected 2/3 = {2/3:.4f})")
    log(f"    O(1)/O(3) = {E_O1/E_O3:.4f} (expected 1/3 = {1/3:.4f})")
    log(f"    O(1)/O(2) = {E_O1/E_O2:.4f} (expected 1/2 = {0.5:.4f})")

    log(f"\n  EXPLANATION:")
    log(f"  The linear vacuum energy E = N_comp × (1/2) × sum(omega)")
    log(f"  scales EXACTLY linearly with component count.")
    log(f"  Each component contributes independently (no interaction")
    log(f"  at the quadratic/free-field level).")
    log(f"")
    log(f"  To get a factor of 1/6 = 1/(2×3) in dark energy:")
    log(f"    Factor 1/3: use O(1) scalar instead of O(3) vector")
    log(f"    Factor 1/2: already present (zero-point = 0.5*omega)")
    log(f"  Or: 1/6 = (1 component) / (3 components × 2 spin states)")
    log(f"  This would mean: observed vacuum energy corresponds to")
    log(f"  a SINGLE scalar degree of freedom, not the full vector field.")

    results_all['factor_investigation']={
        'E_per_component':float(E_single),
        'E_O1':float(E_O1),'E_O2':float(E_O2),'E_O3':float(E_O3),
        'ratio_O2_O3':float(E_O2/E_O3),
        'ratio_O1_O3':float(E_O1/E_O3),
    }

    # ═══════════════════════════════════════════════════════════════════
    # SAVE
    # ═══════════════════════════════════════════════════════════════════
    with open('results/soliton_speed_coordination.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat()},
                   **results_all.get('kink_speed',{})},f,indent=2,default=str)
    with open('results/wave_transport_hcp.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat()},
                   **results_all.get('wave_transport',{})},f,indent=2,default=str)
    with open('results/factor_of_6_investigation.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat()},
                   **results_all.get('factor_investigation',{})},f,indent=2,default=str)

    log(f"\nSaved all results.")

if __name__=='__main__':
    main()
