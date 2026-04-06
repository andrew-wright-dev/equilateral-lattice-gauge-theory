#!/usr/bin/env python3
"""
THREE PARALLEL TESTS: Sine-Gordon kinks, wave energy transport, diamond cubic.
Tests whether equilateral geometry has physical advantages.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
import json, time, os, sys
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

def build_diamond(N):
    """Diamond cubic: 2 interpenetrating FCC lattices, coord=4, tetrahedral angles."""
    a=1.0
    basis=np.array([
        [0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5],  # FCC 1
        [.25,.25,.25],[.75,.75,.25],[.75,.25,.75],[.25,.75,.75],  # FCC 2
    ])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]);nn=len(pos);box=N*a
    # Diamond NN distance = a*sqrt(3)/4
    nd=a*np.sqrt(3)/4
    tree=cKDTree(pos,boxsize=box)
    anb=tree.query_ball_point(pos,nd*1.15)
    nbs=[sorted(j for j in anb[i] if j!=i)[:4] for i in range(nn)]
    nb_counts=[len(nb) for nb in nbs]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box,nb_counts

# ═══════════════════════════════════════════════════════════════════════════
# TEST 1: SINE-GORDON KINK
# ═══════════════════════════════════════════════════════════════════════════

def run_sg_kink(params):
    """Sine-Gordon kink propagation."""
    delta_x=params['delta_x'];label=params['label']
    direction=np.array([1,0,0],dtype=float)

    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5
    x0=box*0.3;width=3.0

    proj=pos@direction
    # Kink: u = 4*arctan(exp((x-x0)/width))
    u=4.0*np.arctan(np.exp((proj-x0)/width))
    # Wrap for PBC: kink goes from 0 to 2pi
    # Boost by shifting u_prev
    proj_shifted=proj-delta_x
    u_prev=4.0*np.arctan(np.exp((proj_shifted-x0)/width))

    dt2=DT*DT;t0=time.time()
    com_history=[]

    for step in range(TOTAL_STEPS):
        lap=L.dot(u)
        acc=COUPLING*lap-np.sin(u)
        u_next=2*u-u_prev+dt2*acc-DAMPING*(u-u_prev)
        u_prev=u;u=u_next

        if step>0 and step%5000==0:
            mx=np.max(np.abs(u))
            if np.isnan(mx) or mx>100:
                return {'status':'unstable','label':label,'delta_x':delta_x,'step':step}

        if step%2000==0:
            # Track kink position: where u crosses pi
            du=np.abs(u-np.pi)
            kink_idx=np.argmin(du)
            kink_pos=float(proj[kink_idx])
            com_history.append({'step':step,'kink_pos':kink_pos,
                               'max_grad':float(np.max(np.abs(u-u_prev)/DT))})

    elapsed=time.time()-t0
    # Kink speed from position tracking
    if len(com_history)>=4:
        n=len(com_history)
        p1=com_history[n//4]['kink_pos'];s1=com_history[n//4]['step']
        p2=com_history[3*n//4]['kink_pos'];s2=com_history[3*n//4]['step']
        dp=p2-p1;dp-=box*round(dp/box)
        speed=abs(dp)/((s2-s1)*DT) if s2>s1 else 0
    else: speed=0

    total_disp=com_history[-1]['kink_pos']-com_history[1]['kink_pos'] if len(com_history)>1 else 0
    total_disp-=box*round(total_disp/box)

    return {'status':'ok','label':label,'delta_x':delta_x,
            'speed':float(speed),'total_disp':float(abs(total_disp)),
            'time_seconds':round(elapsed,1)}

# ═══════════════════════════════════════════════════════════════════════════
# TEST 2: WAVE PACKET ENERGY TRANSPORT
# ═══════════════════════════════════════════════════════════════════════════

def run_wave_packet(params):
    """Gaussian wave packet energy transport."""
    label=params['label']
    direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction)
    lam=params.get('lam',LAM);mu=params.get('mu',MU)
    A=0.5;w=5.0;k0=np.pi/2

    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5
    x0=box*0.25  # start at 25% of box

    proj=pos@direction
    # Gaussian wave packet
    envelope=A*np.exp(-(proj-x0)**2/(2*w**2))
    u=envelope*np.cos(k0*proj)
    # Momentum: shift u_prev backward
    delta=0.05
    proj_shifted=proj-delta
    envelope_s=A*np.exp(-(proj_shifted-x0)**2/(2*w**2))
    u_prev=envelope_s*np.cos(k0*proj_shifted)

    # Measure initial energy in forward half of box
    forward=proj>x0
    E_init_fwd=float(np.sum(u[forward]**2))
    E_init_total=float(np.sum(u**2))

    dt2=DT*DT;t0=time.time()

    for step in range(TOTAL_STEPS):
        if lam!=0 or mu!=0:
            u_sq=u*u
            nl=lam*u_sq*u+mu*u_sq*u_sq*u  # scalar phi4+phi6
        else:
            nl=0
        lap=L.dot(u)
        acc=COUPLING*lap+nl
        u_next=2*u-u_prev+dt2*acc-DAMPING*(u-u_prev)
        u_prev=u;u=u_next

        if step>0 and step%10000==0:
            mx=np.max(np.abs(u))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'step':step}

    elapsed=time.time()-t0

    # Final energy distribution
    E_final_fwd=float(np.sum(u[forward]**2))
    E_final_total=float(np.sum(u**2))
    # Efficiency: fraction of energy that made it forward
    efficiency=E_final_fwd/E_init_total if E_init_total>0 else 0
    # Energy retention
    retention=E_final_total/E_init_total if E_init_total>0 else 0

    # Track centre of energy
    u2=u**2;total_e2=np.sum(u2)
    if total_e2>1e-15:
        com_final=float(np.sum(proj*u2)/total_e2)
    else: com_final=x0
    displacement=com_final-x0
    displacement-=box*round(displacement/box)

    return {'status':'ok','label':label,'direction':params['direction'],
            'lam':lam,'mu':mu,
            'E_init_total':E_init_total,'E_final_total':E_final_total,
            'E_init_fwd':E_init_fwd,'E_final_fwd':E_final_fwd,
            'efficiency':float(efficiency),'retention':float(retention),
            'displacement':float(displacement),
            'time_seconds':round(elapsed,1)}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log("="*65)
    log("THREE PARALLEL TESTS")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    # Build lattices
    log("Building lattices...")
    t0=time.time()
    L_fcc30,pos_fcc30,nn_fcc30,box_fcc30=build_fcc(30)
    log(f"  FCC N=30: {nn_fcc30} nodes")
    L_cub30,pos_cub30,nn_cub30,box_cub30=build_cubic(30)
    log(f"  Cubic N=30: {nn_cub30} nodes")
    L_dia,pos_dia,nn_dia,box_dia,nb_dia=build_diamond(20)
    log(f"  Diamond N=20: {nn_dia} nodes, coord min={min(nb_dia)} max={max(nb_dia)} "
        f"all_4={sum(1 for c in nb_dia if c==4)}/{nn_dia}")
    log(f"  Build time: {time.time()-t0:.1f}s")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 1: SINE-GORDON KINKS
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 1: SINE-GORDON KINK PROPAGATION")
    log(f"{'='*65}")

    deltas=[0.01,0.05,0.1,0.3,0.5]

    # FCC kinks
    items_fcc=[{'delta_x':d,'label':f'SG_FCC_dx={d}'} for d in deltas]
    log(f"FCC N=30: {len(items_fcc)} kink tests...")
    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_fcc30.data.copy(),L_fcc30.indices.copy(),L_fcc30.indptr.copy(),
                        L_fcc30.shape,pos_fcc30.copy(),nn_fcc30))
    sg_fcc=[]
    for r in pool.imap_unordered(run_sg_kink,items_fcc):
        if r['status']=='ok':
            log(f"  {r['label']}: v={r['speed']:.5f}, disp={r['total_disp']:.2f}")
        else:
            log(f"  {r['label']}: UNSTABLE step {r.get('step')}")
        sg_fcc.append(r)
    pool.close();pool.join()

    # Cubic kinks
    items_cub=[{'delta_x':d,'label':f'SG_Cubic_dx={d}'} for d in deltas]
    log(f"Cubic N=30: {len(items_cub)} kink tests...")
    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_cub30.data.copy(),L_cub30.indices.copy(),L_cub30.indptr.copy(),
                        L_cub30.shape,pos_cub30.copy(),nn_cub30))
    sg_cub=[]
    for r in pool.imap_unordered(run_sg_kink,items_cub):
        if r['status']=='ok':
            log(f"  {r['label']}: v={r['speed']:.5f}, disp={r['total_disp']:.2f}")
        else:
            log(f"  {r['label']}: UNSTABLE step {r.get('step')}")
        sg_cub.append(r)
    pool.close();pool.join()

    # Compare
    log(f"\nSINE-GORDON COMPARISON:")
    log(f"{'delta_x':>8} {'FCC speed':>10} {'FCC disp':>10} {'Cub speed':>10} {'Cub disp':>10}")
    log("-"*50)
    for d in deltas:
        rf=[r for r in sg_fcc if r.get('delta_x')==d and r['status']=='ok']
        rc=[r for r in sg_cub if r.get('delta_x')==d and r['status']=='ok']
        vf=rf[0]['speed'] if rf else 0;df_=rf[0]['total_disp'] if rf else 0
        vc=rc[0]['speed'] if rc else 0;dc=rc[0]['total_disp'] if rc else 0
        log(f"{d:>8.2f} {vf:>10.5f} {df_:>10.2f} {vc:>10.5f} {dc:>10.2f}")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 2: WAVE PACKET ENERGY TRANSPORT
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 2: WAVE PACKET ENERGY TRANSPORT")
    log(f"{'='*65}")

    wp_items=[]
    for lat_name,L,pos,nn in [("FCC",L_fcc30,pos_fcc30,nn_fcc30),
                               ("Cubic",L_cub30,pos_cub30,nn_cub30)]:
        dirs={"[100]":[1,0,0]}
        if lat_name=="FCC":
            dirs["[110]"]=[1,1,0]
            dirs["[111]"]=[1,1,1]
        for dn,dv in dirs.items():
            wp_items.append({'direction':dv,'label':f'{lat_name}_NL_{dn}',
                            'lam':LAM,'mu':MU,'_lat':lat_name,'_L':L,'_pos':pos,'_nn':nn})
            wp_items.append({'direction':dv,'label':f'{lat_name}_LIN_{dn}',
                            'lam':0.0,'mu':0.0,'_lat':lat_name,'_L':L,'_pos':pos,'_nn':nn})

    # Group by lattice and run
    wp_results=[]
    for lat_name,L,pos,nn in [("FCC",L_fcc30,pos_fcc30,nn_fcc30),
                               ("Cubic",L_cub30,pos_cub30,nn_cub30)]:
        items=[i for i in wp_items if i['_lat']==lat_name]
        clean_items=[{k:v for k,v in i.items() if not k.startswith('_')} for i in items]
        log(f"{lat_name}: {len(clean_items)} wave packet tests...")

        pool=Pool(N_WORKERS,initializer=_init,
                  initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                            L.shape,pos.copy(),nn))
        for r in pool.imap_unordered(run_wave_packet,clean_items):
            if r['status']=='ok':
                log(f"  {r['label']}: eff={r['efficiency']:.4f}, "
                    f"ret={r['retention']:.4f}, disp={r['displacement']:.2f}")
            else:
                log(f"  {r['label']}: UNSTABLE")
            wp_results.append(r)
        pool.close();pool.join()

    # Compare
    log(f"\nENERGY TRANSPORT COMPARISON:")
    log(f"{'Label':>25} {'Efficiency':>12} {'Retention':>12} {'Displacement':>14}")
    log("-"*65)
    for r in sorted(wp_results,key=lambda x:x['label']):
        if r['status']=='ok':
            log(f"{r['label']:>25} {r['efficiency']:>12.4f} "
                f"{r['retention']:>12.4f} {r['displacement']:>14.2f}")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 3: DIAMOND CUBIC
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 3: DIAMOND CUBIC VACUUM ENERGY")
    log(f"{'='*65}")

    log(f"Diamond: {nn_dia} nodes, coord 4, tetrahedral angles")
    log(f"Row sums: [{L_dia.sum(axis=1).min():.0f}, {L_dia.sum(axis=1).max():.0f}]")

    # Vacuum energy
    log("Computing eigenvalues...")
    t0=time.time()
    n_eig=min(nn_dia-2,1000)
    evals=eigsh(-L_dia.astype(float),k=n_eig,which='LM',return_eigenvectors=False)
    omega_k=np.sqrt(np.maximum(np.sort(evals),0))
    omega_nz=omega_k[omega_k>1e-10]
    E_per_atom=3*0.5*np.sum(omega_nz)*nn_dia/n_eig/nn_dia
    log(f"Diamond E/atom = {E_per_atom:.4f} ({n_eig} evals, {time.time()-t0:.0f}s)")
    log(f"omega range: {omega_nz.min():.4f} to {omega_nz.max():.4f}")

    # Dispersion along [100]
    log("Dispersion along [100]...")
    k_vals=[2*np.pi*n/20.0 for n in range(1,8)]
    items=[{'k':k,'direction':[1,0,0],'label':f'diamond_k={k:.2f}'} for k in k_vals]

    # Need a dispersion worker for diamond
    def run_disp_diamond(params):
        k=params['k'];direction=np.array(params['direction'],dtype=float)
        direction/=np.linalg.norm(direction);amp=0.3
        L=_get_L();pos=_pos;Nn=_nn
        proj=pos@direction
        u=amp*np.sin(k*proj);u_prev=u.copy()
        ci=Nn//2;transient=TOTAL_STEPS-16384
        ts=np.zeros(16384);rec=0;dt2=DT*DT
        for step in range(TOTAL_STEPS):
            u_sq=u*u;lap=L.dot(u)
            nl=LAM*u_sq*u+MU*u_sq*u_sq*u
            u_next=2*u-u_prev+dt2*(COUPLING*lap+nl)-DAMPING*(u-u_prev)
            u_prev=u;u=u_next
            if step>=transient:ts[rec]=u[ci];rec+=1
            if step>0 and step%10000==0:
                mx=np.max(np.abs(u))
                if np.isnan(mx) or mx>1e6:
                    return {'status':'unstable','k':k}
        spec=np.abs(np.fft.rfft(ts*np.hanning(16384)))/16384
        freqs=np.fft.rfftfreq(16384,d=DT)
        peak_idx=np.argmax(spec[1:])+1
        return {'status':'ok','k':float(k),'omega':float(freqs[peak_idx])}

    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_dia.data.copy(),L_dia.indices.copy(),L_dia.indptr.copy(),
                        L_dia.shape,pos_dia.copy(),nn_dia))
    dia_disp=[]
    for r in pool.imap_unordered(run_disp_diamond,items):
        if r['status']=='ok':
            log(f"  k={r['k']:.3f}: omega={r['omega']:.4f}")
        dia_disp.append(r)
    pool.close();pool.join()

    # Fit mass
    ok_d=sorted([(r['k'],r['omega']) for r in dia_disp if r['status']=='ok'])
    dia_mass=0
    if len(ok_d)>=3:
        ka=np.array([d[0] for d in ok_d]);wa=np.array([d[1] for d in ok_d])
        from numpy.polynomial.polynomial import polyfit
        c=polyfit(ka**2,wa**2,1)
        dia_mass=np.sqrt(abs(c[0]))
        log(f"Diamond effective mass: m={dia_mass:.4f}, c²={c[1]:.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("FINAL SUMMARY")
    log(f"{'='*65}")

    log(f"\n1. SINE-GORDON KINKS:")
    max_fcc=max((r['speed'] for r in sg_fcc if r['status']=='ok'),default=0)
    max_cub=max((r['speed'] for r in sg_cub if r['status']=='ok'),default=0)
    log(f"   FCC max kink speed: {max_fcc:.5f}")
    log(f"   Cubic max kink speed: {max_cub:.5f}")
    if max_fcc>0.001 or max_cub>0.001:
        log(f"   Sine-Gordon kinks PROPAGATE!")
    else:
        log(f"   Kinks do not propagate (too small lattice or wrong parameters)")

    log(f"\n2. WAVE ENERGY TRANSPORT:")
    for lat in ["FCC","Cubic"]:
        nl=[r for r in wp_results if lat in r['label'] and 'NL' in r['label']
            and r['status']=='ok' and '[100]' in r['label']]
        li=[r for r in wp_results if lat in r['label'] and 'LIN' in r['label']
            and r['status']=='ok' and '[100]' in r['label']]
        if nl: log(f"   {lat} NL [100]: eff={nl[0]['efficiency']:.4f}")
        if li: log(f"   {lat} LIN [100]: eff={li[0]['efficiency']:.4f}")
    # FCC anisotropy
    for dn in ["[100]","[110]","[111]"]:
        r=[x for x in wp_results if f'FCC_NL_{dn}' in x['label'] and x['status']=='ok']
        if r: log(f"   FCC NL {dn}: eff={r[0]['efficiency']:.4f}")

    log(f"\n3. DIAMOND CUBIC:")
    log(f"   E/atom = {E_per_atom:.4f}")
    log(f"   Mass = {dia_mass:.4f}")
    log(f"   Comparison:")
    log(f"     FCC  (coord 12, equilateral): E/atom=5.732, m=0.092")
    log(f"     HCP  (coord 12, equilateral): E/atom=5.990")
    log(f"     BCC  (coord  8, non-equil):   E/atom=5.387")
    log(f"     Cubic(coord  6, right angle): E/atom=4.228, m=0.094")
    log(f"     Diamond(coord 4, tetrahedral):E/atom={E_per_atom:.3f}, m={dia_mass:.3f}")

    # Save all
    output={
        'metadata':{'date':datetime.now().isoformat()},
        'sine_gordon':{'fcc':sg_fcc,'cubic':sg_cub},
        'wave_transport':[{k:v for k,v in r.items()} for r in wp_results],
        'diamond':{'E_per_atom':float(E_per_atom),'mass':float(dia_mass),
                   'nodes':nn_dia,'dispersion':ok_d},
    }
    for fname,key in [('sine_gordon_soliton.json','sine_gordon'),
                      ('wave_energy_transport.json','wave_transport'),
                      ('diamond_cubic.json','diamond')]:
        with open(f'results/{fname}','w') as f:
            json.dump({'metadata':output['metadata'],key:output[key]},f,indent=2,default=str)

    log(f"\nSaved to results/sine_gordon_soliton.json, wave_energy_transport.json, diamond_cubic.json")

if __name__=='__main__':
    main()
