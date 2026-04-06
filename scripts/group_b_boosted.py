#!/usr/bin/env python3
"""GROUP B: Boosted solitons — proper velocity kick for propagation test."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT=0.005;COUPLING=1.0;DAMPING=5e-6;LAM=-6.875;MU=0.005
TOTAL_STEPS=65536;FFT_N=16384;N_WORKERS=5

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)
def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] [BOOST] {msg}",flush=True)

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

def run_boosted(params):
    """Soliton with proper Lorentz-like boost via shifted u_prev."""
    delta_x=params['delta_x'];label=params['label']
    lam=params.get('lam',LAM);mu=params.get('mu',MU)
    direction=np.array(params.get('direction',[1,0,0]),dtype=float)
    direction/=np.linalg.norm(direction)
    amp=5.0;width=3.0

    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5
    # Place soliton at x=5 (not centre, so it has room to propagate)
    centre=np.array([5.0, box/2, box/2])

    dx=pos-centre; dx-=box*np.round(dx/box)
    r=np.sqrt(np.sum(dx**2,axis=1))
    profile=amp*np.exp(-r**2/(2*width**2))

    ux=profile;uy=np.zeros(Nn);uz=np.zeros(Nn)

    # BOOST: shift the Gaussian backwards by delta_x along direction
    # u_prev = Gaussian centred at (centre - delta_x * direction)
    # This gives initial velocity v = delta_x / dt along direction
    centre_prev=centre - delta_x*direction
    dx_prev=pos-centre_prev; dx_prev-=box*np.round(dx_prev/box)
    r_prev=np.sqrt(np.sum(dx_prev**2,axis=1))
    profile_prev=amp*np.exp(-r_prev**2/(2*width**2))
    ux_p=profile_prev;uy_p=np.zeros(Nn);uz_p=np.zeros(Nn)

    dt2=DT*DT;t0=time.time()
    com_history=[]

    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux);lap_y=L.dot(uy);lap_z=L.dot(uz)
        u4=u_sq*u_sq;nl=lam*u_sq+mu*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz;ux=ux_n;uy=uy_n;uz=uz_n

        if step>0 and step%5000==0:
            mx=max(np.max(np.abs(ux)),np.max(np.abs(uy)),np.max(np.abs(uz)))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'delta_x':delta_x,'step':step}

        if step%1000==0:
            fmag=np.sqrt(ux**2+uy**2+uz**2)
            te=np.sum(fmag**2)
            if te>1e-15:
                com=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/te
            else: com=centre
            dcom=com-centre;dcom-=box*np.round(dcom/box)
            proj=float(np.dot(dcom,direction))
            peak=float(np.max(fmag))
            # Energy
            v_field=(ux-ux_p)/DT
            KE=0.5*np.sum(v_field**2)
            PE=-0.5*COUPLING*np.dot(ux,L.dot(ux))
            com_history.append({'step':step,'proj':proj,'peak':peak,
                                'KE':float(KE),'PE':float(PE)})

    elapsed=time.time()-t0
    fmag=np.sqrt(ux**2+uy**2+uz**2)
    final_peak=float(np.max(fmag))
    survival=final_peak/amp

    # Speed from COM displacement (use steps 5000-60000 to avoid transients)
    early=[h for h in com_history if 5000<=h['step']<=10000]
    late=[h for h in com_history if 55000<=h['step']<=60000]
    if early and late:
        d_proj=late[0]['proj']-early[0]['proj']
        d_time=(late[0]['step']-early[0]['step'])*DT
        speed=abs(d_proj)/d_time if d_time>0 else 0
    else: speed=0

    # Width
    half=final_peak/2;above=fmag>half
    if np.sum(above)>0:
        te2=np.sum(fmag**2)
        com2=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/te2 if te2>1e-15 else centre
        dxf=pos-com2;dxf-=box*np.round(dxf/box)
        fw=float(np.max(np.sqrt(np.sum(dxf[above]**2,axis=1))))
    else: fw=box/2

    total_displacement=abs(com_history[-1]['proj']-com_history[5]['proj']) if len(com_history)>5 else 0
    is_soliton=survival>0.3 and fw<width*3

    return {'status':'ok','label':label,'delta_x':delta_x,
            'lam':lam,'mu':mu,'direction':params.get('direction',[1,0,0]),
            'survival':float(survival),'speed':float(speed),
            'final_width':float(fw),'is_soliton':bool(is_soliton),
            'total_displacement':float(total_displacement),
            'initial_v':float(delta_x/DT),
            'final_energy':float(com_history[-1]['KE']+com_history[-1]['PE']) if com_history else 0,
            'time_seconds':round(elapsed,1)}

def main():
    log("="*60)
    log("GROUP B: BOOSTED SOLITONS")
    log("="*60)
    os.makedirs('results',exist_ok=True)

    log("Building FCC N=30...")
    L,pos,nn,box=build_fcc(30)
    log(f"FCC N=30: {nn} nodes, nnz={L.nnz}")

    c_lattice=0.151

    # 8 boost velocities
    deltas=[0.001,0.005,0.01,0.02,0.05,0.1,0.2,0.5]
    items=[{'delta_x':d,'label':f'boost_dx={d}','direction':[1,0,0]} for d in deltas]

    # Linear control at delta_x=0.1
    items.append({'delta_x':0.1,'label':'LINEAR_dx=0.1','direction':[1,0,0],
                  'lam':0.0,'mu':0.0})

    # Anisotropy: best speed in [110] and [111]
    best_delta=0.1  # reasonable boost
    items.append({'delta_x':best_delta,'label':f'boost_[110]_dx={best_delta}',
                  'direction':[1,1,0]})
    items.append({'delta_x':best_delta,'label':f'boost_[111]_dx={best_delta}',
                  'direction':[1,1,1]})

    log(f"Testing {len(items)} configurations...")

    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                        L.shape,pos.copy(),nn))
    results=[]
    for r in pool.imap_unordered(run_boosted,items):
        if r['status']=='ok':
            vc=r['speed']/c_lattice if c_lattice>0 else 0
            tag="SOLITON" if r['is_soliton'] else "DISPERSED"
            log(f"  {r['label']}: v={r['speed']:.5f}, v/c={vc:.4f}, "
                f"disp={r['total_displacement']:.2f}, surv={r['survival']:.2f}, {tag}")
        else:
            log(f"  {r['label']}: UNSTABLE step {r.get('step')}")
        results.append(r)
    pool.close();pool.join()

    # Summary
    log(f"\n{'='*60}")
    log("SPEED vs BOOST")
    log(f"{'='*60}")
    log(f"{'delta_x':>8} {'v_init':>8} {'v_meas':>10} {'v/c':>8} "
        f"{'disp':>8} {'surv':>6} {'sol':>5}")
    log("-"*60)
    nl_results=sorted([r for r in results if r['status']=='ok' and r.get('lam',LAM)!=0],
                      key=lambda r:r['delta_x'])
    for r in nl_results:
        vc=r['speed']/c_lattice
        log(f"{r['delta_x']:>8.3f} {r['initial_v']:>8.1f} {r['speed']:>10.5f} "
            f"{vc:>8.4f} {r['total_displacement']:>8.2f} "
            f"{r['survival']:>6.2f} {'Y' if r['is_soliton'] else 'N':>5}")

    # Linear control
    lin=[r for r in results if r.get('lam')==0 and r['status']=='ok']
    if lin:
        r=lin[0]
        log(f"\nLINEAR control: v={r['speed']:.5f}, disp={r['total_displacement']:.2f}, "
            f"surv={r['survival']:.2f}, {'SOLITON' if r['is_soliton'] else 'DISPERSED'}")

    # Anisotropy
    log(f"\nANISOTROPY at delta_x={best_delta}:")
    for r in results:
        if r['status']=='ok' and r['delta_x']==best_delta and r.get('lam',LAM)!=0:
            log(f"  dir={r['direction']}: v={r['speed']:.5f}, "
                f"disp={r['total_displacement']:.2f}")

    max_v=max((r['speed'] for r in nl_results),default=0)
    log(f"\nMax measured speed: {max_v:.5f}")
    log(f"Lattice c: {c_lattice}")
    log(f"Max v/c: {max_v/c_lattice:.4f}")

    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'boosted_soliton',
                    'c_lattice':c_lattice},
        'results':[{k:v for k,v in r.items()} for r in results],
    }
    with open('results/boosted_soliton.json','w') as f:
        json.dump(output,f,indent=2,default=str)
    log(f"Saved to results/boosted_soliton.json")

if __name__=='__main__':
    main()
