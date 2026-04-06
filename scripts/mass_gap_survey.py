#!/usr/bin/env python3
"""Mass gap survey: effective mass on 6 lattice types."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time
from datetime import datetime

DT=0.005;COUPLING=1.0;DAMPING=5e-6;TOTAL_STEPS=50000;FFT_N=16384

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None

def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn

def run_disp(params):
    k=params['k'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction);amp=0.3
    L=csr_matrix((_L_d,_L_i,_L_p),shape=_L_s);pos=_pos;Nn=_nn
    proj=pos@direction[:pos.shape[1]]
    ux=amp*np.sin(k*proj);ux_p=ux.copy()
    ci=Nn//2;transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N);rec=0;dt2=DT*DT;lam=-6.875;mu=0.005
    for step in range(TOTAL_STEPS):
        u_sq=ux*ux;lap=L.dot(ux);nl=lam*u_sq*ux+mu*u_sq*u_sq*ux
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap+nl)-DAMPING*(ux-ux_p)
        ux_p=ux;ux=ux_n
        if step>=transient:ts[rec]=ux[ci];rec+=1
        if step>0 and step%10000==0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':params['label'],'k':k}
    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    return {'status':'ok','label':params['label'],'k':float(k),
            'omega':float(freqs[np.argmax(spec[1:])+1])}

def build_L(pos_arr,nn_dist,max_nb,boxsize):
    tree=cKDTree(pos_arr,boxsize=boxsize)
    anb=tree.query_ball_point(pos_arr,nn_dist)
    nbs=[sorted(j for j in anb[i] if j!=i)[:max_nb] for i in range(len(pos_arr))]
    L=lil_matrix((len(pos_arr),len(pos_arr)),dtype=np.float64)
    for i in range(len(pos_arr)):
        L[i,i]=-len(nbs[i])
        for j in nbs[i]: L[i,j]=1.0
    return csr_matrix(L)

if __name__=='__main__':
    print('GROUP D: MASS GAP SURVEY',flush=True)
    a=1.0
    lattices=[]

    # FCC N=10
    basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:10,0:10,0:10]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    p=np.vstack([o+b for b in basis])
    lattices.append(('FCC',p,a/np.sqrt(2)*1.05,12,10.0))

    # BCC N=10
    basis_b=np.array([[0,0,0],[.5,.5,.5]])*a
    p_b=np.vstack([o+b for b in basis_b])
    lattices.append(('BCC',p_b,np.sqrt(3)/2*a*1.05,8,10.0))

    # Cubic N=10
    p_c=np.array([[float(x),float(y),float(z)] for x in range(10) for y in range(10) for z in range(10)])
    lattices.append(('Cubic',p_c,1.05,6,10.0))

    # Diamond N=10
    basis_d=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5],
                      [.25,.25,.25],[.75,.75,.25],[.75,.25,.75],[.25,.75,.75]])*a
    p_d=np.vstack([o+b for b in basis_d])
    lattices.append(('Diamond',p_d,np.sqrt(3)/4*a*1.15,4,10.0))

    # HCP 10x10x20
    a1=np.array([a,0,0]);a2=np.array([a/2,a*np.sqrt(3)/2,0])
    c_h=a*np.sqrt(8.0/3.0);shift_B=np.array([a/2,a*np.sqrt(3)/6,c_h/2])
    ph=[]
    for iz2 in range(20):
        for iy2 in range(10):
            for ix2 in range(10):
                pA=ix2*a1+iy2*a2+np.array([0,0,iz2*c_h])
                ph.append(pA);ph.append(pA+shift_B)
    ph=np.array(ph);bx=10*a;by=10*a*np.sqrt(3)/2;bz=20*c_h
    for d in range(3): ph[:,d]=ph[:,d]%[bx,by,bz][d]
    lattices.append(('HCP',ph,a*1.15,12,[bx,by,bz]))

    # 2D triangular N=50
    pt=[]
    for iy3 in range(50):
        for ix3 in range(50):
            pt.append([ix3*a+0.5*a*(iy3%2),iy3*a*np.sqrt(3)/2])
    pt=np.array(pt)
    lattices.append(('Tri2D',pt,a*1.05,6,[50.0,50*np.sqrt(3)/2]))

    k_vals=[2*np.pi*n/10.0 for n in range(1,6)]
    results={}

    for lat_name,pos,nd,max_nb,boxsize in lattices:
        nn=len(pos);ndim=pos.shape[1]
        L=build_L(pos,nd,max_nb,boxsize)
        direction=[1,0,0] if ndim==3 else [1,0]
        items=[{'k':k,'direction':direction,'label':f'{lat_name}_k={k:.2f}'} for k in k_vals]
        pool=Pool(14,initializer=_init,initargs=(L.data.copy(),L.indices.copy(),
                  L.indptr.copy(),L.shape,pos.copy(),nn))
        res=list(pool.imap_unordered(run_disp,items))
        pool.close();pool.join()
        ok=sorted([(r['k'],r['omega']) for r in res if r['status']=='ok'])
        if len(ok)>=3:
            ka=np.array([d[0] for d in ok]);wa=np.array([d[1] for d in ok])
            c=polyfit(ka**2,wa**2,1);m=np.sqrt(abs(c[0]))
            results[lat_name]=float(m)
            print(f'  {lat_name:>8}: m={m:.4f} ({nn} nodes, coord={max_nb})',flush=True)
        else:
            print(f'  {lat_name:>8}: insufficient data',flush=True)

    coord_map={'FCC':12,'HCP':12,'BCC':8,'Cubic':6,'Diamond':4,'Tri2D':6}
    print(f'\nMASS GAP SUMMARY:',flush=True)
    print(f'  {"Lattice":>8} {"Coord":>6} {"Mass":>8}',flush=True)
    print(f'  {"-"*25}',flush=True)
    for lat in ['Diamond','Cubic','Tri2D','BCC','HCP','FCC']:
        m=results.get(lat);c=coord_map.get(lat,'?')
        if m: print(f'  {lat:>8} {c:>6} {m:>8.4f}',flush=True)
        else: print(f'  {lat:>8} {c:>6}     --',flush=True)

    with open('results/mass_gap_survey.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat()},
                   'mass_results':results,'coord_map':coord_map},f,indent=2)
    print('Saved to results/mass_gap_survey.json',flush=True)
