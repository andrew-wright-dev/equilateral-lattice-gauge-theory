#!/usr/bin/env python3
"""LINEAR CONTROL: lambda=0, mu=0. Pure Laplacian eigenmodes, no nonlinearity."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time
from datetime import datetime

DT=0.005; COUPLING=1.0; DAMPING=5e-6; AMPLITUDE=0.5
TOTAL_STEPS=65536; FFT_N=16384; M_SAMPLE=200; NODE_THRESHOLD=0.10
SEEDS=[1001,2002,3003]
TARGET_RATIOS={'down/up':2.136,'Higgs/W':1.556,'bottom/charm':3.266,'inv_muon/pion':1.321}

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_si=None;_nn=None
def _init(Ld,Li,Lp,Ls,si,nn):
    global _L_d,_L_i,_L_p,_L_s,_si,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_si=si;_nn=nn

def run_linear(params):
    seed=params['seed']; label=params['label']
    L=csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)
    Nn=_nn; sample=_si; Mm=len(sample); n_comp=2
    transient=TOTAL_STEPS-FFT_N; dt2=DT*DT
    rng=np.random.RandomState(seed)
    u=[rng.randn(Nn)*AMPLITUDE for _ in range(n_comp)]
    u_prev=[c.copy() for c in u]
    ts=np.zeros((n_comp,Mm,FFT_N)); rec=0; t0=time.time()
    for step in range(TOTAL_STEPS):
        u_next=[]
        for c in range(n_comp):
            lap=L.dot(u[c])
            acc=COUPLING*lap  # PURE LINEAR: zero nonlinearity
            u_n=2*u[c]-u_prev[c]+dt2*acc-DAMPING*(u[c]-u_prev[c])
            u_next.append(u_n)
        u_prev=u; u=u_next
        if step>=transient:
            for c in range(n_comp):
                ts[c,:,rec]=u[c][sample]
            rec+=1
        if step>0 and step%5000==0:
            mx=max(np.max(np.abs(u[c])) for c in range(n_comp))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','seed':seed,'label':label,'step':step}
    elapsed=time.time()-t0
    # FFT
    freqs_fft=np.fft.rfftfreq(FFT_N,d=DT); df=freqs_fft[1]-freqs_fft[0]
    window=np.hanning(FFT_N)
    all_e=[]
    for comp in range(n_comp):
        for k in range(Mm):
            spec=np.abs(np.fft.rfft(ts[comp,k,:]*window))/FFT_N
            if len(spec)<3: continue
            ma=np.max(spec[1:])
            if ma<1e-15: continue
            th=0.03*ma
            for i in range(2,len(spec)-1):
                if spec[i]>spec[i-1] and spec[i]>spec[i+1] and spec[i]>th:
                    a=np.log(spec[i-1]+1e-30);b=np.log(spec[i]+1e-30);g=np.log(spec[i+1]+1e-30)
                    d=a-2*b+g; p=0.5*(a-g)/d if abs(d)>1e-30 else 0
                    tf=freqs_fft[i]+p*df
                    if tf>0.01: all_e.append((tf,float(spec[i]),k))
    if not all_e: return {'status':'ok','seed':seed,'label':label,'time_seconds':round(elapsed,1),
                          'n_modes':0,'spacing':{},'matches':{},'n_matches':0,'freq_range':[0,0]}
    all_e.sort()
    clusters=[]; cur=[all_e[0]]
    for i in range(1,len(all_e)):
        c=np.mean([e[0] for e in cur])
        if c>1e-10 and abs(all_e[i][0]-c)/c<0.005: cur.append(all_e[i])
        else: clusters.append(cur); cur=[all_e[i]]
    clusters.append(cur)
    mn=NODE_THRESHOLD*Mm
    consistent=[]
    for cl in clusters:
        un=len(set(e[2] for e in cl))
        if un>=mn: consistent.append((float(np.mean([e[0] for e in cl])),
                                      float(np.mean([e[1] for e in cl])),float(un/Mm)))
    consistent.sort()
    freqs=sorted([f for f,a,c in consistent if f>0.001])
    spacing={}
    if len(freqs)>=3:
        sp=np.diff(freqs); cv=float(np.std(sp)/np.mean(sp))
        spacing={'n_modes':len(freqs),'freq_min':float(freqs[0]),'freq_max':float(freqs[-1]),
                 'max_ratio':float(freqs[-1]/freqs[0]) if freqs[0]>0 else 0,
                 'spacing_cv':cv,'has_structure':cv>0.3}
    matches={}
    for name,target in TARGET_RATIOS.items():
        be=float('inf'); br=None
        for i in range(len(freqs)):
            for j in range(i+1,len(freqs)):
                r=freqs[j]/freqs[i]; e=abs(r-target)/target
                if e<be: be=e; br=r
        if be<0.10: matches[name]={'target':float(target),'measured':float(br),'error':float(be)}
    return {'status':'ok','seed':seed,'label':label,'time_seconds':round(elapsed,1),
            'n_modes':len(freqs),'spacing':spacing,'matches':matches,'n_matches':len(matches),
            'freq_range':[float(freqs[0]),float(freqs[-1])] if freqs else [0,0]}

if __name__=='__main__':
    print('='*65,flush=True)
    print('LINEAR CONTROL: lambda=0, mu=0, pure Laplacian eigenmodes',flush=True)
    print('='*65,flush=True)
    print('Cubic N=10, O(2), ZERO nonlinearity',flush=True)
    # Build lattice
    N=10; pos=[]
    for ix in range(N):
        for iy in range(N):
            for iz in range(N): pos.append([float(ix),float(iy),float(iz)])
    pos=np.array(pos); nn=len(pos)
    tree=cKDTree(pos,boxsize=float(N))
    anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn):
        L[i,i]=-len(nbs[i])
        for j in nbs[i]: L[i,j]=1.0
    L=csr_matrix(L)
    print(f'{nn} nodes, nnz={L.nnz}',flush=True)
    rng_s=np.random.default_rng(42)
    si=np.array(rng_s.choice(nn,size=min(M_SAMPLE,nn),replace=False))
    work=[{'seed':s,'label':f'LINEAR_seed={s}'} for s in SEEDS]
    pool=Pool(3,initializer=_init,initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),L.shape,si.copy(),nn))
    results=[]
    for r in pool.imap_unordered(run_linear,work):
        if r['status']=='ok':
            print(f"  {r['label']}: {r['n_modes']} modes, {r['n_matches']} matches",flush=True)
            if r['spacing']: print(f"    Range: {r['freq_range'][0]:.4f}-{r['freq_range'][1]:.4f}, "
                                   f"ratio: {r['spacing'].get('max_ratio',0):.3f}, "
                                   f"CV: {r['spacing'].get('spacing_cv',0):.3f}",flush=True)
            for name,m in r['matches'].items():
                print(f"    {name:>20s}: {m['measured']:.4f} err={m['error']:.4%}",flush=True)
            miss=[n for n in TARGET_RATIOS if n not in r['matches']]
            if miss: print(f"    MISSING: {', '.join(miss)}",flush=True)
        else: print(f"  {r['label']}: UNSTABLE",flush=True)
        results.append(r)
    pool.close();pool.join()
    ok=[r for r in results if r['status']=='ok']
    print(f'\n{"="*65}',flush=True)
    print('VERDICT',flush=True)
    print(f'{"="*65}',flush=True)
    nf=0
    if ok:
        am=np.mean([r['n_modes'] for r in ok])
        print(f'Avg modes: {am:.0f}',flush=True)
        for name in TARGET_RATIOS:
            errs=[r['matches'][name]['error'] for r in ok if name in r['matches']]
            if errs: nf+=1; print(f'  {name:>20s}: best={min(errs):.4%}',flush=True)
            else: print(f'  {name:>20s}: NOT FOUND',flush=True)
    else: am=0
    if nf>=4:
        v='LINEAR_MATCHES'
        print('\nLINEAR PRODUCES ALL 4 RATIOS.',flush=True)
        print('The ratios come from spectral analysis artefacts, not physics.',flush=True)
    elif nf>=2:
        v='LINEAR_PARTIAL'; print(f'\nLinear produces {nf}/4.',flush=True)
    else:
        v='LINEAR_FAILS'
        print(f'\nLinear produces only {nf}/4.',flush=True)
        print('NONLINEARITY IS ESSENTIAL.',flush=True)
    out={'metadata':{'date':datetime.now().isoformat(),'test_type':'linear_control',
                     'lambda':0,'mu':0,'n_components':2,'damping':DAMPING},
         'runs':[{'seed':r.get('seed'),'status':r['status'],'n_modes':r.get('n_modes',0),
                  'n_matches':r.get('n_matches',0),'matches':r.get('matches',{}),
                  'spacing':r.get('spacing',{})} for r in results],
         'avg_modes':float(am),'n_ratios_found':nf,'verdict':v}
    with open('results/linear_control.json','w') as f: json.dump(out,f,indent=2)
    print(f'\nSaved to results/linear_control.json',flush=True)
