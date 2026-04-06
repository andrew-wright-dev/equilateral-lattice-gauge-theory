#!/usr/bin/env python3
"""
BETA SWEEP — continuum limit of 1/alpha on FCC vs Cubic.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, time, os
from datetime import datetime

N_THERM = 2000; N_MEAS = 8000; MEAS_INTERVAL = 10

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def build_gauge_lattice(lattice_type, N):
    if lattice_type == 'FCC':
        a=1.0;basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
        ix,iy,iz=np.mgrid[0:N,0:N,0:N]
        o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
        pos=np.vstack([o+b for b in basis])
        nn_dist=a/np.sqrt(2);max_coord=12;box=N*a
    elif lattice_type == 'Cubic':
        pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
        nn_dist=1.0;max_coord=6;box=float(N)

    N_nodes=len(pos)
    tree=cKDTree(pos,boxsize=box)
    anb=tree.query_ball_point(pos,nn_dist*1.05)
    neighbours=[sorted(j for j in anb[i] if j!=i)[:max_coord] for i in range(N_nodes)]
    nb_sets=[set(nb) for nb in neighbours]

    link_list=[];link_idx={}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i<j:
                idx=len(link_list);link_list.append((i,j))
                link_idx[(i,j)]=idx;link_idx[(j,i)]=idx
    N_links=len(link_list)

    if lattice_type=='FCC':
        plaquettes=[];ps=set()
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j<=i:continue
                for k in (nb_sets[i]&nb_sets[j]):
                    if k<=j:continue
                    t=(i,j,k)
                    if t not in ps:ps.add(t);plaquettes.append(t)
        plaq_size=3
    else:
        plaquettes=[]
        for i in range(N_nodes):
            xi,yi,zi=pos[i]
            for d1 in range(3):
                for d2 in range(d1+1,3):
                    tj=pos[i].copy();tj[d1]=(tj[d1]+1)%box
                    tk=tj.copy();tk[d2]=(tk[d2]+1)%box
                    tl=pos[i].copy();tl[d2]=(tl[d2]+1)%box
                    def fn(p,t,b):
                        dx2=p-t;dx2-=b*np.round(dx2/b);r2=np.sum(dx2**2,axis=1)
                        idx2=np.argmin(r2);return int(idx2) if r2[idx2]<0.01 else -1
                    j=fn(pos,tj,box);k=fn(pos,tk,box);l=fn(pos,tl,box)
                    if j>=0 and k>=0 and l>=0:plaquettes.append((i,j,k,l))
        plaq_size=4

    plaq_links=[]
    for plaq in plaquettes:
        nodes=list(plaq);links=[]
        for ip in range(len(nodes)):
            a_n=nodes[ip];b_n=nodes[(ip+1)%len(nodes)]
            li=link_idx.get((a_n,b_n))
            if li is None:links=[];break
            sign=1.0 if a_n<b_n else -1.0
            links.append((li,sign))
        if len(links)==plaq_size:plaq_links.append(links)

    link_plaq=[[] for _ in range(N_links)]
    for pi,pl in enumerate(plaq_links):
        for li,sign in pl:link_plaq[li].append((pi,sign))

    return {'pos':pos,'N_nodes':N_nodes,'box':box,'neighbours':neighbours,
            'link_list':link_list,'link_idx':link_idx,'N_links':N_links,
            'plaq_links':plaq_links,'plaq_size':plaq_size,'N_plaq':len(plaq_links),
            'link_plaq':link_plaq,'lattice_type':lattice_type}

def run_mc_at_beta(lat, beta):
    Nl=lat['N_links'];plaq_links=lat['plaq_links'];link_plaq=lat['link_plaq']
    rng=np.random.RandomState(int(beta*100)+7)
    theta=rng.uniform(-np.pi,np.pi,Nl)
    step_size=min(1.0, 2.0/max(beta,0.1))
    measurements=[];n_acc=0;n_tot=0
    total=N_THERM+N_MEAS

    for sweep in range(total):
        for li in range(Nl):
            old_S=0.0
            for pi,sign in link_plaq[li]:
                flux=sum(s*theta[l] for l,s in plaq_links[pi])
                old_S-=beta*np.cos(flux)
            old_th=theta[li]
            theta[li]+=rng.uniform(-step_size,step_size)
            theta[li]=(theta[li]+np.pi)%(2*np.pi)-np.pi
            new_S=0.0
            for pi,sign in link_plaq[li]:
                flux=sum(s*theta[l] for l,s in plaq_links[pi])
                new_S-=beta*np.cos(flux)
            if new_S-old_S<0 or rng.random()<np.exp(-(new_S-old_S)):
                n_acc+=1
            else:theta[li]=old_th
            n_tot+=1
        if sweep<N_THERM and sweep>0 and sweep%200==0:
            ar=n_acc/n_tot
            if ar>0.55:step_size*=1.1
            elif ar<0.35:step_size*=0.9
            n_acc=0;n_tot=0
        if sweep>=N_THERM and (sweep-N_THERM)%MEAS_INTERVAL==0:
            ps=0.0
            for pl in plaq_links:
                flux=sum(s*theta[l] for l,s in pl)
                ps+=np.cos(flux)
            measurements.append(ps/len(plaq_links) if plaq_links else 0)

    acc=n_acc/n_tot if n_tot>0 else 0
    avg_p=float(np.mean(measurements));std_p=float(np.std(measurements))

    # Charged mass from covariant Laplacian
    N=lat['N_nodes'];nbs=lat['neighbours'];lidx=lat['link_idx'];ll=lat['link_list']
    L_cov=lil_matrix((N,N),dtype=np.float64)
    for i in range(N):
        L_cov[i,i]=-len(nbs[i])
        for j in nbs[i]:
            li=lidx.get((i,j))
            if li is None:continue
            sign=1.0 if i<j else -1.0
            phase=sign*theta[li]
            L_cov[i,j]=np.cos(phase)  # real part of U_ij
    L_cov=csr_matrix(L_cov)
    n_eig=min(10,N-2)
    evals=eigsh(-L_cov.astype(float),k=n_eig,which='SM',return_eigenvectors=False)
    evals=np.sort(evals)
    pos_evals=evals[evals>0.01]
    m_charged=float(np.sqrt(pos_evals[0])) if len(pos_evals)>0 else 0

    return {'beta':beta,'avg_plaq':avg_p,'std_plaq':std_p,'acceptance':acc,
            'm_charged':m_charged,'step_size':float(step_size)}

def main():
    log("="*65)
    log("BETA SWEEP: 1/alpha vs beta for FCC and Cubic")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    betas=[1.0,2.0,3.0,5.0,7.0,10.0,15.0,20.0,30.0,50.0]
    results={}

    for lat_type,N_lat in [('FCC',8),('Cubic',10)]:
        log(f"\n{'='*65}")
        log(f"{lat_type} N={N_lat}")
        log(f"{'='*65}")
        lat=build_gauge_lattice(lat_type,N_lat)
        log(f"  {lat['N_nodes']} nodes, {lat['N_links']} links, {lat['N_plaq']} plaquettes")

        if lat['N_plaq']==0:
            log(f"  NO PLAQUETTES — skipping");results[lat_type]=[];continue

        lat_results=[]
        for beta in betas:
            t0=time.time()
            r=run_mc_at_beta(lat,beta)
            elapsed=time.time()-t0
            g2=2*(1-r['avg_plaq'])
            alpha=g2/(4*np.pi) if g2>0 else 0
            inv_alpha=1/alpha if alpha>0 else float('inf')
            log(f"  beta={beta:>5.1f}: <plaq>={r['avg_plaq']:.6f}, g2={g2:.6f}, "
                f"1/alpha={inv_alpha:>8.2f}, m_ch={r['m_charged']:.4f}, "
                f"acc={r['acceptance']:.0%}, {elapsed:.0f}s")
            lat_results.append({
                'beta':beta,'avg_plaq':r['avg_plaq'],'std_plaq':r['std_plaq'],
                'g_sq':float(g2),'alpha':float(alpha),'one_over_alpha':float(inv_alpha),
                'm_charged':r['m_charged'],'acceptance':r['acceptance'],
            })
        results[lat_type]=lat_results

    # Summary tables
    log(f"\n{'='*65}")
    log("SUMMARY: 1/alpha vs beta")
    log(f"{'='*65}")
    log(f"  {'beta':>6} {'FCC 1/a':>10} {'Cubic 1/a':>10} {'Ratio':>8}")
    log(f"  {'-'*38}")
    fcc=results.get('FCC',[]);cub=results.get('Cubic',[])
    ratios=[]
    for i,beta in enumerate(betas):
        f_ia=fcc[i]['one_over_alpha'] if i<len(fcc) else 0
        c_ia=cub[i]['one_over_alpha'] if i<len(cub) else 0
        ratio=f_ia/c_ia if c_ia>0 and c_ia<1e6 else 0
        if 0<ratio<100:ratios.append(ratio)
        f_str=f"{f_ia:>10.2f}" if f_ia<1e6 else f"{'inf':>10}"
        c_str=f"{c_ia:>10.2f}" if c_ia<1e6 else f"{'inf':>10}"
        r_str=f"{ratio:>8.4f}" if 0<ratio<100 else f"{'—':>8}"
        log(f"  {beta:>6.1f} {f_str} {c_str} {r_str}")

    if ratios:
        log(f"\n  FCC/Cubic ratio: mean={np.mean(ratios):.4f}, "
            f"std={np.std(ratios):.4f}")
        log(f"  {'CONSTANT' if np.std(ratios)/np.mean(ratios)<0.1 else 'VARIABLE'} "
            f"across beta")

    # Does 1/alpha approach 137?
    log(f"\n  At largest beta ({betas[-1]}):")
    if fcc:log(f"    FCC:   1/alpha = {fcc[-1]['one_over_alpha']:.2f}")
    if cub:log(f"    Cubic: 1/alpha = {cub[-1]['one_over_alpha']:.2f}")
    log(f"    Target: 1/alpha = 137.036")

    # Charged mass vs beta
    log(f"\n  CHARGED MASS vs beta:")
    log(f"  {'beta':>6} {'FCC m_ch':>10} {'Cubic m_ch':>10}")
    log(f"  {'-'*28}")
    for i,beta in enumerate(betas):
        fm=fcc[i]['m_charged'] if i<len(fcc) else 0
        cm=cub[i]['m_charged'] if i<len(cub) else 0
        log(f"  {beta:>6.1f} {fm:>10.4f} {cm:>10.4f}")

    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'beta_sweep_alpha',
                    'betas':betas,'n_therm':N_THERM,'n_meas':N_MEAS},
        'FCC':fcc,'Cubic':cub,
    }
    with open('results/beta_sweep_alpha.json','w') as f:
        json.dump(output,f,indent=2)
    log("\nSaved to results/beta_sweep_alpha.json")

if __name__=='__main__':
    main()
