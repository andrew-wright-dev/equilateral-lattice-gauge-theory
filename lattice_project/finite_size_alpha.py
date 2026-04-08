#!/usr/bin/env python3
"""
FINITE-SIZE SCALING for 1/alpha on FCC and Cubic.
Multiple lattice sizes at multiple beta values.
Extrapolate to N->infinity to find continuum 1/alpha.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

N_THERM = 5000; N_MEAS = 15000; MEAS_INTERVAL = 10

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def build_gauge_lattice(lattice_type, N):
    if lattice_type == 'FCC':
        a=1.0;basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
        ix,iy,iz=np.mgrid[0:N,0:N,0:N]
        o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
        pos=np.vstack([o+b for b in basis])
        nn_dist=a/np.sqrt(2);max_coord=12;box=N*a
    else:
        pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
        nn_dist=1.0;max_coord=6;box=float(N)

    nn=len(pos)
    tree=cKDTree(pos,boxsize=box)
    anb=tree.query_ball_point(pos,nn_dist*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:max_coord] for i in range(nn)]
    nb_sets=[set(nb) for nb in nbs]

    link_list=[];link_idx={}
    for i in range(nn):
        for j in nbs[i]:
            if i<j:
                idx=len(link_list);link_list.append((i,j))
                link_idx[(i,j)]=idx;link_idx[(j,i)]=idx
    Nl=len(link_list)

    if lattice_type=='FCC':
        plaquettes=[];ps=set()
        for i in range(nn):
            for j in nbs[i]:
                if j<=i:continue
                for k in (nb_sets[i]&nb_sets[j]):
                    if k<=j:continue
                    t=(i,j,k)
                    if t not in ps:ps.add(t);plaquettes.append(t)
        plaq_size=3
    else:
        plaquettes=[]
        for i in range(nn):
            for d1 in range(3):
                for d2 in range(d1+1,3):
                    tj=pos[i].copy();tj[d1]=(tj[d1]+1)%box
                    tk=tj.copy();tk[d2]=(tk[d2]+1)%box
                    tl=pos[i].copy();tl[d2]=(tl[d2]+1)%box
                    def fn(p,t,b):
                        dx=p-t;dx-=b*np.round(dx/b);r2=np.sum(dx**2,axis=1)
                        ii=np.argmin(r2);return int(ii) if r2[ii]<0.01 else -1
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

    link_plaq=[[] for _ in range(Nl)]
    for pi,pl in enumerate(plaq_links):
        for li,sign in pl:link_plaq[li].append((pi,sign))

    return {'N_nodes':nn,'N_links':Nl,'plaq_links':plaq_links,
            'N_plaq':len(plaq_links),'plaq_size':plaq_size,
            'link_plaq':link_plaq,'lattice_type':lattice_type,'N_cells':N}


def run_mc(lat, beta):
    Nl=lat['N_links'];plaq_links=lat['plaq_links'];link_plaq=lat['link_plaq']
    rng=np.random.RandomState(int(beta*100)+lat['N_cells']*7+13)
    theta=rng.uniform(-np.pi,np.pi,Nl)
    step_size=min(1.5, 3.0/max(beta,0.5))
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
            dS=new_S-old_S
            if dS<0 or rng.random()<np.exp(-dS):n_acc+=1
            else:theta[li]=old_th
            n_tot+=1

        if sweep<N_THERM and sweep>0 and sweep%300==0:
            ar=n_acc/n_tot
            if ar>0.55:step_size*=1.05
            elif ar<0.40:step_size*=0.95
            n_acc=0;n_tot=0

        if sweep>=N_THERM and (sweep-N_THERM)%MEAS_INTERVAL==0:
            ps=sum(np.cos(sum(s*theta[l] for l,s in pl)) for pl in plaq_links)
            measurements.append(ps/len(plaq_links) if plaq_links else 0)

    acc=n_acc/n_tot if n_tot>0 else 0
    return float(np.mean(measurements)),float(np.std(measurements)),float(acc)


def main():
    log("="*65)
    log("FINITE-SIZE SCALING: 1/alpha vs N for FCC and Cubic")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    betas=[5,8,10,12,14,16,20]

    configs=[
        ('FCC',[6,8,10]),
        ('Cubic',[10,12,14]),
    ]

    all_data={}

    for lat_type, N_values in configs:
        log(f"\n{'='*65}")
        log(f"{lat_type}")
        log(f"{'='*65}")
        all_data[lat_type]=[]

        for N_lat in N_values:
            log(f"\n  Building {lat_type} N={N_lat}...")
            t0=time.time()
            lat=build_gauge_lattice(lat_type,N_lat)
            log(f"  {lat['N_nodes']} nodes, {lat['N_links']} links, "
                f"{lat['N_plaq']} plaquettes, build={time.time()-t0:.1f}s")

            if lat['N_plaq']==0:
                log(f"  NO PLAQUETTES — skipping");continue

            for beta in betas:
                t0=time.time()
                avg_p,std_p,acc=run_mc(lat,beta)
                elapsed=time.time()-t0
                g2=2*(1-avg_p)
                alpha=g2/(4*np.pi) if g2>0 else 0
                inv_a=1/alpha if alpha>0 else float('inf')
                log(f"    N={N_lat:>2} beta={beta:>3}: <p>={avg_p:.6f} "
                    f"g2={g2:.6f} 1/a={inv_a:>8.2f} acc={acc:.0%} {elapsed:.0f}s")
                all_data[lat_type].append({
                    'N':N_lat,'beta':beta,'avg_plaq':avg_p,'std_plaq':std_p,
                    'g_sq':float(g2),'alpha':float(alpha),
                    'one_over_alpha':float(inv_a),'acceptance':acc,
                })

    # ── ANALYSIS ──
    log(f"\n{'='*65}")
    log("ANALYSIS: FINITE-SIZE EXTRAPOLATION")
    log(f"{'='*65}")

    for lat_type in ['FCC','Cubic']:
        data=all_data.get(lat_type,[])
        if not data:continue

        log(f"\n  {lat_type}:")
        log(f"  {'N':>4} {'beta':>5} {'<plaq>':>10} {'g2':>10} {'1/alpha':>10}")
        log(f"  {'-'*42}")
        for d in sorted(data,key=lambda x:(x['N'],x['beta'])):
            ia=d['one_over_alpha']
            ia_str=f"{ia:>10.2f}" if ia<1e5 else f"{'inf':>10}"
            log(f"  {d['N']:>4} {d['beta']:>5} {d['avg_plaq']:>10.6f} "
                f"{d['g_sq']:>10.6f} {ia_str}")

        # Extrapolate at each beta
        log(f"\n  N->infinity extrapolation (1/alpha vs 1/N^2):")
        N_values=sorted(set(d['N'] for d in data))

        for beta in betas:
            points=[(d['N'],d['one_over_alpha']) for d in data
                    if d['beta']==beta and d['one_over_alpha']<1e5]
            if len(points)<2:continue
            Ns=np.array([p[0] for p in points],dtype=float)
            ias=np.array([p[1] for p in points])
            # Fit: 1/alpha = A + B/N^2
            inv_N2=1.0/Ns**2
            c=polyfit(inv_N2,ias,1)
            ia_inf=float(c[0])  # N->inf extrapolation
            log(f"    beta={beta:>3}: 1/alpha(N->inf) = {ia_inf:.2f} "
                f"(from N={[int(n) for n in Ns]})")

    # Find beta where extrapolated 1/alpha = 137
    log(f"\n  SEARCH FOR beta WHERE 1/alpha(N->inf) = 137:")
    for lat_type in ['FCC','Cubic']:
        data=all_data.get(lat_type,[])
        if not data:continue
        N_values=sorted(set(d['N'] for d in data))

        extrap=[]
        for beta in betas:
            points=[(d['N'],d['one_over_alpha']) for d in data
                    if d['beta']==beta and d['one_over_alpha']<1e5]
            if len(points)<2:continue
            Ns=np.array([p[0] for p in points],dtype=float)
            ias=np.array([p[1] for p in points])
            c=polyfit(1.0/Ns**2,ias,1)
            extrap.append((beta,float(c[0])))

        if len(extrap)>=2:
            betas_e=np.array([e[0] for e in extrap])
            ias_e=np.array([e[1] for e in extrap])
            # Interpolate to find beta where ia=137
            for i in range(len(extrap)-1):
                if (ias_e[i]-137)*(ias_e[i+1]-137)<=0:
                    # Linear interpolation
                    frac=(137-ias_e[i])/(ias_e[i+1]-ias_e[i])
                    beta_137=betas_e[i]+frac*(betas_e[i+1]-betas_e[i])
                    log(f"    {lat_type}: 1/alpha=137 at beta = {beta_137:.2f}")
                    break
            else:
                log(f"    {lat_type}: 1/alpha=137 not reached in beta range "
                    f"(max extrapolated: {max(ias_e):.1f})")

    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'finite_size_alpha',
                    'betas':betas,'n_therm':N_THERM,'n_meas':N_MEAS},
        'data':all_data,
    }
    with open('results/finite_size_alpha.json','w') as f:
        json.dump(output,f,indent=2)
    log("\nSaved to results/finite_size_alpha.json")


if __name__=='__main__':
    main()
