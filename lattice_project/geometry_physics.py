#!/usr/bin/env python3
"""
GEOMETRY-DEPENDENT PHYSICS TESTS
==================================
Tests whether genuine physical properties (mass gap, solitons)
depend on lattice geometry.

Test A: Dispersion relation on FCC, Cubic, Disordered — extract effective mass.
        Also anisotropy: FCC [100],[110],[111] and Cubic [100],[111].
Test B: Soliton threshold/speed on FCC, Cubic, Disordered.
Test C: Soliton collision on FCC N=30.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6; LAM = -6.875; MU = 0.005
TOTAL_STEPS = 65536; FFT_N = 16384; N_WORKERS = 14

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}",flush=True)

# ── Lattice builders ─────────────────────────────────────────────────────

def build_fcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    nn=len(pos); box=float(N)
    tree=cKDTree(pos,boxsize=box); anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

def build_disordered(n_pts, box):
    rng=np.random.RandomState(12345); pos=rng.uniform(0,box,size=(n_pts,3))
    nn=n_pts; tree=cKDTree(pos,boxsize=box)
    _,idx=tree.query(pos,k=7); # 6 NN + self
    nb_sets=[set() for _ in range(nn)]
    for i in range(nn):
        for j in idx[i,1:]: nb_sets[i].add(j); nb_sets[j].add(i)
    nbs=[sorted(s) for s in nb_sets]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

# ── Test A: Dispersion relation ──────────────────────────────────────────

def run_dispersion(params):
    """Plane wave along direction, measure omega."""
    k=params['k']; direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction)
    label=params['label']; amp=0.3

    L=_get_L(); pos=_pos; Nn=_nn
    # Project positions onto direction
    proj=pos @ direction
    ux=amp*np.sin(k*proj); uy=np.zeros(Nn); uz=np.zeros(Nn)
    ux_p=ux.copy(); uy_p=uy.copy(); uz_p=uz.copy()

    centre_idx=Nn//2; transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N); rec=0; dt2=DT*DT; t0=time.time()

    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux);lap_y=L.dot(uy);lap_z=L.dot(uz)
        u4=u_sq*u_sq; nl=LAM*u_sq+MU*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz;ux=ux_n;uy=uy_n;uz=uz_n
        if step>=transient: ts[rec]=ux[centre_idx]; rec+=1
        if step>0 and step%10000==0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'k':k}

    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    peak_idx=np.argmax(spec[1:])+1
    omega=float(freqs[peak_idx])

    return {'status':'ok','label':label,'k':float(k),
            'direction':params['direction'],'omega':omega,
            'time_seconds':round(time.time()-t0,1)}

# ── Test B: Soliton on different lattices ─────────────────────────────────

def run_soliton(params):
    """Gaussian bump, track survival."""
    amp=params['amplitude']; label=params['label']
    direction=np.array(params.get('direction',[1,0,0]),dtype=float)
    direction/=np.linalg.norm(direction)

    L=_get_L(); pos=_pos; Nn=_nn
    box=np.max(pos)+1.0
    centre=np.mean(pos,axis=0); width=3.0

    dx=pos-centre; dx-=box*np.round(dx/box)
    r=np.sqrt(np.sum(dx**2,axis=1))
    # Give initial velocity along direction
    profile=amp*np.exp(-r**2/(2*width**2))
    ux=profile*direction[0]; uy=profile*direction[1]; uz=profile*direction[2]

    # Initial velocity: kick in the direction
    kick=0.1*amp
    ux_p=ux-kick*direction[0]*DT*profile
    uy_p=uy-kick*direction[1]*DT*profile
    uz_p=uz-kick*direction[2]*DT*profile

    dt2=DT*DT; t0=time.time()
    snapshots=[]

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

        if step%10000==0:
            fmag=np.sqrt(ux**2+uy**2+uz**2)
            total_e=np.sum(fmag**2)
            if total_e>1e-15:
                com=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/total_e
            else: com=centre
            peak=float(np.max(fmag))
            # Project COM displacement onto direction
            d_com=com-centre; d_com-=box*np.round(d_com/box)
            com_proj=float(np.dot(d_com,direction))
            snapshots.append({'step':step,'peak':peak,'com_proj':com_proj})

    elapsed=time.time()-t0
    fmag=np.sqrt(ux**2+uy**2+uz**2)
    final_peak=float(np.max(fmag))
    survival=final_peak/amp if amp>0 else 0

    # Estimate speed from COM displacement
    if len(snapshots)>=2 and snapshots[-1]['step']>snapshots[0]['step']:
        total_disp=abs(snapshots[-1]['com_proj']-snapshots[1]['com_proj'])
        total_time=(snapshots[-1]['step']-snapshots[1]['step'])*DT
        speed=total_disp/total_time if total_time>0 else 0
    else: speed=0

    # Final width
    half_max=final_peak/2
    above=fmag>half_max
    if np.sum(above)>0:
        total_e2=np.sum(fmag**2)
        com2=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/total_e2 if total_e2>1e-15 else centre
        dxf=pos-com2; dxf-=box*np.round(dxf/box)
        rf=np.sqrt(np.sum(dxf**2,axis=1))
        final_width=float(np.max(rf[above]))
    else: final_width=box/2

    is_soliton=survival>0.3 and final_width<width*3

    return {'status':'ok','label':label,'amplitude':amp,
            'direction':params.get('direction',[1,0,0]),
            'survival':float(survival),'final_width':float(final_width),
            'speed':float(speed),'is_soliton':bool(is_soliton),
            'time_seconds':round(elapsed,1),
            'snapshots':snapshots}

# ── Test C: Soliton collision ────────────────────────────────────────────

def run_collision(params):
    """Two solitons head-on on FCC N=30."""
    label=params['label']; amp=5.0; width=3.0

    L=_get_L(); pos=_pos; Nn=_nn
    box=np.max(pos)+1.0
    centre=np.mean(pos,axis=0)

    # Two bumps offset in x-direction, moving towards each other
    offset=8.0
    c1=centre.copy(); c1[0]-=offset
    c2=centre.copy(); c2[0]+=offset

    dx1=pos-c1; dx1-=box*np.round(dx1/box); r1=np.sqrt(np.sum(dx1**2,axis=1))
    dx2=pos-c2; dx2-=box*np.round(dx2/box); r2=np.sqrt(np.sum(dx2**2,axis=1))

    p1=amp*np.exp(-r1**2/(2*width**2))
    p2=amp*np.exp(-r2**2/(2*width**2))

    # x-component: both bumps
    ux=p1+p2; uy=np.zeros(Nn); uz=np.zeros(Nn)
    # Kick towards each other
    kick=0.3*amp
    ux_p=ux.copy()
    ux_p+=kick*DT*p1  # bump 1 moving +x (towards centre)
    ux_p-=kick*DT*p2  # bump 2 moving -x (towards centre)
    uy_p=uy.copy(); uz_p=uz.copy()

    dt2=DT*DT; t0=time.time()
    energy_history=[]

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
                return {'status':'unstable','label':label,'step':step,
                        'energy_history':energy_history}
            # KE + PE
            v=(ux-ux_p)/DT; KE=0.5*np.sum(v**2)
            PE_h=-0.5*COUPLING*np.dot(ux,L.dot(ux))
            PE_nl=LAM/4*np.sum(u_sq**2)+MU/6*np.sum(u_sq**3)
            total_E=KE+PE_h+PE_nl
            fmag=np.sqrt(ux**2+uy**2+uz**2)
            peak=float(np.max(fmag))
            # Count distinct peaks (localized regions above half-max)
            energy_history.append({'step':step,'energy':float(total_E),
                                   'peak':peak,'KE':float(KE)})

    elapsed=time.time()-t0
    initial_E=energy_history[0]['energy'] if energy_history else 0
    final_E=energy_history[-1]['energy'] if energy_history else 0
    E_ratio=final_E/initial_E if abs(initial_E)>1e-10 else 0

    return {'status':'ok','label':label,'time_seconds':round(elapsed,1),
            'initial_energy':float(initial_E),'final_energy':float(final_E),
            'energy_conservation':float(E_ratio),
            'energy_history':energy_history}


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("="*65)
    log("GEOMETRY-DEPENDENT PHYSICS TESTS")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    # Build all lattices
    log("Building lattices...")
    t0=time.time()
    L_fcc,pos_fcc,nn_fcc,box_fcc=build_fcc(20)
    log(f"  FCC N=20: {nn_fcc} nodes, nnz={L_fcc.nnz}")
    L_cub,pos_cub,nn_cub,box_cub=build_cubic(20)
    log(f"  Cubic N=20: {nn_cub} nodes, nnz={L_cub.nnz}")
    L_dis,pos_dis,nn_dis,box_dis=build_disordered(8000,20.0)
    log(f"  Disordered 8K: {nn_dis} nodes, nnz={L_dis.nnz}")
    log(f"  Build time: {time.time()-t0:.1f}s")

    all_results = {}

    # ═══════════════════════════════════════════════════════════════════
    # TEST A: DISPERSION ON 3 LATTICES + ANISOTROPY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST A: DISPERSION RELATION — 3 lattices + anisotropy")
    log(f"{'='*65}")

    lattices = [
        ("FCC", L_fcc, pos_fcc, nn_fcc, box_fcc,
         {"[100]":[1,0,0], "[110]":[1,1,0], "[111]":[1,1,1]}),
        ("Cubic", L_cub, pos_cub, nn_cub, box_cub,
         {"[100]":[1,0,0], "[111]":[1,1,1]}),
        ("Disordered", L_dis, pos_dis, nn_dis, box_dis,
         {"[100]":[1,0,0]}),  # only 1 direction (no crystal axes)
    ]

    disp_results = {}
    k_values = [2*np.pi*n/20.0 for n in range(1,11)]  # 10 wavenumbers (keep it fast)

    for lat_name, L, pos, nn, box, directions in lattices:
        log(f"\n  {lat_name}:")
        disp_results[lat_name] = {}

        for dir_name, dir_vec in directions.items():
            items = [{'k':k, 'direction':dir_vec,
                      'label':f'{lat_name}_{dir_name}_k={k:.2f}'} for k in k_values]

            pool = Pool(N_WORKERS, initializer=_init,
                        initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                                  L.shape,pos.copy(),nn))
            results = []
            for r in pool.imap_unordered(run_dispersion, items):
                results.append(r)
            pool.close(); pool.join()

            ok = sorted([(r['k'],r['omega']) for r in results if r['status']=='ok'])
            disp_results[lat_name][dir_name] = ok

            # Fit mass
            if len(ok) >= 3:
                ka = np.array([d[0] for d in ok[:7]])
                wa = np.array([d[1] for d in ok[:7]])
                from numpy.polynomial.polynomial import polyfit
                c = polyfit(ka**2, wa**2, 1)
                m_sq = c[0]; c_sq = c[1]
                m = np.sqrt(abs(m_sq))
                log(f"    {dir_name}: m={m:.4f}, c²={c_sq:.4f} "
                    f"(omega²={c_sq:.4f}k²+{m_sq:.4f})")
                disp_results[lat_name][f"{dir_name}_mass"] = float(m)
                disp_results[lat_name][f"{dir_name}_c2"] = float(c_sq)
            else:
                log(f"    {dir_name}: insufficient data")

    # ═══════════════════════════════════════════════════════════════════
    # TEST B: SOLITON ON 3 LATTICES + ANISOTROPY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST B: SOLITON — 3 lattices")
    log(f"{'='*65}")

    amplitudes = [1.0, 2.0, 4.0, 5.0, 7.0, 10.0]
    soliton_results = {}

    for lat_name, L, pos, nn, box, directions in lattices:
        log(f"\n  {lat_name}:")
        items = [{'amplitude':a, 'direction':[1,0,0],
                  'label':f'{lat_name}_A={a}'} for a in amplitudes]
        # Add anisotropy tests at A=5.0 for FCC
        if lat_name == "FCC":
            for dn, dv in [("[110]",[1,1,0]),("[111]",[1,1,1])]:
                items.append({'amplitude':5.0,'direction':dv,
                              'label':f'FCC_A=5.0_{dn}'})

        pool = Pool(N_WORKERS, initializer=_init,
                    initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                              L.shape,pos.copy(),nn))
        results = []
        for r in pool.imap_unordered(run_soliton, items):
            if r['status']=='ok':
                tag = "SOLITON" if r['is_soliton'] else "DISPERSED"
                log(f"    {r['label']}: {tag}, surv={r['survival']:.2f}, "
                    f"w={r['final_width']:.1f}, v={r['speed']:.4f}")
            else:
                log(f"    {r['label']}: UNSTABLE")
            results.append(r)
        pool.close(); pool.join()
        soliton_results[lat_name] = [{k:v for k,v in r.items() if k!='snapshots'}
                                      for r in results]

    # ═══════════════════════════════════════════════════════════════════
    # TEST C: SOLITON COLLISION ON FCC N=30
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST C: SOLITON COLLISION — FCC N=30")
    log(f"{'='*65}")

    log("Building FCC N=30...")
    L30,pos30,nn30,box30=build_fcc(30)
    log(f"  {nn30} nodes, nnz={L30.nnz}")

    pool = Pool(1, initializer=_init,
                initargs=(L30.data.copy(),L30.indices.copy(),L30.indptr.copy(),
                          L30.shape,pos30.copy(),nn30))
    collision_results = []
    for r in pool.imap_unordered(run_collision,[{'label':'collision_FCC30'}]):
        if r['status']=='ok':
            log(f"  E_init={r['initial_energy']:.1f}, E_final={r['final_energy']:.1f}, "
                f"conservation={r['energy_conservation']:.4f}")
            for eh in r['energy_history'][::2]:  # every other snapshot
                log(f"    step={eh['step']:>6}: E={eh['energy']:.1f}, peak={eh['peak']:.3f}")
        else:
            log(f"  UNSTABLE step {r.get('step')}")
        collision_results.append(r)
    pool.close(); pool.join()

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")

    # Dispersion masses
    log("\nEFFECTIVE MASSES:")
    log(f"  {'Lattice':>12} {'Direction':>10} {'Mass m':>10} {'c²':>10}")
    log(f"  {'-'*45}")
    for lat_name in ["FCC","Cubic","Disordered"]:
        d = disp_results.get(lat_name,{})
        for key in sorted(d.keys()):
            if key.endswith("_mass"):
                dir_name = key.replace("_mass","")
                m = d[key]
                c2 = d.get(key.replace("_mass","_c2"), 0)
                log(f"  {lat_name:>12} {dir_name:>10} {m:>10.4f} {c2:>10.4f}")

    # Soliton comparison
    log("\nSOLITON THRESHOLDS:")
    for lat_name in ["FCC","Cubic","Disordered"]:
        sols = soliton_results.get(lat_name,[])
        ok_sols = [s for s in sols if s.get('status')=='ok' and s.get('is_soliton')]
        if ok_sols:
            min_a = min(s['amplitude'] for s in ok_sols)
            log(f"  {lat_name:>12}: threshold A >= {min_a}, "
                f"{len(ok_sols)} solitons found")
        else:
            log(f"  {lat_name:>12}: NO solitons formed")

    # FCC anisotropy
    log("\nFCC SOLITON ANISOTROPY (A=5.0):")
    fcc_sols = soliton_results.get("FCC",[])
    for s in fcc_sols:
        if s.get('amplitude')==5.0 and s.get('status')=='ok':
            d = s.get('direction',[1,0,0])
            log(f"  dir={d}: soliton={s['is_soliton']}, speed={s['speed']:.4f}, "
                f"width={s['final_width']:.1f}")

    # Collision
    if collision_results and collision_results[0].get('status')=='ok':
        cr = collision_results[0]
        log(f"\nCOLLISION: E conservation = {cr['energy_conservation']:.4f}")
    else:
        log("\nCOLLISION: failed or unstable")

    # ── Save ──
    output = {
        'metadata': {'date':datetime.now().isoformat(),
                     'test_type':'geometry_physics_comparison'},
        'dispersion': {k: {dk: dv for dk,dv in v.items()}
                       for k,v in disp_results.items()},
        'soliton': soliton_results,
        'collision': [{k:v for k,v in r.items() if k!='energy_history'}
                      for r in collision_results],
    }
    with open('results/geometry_physics_comparison.json','w') as f:
        json.dump(output,f,indent=2,default=str)
    log(f"\nSaved to results/geometry_physics_comparison.json")


if __name__=='__main__':
    main()
