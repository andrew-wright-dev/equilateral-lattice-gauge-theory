#!/usr/bin/env python3
"""
VERIFICATION TESTS
====================
Test 1: Vacuum energy normalisation check (modes, volume, density)
Test 2: Soliton speed vs amplitude (lattice speed of light)
Test 3: Anisotropy fingerprint (FCC, BCC, Cubic mass ratios)
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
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

# ── Lattice builders ─────────────────────────────────────────────────────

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

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    nn=len(pos);box=float(N)
    tree=cKDTree(pos,boxsize=box);anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box


# ── Worker functions ─────────────────────────────────────────────────────

def run_soliton_speed(params):
    """Soliton with velocity kick, measure propagation speed."""
    amp=params['amplitude']; label=params['label']
    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5; centre=np.array([box/2,box/2,box/2]); width=3.0
    direction=np.array([1.0,0.0,0.0])

    dx=pos-centre; dx-=box*np.round(dx/box)
    r=np.sqrt(np.sum(dx**2,axis=1))
    profile=amp*np.exp(-r**2/(2*width**2))
    ux=profile; uy=np.zeros(Nn); uz=np.zeros(Nn)
    # Kick: initial velocity along x
    kick=0.3*amp
    ux_p=ux-kick*DT*profile; uy_p=uy.copy(); uz_p=uz.copy()

    dt2=DT*DT; t0=time.time()
    com_history=[]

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

        if step%2000==0:
            fmag=np.sqrt(ux**2+uy**2+uz**2)
            te=np.sum(fmag**2)
            if te>1e-15:
                com=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/te
            else: com=centre
            dcom=com-centre; dcom-=box*np.round(dcom/box)
            com_history.append({'step':step,'com_x':float(dcom[0]),
                                'peak':float(np.max(fmag))})

    elapsed=time.time()-t0
    fmag=np.sqrt(ux**2+uy**2+uz**2)
    final_peak=float(np.max(fmag))
    survival=final_peak/amp

    # Measure speed from COM displacement over time
    if len(com_history)>=4:
        # Use middle portion to avoid initial transient
        n=len(com_history)
        t1_idx=n//4; t2_idx=3*n//4
        dx_com=com_history[t2_idx]['com_x']-com_history[t1_idx]['com_x']
        dt_com=(com_history[t2_idx]['step']-com_history[t1_idx]['step'])*DT
        speed=abs(dx_com)/dt_com if dt_com>0 else 0
    else: speed=0

    # Half-max width
    half=final_peak/2; above=fmag>half
    if np.sum(above)>0:
        te2=np.sum(fmag**2)
        com2=np.sum(pos*(fmag**2)[:,np.newaxis],axis=0)/te2 if te2>1e-15 else centre
        dxf=pos-com2;dxf-=box*np.round(dxf/box)
        rf=np.sqrt(np.sum(dxf**2,axis=1))
        fw=float(np.max(rf[above]))
    else: fw=box/2

    is_soliton=survival>0.3 and fw<width*3

    return {'status':'ok','label':label,'amplitude':amp,
            'survival':float(survival),'speed':float(speed),
            'final_width':float(fw),'is_soliton':bool(is_soliton),
            'time_seconds':round(elapsed,1),
            'com_history':com_history}


def run_dispersion_dir(params):
    """Dispersion measurement for anisotropy."""
    k=params['k'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction);label=params['label']
    amp=0.3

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
    peak_idx=np.argmax(spec[1:])+1
    omega=float(freqs[peak_idx])
    return {'status':'ok','label':label,'k':float(k),
            'direction':params['direction'],'omega':omega}


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("="*65)
    log("VERIFICATION TESTS")
    log("="*65)
    os.makedirs('results',exist_ok=True)

    # ═══════════════════════════════════════════════════════════════════
    # TEST 1: VACUUM ENERGY NORMALISATION
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 1: VACUUM ENERGY NORMALISATION CHECK")
    log(f"{'='*65}")

    N=20
    lattices_for_vac=[
        ("FCC", *build_fcc(N), 4, 12),       # atoms_per_cell, coord
        ("BCC", *build_bcc(N), 2, 8),
        ("Cubic", *build_cubic(N), 1, 6),
    ]

    E_Planck=1.956e9; L_Planck=1.616e-35; V_Planck=L_Planck**3
    L_Universe=4.4e26; scaling=(L_Planck/L_Universe)**2
    rho_observed=5.96e-10

    vac_results={}

    for lat_name,L,pos,nn,box,atoms_per_cell,coord in lattices_for_vac:
        log(f"\n  {lat_name}:")
        log(f"    N={N}, box={box}, N_nodes={nn}")
        log(f"    Atoms per unit cell: {atoms_per_cell}")
        log(f"    Unit cells: {N**3}")
        log(f"    Total nodes: {atoms_per_cell} × {N**3} = {atoms_per_cell*N**3}")
        log(f"    Coordination: {coord}")

        # Volume definitions
        V_box = box**3  # simulation box volume in lattice units
        V_per_atom = V_box / nn  # volume per atom
        N_unit_cells = N**3

        log(f"    V_box = {V_box}")
        log(f"    V_per_atom = {V_per_atom:.4f}")

        # Compute ALL eigenvalues for N=20 lattices (manageable size)
        log(f"    Computing eigenvalues...")
        t0=time.time()
        n_eig=min(nn-2, 2000)
        evals=eigsh(-L.astype(float),k=n_eig,which='LM',return_eigenvectors=False)
        evals=np.sort(evals)
        omega_k=np.sqrt(np.maximum(evals,0))
        omega_nz=omega_k[omega_k>1e-10]
        log(f"    Computed {n_eig}/{nn} eigenvalues in {time.time()-t0:.1f}s")
        log(f"    omega range: {omega_nz.min():.4f} to {omega_nz.max():.4f}")

        # Total zero-point energy from sampled modes
        E_total_sample = 0.5 * np.sum(omega_nz)
        # Extrapolate to all modes (3 components for O(3) field)
        n_total_modes = nn * 3  # 3 components × N_nodes modes each
        E_total_extrap = E_total_sample * (n_total_modes / n_eig)

        # Energy density: divide by V_box
        E_density_per_box = E_total_extrap / V_box

        # Alternative: divide by number of unit cells (energy per cell)
        E_per_cell = E_total_extrap / N_unit_cells

        # Alternative: divide by number of atoms (energy per atom)
        E_per_atom = E_total_extrap / nn

        log(f"\n    NORMALISATION OPTIONS:")
        log(f"    E_total (extrapolated, 3 comp): {E_total_extrap:.2f}")
        log(f"    Option A: E/V_box          = {E_density_per_box:.4f}")
        log(f"    Option B: E/N_unit_cells   = {E_per_cell:.4f}")
        log(f"    Option C: E/N_atoms        = {E_per_atom:.4f}")

        # Dark energy predictions for each normalisation
        for opt_name,E_den in [("E/V_box",E_density_per_box),
                               ("E/N_cells",E_per_cell),
                               ("E/N_atoms",E_per_atom)]:
            rho_phys = E_den * E_Planck / V_Planck * scaling
            ratio = rho_phys / rho_observed
            log(f"    {opt_name:>12}: rho_pred={rho_phys:.4e}, "
                f"ratio={ratio:.4f}")

        vac_results[lat_name]={
            'N':N,'nn':nn,'box':float(box),'coord':coord,
            'atoms_per_cell':atoms_per_cell,
            'n_eigenvalues':n_eig,
            'E_total_extrap':float(E_total_extrap),
            'E_density_per_box':float(E_density_per_box),
            'E_per_cell':float(E_per_cell),
            'E_per_atom':float(E_per_atom),
        }

    # Summary table with best normalisation
    log(f"\n  NORMALISATION COMPARISON (E/V_box, 3 O(3) components):")
    log(f"  {'Geometry':>10} {'Coord':>6} {'Nodes':>7} {'E_density':>10} "
        f"{'rho_pred':>12} {'Ratio':>8}")
    log(f"  {'-'*60}")
    for lat_name,L,pos,nn,box,apc,coord in lattices_for_vac:
        vr=vac_results[lat_name]
        ed=vr['E_density_per_box']
        rp=ed*E_Planck/V_Planck*scaling
        ratio=rp/rho_observed
        log(f"  {lat_name:>10} {coord:>6} {nn:>7} {ed:>10.4f} "
            f"{rp:>12.4e} {ratio:>8.4f}")

    log(f"\n  Using E/N_atoms (per-atom normalisation):")
    log(f"  {'Geometry':>10} {'Coord':>6} {'E/atom':>10} {'rho_pred':>12} {'Ratio':>8}")
    log(f"  {'-'*55}")
    for lat_name,L,pos,nn,box,apc,coord in lattices_for_vac:
        vr=vac_results[lat_name]
        ea=vr['E_per_atom']
        rp=ea*E_Planck/V_Planck*scaling
        ratio=rp/rho_observed
        log(f"  {lat_name:>10} {coord:>6} {ea:>10.4f} {rp:>12.4e} {ratio:>8.4f}")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 2: SOLITON SPEED vs AMPLITUDE
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 2: SOLITON SPEED vs AMPLITUDE")
    log(f"{'='*65}")

    L_fcc,pos_fcc,nn_fcc,box_fcc=build_fcc(20)

    # Lattice speed of light: c_lattice = a/dt * sqrt(coupling/coord)
    # For FCC: c = 1 * sqrt(1/12) = 0.289 in lattice units
    # More precisely: max group velocity = d(omega)/dk at k->0
    # From linear dispersion omega = c*k, c ~ 0.15 from our measurements
    c_lattice_est = 0.151  # from Phase 1 batch 2 measurements

    amplitudes=[4.0, 5.0, 7.0, 10.0, 15.0, 20.0]
    items=[{'amplitude':a,'label':f'speed_A={a}'} for a in amplitudes]

    log(f"Testing {len(amplitudes)} amplitudes on FCC N=20...")
    log(f"Estimated lattice speed of light: c ~ {c_lattice_est}")

    pool=Pool(N_WORKERS,initializer=_init,
              initargs=(L_fcc.data.copy(),L_fcc.indices.copy(),L_fcc.indptr.copy(),
                        L_fcc.shape,pos_fcc.copy(),nn_fcc))
    speed_results=[]
    for r in pool.imap_unordered(run_soliton_speed,items):
        if r['status']=='ok':
            v_over_c=r['speed']/c_lattice_est if c_lattice_est>0 else 0
            sol="SOLITON" if r['is_soliton'] else "DISPERSED"
            log(f"  A={r['amplitude']:>5.1f}: v={r['speed']:.5f}, "
                f"v/c={v_over_c:.4f}, surv={r['survival']:.2f}, {sol}")
        else:
            log(f"  A={r['amplitude']:>5.1f}: UNSTABLE step {r.get('step')}")
        speed_results.append(r)
    pool.close();pool.join()

    # Summary
    ok_speeds=sorted([(r['amplitude'],r['speed'],r['survival'],r['is_soliton'])
                      for r in speed_results if r['status']=='ok'])
    log(f"\n  Speed vs Amplitude:")
    log(f"  {'A':>6} {'v':>10} {'v/c':>8} {'survival':>10} {'soliton':>8}")
    for a,v,s,sol in ok_speeds:
        log(f"  {a:>6.1f} {v:>10.5f} {v/c_lattice_est:>8.4f} {s:>10.2f} "
            f"{'YES' if sol else 'no':>8}")

    max_v=max(v for _,v,_,_ in ok_speeds) if ok_speeds else 0
    log(f"\n  Max soliton speed: {max_v:.5f}")
    log(f"  Lattice c: {c_lattice_est}")
    log(f"  Max v/c: {max_v/c_lattice_est:.4f}")
    if max_v/c_lattice_est < 0.01:
        log(f"  Solitons are essentially STATIONARY (v/c < 1%)")
        log(f"  The initial kick doesn't generate propagation — solitons are TRAPPED")
    elif max_v/c_lattice_est < 1.0:
        log(f"  Solitons propagate SUBLUMINALLY (v < c)")
    else:
        log(f"  Solitons appear to exceed c — check measurement")

    # ═══════════════════════════════════════════════════════════════════
    # TEST 3: ANISOTROPY FINGERPRINT
    # ═══════════════════════════════════════════════════════════════════
    log(f"\n{'='*65}")
    log("TEST 3: ANISOTROPY FINGERPRINT")
    log(f"{'='*65}")

    lattices_for_aniso=[
        ("FCC", *build_fcc(20)),
        ("BCC", *build_bcc(20)),
        ("Cubic", *build_cubic(20)),
    ]

    directions={"[100]":[1,0,0],"[110]":[1,1,0],"[111]":[1,1,1]}
    k_vals=[2*np.pi*n/20.0 for n in range(1,8)]  # 7 wavenumbers for mass fit

    aniso_results={}

    for lat_name,L,pos,nn,box in lattices_for_aniso:
        log(f"\n  {lat_name} ({nn} nodes):")
        aniso_results[lat_name]={}

        for dir_name,dir_vec in directions.items():
            items=[{'k':k,'direction':dir_vec,
                    'label':f'{lat_name}_{dir_name}_k={k:.2f}'} for k in k_vals]

            pool=Pool(N_WORKERS,initializer=_init,
                      initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                                L.shape,pos.copy(),nn))
            results=list(pool.imap_unordered(run_dispersion_dir,items))
            pool.close();pool.join()

            ok=sorted([(r['k'],r['omega']) for r in results if r['status']=='ok'])

            if len(ok)>=3:
                ka=np.array([d[0] for d in ok])
                wa=np.array([d[1] for d in ok])
                from numpy.polynomial.polynomial import polyfit
                c=polyfit(ka**2,wa**2,1)
                m=np.sqrt(abs(c[0]))
                c2=c[1]
                aniso_results[lat_name][dir_name]={'mass':float(m),'c2':float(c2)}
                log(f"    {dir_name}: m={m:.4f}, c²={c2:.4f}")
            else:
                log(f"    {dir_name}: insufficient data")
                aniso_results[lat_name][dir_name]={'mass':None}

    # Compute anisotropy ratios
    log(f"\n  ANISOTROPY RATIOS:")
    log(f"  {'Geometry':>8} {'m[100]':>8} {'m[110]':>8} {'m[111]':>8} "
        f"{'m110/m100':>10} {'m111/m100':>10} {'Isotropy':>10}")
    log(f"  {'-'*72}")

    fingerprints={}
    for lat_name in ["FCC","BCC","Cubic"]:
        d=aniso_results.get(lat_name,{})
        m100=d.get("[100]",{}).get('mass')
        m110=d.get("[110]",{}).get('mass')
        m111=d.get("[111]",{}).get('mass')

        if m100 and m110 and m111 and m100>0:
            r110=m110/m100
            r111=m111/m100
            # Isotropy measure: max deviation from 1
            max_dev=max(abs(r110-1),abs(r111-1))
            iso_pct=max_dev*100
            fingerprints[lat_name]={'m100':m100,'m110':m110,'m111':m111,
                                    'r110':r110,'r111':r111,'max_dev':max_dev}
            log(f"  {lat_name:>8} {m100:>8.4f} {m110:>8.4f} {m111:>8.4f} "
                f"{r110:>10.4f} {r111:>10.4f} {iso_pct:>9.1f}%")
        else:
            log(f"  {lat_name:>8} — insufficient data")

    log(f"\n  ISOTROPY RANKING (lower = more isotropic):")
    ranked=sorted(fingerprints.items(),key=lambda x:x[1]['max_dev'])
    for lat_name,fp in ranked:
        log(f"    {lat_name}: max deviation = {fp['max_dev']*100:.1f}%")
    if ranked:
        best=ranked[0]
        log(f"\n  Most isotropic: {best[0]} ({best[1]['max_dev']*100:.1f}% deviation)")
        if best[1]['max_dev']<0.05:
            log(f"  Compatible with Lorentz invariance at 5% level")
        else:
            log(f"  NOT compatible with Lorentz invariance (>{best[1]['max_dev']*100:.0f}% anisotropy)")

    # ═══════════════════════════════════════════════════════════════════
    # SAVE ALL
    # ═══════════════════════════════════════════════════════════════════

    with open('results/vacuum_energy_normalisation.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat()},
                   'vacuum_energy':vac_results},f,indent=2)

    with open('results/soliton_speed_vs_amplitude.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat(),
                               'c_lattice_est':c_lattice_est},
                   'results':[{k:v for k,v in r.items() if k!='com_history'}
                              for r in speed_results]},f,indent=2)

    with open('results/anisotropy_fingerprint.json','w') as f:
        json.dump({'metadata':{'date':datetime.now().isoformat()},
                   'anisotropy':aniso_results,'fingerprints':fingerprints},
                  f,indent=2,default=str)

    log(f"\nSaved: vacuum_energy_normalisation.json, "
        f"soliton_speed_vs_amplitude.json, anisotropy_fingerprint.json")


if __name__=='__main__':
    main()
