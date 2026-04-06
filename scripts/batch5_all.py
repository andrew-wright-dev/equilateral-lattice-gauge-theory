#!/usr/bin/env python3
"""
BATCH 5: Factor-of-2, BCC transport, spontaneous crystallisation, mass gap survey.
All four groups in one script, run sequentially (each uses pool internally).
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
import json, time, os
from datetime import datetime

DT=0.005;COUPLING=1.0;DAMPING=5e-6
TOTAL_STEPS=50000;FFT_N=16384;N_WORKERS=14

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)
def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}",flush=True)

# ── Lattice builders ──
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

def build_hcp_small(Nx,Ny,Nz):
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
    return csr_matrix(L),positions,nn

def build_diamond(N):
    a=1.0
    basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5],
                    [.25,.25,.25],[.75,.75,.25],[.75,.25,.75],[.25,.75,.75]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]);nn=len(pos);box=N*a
    nd=a*np.sqrt(3)/4;tree=cKDTree(pos,boxsize=box)
    anb=tree.query_ball_point(pos,nd*1.15)
    nbs=[sorted(j for j in anb[i] if j!=i)[:4] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box

def build_triangular_2d(N):
    a=1.0;pos=[]
    for iy in range(N):
        for ix in range(N):
            x=ix*a+0.5*a*(iy%2);y=iy*a*np.sqrt(3)/2
            pos.append([x,y])
    pos=np.array(pos);nn=len(pos);box_x=N*a;box_y=N*a*np.sqrt(3)/2
    tree=cKDTree(pos,boxsize=[box_x,box_y])
    anb=tree.query_ball_point(pos,a*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn): L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn

# ── Workers ──
def run_dispersion(params):
    k=params['k'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction);amp=0.3
    L=_get_L();pos=_pos;Nn=_nn
    proj=pos@direction[:pos.shape[1]]  # handle 2D
    ux=amp*np.sin(k*proj);ux_p=ux.copy()
    ci=Nn//2;transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N);rec=0;dt2=DT*DT;lam=params.get('lam',-6.875);mu=params.get('mu',0.005)
    for step in range(TOTAL_STEPS):
        u_sq=ux*ux;lap=L.dot(ux);nl=lam*u_sq*ux+mu*u_sq*u_sq*ux
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap+nl)-DAMPING*(ux-ux_p)
        ux_p=ux;ux=ux_n
        if step>=transient:ts[rec]=ux[ci];rec+=1
        if step>0 and step%10000==0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6: return {'status':'unstable','label':params['label'],'k':k}
    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    peak_idx=np.argmax(spec[1:])+1
    return {'status':'ok','label':params['label'],'k':float(k),'omega':float(freqs[peak_idx])}

def run_wave_packet(params):
    label=params['label'];direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction);lam=params.get('lam',-6.875);mu=params.get('mu',0.005)
    A=0.5;w=5.0;k0=np.pi/2
    L=_get_L();pos=_pos;Nn=_nn
    box=np.max(pos[:,0])+0.5;x0=box*0.25;proj=pos@direction
    envelope=A*np.exp(-(proj-x0)**2/(2*w**2));u=envelope*np.cos(k0*proj)
    delta=0.05;proj_s=proj-delta
    u_prev=A*np.exp(-(proj_s-x0)**2/(2*w**2))*np.cos(k0*proj_s)
    forward=proj>x0;E_init=float(np.sum(u**2));dt2=DT*DT
    for step in range(TOTAL_STEPS):
        u_sq=u*u;nl=lam*u_sq*u+mu*u_sq*u_sq*u if (lam!=0 or mu!=0) else 0
        lap=L.dot(u);u_next=2*u-u_prev+dt2*(COUPLING*lap+nl)-DAMPING*(u-u_prev)
        u_prev=u;u=u_next
        if step>0 and step%10000==0:
            if np.isnan(np.max(np.abs(u))) or np.max(np.abs(u))>1e6:
                return {'status':'unstable','label':label}
    E_fwd=float(np.sum(u[forward]**2));E_tot=float(np.sum(u**2))
    eff=E_fwd/E_init if E_init>0 else 0;ret=E_tot/E_init if E_init>0 else 0
    u2=u**2;te=np.sum(u2)
    disp=float(np.sum(proj*u2)/te)-x0 if te>1e-15 else 0
    disp-=box*round(disp/box)
    return {'status':'ok','label':label,'efficiency':float(eff),
            'retention':float(ret),'displacement':float(disp)}

# ═══════════════════════════════════════════════════════════════════════════
def main():
    log("="*65)
    log("BATCH 5: ALL FOUR GROUPS")
    log("="*65)
    os.makedirs('results',exist_ok=True)
    E_Planck=1.956e9;L_Planck=1.616e-35;V_Planck=L_Planck**3
    L_Universe=4.4e26;scaling=(L_Planck/L_Universe)**2;rho_obs=5.96e-10

    # ═══════ GROUP A: FACTOR OF 2 ═══════
    log(f"\n{'='*65}")
    log("GROUP A: FACTOR OF 2 INVESTIGATION")
    log(f"{'='*65}")

    L_fcc10,pos_fcc10,nn_fcc10,box_fcc10=build_fcc(10)
    log(f"FCC N=10: {nn_fcc10} nodes")

    # A2: Eigenvalue counting
    log("\nA2: EIGENVALUE COUNTING")
    n_eig_full=min(nn_fcc10-2,3998)
    evals_full=eigsh(-L_fcc10.astype(float),k=n_eig_full,which='LM',return_eigenvectors=False)
    evals_full=np.sort(evals_full)
    omega_full=np.sqrt(np.maximum(evals_full,0))
    omega_nz=omega_full[omega_full>1e-10]
    unique_omega=len(np.unique(np.round(omega_full,8)))
    log(f"  Total eigenvalues computed: {n_eig_full}")
    log(f"  Nonzero eigenvalues: {len(omega_nz)}")
    log(f"  Unique (to 8 decimals): {unique_omega}")
    log(f"  Expected for N=10 FCC: {nn_fcc10} (one per atom)")
    log(f"  Degeneracies: {n_eig_full - unique_omega}")
    # Check omega(k)=omega(-k) by looking at degeneracy structure
    degen_counts={}
    rounded=np.round(omega_full,6)
    for v in rounded:
        degen_counts[v]=degen_counts.get(v,0)+1
    degen_dist={d:sum(1 for c in degen_counts.values() if c==d) for d in set(degen_counts.values())}
    log(f"  Degeneracy distribution: {dict(sorted(degen_dist.items()))}")

    # A1: Coupling constant sweep
    log("\nA1: COUPLING CONSTANT SWEEP (scalar, FCC N=10)")
    lambdas=[-0.5,-1,-2,-4,-6.875,-10,-15,-20,-30,-50]
    E_tree=0.5*np.sum(omega_nz)/nn_fcc10  # per atom, 1 component, using all evals
    log(f"  Tree-level E/atom (1 comp): {E_tree:.4f}")

    sweep_results=[]
    for lam in lambdas:
        mu_scaled=0.005*lam/(-6.875)
        # One-loop correction: E_1loop = E_tree + (lam/4) * (1/nn) * sum(1/omega)
        correction=(lam/4.0)*(1.0/nn_fcc10)*np.sum(1.0/omega_nz)
        E_corrected=E_tree+correction
        rho_pred=E_corrected*E_Planck/V_Planck*scaling
        ratio=rho_pred/rho_obs if rho_obs>0 else 0
        sweep_results.append({'lam':lam,'mu':mu_scaled,'E_tree':float(E_tree),
                              'correction':float(correction),'E_corrected':float(E_corrected),
                              'rho_pred':float(rho_pred),'ratio':float(ratio)})
        log(f"  lam={lam:>6}: E_corr={E_corrected:.4f}, rho={rho_pred:.4e}, ratio={ratio:.4f}")

    # Find lambda that gives exact match
    # E_corrected * const = rho_obs => E_corrected = rho_obs / (E_Planck/V_Planck*scaling)
    E_target=rho_obs/(E_Planck/V_Planck*scaling)
    # E_target = E_tree + (lam/4)*(1/nn)*sum(1/omega)
    # lam = (E_target - E_tree) / ((1/4)*(1/nn)*sum(1/omega))
    sum_inv_omega=np.sum(1.0/omega_nz)
    lam_exact=(E_target-E_tree)/((1.0/4.0)*(1.0/nn_fcc10)*sum_inv_omega)
    log(f"\n  E_target for exact match: {E_target:.6f}")
    log(f"  Required lambda: {lam_exact:.4f}")

    # A3: Quantum correction detail
    log("\nA3: QUANTUM CORRECTION (one-loop)")
    lam_default=-6.875
    corr_default=(lam_default/4.0)*(1.0/nn_fcc10)*sum_inv_omega
    E_1loop=E_tree+corr_default
    rho_1loop=E_1loop*E_Planck/V_Planck*scaling
    log(f"  E_tree = {E_tree:.4f}")
    log(f"  One-loop correction = {corr_default:.4f}")
    log(f"  E_1loop = {E_1loop:.4f}")
    log(f"  rho_pred (tree) = {E_tree*E_Planck/V_Planck*scaling:.4e}")
    log(f"  rho_pred (1loop) = {rho_1loop:.4e}")
    log(f"  rho_obs = {rho_obs:.4e}")
    log(f"  Ratio tree/obs = {E_tree*E_Planck/V_Planck*scaling/rho_obs:.4f}")
    log(f"  Ratio 1loop/obs = {rho_1loop/rho_obs:.4f}")

    grpA={'eigenvalue_count':{'total':n_eig_full,'nonzero':len(omega_nz),
          'unique':unique_omega,'degeneracy_dist':{str(k):v for k,v in degen_dist.items()}},
          'coupling_sweep':sweep_results,'lam_exact':float(lam_exact),
          'quantum_correction':{'E_tree':float(E_tree),'correction':float(corr_default),
          'E_1loop':float(E_1loop),'ratio_tree':float(E_tree*E_Planck/V_Planck*scaling/rho_obs),
          'ratio_1loop':float(rho_1loop/rho_obs)}}

    # ═══════ GROUP B: BCC WAVE TRANSPORT ═══════
    log(f"\n{'='*65}")
    log("GROUP B: BCC WAVE TRANSPORT")
    log(f"{'='*65}")

    L_bcc30,pos_bcc30,nn_bcc30,box_bcc30=build_bcc(30)
    log(f"BCC N=30: {nn_bcc30} nodes")

    wp_items=[{'direction':[1,0,0],'label':'BCC_NL_[100]','lam':-6.875,'mu':0.005},
              {'direction':[1,0,0],'label':'BCC_LIN_[100]','lam':0.0,'mu':0.0}]
    pool=Pool(2,initializer=_init,initargs=(L_bcc30.data.copy(),L_bcc30.indices.copy(),
              L_bcc30.indptr.copy(),L_bcc30.shape,pos_bcc30.copy(),nn_bcc30))
    bcc_wp=[]
    for r in pool.imap_unordered(run_wave_packet,wp_items):
        if r['status']=='ok':
            log(f"  {r['label']}: eff={r['efficiency']:.4f}, disp={r['displacement']:.2f}")
        else: log(f"  {r['label']}: UNSTABLE")
        bcc_wp.append(r)
    pool.close();pool.join()

    log(f"\nWAVE TRANSPORT COMPARISON [100] nonlinear:")
    all_wp=[("Cubic",6,5.28,2.66),("HCP",12,5.43,4.67),("FCC",12,6.96,7.23)]
    bcc_nl=[r for r in bcc_wp if 'NL' in r['label'] and r['status']=='ok']
    if bcc_nl: all_wp.append(("BCC",8,bcc_nl[0]['efficiency'],bcc_nl[0]['displacement']))
    all_wp.sort(key=lambda x:x[1])
    log(f"  {'Lattice':>8} {'Coord':>6} {'Eff':>8} {'Disp':>8}")
    for n,c,e,d in all_wp: log(f"  {n:>8} {c:>6} {e:>8.4f} {d:>8.2f}")
    grpB={'results':[{k:v for k,v in r.items()} for r in bcc_wp],
          'comparison':[{'name':n,'coord':c,'eff':e,'disp':d} for n,c,e,d in all_wp]}

    # ═══════ GROUP C: SPONTANEOUS CRYSTALLISATION ═══════
    log(f"\n{'='*65}")
    log("GROUP C: SPONTANEOUS CRYSTALLISATION (LJ annealing)")
    log(f"{'='*65}")

    N_particles=8000;box_c=20.0;epsilon_lj=1.0;sigma_lj=1.0;cutoff=2.5*sigma_lj
    dt_md=0.001;n_anneal=100000;checkpoints=[2.0,1.5,1.0,0.5,0.1,0.01]

    log(f"  {N_particles} particles, box={box_c}, LJ epsilon={epsilon_lj}, sigma={sigma_lj}")
    log(f"  Annealing T=2.0 -> 0.01 over {n_anneal} steps")

    rng=np.random.RandomState(42)
    # Place particles on a loose grid to avoid overlaps
    n_side=int(np.ceil(N_particles**(1/3)))
    spacing=box_c/n_side
    positions_c=[]
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if len(positions_c)<N_particles:
                    positions_c.append([ix*spacing+rng.uniform(0,0.1*spacing),
                                        iy*spacing+rng.uniform(0,0.1*spacing),
                                        iz*spacing+rng.uniform(0,0.1*spacing)])
    pos_c=np.array(positions_c[:N_particles])
    vel_c=rng.randn(N_particles,3)*np.sqrt(2.0)  # T=2.0

    def lj_forces(pos,box,N):
        tree=cKDTree(pos,boxsize=box)
        pairs=tree.query_pairs(cutoff,output_type='ndarray')
        forces=np.zeros_like(pos)
        pe=0.0
        for p in range(len(pairs)):
            i,j=pairs[p]
            dr=pos[j]-pos[i]
            dr-=box*np.round(dr/box)
            r2=np.dot(dr,dr)
            if r2<cutoff**2 and r2>0.01:
                r2i=sigma_lj**2/r2;r6i=r2i**3;r12i=r6i**2
                f_mag=24*epsilon_lj*(2*r12i-r6i)/r2
                fv=f_mag*dr
                forces[i]+=fv;forces[j]-=fv
                pe+=4*epsilon_lj*(r12i-r6i)
        return forces,pe

    def steinhardt_q(pos,box,l_val):
        """Compute average Steinhardt order parameter Q_l."""
        from scipy.special import sph_harm
        tree=cKDTree(pos,boxsize=box)
        pairs=tree.query_ball_point(pos,1.5*sigma_lj)
        q_lm=np.zeros(2*l_val+1,dtype=complex)
        n_bonds=0
        for i in range(len(pos)):
            nbs=[j for j in pairs[i] if j!=i]
            for j in nbs:
                dr=pos[j]-pos[i];dr-=box*np.round(dr/box)
                r=np.sqrt(np.dot(dr,dr))
                if r<1e-10: continue
                theta=np.arccos(np.clip(dr[2]/r,-1,1))
                phi=np.arctan2(dr[1],dr[0])
                for m in range(-l_val,l_val+1):
                    q_lm[m+l_val]+=sph_harm(m,l_val,phi,theta)
                n_bonds+=1
        if n_bonds>0: q_lm/=n_bonds
        Q=np.sqrt(4*np.pi/(2*l_val+1)*np.sum(np.abs(q_lm)**2))
        return float(Q)

    crystal_data=[]
    t0=time.time()
    T_start=2.0;T_end=0.01
    check_idx=0

    for step in range(n_anneal):
        # Current temperature (linear cooling)
        T=T_start+(T_end-T_start)*step/n_anneal

        forces,pe=lj_forces(pos_c,box_c,N_particles)
        # Velocity Verlet
        vel_c+=0.5*dt_md*forces
        pos_c+=dt_md*vel_c
        pos_c%=box_c  # PBC
        forces_new,pe=lj_forces(pos_c,box_c,N_particles)
        vel_c+=0.5*dt_md*forces_new

        # Thermostat: rescale velocities
        KE=0.5*np.sum(vel_c**2)
        T_current=2*KE/(3*N_particles)
        if T_current>1e-10:
            vel_c*=np.sqrt(T/T_current)

        # Checkpoint
        if check_idx<len(checkpoints) and T<=checkpoints[check_idx]+0.01:
            log(f"  T={checkpoints[check_idx]:.2f}: computing order parameters...")
            try:
                Q4=steinhardt_q(pos_c,box_c,4)
                Q6=steinhardt_q(pos_c,box_c,6)
            except Exception as e:
                Q4=0;Q6=0;log(f"    Error: {e}")

            # RDF
            tree=cKDTree(pos_c,boxsize=box_c)
            r_bins=np.linspace(0.5,4.0,50)
            rdf=np.zeros(len(r_bins)-1)
            for i in range(min(500,N_particles)):
                nbs=tree.query_ball_point(pos_c[i],4.0)
                for j in nbs:
                    if j==i: continue
                    dr=pos_c[j]-pos_c[i];dr-=box_c*np.round(dr/box_c)
                    d=np.sqrt(np.dot(dr,dr))
                    bi=np.searchsorted(r_bins,d)-1
                    if 0<=bi<len(rdf): rdf[bi]+=1
            # Normalise
            for bi in range(len(rdf)):
                r_mid=(r_bins[bi]+r_bins[bi+1])/2;dr_bin=r_bins[bi+1]-r_bins[bi]
                shell_vol=4*np.pi*r_mid**2*dr_bin
                rho=N_particles/box_c**3
                rdf[bi]/=(500*shell_vol*rho)

            crystal_data.append({'T':float(checkpoints[check_idx]),'Q4':Q4,'Q6':Q6,
                                 'PE':float(pe),'step':step})

            if Q6>0.5:
                if abs(Q4-0.19)<0.05: struct="FCC"
                elif abs(Q4-0.097)<0.05: struct="HCP"
                else: struct="UNKNOWN CRYSTAL"
            elif Q6>0.3: struct="PARTIAL ORDER"
            else: struct="AMORPHOUS"

            log(f"    Q4={Q4:.4f}, Q6={Q6:.4f}, PE={pe:.1f} -> {struct}")
            check_idx+=1

        if step%20000==0 and step>0:
            log(f"  Step {step}/{n_anneal}, T={T:.3f}, {time.time()-t0:.0f}s")

    log(f"  Annealing complete: {time.time()-t0:.0f}s")
    grpC={'crystal_data':crystal_data}

    # ═══════ GROUP D: MASS GAP SURVEY ═══════
    log(f"\n{'='*65}")
    log("GROUP D: MASS GAP SURVEY (6 lattice types)")
    log(f"{'='*65}")

    mass_results={}
    lattices_d=[
        ("FCC",*build_fcc(10)),
        ("BCC",*build_bcc(10)),
        ("Cubic",*build_cubic(10)),
        ("Diamond",*build_diamond(10)),
    ]
    # HCP small
    L_h,pos_h,nn_h=build_hcp_small(10,10,20)
    lattices_d.append(("HCP",L_h,pos_h,nn_h,10.0))
    # 2D triangular
    L_t,pos_t,nn_t=build_triangular_2d(50)
    lattices_d.append(("Tri2D",L_t,pos_t,nn_t,50.0))

    k_vals=[2*np.pi*n/10.0 for n in range(1,6)]  # 5 wavenumbers

    for lat_name,L,pos,nn,box in lattices_d:
        ndim=pos.shape[1]
        direction=[1,0,0] if ndim==3 else [1,0]
        items=[{'k':k,'direction':direction,'label':f'{lat_name}_k={k:.2f}',
                'lam':-6.875,'mu':0.005} for k in k_vals]
        pool=Pool(min(N_WORKERS,5),initializer=_init,
                  initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                            L.shape,pos.copy(),nn))
        res=list(pool.imap_unordered(run_dispersion,items))
        pool.close();pool.join()

        ok=sorted([(r['k'],r['omega']) for r in res if r['status']=='ok'])
        if len(ok)>=3:
            ka=np.array([d[0] for d in ok]);wa=np.array([d[1] for d in ok])
            from numpy.polynomial.polynomial import polyfit
            c=polyfit(ka**2,wa**2,1)
            m=np.sqrt(abs(c[0]))
            mass_results[lat_name]=float(m)
            log(f"  {lat_name:>8}: m={m:.4f} ({nn} nodes)")
        else:
            log(f"  {lat_name:>8}: insufficient data")
            mass_results[lat_name]=None

    log(f"\nMASS GAP SUMMARY:")
    log(f"  {'Lattice':>8} {'Coord':>6} {'Mass':>8}")
    log(f"  {'-'*25}")
    coord_map={"FCC":12,"HCP":12,"BCC":8,"Cubic":6,"Diamond":4,"Tri2D":6}
    for lat_name in ["Diamond","Cubic","Tri2D","BCC","HCP","FCC"]:
        m=mass_results.get(lat_name)
        c=coord_map.get(lat_name,'?')
        if m is not None: log(f"  {lat_name:>8} {c:>6} {m:>8.4f}")
        else: log(f"  {lat_name:>8} {c:>6}     --")

    # ═══════ SAVE ALL ═══════
    output={
        'metadata':{'date':datetime.now().isoformat(),'test_type':'batch5'},
        'group_a':grpA,'group_b':grpB,'group_c':grpC,
        'group_d':{'mass_results':mass_results},
    }
    with open('results/factor_of_2_investigation.json','w') as f:
        json.dump({'metadata':output['metadata'],'group_a':grpA},f,indent=2,default=str)
    with open('results/bcc_wave_transport.json','w') as f:
        json.dump({'metadata':output['metadata'],'group_b':grpB},f,indent=2,default=str)
    with open('results/spontaneous_crystallisation.json','w') as f:
        json.dump({'metadata':output['metadata'],'group_c':grpC},f,indent=2,default=str)
    with open('results/mass_gap_survey.json','w') as f:
        json.dump({'metadata':output['metadata'],'group_d':output['group_d']},f,indent=2,default=str)
    log(f"\nAll results saved.")

if __name__=='__main__':
    main()
