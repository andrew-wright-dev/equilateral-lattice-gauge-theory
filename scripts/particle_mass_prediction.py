#!/usr/bin/env python3
"""Particle mass prediction from derived FCC parameters."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, os, time
from datetime import datetime

pi = np.pi
phi = (1 + np.sqrt(5)) / 2
E_PLANCK_GEV = 1.221e19
M_PLANCK_GEV = 1.221e19
DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
TOTAL_STEPS = 65536; FFT_N = 16384

# Derived parameters
LAM_DERIVED = -pi**2    # = -9.8696
MU_DERIVED = 0.005 * LAM_DERIVED / (-6.875)  # scaled mu
BETA_DERIVED = 861.0 / (4 * pi**2)  # = 21.8

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)

def log(msg): print(msg, flush=True)

def build_fcc(N):
    a=1.0;basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]);nn=len(pos);box=N*a
    tree=cKDTree(pos,boxsize=box);nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn):L[i,i]=-len(nbs[i]);[L.__setitem__((i,j),1.0) for j in nbs[i]]
    return csr_matrix(L),pos,nn,box,nbs

def run_disp(params):
    k=params['k'];lam=params['lam'];mu=params['mu'];amp=0.3
    L=_get_L();pos=_pos;Nn=_nn
    proj=pos@np.array([1,0,0],dtype=float)
    ux=amp*np.sin(k*proj);ux_p=ux.copy()
    ci=Nn//2;transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N);rec=0;dt2=DT*DT
    for step in range(TOTAL_STEPS):
        u_sq=ux*ux;lap=L.dot(ux)
        nl=lam*u_sq*ux+mu*u_sq*u_sq*ux
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap+nl)-DAMPING*(ux-ux_p)
        ux_p=ux;ux=ux_n
        if step>=transient:ts[rec]=ux[ci];rec+=1
        if step>0 and step%10000==0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','k':k}
    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    return {'status':'ok','k':float(k),'omega':float(freqs[np.argmax(spec[1:])+1])}

def main():
    log("=" * 65)
    log("PARTICLE MASS PREDICTION FROM FCC GEOMETRY")
    log("=" * 65)
    os.makedirs("results", exist_ok=True)

    log(f"\n  Derived parameters:")
    log(f"    alpha = 2*pi/861 = {2*pi/861:.8f}")
    log(f"    g^2 = 8*pi^2/861 = {8*pi**2/861:.8f}")
    log(f"    lambda = -pi^2 = {LAM_DERIVED:.6f}")
    log(f"    mu = {MU_DERIVED:.6f}")
    log(f"    beta_gauge = 861/(4*pi^2) = {BETA_DERIVED:.4f}")

    L, pos, nn, box, nbs = build_fcc(10)
    log(f"    FCC N=10: {nn} nodes")

    # ===================================================================
    log(f"\n{'='*65}")
    log("STEP 1a: SCALAR MASS GAP (dispersion relation)")
    log("=" * 50)

    k_vals = np.linspace(0.3, 1.2, 15)
    items = [{'k':k, 'lam':LAM_DERIVED, 'mu':MU_DERIVED,
              'label':f'k={k:.2f}'} for k in k_vals]

    pool = Pool(14, initializer=_init,
                initargs=(L.data.copy(),L.indices.copy(),L.indptr.copy(),
                          L.shape,pos.copy(),nn))
    results = list(pool.imap_unordered(run_disp, items))
    pool.close(); pool.join()

    ok = sorted([(r['k'],r['omega']) for r in results if r['status']=='ok'])
    unstable = [r for r in results if r['status']=='unstable']
    log(f"  {len(ok)} stable, {len(unstable)} unstable")

    m_scalar = 0
    if len(ok) >= 5:
        ka = np.array([d[0] for d in ok])
        wa = np.array([d[1] for d in ok])
        c = polyfit(ka**2, wa**2, 2)
        m_scalar = float(np.sqrt(abs(c[0])))
        log(f"  Quartic fit: omega^2 = {c[0]:.6f} + {c[1]:.6f}*k^2 + {c[2]:.6f}*k^4")
        log(f"  m_scalar = sqrt(|{c[0]:.6f}|) = {m_scalar:.8f} (lattice units)")
        log(f"  Dispersion points:")
        for k, w in ok:
            log(f"    k={k:.4f}: omega={w:.6f}")
    else:
        log(f"  Insufficient data for mass fit")

    # ===================================================================
    log(f"\n{'='*65}")
    log("STEP 1b: CHARGED SCALAR MASS (gauge-covariant Laplacian)")
    log("=" * 50)

    # Build link structure for gauge field
    link_list = []; link_idx = {}
    nb_sets = [set(nb) for nb in nbs]
    for i in range(nn):
        for j in nbs[i]:
            if i < j:
                idx = len(link_list); link_list.append((i,j))
                link_idx[(i,j)] = idx; link_idx[(j,i)] = idx
    Nl = len(link_list)
    log(f"  {Nl} links")

    # Generate thermalised gauge config at beta_derived
    log(f"  Thermalising gauge field at beta={BETA_DERIVED:.2f}...")
    rng = np.random.RandomState(42)
    theta = rng.uniform(-pi, pi, Nl)
    delta_mc = 0.01  # start small for high beta

    # Find triangular plaquettes
    tri_plaq = []
    tri_set = set()
    for i in range(nn):
        for j in nbs[i]:
            if j <= i: continue
            for k in (nb_sets[i] & nb_sets[j]):
                if k <= j: continue
                t = (i,j,k)
                if t not in tri_set: tri_set.add(t); tri_plaq.append(t)

    plaq_links = []
    for tri in tri_plaq:
        i,j,k = tri
        links = []
        for a_n,b_n in [(i,j),(j,k),(k,i)]:
            li = link_idx.get((a_n,b_n))
            if li is None: links=[]; break
            sign = 1.0 if a_n < b_n else -1.0
            links.append((li, sign))
        if len(links) == 3: plaq_links.append(links)

    link_plaq = [[] for _ in range(Nl)]
    for pi_idx, pl in enumerate(plaq_links):
        for li, sign in pl: link_plaq[li].append((pi_idx, sign))

    log(f"  {len(plaq_links)} plaquettes")

    # Thermalise: 5000 sweeps
    n_acc = 0; n_tot = 0
    for sweep in range(5000):
        for li in range(Nl):
            old_S = 0.0
            for pi_idx, sign in link_plaq[li]:
                flux = sum(s*theta[l] for l,s in plaq_links[pi_idx])
                old_S -= BETA_DERIVED * np.cos(flux)
            old_th = theta[li]
            theta[li] += rng.uniform(-delta_mc, delta_mc)
            theta[li] = (theta[li]+pi)%(2*pi)-pi
            new_S = 0.0
            for pi_idx, sign in link_plaq[li]:
                flux = sum(s*theta[l] for l,s in plaq_links[pi_idx])
                new_S -= BETA_DERIVED * np.cos(flux)
            if new_S-old_S < 0 or rng.random() < np.exp(-(new_S-old_S)):
                n_acc += 1
            else:
                theta[li] = old_th
            n_tot += 1
        if sweep > 0 and sweep % 200 == 0:
            ar = n_acc/n_tot
            if ar > 0.55: delta_mc *= 1.1
            elif ar < 0.45: delta_mc *= 0.9
            n_acc = 0; n_tot = 0
        if sweep % 1000 == 0:
            log(f"    Sweep {sweep}/5000, delta={delta_mc:.4f}", )

    # Measure plaquette
    plaq_sum = sum(np.cos(sum(s*theta[l] for l,s in pl)) for pl in plaq_links)
    avg_plaq = plaq_sum / len(plaq_links)
    log(f"  <plaq> = {avg_plaq:.6f} at beta={BETA_DERIVED:.2f}")
    log(f"  Acceptance: {n_acc/max(n_tot,1):.1%}")

    # Plain Laplacian eigenvalues
    log(f"  Computing uncharged mass...")
    ev_plain = eigsh(-L.astype(float), k=10, which='SM', return_eigenvectors=False)
    ev_plain = np.sort(ev_plain)
    pos_plain = ev_plain[ev_plain > 0.01]
    m_uncharged = float(np.sqrt(pos_plain[0])) if len(pos_plain) > 0 else 0
    log(f"  m_uncharged = {m_uncharged:.8f}")

    # Gauge-covariant Laplacian
    log(f"  Computing charged mass...")
    L_cov = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L_cov[i, i] = -len(nbs[i])
        for j in nbs[i]:
            li = link_idx.get((i, j))
            if li is None: continue
            sign = 1.0 if i < j else -1.0
            phase = sign * theta[li]
            L_cov[i, j] = np.cos(phase)
    L_cov = csr_matrix(L_cov)
    ev_cov = eigsh(-L_cov.astype(float), k=10, which='SM', return_eigenvectors=False)
    ev_cov = np.sort(ev_cov)
    pos_cov = ev_cov[ev_cov > 0.01]
    m_charged = float(np.sqrt(pos_cov[0])) if len(pos_cov) > 0 else 0
    log(f"  m_charged = {m_charged:.8f}")

    delta_m = m_charged - m_uncharged
    frac = delta_m / m_uncharged if m_uncharged > 0 else 0
    log(f"  EM mass shift: {delta_m:.8f} ({frac*100:.2f}%)")

    # ===================================================================
    log(f"\n{'='*65}")
    log("STEP 2: PHYSICAL UNITS")
    log("=" * 50)

    m_scalar_GeV = m_scalar * E_PLANCK_GEV
    m_unch_GeV = m_uncharged * E_PLANCK_GEV
    m_ch_GeV = m_charged * E_PLANCK_GEV
    delta_m_GeV = delta_m * E_PLANCK_GEV

    log(f"  Lattice spacing = L_Planck = 1.616e-35 m")
    log(f"  Energy unit = E_Planck = {E_PLANCK_GEV:.3e} GeV")
    log(f"")
    log(f"  m_scalar (dispersion)  = {m_scalar:.8f} lattice = {m_scalar_GeV:.4e} GeV")
    log(f"  m_uncharged (Laplacian) = {m_uncharged:.8f} lattice = {m_unch_GeV:.4e} GeV")
    log(f"  m_charged (covariant)  = {m_charged:.8f} lattice = {m_ch_GeV:.4e} GeV")
    log(f"  EM self-energy         = {delta_m:.8f} lattice = {delta_m_GeV:.4e} GeV")

    # ===================================================================
    log(f"\n{'='*65}")
    log("STEP 3: COMPARISON TO KNOWN PARTICLES")
    log("=" * 50)

    known = [
        ("electron", 5.11e-4),
        ("muon", 0.1057),
        ("pion (neutral)", 0.135),
        ("pion (charged)", 0.1396),
        ("proton", 0.9383),
        ("W boson", 80.4),
        ("Higgs", 125.1),
    ]

    log(f"\n  m_charged = {m_ch_GeV:.4e} GeV")
    log(f"  {'Particle':>18} {'Mass (GeV)':>12} {'ratio':>14}")
    log(f"  {'-'*48}")
    for name, m in known:
        ratio = m_ch_GeV / m
        log(f"  {name:>18} {m:>12.4e} {ratio:>14.4e}")

    # Pion mass difference
    m_pi_plus = 0.13957  # GeV
    m_pi_zero = 0.13498  # GeV
    delta_pi = m_pi_plus - m_pi_zero  # 4.59 MeV
    frac_pi = delta_pi / m_pi_zero

    log(f"\n  PION MASS DIFFERENCE (cleanest EM effect):")
    log(f"    m(pi+) - m(pi0) = {delta_pi*1000:.2f} MeV = {frac_pi*100:.2f}% of m(pi0)")
    log(f"    Our EM fraction: {frac*100:.2f}%")
    log(f"    Ratio: our/pion = {frac/frac_pi:.4f}")

    # ===================================================================
    log(f"\n{'='*65}")
    log("STEP 4: ELECTRON MASS IN PLANCK UNITS")
    log("=" * 50)

    m_electron_planck = 5.11e-4 / E_PLANCK_GEV
    m_proton_planck = 0.9383 / E_PLANCK_GEV

    log(f"  Electron mass in Planck units: {m_electron_planck:.6e}")
    log(f"  Proton mass in Planck units:   {m_proton_planck:.6e}")
    log(f"  Our lattice mass (scalar):     {m_scalar:.6e}")
    log(f"  Our lattice mass (charged):    {m_charged:.6e}")

    if m_scalar > 0:
        ratio_e = m_scalar / m_electron_planck
        ratio_p = m_scalar / m_proton_planck
        log(f"\n  Ratio m_lattice / m_electron = {ratio_e:.4e}")
        log(f"  Ratio m_lattice / m_proton = {ratio_p:.4e}")
        log(f"  ln(ratio_e) = {np.log(ratio_e):.4f}")
        log(f"  ln(ratio_p) = {np.log(ratio_p):.4f}")

        # Check geometric numbers
        log(f"\n  Is the ratio a geometric number?")
        for name, val in [("432/pi", 432/pi), ("861/(2pi)", 861/(2*pi)),
                          ("pi^2", pi**2), ("phi^4", phi**4),
                          ("12^2", 144), ("24*pi", 24*pi),
                          ("e^(pi^2)", np.exp(pi**2)),
                          ("e^(432/pi)", np.exp(432/pi)),
                          ("1/alpha", 861/(2*pi))]:
            log(f"    {name:>15} = {val:.4e}  (ratio/this = {ratio_e/val:.4e})")

    log(f"\n  The lattice mass gap {m_scalar:.4f} in Planck units is")
    log(f"  {m_scalar/m_electron_planck:.2e} times the electron mass.")
    log(f"  This is the HIERARCHY PROBLEM: why is the electron so much")
    log(f"  lighter than the Planck/lattice scale?")
    log(f"  On our lattice, the hierarchy = m_Planck / m_electron = {1/m_electron_planck:.2e}")

    # Save
    output = {
        "metadata": {"date": datetime.now().isoformat()},
        "derived_params": {
            "lambda": float(LAM_DERIVED), "mu": float(MU_DERIVED),
            "beta_gauge": float(BETA_DERIVED),
        },
        "scalar_mass": {
            "lattice": float(m_scalar),
            "GeV": float(m_scalar_GeV),
        },
        "uncharged_mass": {
            "lattice": float(m_uncharged),
            "GeV": float(m_unch_GeV),
        },
        "charged_mass": {
            "lattice": float(m_charged),
            "GeV": float(m_ch_GeV),
        },
        "em_self_energy": {
            "lattice": float(delta_m),
            "GeV": float(delta_m_GeV),
            "fraction": float(frac),
        },
        "gauge": {
            "avg_plaq": float(avg_plaq),
            "beta": float(BETA_DERIVED),
        },
    }
    with open("results/particle_mass_prediction.json", "w") as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/particle_mass_prediction.json")

if __name__ == '__main__':
    main()
