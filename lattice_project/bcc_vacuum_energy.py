#!/usr/bin/env python3
"""
BCC VACUUM ENERGY MEASUREMENT
================================
BCC lattice (coordination 8) sits between FCC (12) and cubic (6).
Measure vacuum energy density and predict dark energy.

FCC gave 7.99 (predicted 5.0e-10, obs 5.96e-10 — 16% low)
Cubic gave 0.102 (predicted 6.4e-12 — 99% low)
BCC should give intermediate value. If ~0.95, predicts exact match.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
import json, time
from datetime import datetime

DT=0.005; COUPLING=1.0; DAMPING=5e-6; LAM=-6.875; MU=0.005
TOTAL_STEPS=65536; FFT_N=16384; N_WORKERS=14

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None
def _init(Ld,Li,Lp,Ls,pos,nn):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
def _get_L(): return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)
def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}",flush=True)


def build_bcc(N):
    """
    BCC lattice: 2 atoms per unit cell.
    Basis: (0,0,0) and (0.5,0.5,0.5).
    Each atom has 8 nearest neighbours at distance sqrt(3)/2 * a.
    Total nodes = 2 * N^3.
    """
    a = 1.0
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) * a

    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N * a

    # BCC nearest-neighbour distance = sqrt(3)/2 * a
    nn_dist = np.sqrt(3) / 2 * a
    tree = cKDTree(positions, boxsize=box)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)

    neighbours = []
    nb_counts = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:8]
        neighbours.append(nbs)
        nb_counts.append(len(nbs))

    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L[i, i] = -len(neighbours[i])
        for j in neighbours[i]:
            L[i, j] = 1.0

    return csr_matrix(L), positions, N_nodes, box, nb_counts


def run_dispersion(params):
    """Plane wave dispersion measurement."""
    k=params['k']; direction=np.array(params['direction'],dtype=float)
    direction/=np.linalg.norm(direction); label=params['label']; amp=0.3

    L=_get_L(); pos=_pos; Nn=_nn
    proj=pos@direction
    ux=amp*np.sin(k*proj); uy=np.zeros(Nn); uz=np.zeros(Nn)
    ux_p=ux.copy(); uy_p=uy.copy(); uz_p=uz.copy()

    ci=Nn//2; transient=TOTAL_STEPS-FFT_N
    ts=np.zeros(FFT_N); rec=0; dt2=DT*DT

    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux);lap_y=L.dot(uy);lap_z=L.dot(uz)
        u4=u_sq*u_sq;nl=LAM*u_sq+MU*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz;ux=ux_n;uy=uy_n;uz=uz_n
        if step>=transient: ts[rec]=ux[ci]; rec+=1
        if step>0 and step%10000==0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'k':k}

    spec=np.abs(np.fft.rfft(ts*np.hanning(FFT_N)))/FFT_N
    freqs=np.fft.rfftfreq(FFT_N,d=DT)
    peak_idx=np.argmax(spec[1:])+1
    omega=float(freqs[peak_idx])
    return {'status':'ok','label':label,'k':float(k),'omega':omega}


def main():
    log("="*65)
    log("BCC VACUUM ENERGY MEASUREMENT")
    log("="*65)

    # Build BCC
    log("Building BCC N=20...")
    t0=time.time()
    L, pos, nn, box, nb_counts = build_bcc(20)
    log(f"BCC: {nn} nodes (2×20³={2*20**3}), nnz={L.nnz}")
    log(f"Neighbours: min={min(nb_counts)}, max={max(nb_counts)}, "
        f"all_8={sum(1 for c in nb_counts if c==8)}/{nn}")
    log(f"Row sums: [{L.sum(axis=1).min():.0f}, {L.sum(axis=1).max():.0f}]")
    log(f"Build: {time.time()-t0:.1f}s")

    # ── Dispersion relation ──
    log("\nMeasuring dispersion relation along [100]...")
    k_vals = [2*np.pi*n/20.0 for n in range(1,21)]
    items = [{'k':k, 'direction':[1,0,0], 'label':f'bcc_k={k:.2f}'} for k in k_vals]

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    disp_results = []
    for r in pool.imap_unordered(run_dispersion, items):
        if r['status']=='ok':
            log(f"  k={r['k']:.3f}: omega={r['omega']:.4f}")
        else:
            log(f"  k={r['k']:.3f}: UNSTABLE")
        disp_results.append(r)
    pool.close(); pool.join()

    ok_disp = sorted([(r['k'],r['omega']) for r in disp_results if r['status']=='ok'])
    log(f"\nDispersion: {len(ok_disp)} points")
    for k,w in ok_disp:
        log(f"  k={k:.3f}  omega={w:.4f}")

    # Fit effective mass
    if len(ok_disp)>=3:
        ka=np.array([d[0] for d in ok_disp[:7]])
        wa=np.array([d[1] for d in ok_disp[:7]])
        from numpy.polynomial.polynomial import polyfit
        c=polyfit(ka**2, wa**2, 1)
        m_eff = np.sqrt(abs(c[0]))
        c_sq = c[1]
        log(f"\nEffective mass: m = {m_eff:.4f}")
        log(f"Speed squared: c² = {c_sq:.4f}")
    else:
        m_eff = 0; c_sq = 0

    # ── Vacuum energy from eigenvalues ──
    log("\nComputing Laplacian eigenvalues...")
    t0=time.time()
    n_eig = min(nn-2, 500)
    evals = eigsh(-L.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
    evals = np.sort(evals)
    omega_k = np.sqrt(np.maximum(evals, 0))
    log(f"Eigenvalues: {n_eig} computed in {time.time()-t0:.1f}s")
    log(f"omega range: {omega_k[omega_k>0].min():.4f} to {omega_k.max():.4f}")

    # Vacuum energy
    E_vac_linear = 0.5 * np.sum(omega_k)
    V = box**3
    E_density = E_vac_linear / V

    # One-loop mass
    omega_nz = omega_k[omega_k > 1e-10]
    m_sq_oneloop = abs(LAM) / (2.0 * nn) * np.sum(1.0 / omega_nz)
    m_oneloop = np.sqrt(m_sq_oneloop) if m_sq_oneloop > 0 else 0

    # Extrapolate to full spectrum (we only computed n_eig of nn eigenvalues)
    E_density_full = E_density * nn / n_eig

    log(f"\nVacuum energy (sample): {E_vac_linear:.2f}")
    log(f"E_density (sample):     {E_density:.4f}")
    log(f"E_density (extrapolated to full spectrum): {E_density_full:.4f}")
    log(f"One-loop mass:          {m_oneloop:.4f}")

    # ── Dark energy prediction ──
    log(f"\n{'='*65}")
    log("DARK ENERGY PREDICTION")
    log(f"{'='*65}")

    E_Planck = 1.956e9  # J
    L_Planck = 1.616e-35  # m
    V_Planck = L_Planck**3  # m^3
    L_Universe = 4.4e26  # m
    scaling = (L_Planck / L_Universe)**2
    rho_observed = 5.96e-10  # J/m^3

    # Convert lattice density to physical
    rho_planck = E_density_full * E_Planck / V_Planck
    rho_predicted = rho_planck * scaling

    log(f"Lattice E_density: {E_density_full:.4f}")
    log(f"In Planck units:   {rho_planck:.4e} J/m³")
    log(f"× (L_p/L_u)²:     {rho_predicted:.4e} J/m³")
    log(f"Observed:          {rho_observed:.4e} J/m³")
    log(f"Ratio (pred/obs):  {rho_predicted/rho_observed:.4f}")
    log(f"Discrepancy:       {abs(rho_predicted-rho_observed)/rho_observed*100:.1f}%")

    # Comparison table
    log(f"\n{'='*65}")
    log("ALL GEOMETRIES COMPARISON")
    log(f"{'='*65}")
    geometries = [
        ("FCC", 12, 7.99),
        ("BCC", 8, E_density_full),
        ("Cubic", 6, 0.102),
        ("Disordered", 7, 0.108),
    ]

    log(f"{'Geometry':>12} {'Coord':>6} {'E_density':>10} {'Predicted':>14} "
        f"{'Observed':>14} {'Ratio':>8}")
    log("-"*72)

    for name, coord, ed in geometries:
        rp = ed * E_Planck / V_Planck * scaling
        ratio = rp / rho_observed
        log(f"{name:>12} {coord:>6} {ed:>10.4f} {rp:>14.4e} "
            f"{rho_observed:>14.4e} {ratio:>8.4f}")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'bcc_vacuum_energy',
            'lattice': 'BCC_N20',
            'n_nodes': nn, 'coordination': 8,
        },
        'dispersion': ok_disp,
        'effective_mass': float(m_eff),
        'vacuum_energy': {
            'n_eigenvalues': int(n_eig),
            'E_density_sample': float(E_density),
            'E_density_full': float(E_density_full),
            'E_vac_linear': float(E_vac_linear),
            'm_oneloop': float(m_oneloop),
        },
        'dark_energy_prediction': {
            'rho_predicted': float(rho_predicted),
            'rho_observed': float(rho_observed),
            'ratio': float(rho_predicted / rho_observed),
        },
        'all_geometries': [
            {'name': n, 'coord': c, 'E_density': e,
             'rho_predicted': float(e * E_Planck / V_Planck * scaling),
             'ratio': float(e * E_Planck / V_Planck * scaling / rho_observed)}
            for n, c, e in geometries
        ],
    }
    with open('results/bcc_vacuum_energy.json', 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nSaved to results/bcc_vacuum_energy.json")


if __name__ == '__main__':
    main()
