#!/usr/bin/env python3
"""
PHYSICS TESTS: Soliton formation, dispersion relation, skyrmion stability.
Tests whether the nonlinear lattice produces genuine particle-like behaviour.
FCC N=20 (32,000 nodes), O(3) vector field.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from multiprocessing import Pool
import json, time, os
from datetime import datetime

# ── Shared config ─────────────────────────────────────────────────────────

DT = 0.005
COUPLING = 1.0
DAMPING = 5e-6
TOTAL_STEPS = 65536
FFT_N = 16384
N_WORKERS = 14
LAM = -6.875
MU = 0.005

_L_d=None;_L_i=None;_L_p=None;_L_s=None;_pos=None;_nn=None;_nbs=None
def _init(Ld,Li,Lp,Ls,pos,nn,nbs_flat,nbs_counts):
    global _L_d,_L_i,_L_p,_L_s,_pos,_nn,_nbs
    _L_d=Ld;_L_i=Li;_L_p=Lp;_L_s=Ls;_pos=pos;_nn=nn
    # Reconstruct neighbour lists from flat array
    _nbs=[]
    idx=0
    for c in nbs_counts:
        _nbs.append(list(nbs_flat[idx:idx+c]))
        idx+=c

def _get_L():
    return csr_matrix((_L_d,_L_i,_L_p),shape=_L_s)

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}",flush=True)


# ── FCC lattice builder ───────────────────────────────────────────────────

def build_fcc(N):
    a=1.0
    basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    origins=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    positions=np.vstack([origins+b for b in basis])
    nn=len(positions); box=N*a
    tree=cKDTree(positions,boxsize=box)
    nd=a/np.sqrt(2)
    anb=tree.query_ball_point(positions,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn):
        L[i,i]=-len(nbs[i])
        for j in nbs[i]: L[i,j]=1.0
    return csr_matrix(L),positions,nn,nbs,box

def build_cubic(N):
    a=1.0
    pos=[]
    for ix in range(N):
        for iy in range(N):
            for iz in range(N): pos.append([float(ix),float(iy),float(iz)])
    pos=np.array(pos); nn=len(pos); box=float(N)
    tree=cKDTree(pos,boxsize=box)
    anb=tree.query_ball_point(pos,a*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(nn)]
    L=lil_matrix((nn,nn),dtype=np.float64)
    for i in range(nn):
        L[i,i]=-len(nbs[i])
        for j in nbs[i]: L[i,j]=1.0
    return csr_matrix(L),pos,nn,nbs,box


# ═══════════════════════════════════════════════════════════════════════════
# TEST 1: SOLITON FORMATION
# ═══════════════════════════════════════════════════════════════════════════

def run_soliton(params):
    """Evolve a Gaussian bump and track whether it holds together."""
    amp = params['amplitude']
    lam = params.get('lam', LAM)
    mu = params.get('mu', MU)
    label = params['label']

    L=_get_L(); pos=_pos; Nn=_nn
    box = np.max(pos[:,0]) + 1.0  # approximate box size
    centre = np.array([box/2, box/2, box/2])
    width = 3.0  # lattice spacings

    # Gaussian bump in x-component, zero in y,z
    dx = pos - centre
    # Handle PBC: wrap distances
    dx = dx - box * np.round(dx / box)
    r = np.sqrt(np.sum(dx**2, axis=1))
    ux = amp * np.exp(-r**2 / (2*width**2))
    uy = np.zeros(Nn)
    uz = np.zeros(Nn)
    ux_p=ux.copy(); uy_p=uy.copy(); uz_p=uz.copy()

    dt2=DT*DT
    # Track radial profile at intervals
    check_steps = list(range(0, TOTAL_STEPS, 1000))
    profiles = []  # list of (step, [(r_bin, rms_amp), ...])
    r_bins = np.linspace(0, box/2, 30)

    t0=time.time()
    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux); lap_y=L.dot(uy); lap_z=L.dot(uz)
        u4=u_sq*u_sq; nl=lam*u_sq+mu*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz; ux=ux_n;uy=uy_n;uz=uz_n

        if step in check_steps:
            mx=max(np.max(np.abs(ux)),np.max(np.abs(uy)),np.max(np.abs(uz)))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'amplitude':amp,
                        'step':step,'time_seconds':round(time.time()-t0,1)}

            # Compute radial profile from current centre-of-mass
            field_mag = np.sqrt(ux**2+uy**2+uz**2)
            # Centre of mass of field energy
            total_e = np.sum(field_mag**2)
            if total_e > 1e-15:
                com = np.sum(pos * (field_mag**2)[:,np.newaxis], axis=0) / total_e
            else:
                com = centre
            dx_com = pos - com
            dx_com = dx_com - box*np.round(dx_com/box)
            r_com = np.sqrt(np.sum(dx_com**2, axis=1))

            # Bin by distance
            profile = []
            for bi in range(len(r_bins)-1):
                mask = (r_com >= r_bins[bi]) & (r_com < r_bins[bi+1])
                if np.sum(mask) > 0:
                    rms = float(np.sqrt(np.mean(field_mag[mask]**2)))
                else:
                    rms = 0.0
                profile.append((float((r_bins[bi]+r_bins[bi+1])/2), rms))

            if step % 10000 == 0:  # save sparse set of profiles
                profiles.append({'step':step, 'profile':profile,
                                 'max_amp':float(np.max(field_mag)),
                                 'com':com.tolist()})

    elapsed=time.time()-t0

    # Analyse: did soliton survive?
    # Compare initial peak amplitude to final
    initial_peak = amp
    final_field = np.sqrt(ux**2+uy**2+uz**2)
    final_peak = float(np.max(final_field))
    survival_ratio = final_peak / initial_peak if initial_peak > 0 else 0

    # Estimate final width: half-max radius
    half_max = final_peak / 2
    above_half = final_field > half_max
    if np.sum(above_half) > 0:
        dx_f = pos - com
        dx_f = dx_f - box*np.round(dx_f/box)
        r_f = np.sqrt(np.sum(dx_f**2, axis=1))
        final_width = float(np.max(r_f[above_half]))
    else:
        final_width = box/2  # dispersed

    is_soliton = survival_ratio > 0.3 and final_width < width * 3

    return {
        'status':'ok', 'label':label, 'amplitude':amp,
        'lam':lam, 'mu':mu,
        'time_seconds':round(elapsed,1),
        'initial_peak':float(initial_peak),
        'final_peak':float(final_peak),
        'survival_ratio':float(survival_ratio),
        'initial_width':float(width),
        'final_width':float(final_width),
        'is_soliton':bool(is_soliton),
        'profiles':profiles[:7],  # first 7 snapshots
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST 2: DISPERSION RELATION
# ═══════════════════════════════════════════════════════════════════════════

def run_dispersion(params):
    """Initialise plane wave with wavenumber k, measure frequency."""
    k = params['k']
    lam = params.get('lam', LAM)
    mu = params.get('mu', MU)
    label = params['label']
    amp = 0.3  # moderate amplitude

    L=_get_L(); pos=_pos; Nn=_nn

    # Plane wave along x: u_x = A*sin(k*x)
    ux = amp * np.sin(k * pos[:, 0])
    uy = np.zeros(Nn)
    uz = np.zeros(Nn)
    ux_p=ux.copy(); uy_p=uy.copy(); uz_p=uz.copy()

    # Record single node near centre
    centre_idx = Nn // 2
    transient = TOTAL_STEPS - FFT_N
    ts = np.zeros(FFT_N)
    rec = 0; dt2=DT*DT; t0=time.time()

    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux); lap_y=L.dot(uy); lap_z=L.dot(uz)
        u4=u_sq*u_sq; nl=lam*u_sq+mu*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz; ux=ux_n;uy=uy_n;uz=uz_n

        if step >= transient:
            ts[rec] = ux[centre_idx]
            rec += 1

        if step > 0 and step % 10000 == 0:
            mx=np.max(np.abs(ux))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'k':k,'step':step}

    elapsed=time.time()-t0

    # FFT to find dominant frequency
    window = np.hanning(FFT_N)
    spec = np.abs(np.fft.rfft(ts * window)) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)

    # Find strongest peak
    peak_idx = np.argmax(spec[1:]) + 1
    omega = float(freqs[peak_idx])
    peak_amp = float(spec[peak_idx])

    return {
        'status':'ok', 'label':label, 'k':float(k),
        'lam':lam, 'mu':mu,
        'omega':omega, 'peak_amp':peak_amp,
        'time_seconds':round(elapsed,1),
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST 3: SKYRMION (TOPOLOGICAL EXCITATION)
# ═══════════════════════════════════════════════════════════════════════════

def run_skyrmion(params):
    """Initialise hedgehog config, track topological charge."""
    label = params['label']
    lattice_type = params.get('lattice_type', 'fcc')

    L=_get_L(); pos=_pos; Nn=_nn
    box = np.max(pos[:,0]) + 1.0

    centre = np.array([box/2, box/2, box/2])
    core_radius = 3.0

    # Hedgehog: u(x) = f(r) * x_hat
    dx = pos - centre
    dx = dx - box*np.round(dx/box)
    r = np.sqrt(np.sum(dx**2, axis=1)) + 1e-10

    # Profile: f(r) = exp(-r/core_radius)
    f_r = np.exp(-r / core_radius)
    x_hat = dx / r[:, np.newaxis]

    ux = f_r * x_hat[:, 0]
    uy = f_r * x_hat[:, 1]
    uz = f_r * x_hat[:, 2]
    ux_p=ux.copy(); uy_p=uy.copy(); uz_p=uz.copy()

    dt2=DT*DT
    # Track topological charge at intervals
    charge_history = []
    t0=time.time()

    for step in range(TOTAL_STEPS):
        u_sq=ux*ux+uy*uy+uz*uz
        lap_x=L.dot(ux); lap_y=L.dot(uy); lap_z=L.dot(uz)
        u4=u_sq*u_sq; nl=LAM*u_sq+MU*u4
        ux_n=2*ux-ux_p+dt2*(COUPLING*lap_x+nl*ux)-DAMPING*(ux-ux_p)
        uy_n=2*uy-uy_p+dt2*(COUPLING*lap_y+nl*uy)-DAMPING*(uy-uy_p)
        uz_n=2*uz-uz_p+dt2*(COUPLING*lap_z+nl*uz)-DAMPING*(uz-uz_p)
        ux_p=ux;uy_p=uy;uz_p=uz; ux=ux_n;uy=uy_n;uz=uz_n

        if step % 5000 == 0:
            mx=max(np.max(np.abs(ux)),np.max(np.abs(uy)),np.max(np.abs(uz)))
            if np.isnan(mx) or mx>1e6:
                return {'status':'unstable','label':label,'step':step,
                        'charge_history':charge_history}

            # Compute approximate topological charge on a 2D slice (z=centre)
            # Q = (1/4pi) integral u . (du/dx x du/dy)
            Q = _compute_topo_charge(ux, uy, uz, pos, box, centre[2])
            field_mag = np.sqrt(ux**2+uy**2+uz**2)
            peak = float(np.max(field_mag))
            charge_history.append({
                'step':step, 'Q':float(Q), 'peak_amp':peak
            })

    elapsed=time.time()-t0
    initial_Q = charge_history[0]['Q'] if charge_history else 0
    final_Q = charge_history[-1]['Q'] if charge_history else 0
    initial_peak = charge_history[0]['peak_amp'] if charge_history else 0
    final_peak = charge_history[-1]['peak_amp'] if charge_history else 0

    # Skyrmion survives if |Q| stays close to initial and peak doesn't vanish
    Q_stable = abs(final_Q) > 0.5 * abs(initial_Q) if abs(initial_Q) > 0.1 else False
    peak_survives = final_peak > 0.2 * initial_peak if initial_peak > 0 else False

    return {
        'status':'ok', 'label':label, 'lattice_type':lattice_type,
        'time_seconds':round(elapsed,1),
        'initial_Q':float(initial_Q), 'final_Q':float(final_Q),
        'initial_peak':float(initial_peak), 'final_peak':float(final_peak),
        'Q_stable':bool(Q_stable), 'peak_survives':bool(peak_survives),
        'is_skyrmion':bool(Q_stable and peak_survives),
        'charge_history':charge_history,
    }


def _compute_topo_charge(ux, uy, uz, pos, box, z_slice):
    """Approximate topological charge on a 2D slice near z_slice."""
    # Select nodes near the z-slice
    dz = np.abs(pos[:, 2] - z_slice)
    dz = np.minimum(dz, box - dz)  # PBC
    mask = dz < 0.6  # within ~1 lattice spacing of slice

    if np.sum(mask) < 9:
        return 0.0

    idx = np.where(mask)[0]
    x2d = pos[idx, 0]
    y2d = pos[idx, 1]

    # Normalise field to unit vectors
    mag = np.sqrt(ux[idx]**2 + uy[idx]**2 + uz[idx]**2) + 1e-30
    nx = ux[idx]/mag; ny = uy[idx]/mag; nz = uz[idx]/mag

    # Finite difference derivatives (nearest-neighbour on slice)
    # Use simple forward differences with PBC
    dx_step = np.median(np.diff(np.unique(np.round(x2d, 2))))
    if dx_step < 0.01: dx_step = 1.0

    Q = 0.0
    # Sum over triangles formed by nearby triplets
    # Simplified: use lattice Pontryagin density
    for ii in range(len(idx)):
        n_vec = np.array([nx[ii], ny[ii], nz[ii]])
        # Find two neighbours in +x and +y directions
        for jj in range(len(idx)):
            if jj == ii: continue
            dx_ij = x2d[jj] - x2d[ii]
            dy_ij = y2d[jj] - y2d[ii]
            dx_ij -= box * round(dx_ij/box)
            dy_ij -= box * round(dy_ij/box)
            if abs(dx_ij - dx_step) < 0.3 and abs(dy_ij) < 0.3:
                # +x neighbour
                for kk in range(len(idx)):
                    if kk == ii or kk == jj: continue
                    dx_ik = x2d[kk]-x2d[ii]; dy_ik = y2d[kk]-y2d[ii]
                    dx_ik -= box*round(dx_ik/box); dy_ik -= box*round(dy_ik/box)
                    if abs(dx_ik) < 0.3 and abs(dy_ik-dx_step) < 0.3:
                        # +y neighbour
                        n1 = np.array([nx[ii],ny[ii],nz[ii]])
                        n2 = np.array([nx[jj],ny[jj],nz[jj]])
                        n3 = np.array([nx[kk],ny[kk],nz[kk]])
                        # Solid angle of triangle
                        Q += np.dot(n1, np.cross(n2-n1, n3-n1))
                        break
                break

    Q /= (4*np.pi)
    return Q


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log("="*65)
    log("PHYSICS TESTS: Soliton, Dispersion, Skyrmion")
    log("="*65)
    log("FCC N=20 (32,000 nodes), O(3) vector field")
    log(f"lam={LAM}, mu={MU}, damping={DAMPING}")
    log("")

    # Build FCC lattice
    log("Building FCC N=20...")
    t0=time.time()
    L_fcc, pos_fcc, nn_fcc, nbs_fcc, box_fcc = build_fcc(20)
    log(f"FCC: {nn_fcc} nodes, nnz={L_fcc.nnz}, {time.time()-t0:.1f}s")

    # Flatten neighbour lists for pickling
    nbs_flat = np.array([j for nb in nbs_fcc for j in nb], dtype=np.int32)
    nbs_counts = np.array([len(nb) for nb in nbs_fcc], dtype=np.int32)

    os.makedirs('results', exist_ok=True)

    # ═══════════════════════════════════════════════════════════════════
    # TEST 1: SOLITON
    # ═══════════════════════════════════════════════════════════════════
    log("\n" + "="*65)
    log("TEST 1: SOLITON FORMATION")
    log("="*65)

    amplitudes = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]
    soliton_items = [{'amplitude':a, 'label':f'soliton_A={a}',
                      'lam':LAM, 'mu':MU} for a in amplitudes]
    # Add linear control
    soliton_items.append({'amplitude':1.0, 'label':'soliton_LINEAR_A=1.0',
                          'lam':0.0, 'mu':0.0})

    log(f"Testing {len(soliton_items)} amplitudes (including linear control)...")

    pool1 = Pool(N_WORKERS, initializer=_init,
                 initargs=(L_fcc.data.copy(), L_fcc.indices.copy(), L_fcc.indptr.copy(),
                           L_fcc.shape, pos_fcc.copy(), nn_fcc, nbs_flat, nbs_counts))

    soliton_results = []
    for r in pool1.imap_unordered(run_soliton, soliton_items):
        if r['status']=='ok':
            sol = "SOLITON" if r['is_soliton'] else "DISPERSED"
            log(f"  {r['label']}: {sol}, survival={r['survival_ratio']:.2f}, "
                f"width {r['initial_width']:.1f}->{r['final_width']:.1f}, "
                f"{r['time_seconds']:.0f}s")
        else:
            log(f"  {r['label']}: UNSTABLE step {r.get('step')}")
        soliton_results.append(r)
    pool1.close(); pool1.join()

    # ═══════════════════════════════════════════════════════════════════
    # TEST 2: DISPERSION RELATION
    # ═══════════════════════════════════════════════════════════════════
    log("\n" + "="*65)
    log("TEST 2: DISPERSION RELATION")
    log("="*65)

    # Wavenumbers spanning Brillouin zone: k = 2*pi*n/L, n=1..20
    L_box = 20.0  # FCC N=20
    k_values = [2*np.pi*n/L_box for n in range(1, 21)]

    disp_items = []
    for k in k_values:
        disp_items.append({'k':k, 'label':f'disp_NL_k={k:.3f}', 'lam':LAM, 'mu':MU})
        disp_items.append({'k':k, 'label':f'disp_LIN_k={k:.3f}', 'lam':0.0, 'mu':0.0})

    log(f"Testing {len(disp_items)} (k, dynamics) combinations...")

    pool2 = Pool(N_WORKERS, initializer=_init,
                 initargs=(L_fcc.data.copy(), L_fcc.indices.copy(), L_fcc.indptr.copy(),
                           L_fcc.shape, pos_fcc.copy(), nn_fcc, nbs_flat, nbs_counts))

    disp_results = []
    for r in pool2.imap_unordered(run_dispersion, disp_items):
        if r['status']=='ok':
            log(f"  {r['label']}: omega={r['omega']:.4f}")
        else:
            log(f"  {r['label']}: UNSTABLE")
        disp_results.append(r)
    pool2.close(); pool2.join()

    # Analyse dispersion
    linear_disp = sorted([(r['k'], r['omega']) for r in disp_results
                          if r['status']=='ok' and 'LIN' in r['label']])
    nonlinear_disp = sorted([(r['k'], r['omega']) for r in disp_results
                             if r['status']=='ok' and 'NL' in r['label']])

    log("\nDispersion comparison:")
    log(f"  {'k':>8} {'omega_lin':>10} {'omega_NL':>10} {'shift':>10}")
    for (kl,ol),(kn,on) in zip(linear_disp, nonlinear_disp):
        shift = on - ol if ol > 0 else 0
        log(f"  {kl:>8.3f} {ol:>10.4f} {on:>10.4f} {shift:>+10.4f}")

    # Fit effective mass: omega^2 = k^2 + m^2 for small k
    if len(nonlinear_disp) >= 3:
        k_arr = np.array([d[0] for d in nonlinear_disp[:10]])
        w_arr = np.array([d[1] for d in nonlinear_disp[:10]])
        # omega^2 = c^2*k^2 + m^2 => fit m^2 as intercept
        if len(k_arr) >= 2:
            from numpy.polynomial import polynomial as P
            coeffs = P.polyfit(k_arr**2, w_arr**2, 1)
            m_sq = coeffs[0]  # intercept
            c_sq = coeffs[1]  # slope
            m_eff = np.sqrt(abs(m_sq))
            log(f"\nRelativistic fit: omega^2 = {c_sq:.4f}*k^2 + {m_sq:.6f}")
            log(f"Effective mass: m = {m_eff:.4f}")
        else:
            m_eff = 0; m_sq = 0; c_sq = 0
    else:
        m_eff = 0; m_sq = 0; c_sq = 0

    # ═══════════════════════════════════════════════════════════════════
    # TEST 3: SKYRMION
    # ═══════════════════════════════════════════════════════════════════
    log("\n" + "="*65)
    log("TEST 3: SKYRMION (TOPOLOGICAL EXCITATION)")
    log("="*65)

    sky_items = [{'label':'skyrmion_FCC', 'lattice_type':'fcc'}]

    pool3 = Pool(1, initializer=_init,
                 initargs=(L_fcc.data.copy(), L_fcc.indices.copy(), L_fcc.indptr.copy(),
                           L_fcc.shape, pos_fcc.copy(), nn_fcc, nbs_flat, nbs_counts))

    skyrmion_results = []
    for r in pool3.imap_unordered(run_skyrmion, sky_items):
        if r['status']=='ok':
            log(f"  {r['label']}: Q_init={r['initial_Q']:.4f}, Q_final={r['final_Q']:.4f}, "
                f"peak {r['initial_peak']:.3f}->{r['final_peak']:.3f}, "
                f"{'SKYRMION' if r['is_skyrmion'] else 'DECAYED'}")
            for ch in r['charge_history']:
                log(f"    step={ch['step']:>6}: Q={ch['Q']:.4f}, peak={ch['peak_amp']:.4f}")
        else:
            log(f"  {r['label']}: UNSTABLE step {r.get('step')}")
        skyrmion_results.append(r)
    pool3.close(); pool3.join()

    # Also run on cubic for comparison
    log("\nBuilding cubic N=20 for skyrmion comparison...")
    L_cub, pos_cub, nn_cub, nbs_cub, box_cub = build_cubic(20)
    nbs_flat_c = np.array([j for nb in nbs_cub for j in nb], dtype=np.int32)
    nbs_counts_c = np.array([len(nb) for nb in nbs_cub], dtype=np.int32)

    pool4 = Pool(1, initializer=_init,
                 initargs=(L_cub.data.copy(), L_cub.indices.copy(), L_cub.indptr.copy(),
                           L_cub.shape, pos_cub.copy(), nn_cub, nbs_flat_c, nbs_counts_c))

    for r in pool4.imap_unordered(run_skyrmion,
                                  [{'label':'skyrmion_CUBIC','lattice_type':'cubic'}]):
        if r['status']=='ok':
            log(f"  {r['label']}: Q_init={r['initial_Q']:.4f}, Q_final={r['final_Q']:.4f}, "
                f"peak {r['initial_peak']:.3f}->{r['final_peak']:.3f}, "
                f"{'SKYRMION' if r['is_skyrmion'] else 'DECAYED'}")
        else:
            log(f"  {r['label']}: UNSTABLE")
        skyrmion_results.append(r)
    pool4.close(); pool4.join()

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    log("\n" + "="*65)
    log("SUMMARY")
    log("="*65)

    # Soliton summary
    ok_sol = [r for r in soliton_results if r['status']=='ok' and r.get('lam')!=0]
    n_soliton = sum(1 for r in ok_sol if r['is_soliton'])
    lin_sol = [r for r in soliton_results if r['status']=='ok' and r.get('lam')==0]
    log(f"\nSOLITON: {n_soliton}/{len(ok_sol)} nonlinear amplitudes form solitons")
    if lin_sol:
        log(f"  Linear control: {'SOLITON' if lin_sol[0]['is_soliton'] else 'DISPERSED'} "
            f"(survival={lin_sol[0]['survival_ratio']:.2f})")

    # Dispersion summary
    log(f"\nDISPERSION: effective mass m = {m_eff:.4f}")
    if m_eff > 0.01:
        log(f"  Nonlinear field has MASSIVE dispersion (m > 0)")
        log(f"  This is a genuine physics result: nonlinearity generates mass gap")
    else:
        log(f"  No significant mass gap detected")

    # Skyrmion summary
    fcc_sky = [r for r in skyrmion_results if r.get('lattice_type')=='fcc' and r['status']=='ok']
    cub_sky = [r for r in skyrmion_results if r.get('lattice_type')=='cubic' and r['status']=='ok']
    log(f"\nSKYRMION:")
    if fcc_sky:
        log(f"  FCC: {'STABLE' if fcc_sky[0]['is_skyrmion'] else 'DECAYED'}, "
            f"Q: {fcc_sky[0]['initial_Q']:.3f} -> {fcc_sky[0]['final_Q']:.3f}")
    if cub_sky:
        log(f"  Cubic: {'STABLE' if cub_sky[0]['is_skyrmion'] else 'DECAYED'}, "
            f"Q: {cub_sky[0]['initial_Q']:.3f} -> {cub_sky[0]['final_Q']:.3f}")

    # Save all results
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'lattice': 'FCC_N20',
            'n_nodes': nn_fcc,
            'field': 'O3_vector',
            'lam': LAM, 'mu': MU, 'damping': DAMPING,
        },
        'soliton': {
            'results': [{k:v for k,v in r.items() if k!='profiles'}
                        for r in soliton_results],
            'n_soliton': n_soliton,
            'n_tested': len(ok_sol),
        },
        'dispersion': {
            'linear': linear_disp,
            'nonlinear': nonlinear_disp,
            'effective_mass': float(m_eff),
            'm_squared': float(m_sq),
            'c_squared': float(c_sq),
        },
        'skyrmion': {
            'results': [{k:v for k,v in r.items() if k!='charge_history'}
                        for r in skyrmion_results],
        },
    }

    for test_name, filename in [('soliton','soliton_test.json'),
                                ('dispersion','dispersion_test.json'),
                                ('skyrmion','skyrmion_test.json')]:
        with open(f'results/{filename}', 'w') as f:
            json.dump({k:v for k,v in output.items()
                      if k in ['metadata', test_name]}, f, indent=2)

    # Combined
    with open('results/physics_tests_combined.json', 'w') as f:
        json.dump(output, f, indent=2)

    log(f"\nResults saved to results/soliton_test.json, dispersion_test.json, "
        f"skyrmion_test.json")
    log("Physics tests complete.")


if __name__ == '__main__':
    main()
