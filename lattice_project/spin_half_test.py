#!/usr/bin/env python3
"""
Spin-1/2 Test
==============
Tests whether O(2) field on FCC lattice shows spin-1/2 behaviour
(2:1 return period from geometric coupling at 60 degree angles).

Experiments A-D measure the return period ratio T_return / T_primary.
Spin-1/2 prediction: ratio = 2.0
Spin-0/1 prediction: ratio = 1.0
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

N_CELLS = 15
DT = 0.005
C_SQ = 1.0
DAMPING = 5e-6
LAM = -8.005
MU = 0.005 * LAM / (-6.875)
AMP_PRIMARY = 0.3
AMP_PERTURB = 0.03
TOTAL_STEPS = 100000
REC_EVERY = 10
N_SAMPLE = 10
RESULTS_DIR = os.path.join("lattice_project", "results")


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_fcc_lattice(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    positions = np.vstack([origins + b for b in basis])
    Nn = len(positions)
    box = N * a
    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)
    neighbours = []
    for i in range(Nn):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)
    return positions, neighbours, Nn


def build_laplacian(neighbours, Nn):
    L = lil_matrix((Nn, Nn), dtype=float)
    for i in range(Nn):
        n = len(neighbours[i])
        L[i, i] = -n
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


def measure_freq(ts, eff_dt):
    """Dominant frequency (cycles/time) from recorded time series."""
    N = len(ts)
    window = np.hanning(N)
    spec = np.abs(np.fft.rfft(ts * window)) / N
    freqs = np.fft.rfftfreq(N, d=eff_dt)
    idx = np.argmax(spec[1:]) + 1
    if spec[idx] < 1e-20:
        return float('nan')
    if 1 < idx < len(spec) - 1:
        a = np.log(max(spec[idx-1], 1e-30))
        b = np.log(spec[idx])
        c = np.log(max(spec[idx+1], 1e-30))
        d = a - 2*b + c
        p = 0.5*(a-c)/d if abs(d) > 1e-30 else 0.0
        f_peak = freqs[idx] + p*(freqs[1]-freqs[0])
    else:
        f_peak = freqs[idx]
    return float(f_peak)


def autocorr_peaks(C, eff_dt, min_sep=20):
    """Find peaks of autocorrelation and first recurrence AFTER initial dip."""
    n = len(C)
    # Find where C first drops below 0.5 (end of initial region)
    first_dip = 0
    for i in range(1, n):
        if C[i] < 0.5:
            first_dip = i; break
    # Find peaks after the dip
    peaks = []
    for i in range(max(first_dip, 2), n-1):
        if C[i] > C[i-1] and C[i] > C[i+1] and C[i] > 0.3:
            if not peaks or (i - peaks[-1][0]) > min_sep:
                peaks.append((i, float(C[i])))
    # First recurrence: C > threshold AFTER having dropped below 0.5
    t_99 = None; t_999 = None
    for i in range(first_dip, n):
        if t_99 is None and C[i] > 0.99:
            t_99 = i * eff_dt
        if t_999 is None and C[i] > 0.999:
            t_999 = i * eff_dt
    return peaks, t_99, t_999


def run_o2(L, Nn, sample_idx, psi1_init, psi2_init, label):
    """Run O(2) simulation, measure frequencies and return periods."""
    log(f"  {label}")
    dt2 = DT*DT; n_rec = TOTAL_STEPS // REC_EVERY; M = len(sample_idx)
    eff_dt = DT * REC_EVERY

    p1 = psi1_init.copy(); p2 = psi2_init.copy()
    p1p = p1.copy(); p2p = p2.copy()
    ts = np.zeros((2, M, n_rec)); rec = 0

    t0 = time.time()
    for step in range(TOTAL_STEPS):
        u_sq = p1*p1 + p2*p2
        nl = LAM*u_sq + MU*(u_sq*u_sq)
        p1n = 2*p1 - p1p + dt2*(C_SQ*L.dot(p1) + nl*p1) - DAMPING*(p1 - p1p)
        p2n = 2*p2 - p2p + dt2*(C_SQ*L.dot(p2) + nl*p2) - DAMPING*(p2 - p2p)
        p1p, p1 = p1, p1n; p2p, p2 = p2, p2n
        if step % REC_EVERY == 0:
            ts[0,:,rec] = p1[sample_idx]; ts[1,:,rec] = p2[sample_idx]
            rec += 1
        if step > 0 and step % 20000 == 0:
            mx = max(np.max(np.abs(p1)), np.max(np.abs(p2)))
            if np.isnan(mx) or mx > 1e6:
                log(f"    UNSTABLE at step {step}")
                return {'label': label, 'status': 'unstable'}

    elapsed = time.time() - t0
    log(f"    {elapsed:.1f}s ({TOTAL_STEPS/elapsed:.0f} steps/s)")

    # Frequencies: median over sample nodes
    f1s = [measure_freq(ts[0, m, :], eff_dt) for m in range(M)]
    f2s = [measure_freq(ts[1, m, :], eff_dt) for m in range(M)]
    f1v = [f for f in f1s if not np.isnan(f) and f > 0]
    f2v = [f for f in f2s if not np.isnan(f) and f > 0]
    f1 = float(np.median(f1v)) if f1v else float('nan')
    f2 = float(np.median(f2v)) if f2v else float('nan')
    T_pri = 1.0/f1 if f1 > 0 and not np.isnan(f1) else float('nan')
    f_ratio = f2/f1 if (f1 > 0 and f2 > 0 and not np.isnan(f1) and not np.isnan(f2)) else float('nan')

    # Autocorrelation: equally-weighted (normalize each component separately)
    s0_1 = ts[0,:,0]; s0_2 = ts[1,:,0]
    n1 = np.sum(s0_1**2); n2 = np.sum(s0_2**2)

    C_eq = np.zeros(n_rec)    # equal weight
    C_amp = np.zeros(n_rec)   # amplitude weight
    n_tot = n1 + n2
    for t in range(n_rec):
        c1 = np.sum(s0_1 * ts[0,:,t]) / n1 if n1 > 1e-20 else 1.0
        c2 = np.sum(s0_2 * ts[1,:,t]) / n2 if n2 > 1e-20 else 1.0
        C_eq[t] = 0.5*(c1 + c2)
        C_amp[t] = (np.sum(s0_1*ts[0,:,t]) + np.sum(s0_2*ts[1,:,t])) / n_tot if n_tot > 1e-20 else 1.0

    # Find peaks and recurrences
    peaks_eq, t99_eq, t999_eq = autocorr_peaks(C_eq, eff_dt)
    peaks_amp, t99_amp, t999_amp = autocorr_peaks(C_amp, eff_dt)

    ratio_eq = t99_eq / T_pri if (t99_eq and not np.isnan(T_pri) and T_pri > 0) else float('nan')
    ratio_amp = t99_amp / T_pri if (t99_amp and not np.isnan(T_pri) and T_pri > 0) else float('nan')

    # First two peaks of equal-weight autocorrelation
    peak1_t = peaks_eq[0][0]*eff_dt if len(peaks_eq) > 0 else float('nan')
    peak1_h = peaks_eq[0][1] if len(peaks_eq) > 0 else float('nan')
    peak2_t = peaks_eq[1][0]*eff_dt if len(peaks_eq) > 1 else float('nan')
    peak2_h = peaks_eq[1][1] if len(peaks_eq) > 1 else float('nan')

    log(f"    f1={f1:.6f}, f2={f2:.6f}, f2/f1={f_ratio:.4f}")
    log(f"    T_primary={T_pri:.2f}")
    log(f"    C_eq peak1: t={peak1_t:.2f}, h={peak1_h:.4f}")
    log(f"    C_eq peak2: t={peak2_t:.2f}, h={peak2_h:.4f}")
    log(f"    T_return(eq>0.99)={t99_eq}, ratio={ratio_eq:.4f}" if t99_eq else f"    T_return(eq>0.99)=NEVER")
    log(f"    T_return(amp>0.99)={t99_amp}, ratio={ratio_amp:.4f}" if t99_amp else f"    T_return(amp>0.99)=NEVER")

    return {
        'label': label, 'status': 'ok',
        'f_psi1': f1, 'f_psi2': f2, 'freq_ratio': f_ratio,
        'T_primary': T_pri,
        'C_eq_peak1': {'t': peak1_t, 'height': peak1_h},
        'C_eq_peak2': {'t': peak2_t, 'height': peak2_h},
        'T_return_eq_99': t99_eq, 'ratio_eq': ratio_eq,
        'T_return_amp_99': t99_amp, 'ratio_amp': ratio_amp,
        'n_peaks_eq': len(peaks_eq),
        'elapsed_s': round(elapsed, 1),
    }


def run_o1(L, Nn, sample_idx, psi_init, label):
    """Run O(1) scalar simulation (control)."""
    log(f"  {label}")
    dt2 = DT*DT; n_rec = TOTAL_STEPS // REC_EVERY; M = len(sample_idx)
    eff_dt = DT * REC_EVERY

    p = psi_init.copy(); pp = p.copy()
    ts = np.zeros((M, n_rec)); rec = 0

    t0 = time.time()
    for step in range(TOTAL_STEPS):
        p_sq = p*p
        nl = LAM*p_sq + MU*(p_sq*p_sq)
        pn = 2*p - pp + dt2*(C_SQ*L.dot(p) + nl*p) - DAMPING*(p - pp)
        pp, p = p, pn
        if step % REC_EVERY == 0:
            ts[:,rec] = p[sample_idx]; rec += 1
        if step > 0 and step % 20000 == 0:
            if np.isnan(np.max(np.abs(p))) or np.max(np.abs(p)) > 1e6:
                log(f"    UNSTABLE"); return {'label': label, 'status': 'unstable'}

    elapsed = time.time() - t0
    log(f"    {elapsed:.1f}s")

    fs = [measure_freq(ts[m,:], eff_dt) for m in range(M)]
    fv = [f for f in fs if not np.isnan(f) and f > 0]
    f = float(np.median(fv)) if fv else float('nan')
    T_pri = 1.0/f if f > 0 and not np.isnan(f) else float('nan')

    s0 = ts[:,0]; norm = np.sum(s0**2)
    C = np.zeros(n_rec)
    if norm > 1e-20:
        for t in range(n_rec):
            C[t] = np.sum(s0 * ts[:,t]) / norm

    peaks, t99, _ = autocorr_peaks(C, eff_dt)
    ratio = t99 / T_pri if (t99 and not np.isnan(T_pri) and T_pri > 0) else float('nan')

    log(f"    f={f:.6f}, T_pri={T_pri:.2f}, T_return={t99}, ratio={ratio:.4f}" if t99
        else f"    f={f:.6f}, T_pri={T_pri:.2f}, T_return=NEVER")

    return {
        'label': label, 'status': 'ok',
        'f': f, 'T_primary': T_pri,
        'T_return_99': t99, 'return_ratio': ratio,
        'elapsed_s': round(elapsed, 1),
    }


def clean_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    log("=" * 70)
    log("SPIN-1/2 TEST")
    log("=" * 70)
    log(f"FCC N={N_CELLS} ({4*N_CELLS**3} nodes), lam={LAM}, mu={MU:.6f}")
    log(f"O(2) field, {TOTAL_STEPS} steps, record every {REC_EVERY}")
    log(f"Primary amp={AMP_PRIMARY}, perturbation amp={AMP_PERTURB}")
    log("")

    log("Building FCC lattice...")
    t0 = time.time()
    pos, nbs, Nn = build_fcc_lattice(N_CELLS)
    L = build_laplacian(nbs, Nn)
    log(f"  {Nn} nodes, nnz={L.nnz}, {time.time()-t0:.1f}s")

    rng = np.random.default_rng(42)
    interior = [i for i in range(Nn) if len(nbs[i]) == 12]
    si = np.array(rng.choice(interior, size=N_SAMPLE, replace=False))
    box = float(N_CELLS)
    k0 = 2*np.pi / box   # base wavenumber (one wavelength in box)

    results = {}

    # ── EXPERIMENT A: [100] + [010] ──────────────────────────────────
    log(f"\n{'='*70}")
    log("EXP A: primary [100] + perturbation [010] (90 deg)")
    log(f"{'='*70}")
    psi1 = AMP_PRIMARY * np.sin(k0 * pos[:,0])
    psi2 = AMP_PERTURB * np.sin(k0 * pos[:,1])
    results['A'] = run_o2(L, Nn, si, psi1, psi2, "[100]+[010] 90deg")

    # ── EXPERIMENT B: [110] + [-110] ─────────────────────────────────
    log(f"\n{'='*70}")
    log("EXP B: primary [110] + perturbation [-110] (nn direction)")
    log(f"{'='*70}")
    proj_110 = (pos[:,0] + pos[:,1]) / np.sqrt(2)
    proj_m110 = (-pos[:,0] + pos[:,1]) / np.sqrt(2)
    psi1 = AMP_PRIMARY * np.sin(k0 * proj_110)
    psi2 = AMP_PERTURB * np.sin(k0 * proj_m110)
    results['B'] = run_o2(L, Nn, si, psi1, psi2, "[110]+[-110] nn-dir")

    # ── EXPERIMENT C: Scalar control ─────────────────────────────────
    log(f"\n{'='*70}")
    log("EXP C: Scalar O(1) control along [100]")
    log(f"{'='*70}")
    psi = AMP_PRIMARY * np.sin(k0 * pos[:,0])
    results['C'] = run_o1(L, Nn, si, psi, "Scalar [100]")

    # ── EXPERIMENT D: Vary perturbation direction ────────────────────
    log(f"\n{'='*70}")
    log("EXP D: Primary [100], vary perturbation direction")
    log(f"{'='*70}")
    psi1_base = AMP_PRIMARY * np.sin(k0 * pos[:,0])

    dirs = [
        ("[010]",   pos[:,1],                                 90.0),
        ("[011]",   (pos[:,1]+pos[:,2])/np.sqrt(2),           90.0),
        ("[001]",   pos[:,2],                                 90.0),
        ("[110]",   (pos[:,0]+pos[:,1])/np.sqrt(2),           45.0),
    ]
    results['D'] = {}
    for dname, proj, angle in dirs:
        psi2 = AMP_PERTURB * np.sin(k0 * proj)
        results['D'][dname] = run_o2(L, Nn, si, psi1_base.copy(), psi2,
                                     f"[100]+{dname} {angle:.0f}deg")

    # ── SUMMARY ──────────────────────────────────────────────────────
    log(f"\n{'='*70}")
    log("SUMMARY TABLE")
    log(f"{'='*70}")

    header = (f"  {'Experiment':<30s} {'f1':>8s} {'f2':>8s} {'f2/f1':>7s} "
              f"{'Pk1_h':>7s} {'Pk1_t':>7s} {'Ratio':>7s} {'Spin':>6s}")
    log(header)
    log(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*6}")

    rows = []

    def fmt(v, w=8, d=4):
        return f'{v:.{d}f}'.rjust(w) if (isinstance(v, float) and not math.isnan(v)) else '--'.rjust(w)

    for key in ['A', 'B']:
        r = results[key]
        if r.get('status') != 'ok': continue
        ratio = r.get('ratio_eq', float('nan'))
        spin = '1/2' if isinstance(ratio, float) and not math.isnan(ratio) and abs(ratio-2)<0.3 else (
               '0/1' if isinstance(ratio, float) and not math.isnan(ratio) and abs(ratio-1)<0.3 else '?')
        pk1h = r.get('C_eq_peak1',{}).get('height', float('nan'))
        pk1t = r.get('C_eq_peak1',{}).get('t', float('nan'))
        rows.append((r['label'], r['f_psi1'], r['f_psi2'], r['freq_ratio'],
                      pk1h, pk1t, ratio, spin))

    r = results['C']
    if r.get('status') == 'ok':
        ratio = r.get('return_ratio', float('nan'))
        spin = '0' if isinstance(ratio, float) and not math.isnan(ratio) and abs(ratio-1)<0.3 else '?'
        rows.append((r['label'], r['f'], float('nan'), float('nan'),
                      float('nan'), float('nan'), ratio, spin))

    for dname in ['[010]','[011]','[001]','[110]']:
        if dname in results.get('D', {}):
            r = results['D'][dname]
            if r.get('status') != 'ok': continue
            ratio = r.get('ratio_eq', float('nan'))
            spin = '1/2' if isinstance(ratio,float) and not math.isnan(ratio) and abs(ratio-2)<0.3 else (
                   '0/1' if isinstance(ratio,float) and not math.isnan(ratio) and abs(ratio-1)<0.3 else '?')
            pk1h = r.get('C_eq_peak1',{}).get('height', float('nan'))
            pk1t = r.get('C_eq_peak1',{}).get('t', float('nan'))
            rows.append((r['label'], r['f_psi1'], r['f_psi2'], r['freq_ratio'],
                          pk1h, pk1t, ratio, spin))

    for label, f1, f2, fr, pk1h, pk1t, ratio, spin in rows:
        log(f"  {label:<30s} {fmt(f1)} {fmt(f2)} {fmt(fr,7,3)} "
            f"{fmt(pk1h,7,3)} {fmt(pk1t,7,1)} {fmt(ratio,7,3)} {spin:>6s}")

    # Verdict
    log(f"\n  FREQUENCY RATIO ANALYSIS:")
    any_half = False
    for label, f1, f2, fr, pk1h, pk1t, ratio, spin in rows:
        if isinstance(fr, float) and not math.isnan(fr):
            if abs(fr - 0.5) < 0.05:
                any_half = True
                log(f"  >>> {label}: f2/f1 = {fr:.4f} ~ 0.5 -- HALF-FREQUENCY COUPLING!")
            elif abs(fr - 1.0) < 0.05:
                log(f"      {label}: f2/f1 = {fr:.4f} ~ 1.0 (same frequency)")
            else:
                log(f"      {label}: f2/f1 = {fr:.4f} (non-integer ratio)")

    log(f"\n  RETURN PERIOD ANALYSIS:")
    any_spin_half = False
    for label, f1, f2, fr, pk1h, pk1t, ratio, spin in rows:
        if isinstance(ratio, float) and not math.isnan(ratio):
            if abs(ratio - 2.0) < 0.3:
                any_spin_half = True
                log(f"  >>> {label}: T_return/T_primary = {ratio:.4f} ~ 2.0 -- SPIN-1/2!")
            elif abs(ratio - 1.0) < 0.3:
                log(f"      {label}: T_return/T_primary = {ratio:.4f} ~ 1.0 (spin-0/1)")
            else:
                log(f"      {label}: T_return/T_primary = {ratio:.4f}")

    if any_spin_half:
        log(f"\n  VERDICT: SPIN-1/2 BEHAVIOUR DETECTED")
        log(f"  The 2:1 return period emerges from the lattice geometry.")
    elif any_half:
        log(f"\n  VERDICT: HALF-FREQUENCY COUPLING DETECTED but return period != 2")
    else:
        log(f"\n  VERDICT: NO SPIN-1/2 BEHAVIOUR")
        log(f"  All return ratios ~ 1.0. The coupling does not produce half-frequency.")
    log("")

    # Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'spin_half_test.json')
    with open(path, 'w') as f:
        json.dump(clean_for_json({
            'metadata': {
                'date': datetime.now().isoformat(),
                'lattice': 'FCC', 'N_cells': N_CELLS, 'N_nodes': Nn,
                'lambda': LAM, 'mu': MU, 'dt': DT, 'damping': DAMPING,
                'total_steps': TOTAL_STEPS, 'record_every': REC_EVERY,
                'amp_primary': AMP_PRIMARY, 'amp_perturb': AMP_PERTURB,
            },
            'experiments': results,
        }), f, indent=2)
    log(f"Saved to {path}")


if __name__ == '__main__':
    main()
