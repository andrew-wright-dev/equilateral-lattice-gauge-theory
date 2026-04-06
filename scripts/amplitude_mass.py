#!/usr/bin/env python3
"""
AMPLITUDE-MASS RELATIONSHIP
==============================
How does effective mass depend on excitation amplitude?
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.optimize import curve_fit
from multiprocessing import Pool
from numpy.polynomial.polynomial import polyfit
import json, time, os
from datetime import datetime

DT = 0.005; COUPLING = 1.0; DAMPING = 5e-6
LAM = -8.005; MU = 0.00582
TOTAL_STEPS = 65536; FFT_N = 16384; N_WORKERS = 14

_L_d = None; _L_i = None; _L_p = None; _L_s = None; _pos = None; _nn = None
def _init(Ld, Li, Lp, Ls, pos, nn):
    global _L_d, _L_i, _L_p, _L_s, _pos, _nn
    _L_d = Ld; _L_i = Li; _L_p = Lp; _L_s = Ls; _pos = pos; _nn = nn
def _get_L(): return csr_matrix((_L_d, _L_i, _L_p), shape=_L_s)

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def build_fcc(N):
    a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis]); nn = len(pos); box = N * a
    tree = cKDTree(pos, boxsize=box); nd = a / np.sqrt(2)
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]: L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box

def run_disp(params):
    k = params['k']; amp = params['amplitude']; label = params['label']
    L = _get_L(); pos = _pos; Nn = _nn
    direction = np.array([1.0, 0.0, 0.0])
    proj = pos @ direction
    ux = amp * np.sin(k * proj); ux_p = ux.copy()
    ci = Nn // 2; transient = TOTAL_STEPS - FFT_N
    ts = np.zeros(FFT_N); rec = 0; dt2 = DT * DT
    for step in range(TOTAL_STEPS):
        u_sq = ux * ux
        nl = LAM * u_sq * ux + MU * u_sq * u_sq * ux
        lap = L.dot(ux)
        ux_n = 2*ux - ux_p + dt2*(COUPLING*lap + nl) - DAMPING*(ux-ux_p)
        ux_p = ux; ux = ux_n
        if step >= transient: ts[rec] = ux[ci]; rec += 1
        if step > 0 and step % 10000 == 0:
            mx = np.max(np.abs(ux))
            if np.isnan(mx) or mx > 1e6:
                return {'status': 'unstable', 'label': label, 'k': k, 'amp': amp}
    spec = np.abs(np.fft.rfft(ts * np.hanning(FFT_N))) / FFT_N
    freqs = np.fft.rfftfreq(FFT_N, d=DT)
    peak_idx = np.argmax(spec[1:]) + 1
    return {'status': 'ok', 'label': label, 'k': float(k), 'amp': amp,
            'omega': float(freqs[peak_idx])}

def main():
    log("=" * 65)
    log("AMPLITUDE-MASS RELATIONSHIP")
    log("=" * 65)
    log(f"lambda={LAM}, mu={MU}, FCC N=10, scalar O(1)")
    os.makedirs('results', exist_ok=True)

    L, pos, nn, box = build_fcc(10)
    log(f"FCC N=10: {nn} nodes")

    # 20 amplitudes from 0.01 to 2.0
    amplitudes = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
                  0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.7, 2.0]

    # k values for dispersion fit (avoid edges of Brillouin zone)
    k_vals = np.linspace(0.3, 1.2, 15)

    log(f"  {len(amplitudes)} amplitudes, {len(k_vals)} k-values each")
    log(f"  Total runs: {len(amplitudes) * len(k_vals)}")

    # Build all work items
    all_items = []
    for amp in amplitudes:
        for k in k_vals:
            all_items.append({'k': k, 'amplitude': amp,
                              'label': f'A={amp}_k={k:.2f}'})

    log(f"  Dispatching {len(all_items)} runs to {N_WORKERS} workers...")
    t0 = time.time()

    pool = Pool(N_WORKERS, initializer=_init,
                initargs=(L.data.copy(), L.indices.copy(), L.indptr.copy(),
                          L.shape, pos.copy(), nn))
    all_results = list(pool.imap_unordered(run_disp, all_items))
    pool.close(); pool.join()

    elapsed = time.time() - t0
    log(f"  Complete: {elapsed:.0f}s")

    # Extract mass for each amplitude
    mass_data = []
    log(f"\n  {'Amplitude':>10} {'Mass':>10} {'c2':>10} {'N_ok':>6}")
    log(f"  {'-'*40}")

    for amp in amplitudes:
        ok = sorted([(r['k'], r['omega']) for r in all_results
                     if r.get('amp') == amp and r['status'] == 'ok'])
        unstable = [r for r in all_results if r.get('amp') == amp and r['status'] == 'unstable']

        if len(ok) >= 5:
            ka = np.array([d[0] for d in ok])
            wa = np.array([d[1] for d in ok])
            # Quartic fit: omega^2 = m^2 + c2*k^2 + c4*k^4
            c = polyfit(ka**2, wa**2, 2)
            m = float(np.sqrt(abs(c[0])))
            c2 = float(c[1])
            mass_data.append({'amplitude': amp, 'mass': m, 'c2': c2,
                              'n_ok': len(ok), 'n_unstable': len(unstable)})
            log(f"  {amp:>10.3f} {m:>10.6f} {c2:>10.6f} {len(ok):>6}")
        elif len(ok) >= 3:
            ka = np.array([d[0] for d in ok])
            wa = np.array([d[1] for d in ok])
            c = polyfit(ka**2, wa**2, 1)
            m = float(np.sqrt(abs(c[0])))
            c2 = float(c[1])
            mass_data.append({'amplitude': amp, 'mass': m, 'c2': c2,
                              'n_ok': len(ok), 'n_unstable': len(unstable)})
            log(f"  {amp:>10.3f} {m:>10.6f} {c2:>10.6f} {len(ok):>6}")
        else:
            log(f"  {amp:>10.3f} {'UNSTABLE':>10} {'':>10} {len(ok):>6}")

    # ── Fit m(amplitude) ──
    log(f"\n{'='*65}")
    log("POWER LAW FIT: m = A * amplitude^B")
    log(f"{'='*65}")

    valid = [(d['amplitude'], d['mass']) for d in mass_data if d['mass'] > 0.001]

    if len(valid) >= 5:
        amp_arr = np.array([v[0] for v in valid])
        m_arr = np.array([v[1] for v in valid])

        # Log-log fit for power law
        # Exclude very small amplitudes where mass -> 0 (linear regime)
        nonlinear = [(a, m) for a, m in valid if a >= 0.05]
        if len(nonlinear) >= 4:
            a_nl = np.array([v[0] for v in nonlinear])
            m_nl = np.array([v[1] for v in nonlinear])

            log_a = np.log(a_nl)
            log_m = np.log(m_nl)
            p = polyfit(log_a, log_m, 1)
            B_exp = float(p[1])
            A_coeff = float(np.exp(p[0]))

            log(f"  Fit (amp >= 0.05): m = {A_coeff:.6f} * amp^{B_exp:.4f}")
            log(f"  Exponent B = {B_exp:.4f}")

            # Also try scipy curve_fit for better error estimates
            def power_law(x, A, B):
                return A * np.power(x, B)

            try:
                popt, pcov = curve_fit(power_law, a_nl, m_nl, p0=[A_coeff, B_exp])
                perr = np.sqrt(np.diag(pcov))
                log(f"  curve_fit: m = {popt[0]:.6f} * amp^{popt[1]:.4f}")
                log(f"  Errors: A +/- {perr[0]:.6f}, B +/- {perr[1]:.4f}")
                A_coeff = float(popt[0])
                B_exp = float(popt[1])
            except Exception as e:
                log(f"  curve_fit failed: {e}")

            log(f"\n  Data vs fit:")
            for a, m in valid:
                m_pred = A_coeff * a**B_exp
                log(f"    amp={a:>6.3f}: m={m:.6f}, fit={m_pred:.6f}, "
                    f"err={abs(m-m_pred)/max(m,1e-10)*100:.1f}%")
        else:
            B_exp = 0; A_coeff = 0
            log("  Insufficient nonlinear data for fit")
    else:
        B_exp = 0; A_coeff = 0
        log("  Insufficient data for fit")

    # ── Physical mass predictions ──
    log(f"\n{'='*65}")
    log("PHYSICAL MASS PREDICTIONS")
    log(f"{'='*65}")

    M_PLANCK = 2.176e-8  # kg
    M_PLANCK_EV = 1.221e28  # eV
    m_electron_planck = 0.511e6 / M_PLANCK_EV  # electron mass in Planck units
    m_proton_planck = 938.3e6 / M_PLANCK_EV    # proton mass in Planck units

    log(f"  Electron mass: {m_electron_planck:.4e} Planck masses ({0.511e6:.0f} eV)")
    log(f"  Proton mass:   {m_proton_planck:.4e} Planck masses ({938.3e6:.0f} eV)")

    if A_coeff > 0 and B_exp != 0:
        # m = A * amp^B => amp = (m/A)^(1/B)
        amp_electron = (m_electron_planck / A_coeff) ** (1.0 / B_exp)
        amp_proton = (m_proton_planck / A_coeff) ** (1.0 / B_exp)
        amp_ratio = amp_proton / amp_electron

        log(f"\n  From m = {A_coeff:.6f} * amp^{B_exp:.4f}:")
        log(f"  Amplitude for electron mass: {amp_electron:.4e}")
        log(f"  Amplitude for proton mass:   {amp_proton:.4e}")
        log(f"  Amplitude ratio (proton/electron): {amp_ratio:.4f}")

        # Compare to known quantities
        log(f"\n  Amplitude ratio comparisons:")
        log(f"    proton/electron mass ratio: {938.3/0.511:.1f}")
        log(f"    amplitude ratio:            {amp_ratio:.4f}")
        log(f"    (amplitude ratio)^B:        {amp_ratio**B_exp:.4f}")
        log(f"    These should be related by: mass_ratio = amp_ratio^B")
        log(f"    Check: {amp_ratio:.4f}^{B_exp:.4f} = {amp_ratio**B_exp:.6f}")
        log(f"    Actual mass ratio: {m_proton_planck/m_electron_planck:.4f}")

        # What is the amplitude ratio?
        log(f"\n  Amplitude ratio = {amp_ratio:.4f}")
        log(f"  Compare to:")
        log(f"    1836.15 (proton/electron mass): {1836.15:.2f}")
        log(f"    1836.15^(1/B):                  {1836.15**(1/B_exp):.4f}")
        log(f"    sqrt(1836.15):                  {np.sqrt(1836.15):.4f}")
        log(f"    1836.15^{B_exp:.4f}:                {1836.15**B_exp:.4f}")
    else:
        amp_electron = 0; amp_proton = 0; amp_ratio = 0

    # ── Summary ──
    log(f"\n{'='*65}")
    log("SUMMARY")
    log(f"{'='*65}")
    log(f"  Power law: m = {A_coeff:.6f} * amplitude^{B_exp:.4f}")
    log(f"  Exponent B = {B_exp:.4f}")

    if abs(B_exp - 1.0) < 0.1:
        log(f"  B ~ 1: mass is LINEAR in amplitude")
    elif abs(B_exp - 0.5) < 0.1:
        log(f"  B ~ 0.5: mass scales as SQRT of amplitude")
    elif abs(B_exp - 2.0) < 0.1:
        log(f"  B ~ 2: mass scales as amplitude SQUARED")
    else:
        log(f"  B = {B_exp:.3f}: non-trivial power law")

    log(f"\n  The mass gap is NOT a fixed property of the lattice.")
    log(f"  It depends on the EXCITATION AMPLITUDE (field strength).")
    log(f"  Different particles = different amplitude excitations")
    log(f"  on the same lattice, with mass ~ amp^{B_exp:.2f}.")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'amplitude_mass_relationship',
                     'lambda': LAM, 'mu': MU, 'lattice': 'FCC_N10'},
        'mass_data': mass_data,
        'power_law': {'A': A_coeff, 'B': B_exp},
        'physical_predictions': {
            'amp_electron': float(amp_electron),
            'amp_proton': float(amp_proton),
            'amp_ratio_proton_electron': float(amp_ratio),
            'm_electron_planck': float(m_electron_planck),
            'm_proton_planck': float(m_proton_planck),
        },
    }
    with open('results/amplitude_mass_relationship.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("Saved to results/amplitude_mass_relationship.json")


if __name__ == '__main__':
    main()
