#!/usr/bin/env python3
"""
Speed-of-Light Correction Comparison: FCC vs BCC vs Simple Cubic
=================================================================
Measures the nonlinear speed-of-light correction on three lattice types
along [100] to determine if the ~2.1% deficit is universal or FCC-specific.

O(1) scalar field simulation with plane wave dispersion measurement.

Uses quantized wavenumbers k = 2*pi*n/L that are compatible with the
periodic boundary conditions (box size L = N_CELLS * a = 10).
15 wavenumbers: n = 1..15, giving k from ~0.628 to ~9.42.
Dispersion fit uses first 10 k values to avoid Brillouin zone folding.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, time, os, math
from datetime import datetime

# ======================================================================
# PARAMETERS
# ======================================================================

N_CELLS = 10
DT = 0.005
C_SQ = 1.0
DAMPING = 5e-6
AMP_WAVE = 0.3
LAM = -8.005
MU = 0.005 * LAM / (-6.875)
TOTAL_STEPS = 65536
FFT_N = 16384
N_K = 15
N_K_FIT = 7   # first 7 for dispersion fit (avoid BZ folding at high k)
              # FCC/BCC zone edge along [100] at k=2*pi (n=10)
              # Cubic zone edge along [100] at k=pi (n=5)
              # 7 keeps us safely within the first BZ for FCC/BCC,
              # and includes slight BZ curvature for Cubic

RESULTS_DIR = os.path.join("lattice_project", "results")

def log(msg):
    print("[%s] %s" % (datetime.now().strftime('%H:%M:%S'), msg), flush=True)

# ======================================================================
# LATTICE BUILDERS
# ======================================================================

def build_fcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    nn = len(pos)
    box = N * a
    tree = cKDTree(pos, boxsize=box)
    nd = a / np.sqrt(2)
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:12] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]:
            L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box

def build_bcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    nn = len(pos)
    box = N * a
    tree = cKDTree(pos, boxsize=box)
    nd = np.sqrt(3) / 2 * a
    anb = tree.query_ball_point(pos, nd * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:8] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]:
            L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box

def build_cubic(N):
    pos = np.array([[float(x), float(y), float(z)]
                    for x in range(N) for y in range(N) for z in range(N)])
    nn = len(pos)
    box = float(N)
    tree = cKDTree(pos, boxsize=box)
    anb = tree.query_ball_point(pos, 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:6] for i in range(nn)]
    L = lil_matrix((nn, nn), dtype=np.float64)
    for i in range(nn):
        L[i, i] = -len(nbs[i])
        for j in nbs[i]:
            L[i, j] = 1.0
    return csr_matrix(L), pos, nn, box

# ======================================================================
# FREQUENCY MEASUREMENT
# ======================================================================

def measure_freq(signal, dt):
    """Dominant frequency (cycles/time) from FFT with parabolic interpolation."""
    N = len(signal)
    window = np.hanning(N)
    spec = np.abs(np.fft.rfft(signal * window)) / N
    freqs = np.fft.rfftfreq(N, d=dt)  # cycles/time (NOT angular)
    peak_idx = np.argmax(spec[1:]) + 1
    if spec[peak_idx] < 1e-20:
        return float('nan')
    if 1 < peak_idx < len(spec) - 1:
        a = np.log(max(spec[peak_idx - 1], 1e-30))
        b = np.log(spec[peak_idx])
        c = np.log(max(spec[peak_idx + 1], 1e-30))
        d = a - 2 * b + c
        p = 0.5 * (a - c) / d if abs(d) > 1e-30 else 0.0
        f_peak = freqs[peak_idx] + p * (freqs[1] - freqs[0])
    else:
        f_peak = freqs[peak_idx]
    return float(f_peak)

# ======================================================================
# PLANE WAVE SIMULATION (O(1) SCALAR)
# ======================================================================

def run_plane_wave(L, pos, Nn, k_val):
    """
    O(1) scalar field plane wave along [100].
    Returns measured frequency f (cycles/time).
    """
    dt2 = DT * DT

    # Initialize: u = A * sin(k * x)
    u = AMP_WAVE * np.sin(k_val * pos[:, 0])
    u_prev = u.copy()  # zero initial velocity

    # Record node: strongest |sin(k*x)| signal
    sig = np.abs(np.sin(k_val * pos[:, 0]))
    ci = int(np.argmax(sig))

    transient = TOTAL_STEPS - FFT_N
    ts = np.zeros(FFT_N)
    rec = 0

    for step in range(TOTAL_STEPS):
        # O(1) scalar: |u|^2 = u^2, so lam*|u|^2*u = lam*u^3, mu*|u|^4*u = mu*u^5
        u3 = u * u * u
        u5 = u3 * u * u
        u_next = (2 * u - u_prev
                  + dt2 * (C_SQ * L.dot(u) + LAM * u3 + MU * u5)
                  - DAMPING * (u - u_prev))
        u_prev, u = u, u_next

        if step >= transient:
            ts[rec] = u[ci]
            rec += 1

        if step > 0 and step % 10000 == 0:
            mx = np.max(np.abs(u))
            if np.isnan(mx) or mx > 1e6:
                return None  # unstable

    f = measure_freq(ts, DT)
    if np.isnan(f) or f <= 0:
        return None
    return f

# ======================================================================
# JSON HELPERS
# ======================================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

def clean_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    return obj

# ======================================================================
# MAIN
# ======================================================================

def main():
    log("=" * 70)
    log("SPEED-OF-LIGHT CORRECTION COMPARISON: FCC vs BCC vs CUBIC")
    log("=" * 70)
    log("O(1) scalar field, plane wave along [100]")
    log("lambda = %.4f, mu = %.6f" % (LAM, MU))
    log("N_cells = %d, dt = %.4f, amplitude = %.2f" % (N_CELLS, DT, AMP_WAVE))
    log("Steps = %d, FFT window = %d, k-values = %d (quantized: k = 2*pi*n/L)" % (TOTAL_STEPS, FFT_N, N_K))
    log("")

    # -- Analytical predictions --
    # All three have c2_f = 1/(4*pi^2) along [100]
    c2_analytical = 1.0 / (4 * np.pi**2)

    # c4 corrections differ:
    # FCC: omega^2 = 8(1-cos(k/2)) => k^2 - k^4/48 + ...  =>  c4_f = -1/(48*4*pi^2)
    # BCC: same formula as FCC along [100]                   =>  c4_f = -1/(48*4*pi^2)
    # Cubic: omega^2 = 2(1-cos(k)) => k^2 - k^4/12 + ...   =>  c4_f = -1/(12*4*pi^2)
    c4_analytical = {
        'FCC':   -1.0 / (48.0 * 4.0 * np.pi**2),
        'BCC':   -1.0 / (48.0 * 4.0 * np.pi**2),
        'Cubic': -1.0 / (12.0 * 4.0 * np.pi**2),
    }

    log("ANALYTICAL PREDICTIONS along [100]:")
    log("  c2_f = 1/(4*pi^2) = %.6f   (same for all three lattices)" % c2_analytical)
    for name in ['FCC', 'BCC', 'Cubic']:
        log("  c4_f(%s) = %.6f" % (name, c4_analytical[name]))
    log("")

    # -- Build lattices --
    # BZ edge along [100]: FCC/BCC have x-spacing 0.5, so k_BZ = pi/0.5 = 2*pi
    # Cubic has x-spacing 1.0, so k_BZ = pi/1.0 = pi
    # n_fit: use quantized k well within first BZ for clean dispersion fit
    # FCC/BCC: k_BZ=2*pi=6.28 => n=1..7 (k up to 4.40) is safe
    # Cubic:   k_BZ=pi=3.14   => n=1..4 (k up to 2.51) is safe
    lattice_specs = [
        ('FCC',   build_fcc,   12, 7),
        ('BCC',   build_bcc,   8,  7),
        ('Cubic', build_cubic, 6,  4),
    ]

    # Quantized wavenumbers compatible with periodic box L = N_CELLS * a = 10
    # k_n = 2*pi*n / L  for n = 1, 2, ..., N_K
    box_size = float(N_CELLS)  # all lattices have box = N*a = 10
    k_values = np.array([2.0 * np.pi * n / box_size for n in range(1, N_K + 1)])

    all_results = {}
    t_total_start = time.time()

    for lat_name, builder, expected_coord, n_k_fit in lattice_specs:
        log("-" * 70)
        log("LATTICE: %s" % lat_name)
        log("-" * 70)

        t0 = time.time()
        L, pos, Nn, box = builder(N_CELLS)
        build_time = time.time() - t0
        log("  Nodes: %d, Box: %.1f, Build time: %.1fs" % (Nn, box, build_time))

        # Verify coordination
        diag_vals = np.abs(L.diagonal())
        mean_coord = np.mean(diag_vals)
        log("  Mean coordination: %.1f (expected %d)" % (mean_coord, expected_coord))

        # Run plane waves
        freqs_measured = []
        t_sim_start = time.time()

        for ik, k_val in enumerate(k_values):
            f = run_plane_wave(L, pos, Nn, k_val)
            freqs_measured.append(f)
            status = "f = %.6f" % f if f is not None else "FAILED"
            log("  k[%2d] = %.4f (n=%d) : %s" % (ik, k_val, ik + 1, status))

        sim_time = time.time() - t_sim_start
        log("  Simulation time: %.1fs" % sim_time)

        # Fit dispersion: f^2 = c4*k^4 + c2*k^2 + m^2  on first n_k_fit points
        k_fit = k_values[:n_k_fit]
        f_fit = np.array([f if f is not None else np.nan for f in freqs_measured[:n_k_fit]])
        valid = ~np.isnan(f_fit) & (f_fit > 0)

        mass = None
        c2_measured = None
        c4_measured = None
        fit_r2 = None

        if np.sum(valid) >= 4:
            kv = k_fit[valid]
            fv = f_fit[valid]
            f2 = fv**2
            k2 = kv**2
            # Quadratic in k^2: f^2 = c4*k^4 + c2*k^2 + m^2
            coeffs = np.polyfit(k2, f2, 2)  # [c4, c2, m^2]
            c4_measured = float(coeffs[0])
            c2_measured = float(coeffs[1])
            m_sq = float(coeffs[2])
            mass = float(np.sqrt(max(0, m_sq)))

            # R^2
            pred = np.polyval(coeffs, k2)
            ss_res = np.sum((f2 - pred)**2)
            ss_tot = np.sum((f2 - np.mean(f2))**2)
            fit_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        if c2_measured is not None:
            deficit_pct = (c2_analytical - c2_measured) / c2_analytical * 100
            log("")
            log("  FIT RESULTS (first %d k-values):" % n_k_fit)
            log("    c2 measured:    %.6f" % c2_measured)
            log("    c2 analytical:  %.6f" % c2_analytical)
            log("    Speed deficit:  %.4f%%" % deficit_pct)
            log("    Mass gap m:     %.6f" % mass)
            log("    c4 measured:    %.6f" % c4_measured)
            log("    c4 analytical:  %.6f" % c4_analytical[lat_name])
            log("    Fit R^2:        %.8f" % fit_r2)
        else:
            deficit_pct = None
            log("  FIT FAILED: insufficient valid measurements")

        all_results[lat_name] = {
            'nodes': Nn,
            'coordination': expected_coord,
            'box': float(box),
            'build_time_s': round(build_time, 2),
            'sim_time_s': round(sim_time, 1),
            'k_values': k_values.tolist(),
            'frequencies': [float(f) if f is not None else None for f in freqs_measured],
            'n_fit_points': n_k_fit,
            'n_valid_fit': int(np.sum(valid)) if valid is not None else 0,
            'c2_measured': c2_measured,
            'c2_analytical': float(c2_analytical),
            'c4_measured': c4_measured,
            'c4_analytical': float(c4_analytical[lat_name]),
            'mass': mass,
            'mass_squared': float(m_sq) if mass is not None else None,
            'deficit_pct': float(deficit_pct) if deficit_pct is not None else None,
            'fit_r2': fit_r2,
        }

        log("")

    total_time = time.time() - t_total_start

    # ======================================================================
    # COMPARISON TABLE
    # ======================================================================
    log("=" * 70)
    log("COMPARISON TABLE")
    log("=" * 70)
    log("")

    hdr = "  %-8s %6s %5s %10s %10s %8s %8s %10s %10s %10s" % (
        "Lattice", "Nodes", "Coord", "c2_meas", "c2_anal", "Deficit%",
        "Mass", "c4_meas", "c4_anal", "R^2")
    div = "  " + "-" * 93
    log(hdr)
    log(div)

    for lat_name in ['FCC', 'BCC', 'Cubic']:
        r = all_results[lat_name]
        if r['c2_measured'] is not None:
            log("  %-8s %6d %5d %10.6f %10.6f %7.4f%% %8.6f %10.6f %10.6f %10.8f" % (
                lat_name, r['nodes'], r['coordination'],
                r['c2_measured'], r['c2_analytical'],
                r['deficit_pct'], r['mass'],
                r['c4_measured'], r['c4_analytical'],
                r['fit_r2']))
        else:
            log("  %-8s %6d %5d    FAILED" % (lat_name, r['nodes'], r['coordination']))

    log(div)
    log("")

    # Key comparison
    log("KEY FINDINGS:")
    log("")
    deficits = {}
    masses = {}
    for lat_name in ['FCC', 'BCC', 'Cubic']:
        r = all_results[lat_name]
        if r['deficit_pct'] is not None:
            deficits[lat_name] = r['deficit_pct']
            masses[lat_name] = r['mass']
            log("  %s: speed deficit = %.4f%%, mass = %.6f, R^2 = %.8f" % (
                lat_name, r['deficit_pct'], r['mass'], r['fit_r2']))

    log("")
    log("  WHY FCC = BCC along [100]:")
    log("    Both lattices have x-coordinates at {0, 0.5, 1, 1.5, ...}")
    log("    sin(k*x) along [100] depends only on x, so these lattices see")
    log("    identical initial conditions. Their [100] dispersion is also")
    log("    identical: omega^2 = 8*(1-cos(k/2)). So bit-for-bit agreement is")
    log("    expected for plane waves along [100]. Other directions would differ.")

    if len(deficits) >= 2:
        vals = list(deficits.values())
        spread = max(vals) - min(vals)
        mean_def = np.mean(vals)
        fcc_bcc_spread = abs(deficits.get('FCC', 0) - deficits.get('BCC', 0))
        fcc_cubic_spread = abs(deficits.get('FCC', 0) - deficits.get('Cubic', 0))
        log("")
        log("  Deficit spread (FCC vs BCC): %.4f pp  (identical as expected)" % fcc_bcc_spread)
        log("  Deficit spread (FCC vs Cubic): %.4f pp" % fcc_cubic_spread)
        log("  Mean deficit across all:  %.4f%%" % mean_def)
        log("")
        if fcc_cubic_spread < 1.0:
            log("  CONCLUSION: Speed deficit is UNIVERSAL across lattice types")
            log("  The nonlinear correction (~2-3%%) is NOT FCC-specific.")
        elif fcc_cubic_spread < 5.0:
            log("  CONCLUSION: All lattices show a few-percent deficit in c2.")
            log("  The nonlinear correction is present on ALL lattices, though the")
            log("  exact magnitude varies with coordination/BZ structure.")
            log("  FCC/BCC deficit: %.2f%%, Cubic deficit: %.2f%%." % (
                deficits['FCC'], deficits['Cubic']))
            log("  Cubic has 4x larger lattice c4 correction (wider BZ dispersion),")
            log("  which may account for its larger measured c2 deficit.")
        else:
            log("  CONCLUSION: Speed deficit differs substantially between lattice types.")

    log("")
    log("  c4 corrections (lattice dispersion curvature):")
    for lat_name in ['FCC', 'BCC', 'Cubic']:
        r = all_results[lat_name]
        if r['c4_measured'] is not None:
            ratio = r['c4_measured'] / r['c4_analytical'] if abs(r['c4_analytical']) > 1e-15 else 0
            log("    %s: c4_meas = %.6f, c4_anal = %.6f, ratio = %.4f" % (
                lat_name, r['c4_measured'], r['c4_analytical'], ratio))

    log("")
    log("  Mass gaps:")
    for lat_name in ['FCC', 'BCC', 'Cubic']:
        r = all_results[lat_name]
        if r['mass'] is not None:
            log("    %s: m = %.6f" % (lat_name, r['mass']))

    log("")
    log("Total runtime: %.1fs" % total_time)

    # ======================================================================
    # SAVE RESULTS
    # ======================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'experiment': 'speed_correction_comparison',
            'field': 'O(1) scalar',
            'direction': '[100]',
            'N_cells': N_CELLS,
            'dt': DT,
            'c_sq': C_SQ,
            'damping': DAMPING,
            'amplitude': AMP_WAVE,
            'lambda': LAM,
            'mu': MU,
            'total_steps': TOTAL_STEPS,
            'fft_window': FFT_N,
            'n_k_total': N_K,
            'n_k_fit_FCC_BCC': 7,
            'n_k_fit_Cubic': 4,
            'k_range': [float(k_values[0]), float(k_values[-1])],
            'total_runtime_s': round(total_time, 1),
        },
        'analytical': {
            'c2_f_all_lattices': float(c2_analytical),
            'note': 'All three lattices have identical c2_f = 1/(4*pi^2) along [100]',
            'c4_FCC': float(c4_analytical['FCC']),
            'c4_BCC': float(c4_analytical['BCC']),
            'c4_Cubic': float(c4_analytical['Cubic']),
            'c4_note': 'Cubic has 4x larger c4 correction than FCC/BCC',
        },
        'lattice_results': all_results,
        'comparison': {
            'deficits': deficits,
            'mean_deficit_pct': float(np.mean(list(deficits.values()))) if deficits else None,
            'deficit_spread_pp': float(max(deficits.values()) - min(deficits.values())) if len(deficits) >= 2 else None,
            'universal': bool(max(deficits.values()) - min(deficits.values()) < 0.5) if len(deficits) >= 2 else None,
        },
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'speed_correction_comparison.json')
    with open(path, 'w') as f:
        json.dump(clean_for_json(output), f, indent=2, cls=NumpyEncoder)
    log("Results saved to %s" % path)


if __name__ == '__main__':
    main()
