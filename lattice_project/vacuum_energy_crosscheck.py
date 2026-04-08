#!/usr/bin/env python3
"""
Vacuum Energy Crosscheck
=========================
Compare vacuum energy at FCC N=10 computed TWO ways:
  Method 1: (1/N) * sum( 1/2 * sqrt(eigenvalue) )  [Laplacian eigenvalues]
  Method 2: (1/N) * sum( 1/2 * omega_mode )         [simulation eigenmode FFT]

Both use angular frequency omega = sqrt(eigenvalue) or 2*pi*f_FFT.
Run at lambda=-8.0 and lambda=-6.875, compare to previous E/atom=1.981.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, time, os, math
from datetime import datetime


# Parameters
N_CELLS = 10
DT = 0.005
C_SQ = 1.0
DAMPING = 5e-6
AMPLITUDE = 0.5          # Match phase3_vector.py
TOTAL_STEPS = 65536
FFT_N = 16384
RESULTS_DIR = os.path.join("lattice_project", "results")

# Dark energy constants
E_PLANCK = 1.956e9
L_PLANCK = 1.616e-35
V_PLANCK = L_PLANCK ** 3
L_UNIVERSE = 4.4e26
OBSERVED_DE = 5.96e-10


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_fcc_lattice(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N * a
    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)
    return positions, neighbours, N_nodes


def build_laplacian(neighbours, N_nodes):
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


def measure_omega_from_fft(signal, dt):
    """Dominant angular frequency from FFT. Returns omega = 2*pi*f."""
    N = len(signal)
    window = np.hanning(N)
    spec = np.abs(np.fft.rfft(signal * window)) / N
    freqs = np.fft.rfftfreq(N, d=dt)
    peak_idx = np.argmax(spec[1:]) + 1
    if spec[peak_idx] < 1e-20:
        return float('nan')
    if 1 < peak_idx < len(spec) - 1:
        a = np.log(max(spec[peak_idx-1], 1e-30))
        b = np.log(spec[peak_idx])
        c = np.log(max(spec[peak_idx+1], 1e-30))
        d = a - 2*b + c
        p = 0.5*(a - c)/d if abs(d) > 1e-30 else 0.0
        f_peak = freqs[peak_idx] + p*(freqs[1] - freqs[0])
    else:
        f_peak = freqs[peak_idx]
    return 2 * np.pi * f_peak  # angular frequency


def run_simulation_and_measure(L_csr, N_nodes, lam, eigvecs, linear_omegas):
    """
    Run O(3) simulation, project onto eigenmodes, FFT each mode.
    Returns (E_sim_per_atom, mode_omegas, stats).
    """
    mu = 0.005 * lam / (-6.875)
    dt2 = DT * DT
    transient = TOTAL_STEPS - FFT_N

    # Initialise O(3) field
    rng = np.random.RandomState(42)
    ux = rng.randn(N_nodes) * AMPLITUDE
    uy = rng.randn(N_nodes) * AMPLITUDE
    uz = rng.randn(N_nodes) * AMPLITUDE
    ux_p = ux.copy(); uy_p = uy.copy(); uz_p = uz.copy()

    # Store x-component at ALL nodes for last FFT_N steps
    U_x = np.zeros((N_nodes, FFT_N), dtype=np.float64)
    rec = 0

    log(f"    Evolving {TOTAL_STEPS} steps (lam={lam}, mu={mu:.6f}, amp={AMPLITUDE})...")
    t0 = time.time()

    for step in range(TOTAL_STEPS):
        u_sq = ux*ux + uy*uy + uz*uz
        nl = lam*u_sq + mu*(u_sq*u_sq)

        ux_n = 2*ux - ux_p + dt2*(C_SQ*L_csr.dot(ux) + nl*ux) - DAMPING*(ux - ux_p)
        uy_n = 2*uy - uy_p + dt2*(C_SQ*L_csr.dot(uy) + nl*uy) - DAMPING*(uy - uy_p)
        uz_n = 2*uz - uz_p + dt2*(C_SQ*L_csr.dot(uz) + nl*uz) - DAMPING*(uz - uz_p)

        ux_p, ux = ux, ux_n
        uy_p, uy = uy, uy_n
        uz_p, uz = uz, uz_n

        if step >= transient:
            U_x[:, rec] = ux
            rec += 1

        if step % 10000 == 0 and step > 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            if np.isnan(mx) or mx > 1e6:
                log(f"    UNSTABLE at step {step}")
                return None, None, {'status': 'unstable', 'step': step}

    sim_time = time.time() - t0
    rms = float(np.sqrt(np.mean(ux**2 + uy**2 + uz**2)))
    log(f"    Simulation: {sim_time:.1f}s, final RMS={rms:.6f}")

    # Project onto eigenmodes: A = V^T @ U_x
    log(f"    Projecting {N_nodes} modes onto eigenbasis...")
    t0 = time.time()
    A = eigvecs.T @ U_x       # (N_nodes, FFT_N)
    del U_x
    proj_time = time.time() - t0
    log(f"    Projection: {proj_time:.1f}s")

    # FFT each mode to get its angular frequency
    log(f"    FFT of {N_nodes} mode time series...")
    t0 = time.time()
    mode_omegas = np.zeros(N_nodes)
    n_active = 0
    n_fallback = 0

    for n in range(N_nodes):
        rms_mode = np.sqrt(np.mean(A[n, :] ** 2))
        if rms_mode > 1e-12:
            om = measure_omega_from_fft(A[n, :], DT)
            if not np.isnan(om) and om > 0:
                mode_omegas[n] = om
                n_active += 1
            else:
                mode_omegas[n] = linear_omegas[n]
                n_fallback += 1
        else:
            mode_omegas[n] = linear_omegas[n]
            n_fallback += 1

    del A
    fft_time = time.time() - t0
    log(f"    FFT: {fft_time:.1f}s, active={n_active}, fallback={n_fallback}")

    # Vacuum energy per atom (x-component only, multiply by 3 for O(3))
    E_x = float(np.sum(0.5 * mode_omegas) / N_nodes)

    stats = {
        'status': 'ok',
        'lambda': float(lam),
        'mu': float(mu),
        'amplitude': AMPLITUDE,
        'rms_final': rms,
        'n_active_modes': n_active,
        'n_fallback_modes': n_fallback,
        'sim_time_s': round(sim_time, 1),
        'E_x_per_atom': E_x,
        'E_O3_per_atom': 3 * E_x,
    }

    return E_x, mode_omegas, stats


def clean_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.float64)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    log("=" * 70)
    log("VACUUM ENERGY CROSSCHECK")
    log("=" * 70)

    # ── Build lattice ─────────────────────────────────────────────────
    log("Building FCC N=10 lattice...")
    positions, neighbours, N_nodes = build_fcc_lattice(N_CELLS)
    L = build_laplacian(neighbours, N_nodes)
    log(f"  {N_nodes} nodes, nnz={L.nnz}")

    # ── Eigenvalue decomposition ──────────────────────────────────────
    log("Computing eigenvalues + eigenvectors of -L...")
    t0 = time.time()
    neg_L_dense = -L.toarray()
    eigenvalues, eigenvectors = np.linalg.eigh(neg_L_dense)
    del neg_L_dense
    log(f"  Done in {time.time()-t0:.1f}s")
    log(f"  Eigenvalue range: [{eigenvalues[0]:.6f}, {eigenvalues[-1]:.6f}]")

    # Linear mode frequencies (angular)
    linear_omegas = np.sqrt(np.maximum(eigenvalues, 0))
    pos_mask = eigenvalues > 1e-10
    n_pos = int(np.sum(pos_mask))
    n_zero = N_nodes - n_pos

    # ══════════════════════════════════════════════════════════════════
    # METHOD 1: EIGENVALUE VACUUM ENERGY (linear theory)
    # ══════════════════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("METHOD 1: EIGENVALUE (linear theory)")
    log("=" * 70)

    E_eigen_scalar = float(np.sum(0.5 * linear_omegas[pos_mask]) / N_nodes)
    E_eigen_O3 = 3 * E_eigen_scalar
    E_eigen_2000 = float(np.sum(0.5 * linear_omegas[:2000][eigenvalues[:2000] > 1e-10]) / N_nodes)

    log(f"  Positive eigenvalues: {n_pos} / {N_nodes}")
    log(f"  Zero modes: {n_zero}")
    log(f"  E/atom (scalar, ALL modes):        {E_eigen_scalar:.6f}")
    log(f"  E/atom (scalar, 2000 smallest):    {E_eigen_2000:.6f}")
    log(f"  E/atom (O(3), ALL modes):          {E_eigen_O3:.6f}")

    # ══════════════════════════════════════════════════════════════════
    # METHOD 2: SIMULATION FFT (nonlinear dynamics)
    # ══════════════════════════════════════════════════════════════════
    sim_results = {}

    for lam in [-8.0, -6.875]:
        log(f"\n{'=' * 70}")
        log(f"METHOD 2: SIMULATION FFT at lambda={lam}")
        log(f"{'=' * 70}")

        E_x, mode_omegas, stats = run_simulation_and_measure(
            L, N_nodes, lam, eigenvectors, linear_omegas
        )

        if E_x is None:
            sim_results[str(lam)] = stats
            continue

        E_O3 = 3 * E_x
        ratio = E_x / E_eigen_scalar if E_eigen_scalar > 0 else float('inf')

        log(f"\n  RESULTS at lambda={lam}:")
        log(f"    E/atom (scalar, sim):  {E_x:.6f}")
        log(f"    E/atom (scalar, eig):  {E_eigen_scalar:.6f}")
        log(f"    Ratio (sim/eig):       {ratio:.6f}")
        log(f"    E/atom (O(3), sim):    {E_O3:.6f}")
        log(f"    E/atom (O(3), eig):    {E_eigen_O3:.6f}")

        # Frequency shift analysis
        shifts = mode_omegas[pos_mask] - linear_omegas[pos_mask]
        mean_shift = float(np.mean(shifts))
        rms_shift = float(np.sqrt(np.mean(shifts**2)))
        max_shift = float(np.max(np.abs(shifts)))
        frac_shifted = float(np.mean(np.abs(shifts) > 0.01 * linear_omegas[pos_mask]))

        log(f"    Freq shift (mean):     {mean_shift:+.6f}")
        log(f"    Freq shift (rms):      {rms_shift:.6f}")
        log(f"    Freq shift (max |.|):  {max_shift:.6f}")
        log(f"    Fraction shifted >1%:  {frac_shifted:.1%}")

        stats.update({
            'E_scalar_sim': E_x,
            'E_scalar_eigen': E_eigen_scalar,
            'ratio_sim_eigen': ratio,
            'E_O3_sim': E_O3,
            'E_O3_eigen': E_eigen_O3,
            'freq_shift_mean': mean_shift,
            'freq_shift_rms': rms_shift,
            'freq_shift_max_abs': max_shift,
            'frac_shifted_1pct': frac_shifted,
        })
        sim_results[str(lam)] = stats

    # ══════════════════════════════════════════════════════════════════
    # COMPARISON TABLE
    # ══════════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log("COMPARISON TABLE")
    log(f"{'=' * 70}")

    PREV_REF = 1.981  # Previous measurement at lambda=-6.875
    log(f"\n  {'Method':<40s} {'E/atom':>10s} {'vs Eigen':>10s} {'vs 1.981':>10s}")
    log(f"  {'-'*40} {'-'*10} {'-'*10} {'-'*10}")

    log(f"  {'Method 1: Eigenvalue (scalar, all)':<40s} "
        f"{E_eigen_scalar:>10.6f} {'--':>10s} "
        f"{'x'+format(E_eigen_scalar/PREV_REF,'.3f'):>10s}")

    log(f"  {'Method 1: Eigenvalue (scalar, 2000)':<40s} "
        f"{E_eigen_2000:>10.6f} {'--':>10s} "
        f"{'x'+format(E_eigen_2000/PREV_REF,'.3f'):>10s}")

    for lam in [-8.0, -6.875]:
        key = str(lam)
        if key in sim_results and sim_results[key].get('status') == 'ok':
            s = sim_results[key]
            E = s['E_scalar_sim']
            r_eig = s['ratio_sim_eigen']
            r_prev = E / PREV_REF
            log(f"  {'Method 2: Sim lam='+str(lam)+' (scalar)':<40s} "
                f"{E:>10.6f} {'x'+format(r_eig,'.4f'):>10s} "
                f"{'x'+format(r_prev,'.3f'):>10s}")

    log(f"\n  Previous reference: E/atom = {PREV_REF} (lambda=-6.875)")

    # Dark energy predictions
    log(f"\n  DARK ENERGY PREDICTIONS:")
    log(f"  {'Source':<40s} {'E/atom':>10s} {'DE (J/m3)':>12s} {'vs Obs':>10s}")
    log(f"  {'-'*40} {'-'*10} {'-'*12} {'-'*10}")

    candidates = [
        ("Eigen scalar (all)", E_eigen_scalar),
        ("Eigen scalar (2000)", E_eigen_2000),
    ]
    for lam in [-8.0, -6.875]:
        key = str(lam)
        if key in sim_results and sim_results[key].get('status') == 'ok':
            candidates.append((f"Sim lam={lam} (scalar)", sim_results[key]['E_scalar_sim']))

    for label, E in candidates:
        DE = (E * E_PLANCK / V_PLANCK) * (L_PLANCK / L_UNIVERSE)**2
        ratio_de = DE / OBSERVED_DE
        log(f"  {label:<40s} {E:>10.6f} {DE:>12.3e} {'x'+format(ratio_de,'.3f'):>10s}")

    log(f"  {'Observed':>40s} {'--':>10s} {OBSERVED_DE:>12.3e} {'--':>10s}")

    # ── Save ──────────────────────────────────────────────────────────
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'lattice': 'FCC', 'N_cells': N_CELLS, 'N_nodes': N_nodes,
            'dt': DT, 'c_sq': C_SQ, 'damping': DAMPING,
            'amplitude': AMPLITUDE, 'total_steps': TOTAL_STEPS,
            'fft_n': FFT_N,
        },
        'method1_eigenvalue': {
            'n_positive': n_pos,
            'n_zero': n_zero,
            'E_scalar_all': E_eigen_scalar,
            'E_scalar_2000': E_eigen_2000,
            'E_O3_all': E_eigen_O3,
            'eigenvalue_range': [float(eigenvalues[0]), float(eigenvalues[-1])],
            'omega_range': [float(linear_omegas[pos_mask].min()),
                            float(linear_omegas[pos_mask].max())],
        },
        'method2_simulation': sim_results,
        'comparison': {
            'previous_reference': PREV_REF,
            'previous_reference_note': 'E/atom at lambda=-6.875, likely N=20 per-component',
        },
        'dark_energy': {
            'E_Planck': E_PLANCK,
            'L_Planck': L_PLANCK,
            'V_Planck': V_PLANCK,
            'L_Universe': L_UNIVERSE,
            'observed_Jm3': OBSERVED_DE,
            'predictions': {label: {
                'E_per_atom': E,
                'predicted_Jm3': float((E * E_PLANCK / V_PLANCK) * (L_PLANCK/L_UNIVERSE)**2),
                'ratio_vs_observed': float((E * E_PLANCK / V_PLANCK) * (L_PLANCK/L_UNIVERSE)**2 / OBSERVED_DE),
            } for label, E in candidates},
        },
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'vacuum_energy_crosscheck.json')
    with open(path, 'w') as f:
        json.dump(clean_for_json(output), f, indent=2)
    log(f"\nSaved to {path}")


if __name__ == '__main__':
    main()
