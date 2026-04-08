#!/usr/bin/env python3
"""
SPONTANEOUS CRYSTALLISATION — numpy vectorised LJ annealing.
Tests whether random particles crystallise into FCC/HCP (equilateral).
"""

import numpy as np
from scipy.spatial import cKDTree
import json, time
from datetime import datetime

N_PARTICLES = 8000
BOX = 20.0
EPSILON = 1.0
SIGMA = 1.0
CUTOFF = 2.5 * SIGMA
DT_MD = 0.005
N_STEPS = 100000
T_START = 2.0
T_END = 0.01
CHECKPOINTS = [2.0, 1.5, 1.0, 0.5, 0.1, 0.01]


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def lj_forces_vectorised(pos, box, N):
    """Compute LJ forces using fully vectorised numpy operations."""
    tree = cKDTree(pos, boxsize=box)
    pairs = tree.query_pairs(CUTOFF, output_type='ndarray')

    if len(pairs) == 0:
        return np.zeros_like(pos), 0.0

    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]

    # Displacement vectors with PBC
    dr = pos[j_idx] - pos[i_idx]
    dr -= box * np.round(dr / box)

    # Distances squared
    r2 = np.sum(dr * dr, axis=1)

    # Avoid division by zero
    mask = r2 > 0.01
    r2 = r2[mask]
    dr = dr[mask]
    i_idx = i_idx[mask]
    j_idx = j_idx[mask]

    # LJ calculation (all vectorised)
    r2i = SIGMA ** 2 / r2
    r6i = r2i ** 3
    r12i = r6i ** 2

    # Force magnitude: f = 24*epsilon*(2*r12i - r6i) / r2
    f_mag = 24 * EPSILON * (2 * r12i - r6i) / r2

    # Force vectors
    fv = f_mag[:, np.newaxis] * dr

    # Accumulate forces (numpy bincount trick)
    forces = np.zeros_like(pos)
    for d in range(3):
        forces[:, d] += np.bincount(i_idx, weights=fv[:, d], minlength=N)
        forces[:, d] -= np.bincount(j_idx, weights=fv[:, d], minlength=N)

    # Potential energy
    pe = float(np.sum(4 * EPSILON * (r12i - r6i)))

    return forces, pe


def compute_rdf(pos, box, N, n_bins=100, r_max=4.0):
    """Radial distribution function via numpy histogram."""
    tree = cKDTree(pos, boxsize=box)
    pairs = tree.query_pairs(r_max, output_type='ndarray')

    if len(pairs) == 0:
        return np.zeros(n_bins), np.linspace(0, r_max, n_bins + 1)

    dr = pos[pairs[:, 1]] - pos[pairs[:, 0]]
    dr -= box * np.round(dr / box)
    distances = np.sqrt(np.sum(dr * dr, axis=1))

    bins = np.linspace(0.5, r_max, n_bins + 1)
    hist, _ = np.histogram(distances, bins=bins)

    # Normalise
    rho = N / box ** 3
    r_mid = 0.5 * (bins[:-1] + bins[1:])
    dr_bin = bins[1] - bins[0]
    shell_vol = 4 * np.pi * r_mid ** 2 * dr_bin
    # Each pair counted once; N*(N-1)/2 total possible
    norm = 0.5 * N * rho * shell_vol
    g_r = hist.astype(float) / np.maximum(norm, 1e-10)

    return g_r, bins


def compute_steinhardt_q(pos, box, l_val, n_neighbours=12):
    """
    Compute Steinhardt Q_l order parameter using explicit spherical harmonics.
    No scipy.special.sph_harm needed — uses direct computation.
    """
    N = len(pos)
    tree = cKDTree(pos, boxsize=box)
    # Find 12+1 nearest neighbours (includes self)
    _, indices = tree.query(pos, k=n_neighbours + 1)

    q_lm_global = np.zeros(2 * l_val + 1, dtype=complex)
    n_bonds_total = 0

    for i in range(N):
        nbs = indices[i, 1:]  # skip self
        for j in nbs:
            dr = pos[j] - pos[i]
            dr -= box * np.round(dr / box)
            r = np.sqrt(np.dot(dr, dr))
            if r < 1e-10:
                continue

            cos_theta = np.clip(dr[2] / r, -1, 1)
            phi = np.arctan2(dr[1], dr[0])

            # Compute Y_lm manually using associated Legendre polynomials
            for m in range(-l_val, l_val + 1):
                ylm = _spherical_harmonic(l_val, m, cos_theta, phi)
                q_lm_global[m + l_val] += ylm
                n_bonds_total += 1

    if n_bonds_total > 0:
        q_lm_global /= n_bonds_total

    Q = np.sqrt(4 * np.pi / (2 * l_val + 1) * np.sum(np.abs(q_lm_global) ** 2))
    return float(Q)


def _spherical_harmonic(l, m, cos_theta, phi):
    """Compute Y_lm(theta, phi) using explicit formulas for l=4 and l=6."""
    # Use the standard normalised form
    abs_m = abs(m)
    # Associated Legendre polynomial P_l^|m|(cos_theta)
    plm = _assoc_legendre(l, abs_m, cos_theta)
    # Normalisation
    from math import factorial
    norm = np.sqrt((2 * l + 1) / (4 * np.pi) *
                   factorial(l - abs_m) / factorial(l + abs_m))
    ylm = norm * plm * np.exp(1j * abs_m * phi)
    if m < 0:
        ylm = (-1) ** abs_m * np.conj(ylm)
    return ylm


def _assoc_legendre(l, m, x):
    """Compute P_l^m(x) using recurrence relation."""
    if m > l:
        return 0.0
    # Start with P_m^m
    pmm = 1.0
    if m > 0:
        somx2 = np.sqrt(1 - x * x)
        fact = 1.0
        for i in range(1, m + 1):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    # P_{m+1}^m
    pmm1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmm1
    # Recurrence
    pll = 0.0
    for ll in range(m + 2, l + 1):
        pll = (x * (2 * ll - 1) * pmm1 - (ll + m - 1) * pmm) / (ll - m)
        pmm = pmm1
        pmm1 = pll
    return pll


def main():
    log("=" * 65)
    log("SPONTANEOUS CRYSTALLISATION (vectorised LJ)")
    log("=" * 65)
    log(f"{N_PARTICLES} particles, box={BOX}, LJ eps={EPSILON}, sigma={SIGMA}")
    log(f"Anneal T={T_START} -> {T_END} over {N_STEPS} steps, dt={DT_MD}")

    # Initialise on loose grid
    rng = np.random.RandomState(42)
    n_side = int(np.ceil(N_PARTICLES ** (1 / 3)))
    spacing = BOX / n_side
    pos = []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if len(pos) < N_PARTICLES:
                    pos.append([ix * spacing + rng.uniform(0, 0.3 * spacing),
                                iy * spacing + rng.uniform(0, 0.3 * spacing),
                                iz * spacing + rng.uniform(0, 0.3 * spacing)])
    pos = np.array(pos[:N_PARTICLES])
    vel = rng.randn(N_PARTICLES, 3) * np.sqrt(T_START)

    # Benchmark
    t0 = time.time()
    forces, pe = lj_forces_vectorised(pos, BOX, N_PARTICLES)
    log(f"Force benchmark: {time.time() - t0:.3f}s per call, PE={pe:.0f}")
    log(f"Estimated total: {(time.time()-t0)*N_STEPS/60:.0f} min")

    checkpoint_data = []
    check_idx = 0
    t_start = time.time()

    for step in range(N_STEPS):
        T = T_START + (T_END - T_START) * step / N_STEPS

        # Velocity Verlet
        vel += 0.5 * DT_MD * forces
        pos += DT_MD * vel
        pos %= BOX  # PBC
        forces, pe = lj_forces_vectorised(pos, BOX, N_PARTICLES)
        vel += 0.5 * DT_MD * forces

        # Thermostat every 100 steps
        if step % 100 == 0:
            KE = 0.5 * np.sum(vel ** 2)
            T_current = 2 * KE / (3 * N_PARTICLES)
            if T_current > 1e-10:
                vel *= np.sqrt(T / T_current)

        # Checkpoint
        if check_idx < len(CHECKPOINTS) and T <= CHECKPOINTS[check_idx] + 0.005:
            log(f"T={CHECKPOINTS[check_idx]:.2f}: computing order parameters...")
            t_cp = time.time()

            # RDF
            g_r, bins = compute_rdf(pos, BOX, N_PARTICLES)
            r_mid = 0.5 * (bins[:-1] + bins[1:])
            # Find first peak position
            if len(g_r) > 5:
                peak_idx = np.argmax(g_r[:50])
                r_peak = float(r_mid[peak_idx])
                g_peak = float(g_r[peak_idx])
            else:
                r_peak = 0
                g_peak = 0

            # Steinhardt Q6 (sample 500 particles for speed)
            sample_idx = rng.choice(N_PARTICLES, size=min(500, N_PARTICLES), replace=False)
            pos_sample = pos[sample_idx]
            Q6 = compute_steinhardt_q(pos_sample, BOX, 6, n_neighbours=12)

            # If crystalline, compute Q4
            if Q6 > 0.3:
                Q4 = compute_steinhardt_q(pos_sample, BOX, 4, n_neighbours=12)
            else:
                Q4 = 0.0

            # Structure identification
            if Q6 > 0.5:
                if abs(Q4 - 0.19) < 0.06:
                    structure = "FCC"
                elif abs(Q4 - 0.097) < 0.04:
                    structure = "HCP"
                else:
                    structure = f"CRYSTAL (Q4={Q4:.3f})"
            elif Q6 > 0.3:
                structure = "PARTIAL ORDER"
            else:
                structure = "AMORPHOUS"

            cp_time = time.time() - t_cp
            log(f"  Q4={Q4:.4f}, Q6={Q6:.4f}, PE={pe:.0f}, g_peak={g_peak:.2f} "
                f"at r={r_peak:.3f} -> {structure} ({cp_time:.1f}s)")

            checkpoint_data.append({
                'T': float(CHECKPOINTS[check_idx]),
                'Q4': Q4, 'Q6': Q6,
                'PE': float(pe),
                'g_peak': g_peak, 'r_peak': r_peak,
                'structure': structure,
                'step': step,
            })
            check_idx += 1

        if step % 20000 == 0 and step > 0:
            elapsed = time.time() - t_start
            eta = elapsed / step * (N_STEPS - step)
            log(f"  Step {step}/{N_STEPS}, T={T:.3f}, "
                f"elapsed={elapsed / 60:.1f}min, ETA={eta / 60:.1f}min")

    elapsed = time.time() - t_start
    log(f"\nAnnealing complete: {elapsed / 60:.1f} min")

    # Final structure
    log("\nCRYSTALLISATION TRAJECTORY:")
    for cp in checkpoint_data:
        log(f"  T={cp['T']:.2f}: Q6={cp['Q6']:.4f}, Q4={cp['Q4']:.4f} -> {cp['structure']}")

    final = checkpoint_data[-1] if checkpoint_data else {}
    log(f"\nFINAL VERDICT: {final.get('structure', 'UNKNOWN')}")

    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'spontaneous_crystallisation',
                     'n_particles': N_PARTICLES, 'box': BOX,
                     'n_steps': N_STEPS, 'dt': DT_MD,
                     'elapsed_minutes': round(elapsed / 60, 1)},
        'checkpoints': checkpoint_data,
        'verdict': final.get('structure', 'UNKNOWN'),
    }
    with open('results/spontaneous_crystallisation.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("Saved to results/spontaneous_crystallisation.json")


if __name__ == '__main__':
    main()
