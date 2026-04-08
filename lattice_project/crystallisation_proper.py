#!/usr/bin/env python3
"""
SPONTANEOUS CRYSTALLISATION — Proper LJ MD simulation.
Melt FCC -> liquid -> anneal -> observe recrystallisation.
All forces numpy-vectorised via cKDTree pair arrays.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import lpmv
import json, time, os
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────
N_PARTICLES = 4000
DENSITY = 0.8  # LJ reduced units (below melting ~0.96, above freezing ~0.94 at T~0.7)
BOX = (N_PARTICLES / DENSITY) ** (1.0 / 3.0)  # ~17.1
EPSILON = 1.0
SIGMA = 1.0
CUTOFF = 2.5 * SIGMA
DT = 0.002  # small for stability
TREE_REBUILD = 20  # rebuild cKDTree every N steps
THERMOSTAT_INTERVAL = 50

# Phase durations
MELT_STEPS = 20000
EQUIL_STEPS = 20000
ANNEAL_STEPS = 200000
FREEZE_STEPS = 50000
TOTAL_STEPS = MELT_STEPS + EQUIL_STEPS + ANNEAL_STEPS + FREEZE_STEPS

# Temperatures
T_MELT = 3.0
T_EQUIL = 1.5
T_ANNEAL_START = 1.5
T_ANNEAL_END = 0.3
T_FREEZE = 0.3

CHECKPOINT_INTERVAL = 10000  # during anneal and freeze


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Initial FCC configuration ────────────────────────────────────────────

def build_fcc_config(N_target, box):
    """Build FCC crystal configuration with ~N_target atoms in cubic box."""
    a_fcc = box / round((N_target / 4) ** (1.0 / 3.0))  # lattice constant
    n_cells = int(round(box / a_fcc))
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) * a_fcc

    positions = []
    for ix in range(n_cells):
        for iy in range(n_cells):
            for iz in range(n_cells):
                origin = np.array([ix, iy, iz]) * a_fcc
                for b in basis:
                    positions.append(origin + b)

    positions = np.array(positions[:N_target])
    # Small random perturbation to break perfect symmetry
    rng = np.random.RandomState(42)
    positions += rng.uniform(-0.05 * a_fcc, 0.05 * a_fcc, positions.shape)
    positions %= box
    return positions


# ── Vectorised LJ forces ─────────────────────────────────────────────────

def compute_forces(pos, box, N, tree=None):
    """Fully vectorised LJ forces using cKDTree pair arrays."""
    if tree is None:
        tree = cKDTree(pos, boxsize=box)

    pairs = tree.query_pairs(CUTOFF, output_type='ndarray')

    forces = np.zeros_like(pos)
    pe = 0.0

    if len(pairs) == 0:
        return forces, pe, tree

    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]

    # Displacement vectors with minimum image convention
    dr = pos[j_idx] - pos[i_idx]
    dr -= box * np.round(dr / box)

    r2 = np.sum(dr * dr, axis=1)

    # Filter out extremely close pairs (numerical safety)
    safe = r2 > 0.16  # r > 0.4 sigma
    dr = dr[safe]
    r2 = r2[safe]
    i_idx = i_idx[safe]
    j_idx = j_idx[safe]

    # LJ computation (fully vectorised)
    r2i = SIGMA ** 2 / r2
    r6i = r2i * r2i * r2i
    r12i = r6i * r6i

    # Force: F = 24*eps*(2*r12 - r6)/r^2 * dr
    f_scalar = 24.0 * EPSILON * (2.0 * r12i - r6i) / r2
    fv = f_scalar[:, np.newaxis] * dr

    # Accumulate with bincount (vectorised scatter-add)
    for d in range(3):
        forces[:, d] += np.bincount(i_idx, weights=fv[:, d], minlength=N)
        forces[:, d] -= np.bincount(j_idx, weights=fv[:, d], minlength=N)

    pe = float(np.sum(4.0 * EPSILON * (r12i - r6i)))

    return forces, pe, tree


# ── Radial distribution function ─────────────────────────────────────────

def compute_rdf(pos, box, N, n_bins=200, r_max=3.0):
    """Compute g(r) via numpy histogram."""
    tree = cKDTree(pos, boxsize=box)
    pairs = tree.query_pairs(r_max, output_type='ndarray')

    if len(pairs) == 0:
        bins = np.linspace(0.5, r_max, n_bins + 1)
        return np.zeros(n_bins), bins

    dr = pos[pairs[:, 1]] - pos[pairs[:, 0]]
    dr -= box * np.round(dr / box)
    distances = np.sqrt(np.sum(dr * dr, axis=1))

    bins = np.linspace(0.5, r_max, n_bins + 1)
    hist, _ = np.histogram(distances, bins=bins)

    r_mid = 0.5 * (bins[:-1] + bins[1:])
    dr_bin = bins[1] - bins[0]
    rho = N / box ** 3
    shell_vol = 4.0 * np.pi * r_mid ** 2 * dr_bin
    norm = 0.5 * N * rho * shell_vol
    g_r = hist.astype(float) / np.maximum(norm, 1e-10)

    return g_r, bins


# ── Steinhardt order parameters ──────────────────────────────────────────

def compute_steinhardt(pos, box, l_val, n_nb=12):
    """Compute Steinhardt Q_l using scipy.special.lpmv for Legendre polynomials."""
    N = len(pos)
    tree = cKDTree(pos, boxsize=box)
    _, indices = tree.query(pos, k=n_nb + 1)  # +1 for self

    q_local = np.zeros(N)

    for i in range(N):
        nbs = indices[i, 1:]  # skip self
        q_lm = np.zeros(2 * l_val + 1, dtype=complex)
        n_bonds = 0

        for j in nbs:
            dr = pos[j] - pos[i]
            dr -= box * np.round(dr / box)
            r = np.sqrt(np.dot(dr, dr))
            if r < 1e-10:
                continue

            cos_theta = np.clip(dr[2] / r, -1.0, 1.0)
            phi = np.arctan2(dr[1], dr[0])

            for m in range(-l_val, l_val + 1):
                abs_m = abs(m)
                # Associated Legendre polynomial via scipy
                plm = float(lpmv(abs_m, l_val, cos_theta))

                # Normalisation factor
                from math import factorial
                norm = np.sqrt((2 * l_val + 1) / (4 * np.pi) *
                               factorial(l_val - abs_m) / factorial(l_val + abs_m))

                ylm = norm * plm * np.exp(1j * abs_m * phi)
                if m < 0:
                    ylm = (-1) ** abs_m * np.conj(ylm)

                q_lm[m + l_val] += ylm
                n_bonds += 1

        if n_bonds > 0:
            q_lm /= (n_bonds / (2 * l_val + 1))  # per bond, per m
            q_local[i] = np.sqrt(4 * np.pi / (2 * l_val + 1) *
                                 np.sum(np.abs(q_lm) ** 2))

    Q_global = float(np.mean(q_local))
    return Q_global, q_local


# ── Main simulation ──────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("SPONTANEOUS CRYSTALLISATION (proper MD)")
    log("=" * 65)
    log(f"N={N_PARTICLES}, box={BOX:.2f}, density={DENSITY}")
    log(f"dt={DT}, cutoff={CUTOFF}")
    log(f"Phases: melt({MELT_STEPS}) + equil({EQUIL_STEPS}) + "
        f"anneal({ANNEAL_STEPS}) + freeze({FREEZE_STEPS})")
    log(f"Total: {TOTAL_STEPS} steps")

    os.makedirs('results', exist_ok=True)

    # Initial FCC configuration
    log("\nBuilding initial FCC configuration...")
    pos = build_fcc_config(N_PARTICLES, BOX)
    log(f"  {len(pos)} particles in box {BOX:.2f}")

    rng = np.random.RandomState(123)
    vel = rng.randn(N_PARTICLES, 3) * np.sqrt(T_MELT)

    # Initial forces
    forces, pe, tree = compute_forces(pos, BOX, N_PARTICLES)
    log(f"  Initial PE = {pe:.1f}")

    # Force benchmark
    t0 = time.time()
    _, _, _ = compute_forces(pos, BOX, N_PARTICLES)
    dt_force = time.time() - t0
    log(f"  Force time: {dt_force:.4f}s")
    log(f"  Estimated total: {dt_force * TOTAL_STEPS / TREE_REBUILD / 60:.0f} min "
        f"(tree rebuilt every {TREE_REBUILD} steps)")

    checkpoint_data = []
    t_start = time.time()
    tree_step = 0

    for step in range(TOTAL_STEPS):
        # Determine current phase and temperature
        if step < MELT_STEPS:
            phase = "MELT"
            T_target = T_MELT
        elif step < MELT_STEPS + EQUIL_STEPS:
            phase = "EQUIL"
            T_target = T_EQUIL
        elif step < MELT_STEPS + EQUIL_STEPS + ANNEAL_STEPS:
            phase = "ANNEAL"
            frac = (step - MELT_STEPS - EQUIL_STEPS) / ANNEAL_STEPS
            T_target = T_ANNEAL_START + (T_ANNEAL_END - T_ANNEAL_START) * frac
        else:
            phase = "FREEZE"
            T_target = T_FREEZE

        # Velocity Verlet: half-step velocity
        vel += 0.5 * DT * forces

        # Update positions
        pos += DT * vel
        pos %= BOX  # PBC

        # Rebuild tree periodically
        tree_step += 1
        if tree_step >= TREE_REBUILD:
            tree = cKDTree(pos, boxsize=BOX)
            tree_step = 0
        else:
            tree = None  # force will rebuild

        # New forces
        forces, pe, tree_new = compute_forces(pos, BOX, N_PARTICLES, tree)
        if tree is None:
            tree = tree_new

        # Half-step velocity
        vel += 0.5 * DT * forces

        # Thermostat
        if step % THERMOSTAT_INTERVAL == 0:
            KE = 0.5 * np.sum(vel ** 2)
            T_current = 2.0 * KE / (3.0 * N_PARTICLES)
            if T_current > 1e-10:
                vel *= np.sqrt(T_target / T_current)

        # Checkpoints during anneal and freeze
        in_checkpoint_phase = (phase == "ANNEAL" or phase == "FREEZE")
        is_checkpoint = (step % CHECKPOINT_INTERVAL == 0) and step > 0
        is_phase_boundary = (step == MELT_STEPS or
                             step == MELT_STEPS + EQUIL_STEPS or
                             step == MELT_STEPS + EQUIL_STEPS + ANNEAL_STEPS)

        if (in_checkpoint_phase and is_checkpoint) or is_phase_boundary:
            KE = 0.5 * np.sum(vel ** 2)
            T_meas = 2.0 * KE / (3.0 * N_PARTICLES)

            # RDF
            g_r, bins = compute_rdf(pos, BOX, N_PARTICLES)
            r_mid = 0.5 * (bins[:-1] + bins[1:])

            # Find peaks in g(r)
            peaks = []
            for i in range(2, len(g_r) - 2):
                if g_r[i] > g_r[i - 1] and g_r[i] > g_r[i + 1] and g_r[i] > 1.5:
                    peaks.append((float(r_mid[i]), float(g_r[i])))

            # Coordination number: neighbours within r=1.3
            tree_coord = cKDTree(pos, boxsize=BOX)
            coord_counts = [len(tree_coord.query_ball_point(pos[i], 1.3 * SIGMA)) - 1
                            for i in range(min(500, N_PARTICLES))]
            avg_coord = float(np.mean(coord_counts))

            # FCC signature: peaks near r/sigma = 1.0, 1.41, 1.73
            fcc_peaks = [p for p in peaks if abs(p[0] - 1.0) < 0.1]
            fcc_peaks += [p for p in peaks if abs(p[0] - 1.41) < 0.1]
            fcc_peaks += [p for p in peaks if abs(p[0] - 1.73) < 0.1]

            elapsed = time.time() - t_start
            eta = elapsed / max(step, 1) * (TOTAL_STEPS - step)

            log(f"  Step {step:>6} [{phase:>6}] T={T_meas:.3f} PE={pe:.0f} "
                f"coord={avg_coord:.1f} peaks={len(peaks)} "
                f"FCC_peaks={len(fcc_peaks)} "
                f"({elapsed / 60:.0f}min, ETA {eta / 60:.0f}min)")

            checkpoint_data.append({
                'step': step, 'phase': phase,
                'T_target': float(T_target), 'T_measured': float(T_meas),
                'PE': float(pe), 'avg_coord': avg_coord,
                'n_peaks': len(peaks), 'n_fcc_peaks': len(fcc_peaks),
                'peaks': peaks[:10],  # top 10
            })

        # Progress logging
        if step % 50000 == 0 and step > 0:
            elapsed = time.time() - t_start
            log(f"  Progress: step {step}/{TOTAL_STEPS}, "
                f"{elapsed / 60:.1f}min elapsed")

    total_time = time.time() - t_start
    log(f"\nSimulation complete: {total_time / 60:.1f} min")

    # ── Final analysis: Steinhardt Q6 and Q4 ──
    log("\nComputing Steinhardt order parameters on final configuration...")
    log("  (sampling 500 particles for speed)")

    # Sample particles for Steinhardt (full computation is slow)
    sample_size = min(500, N_PARTICLES)
    sample_idx = np.random.RandomState(0).choice(N_PARTICLES, sample_size, replace=False)
    pos_sample = pos[sample_idx]

    t0 = time.time()
    Q6, q6_local = compute_steinhardt(pos_sample, BOX, 6, n_nb=12)
    log(f"  Q6 = {Q6:.4f} ({time.time() - t0:.1f}s)")

    structure = "AMORPHOUS"
    Q4 = 0.0

    if Q6 > 0.3:
        t0 = time.time()
        Q4, q4_local = compute_steinhardt(pos_sample, BOX, 4, n_nb=12)
        log(f"  Q4 = {Q4:.4f} ({time.time() - t0:.1f}s)")

        if Q6 > 0.4:
            if abs(Q4 - 0.19) < 0.06:
                structure = "FCC"
            elif abs(Q4 - 0.097) < 0.04:
                structure = "HCP"
            elif abs(Q4 - 0.036) < 0.02:
                structure = "BCC"
            else:
                structure = f"CRYSTAL (Q4={Q4:.3f})"
        else:
            structure = "PARTIAL ORDER"
    else:
        log("  Q6 < 0.3: no crystalline order detected")

    log(f"\nFINAL RESULT: {structure}")
    log(f"  Q6 = {Q6:.4f} (threshold 0.4)")
    log(f"  Q4 = {Q4:.4f}")

    # Final RDF
    g_r_final, bins_final = compute_rdf(pos, BOX, N_PARTICLES)
    r_mid_final = 0.5 * (bins_final[:-1] + bins_final[1:])
    final_peaks = []
    for i in range(2, len(g_r_final) - 2):
        if (g_r_final[i] > g_r_final[i - 1] and g_r_final[i] > g_r_final[i + 1]
                and g_r_final[i] > 1.5):
            final_peaks.append((float(r_mid_final[i]), float(g_r_final[i])))

    log(f"  Final g(r) peaks: {len(final_peaks)}")
    for r, g in final_peaks[:5]:
        log(f"    r={r:.3f}, g(r)={g:.2f}")

    # Save
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'spontaneous_crystallisation_proper',
            'n_particles': N_PARTICLES, 'box': float(BOX),
            'density': DENSITY, 'dt': DT,
            'total_steps': TOTAL_STEPS,
            'elapsed_minutes': round(total_time / 60, 1),
        },
        'protocol': {
            'melt': {'steps': MELT_STEPS, 'T': T_MELT},
            'equil': {'steps': EQUIL_STEPS, 'T': T_EQUIL},
            'anneal': {'steps': ANNEAL_STEPS, 'T_start': T_ANNEAL_START, 'T_end': T_ANNEAL_END},
            'freeze': {'steps': FREEZE_STEPS, 'T': T_FREEZE},
        },
        'checkpoints': checkpoint_data,
        'final_analysis': {
            'Q6': Q6, 'Q4': Q4, 'structure': structure,
            'g_r_peaks': final_peaks[:10],
        },
        'verdict': structure,
    }

    with open('results/spontaneous_crystallisation.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("Saved to results/spontaneous_crystallisation.json")


if __name__ == '__main__':
    main()
