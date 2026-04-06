#!/usr/bin/env python3
"""
Icosahedral Excitation Test
=============================
Test whether a localised Gaussian excitation on an FCC lattice develops
icosahedral angular symmetry as it propagates outward.

FCC N=20 (32,000 nodes), O(3) vector field, nonlinear wave equation.
Measures angular energy distribution in radial shells at multiple time steps.
12 angular peaks = icosahedral/cuboctahedral symmetry (FCC expectation).
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json
import math
import time
import os
from datetime import datetime


# ======================================================================
# CONFIGURATION
# ======================================================================

N = 20
A_LATTICE = 1.0
DT = 0.005
C_SQ = 1.0
DAMPING = 5e-6
LAMBDA = -8.005
MU = 0.005 * (-8.005) / (-6.875)
TOTAL_STEPS = 30000
GAUSS_AMP = 3.0
GAUSS_WIDTH = 2.0

MEASUREMENT_STEPS = [10000, 15000, 20000, 25000, 30000]

SHELLS = [
    (2.5, 3.5, "near"),
    (4.5, 5.5, "mid"),
    (7.5, 8.5, "far"),
]

N_THETA_BINS = 12
N_PHI_BINS = 24

RESULTS_DIR = os.path.join("lattice_project", "results")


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


def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


# ======================================================================
# LATTICE CONSTRUCTION (matches phase3_vector.py exactly)
# ======================================================================

def build_fcc_lattice(N_cells):
    """Build FCC lattice with periodic boundaries."""
    a = A_LATTICE
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
    ix, iy, iz = np.mgrid[0:N_cells, 0:N_cells, 0:N_cells]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N_cells * a

    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)

    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        neighbours.append(nbs)

    return positions, neighbours, N_nodes, box


def build_laplacian(neighbours, N_nodes):
    """Build sparse Laplacian in CSR format."""
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


# ======================================================================
# PERIODIC DISTANCE
# ======================================================================

def periodic_displacement(pos, centre, box):
    """Compute displacement vector from centre to pos with periodic wrapping."""
    d = pos - centre
    d = d - box * np.round(d / box)
    return d


def periodic_distance_from_centre(positions, centre, box):
    """Compute periodic distance of every node from centre."""
    d = positions - centre[np.newaxis, :]
    d = d - box * np.round(d / box)
    return np.sqrt(np.sum(d * d, axis=1)), d


# ======================================================================
# ANGULAR PROFILE ANALYSIS
# ======================================================================

def analyse_angular_profile(positions, centre, box, energy, r_min, r_max, shell_name):
    """
    For nodes in radial shell [r_min, r_max], bin energy by (theta, phi)
    and find angular peaks.
    """
    dists, displ = periodic_distance_from_centre(positions, centre, box)
    mask = (dists >= r_min) & (dists < r_max)
    n_in_shell = int(np.sum(mask))

    if n_in_shell < 20:
        return {
            "shell": shell_name,
            "r_min": r_min, "r_max": r_max,
            "n_nodes_in_shell": n_in_shell,
            "status": "too_few_nodes",
            "n_peaks": 0,
            "peak_energy": 0.0,
            "trough_energy": 0.0,
            "peak_to_trough": 1.0,
            "classification": "insufficient_data",
            "peak_positions": [],
        }

    shell_energy = energy[mask]
    shell_displ = displ[mask]
    shell_dists = dists[mask]

    # Spherical coordinates
    theta = np.arccos(np.clip(shell_displ[:, 2] / shell_dists, -1.0, 1.0))
    phi = np.arctan2(shell_displ[:, 1], shell_displ[:, 0])
    phi = phi % (2 * np.pi)  # [0, 2*pi]

    # Bin edges
    theta_edges = np.linspace(0, np.pi, N_THETA_BINS + 1)
    phi_edges = np.linspace(0, 2 * np.pi, N_PHI_BINS + 1)

    # Bin indices
    theta_idx = np.clip(np.digitize(theta, theta_edges) - 1, 0, N_THETA_BINS - 1)
    phi_idx = np.clip(np.digitize(phi, phi_edges) - 1, 0, N_PHI_BINS - 1)

    # Build 2D angular energy map (mean energy per bin)
    ang_map = np.full((N_THETA_BINS, N_PHI_BINS), np.nan)
    ang_count = np.zeros((N_THETA_BINS, N_PHI_BINS), dtype=int)

    for k in range(len(shell_energy)):
        ti = theta_idx[k]
        pi_ = phi_idx[k]
        ang_count[ti, pi_] += 1
        if np.isnan(ang_map[ti, pi_]):
            ang_map[ti, pi_] = shell_energy[k]
        else:
            ang_map[ti, pi_] = ang_map[ti, pi_] + shell_energy[k]

    # Convert sum to mean
    valid = ang_count > 0
    ang_map[valid] = ang_map[valid] / ang_count[valid]

    # Fill empty bins with 0
    ang_map[~valid] = 0.0

    # Find local maxima (8-connected neighbours, with phi wrapping)
    peaks = []
    for ti in range(N_THETA_BINS):
        for pi_ in range(N_PHI_BINS):
            val = ang_map[ti, pi_]
            if val <= 0:
                continue
            is_peak = True
            for dti in [-1, 0, 1]:
                for dpi in [-1, 0, 1]:
                    if dti == 0 and dpi == 0:
                        continue
                    ni = ti + dti
                    nj = (pi_ + dpi) % N_PHI_BINS  # phi wraps
                    if ni < 0 or ni >= N_THETA_BINS:
                        continue
                    if ang_map[ni, nj] >= val:
                        is_peak = False
                        break
                if not is_peak:
                    break
            if is_peak:
                theta_c = 0.5 * (theta_edges[ti] + theta_edges[ti + 1])
                phi_c = 0.5 * (phi_edges[pi_] + phi_edges[pi_ + 1])
                peaks.append({
                    "theta": float(theta_c),
                    "phi": float(phi_c),
                    "theta_deg": float(np.degrees(theta_c)),
                    "phi_deg": float(np.degrees(phi_c)),
                    "energy": float(val),
                })

    # Statistics
    filled_vals = ang_map[valid]
    if len(filled_vals) == 0:
        median_e = 0.0
    else:
        median_e = float(np.median(filled_vals))

    # Significant peaks: energy > 2x median
    if median_e > 0:
        sig_peaks = [p for p in peaks if p["energy"] > 2.0 * median_e]
    else:
        sig_peaks = peaks

    n_sig = len(sig_peaks)

    # Peak and trough
    if sig_peaks:
        peak_energy = max(p["energy"] for p in sig_peaks)
    else:
        peak_energy = float(np.max(filled_vals)) if len(filled_vals) > 0 else 0.0

    if len(filled_vals) > 0:
        trough_energy = float(np.min(filled_vals[filled_vals > 0])) if np.any(filled_vals > 0) else 0.0
    else:
        trough_energy = 0.0

    ratio = peak_energy / trough_energy if trough_energy > 0 else float('inf')

    # Classification
    if n_sig == 12:
        classification = "icosahedral/cuboctahedral"
    elif 11 <= n_sig <= 13:
        classification = "near_icosahedral"
    elif n_sig == 8:
        classification = "cubic"
    elif n_sig == 6:
        classification = "octahedral"
    elif n_sig == 14:
        classification = "BCC-like"
    elif n_sig <= 3:
        classification = "isotropic_or_weak"
    else:
        classification = "other_%d_peaks" % n_sig

    return {
        "shell": shell_name,
        "r_min": float(r_min),
        "r_max": float(r_max),
        "n_nodes_in_shell": n_in_shell,
        "status": "ok",
        "n_peaks": n_sig,
        "n_peaks_raw": len(peaks),
        "peak_energy": float(peak_energy),
        "trough_energy": float(trough_energy),
        "peak_to_trough": float(ratio) if not math.isinf(ratio) else None,
        "median_energy": float(median_e),
        "classification": classification,
        "peak_positions": sig_peaks,
        "angular_map_filled_bins": int(np.sum(valid)),
        "angular_map_total_bins": N_THETA_BINS * N_PHI_BINS,
    }


# ======================================================================
# MAIN
# ======================================================================

def main():
    log("=" * 65)
    log("ICOSAHEDRAL EXCITATION TEST")
    log("=" * 65)
    log("FCC N=%d, nodes=%d" % (N, 4 * N**3))
    log("lambda=%.4f, mu=%.6f" % (LAMBDA, MU))
    log("dt=%.4f, c^2=%.1f, damping=%.1e" % (DT, C_SQ, DAMPING))
    log("Gaussian: A=%.1f, w=%.1f" % (GAUSS_AMP, GAUSS_WIDTH))
    log("Steps=%d, measurements at %s" % (TOTAL_STEPS, MEASUREMENT_STEPS))
    log("")

    # -- Build lattice --
    log("Building FCC lattice...")
    t0 = time.time()
    positions, neighbours, N_nodes, box = build_fcc_lattice(N)
    log("  %d nodes, box=%.1f, %.1fs" % (N_nodes, box, time.time() - t0))

    log("Building sparse Laplacian...")
    t0 = time.time()
    L = build_laplacian(neighbours, N_nodes)
    log("  nnz=%d, %.1fs" % (L.nnz, time.time() - t0))

    # -- Find centre node --
    box_centre = np.array([N * A_LATTICE / 2.0] * 3)
    dists_to_centre, _ = periodic_distance_from_centre(positions, box_centre, box)
    centre_idx = int(np.argmin(dists_to_centre))
    centre_pos = positions[centre_idx]
    log("Centre node: index=%d, pos=(%.3f, %.3f, %.3f)" %
        (centre_idx, centre_pos[0], centre_pos[1], centre_pos[2]))
    log("  Distance from box centre: %.6f" % dists_to_centre[centre_idx])
    log("")

    # -- Initial condition: Gaussian excitation --
    log("Setting Gaussian initial condition...")
    dists_periodic, _ = periodic_distance_from_centre(positions, centre_pos, box)
    gaussian = GAUSS_AMP * np.exp(-dists_periodic**2 / (2.0 * GAUSS_WIDTH**2))
    ux = gaussian.copy()
    uy = gaussian.copy()
    uz = gaussian.copy()
    ux_prev = ux.copy()
    uy_prev = uy.copy()
    uz_prev = uz.copy()

    log("  Max initial amplitude: %.6f at centre" % gaussian[centre_idx])
    log("  Nodes with amplitude > 0.1: %d" % np.sum(gaussian > 0.1))
    log("")

    # -- Evolution --
    log("Starting evolution: %d steps" % TOTAL_STEPS)
    dt2 = DT * DT
    lam = LAMBDA
    mu = MU

    measurement_results = {}
    snapshots = []
    t_start = time.time()

    measurement_set = set(MEASUREMENT_STEPS)

    for step in range(1, TOTAL_STEPS + 1):
        # |u|^2 at each node
        u_sq = ux * ux + uy * uy + uz * uz

        # Nonlinear factor: lambda*|u|^2 + mu*|u|^4
        nl = lam * u_sq + mu * (u_sq * u_sq)

        # Verlet integration (matches phase3_vector.py)
        ux_next = 2 * ux - ux_prev + dt2 * (C_SQ * L.dot(ux) + nl * ux) - DAMPING * (ux - ux_prev)
        uy_next = 2 * uy - uy_prev + dt2 * (C_SQ * L.dot(uy) + nl * uy) - DAMPING * (uy - uy_prev)
        uz_next = 2 * uz - uz_prev + dt2 * (C_SQ * L.dot(uz) + nl * uz) - DAMPING * (uz - uz_prev)

        ux_prev, ux = ux, ux_next
        uy_prev, uy = uy, uy_next
        uz_prev, uz = uz, uz_next

        # Stability check every 5000 steps
        if step % 5000 == 0:
            mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
            rms = float(np.sqrt(np.mean(ux**2 + uy**2 + uz**2)))
            elapsed = time.time() - t_start
            rate = step / elapsed
            eta = (TOTAL_STEPS - step) / rate
            log("  Step %d/%d: max=%.6f, rms=%.6f, %.1f steps/s, ETA %.0fs" %
                (step, TOTAL_STEPS, mx, rms, rate, eta))
            if np.isnan(mx) or mx > 1e6:
                log("  *** UNSTABLE - aborting ***")
                break

        # Measurement
        if step in measurement_set:
            log("  --- Measurement at step %d ---" % step)
            energy = ux**2 + uy**2 + uz**2
            rms_field = float(np.sqrt(np.mean(energy)))
            centre_energy = float(energy[centre_idx])

            snap = {
                "step": step,
                "rms": rms_field,
                "centre_energy": centre_energy,
                "centre_ux": float(ux[centre_idx]),
                "centre_uy": float(uy[centre_idx]),
                "centre_uz": float(uz[centre_idx]),
                "max_energy": float(np.max(energy)),
            }
            snapshots.append(snap)
            log("    RMS=%.6f, centre_E=%.6e, max_E=%.6e" %
                (rms_field, centre_energy, np.max(energy)))

            shell_results = []
            for r_min, r_max, sname in SHELLS:
                result = analyse_angular_profile(
                    positions, centre_pos, box, energy, r_min, r_max, sname
                )
                shell_results.append(result)
                log("    Shell %s (r=%.1f-%.1f): %d nodes, %d peaks, ratio=%.2f -> %s" %
                    (sname, r_min, r_max,
                     result["n_nodes_in_shell"],
                     result["n_peaks"],
                     result["peak_to_trough"] if result["peak_to_trough"] is not None else 0.0,
                     result["classification"]))

            measurement_results[step] = {
                "snapshot": snap,
                "shells": shell_results,
            }

    total_time = time.time() - t_start
    log("")
    log("Evolution complete: %.1fs (%.0f steps/s)" %
        (total_time, TOTAL_STEPS / total_time))

    # -- Summary --
    log("")
    log("=" * 65)
    log("ANGULAR SYMMETRY RESULTS")
    log("=" * 65)
    log("")
    log("%-8s %-8s %-14s %-8s %-10s %-10s %s" %
        ("Step", "Shell", "r-range", "Peaks", "Pk Energy", "Ratio", "Classification"))
    log("-" * 80)

    for step in MEASUREMENT_STEPS:
        if step not in measurement_results:
            continue
        for sr in measurement_results[step]["shells"]:
            log("%-8d %-8s %.1f - %.1f     %-8d %-10.4e %-10.2f %s" %
                (step, sr["shell"],
                 sr["r_min"], sr["r_max"],
                 sr["n_peaks"],
                 sr["peak_energy"],
                 sr["peak_to_trough"] if sr["peak_to_trough"] is not None else 0.0,
                 sr["classification"]))
        log("")

    # -- Overall assessment --
    log("=" * 65)
    log("OVERALL ASSESSMENT")
    log("=" * 65)

    # Check step 20000 primarily
    ico_count = 0
    total_shells = 0
    all_peak_counts = []

    for step in MEASUREMENT_STEPS:
        if step not in measurement_results:
            continue
        for sr in measurement_results[step]["shells"]:
            total_shells += 1
            n_peaks = sr["n_peaks"]
            all_peak_counts.append(n_peaks)
            if 11 <= n_peaks <= 13:
                ico_count += 1

    if total_shells > 0:
        ico_frac = ico_count / total_shells
    else:
        ico_frac = 0.0

    log("Shells with 11-13 peaks (icosahedral range): %d / %d (%.0f%%)" %
        (ico_count, total_shells, ico_frac * 100))
    log("All peak counts observed: %s" % sorted(set(all_peak_counts)))

    # FCC cuboctahedral expectation
    log("")
    log("FCC cuboctahedral expectation: 12 peaks along <110> directions")
    log("(These are the 12 nearest-neighbour directions in FCC)")

    # Step 20000 detail
    if 20000 in measurement_results:
        log("")
        log("Detail at step 20000 (primary measurement):")
        for sr in measurement_results[20000]["shells"]:
            log("  %s shell: %d significant peaks" % (sr["shell"], sr["n_peaks"]))
            if sr["n_peaks"] > 0 and sr["n_peaks"] <= 20:
                for p in sr["peak_positions"]:
                    log("    theta=%.1f deg, phi=%.1f deg, E=%.4e" %
                        (p["theta_deg"], p["phi_deg"], p["energy"]))

    if ico_frac > 0.5:
        verdict = "POSITIVE: excitation shows icosahedral/cuboctahedral symmetry"
    elif ico_frac > 0.2:
        verdict = "PARTIAL: some shells show icosahedral symmetry"
    elif any(11 <= c <= 13 for c in all_peak_counts):
        verdict = "WEAK: occasional icosahedral signature"
    else:
        modal = max(set(all_peak_counts), key=all_peak_counts.count) if all_peak_counts else 0
        verdict = "NEGATIVE: dominant peak count is %d, not 12" % modal

    log("")
    log("VERDICT: %s" % verdict)
    log("")

    # -- Save results --
    output = {
        "metadata": {
            "date": datetime.now().isoformat(),
            "experiment": "icosahedral_excitation",
            "lattice_type": "FCC",
            "N_cells": N,
            "N_nodes": N_nodes,
            "lattice_constant": A_LATTICE,
            "box_size": float(box),
            "dt": DT,
            "c_sq": C_SQ,
            "damping": DAMPING,
            "lambda": LAMBDA,
            "mu": float(MU),
            "total_steps": TOTAL_STEPS,
            "gaussian_amplitude": GAUSS_AMP,
            "gaussian_width": GAUSS_WIDTH,
            "centre_node_index": centre_idx,
            "centre_node_pos": centre_pos.tolist(),
            "n_theta_bins": N_THETA_BINS,
            "n_phi_bins": N_PHI_BINS,
            "elapsed_seconds": round(total_time, 1),
        },
        "snapshots": snapshots,
        "measurements": {},
        "summary": {
            "ico_shell_count": ico_count,
            "total_shells": total_shells,
            "ico_fraction": float(ico_frac),
            "all_peak_counts": sorted(set(all_peak_counts)),
            "verdict": verdict,
        },
    }

    for step_key, mdata in measurement_results.items():
        output["measurements"]["step_%d" % step_key] = {
            "snapshot": mdata["snapshot"],
            "shells": mdata["shells"],
        }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "icosahedral_excitation.json")
    with open(out_path, "w") as f:
        json.dump(clean_for_json(output), f, indent=2, cls=NumpyEncoder)
    log("Results saved to %s" % out_path)
    log("Done.")


if __name__ == "__main__":
    main()
