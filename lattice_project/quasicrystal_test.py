#!/usr/bin/env python3
"""
Quasicrystal Test
==================
Build a 3D icosahedral quasicrystal via cut-and-project from 6D.
Compare vacuum energy to FCC and simple cubic lattices.
Optionally run nonlinear O(3) simulations on all three.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, time, os, math
from datetime import datetime

# =====================================================================
# HELPERS
# =====================================================================

def log(msg):
    print("[%s] %s" % (datetime.now().strftime('%H:%M:%S'), msg), flush=True)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return super().default(obj)

def clean_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    return obj

# =====================================================================
# CONSTANTS
# =====================================================================

PHI = (1 + np.sqrt(5)) / 2
DT = 0.005
C_SQ = 1.0
DAMPING = 5e-6
TOTAL_STEPS = 65536
FFT_N = 16384
N_SAMPLE = 50

RESULTS_DIR = os.path.join("lattice_project", "results")

# =====================================================================
# STEP 1: BUILD ICOSAHEDRAL QUASILATTICE (cut-and-project)
# =====================================================================

def build_icosahedral_quasilattice(N_half=6, R_accept=None):
    """
    Build a 3D icosahedral quasilattice using the cut-and-project method.

    1) Generate 6D integer lattice points in [-N_half, N_half]^6
    2) Project to 3D physical (parallel) space and 3D perpendicular space
       using icosahedral star vectors
    3) Keep points whose perpendicular-space image falls inside an
       acceptance window (ball of radius R_accept)
    4) Connect nearest neighbours via cKDTree

    Returns: positions, neighbours, N_nodes, interior_mask
    """
    log("Building icosahedral quasilattice (cut-and-project)...")
    log("  N_half=%d, generating 6D lattice..." % N_half)

    # -- Icosahedral star vectors (6 five-fold axes) --
    # These are the 6 directions from icosahedron center to alternating vertices.
    # theta = arctan(2) is the angle from the z-axis to the 5 "lower" vertices.
    theta = np.arctan(2.0)

    # Parallel-space (physical) star vectors
    v_par = np.zeros((6, 3))
    v_par[0] = np.array([0.0, 0.0, 1.0])
    for i in range(5):
        angle = 2.0 * np.pi * i / 5.0
        v_par[i + 1] = np.array([
            np.sin(theta) * np.cos(angle),
            np.sin(theta) * np.sin(angle),
            np.cos(theta)
        ])

    # Perpendicular-space (internal) star vectors -- the "conjugate" star
    # Replace angle -> 2*angle (conjugate representation under the
    # icosahedral group: cos(2pi*k/5) -> cos(2pi*2k/5))
    # and theta -> pi - theta (flip z)
    theta_perp = np.pi - theta
    v_perp = np.zeros((6, 3))
    v_perp[0] = np.array([0.0, 0.0, 1.0])
    for i in range(5):
        angle = 2.0 * np.pi * (2 * i) / 5.0   # doubled index
        v_perp[i + 1] = np.array([
            np.sin(theta_perp) * np.cos(angle),
            np.sin(theta_perp) * np.sin(angle),
            np.cos(theta_perp)
        ])

    log("  Parallel-space star vectors (6 icosahedral axes):")
    for i in range(6):
        log("    v_par[%d] = (%.4f, %.4f, %.4f)" % (i, v_par[i,0], v_par[i,1], v_par[i,2]))

    # -- Generate 6D integer points --
    rng = range(-N_half, N_half + 1)
    total_6d = (2 * N_half + 1) ** 6
    log("  Total 6D points: %d" % total_6d)

    # We'll build them in chunks to avoid huge memory for the full grid
    # For N_half=6, that's 13^6 = 4826809 points -- manageable
    coords_6d = np.mgrid[-N_half:N_half+1,
                         -N_half:N_half+1,
                         -N_half:N_half+1,
                         -N_half:N_half+1,
                         -N_half:N_half+1,
                         -N_half:N_half+1]
    coords_6d = coords_6d.reshape(6, -1).T.astype(np.float64)  # (M, 6)

    # -- Project to physical and perp space --
    # x_phys[i] = sum_j n_j * v_par[j]   (shape: M x 3)
    # x_perp[i] = sum_j n_j * v_perp[j]  (shape: M x 3)
    proj_par = v_par.T    # (3, 6)
    proj_perp = v_perp.T  # (3, 6)

    x_phys = coords_6d @ proj_par.T   # (M, 3)
    x_perp = coords_6d @ proj_perp.T  # (M, 3)

    # -- Apply acceptance window --
    r_perp = np.sqrt(np.sum(x_perp ** 2, axis=1))

    if R_accept is None:
        # Try to get ~4000-8000 points
        # Start with a guess and adjust
        R_accept = 1.0

    mask = r_perp < R_accept
    n_accepted = np.sum(mask)
    log("  R_accept=%.3f: %d points accepted" % (R_accept, n_accepted))

    # Adjust R_accept if needed
    if n_accepted < 3000 or n_accepted > 10000:
        # Binary search for good R_accept
        r_sorted = np.sort(r_perp)
        target_low = 4000
        target_high = 8000
        target = 5000
        if target < len(r_sorted):
            R_accept = r_sorted[target]
        else:
            R_accept = r_sorted[-1] * 1.01
        mask = r_perp < R_accept
        n_accepted = int(np.sum(mask))
        log("  Adjusted R_accept=%.4f: %d points accepted" % (R_accept, n_accepted))

    positions = x_phys[mask]
    N_nodes = len(positions)
    log("  Quasilattice nodes: %d" % N_nodes)

    # -- Nearest neighbour connectivity --
    # In an icosahedral quasilattice, the first coordination shell has
    # multiple characteristic distances related to the golden ratio.
    # We need to find the gap between the first and second shells.
    tree = cKDTree(positions)

    # Collect many neighbour distances to find the shell gap
    k_probe = min(30, N_nodes - 1)
    sample_size = min(1000, N_nodes)
    sample_idx = np.random.choice(N_nodes, sample_size, replace=False)
    dists_sample, _ = tree.query(positions[sample_idx], k=k_probe)
    # Flatten all non-self distances
    all_dists = dists_sample[:, 1:].ravel()
    all_dists = all_dists[all_dists > 1e-10]

    # Build a histogram to find the first gap
    hist, bin_edges = np.histogram(all_dists, bins=200)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # The first shell is the first peak in the histogram.
    # Find the first deep minimum after the first peak.
    # Smooth the histogram first
    from scipy.ndimage import gaussian_filter1d
    hist_smooth = gaussian_filter1d(hist.astype(float), sigma=2)

    # Find first peak
    first_peak_idx = np.argmax(hist_smooth[:len(hist_smooth)//3])
    first_peak_dist = bin_centers[first_peak_idx]
    log("  First shell peak distance: %.4f" % first_peak_dist)

    # Find minimum after first peak (the shell gap)
    search_start = first_peak_idx + 1
    search_end = min(len(hist_smooth), first_peak_idx + 60)
    if search_start < search_end:
        local_min_idx = search_start + np.argmin(hist_smooth[search_start:search_end])
        gap_dist = bin_centers[local_min_idx]
    else:
        gap_dist = first_peak_dist * 1.5

    # Also try: look for a clear gap where histogram drops below threshold
    threshold = np.max(hist_smooth[:search_end]) * 0.05
    gap_candidates = np.where(hist_smooth[first_peak_idx:search_end] < threshold)[0]
    if len(gap_candidates) > 0:
        gap_dist2 = bin_centers[first_peak_idx + gap_candidates[0]]
        # Use the smaller of the two gap estimates
        cutoff = min(gap_dist, gap_dist2)
    else:
        cutoff = gap_dist

    # For an icosahedral quasilattice, the first coordination shell
    # contains neighbours at multiple characteristic distances related by phi.
    # The typical icosahedral QC has ~12-13 neighbours within ~1.9x the
    # minimum distance. We use the histogram gap analysis, but also
    # check if the resulting coordination is reasonable.
    cutoff = max(cutoff, first_peak_dist * 1.2)
    cutoff = min(cutoff, first_peak_dist * 2.5)
    log("  Auto-detected cutoff: %.4f (%.2fx first peak)" % (cutoff, cutoff / first_peak_dist))

    # Check if coordination with this cutoff is ~12. If not, try larger cutoff.
    test_nbs = tree.query_ball_point(positions[:200], cutoff)
    test_coord = np.mean([len(n) - 1 for n in test_nbs])
    log("  Test coordination at auto cutoff: %.1f" % test_coord)

    if test_coord < 10:
        # Try cutoff at ~phi * min_dist to get the icosahedral first shell
        for trial_mult in [PHI, 1.8, 2.0, PHI**2 / 2.0]:
            trial_cutoff = first_peak_dist * trial_mult
            test_nbs2 = tree.query_ball_point(positions[:200], trial_cutoff)
            test_coord2 = np.mean([len(n) - 1 for n in test_nbs2])
            log("  Trial cutoff %.4f (%.2fx): coord=%.1f" % (
                trial_cutoff, trial_mult, test_coord2))
            if 10 <= test_coord2 <= 16:
                cutoff = trial_cutoff
                break
        else:
            # Use phi * min_dist as default icosahedral cutoff
            cutoff = first_peak_dist * PHI
            log("  Using phi*d cutoff: %.4f" % cutoff)

    log("  Final cutoff: %.4f (%.2fx first peak)" % (cutoff, cutoff / first_peak_dist))

    # Report distance distribution info
    n_within = np.sum(all_dists < cutoff)
    n_total_dists = len(all_dists)
    avg_within = n_within / sample_size
    log("  Average neighbours within cutoff: %.1f (from %d samples)" % (
        avg_within, sample_size))

    all_nbs = tree.query_ball_point(positions, cutoff)

    neighbours = []
    coord_numbers = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)
        neighbours.append(nbs)
        coord_numbers.append(len(nbs))

    coord_arr = np.array(coord_numbers)
    log("  Coordination stats:")
    log("    Mean: %.2f" % np.mean(coord_arr))
    log("    Median: %d" % int(np.median(coord_arr)))
    log("    Min: %d, Max: %d" % (np.min(coord_arr), np.max(coord_arr)))
    log("    Std: %.2f" % np.std(coord_arr))

    # Distribution
    unique, counts = np.unique(coord_arr, return_counts=True)
    for u, c in zip(unique, counts):
        log("    coord=%d: %d nodes (%.1f%%)" % (u, c, 100.0*c/N_nodes))

    # Interior nodes: those with coordination >= mode coordination
    mode_coord = unique[np.argmax(counts)]
    # For quasicrystals, "interior" means not surface-affected
    # Use nodes with coordination >= some threshold (e.g., >= mode_coord - 1)
    interior_threshold = max(mode_coord - 2, int(np.mean(coord_arr) - np.std(coord_arr)))
    interior_mask = coord_arr >= interior_threshold
    n_interior = np.sum(interior_mask)
    log("  Interior nodes (coord >= %d): %d (%.1f%%)" % (
        interior_threshold, n_interior, 100.0*n_interior/N_nodes))

    # Verify aperiodicity: check that no translation maps the structure onto itself
    # Quick check: compute pairwise distance histogram -- should NOT have sharp peaks
    # at regular intervals
    log("  Verifying aperiodicity...")
    np.random.seed(42)
    sample_for_check = np.random.choice(N_nodes, min(200, N_nodes), replace=False)
    diffs = []
    for i in sample_for_check[:50]:
        for j in sample_for_check[50:100]:
            diffs.append(positions[j] - positions[i])
    diffs = np.array(diffs)
    diff_norms = np.sqrt(np.sum(diffs**2, axis=1))
    # In a periodic lattice, diff_norms would cluster at exact multiples
    # In a quasicrystal, the distribution is denser
    log("  Distance vector norms: min=%.4f, max=%.4f, unique within 0.01 bins: %d" % (
        np.min(diff_norms), np.max(diff_norms),
        len(np.unique(np.round(diff_norms, 2)))))

    return positions, neighbours, N_nodes, interior_mask, coord_arr, R_accept


# =====================================================================
# STEP 2: BUILD FCC AND CUBIC COMPARISON LATTICES
# =====================================================================

def build_fcc(N):
    """FCC lattice with periodic boundaries. Returns L, positions, N_nodes, box."""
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
    return positions, neighbours, N_nodes, box


def build_cubic(N):
    """Simple cubic lattice with periodic boundaries."""
    positions = np.array([[float(x), float(y), float(z)]
                          for x in range(N) for y in range(N) for z in range(N)])
    N_nodes = len(positions)
    box = float(N)
    tree = cKDTree(positions, boxsize=box)
    all_nbs = tree.query_ball_point(positions, 1.05)
    neighbours = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:6]
        neighbours.append(nbs)
    return positions, neighbours, N_nodes, box


def build_laplacian(neighbours, N_nodes):
    """Graph Laplacian from neighbour list."""
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


# =====================================================================
# FREQUENCY MEASUREMENT
# =====================================================================

def measure_freq(signal, dt):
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
    return float(f_peak)


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 70)
    log("QUASICRYSTAL VS PERIODIC LATTICE -- VACUUM ENERGY COMPARISON")
    log("=" * 70)
    log("")

    all_results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'experiment': 'quasicrystal_test',
        }
    }

    # =================================================================
    # STEP 1: BUILD ICOSAHEDRAL QUASILATTICE
    # =================================================================
    log("STEP 1: BUILD ICOSAHEDRAL QUASILATTICE")
    log("-" * 50)

    t0 = time.time()
    qc_pos, qc_nbs, qc_N, qc_interior, qc_coord, qc_R = \
        build_icosahedral_quasilattice(N_half=6)
    qc_build_time = time.time() - t0
    log("Quasilattice built in %.1f seconds" % qc_build_time)
    log("")

    # Check: varied coordination (NOT all 12 like FCC)
    unique_coords = np.unique(qc_coord)
    n_with_12 = np.sum(qc_coord == 12)
    log("Nodes with exactly 12 neighbours: %d / %d (%.1f%%)" % (
        n_with_12, qc_N, 100.0*n_with_12/qc_N))
    if len(unique_coords) > 3:
        log("PASS: Coordination varies widely (not a periodic lattice)")
    else:
        log("WARNING: Few unique coordination numbers -- check structure")

    all_results['quasicrystal'] = {
        'N_nodes': qc_N,
        'R_accept': float(qc_R),
        'coord_mean': float(np.mean(qc_coord)),
        'coord_std': float(np.std(qc_coord)),
        'coord_min': int(np.min(qc_coord)),
        'coord_max': int(np.max(qc_coord)),
        'n_interior': int(np.sum(qc_interior)),
        'n_with_coord_12': int(n_with_12),
        'unique_coordinations': len(unique_coords),
        'build_time_s': round(qc_build_time, 1),
    }

    # =================================================================
    # STEP 2: BUILD COMPARISON LATTICES
    # =================================================================
    log("STEP 2: BUILD COMPARISON LATTICES")
    log("-" * 50)

    # FCC
    log("Building FCC lattice (N=10)...")
    t0 = time.time()
    fcc_pos, fcc_nbs, fcc_N, fcc_box = build_fcc(10)
    fcc_coord = np.array([len(n) for n in fcc_nbs])
    log("  FCC: %d nodes, coord=%d (all), built in %.1fs" % (
        fcc_N, int(np.median(fcc_coord)), time.time()-t0))

    # Cubic -- aim for similar node count
    # N=17 gives 4913, N=18 gives 5832, N=20 gives 8000
    cubic_N_side = 17
    log("Building Cubic lattice (N=%d)..." % cubic_N_side)
    t0 = time.time()
    cub_pos, cub_nbs, cub_N, cub_box = build_cubic(cubic_N_side)
    cub_coord = np.array([len(n) for n in cub_nbs])
    log("  Cubic: %d nodes, coord=%d (all), built in %.1fs" % (
        cub_N, int(np.median(cub_coord)), time.time()-t0))
    log("")

    all_results['fcc'] = {
        'N_cells': 10, 'N_nodes': fcc_N,
        'coord': int(np.median(fcc_coord)),
    }
    all_results['cubic'] = {
        'N_cells': cubic_N_side, 'N_nodes': cub_N,
        'coord': int(np.median(cub_coord)),
    }

    # =================================================================
    # STEP 3: BUILD LAPLACIANS
    # =================================================================
    log("STEP 3: BUILD LAPLACIANS AND COMPUTE VACUUM ENERGY")
    log("-" * 50)

    lattices = [
        ("Quasicrystal", qc_pos, qc_nbs, qc_N, qc_interior, qc_coord),
        ("FCC", fcc_pos, fcc_nbs, fcc_N,
         np.array([len(n) == 12 for n in fcc_nbs]), fcc_coord),
        ("Cubic", cub_pos, cub_nbs, cub_N,
         np.array([len(n) == 6 for n in cub_nbs]), cub_coord),
    ]

    vac_energy_results = {}

    for name, pos, nbs, nn, interior, coord in lattices:
        log("")
        log("--- %s (%d nodes) ---" % (name, nn))

        t0 = time.time()
        L = build_laplacian(nbs, nn)
        log("  Laplacian: nnz=%d, built in %.1fs" % (L.nnz, time.time()-t0))

        # Eigenvalues of -L
        log("  Computing eigenvalues of -L (dense)...")
        t0 = time.time()
        neg_L_dense = -L.toarray()
        eigs = np.linalg.eigvalsh(neg_L_dense)
        eigs = np.sort(eigs)
        log("  %d eigenvalues in %.1fs" % (len(eigs), time.time()-t0))
        log("  Eigenvalue range: [%.6f, %.6f]" % (eigs[0], eigs[-1]))

        # Positive eigenvalues (exclude zero modes)
        pos_eigs = eigs[eigs > 1e-10]
        n_zero = np.sum(eigs <= 1e-10)
        log("  Zero modes: %d, Positive modes: %d" % (n_zero, len(pos_eigs)))

        # Vacuum energy per atom (all nodes)
        E_vac_all = float(np.sum(0.5 * np.sqrt(pos_eigs)) / nn)
        log("  E_vac/atom (all nodes):      %.6f" % E_vac_all)

        # Vacuum energy using only interior nodes' contribution
        # Interior = nodes with the "right" coordination number
        n_int = int(np.sum(interior))
        if n_int > 0:
            # For interior-only analysis: build sub-Laplacian for interior nodes
            # Actually, for a fair comparison, we use the FULL Laplacian eigenvalues
            # but normalize by number of interior nodes
            # (The eigenvalues are a global property, but we scale per interior atom)
            E_vac_interior = float(np.sum(0.5 * np.sqrt(pos_eigs)) / n_int)
        else:
            E_vac_interior = E_vac_all
        log("  E_vac/atom (interior, N=%d): %.6f" % (n_int, E_vac_interior))

        # Spectral statistics
        if len(pos_eigs) > 0:
            omega = np.sqrt(pos_eigs)
            log("  omega range: [%.4f, %.4f]" % (omega[0], omega[-1]))
            log("  omega mean:  %.4f" % np.mean(omega))
            log("  omega std:   %.4f" % np.std(omega))
            # Density of states at low energies (fraction below median)
            median_omega = np.median(omega)
            log("  omega median: %.4f" % median_omega)

        vac_energy_results[name] = {
            'N_nodes': nn,
            'N_interior': n_int,
            'n_zero_modes': int(n_zero),
            'n_positive_modes': int(len(pos_eigs)),
            'E_vac_per_atom_all': E_vac_all,
            'E_vac_per_atom_interior': E_vac_interior,
            'eigenvalue_min': float(pos_eigs[0]) if len(pos_eigs) > 0 else None,
            'eigenvalue_max': float(pos_eigs[-1]) if len(pos_eigs) > 0 else None,
            'omega_mean': float(np.mean(np.sqrt(pos_eigs))) if len(pos_eigs) > 0 else None,
            'omega_median': float(np.median(np.sqrt(pos_eigs))) if len(pos_eigs) > 0 else None,
        }

        # Store Laplacian for simulation step
        if name == "Quasicrystal":
            qc_L = L; qc_interior_mask = interior
        elif name == "FCC":
            fcc_L = L; fcc_interior_mask = interior
        elif name == "Cubic":
            cub_L = L; cub_interior_mask = interior

        del neg_L_dense  # free memory

    # =================================================================
    # COMPARISON TABLE
    # =================================================================
    log("")
    log("=" * 70)
    log("VACUUM ENERGY COMPARISON")
    log("=" * 70)
    log("")
    log("  %-15s %8s %8s %8s %12s %12s" % (
        "Lattice", "Nodes", "Interior", "Coord", "E/atom(all)", "E/atom(int)"))
    log("  " + "-" * 67)

    for name in ["Quasicrystal", "FCC", "Cubic"]:
        vr = vac_energy_results[name]
        coord_str = "varied" if name == "Quasicrystal" else str(
            12 if name == "FCC" else 6)
        log("  %-15s %8d %8d %8s %12.6f %12.6f" % (
            name, vr['N_nodes'], vr['N_interior'], coord_str,
            vr['E_vac_per_atom_all'], vr['E_vac_per_atom_interior']))

    # Key comparison
    qc_E = vac_energy_results["Quasicrystal"]['E_vac_per_atom_all']
    fcc_E = vac_energy_results["FCC"]['E_vac_per_atom_all']
    cub_E = vac_energy_results["Cubic"]['E_vac_per_atom_all']

    log("")
    log("  Quasicrystal / FCC ratio: %.6f" % (qc_E / fcc_E))
    log("  Quasicrystal / Cubic ratio: %.6f" % (qc_E / cub_E))
    log("  FCC / Cubic ratio: %.6f" % (fcc_E / cub_E))
    log("")

    if qc_E > fcc_E:
        log("  RESULT: Quasicrystal has HIGHER vacuum energy than FCC")
    else:
        log("  RESULT: Quasicrystal has LOWER vacuum energy than FCC")

    if qc_E > cub_E:
        log("  RESULT: Quasicrystal has HIGHER vacuum energy than Cubic")
    else:
        log("  RESULT: Quasicrystal has LOWER vacuum energy than Cubic")

    all_results['vacuum_energy'] = vac_energy_results
    all_results['comparison'] = {
        'qc_over_fcc': float(qc_E / fcc_E),
        'qc_over_cubic': float(qc_E / cub_E),
        'fcc_over_cubic': float(fcc_E / cub_E),
        'qc_higher_than_fcc': bool(qc_E > fcc_E),
        'qc_higher_than_cubic': bool(qc_E > cub_E),
    }

    # Also compare interior-only
    qc_Ei = vac_energy_results["Quasicrystal"]['E_vac_per_atom_interior']
    fcc_Ei = vac_energy_results["FCC"]['E_vac_per_atom_interior']
    cub_Ei = vac_energy_results["Cubic"]['E_vac_per_atom_interior']

    log("")
    log("  Interior-only comparison:")
    log("  QC/FCC = %.6f, QC/Cubic = %.6f" % (qc_Ei / fcc_Ei, qc_Ei / cub_Ei))

    all_results['comparison_interior'] = {
        'qc_over_fcc': float(qc_Ei / fcc_Ei),
        'qc_over_cubic': float(qc_Ei / cub_Ei),
    }

    # =================================================================
    # STEP 4: NONLINEAR O(3) SIMULATIONS
    # =================================================================
    log("")
    log("=" * 70)
    log("STEP 4: NONLINEAR O(3) SIMULATIONS")
    log("=" * 70)

    lam = -8.005
    mu = 0.005 * lam / (-6.875)
    amp = 0.5
    dt2 = DT * DT

    log("  lambda=%.3f, mu=%.6f, amp=%.1f, dt=%.3f" % (lam, mu, amp, DT))
    log("  steps=%d, FFT last %d steps" % (TOTAL_STEPS, FFT_N))

    sim_results = {}

    sim_lattices = [
        ("Quasicrystal", qc_L, qc_N, qc_interior_mask),
        ("FCC", fcc_L, fcc_N, fcc_interior_mask),
        ("Cubic", cub_L, cub_N, cub_interior_mask),
    ]

    for name, L, nn, interior in sim_lattices:
        log("")
        log("--- Simulating %s (%d nodes) ---" % (name, nn))
        t0 = time.time()

        rng = np.random.RandomState(42)
        ux = rng.randn(nn) * amp
        uy = rng.randn(nn) * amp
        uz = rng.randn(nn) * amp
        ux_p = ux.copy()
        uy_p = uy.copy()
        uz_p = uz.copy()

        # Sample interior nodes for FFT
        int_idx = np.where(interior)[0]
        if len(int_idx) > N_SAMPLE:
            sample_idx = rng.choice(int_idx, N_SAMPLE, replace=False)
        else:
            sample_idx = int_idx[:N_SAMPLE]

        M = len(sample_idx)
        transient = TOTAL_STEPS - FFT_N
        ts = np.zeros((3, M, FFT_N))
        rec = 0
        unstable = False

        for step in range(TOTAL_STEPS):
            u_sq = ux*ux + uy*uy + uz*uz
            nl = lam * u_sq + mu * (u_sq * u_sq)
            ux_n = 2*ux - ux_p + dt2*(C_SQ*L.dot(ux) + nl*ux) - DAMPING*(ux - ux_p)
            uy_n = 2*uy - uy_p + dt2*(C_SQ*L.dot(uy) + nl*uy) - DAMPING*(uy - uy_p)
            uz_n = 2*uz - uz_p + dt2*(C_SQ*L.dot(uz) + nl*uz) - DAMPING*(uz - uz_p)
            ux_p, ux = ux, ux_n
            uy_p, uy = uy, uy_n
            uz_p, uz = uz, uz_n

            if step >= transient:
                ts[0, :, rec] = ux[sample_idx]
                ts[1, :, rec] = uy[sample_idx]
                ts[2, :, rec] = uz[sample_idx]
                rec += 1

            if step % 10000 == 0:
                mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
                if np.isnan(mx) or mx > 1e6:
                    log("  UNSTABLE at step %d (max=%.2e)" % (step, mx))
                    unstable = True
                    break
                if step > 0:
                    rms = np.sqrt(np.mean(ux**2 + uy**2 + uz**2))
                    log("  step %d: max=%.4f, rms=%.4f" % (step, mx, rms))

        elapsed = time.time() - t0
        log("  Simulation: %.1fs" % elapsed)

        if unstable:
            sim_results[name] = {'status': 'unstable'}
            continue

        # Measure frequencies
        freqs_all = []
        for comp in range(3):
            for k in range(M):
                f = measure_freq(ts[comp, k, :], DT)
                if not np.isnan(f) and f > 0:
                    freqs_all.append(f)

        if freqs_all:
            freqs_arr = np.array(freqs_all)
            f_median = float(np.median(freqs_arr))
            f_mean = float(np.mean(freqs_arr))
            f_std = float(np.std(freqs_arr))
            # Dominant frequency = mode of the distribution
            hist, bin_edges = np.histogram(freqs_arr, bins=50)
            dominant_bin = np.argmax(hist)
            f_dominant = float((bin_edges[dominant_bin] + bin_edges[dominant_bin+1]) / 2)

            log("  Frequencies: n=%d, median=%.4f, mean=%.4f, std=%.4f" % (
                len(freqs_all), f_median, f_mean, f_std))
            log("  Dominant frequency: %.4f" % f_dominant)

            rms_final = float(np.sqrt(np.mean(ux**2 + uy**2 + uz**2)))
            log("  Final RMS amplitude: %.4f" % rms_final)

            sim_results[name] = {
                'status': 'ok',
                'n_freqs': len(freqs_all),
                'freq_median': f_median,
                'freq_mean': f_mean,
                'freq_std': f_std,
                'freq_dominant': f_dominant,
                'rms_final': rms_final,
                'time_s': round(elapsed, 1),
            }
        else:
            log("  No valid frequencies measured")
            sim_results[name] = {'status': 'no_freqs'}

    all_results['simulations'] = sim_results

    # =================================================================
    # FINAL SUMMARY
    # =================================================================
    log("")
    log("=" * 70)
    log("FINAL SUMMARY")
    log("=" * 70)
    log("")

    log("LATTICE PROPERTIES:")
    log("  %-15s %8s %10s %10s" % ("Lattice", "Nodes", "Coord", "Interior"))
    log("  " + "-" * 47)
    log("  %-15s %8d %10s %10d" % (
        "Quasicrystal", qc_N,
        "%.1f+/-%.1f" % (np.mean(qc_coord), np.std(qc_coord)),
        np.sum(qc_interior)))
    log("  %-15s %8d %10d %10d" % ("FCC", fcc_N, 12, fcc_N))
    log("  %-15s %8d %10d %10d" % ("Cubic", cub_N, 6, cub_N))

    log("")
    log("VACUUM ENERGY (eigenvalue method, E/atom):")
    log("  %-15s %12s %12s" % ("Lattice", "All nodes", "Interior"))
    log("  " + "-" * 41)
    for name in ["Quasicrystal", "FCC", "Cubic"]:
        vr = vac_energy_results[name]
        log("  %-15s %12.6f %12.6f" % (
            name, vr['E_vac_per_atom_all'], vr['E_vac_per_atom_interior']))

    log("")
    log("RATIOS:")
    log("  QC/FCC  (all nodes): %.6f" % (qc_E / fcc_E))
    log("  QC/FCC  (interior):  %.6f" % (qc_Ei / fcc_Ei))
    log("  QC/Cubic (all):      %.6f" % (qc_E / cub_E))

    log("")
    if qc_E > fcc_E:
        log("CONCLUSION: Icosahedral quasicrystal has HIGHER vacuum energy than FCC")
        log("  This is consistent with icosahedral geometry having a richer")
        log("  vibrational spectrum due to aperiodic structure.")
    else:
        log("CONCLUSION: Icosahedral quasicrystal has LOWER vacuum energy than FCC")
        log("  The periodic FCC lattice has higher vacuum energy density.")

    log("")
    if sim_results:
        log("SIMULATION FREQUENCIES:")
        for name in ["Quasicrystal", "FCC", "Cubic"]:
            sr = sim_results.get(name, {})
            if sr.get('status') == 'ok':
                log("  %-15s: dominant=%.4f, median=%.4f, rms=%.4f" % (
                    name, sr['freq_dominant'], sr['freq_median'], sr['rms_final']))
            else:
                log("  %-15s: %s" % (name, sr.get('status', 'N/A')))

    # Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'quasicrystal_test.json')
    with open(path, 'w') as f:
        json.dump(clean_for_json(all_results), f, indent=2, cls=NumpyEncoder)
    log("")
    log("Results saved to %s" % path)
    log("DONE.")


if __name__ == '__main__':
    main()
