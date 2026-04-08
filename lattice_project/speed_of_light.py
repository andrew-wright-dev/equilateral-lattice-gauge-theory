#!/usr/bin/env python3
"""
SPEED OF LIGHT DERIVATION
===========================
Derive c_lattice analytically from FCC Laplacian eigenvalues.
Test whether the coupling that gives c=1 also predicts dark energy.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json
from datetime import datetime


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_fcc(N):
    a = 1.0
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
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


def main():
    log("=" * 65)
    log("SPEED OF LIGHT DERIVATION FROM FCC GEOMETRY")
    log("=" * 65)

    # Build FCC N=10
    log("Building FCC N=10...")
    L, pos, nn, box = build_fcc(10)
    log(f"  {nn} nodes, nnz={L.nnz}")

    # ════════════════════════════════════════════════════════════════════
    # STEP A: Analytical wave speed along each direction
    # ════════════════════════════════════════════════════════════════════
    log("\nSTEP A: Wave speed from dispersion relation")
    log("  For the LINEAR wave equation: d2u/dt2 = K * L @ u")
    log("  The dispersion relation is: omega^2 = K * lambda_k")
    log("  where lambda_k are eigenvalues of -L (positive).")
    log("  At small k: omega ~= c * k, so c = d(omega)/dk at k->0.")
    log("")

    # The wave speed along direction n_hat is:
    # c(n_hat) = lim_{k->0} omega(k,n_hat) / k
    # For the discrete Laplacian on FCC with coupling K:
    # omega(k) = sqrt(K * eigenvalue_of_-L(k))

    # For small k along [100] on FCC:
    # The FCC Laplacian for plane wave e^{ikx} gives:
    # lambda(k) = sum over neighbours of (1 - cos(k . r_j))
    # where r_j are the 12 nearest-neighbour vectors.

    # FCC nearest-neighbour vectors (in units of a):
    a = 1.0
    nn_vectors = np.array([
        [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, 0.5, 0], [-0.5, -0.5, 0],
        [0.5, 0, 0.5], [0.5, 0, -0.5], [-0.5, 0, 0.5], [-0.5, 0, -0.5],
        [0, 0.5, 0.5], [0, 0.5, -0.5], [0, -0.5, 0.5], [0, -0.5, -0.5],
    ]) * a

    log("  FCC nearest-neighbour vectors (12):")
    log(f"  NN distance = {np.sqrt(np.sum(nn_vectors[0]**2)):.4f} = a/sqrt(2) = {a/np.sqrt(2):.4f}")

    # For K=1 (our simulation coupling):
    K = 1.0

    # Compute c along several directions
    directions = {
        "[100]": np.array([1, 0, 0], dtype=float),
        "[110]": np.array([1, 1, 0], dtype=float),
        "[111]": np.array([1, 1, 1], dtype=float),
    }

    c_values = {}
    for dir_name, n_hat in directions.items():
        n_hat = n_hat / np.linalg.norm(n_hat)

        # lambda(k*n_hat) = sum_j [1 - cos(k * n_hat . r_j)]
        # For small k: 1 - cos(x) ~= x^2/2
        # So lambda(k) ~= k^2/2 * sum_j (n_hat . r_j)^2
        # And omega = sqrt(K * lambda) ~= k * sqrt(K/2 * sum_j (n_hat.r_j)^2)
        # So c = sqrt(K/2 * sum_j (n_hat . r_j)^2)

        dot_products = nn_vectors @ n_hat
        sum_dot_sq = np.sum(dot_products ** 2)
        c_analytical = np.sqrt(K / 2.0 * sum_dot_sq)

        c_values[dir_name] = float(c_analytical)
        log(f"  c({dir_name}) = sqrt(K/2 * sum(n.r)^2) = sqrt({K}/2 * {sum_dot_sq:.4f}) "
            f"= {c_analytical:.6f}")

    # ════════════════════════════════════════════════════════════════════
    # STEP B: Directional average (isotropic speed)
    # ════════════════════════════════════════════════════════════════════
    log("\nSTEP B: Directional average over full solid angle")

    # c(n_hat) = sqrt(K/2 * sum_j (n_hat . r_j)^2)
    # <c^2> = K/2 * sum_j <(n_hat . r_j)^2>_angle
    # For isotropic average: <(n_hat . r_j)^2> = |r_j|^2 / 3
    # So <c^2> = K/2 * sum_j |r_j|^2 / 3 = K/6 * sum_j |r_j|^2

    r_sq = np.sum(nn_vectors ** 2, axis=1)
    sum_r_sq = np.sum(r_sq)
    c_sq_avg = K / 6.0 * sum_r_sq
    c_avg_rms = np.sqrt(c_sq_avg)

    log(f"  sum_j |r_j|^2 = {sum_r_sq:.4f}")
    log(f"  <c^2> = K/6 * {sum_r_sq:.4f} = {c_sq_avg:.6f}")
    log(f"  c_rms = sqrt(<c^2>) = {c_avg_rms:.6f}")

    # Also compute c_avg = <c> directly via numerical integration
    n_samples = 10000
    rng = np.random.RandomState(0)
    # Random directions on unit sphere
    z = rng.uniform(-1, 1, n_samples)
    phi = rng.uniform(0, 2 * np.pi, n_samples)
    x = np.sqrt(1 - z ** 2) * np.cos(phi)
    y = np.sqrt(1 - z ** 2) * np.sin(phi)
    n_hats = np.column_stack([x, y, z])

    c_samples = np.zeros(n_samples)
    for si in range(n_samples):
        dots = nn_vectors @ n_hats[si]
        c_samples[si] = np.sqrt(K / 2.0 * np.sum(dots ** 2))

    c_avg_mc = float(np.mean(c_samples))
    c_std_mc = float(np.std(c_samples))

    log(f"  c_avg (MC, {n_samples} samples) = {c_avg_mc:.6f} +/- {c_std_mc:.6f}")
    log(f"  c_rms (analytical) = {c_avg_rms:.6f}")
    log(f"  Anisotropy: c_max/c_min = {np.max(c_samples)/np.min(c_samples):.4f}")

    # ════════════════════════════════════════════════════════════════════
    # STEP C: Coupling K that gives c_avg = 1 (Planck units)
    # ════════════════════════════════════════════════════════════════════
    log("\nSTEP C: Required coupling for c = 1 (Planck units)")

    # c_rms = sqrt(K/6 * sum_r_sq) = 1
    # K = 6 / sum_r_sq
    K_required = 6.0 / sum_r_sq
    log(f"  K_required = 6 / {sum_r_sq:.4f} = {K_required:.6f}")

    # Verify
    c_check = np.sqrt(K_required / 6.0 * sum_r_sq)
    log(f"  Verification: c_rms(K={K_required:.4f}) = {c_check:.6f}")

    # Directional speeds with this K
    log(f"  Directional speeds with K={K_required:.4f}:")
    for dir_name, n_hat in directions.items():
        n_hat = n_hat / np.linalg.norm(n_hat)
        dots = nn_vectors @ n_hat
        c_dir = np.sqrt(K_required / 2.0 * np.sum(dots ** 2))
        log(f"    c({dir_name}) = {c_dir:.6f}")

    # ════════════════════════════════════════════════════════════════════
    # STEP D: Vacuum energy with K_required
    # ════════════════════════════════════════════════════════════════════
    log("\nSTEP D: Vacuum energy with c=1 coupling")

    # The Laplacian eigenvalues scale with K:
    # omega_k = sqrt(K * eigenvalue_of_-L)
    # E_vac = sum (1/2) omega_k = sqrt(K) * sum (1/2) sqrt(eigenvalue)

    # Compute eigenvalues of -L (K=1)
    n_eig = min(nn - 2, 3998)
    log(f"  Computing {n_eig} eigenvalues...")
    evals = eigsh(-L.astype(float), k=n_eig, which='LM', return_eigenvectors=False)
    evals = np.sort(evals)
    omega_k1 = np.sqrt(np.maximum(evals, 0))  # omega at K=1
    omega_nz = omega_k1[omega_k1 > 1e-10]

    # At K=K_required: omega = sqrt(K_required) * omega_at_K1
    # E_vac/atom = sqrt(K_required) * E_vac_at_K1 / atom
    E_vac_K1 = 0.5 * np.sum(omega_nz) / nn  # per atom, 1 component, K=1
    E_vac_Kc = np.sqrt(K_required) * E_vac_K1

    log(f"  E/atom at K=1: {E_vac_K1:.6f}")
    log(f"  E/atom at K={K_required:.4f}: {E_vac_Kc:.6f}")
    log(f"  Scale factor sqrt(K): {np.sqrt(K_required):.6f}")

    # ════════════════════════════════════════════════════════════════════
    # STEP E: Dark energy prediction
    # ════════════════════════════════════════════════════════════════════
    log("\nSTEP E: Dark energy prediction (ZERO free parameters)")

    E_Planck = 1.956e9  # J
    L_Planck = 1.616e-35  # m
    V_Planck = L_Planck ** 3
    L_Universe = 4.4e26  # m
    scaling = (L_Planck / L_Universe) ** 2
    rho_obs = 5.96e-10  # J/m^3

    # Physical vacuum energy density
    rho_pred = E_vac_Kc * E_Planck / V_Planck * scaling
    ratio = rho_pred / rho_obs

    log(f"  E/atom (c=1 coupling): {E_vac_Kc:.6f}")
    log(f"  In physical units: {E_vac_Kc * E_Planck / V_Planck:.4e} J/m^3")
    log(f"  x (L_p/L_u)^2 = {scaling:.4e}")
    log(f"  Predicted rho_DE = {rho_pred:.4e} J/m^3")
    log(f"  Observed rho_DE  = {rho_obs:.4e} J/m^3")
    log(f"  Ratio pred/obs   = {ratio:.4f}")

    log(f"\n{'='*65}")
    log("RESULT")
    log(f"{'='*65}")
    log(f"  FCC lattice coupling for c = 1: K = {K_required:.6f}")
    log(f"  With this K and (L_p/L_u)^2 scaling:")
    log(f"  Predicted / Observed dark energy = {ratio:.4f}")
    if abs(ratio - 1.0) < 0.1:
        log(f"  *** MATCH within 10%: c and dark energy from SAME geometry ***")
    elif abs(ratio - 1.0) < 0.5:
        log(f"  Close (within 50%) but not exact.")
    else:
        log(f"  Not a match at this level of calculation.")

    # Also: what coupling gives both c=1 AND exact dark energy?
    # Need E_vac_Kc * const = rho_obs
    # sqrt(K) * E_vac_K1 * E_Planck/V_Planck * scaling = rho_obs
    # sqrt(K) = rho_obs / (E_vac_K1 * E_Planck/V_Planck * scaling)
    sqrt_K_de = rho_obs / (E_vac_K1 * E_Planck / V_Planck * scaling)
    K_de = sqrt_K_de ** 2
    c_de = np.sqrt(K_de / 6.0 * sum_r_sq)
    log(f"\n  If we INSTEAD require exact dark energy:")
    log(f"    K_dark_energy = {K_de:.6f}")
    log(f"    c_rms at this K = {c_de:.6f}")
    log(f"    c/c_required = {c_de:.6f} (should be 1.000)")
    log(f"    Discrepancy: {abs(c_de-1)*100:.2f}%")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'speed_of_light_derivation'},
        'nn_vectors': nn_vectors.tolist(),
        'directional_speeds_K1': c_values,
        'c_rms_K1': float(c_avg_rms),
        'c_avg_mc_K1': float(c_avg_mc),
        'K_for_c_equals_1': float(K_required),
        'E_per_atom_K1': float(E_vac_K1),
        'E_per_atom_Kc': float(E_vac_Kc),
        'dark_energy': {
            'rho_predicted': float(rho_pred),
            'rho_observed': float(rho_obs),
            'ratio': float(ratio),
        },
        'self_consistency': {
            'K_for_dark_energy': float(K_de),
            'c_at_K_de': float(c_de),
            'discrepancy_percent': float(abs(c_de - 1) * 100),
        },
    }
    with open('results/speed_of_light_derivation.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("Saved to results/speed_of_light_derivation.json")


if __name__ == '__main__':
    main()
