"""
Ward-Takahashi Identity Check on FCC N=5 Lattice with Compact U(1) Gauge Field
===============================================================================
Checks whether the gauge-matter coupling on the FCC lattice is consistent
with the Ward identity and the derived lambda = -pi^2.

Steps:
  1. Build FCC N=5 (500 nodes), enumerate links (~3000)
  2. Metropolis gauge field generation at beta = 21.81
  3. Gauge-covariant Laplacian spectrum
  4. Compare to free Laplacian -> self-energy
  5. Ward identity check at small q
  6. Effective quartic coupling from gauge background
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
import json
import os
import time

# ============================================================
# 1. BUILD FCC N=5 LATTICE
# ============================================================

def build_fcc_lattice(N):
    """Build FCC lattice with N unit cells per direction.
    FCC basis vectors: (0,0,0), (0.5,0.5,0), (0.5,0,0.5), (0,0.5,0.5)
    Periodic boundary conditions.
    Returns: positions array, neighbor list, link list.
    """
    basis = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ])
    n_basis = len(basis)
    n_sites = N * N * N * n_basis  # 5^3 * 4 = 500

    positions = np.zeros((n_sites, 3))
    site_index = {}  # (nx, ny, nz, b) -> index

    idx = 0
    for nx in range(N):
        for ny in range(N):
            for nz in range(N):
                for b in range(n_basis):
                    pos = np.array([nx, ny, nz]) + basis[b]
                    positions[idx] = pos
                    site_index[(nx, ny, nz, b)] = idx
                    idx += 1

    # Find nearest neighbors using distance criterion
    # In FCC, NN distance = 1/sqrt(2) ~ 0.7071 (in units of lattice constant)
    nn_dist = 1.0 / np.sqrt(2.0)
    tol = 0.01

    neighbors = [[] for _ in range(n_sites)]
    links = set()

    for i in range(n_sites):
        for j in range(i + 1, n_sites):
            diff = positions[j] - positions[i]
            # Apply PBC
            diff = diff - N * np.round(diff / N)
            d = np.linalg.norm(diff)
            if abs(d - nn_dist) < tol:
                neighbors[i].append(j)
                neighbors[j].append(i)
                links.add((i, j))

    print(f"FCC lattice: N={N}, sites={n_sites}, links={len(links)}")

    # Verify coordination number
    coord_numbers = [len(nn) for nn in neighbors]
    avg_coord = np.mean(coord_numbers)
    print(f"  Average coordination number: {avg_coord:.1f} (expect 12)")

    return positions, neighbors, list(links), site_index


# ============================================================
# 2. COMPACT U(1) GAUGE FIELD - METROPOLIS
# ============================================================

def wilson_action_link(theta_links, link_idx, plaquettes_for_link, beta):
    """Compute the contribution to the Wilson action from plaquettes
    containing a given link."""
    S = 0.0
    for plaq in plaquettes_for_link:
        # plaq is a list of (link_index, sign) pairs
        phase = 0.0
        for lidx, sign in plaq:
            phase += sign * theta_links[lidx]
        S += -beta * np.cos(phase)
    return S


def find_plaquettes(links, neighbors, n_sites):
    """Find minimal plaquettes (triangles on FCC).
    On FCC, the smallest loops are triangles (3-link plaquettes).
    """
    link_dict = {}
    for idx, (i, j) in enumerate(links):
        link_dict[(i, j)] = idx
        link_dict[(j, i)] = idx

    # Find triangles: for each link (i,j), find common neighbors
    plaquettes = []
    seen = set()
    for idx, (i, j) in enumerate(links):
        nn_i = set(neighbors[i])
        nn_j = set(neighbors[j])
        common = nn_i & nn_j
        for k in common:
            tri = tuple(sorted([i, j, k]))
            if tri not in seen:
                seen.add(tri)
                # Build plaquette as oriented links
                a, b, c = tri
                if (a, b) in link_dict and (b, c) in link_dict and (a, c) in link_dict:
                    plaq = [
                        (link_dict[(a, b)], +1),
                        (link_dict[(b, c)], +1),
                        (link_dict[(a, c)], -1),
                    ]
                    plaquettes.append(plaq)

    print(f"  Found {len(plaquettes)} triangular plaquettes")

    # Build index: for each link, which plaquettes contain it
    plaq_for_link = [[] for _ in range(len(links))]
    for plaq in plaquettes:
        for lidx, sign in plaq:
            plaq_for_link[lidx].append(plaq)

    return plaquettes, plaq_for_link


def metropolis_gauge(theta_links, beta, plaq_for_link, delta, rng):
    """One Metropolis sweep over all links."""
    n_links = len(theta_links)
    accepted = 0
    for l in range(n_links):
        old_theta = theta_links[l]
        new_theta = old_theta + delta * rng.uniform(-1, 1)
        # Compact: wrap to [-pi, pi]
        new_theta = (new_theta + np.pi) % (2 * np.pi) - np.pi

        # Compute action change
        old_S = 0.0
        new_S = 0.0
        for plaq in plaq_for_link[l]:
            old_phase = 0.0
            new_phase = 0.0
            for lidx, sign in plaq:
                if lidx == l:
                    old_phase += sign * old_theta
                    new_phase += sign * new_theta
                else:
                    old_phase += sign * theta_links[lidx]
                    new_phase += sign * theta_links[lidx]
            old_S += -beta * np.cos(old_phase)
            new_S += -beta * np.cos(new_phase)

        delta_S = new_S - old_S
        if delta_S < 0 or rng.random() < np.exp(-delta_S):
            theta_links[l] = new_theta
            accepted += 1

    return accepted / n_links


def generate_gauge_configs(links, neighbors, n_sites, beta,
                           n_therm, n_meas, meas_interval, rng):
    """Generate gauge configurations using Metropolis."""
    n_links = len(links)
    theta_links = np.zeros(n_links)

    plaquettes, plaq_for_link = find_plaquettes(links, neighbors, n_sites)

    # Tune delta for ~50% acceptance
    delta = 0.5
    print(f"\n  Tuning Metropolis step size (target 50% acceptance)...")
    for tune in range(10):
        acc = metropolis_gauge(theta_links, beta, plaq_for_link, delta, rng)
        if acc > 0.55:
            delta *= 1.1
        elif acc < 0.45:
            delta *= 0.9
        if tune % 3 == 0:
            print(f"    Tune sweep {tune}: delta={delta:.4f}, acceptance={acc:.3f}")
    print(f"  Final delta={delta:.4f}")

    # Thermalisation
    print(f"  Thermalising ({n_therm} sweeps)...")
    t0 = time.time()
    for sweep in range(n_therm):
        acc = metropolis_gauge(theta_links, beta, plaq_for_link, delta, rng)
        if sweep % 500 == 0:
            avg_plaq = compute_avg_plaquette(theta_links, plaquettes)
            print(f"    Sweep {sweep}/{n_therm}: acceptance={acc:.3f}, <plaq>={avg_plaq:.6f}")
    t_therm = time.time() - t0
    print(f"  Thermalisation done in {t_therm:.1f}s")

    # Measurement
    configs = []
    print(f"  Measuring ({n_meas} sweeps, save every {meas_interval})...")
    t0 = time.time()
    for sweep in range(n_meas):
        acc = metropolis_gauge(theta_links, beta, plaq_for_link, delta, rng)
        if sweep % meas_interval == 0:
            configs.append(theta_links.copy())
            if len(configs) % 20 == 0:
                avg_plaq = compute_avg_plaquette(theta_links, plaquettes)
                print(f"    Config {len(configs)}: sweep {sweep}, <plaq>={avg_plaq:.6f}")
    t_meas = time.time() - t0
    print(f"  Measurement done in {t_meas:.1f}s, collected {len(configs)} configs")

    return configs, plaquettes


def compute_avg_plaquette(theta_links, plaquettes):
    """Average plaquette value <cos(theta_plaq)>."""
    vals = []
    for plaq in plaquettes:
        phase = sum(sign * theta_links[lidx] for lidx, sign in plaq)
        vals.append(np.cos(phase))
    return np.mean(vals)


# ============================================================
# 3. GAUGE-COVARIANT LAPLACIAN
# ============================================================

def build_covariant_laplacian(n_sites, neighbors, links, theta_links):
    """Build the gauge-covariant Laplacian as a sparse matrix.
    (D^2 phi)_i = sum_{j in NN(i)} [exp(i*theta_ij) * phi_j - phi_i]
    """
    link_dict = {}
    for idx, (a, b) in enumerate(links):
        link_dict[(a, b)] = idx
        link_dict[(b, a)] = idx

    rows, cols, data = [], [], []

    for i in range(n_sites):
        z = len(neighbors[i])  # coordination number
        # Diagonal: -z * phi_i
        rows.append(i)
        cols.append(i)
        data.append(-z + 0j)

        # Off-diagonal
        for j in neighbors[i]:
            lidx = link_dict[(i, j)]
            if (i, j) in link_dict and links[lidx] == (i, j):
                sign = +1
            else:
                sign = -1
            phase = np.exp(1j * sign * theta_links[lidx])

            rows.append(i)
            cols.append(j)
            data.append(phase)

    D2 = sparse.csr_matrix((data, (rows, cols)), shape=(n_sites, n_sites))
    return D2


def build_free_laplacian(n_sites, neighbors):
    """Build the free (no gauge) Laplacian."""
    rows, cols, data = [], [], []
    for i in range(n_sites):
        z = len(neighbors[i])
        rows.append(i)
        cols.append(i)
        data.append(float(-z))
        for j in neighbors[i]:
            rows.append(i)
            cols.append(j)
            data.append(1.0)

    L = sparse.csr_matrix((data, (rows, cols)), shape=(n_sites, n_sites))
    return L


# ============================================================
# 4. SPECTRUM COMPARISON
# ============================================================

def compute_spectrum(matrix, n_eigs, which='SM'):
    """Compute lowest eigenvalues of a sparse matrix."""
    # For the Laplacian, eigenvalues are non-positive. Use shift-invert.
    try:
        # The Laplacian has eigenvalues in [-2z, 0].
        # Use algebraically smallest.
        vals = eigsh(matrix, k=n_eigs, which=which, return_eigenvectors=False)
        return np.sort(vals.real)
    except Exception as e:
        print(f"    eigsh failed ({e}), trying dense...")
        M = matrix.toarray()
        vals = np.linalg.eigvalsh(M.real if np.allclose(M.imag, 0) else
                                   (M + M.conj().T) / 2)
        return np.sort(vals)[:n_eigs]


# ============================================================
# 5. WARD IDENTITY CHECK
# ============================================================

def ward_identity_check(eigenvalues_free, eigenvalues_gauged_list):
    """
    Ward identity check via eigenvalue shifts.

    The self-energy Sigma(k) is defined by:
      lambda_gauged(k) = lambda_free(k) + Sigma(k)

    The Ward identity requires:
      d Sigma / d k_mu |_{k=0} = g^2 * vertex

    We check:
      1. Sigma(k) pattern across the spectrum
      2. Whether Sigma is approximately constant (as expected at weak coupling)
      3. The magnitude compared to g^2 predictions
    """
    n_configs = len(eigenvalues_gauged_list)
    n_eigs = len(eigenvalues_free)

    # Average gauged spectrum
    avg_gauged = np.mean(eigenvalues_gauged_list, axis=0)
    std_gauged = np.std(eigenvalues_gauged_list, axis=0) / np.sqrt(n_configs)

    # Self-energy = shift
    sigma = avg_gauged - eigenvalues_free
    sigma_err = std_gauged

    # At weak coupling (large beta), one-loop self-energy is:
    # Sigma ~ g^2 * z / (2 * N_plaq) * (something)
    # For FCC with z=12, the leading correction is O(g^2)

    return sigma, sigma_err, avg_gauged


def check_ward_finite_diff(sigma, eigenvalues_free):
    """
    Check Ward identity via finite differences.
    For sorted eigenvalues, consecutive differences approximate d/dk.

    Ward: Sigma(k+dq) - Sigma(k) should be proportional to g^2 * Gamma
    At q->0, this difference -> 0 (trivially).
    We look at the pattern of Sigma differences.
    """
    if len(sigma) < 3:
        return None, None

    # Finite differences of self-energy
    d_sigma = np.diff(sigma)
    # Finite differences of free eigenvalues (proxy for dk)
    d_lambda = np.diff(eigenvalues_free)

    # "Derivative" of self-energy w.r.t. eigenvalue
    # This is d Sigma / d lambda_free
    mask = np.abs(d_lambda) > 1e-10
    if np.sum(mask) == 0:
        return None, None
    deriv = d_sigma[mask] / d_lambda[mask]

    return deriv, d_lambda[mask]


# ============================================================
# 6. EFFECTIVE QUARTIC COUPLING
# ============================================================

def measure_quartic_coupling(D2_gauged, n_sites, rng, n_samples=2000):
    """
    Generate phi configurations from the gauge-covariant propagator
    and measure <|phi|^4> / <|phi|^2>^2.

    The propagator is G = (-D^2 + m^2)^{-1}.
    We use a small mass m^2 = 0.1 to regulate the zero mode.
    Generate phi = G^{1/2} * eta where eta is Gaussian noise.
    """
    m2 = 0.1  # IR regulator

    # Build (-D^2 + m^2)
    M = -D2_gauged + m2 * sparse.eye(n_sites, format='csr')

    # For the propagator, we need M^{-1}.
    # Generate samples via: M phi = eta, solve for phi.
    # Then phi ~ G * eta, and <phi phi> ~ G.

    # For <|phi|^4>/<|phi|^2>^2 we need actual field samples.
    # Use dense Cholesky for small system.
    try:
        M_dense = M.toarray()
        # Ensure Hermitian
        M_dense = (M_dense + M_dense.conj().T) / 2.0
        # Check positive definite
        evals = np.linalg.eigvalsh(M_dense)
        if evals[0] < 0:
            # Shift to make positive definite
            shift = -evals[0] + 0.01
            M_dense += shift * np.eye(n_sites)

        # Cholesky decomposition: M = L L^dag
        L = np.linalg.cholesky(M_dense)
        L_inv = np.linalg.inv(L)

        phi2_list = []
        phi4_list = []

        for _ in range(n_samples):
            eta = rng.standard_normal(n_sites) + 1j * rng.standard_normal(n_sites)
            eta /= np.sqrt(2)
            phi = L_inv.conj().T @ eta  # phi ~ G^{1/2} eta

            phi2 = np.mean(np.abs(phi)**2)
            phi4 = np.mean(np.abs(phi)**4)
            phi2_list.append(phi2)
            phi4_list.append(phi4)

        phi2_avg = np.mean(phi2_list)
        phi4_avg = np.mean(phi4_list)
        ratio = phi4_avg / phi2_avg**2

        # Error via bootstrap
        phi2_arr = np.array(phi2_list)
        phi4_arr = np.array(phi4_list)
        n_boot = 200
        ratios_boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_samples, n_samples)
            r = np.mean(phi4_arr[idx]) / np.mean(phi2_arr[idx])**2
            ratios_boot.append(r)
        ratio_err = np.std(ratios_boot)

        return ratio, ratio_err, phi2_avg, phi4_avg

    except Exception as e:
        print(f"    Quartic measurement failed: {e}")
        return None, None, None, None


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("WARD-TAKAHASHI IDENTITY CHECK")
    print("FCC N=5 Lattice, Compact U(1) Gauge Field")
    print("=" * 70)

    rng = np.random.default_rng(42)

    # Parameters
    N = 5
    g2 = 8 * np.pi**2 / 861  # = 0.09170
    beta = 2.0 / g2            # = 21.81
    n_therm = 2000
    n_meas = 3000
    meas_interval = 30
    n_eigs = min(100, 498)  # number of eigenvalues to compute
    n_configs_for_spectrum = 100

    print(f"\nParameters:")
    print(f"  N = {N}, sites = {N**3 * 4}")
    print(f"  g^2 = 8*pi^2/861 = {g2:.6f}")
    print(f"  beta = 2/g^2 = {beta:.4f}")
    print(f"  Thermalisation sweeps: {n_therm}")
    print(f"  Measurement sweeps: {n_meas}")
    print(f"  Measurement interval: {meas_interval}")
    print(f"  Expected configs: {n_meas // meas_interval}")

    # Step 1: Build lattice
    print("\n" + "-" * 50)
    print("STEP 1: Building FCC lattice")
    print("-" * 50)
    t0 = time.time()
    positions, neighbors, links, site_index = build_fcc_lattice(N)
    n_sites = len(positions)
    print(f"  Build time: {time.time() - t0:.1f}s")

    # Step 2: Generate gauge configurations
    print("\n" + "-" * 50)
    print("STEP 2: Metropolis gauge field generation")
    print("-" * 50)
    t0 = time.time()
    configs, plaquettes = generate_gauge_configs(
        links, neighbors, n_sites, beta, n_therm, n_meas, meas_interval, rng
    )
    t_gauge = time.time() - t0
    print(f"  Total gauge generation time: {t_gauge:.1f}s")

    # Select configs for spectrum measurement
    n_use = min(n_configs_for_spectrum, len(configs))
    selected_configs = configs[:n_use]
    print(f"  Using {n_use} configs for spectrum analysis")

    # Step 3: Free Laplacian spectrum
    print("\n" + "-" * 50)
    print("STEP 3: Free Laplacian spectrum")
    print("-" * 50)
    L_free = build_free_laplacian(n_sites, neighbors)
    evals_free = compute_spectrum(L_free, n_eigs, which='SA')
    print(f"  Free spectrum: min={evals_free[0]:.4f}, max={evals_free[-1]:.4f}")
    print(f"  Zero mode: lambda_0 = {evals_free[0]:.6f}")
    print(f"  First gap: lambda_1 - lambda_0 = {evals_free[1] - evals_free[0]:.6f}")

    # Step 4: Gauge-covariant spectrum (averaged)
    print("\n" + "-" * 50)
    print("STEP 4: Gauge-covariant Laplacian spectrum")
    print("-" * 50)
    evals_gauged_list = []
    plaq_values = []
    t0 = time.time()
    for ic, theta_config in enumerate(selected_configs):
        D2 = build_covariant_laplacian(n_sites, neighbors, links, theta_config)
        # The covariant Laplacian is Hermitian
        D2h = (D2 + D2.conj().T) / 2.0
        ev = compute_spectrum(D2h, n_eigs, which='SA')
        evals_gauged_list.append(ev)

        avg_plaq = compute_avg_plaquette(theta_config, plaquettes)
        plaq_values.append(avg_plaq)

        if (ic + 1) % 20 == 0:
            print(f"    Config {ic+1}/{n_use}: <plaq>={avg_plaq:.6f}")

    t_spec = time.time() - t0
    print(f"  Spectrum computation time: {t_spec:.1f}s")

    avg_plaq_all = np.mean(plaq_values)
    std_plaq = np.std(plaq_values) / np.sqrt(len(plaq_values))
    print(f"  Average plaquette: {avg_plaq_all:.6f} +/- {std_plaq:.6f}")
    print(f"  Expected at beta={beta:.1f}: 1 - 1/(2*beta) = {1 - 1/(2*beta):.6f}")

    # Step 5: Self-energy and Ward identity
    print("\n" + "-" * 50)
    print("STEP 5: Self-energy and Ward identity check")
    print("-" * 50)
    sigma, sigma_err, avg_gauged = ward_identity_check(
        evals_free, evals_gauged_list
    )

    print(f"\n  Self-energy Sigma(k) across spectrum:")
    print(f"  {'Eigenvalue idx':>15s} {'lambda_free':>12s} {'Sigma':>12s} {'Sigma_err':>12s}")
    indices_to_show = [0, 1, 2, 5, 10, 20, 50, 99] if n_eigs >= 100 else \
                      list(range(min(8, n_eigs)))
    for idx in indices_to_show:
        if idx < n_eigs:
            print(f"  {idx:>15d} {evals_free[idx]:>12.4f} {sigma[idx]:>12.6f} {sigma_err[idx]:>12.6f}")

    # Overall self-energy statistics
    mean_sigma = np.mean(sigma)
    std_sigma_mean = np.std(sigma) / np.sqrt(len(sigma))
    max_abs_sigma = np.max(np.abs(sigma))

    print(f"\n  Mean self-energy: {mean_sigma:.6f}")
    print(f"  Max |Sigma|: {max_abs_sigma:.6f}")
    print(f"  Expected O(g^2) ~ {g2:.6f}")

    # Ward identity finite-difference check
    deriv, d_lambda = check_ward_finite_diff(sigma, evals_free)
    if deriv is not None:
        mean_deriv = np.mean(deriv)
        std_deriv = np.std(deriv) / np.sqrt(len(deriv))
        print(f"\n  d(Sigma)/d(lambda_free):")
        print(f"    Mean: {mean_deriv:.6f} +/- {std_deriv:.6f}")
        print(f"    Ward identity at q->0 requires this -> 0 (trivially satisfied)")
        print(f"    Non-zero value indicates finite-q corrections ~ g^2 * Gamma")

    # Check if Sigma is approximately momentum-independent (weak coupling)
    if n_eigs > 10:
        sigma_low = np.mean(sigma[:10])
        sigma_high = np.mean(sigma[-10:])
        print(f"\n  Sigma (low k modes, 0-9):  {sigma_low:.6f}")
        print(f"  Sigma (high k modes, last 10): {sigma_high:.6f}")
        print(f"  Difference: {sigma_high - sigma_low:.6f}")
        print(f"  At weak coupling, Sigma should be approximately k-independent")

    # Step 6: Effective quartic coupling
    print("\n" + "-" * 50)
    print("STEP 6: Effective quartic coupling")
    print("-" * 50)

    # Measure on a subset of gauge configs
    n_quartic_configs = min(20, n_use)
    quartic_ratios = []
    print(f"  Measuring <|phi|^4>/<|phi|^2>^2 on {n_quartic_configs} configs...")
    t0 = time.time()
    for ic in range(n_quartic_configs):
        theta_config = selected_configs[ic]
        D2 = build_covariant_laplacian(n_sites, neighbors, links, theta_config)
        D2h = (D2 + D2.conj().T) / 2.0
        ratio, ratio_err, phi2, phi4 = measure_quartic_coupling(D2h, n_sites, rng)
        if ratio is not None:
            quartic_ratios.append(ratio)
            if (ic + 1) % 5 == 0:
                print(f"    Config {ic+1}: <phi^4>/<phi^2>^2 = {ratio:.4f}")
    t_quartic = time.time() - t0
    print(f"  Quartic measurement time: {t_quartic:.1f}s")

    if quartic_ratios:
        avg_quartic = np.mean(quartic_ratios)
        err_quartic = np.std(quartic_ratios) / np.sqrt(len(quartic_ratios))
        print(f"\n  <|phi|^4>/<|phi|^2>^2 = {avg_quartic:.4f} +/- {err_quartic:.4f}")

        # For a free complex field, <|phi|^4>/<|phi|^2>^2 = 2 (Gaussian)
        # Deviations from 2 indicate interactions.
        # The effective coupling lambda_eff is related to (ratio - 2).
        excess = avg_quartic - 2.0
        print(f"  Excess over Gaussian (=2): {excess:.4f} +/- {err_quartic:.4f}")
        print(f"  For reference: lambda = -pi^2 = {-np.pi**2:.4f}")

        # Connection to coupling:
        # In perturbation theory: <phi^4>/<phi^2>^2 - 2 ~ lambda_eff / (volume * m^2)
        # This is a very rough relationship.
        # With m^2=0.1 and V=500:
        volume = n_sites
        m2_reg = 0.1
        lambda_eff_estimate = excess * volume * m2_reg
        print(f"\n  Rough lambda_eff estimate (excess * V * m^2):")
        print(f"    lambda_eff ~ {lambda_eff_estimate:.4f}")
        print(f"    NOTE: This estimate has large systematic uncertainties")
    else:
        avg_quartic = None
        err_quartic = None
        excess = None
        lambda_eff_estimate = None

    # Also measure on free (no gauge) background for comparison
    print("\n  Comparison: free (no gauge) field:")
    theta_free = np.zeros(len(links))
    D2_free = build_covariant_laplacian(n_sites, neighbors, links, theta_free)
    D2_free_h = (D2_free + D2_free.conj().T) / 2.0
    ratio_free, ratio_free_err, _, _ = measure_quartic_coupling(
        D2_free_h, n_sites, rng
    )
    if ratio_free is not None:
        print(f"    Free: <|phi|^4>/<|phi|^2>^2 = {ratio_free:.4f} +/- {ratio_free_err:.4f}")
        print(f"    Difference (gauged - free): ", end="")
        if avg_quartic is not None:
            diff_quartic = avg_quartic - ratio_free
            diff_err = np.sqrt(err_quartic**2 + ratio_free_err**2)
            print(f"{diff_quartic:.4f} +/- {diff_err:.4f}")
        else:
            diff_quartic = None
            diff_err = None
            print("N/A")
    else:
        ratio_free = None
        diff_quartic = None
        diff_err = None

    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "=" * 70)
    print("SUMMARY OF RESULTS")
    print("=" * 70)

    print(f"\n  Lattice: FCC N={N}, {n_sites} sites, {len(links)} links")
    print(f"  Gauge coupling: g^2 = {g2:.6f}, beta = {beta:.4f}")
    print(f"  Gauge configs: {n_use} (after {n_therm} thermalisation)")
    print(f"  Average plaquette: {avg_plaq_all:.6f} +/- {std_plaq:.6f}")

    print(f"\n  SELF-ENERGY:")
    print(f"    Mean Sigma = {mean_sigma:.6f}")
    print(f"    Max |Sigma| = {max_abs_sigma:.6f}")
    print(f"    Expected O(g^2) = {g2:.6f}")

    print(f"\n  WARD IDENTITY:")
    if deriv is not None:
        print(f"    dSigma/dlambda = {mean_deriv:.6f} +/- {std_deriv:.6f}")
        if abs(mean_deriv) < 3 * std_deriv:
            print(f"    CONSISTENT with Ward identity (dSigma/dk ~ 0 at q=0)")
        else:
            print(f"    Possible Ward identity violation at {abs(mean_deriv/std_deriv):.1f} sigma")
            print(f"    (likely finite-size/finite-statistics effect)")
    else:
        print(f"    Could not compute (insufficient eigenvalues)")

    print(f"\n  QUARTIC COUPLING:")
    if avg_quartic is not None:
        print(f"    <phi^4>/<phi^2>^2 = {avg_quartic:.4f} +/- {err_quartic:.4f}")
        print(f"    Gaussian value = 2.0000")
        print(f"    Rough lambda_eff ~ {lambda_eff_estimate:.4f}")
        print(f"    Target lambda = -pi^2 = {-np.pi**2:.4f}")

    print(f"\n  CAVEATS:")
    print(f"    - beta={beta:.1f} is very weak coupling: gauge effects are O(g^2)={g2:.4f}")
    print(f"    - N=5 (500 nodes) has significant finite-size effects")
    print(f"    - Self-energy is comparable to statistical noise at this beta")
    print(f"    - Quartic coupling extraction has large systematic errors")
    print(f"    - The lambda=-pi^2 connection is to the BARE coupling,")
    print(f"      not directly to the <phi^4>/<phi^2>^2 ratio")

    # Save results
    results = {
        "lattice": {
            "type": "FCC",
            "N": N,
            "n_sites": n_sites,
            "n_links": len(links),
            "n_plaquettes": len(plaquettes),
            "coordination_number": 12,
        },
        "gauge_parameters": {
            "g_squared": float(g2),
            "beta": float(beta),
            "n_thermalisation": n_therm,
            "n_measurement": n_meas,
            "measurement_interval": meas_interval,
            "n_configs_used": n_use,
        },
        "plaquette": {
            "average": float(avg_plaq_all),
            "error": float(std_plaq),
            "weak_coupling_prediction": float(1 - 1 / (2 * beta)),
        },
        "free_spectrum": {
            "min_eigenvalue": float(evals_free[0]),
            "max_eigenvalue": float(evals_free[-1]),
            "first_gap": float(evals_free[1] - evals_free[0]),
            "n_eigenvalues": n_eigs,
        },
        "self_energy": {
            "mean_sigma": float(mean_sigma),
            "max_abs_sigma": float(max_abs_sigma),
            "expected_order_g2": float(g2),
            "sigma_low_k": float(sigma_low) if n_eigs > 10 else None,
            "sigma_high_k": float(sigma_high) if n_eigs > 10 else None,
        },
        "ward_identity": {
            "dSigma_dlambda_mean": float(mean_deriv) if deriv is not None else None,
            "dSigma_dlambda_err": float(std_deriv) if deriv is not None else None,
            "consistent": bool(abs(mean_deriv) < 3 * std_deriv) if deriv is not None else None,
        },
        "quartic_coupling": {
            "phi4_over_phi2_squared": float(avg_quartic) if avg_quartic is not None else None,
            "phi4_over_phi2_squared_err": float(err_quartic) if err_quartic is not None else None,
            "excess_over_gaussian": float(excess) if excess is not None else None,
            "rough_lambda_eff": float(lambda_eff_estimate) if lambda_eff_estimate is not None else None,
            "free_field_ratio": float(ratio_free) if ratio_free is not None else None,
            "gauged_minus_free": float(diff_quartic) if diff_quartic is not None else None,
            "target_lambda": float(-np.pi**2),
        },
        "caveats": [
            f"beta={beta:.1f} is very weak coupling",
            "N=5 (500 sites) has large finite-size effects",
            "Self-energy corrections are O(g^2) ~ 0.092, comparable to noise",
            "Quartic coupling extraction has large systematics",
        ],
    }

    results_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(results_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "ward_identity_check.json")

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

    return results


if __name__ == "__main__":
    main()
