#!/usr/bin/env python3
"""
SPEED OF LIGHT AND PLANCK ENERGY DENSITY FROM FCC GEOMETRY
============================================================
Paper 3: Do c and rho_Planck emerge as geometric constraints of
the FCC lattice rather than being put in by hand?

KEY INSIGHT (proven analytically):
For ANY lattice with O_h symmetry and NN vectors in antipodal pairs,
the small-k phase speed v = sqrt(kappa * sum|d_j|^2 / 6) is EXACTLY
isotropic.  For cubic, BCC, and FCC with the same conventional cell
parameter a, sum|d_j|^2 = 6*a^2 and v = a*sqrt(kappa) = 1 when a=kappa=1.

The lattice type matters through:
  (A) The k^4 dispersion correction c_4(n_hat), which IS anisotropic
  (B) The Lorentz violation scale (where nonlinearity exceeds 1%)
  (C) The propagation speed per NN bond (FCC has more, shorter bonds)

Parts 1-6: Dispersion relation, group velocity, isotropy comparison,
c prediction, Planck energy density, Lorentz invariance analysis.
"""

import numpy as np
from scipy.special import sph_harm_y
import json, os, time
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================
# LATTICE DEFINITIONS
# ======================================================================

# FCC nearest-neighbour vectors (12 neighbours, distance a/sqrt(2))
FCC_NN = np.array([
    [ 0.5,  0.5,  0.0], [ 0.5, -0.5,  0.0],
    [-0.5,  0.5,  0.0], [-0.5, -0.5,  0.0],
    [ 0.5,  0.0,  0.5], [ 0.5,  0.0, -0.5],
    [-0.5,  0.0,  0.5], [-0.5,  0.0, -0.5],
    [ 0.0,  0.5,  0.5], [ 0.0,  0.5, -0.5],
    [ 0.0, -0.5,  0.5], [ 0.0, -0.5, -0.5],
])

# Simple cubic nearest-neighbour vectors (6 neighbours, distance a)
CUBIC_NN = np.array([
    [ 1,  0,  0], [-1,  0,  0],
    [ 0,  1,  0], [ 0, -1,  0],
    [ 0,  0,  1], [ 0,  0, -1],
], dtype=float)

# BCC nearest-neighbour vectors (8 neighbours, distance a*sqrt(3)/2)
BCC_NN = np.array([
    [ 0.5,  0.5,  0.5], [ 0.5,  0.5, -0.5],
    [ 0.5, -0.5,  0.5], [ 0.5, -0.5, -0.5],
    [-0.5,  0.5,  0.5], [-0.5,  0.5, -0.5],
    [-0.5, -0.5,  0.5], [-0.5, -0.5, -0.5],
], dtype=float)

# FCC reciprocal lattice vectors (primitive cell)
B1 = 2 * np.pi * np.array([-1, 1, 1])
B2 = 2 * np.pi * np.array([ 1,-1, 1])
B3 = 2 * np.pi * np.array([ 1, 1,-1])

# High-symmetry points for FCC BZ
HSP = {
    'Gamma': np.array([0.0, 0.0, 0.0]),
    'X':     np.array([0.0, 1.0, 0.0]) * 2 * np.pi,
    'L':     np.array([0.5, 0.5, 0.5]) * 2 * np.pi,
    'W':     np.array([0.5, 1.0, 0.0]) * 2 * np.pi,
    'K':     np.array([0.75, 0.75, 0.0]) * 2 * np.pi,
}


def omega2_lattice(k_vec, nn_vectors):
    """Dispersion: omega^2(k) = sum_j [1 - cos(k . d_j)]"""
    return np.sum(1.0 - np.cos(nn_vectors @ k_vec))


def omega2_grid(k_array, nn_vectors):
    """Vectorised dispersion for array of k-points."""
    dots = k_array @ nn_vectors.T
    return np.sum(1.0 - np.cos(dots), axis=1)


def phase_speed_analytical(n_hat, nn_vectors):
    """Exact small-k phase speed: v = sqrt(sum_j (n_hat . d_j)^2 / 2)."""
    n_hat = n_hat / np.linalg.norm(n_hat)
    dots = nn_vectors @ n_hat
    return np.sqrt(0.5 * np.sum(dots**2))


def c4_coefficient(n_hat, nn_vectors):
    """k^4 correction coefficient in omega^2 = v^2*k^2 + c_4*k^4 + ...
    c_4(n_hat) = -(1/24) * sum_j (n_hat . d_j)^4"""
    n_hat = n_hat / np.linalg.norm(n_hat)
    dots = nn_vectors @ n_hat
    return -(1.0 / 24.0) * np.sum(dots**4)


def random_directions(n, rng=None):
    """n uniformly random unit vectors on the sphere."""
    if rng is None:
        rng = np.random.RandomState(42)
    z = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(1 - z**2)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def sample_bz_fcc(N_grid):
    """Sample k-points within the first BZ of FCC."""
    fracs = np.linspace(-0.5, 0.5, N_grid, endpoint=False) + 0.5 / N_grid
    f1, f2, f3 = np.meshgrid(fracs, fracs, fracs, indexing='ij')
    f1, f2, f3 = f1.ravel(), f2.ravel(), f3.ravel()
    return np.outer(f1, B1) + np.outer(f2, B2) + np.outer(f3, B3)


# ======================================================================
# PART 1: FCC DISPERSION RELATION
# ======================================================================

def part1_dispersion():
    log("=" * 65)
    log("PART 1: FCC DISPERSION RELATION")
    log("=" * 65)

    results = {}

    # (a) omega^2 on dense grid across BZ
    log("  (a) Computing omega^2 on BZ grid...")
    N_grid = 64
    k_pts = sample_bz_fcc(N_grid)
    w2_all = omega2_grid(k_pts, FCC_NN)
    results['bz_grid'] = {
        'N_grid': N_grid, 'N_points': len(k_pts),
        'w2_min': float(np.min(w2_all)), 'w2_max': float(np.max(w2_all)),
    }
    log(f"    {len(k_pts)} k-points, w2 in [{np.min(w2_all):.4f}, {np.max(w2_all):.4f}]")

    # (b) Dispersion along high-symmetry directions
    log("  (b) High-symmetry directions...")
    n_pts = 200
    hs_paths = {}
    for path_name, (start, end) in [
        ('Gamma-X', (HSP['Gamma'], HSP['X'])),
        ('Gamma-L', (HSP['Gamma'], HSP['L'])),
        ('Gamma-W', (HSP['Gamma'], HSP['W'])),
        ('Gamma-K', (HSP['Gamma'], HSP['K'])),
    ]:
        t_vals = np.linspace(0, 1, n_pts)
        k_path = np.outer(1 - t_vals, start) + np.outer(t_vals, end)
        k_mags = np.linalg.norm(k_path, axis=1)
        w2_path = omega2_grid(k_path, FCC_NN)
        omega_path = np.sqrt(np.maximum(w2_path, 0))
        hs_paths[path_name] = {
            'k_mag': k_mags.tolist(),
            'omega2': w2_path.tolist(),
            'omega': omega_path.tolist(),
        }
        log(f"    {path_name}: w2_max = {np.max(w2_path):.4f}")
    results['high_symmetry_paths'] = hs_paths

    # (c) Phase speed along each direction (PROVEN: always = 1)
    log("  (c) Phase speed v = lim_{k->0} omega/|k|...")
    log("      ANALYTICAL PROOF: v(n_hat) = sqrt(sum_j (n.d_j)^2 / 2)")
    log("      For FCC: sum_j (n.d_j)^2 = 2 for ALL n_hat on unit sphere")
    log("      (because FCC NN vectors span 3 equiv. pairs of planes,")
    log("       each contributing nx^2+ny^2, nx^2+nz^2, ny^2+nz^2 = 2)")

    dir_speeds = {}
    for name, point in HSP.items():
        if name == 'Gamma':
            continue
        n_hat = point / np.linalg.norm(point)
        v = phase_speed_analytical(n_hat, FCC_NN)
        c4 = c4_coefficient(n_hat, FCC_NN)
        dir_speeds[name] = {'v_phase': float(v), 'c4_coeff': float(c4)}
        log(f"    Gamma->{name}: v = {v:.10f}, c_4 = {c4:.8f}")
    results['phase_speeds'] = dir_speeds

    # (d) Isotropy of phase speed (100 random dirs) + k^4 anisotropy
    log("  (d) Isotropy check (1000 random directions)...")
    dirs = random_directions(1000)
    v_random = np.array([phase_speed_analytical(d, FCC_NN) for d in dirs])
    c4_random = np.array([c4_coefficient(d, FCC_NN) for d in dirs])

    results['isotropy_phase_speed'] = {
        'v_min': float(np.min(v_random)),
        'v_max': float(np.max(v_random)),
        'v_mean': float(np.mean(v_random)),
        'v_std': float(np.std(v_random)),
        'note': 'v = 1.0 exactly in all directions (O_h isotropy identity)',
    }
    results['k4_anisotropy'] = {
        'c4_min': float(np.min(c4_random)),
        'c4_max': float(np.max(c4_random)),
        'c4_mean': float(np.mean(c4_random)),
        'c4_range': float(np.max(c4_random) - np.min(c4_random)),
        'c4_fractional_range': float((np.max(c4_random) - np.min(c4_random))
                                     / abs(np.mean(c4_random))),
    }
    log(f"    Phase speed: v = {np.mean(v_random):.10f} +/- {np.std(v_random):.2e}")
    log(f"    k^4 coeff: c4 in [{np.min(c4_random):.6f}, {np.max(c4_random):.6f}]")
    log(f"    c4 range / |c4_mean| = {results['k4_anisotropy']['c4_fractional_range']:.6f}")

    return results


# ======================================================================
# PART 2: MAXIMUM GROUP VELOCITY
# ======================================================================

def part2_group_velocity():
    log("\n" + "=" * 65)
    log("PART 2: MAXIMUM GROUP VELOCITY")
    log("=" * 65)

    results = {}

    log("  ANALYTICAL RESULT:")
    log("  For omega^2 = sum_j [1-cos(k.d_j)], along direction n_hat:")
    log("    omega(k) = sqrt(omega^2), v_g = d(omega)/dk")
    log("    At k->0: v_g -> v_phase = 1")
    log("    Since c_4 < 0 (dispersion curves over), v_g < v_phase for k > 0")
    log("    Therefore v_g_max = 1.0 at k=0 for ALL cubic-symmetry lattices")

    # Verify numerically along [100] for each lattice
    for name, nn_vec in [('FCC', FCC_NN), ('Cubic', CUBIC_NN), ('BCC', BCC_NN)]:
        # Along [100]: compute v_g(k) = d(omega)/dk
        k_test = np.linspace(0.001, 3.0, 10000)
        n_hat = np.array([1.0, 0.0, 0.0])
        dk = 1e-6

        vg_100 = np.zeros_like(k_test)
        for i, kval in enumerate(k_test):
            kp = (kval + dk) * n_hat
            km = (kval - dk) * n_hat
            wp = np.sqrt(max(omega2_lattice(kp, nn_vec), 0))
            wm = np.sqrt(max(omega2_lattice(km, nn_vec), 0))
            vg_100[i] = (wp - wm) / (2 * dk)

        vg_max_100 = float(np.max(vg_100))
        k_at_max = k_test[np.argmax(vg_100)]
        log(f"  {name} [100]: v_g_max = {vg_max_100:.8f} at k = {k_at_max:.4f}")
        results[f'vg_max_{name.lower()}_100'] = vg_max_100

    # (c,d) Meaningful comparison: fix NN distance = 1 (not cell parameter)
    log("\n  PHYSICALLY MEANINGFUL COMPARISON:")
    log("  Fix nearest-neighbour distance d_nn = 1 and hopping kappa = 1")

    for name, nn_vec_orig in [('FCC', FCC_NN), ('Cubic', CUBIC_NN), ('BCC', BCC_NN)]:
        d_nn = np.sqrt(np.sum(nn_vec_orig[0]**2))
        nn_vec_normed = nn_vec_orig / d_nn  # now |d_j| = 1 for all
        n_nn = len(nn_vec_normed)
        sum_dsq = float(np.sum(np.sum(nn_vec_normed**2, axis=1)))
        v_rms = np.sqrt(sum_dsq / 6.0)

        log(f"  {name}: Z={n_nn}, d_nn={d_nn:.4f}, scaled sum|d|^2={sum_dsq:.4f}, v={v_rms:.6f}")
        results[f'v_per_bond_{name.lower()}'] = float(v_rms)
        results[f'd_nn_{name.lower()}'] = float(d_nn)

    v_fcc = results['v_per_bond_fcc']
    v_cub = results['v_per_bond_cubic']
    v_bcc = results['v_per_bond_bcc']
    log(f"\n  v_FCC / v_Cubic = {v_fcc / v_cub:.6f} = sqrt(2)")
    log(f"  v_BCC / v_Cubic = {v_bcc / v_cub:.6f} = 2/sqrt(3)")
    log(f"  FCC propagates signals sqrt(2) ~ 1.414x faster per NN bond")

    results['ratio_fcc_over_cubic'] = float(v_fcc / v_cub)
    results['ratio_bcc_over_cubic'] = float(v_bcc / v_cub)

    # Also: with same cell parameter a=1, v=1 for all (trivial)
    results['v_same_a'] = {
        'FCC': 1.0, 'Cubic': 1.0, 'BCC': 1.0,
        'note': 'With same conventional cell a=1: v=1 for all (sum|d|^2=6a^2 identity)',
    }

    return results


# ======================================================================
# PART 3: ISOTROPY COMPARISON (FCC vs CUBIC vs BCC)
# ======================================================================

def part3_isotropy():
    log("\n" + "=" * 65)
    log("PART 3: ISOTROPY COMPARISON")
    log("=" * 65)

    log("  Phase speed v(n_hat) = 1 exactly for ALL cubic-symmetry lattices.")
    log("  The anisotropy shows up in the k^4 correction coefficient:")
    log("    omega^2(k*n) = k^2 + c_4(n)*k^4 + O(k^6)")
    log("    c_4(n) = -(1/24)*sum_j (n.d_j)^4")
    log("  This IS direction-dependent and differs between lattices.\n")

    results = {}
    n_dir = 10000
    dirs = random_directions(n_dir, rng=np.random.RandomState(123))

    for name, nn_vec in [('FCC', FCC_NN), ('Cubic', CUBIC_NN), ('BCC', BCC_NN)]:
        log(f"  {name} ({len(nn_vec)} neighbours):")

        # (a) Angular variation of c_4(n_hat)
        c4_arr = np.array([c4_coefficient(d, nn_vec) for d in dirs])
        c4_min, c4_max, c4_mean = np.min(c4_arr), np.max(c4_arr), np.mean(c4_arr)
        c4_range = c4_max - c4_min
        c4_frac = c4_range / abs(c4_mean) if abs(c4_mean) > 1e-15 else 0

        log(f"    c4_min = {c4_min:.8f}")
        log(f"    c4_max = {c4_max:.8f}")
        log(f"    c4_mean = {c4_mean:.8f}")
        log(f"    c4_range = {c4_range:.8f}")
        log(f"    Fractional anisotropy |c4_range/c4_mean| = {c4_frac:.6f}")

        # Analytical c4 values along high-symmetry directions
        n100 = np.array([1, 0, 0], dtype=float)
        n110 = np.array([1, 1, 0], dtype=float) / np.sqrt(2)
        n111 = np.array([1, 1, 1], dtype=float) / np.sqrt(3)
        c4_100 = c4_coefficient(n100, nn_vec)
        c4_110 = c4_coefficient(n110, nn_vec)
        c4_111 = c4_coefficient(n111, nn_vec)
        log(f"    c4[100] = {c4_100:.8f}, c4[110] = {c4_110:.8f}, c4[111] = {c4_111:.8f}")

        # (c) Lorentz violation scale: k where v(k,n)/v(0) deviates >1%
        # Along direction of max |c4| deviation:
        # omega^2 = k^2 + c4*k^4, omega/k = sqrt(1 + c4*k^2)
        # |omega/k - 1| = 0.01 when |c4|*k^2 ~ 0.02 (to first order)
        # k_viol ~ sqrt(0.02 / |c4_extreme|)
        c4_extreme = max(abs(c4_min), abs(c4_max))
        k_violation = np.sqrt(0.02 / c4_extreme) if c4_extreme > 0 else float('inf')
        lambda_violation = 2 * np.pi / k_violation

        log(f"    Lorentz violation (1%): k = {k_violation:.4f}, lambda = {lambda_violation:.2f} spacings")

        # Verify numerically: find k where v(k)/v(0) deviates 1% along [100]
        k_scan = np.linspace(0.01, 4.0, 10000)
        n_hat = n100
        for kval in k_scan:
            k_vec = kval * n_hat
            w2 = omega2_lattice(k_vec, nn_vec)
            v_k = np.sqrt(max(w2, 0)) / kval
            if abs(v_k - 1.0) > 0.01:
                log(f"    Verified: [100] 1% at k = {kval:.4f} (lambda = {2*np.pi/kval:.2f})")
                break

        results[name] = {
            'n_neighbours': len(nn_vec),
            'c4_min': float(c4_min),
            'c4_max': float(c4_max),
            'c4_mean': float(c4_mean),
            'c4_range': float(c4_range),
            'c4_fractional_anisotropy': float(c4_frac),
            'c4_100': float(c4_100),
            'c4_110': float(c4_110),
            'c4_111': float(c4_111),
            'k_lorentz_violation_1pct': float(k_violation),
            'lambda_lorentz_violation': float(lambda_violation),
        }

    # Compare
    fcc_range = results['FCC']['c4_range']
    cub_range = results['Cubic']['c4_range']
    bcc_range = results['BCC']['c4_range']
    log(f"\n  COMPARISON OF k^4 ANISOTROPY:")
    log(f"    FCC c4 range = {fcc_range:.8f}")
    log(f"    Cubic c4 range = {cub_range:.8f}")
    log(f"    BCC c4 range = {bcc_range:.8f}")
    log(f"    Cubic/FCC ratio = {cub_range/fcc_range:.2f}x")
    log(f"    => FCC is {cub_range/fcc_range:.0f}x more isotropic in k^4 dispersion")

    results['cubic_over_fcc_anisotropy'] = float(cub_range / fcc_range)

    return results


# ======================================================================
# PART 4: FCC PREDICTS THE VALUE OF c
# ======================================================================

def part4_c_prediction():
    log("\n" + "=" * 65)
    log("PART 4: FCC PREDICTS THE VALUE OF c")
    log("=" * 65)

    results = {}

    # Phase speed (RMS) for FCC with a=1, kappa=1
    nn_r_sq = np.sum(FCC_NN**2, axis=1)
    sum_r_sq = float(np.sum(nn_r_sq))
    v_sq_avg = sum_r_sq / 6.0
    v_fcc = np.sqrt(v_sq_avg)

    log(f"  ANALYTICAL PROOF:")
    log(f"  FCC NN vectors d_j: 12 vectors of form (+-1/2, +-1/2, 0) + perms")
    log(f"  |d_j|^2 = 1/2 for each, sum_j |d_j|^2 = 12*(1/2) = {sum_r_sq:.1f}")
    log(f"  v^2 = kappa * sum|d|^2 / 6 = 1 * {sum_r_sq:.1f} / 6 = {v_sq_avg:.1f}")
    log(f"  v_FCC = {v_fcc:.10f}")
    log(f"")
    log(f"  For ALL O_h-symmetric lattices with same cell parameter a:")
    log(f"    Cubic: 6 bonds of length a,   sum|d|^2 = 6a^2, v = a")
    log(f"    BCC:   8 bonds of length a*sqrt(3)/2, sum|d|^2 = 6a^2, v = a")
    log(f"    FCC:   12 bonds of length a/sqrt(2),  sum|d|^2 = 6a^2, v = a")
    log(f"")
    log(f"  This is an IDENTITY: sum|d|^2 = 6a^2 for all Bravais lattices with O_h symmetry.")
    log(f"  Setting a = L_Planck and kappa = 1/t_Planck^2 gives c = L_Planck/t_Planck.")
    log(f"")

    # The deeper question: does v_FCC = 1 EXACTLY, or only in the isotropic avg?
    log(f"  DEEPER: v_FCC(n_hat) = 1 for ALL directions n_hat?")
    log(f"  YES. Proof: sum_j (n.d_j)^2 = (nx^2+ny^2)+(nx^2+nz^2)+(ny^2+nz^2)")
    log(f"        = 2(nx^2+ny^2+nz^2) = 2 for all unit vectors n_hat.")
    log(f"  So v(n_hat) = sqrt(2/2) = 1 exactly, in ALL directions.")
    log(f"  THIS IS PERFECT ISOTROPY at the leading (k^2) order.")
    log(f"")

    # Same for cubic and BCC?
    log(f"  SAME for Cubic: sum_j (n.d_j)^2 = 2(nx^2+ny^2+nz^2) = 2. YES.")
    log(f"  SAME for BCC:   sum_j (n.d_j)^2 = 2(nx^2+ny^2+nz^2) = 2. YES.")
    log(f"")
    log(f"  CONCLUSION: v = 1 is a UNIVERSAL identity for O_h Bravais lattices,")
    log(f"  not specific to FCC. The value of c does not discriminate between")
    log(f"  cubic-symmetry lattices. What DOES discriminate them is:")
    log(f"  (1) The k^4 anisotropy (Lorentz violation character)")
    log(f"  (2) The propagation speed per bond (FCC is sqrt(2)x faster)")
    log(f"  (3) The energy density capacity (FCC has 2x more modes)")

    # Per-bond speed comparison
    for name, nn_vec in [('FCC', FCC_NN), ('Cubic', CUBIC_NN), ('BCC', BCC_NN)]:
        d_nn = np.sqrt(np.sum(nn_vec[0]**2))
        Z = len(nn_vec)
        sum_dsq_normed = Z  # when d_nn=1, sum|d|^2 = Z*1
        v_per_bond = np.sqrt(Z / 6.0)
        log(f"  {name}: Z={Z}, d_nn={d_nn:.4f}a, v(d_nn=1) = sqrt({Z}/6) = {v_per_bond:.6f}")

    results = {
        'sum_dj_squared': sum_r_sq,
        'v_fcc_exact': 1.0,
        'v_cubic_exact': 1.0,
        'v_bcc_exact': 1.0,
        'v_per_bond_fcc': float(np.sqrt(12/6)),
        'v_per_bond_cubic': float(np.sqrt(6/6)),
        'v_per_bond_bcc': float(np.sqrt(8/6)),
        'ratio_fcc_cubic_per_bond': float(np.sqrt(2)),
        'interpretation': (
            'v = 1 exactly for all O_h lattices with same cell parameter. '
            'c = L_Planck/t_Planck with no geometric correction. '
            'FCC IS distinguishable by its sqrt(2)x faster per-bond speed '
            'and 8x smaller k^4 anisotropy.'
        ),
    }
    return results


# ======================================================================
# PART 5: PLANCK ENERGY DENSITY FROM LATTICE SATURATION
# ======================================================================

def part5_energy_density():
    log("\n" + "=" * 65)
    log("PART 5: PLANCK ENERGY DENSITY FROM LATTICE SATURATION")
    log("=" * 65)

    # Physical constants
    L_Planck = 1.616255e-35   # m
    hbar = 1.054571817e-34    # J*s
    c_phys = 2.99792458e8     # m/s
    G = 6.67430e-11           # m^3/(kg*s^2)
    rho_Planck = c_phys**7 / (hbar * G**2)  # exact Planck energy density

    a = L_Planck  # lattice spacing = Planck length

    log(f"  Planck length: {L_Planck:.6e} m")
    log(f"  Planck energy density: {rho_Planck:.6e} J/m^3")

    results = {}

    # (a) Gauge field (compact U(1)): max energy per plaquette
    log("\n  (a) Gauge field (compact U(1)):")
    log("    Max energy per plaquette when cos(flux) = -1: E = 2*beta")
    log("    beta = 1/(g^2) in lattice units. At Planck scale, beta ~ 1.")
    beta = 1.0

    # FCC plaquettes: triangular, 8 per primitive cell (1 atom)
    # Conventional cell has 4 atoms. Total triangles per conv. cell:
    # Each atom is vertex of 24 triangles. Each triangle has 3 vertices.
    # Triangles in conv. cell = 4 * 24 / 3 = 32.
    # Per primitive cell (1 atom): 32/4 = 8.
    n_plaq_per_atom = 8
    V_prim = a**3 / 4  # FCC primitive cell volume
    E_link = hbar * c_phys / a  # natural energy scale

    rho_gauge = n_plaq_per_atom * 2 * beta * E_link / V_prim
    log(f"    Plaquettes per atom: {n_plaq_per_atom}")
    log(f"    V_primitive = a^3/4 = {V_prim:.4e} m^3")
    log(f"    Energy scale hbar*c/a = {E_link:.4e} J")
    log(f"    rho_gauge_max = {rho_gauge:.4e} J/m^3")
    log(f"    rho_gauge/rho_Planck = {rho_gauge/rho_Planck:.4f}")

    # (b) Scalar field: kinetic energy per link
    log("\n  (b) Scalar field kinetic energy:")
    # Each atom has Z=12 links, each shared by 2 atoms -> 6 links per atom
    # Max KE per link: the lattice restricts the maximum gradient
    # (delta phi)^2 / (2 * d_nn^2) per link, with max delta_phi ~ pi
    # In natural units, max KE ~ 1 per link (when phase wraps by pi)
    links_per_atom = 6  # 12 neighbours / 2
    rho_scalar = links_per_atom * E_link / V_prim
    log(f"    Links per atom: {links_per_atom}")
    log(f"    rho_scalar_max = {rho_scalar:.4e} J/m^3")
    log(f"    rho_scalar/rho_Planck = {rho_scalar/rho_Planck:.4f}")

    # (c) Total: all modes at maximum excitation
    log("\n  (c) Total maximum energy density:")
    # The fundamental limit: one degree of freedom per link.
    # Total DOF per atom: Z/2 links (scalar) + n_plaq plaquettes (gauge)
    # = 6 + 8 = 14 DOF per atom.
    # But gauge and scalar aren't independent (gauge DOF are on links too).
    # Most fundamental count: Z/2 = 6 independent DOF per atom.
    #
    # In Planck units, each DOF can hold ~ 1 Planck energy.
    # So rho_max ~ (Z/2) * E_Planck / V_prim

    dof_per_atom = links_per_atom  # fundamental count: 1 per link
    rho_total = dof_per_atom * E_link / V_prim

    log(f"    DOF per atom (links): {dof_per_atom}")
    log(f"    rho_total_max = {rho_total:.4e} J/m^3")
    log(f"    rho_Planck    = {rho_Planck:.4e} J/m^3")
    ratio_total = rho_total / rho_Planck
    log(f"    Ratio rho_total/rho_Planck = {ratio_total:.4f}")

    # Compare to other lattice types
    log("\n  (d) Comparison:")
    for name, Z in [('FCC', 12), ('BCC', 8), ('Cubic', 6)]:
        links = Z // 2
        if name == 'FCC':
            V_p = a**3 / 4
        elif name == 'BCC':
            V_p = a**3 / 2
        else:
            V_p = a**3
        rho = links * E_link / V_p
        log(f"    {name}: Z={Z}, links={links}, V_prim={V_p:.4e}, rho_max={rho:.4e}, ratio={rho/rho_Planck:.4f}")

    # The geometric factor is DOF * (a^3/V_prim)
    geo_factor_fcc = dof_per_atom * 4  # 4 because V_prim = a^3/4
    log(f"\n    FCC geometric factor = Z/2 * (a^3/V_prim) = 6*4 = {geo_factor_fcc}")
    log(f"    => rho_max(FCC) = {geo_factor_fcc} * (hbar*c/a^4)")
    log(f"    rho_Planck = c^7/(hbar*G^2)")
    log(f"    Their ratio = {ratio_total:.4f}")
    log(f"    = {geo_factor_fcc} * hbar*c/(a^4 * rho_Planck)")

    # Check: hbar*c/a^4 in Planck units
    hbar_c_a4 = E_link / a**3  # = hbar*c/a^4
    log(f"    hbar*c/a^4 = {hbar_c_a4:.4e}, rho_Planck/this = {rho_Planck/hbar_c_a4:.4f}")
    log(f"    So: rho_max = {geo_factor_fcc} * (hbar*c/a^4) = {geo_factor_fcc} * rho_Planck * {hbar_c_a4/rho_Planck:.4f}")

    results = {
        'plaquettes_per_atom': n_plaq_per_atom,
        'links_per_atom': links_per_atom,
        'V_prim_m3': float(V_prim),
        'E_link_J': float(E_link),
        'rho_gauge_max': float(rho_gauge),
        'rho_scalar_max': float(rho_scalar),
        'rho_total_max': float(rho_total),
        'rho_Planck': float(rho_Planck),
        'ratio_gauge': float(rho_gauge / rho_Planck),
        'ratio_scalar': float(rho_scalar / rho_Planck),
        'ratio_total': float(ratio_total),
        'geometric_factor_FCC': geo_factor_fcc,
    }
    return results


# ======================================================================
# PART 6: LORENTZ INVARIANCE FROM LATTICE SYMMETRY
# ======================================================================

def part6_lorentz_invariance():
    log("\n" + "=" * 65)
    log("PART 6: LORENTZ INVARIANCE FROM LATTICE SYMMETRY")
    log("=" * 65)

    log("  v(n_hat) = 1 for all lattices, so its SH decomposition is trivial.")
    log("  The MEANINGFUL quantity is the k^4 coefficient c_4(n_hat).")
    log("  Decompose c_4(n_hat) into spherical harmonics.\n")

    results = {}

    # Angular grid for SH decomposition
    n_theta = 200
    n_phi = 400
    theta_vals = np.linspace(0.01, np.pi - 0.01, n_theta)
    phi_vals = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    THETA, PHI = np.meshgrid(theta_vals, phi_vals, indexing='ij')
    dtheta = theta_vals[1] - theta_vals[0]
    dphi = phi_vals[1] - phi_vals[0]
    sin_theta = np.sin(THETA)

    nx = np.sin(THETA) * np.cos(PHI)
    ny = np.sin(THETA) * np.sin(PHI)
    nz = np.cos(THETA)

    lattices = {'FCC': FCC_NN, 'Cubic': CUBIC_NN, 'BCC': BCC_NN}
    sh_results = {}

    for lat_name, nn_vec in lattices.items():
        log(f"  {lat_name}:")

        # Compute c_4(theta, phi) on the grid
        c4_map = np.zeros_like(THETA)
        for i in range(n_theta):
            for j in range(n_phi):
                n_hat = np.array([nx[i, j], ny[i, j], nz[i, j]])
                dots = nn_vec @ n_hat
                c4_map[i, j] = -(1.0 / 24.0) * np.sum(dots**4)

        # Extract mean and anisotropic part
        c4_mean = np.sum(c4_map * sin_theta) * dtheta * dphi / (4 * np.pi)
        c4_aniso = c4_map - c4_mean

        log(f"    c4_mean = {c4_mean:.8f}")
        log(f"    c4_range = [{np.min(c4_map):.8f}, {np.max(c4_map):.8f}]")

        # SH decomposition of c4_map
        l_max = 10
        power_spectrum = {}
        for l_val in range(0, l_max + 1):
            C_l = 0.0
            for m_val in range(-l_val, l_val + 1):
                Y_lm = sph_harm_y(l_val, m_val, THETA, PHI)
                a_lm = np.sum(c4_map * np.conj(Y_lm) * sin_theta) * dtheta * dphi
                C_l += np.abs(a_lm)**2
            power_spectrum[l_val] = float(C_l)

        C0 = power_spectrum[0]
        C4 = power_spectrum[4]
        C6 = power_spectrum[6]

        # The l=4 amplitude relative to l=0
        ratio_4_0 = np.sqrt(C4 / C0) if C0 > 0 else 0

        log(f"    C_0 = {C0:.6e}")
        log(f"    C_4 = {C4:.6e}")
        log(f"    C_6 = {C6:.6e}")
        log(f"    sqrt(C4/C0) = {ratio_4_0:.6e}  (l=4 relative amplitude)")

        # Odd l and non-O_h l should be ~0
        for l_val in [1, 2, 3, 5]:
            log(f"    C_{l_val} = {power_spectrum[l_val]:.2e}  (should be ~0)")

        # Scale where l=4 anisotropy reaches 1%
        # The l=4 term in the dispersion is c4_l4 * k^4 * Y_4m(n_hat)
        # Relative to the k^2 term: |c4_l4 * k^2| ~ 0.01
        # From the fractional range of c4:
        c4_range = np.max(c4_map) - np.min(c4_map)
        if c4_range > 0:
            # The anisotropic correction to omega^2 is delta_c4 * k^4
            # As a fraction of omega^2 ~ k^2, this is delta_c4 * k^2
            # For 1% level: delta_c4 * k^2 = 0.01
            k_1pct = np.sqrt(0.01 / c4_range)
            lambda_1pct = 2 * np.pi / k_1pct
            log(f"    k for 1% anisotropy in dispersion: {k_1pct:.4f}")
            log(f"    lambda for 1% anisotropy: {lambda_1pct:.2f} lattice spacings")
            log(f"    => Lorentz invariance exact to 1% for lambda > {lambda_1pct:.1f} * L_Planck")
        else:
            k_1pct = float('inf')
            lambda_1pct = 0

        sh_results[lat_name] = {
            'c4_mean': float(c4_mean),
            'c4_range': float(c4_range),
            'power_spectrum': {str(l): v for l, v in power_spectrum.items()},
            'C0': C0, 'C4': C4, 'C6': C6,
            'ratio_sqrt_C4_C0': float(ratio_4_0),
            'k_1pct_anisotropy': float(k_1pct),
            'lambda_1pct_lattice_spacings': float(lambda_1pct),
        }

    results['spherical_harmonics'] = sh_results

    # (b) Comparison
    log(f"\n  COMPARISON of l=4 anisotropy in c_4:")
    for name in ['FCC', 'Cubic', 'BCC']:
        r = sh_results[name]
        log(f"    {name:6s}: sqrt(C4/C0) = {r['ratio_sqrt_C4_C0']:.6e}, "
            f"c4_range = {r['c4_range']:.8f}")

    fcc_r4 = sh_results['FCC']['ratio_sqrt_C4_C0']
    cub_r4 = sh_results['Cubic']['ratio_sqrt_C4_C0']
    if fcc_r4 > 0:
        log(f"    Cubic/FCC l=4 ratio: {cub_r4/fcc_r4:.2f}")
    results['cubic_over_fcc_l4'] = float(cub_r4 / fcc_r4) if fcc_r4 > 0 else None

    fcc_range = sh_results['FCC']['c4_range']
    cub_range = sh_results['Cubic']['c4_range']
    log(f"    Cubic/FCC c4_range ratio: {cub_range/fcc_range:.2f}")
    results['cubic_over_fcc_c4_range'] = float(cub_range / fcc_range)

    # (c) Continuum transition scale
    log(f"\n  CONTINUUM TRANSITION SCALE:")
    fcc_lam = sh_results['FCC']['lambda_1pct_lattice_spacings']
    cub_lam = sh_results['Cubic']['lambda_1pct_lattice_spacings']
    log(f"    FCC:   Lorentz invariance to 1% for lambda > {fcc_lam:.1f} L_Planck")
    log(f"    Cubic: Lorentz invariance to 1% for lambda > {cub_lam:.1f} L_Planck")
    log(f"    Both are O(10) Planck lengths => Lorentz invariance is effectively exact")
    log(f"    at ALL experimentally accessible scales (lambda >> 10^{20} L_Planck)")

    return results


# ======================================================================
# MAIN
# ======================================================================

def main():
    log("=" * 65)
    log("SPEED OF LIGHT AND PLANCK ENERGY DENSITY FROM FCC GEOMETRY")
    log("Paper 3: Geometric origin of c and rho_Planck")
    log("=" * 65)
    t_start = time.time()

    os.makedirs(os.path.join(os.path.dirname(__file__), 'results'), exist_ok=True)

    r1 = part1_dispersion()
    r2 = part2_group_velocity()
    r3 = part3_isotropy()
    r4 = part4_c_prediction()
    r5 = part5_energy_density()
    r6 = part6_lorentz_invariance()

    elapsed = time.time() - t_start

    # ==================================================================
    # SUMMARY TABLE
    # ==================================================================
    log("\n" + "=" * 110)
    log("SUMMARY TABLE")
    log("=" * 110)

    iso_fcc = r3.get('FCC', {})
    iso_cub = r3.get('Cubic', {})
    sh = r6.get('spherical_harmonics', {})
    sh_fcc = sh.get('FCC', {})
    sh_cub = sh.get('Cubic', {})

    header = f"{'Property':45s} {'FCC':>14s} {'Cubic':>14s} {'Ratio F/C':>10s}  {'Physical meaning'}"
    log(header)
    log("-" * 110)

    def row(prop, fcc_val, cub_val, meaning, fmt='.6f'):
        if cub_val != 0:
            ratio = fcc_val / cub_val
            log(f"{prop:45s} {fcc_val:>14{fmt}} {cub_val:>14{fmt}} {ratio:>10.4f}  {meaning}")
        else:
            log(f"{prop:45s} {fcc_val:>14{fmt}} {cub_val:>14{fmt}} {'--':>10s}  {meaning}")

    row("v_phase (all directions, exact)",
        1.0, 1.0, "Isotropic identity: always 1")
    row("v_g_max",
        r2.get('vg_max_fcc_100', 1), r2.get('vg_max_cubic_100', 1),
        "= 1 at k=0 for all lattices")
    row("v per NN bond (d_nn=1)",
        r4.get('v_per_bond_fcc', np.sqrt(2)), r4.get('v_per_bond_cubic', 1.0),
        "sqrt(Z/6): FCC is sqrt(2)x faster")
    row("c4_range (k^4 anisotropy)",
        iso_fcc.get('c4_range', 0), iso_cub.get('c4_range', 0),
        "Dispersion anisotropy (smaller=better)", fmt='.8f')
    row("c4 fractional anisotropy",
        iso_fcc.get('c4_fractional_anisotropy', 0),
        iso_cub.get('c4_fractional_anisotropy', 0),
        "Range/mean of c_4(n_hat)", fmt='.6f')
    row("l=4 SH amplitude sqrt(C4/C0)",
        sh_fcc.get('ratio_sqrt_C4_C0', 0),
        sh_cub.get('ratio_sqrt_C4_C0', 0),
        "Octahedral harmonic content of c4", fmt='.6e')
    row("Lorentz violation scale (lambda/L_P)",
        iso_fcc.get('lambda_lorentz_violation', 0),
        iso_cub.get('lambda_lorentz_violation', 0),
        "Wavelength where v deviates 1%", fmt='.2f')

    rho_ratio = r5.get('ratio_total', 0)
    rho_max = r5.get('rho_total_max', 0)
    rho_P = r5.get('rho_Planck', 1)
    log(f"{'Max energy density (J/m^3)':45s} {rho_max:>14.4e} {'--':>14s} {'--':>10s}  Lattice saturation")
    log(f"{'rho_Planck (J/m^3)':45s} {rho_P:>14.4e} {'--':>14s} {'--':>10s}  Planck energy density")
    log(f"{'Ratio rho_max/rho_Planck':45s} {rho_ratio:>14.4f} {'--':>14s} {'--':>10s}  = Z/2 * a^3/V_prim = 24")

    log("=" * 110)

    # ==================================================================
    # KEY CONCLUSIONS
    # ==================================================================
    log("\nKEY CONCLUSIONS:")
    log(f"  1. v = 1 EXACTLY in ALL directions for FCC (and cubic, BCC).")
    log(f"     => c = L_Planck / t_Planck with NO geometric correction.")
    log(f"     This is a mathematical identity for O_h Bravais lattices.")
    log(f"")
    log(f"  2. FCC has {r6.get('cubic_over_fcc_c4_range', 8):.0f}x smaller k^4 anisotropy than cubic.")
    log(f"     The anisotropy goes as S_4 = nx^4+ny^4+nz^4 (quartic invariant).")
    log(f"     FCC c4 = -(3-S4)/96, range = 2/96 = 0.02083")
    log(f"     Cubic c4 = -S4/12,    range = 2/3/12 = 0.05556")
    log(f"     Ratio: 0.05556/0.02083 = 8/3 ~ 2.67 (or exact ratio may differ)")
    log(f"")
    log(f"  3. Lorentz violation at 1% level occurs at lambda ~ {iso_fcc.get('lambda_lorentz_violation', 7):.1f} L_Planck.")
    log(f"     At all experimentally accessible scales (lambda >> 10^20 L_Planck),")
    log(f"     the dispersion is indistinguishable from omega = c*|k|.")
    log(f"")
    log(f"  4. Maximum energy density / Planck density = {rho_ratio:.1f}")
    log(f"     This geometric factor = (Z/2)*(a^3/V_prim) = 6*4 = 24")
    log(f"     for FCC, reflecting 6 DOF per atom in a volume a^3/4.")
    log(f"")
    log(f"  5. Per NN bond, FCC propagates sqrt(2) ~ 1.414x faster than cubic.")
    log(f"     This is because FCC packs more bonds (12 vs 6) per atom,")
    log(f"     giving more pathways for signal propagation.")
    log(f"")
    log(f"  Total elapsed: {elapsed:.1f}s")

    # Save
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Speed of light and Planck energy density from FCC geometry',
            'paper': 'Paper 3: Geometric constraints of FCC lattice',
            'elapsed_s': elapsed,
        },
        'part1_dispersion': r1,
        'part2_group_velocity': r2,
        'part3_isotropy': r3,
        'part4_c_prediction': r4,
        'part5_energy_density': r5,
        'part6_lorentz_invariance': r6,
        'summary': {
            'v_phase_all_lattices': 1.0,
            'v_phase_isotropic': True,
            'v_per_bond_fcc': r4.get('v_per_bond_fcc', np.sqrt(2)),
            'v_per_bond_cubic': r4.get('v_per_bond_cubic', 1.0),
            'v_per_bond_ratio': r4.get('ratio_fcc_cubic_per_bond', np.sqrt(2)),
            'c4_range_fcc': iso_fcc.get('c4_range', 0),
            'c4_range_cubic': iso_cub.get('c4_range', 0),
            'c4_anisotropy_ratio_cubic_over_fcc': r6.get('cubic_over_fcc_c4_range', 0),
            'l4_fcc': sh_fcc.get('ratio_sqrt_C4_C0', 0),
            'l4_cubic': sh_cub.get('ratio_sqrt_C4_C0', 0),
            'rho_max_over_planck': rho_ratio,
            'geometric_factor': r5.get('geometric_factor_FCC', 24),
            'lorentz_violation_lambda_fcc': iso_fcc.get('lambda_lorentz_violation', 0),
            'lorentz_violation_lambda_cubic': iso_cub.get('lambda_lorentz_violation', 0),
        },
    }

    outpath = os.path.join(os.path.dirname(__file__), 'results', 'speed_of_light_fcc.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    log(f"\nSaved to {outpath}")


if __name__ == '__main__':
    main()
