#!/usr/bin/env python3
"""
Wilson Fermions on FCC Lattice
===============================
Naive fermions on FCC have 95 doublers. Wilson fermions add a
second-derivative term that lifts doublers via explicit chiral symmetry
breaking. On cubic lattice: Wilson reduces 8 -> 1 species.
On FCC: how many survive?

Wilson Dirac operator:
  D_W(k) = sum_mu (d_mu . sigma) sin(k.d_mu) + r * sum_mu (1 - cos(k.d_mu)) * I
  = D_naive(k) + r * W(k) * I

Zeros of det(D_W) at m0 = 0 give the physical species count.
"""

import numpy as np
from scipy.optimize import minimize
import json, os, time
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# Constants
G_SQ = np.pi**2 / 108
M_E_EXPT = 0.51099895

# 12 FCC NN vectors
NN = np.array([
    [ 1, 1, 0],[ 1,-1, 0],[-1, 1, 0],[-1,-1, 0],
    [ 1, 0, 1],[ 1, 0,-1],[-1, 0, 1],[-1, 0,-1],
    [ 0, 1, 1],[ 0, 1,-1],[ 0,-1, 1],[ 0,-1,-1],
], dtype=np.float64) / 2.0

# Reciprocal lattice vectors
_A1=np.array([0,1,1])/2.; _A2=np.array([1,0,1])/2.; _A3=np.array([1,1,0])/2.
_vol = np.dot(_A1, np.cross(_A2, _A3))
B1 = 2*np.pi*np.cross(_A2,_A3)/_vol
B2 = 2*np.pi*np.cross(_A3,_A1)/_vol
B3 = 2*np.pi*np.cross(_A1,_A2)/_vol
BD = np.zeros((3, 12))
for i, b in enumerate([B1, B2, B3]):
    for mu in range(12):
        BD[i, mu] = np.dot(b, NN[mu])

# Pauli matrices
sigma = [
    np.array([[0, 1], [1, 0]], dtype=complex),    # sigma_x
    np.array([[0, -1j], [1j, 0]], dtype=complex),  # sigma_y
    np.array([[1, 0], [0, -1]], dtype=complex),    # sigma_z
]
I2 = np.eye(2, dtype=complex)


# =====================================================================
# DIRAC OPERATOR
# =====================================================================

def D_wilson(kd_vals, r_wilson, m0=0.0):
    """Wilson Dirac operator at a single k-point.

    D_W = sum_mu (d_mu . sigma) sin(kd_mu) + [m0 + r * W(k)] * I
    where W(k) = sum_mu (1 - cos(kd_mu))

    kd_vals: array of 12 values k.d_mu
    Returns: 2x2 complex matrix
    """
    D = m0 * I2.copy()

    # Wilson term: r * sum_mu (1 - cos(kd_mu))
    W = sum(1.0 - np.cos(kd_vals[mu]) for mu in range(12))
    D += r_wilson * W * I2

    # Naive Dirac term: sum_mu (d_mu . sigma) sin(kd_mu)
    for mu in range(12):
        d = NN[mu]
        D += np.sin(kd_vals[mu]) * (d[0]*sigma[0] + d[1]*sigma[1] + d[2]*sigma[2])

    return D


def det_Dw(kd_vals, r_wilson, m0=0.0):
    """det(D_W) at one k-point."""
    D = D_wilson(kd_vals, r_wilson, m0)
    return np.linalg.det(D)


def abs_det_Dw(t1, t2, t3, r_wilson, m0=0.0):
    """Compute |det(D_W)| from reduced coordinates."""
    kd = np.array([t1*BD[0,mu] + t2*BD[1,mu] + t3*BD[2,mu] for mu in range(12)])
    return abs(det_Dw(kd, r_wilson, m0))


# =====================================================================
# PART 1: ZERO COUNT — SPECIES COUNTING
# =====================================================================

def count_species(N, r_wilson, m0=0.0, det_threshold=0.1):
    """Count fermion species by finding zeros of det(D_W) on N^3 BZ grid."""
    log(f"    r={r_wilson:.2f}, m0={m0:.2f}: scanning {N}^3 grid ...")
    t = np.arange(N, dtype=np.float64) / N
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    t1 = T1.ravel(); t2 = T2.ravel(); t3 = T3.ravel()
    N3 = len(t1)

    # Compute |det(D_W)| at every k-point
    abs_dets = np.zeros(N3)
    for idx in range(N3):
        kd = np.array([t1[idx]*BD[0,mu] + t2[idx]*BD[1,mu] + t3[idx]*BD[2,mu]
                       for mu in range(12)])
        abs_dets[idx] = abs(det_Dw(kd, r_wilson, m0))

    # Find zeros: |det| < threshold
    # Threshold needs to scale with W(k) contribution
    # At k=0: W=0, det = m0. At BZ boundary: W ~ 12-16.
    zero_mask = abs_dets < det_threshold
    n_zero_points = int(np.sum(zero_mask))

    # Cluster nearby zeros
    zero_coords = np.column_stack([t1[zero_mask], t2[zero_mask], t3[zero_mask]])

    if len(zero_coords) == 0:
        log(f"      No zeros found (threshold {det_threshold})")
        return 0, [], abs_dets

    # Cluster by proximity in reduced coordinates (with PBC)
    clusters = []
    used = np.zeros(len(zero_coords), dtype=bool)
    cluster_radius = 3.0 / N  # cluster points within 3 grid spacings

    for i in range(len(zero_coords)):
        if used[i]: continue
        cluster = [i]
        used[i] = True
        for j in range(i+1, len(zero_coords)):
            if used[j]: continue
            dt = zero_coords[j] - zero_coords[i]
            dt -= np.round(dt)  # PBC
            if np.sqrt(np.sum(dt**2)) < cluster_radius:
                cluster.append(j)
                used[j] = True
        # Cluster centre
        centre = np.mean(zero_coords[cluster], axis=0)
        centre -= np.floor(centre)
        clusters.append({
            'centre': centre.tolist(),
            'n_points': len(cluster),
            'min_det': float(min(abs_dets[zero_mask][c] for c in cluster)),
        })

    n_species = len(clusters)
    log(f"      Zero points: {n_zero_points}, Clusters: {n_species}")

    return n_species, clusters, abs_dets


# =====================================================================
# PART 2: MASS SPECTRUM AT EACH ZERO
# =====================================================================

def mass_at_zero(cluster_centre, r_wilson):
    """Compute effective mass (curvature) at a det(D_W) zero.

    The 'mass' of a species is the eigenvalue gap of D_W near the zero.
    For the physical species at k=0: D_W(0) = m0*I, so mass = m0.
    For a doubler at k*: the effective mass depends on the curvature
    of the eigenvalues of D_W near k*.
    """
    t = np.array(cluster_centre)

    # Compute eigenvalues of D_W at the zero
    kd = np.array([t[0]*BD[0,mu] + t[1]*BD[1,mu] + t[2]*BD[2,mu] for mu in range(12)])
    D = D_wilson(kd, r_wilson, m0=0.0)
    evals = np.linalg.eigvalsh(np.real(D.conj().T @ D))  # |D|^2 eigenvalues
    gap = float(np.sqrt(min(evals)))  # smallest singular value

    # Second derivative: compute |det(D_W)| in a neighbourhood
    eps = 0.001
    d2_sum = 0.0
    for axis in range(3):
        dt_p = t.copy(); dt_p[axis] += eps
        dt_m = t.copy(); dt_m[axis] -= eps
        d_p = abs_det_Dw(dt_p[0], dt_p[1], dt_p[2], r_wilson)
        d_m = abs_det_Dw(dt_m[0], dt_m[1], dt_m[2], r_wilson)
        d_0 = abs_det_Dw(t[0], t[1], t[2], r_wilson)
        d2 = (d_p + d_m - 2*d_0) / eps**2
        d2_sum += d2

    # Effective mass ~ sqrt(d2_sum / 3) (from quadratic expansion of dispersion)
    m_eff = float(np.sqrt(abs(d2_sum) / 3)) if d2_sum > 0 else 0.0

    return gap, m_eff


# =====================================================================
# PART 3: ONE-LOOP SELF-ENERGY WITH WILSON TERM
# =====================================================================

def wilson_self_energy(N_grid, r_wilson):
    """Compute one-loop fermion self-energy with Wilson term.

    The Wilson term breaks chiral symmetry, generating an additive mass
    renormalization m_crit (the critical mass).

    Sigma(p=0) = g^2 * (1/N^3) sum_k [D_W(k)]^{-1} * vertex^2 / omega^2(k)

    Since D_W breaks chiral symmetry: Tr(Sigma) != 0 -> m_crit != 0.
    """
    log(f"    Computing Wilson self-energy (N={N_grid}, r={r_wilson:.2f}) ...")
    t = np.arange(N_grid, dtype=np.float64) / N_grid
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    t1 = T1.ravel(); t2 = T2.ravel(); t3 = T3.ravel()
    N3 = len(t1)

    # Exclude zero mode
    nz = ~((t1 == 0) & (t2 == 0) & (t3 == 0))
    t1 = t1[nz]; t2 = t2[nz]; t3 = t3[nz]
    Nk = len(t1)

    Sigma_trace = 0.0  # Tr(Sigma) -> additive mass
    Sigma_axial = 0.0  # Tr(sigma_i * Sigma) -> wave function renorm
    Z_sum = 0.0

    for idx in range(Nk):
        kd = np.array([t1[idx]*BD[0,mu] + t2[idx]*BD[1,mu] + t3[idx]*BD[2,mu]
                       for mu in range(12)])

        # Scalar propagator (gauge propagator)
        w2 = sum(1.0 - np.cos(kd[mu]) for mu in range(12))
        if w2 < 1e-15: continue
        G = 1.0 / w2

        # Wilson Dirac propagator at loop momentum k
        D = D_wilson(kd, r_wilson, m0=0.0)
        # S(k) = D^{-1}
        detD = np.linalg.det(D)
        if abs(detD) < 1e-15: continue
        S = np.linalg.inv(D)

        # Vertex: sum_mu (d_mu . sigma) cos(k.d_mu) (from expanding gauge coupling)
        # Seagull: -sum_mu I * sin(k.d_mu) ... but for the mass, the key is:

        # Sigma(0) ~ g^2 * (1/N3) sum_k Tr[S(k)] * G(k) * (vertex^2 terms)
        # For the TRACE (mass renorm): just sum Tr(S(k)) * G(k) * cos(k.d)
        # For simplicity, use the scalar self-energy structure:
        # m_crit ~ g^2 * (1/N3) sum_k sum_mu cos(k.d_mu) * Tr(S(k)) / (2 * w2)

        trS = np.trace(S)
        for mu in range(12):
            Sigma_trace += G_SQ * np.cos(kd[mu]) * np.real(trS) * G / (2.0 * N3)

        # Wave function renormalization: Z_F from Tr(sigma_i * Sigma)
        # Z_F = 1 + dSigma/dp_i at p=0
        for mu in range(12):
            # Derivative vertex: d_mu . sigma * cos(k.d_mu)
            dV = np.cos(kd[mu]) * (NN[mu,0]*sigma[0] + NN[mu,1]*sigma[1] + NN[mu,2]*sigma[2])
            # Contribution to Z
            Z_sum += G_SQ * np.real(np.trace(S @ dV)) * G / (2.0 * Nk)

    m_crit = float(np.real(Sigma_trace))
    Z_F = 1.0 + float(np.real(Z_sum))

    log(f"      m_crit (additive mass) = {m_crit:.6f}")
    log(f"      Z_F (wave function) = {Z_F:.6f}")
    log(f"      Chiral protection: {'YES (m_crit ~ 0)' if abs(m_crit) < 0.01 else 'NO (m_crit != 0)'}")

    return m_crit, Z_F


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("WILSON FERMIONS ON FCC LATTICE")
    log("=" * 72)
    log(f"  12 NN vectors, 3D Pauli spin structure")
    log(f"  D_W(k) = sum_mu (d.sigma) sin(kd) + r * sum_mu (1-cos(kd)) * I")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Wilson fermions on FCC lattice',
        },
    }

    # ═══════════════════════════════════════════
    # PART 1: SPECIES COUNTING
    # ═══════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 1: SPECIES COUNTING")
    log(f"{'='*72}")

    # First verify: r=0 (naive) should give 95 species
    log(f"\n  Naive fermions (r=0) — verification:")
    n_naive, cl_naive, _ = count_species(64, 0.0, det_threshold=0.01)
    log(f"    Species: {n_naive} (expected 95)")

    species_results = {}

    # Wilson at various r
    for r in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        log(f"\n  Wilson r = {r}:")

        # Use progressively finer grid
        for N_grid in [64, 128]:
            n_sp, clusters, dets = count_species(N_grid, r, det_threshold=0.5)
            if n_sp <= 10 or N_grid == 128:
                break

        # Refine: find exact zero locations using minimisation
        log(f"    Refining zero locations ...")
        refined_zeros = []
        for cl in clusters:
            t0 = np.array(cl['centre'])
            # Minimise |det(D_W)| near the cluster centre
            res = minimize(lambda x: abs_det_Dw(x[0]%1, x[1]%1, x[2]%1, r),
                           t0, method='Nelder-Mead',
                           options={'xatol': 1e-10, 'fatol': 1e-12, 'maxiter': 5000})
            if res.fun < 1e-4:
                t_opt = res.x % 1.0
                refined_zeros.append({
                    'position': t_opt.tolist(),
                    'det_at_zero': float(res.fun),
                })
            else:
                # Not a true zero — the Wilson mass lifted it
                pass

        n_true = len(refined_zeros)
        log(f"    True zeros (|det| < 1e-4): {n_true}")
        for i, z in enumerate(refined_zeros[:10]):
            t = z['position']
            is_origin = all(abs(x) < 0.01 or abs(x-1) < 0.01 for x in t)
            label = " <-- GAMMA POINT" if is_origin else ""
            log(f"      {i}: ({t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}) "
                f"|det|={z['det_at_zero']:.2e}{label}")

        species_results[f'r={r}'] = {
            'r': r, 'n_grid_zeros': n_sp, 'n_true_zeros': n_true,
            'zeros': refined_zeros[:20],
        }

    results['species_counting'] = species_results

    # ═══════════════════════════════════════════
    # PART 2: MASS SPECTRUM
    # ═══════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 2: MASS SPECTRUM AT ZEROS")
    log(f"{'='*72}")

    # Focus on r=1.0 (standard Wilson)
    r_std = 1.0
    key = f'r={r_std}'
    if key in species_results and species_results[key]['zeros']:
        zeros = species_results[key]['zeros']
        log(f"\n  Wilson r={r_std}: {len(zeros)} species")
        mass_data = []
        for i, z in enumerate(zeros):
            gap, m_eff = mass_at_zero(z['position'], r_std)
            log(f"    Species {i}: gap={gap:.6f}, m_eff={m_eff:.4f}")
            mass_data.append({'index': i, 'gap': float(gap), 'm_eff': float(m_eff),
                              'position': z['position']})
        results['mass_spectrum'] = mass_data
    else:
        log(f"  No zeros found at r={r_std}")
        results['mass_spectrum'] = []

    # ═══════════════════════════════════════════
    # PART 3: SELF-ENERGY
    # ═══════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 3: WILSON FERMION SELF-ENERGY")
    log(f"{'='*72}")

    se_results = {}
    for r in [0.5, 1.0, 1.5]:
        log(f"\n  r = {r}:")
        m_crit, Z_F = wilson_self_energy(48, r)
        se_results[f'r={r}'] = {
            'r': r, 'm_crit': m_crit, 'Z_F': Z_F,
        }

    results['self_energy'] = se_results

    # ═══════════════════════════════════════════
    # PART 4: IMPACT ON ELECTRON MASS
    # ═══════════════════════════════════════════
    log(f"\n{'='*72}")
    log("PART 4: ELECTRON MASS WITH WILSON FERMIONS")
    log(f"{'='*72}")

    # From fermion_mass_fcc.json: naive fermion mass = 0.507 MeV with Z_F = 1.026
    m_scalar_baseline = 0.526  # from Polyakov mechanism (scalar, N->inf)
    Z_F_naive = 1.0257
    m_naive = m_scalar_baseline * Z_F_naive / 1.065  # undo scalar T1u, apply fermion Z
    log(f"  Scalar baseline (Polyakov): {m_scalar_baseline} MeV")
    log(f"  Z_F (naive fermion): {Z_F_naive}")

    if 'r=1.0' in se_results:
        Z_F_wilson = se_results['r=1.0']['Z_F']
        m_crit_w = se_results['r=1.0']['m_crit']
        m_wilson = m_scalar_baseline * Z_F_wilson / 1.065
        log(f"  Z_F (Wilson r=1): {Z_F_wilson:.6f}")
        log(f"  m_crit (Wilson r=1): {m_crit_w:.6f}")
        log(f"  m_F (Wilson) = baseline * Z_F_W / Z_scalar = {m_wilson:.4f} MeV")
        log(f"  m_F/m_e = {m_wilson/M_E_EXPT:.4f}")
        results['electron_mass_wilson'] = {
            'Z_F_wilson': float(Z_F_wilson),
            'm_crit': float(m_crit_w),
            'm_wilson_mev': float(m_wilson),
            'ratio_to_me': float(m_wilson / M_E_EXPT),
        }
    else:
        log(f"  No Wilson self-energy at r=1.0")

    # ═══════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════
    log(f"\n{'='*72}")
    log("SUMMARY")
    log(f"{'='*72}")

    log(f"\n  Species count vs Wilson parameter r:")
    log(f"  {'r':>6s} {'Grid zeros':>12s} {'True zeros':>12s}")
    log(f"  {'-'*6} {'-'*12} {'-'*12}")
    for key, sr in sorted(species_results.items()):
        log(f"  {sr['r']:>6.2f} {sr['n_grid_zeros']:>12d} {sr['n_true_zeros']:>12d}")

    n_wilson_species = species_results.get('r=1.0', {}).get('n_true_zeros', '?')
    log(f"\n  n_species(naive, FCC) = 95")
    log(f"  n_species(Wilson r=1, FCC) = {n_wilson_species}")
    if isinstance(n_wilson_species, int):
        if n_wilson_species == 1:
            log(f"  Wilson fermions PERFECTLY reduce to 1 species on FCC!")
        elif n_wilson_species == 0:
            log(f"  Wilson term is TOO STRONG at r=1 -- all species lifted!")
            log(f"  Need smaller r to keep the physical species.")
        else:
            log(f"  Wilson leaves {n_wilson_species} species (partial doubler removal)")

    # Save
    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return jsonify(obj.tolist())
        return obj

    results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'wilson_fermions_fcc.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
