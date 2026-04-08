#!/usr/bin/env python3
"""
Cross-Lattice Test
===================
Tests whether the gauge-matter coupling principle that gives lambda=-pi^2 on FCC
also works on Simple Cubic. If FCC is uniquely correct, its dark energy prediction
(0.04%) should be much better than cubic's.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

E_PLANCK = 1.956e9
L_PLANCK = 1.616e-35
V_PLANCK = L_PLANCK**3
L_UNIVERSE = 4.4e26
RHO_DE_OBS = 5.96e-10
POL_FACTOR = 2.0/3.0


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_fcc(N):
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float)*a
    pos = np.vstack([o+b for b in basis])
    Nn = len(pos); box = N*a
    tree = cKDTree(pos, boxsize=box)
    nd = a/np.sqrt(2)
    nbs_all = tree.query_ball_point(pos, nd*1.05)
    nbs = [sorted(j for j in nbs_all[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn


def build_cubic(N):
    a = 1.0
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    pos = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float)*a
    Nn = len(pos); box = N*a
    tree = cKDTree(pos, boxsize=box)
    nbs_all = tree.query_ball_point(pos, a*1.05)
    nbs = [sorted(j for j in nbs_all[i] if j!=i)[:6] for i in range(Nn)]
    return pos, nbs, Nn


def build_laplacian(nbs, Nn):
    L = lil_matrix((Nn, Nn), dtype=float)
    for i in range(Nn):
        n = len(nbs[i])
        L[i, i] = -n
        for j in nbs[i]:
            L[i, j] = 1.0
    return csr_matrix(L)


def compute_vac_energy(eigenvalues):
    """E_vac per atom from eigenvalues of -L."""
    pos_evals = eigenvalues[eigenvalues > 1e-10]
    omega = np.sqrt(pos_evals)
    E_vac = np.sum(0.5 * omega) / len(eigenvalues)
    # Watson integral <1/omega^2> = <1/eigenvalue>
    inv_omega2 = np.sum(1.0 / pos_evals) / len(eigenvalues)
    # <1/omega>
    inv_omega = np.sum(1.0 / omega) / len(eigenvalues)
    return E_vac, inv_omega2, inv_omega, len(pos_evals)


def save(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def clean(obj):
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, (np.floating,)):
            v = float(obj); return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    with open(path, 'w') as f:
        json.dump(clean(data), f, indent=2)


def main():
    out_path = os.path.join("lattice_project", "results", "cross_lattice_test.json")
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("CROSS-LATTICE TEST: FCC vs SIMPLE CUBIC")
    log("=" * 70)

    # ==================================================================
    # STEP 1: BASE ALPHA FOR EACH LATTICE
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 1: BASE ALPHA (geometric)")
    log(f"{'='*70}")
    log("")
    log(f"  {'':>30s} {'FCC':>18s} {'Cubic':>18s}")
    log(f"  {'-'*30} {'-'*18} {'-'*18}")

    # FCC: equilateral triangles, 60 degree angles
    angle_fcc = np.pi/3       # 60 degrees
    coord_fcc = 12
    g2_bare_fcc = angle_fcc**2 / coord_fcc  # = pi^2/108
    alpha0_fcc = g2_bare_fcc / (4*np.pi)     # = pi/432
    inv_alpha0_fcc = 1/alpha0_fcc

    # Cubic: square plaquettes, 90 degree angles
    angle_cub = np.pi/2       # 90 degrees
    coord_cub = 6
    g2_bare_cub = angle_cub**2 / coord_cub  # = pi^2/24
    alpha0_cub = g2_bare_cub / (4*np.pi)     # = pi/96
    inv_alpha0_cub = 1/alpha0_cub

    log(f"  {'Plaquette angle':<30s} {'60 deg':>18s} {'90 deg':>18s}")
    log(f"  {'Coordination':<30s} {coord_fcc:>18d} {coord_cub:>18d}")
    log(f"  {'g^2 bare = theta^2/coord':<30s} {g2_bare_fcc:>18.6f} {g2_bare_cub:>18.6f}")
    log(f"  {'alpha_0 = g^2/(4pi)':<30s} {alpha0_fcc:>18.8f} {alpha0_cub:>18.8f}")
    log(f"  {'1/alpha_0':<30s} {inv_alpha0_fcc:>18.4f} {inv_alpha0_cub:>18.4f}")

    # One-loop correction
    connectivity_fcc = 2 * round(inv_alpha0_fcc * np.pi)  # 2*432 = 864
    connectivity_cub = 2 * round(inv_alpha0_cub * np.pi)  # 2*96 = 192
    oneloop_fcc = connectivity_fcc - 3   # 861
    oneloop_cub = connectivity_cub - 3   # 189

    alpha_corr_fcc = 2*np.pi / oneloop_fcc
    alpha_corr_cub = 2*np.pi / oneloop_cub
    g2_corr_fcc = 4*np.pi * alpha_corr_fcc  # = 8pi^2/861
    g2_corr_cub = 4*np.pi * alpha_corr_cub  # = 8pi^2/189

    log(f"  {'Connectivity (2*N_plaq)':<30s} {connectivity_fcc:>18d} {connectivity_cub:>18d}")
    log(f"  {'One-loop (conn - 3)':<30s} {oneloop_fcc:>18d} {oneloop_cub:>18d}")
    log(f"  {'1/alpha corrected':<30s} {1/alpha_corr_fcc:>18.4f} {1/alpha_corr_cub:>18.4f}")
    log(f"  {'g^2 corrected = 8pi^2/conn':<30s} {g2_corr_fcc:>18.6f} {g2_corr_cub:>18.6f}")

    results['step1'] = {
        'FCC': {'angle_deg': 60, 'coord': coord_fcc, 'g2_bare': g2_bare_fcc,
                'alpha0': alpha0_fcc, 'inv_alpha0': inv_alpha0_fcc,
                'connectivity': connectivity_fcc, 'oneloop': oneloop_fcc,
                'alpha_corr': alpha_corr_fcc, 'g2_corr': g2_corr_fcc},
        'Cubic': {'angle_deg': 90, 'coord': coord_cub, 'g2_bare': g2_bare_cub,
                  'alpha0': alpha0_cub, 'inv_alpha0': inv_alpha0_cub,
                  'connectivity': connectivity_cub, 'oneloop': oneloop_cub,
                  'alpha_corr': alpha_corr_cub, 'g2_corr': g2_corr_cub},
    }

    # ==================================================================
    # STEP 2: LAMBDA FOR EACH LATTICE
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 2: LAMBDA FROM GAUGE-MATTER PRINCIPLE")
    log(f"{'='*70}")

    # Plaquettes per node in the Wilson action
    plaq_per_node_fcc = 8    # 24 triangles / 3 nodes each = 8
    plaq_per_node_cub = 3    # 12 squares / 4 nodes each = 3

    # lambda = -g^2_corrected * oneloop / plaquettes_in_action
    # For FCC: -(8pi^2/861) * 861/8 = -pi^2  (exact cancellation!)
    # For Cubic: -(8pi^2/189) * 189/3 = -8pi^2/3
    lam_fcc = -g2_corr_fcc * oneloop_fcc / plaq_per_node_fcc
    lam_cub = -g2_corr_cub * oneloop_cub / plaq_per_node_cub

    # Also compute with bare coupling for comparison
    lam_fcc_bare = -g2_bare_fcc * oneloop_fcc / plaq_per_node_fcc
    lam_cub_bare = -g2_bare_cub * oneloop_cub / plaq_per_node_cub

    log("")
    log(f"  {'':>30s} {'FCC':>18s} {'Cubic':>18s}")
    log(f"  {'-'*30} {'-'*18} {'-'*18}")
    log(f"  {'Plaquettes per node (total)':<30s} {24:>18d} {12:>18d}")
    log(f"  {'Nodes per plaquette':<30s} {3:>18d} {4:>18d}")
    log(f"  {'Plaq per node in action':<30s} {plaq_per_node_fcc:>18d} {plaq_per_node_cub:>18d}")
    log(f"  {'lambda (corrected g^2)':<30s} {lam_fcc:>18.6f} {lam_cub:>18.6f}")
    log(f"  {'lambda (bare g^2)':<30s} {lam_fcc_bare:>18.6f} {lam_cub_bare:>18.6f}")
    log(f"  {'-pi^2 = ':<30s} {-np.pi**2:>18.6f} {'':>18s}")
    log(f"  {'-8pi^2/3 = ':<30s} {'':>18s} {-8*np.pi**2/3:>18.6f}")
    log("")
    log(f"  FCC:   lambda = -g^2_corr * 861/8 = -pi^2 (EXACT cancellation)")
    log(f"  Cubic: lambda = -g^2_corr * 189/3 = -8pi^2/3")

    results['step2'] = {
        'FCC': {'plaq_total': 24, 'nodes_per_plaq': 3, 'plaq_in_action': plaq_per_node_fcc,
                'lambda_corrected': lam_fcc, 'lambda_bare': lam_fcc_bare,
                'lambda_exact': '-pi^2'},
        'Cubic': {'plaq_total': 12, 'nodes_per_plaq': 4, 'plaq_in_action': plaq_per_node_cub,
                  'lambda_corrected': lam_cub, 'lambda_bare': lam_cub_bare,
                  'lambda_exact': '-8pi^2/3'},
    }
    save(results, out_path)

    # ==================================================================
    # STEP 3: VACUUM ENERGY AND ONE-LOOP CORRECTION
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 3: VACUUM ENERGY AND DARK ENERGY PREDICTION")
    log(f"{'='*70}")

    # Build lattices
    log("\n  Building lattices...")
    _, nbs_f, Nn_f = build_fcc(10)
    L_f = build_laplacian(nbs_f, Nn_f)
    log(f"    FCC: {Nn_f} nodes")

    _, nbs_c, Nn_c = build_cubic(10)
    L_c = build_laplacian(nbs_c, Nn_c)
    log(f"    Cubic: {Nn_c} nodes")

    # Eigenvalues
    log("  Computing eigenvalues...")
    eigs_f = np.sort(np.linalg.eigvalsh(-L_f.toarray()))
    eigs_c = np.sort(np.linalg.eigvalsh(-L_c.toarray()))
    log(f"    FCC eigenvalue range: [{eigs_f[0]:.6f}, {eigs_f[-1]:.6f}]")
    log(f"    Cubic eigenvalue range: [{eigs_c[0]:.6f}, {eigs_c[-1]:.6f}]")

    # Vacuum energies and Watson integrals
    E_vac_f, I1_f, inv_om_f, n_pos_f = compute_vac_energy(eigs_f)
    E_vac_c, I1_c, inv_om_c, n_pos_c = compute_vac_energy(eigs_c)

    log("")
    log(f"  {'':>30s} {'FCC':>18s} {'Cubic':>18s}")
    log(f"  {'-'*30} {'-'*18} {'-'*18}")
    log(f"  {'E_vac/atom (eigenvalue)':<30s} {E_vac_f:>18.6f} {E_vac_c:>18.6f}")
    log(f"  {'<1/omega^2> (Watson I_1)':<30s} {I1_f:>18.6f} {I1_c:>18.6f}")
    log(f"  {'Non-zero modes':<30s} {n_pos_f:>18d} {n_pos_c:>18d}")

    # One-loop correction: E_corrected = E_vac + (lambda/4) * <1/omega^2>
    # Using corrected lambda
    E_corr_f = E_vac_f + (lam_fcc / 4) * I1_f
    E_corr_c = E_vac_c + (lam_cub / 4) * I1_c

    # Also with bare lambda for comparison
    E_corr_f_bare = E_vac_f + (lam_fcc_bare / 4) * I1_f
    E_corr_c_bare = E_vac_c + (lam_cub_bare / 4) * I1_c

    log(f"  {'One-loop correction (lam/4*I1)':<30s} {(lam_fcc/4)*I1_f:>18.6f} {(lam_cub/4)*I1_c:>18.6f}")
    log(f"  {'E_corrected (corr lambda)':<30s} {E_corr_f:>18.6f} {E_corr_c:>18.6f}")
    log(f"  {'E_corrected (bare lambda)':<30s} {E_corr_f_bare:>18.6f} {E_corr_c_bare:>18.6f}")

    # Apply 2/3 polarisation and (L_p/L_u)^2
    scaling = E_PLANCK / V_PLANCK * (L_PLANCK / L_UNIVERSE)**2

    log(f"\n  Applying (d-1)/d = 2/3 polarisation and (L_p/L_u)^2 scaling:")
    log(f"  {'':>30s} {'FCC':>18s} {'Cubic':>18s}")
    log(f"  {'-'*30} {'-'*18} {'-'*18}")

    # Method A: corrected lambda
    rho_f_A = E_corr_f * POL_FACTOR * scaling
    rho_c_A = E_corr_c * POL_FACTOR * scaling
    err_f_A = abs(rho_f_A - RHO_DE_OBS) / RHO_DE_OBS * 100
    err_c_A = abs(rho_c_A - RHO_DE_OBS) / RHO_DE_OBS * 100

    log(f"  {'E_eff = E_corr * 2/3':<30s} {E_corr_f*POL_FACTOR:>18.6f} {E_corr_c*POL_FACTOR:>18.6f}")
    log(f"  {'rho_DE predicted (J/m^3)':<30s} {rho_f_A:>18.6e} {rho_c_A:>18.6e}")
    log(f"  {'rho_DE observed':<30s} {RHO_DE_OBS:>18.6e} {'':>18s}")
    log(f"  {'Error vs observed':<30s} {err_f_A:>17.4f}% {err_c_A:>17.4f}%")
    log(f"  {'Ratio pred/obs':<30s} {rho_f_A/RHO_DE_OBS:>18.6f} {rho_c_A/RHO_DE_OBS:>18.6f}")

    # Method B: bare lambda
    rho_f_B = E_corr_f_bare * POL_FACTOR * scaling
    rho_c_B = E_corr_c_bare * POL_FACTOR * scaling
    err_f_B = abs(rho_f_B - RHO_DE_OBS) / RHO_DE_OBS * 100
    err_c_B = abs(rho_c_B - RHO_DE_OBS) / RHO_DE_OBS * 100

    log(f"\n  With BARE lambda instead:")
    log(f"  {'rho_DE predicted (J/m^3)':<30s} {rho_f_B:>18.6e} {rho_c_B:>18.6e}")
    log(f"  {'Error vs observed':<30s} {err_f_B:>17.4f}% {err_c_B:>17.4f}%")

    results['step3'] = {
        'FCC': {
            'N_nodes': Nn_f, 'E_vac': E_vac_f, 'I1_watson': I1_f,
            'lambda_corr': lam_fcc, 'lambda_bare': lam_fcc_bare,
            'E_corr': E_corr_f, 'E_corr_bare': E_corr_f_bare,
            'rho_DE_corr': rho_f_A, 'rho_DE_bare': rho_f_B,
            'error_pct_corr': err_f_A, 'error_pct_bare': err_f_B,
        },
        'Cubic': {
            'N_nodes': Nn_c, 'E_vac': E_vac_c, 'I1_watson': I1_c,
            'lambda_corr': lam_cub, 'lambda_bare': lam_cub_bare,
            'E_corr': E_corr_c, 'E_corr_bare': E_corr_c_bare,
            'rho_DE_corr': rho_c_A, 'rho_DE_bare': rho_c_B,
            'error_pct_corr': err_c_A, 'error_pct_bare': err_c_B,
        },
        'observed': RHO_DE_OBS,
    }
    save(results, out_path)

    # ==================================================================
    # STEP 4: THE CRITICAL COMPARISON
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 4: CRITICAL COMPARISON")
    log(f"{'='*70}")
    log("")
    log(f"  Does cubic give a DIFFERENT dark energy from FCC?")
    log(f"    FCC  prediction:   {rho_f_A:.6e} J/m^3 (error {err_f_A:.4f}%)")
    log(f"    Cubic prediction:  {rho_c_A:.6e} J/m^3 (error {err_c_A:.4f}%)")
    log(f"    Observed:          {RHO_DE_OBS:.6e} J/m^3")
    log("")
    log(f"  Is FCC closer? FCC err = {err_f_A:.4f}%, Cubic err = {err_c_A:.4f}%")

    if err_f_A < err_c_A:
        discrimination = err_c_A / max(err_f_A, 0.001)
        log(f"    YES: FCC is {discrimination:.1f}x closer to observation")
        log(f"    The equilateral geometry is STRONGLY PREFERRED")
    else:
        log(f"    NO: Cubic is closer. The principle does not discriminate.")

    log(f"\n  WHY they differ:")
    log(f"    FCC  E_vac = {E_vac_f:.6f}, lambda = {lam_fcc:.4f}, I_1 = {I1_f:.6f}")
    log(f"    Cubic E_vac = {E_vac_c:.6f}, lambda = {lam_cub:.4f}, I_1 = {I1_c:.6f}")
    log(f"    FCC  correction = {(lam_fcc/4)*I1_f:.6f} ({(lam_fcc/4)*I1_f/E_vac_f*100:.1f}% of E_vac)")
    log(f"    Cubic correction = {(lam_cub/4)*I1_c:.6f} ({(lam_cub/4)*I1_c/E_vac_c*100:.1f}% of E_vac)")

    results['step4'] = {
        'FCC_error_pct': err_f_A,
        'Cubic_error_pct': err_c_A,
        'FCC_closer': err_f_A < err_c_A,
        'discrimination_factor': err_c_A / max(err_f_A, 0.001) if err_f_A < err_c_A else err_f_A / max(err_c_A, 0.001),
    }

    # ==================================================================
    # STEP 5: VERIFY FCC (same method, confirm 0.04%)
    # ==================================================================
    log(f"\n{'='*70}")
    log("STEP 5: VERIFY FCC CHAIN")
    log(f"{'='*70}")
    log("")
    log(f"  FCC derivation chain (corrected g^2):")
    log(f"    1. alpha_0 = pi/432 = {alpha0_fcc:.8f}")
    log(f"    2. 1/alpha = 861/(2pi) = {1/alpha_corr_fcc:.6f}  (obs: 137.036)")
    log(f"    3. g^2 = 8pi^2/861 = {g2_corr_fcc:.8f}")
    log(f"    4. lambda = -g^2 * 861/8 = -pi^2 = {lam_fcc:.6f}")
    log(f"    5. E_vac = {E_vac_f:.6f}")
    log(f"    6. E_corrected = E_vac + (lam/4)*I_1 = {E_corr_f:.6f}")
    log(f"    7. E_eff = E_corr * 2/3 = {E_corr_f*POL_FACTOR:.6f}")
    log(f"    8. rho_DE = E_eff * E_Pl/V_Pl * (L_p/L_u)^2 = {rho_f_A:.6e} J/m^3")
    log(f"    9. Observed = {RHO_DE_OBS:.6e} J/m^3")
    log(f"   10. ERROR = {err_f_A:.4f}%")
    log("")
    log(f"  Cubic derivation chain (corrected g^2):")
    log(f"    1. alpha_0 = pi/96 = {alpha0_cub:.8f}")
    log(f"    2. 1/alpha = 189/(2pi) = {1/alpha_corr_cub:.6f}")
    log(f"    3. g^2 = 8pi^2/189 = {g2_corr_cub:.8f}")
    log(f"    4. lambda = -g^2 * 189/3 = -8pi^2/3 = {lam_cub:.6f}")
    log(f"    5. E_vac = {E_vac_c:.6f}")
    log(f"    6. E_corrected = E_vac + (lam/4)*I_1 = {E_corr_c:.6f}")
    log(f"    7. E_eff = E_corr * 2/3 = {E_corr_c*POL_FACTOR:.6f}")
    log(f"    8. rho_DE = E_eff * E_Pl/V_Pl * (L_p/L_u)^2 = {rho_c_A:.6e} J/m^3")
    log(f"    9. Observed = {RHO_DE_OBS:.6e} J/m^3")
    log(f"   10. ERROR = {err_c_A:.4f}%")

    log(f"\n  FINAL VERDICT:")
    log(f"    FCC (equilateral, 60 deg):  {err_f_A:.4f}% error")
    log(f"    Cubic (square, 90 deg):     {err_c_A:.4f}% error")
    if err_f_A < 1.0 and err_c_A > 10:
        log(f"    ==> STRONG DISCRIMINATION: FCC uniquely correct")
    elif err_f_A < err_c_A:
        log(f"    ==> FCC preferred, but cubic not strongly excluded")
    else:
        log(f"    ==> The geometric principle does NOT discriminate lattice type")

    results['step5'] = {'verdict_fcc_error': err_f_A, 'verdict_cubic_error': err_c_A}
    save(results, out_path)
    log(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
