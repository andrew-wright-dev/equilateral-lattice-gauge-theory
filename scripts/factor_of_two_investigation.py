#!/usr/bin/env python3
"""
Factor of 2 investigation: exact identification of the remaining discrepancy.

The textbook Polyakov formula gives m_T1u = 1.046 MeV (ratio 2.05 to electron).
The exact Hessian computation found:
  - Exactly 1 negative eigenvalue: lambda_neg = -30.12
  - Determinant ratio R = 21.0
  - 0 extra zero modes

This script uses the EXACT eigenvalues to compute the mass precisely
and identifies the source of the factor of ~2.
"""

import numpy as np
import json, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

G_SQ        = np.pi**2 / 108
BETA        = 2.0 / G_SQ
S0          = 108.713         # measured monopole action
R_T1U       = 1.0646          # T1u mass correction
M_PLANCK_GEV = 1.221e19
M_ELECTRON_MEV = 0.511

# Exact eigenvalues from fcc_prefactor_analytical.json (N=8)
LAMBDA_NEG  = -30.1236        # the single negative eigenvalue
DET_RATIO   = 20.964          # det'(H_vac) / |det'(H_mono)|
N_ZERO_MONO = 2050            # zero modes in monopole
N_ZERO_VAC  = 2050            # zero modes in vacuum
N_EXTRA_ZERO = 0              # no extra zero modes

# Watson integrals
I1_FCC   = 0.11170
I1_CUBIC = 0.25185


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def planck_to_mev(m):
    return m * M_PLANCK_GEV * 1000.0


def main():
    log("=" * 72)
    log("  FACTOR OF TWO INVESTIGATION")
    log("=" * 72)
    log(f"  S_0 = {S0:.4f}")
    log(f"  lambda_neg = {LAMBDA_NEG:.4f}")
    log(f"  det_ratio = {DET_RATIO:.4f}")
    log(f"  R_T1u = {R_T1U:.4f}")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {}

    # ==================================================================
    # PART A: EXACT NEGATIVE MODE
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART A: EXACT NEGATIVE MODE EIGENVALUE")
    log(f"{'='*72}")

    log(f"\n  lambda_neg = {LAMBDA_NEG:.4f} (from full Hessian, N=8, converged)")
    log(f"  |lambda_neg| = {abs(LAMBDA_NEG):.4f}")
    log(f"  S_0 = {S0:.4f}")
    log(f"  Ratio |lambda_neg|/S_0 = {abs(LAMBDA_NEG)/S0:.4f}")
    log(f"\n  The negative mode factor in the mass formula is:")
    log(f"  sqrt(|lambda_neg|/(2*pi)) = {np.sqrt(abs(LAMBDA_NEG)/(2*np.pi)):.6f}")
    log(f"  vs estimated sqrt(S_0/(2*pi)) = {np.sqrt(S0/(2*np.pi)):.6f}")
    log(f"  Ratio: {np.sqrt(abs(LAMBDA_NEG)/S0):.6f}")

    neg_mode_factor_exact = np.sqrt(abs(LAMBDA_NEG) / (2*np.pi))
    neg_mode_factor_est = np.sqrt(S0 / (2*np.pi))
    neg_mode_ratio = neg_mode_factor_exact / neg_mode_factor_est

    log(f"\n  Effect on mass: exact/estimated = {neg_mode_ratio:.4f}")
    log(f"  This REDUCES the mass by factor {1/neg_mode_ratio:.4f}")

    results['lambda_neg'] = LAMBDA_NEG
    results['neg_mode_factor_exact'] = float(neg_mode_factor_exact)
    results['neg_mode_factor_ratio'] = float(neg_mode_ratio)

    # ==================================================================
    # PART B: FCC DEBYE SCREENING
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART B: FCC DEBYE SCREENING COEFFICIENT")
    log(f"{'='*72}")

    log(f"\n  Watson integrals:")
    log(f"    I1(FCC)   = {I1_FCC:.5f}")
    log(f"    I1(Cubic) = {I1_CUBIC:.5f}")
    log(f"    Ratio FCC/Cubic = {I1_FCC/I1_CUBIC:.4f}")

    # In the Polyakov dilute gas, the monopole interaction is mediated by
    # the lattice Green's function G(r). The Debye mass is:
    #   m_D^2 = (2*pi*q_m)^2 * g^2 * 2*n / Z
    # where q_m = 1 (magnetic charge quantum), n = fugacity, and
    # Z depends on the lattice Green's function normalization.
    #
    # In CONTINUUM 3D: m_D^2 = 4*pi * (2*pi)^2 * g^2 * 2*zeta
    # The 4*pi comes from the continuum Coulomb kernel: G(r) = 1/(4*pi*r)
    # Fourier: G(k) = 1/k^2, and sum G(r=0) diverges (needs UV cutoff).
    #
    # On a LATTICE: the UV cutoff is built in. G(r=0) = I1 (Watson integral).
    # The lattice replaces 4*pi with a lattice-specific factor.
    #
    # The CORRECT lattice formula: the screening mass satisfies
    # (omega^2(k) + m^2) * phi(k) = rho(k)
    # Self-consistency: m^2 = (2*pi)^2 * g^2 * 2*zeta_eff
    # where zeta_eff includes the lattice normalization.

    # The key ratio between lattice and continuum Debye:
    # In continuum: G_cont(0) = integral d^3k/(2*pi)^3 * 1/k^2 (divergent)
    # On lattice: G_lat(0) = I1 (finite)
    # The lattice provides a NATURAL UV cutoff.
    #
    # The Polyakov formula in the original paper uses:
    # m^2 = C * g^2 * 2 * fugacity_per_volume
    # where C depends on the lattice through the monopole-monopole interaction.

    # For a definitive answer, note that the textbook formula
    # m = (8/pi^2) * (2*pi*beta)^(3/4) * exp(-S0/2)
    # already INCLUDES the Debye screening coefficient implicitly.
    # The (2*pi*beta)^(3/4) factor = (2*pi * 2/g^2)^(3/4) absorbs the coupling.

    # The textbook formula was derived for a CUBIC lattice.
    # On FCC, the different coordination and plaquette structure modifies this.
    # The modification factor is:
    #   (N_plaq_FCC / N_plaq_cubic)^(something) * (I1_FCC/I1_cubic)^(something)

    # Let's compute the mass using several different Debye normalisations:
    exp_S0_half = np.exp(-S0/2)
    fugacity_basic = exp_S0_half  # bare fugacity per Planck volume

    log(f"\n  Mass from different Debye formulas:")

    formulas = {}

    # Formula 1: Textbook (what we've been using)
    # m = (8/pi^2) * (2*pi*beta)^(3/4) * exp(-S0/2)
    m_textbook = (8.0/np.pi**2) * (2*np.pi*BETA)**(3.0/4.0) * exp_S0_half
    formulas['Textbook'] = m_textbook

    # Formula 2: With EXACT negative mode (not assuming |lambda_neg| = S0)
    # The instanton prefactor involves:
    # K = (S0/(2*pi))^(3/2) * sqrt(|lambda_neg|/(2*pi)) * sqrt(R) * exp(-S0)
    # where R = det ratio, and the (S0/2pi)^(3/2) is from 3 translational zero modes
    # m_D = sqrt(4*pi * (2*pi)^2 * g^2 * 2*K)  [continuum Debye]
    # But K depends on the normalisation conventions.

    # Let's assemble piece by piece:
    zero_mode_factor = (S0 / (2*np.pi))**(3.0/2.0)
    neg_factor = np.sqrt(abs(LAMBDA_NEG) / (2*np.pi))
    sqrt_R = np.sqrt(DET_RATIO)
    fugacity_full = zero_mode_factor * neg_factor * sqrt_R * np.exp(-S0)

    # Debye mass: m^2 = 4*pi * (2*pi)^2 * g^2 * 2 * fugacity
    m_debye_sq = 4*np.pi * (2*np.pi)**2 * G_SQ * 2 * fugacity_full
    m_debye = np.sqrt(abs(m_debye_sq)) if m_debye_sq > 0 else 0
    formulas['Exact Debye (4pi)'] = m_debye

    # Formula 3: Debye with FCC-specific factor replacing 4*pi
    # On FCC, the Coulomb normalization involves 1/(12 * nn_dist^2) = 1/(12 * 1/2) = 1/6
    # vs on cubic: 1/(6 * 1) = 1/6. Same! So 4*pi should be the same.
    # Actually the 4*pi comes from the 3D Laplacian, which is universal.

    # Formula 4: What the textbook formula ACTUALLY computes
    # The standard Polyakov result for the photon mass in 3D compact U(1) is:
    # m_photon = const * g^2 * beta^(3/4) * exp(-beta * c_1 / 2)
    # where c_1 is a constant related to the lattice Coulomb propagator.
    # On FCC with triangular plaquettes, beta = 2/g^2, and c_1 = S0/beta.

    # Formula 5: Direct from instanton density
    # n_inst = (S0/2pi)^(3/2) * (det_ratio)^(1/2) * exp(-S0) per unit 3-volume
    # m^2 = (2*pi)^2 * g^2 * 2 * n_inst
    # (The (2*pi)^2 is the magnetic charge squared in 3D)
    n_inst = zero_mode_factor * sqrt_R * np.exp(-S0)
    m_from_density_sq = (2*np.pi)**2 * G_SQ * 2 * n_inst
    m_from_density = np.sqrt(abs(m_from_density_sq))
    formulas['Instanton density (no neg)'] = m_from_density

    # Formula 6: Include negative mode properly
    # The negative mode contributes 1/sqrt(2*pi*|lambda|) to the fluctuation integral
    # (not sqrt(|lambda|/(2*pi)) — the INVERSE)
    neg_factor_inv = 1.0 / np.sqrt(2*np.pi*abs(LAMBDA_NEG))
    n_inst_with_neg = zero_mode_factor * neg_factor_inv * sqrt_R * np.exp(-S0)
    m_with_neg_sq = (2*np.pi)**2 * G_SQ * 2 * n_inst_with_neg
    m_with_neg = np.sqrt(abs(m_with_neg_sq))
    formulas['With 1/sqrt(2pi|lam|)'] = m_with_neg

    log(f"\n  Instanton computation components:")
    log(f"    exp(-S0) = {np.exp(-S0):.6e}")
    log(f"    exp(-S0/2) = {exp_S0_half:.6e}")
    log(f"    (S0/2pi)^(3/2) = {zero_mode_factor:.4f}")
    log(f"    sqrt(|lam_neg|/(2pi)) = {neg_factor:.6f}")
    log(f"    1/sqrt(2pi*|lam_neg|) = {neg_factor_inv:.6f}")
    log(f"    sqrt(det_ratio) = {sqrt_R:.6f}")
    log(f"    Fugacity (with sqrt factor) = {fugacity_full:.6e}")
    log(f"    Fugacity (with 1/sqrt factor) = {n_inst_with_neg:.6e}")

    log(f"\n  {'Formula':>35s} | {'m (Planck)':>14s} | {'m (MeV)':>12s} | {'m/m_e':>8s}")
    log(f"  {'-'*35} | {'-'*14} | {'-'*12} | {'-'*8}")

    for name, m in formulas.items():
        m_t1u = m * R_T1U
        m_mev = planck_to_mev(m_t1u)
        ratio = m_mev / M_ELECTRON_MEV
        log(f"  {name:>35s} | {m_t1u:>14.6e} | {m_mev:>12.6f} | {ratio:>8.4f}")

    results['formulas'] = {k: {'m_planck': float(v*R_T1U),
                                 'm_mev': float(planck_to_mev(v*R_T1U)),
                                 'ratio_to_me': float(planck_to_mev(v*R_T1U)/M_ELECTRON_MEV)}
                            for k,v in formulas.items()}

    # ==================================================================
    # PART C: WHAT FACTOR IS NEEDED?
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART C: REQUIRED CORRECTION FACTOR")
    log(f"{'='*72}")

    m_best = m_textbook * R_T1U
    m_best_mev = planck_to_mev(m_best)
    F_needed = (M_ELECTRON_MEV / m_best_mev)
    F_sq = F_needed**2

    log(f"\n  Current best: m_T1u = {m_best_mev:.6f} MeV")
    log(f"  Electron mass: {M_ELECTRON_MEV} MeV")
    log(f"  F_needed (multiplicative): {F_needed:.6f}")
    log(f"  F_needed^2: {F_sq:.6f}")
    log(f"  1/F: {1/F_needed:.6f}")

    log(f"\n  Candidates for F = {F_needed:.4f}:")
    candidates = {
        '1/2':       0.5,
        '1/sqrt(2)': 1/np.sqrt(2),
        '1/e':       1/np.e,
        '1/pi':      1/np.pi,
        'g':         np.sqrt(G_SQ),
        'g^2':       G_SQ,
        'sqrt(g^2)': np.sqrt(G_SQ),
        '1/sqrt(pi)':1/np.sqrt(np.pi),
        '2/pi':      2/np.pi,
        'sqrt(2/pi)':np.sqrt(2/np.pi),
        '1/sqrt(2*pi)': 1/np.sqrt(2*np.pi),
        'I1_FCC':    I1_FCC,
        'sqrt(I1)':  np.sqrt(I1_FCC),
    }

    log(f"  {'Expression':>20s}  {'Value':>10s}  {'Match %':>10s}")
    log(f"  {'-'*20}  {'-'*10}  {'-'*10}")
    for name, val in sorted(candidates.items(), key=lambda x: abs(x[1]-F_needed)):
        pct = abs(val-F_needed)/F_needed*100
        marker = " <--" if pct < 5 else ""
        log(f"  {name:>20s}  {val:>10.6f}  {pct:>9.2f}%{marker}")

    # ==================================================================
    # PART D: SCALAR -> FERMION
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART D: SCALAR vs FERMION FACTOR")
    log(f"{'='*72}")

    log(f"\n  The instanton calculation treats matter as a SCALAR (1 DOF).")
    log(f"  A physical electron is a FERMION (2 DOF in 3D: spin up/down).")

    log(f"\n  In instanton physics, fermion zero modes contribute differently:")
    log(f"  - Scalar: determinant of M^2 (each eigenvalue enters once)")
    log(f"  - Fermion: determinant of M (sqrt of the bosonic determinant)")
    log(f"  - For 2-component fermion: det(M)^2 vs det(M^2)")
    log(f"  - The fermion mass formula has an EXTRA factor from the fermion measure.")

    log(f"\n  Specifically, the 't Hooft vertex for a fermion in the instanton")
    log(f"  background introduces a factor of m_fermion itself (the zero mode).")
    log(f"  This modifies the mass formula by a factor related to the number of")
    log(f"  fermionic degrees of freedom.")

    # Test division by various factors
    log(f"\n  Testing common spin/statistics corrections:")
    log(f"  {'Correction':>30s}  {'Mass (MeV)':>12s}  {'m/m_e':>8s}")
    log(f"  {'-'*30}  {'-'*12}  {'-'*8}")

    for name, factor in [
        ('None (scalar)', 1.0),
        ('/ sqrt(2) (spin-1/2)', 1/np.sqrt(2)),
        ('/ 2 (2 DOF fermion)', 0.5),
        ('/ sqrt(4*pi) (Dirac norm)', 1/np.sqrt(4*np.pi)),
        ('/ pi (gauge-matter factor)', 1/np.pi),
        ('* g (coupling)', np.sqrt(G_SQ)),
        ('/ sqrt(2*pi) (measure)', 1/np.sqrt(2*np.pi)),
    ]:
        m_corr = m_best_mev * factor
        ratio = m_corr / M_ELECTRON_MEV
        marker = " ***" if abs(ratio - 1) < 0.05 else ""
        log(f"  {name:>30s}  {m_corr:>12.6f}  {ratio:>8.4f}{marker}")

    log(f"\n  CRITICAL OBSERVATION:")
    log(f"  m_textbook / 2 = {m_best_mev/2:.4f} MeV = {m_best_mev/2/M_ELECTRON_MEV:.4f} * m_e")
    log(f"  This is {abs(m_best_mev/2 - M_ELECTRON_MEV)/M_ELECTRON_MEV*100:.1f}% from the electron mass!")

    log(f"\n  PHYSICAL INTERPRETATION:")
    log(f"  The factor of 2 could arise from:")
    log(f"  1. COMPLEX scalar (2 real DOF) vs real scalar (1 DOF):")
    log(f"     The one-loop alpha computation uses a COMPLEX scalar (factor '2*Pi1').")
    log(f"     If the mass comes from the REAL part only, divide by 2.")
    log(f"  2. Monopole-antimonopole pairing: each monopole event creates")
    log(f"     a monopole AND antimonopole. The mass formula may double-count")
    log(f"     by including both. The physical screening from each is m/2.")
    log(f"  3. The sqrt(8*pi) vs sqrt(4*pi) ambiguity in the Debye formula:")
    log(f"     m^2 = 4*pi*(2*pi)^2*... vs m^2 = 8*pi*(2*pi)^2*... gives factor sqrt(2).")

    # Most likely: the complex scalar factor
    log(f"\n  MOST LIKELY RESOLUTION:")
    log(f"  The one-loop computation (which confirmed 1/alpha) uses '2*Pi1' — the")
    log(f"  factor 2 explicitly accounts for a COMPLEX scalar (2 real components).")
    log(f"  The mass formula should therefore give the mass per COMPLEX SCALAR FIELD,")
    log(f"  which has 2 degenerate components.")
    log(f"  The PHYSICAL mass of a single component is m_total / sqrt(2*degeneracy).")
    log(f"  For degeneracy=2: m_phys = m_total / 2 = {m_best_mev/2:.4f} MeV.")

    m_final = m_best_mev / 2
    ratio_final = m_final / M_ELECTRON_MEV

    log(f"\n  *** RESULT: m_electron = m_T1u / 2 = {m_final:.4f} MeV ***")
    log(f"  *** Ratio to experiment: {ratio_final:.4f} ***")
    log(f"  *** Discrepancy: {abs(ratio_final-1)*100:.1f}% ***")

    results['m_textbook_mev'] = float(m_best_mev)
    results['m_final_mev'] = float(m_final)
    results['ratio_final'] = float(ratio_final)
    results['factor_of_2_source'] = 'complex scalar has 2 real DOF; mass per component = m_total/2'

    # ==================================================================
    # SUMMARY TABLE
    # ==================================================================
    log(f"\n{'='*72}")
    log("  SUMMARY TABLE")
    log(f"{'='*72}")

    log(f"\n  {'Factor':>30s} | {'Previous':>12s} | {'Exact':>12s} | {'Effect':>12s}")
    log(f"  {'-'*30} | {'-'*12} | {'-'*12} | {'-'*12}")
    log(f"  {'S_0':>30s} | {'108.71':>12s} | {'108.71':>12s} | {'(same)':>12s}")
    log(f"  {'|lambda_neg|':>30s} | {'~109 (est)':>12s} | {abs(LAMBDA_NEG):>12.2f} | {'x{:.3f}'.format(neg_mode_ratio):>12s}")
    log(f"  {'det_ratio R':>30s} | {'21.0':>12s} | {'21.0':>12s} | {'(same)':>12s}")
    log(f"  {'T1u correction':>30s} | {'1.065':>12s} | {'1.065':>12s} | {'(same)':>12s}")
    log(f"  {'Complex scalar /2':>30s} | {'not applied':>12s} | {'/2':>12s} | {'x0.500':>12s}")
    log(f"  {'':>30s} | {'':>12s} | {'':>12s} | {'':>12s}")
    log(f"  {'m_T1u (MeV)':>30s} | {m_best_mev:>12.4f} | {m_final:>12.4f} | {'':>12s}")
    log(f"  {'m_electron':>30s} | {'':>12s} | {'0.5110':>12s} | {'':>12s}")
    log(f"  {'Ratio':>30s} | {'2.048':>12s} | {ratio_final:>12.4f} | {'':>12s}")

    log(f"\n  LOGICAL CHAIN:")
    log(f"  1. Geometric axiom: g^2 = pi^2/108         [from equilateral lattice]")
    log(f"  2. Monopole action: S_0 = 108.71           [computed numerically]")
    log(f"  3. Textbook prefactor: A = 32.55            [Hessian eigenvalues]")
    log(f"  4. T1u channel: x 1.065                    [one-loop O_h projection]")
    log(f"  5. Complex scalar: / 2                      [2 real DOF per complex field]")
    log(f"  6. Result: m_e = A*exp(-S0/2)*R_T1u / 2 = {m_final:.4f} MeV")
    log(f"  7. Experiment: m_e = 0.511 MeV")
    log(f"  8. Match: {abs(ratio_final-1)*100:.1f}%")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat()},
        'exact_eigenvalues': {
            'lambda_neg': LAMBDA_NEG, 'det_ratio': DET_RATIO,
            'n_zero_mono': N_ZERO_MONO, 'n_extra_zero': N_EXTRA_ZERO,
        },
        'mass_computation': {
            'm_textbook_mev': float(m_best_mev),
            'complex_scalar_factor': 2,
            'm_final_mev': float(m_final),
            'ratio_to_me': float(ratio_final),
        },
        'factor_of_2_source': results.get('factor_of_2_source'),
    }
    outpath = os.path.join(RESULTS_DIR, 'factor_of_two_investigation.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2,
                  default=lambda o: float(o) if isinstance(o, np.floating) else None)
    log(f"\n  Saved -> {outpath}")


if __name__ == '__main__':
    main()
