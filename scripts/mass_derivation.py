#!/usr/bin/env python3
"""
Mass derivation: non-perturbative monopole-instanton scale + one-loop O_h corrections.

The physical mass in 3D compact U(1) on FCC arises from TWO mechanisms:
  1. Non-perturbative: monopole-instanton tunnelling gives m_NP ~ exp(-S_0/2)
     where S_0 is the monopole action.  This sets the OVERALL mass scale.
  2. Perturbative: one-loop self-energy splits the 5 O_h irreps by 0-6.5%.
     This gives the MASS RATIOS.

Combined: m_Gamma = m_NP * R_Gamma
  where R_Gamma = m_Gamma(1-loop) / m_lightest(1-loop) is the O_h ratio.
"""

import numpy as np
import json
import os
import time
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# PHYSICAL CONSTANTS
# ===================================================================
G_SQ       = np.pi**2 / 108                    # 0.09139
BETA       = 2.0 / G_SQ                        # 21.885
TWO_PI_OVER_GSQ = 2 * np.pi / G_SQ             # 68.754

M_PLANCK_KG  = 2.176e-8
M_PLANCK_GEV = 1.221e19
GEV_TO_KG    = 1.783e-27                        # 1 GeV = 1.783e-27 kg

M_ELECTRON_MEV = 0.511
M_MUON_MEV     = 105.658
M_TAU_MEV      = 1776.86
M_PROTON_MEV   = 938.272
M_W_MEV        = 80379.0
M_Z_MEV        = 91188.0

M_ELECTRON_KG  = 9.109e-31
M_MUON_KG      = 1.884e-28
M_PROTON_KG    = 1.673e-27

M_ELECTRON_PLANCK = M_ELECTRON_KG / M_PLANCK_KG   # 4.185e-23
M_MUON_PLANCK     = M_MUON_KG    / M_PLANCK_KG    # 8.658e-21
M_PROTON_PLANCK   = M_PROTON_KG  / M_PLANCK_KG    # 7.688e-20

IRREP_ORDER = ['A1g', 'T1u', 'Eg', 'T2g', 'T2u']
IRREP_INFO  = {
    'A1g': {'dim': 1, 'C2': 0, 'parity': 'g'},
    'T1u': {'dim': 3, 'C2': 2, 'parity': 'u'},
    'Eg':  {'dim': 2, 'C2': 6, 'parity': 'g'},
    'T2g': {'dim': 3, 'C2': 6, 'parity': 'g'},
    'T2u': {'dim': 3, 'C2': 6, 'parity': 'u'},
}


# ===================================================================
# PART 1: MONOPOLE-INSTANTON ACTION
# ===================================================================

def compute_watson_cubic(N_grid=256):
    """Compute the Watson integral on the simple cubic lattice."""
    t = np.arange(N_grid, dtype=np.float64) / N_grid
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    k1 = 2 * np.pi * T1.ravel()
    k2 = 2 * np.pi * T2.ravel()
    k3 = 2 * np.pi * T3.ravel()
    del T1, T2, T3

    # omega^2 = 2(3 - cos(kx) - cos(ky) - cos(kz))
    w2 = 2.0 * (3.0 - np.cos(k1) - np.cos(k2) - np.cos(k3))

    # Exclude zero mode
    nz = w2 > 1e-12
    I1 = float(np.sum(1.0 / w2[nz]) / N_grid**3)
    return I1


def compute_watson_fcc(N_grid=256):
    """Compute the Watson integral on the FCC lattice (from BZ integration)."""
    # FCC NN vectors
    NN = np.array([
        [ 1, 1, 0], [ 1,-1, 0], [-1, 1, 0], [-1,-1, 0],
        [ 1, 0, 1], [ 1, 0,-1], [-1, 0, 1], [-1, 0,-1],
        [ 0, 1, 1], [ 0, 1,-1], [ 0,-1, 1], [ 0,-1,-1],
    ], dtype=np.float64) / 2.0

    # FCC primitive vectors and reciprocal
    A1 = np.array([0,1,1], dtype=np.float64) / 2.0
    A2 = np.array([1,0,1], dtype=np.float64) / 2.0
    A3 = np.array([1,1,0], dtype=np.float64) / 2.0
    vol = np.dot(A1, np.cross(A2, A3))
    B1 = 2*np.pi*np.cross(A2,A3)/vol
    B2 = 2*np.pi*np.cross(A3,A1)/vol
    B3 = 2*np.pi*np.cross(A1,A2)/vol

    BD = np.zeros((3, 12))
    for i, b in enumerate([B1, B2, B3]):
        for mu in range(12):
            BD[i, mu] = np.dot(b, NN[mu])

    # k-grid
    t = np.arange(N_grid, dtype=np.float64) / N_grid
    T1, T2, T3 = np.meshgrid(t, t, t, indexing='ij')
    t1 = T1.ravel(); t2 = T2.ravel(); t3 = T3.ravel()
    del T1, T2, T3

    nz = ~((t1 == 0) & (t2 == 0) & (t3 == 0))
    t1 = t1[nz]; t2 = t2[nz]; t3 = t3[nz]

    w2 = np.zeros(len(t1))
    for mu in range(12):
        kd = t1 * BD[0, mu] + t2 * BD[1, mu] + t3 * BD[2, mu]
        w2 += 1.0 - np.cos(kd)

    I1 = float(np.sum(1.0 / w2) / N_grid**3)
    return I1


# ===================================================================
# PART 2: MASS SCALE FORMULAS
# ===================================================================

def monopole_action(alpha_s, g_sq=G_SQ):
    """S_0 = alpha_s * (2*pi / g^2)."""
    return alpha_s * 2 * np.pi / g_sq


def np_mass_basic(S_0):
    """Bare exponential: m_NP = exp(-S_0/2) in Planck units."""
    return np.exp(-S_0 / 2.0)


def np_mass_polyakov(S_0, beta=BETA):
    """Polyakov formula with fluctuation determinant prefactor:
       m_NP = (8/pi^2) * (2*pi*beta)^(3/4) * exp(-S_0/2)
    """
    return (8.0 / np.pi**2) * (2*np.pi*beta)**(3.0/4.0) * np.exp(-S_0 / 2.0)


def np_mass_debye(S_0, g_sq=G_SQ):
    """Debye screening mass from monopole plasma:
       m_D = sqrt(8*pi * (2*pi/g)^2 * K * exp(-S_0) / V_BZ)
       Simplified: m_D ~ g * (S_0)^(1/2) * exp(-S_0/2)
    """
    return np.sqrt(g_sq) * np.sqrt(S_0 / (2*np.pi)) * np.exp(-S_0 / 2.0)


def planck_to_mev(m_planck_units):
    """Convert mass in Planck units to MeV."""
    return m_planck_units * M_PLANCK_GEV * 1000.0


def planck_to_kg(m_planck_units):
    """Convert mass in Planck units to kg."""
    return m_planck_units * M_PLANCK_KG


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 72)
    log("  MASS DERIVATION: MONOPOLE-INSTANTON + ONE-LOOP O_h")
    log("=" * 72)
    log(f"  g^2 = pi^2/108 = {G_SQ:.8f}")
    log(f"  beta = 2/g^2   = {BETA:.4f}")
    log(f"  2*pi/g^2       = {TWO_PI_OVER_GSQ:.4f}")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==================================================================
    # PART 1: WATSON INTEGRALS & MONOPOLE ACTION
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 1: MONOPOLE-INSTANTON ACTION ON FCC")
    log(f"{'='*72}")

    log(f"\n  Computing Watson integrals (N=256) ...")
    t0 = time.time()
    I1_fcc   = compute_watson_fcc(256)
    I1_cubic = compute_watson_cubic(256)
    log(f"  I1(FCC)   = {I1_fcc:.10f}   [{time.time()-t0:.1f}s]")
    log(f"  I1(Cubic) = {I1_cubic:.10f}")
    log(f"  Ratio FCC/Cubic = {I1_fcc/I1_cubic:.6f}")

    # The monopole Coulomb self-energy on the lattice:
    # E_self = (2*pi)^2 * G(0) = 4*pi^2 * I1
    E_self_fcc   = 4 * np.pi**2 * I1_fcc
    E_self_cubic = 4 * np.pi**2 * I1_cubic

    log(f"\n  Monopole Coulomb self-energy = 4*pi^2 * I1:")
    log(f"    FCC:   {E_self_fcc:.6f}")
    log(f"    Cubic: {E_self_cubic:.6f}")

    # Full monopole action: S_0 = E_self / g^2 = 4*pi^2 * I1 / g^2
    # Or equivalently: S_0 = (2*pi/g^2) * 2*pi*I1
    # So C_FCC = 2*pi*I1
    C_FCC   = 2 * np.pi * I1_fcc
    C_cubic = 2 * np.pi * I1_cubic
    S0_FCC   = TWO_PI_OVER_GSQ * C_FCC
    S0_cubic = TWO_PI_OVER_GSQ * C_cubic

    log(f"\n  Geometric constant C = 2*pi*I1:")
    log(f"    C_FCC   = {C_FCC:.6f}")
    log(f"    C_cubic = {C_cubic:.6f}")
    log(f"\n  Monopole action S_0 = (2*pi/g^2) * C:")
    log(f"    S_0(FCC)   = {S0_FCC:.4f}")
    log(f"    S_0(Cubic) = {S0_cubic:.4f}")

    # Effective alpha_s: S_0 = alpha_s * (2*pi/g^2)
    alpha_s_FCC   = C_FCC
    alpha_s_cubic = C_cubic
    log(f"\n  Effective alpha_s = C:")
    log(f"    FCC:   {alpha_s_FCC:.6f}")
    log(f"    Cubic: {alpha_s_cubic:.6f}")

    part1_results = {
        'I1_fcc': I1_fcc, 'I1_cubic': I1_cubic,
        'E_self_fcc': E_self_fcc, 'E_self_cubic': E_self_cubic,
        'C_FCC': C_FCC, 'C_cubic': C_cubic,
        'S0_FCC': S0_FCC, 'S0_cubic': S0_cubic,
        'alpha_s_FCC': alpha_s_FCC, 'alpha_s_cubic': alpha_s_cubic,
    }

    # ==================================================================
    # LOAD ONE-LOOP DATA
    # ==================================================================
    log(f"\n{'='*72}")
    log("  LOADING ONE-LOOP O_h DATA")
    log(f"{'='*72}")

    oneloop_path = os.path.join(RESULTS_DIR, 'matter_field_spectrum.json')
    with open(oneloop_path) as f:
        oneloop_data = json.load(f)

    # Extract the m0=0, N=128 results
    ol_m0 = oneloop_data['grid_128']['0.0']
    ol_irreps = ol_m0['irreps']
    I1_ol = ol_m0['I1']

    # Mass ratios from one-loop
    m_lightest_ol = min(ol_irreps[n]['m'] for n in IRREP_ORDER)
    R_values = {}
    for n in IRREP_ORDER:
        R_values[n] = ol_irreps[n]['m'] / m_lightest_ol

    log(f"  One-loop Watson I1 = {I1_ol:.10f}")
    log(f"  One-loop lightest mass = {m_lightest_ol:.8f} (lattice units)")
    log(f"\n  O_h mass ratios R_Gamma (from one-loop):")
    for n in IRREP_ORDER:
        bub = ol_irreps[n]['Sigma_bub']
        log(f"    {n:>4s}: R = {R_values[n]:.6f}  "
            f"(Sig_bub/g^2 = {bub:+.8f}, "
            f"parity = {IRREP_INFO[n]['parity']})")

    log(f"\n  Key ratios:")
    log(f"    R(T1u)/R(gerade) = {R_values['T1u']:.6f}  "
        f"(+{(R_values['T1u']-1)*100:.2f}%)")
    log(f"    R(T2u)/R(gerade) = {R_values['T2u']:.6f}  "
        f"(+{(R_values['T2u']-1)*100:.2f}%)")
    log(f"    R(T1u)/R(T2u)    = {R_values['T1u']/R_values['T2u']:.6f}")
    log(f"    Sig_bub ratio T1u/T2u = "
        f"{ol_irreps['T1u']['Sigma_bub']/ol_irreps['T2u']['Sigma_bub']:.4f}")

    # ==================================================================
    # PART 2: NON-PERTURBATIVE MASS SCALE
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 2: NON-PERTURBATIVE MASS FROM MONOPOLE-INSTANTON")
    log(f"{'='*72}")

    # Compute for C_FCC estimate
    log(f"\n  Using S_0(FCC) = {S0_FCC:.4f} (from C_FCC = 2*pi*I1):")
    for label, func in [('Basic exp(-S/2)', np_mass_basic),
                         ('Polyakov prefactor', np_mass_polyakov),
                         ('Debye screening', np_mass_debye)]:
        if func == np_mass_basic:
            m = func(S0_FCC)
        elif func == np_mass_polyakov:
            m = func(S0_FCC, BETA)
        elif func == np_mass_debye:
            m = func(S0_FCC, G_SQ)
        m_kg = planck_to_kg(m)
        m_mev = planck_to_mev(m)
        log(f"    {label:>25s}: m = {m:.4e} m_Pl = {m_mev:.4e} MeV = {m_kg:.4e} kg")

    # ==================================================================
    # PART 3: FULL MASS SPECTRUM (NP + one-loop)
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 3: FULL MASS SPECTRUM")
    log(f"{'='*72}")

    # Use Polyakov prefactor as the default formula
    m_NP_FCC = np_mass_polyakov(S0_FCC, BETA)
    log(f"\n  Base NP mass (Polyakov, FCC): m_NP = {m_NP_FCC:.6e} m_Pl")
    log(f"  = {planck_to_mev(m_NP_FCC):.4e} MeV")
    log(f"  = {planck_to_kg(m_NP_FCC):.4e} kg")

    log(f"\n  Full spectrum:  m_Gamma = m_NP * R_Gamma")
    log(f"\n  {'Irrep':>5s} | {'Dim':>3s} | {'C2':>3s} | {'R':>8s} | "
        f"{'m (m_Pl)':>12s} | {'m (MeV)':>12s} | {'m (kg)':>12s}")
    log(f"  {'-'*5} | {'-'*3} | {'-'*3} | {'-'*8} | "
        f"{'-'*12} | {'-'*12} | {'-'*12}")

    for n in IRREP_ORDER:
        info = IRREP_INFO[n]
        m = m_NP_FCC * R_values[n]
        log(f"  {n:>5s} | {info['dim']:>3d} | {info['C2']:>3d} | "
            f"{R_values[n]:>8.6f} | {m:>12.4e} | "
            f"{planck_to_mev(m):>12.4e} | {planck_to_kg(m):>12.4e}")

    # ==================================================================
    # PART 4: SYSTEMATIC alpha_s SCAN
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 4: SYSTEMATIC SCAN OVER alpha_s")
    log(f"{'='*72}")
    log(f"  S_0 = alpha_s * (2*pi/g^2) = alpha_s * {TWO_PI_OVER_GSQ:.4f}")
    log(f"  m_NP = Polyakov_prefactor * exp(-S_0/2)\n")

    alpha_s_values = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
    scan_results = {}

    # Header
    log(f"  {'alpha_s':>8s}  {'S_0':>8s}  {'S_0/2':>8s}  "
        f"{'m_NP (m_Pl)':>14s}  {'m_NP (MeV)':>14s}  "
        f"{'m_T1u (MeV)':>14s}  {'Nearest':>10s}")
    log(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*14}  {'-'*14}  {'-'*14}  {'-'*10}")

    particles = [
        ('electron', M_ELECTRON_MEV),
        ('muon',     M_MUON_MEV),
        ('proton',   M_PROTON_MEV),
        ('tau',      M_TAU_MEV),
        ('W',        M_W_MEV),
        ('Z',        M_Z_MEV),
    ]

    for alpha_s in alpha_s_values:
        S0 = monopole_action(alpha_s)
        m_np = np_mass_polyakov(S0, BETA)
        m_T1u = m_np * R_values['T1u']
        m_T1u_mev = planck_to_mev(m_T1u)
        m_np_mev = planck_to_mev(m_np)

        # Find nearest particle
        best_name, best_ratio = '', 1e30
        for pname, pmass in particles:
            if pmass > 0 and m_T1u_mev > 0:
                lr = abs(np.log10(m_T1u_mev / pmass))
                if lr < abs(np.log10(best_ratio)):
                    best_ratio = m_T1u_mev / pmass
                    best_name = pname

        log(f"  {alpha_s:>8.2f}  {S0:>8.2f}  {S0/2:>8.2f}  "
            f"{m_np:>14.4e}  {m_np_mev:>14.4e}  "
            f"{m_T1u_mev:>14.4e}  {best_name:>10s}")

        # Full spectrum at this alpha_s
        spectrum = {}
        for n in IRREP_ORDER:
            m = m_np * R_values[n]
            spectrum[n] = {
                'm_planck': float(m),
                'm_mev': float(planck_to_mev(m)),
                'm_kg': float(planck_to_kg(m)),
            }
        scan_results[str(alpha_s)] = {
            'alpha_s': alpha_s, 'S0': float(S0),
            'm_NP_planck': float(m_np),
            'm_NP_mev': float(m_np_mev),
            'spectrum': spectrum,
        }

    # Find alpha_s that matches electron
    log(f"\n  Finding alpha_s where T1u mass = electron mass ({M_ELECTRON_MEV} MeV):")
    # Solve: Polyakov_prefactor * exp(-alpha_s * T/2) * R_T1u * m_Pl_GeV * 1000 = 0.511
    # exp(-alpha_s * T/2) = 0.511 / (prefactor * R_T1u * m_Pl_GeV * 1000)
    prefactor = (8.0/np.pi**2) * (2*np.pi*BETA)**(3.0/4.0)
    target_exp = M_ELECTRON_MEV / (prefactor * R_values['T1u'] * M_PLANCK_GEV * 1000)
    if target_exp > 0:
        alpha_s_electron = -2.0 * np.log(target_exp) / TWO_PI_OVER_GSQ
        S0_electron = alpha_s_electron * TWO_PI_OVER_GSQ
        log(f"    alpha_s(electron) = {alpha_s_electron:.6f}")
        log(f"    S_0(electron)     = {S0_electron:.4f}")
        log(f"    S_0/2             = {S0_electron/2:.4f}")

        # Full spectrum at this alpha_s
        m_np_e = np_mass_polyakov(S0_electron, BETA)
        log(f"\n    Spectrum at alpha_s = {alpha_s_electron:.6f}:")
        log(f"    {'Irrep':>5s} | {'R':>8s} | {'m (MeV)':>12s} | {'Nearest':>10s}")
        log(f"    {'-'*5} | {'-'*8} | {'-'*12} | {'-'*10}")
        for n in IRREP_ORDER:
            m = m_np_e * R_values[n]
            m_mev = planck_to_mev(m)
            best_p = min(particles, key=lambda p: abs(np.log10(m_mev/p[1])) if p[1] > 0 and m_mev > 0 else 1e30)
            log(f"    {n:>5s} | {R_values[n]:>8.6f} | {m_mev:>12.6f} | {best_p[0]:>10s}")
    else:
        alpha_s_electron = None
        S0_electron = None

    # Find alpha_s that matches muon
    target_exp_mu = M_MUON_MEV / (prefactor * R_values['T1u'] * M_PLANCK_GEV * 1000)
    if target_exp_mu > 0:
        alpha_s_muon = -2.0 * np.log(target_exp_mu) / TWO_PI_OVER_GSQ
        log(f"\n    alpha_s(muon)     = {alpha_s_muon:.6f}")
        m_np_mu = np_mass_polyakov(alpha_s_muon * TWO_PI_OVER_GSQ, BETA)
        log(f"    Spectrum at this alpha_s:")
        for n in IRREP_ORDER:
            m_mev = planck_to_mev(m_np_mu * R_values[n])
            log(f"      {n}: {m_mev:.4f} MeV")

    # ==================================================================
    # PART 5: MASS RATIOS (SCALE-INDEPENDENT)
    # ==================================================================
    log(f"\n{'='*72}")
    log("  PART 5: MASS RATIOS (INDEPENDENT OF alpha_s)")
    log(f"{'='*72}")

    log(f"\n  Within the ungerade sector:")
    r_T1u_T2u = R_values['T1u'] / R_values['T2u']
    log(f"    m(T1u) / m(T2u) = {r_T1u_T2u:.6f}")
    log(f"    This ratio is FIXED by the one-loop computation.")

    log(f"\n  Ungerade vs gerade:")
    log(f"    m(T1u) / m(gerade) = {R_values['T1u']:.6f}")
    log(f"    m(T2u) / m(gerade) = {R_values['T2u']:.6f}")

    log(f"\n  Bubble self-energy ratio:")
    sig_T1u = ol_irreps['T1u']['Sigma_bub']
    sig_T2u = ol_irreps['T2u']['Sigma_bub']
    log(f"    Sig_bub(T1u) / Sig_bub(T2u) = {sig_T1u/sig_T2u:.4f}")
    log(f"    (This is the 4:1 splitting ratio)")

    log(f"\n  If T1u = electron and gerade channels = neutrinos:")
    log(f"    m(electron) / m(neutrino) = {R_values['T1u']:.4f}")
    log(f"    -> Neutrino mass would be {100/R_values['T1u']:.1f}% of electron mass")
    log(f"    -> At alpha_s(electron): m_nu ~ {M_ELECTRON_MEV/R_values['T1u']:.4f} MeV = {M_ELECTRON_MEV*1000/R_values['T1u']:.1f} keV")
    log(f"    Actual neutrino masses: < 0.001 MeV (not explained by this mechanism)")

    log(f"\n  Comparison with known mass ratios:")
    log(f"    Theory m(T1u)/m(T2u) = {r_T1u_T2u:.6f}")
    log(f"    m_W / m_Z            = {M_W_MEV/M_Z_MEV:.6f}")
    log(f"    m_muon / m_electron  = {M_MUON_MEV/M_ELECTRON_MEV:.1f}")
    log(f"    m_tau / m_muon       = {M_TAU_MEV/M_MUON_MEV:.1f}")

    log(f"\n  Note: The one-loop splitting (~6%) is far too small to explain")
    log(f"  generation mass ratios (~200x). The large ratios between generations")
    log(f"  would require DIFFERENT non-perturbative scales (different alpha_s)")
    log(f"  or higher-order effects.")

    # Degeneracy structure
    log(f"\n  DEGENERACY STRUCTURE:")
    log(f"    3 degenerate gerade channels: A1g (dim 1) + Eg (dim 2) + T2g (dim 3)")
    log(f"      Total states: 1 + 2 + 3 = 6")
    log(f"    2 split ungerade channels: T2u (dim 3) + T1u (dim 3)")
    log(f"      Total states: 3 + 3 = 6")
    log(f"    Grand total: 12 states (= 12 NN links)")

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================
    log(f"\n{'='*72}")
    log("  FINAL SUMMARY")
    log(f"{'='*72}")

    log(f"\n  1. MONOPOLE ACTION:")
    log(f"     S_0(FCC) = 2*pi*I1 * (2*pi/g^2) = {C_FCC:.4f} * {TWO_PI_OVER_GSQ:.2f} = {S0_FCC:.2f}")
    log(f"     This implies m ~ exp(-{S0_FCC/2:.1f}) = {np.exp(-S0_FCC/2):.4e} m_Pl")

    log(f"\n  2. WITH POLYAKOV PREFACTOR:")
    log(f"     m_NP = {m_NP_FCC:.4e} m_Pl = {planck_to_mev(m_NP_FCC):.4e} MeV")

    if alpha_s_electron:
        log(f"\n  3. ELECTRON MASS REQUIRES alpha_s = {alpha_s_electron:.4f}")
        log(f"     (vs natural value C_FCC = {C_FCC:.4f})")
        log(f"     Ratio: {alpha_s_electron/C_FCC:.2f} x natural")

    log(f"\n  4. O_h MASS SPECTRUM (scale-independent ratios):")
    hdr = (f"     {'Irrep':>5s} | {'Dim':>3s} | {'C2':>3s} | {'Parity':>6s} | "
           f"{'delta_m':>8s} | {'R':>8s} | {'m at alpha_e (MeV)':>20s}")
    log(hdr)
    log(f"     {'-'*len(hdr)}")
    for n in IRREP_ORDER:
        info = IRREP_INFO[n]
        dm = (R_values[n] - 1.0) * 100
        if alpha_s_electron:
            m_mev = planck_to_mev(m_np_e * R_values[n])
            m_str = f"{m_mev:.6f}"
        else:
            m_str = "N/A"
        log(f"     {n:>5s} | {info['dim']:>3d} | {info['C2']:>3d} | "
            f"{info['parity']:>6s} | {dm:>+7.2f}% | "
            f"{R_values[n]:>8.6f} | {m_str:>20s}")

    log(f"\n  5. KEY PREDICTION:")
    log(f"     The FCC lattice gives a 3-tier mass spectrum:")
    log(f"       Tier 1 (lightest): A1g + Eg + T2g  (6 states, gerade)")
    log(f"       Tier 2 (middle):   T2u              (3 states, ungerade)")
    log(f"       Tier 3 (heaviest): T1u              (3 states, ungerade)")
    log(f"     Tier 2/Tier 1 ratio: {R_values['T2u']:.4f}  (+{(R_values['T2u']-1)*100:.2f}%)")
    log(f"     Tier 3/Tier 1 ratio: {R_values['T1u']:.4f}  (+{(R_values['T1u']-1)*100:.2f}%)")
    log(f"     Tier 3/Tier 2 ratio: {r_T1u_T2u:.4f}")

    elapsed = time.time() - t_global
    log(f"\n{'='*72}")
    log(f"  Total wall time: {elapsed:.1f}s")
    log(f"{'='*72}")

    # ==================================================================
    # SAVE
    # ==================================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'Non-perturbative mass + one-loop O_h spectrum on FCC',
            'g_sq': float(G_SQ),
            'beta': float(BETA),
            'two_pi_over_gsq': float(TWO_PI_OVER_GSQ),
        },
        'part1_monopole': part1_results,
        'one_loop_ratios': {n: float(R_values[n]) for n in IRREP_ORDER},
        'one_loop_sigma_bub': {n: float(ol_irreps[n]['Sigma_bub']) for n in IRREP_ORDER},
        'np_mass_FCC': {
            'S0': float(S0_FCC),
            'm_NP_basic': float(np_mass_basic(S0_FCC)),
            'm_NP_polyakov': float(m_NP_FCC),
            'm_NP_debye': float(np_mass_debye(S0_FCC, G_SQ)),
        },
        'alpha_s_scan': scan_results,
        'alpha_s_electron': float(alpha_s_electron) if alpha_s_electron else None,
        'alpha_s_muon': float(alpha_s_muon) if target_exp_mu > 0 else None,
        'mass_ratios': {
            'T1u_over_gerade': float(R_values['T1u']),
            'T2u_over_gerade': float(R_values['T2u']),
            'T1u_over_T2u': float(r_T1u_T2u),
            'sigma_bub_T1u_over_T2u': float(sig_T1u / sig_T2u),
        },
        'physical_constants': {
            'm_electron_mev': M_ELECTRON_MEV,
            'm_muon_mev': M_MUON_MEV,
            'm_proton_mev': M_PROTON_MEV,
            'm_electron_planck': float(M_ELECTRON_PLANCK),
        },
    }

    def jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [jsonify(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64)):
            v = float(obj)
            return None if np.isnan(v) else v
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    outpath = os.path.join(RESULTS_DIR, 'mass_derivation.json')
    with open(outpath, 'w') as f:
        json.dump(jsonify(output), f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
