#!/usr/bin/env python3
"""
Dense Monopole Correction -- Non-Perturbative Mass Gap
======================================================
The dilute instanton gas gives m_T1u = 1.05 MeV (2.05x electron).
At monopole density 8.09/cell, the gas is DENSE. This script:

1. Computes monopole-monopole interaction from Coulomb + core
2. Derives virial coefficients for the dense gas correction
3. Runs MC to measure the screening mass directly from
   plaquette-plaquette correlations (no dilute-gas assumption)
4. Converts to physical mass and compares to electron

Uses FCC lattice N=8 with triangular plaquettes.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
import json, os, time
from datetime import datetime

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# =====================================================================
# CONSTANTS
# =====================================================================
G_SQ      = np.pi**2 / 108      # 0.09139
BETA_FCC  = 2.0 / G_SQ          # 21.885
S0_MONO   = 108.713             # measured monopole action
MONO_DENS = 8.09                # measured monopole density per cell
M_PLANCK  = 1.221e22            # MeV (Planck mass)
M_ELECTRON = 0.511              # MeV
T1U_FACTOR = 1.065              # one-loop T1u correction


# =====================================================================
# FCC LATTICE WITH LINKS AND PLAQUETTES
# =====================================================================

def build_fcc_gauge(N):
    """Build FCC lattice with link and plaquette data structures.
    Adapted from lattice_qed_mc.py."""
    a = 1.0
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    pos = np.vstack([o + b for b in basis])
    N_nodes = len(pos)
    box = N * a

    tree = cKDTree(pos, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:12] for i in range(N_nodes)]
    nb_sets = [set(nb) for nb in neighbours]

    # Links (i < j)
    link_list = []
    link_idx = {}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx
    N_links = len(link_list)

    # Triangular plaquettes
    plaquettes = []
    plaq_set = set()
    for i in range(N_nodes):
        for j in neighbours[i]:
            if j <= i: continue
            for k in (nb_sets[i] & nb_sets[j]):
                if k <= j: continue
                tri = (i, j, k)
                if tri not in plaq_set:
                    plaq_set.add(tri)
                    plaquettes.append(tri)

    # Plaquette link data
    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for idx_p in range(3):
            a_n, b_n = nodes[idx_p], nodes[(idx_p + 1) % 3]
            li = link_idx.get((a_n, b_n))
            if li is None:
                links = []; break
            sign = 1.0 if a_n < b_n else -1.0
            links.append((li, sign))
        if len(links) == 3:
            plaq_links.append(links)

    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': neighbours, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaq_links': plaq_links, 'N_plaq': len(plaq_links),
        'link_plaquettes': link_plaquettes,
    }


def compute_flux(theta, plaq_entry):
    """Raw flux through one plaquette."""
    F = 0.0
    for li, sign in plaq_entry:
        F += sign * theta[li]
    return F


def compute_action(theta, plaq_links, beta):
    """Total Wilson action."""
    S = 0.0
    for pl in plaq_links:
        F = compute_flux(theta, pl)
        S += beta * (1.0 - np.cos(F))
    return S


def compact_flux(F):
    """Map flux to [-pi, pi]."""
    return F - 2*np.pi * np.round(F / (2*np.pi))


# =====================================================================
# PART 1: MONOPOLE INTERACTION (ANALYTIC + NUMERICAL)
# =====================================================================

def monopole_interaction():
    """Compute V_int(R) analytically and from lattice Coulomb propagator."""
    log("\n  === PART 1: MONOPOLE-MONOPOLE INTERACTION ===")

    # Analytic: V_int(R) = -g^2/(4piR) for the Coulomb part
    # In lattice units with a=1: V(R) = -g^2/(4piR)
    R_vals = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])
    V_coulomb = -G_SQ / (4 * np.pi * R_vals)

    log(f"  Coulomb interaction V(R) = -g^2/(4piR):")
    log(f"  {'R':>6s} {'V_Coulomb':>12s}")
    for R, V in zip(R_vals, V_coulomb):
        log(f"  {R:>6.1f} {V:>12.6f}")

    # Core interaction: exponential repulsion at short range
    # From monopole overlap: V_core(R) ~ C x exp(-R/xi) where xi ~ 1 lattice spacing
    # For FCC with triangular plaquettes, the core is ~1 NN distance = a/sqrt2 ~ 0.707
    xi_core = 1.0 / np.sqrt(2)  # NN distance in lattice units
    C_core = 2 * S0_MONO * G_SQ  # amplitude set by monopole action x coupling
    V_core = C_core * np.exp(-R_vals / xi_core)

    V_total = V_coulomb + V_core

    log(f"\n  Total interaction (Coulomb + core):")
    log(f"  {'R':>6s} {'V_Coul':>10s} {'V_core':>10s} {'V_total':>10s}")
    for R, Vc, Vr, Vt in zip(R_vals, V_coulomb, V_core, V_total):
        log(f"  {R:>6.1f} {Vc:>10.6f} {Vr:>10.6f} {Vt:>10.6f}")

    return {
        'R': R_vals.tolist(),
        'V_coulomb': V_coulomb.tolist(),
        'V_core': V_core.tolist(),
        'V_total': V_total.tolist(),
        'g_sq': G_SQ,
        'xi_core': xi_core,
        'C_core': C_core,
    }


# =====================================================================
# PART 2: VIRIAL COEFFICIENT B2
# =====================================================================

def virial_coefficient(V_int_data):
    """Compute second virial coefficient from the interaction potential."""
    log("\n  === PART 2: SECOND VIRIAL COEFFICIENT ===")

    # B2 = -(1/2) Sum_r [exp(-V_int(r)) - 1] x n_shell(r)
    # On FCC, n_shell(r) is the number of sites at distance r

    # FCC shell structure: first few shells
    # Shell 1: 12 NN at r = 1/sqrt2 ~ 0.707
    # Shell 2: 6 NNN at r = 1.0
    # Shell 3: 24 at r = sqrt(3/2) ~ 1.225
    # etc.

    # For the continuous integral approximation:
    # B2 = -(1/2) int 4pir^2 [exp(-V(r)) - 1] dr
    # with V(r) = -g^2/(4pir) + C_core x exp(-r/xi)

    g2 = G_SQ
    xi = V_int_data['xi_core']
    C_core = V_int_data['C_core']

    # Numerical integration
    r = np.linspace(0.5, 10.0, 1000)
    dr = r[1] - r[0]
    V = -g2 / (4*np.pi*r) + C_core * np.exp(-r/xi)
    integrand = 4 * np.pi * r**2 * (np.exp(-V) - 1)
    B2 = -0.5 * np.sum(integrand) * dr

    log(f"  B2 = {B2:.6f}  (continuous approximation)")
    log(f"  Sign: {'repulsive (B2>0)' if B2 > 0 else 'attractive (B2<0)'}")

    # Also compute with just Coulomb (no core):
    V_coul = -g2 / (4*np.pi*r)
    int_coul = 4 * np.pi * r**2 * (np.exp(-V_coul) - 1)
    B2_coul = -0.5 * np.sum(int_coul) * dr
    log(f"  B2(Coulomb only) = {B2_coul:.6f}")

    return {'B2': float(B2), 'B2_coulomb': float(B2_coul)}


# =====================================================================
# PART 3: DENSE GAS MASS CORRECTION
# =====================================================================

def dense_gas_correction(B2):
    """Compute mass correction from dense monopole gas."""
    log("\n  === PART 3: DENSE GAS MASS CORRECTION ===")

    # Dilute gas mass: m_dilute = textbook formula gives 1.046 MeV
    m_dilute = 1.046  # MeV (from polyakov_prefactor_fcc.json)

    # Effective fugacity with virial correction:
    # n_eff = n0 x (1 + B2 n0 + ...)
    n0 = MONO_DENS  # measured monopole density
    n_eff = n0 * (1 + B2 * n0)

    # Mass correction: m_dense/m_dilute = sqrt(n_eff/n0) = sqrt(1 + B2 n0)
    if 1 + B2 * n0 > 0:
        correction = np.sqrt(1 + B2 * n0)
    else:
        correction = 0  # unphysical

    m_dense = m_dilute * correction

    log(f"  n0 (monopole density) = {n0:.4f}")
    log(f"  B2 = {B2:.6f}")
    log(f"  B2 x n0 = {B2*n0:.6f}")
    log(f"  1 + B2n0 = {1+B2*n0:.6f}")
    log(f"  Correction factor = sqrt(1 + B2n0) = {correction:.6f}")
    log(f"  m_dilute = {m_dilute:.4f} MeV")
    log(f"  m_dense = {m_dense:.4f} MeV")
    log(f"  m_electron = {M_ELECTRON:.4f} MeV")
    log(f"  Ratio m_dense/m_e = {m_dense/M_ELECTRON:.4f}")

    # What B2 would give the electron mass?
    # m_e/m_dilute = sqrt(1 + B2_needed x n0)
    # (m_e/m_dilute)^2 = 1 + B2_needed x n0
    # B2_needed = [(m_e/m_dilute)^2 - 1] / n0
    B2_needed = ((M_ELECTRON/m_dilute)**2 - 1) / n0
    log(f"\n  For m_e = {M_ELECTRON}: need B2 = {B2_needed:.6f}")

    return {
        'm_dilute': m_dilute,
        'n0': n0,
        'correction': float(correction),
        'm_dense': float(m_dense),
        'ratio_to_me': float(m_dense/M_ELECTRON),
        'B2_needed_for_me': float(B2_needed),
    }


# =====================================================================
# PART 4: MC SIMULATION + SCREENING MASS
# =====================================================================

def mc_sweep(theta, lat, beta, step_size, rng):
    """One Metropolis sweep over all links. Returns acceptance count."""
    N_links = lat['N_links']
    plaq_links = lat['plaq_links']
    link_plaquettes = lat['link_plaquettes']
    n_accept = 0

    for li in range(N_links):
        old_S = 0.0
        for pi, sign in link_plaquettes[li]:
            flux = compute_flux(theta, plaq_links[pi])
            old_S -= beta * np.cos(flux)

        old_theta = theta[li]
        theta[li] += rng.uniform(-step_size, step_size)
        theta[li] = (theta[li] + np.pi) % (2*np.pi) - np.pi

        new_S = 0.0
        for pi, sign in link_plaquettes[li]:
            flux = compute_flux(theta, plaq_links[pi])
            new_S -= beta * np.cos(flux)

        dS = new_S - old_S
        if dS < 0 or rng.random() < np.exp(-dS):
            n_accept += 1
        else:
            theta[li] = old_theta

    return n_accept


def measure_plaquettes(theta, plaq_links, pos, box):
    """Compute plaquette values and positions for correlation analysis."""
    N_plaq = len(plaq_links)
    cos_F = np.zeros(N_plaq)
    # Position = centroid of the 3 nodes in each plaquette
    # (approximation: use link midpoints)

    for pi, pl in enumerate(plaq_links):
        F = compute_flux(theta, pl)
        cos_F[pi] = np.cos(F)

    return cos_F


def run_mc_and_correlations(lat, beta, n_therm=500, n_meas=200,
                             meas_interval=10, label=""):
    """Run MC at given beta and measure plaquette correlations."""
    log(f"    MC at beta={beta:.2f}: {n_therm} therm + "
        f"{n_meas}x{meas_interval} = {n_meas*meas_interval} meas sweeps")

    N_links = lat['N_links']
    plaq_links = lat['plaq_links']
    pos = lat['pos']
    box = lat['box']

    rng = np.random.RandomState(42 + int(beta * 100))
    theta = rng.uniform(-np.pi, np.pi, N_links)
    step_size = min(0.5, 2.0 / np.sqrt(beta))

    # Thermalisation with step tuning
    for sweep in range(n_therm):
        n_acc = mc_sweep(theta, lat, beta, step_size, rng)
        if sweep > 0 and sweep % 100 == 0:
            rate = n_acc / N_links
            if rate > 0.55: step_size *= 1.1
            elif rate < 0.35: step_size *= 0.9

    # Measurement phase
    avg_plaq_all = []
    cos_F_configs = []
    t0 = time.time()

    for meas in range(n_meas):
        for s in range(meas_interval):
            mc_sweep(theta, lat, beta, step_size, rng)

        cos_F = measure_plaquettes(theta, plaq_links, pos, box)
        avg_plaq = np.mean(cos_F)
        avg_plaq_all.append(avg_plaq)
        cos_F_configs.append(cos_F)

        if (meas + 1) % 50 == 0:
            elapsed = time.time() - t0
            log(f"      Config {meas+1}/{n_meas}: <plaq>={np.mean(avg_plaq_all):.6f} "
                f"({elapsed:.0f}s)")

    # Compute plaquette-plaquette correlation function
    log(f"    Computing plaquette correlations ...")
    N_plaq = lat['N_plaq']

    # Plaquette centroid positions
    plaq_pos = np.zeros((N_plaq, 3))
    for pi, pl in enumerate(plaq_links):
        link_nodes = set()
        for li, sign in pl:
            link_nodes.add(lat['link_list'][li][0])
            link_nodes.add(lat['link_list'][li][1])
        nodes = list(link_nodes)
        centroid = np.mean(pos[nodes], axis=0)
        plaq_pos[pi] = centroid

    # Compute distance matrix between plaquettes (subsample for speed)
    n_sample = min(N_plaq, 2000)
    idx_sample = rng.choice(N_plaq, n_sample, replace=False)

    # Distance bins
    max_R = box / 2
    n_bins = 20
    R_bins = np.linspace(0.3, max_R, n_bins + 1)
    R_centres = 0.5 * (R_bins[:-1] + R_bins[1:])

    # Average cos_F over configs
    cos_F_mean = np.mean(cos_F_configs, axis=0)

    # Correlation: C(R) = <dcos(F_i) dcos(F_j)> for |r_i - r_j| ~ R
    corr_sum = np.zeros(n_bins)
    corr_count = np.zeros(n_bins)

    for ic, cos_F in enumerate(cos_F_configs):
        delta = cos_F - cos_F_mean
        for a_idx in range(n_sample):
            i = idx_sample[a_idx]
            for b_idx in range(a_idx + 1, min(a_idx + 200, n_sample)):
                j = idx_sample[b_idx]
                dx = plaq_pos[i] - plaq_pos[j]
                dx -= box * np.round(dx / box)
                R = np.sqrt(np.sum(dx**2))
                bini = np.searchsorted(R_bins, R) - 1
                if 0 <= bini < n_bins:
                    corr_sum[bini] += delta[i] * delta[j]
                    corr_count[bini] += 1

    C_R = np.zeros(n_bins)
    mask = corr_count > 0
    C_R[mask] = corr_sum[mask] / corr_count[mask]

    # Fit screening mass: C(R) ~ A x exp(-mxR) / R
    log(f"\n    Correlation function:")
    log(f"    {'R':>6s} {'C(R)':>14s} {'count':>8s}")
    for i in range(n_bins):
        if corr_count[i] > 0:
            log(f"    {R_centres[i]:>6.2f} {C_R[i]:>14.6e} {corr_count[i]:>8.0f}")

    # Extract screening mass from log(|C(R)|*R) vs R
    valid = (C_R != 0) & (R_centres > 0.5) & (corr_count > 100)
    m_screen = None
    if np.sum(valid) >= 3:
        R_fit = R_centres[valid]
        C_fit = np.abs(C_R[valid])
        # log(C*R) = log(A) - m*R
        logCR = np.log(C_fit * R_fit + 1e-30)
        try:
            coeffs = np.polyfit(R_fit, logCR, 1)
            m_screen = -coeffs[0]
            log(f"\n    Screening mass fit: m = {m_screen:.4f} (lattice units)")
            log(f"    Intercept = {coeffs[1]:.4f}")
        except Exception:
            log(f"    Screening mass fit failed")

    avg_plaq_total = float(np.mean(avg_plaq_all))
    log(f"    <cos F> = {avg_plaq_total:.6f}")
    log(f"    Monopole density ~ {(1 - avg_plaq_total) * beta:.2f}")

    return {
        'beta': beta,
        'avg_plaq': avg_plaq_total,
        'm_screen': float(m_screen) if m_screen else None,
        'n_configs': n_meas,
        'C_R': C_R[mask].tolist() if np.any(mask) else [],
        'R_centres': R_centres[mask].tolist() if np.any(mask) else [],
    }


# =====================================================================
# MAIN
# =====================================================================

def main():
    log("=" * 72)
    log("DENSE MONOPOLE CORRECTION -- NON-PERTURBATIVE MASS GAP")
    log("=" * 72)
    log(f"  g^2 = {G_SQ:.6f},  beta_FCC = {BETA_FCC:.4f}")
    log(f"  S0 = {S0_MONO:.3f},  monopole density = {MONO_DENS}")
    log(f"  T1u factor = {T1U_FACTOR}")

    t_start = time.time()
    os.makedirs(os.path.join('lattice_project', 'results'), exist_ok=True)

    results = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'g_sq': G_SQ, 'beta_fcc': BETA_FCC,
            'S0': S0_MONO, 'mono_density': MONO_DENS,
        },
    }

    # -- Part 1: Monopole interaction --
    log(f"\n{'='*72}")
    V_int = monopole_interaction()
    results['interaction'] = V_int

    # -- Part 2: Virial coefficient --
    log(f"\n{'='*72}")
    virial = virial_coefficient(V_int)
    results['virial'] = virial

    # -- Part 3: Dense gas correction --
    log(f"\n{'='*72}")
    dense = dense_gas_correction(virial['B2'])
    results['dense_gas'] = dense

    # -- Part 4: MC screening mass --
    log(f"\n{'='*72}")
    log("PART 4: MC SCREENING MASS MEASUREMENT")
    log(f"{'='*72}")

    N_lat = 8
    log(f"\n  Building FCC N={N_lat} ...")
    lat = build_fcc_gauge(N_lat)
    log(f"  Nodes: {lat['N_nodes']}, Links: {lat['N_links']}, "
        f"Plaquettes: {lat['N_plaq']}")

    mc_results = {}

    # -- Part 6: Multiple beta values --
    betas = [15.0, 18.0, BETA_FCC, 25.0]

    for beta in betas:
        log(f"\n  --- beta = {beta:.2f} ---")
        mc = run_mc_and_correlations(lat, beta, n_therm=500,
                                     n_meas=200, meas_interval=10)
        mc_results[f'beta_{beta:.2f}'] = mc

    results['mc_screening'] = mc_results

    # -- Part 5: Convert to physical mass --
    log(f"\n{'='*72}")
    log("PART 5: PHYSICAL MASS CONVERSION")
    log(f"{'='*72}")

    mc_fcc = mc_results.get(f'beta_{BETA_FCC:.2f}')
    if mc_fcc and mc_fcc.get('m_screen'):
        m_lat = mc_fcc['m_screen']
        # m_physical = m_lattice x (hbarc/a) = m_lattice x m_Planck (if a = L_Planck)
        m_physical = m_lat * M_PLANCK  # MeV (if a = Planck length)
        m_with_T1u = m_physical * T1U_FACTOR
        log(f"  m_screen (lattice) = {m_lat:.6f}")
        log(f"  m_physical (a=L_Planck) = {m_physical:.4e} MeV")
        log(f"  This assumes a = L_Planck, giving Planck-scale masses.")
        log(f"")
        log(f"  Alternative: the mass in units of the lattice coupling:")
        log(f"  m/g = {m_lat/np.sqrt(G_SQ):.4f}")
        log(f"  m x a = {m_lat:.6f} (dimensionless)")
        results['m_screen_lattice'] = float(m_lat)
    else:
        log(f"  No screening mass extracted at beta = {BETA_FCC:.2f}")

    # -- Part 7: Summary table --
    log(f"\n{'='*72}")
    log("SUMMARY TABLE")
    log(f"{'='*72}")

    log(f"\n  {'Method':30s} {'Mass':>12s} {'Ratio to m_e':>14s} {'Notes':>20s}")
    log(f"  {'-'*30} {'-'*12} {'-'*14} {'-'*20}")
    log(f"  {'Dilute gas (textbook)':30s} {'1.046 MeV':>12s} {'2.05':>14s} {'Too heavy':>20s}")
    dm = dense['m_dense']
    dr = dense['ratio_to_me']
    log(f"  {'Dense gas (virial B2)':30s} {f'{dm:.4f} MeV':>12s} "
        f"{f'{dr:.4f}':>14s} {'From Part 3':>20s}")

    for bkey, mc in mc_results.items():
        bt = mc['beta']
        ms = mc.get('m_screen')
        label = f"MC screen b={bt:.1f}"
        if ms:
            log(f"  {label:30s} {f'{ms:.4f} (lat)':>12s} {'---':>14s} {'lattice units':>20s}")
        else:
            log(f"  {label:30s} {'no signal':>12s} {'---':>14s} {'':>20s}")
    log(f"  {'Electron mass':30s} {'0.511 MeV':>12s} {'1.000':>14s} {'Target':>20s}")

    # beta dependence of screening mass
    log(f"\n  beta dependence of screening mass:")
    log(f"  {'beta':>8s} {'<cos F>':>10s} {'m_screen':>10s}")
    for bkey, mc in sorted(mc_results.items()):
        ms = mc.get('m_screen', None)
        log(f"  {mc['beta']:>8.2f} {mc['avg_plaq']:>10.6f} "
            f"{ms if ms is None else f'{ms:.4f}':>10s}")

    # Check scaling: m_screen ~ exp(-const x beta)?
    ms_list = [(mc['beta'], mc['m_screen']) for mc in mc_results.values()
               if mc.get('m_screen')]
    if len(ms_list) >= 2:
        betas_fit = np.array([x[0] for x in ms_list])
        ms_fit = np.array([x[1] for x in ms_list])
        log_ms = np.log(np.abs(ms_fit) + 1e-30)
        try:
            p = np.polyfit(betas_fit, log_ms, 1)
            log(f"\n  Fit: ln(m_screen) = {p[0]:.4f}xbeta + {p[1]:.4f}")
            log(f"  Expected: slope ~ -S0/beta ??? (depends on mechanism)")
        except Exception:
            pass

    # -- Final assessment --
    log(f"\n{'='*72}")
    log("ASSESSMENT")
    log(f"{'='*72}")

    log(f"\n  1. Dense gas correction (virial B2):")
    log(f"     B2 = {virial['B2']:.6f}")
    log(f"     m_dense = {dense['m_dense']:.4f} MeV "
        f"({'closer' if abs(dense['m_dense'] - M_ELECTRON) < abs(1.046 - M_ELECTRON) else 'not closer'} "
        f"to m_e than dilute gas)")
    log(f"     The virial expansion gives a {dense['correction']:.4f}x correction")
    log(f"     to the dilute gas result.")

    log(f"\n  2. MC screening mass:")
    if mc_fcc and mc_fcc.get('m_screen'):
        log(f"     m_screen = {mc_fcc['m_screen']:.4f} (lattice units)")
        log(f"     The MC measurement gives the mass gap directly,")
        log(f"     but converting to MeV requires knowing the physical")
        log(f"     lattice spacing a, which is the fundamental unsolved problem.")
    else:
        log(f"     No clear screening mass signal at beta = {BETA_FCC:.2f}")
        log(f"     This may indicate:")
        log(f"       - Insufficient statistics (200 configs)")
        log(f"       - The lattice is too small (N=8)")
        log(f"       - The screening length exceeds the box size")

    log(f"\n  3. The B2 needed for m_e:")
    log(f"     To get m_e from the dilute formula, need B2 = {dense['B2_needed_for_me']:.6f}")
    log(f"     Computed B2 = {virial['B2']:.6f}")
    log(f"     Ratio: {virial['B2']/dense['B2_needed_for_me']:.4f}"
        if dense['B2_needed_for_me'] != 0 else "")

    # -- Save --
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
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    results['runtime_s'] = time.time() - t_start
    path = os.path.join('lattice_project', 'results', 'dense_monopole_correction.json')
    with open(path, 'w') as f:
        json.dump(jsonify(results), f, indent=2)

    log(f"\n  Saved: {path}")
    log(f"  Runtime: {time.time()-t_start:.1f}s")
    log(f"\n{'='*72}")
    log("COMPUTATION COMPLETE")
    log(f"{'='*72}")


if __name__ == '__main__':
    main()
