#!/usr/bin/env python3
"""
EUCLIDEAN PATH INTEGRAL MONTE CARLO
=====================================
Lattice field theory calculation using Metropolis-Hastings on a
3D simple cubic lattice with O(3) vector field.

This is the QUANTUM calculation to compare against the classical
wave equation simulation. If mass ratios agree, the classical
simulation was already capturing quantum physics.

Action (Euclidean, discretised):
    S = sum_x [ sum_mu (u(x+mu) - u(x))^2 / 2
              + lam/4 * |u(x)|^4
              + mu_coeff/6 * |u(x)|^6 ]

where |u|^2 = u_x^2 + u_y^2 + u_z^2 (O(3) field).

Two-point correlator:
    G(r) = <u(0) . u(r)>  (averaged over all sites and directions)

Effective mass:
    m_eff(r) = -ln(G(r+1) / G(r))

Mass ratios from plateau values of m_eff.
"""

import numpy as np
from multiprocessing import Pool
import json
import time
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────

N_LATTICE = 10          # spatial lattice size (N^3 = 1000 sites)
N_COMPONENTS = 3        # O(3) vector field
N_THERMALISE = 10000    # thermalisation sweeps
N_MEASURE = 10000       # measurement sweeps
MEASURE_INTERVAL = 10   # save config every 10 sweeps
N_CONFIGS = N_MEASURE // MEASURE_INTERVAL  # = 1000

LAM = -6.875           # phi^4 coupling (same as classical)
MU_COEFF = 0.005        # phi^6 coupling (same as classical)
INITIAL_STEP = 0.5      # initial Metropolis step size

N_CHAINS = 14           # independent Markov chains
N_WORKERS = 14

TARGET_ACCEPTANCE = 0.45  # tune step to achieve this


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Lattice action and Metropolis ─────────────────────────────────────────

def compute_local_action(field, site, N):
    """
    Compute the contribution to the action from a single site.
    field shape: (N, N, N, 3)

    S_local = sum over 3 positive directions of (u(x+mu) - u(x))^2 / 2
            + sum over 3 negative directions of (u(x-mu) - u(x))^2 / 2
            + lam/4 * |u(x)|^4
            + mu_coeff/6 * |u(x)|^6

    For Metropolis we only need the part that depends on u(x):
    kinetic = sum of |u(x) - u(neighbour)|^2 / 2 for all 6 neighbours
    potential = lam/4 * |u|^4 + mu_coeff/6 * |u|^6
    """
    ix, iy, iz = site
    u = field[ix, iy, iz]  # shape (3,)
    u_sq = np.dot(u, u)

    # Kinetic: sum over 6 neighbours (periodic BC)
    kinetic = 0.0
    for d in range(3):
        for sign in [-1, +1]:
            nb = list(site)
            nb[d] = (nb[d] + sign) % N
            u_nb = field[nb[0], nb[1], nb[2]]
            diff = u - u_nb
            kinetic += 0.5 * np.dot(diff, diff)

    # Potential: lam/4 * |u|^4 + mu/6 * |u|^6
    potential = (LAM / 4.0) * u_sq**2 + (MU_COEFF / 6.0) * u_sq**3

    return kinetic + potential


def metropolis_sweep(field, N, step_size, rng):
    """
    One Metropolis sweep: propose update to each component at each site.
    Returns (field, n_accepted, n_total).
    """
    n_accepted = 0
    n_total = 0

    for ix in range(N):
        for iy in range(N):
            for iz in range(N):
                site = (ix, iy, iz)
                for comp in range(N_COMPONENTS):
                    # Current action
                    S_old = compute_local_action(field, site, N)

                    # Propose
                    old_val = field[ix, iy, iz, comp]
                    field[ix, iy, iz, comp] += rng.uniform(-step_size, step_size)

                    # New action
                    S_new = compute_local_action(field, site, N)

                    # Accept/reject
                    dS = S_new - S_old
                    if dS < 0 or rng.random() < np.exp(-dS):
                        n_accepted += 1
                    else:
                        field[ix, iy, iz, comp] = old_val

                    n_total += 1

    return field, n_accepted, n_total


def compute_correlator(field, N):
    """
    Compute spatial two-point correlation function G(r) = <u(x) . u(x+r)>.
    Average over all sites x and all 3 lattice directions.
    r ranges from 0 to N//2.
    """
    max_r = N // 2 + 1
    G = np.zeros(max_r)
    counts = np.zeros(max_r)

    for d in range(3):  # average over x, y, z directions
        for r in range(max_r):
            # Compute dot product for displacement r along direction d
            if d == 0:
                shifted = np.roll(field, -r, axis=0)
            elif d == 1:
                shifted = np.roll(field, -r, axis=1)
            else:
                shifted = np.roll(field, -r, axis=2)

            # Dot product over O(3) components, average over all sites
            dot = np.sum(field * shifted, axis=3)  # (N,N,N)
            G[r] += np.mean(dot)
            counts[r] += 1

    G /= counts
    return G


def compute_effective_mass(G):
    """
    Compute effective mass: m_eff(r) = -ln(G(r+1) / G(r)).
    Returns array of m_eff values.
    """
    m_eff = np.full(len(G) - 1, np.nan)
    for r in range(len(G) - 1):
        if G[r] > 1e-15 and G[r + 1] > 1e-15:
            ratio = G[r + 1] / G[r]
            if ratio > 0:
                m_eff[r] = -np.log(ratio)
    return m_eff


# ── Worker function ───────────────────────────────────────────────────────

def run_chain(params):
    """Run one independent Markov chain."""
    chain_id = params['chain_id']
    seed = params['seed']

    N = N_LATTICE
    rng = np.random.RandomState(seed)

    # Initialise field randomly
    field = rng.randn(N, N, N, N_COMPONENTS) * 0.5

    step_size = INITIAL_STEP

    # ── Thermalisation with step size tuning ──
    t0 = time.time()
    tune_interval = 200
    for sweep in range(N_THERMALISE):
        field, n_acc, n_tot = metropolis_sweep(field, N, step_size, rng)

        # Tune step size every tune_interval sweeps
        if (sweep + 1) % tune_interval == 0:
            acc_rate = n_acc / n_tot
            if acc_rate > TARGET_ACCEPTANCE + 0.05:
                step_size *= 1.1
            elif acc_rate < TARGET_ACCEPTANCE - 0.05:
                step_size *= 0.9

    therm_time = time.time() - t0

    # Final acceptance rate check
    _, n_acc, n_tot = metropolis_sweep(field, N, step_size, rng)
    final_acc = n_acc / n_tot

    # ── Measurement ──
    t0 = time.time()
    correlators = []
    config_count = 0

    for sweep in range(N_MEASURE):
        field, _, _ = metropolis_sweep(field, N, step_size, rng)

        if (sweep + 1) % MEASURE_INTERVAL == 0:
            G = compute_correlator(field, N)
            correlators.append(G)
            config_count += 1

    meas_time = time.time() - t0

    # ── Average correlator and effective mass ──
    G_avg = np.mean(correlators, axis=0)
    G_std = np.std(correlators, axis=0) / np.sqrt(len(correlators))

    m_eff = compute_effective_mass(G_avg)

    # Identify mass plateaus: look for consecutive values within 20%
    plateaus = []
    if len(m_eff) >= 3:
        i = 0
        while i < len(m_eff) - 1:
            if not np.isnan(m_eff[i]):
                plateau_vals = [m_eff[i]]
                j = i + 1
                while j < len(m_eff) and not np.isnan(m_eff[j]):
                    if abs(m_eff[j] - np.mean(plateau_vals)) / abs(np.mean(plateau_vals)) < 0.2:
                        plateau_vals.append(m_eff[j])
                        j += 1
                    else:
                        break
                if len(plateau_vals) >= 2:
                    plateaus.append({
                        'r_start': i,
                        'r_end': i + len(plateau_vals) - 1,
                        'mass': float(np.mean(plateau_vals)),
                        'mass_std': float(np.std(plateau_vals)),
                        'length': len(plateau_vals),
                    })
                i = j
            else:
                i += 1

    return {
        'chain_id': chain_id,
        'seed': seed,
        'step_size': float(step_size),
        'acceptance_rate': float(final_acc),
        'therm_time': round(therm_time, 1),
        'meas_time': round(meas_time, 1),
        'n_configs': config_count,
        'G_avg': [float(g) for g in G_avg],
        'G_std': [float(g) for g in G_std],
        'm_eff': [float(m) if not np.isnan(m) else None for m in m_eff],
        'plateaus': plateaus,
    }


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    log("=" * 65)
    log("EUCLIDEAN PATH INTEGRAL MONTE CARLO")
    log("=" * 65)
    log(f"Lattice: {N_LATTICE}^3 = {N_LATTICE**3} sites, simple cubic")
    log(f"Field: O(3) vector ({N_COMPONENTS} components)")
    log(f"Action: lam={LAM}, mu={MU_COEFF}")
    log(f"Thermalisation: {N_THERMALISE} sweeps")
    log(f"Measurement: {N_MEASURE} sweeps, saving every {MEASURE_INTERVAL}")
    log(f"  -> {N_CONFIGS} configurations per chain")
    log(f"Chains: {N_CHAINS}, Workers: {N_WORKERS}")
    log("")

    # Prepare work items
    work_items = []
    for i in range(N_CHAINS):
        work_items.append({
            'chain_id': i,
            'seed': 10000 + i * 137,
        })

    log(f"Dispatching {N_CHAINS} chains...")
    t0 = time.time()

    pool = Pool(processes=N_WORKERS)
    all_results = []

    for result in pool.imap_unordered(run_chain, work_items):
        cid = result['chain_id']
        n_plat = len(result['plateaus'])
        log(f"  Chain {cid}: acc={result['acceptance_rate']:.1%}, "
            f"step={result['step_size']:.3f}, "
            f"{n_plat} plateaus, "
            f"therm={result['therm_time']:.0f}s meas={result['meas_time']:.0f}s")
        if result['plateaus']:
            masses = [p['mass'] for p in result['plateaus']]
            log(f"    Masses: {', '.join(f'{m:.4f}' for m in masses)}")
        all_results.append(result)

    pool.close()
    pool.join()
    elapsed = time.time() - t0
    log(f"\nAll chains complete: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # ── Aggregate across chains ──
    log("")
    log("=" * 65)
    log("AGGREGATE RESULTS")
    log("=" * 65)

    avg_acc = np.mean([r['acceptance_rate'] for r in all_results])
    log(f"Average acceptance rate: {avg_acc:.1%}")

    # Average correlator across all chains
    all_G = np.array([r['G_avg'] for r in all_results])
    G_grand = np.mean(all_G, axis=0)
    G_grand_err = np.std(all_G, axis=0) / np.sqrt(len(all_G))

    log(f"\nCorrelator G(r):")
    for r in range(len(G_grand)):
        log(f"  r={r}: G={G_grand[r]:.6f} +/- {G_grand_err[r]:.6f}")

    # Effective mass from grand average
    m_eff_grand = compute_effective_mass(G_grand)
    log(f"\nEffective mass m_eff(r) = -ln(G(r+1)/G(r)):")
    for r in range(len(m_eff_grand)):
        if not np.isnan(m_eff_grand[r]):
            log(f"  r={r}: m_eff={m_eff_grand[r]:.6f}")
        else:
            log(f"  r={r}: m_eff=NaN (G changed sign or zero)")

    # Collect all plateau masses across chains
    all_masses = []
    for r in all_results:
        for p in r['plateaus']:
            all_masses.append(p['mass'])

    log(f"\nAll plateau masses across {N_CHAINS} chains: {len(all_masses)}")
    if all_masses:
        all_masses_sorted = sorted(all_masses)
        log(f"  Range: {min(all_masses):.4f} to {max(all_masses):.4f}")

        # Cluster masses
        clusters = []
        cur = [all_masses_sorted[0]]
        for i in range(1, len(all_masses_sorted)):
            if abs(all_masses_sorted[i] - np.mean(cur)) / abs(np.mean(cur)) < 0.15:
                cur.append(all_masses_sorted[i])
            else:
                clusters.append(cur)
                cur = [all_masses_sorted[i]]
        clusters.append(cur)

        log(f"\nMass clusters ({len(clusters)}):")
        cluster_means = []
        for ci, cl in enumerate(clusters):
            m = np.mean(cl)
            s = np.std(cl) if len(cl) > 1 else 0
            cluster_means.append(float(m))
            log(f"  Cluster {ci}: mass={m:.4f} +/- {s:.4f} ({len(cl)} measurements)")

        # Compute mass ratios between clusters
        if len(cluster_means) >= 2:
            log(f"\nMass ratios between clusters:")
            target_ratios = {
                "down/up": 2.136, "Higgs/W": 1.556,
                "bottom/charm": 3.266, "inv_muon/pion": 1.321,
            }
            ratio_matches = []

            for i in range(len(cluster_means)):
                for j in range(i + 1, len(cluster_means)):
                    ratio = cluster_means[j] / cluster_means[i]
                    inv_ratio = cluster_means[i] / cluster_means[j]
                    for r_val in [ratio, inv_ratio]:
                        for name, target in target_ratios.items():
                            err = abs(r_val - target) / target
                            if err < 0.10:
                                ratio_matches.append({
                                    'name': name, 'target': target,
                                    'measured': float(r_val), 'error': float(err),
                                    'm1': float(cluster_means[i]),
                                    'm2': float(cluster_means[j]),
                                })
                                log(f"  m{j}/m{i} = {r_val:.4f} ~ {name} "
                                    f"(target {target:.3f}, err={err:.2%})")

            if not ratio_matches:
                log("  No ratio matches within 10% of targets")
        else:
            ratio_matches = []
            log("  Only 1 mass cluster — cannot compute ratios")
    else:
        cluster_means = []
        ratio_matches = []
        log("  No plateaus found in any chain")

    # ── Comparison with classical ──
    log("")
    log("=" * 65)
    log("QUANTUM vs CLASSICAL COMPARISON")
    log("=" * 65)
    log("Classical (Phase 1, N=10): 4-6 stable modes, down/up matched at 0.35%")
    log(f"Quantum (this test): {len(cluster_means)} mass clusters")
    if ratio_matches:
        log(f"Quantum ratio matches: {len(ratio_matches)}")
        for m in ratio_matches:
            log(f"  {m['name']}: {m['measured']:.4f} (target {m['target']:.3f}, "
                f"err={m['error']:.2%})")
    else:
        log("Quantum ratio matches: NONE")

    if ratio_matches:
        verdict = "QUANTUM_MATCHES"
        log("\nVERDICT: Quantum path integral ALSO produces ratio matches.")
        log("The classical simulation captures the quantum mass spectrum.")
    elif len(cluster_means) >= 2:
        verdict = "QUANTUM_DIFFERENT_RATIOS"
        log("\nVERDICT: Quantum path integral produces different mass ratios.")
        log("The classical simulation does NOT capture quantum physics.")
    elif len(cluster_means) == 1:
        verdict = "SINGLE_MASS"
        log("\nVERDICT: Only one mass scale found. Need larger lattice or")
        log("different parameters for mass splitting.")
    else:
        verdict = "NO_SIGNAL"
        log("\nVERDICT: No clear mass signal. May need more statistics or")
        log("different coupling regime.")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'test_type': 'euclidean_path_integral_mc',
            'lattice_type': 'simple_cubic',
            'N': N_LATTICE,
            'n_sites': N_LATTICE**3,
            'field_type': 'O3_vector',
            'lambda': LAM,
            'mu': MU_COEFF,
            'n_thermalise': N_THERMALISE,
            'n_measure': N_MEASURE,
            'n_configs': N_CONFIGS,
            'n_chains': N_CHAINS,
            'elapsed_minutes': round(elapsed / 60, 1),
        },
        'correlator': {
            'G_avg': [float(g) for g in G_grand],
            'G_err': [float(g) for g in G_grand_err],
            'm_eff': [float(m) if not np.isnan(m) else None for m in m_eff_grand],
        },
        'mass_clusters': [{'mass': m, 'index': i} for i, m in enumerate(cluster_means)],
        'ratio_matches': ratio_matches,
        'chains': [{
            'chain_id': r['chain_id'],
            'acceptance_rate': r['acceptance_rate'],
            'step_size': r['step_size'],
            'plateaus': r['plateaus'],
        } for r in all_results],
        'verdict': verdict,
    }

    out_path = 'results/path_integral_N10.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
