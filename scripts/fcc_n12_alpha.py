#!/usr/bin/env python3
"""
TARGETED FCC N=12 — Deep thermalisation U(1) gauge MC.
50,000 sweeps per beta, 20K thermalisation, 30K measurement.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
import json, time, os
from datetime import datetime

N_TOTAL = 50000
N_THERM = 20000
N_MEAS = 30000
MEAS_INTERVAL = 50

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def build_gauge_lattice(lattice_type, N):
    if lattice_type == 'FCC':
        a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
        ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
        o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
        pos = np.vstack([o + b for b in basis])
        nn_dist = a / np.sqrt(2); max_coord = 12; box = N * a
    else:
        pos = np.array([[float(x),float(y),float(z)]
                        for x in range(N) for y in range(N) for z in range(N)])
        nn_dist = 1.0; max_coord = 6; box = float(N)

    nn = len(pos)
    tree = cKDTree(pos, boxsize=box)
    anb = tree.query_ball_point(pos, nn_dist * 1.05)
    nbs = [sorted(j for j in anb[i] if j != i)[:max_coord] for i in range(nn)]
    nb_sets = [set(nb) for nb in nbs]

    link_list = []; link_idx = {}
    for i in range(nn):
        for j in nbs[i]:
            if i < j:
                idx = len(link_list); link_list.append((i, j))
                link_idx[(i, j)] = idx; link_idx[(j, i)] = idx
    Nl = len(link_list)

    if lattice_type == 'FCC':
        plaquettes = []; ps = set()
        for i in range(nn):
            for j in nbs[i]:
                if j <= i: continue
                for k in (nb_sets[i] & nb_sets[j]):
                    if k <= j: continue
                    t = (i, j, k)
                    if t not in ps: ps.add(t); plaquettes.append(t)
        plaq_size = 3
    else:
        plaquettes = []
        for i in range(nn):
            for d1 in range(3):
                for d2 in range(d1+1, 3):
                    tj = pos[i].copy(); tj[d1] = (tj[d1]+1) % box
                    tk = tj.copy(); tk[d2] = (tk[d2]+1) % box
                    tl = pos[i].copy(); tl[d2] = (tl[d2]+1) % box
                    def fn(p, t, b):
                        dx = p - t; dx -= b * np.round(dx / b)
                        r2 = np.sum(dx**2, axis=1); ii = np.argmin(r2)
                        return int(ii) if r2[ii] < 0.01 else -1
                    j = fn(pos, tj, box); k = fn(pos, tk, box); l = fn(pos, tl, box)
                    if j >= 0 and k >= 0 and l >= 0:
                        plaquettes.append((i, j, k, l))
        plaq_size = 4

    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq); links = []
        for ip in range(len(nodes)):
            a_n = nodes[ip]; b_n = nodes[(ip+1) % len(nodes)]
            li = link_idx.get((a_n, b_n))
            if li is None: links = []; break
            sign = 1.0 if a_n < b_n else -1.0
            links.append((li, sign))
        if len(links) == plaq_size:
            plaq_links.append(links)

    link_plaq = [[] for _ in range(Nl)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaq[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': nn, 'box': box, 'neighbours': nbs,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': Nl,
        'plaq_links': plaq_links, 'plaq_size': plaq_size,
        'N_plaq': len(plaq_links), 'link_plaq': link_plaq,
        'lattice_type': lattice_type, 'N_cells': N,
    }


def run_deep_mc(lat, beta):
    """Deep thermalisation MC with blocking analysis."""
    Nl = lat['N_links']
    plaq_links = lat['plaq_links']
    link_plaq = lat['link_plaq']
    N_plaq = len(plaq_links)

    rng = np.random.RandomState(int(beta * 1000) + lat['N_cells'] * 37 + 7)
    theta = rng.uniform(-np.pi, np.pi, Nl)
    step_size = min(1.5, 3.0 / max(beta, 0.5))

    measurements = []
    n_acc = 0; n_tot = 0
    t0 = time.time()

    for sweep in range(N_TOTAL):
        # Sweep all links
        for li in range(Nl):
            old_S = 0.0
            for pi, sign in link_plaq[li]:
                flux = sum(s * theta[l] for l, s in plaq_links[pi])
                old_S -= beta * np.cos(flux)

            old_th = theta[li]
            theta[li] += rng.uniform(-step_size, step_size)
            theta[li] = (theta[li] + np.pi) % (2 * np.pi) - np.pi

            new_S = 0.0
            for pi, sign in link_plaq[li]:
                flux = sum(s * theta[l] for l, s in plaq_links[pi])
                new_S -= beta * np.cos(flux)

            if new_S - old_S < 0 or rng.random() < np.exp(-(new_S - old_S)):
                n_acc += 1
            else:
                theta[li] = old_th
            n_tot += 1

        # Tune during thermalisation
        if sweep < N_THERM and sweep > 0 and sweep % 500 == 0:
            ar = n_acc / n_tot
            if ar > 0.55: step_size *= 1.03
            elif ar < 0.42: step_size *= 0.97
            n_acc = 0; n_tot = 0

        # Measure
        if sweep >= N_THERM and (sweep - N_THERM) % MEAS_INTERVAL == 0:
            ps = 0.0
            for pl in plaq_links:
                flux = sum(s * theta[l] for l, s in pl)
                ps += np.cos(flux)
            measurements.append(ps / N_plaq)

        # Progress
        if sweep % 5000 == 0:
            elapsed = time.time() - t0
            phase = "THERM" if sweep < N_THERM else "MEAS"
            eta = elapsed / max(sweep, 1) * (N_TOTAL - sweep)
            log(f"    sweep {sweep:>6}/{N_TOTAL} [{phase}] "
                f"step={step_size:.3f} ({elapsed/60:.0f}min, ETA {eta/60:.0f}min)")

    elapsed = time.time() - t0
    acc = n_acc / n_tot if n_tot > 0 else 0

    # Blocking analysis for error estimate
    meas = np.array(measurements)
    n_meas = len(meas)
    avg = float(np.mean(meas))

    # Split into halves for thermalisation check
    half = n_meas // 2
    avg_first = float(np.mean(meas[:half]))
    avg_second = float(np.mean(meas[half:]))

    # Jackknife error
    n_blocks = 20
    block_size = n_meas // n_blocks
    block_avgs = [float(np.mean(meas[i*block_size:(i+1)*block_size]))
                  for i in range(n_blocks)]
    jackknife_err = float(np.sqrt((n_blocks - 1) * np.var(block_avgs)))

    return {
        'theta': theta,
        'avg_plaq': avg,
        'std_plaq': float(np.std(meas)),
        'jackknife_err': jackknife_err,
        'avg_first_half': avg_first,
        'avg_second_half': avg_second,
        'thermalised': abs(avg_first - avg_second) < 3 * jackknife_err,
        'acceptance': acc,
        'step_size': float(step_size),
        'n_measurements': n_meas,
        'elapsed': elapsed,
    }


def main():
    log("=" * 65)
    log("FCC N=12 DEEP THERMALISATION")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    # ── Build FCC N=12 ──
    log("\nBuilding FCC N=12...")
    t0 = time.time()
    lat_fcc = build_gauge_lattice('FCC', 12)
    log(f"  {lat_fcc['N_nodes']} nodes, {lat_fcc['N_links']} links, "
        f"{lat_fcc['N_plaq']} plaquettes ({time.time()-t0:.1f}s)")

    # ── FCC at 5 beta values ──
    betas_fcc = [10, 11, 12, 13, 14]
    fcc_results = []

    for beta in betas_fcc:
        log(f"\n  FCC N=12, beta={beta}")
        r = run_deep_mc(lat_fcc, beta)

        g2 = 2 * (1 - r['avg_plaq'])
        alpha = g2 / (4 * np.pi) if g2 > 0 else 0
        inv_alpha = 1 / alpha if alpha > 0 else float('inf')

        log(f"    <plaq> = {r['avg_plaq']:.8f} +/- {r['jackknife_err']:.8f}")
        log(f"    1st half: {r['avg_first_half']:.8f}, 2nd half: {r['avg_second_half']:.8f}")
        log(f"    Thermalised: {r['thermalised']}")
        log(f"    g^2 = {g2:.8f}")
        log(f"    1/alpha = {inv_alpha:.4f}")
        log(f"    Acceptance: {r['acceptance']:.1%}")
        log(f"    Time: {r['elapsed']/60:.1f} min")

        entry = {
            'beta': beta, 'avg_plaq': r['avg_plaq'],
            'jackknife_err': r['jackknife_err'],
            'avg_first_half': r['avg_first_half'],
            'avg_second_half': r['avg_second_half'],
            'thermalised': r['thermalised'],
            'g_sq': float(g2), 'alpha': float(alpha),
            'one_over_alpha': float(inv_alpha),
            'acceptance': r['acceptance'],
            'n_measurements': r['n_measurements'],
        }

        # At beta=12: also measure charged mass
        if beta == 12:
            log(f"    Computing charged scalar mass at beta=12...")
            nn = lat_fcc['N_nodes']; nbs = lat_fcc['neighbours']
            lidx = lat_fcc['link_idx']; ll = lat_fcc['link_list']

            # Plain Laplacian
            L_plain = lil_matrix((nn, nn), dtype=np.float64)
            for i in range(nn):
                L_plain[i, i] = -len(nbs[i])
                for j in nbs[i]: L_plain[i, j] = 1.0
            L_plain = csr_matrix(L_plain)
            ev_plain = eigsh(-L_plain.astype(float), k=10, which='SM',
                             return_eigenvectors=False)
            ev_plain = np.sort(ev_plain)
            m_unch = float(np.sqrt(max(ev_plain[ev_plain > 0.01].min(), 0)))

            # Covariant Laplacian
            L_cov = lil_matrix((nn, nn), dtype=np.float64)
            for i in range(nn):
                L_cov[i, i] = -len(nbs[i])
                for j in nbs[i]:
                    li = lidx.get((i, j))
                    if li is None: continue
                    sign = 1.0 if i < j else -1.0
                    phase = sign * r['theta'][li]
                    L_cov[i, j] = np.cos(phase)
            L_cov = csr_matrix(L_cov)
            ev_cov = eigsh(-L_cov.astype(float), k=10, which='SM',
                           return_eigenvectors=False)
            ev_cov = np.sort(ev_cov)
            m_ch = float(np.sqrt(max(ev_cov[ev_cov > 0.01].min(), 0)))

            log(f"    m_uncharged = {m_unch:.6f}")
            log(f"    m_charged = {m_ch:.6f}")
            log(f"    mass_shift = {m_ch - m_unch:.6f} ({(m_ch-m_unch)/m_unch*100:.1f}%)")

            entry['m_uncharged'] = m_unch
            entry['m_charged'] = m_ch
            entry['mass_shift'] = m_ch - m_unch

        # Don't save theta (too large)
        fcc_results.append(entry)

    # ── Cubic N=14 at beta=12 ──
    log(f"\n{'='*65}")
    log("Cubic N=14, beta=12")
    log(f"{'='*65}")

    lat_cub = build_gauge_lattice('Cubic', 14)
    log(f"  {lat_cub['N_nodes']} nodes, {lat_cub['N_links']} links, "
        f"{lat_cub['N_plaq']} plaquettes")

    if lat_cub['N_plaq'] > 0:
        r_cub = run_deep_mc(lat_cub, 12)
        g2_c = 2 * (1 - r_cub['avg_plaq'])
        alpha_c = g2_c / (4 * np.pi) if g2_c > 0 else 0
        inv_alpha_c = 1 / alpha_c if alpha_c > 0 else float('inf')

        log(f"    <plaq> = {r_cub['avg_plaq']:.8f} +/- {r_cub['jackknife_err']:.8f}")
        log(f"    1/alpha = {inv_alpha_c:.4f}")
        log(f"    Thermalised: {r_cub['thermalised']}")

        cubic_result = {
            'beta': 12, 'avg_plaq': r_cub['avg_plaq'],
            'jackknife_err': r_cub['jackknife_err'],
            'thermalised': r_cub['thermalised'],
            'g_sq': float(g2_c), 'one_over_alpha': float(inv_alpha_c),
            'acceptance': r_cub['acceptance'],
        }
    else:
        cubic_result = {'status': 'no_plaquettes'}

    # ── Summary ──
    log(f"\n{'='*65}")
    log("SUMMARY: FCC N=12")
    log(f"{'='*65}")
    log(f"  {'beta':>5} {'<plaq>':>12} {'err':>10} {'1/alpha':>10} {'therm':>6}")
    log(f"  {'-'*45}")
    for r in fcc_results:
        log(f"  {r['beta']:>5} {r['avg_plaq']:>12.8f} {r['jackknife_err']:>10.8f} "
            f"{r['one_over_alpha']:>10.4f} {'OK' if r['thermalised'] else 'NO':>6}")

    log(f"\n  Cubic N=14 at beta=12: 1/alpha = "
        f"{cubic_result.get('one_over_alpha', 'N/A')}")

    # Extrapolation
    log(f"\n  Does 1/alpha approach 137?")
    if len(fcc_results) >= 2:
        betas_arr = np.array([r['beta'] for r in fcc_results])
        ia_arr = np.array([r['one_over_alpha'] for r in fcc_results])
        valid = ia_arr < 1e5
        if np.sum(valid) >= 2:
            from numpy.polynomial.polynomial import polyfit
            # Fit 1/alpha = A + B*beta
            c = polyfit(betas_arr[valid], ia_arr[valid], 1)
            beta_for_137 = (137 - c[0]) / c[1] if c[1] != 0 else float('inf')
            log(f"  Linear fit: 1/alpha = {c[0]:.2f} + {c[1]:.2f} * beta")
            log(f"  Extrapolated beta for 1/alpha=137: {beta_for_137:.1f}")

    # Save
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'fcc_n12_deep_alpha',
                     'n_total': N_TOTAL, 'n_therm': N_THERM, 'n_meas': N_MEAS},
        'FCC_N12': fcc_results,
        'Cubic_N14_beta12': cubic_result,
    }
    with open('results/finite_size_alpha_n12.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/finite_size_alpha_n12.json")


if __name__ == '__main__':
    main()
