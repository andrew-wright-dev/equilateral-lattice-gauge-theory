#!/usr/bin/env python3
"""
U(1) LATTICE QED ON FCC — Triangular plaquette gauge theory with charged matter.
Tests whether gauge symmetry stabilises charged excitations on equilateral lattice.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, time, os
from datetime import datetime

DT = 0.001
N_STEPS = 100000
MEASURE_INTERVAL = 1000

def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════
# LATTICE AND LINK STRUCTURE
# ═══════════════════════════════════════════════════════════════════════════

def build_gauge_lattice(lattice_type, N):
    """Build lattice with link variables and triangular/square plaquettes."""
    if lattice_type == 'FCC':
        a = 1.0; basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
        ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
        o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
        pos = np.vstack([o + b for b in basis])
        nn_dist = a / np.sqrt(2); max_coord = 12
        box = N * a
    elif lattice_type == 'Cubic':
        pos = np.array([[float(x),float(y),float(z)]
                        for x in range(N) for y in range(N) for z in range(N)])
        nn_dist = 1.0; max_coord = 6; box = float(N)
    else:
        raise ValueError(f"Unknown lattice type: {lattice_type}")

    N_nodes = len(pos)
    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)

    # Build neighbour lists and link index
    neighbours = []
    link_list = []  # ordered pairs (i,j) with i<j
    link_idx = {}   # (i,j) -> index (works for both orderings)

    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:max_coord]
        neighbours.append(nbs)

    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx

    N_links = len(link_list)

    # Build plaquettes (triangles for FCC, squares for Cubic)
    nb_sets = [set(nb) for nb in neighbours]

    if lattice_type == 'FCC':
        # Triangular plaquettes: find all (i,j,k) where all pairs are neighbours
        plaquettes = []
        plaq_set = set()
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j <= i: continue
                common = nb_sets[i] & nb_sets[j]
                for k in common:
                    if k <= j: continue
                    tri = (i, j, k)
                    if tri not in plaq_set:
                        plaq_set.add(tri)
                        plaquettes.append(tri)
        plaq_type = 'triangle'
    else:
        # Square plaquettes for cubic: 3 orientations
        plaquettes = []
        plaq_set = set()
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j <= i: continue
                for k in neighbours[j]:
                    if k == i or k in nb_sets[i]: continue
                    for l in neighbours[k]:
                        if l == i and l != j:
                            sq = tuple(sorted([i, j, k, l]))
                            if sq not in plaq_set:
                                plaq_set.add(sq)
                                plaquettes.append((i, j, k, l))
        plaq_type = 'square'

    # Pre-compute plaquette link info for fast action computation
    # For each plaquette, store (link_indices, signs) for the loop
    plaq_links = []
    for plaq in plaquettes:
        if plaq_type == 'triangle':
            i, j, k = plaq
            links = []
            for a_node, b_node in [(i,j), (j,k), (k,i)]:
                li = link_idx.get((a_node, b_node))
                if li is None: continue
                # Sign: +1 if stored as (a,b), -1 if stored as (b,a)
                sign = 1.0 if link_list[li] == (a_node, b_node) else -1.0
                links.append((li, sign))
            if len(links) == 3:
                plaq_links.append(links)
        else:  # square
            i, j, k, l = plaq
            links = []
            for a_node, b_node in [(i,j), (j,k), (k,l), (l,i)]:
                li = link_idx.get((a_node, b_node))
                if li is None: break
                sign = 1.0 if link_list[li] == (a_node, b_node) else -1.0
                links.append((li, sign))
            if len(links) == 4:
                plaq_links.append(links)

    # For each link, which plaquettes contain it (for gauge force)
    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': neighbours, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaquettes': plaquettes, 'plaq_links': plaq_links,
        'plaq_type': plaq_type, 'N_plaq': len(plaq_links),
        'link_plaquettes': link_plaquettes,
        'lattice_type': lattice_type,
    }


# ═══════════════════════════════════════════════════════════════════════════
# QED SIMULATION
# ═══════════════════════════════════════════════════════════════════════════

def run_qed(lat, params):
    """Run U(1) lattice QED with charged and neutral excitations."""
    m_bare_sq = params['m_bare_sq']
    lam = params['lam']
    mu = params['mu']
    kappa = params['kappa']
    beta_gauge = params['beta_gauge']

    N = lat['N_nodes']; Nl = lat['N_links']
    pos = lat['pos']; box = lat['box']
    neighbours = lat['neighbours']
    link_list = lat['link_list']
    link_idx = lat['link_idx']
    plaq_links = lat['plaq_links']
    link_plaquettes = lat['link_plaquettes']

    # Initialise fields
    rng = np.random.RandomState(42)
    theta = rng.uniform(-0.3, 0.3, Nl)       # gauge link phases (thermalised, not frozen)
    E_field = rng.normal(0, 0.1, Nl)          # conjugate electric field (small fluctuations)
    phi_re = np.zeros(N)          # matter field real part
    phi_im = np.zeros(N)          # matter field imaginary part
    pi_re = np.zeros(N)           # matter conjugate momentum real
    pi_im = np.zeros(N)           # matter conjugate momentum imag

    # Create CHARGED excitation at node near (box/4, box/2, box/2)
    centre = np.array([box/4, box/2, box/2])
    dx = pos - centre; dx -= box * np.round(dx / box)
    r = np.sqrt(np.sum(dx**2, axis=1))
    charged_node = int(np.argmin(r))
    phi_re[charged_node] = 0.5

    # Create NEUTRAL excitation at node near (3*box/4, box/2, box/2)
    neutral_centre = np.array([3*box/4, box/2, box/2])
    dx2 = pos - neutral_centre; dx2 -= box * np.round(dx2 / box)
    r2 = np.sqrt(np.sum(dx2**2, axis=1))
    neutral_node = int(np.argmin(r2))
    # Neutral = dipole: +0.5 at node A, -0.5 at adjacent node B
    neutral_nb = neighbours[neutral_node][0] if neighbours[neutral_node] else neutral_node + 1
    phi_re[neutral_node] = 0.5
    phi_re[neutral_nb] = -0.5

    log(f"  Charged excitation at node {charged_node}, pos={pos[charged_node]}")
    log(f"  Neutral excitation at nodes {neutral_node},{neutral_nb}")

    # Measurement storage
    measurements = []
    t0 = time.time()

    for step in range(N_STEPS):
        # ── Leapfrog: half-step momenta ──

        # Matter force: -dH/dphi*
        # = -m^2 phi - 2 lambda |phi|^2 phi - 3 mu |phi|^4 phi + kappa sum_j U_ij phi_j
        phi_sq = phi_re**2 + phi_im**2
        phi_sq2 = phi_sq * phi_sq  # |phi|^4

        force_re = -m_bare_sq * phi_re - 2 * lam * phi_sq * phi_re - 3 * mu * phi_sq2 * phi_re
        force_im = -m_bare_sq * phi_im - 2 * lam * phi_sq * phi_im - 3 * mu * phi_sq2 * phi_im

        # Gauge-covariant hopping: kappa * sum_j [cos(theta_ij)*phi_j_re - sin(theta_ij)*phi_j_im]
        for i in range(N):
            hop_re = 0.0; hop_im = 0.0
            for j in neighbours[i]:
                li = link_idx.get((i, j))
                if li is None: continue
                # Direction: if stored as (i,j), use +theta; if (j,i), use -theta
                if link_list[li] == (min(i,j), max(i,j)):
                    sign = 1.0 if i < j else -1.0
                else:
                    sign = 1.0
                th = sign * theta[li]
                cos_th = np.cos(th); sin_th = np.sin(th)
                hop_re += cos_th * phi_re[j] - sin_th * phi_im[j]
                hop_im += sin_th * phi_re[j] + cos_th * phi_im[j]
            force_re[i] += kappa * hop_re
            force_im[i] += kappa * hop_im

        pi_re += 0.5 * DT * force_re
        pi_im += 0.5 * DT * force_im

        # Gauge force on E: from plaquettes + matter current
        gauge_force = np.zeros(Nl)

        # Plaquette force: beta * sum over plaquettes containing this link
        for li in range(Nl):
            for pi_idx, sign in link_plaquettes[li]:
                # Compute flux through plaquette
                flux = 0.0
                for lj, sj in plaq_links[pi_idx]:
                    flux += sj * theta[lj]
                gauge_force[li] += beta_gauge * sign * np.sin(flux)

        # Matter current: J_ij = kappa * Im(phi_i* U_ij phi_j)
        for li in range(Nl):
            i_node, j_node = link_list[li]
            cos_th = np.cos(theta[li]); sin_th = np.sin(theta[li])
            # phi_i* U_ij phi_j = (phi_re_i - i*phi_im_i)(cos+i*sin)(phi_re_j + i*phi_im_j)
            uij_phi_re = cos_th * phi_re[j_node] - sin_th * phi_im[j_node]
            uij_phi_im = sin_th * phi_re[j_node] + cos_th * phi_im[j_node]
            current = kappa * (phi_re[i_node] * uij_phi_im - phi_im[i_node] * uij_phi_re)
            gauge_force[li] -= current

        E_field += 0.5 * DT * gauge_force

        # ── Full step positions ──
        phi_re += DT * pi_re
        phi_im += DT * pi_im
        theta += DT * E_field
        # Wrap theta to [-pi, pi]
        theta = (theta + np.pi) % (2 * np.pi) - np.pi

        # ── Second half-step momenta ──
        phi_sq = phi_re**2 + phi_im**2
        phi_sq2 = phi_sq * phi_sq
        force_re = -m_bare_sq * phi_re - 2 * lam * phi_sq * phi_re - 3 * mu * phi_sq2 * phi_re
        force_im = -m_bare_sq * phi_im - 2 * lam * phi_sq * phi_im - 3 * mu * phi_sq2 * phi_im

        for i in range(N):
            hop_re = 0.0; hop_im = 0.0
            for j in neighbours[i]:
                li = link_idx.get((i, j))
                if li is None: continue
                sign = 1.0 if i < j else -1.0
                th = sign * theta[li]
                cos_th = np.cos(th); sin_th = np.sin(th)
                hop_re += cos_th * phi_re[j] - sin_th * phi_im[j]
                hop_im += sin_th * phi_re[j] + cos_th * phi_im[j]
            force_re[i] += kappa * hop_re
            force_im[i] += kappa * hop_im

        pi_re += 0.5 * DT * force_re
        pi_im += 0.5 * DT * force_im

        gauge_force2 = np.zeros(Nl)
        for li in range(Nl):
            for pi_idx, sign in link_plaquettes[li]:
                flux = sum(sj * theta[lj] for lj, sj in plaq_links[pi_idx])
                gauge_force2[li] += beta_gauge * sign * np.sin(flux)
            i_node, j_node = link_list[li]
            cos_th = np.cos(theta[li]); sin_th = np.sin(theta[li])
            uij_phi_re = cos_th * phi_re[j_node] - sin_th * phi_im[j_node]
            uij_phi_im = sin_th * phi_re[j_node] + cos_th * phi_im[j_node]
            current = kappa * (phi_re[i_node] * uij_phi_im - phi_im[i_node] * uij_phi_re)
            gauge_force2[li] -= current

        E_field += 0.5 * DT * gauge_force2

        # ── Measurements ──
        if step % MEASURE_INTERVAL == 0:
            charge_density = phi_re**2 + phi_im**2
            total_charge = float(np.sum(charge_density))

            # Charged excitation locality
            dx_c = pos - pos[charged_node]
            dx_c -= box * np.round(dx_c / box)
            r_c = np.sqrt(np.sum(dx_c**2, axis=1))
            within_3_charged = r_c < 3.0
            charge_at_origin = float(np.sum(charge_density[within_3_charged]))
            frac_charged = charge_at_origin / total_charge if total_charge > 1e-30 else 0

            # Neutral excitation locality
            dx_n = pos - pos[neutral_node]
            dx_n -= box * np.round(dx_n / box)
            r_n = np.sqrt(np.sum(dx_n**2, axis=1))
            within_3_neutral = r_n < 3.0
            energy_at_neutral = float(np.sum(charge_density[within_3_neutral]))
            frac_neutral = energy_at_neutral / total_charge if total_charge > 1e-30 else 0

            # Electric field energy
            E_electric = float(0.5 * np.sum(E_field**2))

            # Average plaquette
            plaq_sum = 0.0
            for pl in plaq_links:
                flux = sum(s * theta[l] for l, s in pl)
                plaq_sum += np.cos(flux)
            avg_plaq = plaq_sum / len(plaq_links) if plaq_links else 0

            measurements.append({
                'step': step,
                'total_charge': total_charge,
                'frac_charged_local': float(frac_charged),
                'frac_neutral_local': float(frac_neutral),
                'E_electric': E_electric,
                'avg_plaquette': float(avg_plaq),
                'phi_charged': float(np.sqrt(charge_density[charged_node])),
                'phi_neutral': float(np.sqrt(charge_density[neutral_node])),
            })

            if step % 10000 == 0:
                elapsed = time.time() - t0
                eta = elapsed / max(step, 1) * (N_STEPS - step)
                log(f"    step={step:>6}: Q_total={total_charge:.4f}, "
                    f"charged_local={frac_charged:.3f}, neutral_local={frac_neutral:.3f}, "
                    f"<plaq>={avg_plaq:.4f}, E_em={E_electric:.4f} "
                    f"({elapsed:.0f}s, ETA {eta:.0f}s)")

            # Stability check
            if step > 0 and (np.isnan(total_charge) or total_charge > 1e6):
                log(f"    UNSTABLE at step {step}")
                return {'status': 'unstable', 'measurements': measurements}

    elapsed = time.time() - t0
    return {
        'status': 'ok',
        'measurements': measurements,
        'elapsed': elapsed,
        'charged_node': charged_node,
        'neutral_node': neutral_node,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log("=" * 65)
    log("U(1) LATTICE QED ON FCC")
    log("=" * 65)
    os.makedirs('results', exist_ok=True)

    params = {
        'm_bare_sq': 0.1,
        'lam': -8.005,
        'mu': 0.0582,  # 10x stronger stabiliser
        'kappa': 1.0,
        'beta_gauge': 5.0,
    }
    log(f"Parameters: m^2={params['m_bare_sq']}, lam={params['lam']}, "
        f"mu={params['mu']}, kappa={params['kappa']}, beta_gauge={params['beta_gauge']}")
    log(f"dt={DT}, steps={N_STEPS}")

    results_all = {}

    # ── FCC ──
    log(f"\n{'='*65}")
    log("FCC N=8 (triangular plaquettes)")
    log(f"{'='*65}")

    t0 = time.time()
    lat_fcc = build_gauge_lattice('FCC', 8)
    log(f"  Nodes: {lat_fcc['N_nodes']}, Links: {lat_fcc['N_links']}, "
        f"Plaquettes: {lat_fcc['N_plaq']} ({lat_fcc['plaq_type']})")
    log(f"  Build time: {time.time()-t0:.1f}s")

    log(f"  Running QED simulation...")
    result_fcc = run_qed(lat_fcc, params)

    if result_fcc['status'] == 'ok':
        m = result_fcc['measurements']
        m0 = m[0]; mf = m[-1]
        log(f"\n  RESULTS (FCC):")
        log(f"    Total charge: {m0['total_charge']:.4f} -> {mf['total_charge']:.4f} "
            f"(conservation: {mf['total_charge']/max(m0['total_charge'],1e-10):.4f})")
        log(f"    Charged local: {m0['frac_charged_local']:.3f} -> {mf['frac_charged_local']:.3f}")
        log(f"    Neutral local: {m0['frac_neutral_local']:.3f} -> {mf['frac_neutral_local']:.3f}")
        log(f"    Avg plaquette: {m0['avg_plaquette']:.4f} -> {mf['avg_plaquette']:.4f}")
        log(f"    E_electric: {m0['E_electric']:.4f} -> {mf['E_electric']:.4f}")

        charged_survived = mf['frac_charged_local'] > 0.15
        neutral_dispersed = mf['frac_neutral_local'] < 0.15
        log(f"\n    Charged excitation: {'LOCALISED' if charged_survived else 'DISPERSED'}")
        log(f"    Neutral excitation: {'DISPERSED' if neutral_dispersed else 'LOCALISED'}")

        if charged_survived and neutral_dispersed:
            log(f"    *** GAUGE SYMMETRY STABILISES CHARGED PARTICLES ON FCC ***")

        results_all['FCC'] = {
            'lattice': lat_fcc['lattice_type'],
            'nodes': lat_fcc['N_nodes'], 'links': lat_fcc['N_links'],
            'plaquettes': lat_fcc['N_plaq'], 'plaq_type': lat_fcc['plaq_type'],
            'status': result_fcc['status'],
            'initial': m0, 'final': mf,
            'charged_survived': charged_survived,
            'neutral_dispersed': neutral_dispersed,
            'elapsed': result_fcc['elapsed'],
            'measurements': m[::10],  # every 10th measurement
        }

    # ── Cubic ──
    log(f"\n{'='*65}")
    log("Cubic N=10 (square plaquettes)")
    log(f"{'='*65}")

    t0 = time.time()
    lat_cub = build_gauge_lattice('Cubic', 10)
    log(f"  Nodes: {lat_cub['N_nodes']}, Links: {lat_cub['N_links']}, "
        f"Plaquettes: {lat_cub['N_plaq']} ({lat_cub['plaq_type']})")
    log(f"  Build time: {time.time()-t0:.1f}s")

    log(f"  Running QED simulation...")
    result_cub = run_qed(lat_cub, params)

    if result_cub['status'] == 'ok':
        m = result_cub['measurements']
        m0 = m[0]; mf = m[-1]
        log(f"\n  RESULTS (Cubic):")
        log(f"    Total charge: {m0['total_charge']:.4f} -> {mf['total_charge']:.4f}")
        log(f"    Charged local: {m0['frac_charged_local']:.3f} -> {mf['frac_charged_local']:.3f}")
        log(f"    Neutral local: {m0['frac_neutral_local']:.3f} -> {mf['frac_neutral_local']:.3f}")
        log(f"    Avg plaquette: {m0['avg_plaquette']:.4f} -> {mf['avg_plaquette']:.4f}")

        charged_survived = mf['frac_charged_local'] > 0.15
        neutral_dispersed = mf['frac_neutral_local'] < 0.15
        log(f"\n    Charged excitation: {'LOCALISED' if charged_survived else 'DISPERSED'}")
        log(f"    Neutral excitation: {'DISPERSED' if neutral_dispersed else 'LOCALISED'}")

        results_all['Cubic'] = {
            'lattice': lat_cub['lattice_type'],
            'nodes': lat_cub['N_nodes'], 'links': lat_cub['N_links'],
            'plaquettes': lat_cub['N_plaq'], 'plaq_type': lat_cub['plaq_type'],
            'status': result_cub['status'],
            'initial': m0, 'final': mf,
            'charged_survived': charged_survived,
            'neutral_dispersed': neutral_dispersed,
            'elapsed': result_cub['elapsed'],
            'measurements': m[::10],
        }

    # ── Comparison ──
    log(f"\n{'='*65}")
    log("FCC vs CUBIC COMPARISON")
    log(f"{'='*65}")
    log(f"  {'':>20} {'FCC':>12} {'Cubic':>12}")
    log(f"  {'Plaquette type':>20} {'triangle':>12} {'square':>12}")
    if 'FCC' in results_all and 'Cubic' in results_all:
        rf = results_all['FCC']['final']
        rc = results_all['Cubic']['final']
        log(f"  {'Charge conserv.':>20} "
            f"{results_all['FCC']['final']['total_charge']/max(results_all['FCC']['initial']['total_charge'],1e-10):>12.4f} "
            f"{results_all['Cubic']['final']['total_charge']/max(results_all['Cubic']['initial']['total_charge'],1e-10):>12.4f}")
        log(f"  {'Charged local':>20} {rf['frac_charged_local']:>12.3f} {rc['frac_charged_local']:>12.3f}")
        log(f"  {'Neutral local':>20} {rf['frac_neutral_local']:>12.3f} {rc['frac_neutral_local']:>12.3f}")
        log(f"  {'Avg plaquette':>20} {rf['avg_plaquette']:>12.4f} {rc['avg_plaquette']:>12.4f}")
        log(f"  {'Charged survived':>20} {str(results_all['FCC']['charged_survived']):>12} "
            f"{str(results_all['Cubic']['charged_survived']):>12}")

    # ── Save ──
    output = {
        'metadata': {'date': datetime.now().isoformat(),
                     'test_type': 'lattice_qed',
                     'params': params, 'dt': DT, 'n_steps': N_STEPS},
        'results': results_all,
    }
    with open('results/lattice_qed_fcc.json', 'w') as f:
        json.dump(output, f, indent=2)
    log("\nSaved to results/lattice_qed_fcc.json")


if __name__ == '__main__':
    main()
