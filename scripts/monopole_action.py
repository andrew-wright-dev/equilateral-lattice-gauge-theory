#!/usr/bin/env python3
"""
Monopole Action Measurement on FCC and Cubic
==============================================
Measure magnetic monopole density and action to predict electron mass.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json, math, time, os
from datetime import datetime

RESULTS_DIR = os.path.join("lattice_project", "results")
OUT_PATH = os.path.join(RESULTS_DIR, "monopole_action.json")

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def save(data):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    def cl(o):
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, float): return None if (math.isnan(o) or math.isinf(o)) else o
        if isinstance(o, dict): return {k: cl(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [cl(v) for v in o]
        if isinstance(o, (np.floating,)): v=float(o); return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(OUT_PATH, 'w') as f:
        json.dump(cl(data), f, indent=2)


# ── Lattice builders ─────────────────────────────────────────────────

def build_fcc(N):
    a=1.0; basis=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])*a
    ix,iy,iz=np.mgrid[0:N,0:N,0:N]
    o=np.column_stack([ix.ravel(),iy.ravel(),iz.ravel()]).astype(float)*a
    pos=np.vstack([o+b for b in basis]); Nn=len(pos); box=N*a
    tree=cKDTree(pos,boxsize=box); nd=a/np.sqrt(2)
    anb=tree.query_ball_point(pos,nd*1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:12] for i in range(Nn)]
    return pos, nbs, Nn

def build_cubic(N):
    pos=np.array([[float(x),float(y),float(z)] for x in range(N) for y in range(N) for z in range(N)])
    Nn=len(pos); box=float(N)
    tree=cKDTree(pos,boxsize=box); anb=tree.query_ball_point(pos,1.05)
    nbs=[sorted(j for j in anb[i] if j!=i)[:6] for i in range(Nn)]
    return pos, nbs, Nn


def enumerate_links(nbs, Nn):
    edges=[]; idx={}
    for i in range(Nn):
        for j in nbs[i]:
            if j>i:
                idx[(i,j)]=len(edges); edges.append((i,j))
    return edges, idx


def find_triangles(nbs, Nn):
    nb_sets=[frozenset(nbs[i]) for i in range(Nn)]
    tris=[]
    for i in range(Nn):
        for j in nbs[i]:
            if j>i:
                for k in nb_sets[i]&nb_sets[j]:
                    if k>j: tris.append((i,j,k))
    return tris


def find_squares(nbs, Nn):
    nb_sets=[frozenset(nbs[i]) for i in range(Nn)]
    seen=set(); sqs=[]
    for i in range(Nn):
        for j in nbs[i]:
            if j==i: continue
            for k in nbs[j]:
                if k==i or k in nb_sets[i]: continue
                for l in nb_sets[k]&nb_sets[i]:
                    if l==j: continue
                    c=tuple(sorted([i,j,k,l]))
                    if c not in seen:
                        seen.add(c); sqs.append((i,j,k,l))
    return sqs


# ── Build plaquette-to-link mapping with orientations ────────────────

def build_plaq_data(edges, edge_idx, plaquettes, plaq_type):
    """For each plaquette, store list of (edge_index, sign)."""
    plaq_edges = []
    for plaq in plaquettes:
        if plaq_type == 'triangle':
            i,j,k = plaq
            plaq_edges.append([
                (edge_idx[(i,j)], +1),
                (edge_idx[(j,k)], +1),
                (edge_idx[(i,k)], -1),
            ])
        else:
            i,j,k,l = plaq
            el = []
            for a,b in [(i,j),(j,k),(k,l),(l,i)]:
                if a<b and (a,b) in edge_idx:
                    el.append((edge_idx[(a,b)], +1))
                elif b<a and (b,a) in edge_idx:
                    el.append((edge_idx[(b,a)], -1))
            plaq_edges.append(el)
    return plaq_edges


def build_link_to_plaqs(plaq_edges, N_links):
    """For each link, list of (plaq_index, list of (edge_idx, sign) for that plaq)."""
    l2p = [[] for _ in range(N_links)]
    for pi, edges_in_plaq in enumerate(plaq_edges):
        for eidx, _ in edges_in_plaq:
            l2p[eidx].append((pi, edges_in_plaq))
    return l2p


# ── Gauge MC ─────────────────────────────────────────────────────────

def plaq_angle(theta, plaq_edge_list):
    """Compute the plaquette angle sum_links sign*theta."""
    return sum(s * theta[e] for e, s in plaq_edge_list)


def mc_sweep(theta, link_to_plaqs, plaq_edges, beta, delta, rng, N_links):
    """One Metropolis sweep."""
    acc = 0
    for lid in range(N_links):
        old = theta[lid]
        new = old + delta * rng.uniform(-1, 1)
        new = (new + np.pi) % (2*np.pi) - np.pi

        dS = 0.0
        for pi, edge_list in link_to_plaqs[lid]:
            old_angle = sum(s * (old if e == lid else theta[e]) for e, s in edge_list)
            new_angle = sum(s * (new if e == lid else theta[e]) for e, s in edge_list)
            dS += -beta * (np.cos(new_angle) - np.cos(old_angle))

        if dS < 0 or rng.random() < np.exp(-dS):
            theta[lid] = new
            acc += 1
    return acc / N_links


def measure_plaquette(theta, plaq_edges):
    """Average cos(plaquette angle)."""
    total = sum(np.cos(plaq_angle(theta, pe)) for pe in plaq_edges)
    return total / len(plaq_edges)


# ── Monopole detection ───────────────────────────────────────────────

def find_dual_cells_and_monopoles(theta, pos, nbs, Nn, edges, edge_idx,
                                   plaquettes, plaq_edges, plaq_type):
    """
    Detect magnetic monopoles on the dual lattice.

    For FCC (triangular plaquettes): the dual of the FCC is the truncated octahedron tiling.
    Each FCC node is surrounded by plaquettes forming a closed surface.
    The magnetic charge at each node = (1/2pi) sum of projected fluxes through
    all plaquettes touching that node.

    For cubic (square plaquettes): standard cubic dual.
    Each cube cell has 6 faces (plaquettes). The magnetic charge =
    (1/2pi) sum of oriented projected fluxes through the 6 faces.
    Dual sites are cube centres.
    """
    # For each node, find all plaquettes touching it and compute total projected flux
    # This is a simplification: we treat each node as a dual site and sum the
    # projected flux through all its surrounding plaquettes.

    nb_sets = [frozenset(nbs[i]) for i in range(Nn)]

    # Map: for each node, which plaquettes touch it?
    node_plaqs = [[] for _ in range(Nn)]
    for pi, plaq in enumerate(plaquettes):
        if plaq_type == 'triangle':
            for v in plaq:
                node_plaqs[v].append(pi)
        else:
            for v in plaq:
                node_plaqs[v].append(pi)

    charges = np.zeros(Nn)
    for i in range(Nn):
        flux_sum = 0.0
        for pi in node_plaqs[i]:
            raw_flux = plaq_angle(theta, plaq_edges[pi])
            # Project to [-pi, pi]
            projected = raw_flux - 2*np.pi * np.round(raw_flux / (2*np.pi))
            flux_sum += projected
        charges[i] = flux_sum / (2*np.pi)

    # Round to nearest integer
    int_charges = np.round(charges).astype(int)
    n_mono = np.sum(int_charges > 0)
    n_anti = np.sum(int_charges < 0)
    total_charge = np.sum(int_charges)
    density = (n_mono + n_anti) / Nn

    return {
        'n_monopoles': int(n_mono),
        'n_antimonopoles': int(n_anti),
        'total_charge': int(total_charge),
        'density': float(density),
        'max_abs_charge': int(np.max(np.abs(int_charges))),
        'frac_nonzero': float(np.mean(int_charges != 0)),
        'raw_charge_std': float(np.std(charges)),
    }


# ── Main measurement routine ─────────────────────────────────────────

def run_measurement(lat_name, builder, N_lat, plaq_type, beta, n_therm, n_meas, save_every):
    """Run gauge MC, measure monopoles, extract monopole action."""
    log(f"\n{'='*70}")
    log(f"{lat_name} N={N_lat}, beta={beta:.4f}")
    log(f"{'='*70}")

    pos, nbs, Nn = builder(N_lat)
    coord = int(np.mean([len(nbs[i]) for i in range(Nn)]))
    log(f"  Nodes={Nn}, coord={coord}")

    edges, edge_idx = enumerate_links(nbs, Nn)
    N_links = len(edges)
    log(f"  Links={N_links}")

    if plaq_type == 'triangle':
        plaquettes = find_triangles(nbs, Nn)
    else:
        plaquettes = find_squares(nbs, Nn)
    N_plaq = len(plaquettes)
    log(f"  Plaquettes={N_plaq} ({plaq_type})")

    plaq_edges_data = build_plaq_data(edges, edge_idx, plaquettes, plaq_type)
    link_to_plaqs = build_link_to_plaqs(plaq_edges_data, N_links)

    # ── MC thermalisation ─────────────────────────────────────────
    rng = np.random.default_rng(42)
    theta = np.zeros(N_links)

    # Auto-tune delta
    delta = 0.5
    for _ in range(10):
        acc = mc_sweep(theta, link_to_plaqs, plaq_edges_data, beta, delta, rng, N_links)
        if acc > 0.55: delta *= 1.15
        elif acc < 0.45: delta *= 0.85
    log(f"  Tuned delta={delta:.4f}, acc={acc:.3f}")

    log(f"  Thermalising ({n_therm} sweeps)...")
    t0 = time.time()
    for sw in range(n_therm):
        acc = mc_sweep(theta, link_to_plaqs, plaq_edges_data, beta, delta, rng, N_links)
        if sw % 1000 == 0:
            plaq_val = measure_plaquette(theta, plaq_edges_data)
            log(f"    Sweep {sw}: acc={acc:.3f}, <plaq>={plaq_val:.6f}")
    log(f"  Thermalisation: {time.time()-t0:.1f}s")

    # ── Measurement sweeps ────────────────────────────────────────
    n_configs = n_meas // save_every
    log(f"  Measuring ({n_meas} sweeps, {n_configs} configs)...")

    configs_data = []
    monopole_counts = []
    plaq_values = []

    for sw in range(n_meas):
        acc = mc_sweep(theta, link_to_plaqs, plaq_edges_data, beta, delta, rng, N_links)

        if (sw + 1) % save_every == 0:
            # Measure plaquette
            plaq_val = measure_plaquette(theta, plaq_edges_data)
            plaq_values.append(plaq_val)

            # Detect monopoles
            mono_data = find_dual_cells_and_monopoles(
                theta, pos, nbs, Nn, edges, edge_idx,
                plaquettes, plaq_edges_data, plaq_type
            )
            monopole_counts.append(mono_data)

            ci = len(monopole_counts)
            if ci % 10 == 0:
                log(f"    Config {ci}/{n_configs}: <plaq>={plaq_val:.6f}, "
                    f"monopoles={mono_data['n_monopoles']}, "
                    f"anti={mono_data['n_antimonopoles']}, "
                    f"density={mono_data['density']:.6f}")

    # ── Analysis ──────────────────────────────────────────────────
    avg_plaq = float(np.mean(plaq_values))
    avg_density = float(np.mean([m['density'] for m in monopole_counts]))
    std_density = float(np.std([m['density'] for m in monopole_counts]))
    avg_nmono = float(np.mean([m['n_monopoles'] for m in monopole_counts]))
    avg_nanti = float(np.mean([m['n_antimonopoles'] for m in monopole_counts]))
    n_zero_configs = sum(1 for m in monopole_counts if m['density'] == 0)

    log(f"\n  RESULTS for {lat_name}:")
    log(f"    <plaquette>     = {avg_plaq:.6f}")
    log(f"    <monopole dens> = {avg_density:.6f} +/- {std_density:.6f}")
    log(f"    <N_monopoles>   = {avg_nmono:.2f}")
    log(f"    <N_antimonopoles>= {avg_nanti:.2f}")
    log(f"    Configs with 0 monopoles: {n_zero_configs}/{n_configs}")

    # Monopole action from density
    if avg_density > 0:
        S_mono = -np.log(avg_density)
        log(f"    S_monopole = -ln(density) = {S_mono:.4f}")
        log(f"    S / beta = {S_mono / beta:.4f}")
        log(f"    c = S/(beta) = {S_mono / beta:.6f}")
    else:
        S_mono = float('inf')
        log(f"    S_monopole = infinity (no monopoles observed)")
        log(f"    This means monopoles are COMPLETELY SUPPRESSED at this beta")

    # Method B: compare action of configs with vs without monopoles
    mono_plaqs = [plaq_values[i] for i in range(len(plaq_values))
                  if monopole_counts[i]['density'] > 0]
    free_plaqs = [plaq_values[i] for i in range(len(plaq_values))
                  if monopole_counts[i]['density'] == 0]

    if mono_plaqs and free_plaqs:
        dS_plaq = float(np.mean(mono_plaqs) - np.mean(free_plaqs))
        dS_total = dS_plaq * N_plaq * beta
        log(f"\n    Method B (action difference):")
        log(f"    <plaq> with monopoles:    {np.mean(mono_plaqs):.6f} ({len(mono_plaqs)} configs)")
        log(f"    <plaq> without monopoles: {np.mean(free_plaqs):.6f} ({len(free_plaqs)} configs)")
        log(f"    Delta <plaq>:             {dS_plaq:.6f}")
        log(f"    Delta S_total = dplaq * N_plaq * beta = {dS_total:.4f}")
    else:
        dS_total = None
        if not mono_plaqs:
            log(f"\n    Method B: No configs WITH monopoles -> cannot compare")
        else:
            log(f"\n    Method B: No configs WITHOUT monopoles -> cannot compare")

    return {
        'lattice': lat_name, 'N': N_lat, 'Nn': Nn, 'coord': coord,
        'N_links': N_links, 'N_plaq': N_plaq, 'beta': beta,
        'n_configs': n_configs,
        'avg_plaquette': avg_plaq,
        'avg_monopole_density': avg_density,
        'std_monopole_density': std_density,
        'avg_n_mono': avg_nmono, 'avg_n_anti': avg_nanti,
        'n_zero_configs': n_zero_configs,
        'S_monopole': float(S_mono) if not math.isinf(S_mono) else None,
        'c_coefficient': float(S_mono / beta) if not math.isinf(S_mono) else None,
        'dS_method_B': float(dS_total) if dS_total is not None else None,
        'monopole_densities': [m['density'] for m in monopole_counts],
    }


def main():
    results = {'metadata': {'date': datetime.now().isoformat()}}

    log("=" * 70)
    log("MONOPOLE ACTION MEASUREMENT")
    log("=" * 70)

    # ── STEP 1-3: FCC ────────────────────────────────────────────
    g2_fcc = 8*np.pi**2/861
    beta_fcc = 2/g2_fcc
    log(f"\nFCC: g^2 = {g2_fcc:.6f}, beta = {beta_fcc:.4f}")

    fcc_data = run_measurement('FCC', build_fcc, 8, 'triangle',
                                beta_fcc, 15000, 15000, 300)
    results['FCC'] = fcc_data
    save(results)

    # ── STEP 5: Cubic ────────────────────────────────────────────
    g2_cub = 8*np.pi**2/189
    beta_cub = 2/g2_cub
    log(f"\nCubic: g^2 = {g2_cub:.6f}, beta = {beta_cub:.4f}")

    cub_data = run_measurement('Cubic', build_cubic, 10, 'square',
                                beta_cub, 5000, 5000, 100)
    results['Cubic'] = cub_data
    save(results)

    # ── STEP 4: Electron mass prediction ─────────────────────────
    log(f"\n{'='*70}")
    log("STEP 4: ELECTRON MASS PREDICTION")
    log(f"{'='*70}")

    M_PLANCK = 1.221e19  # GeV
    m_electron_GeV = 0.000511  # GeV
    m_e_planck = m_electron_GeV / M_PLANCK

    log(f"  m_electron = {m_electron_GeV} GeV = {m_e_planck:.4e} M_Planck")

    for name, data in [('FCC', fcc_data), ('Cubic', cub_data)]:
        S = data['S_monopole']
        beta = data['beta']
        if S is not None and S < 100:
            # String tension: sigma ~ exp(-S)
            # Lightest mass: m ~ sigma^(1/2) ~ exp(-S/2)
            # With prefactor: m ~ beta^(-7/4) * (2pi^2) * exp(-S/2)  [3D compact U(1)]
            prefactor = beta**(-7.0/4.0) * 2 * np.pi**2
            m_predicted = prefactor * np.exp(-S / 2)

            log(f"\n  {name}:")
            log(f"    S_monopole = {S:.4f}")
            log(f"    beta = {beta:.4f}")
            log(f"    Prefactor beta^(-7/4)*2pi^2 = {prefactor:.6f}")
            log(f"    m_predicted = {m_predicted:.6e} (lattice units)")
            log(f"    m_electron (Planck units) = {m_e_planck:.6e}")
            if m_predicted > 0:
                log(f"    Ratio predicted/electron = {m_predicted/m_e_planck:.4e}")
                log(f"    ln(m_e/M_Pl) = {np.log(m_e_planck):.2f}")
                log(f"    -S/2 = {-S/2:.2f}")
        else:
            log(f"\n  {name}: S_monopole {'= inf' if S is None else f'= {S:.1f}'} -> mass prediction not meaningful")
            if S is None:
                log(f"    No monopoles detected: mass is INFINITE (confinement)")
            else:
                log(f"    S too large: mass is exponentially suppressed")

    # ── STEP 6: Geometric coefficient ────────────────────────────
    log(f"\n{'='*70}")
    log("STEP 6: GEOMETRIC COEFFICIENT c = S/beta")
    log(f"{'='*70}")

    candidates = [
        ("pi^2/4", np.pi**2/4),
        ("12/5", 12.0/5),
        ("4/sqrt(3)", 4/np.sqrt(3)),
        ("2*pi/e", 2*np.pi/np.e),
        ("ln(12)", np.log(12)),
        ("2*ln(2*pi)", 2*np.log(2*np.pi)),
        ("3*ln(2)", 3*np.log(2)),
        ("pi^2/P_action (P=8)", np.pi**2/8),
    ]

    for name, data in [('FCC', fcc_data), ('Cubic', cub_data)]:
        c = data['c_coefficient']
        if c is not None:
            log(f"\n  {name}: c = S/beta = {c:.6f}")
            log(f"  {'Candidate':<25s} {'Value':>10s} {'Ratio':>10s}")
            log(f"  {'-'*25} {'-'*10} {'-'*10}")
            for cname, cval in candidates:
                ratio = c / cval if cval > 0 else 0
                match = " <--" if abs(ratio - 1) < 0.05 else ""
                log(f"  {cname:<25s} {cval:>10.6f} {ratio:>10.4f}{match}")
        else:
            log(f"\n  {name}: No monopoles -> c undefined")

    # ── COMPARISON ────────────────────────────────────────────────
    log(f"\n{'='*70}")
    log("COMPARISON: FCC vs Cubic")
    log(f"{'='*70}")
    log("")
    log(f"  {'':>15s} {'FCC':>15s} {'Cubic':>15s}")
    log(f"  {'-'*15} {'-'*15} {'-'*15}")
    log(f"  {'beta':<15s} {beta_fcc:>15.4f} {beta_cub:>15.4f}")
    log(f"  {'<plaquette>':<15s} {fcc_data['avg_plaquette']:>15.6f} {cub_data['avg_plaquette']:>15.6f}")
    log(f"  {'monopole dens':<15s} {fcc_data['avg_monopole_density']:>15.6f} {cub_data['avg_monopole_density']:>15.6f}")

    s_fcc = fcc_data['S_monopole']
    s_cub = cub_data['S_monopole']
    log(f"  {'S_monopole':<15s} {(f'{s_fcc:.4f}' if s_fcc else 'inf'):>15s} {(f'{s_cub:.4f}' if s_cub else 'inf'):>15s}")

    c_fcc = fcc_data['c_coefficient']
    c_cub = cub_data['c_coefficient']
    log(f"  {'c = S/beta':<15s} {(f'{c_fcc:.6f}' if c_fcc else 'N/A'):>15s} {(f'{c_cub:.6f}' if c_cub else 'N/A'):>15s}")

    if s_fcc and s_cub:
        log(f"  {'S ratio':<15s} {s_fcc/s_cub:>15.4f} {'':>15s}")

    results['comparison'] = {
        'beta_fcc': beta_fcc, 'beta_cubic': beta_cub,
        'S_fcc': s_fcc, 'S_cubic': s_cub,
        'c_fcc': c_fcc, 'c_cubic': c_cub,
    }
    save(results)
    log(f"\nSaved to {OUT_PATH}")


if __name__ == '__main__':
    main()
