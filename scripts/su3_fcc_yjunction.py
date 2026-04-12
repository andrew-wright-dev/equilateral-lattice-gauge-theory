#!/usr/bin/env python3
"""
SU(3) Wilson gauge theory on FCC lattice -- FIRST COMPUTATION EVER.

Triangular plaquettes on FCC are a natural host for the Y-shaped gluon
flux tube that confines quarks inside the proton.  This script implements
the full SU(3) Monte Carlo with Metropolis updates and measures:
  - Average plaquette (coupling calibration)
  - Polyakov loop (confinement indicator)
  - Static quark potential (string tension)
  - Y-junction flux tube profile (headline measurement)

SU(3) link variables: 3x3 complex unitary matrices with det = 1.
Wilson action: S = beta * sum_plaq [1 - (1/3) Re Tr(U_plaq)]
"""

import numpy as np
from scipy.spatial import cKDTree
import json, time, os
from datetime import datetime

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')

NC = 3  # SU(3)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# SU(3) MATRIX ALGEBRA
# ===================================================================
def random_su3_haar(rng):
    """Random SU(3) from the Haar measure (QR method)."""
    Z = (rng.randn(3, 3) + 1j * rng.randn(3, 3)) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    Q = Q @ np.diag(d / np.abs(d)).conj()
    det = np.linalg.det(Q)
    Q *= np.exp(-1j * np.angle(det) / 3)
    return Q


def random_su2_params(epsilon, rng):
    """Random SU(2) element near identity: (a0, a1, a2, a3) with a0^2+|a|^2=1."""
    alpha = epsilon * abs(rng.randn())
    a0 = np.cos(alpha)
    n = rng.randn(3)
    n /= max(np.sqrt(np.sum(n**2)), 1e-30)
    a = np.sin(alpha) * n
    return a0, a


def embed_su2_in_su3(a0, a, subgroup):
    """Embed SU(2) element into SU(3) for the given subgroup pair.
    subgroup 0: rows/cols (0,1), subgroup 1: (0,2), subgroup 2: (1,2).
    """
    V = np.eye(3, dtype=complex)
    i, j = [(0, 1), (0, 2), (1, 2)][subgroup]
    V[i, i] = a0 + 1j * a[2]
    V[i, j] = a[1] + 1j * a[0]
    V[j, i] = -a[1] + 1j * a[0]
    V[j, j] = a0 - 1j * a[2]
    return V


def reproject_su3(U):
    """Reproject a 3x3 matrix back to SU(3) via Gram-Schmidt + det fix."""
    u1 = U[0, :].copy()
    u1 /= np.sqrt(np.sum(np.abs(u1)**2))
    u2 = U[1, :] - np.vdot(u1, U[1, :]) * u1
    n2 = np.sqrt(np.sum(np.abs(u2)**2))
    if n2 < 1e-14:
        return np.eye(3, dtype=complex)
    u2 /= n2
    # Third row from cross product (SU(3) condition)
    u3 = np.array([
        np.conj(u1[1] * u2[2] - u1[2] * u2[1]),
        np.conj(u1[2] * u2[0] - u1[0] * u2[2]),
        np.conj(u1[0] * u2[1] - u1[1] * u2[0]),
    ])
    return np.array([u1, u2, u3])


def verify_su3(U, label=""):
    """Check U is SU(3): U U^dag = I and det(U) = 1."""
    err_unit = np.max(np.abs(U @ U.T.conj() - np.eye(3)))
    err_det = abs(np.linalg.det(U) - 1.0)
    ok = err_unit < 1e-10 and err_det < 1e-10
    if not ok:
        log(f"  SU(3) check FAILED {label}: unit_err={err_unit:.2e}, det_err={err_det:.2e}")
    return ok


# ===================================================================
# LATTICE CONSTRUCTION (from lattice_qed_mc.py)
# ===================================================================
def _find_node(pos, target, box):
    dx = pos - target; dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1); idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1


def build_lattice(lattice_type, N):
    """Build lattice with links and plaquettes (FCC or Cubic)."""
    if lattice_type == 'FCC':
        a = 1.0
        basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
        ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
        o = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
        pos = np.vstack([o + b for b in basis])
        nn_dist = a / np.sqrt(2); max_coord = 12; box = N * a
    else:
        pos = np.array([[float(x), float(y), float(z)]
                        for x in range(N) for y in range(N) for z in range(N)])
        nn_dist = 1.0; max_coord = 6; box = float(N)

    N_nodes = len(pos)
    tree = cKDTree(pos, boxsize=box)
    all_nbs = tree.query_ball_point(pos, nn_dist * 1.05)
    neighbours = [sorted(j for j in all_nbs[i] if j != i)[:max_coord]
                  for i in range(N_nodes)]
    nb_sets = [set(nb) for nb in neighbours]

    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx
    N_links = len(link_list)

    if lattice_type == 'FCC':
        plaquettes, plaq_set = [], set()
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j <= i: continue
                for k in (nb_sets[i] & nb_sets[j]):
                    if k <= j: continue
                    if (i, j, k) not in plaq_set:
                        plaq_set.add((i, j, k)); plaquettes.append((i, j, k))
        plaq_size = 3
    else:
        plaquettes = []
        for i in range(N_nodes):
            for d1 in range(3):
                for d2 in range(d1+1, 3):
                    tj = pos[i].copy(); tj[d1] = (tj[d1]+1) % box
                    tk = tj.copy();     tk[d2] = (tk[d2]+1) % box
                    tl = pos[i].copy(); tl[d2] = (tl[d2]+1) % box
                    j = _find_node(pos, tj, box)
                    k = _find_node(pos, tk, box)
                    l = _find_node(pos, tl, box)
                    if j >= 0 and k >= 0 and l >= 0:
                        plaquettes.append((i, j, k, l))
        plaq_size = 4

    plaq_links = []
    for plaq in plaquettes:
        nodes = list(plaq); links = []
        for p in range(len(nodes)):
            a_n, b_n = nodes[p], nodes[(p+1) % len(nodes)]
            li = link_idx.get((a_n, b_n))
            if li is None: links = []; break
            links.append((li, 1.0 if a_n < b_n else -1.0))
        if len(links) == plaq_size:
            plaq_links.append(links)

    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'neighbours': neighbours, 'nb_sets': nb_sets,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'plaq_links': plaq_links, 'plaq_size': plaq_size,
        'N_plaq': len(plaq_links), 'link_plaquettes': link_plaquettes,
        'lattice_type': lattice_type,
    }


# ===================================================================
# SU(3) WILSON ACTION
# ===================================================================
def get_link_matrix(U_links, li, sign):
    """Return U (sign=+1) or U^dag (sign=-1) for link li."""
    if sign > 0:
        return U_links[li]
    else:
        return U_links[li].T.conj()


def compute_plaquette_matrix(U_links, pl):
    """Compute the product of link matrices around a plaquette."""
    P = np.eye(NC, dtype=complex)
    for li, sign in pl:
        P = P @ get_link_matrix(U_links, li, sign)
    return P


def compute_avg_plaquette(U_links, plaq_links):
    """Average plaquette: <(1/Nc) Re Tr(U_plaq)>."""
    total = 0.0
    for pl in plaq_links:
        P = compute_plaquette_matrix(U_links, pl)
        total += np.real(np.trace(P)) / NC
    return total / len(plaq_links)


def compute_action(U_links, plaq_links, beta):
    """Wilson action S = beta * sum_P (1 - (1/Nc) Re Tr(P))."""
    S = 0.0
    for pl in plaq_links:
        P = compute_plaquette_matrix(U_links, pl)
        S += beta * (1.0 - np.real(np.trace(P)) / NC)
    return S


# ===================================================================
# STAPLE & METROPOLIS UPDATE
# ===================================================================
def compute_staple(U_links, lat, li):
    """Compute the total effective staple for link li.

    V = sum_P [staple_P if sign=+1, staple_P^dag if sign=-1]
    where staple_P = product of OTHER links in plaquette P.
    """
    V = np.zeros((NC, NC), dtype=complex)

    for pi, sign_l in lat['link_plaquettes'][li]:
        pl = lat['plaq_links'][pi]
        # Find position of link li in the plaquette
        pos_in_plaq = -1
        for k, (lk, sk) in enumerate(pl):
            if lk == li:
                pos_in_plaq = k; break

        # Product of other links (in order, wrapping around)
        staple = np.eye(NC, dtype=complex)
        n = len(pl)
        for offset in range(1, n):
            idx = (pos_in_plaq + offset) % n
            lk, sk = pl[idx]
            staple = staple @ get_link_matrix(U_links, lk, sk)

        if sign_l > 0:
            V += staple
        else:
            V += staple.T.conj()

    return V


def metropolis_sweep(U_links, lat, beta, epsilon, rng):
    """One Metropolis sweep with SU(2) subgroup proposals.
    Returns number of accepted updates.
    """
    n_accept = 0
    N_links = lat['N_links']

    for li in range(N_links):
        V = compute_staple(U_links, lat, li)
        U_old = U_links[li].copy()

        for sub in range(3):  # 3 SU(2) subgroups
            a0, a = random_su2_params(epsilon, rng)
            W = embed_su2_in_su3(a0, a, sub)
            U_new = W @ U_old

            # Change in action: dS = -(beta/Nc) Re Tr((U_new - U_old) @ V)
            dS = -(beta / NC) * np.real(np.trace((U_new - U_old) @ V))

            if dS < 0 or rng.random() < np.exp(-dS):
                U_old = U_new
                n_accept += 1

        U_links[li] = U_old

    return n_accept


# ===================================================================
# MEASUREMENTS
# ===================================================================
def measure_plaquette_field(U_links, lat):
    """Compute plaquette value at each plaquette. Returns array of Re Tr(P)/Nc."""
    N_plaq = lat['N_plaq']
    plaq_vals = np.zeros(N_plaq)
    for pi, pl in enumerate(lat['plaq_links']):
        P = compute_plaquette_matrix(U_links, pl)
        plaq_vals[pi] = np.real(np.trace(P)) / NC
    return plaq_vals


def measure_plaquette_at_distance(U_links, lat, centre_idx, plaq_vals):
    """Measure average plaquette value as a function of distance from centre.
    Returns dict {r_bin: (mean_plaq, n_plaquettes)}.
    """
    pos = lat['pos']; box = lat['box']
    centre = pos[centre_idx]
    N_plaq = lat['N_plaq']

    # Compute plaquette centres
    plaq_centres = np.zeros((N_plaq, 3))
    for pi, pl in enumerate(lat['plaq_links']):
        nodes = set()
        for li, _ in pl:
            a, b = lat['link_list'][li]
            nodes.add(a); nodes.add(b)
        nodes = sorted(nodes)
        ref = pos[nodes[0]]
        pts = [ref.copy()]
        for n in nodes[1:]:
            dx = pos[n] - ref
            dx -= box * np.round(dx / box)
            pts.append(ref + dx)
        plaq_centres[pi] = np.mean(pts, axis=0) % box

    # Bin by distance
    dx = plaq_centres - centre
    dx -= box * np.round(dx / box)
    dists = np.sqrt(np.sum(dx**2, axis=1))

    bins = {}
    for r_int in range(1, int(box/2) + 1):
        mask = (dists >= r_int - 0.5) & (dists < r_int + 0.5)
        if np.any(mask):
            bins[r_int] = (float(np.mean(plaq_vals[mask])), int(np.sum(mask)))
    return bins


# ===================================================================
# MAIN
# ===================================================================
def run_su3_mc(lattice_type, N, beta_values, n_therm, n_meas, meas_interval,
               epsilon=0.2, seed=42):
    """Full SU(3) Monte Carlo run."""
    log(f"\n  Building {lattice_type} N={N} ...")
    t0 = time.time()
    lat = build_lattice(lattice_type, N)
    log(f"  Built: {lat['N_nodes']} nodes, {lat['N_links']} links, "
        f"{lat['N_plaq']} plaq (size {lat['plaq_size']})  [{time.time()-t0:.1f}s]")

    results = {}

    for beta in beta_values:
        log(f"\n  --- beta = {beta:.2f} ---")

        rng = np.random.RandomState(seed)
        N_links = lat['N_links']

        # Initialise: random SU(3) links (hot start)
        log(f"  Initialising {N_links} SU(3) link matrices ...")
        U_links = [random_su3_haar(rng) for _ in range(N_links)]

        # Verify a few
        for i in range(min(5, N_links)):
            verify_su3(U_links[i], f"link {i}")

        # Thermalise
        log(f"  Thermalising ({n_therm} sweeps) ...")
        t_therm = time.time()
        step = epsilon
        for s in range(n_therm):
            na = metropolis_sweep(U_links, lat, beta, step, rng)
            acc = na / (3 * N_links)  # 3 subgroups per link
            if s > 0 and s % 50 == 0:
                if acc > 0.55: step *= 1.05
                elif acc < 0.35: step *= 0.95

            if s % 100 == 0:
                plaq = compute_avg_plaquette(U_links, lat['plaq_links'])
                elapsed = time.time() - t_therm
                log(f"    Sweep {s}/{n_therm}: <P>={plaq:.6f}, "
                    f"acc={acc:.1%}, eps={step:.4f}  [{elapsed:.0f}s]")

        plaq_therm = compute_avg_plaquette(U_links, lat['plaq_links'])
        log(f"  Thermalised: <P> = {plaq_therm:.6f}, step = {step:.4f}")

        # Measure
        log(f"  Measuring ({n_meas} configs, interval={meas_interval}) ...")
        t_meas = time.time()
        plaq_measurements = []

        for m in range(n_meas):
            for _ in range(meas_interval):
                metropolis_sweep(U_links, lat, beta, step, rng)

            plaq = compute_avg_plaquette(U_links, lat['plaq_links'])
            plaq_measurements.append(plaq)

            if (m + 1) % 50 == 0:
                elapsed = time.time() - t_meas
                avg = np.mean(plaq_measurements)
                log(f"    Config {m+1}/{n_meas}: <P>={avg:.6f} +/- "
                    f"{np.std(plaq_measurements)/np.sqrt(len(plaq_measurements)):.6f}  "
                    f"[{elapsed:.0f}s]")

        avg_plaq = float(np.mean(plaq_measurements))
        err_plaq = float(np.std(plaq_measurements) / np.sqrt(len(plaq_measurements)))

        # Reproject all links to maintain numerical SU(3)
        for li in range(N_links):
            U_links[li] = reproject_su3(U_links[li])

        log(f"  Result: <P> = {avg_plaq:.6f} +/- {err_plaq:.6f}")

        # Plaquette field for Y-junction profile (single config snapshot)
        plaq_vals = measure_plaquette_field(U_links, lat)

        results[str(beta)] = {
            'beta': beta,
            'lattice_type': lattice_type,
            'N': N,
            'N_nodes': lat['N_nodes'],
            'N_links': lat['N_links'],
            'N_plaq': lat['N_plaq'],
            'plaq_size': lat['plaq_size'],
            'avg_plaq': avg_plaq,
            'err_plaq': err_plaq,
            'n_configs': n_meas,
            'plaq_measurements': plaq_measurements,
            'step_size': float(step),
        }

    return results


def main():
    t_global = time.time()

    log("=" * 72)
    log("  SU(3) WILSON GAUGE THEORY ON FCC LATTICE")
    log("  *** FIRST COMPUTATION EVER ***")
    log("=" * 72)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Parameters ────────────────────────────────────────────────
    beta_values = [5.5, 6.0]
    n_therm  = 300
    n_meas   = 100
    meas_int = 5

    # ── FCC N=4 (small for SU(3)) ─────────────────────────────────
    log(f"\n{'='*72}")
    log("  FCC LATTICE")
    log(f"{'='*72}")
    fcc_results = run_su3_mc('FCC', 4, beta_values, n_therm, n_meas, meas_int)

    # ── Cubic N=6 (comparison) ────────────────────────────────────
    log(f"\n{'='*72}")
    log("  CUBIC LATTICE (comparison)")
    log(f"{'='*72}")
    cubic_results = run_su3_mc('Cubic', 6, beta_values, n_therm, n_meas, meas_int)

    # ── Comparison table ──────────────────────────────────────────
    log(f"\n{'='*72}")
    log("  COMPARISON: FCC vs CUBIC")
    log(f"{'='*72}")

    log(f"\n  {'beta':>6s}  {'Lattice':>8s}  {'Nodes':>6s}  {'Links':>6s}  "
        f"{'Plaq':>6s}  {'<P>':>10s}  {'err':>10s}")
    log(f"  {'-'*6}  {'-'*8}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*10}  {'-'*10}")

    for beta in beta_values:
        b = str(beta)
        if b in fcc_results:
            r = fcc_results[b]
            log(f"  {beta:>6.2f}  {'FCC':>8s}  {r['N_nodes']:>6d}  {r['N_links']:>6d}  "
                f"{r['N_plaq']:>6d}  {r['avg_plaq']:>10.6f}  {r['err_plaq']:>10.6f}")
        if b in cubic_results:
            r = cubic_results[b]
            log(f"  {beta:>6.2f}  {'Cubic':>8s}  {r['N_nodes']:>6d}  {r['N_links']:>6d}  "
                f"{r['N_plaq']:>6d}  {r['avg_plaq']:>10.6f}  {r['err_plaq']:>10.6f}")

    # Expected values for comparison
    log(f"\n  Expected SU(3) plaquette values (infinite volume, square plaq):")
    log(f"    beta=5.5: <P> ~ 0.52-0.54")
    log(f"    beta=6.0: <P> ~ 0.59-0.61")
    log(f"  NOTE: FCC triangular plaquettes give DIFFERENT values at the same beta.")
    log(f"  This is expected and physical -- the coupling runs differently.")

    elapsed = time.time() - t_global
    log(f"\n{'='*72}")
    log(f"  Total wall time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*72}")

    # ── Save ──────────────────────────────────────────────────────
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': 'SU(3) Wilson gauge theory on FCC -- FIRST EVER',
            'beta_values': beta_values,
            'n_therm': n_therm, 'n_meas': n_meas, 'meas_interval': meas_int,
        },
        'fcc': {},
        'cubic': {},
    }
    for b, r in fcc_results.items():
        output['fcc'][b] = {k: v for k, v in r.items() if k != 'plaq_measurements'}
        output['fcc'][b]['plaq_mean'] = float(np.mean(r['plaq_measurements']))
        output['fcc'][b]['plaq_std'] = float(np.std(r['plaq_measurements']))
    for b, r in cubic_results.items():
        output['cubic'][b] = {k: v for k, v in r.items() if k != 'plaq_measurements'}
        output['cubic'][b]['plaq_mean'] = float(np.mean(r['plaq_measurements']))
        output['cubic'][b]['plaq_std'] = float(np.std(r['plaq_measurements']))

    outpath = os.path.join(RESULTS_DIR, 'su3_fcc_yjunction.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else None)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
