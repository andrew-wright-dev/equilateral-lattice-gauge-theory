#!/usr/bin/env python3
"""
Mass gap measurement of compact U(1) gauge theory on FCC and cubic lattices.

Extracts the mass gap from the exponential decay of the plaquette-plaquette
correlation function:   C(r) ~ A * exp(-m * r)

FCC lattice at beta = 21.89 (g^2 = pi^2/108) with finite-size scaling
(N = 8, 10, 12).  Cubic comparison at beta = 6.70 (matched plaquette).

Designed for overnight runs with intermediate checkpointing every 100
configurations so that no progress is lost on interruption.
"""

import numpy as np
import json
import time
import os
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ===================================================================
# PHYSICAL CONSTANTS & RUN PARAMETERS
# ===================================================================
G_SQ       = np.pi**2 / 108              # geometric coupling
BETA_FCC   = 216.0 / np.pi**2            # ~21.8918
BETA_CUBIC = 6.70                         # matched-plaquette coupling
M_PLANCK   = 2.176e-8                     # kg
M_ELECTRON = 9.109e-31                    # kg

N_BOOTSTRAP          = 200
N_REF_PLAQUETTES     = 2000               # reference plaquettes for pair sampling
MAX_PAIRS_PER_SHELL  = 500_000            # cap per distance shell

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================================
# LATTICE CONSTRUCTION
# (vectorised checkerboard, from fcc_vs_cubic_observables.py)
# ===================================================================
def _find_node(pos, target, box):
    dx = pos - target
    dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1)
    idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1


def build_lattice(lattice_type, N):
    """Build gauge lattice with links, plaquettes, and checkerboard colouring."""
    if lattice_type == 'FCC':
        basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]], dtype=float)
        ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
        cells = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float)
        pos = np.vstack([cells + b for b in basis])
        nn_dist = 1.0 / np.sqrt(2); max_coord = 12; box = float(N)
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

    # ---- Links (i < j) ----
    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx
    N_links = len(link_list)

    # ---- Plaquettes ----
    if lattice_type == 'FCC':
        plaq_set, plaquettes = set(), []
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j <= i:
                    continue
                for k in (nb_sets[i] & nb_sets[j]):
                    if k <= j:
                        continue
                    tri = (i, j, k)
                    if tri not in plaq_set:
                        plaq_set.add(tri)
                        plaquettes.append(tri)
        plaq_size = 3
    else:
        plaquettes = []
        for i in range(N_nodes):
            for d1 in range(3):
                for d2 in range(d1 + 1, 3):
                    tj = pos[i].copy(); tj[d1] = (tj[d1] + 1) % box
                    tk = tj.copy();     tk[d2] = (tk[d2] + 1) % box
                    tl = pos[i].copy(); tl[d2] = (tl[d2] + 1) % box
                    j = _find_node(pos, tj, box)
                    k = _find_node(pos, tk, box)
                    l = _find_node(pos, tl, box)
                    if j >= 0 and k >= 0 and l >= 0:
                        plaquettes.append((i, j, k, l))
        plaq_size = 4

    # ---- Plaquette -> link numpy arrays ----
    plaq_links_raw = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for p in range(len(nodes)):
            a, b = nodes[p], nodes[(p + 1) % len(nodes)]
            li = link_idx.get((a, b))
            if li is None:
                links = []
                break
            links.append((li, 1.0 if a < b else -1.0))
        if len(links) == plaq_size:
            plaq_links_raw.append(links)

    N_plaq = len(plaq_links_raw)
    plaq_link_idx = np.zeros((N_plaq, plaq_size), dtype=np.int32)
    plaq_link_sgn = np.zeros((N_plaq, plaq_size), dtype=np.float64)
    for pi, pl in enumerate(plaq_links_raw):
        for k, (li, sign) in enumerate(pl):
            plaq_link_idx[pi, k] = li
            plaq_link_sgn[pi, k] = sign

    # ---- Link -> plaquette numpy arrays ----
    link_plaquettes = [[] for _ in range(N_links)]
    for pi, pl in enumerate(plaq_links_raw):
        for li, sign in pl:
            link_plaquettes[li].append((pi, sign))

    max_lp = max((len(lp) for lp in link_plaquettes), default=1)
    link_plaq_idx = np.zeros((N_links, max_lp), dtype=np.int32)
    link_plaq_sgn = np.zeros((N_links, max_lp), dtype=np.float64)
    link_plaq_cnt = np.zeros(N_links, dtype=np.int32)
    for li, lp in enumerate(link_plaquettes):
        link_plaq_cnt[li] = len(lp)
        for k, (pi, sign) in enumerate(lp):
            link_plaq_idx[li, k] = pi
            link_plaq_sgn[li, k] = sign

    # ---- Link colouring (checkerboard) ----
    conflicts = [set() for _ in range(N_links)]
    for pi in range(N_plaq):
        lks = [int(plaq_link_idx[pi, k]) for k in range(plaq_size)]
        for a in range(plaq_size):
            for b in range(a + 1, plaq_size):
                conflicts[lks[a]].add(lks[b])
                conflicts[lks[b]].add(lks[a])

    colors = np.full(N_links, -1, dtype=np.int32)
    for li in range(N_links):
        used = {colors[c] for c in conflicts[li] if colors[c] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[li] = c
    n_colors = int(colors.max() + 1)
    color_batches = [np.where(colors == c)[0].astype(np.int32)
                     for c in range(n_colors)]

    return {
        'pos': pos, 'N_nodes': N_nodes, 'box': box,
        'link_list': link_list, 'link_idx': link_idx, 'N_links': N_links,
        'N_plaq': N_plaq, 'plaq_size': plaq_size,
        'plaq_link_idx': plaq_link_idx, 'plaq_link_sgn': plaq_link_sgn,
        'link_plaq_idx': link_plaq_idx, 'link_plaq_sgn': link_plaq_sgn,
        'link_plaq_cnt': link_plaq_cnt,
        'color_batches': color_batches, 'n_colors': n_colors,
        'lattice_type': lattice_type,
    }


# ===================================================================
# VECTORISED METROPOLIS SWEEP  (checkerboard decomposition)
# ===================================================================
def mc_sweep(theta, plaq_flux, link_plaq_idx, link_plaq_sgn, link_plaq_cnt,
             beta, step_size, rng, color_batches, batch_masks):
    """One full Metropolis sweep, vectorised over each colour batch."""
    n_accept = 0
    max_lp = link_plaq_idx.shape[1]

    for bi, batch in enumerate(color_batches):
        bs = len(batch)
        if bs == 0:
            continue
        kmask = batch_masks[bi]

        b_lpi = link_plaq_idx[batch]
        b_lps = link_plaq_sgn[batch]

        old_flux = plaq_flux[b_lpi]
        old_S = -beta * np.sum(np.where(kmask, np.cos(old_flux), 0.0), axis=1)

        delta = rng.uniform(-step_size, step_size, bs)
        new_flux = old_flux + b_lps * delta[:, None]
        new_S = -beta * np.sum(np.where(kmask, np.cos(new_flux), 0.0), axis=1)

        dS = new_S - old_S
        accept_prob = np.exp(np.where(dS >= 0, -dS, 0.0))
        accept = (dS < 0) | (rng.random(bs) < accept_prob)
        n_acc = int(np.sum(accept))
        n_accept += n_acc
        if n_acc == 0:
            continue

        acc_idx = batch[accept]
        theta[acc_idx] += delta[accept]
        theta[acc_idx] = (theta[acc_idx] + np.pi) % (2 * np.pi) - np.pi

        a_lpi = b_lpi[accept]
        a_lps = b_lps[accept]
        a_cnt = link_plaq_cnt[batch][accept]
        a_d   = delta[accept]
        for k in range(max_lp):
            valid = k < a_cnt
            if not np.any(valid):
                break
            plaq_flux[a_lpi[valid, k]] += a_lps[valid, k] * a_d[valid]

    return n_accept


def init_flux(theta, plaq_link_idx, plaq_link_sgn):
    """Compute all plaquette fluxes from link angles."""
    return np.sum(plaq_link_sgn * theta[plaq_link_idx], axis=1)


# ===================================================================
# PLAQUETTE CENTRES
# ===================================================================
def compute_plaq_centres(lat):
    """Geometric centre of each plaquette (PBC-aware)."""
    pos, box = lat['pos'], lat['box']
    ll  = lat['link_list']
    pli = lat['plaq_link_idx']
    ps  = lat['plaq_size']
    Np  = lat['N_plaq']

    centres = np.zeros((Np, 3))
    for pi in range(Np):
        nodes = set()
        for k in range(ps):
            a, b = ll[int(pli[pi, k])]
            nodes.add(a)
            nodes.add(b)
        nodes = sorted(nodes)
        ref = pos[nodes[0]]
        pts = [ref.copy()]
        for n in nodes[1:]:
            dx = pos[n] - ref
            dx -= box * np.round(dx / box)
            pts.append(ref + dx)
        centres[pi] = np.mean(pts, axis=0) % box
    return centres


# ===================================================================
# CORRELATOR PAIR BUILDING
# ===================================================================
def build_corr_pairs(centres, box, max_r,
                     n_ref=N_REF_PLAQUETTES,
                     max_pairs=MAX_PAIRS_PER_SHELL):
    """Pre-compute plaquette index pairs for each integer distance shell.

    Uses a KD-tree for spatial lookup.  Pairs are subsampled per shell
    if they exceed *max_pairs* to bound memory.  Periodic compaction
    keeps peak memory under control for large lattices.
    """
    Np = len(centres)
    n_ref = min(n_ref, Np)
    rng = np.random.RandomState(12345)
    if Np > n_ref:
        refs = rng.choice(Np, n_ref, replace=False)
    else:
        refs = np.arange(Np)

    tree = cKDTree(centres, boxsize=box)
    ref_centres = centres[refs]
    all_nbs = tree.query_ball_point(ref_centres, max_r + 0.5)

    bins_a = {r: [] for r in range(1, max_r + 1)}
    bins_b = {r: [] for r in range(1, max_r + 1)}
    bin_counts = {r: 0 for r in range(1, max_r + 1)}

    for idx in range(len(refs)):
        ri = int(refs[idx])
        nbs = all_nbs[idx]
        nb_arr = np.array([j for j in nbs if j != ri], dtype=np.int32)
        if len(nb_arr) == 0:
            continue

        dx = centres[nb_arr] - centres[ri]
        dx -= box * np.round(dx / box)
        dists = np.sqrt(np.sum(dx**2, axis=1))

        for r in range(1, max_r + 1):
            mask = (dists >= r - 0.5) & (dists < r + 0.5)
            tgts = nb_arr[mask]
            n = len(tgts)
            if n > 0:
                bins_a[r].append(np.full(n, ri, dtype=np.int32))
                bins_b[r].append(tgts.copy())
                bin_counts[r] += n

        # Periodic compaction every 500 references
        if (idx + 1) % 500 == 0:
            for r in range(1, max_r + 1):
                if bin_counts[r] > 3 * max_pairs and len(bins_a[r]) > 1:
                    a_arr = np.concatenate(bins_a[r])
                    b_arr = np.concatenate(bins_b[r])
                    sub = rng.choice(len(a_arr), max_pairs, replace=False)
                    bins_a[r] = [a_arr[sub]]
                    bins_b[r] = [b_arr[sub]]
                    bin_counts[r] = max_pairs

    # Final concatenation and subsampling
    result = {}
    for r in range(1, max_r + 1):
        if bins_a[r]:
            a_arr = np.concatenate(bins_a[r])
            b_arr = np.concatenate(bins_b[r])
        else:
            a_arr = np.array([], dtype=np.int32)
            b_arr = np.array([], dtype=np.int32)

        if len(a_arr) > max_pairs:
            sub = rng.choice(len(a_arr), max_pairs, replace=False)
            a_arr = a_arr[sub]
            b_arr = b_arr[sub]

        result[r] = (a_arr, b_arr)

    return result


# ===================================================================
# CONFIGURATION MEASUREMENT
# ===================================================================
def measure_config(theta, plaq_link_idx, plaq_link_sgn, pair_bins):
    """For one gauge config, return <P> and mean(P_a * P_b) per shell."""
    flux = np.sum(plaq_link_sgn * theta[plaq_link_idx], axis=1)
    pv = np.cos(flux)
    avg_p = float(np.mean(pv))

    pprod = {}
    for r, (pa, pb) in pair_bins.items():
        if len(pa) > 0:
            pprod[r] = float(np.mean(pv[pa] * pv[pb]))
        else:
            pprod[r] = float('nan')

    return avg_p, pprod


# ===================================================================
# MASS GAP FITTING
# ===================================================================
def fit_mass_gap(r_vals, c_vals, r_min=2):
    """Fit C(r) = A * exp(-m * r) for r >= r_min.

    Returns (m, m_err) or (None, None) on failure.
    """
    r_arr = np.array(r_vals, dtype=float)
    c_arr = np.array(c_vals, dtype=float)

    mask = (r_arr >= r_min) & np.isfinite(c_arr)
    r_fit = r_arr[mask]
    c_fit = c_arr[mask]

    pos = c_fit > 0
    if np.sum(pos) < 2:
        return None, None

    r_fit = r_fit[pos]
    c_fit = c_fit[pos]

    try:
        # Log-linear initial guess
        log_c = np.log(c_fit)
        slope = (log_c[-1] - log_c[0]) / (r_fit[-1] - r_fit[0]) if len(r_fit) >= 2 else -1.0
        m0 = max(-slope, 0.05)
        A0 = np.exp(log_c[0] + m0 * r_fit[0])

        def exp_decay(r, A, m):
            return A * np.exp(-m * r)

        popt, pcov = curve_fit(exp_decay, r_fit, c_fit,
                               p0=[A0, m0],
                               bounds=([0, 0], [np.inf, np.inf]),
                               maxfev=10000)
        m     = float(popt[1])
        m_err = float(np.sqrt(max(pcov[1, 1], 0)))
        return m, m_err
    except Exception:
        return None, None


def compute_correlator(avg_p_list, pprod_list, r_vals):
    """C(r) = <P(x)P(y)>_r - <P>^2  averaged over configurations."""
    mean_p = np.mean(avg_p_list)
    c_vals = []
    for r in r_vals:
        vals = [pp[r] for pp in pprod_list if np.isfinite(pp.get(r, float('nan')))]
        if vals:
            c_vals.append(float(np.mean(vals) - mean_p**2))
        else:
            c_vals.append(float('nan'))
    return c_vals


# ===================================================================
# BOOTSTRAP ERROR ANALYSIS
# ===================================================================
def bootstrap_mass_gap(avg_p_list, pprod_list, r_vals,
                       n_boot=N_BOOTSTRAP, r_min=2):
    """Resample configs with replacement, refit each, return distribution."""
    n_cfg = len(avg_p_list)
    rng   = np.random.RandomState(54321)
    avg_p_arr = np.array(avg_p_list)

    # Pre-convert pprod to arrays for speed
    pprod_arrays = {}
    for r in r_vals:
        arr = np.array([pp.get(r, float('nan')) for pp in pprod_list])
        pprod_arrays[r] = arr

    m_boots  = []
    c_boots  = {r: [] for r in r_vals}

    for _ in range(n_boot):
        idx = rng.choice(n_cfg, n_cfg, replace=True)
        mean_p = float(np.mean(avg_p_arr[idx]))

        c_boot = []
        for r in r_vals:
            vals = pprod_arrays[r][idx]
            finite = vals[np.isfinite(vals)]
            if len(finite) > 0:
                cr = float(np.mean(finite) - mean_p**2)
            else:
                cr = float('nan')
            c_boot.append(cr)
            c_boots[r].append(cr)

        m, _ = fit_mass_gap(r_vals, c_boot, r_min)
        if m is not None and m > 0:
            m_boots.append(m)

    if len(m_boots) < 10:
        return None, None, m_boots, c_boots

    return (float(np.mean(m_boots)),
            float(np.std(m_boots)),
            m_boots, c_boots)


# ===================================================================
# CHECKPOINT I/O
# ===================================================================
def save_checkpoint(path, name, n_measured, avg_p_list, pprod_list,
                    theta, step_size):
    """Atomic checkpoint write (temp file + rename) with retry for Dropbox."""
    ckpt = {
        'name': name,
        'n_measured': n_measured,
        'avg_p_list': avg_p_list,
        'pprod_list': [{str(k): v for k, v in pp.items()} for pp in pprod_list],
        'theta': theta.tolist(),
        'step_size': float(step_size),
    }
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(ckpt, f)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.5)
    # Last resort: direct overwrite
    try:
        with open(path, 'w') as f:
            json.dump(ckpt, f)
    except Exception:
        pass


def load_checkpoint(path):
    """Load checkpoint; returns dict or None on failure."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            ckpt = json.load(f)
        ckpt['pprod_list'] = [{int(k): v for k, v in pp.items()}
                              for pp in ckpt['pprod_list']]
        ckpt['theta'] = np.array(ckpt['theta'])
        return ckpt
    except Exception as e:
        log(f"  WARNING: checkpoint load failed ({e})")
        return None


# ===================================================================
# SINGLE LATTICE RUN
# ===================================================================
def run_single(name, lattice_type, N, beta,
               n_warmup, n_configs, meas_interval, seed):
    """Full measurement pipeline for one lattice size."""

    ckpt_path = os.path.join(RESULTS_DIR, f'checkpoint_{name}.json')
    t_run = time.time()

    # ---- Build lattice ----
    t0 = time.time()
    lat = build_lattice(lattice_type, N)
    log(f"  Built: {lat['N_nodes']} nodes, {lat['N_links']} links, "
        f"{lat['N_plaq']} plaq (size {lat['plaq_size']}), "
        f"{lat['n_colors']} colours  [{time.time()-t0:.1f}s]")

    # ---- Correlator pair setup ----
    max_r = N // 2
    t0 = time.time()
    centres  = compute_plaq_centres(lat)
    pair_bins = build_corr_pairs(centres, lat['box'], max_r)
    r_vals = list(range(1, max_r + 1))
    for r in r_vals:
        n_pairs = len(pair_bins[r][0])
        log(f"    r={r}: {n_pairs:>8} pairs" +
            ("  (WARNING: no pairs!)" if n_pairs == 0 else ""))
    log(f"  Correlator pairs built [{time.time()-t0:.1f}s]")

    # ---- Resume from checkpoint? ----
    avg_p_list, pprod_list = [], []
    start_cfg = 0
    theta = None
    step  = 0.5

    ckpt = load_checkpoint(ckpt_path)
    if ckpt is not None and ckpt.get('name') == name:
        avg_p_list = ckpt['avg_p_list']
        pprod_list = ckpt['pprod_list']
        start_cfg  = ckpt['n_measured']
        theta      = ckpt['theta']
        step       = ckpt.get('step_size', 0.5)
        log(f"  RESUMED: {start_cfg}/{n_configs} configs already done")
        if start_cfg >= n_configs:
            log(f"  Run already complete — skipping to analysis")

    # ---- Initialise MC state ----
    rng = np.random.RandomState(seed + start_cfg)
    if theta is None:
        theta = rng.uniform(-np.pi, np.pi, lat['N_links']).astype(np.float64)

    plaq_flux = init_flux(theta, lat['plaq_link_idx'], lat['plaq_link_sgn'])
    max_lp    = lat['link_plaq_idx'].shape[1]
    batch_masks = [
        np.arange(max_lp)[None, :] < lat['link_plaq_cnt'][b][:, None]
        for b in lat['color_batches']
    ]

    # ---- Thermalisation ----
    if start_cfg == 0:
        log(f"  Thermalising: {n_warmup} sweeps ...")
        t_warm = time.time()
        for s in range(n_warmup):
            na = mc_sweep(theta, plaq_flux,
                          lat['link_plaq_idx'], lat['link_plaq_sgn'],
                          lat['link_plaq_cnt'], beta, step, rng,
                          lat['color_batches'], batch_masks)
            if s > 0 and s % 200 == 0:
                acc = na / lat['N_links']
                if   acc > 0.55: step *= 1.05
                elif acc < 0.45: step *= 0.95
            if s % 2000 == 0:
                el  = time.time() - t_warm
                eta = el / max(s, 1) * (n_warmup - s) if s > 0 else 0
                log(f"    Warmup {s}/{n_warmup}, step={step:.4f}, "
                    f"acc={na/lat['N_links']:.1%}, "
                    f"{el:.0f}s elapsed, ETA {eta:.0f}s")
        log(f"  Warmup done ({time.time()-t_warm:.0f}s). "
            f"Final step={step:.4f}")

    # ---- Measurement loop ----
    if start_cfg < n_configs:
        log(f"  Measuring configs {start_cfg+1}..{n_configs} "
            f"(interval={meas_interval} sweeps) ...")
    t_meas = time.time()

    for ci in range(start_cfg, n_configs):
        # Decorrelation sweeps
        for _ in range(meas_interval):
            mc_sweep(theta, plaq_flux,
                     lat['link_plaq_idx'], lat['link_plaq_sgn'],
                     lat['link_plaq_cnt'], beta, step, rng,
                     lat['color_batches'], batch_masks)

        # Measure
        avg_p, pprod = measure_config(
            theta, lat['plaq_link_idx'], lat['plaq_link_sgn'], pair_bins)
        avg_p_list.append(avg_p)
        pprod_list.append(pprod)

        # Progress & checkpoint every 100 configs (or final)
        if (ci + 1) % 100 == 0 or ci == n_configs - 1:
            el   = time.time() - t_meas
            done = ci + 1 - start_cfg
            rem  = n_configs - ci - 1
            rate = el / max(done, 1)
            eta  = rate * rem

            c_vals = compute_correlator(avg_p_list, pprod_list, r_vals)
            m_est, _ = fit_mass_gap(r_vals, c_vals)

            log(f"  [{name}] {ci+1}/{n_configs}  "
                f"<P>={np.mean(avg_p_list):.6f}  "
                f"m={'%.4f' % m_est if m_est else 'N/A':>7s}  "
                f"{el:.0f}s elapsed  ETA {eta:.0f}s ({eta/3600:.1f}h)")
            for ir, r in enumerate(r_vals):
                log(f"      C({r}) = {c_vals[ir]:+.6e}")

            save_checkpoint(ckpt_path, name, ci + 1,
                            avg_p_list, pprod_list, theta, step)

    # ---- Final analysis ----
    log(f"  Running final analysis & bootstrap ({N_BOOTSTRAP} samples) ...")
    t_ana = time.time()

    c_vals = compute_correlator(avg_p_list, pprod_list, r_vals)
    m_fit, m_fit_err = fit_mass_gap(r_vals, c_vals)

    m_boot, m_boot_err, m_boot_dist, c_boot_vals = bootstrap_mass_gap(
        avg_p_list, pprod_list, r_vals)

    # C(r) errors from bootstrap
    c_errs = []
    for r in r_vals:
        finite = [v for v in c_boot_vals[r] if np.isfinite(v)]
        c_errs.append(float(np.std(finite)) if finite else float('nan'))

    log(f"  Analysis done [{time.time()-t_ana:.1f}s]")

    # Report
    m_best     = m_boot if m_boot is not None else m_fit
    m_best_err = m_boot_err if m_boot_err is not None else (m_fit_err or 0)
    boot_ok    = len(m_boot_dist) if m_boot_dist else 0

    if m_best is not None:
        m_phys = m_best * M_PLANCK
        log(f"\n  === MASS GAP ({name}) ===")
        log(f"  m  = {m_best:.6f} +/- {m_best_err:.6f}  (lattice units)")
        log(f"  m * m_Planck = {m_phys:.4e} kg")
        log(f"  m_electron   = {M_ELECTRON:.4e} kg")
        log(f"  ratio m/m_e  = {m_phys / M_ELECTRON:.6e}")
        log(f"  Bootstrap success: {boot_ok}/{N_BOOTSTRAP}")
    else:
        log(f"  Mass gap fit FAILED for {name}")

    elapsed = time.time() - t_run
    log(f"  Total time for {name}: {elapsed:.0f}s ({elapsed/3600:.1f}h)\n")

    return {
        'name': name,
        'lattice_type': lattice_type,
        'N': N,
        'beta': float(beta),
        'N_nodes': lat['N_nodes'],
        'N_links': lat['N_links'],
        'N_plaq':  lat['N_plaq'],
        'plaq_size': lat['plaq_size'],
        'n_configs': n_configs,
        'warmup':    n_warmup,
        'interval':  meas_interval,
        'avg_plaq':  float(np.mean(avg_p_list)),
        'std_plaq':  float(np.std(avg_p_list)),
        'step_size': float(step),
        'max_r':     max_r,
        'r_vals':    r_vals,
        'C_r':       c_vals,
        'C_r_err':   c_errs,
        'm_gap_fit':            m_fit,
        'm_gap_fit_err':        m_fit_err,
        'm_gap_bootstrap':      m_boot,
        'm_gap_bootstrap_err':  m_boot_err,
        'm_gap_bootstrap_dist': m_boot_dist if m_boot_dist else [],
        'bootstrap_success':    boot_ok,
        'elapsed_s':            elapsed,
    }


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_global = time.time()

    log("=" * 70)
    log("  MASS GAP MEASUREMENT — COMPACT U(1) GAUGE THEORY")
    log("=" * 70)
    log(f"  g^2        = pi^2/108 = {G_SQ:.6f}")
    log(f"  beta_FCC   = 2/g^2   = {BETA_FCC:.4f}")
    log(f"  beta_Cubic =           {BETA_CUBIC:.4f}  (matched plaquette)")
    log(f"  Bootstrap  = {N_BOOTSTRAP} samples")
    log(f"  Ref plaquettes  = {N_REF_PLAQUETTES}")
    log(f"  Max pairs/shell = {MAX_PAIRS_PER_SHELL}")
    log("=" * 70)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ---- Run schedule ----
    runs = [
        # name          type    N   beta        warmup  configs interval seed
        ('FCC_N8',     'FCC',   8,  BETA_FCC,   10000,  2000,   50,      42),
        ('FCC_N10',    'FCC',  10,  BETA_FCC,   10000,  1500,   50,     142),
        ('FCC_N12',    'FCC',  12,  BETA_FCC,   10000,  1000,   50,     242),
        ('Cubic_N14', 'Cubic', 14,  BETA_CUBIC, 10000,  1000,   50,     342),
    ]

    all_results = {}

    for name, ltype, N, beta, warmup, configs, interval, seed in runs:
        total_sweeps = warmup + configs * interval
        log(f"\n{'='*70}")
        log(f"  {name}:  {ltype}  N={N},  beta={beta:.4f}")
        log(f"  {warmup} warmup  +  {configs} configs x {interval} sweeps  "
            f"=  {total_sweeps} total sweeps")
        if ltype == 'FCC':
            log(f"  Expected nodes: {4*N**3}")
        else:
            log(f"  Expected nodes: {N**3}")
        log(f"{'='*70}")

        result = run_single(name, ltype, N, beta, warmup, configs, interval, seed)
        all_results[name] = result

    # ===============================================================
    # SUMMARY TABLE
    # ===============================================================
    log(f"\n{'='*70}")
    log("  MASS GAP RESULTS — SUMMARY TABLE")
    log(f"{'='*70}\n")

    hdr = (f"{'Run':>12} | {'N':>3} | {'Nodes':>6} | {'beta':>7} | "
           f"{'<P>':>10} | {'m_gap':>10} | {'m_err':>8} | "
           f"{'m*m_Pl (kg)':>14} | {'m / m_e':>12}")
    log(hdr)
    log("-" * len(hdr))

    fcc_m_values = []   # (name, N, m, m_err)

    for name in ['FCC_N8', 'FCC_N10', 'FCC_N12', 'Cubic_N14']:
        if name not in all_results:
            continue
        r = all_results[name]
        m  = r['m_gap_bootstrap'] if r['m_gap_bootstrap'] is not None else r['m_gap_fit']
        me = (r['m_gap_bootstrap_err'] if r['m_gap_bootstrap_err'] is not None
              else (r['m_gap_fit_err'] or 0))

        if m is not None and m > 0:
            m_phys = m * M_PLANCK
            ratio  = m_phys / M_ELECTRON
            m_str   = f"{m:.4f}"
            me_str  = f"{me:.4f}"
            mp_str  = f"{m_phys:.4e}"
            rat_str = f"{ratio:.4e}"
        else:
            m_str = me_str = mp_str = rat_str = "N/A"

        log(f"{name:>12} | {r['N']:>3} | {r['N_nodes']:>6} | "
            f"{r['beta']:>7.4f} | {r['avg_plaq']:>10.6f} | "
            f"{m_str:>10} | {me_str:>8} | {mp_str:>14} | {rat_str:>12}")

        if 'FCC' in name and m is not None:
            fcc_m_values.append((name, r['N'], m, me))

    # ---- Finite-size check ----
    log(f"\n  FINITE-SIZE DEPENDENCE (FCC):")
    if len(fcc_m_values) >= 2:
        for i in range(len(fcc_m_values) - 1):
            n1, N1, m1, e1 = fcc_m_values[i]
            n2, N2, m2, e2 = fcc_m_values[i + 1]
            dm = m2 - m1
            de = np.sqrt(e1**2 + e2**2)
            sig = abs(dm) / de if de > 0 else 0
            log(f"    {n1} -> {n2}:  Delta m = {dm:+.6f} +/- {de:.6f}  "
                f"({sig:.1f} sigma)")
        if len(fcc_m_values) == 3:
            _, _, m8,  e8  = fcc_m_values[0]
            _, _, m12, e12 = fcc_m_values[2]
            dm = m12 - m8
            de = np.sqrt(e8**2 + e12**2)
            sig = abs(dm) / de if de > 0 else 0
            log(f"    FCC_N8 -> FCC_N12:  Delta m = {dm:+.6f} +/- {de:.6f}  "
                f"({sig:.1f} sigma)")
            if sig < 2:
                log(f"    -> Mass gap is STABLE across N=8..12 (< 2 sigma)")
            else:
                log(f"    -> Significant finite-size effect detected ({sig:.1f} sigma)")
    else:
        log(f"    (not enough FCC sizes completed)")

    # ---- FCC vs Cubic comparison ----
    best_fcc = None
    for name in ['FCC_N12', 'FCC_N10', 'FCC_N8']:
        if name in all_results:
            r = all_results[name]
            m = r['m_gap_bootstrap'] if r['m_gap_bootstrap'] is not None else r['m_gap_fit']
            me = (r['m_gap_bootstrap_err'] if r['m_gap_bootstrap_err'] is not None
                  else (r['m_gap_fit_err'] or 0))
            if m is not None:
                best_fcc = (name, m, me)
                break

    cubic_r = all_results.get('Cubic_N14')
    if best_fcc and cubic_r:
        m_c = (cubic_r['m_gap_bootstrap'] if cubic_r['m_gap_bootstrap'] is not None
               else cubic_r['m_gap_fit'])
        me_c = (cubic_r['m_gap_bootstrap_err'] if cubic_r['m_gap_bootstrap_err'] is not None
                else (cubic_r['m_gap_fit_err'] or 0))

        if m_c is not None:
            fname, m_f, me_f = best_fcc
            dm = m_f - m_c
            de = np.sqrt(me_f**2 + me_c**2)
            sig = abs(dm) / de if de > 0 else 0

            log(f"\n  FCC vs CUBIC MASS GAP (matched plaquette coupling):")
            log(f"    FCC  ({fname}):  m = {m_f:.6f} +/- {me_f:.6f}")
            log(f"    Cubic (N=14):    m = {m_c:.6f} +/- {me_c:.6f}")
            log(f"    Difference:      Delta m = {dm:+.6f} +/- {de:.6f}  "
                f"({sig:.1f} sigma)")
            if sig > 3:
                log(f"    -> SIGNIFICANT difference (> 3 sigma): "
                    f"lattice geometry affects mass gap")
            else:
                log(f"    -> No significant difference (< 3 sigma)")

    # ---- Correlator tables ----
    log(f"\n  CORRELATOR C(r) DATA:")
    for name in ['FCC_N8', 'FCC_N10', 'FCC_N12', 'Cubic_N14']:
        if name not in all_results:
            continue
        r = all_results[name]
        log(f"\n    {name}  (beta={r['beta']:.4f}, N={r['N']}):")
        log(f"    {'r':>4}   {'C(r)':>14}   {'err':>14}")
        log(f"    {'----':>4}   {'-'*14:>14}   {'-'*14:>14}")
        for ir, rv in enumerate(r['r_vals']):
            c  = r['C_r'][ir]   if ir < len(r['C_r'])     else float('nan')
            ce = r['C_r_err'][ir] if ir < len(r['C_r_err']) else float('nan')
            if np.isfinite(c):
                log(f"    {rv:>4}   {c:>+14.6e}   {ce:>14.6e}")
            else:
                log(f"    {rv:>4}   {'N/A':>14}   {'N/A':>14}")

    # ---- Timing ----
    elapsed = time.time() - t_global
    log(f"\n{'='*70}")
    log(f"  Total wall time: {elapsed:.0f}s  ({elapsed/3600:.2f} hours)")
    log(f"{'='*70}")

    # ===============================================================
    # SAVE RESULTS
    # ===============================================================
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'description': ('Mass gap of compact U(1) on FCC and cubic lattices, '
                            'extracted from plaquette-plaquette correlator decay'),
            'g_sq':         float(G_SQ),
            'beta_fcc':     float(BETA_FCC),
            'beta_cubic':   float(BETA_CUBIC),
            'n_bootstrap':  N_BOOTSTRAP,
            'n_ref_plaq':   N_REF_PLAQUETTES,
            'max_pairs_per_shell': MAX_PAIRS_PER_SHELL,
            'm_planck_kg':  M_PLANCK,
            'm_electron_kg': M_ELECTRON,
        },
        'results': {},
    }

    for name, r in all_results.items():
        clean = {}
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                clean[k] = v.tolist()
            elif isinstance(v, (np.floating,)):
                clean[k] = float(v)
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, float) and np.isnan(v):
                clean[k] = None
            elif isinstance(v, list):
                clean[k] = [None if (isinstance(x, float) and np.isnan(x)) else x
                            for x in v]
            else:
                clean[k] = v
        output['results'][name] = clean

    outpath = os.path.join(RESULTS_DIR, 'mass_gap_measurement.json')
    with open(outpath, 'w') as f:
        json.dump(output, f, indent=2)
    log(f"  Saved -> {outpath}")


if __name__ == '__main__':
    main()
