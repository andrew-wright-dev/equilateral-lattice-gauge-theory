#!/usr/bin/env python3
"""
FCC vs Cubic: compact U(1) observables at matched physical coupling.
g^2 = pi^2/108, beta = 2/g^2 = 216/pi^2 ~ 21.89

Measures: <P>, |<L>|, C(r) on both lattices.
Uses vectorised checkerboard MC (no Numba needed).
"""

import numpy as np
import math
import json
import time
import os
import sys
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ===================================================================
# PARAMETERS
# ===================================================================
G_SQ = np.pi**2 / 108
BETA = 216.0 / np.pi**2          # 21.8918...
N_WARMUP = 10000
N_CONFIGS = 500
N_WORKERS = 14
FCC_N = 8                         # 4*8^3 = 2048 nodes
CUBIC_N = 14                      # 14^3  = 2744 nodes
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

# ===================================================================
# LATTICE CONSTRUCTION
# ===================================================================
def _find_node(pos, target, box):
    dx = pos - target
    dx -= box * np.round(dx / box)
    r2 = np.sum(dx**2, axis=1)
    idx = np.argmin(r2)
    return int(idx) if r2[idx] < 0.01 else -1


def build_lattice(lattice_type, N):
    """Build gauge lattice with links, plaquettes, and numpy arrays."""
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

    # -- Links (i<j) --
    link_list, link_idx = [], {}
    for i in range(N_nodes):
        for j in neighbours[i]:
            if i < j:
                idx = len(link_list)
                link_list.append((i, j))
                link_idx[(i, j)] = idx
                link_idx[(j, i)] = idx
    N_links = len(link_list)

    # -- Plaquettes --
    if lattice_type == 'FCC':
        plaq_set, plaquettes = set(), []
        for i in range(N_nodes):
            for j in neighbours[i]:
                if j <= i: continue
                for k in (nb_sets[i] & nb_sets[j]):
                    if k <= j: continue
                    tri = (i, j, k)
                    if tri not in plaq_set:
                        plaq_set.add(tri); plaquettes.append(tri)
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

    # -- Plaquette->link arrays --
    plaq_links_raw = []
    for plaq in plaquettes:
        nodes = list(plaq)
        links = []
        for p in range(len(nodes)):
            a, b = nodes[p], nodes[(p+1) % len(nodes)]
            li = link_idx.get((a, b))
            if li is None: links = []; break
            links.append((li, 1.0 if a < b else -1.0))
        if len(links) == plaq_size:
            plaq_links_raw.append(links)

    N_plaq = len(plaq_links_raw)
    plaq_link_idx = np.zeros((N_plaq, plaq_size), dtype=np.int32)
    plaq_link_sgn = np.zeros((N_plaq, plaq_size), dtype=np.float64)
    for pi, pl in enumerate(plaq_links_raw):
        for k, (li, sign) in enumerate(pl):
            plaq_link_idx[pi, k] = li; plaq_link_sgn[pi, k] = sign

    # -- Link->plaquette arrays --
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
            link_plaq_idx[li, k] = pi; link_plaq_sgn[li, k] = sign

    # -- Link colouring (checkerboard) --
    conflicts = [set() for _ in range(N_links)]
    for pi in range(N_plaq):
        lks = [int(plaq_link_idx[pi, k]) for k in range(plaq_size)]
        for a in range(plaq_size):
            for b in range(a+1, plaq_size):
                conflicts[lks[a]].add(lks[b])
                conflicts[lks[b]].add(lks[a])

    colors = np.full(N_links, -1, dtype=np.int32)
    for li in range(N_links):
        used = {colors[c] for c in conflicts[li] if colors[c] >= 0}
        c = 0
        while c in used: c += 1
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
# VECTORISED MC SWEEP  (checkerboard -- no same-colour links share a plaquette)
# ===================================================================
def mc_sweep(theta, plaq_flux, link_plaq_idx, link_plaq_sgn, link_plaq_cnt,
             beta, step_size, rng, color_batches, batch_masks):
    """One Metropolis sweep, vectorised over each colour batch."""
    n_accept = 0
    max_lp = link_plaq_idx.shape[1]

    for bi, batch in enumerate(color_batches):
        bs = len(batch)
        if bs == 0: continue
        kmask = batch_masks[bi]                          # (bs, max_lp) bool

        b_lpi = link_plaq_idx[batch]                     # (bs, max_lp)
        b_lps = link_plaq_sgn[batch]                     # (bs, max_lp)

        old_flux = plaq_flux[b_lpi]                      # read cached fluxes
        old_S = -beta * np.sum(np.where(kmask, np.cos(old_flux), 0.0), axis=1)

        delta = rng.uniform(-step_size, step_size, bs)

        new_flux = old_flux + b_lps * delta[:, None]
        new_S = -beta * np.sum(np.where(kmask, np.cos(new_flux), 0.0), axis=1)

        dS = new_S - old_S
        accept_prob = np.exp(np.where(dS >= 0, -dS, 0.0))
        accept = (dS < 0) | (rng.random(bs) < accept_prob)
        n_acc = int(np.sum(accept))
        n_accept += n_acc
        if n_acc == 0: continue

        # update theta
        acc_idx = batch[accept]
        theta[acc_idx] += delta[accept]
        theta[acc_idx] = (theta[acc_idx] + np.pi) % (2*np.pi) - np.pi

        # update plaq_flux cache (no index collision within a colour)
        a_lpi = b_lpi[accept]; a_lps = b_lps[accept]
        a_cnt = link_plaq_cnt[batch][accept]; a_d = delta[accept]
        for k in range(max_lp):
            valid = k < a_cnt
            if not np.any(valid): break
            plaq_flux[a_lpi[valid, k]] += a_lps[valid, k] * a_d[valid]

    return n_accept


def init_flux(theta, plaq_link_idx, plaq_link_sgn):
    return np.sum(plaq_link_sgn * theta[plaq_link_idx], axis=1)


# ===================================================================
# MC WORKER
# ===================================================================
def mc_worker(args):
    """Run one MC chain -> list of theta configs."""
    mc_data, beta, n_warm, n_meas, seed = args
    (plaq_link_idx, plaq_link_sgn, link_plaq_idx, link_plaq_sgn,
     link_plaq_cnt, N_links, color_batches) = mc_data

    rng = np.random.RandomState(seed)
    theta = rng.uniform(-np.pi, np.pi, N_links).astype(np.float64)
    plaq_flux = init_flux(theta, plaq_link_idx, plaq_link_sgn)

    max_lp = link_plaq_idx.shape[1]
    batch_masks = [np.arange(max_lp)[None, :] < link_plaq_cnt[b][:, None]
                   for b in color_batches]

    step = 0.5
    for s in range(n_warm):
        na = mc_sweep(theta, plaq_flux, link_plaq_idx, link_plaq_sgn,
                      link_plaq_cnt, beta, step, rng, color_batches, batch_masks)
        if s > 0 and s % 200 == 0:
            acc = na / N_links
            if acc > 0.55: step *= 1.05
            elif acc < 0.45: step *= 0.95

    configs = []
    for m in range(n_meas):
        na = mc_sweep(theta, plaq_flux, link_plaq_idx, link_plaq_sgn,
                      link_plaq_cnt, beta, step, rng, color_batches, batch_masks)
        configs.append(theta.copy())

    return configs, float(step), float(na / N_links)


# ===================================================================
# POLYAKOV LOOP PATHS
# ===================================================================
def build_polyakov_paths(lat):
    """Polyakov loop paths wrapping in z."""
    pos, box = lat['pos'], lat['box']
    link_idx = lat['link_idx']
    N_nodes = lat['N_nodes']
    tree = cKDTree(pos, boxsize=box)

    if lat['lattice_type'] == 'Cubic':
        N = int(round(box))
        pm = {}
        for i, p in enumerate(pos):
            pm[(int(round(p[0])), int(round(p[1])), int(round(p[2])))] = i
        paths = []
        for x in range(N):
            for y in range(N):
                plinks, psigns = [], []
                for z in range(N):
                    i, j = pm[(x,y,z)], pm[(x,y,(z+1)%N)]
                    li = link_idx.get((i,j))
                    if li is None: li = link_idx.get((j,i))
                    if li is None: break
                    plinks.append(li)
                    psigns.append(1.0 if i < j else -1.0)
                if len(plinks) == N:
                    paths.append((plinks, psigns))
        path_len = N
    else:  # FCC zig-zag in z
        N = int(round(box))
        d1, d2 = np.array([0.5, 0, 0.5]), np.array([-0.5, 0, 0.5])
        path_len = 2 * N
        starts = [i for i in range(N_nodes) if pos[i, 2] < 0.01]
        paths = []
        for s in starts:
            plinks, psigns = [], []
            cur = s; ok = True
            for step in range(path_len):
                d = d1 if step % 2 == 0 else d2
                tgt = (pos[cur] + d) % box
                dist, nxt = tree.query(tgt)
                if dist > 0.15: ok = False; break
                li = link_idx.get((cur, nxt))
                if li is None: li = link_idx.get((nxt, cur))
                if li is None: ok = False; break
                plinks.append(li)
                psigns.append(1.0 if cur < nxt else -1.0)
                cur = nxt
            if ok and cur == s and len(plinks) == path_len:
                paths.append((plinks, psigns))

    if not paths: return None
    n_paths = len(paths)
    pli = np.zeros((n_paths, path_len), dtype=np.int32)
    pls = np.zeros((n_paths, path_len), dtype=np.float64)
    for p, (lk, sg) in enumerate(paths):
        for s in range(path_len):
            pli[p, s] = lk[s]; pls[p, s] = sg[s]
    return pli, pls, n_paths, path_len


# ===================================================================
# PLAQUETTE CENTRES & CORRELATOR PAIRS
# ===================================================================
def compute_plaq_centres(lat):
    pos, box = lat['pos'], lat['box']
    ll = lat['link_list']
    pli = lat['plaq_link_idx']
    ps = lat['plaq_size']
    Np = lat['N_plaq']
    centres = np.zeros((Np, 3))
    for pi in range(Np):
        nodes = set()
        for k in range(ps):
            a, b = ll[int(pli[pi, k])]
            nodes.add(a); nodes.add(b)
        nodes = sorted(nodes)
        ref = pos[nodes[0]]
        pts = [ref.copy()]
        for n in nodes[1:]:
            dx = pos[n] - ref
            dx -= box * np.round(dx / box)
            pts.append(ref + dx)
        centres[pi] = np.mean(pts, axis=0) % box
    return centres


def build_corr_pairs(centres, box, n_ref=500, max_r=5):
    Np = len(centres)
    n_ref = min(n_ref, Np)
    rng = np.random.RandomState(12345)
    refs = rng.choice(Np, n_ref, replace=False) if Np > n_ref else np.arange(Np)
    tree = cKDTree(centres, boxsize=box)
    bins = {r: ([], []) for r in range(1, max_r+1)}
    for ri in refs:
        nbs = tree.query_ball_point(centres[ri], max_r + 0.5)
        nb_arr = np.array([j for j in nbs if j != int(ri)], dtype=np.int32)
        if len(nb_arr) == 0: continue
        dx = centres[nb_arr] - centres[ri]
        dx -= box * np.round(dx / box)
        dists = np.sqrt(np.sum(dx**2, axis=1))
        for r in range(1, max_r+1):
            mask = np.abs(dists - r) <= 0.5
            tgts = nb_arr[mask]
            if len(tgts):
                bins[r][0].extend([int(ri)] * len(tgts))
                bins[r][1].extend(tgts.tolist())
    return {r: (np.array(a, dtype=np.int32), np.array(b, dtype=np.int32))
            for r, (a, b) in bins.items()}


# ===================================================================
# OBSERVABLES
# ===================================================================
def measure(theta, plaq_link_idx, plaq_link_sgn, poly_paths, pair_bins):
    flux = np.sum(plaq_link_sgn * theta[plaq_link_idx], axis=1)
    pv = np.cos(flux)
    avg_p = float(np.mean(pv))

    if poly_paths is not None:
        pli, pls, _, _ = poly_paths
        phases = np.sum(pls * theta[pli], axis=1)
        poly = float(abs(np.mean(np.exp(1j * phases))))
    else:
        poly = 0.0

    corr = {}
    for r, (pa, pb) in pair_bins.items():
        corr[r] = float(np.mean(pv[pa] * pv[pb]) - avg_p**2) if len(pa) else 0.0
    return avg_p, poly, corr


# ===================================================================
# MAIN
# ===================================================================
def main():
    t_start = time.time()
    log("=" * 65)
    log("FCC vs CUBIC -- COMPACT U(1) AT MATCHED COUPLING")
    log(f"g^2 = pi^2/108 = {G_SQ:.6f},  beta = 2/g^2 = {BETA:.4f}")
    log(f"Warmup {N_WARMUP},  Configs {N_CONFIGS},  Workers {N_WORKERS}")
    log("=" * 65)

    os.makedirs(os.path.join(SCRIPT_DIR, 'results'), exist_ok=True)
    results = {}

    for ltype, Nlat in [('FCC', FCC_N), ('Cubic', CUBIC_N)]:
        log(f"\n{'='*65}")
        log(f"  {ltype}  N={Nlat}")
        log(f"{'='*65}")

        t0 = time.time()
        lat = build_lattice(ltype, Nlat)
        log(f"Built: {lat['N_nodes']} nodes, {lat['N_links']} links, "
            f"{lat['N_plaq']} plaq (size {lat['plaq_size']}), "
            f"{lat['n_colors']} colours  [{time.time()-t0:.1f}s]")

        t0 = time.time()
        poly = build_polyakov_paths(lat)
        np_ = poly[2] if poly else 0
        log(f"Polyakov paths: {np_} (length {poly[3] if poly else 0})  [{time.time()-t0:.1f}s]")

        t0 = time.time()
        pc = compute_plaq_centres(lat)
        pb = build_corr_pairs(pc, lat['box'])
        for r in range(1, 6):
            log(f"  r={r}: {len(pb[r][0]):>7} pairs")
        log(f"Correlator setup  [{time.time()-t0:.1f}s]")

        # -- MC --
        nw = int(np.ceil(N_CONFIGS / N_WORKERS))
        mc_data = (lat['plaq_link_idx'], lat['plaq_link_sgn'],
                   lat['link_plaq_idx'], lat['link_plaq_sgn'],
                   lat['link_plaq_cnt'], lat['N_links'], lat['color_batches'])
        args = [(mc_data, BETA, N_WARMUP, nw, s*1000+42)
                for s in range(N_WORKERS)]

        log(f"MC: {N_WORKERS} chains x ({N_WARMUP}+{nw}) sweeps ...")
        t0 = time.time()
        with Pool(N_WORKERS) as pool:
            wres = pool.map(mc_worker, args)
        tmc = time.time() - t0

        configs = []
        for c, _, _ in wres: configs.extend(c)
        configs = configs[:N_CONFIGS]
        log(f"MC done: {tmc:.0f}s,  step={np.mean([w[1] for w in wres]):.4f},  "
            f"acc={np.mean([w[2] for w in wres]):.1%}")

        # -- Measure --
        t0 = time.time()
        plaqs, polys = [], []
        corrs = {r: [] for r in range(1, 6)}
        for theta in configs:
            ap, pv, cr = measure(theta, lat['plaq_link_idx'],
                                 lat['plaq_link_sgn'], poly, pb)
            plaqs.append(ap); polys.append(pv)
            for r in range(1, 6): corrs[r].append(cr[r])
        log(f"Measured {len(configs)} configs  [{time.time()-t0:.1f}s]")

        pm = np.mean(plaqs); pe = np.std(plaqs)/np.sqrt(len(plaqs))
        lm = np.mean(polys); le = np.std(polys)/np.sqrt(len(polys))
        cr_res = {}
        for r in range(1, 6):
            c = np.array(corrs[r])
            cr_res[r] = {'mean': float(np.mean(c)),
                         'err': float(np.std(c)/np.sqrt(len(c)))}

        # fit xi
        rv = list(range(1, 6))
        cv = [cr_res[r]['mean'] for r in rv]
        xi, xi_err = None, None
        pos_mask = [c > 0 for c in cv]
        if sum(pos_mask) >= 2:
            try:
                rf = [rv[i] for i in range(5) if pos_mask[i]]
                cf = [cv[i] for i in range(5) if pos_mask[i]]
                popt, pcov = curve_fit(lambda r, A, x: A*np.exp(-np.array(r)/x),
                                       rf, cf, p0=[cf[0], 1.0], maxfev=5000)
                xi = float(abs(popt[1]))
                xi_err = float(np.sqrt(max(pcov[1, 1], 0)))
            except Exception:
                pass

        log(f"\n  <P>   = {pm:.6f} +- {pe:.6f}")
        log(f"  |<L>| = {lm:.6f} +- {le:.6f}")
        log(f"  xi     = {xi:.3f} +- {xi_err:.3f}" if xi else "  xi     = N/A")
        for r in range(1, 6):
            log(f"  C({r})  = {cr_res[r]['mean']:>11.4e} +- {cr_res[r]['err']:.4e}")

        results[ltype] = {
            'N': Nlat, 'N_nodes': lat['N_nodes'], 'N_links': lat['N_links'],
            'N_plaq': lat['N_plaq'], 'plaq_size': lat['plaq_size'],
            'n_poly_paths': np_, 'n_colors': lat['n_colors'],
            'plaq_mean': float(pm), 'plaq_err': float(pe),
            'poly_mean': float(lm), 'poly_err': float(le),
            'xi': xi, 'xi_err': xi_err,
            'correlator': {str(r): cr_res[r] for r in range(1, 6)},
            'mc_time_s': tmc,
            'step_size': float(np.mean([w[1] for w in wres])),
            'acceptance': float(np.mean([w[2] for w in wres])),
        }

    # ===============================================================
    # COMPARISON TABLE
    # ===============================================================
    log(f"\n{'='*80}")
    log(f" COMPARISON TABLE -- beta = {BETA:.4f}  (g^2 = pi^2/108)")
    log(f"{'='*80}\n")

    f, c = results.get('FCC', {}), results.get('Cubic', {})
    if f and c:
        def sig(m1, e1, m2, e2):
            d = m1 - m2
            s = np.sqrt(e1**2 + e2**2)
            return d, s, abs(d)/s if s > 0 else 0.0

        hdr = (f"{'Observable':>12} | {'FCC (N=8, 2048 nodes)':>24} | "
               f"{'Cubic (N=14, 2744 nodes)':>24} | {'D':>12} | {'Signif.':>8}")
        log(hdr)
        log("-" * len(hdr))

        d, s, n = sig(f['plaq_mean'], f['plaq_err'], c['plaq_mean'], c['plaq_err'])
        log(f"{'<P>':>12} | {f['plaq_mean']:.6f} +- {f['plaq_err']:.6f}   | "
            f"{c['plaq_mean']:.6f} +- {c['plaq_err']:.6f}   | {d:>+12.6f} | {n:>6.1f}s")

        d, s, n = sig(f['poly_mean'], f['poly_err'], c['poly_mean'], c['poly_err'])
        log(f"{'|<L>|':>12} | {f['poly_mean']:.6f} +- {f['poly_err']:.6f}   | "
            f"{c['poly_mean']:.6f} +- {c['poly_err']:.6f}   | {d:>+12.6f} | {n:>6.1f}s")

        if f.get('xi') is not None and c.get('xi') is not None:
            d, s, n = sig(f['xi'], f['xi_err'] or 0, c['xi'], c['xi_err'] or 0)
            log(f"{'xi':>12} | {f['xi']:>8.4f} +- {(f['xi_err'] or 0):.4f}          | "
                f"{c['xi']:>8.4f} +- {(c['xi_err'] or 0):.4f}          | {d:>+12.4f} | {n:>6.1f}s")

        log(f"\n{'Correlator C(r)':>20}")
        log(f"{'r':>5} | {'FCC':>24} | {'Cubic':>24} | {'Signif.':>8}")
        log("-" * 70)
        for r in range(1, 6):
            fc, cc = f['correlator'][str(r)], c['correlator'][str(r)]
            d, s, n = sig(fc['mean'], fc['err'], cc['mean'], cc['err'])
            log(f"{r:>5} | {fc['mean']:>13.4e} +- {fc['err']:.4e} | "
                f"{cc['mean']:>13.4e} +- {cc['err']:.4e} | {n:>6.1f}s")

        # -- Summary --
        log(f"\n{'='*80}")
        log(" KEY QUESTION: Do any observables differ by > 3s?")
        log(f"{'='*80}")
        sigs = []
        d, _, n = sig(f['plaq_mean'], f['plaq_err'], c['plaq_mean'], c['plaq_err'])
        sigs.append(('<P>', n, d))
        d, _, n = sig(f['poly_mean'], f['poly_err'], c['poly_mean'], c['poly_err'])
        sigs.append(('|<L>|', n, d))
        if f.get('xi') is not None and c.get('xi') is not None:
            d, _, n = sig(f['xi'], f['xi_err'] or 0, c['xi'], c['xi_err'] or 0)
            sigs.append(('xi', n, d))
        for r in range(1, 6):
            fc, cc = f['correlator'][str(r)], c['correlator'][str(r)]
            d, _, n = sig(fc['mean'], fc['err'], cc['mean'], cc['err'])
            sigs.append((f'C({r})', n, d))

        sig3 = [(name, n, d) for name, n, d in sigs if n > 3]
        if sig3:
            log(f"\nYES -- {len(sig3)} observable(s) differ above 3s:")
            for name, n, d in sorted(sig3, key=lambda x: -x[1]):
                log(f"  {name:>8}: D = {d:+.6f},  {n:.1f}s")
            log("\nThese constitute testable predictions distinguishing FCC from cubic.")
        else:
            mx = max(sigs, key=lambda x: x[1])
            log(f"\nNO -- no observable exceeds 3s. Largest: {mx[0]} at {mx[1]:.1f}s")

    elapsed = time.time() - t_start
    log(f"\nTotal wall time: {elapsed:.0f}s")

    # -- Save --
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'g_sq': float(G_SQ), 'beta': float(BETA),
            'n_warmup': N_WARMUP, 'n_configs': N_CONFIGS,
            'n_workers': N_WORKERS,
            'fcc_N': FCC_N, 'cubic_N': CUBIC_N,
        },
        'results': results,
    }
    out = os.path.join(SCRIPT_DIR, 'results', 'fcc_vs_cubic_observables.json')
    with open(out, 'w') as fh:
        json.dump(output, fh, indent=2)
    log(f"Saved -> {out}")


if __name__ == '__main__':
    main()
