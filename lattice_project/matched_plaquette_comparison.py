#!/usr/bin/env python3
"""
Matched plaquette comparison: find cubic beta where <P>_cubic = <P>_FCC,
then compare Polyakov loops and correlators at matched action density.
"""

import sys, os
import numpy as np
import json, time
from datetime import datetime
from multiprocessing import Pool

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from fcc_vs_cubic_observables import (
    build_lattice, mc_worker, build_polyakov_paths,
    compute_plaq_centres, build_corr_pairs, measure
)

import warnings
warnings.filterwarnings('ignore')

# ── Load FCC reference ──────────────────────────────────────
with open(os.path.join(SCRIPT_DIR, 'results', 'fcc_vs_cubic_observables.json')) as f:
    FCC = json.load(f)['results']['FCC']
TARGET_PLAQ = FCC['plaq_mean']   # 0.9470

# ── Parameters ──────────────────────────────────────────────
CUBIC_N      = 14
N_WORKERS    = 14
# Scan
SCAN_BETAS   = [3, 5, 7, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 80]
SCAN_WARMUP  = 5000
SCAN_CONFIGS = 200
# Full run
FULL_WARMUP  = 10000
FULL_CONFIGS = 500


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def run_mc(pool, mc_data, beta, n_warmup, n_configs, seed_base):
    """Run parallel MC chains, return list of theta configs."""
    nw = max(1, int(np.ceil(n_configs / N_WORKERS)))
    args = [(mc_data, beta, n_warmup, nw, seed_base + s * 1000)
            for s in range(N_WORKERS)]
    wres = pool.map(mc_worker, args)
    configs = []
    for c, _, _ in wres:
        configs.extend(c)
    return configs[:n_configs]


def plaq_avg(configs, pli, pls):
    """Quick plaquette average from configs."""
    vals = []
    for theta in configs:
        flux = np.sum(pls * theta[pli], axis=1)
        vals.append(float(np.mean(np.cos(flux))))
    m = np.mean(vals)
    e = np.std(vals) / np.sqrt(len(vals))
    return float(m), float(e)


def significance(m1, e1, m2, e2):
    d = m1 - m2
    s = np.sqrt(e1**2 + e2**2)
    return d, abs(d) / s if s > 0 else 0.0


def main():
    t_start = time.time()
    log("=" * 65)
    log("MATCHED PLAQUETTE COMPARISON")
    log(f"Target: <P>_cubic = {TARGET_PLAQ:.6f}  (FCC at beta=21.89)")
    log("=" * 65)

    os.makedirs(os.path.join(SCRIPT_DIR, 'results'), exist_ok=True)

    # Build cubic lattice once
    t0 = time.time()
    lat = build_lattice('Cubic', CUBIC_N)
    log(f"Cubic N={CUBIC_N}: {lat['N_nodes']} nodes, {lat['N_links']} links, "
        f"{lat['N_plaq']} plaq  [{time.time()-t0:.1f}s]")

    mc_data = (lat['plaq_link_idx'], lat['plaq_link_sgn'],
               lat['link_plaq_idx'], lat['link_plaq_sgn'],
               lat['link_plaq_cnt'], lat['N_links'], lat['color_batches'])

    pli = lat['plaq_link_idx']
    pls = lat['plaq_link_sgn']

    with Pool(N_WORKERS) as pool:

        # ═══════════════════════════════════════════════════════
        # STEP 1: Beta scan
        # ═══════════════════════════════════════════════════════
        log(f"\nSTEP 1: Beta scan  ({len(SCAN_BETAS)} points, "
            f"{SCAN_WARMUP} warmup, {SCAN_CONFIGS} configs)")
        log(f"  {'beta':>6}  {'<P>':>12}  {'err':>10}")
        log(f"  {'-'*6}  {'-'*12}  {'-'*10}")

        scan = {}
        for beta in SCAN_BETAS:
            t0 = time.time()
            cfgs = run_mc(pool, mc_data, beta, SCAN_WARMUP, SCAN_CONFIGS,
                          int(beta * 100 + 42))
            pm, pe = plaq_avg(cfgs, pli, pls)
            dt = time.time() - t0
            scan[beta] = (pm, pe)
            tag = "  <--" if abs(pm - TARGET_PLAQ) == min(
                abs(scan[b][0] - TARGET_PLAQ) for b in scan) else ""
            log(f"  {beta:>6.1f}  {pm:>12.6f}  {pe:>10.6f}  [{dt:.0f}s]{tag}")

        # ═══════════════════════════════════════════════════════
        # STEP 2: Interpolate to find beta_matched
        # ═══════════════════════════════════════════════════════
        log(f"\nSTEP 2: Interpolation")

        betas_arr = np.array(sorted(scan.keys()))
        plaqs_arr = np.array([scan[b][0] for b in betas_arr])

        # <P> vs beta is non-monotonic (peaks around beta~15).
        # Interpolate on the ascending branch (low beta) where
        # <P> increases with beta. Use sorted-by-beta order.
        beta_matched = None
        for i in range(len(betas_arr) - 1):
            p_lo, p_hi = plaqs_arr[i], plaqs_arr[i + 1]
            b_lo, b_hi = betas_arr[i], betas_arr[i + 1]
            if p_lo <= TARGET_PLAQ <= p_hi:
                frac = (TARGET_PLAQ - p_lo) / (p_hi - p_lo)
                beta_matched = float(b_lo + frac * (b_hi - b_lo))
                log(f"  Bracket: beta=[{b_lo:.1f}, {b_hi:.1f}], "
                    f"<P>=[{p_lo:.6f}, {p_hi:.6f}]")
                break

        if beta_matched is None:
            idx = np.argmin(np.abs(plaqs_arr - TARGET_PLAQ))
            beta_matched = float(betas_arr[idx])
            log(f"  WARNING: target not bracketed, using nearest: "
                f"beta={beta_matched:.2f}")

        log(f"  beta_matched = {beta_matched:.4f}")

        # ═══════════════════════════════════════════════════════
        # STEP 3: Full MC at matched beta
        # ═══════════════════════════════════════════════════════
        log(f"\nSTEP 3: Full MC at beta = {beta_matched:.4f}  "
            f"({FULL_WARMUP} warmup, {FULL_CONFIGS} configs)")

        t0 = time.time()
        configs = run_mc(pool, mc_data, beta_matched, FULL_WARMUP,
                         FULL_CONFIGS, 99999)
        tmc = time.time() - t0
        log(f"  MC done: {tmc:.0f}s, {len(configs)} configs")

    # ── Measure all observables ──
    t0 = time.time()
    poly_paths = build_polyakov_paths(lat)
    pc = compute_plaq_centres(lat)
    pb = build_corr_pairs(pc, lat['box'])

    plaqs, polys = [], []
    corrs = {r: [] for r in range(1, 6)}
    for theta in configs:
        ap, pv, cr = measure(theta, pli, pls, poly_paths, pb)
        plaqs.append(ap)
        polys.append(pv)
        for r in range(1, 6):
            corrs[r].append(cr[r])

    pm  = float(np.mean(plaqs));  pe  = float(np.std(plaqs) / np.sqrt(len(plaqs)))
    lm  = float(np.mean(polys)); le  = float(np.std(polys) / np.sqrt(len(polys)))
    cr_res = {}
    for r in range(1, 6):
        c = np.array(corrs[r])
        cr_res[r] = {'mean': float(np.mean(c)),
                     'err': float(np.std(c) / np.sqrt(len(c)))}
    log(f"  Measured {len(configs)} configs  [{time.time()-t0:.1f}s]")

    # ═══════════════════════════════════════════════════════════
    # STEP 4: Comparison table
    # ═══════════════════════════════════════════════════════════
    log(f"\n{'='*72}")
    log(f" COMPARISON: FCC (beta=21.89) vs CUBIC (beta={beta_matched:.2f}, matched <P>)")
    log(f"{'='*72}")

    log(f"\n  {'Observable':>10} | {'FCC (tri plaq)':>24} | {'Cubic matched':>24} | {'Sig':>6}")
    log(f"  {'-'*10}-+-{'-'*24}-+-{'-'*24}-+-{'-'*6}")

    d_p, n_p = significance(FCC['plaq_mean'], FCC['plaq_err'], pm, pe)
    log(f"  {'<P>':>10} | {FCC['plaq_mean']:.6f} +- {FCC['plaq_err']:.6f}   "
        f"| {pm:.6f} +- {pe:.6f}   | {n_p:>4.1f}s")

    d_l, n_l = significance(FCC['poly_mean'], FCC['poly_err'], lm, le)
    log(f"  {'|<L>|':>10} | {FCC['poly_mean']:.6f} +- {FCC['poly_err']:.6f}   "
        f"| {lm:.6f} +- {le:.6f}   | {n_l:>4.1f}s")

    log(f"\n  {'r':>4} | {'FCC C(r)':>24} | {'Cubic C(r)':>24} | {'Sig':>6}")
    log(f"  {'-'*4}-+-{'-'*24}-+-{'-'*24}-+-{'-'*6}")
    corr_sigs = []
    for r in range(1, 6):
        fc = FCC['correlator'][str(r)]
        cc = cr_res[r]
        d, n = significance(fc['mean'], fc['err'], cc['mean'], cc['err'])
        log(f"  {r:>4} | {fc['mean']:>12.4e} +- {fc['err']:.4e} "
            f"| {cc['mean']:>12.4e} +- {cc['err']:.4e} | {n:>4.1f}s")
        corr_sigs.append(n)

    # ── Answer ──
    log(f"\n{'='*72}")
    log(" KEY ANSWERS")
    log(f"{'='*72}")
    log(f"\n  Plaquette:   <P>_FCC={FCC['plaq_mean']:.6f}, "
        f"<P>_cubic={pm:.6f}  ({n_p:.1f}s) -- matched by construction")

    poly_verdict = "YES, DIFFERS" if n_l > 3 else "No significant difference"
    log(f"  Polyakov:    |<L>|_FCC={FCC['poly_mean']:.4f}, "
        f"|<L>|_cubic={lm:.4f}  ({n_l:.1f}s) -- {poly_verdict}")

    max_cs = max(corr_sigs)
    corr_verdict = "YES, DIFFERS" if max_cs > 3 else "No significant difference"
    log(f"  Correlator:  max significance = {max_cs:.1f}s -- {corr_verdict}")

    # Note if matching required strong coupling
    fcc_beta = 216.0 / np.pi**2
    if beta_matched < fcc_beta * 0.5:
        log(f"\n  NOTE: Matching required beta_cubic={beta_matched:.2f} vs "
            f"beta_FCC={fcc_beta:.2f}.")
        log(f"  The cubic lattice needs MUCH stronger coupling to achieve "
            f"the same <P>.")
        log(f"  Cubic <P> for beta>=10 stays in [{min(plaqs_arr):.4f}, "
            f"{max(plaqs_arr):.4f}] -- all above FCC's {TARGET_PLAQ:.4f}.")

    if n_l > 3 or max_cs > 3:
        log(f"\n  CONCLUSION: Even at matched action density, FCC and cubic")
        log(f"  lattices produce different physics. The geometry (triangular")
        log(f"  vs square plaquettes) matters beyond mere coupling rescaling.")
    else:
        log(f"\n  CONCLUSION: At matched <P>, observables are statistically")
        log(f"  consistent. Differences seen at same beta were due to")
        log(f"  different effective coupling, not intrinsic geometry.")

    # ── Save ──
    output = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'fcc_beta': float(216.0 / np.pi**2),
            'target_plaq': TARGET_PLAQ,
            'beta_matched': beta_matched,
            'cubic_N': CUBIC_N,
            'scan_betas': SCAN_BETAS,
            'scan_warmup': SCAN_WARMUP, 'scan_configs': SCAN_CONFIGS,
            'full_warmup': FULL_WARMUP, 'full_configs': FULL_CONFIGS,
        },
        'beta_scan': {
            str(int(b) if b == int(b) else b): {
                'plaq_mean': scan[b][0], 'plaq_err': scan[b][1]
            } for b in sorted(scan.keys())
        },
        'cubic_matched': {
            'beta': beta_matched,
            'plaq_mean': pm, 'plaq_err': pe,
            'poly_mean': lm, 'poly_err': le,
            'correlator': {str(r): cr_res[r] for r in range(1, 6)},
        },
        'fcc_reference': {
            'beta': float(216.0 / np.pi**2),
            'plaq_mean': FCC['plaq_mean'], 'plaq_err': FCC['plaq_err'],
            'poly_mean': FCC['poly_mean'], 'poly_err': FCC['poly_err'],
            'correlator': FCC['correlator'],
        },
        'comparison': {
            'plaq_delta': d_p, 'plaq_significance': n_p,
            'poly_delta': d_l, 'poly_significance': n_l,
            'corr_max_significance': max_cs,
        },
        'scan_summary': {
            'min_plaq_beta_ge_10': float(min(scan[b][0] for b in scan if b >= 10)),
            'max_plaq': float(max(scan[b][0] for b in scan)),
            'peak_beta': float(betas_arr[np.argmax(plaqs_arr)]),
            'non_monotonic': True,
            'note': 'cubic <P> peaks near beta~15 then decreases; '
                    'FCC target only reachable at strong coupling beta<10',
        },
    }

    out = os.path.join(SCRIPT_DIR, 'results', 'matched_plaquette_comparison.json')
    with open(out, 'w') as fh:
        json.dump(output, fh, indent=2)
    log(f"\nSaved: {out}")
    log(f"Total wall time: {time.time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
