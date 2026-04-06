#!/usr/bin/env python3
"""
Comprehensive analysis of Phase 3 vector field results.
- Cross-run validation
- Ratio matching (4 targets)
- Non-uniform spacing analysis (CV)
- Koide formula check
- Per-component mode classification (spin-0 vs spin-1)
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
from itertools import combinations
import json
import time
import os
from datetime import datetime


# ── Config ────────────────────────────────────────────────────────────────

TARGET_RATIOS = {
    "down/up": 2.136,
    "Higgs/W": 1.556,
    "bottom/charm": 3.266,
    "inv_muon/pion": 1.321,
}
KOIDE_TARGET = 2.0 / 3.0
NODE_THRESHOLD = 0.10
DT = 0.005
FFT_N = 16384


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Part 1: Analyse existing results ─────────────────────────────────────

def analyse_existing_results():
    """Load phase3_vector_results.json and do full analysis."""
    log("=" * 70)
    log("PHASE 3 VECTOR FIELD — COMPREHENSIVE ANALYSIS")
    log("=" * 70)

    with open("results/phase3_vector_results.json") as f:
        data = json.load(f)

    scan = data["parameter_scan"]
    meta = data["metadata"]

    log(f"Lattice: N={meta['lattice_N']}, {meta['total_nodes']:,} nodes, "
        f"field={meta['field_type']}")
    log(f"Damping: {meta['damping']}, dt={meta['dt']}, steps={meta['total_steps']}")
    log(f"Elapsed: {meta.get('elapsed_hours', '?')} hours")

    ok_combos = [r for r in scan if r.get("status") == "ok"]
    unstable_combos = [r for r in scan if r.get("status") != "ok"]

    log(f"\nStable combos: {len(ok_combos)} / {len(scan)}")
    log(f"Unstable combos: {len(unstable_combos)}")

    # Count total successful runs
    total_ok_runs = sum(r.get("n_ok_runs", 0) for r in ok_combos)
    log(f"Total successful runs: {total_ok_runs}")

    # ── Per-combo analysis ──
    log(f"\n{'='*70}")
    log("PER-COMBO RESULTS")
    log(f"{'='*70}")

    all_combo_data = []

    for r in ok_combos:
        lam = r["lambda"]
        mu = r["mu"]
        modes = r.get("stable_modes", [])
        freqs = sorted([m["frequency"] for m in modes])
        n_modes = len(freqs)

        # Spacing analysis
        spacing = _analyse_spacing(freqs)

        # Ratio matching (all pairs within 10%)
        matches = _score_ratios_detailed(freqs)
        score = sum(1.0 / max(m["error"], 0.0001) for m in matches)

        # Koide check
        koide = _check_koide(freqs)

        log(f"\nlam={lam:>7}, mu={mu:>6}: {n_modes} stable modes, "
            f"{r.get('n_ok_runs', 0)} OK runs")

        if n_modes > 0:
            log(f"  Freq range: {freqs[0]:.4f} – {freqs[-1]:.4f}, "
                f"max ratio: {freqs[-1]/freqs[0]:.3f}")
        if spacing.get("spacing_cv") is not None:
            log(f"  Spacing CV: {spacing['spacing_cv']:.3f} "
                f"({'STRUCTURED' if spacing.get('has_structure') else 'uniform'})")
            log(f"  Mean spacing: {spacing['mean_spacing']:.4f}, "
                f"std: {spacing['std_spacing']:.4f}")

        if matches:
            log(f"  Ratio matches ({len(matches)}):")
            for m in matches:
                log(f"    {m['name']:>20s}: target={m['target']:.3f}  "
                    f"measured={m['measured']:.4f}  "
                    f"error={m['error']:.4%}  "
                    f"f1={m['f1']:.4f} f2={m['f2']:.4f}")
        else:
            log(f"  No ratio matches within 10%")

        if koide:
            log(f"  Koide triplets ({len(koide)} within 1%):")
            for k in koide[:3]:
                log(f"    ({k['f1']:.4f}, {k['f2']:.4f}, {k['f3']:.4f}) "
                    f"-> K={k['koide']:.6f}  err={k['error']:.6f}")

        all_combo_data.append({
            "lambda": lam, "mu": mu,
            "n_modes": n_modes,
            "freqs": freqs,
            "spacing": spacing,
            "matches": matches,
            "score": score,
            "koide": koide,
        })

    # ── Summary table ──
    log(f"\n{'='*70}")
    log("SUMMARY TABLE")
    log(f"{'='*70}")
    log(f"{'lam':>8} {'mu':>6} {'modes':>6} {'range':>14} {'CV':>6} "
        f"{'struct':>7} {'matches':>8} {'score':>8} {'koide':>6}")
    log("-" * 85)

    for cd in sorted(all_combo_data, key=lambda x: x["score"], reverse=True):
        rng = f"{cd['freqs'][0]:.3f}-{cd['freqs'][-1]:.3f}" if cd["freqs"] else "n/a"
        cv = cd["spacing"].get("spacing_cv", 0)
        struct = "YES" if cd["spacing"].get("has_structure") else "no"
        log(f"{cd['lambda']:>8} {cd['mu']:>6} {cd['n_modes']:>6} {rng:>14} "
            f"{cv:>6.3f} {struct:>7} {len(cd['matches']):>8} "
            f"{cd['score']:>8.1f} {len(cd['koide']):>6}")

    # ── Best ratio matches across ALL combos ──
    log(f"\n{'='*70}")
    log("BEST RATIO MATCHES ACROSS ALL PARAMETER SETS")
    log(f"{'='*70}")

    best_per_target = {}
    for cd in all_combo_data:
        for m in cd["matches"]:
            name = m["name"]
            if name not in best_per_target or m["error"] < best_per_target[name]["error"]:
                best_per_target[name] = {**m, "lambda": cd["lambda"], "mu": cd["mu"]}

    for name in ["down/up", "Higgs/W", "bottom/charm", "inv_muon/pion"]:
        if name in best_per_target:
            m = best_per_target[name]
            log(f"  {name:>20s}: {m['measured']:.6f} (target {m['target']:.3f}) "
                f"error={m['error']:.4%}  "
                f"at lam={m['lambda']}, mu={m['mu']}  "
                f"f1={m['f1']:.4f} f2={m['f2']:.4f}")
        else:
            log(f"  {name:>20s}: NOT FOUND within 10%")

    # ── Cross-validation: do the same modes appear across different parameter sets? ──
    log(f"\n{'='*70}")
    log("CROSS-PARAMETER VALIDATION")
    log(f"{'='*70}")
    log("Modes that appear across multiple (lambda, mu) combos are lattice-intrinsic.")

    all_freqs_flat = []
    for cd in all_combo_data:
        for f in cd["freqs"]:
            all_freqs_flat.append((f, cd["lambda"], cd["mu"]))
    all_freqs_flat.sort()

    if all_freqs_flat:
        # Cluster across combos
        clusters = []
        cur = [all_freqs_flat[0]]
        for i in range(1, len(all_freqs_flat)):
            center = np.mean([e[0] for e in cur])
            if abs(all_freqs_flat[i][0] - center) / max(center, 1e-10) < 0.01:
                cur.append(all_freqs_flat[i])
            else:
                clusters.append(cur)
                cur = [all_freqs_flat[i]]
        clusters.append(cur)

        universal = []
        for cl in clusters:
            combos_with = set((e[1], e[2]) for e in cl)
            n_combos = len(combos_with)
            avg_f = np.mean([e[0] for e in cl])
            if n_combos >= 2:
                universal.append((avg_f, n_combos))

        log(f"  Modes appearing in >=2 combos: {len(universal)}")
        for f, nc in sorted(universal):
            tag = "UNIVERSAL" if nc >= len(ok_combos) * 0.7 else ""
            log(f"    f={f:.6f}  combos={nc}/{len(ok_combos)}  {tag}")

    return all_combo_data


# ── Part 2: Per-component mode classification ────────────────────────────

def run_component_analysis(best_combos, n_best=3):
    """
    Re-run FFT on best combos with per-component tracking.
    Classifies modes as:
      - ALL 3 components: spin-1 (vector boson: photon/W/Z-like)
      - 1 component only: spin-0 (scalar boson: Higgs-like)
      - 2 components: mixed/partially polarised
    """
    log(f"\n{'='*70}")
    log("PER-COMPONENT MODE CLASSIFICATION (spin-0 vs spin-1)")
    log(f"{'='*70}")

    # Pick top combos by score
    top = sorted(best_combos, key=lambda x: x["score"], reverse=True)[:n_best]

    if not top or all(c["n_modes"] == 0 for c in top):
        log("No stable modes to classify.")
        return []

    # Build lattice
    N = 50
    log(f"Building N={N} lattice for per-component analysis...")
    a = 1.0
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
    positions = np.vstack([origins + b for b in basis])
    N_nodes = len(positions)
    box = N * a

    tree = cKDTree(positions, boxsize=box)
    nn_dist = a / np.sqrt(2)
    all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)
    nb_lists = []
    for i in range(N_nodes):
        nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
        nb_lists.append(nbs)

    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
    for i in range(N_nodes):
        L[i, i] = -len(nb_lists[i])
        for j in nb_lists[i]:
            L[i, j] = 1.0
    L = csr_matrix(L)
    log(f"Lattice ready: {N_nodes:,} nodes, nnz={L.nnz:,}")

    M = 400
    rng = np.random.default_rng(42)
    interior = [i for i in range(N_nodes) if len(nb_lists[i]) == 12]
    sample_idx = np.array(rng.choice(interior, size=min(M, len(interior)), replace=False))
    del nb_lists, all_nbs, positions, origins

    all_classifications = []

    for cd in top:
        lam = cd["lambda"]
        mu = cd["mu"]
        log(f"\nClassifying modes for lam={lam}, mu={mu}...")

        # Run simulation
        seed = int(abs(lam * 1000) + mu * 100 + 12345)
        np.random.seed(seed)
        ux = np.random.randn(N_nodes) * 0.5
        uy = np.random.randn(N_nodes) * 0.5
        uz = np.random.randn(N_nodes) * 0.5
        ux_p, uy_p, uz_p = ux.copy(), uy.copy(), uz.copy()

        damping = 5e-6
        dt = 0.005
        dt2 = dt * dt
        total_steps = 65536
        fft_n = 16384
        transient = total_steps - fft_n
        ts = np.zeros((3, M, fft_n))
        rec = 0

        t0 = time.time()
        unstable = False
        for step in range(total_steps):
            u_sq = ux * ux + uy * uy + uz * uz
            lap_x, lap_y, lap_z = L.dot(ux), L.dot(uy), L.dot(uz)
            u4 = u_sq * u_sq
            nl = lam * u_sq + mu * u4
            ux_n = 2*ux - ux_p + dt2*(lap_x + nl*ux) - damping*(ux - ux_p)
            uy_n = 2*uy - uy_p + dt2*(lap_y + nl*uy) - damping*(uy - uy_p)
            uz_n = 2*uz - uz_p + dt2*(lap_z + nl*uz) - damping*(uz - uz_p)
            ux_p, ux = ux, ux_n
            uy_p, uy = uy, uy_n
            uz_p, uz = uz, uz_n
            if step >= transient:
                ts[0, :, rec] = ux[sample_idx]
                ts[1, :, rec] = uy[sample_idx]
                ts[2, :, rec] = uz[sample_idx]
                rec += 1
            if step % 10000 == 0 and step > 0:
                mx = max(np.max(np.abs(ux)), np.max(np.abs(uy)), np.max(np.abs(uz)))
                if np.isnan(mx) or mx > 1e6:
                    log(f"  UNSTABLE at step {step}")
                    unstable = True
                    break
                log(f"  Step {step}/{total_steps} ({time.time()-t0:.0f}s)")

        if unstable:
            continue

        log(f"  Simulation done: {time.time()-t0:.0f}s. Running per-component FFT...")

        # Per-component FFT analysis
        comp_names = ["x", "y", "z"]
        component_peaks = {}  # comp_name -> [(freq, amp, consistency)]

        freqs_fft = np.fft.rfftfreq(fft_n, d=dt)
        df = freqs_fft[1] - freqs_fft[0]
        window = np.hanning(fft_n)

        for comp in range(3):
            entries = []
            for k in range(M):
                spec = np.abs(np.fft.rfft(ts[comp, k, :] * window)) / fft_n
                if len(spec) < 3:
                    continue
                max_amp = np.max(spec[1:])
                if max_amp < 1e-15:
                    continue
                thresh = 0.03 * max_amp
                for i in range(2, len(spec) - 1):
                    if spec[i] > spec[i-1] and spec[i] > spec[i+1] and spec[i] > thresh:
                        alpha = np.log(spec[i-1] + 1e-30)
                        beta = np.log(spec[i] + 1e-30)
                        gamma = np.log(spec[i+1] + 1e-30)
                        denom = alpha - 2*beta + gamma
                        p = 0.5*(alpha - gamma)/denom if abs(denom) > 1e-30 else 0
                        true_f = freqs_fft[i] + p * df
                        if true_f > 0.01:
                            entries.append((true_f, float(spec[i]), k))

            if not entries:
                component_peaks[comp_names[comp]] = []
                continue

            # Cluster
            entries.sort()
            clusters = []
            cur = [entries[0]]
            for i in range(1, len(entries)):
                center = np.mean([e[0] for e in cur])
                if center > 1e-10 and abs(entries[i][0] - center)/center < 0.005:
                    cur.append(entries[i])
                else:
                    clusters.append(cur)
                    cur = [entries[i]]
            clusters.append(cur)

            min_nodes = NODE_THRESHOLD * M
            consistent = []
            for cl in clusters:
                uniq = len(set(e[2] for e in cl))
                if uniq >= min_nodes:
                    consistent.append((
                        float(np.mean([e[0] for e in cl])),
                        float(np.mean([e[1] for e in cl])),
                        float(uniq / M),
                    ))
            consistent.sort()
            component_peaks[comp_names[comp]] = consistent
            log(f"  Component {comp_names[comp]}: {len(consistent)} consistent peaks")

        # Classify each mode by component presence
        # Merge all peaks from all components, cluster, check which components present
        all_comp_entries = []
        for comp_name, peaks in component_peaks.items():
            for f, a, c in peaks:
                all_comp_entries.append((f, a, c, comp_name))
        all_comp_entries.sort()

        if not all_comp_entries:
            log("  No peaks to classify")
            continue

        clusters = []
        cur = [all_comp_entries[0]]
        for i in range(1, len(all_comp_entries)):
            center = np.mean([e[0] for e in cur])
            if center > 1e-10 and abs(all_comp_entries[i][0] - center)/center < 0.01:
                cur.append(all_comp_entries[i])
            else:
                clusters.append(cur)
                cur = [all_comp_entries[i]]
        clusters.append(cur)

        mode_classes = []
        for cl in clusters:
            avg_f = float(np.mean([e[0] for e in cl]))
            avg_a = float(np.mean([e[1] for e in cl]))
            comps = sorted(set(e[3] for e in cl))
            n_comps = len(comps)

            if n_comps == 3:
                spin_type = "spin-1 (vector)"
                particle_like = "photon/W/Z-like"
            elif n_comps == 1:
                spin_type = "spin-0 (scalar)"
                particle_like = "Higgs-like"
            else:
                spin_type = f"partial ({n_comps}/3)"
                particle_like = "mixed"

            mode_classes.append({
                "frequency": avg_f,
                "amplitude": avg_a,
                "components": comps,
                "n_components": n_comps,
                "spin_type": spin_type,
                "particle_like": particle_like,
            })

        log(f"\n  MODE CLASSIFICATION (lam={lam}, mu={mu}):")
        log(f"  {'freq':>8} {'amp':>10} {'comps':>8} {'type':>20} {'like':>18}")
        log(f"  {'-'*68}")

        n_vector = 0
        n_scalar = 0
        n_mixed = 0
        for mc in mode_classes:
            comp_str = ",".join(mc["components"])
            log(f"  {mc['frequency']:>8.4f} {mc['amplitude']:>10.2e} "
                f"{comp_str:>8} {mc['spin_type']:>20} {mc['particle_like']:>18}")
            if mc["n_components"] == 3:
                n_vector += 1
            elif mc["n_components"] == 1:
                n_scalar += 1
            else:
                n_mixed += 1

        log(f"\n  Summary: {n_vector} vector(spin-1), {n_scalar} scalar(spin-0), "
            f"{n_mixed} mixed")

        all_classifications.append({
            "lambda": lam, "mu": mu,
            "modes": mode_classes,
            "n_vector": n_vector,
            "n_scalar": n_scalar,
            "n_mixed": n_mixed,
        })

    return all_classifications


# ── Analysis helpers ──────────────────────────────────────────────────────

def _analyse_spacing(freqs):
    if len(freqs) < 3:
        return {"n_modes": len(freqs)}
    spacings = np.diff(freqs)
    mean_sp = np.mean(spacings)
    std_sp = np.std(spacings)
    cv = float(std_sp / mean_sp) if mean_sp > 0 else 0
    return {
        "n_modes": len(freqs),
        "freq_min": float(freqs[0]),
        "freq_max": float(freqs[-1]),
        "max_ratio": float(freqs[-1] / freqs[0]) if freqs[0] > 0 else 0,
        "mean_spacing": float(mean_sp),
        "std_spacing": float(std_sp),
        "spacing_cv": cv,
        "has_structure": cv > 0.3,
    }


def _score_ratios_detailed(freqs):
    matches = []
    seen = {}
    for i in range(len(freqs)):
        for j in range(i + 1, len(freqs)):
            if freqs[i] < 0.001:
                continue
            ratio = freqs[j] / freqs[i]
            for name, target in TARGET_RATIOS.items():
                error = abs(ratio - target) / target
                if error < 0.10:
                    if name not in seen or error < seen[name]:
                        seen[name] = error
                        # Remove old match for this name
                        matches = [m for m in matches if m["name"] != name]
                        matches.append({
                            "name": name, "target": float(target),
                            "measured": float(ratio), "error": float(error),
                            "f1": float(freqs[i]), "f2": float(freqs[j]),
                        })
    matches.sort(key=lambda m: m["error"])
    return matches


def _check_koide(freqs, tolerance=0.01):
    if len(freqs) < 3:
        return []
    results = []
    for f1, f2, f3 in combinations(freqs, 3):
        s = np.sqrt(f1) + np.sqrt(f2) + np.sqrt(f3)
        if s < 1e-15:
            continue
        k = (f1 + f2 + f3) / (s * s)
        err = abs(k - KOIDE_TARGET)
        if err < tolerance:
            results.append({
                "f1": float(f1), "f2": float(f2), "f3": float(f3),
                "koide": float(k), "error": float(err),
            })
    results.sort(key=lambda x: x["error"])
    return results[:20]


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    # Part 1: Analyse existing results
    combo_data = analyse_existing_results()

    # Part 2: Per-component classification on best combos
    classifications = run_component_analysis(combo_data, n_best=3)

    # Save comprehensive analysis
    output = {
        "metadata": {
            "date": datetime.now().isoformat(),
            "analysis_type": "phase3_vector_comprehensive",
        },
        "combo_analysis": [{
            "lambda": cd["lambda"], "mu": cd["mu"],
            "n_modes": cd["n_modes"],
            "spacing": cd["spacing"],
            "matches": cd["matches"],
            "score": cd["score"],
            "n_koide": len(cd["koide"]),
            "koide_best": cd["koide"][0] if cd["koide"] else None,
        } for cd in combo_data],
        "component_classification": classifications,
    }

    with open("results/phase3_vector_analysis.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    log(f"\nAnalysis saved to results/phase3_vector_analysis.json")
    log("Done.")


if __name__ == "__main__":
    main()
