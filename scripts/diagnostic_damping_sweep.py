"""
DIAGNOSTIC: Damping sweep at N=35 to find optimal damping.
Tests whether mode spacing has structure vs uniform (combinatorial artifact).
Self-contained - no project imports needed.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import json
import time
from datetime import datetime

print("=" * 60)
print("DAMPING SWEEP DIAGNOSTIC — N=35, lam=-6.25, mu=0.01")
print(f"Started: {datetime.now()}")
print("=" * 60)

N = 35
LAM = -6.25
MU = 0.01
dt = 0.005
coupling = 1.0
amp = 0.5
total_steps = 65536
fft_n = 16384
M = 400
SEED = 999

DAMPING_VALUES = [1e-6, 2e-6, 5e-6, 1e-5, 2e-5]

# ── Build lattice (once) ──────────────────────────────────────────────────

print(f"\nBuilding FCC N={N}...")
a = 1.0
basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
positions = np.vstack([origins + b for b in basis])
N_nodes = len(positions)
box = N * a
print(f"Nodes: {N_nodes}")

tree = cKDTree(positions, boxsize=box)
nn_dist = a / np.sqrt(2)
all_nbs = tree.query_ball_point(positions, nn_dist * 1.05)
nb_lists = []
for i in range(N_nodes):
    nbs = sorted(j for j in all_nbs[i] if j != i)[:12]
    nb_lists.append(nbs)
print(f"Neighbours OK: all have {min(len(n) for n in nb_lists)}-{max(len(n) for n in nb_lists)}")

L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
for i in range(N_nodes):
    L[i, i] = -len(nb_lists[i])
    for j in nb_lists[i]:
        L[i, j] = 1.0
L = csr_matrix(L)
print(f"Laplacian: nnz={L.nnz}")

rng = np.random.default_rng(42)
interior = [i for i in range(N_nodes) if len(nb_lists[i]) == 12]
sample_idx = np.array(rng.choice(interior, size=min(M, len(interior)), replace=False))
print(f"Sample nodes: {len(sample_idx)}")
del nb_lists, all_nbs, positions, origins  # free memory

# ── Target ratios ─────────────────────────────────────────────────────────

targets = {
    "down/up": 2.136,
    "bottom/charm": 3.266,
    "strange/down": 20.21,
    "charm/strange": 13.47,
    "top/bottom": 41.41,
    "muon/electron": 206.77,
}


# ── FFT + peak detection helper ──────────────────────────────────────────

def find_peaks_fft(time_series_matrix, dt_val, node_threshold=0.10):
    """Return list of (freq, amplitude, consistency) for consistent peaks."""
    n_nodes, n_samples = time_series_matrix.shape
    freqs = np.fft.rfftfreq(n_samples, d=dt_val)
    df = freqs[1] - freqs[0]

    # Per-node peak detection
    node_peaks = []
    for k in range(n_nodes):
        spec = np.abs(np.fft.rfft(time_series_matrix[k] * np.hanning(n_samples))) / n_samples
        if len(spec) < 3:
            node_peaks.append([])
            continue
        max_amp = np.max(spec[1:])
        if max_amp < 1e-15:
            node_peaks.append([])
            continue
        threshold = 0.03 * max_amp
        peaks = []
        for i in range(2, len(spec) - 1):
            if spec[i] > spec[i - 1] and spec[i] > spec[i + 1] and spec[i] > threshold:
                # Parabolic interpolation
                alpha = np.log(spec[i - 1] + 1e-30)
                beta = np.log(spec[i] + 1e-30)
                gamma = np.log(spec[i + 1] + 1e-30)
                denom = alpha - 2.0 * beta + gamma
                p = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-30 else 0.0
                true_freq = freqs[i] + p * df
                if true_freq > 0.01:
                    peaks.append((true_freq, float(spec[i])))
        node_peaks.append(peaks)

    # Cross-node clustering
    all_entries = []
    for ni, peaks in enumerate(node_peaks):
        for f, a in peaks:
            all_entries.append((f, a, ni))
    if not all_entries:
        return []
    all_entries.sort()

    clusters = []
    cur = [all_entries[0]]
    for i in range(1, len(all_entries)):
        center = np.mean([e[0] for e in cur])
        if center > 1e-10 and abs(all_entries[i][0] - center) / center < 0.005:
            cur.append(all_entries[i])
        else:
            clusters.append(cur)
            cur = [all_entries[i]]
    clusters.append(cur)

    min_nodes = node_threshold * n_nodes
    consistent = []
    for cl in clusters:
        unique_nodes = len(set(e[2] for e in cl))
        if unique_nodes >= min_nodes:
            avg_f = np.mean([e[0] for e in cl])
            avg_a = np.mean([e[1] for e in cl])
            consistent.append((avg_f, avg_a, unique_nodes / n_nodes))

    consistent.sort()
    return consistent


def analyse_spacing(freqs_list):
    """Analyse whether mode spacing is uniform or structured."""
    if len(freqs_list) < 3:
        return {"n_modes": len(freqs_list), "uniform": None, "spacing_cv": None}

    spacings = np.diff(freqs_list)
    mean_sp = np.mean(spacings)
    std_sp = np.std(spacings)
    cv = std_sp / mean_sp if mean_sp > 0 else 0  # coefficient of variation

    # Also check for clustering: are there groups of closely-spaced modes?
    median_sp = np.median(spacings)
    small_gaps = np.sum(spacings < 0.5 * median_sp)
    large_gaps = np.sum(spacings > 2.0 * median_sp)

    return {
        "n_modes": len(freqs_list),
        "mean_spacing": float(mean_sp),
        "std_spacing": float(std_sp),
        "spacing_cv": float(cv),  # std/mean; >0.3 = structured
        "has_structure": cv > 0.3,
        "median_spacing": float(median_sp),
        "small_gaps": int(small_gaps),
        "large_gaps": int(large_gaps),
        "fft_bin_width": float(1.0 / (fft_n * dt)),
    }


def find_best_matches(freq_list, targets_dict, max_error=0.10):
    """Find best match for each target ratio. Return dict of name -> best match."""
    best = {}
    for i in range(len(freq_list)):
        for j in range(i + 1, len(freq_list)):
            ratio = freq_list[j] / freq_list[i]
            for name, target in targets_dict.items():
                err = abs(ratio - target) / target
                if err < max_error:
                    if name not in best or err < best[name]["error"]:
                        best[name] = {
                            "target": target,
                            "measured": float(ratio),
                            "error": float(err),
                            "f1": float(freq_list[i]),
                            "f2": float(freq_list[j]),
                        }
    return best


# ── Run damping sweep ─────────────────────────────────────────────────────

results = []

for damp_val in DAMPING_VALUES:
    print(f"\n{'='*60}")
    print(f"DAMPING = {damp_val:.1e}")
    print(f"{'='*60}")

    # Initialise
    np.random.seed(SEED)
    u = np.random.randn(N_nodes) * amp
    u_prev = u.copy()
    record_start = total_steps - fft_n
    ts = np.zeros((len(sample_idx), fft_n))

    t0 = time.time()
    unstable = False

    for step in range(total_steps):
        lap = L.dot(u)
        acc = coupling * lap + LAM * (u * u * u) + MU * (u * u * u * u * u)
        u_next = 2.0 * u - u_prev + dt * dt * acc - damp_val * (u - u_prev)
        u_prev = u
        u = u_next

        if step >= record_start:
            ts[:, step - record_start] = u[sample_idx]

        if step % 10000 == 0:
            mx = np.max(np.abs(u))
            if np.isnan(mx) or mx > 1e6:
                print(f"  Step {step}: UNSTABLE (max|u|={mx})")
                unstable = True
                break
            elapsed = time.time() - t0
            print(f"  Step {step}: max|u|={mx:.4f}, time={elapsed:.0f}s")

    sim_time = time.time() - t0

    if unstable:
        results.append({
            "damping": damp_val,
            "status": "unstable",
        })
        continue

    print(f"  Simulation: {sim_time:.0f}s")

    # FFT analysis
    consistent = find_peaks_fft(ts, dt, node_threshold=0.10)
    freqs = [f for f, a, c in consistent]

    print(f"  Consistent peaks (10%): {len(consistent)}")

    if len(freqs) < 2:
        print(f"  Too few modes for analysis")
        results.append({
            "damping": damp_val,
            "status": "too_few_modes",
            "n_modes": len(freqs),
        })
        continue

    # Spacing analysis
    spacing = analyse_spacing(freqs)
    print(f"  Freq range: {freqs[0]:.4f} to {freqs[-1]:.4f}")
    print(f"  Max ratio: {freqs[-1]/freqs[0]:.3f}")
    print(f"  Mode spacing: mean={spacing['mean_spacing']:.4f}, "
          f"std={spacing['std_spacing']:.4f}, CV={spacing['spacing_cv']:.3f}")
    print(f"  FFT bin width: {spacing['fft_bin_width']:.4f}")
    print(f"  Spacing has structure (CV>0.3): {spacing['has_structure']}")
    print(f"  Small gaps (<0.5×median): {spacing['small_gaps']}, "
          f"Large gaps (>2×median): {spacing['large_gaps']}")

    # Ratio matching
    matches = find_best_matches(freqs, targets)
    print(f"  Ratio matches: {len(matches)}")
    for name in ["down/up", "bottom/charm", "strange/down", "charm/strange"]:
        if name in matches:
            m = matches[name]
            print(f"    {name:>20s}: target={m['target']:.3f}, "
                  f"measured={m['measured']:.4f}, error={m['error']:.4%}")

    results.append({
        "damping": damp_val,
        "status": "ok",
        "n_modes": len(freqs),
        "freq_min": freqs[0],
        "freq_max": freqs[-1],
        "max_ratio": freqs[-1] / freqs[0],
        "spacing": spacing,
        "matches": matches,
        "n_matches": len(matches),
        "sim_time": sim_time,
    })


# ── Summary and recommendation ───────────────────────────────────────────

print(f"\n{'='*60}")
print("DAMPING SWEEP SUMMARY")
print(f"{'='*60}")
print(f"\n{'Damping':>10} {'Status':>10} {'Modes':>6} {'Range':>14} "
      f"{'MaxRatio':>9} {'CV':>6} {'Struct':>7} {'d/u err':>9} {'b/c err':>9}")
print("-" * 95)

for r in results:
    d = r["damping"]
    if r["status"] != "ok":
        print(f"{d:>10.1e} {r['status']:>10}")
        continue
    du_err = r["matches"].get("down/up", {}).get("error", float("inf"))
    bc_err = r["matches"].get("bottom/charm", {}).get("error", float("inf"))
    du_str = f"{du_err:.4%}" if du_err < 1 else "n/a"
    bc_str = f"{bc_err:.4%}" if bc_err < 1 else "n/a"
    rng = f"{r['freq_min']:.3f}-{r['freq_max']:.3f}"
    print(f"{d:>10.1e} {'ok':>10} {r['n_modes']:>6} {rng:>14} "
          f"{r['max_ratio']:>9.3f} "
          f"{r['spacing']['spacing_cv']:>6.3f} "
          f"{'YES' if r['spacing']['has_structure'] else 'no':>7} "
          f"{du_str:>9} {bc_str:>9}")


# ── Select best damping ──────────────────────────────────────────────────

print(f"\n{'='*60}")
print("RECOMMENDATION")
print(f"{'='*60}")

# Score: prefer structured spacing AND good ratio precision
# Score = (1 if structured else 0.1) * (1/du_error + 1/bc_error)
best_score = -1
best_damping = None
for r in results:
    if r["status"] != "ok":
        continue
    du_err = r["matches"].get("down/up", {}).get("error", 1.0)
    bc_err = r["matches"].get("bottom/charm", {}).get("error", 1.0)
    struct_bonus = 3.0 if r["spacing"]["has_structure"] else 1.0
    precision = 0
    if du_err < 0.10:
        precision += 1.0 / max(du_err, 0.0001)
    if bc_err < 0.10:
        precision += 1.0 / max(bc_err, 0.0001)
    score = struct_bonus * precision
    print(f"  damping={r['damping']:.1e}: struct_bonus={struct_bonus:.1f}, "
          f"precision={precision:.1f}, score={score:.1f}")
    if score > best_score:
        best_score = score
        best_damping = r["damping"]

print(f"\n  >>> RECOMMENDED DAMPING: {best_damping:.1e} (score={best_score:.1f}) <<<")

# Save results
output = {
    "metadata": {
        "date": datetime.now().isoformat(),
        "N": N, "lambda": LAM, "mu": MU,
        "total_steps": total_steps, "fft_n": fft_n,
        "sample_nodes": len(sample_idx),
    },
    "sweep": [{k: v for k, v in r.items()} for r in results],
    "recommended_damping": best_damping,
}

with open("results/damping_sweep_results.json", "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"\nResults saved to results/damping_sweep_results.json")
print(f"Completed: {datetime.now()}")
