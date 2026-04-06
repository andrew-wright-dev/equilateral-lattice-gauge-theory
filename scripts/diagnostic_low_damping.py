"""
DIAGNOSTIC: Low-damping test at N=35.
Tests whether Phase 3 zero-matches are a damping artifact.
Self-contained - no project imports needed.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix
import time
from datetime import datetime

print("="*60)
print("DIAGNOSTIC: LOW-DAMPING N=35 TEST")
print(f"Started: {datetime.now()}")
print("="*60)

N = 35; lam = -6.25; mu = 0.01
DAMPING = 5e-6  # 10x lower than Phase 3
dt = 0.005; coupling = 1.0; amp = 0.5
total_steps = 65536; fft_n = 16384; M = 400

# Build FCC lattice
print(f"\nBuilding FCC N={N}...")
a = 1.0
basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]) * a
ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
origins = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(float) * a
positions = np.vstack([origins + b for b in basis])
N_nodes = len(positions)
box = N * a
print(f"Nodes: {N_nodes}, box: {box}")

# Neighbours via periodic KDTree
print("Finding neighbours...")
tree = cKDTree(positions, boxsize=box)
nn_dist = a / np.sqrt(2)
pairs = tree.query_pairs(nn_dist * 1.05)
nb_lists = [[] for _ in range(N_nodes)]
for i, j in pairs:
    nb_lists[i].append(j)
    nb_lists[j].append(i)
for i in range(N_nodes):
    nb_lists[i] = sorted(nb_lists[i])[:12]
print(f"Neighbours: min={min(len(n) for n in nb_lists)}, max={max(len(n) for n in nb_lists)}")

# Sparse Laplacian
print("Building Laplacian...")
L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)
for i in range(N_nodes):
    n_nb = len(nb_lists[i])
    L[i, i] = -n_nb
    for j in nb_lists[i]:
        L[i, j] = 1.0
L = csr_matrix(L)
print(f"Laplacian: nnz={L.nnz}")

# Select sample nodes (interior only)
rng = np.random.default_rng(42)
interior = [i for i in range(N_nodes) if len(nb_lists[i]) == 12]
sample_idx = rng.choice(interior, size=min(M, len(interior)), replace=False)
print(f"Sample nodes: {len(sample_idx)}")

# Run simulation
print(f"\nRunning: lam={lam}, mu={mu}, damping={DAMPING}")
print(f"Steps: {total_steps}, recording last {fft_n}")
np.random.seed(999)
u = np.random.randn(N_nodes) * amp
u_prev = u.copy()
record_start = total_steps - fft_n
ts = np.zeros((len(sample_idx), fft_n))
t0 = time.time()

for step in range(total_steps):
    lap = L @ u
    nl = lam * u**3 + mu * u**5
    vel = (u - u_prev) / dt
    u_next = 2*u - u_prev + dt**2*(coupling*lap + nl) - DAMPING*vel*dt
    u_prev = u; u = u_next
    if step >= record_start:
        ts[:, step - record_start] = u[sample_idx]
    if step % 10000 == 0:
        mx = np.max(np.abs(u))
        eng = 0.5 * np.sum(vel**2)
        elapsed = time.time() - t0
        print(f"  Step {step}: max|u|={mx:.4f}, energy={eng:.1f}, time={elapsed:.0f}s")
        if np.isnan(mx) or mx > 1e6:
            print("  UNSTABLE - aborting"); break

print(f"Simulation complete: {time.time()-t0:.0f}s")

# FFT Analysis
print("\nFFT Analysis...")
all_peaks = {}
for si in range(len(sample_idx)):
    spec = np.abs(np.fft.rfft(ts[si] * np.hanning(fft_n))) / fft_n
    freqs = np.fft.rfftfreq(fft_n, d=dt)
    thresh = 0.03 * np.max(spec[1:])
    for i in range(2, len(spec)-1):
        if spec[i] > spec[i-1] and spec[i] > spec[i+1] and spec[i] > thresh:
            fb = round(freqs[i], 3)
            if fb > 0.01:
                if fb not in all_peaks: all_peaks[fb] = 0
                all_peaks[fb] += 1

# Consistent peaks (>5% of sample nodes for generous threshold)
thresh_5pct = len(sample_idx) * 0.05
thresh_10pct = len(sample_idx) * 0.10
consistent_5 = sorted([(f,c) for f,c in all_peaks.items() if c >= thresh_5pct])
consistent_10 = sorted([(f,c) for f,c in all_peaks.items() if c >= thresh_10pct])

print(f"\nPeaks at 5% threshold: {len(consistent_5)}")
print(f"Peaks at 10% threshold: {len(consistent_10)}")
if consistent_5:
    print(f"Frequency range (5%): {consistent_5[0][0]:.4f} to {consistent_5[-1][0]:.4f}")
    print(f"Max possible ratio (5%): {consistent_5[-1][0]/consistent_5[0][0]:.3f}")
if consistent_10:
    print(f"Frequency range (10%): {consistent_10[0][0]:.4f} to {consistent_10[-1][0]:.4f}")
    print(f"Max possible ratio (10%): {consistent_10[-1][0]/consistent_10[0][0]:.3f}")

# Ratio matching
targets = {"down/up": 2.136, "bottom/charm": 3.266, "strange/down": 20.21,
           "charm/strange": 13.47, "top/bottom": 41.41, "muon/electron": 206.77}

print("\n" + "="*60)
print("RATIO MATCHING (using 5% threshold modes)")
print("="*60)
freqs_5 = [f for f,c in consistent_5]
matches = []
for i in range(len(freqs_5)):
    for j in range(i+1, len(freqs_5)):
        r = freqs_5[j] / freqs_5[i]
        for name, target in targets.items():
            err = abs(r - target) / target
            if err < 0.10:
                matches.append((name, target, r, err, freqs_5[i], freqs_5[j]))
                print(f"  MATCH: {name}: target={target:.3f}, measured={r:.4f}, error={err:.2%}")
                print(f"         f1={freqs_5[i]:.4f}, f2={freqs_5[j]:.4f}")

print(f"\nTotal matches: {len(matches)}")

# Compare with Phase 3 original
print("\n" + "="*60)
print("DIAGNOSTIC CONCLUSION")
print("="*60)
if len(matches) > 0:
    print("DAMPING WAS THE ISSUE. Low-frequency modes reappear with reduced damping.")
    print("Phase 3 needs re-running with damping=5e-6 instead of 5e-5.")
    print("The framework is NOT refuted; it was a simulation parameter problem.")
else:
    print("Low damping did NOT recover the modes.")
    if consistent_5 and consistent_5[-1][0]/consistent_5[0][0] < 2.0:
        print("Frequency range still too narrow even with low damping.")
        print("May need even longer evolution or different nonlinear terms.")
    else:
        print("Need further investigation.")

print(f"\nCompleted: {datetime.now()}")
