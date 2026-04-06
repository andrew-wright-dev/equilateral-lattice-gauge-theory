#!/usr/bin/env python3
"""Extended alpha coincidence test: compare n_max = 12, 24, 48.
ONE change from original: operation integer range extended.
L3 inner loop vectorized for ~50x speedup."""

import numpy as np
import json
import time
import os

TARGET = 137.035999084  # CODATA 1/alpha

WINDOWS = {
    '26 ppm': (137.032, 137.040),
    '0.1%':   (137.0,   137.2),
    '1%':     (135.7,   138.4),
}

# ==============================================================
# Starting numbers -- IDENTICAL to original
# ==============================================================
blocks = [
    ('z',    12),
    ('Np',   4),
    ('P',    8),
    ('Oh',   48),
    ('th',   np.pi / 3),
    ('d',    3),
    ('sub',  4),
    ('plaq', 24),
    ('nn',   1 / np.sqrt(2)),
]

bnames = [b[0] for b in blocks]
bvals  = [b[1] for b in blocks]
NB = len(blocks)

raw = {}
for n, v in blocks:
    raw[n] = v
    raw[f'{n}^2'] = v ** 2
    raw[f'sqrt({n})'] = np.sqrt(v)

for i in range(NB):
    for j in range(i + 1, NB):
        raw[f'{bnames[i]}*{bnames[j]}'] = bvals[i] * bvals[j]

for i in range(NB):
    for j in range(NB):
        if i != j:
            raw[f'{bnames[i]}/{bnames[j]}'] = bvals[i] / bvals[j]

base = dict(raw)
for name, v in base.items():
    raw[f'({name})/pi']  = v / np.pi
    raw[f'({name})/2pi'] = v / (2 * np.pi)
    raw[f'({name})/4pi'] = v / (4 * np.pi)

seen_keys = set()
pool = {}
for name, v in raw.items():
    k = f'{v:.10e}'
    if k not in seen_keys:
        seen_keys.add(k)
        pool[name] = v

snames = list(pool.keys())
svals  = np.array(list(pool.values()))
NS = len(snames)

# ==============================================================
# Operation builder (same structure as original)
# ==============================================================
def build_ops(n_max):
    ops = []
    for n in range(2, n_max + 1):
        ops.append((f'*{n}',  lambda x, n=n: x * n))
    for n in range(2, n_max + 1):
        ops.append((f'/{n}',  lambda x, n=n: x / n))
    for n in range(1, n_max + 1):
        ops.append((f'+{n}',  lambda x, n=n: x + n))
    for n in range(1, n_max + 1):
        ops.append((f'-{n}',  lambda x, n=n: x - n))
    ops.append(('/pi',  lambda x: x / np.pi))
    ops.append(('/2pi', lambda x: x / (2 * np.pi)))
    ops.append(('/4pi', lambda x: x / (4 * np.pi)))
    ops.append(('*pi',  lambda x: x * np.pi))
    ops.append(('sqrt', lambda x: np.sqrt(x)))
    return ops


# ==============================================================
# Scan with vectorized L3 inner loop
# ==============================================================
def run_scan(n_max):
    ops = build_ops(n_max)
    NO = len(ops)
    on = [o[0] for o in ops]
    of = [o[1] for o in ops]

    NC = NO + NO**2 + NO**3
    NT = NS * NC

    # Vectorisation arrays for inner (k) loop
    n_mul = np.arange(2, n_max + 1, dtype=float)
    n_add = np.arange(1, n_max + 1, dtype=float)
    mul_names = [f'*{n}' for n in range(2, n_max + 1)]
    div_names = [f'/{n}' for n in range(2, n_max + 1)]
    add_names = [f'+{n}' for n in range(1, n_max + 1)]
    sub_names = [f'-{n}' for n in range(1, n_max + 1)]

    special_fns = [
        ('/pi',  lambda x: x / np.pi),
        ('/2pi', lambda x: x / (2 * np.pi)),
        ('/4pi', lambda x: x / (4 * np.pi)),
        ('*pi',  lambda x: x * np.pi),
        ('sqrt', lambda x: np.sqrt(x)),
    ]

    lo26, hi26 = WINDOWS['26 ppm']
    lo01, hi01 = WINDOWS['0.1%']
    lo1,  hi1  = WINDOWS['1%']

    cts26 = 0; cts01 = 0; cts1 = 0
    best_hits = []
    MAX_REC = 3000

    def tally_1d(r, chain):
        nonlocal cts26, cts01, cts1
        m = (r >= lo26) & (r <= hi26)
        cts26 += int(m.sum())
        cts01 += int(((r >= lo01) & (r <= hi01)).sum())
        cts1  += int(((r >= lo1)  & (r <= hi1)).sum())
        if m.any() and len(best_hits) < MAX_REC:
            for idx in np.where(m)[0]:
                best_hits.append((snames[idx], float(svals[idx]),
                                  list(chain), float(r[idx])))

    def tally_2d(r3, chain_ij, knames):
        nonlocal cts26, cts01, cts1
        m = (r3 >= lo26) & (r3 <= hi26)
        cts26 += int(m.sum())
        cts01 += int(((r3 >= lo01) & (r3 <= hi01)).sum())
        cts1  += int(((r3 >= lo1)  & (r3 <= hi1)).sum())
        if m.any() and len(best_hits) < MAX_REC:
            for s, k in np.argwhere(m):
                best_hits.append((snames[s], float(svals[s]),
                                  chain_ij + [knames[k]], float(r3[s, k])))

    t0 = time.time()

    with np.errstate(invalid='ignore', over='ignore'):

        # -- L1 --
        for i in range(NO):
            tally_1d(of[i](svals), [on[i]])

        # -- L2 --
        for i in range(NO):
            r1 = of[i](svals)
            for j in range(NO):
                tally_1d(of[j](r1), [on[i], on[j]])

        # -- L3 (vectorized inner loop) --
        for i in range(NO):
            r1 = of[i](svals)
            for j in range(NO):
                r2 = of[j](r1)
                cij = [on[i], on[j]]

                tally_2d(r2[:, None] * n_mul[None, :], cij, mul_names)
                tally_2d(r2[:, None] / n_mul[None, :], cij, div_names)
                tally_2d(r2[:, None] + n_add[None, :], cij, add_names)
                tally_2d(r2[:, None] - n_add[None, :], cij, sub_names)

                for sp_name, sp_fn in special_fns:
                    tally_1d(sp_fn(r2), cij + [sp_name])

    elapsed = time.time() - t0
    best_hits.sort(key=lambda x: abs(x[3] - TARGET))

    return {
        'n_max': n_max, 'NO': NO, 'NC': NC, 'NT': NT,
        'elapsed': round(elapsed, 1),
        'counts': {'26 ppm': cts26, '0.1%': cts01, '1%': cts1},
        'best_hits': best_hits[:20],
    }


# ==============================================================
# Run
# ==============================================================
print("n_max=24 ...", end=' ', flush=True)
r24 = run_scan(24)
print(f"{r24['elapsed']}s")

print("n_max=48 ...", end=' ', flush=True)
r48 = run_scan(48)
print(f"{r48['elapsed']}s")

# Load n<=12 baseline
with open('lattice_project/results/alpha_coincidence.json') as f:
    j12 = json.load(f)

r12 = {
    'n_max': 12, 'NO': j12['operations_per_step'],
    'NC': j12['total_chains'], 'NT': j12['total_combinations'],
    'elapsed': j12['elapsed_seconds'],
    'counts': {w: j12['windows'][w]['hits'] for w in j12['windows']},
}

rows = [r12, r24, r48]

# ==============================================================
# Summary
# ==============================================================
print(f"\n{'='*82}")
print("  ALPHA COINCIDENCE TEST -- EXTENDED RANGE COMPARISON")
print(f"{'='*82}")
print(f"  Starting numbers: {NS}   Target: 1/alpha = {TARGET}   Window: 26 ppm\n")

print(f"  {'n_max':>5}  {'Ops':>5}  {'Chains':>12}  {'Combinations':>16}  {'Hits':>8}  {'p-value':>12}  {'Time':>6}")
print(f"  {'-----':>5}  {'-----':>5}  {'--------':>12}  {'------------':>16}  {'------':>8}  {'-------':>12}  {'----':>6}")
for r in rows:
    h = r['counts']['26 ppm']
    p = h / r['NT']
    print(f"  {r['n_max']:>5}  {r['NO']:>5}  {r['NC']:>12,}  {r['NT']:>16,}  {h:>8,}  {p:>12.3e}  {r['elapsed']:>5.1f}s")

h12 = r12['counts']['26 ppm']
p12 = h12 / r12['NT']

print(f"\n  Scaling vs n<=12 baseline:")
for r in [r24, r48]:
    h = r['counts']['26 ppm']
    p = h / r['NT']
    cx = r['NT'] / r12['NT']
    hx = h / max(h12, 1)
    px = p / max(p12, 1e-30)
    print(f"    n<={r['n_max']:>2}: combos x{cx:.1f},  hits x{hx:.1f},  p-value x{px:.2f}")

print(f"\n  p < 10^-5 threshold:")
for r in rows:
    p = r['counts']['26 ppm'] / r['NT']
    exp = np.log10(max(p, 1e-30))
    ok = "PASS" if p < 1e-5 else "FAIL"
    print(f"    n<={r['n_max']:>2}: p = {p:.3e}  (10^{exp:.1f})  [{ok}]")

if r48.get('best_hits'):
    print(f"\n  Closest hits (n<=48, top 5):")
    for sn, sv, ch, res in r48['best_hits'][:5]:
        ppm = (res - TARGET) / TARGET * 1e6
        cs = ' -> '.join(ch)
        print(f"    {sn:<28} {cs:<24} -> {res:.6f}  ({ppm:+.1f} ppm)")

# ==============================================================
# Save
# ==============================================================
results = {
    'test': 'alpha_coincidence_extended',
    'target': TARGET,
    'starting_numbers': NS,
    'window_26ppm': list(WINDOWS['26 ppm']),
    'comparison': [],
}
for r in rows:
    h26 = r['counts']['26 ppm']
    entry = {
        'n_max': r['n_max'],
        'ops_per_step': r['NO'],
        'total_chains': r['NC'],
        'total_combinations': r['NT'],
        'elapsed_s': r['elapsed'],
        'hits_26ppm': h26,
        'p_value': round(h26 / r['NT'], 12),
        'p_below_1e5': (h26 / r['NT']) < 1e-5,
    }
    for w in WINDOWS:
        entry[f'hits_{w.replace(" ","").replace("%","pct").replace(".","p")}'] = r['counts'][w]
    if 'best_hits' in r:
        entry['closest_hits'] = [
            {'start': sn, 'chain': ch, 'result': round(res, 8),
             'ppm': round((res - TARGET) / TARGET * 1e6, 2)}
            for sn, sv, ch, res in r['best_hits'][:20]
        ]
    results['comparison'].append(entry)

os.makedirs('lattice_project/results', exist_ok=True)
with open('lattice_project/results/alpha_coincidence_extended.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n  Saved: lattice_project/results/alpha_coincidence_extended.json")
