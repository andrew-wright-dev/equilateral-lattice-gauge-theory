import json

with open(r'C:\Users\andre\Paladin Dropbox\Paladin Property\New Business Development\2 - Prospective\UTAU\lattice_project\results\damping_sweep_results.json') as f:
    data = json.load(f)

for entry in data['sweep']:
    d = entry['damping']
    print(f"damping={d}: keys={list(entry.keys())}")
    for k in entry:
        v = entry[k]
        if isinstance(v, list) and len(v) > 3:
            print(f"  {k}: list of {len(v)} items, first 3: {v[:3]}")
