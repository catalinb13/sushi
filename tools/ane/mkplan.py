#!/usr/bin/env python3
"""Emit <out_dir>/L<NN>/plan.txt from trunk.json (names normalized to underscores)."""
import json, os, sys
outdir = sys.argv[1]
plan = json.load(open(os.path.join(outdir, 'trunk.json')))
for L in plan['layers']:
    d = os.path.join(outdir, f"L{L['layer']:02d}")
    with open(os.path.join(d, 'plan.txt'), 'w') as f:
        for e in L['projs']:
            stem = os.path.join(outdir, e['file'])
            f.write(f"{e['name'].replace('.', '_')} {e['in']} {e['out']} {stem} {stem[:-4] + '.f32'}\n")
    print('wrote', os.path.join(d, 'plan.txt'))
