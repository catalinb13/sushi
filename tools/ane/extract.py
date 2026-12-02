#!/usr/bin/env python3
"""Extract one trunk tensor (trellis/suh/svh) from a safetensors shard as raw little-endian files.

  extract.py <pack_dir> <shard> <tensor_base> <outdir> [--list]
prints "in out n" on success.
"""
import json, os, struct, sys


def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    return hdr, base


def grab(path, hdr, base, name, out_path, dtype):
    t = hdr[name]
    assert t['dtype'] == dtype, (name, t['dtype'])
    a, b = t['data_offsets']
    with open(path, 'rb') as f:
        f.seek(base + a)
        data = f.read(b - a)
    with open(out_path, 'wb') as g:
        g.write(data)
    return t['shape']


def main():
    pack, shard, base_name, outdir = sys.argv[1:5]
    path = os.path.join(pack, shard)
    hdr, base = read_header(path)
    if '--list' in sys.argv:
        for k in sorted(hdr):
            if k != '__metadata__':
                print(k, hdr[k]['shape'], hdr[k]['dtype'])
        return
    os.makedirs(outdir, exist_ok=True)
    shape = grab(path, hdr, base, base_name + '.trellis', os.path.join(outdir, 'trellis.u16'), 'U16')
    suh = grab(path, hdr, base, base_name + '.suh', os.path.join(outdir, 'suh.u16'), 'F16')
    svh = grab(path, hdr, base, base_name + '.svh', os.path.join(outdir, 'svh.u16'), 'F16')
    # trunk trellis is [IT, OT, n]; in = IT*16, out = OT*16
    assert len(shape) == 3, shape
    in_dim, out_dim, n = shape[0] * 16, shape[1] * 16, shape[2]
    assert suh[0] == in_dim and svh[0] == out_dim, (suh, svh)
    print(in_dim, out_dim, n)


main()
