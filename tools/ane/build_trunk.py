#!/usr/bin/env python3
"""Build the ANE trunk weight bundle from a sushi EXL3 pack.

  build_trunk.py <pack_dir> <out_dir> [layer_count]

Decoding is done by the engine's own `decodeDense` (tools/ane/deq_lib.zig), so the
fp16 weights are bit-identical to what the GPU kernels compute with.

Env:
  ANE_DECODE_WORKERS  parallel decoders (default 1)
  ANE_WANT_F32=0      skip the native f32 reference tensors (halves disk)

Writes per layer: <out>/L<NN>/<proj>.f16 (ANE W [out][in] fp16), optional .f32
(native W^T [in][out]), and plan.txt; plus <out>/trunk.json.
"""
import ctypes, json, os, struct, sys
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
DT = {'U16': np.uint16, 'F16': np.float16, 'F32': np.float32}
_LIB = None


def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    return hdr, base


def tensor(path, base, t, dtype):
    a, b = t['data_offsets']
    with open(path, 'rb') as f:
        f.seek(base + a)
        return np.frombuffer(f.read(b - a), dtype=DT[dtype])


def decode_one(job):
    """job: (shard_path, base, name, dtype, shape, suh_off, suh_len, svh_off, svh_len, pre, outdir, want_f32)"""
    (path, base, name, shape, pre, outdir, want_f32) = job
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(os.path.join(HERE, 'libdeq.dylib'))
        _LIB.ane_decode_dense.restype = ctypes.c_int
        _LIB.ane_decode_dense.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t,
                                     ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p]
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    stem = name[:-len('.trellis')]
    in_dim, out_dim, nn = shape[0] * 16, shape[1] * 16, shape[2]
    words = tensor(path, base, hdr[name], 'U16')
    suh = tensor(path, base, hdr[stem + '.suh'], 'F16')
    svh = tensor(path, base, hdr[stem + '.svh'], 'F16')
    assert words.size == (in_dim // 16) * (out_dim // 16) * nn, (name, words.size)
    assert suh.size == in_dim and svh.size == out_dim, (name, suh.size, svh.size)
    dense = np.zeros(in_dim * out_dim, dtype=np.float32)
    rc = _LIB.ane_decode_dense(words.ctypes.data, suh.ctypes.data, svh.ctypes.data,
                               in_dim, out_dim, nn, dense.ctypes.data)
    if rc != 0:
        raise SystemExit(f'decode failed: {name} rc={rc}')
    w32 = dense.reshape(in_dim, out_dim)                 # native W^T [in][out]
    w_ane = np.ascontiguousarray(w32.T, dtype=np.float16)  # ANE W [out][in]
    key = stem.replace(pre + '.', '')
    fp16 = os.path.join(outdir, key.replace('.', '_') + '.f16')
    w_ane.tofile(fp16)
    if want_f32:
        w32.astype(np.float32).tofile(fp16[:-4] + '.f32')
    return {'name': key.replace('.', '_'), 'in': in_dim, 'out': out_dim, 'n': nn,
            'file': os.path.relpath(fp16, os.path.dirname(os.path.dirname(fp16)))}


def main():
    pack, outdir = sys.argv[1], sys.argv[2]
    n_layers = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    workers = int(os.environ.get('ANE_DECODE_WORKERS', '1'))
    want_f32 = os.environ.get('ANE_WANT_F32', '1') == '1'
    os.makedirs(outdir, exist_ok=True)
    ctx = mp.get_context('fork') if workers > 1 else None
    pool = ctx.Pool(workers) if ctx else None

    plan = {'layers': []}
    total = 0
    for L in range(n_layers):
        shard = f'trunk-stq-L{L:02d}.safetensors'
        path = os.path.join(pack, shard)
        hdr, base = read_header(path)
        pre = f'language_model.model.layers.{L}'
        ldir = os.path.join(outdir, f'L{L:02d}')
        os.makedirs(ldir, exist_ok=True)
        names = [k for k in hdr if k != '__metadata__' and k.endswith('.trellis')]
        jobs = [(path, base, nk, hdr[nk]['shape'], pre, ldir, want_f32) for nk in sorted(names)]
        entries = pool.map(decode_one, jobs) if pool else [decode_one(j) for j in jobs]
        with open(os.path.join(ldir, 'plan.txt'), 'w') as pf:
            for e in entries:
                stem = os.path.join(outdir, e['file'])
                pf.write(f"{e['name']} {e['in']} {e['out']} {stem} {stem[:-4] + '.f32'}\n")
        plan['layers'].append({'layer': L, 'shard': shard, 'projs': entries})
        tot = sum(e['in'] * e['out'] for e in entries)
        total += tot
        print(f'L{L:02d}: {len(entries)} projs, {tot/1e6:.1f}M params, {tot*2/1e6:.1f} MB fp16', flush=True)
    if pool:
        pool.close(); pool.join()
    plan['total_params'] = total
    plan['total_fp16_bytes'] = total * 2
    with open(os.path.join(outdir, 'trunk.json'), 'w') as f:
        json.dump(plan, f, indent=1)
    print(f'TOTAL: {total/1e9:.3f} G params -> {total*2/1e9:.2f} GB fp16')


main()
