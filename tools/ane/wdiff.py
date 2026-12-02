#!/usr/bin/env python3
"""fp16 ANE trunk vs the engine's trellis-decoded f32 twin: relative perturbation per tensor."""
import ctypes, json, os, struct, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
DT={'U16':np.uint16,'F16':np.float16}
LIB=ctypes.CDLL(os.path.join(HERE,'libdeq.dylib'))
LIB.ane_decode_dense.restype=ctypes.c_int
LIB.ane_decode_dense.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t,ctypes.c_size_t,ctypes.c_uint32,ctypes.c_void_p]
pack, bundle = sys.argv[1], sys.argv[2]
layers=[int(x) for x in (sys.argv[3].split(',') if len(sys.argv)>3 else ['0'])]
plan=json.load(open(os.path.join(bundle,'trunk.json')))
by={l['layer']:l for l in plan['layers']}
def rd(path,t,dt):
    a,b=t['data_offsets']
    with open(path,'rb') as f: f.seek(BASE+a); return np.frombuffer(f.read(b-a),dtype=DT[dt])
rows=[]
for L in layers:
    shard=f'trunk-stq-L{L:02d}.safetensors'; path=os.path.join(pack,shard)
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n)); BASE=8+n
    pre=f'language_model.model.layers.{L}'
    for e in by[L]['projs']:
        key=e['name'].replace('_','.')  # not used; resolve by suffix
        # find the trellis tensor whose stem matches this entry by in/out
        cand=[k for k in hdr if k.endswith('.trellis') and hdr[k]['shape'][0]*16==e['in'] and hdr[k]['shape'][1]*16==e['out']]
        stem=None
        for k in hdr:
            if not k.endswith('.trellis'): continue
            if k[:-len('.trellis')].replace(pre + '.', '').replace('.', '_') == e['name']:
                stem = k[:-len('.trellis')]; break
        if stem is None: continue
        in_d,out_d,nn=e['in'],e['out'],e['n']
        w=rd(path,hdr[stem+'.trellis'],'U16'); su=rd(path,hdr[stem+'.suh'],'F16'); sv=rd(path,hdr[stem+'.svh'],'F16')
        dense=np.zeros(in_d*out_d,dtype=np.float32)
        rc=LIB.ane_decode_dense(w.ctypes.data,su.ctypes.data,sv.ctypes.data,in_d,out_d,nn,dense.ctypes.data)
        assert rc==0
        f16=np.fromfile(os.path.join(bundle,e['file']),dtype=np.float16).reshape(out_d,in_d).astype(np.float32)
        ref=dense.reshape(in_d,out_d).T
        num=np.linalg.norm(f16-ref); den=np.linalg.norm(ref)
        rows.append((L,e['name'],den/1e6,num/den))
        print(f'L{L:02d} {e["name"]:44s} |W|={den/1e6:7.2f}  rel={num/den:.3e}', flush=True)
r=np.array([x[3] for x in rows])
print(f'\n{len(rows)} tensors: rel Frobenius mean {r.mean():.3e}  max {r.max():.3e}  (fp16 eps/2 = 4.9e-4)')
