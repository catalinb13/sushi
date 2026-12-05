# ane-trunk — Apple Neural Engine as a second prefill engine

Runs the **dense trunk** of a Sushi EXL3 pack as fp16 1×1 convolutions on the ANE,
concurrently with the GPU's routed-expert prefill. Decode is untouched.

Measured on M1 Max 64 GB, macOS 27.2, pack `Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw`.

## Why this can work

| | value |
|---|---|
| ANE dense fp16, 2560² × 4096 rows | **8.6–9.1 TF/s** |
| GPU fp16 matmul roof (M1 Max) | 9.3 TF/s |
| Sushi prefill, achieved | ~3.5 TF/s effective |
| ANE dispatch floor | 0.23–0.45 ms |
| ANE vs concurrent GPU work | **no slowdown** (1.141 → 1.125 ms) |
| Live prefill, ANE idle vs saturated | 321–328 vs 329.6–329.8 tok/s |

## Files

| file | role |
|---|---|
| `ane_runtime.m/.h` | private-API bridge: `_ANEInMemoryModel` → compile → IOSurface I/O → direct eval |
| `deq_lib.zig` | `decodeDense` as a C ABI-exported function (verbatim from `src/exl3/linear.zig:406`) |
| `build_trunk.py` | pack → fp16 ANE weigh bundle (drives `deq_lib`) |
| `harness.c` | executes projections on ANE, checks numerics vs the engine's own f32 twin, times them |

## Two fixes the upstream donor needs on macOS 27

1. **Graph I/O must be fp16.** fp32 liveins are rejected: `ANECompiler: Invalid tensor format!`.
2. **Direct eval takes the `_ANEModel`**, not `_ANEInMemoryModel`
   (`[_ANEInMemoryModel numInputs]: unrecognized selector` otherwise).

Also on this compiler: a MIL function may have several inputs only if you are willing to debug
`IOSurface smaller than the model expects` — **multi-output is fine, multi-input is not**, so
split work by input rather than fusing two streams into one program.

## In the engine: `sushi ane-check`

The runtime is compiled into the engine binary (`lib/ane_runtime.m`, `src/ane/check.zig`) and is
exercised without touching the forward path:

```sh
sushi ane-check --bundle /tmp/ane-trunk-full --layer 47 --rows 4096      # timing, all projections
sushi ane-check --bundle <bundle-with-.f32> --layer 0 --rows 4096 --verify   # parity vs the f32 twin
```

Measured inside the engine on the 48-layer bundle (S=4096, server resident):

| layer | projections | ms | GF/s |
|---|---|---:|---:|
| L00 (GDN) | qkv, z, out, shared×3 | 80.1 | 6,402 |
| L47 (full attn) | q, k, v, index_qk, o, shared×3 | 74.9 | 6,161 |

Per-projection: `qkv` 23.0 ms (9,336 GF/s), `in_proj_z` 13.5 (9,571), `q_proj` 26.9 (9,578),
`o_proj` 38.4 (3,358 — the K=6144 cliff), `k/v` 1.44 each.

Whole trunk ≈ **3.78 s per 4096-row chunk** on this un-fused shape (2.8 s with the split-K `out_proj`
and the qkv+z fusion already proven in `harness`).

## Build

```sh
cd /path/to/sushi-perf
zig build-lib -dynamic --dep exl3 -Mroot=tools/ane/deq_lib.zig \
  -Mexl3=src/exl3/expert_exl3.zig -O ReleaseFast -femit-bin=tools/ane/libdeq.dylib
clang -O2 -o tools/ane/harness tools/ane/harness.c tools/ane/ane_runtime.m \
  -framework Foundation -framework IOSurface -ldl

ANE_DECODE_WORKERS=6 ANE_WANT_F32=0 tools/ane/build_trunk.py <pack> <out> 48
tools/ane/harness layer <out>/L00/plan.txt 4096 20
```

## Measured per-projection rate (real pack weights, S=4096, K=in)

| projection | in→out | ms | TF/s |
|---|---|---:|---:|
| in_proj_qkv | 2560→10240 | 23.6 | 9.08 |
| in_proj_z | 2560→6144 | 14.6 | 8.85 |
| out_proj | 6144→2560 | 38.4 | **3.35** |
| shared gate | 2560→640 | 1.84 | 7.29 |
| shared down | 640→2560 | 1.37 | 9.79 |

## The K-dim cliff (this is the tuning rule)

S=4096, out=2560, synthetic weights, same byte intensity:

| in | ms | TF/s |
|---:|---:|---:|
| 2560 | 6.0 | 8.93 |
| 3072 | 8.1 | 7.94 |
| 4096 | 13.2 | 6.50 |
| 6144 | 37.5 | 3.43 |

**Keep K ≤ 4096 and prefer wide output.** `out_proj` (K=6144) is the only trunk tensor on the
wrong side: split K into 2×3072 and sum → 2×8.1 = 16.2 ms instead of 37.5 (−21 ms/layer).

## One real GDN layer, end to end (S=4096, real pack weights)

| dispatch | ms | TF/s | numeric max abs err |
|---|---:|---:|---:|
| A: `qkv` + `z`, one program, two outputs | 36.8 | 9.33 | 0.0013 |
| B1: `out_proj`, K split 2×3072 + in-program add | 16.6 | 7.77 | 0.0019 |
| B2: shared expert gate→SiLU→up→mul→down, one program | 5.7 | 7.07 | 0.0029 |
| **layer total** | **59.1** | **8.7** | |

48 layers ≈ **2.84 s** per 4096-token chunk. (Errors are fp16 output rounding: reference
magnitude ~2, so ~1e-3 relative — the weights are exact, the arithmetic is what the hardware does.)

## Budget and ceiling (S=4096 chunk)

- ANE trunk, 48 layers, `out_proj` split: **~2.84 s** per 4096-token chunk (measured layer × 48)
- today's whole prefill for 4096 tokens: **~12.4 s** (328 tok/s)
- GPU-only remainder (routed MoE + attention + GDN): ~5.5 s
- **serialized: ~1.4× · pipelined: ~2.2×** — the win *is* the concurrency

Memory: the dense trunk is **5.86 GB fp16** (2.93 G params); the trellis copy must stay for
decode, so this is a net +5.86 GB against a ~5.45 GB headroom → start with a layer subset
(24 layers ≈ 2.9 GB) or stream the fp16 from SSD per chunk.

## Verdict (2026-11-25): in-engine offload is a net loss on this engine

The ANE trunk was implemented inside the engine (`src/ane/trunk.zig`, hooked in `Trunk.qmatmul`,
env `SUSHI_ANE_TRUNK=<bundle>`). It runs and is numerically sound, and it is **slower than the GPU
path in every configuration measured** on M1 Max / Qwen3.8-Flash-Next 2.75bpw:

| configuration | tok/s |
|---|---:|
| stock, 1 request | **336** |
| ANE trunk, 1 request | 245–277 |
| stock, 2–3 concurrent | 327–329 |
| ANE trunk, 2–3 concurrent | 243–269 |

Why the ceiling is below stock:

- **The GPU trunk is about as fast as the ANE trunk here.** Per 2.4k-token chunk the GPU does the
  dense trunk in ~2.9 s; the ANE does it in ~2.3 s. The ANE's 6–9.6 TF/s does not outrun this GPU.
- **Every projection pays a host round trip.** The engine's routing (`tensor/route.zig:side()`) makes
  any MLX call that *carries a stream* illegal inside a forward (`.leak`, which latches and can kill a
  load); only streamless calls are allowed. So activations cross to the host, get cast, go to the ANE,
  and come back — ~6.3 GB per chunk, and a device read per projection.
- **No overlap exists to hide it.** Every ANE segment sits between GPU segments and consumes the GPU's
  just-produced output; the scheduler also pipelines prefills on one stream, so concurrent requests do
  not create an ANE/GPU window (measured: 2–3 concurrent equals serial).
- **Two compiled widths cost two weight copies.** Each `ane_compile` loads its weights onto the ANE, so
  a 512-wide and a 2048-wide kernel set hold 5.5 GB each beside the 45 GB model, which shows up as
  intermittent compile/latency storms.

What *is* production-quality here: `sushi ane-check` (parity 0.0013 abs, 6.4–9.6 TF/s, in-engine),
the bundle builder, and the hard-won rules above. Left dormant: without `SUSHI_ANE_TRUNK` the hook
returns immediately and the engine is byte-identically the stock path.

### The GPU trunk, measured directly (not inferred)

`sushi-ubench run shared.exl3_trunk_prefill`, M1 Max, 2048 rows, K6, median of 3 (CONTENDED: dirty tree):

| projection | sorted trellis µs | TFLOP/s | ANE µs | ANE TFLOP/s |
|---|---:|---:|---:|---:|
| gdn_qkv 10240x2560 | 16,223 | 6.62 | ~12,000 | 9.3 |
| gdn_z 6144x2560 | 10,226 | 6.30 | ~7,300 | 9.6 |
| gdn_out 2560x6144 | 9,949 | 6.48 | ~19,200 | 3.4 |
| attn_q 12288x2560 | 20,189 | 6.38 | ~13,500 | 9.6 |

Per layer the two engines land at **~44 ms (GPU) vs ~43 ms (ANE)** — a dead heat, before the ANE's host
transfer. The GPU is already at 6.3-6.6 TF/s, ~70% of this box's 9.3 TF/s fp16 roof, so there is no
headroom for an offload to exploit.

Side finding, unrelated to the ANE: the bench's `dense` arm (a dense bf16 weight on MLX's GEMM) runs
these shapes at **7.8-8.1 TF/s**, 1.37x the sorted trellis. A dense-bf16 trunk would be ~27% faster on
the GPU path itself, but needs 5.86 GB resident against a 2.5 GB trellis pack, which does not fit beside
the 45 GB model on a 64 GB box.

### Why no offload of this trunk can double prefill (measured budget)

2445-token prompt, 7.3 s, 336 tok/s. Every term below is measured, not modelled:

| block | time | share | bound by |
|---|---:|---:|---|
| dense trunk | 2.2 s | 30% | 6.4 TF/s (`ubench`: 6.30-6.62), 69% of the 9.3 TF/s fp16 roof |
| routed MoE (top-10/512, 2.75 bpw) | 3.5 s | 48% | trellis decode + 32-row per-expert windows, ~3.3 TF/s effective |
| attention / GDN / norms / PLE / HCC | 1.6 s | 22% | dispatch + small ops |

Doubling needs 3.65 s. Maximum contribution of each lever:

| lever | best case | outcome |
|---|---|---|
| ANE trunk with *zero* transfer (impossible here) | -0.73 s | 1.10x |
| ANE trunk with real transfer (+1.1 s) | +0.4 s | 0.96x, a loss |
| trunk deleted entirely | -2.2 s | **1.43x — the hard ceiling** |
| dense-bf16 trunk on the GPU | -0.6 s | 1.09x (needs 5.86 GB) |

Per projection at 2048 rows the host transfer alone (12-24 MB round trip, ~8-14 ms) exceeds the ANE's
compute advantage (1.6-6.7 ms) for *every* shape, which is why no subset of projections wins either.

Conclusion: on M1 Max, 2x prefill is unreachable by offload; the trunk is only 30% of the time and the
MoE is trellis-format bound. The same pack does ~1900 tok/s on M5 Max (NAX matrix units) — a hardware
gap, not a scheduling one.
