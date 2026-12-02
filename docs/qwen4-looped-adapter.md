# Looped (`gated_workspace`) Qwen3.8-Flash-Next packs

A looped pack keeps the base weights frozen and ships a small sidecar that makes the middle layers run more than
once. This document covers what the engine does with such a pack, the invariants the implementation holds, how it is
validated, and what is deliberately not implemented yet.

## The sidecar

A looped pack carries the pre-folded MLX sidecar from
`sliderforthewin/Looped-Qwen3.8-Flash-Next` at either

- `<pack>/mlx/default_t2/loop_adapter_mlx.{json,safetensors}`, or
- `<pack>/loop_adapter_mlx.{json,safetensors}`.

The JSON names `num_passes`, `core_start`, `core_end`, `hc_count`, `hidden_size`, `mixer_layers`, `mixer_source`,
`s_hat_mode`, `coda_lora_layers`, `loop_cd_omega`, `loop_cd_ref`, `loop_cd_rms_mode`. The safetensors holds, per extra
pass `p = 1 .. T-1`, the pre-folded workspace entry (`entry_a_t`, `entry_b_t`, `gs_tanh`, `gm`), per-layer
`one_plus_dkappa`/`gamma`, per-pass LoRA pairs (`a_t`, `b_eff_t`), the coda LoRA, and the mixer pairs. Nothing is
applied by algebra at run time: the sidecar already folds the pass/horizon gates.

A pack without a sidecar is unchanged: `loop_entries` stays 0 and every code path takes the base route.

## Execution

The visit plan (`qwen4_loop.Plan`) for `T` passes is

```
prelude L0 .. core_start-1   once, pass 0
core    Lcore_start .. core_end-1, for pass = 0 .. T-1
coda    Lcore_end .. num_hidden_layers-1, once, pass 0
```

Pass 0 is the frozen base. Before an extra pass the engine applies the workspace entry to the four-stream
hidden state, using the prelude's exit as `anchor` and the previous pass's core exit as `s_prev`
(`af + gs·(ŝ − af) + gm·Δ`, `ŝ` normalized per stream and RMS-matched to the anchor, `Δ` the rank-128 low-rank
update). Before every core layer of an extra pass it applies that layer's cross-pass mixer
(`one_plus_dkappa·h + gamma·Δ_mix`). LoRA deltas are added to the projections they name. Before the coda,
`LoopCD-Hidden` is applied when `loop_cd_omega != 0` (this release implements the `prev` reference only).

The per-forward state needed by the repeat lives beside the base state:

- `ModelConfig.loop_entries = core_end - core_start` (read from the sidecar at config parse).
- Each slot allocates one contiguous block: `ssm_entries` (base layers) ++ `loop_entries` (extra core pass), exposed
  as `ForwardCtx.ssm_entries_all`. Checkpoints, restores, QSA-history handoff and resets cover the whole block.
- The KV cache is sized `num_hidden_layers + loop_entries`; pass `p >= 1` writes its full-attention layers at
  `layer + num_hidden_layers - core_start` (`ForwardCtx.cache_layer_offset`).
- The second pass has its own QSA key history, pooled bank and GDN recurrent/conv state.
- LoRA is applied at: GDN `in_proj_qkv/_z/_a/_b`, `out_proj`; full-attention `q/k/v/o`; router `mlp.gate.lora_proj`;
  shared expert `gate/up/down`. Coda LoRA applies to `core_end .. core_end + coda_lora_layers - 1` on the coda visit.

T = 1 is the base model: with no extra pass there is no tensor to apply, and the zeroed-sidecar test below proves the
plumbing adds nothing when the deltas are zero.

## Speculative decoding

MTP and DFlash verify through `forwardQwen4VerifyRows`, which now follows the same visit plan: per-pass entries,
cache offset, workspace/mixer/LoopCD transitions per row, and the routed MoE per row (the grouped verify kernels
bypass the adapter's router and shared-expert LoRA, so they are declined while looping). Rejected rows are rolled
back for both the base and the extra-pass state (`mtp_round.zig`, `dflash_round.zig`), otherwise the extra pass's
QSA history sits past the accepted position and the next append refuses with `QsaHistoryGap`.

Grouped row/padded decode is declined for looped packs (`qwen4_sched.batchArm`): its kernels run the base pass only.
Concurrent slots therefore serialize through the loop-aware single-row forward. A grouped looped kernel is future
work.

## Memory bills

`ModelConfig` gains `loopAttnCacheLayers` (`ceil(loop_entries / full_attention_interval)`), `loopLinearLayers`,
`attnCacheLayersBilled` and `linearLayersBilled`. `kvBytesPerToken`, the QSA per-token/ring/score terms,
`ssmCheckpointBytes`, `kvPerTokenLayerCount`, and the qwen4 head terms and disk/commit terms divide by the billed
counts, so admission sizes the per-slot cache and checkpoints for both passes. `attnCacheLayerCount()` remains the
physical count everywhere else.

## Validation

- **Zeroed sidecar:** all deltas 0, `one_plus_dkappa` 1, `T = 2` reproduces the T = 1 token stream exactly at
  temperature 0. This exercises the visit plan, per-pass caches, transitions and coda end to end.
- **Real-sidecar math:** an env-gated test (`SUSHI_LOOP_MODEL=<pack>`) compares the workspace entry, a mixer and one
  LoRA site against an f64 reference at the real dimensions and weights (rel-RMS < 5e-3), and asserts the bills
  (`loop_entries`, billed attention layers, KV bytes per token, checkpoint bytes).
- **Prefix reuse:** two identical 885-token requests with `T = 2`; the second restored 854 tokens from the SSD tier
  and produced the same output as the cold run.
- **MTP:** loop-aware verify keeps 71 % per-draft acceptance at depth 1-2 under `T = 2` and no longer raises
  `QsaHistoryGap`.

### Benchmark (M1 Max, 64 GiB, MLX engine, 256 generated, ctx 8192, temp 0, MTP depth 1-2, ABBA)

| Run | Decode tok/s | Prefill tok/s (cold) | Acceptance |
|---|---:|---:|---:|
| T = 1 + MTP | 36.6 / 36.5 | 257.0 | 77.3 %/draft, 1.49 tok/round |
| T = 2 + MTP | 25.9 / 26.2 | 182.1 | 71.2 %/draft, 1.37 tok/round |

T = 2 costs about 40 % per decoding token (a second visit of the 16-layer core plus the mixer/LoRA graph), which is
in line with the extra compute; MTP remains profitable on both.

## Not implemented

- A grouped (multi-row) looped decode kernel; looped packs serialize decode.
- `loop_cd_ref = "first"`; only the `prev` reference is written.
- Token-level parity against the Python reference on a Sushi STQ pack (the reference reads raw BF16/FP8 and MLX
  affine packs only). Validation is the f64 per-op parity plus the end-to-end invariants.
- Ringed archs (`swaRingTokens() > 0`) do not scale their ring bill by the loop's extra layers; no looped ringed
  family exists today.
