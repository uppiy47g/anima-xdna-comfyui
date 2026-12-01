# Speedup plan (design review notes)

Status: planning only. No code was changed and no new measurements were taken.
Effects below are estimates unless marked as measured.

## Target

- Base model, CFG 2, about 30 Euler steps (about 60 evaluations), 1024x1024.
- Approximate methods are opt-in and off by default.
- Quality baseline: "full INT8" versus "INT8 + optimization", same seeds, several seeds.

## Current measurements (Turbo, 4 steps, CFG 1, INT8 + AIR overlap, warm)

- Sampling about 21-23 s (about 190 ms per block evaluation), VAE about 5.3 s.
- AIR self-attention about 25% of sampling; host idle (NPU wait) about 8 s per prompt.
- No Base / CFG 2 / 30-step measurement exists. Estimate for 1024: about 5-6 minutes.

## Findings from the source

- cond/uncond run as separate sequential `run_range` calls, so skipping an
  evaluation saves its full time.
- The sigma / step is not passed to the block loop; caching needs a new path
  from `SharedRuntime.forward` (`transformer_options`, to be verified).
- INT8 GEMM reaches about 9-11 TOPS, far below peak; it is not compute-bound.
- AIR attention is already built with BFP16-emulated BF16 matmul; its key loop
  is static (keys fixed to 512/1024/4096), so dynamic tile skipping is not possible.
- Cross-attention K/V are recomputed for all 4 tiles but only tile 0 is used.
- Base + INT8 + AIR(4096) + overlap and CFG > 1 are not validated end to end.

## Measures

| Verdict | Measure | Expected effect | Risk |
|---|---|---|---|
| Do first | A1 skip uncond in late steps | about -25% | low |
| Do first | A3 fewer steps / sigma shift | proportional to steps | low-medium |
| Do first | A2 CFG only in a middle range | evaluations 60 -> 40-45 | low-medium |
| After validation | D1 reuse cross-attention K/V | about -3-5% | none (bitwise check) |
| After validation | A4 block-delta cache | about -15-20% | medium-high |
| Consider | 768x768 (2304 tokens, zero-pad rows, new `self2304` AIR artifact) | block time about 65-70% of 1024 | medium |
| Conditional | B1 first steps at 512, D2 VAE on iGPU, D3 fewer syncs | small-medium | low-medium |
| Rejected | C1 Block FP16, C2 INT4, C3 sparse attention | small or weak basis | - |

## NPU-specific options

- No option is certain to help; at most a few percent to about 20%.
- GEMM epilogue fusion (GELU, requant) failed through Triton-XDNA earlier, and
  host-side dequant+GELU+requant is already about 1.7% of time: low priority.
- Candidates: GEMM schedule retuning; AIR attention efficiency (measure the
  softmax / DMA / matmul breakdown first); attention-out + residual fusion.

## Plan

1. Phase 0: confirm Base + INT8 + AIR + overlap runs; measure seconds per step
   at CFG 2 / 30 steps; save baseline images for several seeds.
2. Phase 1: A1, then A3, then A2 (almost no code change).
3. Phase 2: D1 with a bitwise identity test.
4. Phase 3: recording hooks, then A4; evaluate alone and combined.
5. Phase 4: 768x768 support, B1 composition check, AIR attention breakdown.

## Open decisions

- Quality acceptance criteria (NRMS, PSNR, visual check, number of seeds).
