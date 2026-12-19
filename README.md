# Anima XDNA 2 for ComfyUI

An experimental ComfyUI custom node that runs Anima transformer blocks on
AMD XDNA 2 NPUs using Triton-XDNA and XRT. It works with native model files
and does not require ONNX or Vitis AI EP conversion.

The project has two distinct execution paths:

- **Standard BF16 path:** the default resident XDNA path. It supports the
  validated Anima models and LoRA cases described below. Experimental AIR
  attention can be enabled separately.
- **Experimental INT8/AIR profile:** an explicit opt-in, fixed-shape
  optimization for Anima Turbo V1.1. It combines INT8 projections, fused CPU
  boundaries, a retuned AIR attention schedule and an optional BF16 VAE path.
  It changes generated outputs and is not a quality-equivalent replacement
  for the standard path.

The default is a **CPU/NPU hybrid**. The cache-backed loader can also run
[the entire denoising loop on the NPU](#loader-execution-modes) with the
INT8/AIR profile. Text encoding, the text adapter and VAE stay on CPU.
Runtime failures are explicit; there is no silent CPU fallback.

## Important: quality and numerical limits

> **The experimental INT8 profile is not numerically or visually equivalent
> to the original BF16/FP32 pipeline.** Use it when throughput or latency is
> more important than reproducing the standard-path output. Keep the standard
> BF16 path for quality-sensitive work.

The full-projection INT8 comparison below is against a previous experimental
baseline that already used INT8 MLPs and BF16 attention projections. It is
**not** a comparison against the original BF16/FP32 model:

| Prompt and seed | Final latent NRMSE | Decoded RGB MAE (0–255) |
|---|---:|---:|
| Cherry blossoms / `700755787614899` | 36.24% | 18.240 |
| Blue-haired portrait / `42` | 30.09% | 16.302 |
| Mountain village/lake / `314159265` | 30.92% | 10.899 |

### Example image comparisons

Cherry blossoms, seed `700755787614899`:

| Previous experimental path | Full INT8 profile |
|---|---|
| ![Cherry blossoms before full INT8](docs/assets/0-before-image_int8-qk.png) | ![Cherry blossoms after full INT8](docs/assets/0-after-image_int8-attn.png) |

Mountain village/lake, seed `314159265`:

| Previous experimental path | Full INT8 profile |
|---|---|
| ![Mountain village before full INT8](docs/assets/1-before-image_int8-qk.png) | ![Mountain village after full INT8](docs/assets/1-after-image_int8-attn.png) |

These are substantial differences, not negligible rounding noise. The tested
images were finite and reproducible, but visual inspection found changes in
details such as hair, clothing, flowers, buildings and foreground. NRMSE and
pixel MAE quantify difference from a reference; they are not perceptual
quality scores and do not mean perceived quality fell by the same percentage.
Three prompt/seed cases do not establish general image quality.

The VAE comparison is separate. For three fixed sampler latents, BF16+clfix
versus the FP32 VAE produced RGB MAE of about 0.30–0.36/255 and PSNR of
46.90–49.15 dB; about 22.50–23.49% of pixels differed by at least one 8-bit
level. This is not a measurement of the cumulative quality difference between
the complete optimized profile and the original pipeline.

Bitwise repeatability and boundary checks demonstrate consistency within the
tested optimized path. **They do not establish equivalence to the original
BF16/FP32 pipeline.** The combined profile has not been evaluated against that
pipeline across a broad prompt/seed set.

## Performance and measurement scope

The changes below were measured in **separate matched experiments with
different baselines and experiment series**. Do not add the savings together
or interpret them as one cumulative A/B test. The sampler timings exclude VAE
decoding unless the table says otherwise.

| Change tested | Four-step sampler median |
|---|---:|
| Fuse Q/K RMSNorm, RoPE and head-major layout preparation | 10.493 → 9.282 s |
| Add INT8 QKV/output projections and host-boundary integration | 9.336 → 7.474 s |
| Retune INT8 GEMM schedules | 7.392 → 6.994 s |
| Retune AIR K/V buffering and query-core schedule | 7.086 → 6.056 s |

These sampler comparisons retain 896 NPU dispatches per four-step sample.
The improvements therefore come from work per dispatch, CPU-side boundaries,
and data movement/layout as well as the NPU kernels—not simply from reducing
the number of launches.

In a separate eight-run VAE comparison, median decode time changed from
2.762 s to 1.219 s, and median sampler-plus-VAE time changed from 8.832 s to
7.322 s. These harness timings exclude model loading, text encoding and image
saving.

A production-node integration smoke run measured 5.787 s for sampling plus
1.512 s for VAE decode (7.299 s total). It completed 896 dispatches and 1,904
runtime boundary checks; a same-seed repeat latent was bitwise identical.
This was a single-run integration measurement, not a controlled benchmark
median. User-observed ComfyUI console runs include `Prompt executed` times in
the 6-second range; cache state was not controlled for those observations.

![INT8 generation run 1](docs/assets/int8_run_1.png)
![INT8 generation run 2](docs/assets/int8_run_2.png)
![INT8 generation run 3](docs/assets/int8_run_3.png)

These results describe Anima on the tested AMD hardware. They are not a
direct comparison with Qualcomm measurements that use different models,
devices and timing scopes.

Detailed experiment methods, individual runs, caveats and machine-readable
evidence are in the [reproducibility report](docs/anima-xdna-reproducibility.md)
and [`docs/evidence/`](docs/evidence/).

## How the execution paths work

### Standard BF16 path

The custom node replaces only the 28 Anima `transformer_blocks` with the
resident XDNA runtime. ComfyUI continues to run Qwen tokenization and the Anima
LLM adapter, latent and timestep embeddings, normalization, RoPE, softmax,
GELU, residual operations, sampling, final projection and VAE decoding on the
host.

With the default host AdaLN configuration, the standard path runs the
Q/K/V projection groups and supported Linear/attention GEMMs on XDNA. Weights,
contexts and XRT buffers remain resident across denoising steps. The regular
launcher uses baseline attention by default. Direct AIR attention is a
separate experimental opt-in.

#### Cache-backed MODEL loader

**Load Anima XDNA (Cache-backed)** can replace **Load Anima (BF16)** plus
**Load/Attach Anima XDNA Model**. It loads only the host layers and executes
the 28 blocks from the verified packed-weight cache, avoiding the duplicate
ComfyUI block Parameters. Connect its MODEL directly to the sampler in
ComfyUI `--cpu`. The original checkpoint is still required. The loader
alone does not enable the experimental INT8 profile.

Standard **Load LoRA** / **Load LoRA Model Only** nodes can be placed after
this loader, with the same supported LoRA types as the original workflow.
The first prompt with a new LoRA builds or verifies its effective packed
cache; base and LoRA MODELs can then be switched without reloading. Weight
hooks, bypass LoRA nodes, unsupported LoRA types and saving this
execution-only MODEL as a checkpoint are rejected. See the
[cache-backed loader guide](comfyui_xdna_nodes/README.md#cache-backed-execution-only-loader).

In one matched 512×512 Turbo/AIR run, peak process working set fell from
15.36 to 11.76 GiB (3.60 GiB / 23.4% less), with bitwise-identical latents
and pixel-identical images. This is not a 1024×1024 measurement; see the
[memory experiment](docs/anima-xdna-reproducibility.md#cache-backed-model-loader-and-512x512-memory-2026-11-17).
With one 512×512 LoRA, peak working set was 11.92 GiB versus 16.52 GiB for
the original LoRA workflow, again with bitwise-identical latents; see the
[LoRA experiment](docs/anima-xdna-reproducibility.md#cache-backed-loader-with-standard-lora-nodes-2026-11-17).

#### Loader execution modes

Use **execution_mode** on **Load Anima XDNA (Cache-backed)** in ComfyUI
or Comfy Desktop. Keep the existing MODEL connection to KSampler.

| Mode | Behavior |
|---|---|
| `Hybrid` (default) | Existing CPU + NPU path, including supported LoRAs and larger or rectangular images. |
| `NPU Fast` | NPU denoising with vector kernels and four-row time projections. Choose the step count in KSampler; it need not be a multiple of four. Image details can change at the same seed. |
| `NPU Reference` | NPU denoising with the slower reference kernels. Not an exact match for CPU math. |

For either NPU mode, use the [INT8/AIR profile](#enabling-the-experimental-int8-profile),
the [extra local kernels](comfyui_xdna_nodes/README.md#npu-preset-installation)
and unmodified native BF16 **Anima Turbo V1.1**. Set the latent to **512x512**,
length and batch size 1, **Euler/simple, CFG 1**, no mask or LoRA. The
1024x1024 example needs both dimensions changed. Switch modes without
restarting; the first sample after a switch repopulates device weights.
The [5.28 s measurement](#512x512-four-step-npu-denoising) is a warm
four-step sampler time, not the whole workflow. See the
[variable-step runs](docs/anima-xdna-reproducibility.md#variable-step-npu-fast-2026-12-19)
for other step counts.

#### 1024×1024 output

The standard path also accepts a 1024×1024 latent (`[1,16,1,128,128]`, 4096
image tokens). Every XDNA dispatch is split into the 1024-row and 1024-key
kernel shapes that are validated at 512×512, so both resolutions share the
resident weights and the compiled kernels. A block uses 76 dispatches. Other
resolutions than 512×512, [768×768](#768768-output), 1024×1024 and the
[rectangular sizes below](#rectangular-output) raise an error; there is no CPU fallback.

- **Attention backend.** Baseline attention (leave
  `ANIMA_XDNA_ATTENTION_BACKEND` unset or set it to `baseline`) is the default
  and the reference path. Experimental AIR attention
  (`ANIMA_XDNA_ATTENTION_BACKEND=air`) also accepts 4096 tokens, but needs an
  additional `self4096` artifact beside the `self` and `cross` ones; see the
  [AIR attention at 1024×1024](anima_xdna_poc/README.md#air-attention-at-1024x1024)
  section. The experimental INT8 profile also accepts 4096 tokens when AIR
  attention has the `self4096` artifact; see
  [INT8 at 1024x1024](#int8-at-1024x1024) below.
- **Speed.** With baseline attention on the test machine, one 28-block pass
  takes about 54 s. A sampler step therefore takes about 55 s with CFG 1 and
  roughly twice as long with CFG > 1. A 4-step Turbo V1.1 prompt took 251 s,
  including loading and VAE decoding. With AIR attention, a 28-block pass
  takes about 19 s (44 dispatches per block instead of 76) and the same
  prompt took 108 s on the first run and 82 s on a second run with a
  different seed.
- **AIR quality.** AIR attention is **not** quality-equivalent. For one fixed
  seed, the decoded 1024×1024 image differs from the baseline-attention image
  by MAE 22.1/255 (PSNR 15.3 dB): the composition matches and neither image
  shows tile seams, but details change. A latent-space comparison at 1024×1024
  was not measured. Keep baseline attention for quality-sensitive work.
- **Memory.** Host memory use is much higher than at 512×512. On a 24 GB
  system, about 1 GB remained free during sampling.

See the [1024×1024 tiling section](docs/anima-xdna-reproducibility.md#anima-1024x1024-by-tiling-xdna-dispatches-2026-11-16)
and the [AIR 4096-key section](docs/anima-xdna-reproducibility.md#air-attention-at-4096-keys-for-1024x1024-2026-11-16)
of the reproducibility report.

#### Rectangular output

Set the following **width** and **height** in `EmptyCosmosLatentVideo`,
with **length = 1** and **batch_size = 1**. Keep the existing loader and sampler.

| Output (width × height) | Latent shape | Patch grid (height × width) | Image tokens | AIR artifact |
|---|---|---|---:|---|
| 512×768 | `[1,16,1,96,64]` | 48×32 | 1536 | `self1536` |
| 768×512 | `[1,16,1,64,96]` | 32×48 | 1536 | `self1536` |
| 512×1024 | `[1,16,1,128,64]` | 64×32 | 2048 | `self2048` |
| 1024×512 | `[1,16,1,64,128]` | 32×64 | 2048 | `self2048` |
| 768×1024 | `[1,16,1,128,96]` | 64×48 | 3072 | `self3072` |
| 1024×768 | `[1,16,1,96,128]` | 48×64 | 3072 | `self3072` |

RoPE uses separate height and width coordinates, even when the orientations
share an AIR artifact. At 1536 tokens, a 512-row tail is zero-padded to a
full 1024-row tile and trimmed afterwards. At 2048 and 3072 tokens,
two and three full tiles respectively need no padding.

Baseline attention reuses existing kernels. AIR and the experimental INT8
profile need the matching artifact above alongside `self` and `cross`.
The published alpha.4 bundle **does not include `self1536`, `self2048` or `self3072`**:
update the custom-node source and
[build the additional artifacts](anima_xdna_poc/README.md#air-attention-at-rectangular-resolutions).
Do not substitute a different key count or pad AIR keys, because that
changes softmax. A missing artifact produces an explicit error, not a CPU fallback.

The INT8 launcher and workflow otherwise stay unchanged. AIR/INT8 remain
experimental and are not quality-equivalent to the standard BF16 path.
The [rectangular generation record](docs/anima-xdna-reproducibility.md#512x768-portrait-generation-on-npu-2026-12-13)
and [2:1 generation record](docs/anima-xdna-reproducibility.md#512x1024-and-1024x512-on-npu-2026-12-17)
document INT8/NPU generation and same-seed repeats at all six rectangular sizes.
For image-to-image at 512×1024 or 1024×512, encode an image of the target
size with `VAEEncode` and connect it to `KSampler.latent_image` instead of
`EmptyCosmosLatentVideo`. Use the same Qwen VAE for encoding and decoding;
the measured example used `denoise=0.5`.

#### 768×768 output

A 768×768 latent (`[1,16,1,96,96]`, 2304 image tokens) is two full
1024-token tiles plus a 256-token tail. The tail is zero-padded to a full
tile and the padded output is dropped, so the real rows are computed exactly
with the same kernels and resident weights. A block uses 51 dispatches with
baseline attention, 33 with AIR attention and 24 with the INT8 profile.

- **Artifacts.** Baseline attention needs nothing else. AIR attention and the
  experimental INT8 profile need a `self2304` AIR artifact beside `self` and
  `cross`, because AIR keys cannot be padded. The alpha.4 runtime bundle, and
  therefore the one-shot installer's INT8 profile, includes it. For an AIR
  directory set up by hand, build it as described in
  [AIR attention at 768x768](anima_xdna_poc/README.md#air-attention-at-768x768).
  Without it a 768×768 prompt stops with an explicit error.
- **Speed.** On the test machine, running on battery power and slower than
  for the other figures in this README, a 4-step, CFG 1 Turbo V1.1 prompt
  sampled in 192.5 s with baseline attention, 76–83 s with AIR BF16, and
  48.0 s (first prompt) and 20.4 s (warm) with INT8. Warm INT8 at 1024×1024
  took 31.7–32.1 s in the same session.
- **Quality.** Neither AIR nor INT8 is quality-equivalent. For one fixed
  seed, the AIR image differs from the baseline-attention image by MAE
  16.9/255 (PSNR 17.7 dB), and the INT8 image from the AIR image by MAE
  21.8/255 (PSNR 15.9 dB). No image showed tile seams.
- **Memory.** On a 24 GB system, at least 2.9 GiB (baseline attention),
  3.3 GiB (AIR BF16) and 4.8 GiB (INT8) remained free during sampling.

See the [768×768 section](docs/anima-xdna-reproducibility.md#anima-768x768-by-zero-padding-the-tail-tile-2026-12-01)
of the reproducibility report.

### Experimental INT8/AIR profile

The `int8-attn-l1k64-nq8pp` profile is deliberately separate from the standard
path and is selected only through explicit configuration. It includes:

- Symmetric W8A8 INT8 MLP, QKV and attention output projections with INT32
  accumulation.
- Fused CPU processing around quantization/dequantization, modulation,
  gated residuals, and Q/K RMSNorm, RoPE and head-major layout conversion.
- Fixed-shape INT8 GEMM schedules tuned for the validated matrix dimensions.
- A direct MLIR-AIR attention kernel using the tested 8-query-core,
  K/V ping-pong schedule. Attention QK, softmax and AV remain BF16; this
  attention kernel is authored in MLIR-AIR, not lowered by Triton.
- An opt-in BF16/channels-last/clfix path for
  `qwen_image_vae.safetensors`.

The runtime validates required artifacts and settings, checks hybrid attention
boundaries on the first four forwards, and raises errors instead of silently
falling back on unsupported cases. This fixed-shape experimental profile is
not a general quantization mode.

#### 512x512 resident NPU chain

`ANIMA_XDNA_AIR_CHAIN_DIR` enables **all 28 transformer blocks on the NPU**
with a local source build and the verified native Turbo V1.1 INT8 cache
(no LoRA). Rebuild the ten AIR kernels: the chain needs the updated `down`
GEMV. Select only one of the chain, block or MLP experiments at a time.

The chain retains about 1.97 GiB of weights and parameters in XRT buffers.
Only the last block's output is read back. The text encoder, VAE, outer
model layers and Euler updates still use the CPU. This is a correctness
experiment, **not a speedup**: four steps took 293.68 s warm versus 4.92 s
hybrid, with identical latent and RGB bytes for the measured seed.
Leave the variable unset for normal use. See
[build instructions and results](docs/anima-xdna-reproducibility.md#512x512-resident-npu-chain-2026-12-19).

#### 512x512 NPU denoising loop

Set `ANIMA_XDNA_AIR_DENOISE_DIR` alongside `ANIMA_XDNA_AIR_CHAIN_DIR` to
run **denoising from VAE latent to VAE latent on the NPU**. This includes
both Wan21 conversions, noise mixing, timestep embedding, input and output
projections, all 28 blocks and every Euler update. The CPU handles Qwen,
the text adapter, sampler setup, XRT control and VAE decode. This path
requires 15 more locally built AIR kernels, `euler`, CFG 1 and one unmasked
512x512 latent. Unsupported settings fail rather than falling back.

Four steps took **324.33 s warm**. Without a progress callback the only
readback was the final 256 KiB latent. With or without progress, the latent
and RGB matched a hybrid control using binary64 timestep sin/cos rounded to
FP32, **not** the stock CPU math library. The optional
`ANIMA_XDNA_AIR_DENOISE_SINUSOID=host` verification mode reproduced the
stock hybrid bytes for the measured inputs but is not NPU-only. See
[build instructions and results](docs/anima-xdna-reproducibility.md#512x512-npu-denoising-loop-2026-12-19).

#### 512x512 fast block normalization

With the resident chain, optionally build `--stages norm_fast` and set
`ANIMA_XDNA_AIR_FAST_NORM_DIR` to the resulting `norm_fast` directory
before startup. This replaces only the block LayerNorm, modulation and
INT8 quantization kernel. Unset it and restart for the original arithmetic.

In a matched four-step NPU denoising run without progress callbacks, these
336 launches fell from **143.05 s to 0.35 s** and the warm sampler from
**323.81 s to 184.46 s**. The isolated median was still slower than the
10-thread CPU path (1.079 vs 0.426 ms). This is **not bit-exact**: the
same seed produced visibly different details. See the
[build and comparison](docs/anima-xdna-reproducibility.md#512x512-vector-block-normalization-2026-12-19).

#### 512x512 fast QKV preparation

With the resident chain, build `--stages heads_fast heads512_fast` and set
`ANIMA_XDNA_AIR_FAST_QKV_DIR` to the **parent** of those two directories.
This independently replaces Q/K/V dequantization and head layout, Q/K
RMSNorm and self-attention RoPE. Unset it and restart for reference QKV.

With fast block normalization already enabled, the 672 preparation calls
fell from **69.88 s to 0.90 s**. The four-step warm NPU sampler without
progress callbacks fell from **184.46 s to 115.19 s** (37.5% shorter).
This is **not bit-exact**: details changed at the same seed. See the
[build and comparison](docs/anima-xdna-reproducibility.md#512x512-vector-qkv-preparation-2026-12-19).

#### 512x512 fast projections, residuals and GELU

With the NPU denoising loop enabled, set `ANIMA_XDNA_AIR_FAST_DENOISE_DIR`
to the **parent** of the six locally built kernels below. This switches
both halves of each input and output projection, gated residuals and
GELU with INT8 requantization together. It does not enable fast block
normalization or QKV automatically. Unset it and restart to revert just
these six kernels.

With fast normalization and QKV kept on, the four-step warm sampler
fell from **115.19 s to 33.02 s** (71.3% shorter, no progress callbacks).
The CPU text encoder and VAE are outside this timing. This mode is
**not bit-exact**: the same seed changed the pose and clothing details.
See [build commands and comparison](docs/anima-xdna-reproducibility.md#512x512-vector-projections-residuals-and-gelu-2026-12-19).

#### 512x512 four-step NPU denoising

Set `ANIMA_XDNA_AIR_FAST_STEPS_DIR` to the **parent** of the eight
[locally built kernels](docs/anima-xdna-reproducibility.md#512x512-four-step-npu-denoising-2026-12-19).
This requires the full NPU loop. It batches time and AdaLN projections
in groups of four, and vectorizes AV quantization and final LayerNorm.
Only the projections are padded; five steps still run five Euler updates.
Schedules of up to 32 steps can reuse cached NPU modulations after a seed
or prompt change. Changing the weights or schedule invalidates the cache.
Longer schedules reuse one group of buffers and recompute the modulations.
Unset the variable and restart to restore the previous path.

With all three earlier fast options enabled, the Turbo V1.1 sampler took
**7.74 s** on first use, **5.53 s** with weights resident but the time
cache empty, and **5.28 s** with a cache hit (median of three, down from
33.02 s). These times exclude model preparation, text encoding and CPU
VAE decode. Cache hits matched recomputation byte for byte, but the new
arithmetic changed image details compared with the previous fast mode.

#### 512x512 NPU block experiment

Set `ANIMA_XDNA_AIR_BLOCK_DIR` before startup to run **all model operations
in transformer block 0** on the NPU, including AdaLN. Only the final BF16
hidden state is read back. This requires a local source build, the optimized
INT8/AIR profile and the verified native Turbo V1.1 INT8 cache, without LoRA.
Blocks 1–27 remain hybrid. The text encoder, VAE, outer model layers and
Euler updates still run on the CPU.

In a fixed-seed four-step run, the warm sampler took 15.44 s versus 4.92 s
for the hybrid control, with identical latent and RGB bytes. Leave this
variable unset for normal use. It cannot be combined with the MLP experiment
below. See [build instructions and results](docs/anima-xdna-reproducibility.md#512x512-complete-npu-block-2026-12-19).

#### 512x512 AIR MLP and residual experiment

With a source build, `ANIMA_XDNA_AIR_MLP_DIR` opts into two additional
Peano/MLIR-AIR kernels: the INT8 MLP middle and the three gated residuals
per block. This is **not NPU-only denoising or a speedup**. In a four-step
Turbo V1.1 run, the warm sampler took 69.75 s versus 5.00 s with the
ordinary INT8/AIR profile, with matching latent and decoded RGB bytes.
Leave the variable unset for normal use. See the
[build instructions and measurements](docs/anima-xdna-reproducibility.md#512x512-air-mlp-and-gated-residuals-2026-12-19).

#### INT8 at 1024x1024

The profile also runs 1024×1024 (4096 tokens) by running its 512×512 INT8
kernels once per 1024-row tile. It needs the AIR `self4096` artifact beside
`self` and `cross` (without it a 1024×1024 run stops with an explicit error),
and works best with **Load Anima XDNA (Cache-backed)**. On the test machine a
4-step, CFG 1 Turbo V1.1 prompt took about 49–55 s for sampling in a fresh process
(the first prompt runs the checked, sequential path) and 21.2–22.7 s on warm
prompts, plus about 5–7 s VAE decode; cache-backed AIR BF16 took 71 s for
sampling in a fresh process. Peak working set while sampling was 10.3–11.9 GiB
instead of 13.1 GiB, leaving about 4.7–6.3 GiB of system memory free. INT8 is **not**
quality-equivalent: for one fixed seed the decoded image differs from the AIR
BF16 image by MAE 24.3/255 (PSNR 14.9 dB).

After the checked first prompt, the host work around each NPU job (norm,
quantization, GELU, gated residual, AIR input/output handling) runs while the
next NPU job executes, and AIR attention tiles alternate with the attention
output projection on the NPU. The output is bitwise identical to the
sequential schedule and warm sampling was about 18% faster. It is on by
default; set `ANIMA_XDNA_INT8_OVERLAP=0` to use the sequential schedule.
Details, limits and the single-machine caveats are in the reproducibility
report: [host/NPU overlap](docs/anima-xdna-reproducibility.md#int8-at-1024x1024-with-hostnpu-overlap-2026-11-17)
and [AIR attention overlap](docs/anima-xdna-reproducibility.md#air-attention-overlap-at-1024x1024-2026-11-17).

The profile runs 768×768 the same way, with the `self2304` artifact from the
alpha.4 runtime bundle; see [768×768 output](#768768-output).

#### Faster Base v1.0 sampling at 1024x1024

With CFG above 1, every sampler step runs the 28 blocks twice, once for each
prompt. For Anima Base v1.0 at 1024x1024 and CFG 2, measured with **Load Anima
XDNA (Cache-backed)**, the INT8 profile, AIR `self4096` attention with
host/NPU overlap and Euler/simple, two workflow settings cut median warm
sampling time from 341 s at 30 steps to 149 s (−56%). A visual check (one
viewer, three seeds, one prompt) found that both keep the basic image quality:

- **20 steps instead of 30.** Set the KSampler's `steps` to 20; keep CFG 2.
- **CFG 1 in the last 14 steps.** Pass the MODEL through ComfyUI's core
  **CFG Override** node (`model/sampling/guiders`) before the KSampler, with
  `cfg` 1.0, `start_percent` 0.275 and `end_percent` 1.0. At CFG 1 ComfyUI
  evaluates only the positive prompt, so these steps take half as long. In
  them the negative prompt has no effect and guidance toward the prompt is
  weaker.

| KSampler steps | CFG Override `start_percent` (steps at CFG 1) | 28-block passes per image | Median sampler (s) | Versus 30 steps |
|---:|---|---:|---:|---:|
| 30 | not used | 60 | 341.41 | — |
| 20 | not used | 40 | 228.84 | −33.0% |
| 20 | 0.675 (15–20) | 34 | 194.53 | −43.0% |
| 20 | 0.475 (11–20) | 30 | 171.82 | −49.7% |
| 20 | 0.275 (7–20) | 26 | 149.09 | −56.3% |

Against 30 steps, 20 steps differ in fine detail. CFG 1 in the last 14 steps
showed further subtle changes, such as whether the mouth is open in one of the
three images, without breaking the images; to stay closer to CFG 2, use
`start_percent` 0.475 or 0.675. These step ranges hold for 20 steps with the
simple scheduler; other step counts or schedulers select other steps.
ComfyUI's LazyCache node was rejected: already at threshold 0.1, outlines
blurred and the images looked unfinished. None of these settings is a default,
and the included workflow remains the 4-step Turbo V1.1 example.

Timings exclude loading, text encoding and VAE decode (about 6 s). The rows
without CFG Override come from the
[step-count sweep](docs/anima-xdna-reproducibility.md#base-v10-at-1024x1024-30-24-and-20-euler-steps-2026-12-01),
the others from a
[second series](docs/anima-xdna-reproducibility.md#base-v10-at-1024x1024-cfg-1-late-in-20-euler-steps-2026-12-01)
whose 20-step CFG 2 controls reproduced the step-count sweep's 20-step images
bit for bit, in a median 228.63 s; see also the
[LazyCache sweep](docs/anima-xdna-reproducibility.md#base-v10-at-1024x1024-lazycache-at-20-euler-steps-2026-12-01).

## Supported configuration

The validated configuration is:

- Windows x64, AMD XDNA 2 / AIE2P (`npu2`) with a compatible AMD NPU driver.
- XRT SDK 2.21.75 and Triton-XDNA
  `3.6.0.2026093004+75679dc`.
- Python 3.13 for the validated Windows `pyxrt` ABI; CPU tests support Python
  3.10 and newer.
- ComfyUI API validated at commit
  `170594057a22673349ddf0a3d88624b7fa5865bb`.
- Anima Base v1.0, Turbo V1.1, the validated WAI Nova Anima Turbo LoRA
  Ver V1.0 full checkpoint, or Radiance Turbo Anima v2.0.
- Batch 1 and adapted Qwen context `[1, 512, 1024]`, with 512×512,
  512×768, 768×512, 512×1024, 1024×512, 768×768, 768×1024, 1024×768
  or 1024×1024 output (width × height; 1024, 1536, 2048, 2304, 3072 or 4096 image tokens).
  Baseline attention reuses the existing kernels. Experimental AIR/INT8
  require the matching `self1536`, `self2048`, `self2304`, `self3072` or `self4096`
  artifact for larger images. The rectangular artifacts must be built
  separately; they are not in the alpha.4 runtime bundle.
- BF16 execution weights and block activations; the sampler latent is FP32.

Compatible F16 or F32 Anima sources are normalized to BF16 when the local
packed cache is built. The source checkpoint remains unchanged. Cache identity
retains the raw source hash and dtype while the MODEL/source comparison uses
the normalized BF16 execution weights.

The standard path supports ordinary additive Anima LoRAs and the narrowly
scoped hybrid Turbo LoRA Q/K norm `.diff` patches described below. Preview and
Aesthetic checkpoints, LLLite, LoHa/LoKr/OFT/DoRA, other patch formats,
training and other shapes are unsupported. INT8 is supported **only** by the
separate experimental profile described above.

Model weights, packed caches and captured tensors are not distributed. The
INT8 profile's fixed-shape XDNA runtime artifacts and four host-kernel DLLs
are available as a versioned Windows x64 release bundle; they are not
included in the Python wheel or source archive. Obtain model files from their
authorized sources and review their licenses separately.

## Installation

### One-shot Windows installer

`tools\install_windows.ps1` builds a dedicated CPU + NPU installation in one
directory: ComfyUI at the validated commit, a 64-bit Python 3.13 virtual
environment with CPU PyTorch, the Triton-XDNA toolchain, this custom node,
the XRT SDK 2.21.75 and, for the INT8 profile, the
[experimental INT8/AIR runtime bundle](#enabling-the-experimental-int8-profile).
Other Python and ComfyUI installations are not modified.

Prerequisites:

- Windows x64 with an AMD XDNA 2 NPU and the AMD Ryzen AI NPU driver
  (`C:\Windows\System32\AMD\xrt-smi.exe` must exist).
- Git for Windows.
- Visual Studio 2022 Build Tools with the **Desktop development with C++**
  workload. Triton-XDNA compiles its launcher with MSVC.
- 64-bit Python 3.13 from python.org, found through the `py` launcher or
  passed with `-PythonExe`.
- The four Triton-XDNA toolchain wheels (`triton-xdna`, `mlir-air`,
  `mlir-aie-no-rtti`, `llvm-aie`) in one local directory, at the exact
  versions in [`tools/windows-cp313-constraints.txt`](tools/windows-cp313-constraints.txt).
  The installer does not download them. Upstream nightly wheels rotate, and
  the validated `mlir-air` nightly is no longer published upstream.

Clone the repository anywhere and run the installer from its root:

```powershell
git clone https://github.com/uppiy47g/anima-xdna-comfyui.git
cd anima-xdna-comfyui
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\install_windows.ps1 `
  -RuntimeProfile int8 -WheelDirectory "<WHEEL_DIR>" -ModelsDirectory "<MODELS_DIR>"
```

Use `-RuntimeProfile standard` for the standard BF16 path only. The
installation goes to `%USERPROFILE%\ComfyUI-AnimaXDNA` unless `-InstallRoot`
names another new or empty directory; prefer an ASCII path. `-ModelsDirectory`
is optional and writes an `extra_model_paths.yaml` for a directory containing
`diffusion_models`, `text_encoders`, `vae` and `loras` folders. No models are
downloaded. `-RuntimeBundlePath` uses a local copy of the release bundle,
`-XrtSdkDirectory` an existing XRT SDK, and `-NumThreads` overrides the
10 host threads. Rerunning into the same directory reuses its ComfyUI checkout
and virtual environment. To update an existing installation, for example for
768×768 output, update this checkout and rerun the installer with the same
`-RuntimeProfile` and `-InstallRoot`: it copies the updated custom node and
adds the new runtime bundle files, backing up any file it replaces.

The installer probes the NPU, requires target `npu2` and runtime `xrt`, and
loads ComfyUI with the node once (`--quick-test-for-ci`). It writes:

- `run-xdna.ps1`, a command-line launcher on `127.0.0.1:8190`.
- `xdna-runtime\anima-xdna.json`, the runtime profile, XRT SDK location and
  Triton cache directory. The custom node reads this file at startup, so
  neither the launcher nor Comfy Desktop needs environment variables.
  Variables that are already set take precedence; `ANIMA_XDNA_CONFIG` selects
  a different file.
- The **Anima XDNA Cache-backed 1024** workflow in `user\default\workflows`.

To use it from Comfy Desktop, choose **Add Existing Instance**, select the
installation directory and its `.venv`, and set the `--cpu` startup
arguments shown at the end of the installer output; see
[Comfy Desktop](#comfy-desktop). The first prompt in a new installation also
compiles Triton kernels into the cache and is slower.

### Manual installation

Use an isolated ComfyUI installation and install the node into the same Python
environment that starts ComfyUI. Clone the repository using the expected
custom-node directory name:

```powershell
git clone https://github.com/uppiy47g/anima-xdna-comfyui.git `
  "<COMFYUI_ROOT>\custom_nodes\anima-xdna-comfyui"
cd "<COMFYUI_ROOT>\custom_nodes\anima-xdna-comfyui"
```

Install the ABI-matching Windows XRT `pyxrt`, Triton-XDNA/MLIR/LLVM-AIE
wheels and CPU PyTorch first, following the
[Windows runtime prerequisites](anima_xdna_poc/README.md#windows-prerequisites).
Then install the package using the ComfyUI interpreter:

```powershell
& "<XDNA_VENV>\Scripts\python.exe" -m pip install -e .
$env:XRT_DEV_DIR = "<XRT_SDK_DIR>"
& "<XDNA_VENV>\Scripts\anima-xdna-probe.exe"
```

The probe must report target `npu2` and runtime `xrt`. Missing hardware or
dependencies are errors, not successful fallback. Do not set `XILINX_XRT` on
Windows.

Copy the [model-path template](examples/extra_model_paths_anima_xdna.yaml)
outside the repository and replace its placeholders locally. Start the
standard ComfyUI path with:

```powershell
.\examples\run_comfyui_xdna.ps1 `
  -ComfyUIRoot "<COMFYUI_ROOT>" `
  -XDNAVenv "<XDNA_VENV>" `
  -XRTDevDir "<XRT_SDK_DIR>" `
  -ModelPathsConfig "<USER_MODEL_PATHS_YAML>"
```

This launcher binds to localhost and uses `--cpu` for the host pipeline. The
repository registers only Anima XDNA nodes; no LoRA Bridge converter or
activation-capture package is needed.

### Comfy Desktop

The Desktop window can run a CPU + NPU installation as a
**Tracked / Git Clone** instance. Select its XDNA virtual environment and keep
`--cpu` in **Manage > Startup Args**. An installation created by the one-shot
installer needs nothing else. Desktop does not run the PowerShell launchers;
for a manual installation, provide their settings with an
`xdna-runtime\anima-xdna.json` file or with instance environment variables.
Existing GPU instances and the validated Python/XRT stack need not change.
See the [Desktop setup guide](docs/comfy-desktop.md) for INT8/AIR settings,
shared model storage, 512x512/1024x1024 use and rollback.

## Using the standard path

1. Load a native Anima model with **Load Anima (BF16)**. The loader supports
   `diffusion_models:` transformer files and `checkpoints:` full checkpoints.
   The standard ComfyUI `UNETLoader` does not expose the same explicit BF16
   contract on the validated CPU setup.
2. Connect it to **Load/Attach Anima XDNA Model**. For a supported Anima LoRA,
   place standard **Load LoRA** or **Load LoRA Model Only** nodes before the
   attach node.
3. Keep `checkpoint` set to **Auto (from MODEL)**. The BF16 loader records the
   exact source and the attach node reuses it. A manually selected source must
   contain matching block weights.
4. Connect the returned MODEL to the normal sampler.
5. Use **Anima XDNA Runtime Status** to inspect cache state, timings,
   dispatches, transfers, BO population, allocations and resident reuse.
6. Use **Unload Anima XDNA Runtime** when an immediate runtime release is
   needed.

The MODEL is cloned and not modified. Before XRT opens, the wrapper computes a
canonical digest over all 560 block tensors and rejects source mismatches
before buffer population or dispatch. If the source is F16 or F32, a verified
BF16 packed cache is created or reused without modifying the checkpoint.

The validated WAI Nova file is a full ComfyUI checkpoint containing Anima,
Qwen and VAE tensors, not a standalone LoRA delta. The BF16 loader extracts
its `model.diffusion_model.*` Anima component; use normal Qwen and VAE workflow
nodes for the remaining components, and reference the same full checkpoint as
the XDNA source.

`qkv_chaining` defaults to enabled and groups the three Q/K/V projection
launches within each attention module. It does not fuse LayerNorm/AdaLN,
RMSNorm, RoPE, softmax, GELU, gates or residual operations; those remain on
CPU in the standard path. `rebuild_cache=true` recreates the packed cache when
the attach node executes. ComfyUI caches node results for unchanged inputs;
toggle the option back before requesting a later rebuild. `cache_dir` may
point to another user-writable ASCII path, but not into the model directory.

Supported additive LoRAs are materialized non-destructively into exact BF16
effective weights, with a separately verified packed cache for each distinct
560-tensor fingerprint. The attach node follows ComfyUI's model-management
lifecycle so switching from a LoRA workflow back to the base model restores
the correct shared weights before verification. Hybrid Turbo LoRAs may also
contain exact additive `.diff` tensors for self/cross-attention Q/K norm
weights. LoHa, LoKr, OFT, DoRA, reshape/mid-weight LoRA, other block diff/bias
patches and runtime transformer patches stop before NPU dispatch rather than
being silently ignored.

## Enabling the experimental INT8 profile

The [one-shot installer](#one-shot-windows-installer) with
`-RuntimeProfile int8` performs all of the following steps. For a manual
installation, first install the custom node and the ABI-matched Windows XRT,
`pyxrt`, Triton-XDNA/MLIR/LLVM-AIE dependencies as described above. The
profile bundle does not install ComfyUI, Python, the AMD driver/XRT stack,
model weights, or the Python dependencies. It supplies the fixed-shape
INT8/AIR artifacts, including the `self2304` and `self4096` AIR artifacts
for 768x768 and 1024x1024, the four prebuilt host-kernel DLLs, and the
profile launcher.

The cache-backed loader uses one [persistent INT8 weight cache](docs/comfy-desktop.md#persistent-int8-weights)
for native Turbo V1.1 at all three resolutions. The first use needs about 2 GiB
of additional disk space; set `ANIMA_XDNA_INT8_WEIGHT_CACHE=0` to keep the
original BF16 packed-weight path.

Stop ComfyUI, open PowerShell in the custom-node checkout, and run:

```powershell
.\tools\install_int8_runtime.ps1 -ComfyUIRoot "<COMFYUI_ROOT>"
```

The installer downloads the version-pinned bundle from the
[GitHub prerelease](https://github.com/uppiy47g/anima-xdna-comfyui/releases/tag/v0.2.0-alpha.4),
checks its GitHub SHA-256 digest and every payload file, then installs the
runtime under `<COMFYUI_ROOT>\xdna-runtime`, copies the DLLs into this node,
and places `run-xdna-int8.ps1` beside the existing `run-xdna.ps1`. Replaced
files are backed up in a timestamped folder. No model or user configuration
files are touched.

Launch with:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

The bundle is specific to the validated Windows x64 / AMD XDNA 2 configuration
and does not broaden the profile's fixed-shape constraints. For quality-
sensitive generation, use the standard launcher instead. Missing, mismatched
or corrupted runtime assets fail explicitly; there is no silent baseline
fallback. The installer does not change standard launchers.

To build the four host DLLs locally instead, use an x64 Visual Studio developer
PowerShell with MSVC and OpenMP support:

```powershell
.\examples\build_fused_host.ps1
```

The host requires OS-enabled AVX-512 F/DQ/BW/VL and the validated PyTorch
reduction behavior; it is not a portable CPU fallback. Artifact provenance
and reproduction details are in the
[reproducibility report](docs/anima-xdna-reproducibility.md).

## Historical baseline and evidence

The default resident Q/K/V-chained path historically executed 19 XRT
dispatches per block (532 per 28-block denoising step). Disabling
`qkv_chaining` selected the 23-dispatch control (644 per step). These figures
describe the standard BF16-era path and should not be confused with the
experimental INT8 profile's 896 dispatches per four-step sample.

The validated BF16+XDNA Turbo 8-step Euler/simple/CFG-1/seed-424242 workflow
reproduced the previous validated XDNA image pixelwise. Its latent differed
from the stock-FP32 CPU reference by 25.55% normalized RMS. The captured Base
chain also exceeded its strict 5% intermediate CPU-oracle gate (7.828% worst,
0.8407% final); Turbo uses a separate 10% intermediate / 2% final
captured-fixture gate. These are specific fixture comparisons, not blanket
quality-equivalence claims.

Development notes and experiment history are published in the
[reproducibility report](docs/anima-xdna-reproducibility.md), its
[schema-backed evidence](docs/evidence/anima-xdna-validated.json), and the
[development log](https://note.com/loyal_owl5720/m/m79af97ed02e5).

## Development checks

```powershell
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m compileall -q anima_xdna_poc comfyui_xdna_nodes
python -m build
git diff --check
```

The tests cover CPU functionality, evidence schemas, package behavior and
public-artifact privacy. Hardware tests skip when Triton-XDNA or the local
`ANIMA_XDNA_CHECKPOINT` / `ANIMA_XDNA_CHAIN_FIXTURE` inputs are unavailable;
a skip is not a hardware pass. Never commit model files, captures, packed
caches or generated binaries.

## License and provenance

MIT, with the original copyright notice preserved in [LICENSE](LICENSE).
This standalone project was extracted from the XDNA work in
`uppiy47g/anima-lora-style-bridge`, without its git history or LoRA conversion
functionality. See [provenance and migration scope](docs/provenance.md) for
source revisions, attribution, exclusions and the historical evidence
boundary.
