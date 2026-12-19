# Anima-compatible BF16 checkpoints on AMD XDNA 2

## Scope and claim

This repository demonstrates Anima Base v1.0, Turbo V1.1, and the WAI Nova
Anima Turbo LoRA Ver V1.0 full checkpoint with their 28 DiT transformer
blocks accelerated on AMD XDNA 2 through Triton-XDNA and XRT.
Safetensors remain the read-only source of truth. No ONNX conversion, Vitis AI
Execution Provider, or converted distributable model is used.

The original pipeline is CPU-hybrid. XDNA runs the expensive Linear and QK/AV GEMMs;
Qwen, patch/time/RoPE preparation, normalization, softmax, GELU, residuals,
final projection/unpatchify, sampling, and VAE decoding remain on the CPU.
“GPU-free primary DiT acceleration” therefore does not mean “NPU-only image
generation.” A display GPU may be active independently.

The optional [512x512 Turbo V1.1 modes](../README.md#loader-execution-modes)
move the entire denoising loop to the NPU. Text encoding, the text adapter
and VAE decoding still run on the CPU.

As of 2026-10-02, searches of public GitHub code and the general web for
combinations of Anima, XDNA/XDNA 2, and Triton-XDNA did not find another
Anima-specific end-to-end demo. The searches did find generic Triton-XDNA
kernel examples in [AMD's Triton-XDNA repository](https://github.com/amd/Triton-XDNA)
and non-Anima [Ryzen AI Stable Diffusion demos](https://ryzenai.docs.amd.com/en/latest/sd_demo.html).
This dated, non-exhaustive search is not an absolute novelty claim.

## Validated matrix

| Component | Validated value |
|---|---|
| Processor/NPU | AMD Ryzen AI 9 365 / Strix XDNA 2 |
| NPU target | `npu2` / AIE2P |
| Windows Python | 3.13.9 |
| PyTorch | 2.14.1+cpu |
| Triton-XDNA | 3.6.0.2026093004+75679dc |
| XRT SDK | 2.21.75 |
| ComfyUI | `170594057a22673349ddf0a3d88624b7fa5865bb` |
| Wrapper source | `737338d76bf2a7dcf9806aaba5d6d936499b95ab` |
| Models | Anima Base v1.0, Turbo V1.1, and WAI Nova Anima Turbo LoRA Ver V1.0, BF16 transformer |
| Shape | batch 1, latent `[1,16,1,64,64]`, 512×512, context `[1,512,1024]`; 1024×1024 (`[1,16,1,128,128]`) with baseline attention or, experimentally, AIR attention or the INT8 profile, see the 2026-11-16 and 2026-11-17 sections; 768×768 (`[1,16,1,96,96]`) on the same paths with a `self2304` AIR artifact (in the runtime bundle since alpha.4), see the [2026-12-01 section](#anima-768x768-by-zero-padding-the-tail-tile-2026-12-01); [512×768 and 768×512 with `self1536`, 768×1024 and 1024×768 with `self3072`](#512x768-portrait-generation-on-npu-2026-12-13), and [512×1024 and 1024×512 with `self2048`](#512x1024-and-1024x512-on-npu-2026-12-17), measured with INT8 and separately built artifacts |

The exact structured measurements and artifact digests are in
[`evidence/anima-xdna-validated.json`](evidence/anima-xdna-validated.json).
Unless explicitly labeled as Q/K/V-chained, the historical measurements below
describe the pre-chaining resident runtime (23 dispatches/block); the current
default is 19 dispatches/block and is recorded in the final optimization
milestone.

## Architecture and model files

The ComfyUI wrapper replaces the block loop after native patch embedding,
timestep/AdaLN setup, Qwen adaptation, and RoPE preparation, and before the
native final layer and unpatchify. The resident runtime keeps XRT device,
contexts, kernels, weights, and reusable BOs alive across denoising steps.
The current default performs 19 dispatches per block and 532 for all 28;
`qkv_chaining=false` selects the earlier 23/644 comparison path.

Base may use two different files:

1. Native ComfyUI `anima-base-v1.0.safetensors`, selected in `UNETLoader`.
2. Diffusers Base transformer `transformer/diffusion_pytorch_model.safetensors`,
   entered in `Load/Attach Anima XDNA Model`.

The second file supplies exact block weights to the packed cache. It does not
replace the native ComfyUI checkpoint. Model weights are not included here.
Review the model licenses and obtain both files from their authorized source.

Turbo uses its full native V1.1 checkpoint for both `UNETLoader` and the XDNA
`checkpoint` input. Supported schemas are Diffusers `transformer_blocks.*`,
native Base `net.*`, and native Turbo `model.diffusion_model.*`. The wrapper
computes a canonical full digest of ordered key, dtype, shape, and every byte
of all 560 consumed tensors. MODEL/source disagreement is rejected before XRT
opens or any weight BO is populated; Base and Turbo packed payloads cannot be
mixed. The validated canonical fingerprints are
`083d6f88949dec38ec35579dfd16ae96f4d453074b4fdfb6c0ed965c9cd76757`
for Base and
`066b4281037504b1b7200ecd65b4182fc765ed882ecd5ca650db7308246a8dee`
for Turbo.

## Isolated Windows setup

Use an ASCII-only user path for ComfyUI and compiler caches. Do not modify an
existing ComfyUI Desktop installation.

```powershell
py -3.13 -m venv <XDNA_VENV>
& <XDNA_VENV>\Scripts\python.exe -m pip install --upgrade pip
# Install official AMD/Xilinx Triton-XDNA, MLIR-AIR/AIE, LLVM-AIE and
# ABI-compatible pyxrt wheels as described in anima_xdna_poc/README.md.
$env:XRT_DEV_DIR = "<XRT_SDK_DIR>"
& <XDNA_VENV>\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& <XDNA_VENV>\Scripts\python.exe -m pip install -e "<THIS_REPOSITORY>"

git clone https://github.com/comfyanonymous/ComfyUI.git <COMFYUI_ROOT>
git -C <COMFYUI_ROOT> checkout 170594057a22673349ddf0a3d88624b7fa5865bb
# Install only missing ComfyUI requirements; do not replace the validated
# torch/Triton-XDNA stack.
```

Place a clone or directory junction of this repository under
`<COMFYUI_ROOT>\custom_nodes\anima-xdna-comfyui`. Copy
[`../examples/extra_model_paths_anima_xdna.yaml`](../examples/extra_model_paths_anima_xdna.yaml)
to a user-owned location and replace its placeholders. Never edit a
Desktop-generated model-path file for this setup.

```powershell
.\examples\run_comfyui_xdna.ps1 `
  -ComfyUIRoot "<COMFYUI_ROOT>" `
  -XDNAVenv "<XDNA_VENV>" `
  -XRTDevDir "<XRT_SDK_DIR>" `
  -ModelPathsConfig "<USER_MODEL_PATHS_YAML>" `
  -Port 8190
```

The launcher binds only `127.0.0.1`, uses ComfyUI CPU host mode, and forwards
additional arguments. The XDNA runtime remains available through
`XRT_DEV_DIR`, Triton-XDNA, and `pyxrt`.

## ComfyUI wiring

Use `Anima XDNA 2 / Load Anima (BF16)` to load the native Base or Turbo model,
then insert
`Anima XDNA 2 / Load/Attach Anima XDNA Model` between its MODEL output and the
normal sampler MODEL input. Leave `checkpoint` at `Auto (from MODEL)` to reuse
the exact read-only source recorded by the BF16 loader. A manual path remains
available for compatible MODELs loaded elsewhere and is still subject to the
same full fingerprint check. Leave `rebuild_cache=false`; leave `cache_dir` empty for
`%USERPROFILE%\.cache\anima-xdna\weights`, or use another user-owned ASCII
directory. Connect the wrapped MODEL to `Anima XDNA Runtime Status` when
collecting evidence. `Unload Anima XDNA Runtime` releases the attachment
before a model switch.

Ordinary additive Anima LoRAs can be inserted with ComfyUI's standard LoRA
nodes between the BF16 loader and XDNA attach node. Before reading the weights,
the attach node asks ComfyUI's public model-management API to activate that
exact ModelPatcher. This restores the base weights when switching from a LoRA
workflow to a no-LoRA workflow in the same process. The implementation then
reads ModelPatcher's ordered patch entries, computes each effective block tensor
on a private copy through ComfyUI's LoRA math and deterministic rounding,
normalizes it to BF16, and fingerprints every byte.
The cache build recomputes the fingerprint and atomically rejects patch
mutation. Cache hits verify the exact effective descriptor and packed payload.
Unsupported adapter or runtime patch types are rejected before XRT opens.
Hybrid Turbo LoRAs may additionally use ComfyUI's legacy
`("diff", (tensor,))` patch representation for the self/cross-attention Q/K
norm weights. Only those four canonical norm weights per block are accepted;
the tensor must have the exact base shape and finite values, and offsets,
custom functions, padding, `set`, `model_as_lora`, and other block diffs remain
rejected. Block-external patches continue through ComfyUI's normal CPU path.

The stock `UNETLoader` control does not offer BF16. On the validated
CPU-only ComfyUI setup, its default Anima dtype policy selects FP32 (the
Anima config supports BF16, FP16, and FP32; `should_use_bf16(cpu)` is false).
That expands the 3,875,565,568-byte 560-block BF16 source payload to
7,751,131,136 bytes of FP32 block Parameters. `Load Anima (BF16)` calls
ComfyUI's public `load_diffusion_model` API with an explicit
`model_options={"dtype": torch.bfloat16}` and refuses the result unless every
transformer-block Parameter remains BF16. The other 125 non-block parameters
are loaded through the same ComfyUI model path and remain subject to the
checkpoint/model configuration.

The XDNA attach status reports logical CPU block Parameter bytes, unique
underlying block storage bytes, dtype/numel breakdown, and non-block Parameter
bytes after model/checkpoint fingerprint equality is verified. It also warns
if the attached block Parameters are FP32. XRT BO population is reported
separately; it is not added to CPU Parameter bytes. We intentionally retain
all block Parameters: `ModelPatcher.clone()` shares the underlying model
module. ModelPatcher's normal managed load may patch or restore that shared
module when workflows switch, exactly as stock ComfyUI sampling does. The XDNA
cache builder itself calculates supported LoRA effective weights on private CPU
tensor copies and never writes them back, deletes them, or releases shared
model weights. The BF16 loader remains the supported memory reduction.

The explicit BF16 option changes CPU pre/post-block computation dtype compared
with CPU-default FP32. The native checkpoint values are BF16 in both Base and
Turbo; the XDNA block weights, canonical fingerprint, QKV dispatch path, and
output conversion remain unchanged. A full Turbo workflow comparison is now
recorded below. The status data records measured Parameter storage; transient
loader peak commit/working set and system-wide unified-memory pressure are
separate quantities and must not be inferred from the Parameter count alone.

On the validated CPU setup, fresh standalone ComfyUI processes loaded both
native checkpoints through the same public `comfy.sd.load_diffusion_model`
API: with explicit BF16 options and with stock default options. The default
path selected FP32. Both BF16 models matched their canonical fingerprints and
retained 3,875,565,568 unique bytes across 560 transformer-block Parameters;
the 125 non-block Parameters totaled 306,572,288 bytes. The corresponding
FP32 block storage was measured at 7,751,131,136 bytes (twice the BF16
allocation).

Windows `GetProcessMemoryInfo` measured process `PrivateUsage` commit after
load at 8,193,351,680 bytes (Base BF16) and 8,192,634,880 bytes (Turbo BF16),
versus 15,317,835,776 and 15,318,614,016 bytes with the stock FP32 loader.
That is a measured 7,124,484,096-byte Base reduction and 7,125,979,136-byte
Turbo reduction, about 46.5% of the stock-FP32 process commit. Peak private
commit was lower by about 7.13 GB in each paired fresh-process measurement.
Peak working set was 8.80 GB with BF16 versus 11.34 GB (Base) / 11.49 GB
(Turbo) with FP32. These are process-level before/after/peak counters, not a
claim that the BF16 parameter delta is all private resident RAM; page-fault
counts and working set are recorded separately. Full per-run values and
methodology are in the machine-readable evidence.

The actual `Load Anima (BF16)` and `Load/Attach Anima XDNA Model` nodes were
also invoked for Base and Turbo: both reported the expected model fingerprint
and block-byte count, their ModelPatcher clones shared the underlying module,
and unload closed the attachment. The XDNA coexistence path was additionally
exercised for both variants using the BF16-loaded native ComfyUI module:
`SharedRuntime` verified the packed cache
and complete model fingerprint, opened XRT, ran the real 28-block capture
twice, then closed and garbage-collected the runtime/model. Each first chain
populated 3,963,617,280 weight-BO bytes; each resident chain populated zero
additional weight bytes and reported 644 resident hits / 532 dispatches.
Measured first/resident chain times were 20.69/10.18 s for Base and
22.35/10.54 s for Turbo. This confirms cache identity and XRT residency while
the BF16 model is loaded, but it is not a sampler or image-quality run. During
these XRT runs, peak process private commit reached about 16.57 GB; after
`close()` and GC it remained 9.22 GB (Base) / 8.25 GB (Turbo), although the
working sets fell to about 0.74 GB. Python/runtime allocator behavior did not
return all commit before process exit. XRT BO byte counts and CPU Parameter
bytes remain separately reported because unified-memory allocations must not
be double-counted.

The exact Turbo workflow was then run through the actual BF16 loader and XDNA
attach nodes, followed by a fresh stock-FP32 CPU reference with matching
inputs: Qwen 3 0.6B, Qwen Image VAE, 512x512, seed 424242, Euler/simple,
CFG 1, 8 steps, and the prompt/negative prompt above. The BF16+XDNA run took
140.316 s API wall / 135.936 s Comfy execution; the FP32 CPU reference took
115.337 s API wall / 113.005 s execution. These are single measurements from
separate fresh server launches, not a controlled performance pair, and no
speedup is claimed.

The BF16+XDNA 512x512 output is **pixel-identical** to the previous validated
XDNA image. The fresh FP32 CPU run is also pixel-identical to the previously
validated CPU reference image, confirming the reconstructed workflow inputs.
Thus BF16 retained the existing XDNA decoded-image result: against the CPU
reference the image has PSNR 19.8551 dB, SSIM 0.824799, and 8-bit MAE 10.8841,
the same previously reported quality tradeoff. The BF16+XDNA latent compared
to the stock-FP32 CPU latent has normalized RMS error 0.255463, maximum
absolute error 3.86543, and mean absolute error 0.169834. The previous XDNA
latent differs from the stock-FP32 CPU latent; this CPU comparison remains a
quality limitation.

A later controlled BF16+XDNA re-verification used two sequential full samplers
in one ComfyUI prompt and one attached Turbo runtime: the first `KSampler`
took 120.737 s, and the resident `KSamplerAdvanced` took 100.639 s. The paired
prompt took 245.946 s API wall / 244.598 s Comfy execution; those totals
include both samplers and must not be interpreted as separate workflow times.
The runtime reported matching source/MODEL fingerprint
`066b4281037504b1b7200ecd65b4182fc765ed882ecd5ca650db7308246a8dee`, 560
BF16 block Parameters (3,875,565,568 bytes), 532 dispatches per chain, 16
chain runs, and 15 resident reuses. Its final resident call populated zero
weight bytes. Explicit unload closed the runtime and reduced the reference
count to zero.

Both decoded 512×512 RGB images were pixel-identical to one another, the
previous BF16+XDNA image, and the validated QKV-path image. The PNG SHA-256 is
`1e962e2672e57964c6e5028ebee8a5d4fe87b4006800676ab3289259527b2204`;
it is 387,989 bytes with one `prompt` metadata entry. The two latent tensors
were bitwise identical, and the first matched the previous BF16+XDNA latent
bitwise (max/mean absolute difference and normalized RMS are all zero). This
does not replace the FP32 CPU latent comparison above.

For this paired run, Windows `GetProcessMemoryInfo` sampled `PrivateUsage`
(private commit) and working set about every 0.5 s. Private commit was
2,340,446,208 bytes before the workflow, 9,422,262,272 after the BF16 loader,
10,627,514,368 after XDNA attach, and 10,819,514,368 before the first sampler.
The sampled maximum during the pair was 17,803,005,952 bytes private commit
and 10,231,619,584 bytes working set. After explicit runtime unload it was
11,112,161,280 bytes; after model unload/GC it returned to 2,354,520,064
bytes private commit and 448,348,160 bytes working set. The Windows peak
counters (19,189,141,504 bytes private commit / 10,489,434,112 bytes working
set) are cumulative over the server process lifetime, which included earlier
validation runs; the separately sampled pair maximum is the run-scoped
measurement. XRT BO storage is not included in these host counters. The last
resident-call status reported zero weight population; the verified packed
cache payload is 3,963,645,952 bytes, distinct from the previously measured
3,963,617,280-byte cold XRT weight-BO population.

This establishes a material CPU-model memory reduction without deleting or
replacing shared ModelPatcher Parameters. It does not demonstrate a runtime
speedup, and the latent-vs-CPU difference remains a limitation despite exact
decoded-image reproduction of the validated XDNA result.

The API JSON in [`../examples/anima_xdna_512_api.json`](../examples/anima_xdna_512_api.json)
is a minimal insertion/status fragment, not a redistributable model workflow.
Replace `<MATCHING_BASE_OR_TURBO_SAFETENSORS>` locally and merge the fragment
into the standard native Anima workflow. Select `base` or `turbo` placeholders
without mixing their sources. Prompt conditioning must use
Qwen 3 0.6B and decoding must use Qwen Image VAE.

## Packed cache and cold/warm behavior

The packed cache is a regenerable local derivative, not a model. It contains
verified transposed/padded BF16 payloads and layout metadata, never the source
safetensors container or a persistent device pointer. Its key includes source
tensor content, architecture/key map, layout ABI, future adapter/quantization
namespace, tool versions, and NPU target. Manifest and payload digests are
verified; build publication is locked and atomic.

F16 and F32 source tensors are explicitly converted to BF16 during packing.
The raw source identity remains unchanged and continues to determine cache
isolation and source-integrity checks. A separate BF16 execution fingerprint
is stored in the manifest and compared with the BF16 ComfyUI MODEL, so dtype
normalization does not weaken MODEL/source mismatch rejection. Runtime status
and the ComfyUI log report whether this derived cache was created or reused
and state that the original checkpoint is unchanged.

The validated 28-block entry contains 644 tensors, occupies 3,963,645,952
bytes, and has 88,080,384 bytes of padding. Cold build was 19.834–19.865 s;
a new-process verified warm hit was 4.330–4.546 s. BO upload is still required
once per process. A second wrapper call reused all 644 residents with zero
weight population and took 7.73 s total versus 26.73 s for the isolated cold
call.

Turbo uses the same 644-record layout but a distinct payload/cache identity:
cache key `932742447a74a7168f87fb63b59f8bd0d97bc998e627dcd01731513dabb1a94c`.
Its measured cold fingerprint/pack/total were 6.833/13.831/21.271 s; a new
process warm source check/payload verification/total were 0.030/3.744/3.853 s.
Of 448 block Linear tensors, all differ from Base; the 112 RMSNorm vectors
match. Therefore kernels/layouts are reusable but payloads are not.

## Correctness and performance evidence

| Gate | Result |
|---|---:|
| Exact block 0 max / mean absolute error | 0.0009765625 / 0.00002131443 |
| Dispatches per block, legacy → resident | 83 → 23 |
| 28-block steady time | 7.02, 7.03, 7.15 s |
| 28-block CPU oracle | 23.19 s |
| 28-block final normalized RMS | 0.007466678 |
| Real prompt, one step, CFG 3.5 normalized RMS | 0.04067577 |
| Real prompt, two steps, CFG 1.0 normalized RMS | 0.01818691 |
| Decoded image PSNR / SSIM | 36.3279 dB / 0.845809 |

Turbo V1.1 adds these controlled gates:

| Gate | Result |
|---|---:|
| Block 0 max / mean absolute error | 0.0009765625 / 0.0000213457 |
| Block 0 XRT dispatches | 23 |
| 28-block CPU / XDNA validation chain | 26.406 / 17.228 s |
| First / resident 28-block chain | 18.263 / 7.212 s |
| Resident dispatches / hits / weight population | 644 / 644 / 0 B |
| Worst transient / final normalized RMS | 0.0845512 (block 13) / 0.01003999 |
| Real Qwen one-step latent normalized RMS | 0.02649816 |
| 8-step image PSNR / SSIM / 8-bit MAE | 19.8551 dB / 0.824799 / 10.8841 |
| First / second 8-step workflow wall | 139.75 / 136.47 s |

Turbo's sparse high-magnitude activations amplify BF16 differences around
blocks 12-19, then recover. This is not hidden by widening Base's gate. Turbo
uses a separately declared 10% worst-intermediate ceiling and 2% final ceiling,
plus the strict single-block, real one-step, and decoded-image gates. The
second workflow reused the resident attachment and cached upstream nodes; no
kernel compilation occurred. Per-step logs fell from 28.77 s on the first
step to about 11.8-12.0 s steady. Workflow wall includes Qwen/model loading,
host stages, sampler, and VAE and is not an NPU-only benchmark.

Chain steady timings used one warmup followed by three measured repeats and
exclude the one-time stitched-kernel compile. The CPU oracle used the same
captured pre-block tensors. Cache cold-build and warm-hit figures came from
separate processes and report fingerprint/verification separately from BO
upload. Image comparison used identical prompt, negative prompt, seed,
sampler, step count, CFG, and initial latent. These controls are why the
20-step observation below is not included in the benchmark table.

The two-step evidence used seed 424242, Euler, 512×512, and the prompt/settings
recorded in the evidence JSON. The metadata-free outputs are:

| Reference | XDNA |
|---|---|
| ![Reference](assets/comfyui-reference-2step.png) | ![XDNA](assets/comfyui-xdna-2step.png) |

The Turbo evidence used the same documented prompt/seed, Euler, CFG 1,
`simple`, and eight steps. Local V1.1 metadata contained no sampler
recommendation; this is a locally validated setting initially informed by
local V1.0 guidance, not an official V1.1 recommendation.

| Turbo CPU reference | Turbo XDNA |
|---|---|
| ![Turbo reference](assets/anima-turbo-v11-reference-8step.png) | ![Turbo XDNA](assets/anima-turbo-v11-xdna-8step.png) |

A later user-observed 20-step run reported 533.94 s total and 25.59 s/it.
It lacked enough controlled metadata and instrumentation to be a benchmark.
Likewise, a low Task Manager NPU percentage is not an AIE utilization
measurement: short dispatches, synchronization, and substantial host work can
leave gaps in that UI graph.

## User-observed resident-prompt baseline after attachment cache fix

On 2026-10-08, the user reported ComfyUI console timings after the stable
attachment cache identity change in commit
`62dbd6063b69c0e20d327e991bfca8337fa24334`. The configuration details captured
were Turbo V1.1 BF16 + XDNA attached, 512×512, and four steps; prompt, seed,
sampler, scheduler, and CFG were not captured and are intentionally omitted.
This is a user-observed console record, not an independently rerun or
instrumented benchmark.

The cold first prompt took 105.34 s total and showed KSampler completing 4/4
in 01:15 at 18.90 s/it. Four unchanged prompts then took 56.86, 56.56, 57.04,
and 56.77 s total (mean 56.8075 s, range 56.56–57.04 s); their sampler rates
were 12.49, 12.53, 12.67, and 12.60 s/it (mean 12.5725 s/it, range
12.49–12.67 s/it). Progress elapsed displays were 00:49, 00:50, 00:50, and
00:50. The console showed complete model/VAE load lines only on the cold
prompt, with no model/VAE complete-load or BO setup lines between resident
prompts. This is consistent with reuse but is not a separate runtime/BO trace.

The user separately reported a prior CPU-only total range of 66.09–71.97 s.
That is not a same-run controlled comparison; the console timings above should
not be generalized as a benchmark. Full values and provenance are retained in
the machine-readable evidence record.

## Optimization follow-up: measured boundary accounting

The resident profiler reports stage wall time, XRT dispatches, H2D bytes,
device-to-host-visible output bytes, BO allocations/hits, host copies,
synchronization, and kernel/wait time. Earlier evidence counted no separate
D2H staging-buffer copy and consequently reported zero D2H bytes. That was
ambiguous: every GEMM output is synchronized from its BO before CPU-side
stages consume it. The new `d2h_host_visible_bytes` counter counts those
output bytes; it does not imply a second staging allocation. The older
`d2h_staging_bytes` name remains as a compatibility alias. Ordinary Linear
D2H sync time is separate. The Triton-XDNA `NPUChain` interface does not
expose separate output-sync timing, so its output bytes are counted while its
sync remains included in `kernel_and_wait_ms`.

Warm block-0 profiles on 2026-10-06 used deterministic synthetic inputs and
the exact Base and Turbo checkpoints. Base measured 334.47 ms wall, 60.71 ms
host stages, 269.62 ms NPU stages, 156,631,040 H2D bytes, and 314,048,512
device-to-host-visible bytes. Turbo measured 342.37 ms, 68.71 ms host,
268.66 ms NPU, and the same transfers. Both reported 23 dispatches, zero
allocations, 23 resident hits, and zero weight population on the measured run.
Their one-block normalized RMS errors against the CPU oracle were 0.0025100
and 0.0025191, respectively.

For a 28-block batch-1 chain, the measured per-block traffic projects to
644 dispatches, 4,385,669,120 H2D bytes, and 8,793,358,336
device-to-host-visible bytes. The eight-step figures are projections from
that block profile (5,152 dispatches, 35,085,352,960 H2D bytes, and
70,346,866,688 output bytes), not a new ComfyUI workflow measurement. The
ComfyUI server was not running during this phase, so the validated 136.47 s
Turbo workflow baseline was not rerun and no end-to-end speedup is claimed.

At the end of this profiling-only phase, the first candidate fusion, applying attention scale in the final head
matmul, was tested on the validated toolchain and rejected. Adding a scalar
epilogue caused AIR compilation to fail with `iterator_interchange` length 4
for an operation with 2 loops, both with and without an explicit BF16 cast.
The experimental path was removed. Attention scaling, normalization, RoPE,
softmax, GELU, and residual operations remain on CPU; dispatch count and
numerical behavior were unchanged in that phase. The later Q/K/V chaining
milestone below reduces projection dispatches but does not migrate those
host-side operations.

| Stage or gate | Status in this phase | Evidence / limitation |
|---|---|---|
| AdaLN/LayerNorm, RMSNorm, RoPE, mask/softmax, GELU, gates/residuals | CPU unchanged | No candidate migration passed a compiler and oracle gate in this phase. |
| Attention-scale epilogue | Not supported on current toolchain | AIR `iterator_interchange` lowering failure; trial removed, no fallback path added. |
| Block-to-block NPU activation residency | Not implemented | Host normalization/attention stages still consume visible tensors between GEMMs. |
| Dispatch reduction at that phase | No change | Historical 23 per block / 644 per 28-block chain; superseded by the next milestone. |
| Turbo 8-step generation at that phase | Not rerun | The standalone ComfyUI service was unavailable during the profiling-only phase. |

## Optimization milestone: resident QKV projection chaining

The next bounded optimization groups the three self-attention Q/K/V BF16
Linear launches into one Triton-XDNA `NPUChain` run, and does the same for
cross-attention. Self-attention stages its common input once; cross-attention
stages query and context once each. Each signature owns three float32 output
buffers created with Triton-XDNA's public `shared.empty` API and bound through
`NPUChain.run(bound_buffers=...)`. They are session-scoped, keyed by exact
shape/layout, reused across serial block calls, and closed with the session.
The code does not reach into NPUChain's private BO cache. Returned projections
are still copied to BF16 CPU tensors because subsequent normalization,
RoPE, softmax, and residual work remains host-side. Thus this is projection
dispatch/input-staging fusion and output-buffer reuse, not block-to-block
activation residency or NPU-only execution. The `qkv_chaining` ComfyUI input
defaults to true; false selects the pre-milestone dispatch path for A/B tests.

The fixture measurements below are captured from actual standalone ComfyUI
Base/Turbo prompt preprocessing (512x512, 1024 image tokens, 512 Qwen context
tokens); the local `.pt` captures are not distributed. Each “28-block chain”
is one denoising step. The H2D values are summed from per-stage XRT profile
counters, and the previously published 156,631,040-byte block profile is
historical and not used for this same-shape comparison.

| Metric | Q/K/V separate | Q/K/V chained |
|---|---:|---:|
| XRT dispatches/block | 23 | 19 |
| XRT dispatches/28-block chain | 644 | 532 |
| H2D bytes/block | 298,188,800 | 288,751,616 |
| H2D bytes/28-block chain | 8,349,286,400 | 8,085,045,248 |
| D2H-visible bytes/block | 314,048,512 | 314,048,512 |
| D2H-visible bytes/28-block chain | 8,793,358,336 | 8,793,358,336 |
| Reported BO allocation events/28-block chain | 542 | 630 |

This removes four XRT dispatches and 9,437,184 H2D bytes per block (264,241,152
bytes per denoising step, about 3.16% of measured H2D traffic); output sync
bytes do not change. The allocation counter includes per-key static weight BO
population. The three Q/K/V output BOs per signature are reused after their
initial allocation; the higher count reflects the new projection-chain BO
sets, not one fresh set of output buffers per block.

One captured-fixture validation pair measured Base at 18.397 s -> 17.313 s
and Turbo at 17.418 s -> 17.843 s. These chain-wall samples are noisy and do
not support a stable chain-speed claim. With each model's same 28-block
inputs, every old/new XDNA block output was bitwise equal. Turbo passed its published CPU-oracle
gate at 0.0599236 worst transient NRMS (block 12) and 0.0117299 final.
Base's captured real-preprocessing fixture showed 0.0782801 worst transient
NRMS (block 14) and 0.00840710 final against the CPU oracle. This exceeds
Base's strict 5% intermediate gate; the separate and chained XDNA outputs
were bitwise equal at all 28 blocks. The Base result is recorded as a
strict-gate failure, not passed by widening Base's limit. The one-block
Base/Turbo CPU-oracle tests continue to pass.

The controlled Turbo ComfyUI comparison used the same current worktree,
checkpoint, Qwen/VAE, prompt, negative prompt, seed 424242, Euler/simple,
CFG 1, eight steps, and 512x512 output. After warm-up in the same server, the
QKV-disabled workflow completed in 147.56 s and the enabled workflow in
139.18 s (8.38 s / 5.68% faster). Both generated 512x512 RGB images were
pixel-identical (8-bit MAE 0). The first post-startup run was excluded from
the paired timing because cache warm-up shifted subsequent measurements.
This is an end-to-end improvement, but not an NPU-only claim: Qwen, all
normalization/RoPE/softmax/GELU/gate/residual operations, sampler, final
projection, and VAE remain on CPU.

| Stage or gate | Current status | Evidence / limitation |
|---|---|---|
| Q/K/V dispatch fusion | Implemented | 23 -> 19 XRT dispatches/block; the 3 Linear kernels remain in one chain. |
| Q/K/V input and output buffers | Implemented, session-scoped | 9,437,184 fewer H2D bytes/block; output sync bytes unchanged; cleanup on session exit/error. |
| Block-to-block activation residency | Not implemented | Host normalization and attention stages still materialize block inputs/outputs. |
| Base real-fixture CPU chain gate | Fails strict 5% transient threshold | 7.828% at block 14; final 0.8407%; old/new XDNA paths bitwise equal. |
| Turbo real-fixture CPU chain gate | Passes 10% / 2% | 5.992% at block 12; final 1.173%. |
| Turbo 8-step workflow | Measured improvement | 147.56 s -> 139.18 s; image pixel-identical. |
| Norm/RoPE/softmax/GELU/residual migration | Not implemented | Attention-scale epilogue still has the documented AIR lowering blocker. |

## QK/scale epilogue hardware probe (2026-10-22)

[Triton-XDNA PR 171](https://github.com/amd/Triton-XDNA/pull/171) enables
an opt-in matmul epilogue schedule. A model-free experiment now successfully
compiles and executes QK plus scale on npu2 for both Anima attention shapes:
16 heads of dimension 128, 1024 queries, and 1024 self-attention or 512
cross-attention keys. The reduction dimension is padded to 256, matching
the current head-chain path. All variants use one 16-head NPUChain dispatch.
This is not a complete attention, transformer-block, or ComfyUI measurement.

The isolated environment uses the validated Windows Triton-XDNA
`3.6.0.2026093004+75679dc` runtime with `matmul_transform.py` and all eight
transform-library files taken from upstream merge commit
`b0ecabc1916d32b2242865ca6e563c8508372665`. Compiler packages are
MLIR-AIR `0.0.1.2026102020+508ca73.no.rtti`, MLIR-AIE
`1.4.5.dev51+ge040370`, and LLVM-AIE `22.0.0.2026101201+83ba9ea9`.
The newer Windows wheels tested (`2026102104+f0ec86e` and
`2026101704+7a8fa24`) failed during import because their NPU language package
imports the Unix-only `fcntl` module. The successful setup is therefore an
explicit upstream-transform backport, not an unmodified latest-wheel test.
The production ComfyUI environment and runtime are unchanged.

The probe uses synthetic normal-distributed BF16 Q/K, seed 424242, and ten
PyTorch threads. Following an initial seven-repeat experiment, a second
process reused compiled artifacts, warmed each case three times, and
measured 21 repeats. The following medians include input staging, NPU
dispatch/wait, output synchronization, and the remaining host BF16
conversion/scaling. Input generation/padding, softmax, AV, and image
generation are excluded. First-call times are recorded separately and are
not steady timings.

| QK/scale path | Self median | Cross median |
|---|---:|---:|
| Unfused QK, FP32 output, host BF16 conversion and scale | 13.0812 ms | 9.2374 ms |
| Scale epilogue, FP32 output, host BF16 conversion | 11.6198 ms | 8.8022 ms |
| BF16-before-scale requested in kernel, BF16 output | 7.0383 ms | 5.9075 ms |

The observed reductions are 11.17% / 4.71% for FP32 output and
46.20% / 36.05% for BF16 output, respectively. BF16 output halves the
host-visible output byte counts: self 67,108,864 -> 33,554,432, cross
33,554,432 -> 16,777,216. Dispatch counts and input staging byte counts
do not change. These are bounded operator observations, not a claimed
generation speedup.

**Numerical gates did not pass.** Both fused variants differ from the
same-toolchain unfused control: maximum absolute difference 0.03125 and
normalized RMS 0.000839748 (self) / 0.000841381 (cross), approximately
0.084%. Even explicitly requesting the original BF16-before-scale boundary
does not restore bitwise equality. Generated AIR for the FP32-output case
shows accumulator and scale operands narrowed to BF16 before the multiply,
then widened for storage; FP32 output does not imply FP32 epilogue arithmetic.

The fixed CPU elementwise gate (`rtol=0.02, atol=0.03`) fails all six cases,
including both unfused controls. CPU normalized RMS errors are approximately
0.99-1.00%; maximum absolute errors are 0.0625 (self) and 0.0703125 (cross).
The probe records these failures and exits nonzero rather than widening the
gate. No captured-model, 28-block, latent, or image-quality pass is inferred.
The result establishes compiler/runtime feasibility and motivates further
evaluation, but does not enable this path in production.

The [reusable probe](../examples/qk_scale_epilogue_probe.py) and
[generated repeat-run evidence](evidence/qk-scale-epilogue-probe.json)
retain the timings, package versions, transform hashes, and numerical
failures. See the
[probe instructions](../anima_xdna_poc/README.md#optional-qkscale-epilogue-experiment)
for reproduction.

## Real-model QK/scale experiment: Turbo V1.1, four steps

The [real-model probe](../examples/qk_scale_model_probe.py) completed on the
same isolated epilogue-capable toolchain. Conditions were Turbo V1.1 BF16,
512x512, batch 1, four Euler/simple steps, CFG 1, denoise 1, no LoRA, and
seed `700755787614899`. The positive prompt was
`a cheerful anime girl under cherry blossoms, detailed illustration, soft daylight`;
the negative prompt was `worst quality, low quality, blurry, jpeg artifacts`.
The Turbo canonical fingerprint matched the validated model.

This uses this checkout's 19-dispatch/block QKV-chained control, not the
separately installed runtime with additional optimizations behind earlier
27-second observations. All three variants use identical model weights,
conditioning, and initial noise. Only QK/scale changes; softmax and AV are
not fused. Production files and the normal ComfyUI environment are unchanged.

### Warm sampler timing and stage accounting

Three measured samplers per variant rotated order across three repeats.
Compilation, weight population, tensor capture/comparison, text encoding,
and VAE decoding are excluded from these instrumented sampler times.

| Path | Median | Range | Reduction vs control |
|---|---:|---:|---:|
| Unfused control | 26.452 s | 26.408-26.557 s | - |
| Scale epilogue, FP32 output | 26.353 s | 26.275-26.445 s | 0.37% |
| BF16-before-scale requested, BF16 output | 25.083 s | 25.073-25.425 s | 5.18% |

Stage spans below come from the actual median-wall sampler for each variant,
not independently selected minima. They include allocations within those
spans. Unclassified time includes everything outside the recorded stage
spans, including block lifetime/management and sampler work. Its changing
distribution means that an unrelated stage's change must not be attributed
to faster arithmetic from QK fusion.

| Stage, total over four steps | Control | FP32 output | BF16 output |
|---|---:|---:|---:|
| AdaLN | 1.500 s | 1.507 s | 1.502 s |
| Self-attention | 9.627 s | 9.945 s | 9.288 s |
| Cross-attention | 5.816 s | 5.946 s | 5.641 s |
| MLP | 6.829 s | 8.167 s | 7.969 s |
| Outside recorded stage spans | 2.681 s | 0.788 s | 0.683 s |

Within attention, self QK plus scale was 2.169 / 2.030 / 1.702 s and cross
QK plus scale was 1.374 / 1.450 / 1.079 s, in the same variant order.
The bounded synthetic-kernel reductions therefore do not translate directly
to full-sampler reductions.

The following low-level counters are **nested inside** the wall times above,
not additional time. XRT wait includes kernel execution and any runtime
waiting; it is not a measurement of pure NPU compute or pure idle time.

| Directly instrumented counter, four steps | Control | FP32 output | BF16 output |
|---|---:|---:|---:|
| XRT dispatches / wait calls | 2,128 | 2,128 | 2,128 |
| Host input `copyto` | 0.742 s | 0.744 s | 0.743 s |
| H2D BO sync | 0.252 s | 0.251 s | 0.254 s |
| D2H BO sync | 0.339 s | 0.348 s | 0.346 s |
| XRT start | 0.106 s | 0.108 s | 0.108 s |
| XRT `wait2` | 10.540 s | 10.668 s | 10.546 s |
| H2D synchronized BO sizes | 15.354 GiB | 15.354 GiB | 15.354 GiB |
| D2H synchronized BO sizes | 32.758 GiB | 32.758 GiB | 27.508 GiB |

Every step dispatched 532 times. Resident weight population was zero in
every timing sample. BF16 output reduced D2H synchronized sizes by 5.25 GiB
per sampler without reducing dispatches. These sizes are the exact BO sizes
exposed to synchronization, **not physical bus traffic** on unified memory.
The first baseline capture took 392.394 s including compilation/setup;
it is not a performance comparison. Separate VAE decodes took 2.92-2.97 s.
PNG encoding initially rejected the VAE's `[1,1,512,512,3]` output; the
single-frame axis handling was fixed and decoding alone was rerun. All
original sampler measurements and accuracy captures were retained.

### Error propagation and fixed gates

All 28 outputs were compared at each of the four actual denoising inputs.
The CPU oracle is the existing **BF16 CPU block chain** on each captured
input, not a stock-FP32 CPU sampler. The fixed Turbo policy remains 10%
maximum intermediate NRMS and 2% final-block NRMS.

Both fused variants produced bitwise-identical final latents to each other,
but not to the control. Their per-block comparison results were also the
same. The following NRMS values are percentages; the final-block columns
refer to block 28, before final projection/unpatchify and sampler updates.

| Denoising step | Control vs CPU, final block | Fused vs CPU, final block | Fused vs control, same-input final block | Fused vs control, independent-trajectory final block |
|---|---:|---:|---:|---:|
| 1 | 1.168% | 1.148% | 0.765% | 0.765% |
| 2 | 3.511% | 3.309% | 2.637% | 3.454% |
| 3 | 3.545% | 3.826% | 3.646% | 6.829% |
| 4 | 2.277% | 2.273% | 2.057% | 8.218% |

**Neither control nor fused paths pass the CPU chain gate across all four
inputs:** step 1 passes, while steps 2-4 exceed the 2% final-block threshold.
Maximum intermediate CPU NRMS stays below 10% (8.31% control, 9.26% fused).
The same-input fused/control worst intermediate difference is 8.33%.
With independent sampler feedback, it grows to 74.74% transiently inside
step 4, even though that step's final-block difference is 8.22%.

After the entire sampler, each fused final latent differs from control by
**18.640% NRMS**, maximum absolute error 2.584403, and mean absolute error
0.137809. Decoded RGB MAE is 9.937568 on the 0-255 scale; this is an image
difference measurement, not a perceptual-quality pass. All three measured
repeats reproduced the same recorded final-latent error metrics for their
variant; control repeats were bitwise equal to the captured control.

The [sanitized machine-readable evidence](evidence/qk-scale-model-probe.json)
retains all 28-block comparisons, callback/latent errors, unchanged gate
outcomes, and all nine aggregate timing profiles. Actual inputs, weights,
latents, and images remain private local artifacts.

**Conclusion:** QK/scale compilation and actual-model execution work, but
this change alone does not approach the 12-second target and does not
preserve the control output. The control's additional-step CPU gate failures
also prevent interpreting this as a validated CPU-equivalent full sampler.
No production enablement or relaxed numerical threshold follows from this
experiment.

## Separate BF16 direct-output comparison

The earlier BF16 path explicitly requested BF16-before-scale *and* fused
scale. Two additional paths now separate the output dtype from scale
fusion:

| Mode | Requested operation order |
|---|---|
| `baseline` | FP32 QK output, host BF16 cast, host scale |
| `qk_bf16` | QK directly stored as BF16, unchanged host scale |
| `scale_fp32` | Scale epilogue, FP32 output, host BF16 cast |
| `direct_bf16` | Accumulator times scale, directly stored as BF16; no explicit pre-scale cast |
| `legacy_bf16` | Explicit BF16-before-scale requested, BF16 output |

The same 16-head self/cross shapes, synthetic seed 424242, ten CPU threads,
three warm-ups, and 21 measured calls per case were used. Variants ran in
the listed fixed order per shape. Times include staging, dispatch/wait,
readback, and remaining host work, but exclude input padding, softmax, AV,
and full-model execution.

| Mode | Self total median | Cross total median | Self / cross D2H-visible output |
|---|---:|---:|---:|
| `baseline` | 12.5720 ms | 9.3508 ms | 64 / 32 MiB |
| `qk_bf16` | 10.4116 ms | 8.1951 ms | 32 / 16 MiB |
| `scale_fp32` | 11.4649 ms | 9.1898 ms | 64 / 32 MiB |
| `direct_bf16` | 7.3070 ms | 5.9811 ms | 32 / 16 MiB |
| `legacy_bf16` | 7.0800 ms | 6.0451 ms | 32 / 16 MiB |

**QK-only BF16 direct output preserves the control's rounding in this
experiment.** Both the unscaled BF16 QK hashes and the final host-scaled
values are bitwise equal to control for both shapes. Operator time decreases
17.18% self / 12.36% cross. It removes the host numerical cast and halves
the synchronized output BO size, while keeping host scaling and one
dispatch. H2D sizes remain 16 MiB self / 12 MiB cross.

Host phases were timed separately rather than inferred from a difference
between complete calls:

| Host phase, self / cross medians | Control | QK-only BF16 | Scale then direct BF16 |
|---|---:|---:|---:|
| FP32-to-BF16 numerical cast | 2.0954 / 1.0695 ms | 0 / 0 ms | 0 / 0 ms |
| BF16 host scale | 1.7184 / 0.8187 ms | 1.5348 / 0.6990 ms | 0 / 0 ms |
| NumPy/Torch wrapper and bit view | 0.0482 / 0.0489 ms | 0.0824 / 0.0824 ms | 0.0871 / 0.0850 ms |

A zero host-cast time means that no numerical host cast is called, not that
all conversion is free: the NPU still converts the FP32 accumulator for its
BF16 store, and that work is inside chain time. BF16 host views are zero-copy
reinterpretations but have nonzero wrapper overhead. Phase medians are
selected independently and need not sum exactly to the total median.
Output sizes are synchronization exposure, not measured physical bus bytes.

**Removing the explicit pre-scale BF16 cast does not fix fused rounding.**
`direct_bf16` still differs from control by maximum absolute 0.03125 and
NRMS 0.083975% self / 0.084138% cross. Its generated AIR narrows both
accumulator and scale operands before `arith.mulf ... vector<16xbf16>`;
the source request therefore does not establish FP32-scale-then-round
semantics. In contrast, QK-only direct output's epilogue contains the output
cast without that multiply. The CPU reference also demonstrates that the
two ideal rounding orders are not interchangeable (about 0.279% NRMS on
these inputs).

In this toolchain, trying QK-only BF16 output with the *plain* matmul
transform first failed with an L3 `memref.alloc` inside `air.segment`.
Selecting `epilogue=True` for the output cast compiled and ran successfully
without adding scale. This is an explicitly recorded schedule correction,
not a fallback to FP32 output.

The fixed CPU elementwise gate remains `rtol=0.02, atol=0.03` and fails all
ten cases, including control. Output preservation relative to control is
not a CPU-equivalence pass. Full timings, hashes, reference comparisons,
and lowered arithmetic excerpts are in the
[direct-output evidence](evidence/qk-direct-bf16-probe.json).

### Direct output on the fixed-seed real model

A separate complete run used the same Turbo V1.1 / 512x512 / four-step
Euler/simple / CFG 1 / seed `700755787614899` conditions, now selecting
`baseline`, `qk_bf16`, and `direct_bf16`. It captured all 28 outputs at every
step, compared same-input replays and independent sampler trajectories,
reran the BF16 CPU chain oracles, and measured three rotated samplers per
variant. The new control's final latent was bitwise equal to the previous
experiment's control.

| Path | Warm sampler median | Range, three runs | Final latent NRMS vs control | RGB MAE vs control |
|---|---:|---:|---:|---:|
| Control | 25.821 s | 25.404-26.087 s | 0% | 0 |
| QK-only BF16 output, CPU scale | 25.487 s | 24.976-26.436 s | **0%, bitwise equal** | **0, pixel equal** |
| Scale then direct BF16 output | 24.726 s | 23.956-24.903 s | 18.640% | 9.937568 |

The QK-only direct path was **bitwise equal at all 112 block outputs** in
both comparison modes, all sampler callbacks, the final latent, and the
decoded image. All three timed QK-only runs also produced a bitwise-equal
final latent to control. The scale-then-direct path's final latent was
bitwise equal to the previous explicit-BF16-before-scale fused variant,
not to control; removing that explicit cast did not recover the output.

QK-only direct output reduced the median by 1.29% (0.334 s), but the run
ranges overlap and one rotated repeat was slower than its control. This
small full-sampler difference is **not a demonstrated robust speedup**;
the 17.18% / 12.36% operator reductions must not be extrapolated to image
generation. Scale-then-direct output reduced this run's median by 4.24%
while retaining the previously observed numerical change.

Both BF16-output paths reduced D2H synchronized sizes from 32.758 to
27.508 GiB per four-step sampler, a 5.25 GiB reduction. H2D sizes remained
15.354 GiB, dispatches remained 2,128, and all timed weight population was
zero. The unchanged CPU final-block gate still failed steps 2-4 for control
and both variants: preserving the control does not repair its pre-existing
CPU discrepancy. No production runtime was changed.

The [real-model direct-output evidence](evidence/qk-direct-bf16-model-probe.json)
retains every comparison and all nine aggregate timing profiles. Reproduce
the operator comparison with `--threads 10 --warmups 3 --runs 21 --modes
baseline qk_bf16 scale_fp32 direct_bf16 legacy_bf16` on the model-free probe.
For the full real-model command above, append
`--modes baseline qk_bf16 direct_bf16` and use a new private work directory.

## Epilogue precision: source trace and cast-removal experiment

The BF16 multiply is an explicit transform in the tested PR 171 revision,
not merely inferred from output differences. At pinned commit
`b0ecabc1916d32b2242865ca6e563c8508372665`,
[`epilogue.mlir`](https://github.com/amd/Triton-XDNA/blob/b0ecabc1916d32b2242865ca6e563c8508372665/amd_triton_npu/backend/transform_library/epilogue.mlir)
calls `@cast_bf16_only_ops` after linearizing the epilogue vectors.
[`type_casting.mlir`](https://github.com/amd/Triton-XDNA/blob/b0ecabc1916d32b2242865ca6e563c8508372665/amd_triton_npu/backend/transform_library/type_casting.mlir)
explicitly matches `arith.mulf` and applies
`transform.air.vector_type_cast` with `target_element_type = bf16`.

A controlled trace used one representative head for each self/cross shape,
with both FP32-output and direct-BF16-output scale kernels. All eight
lowerings explicitly set `bf16_emulation=False`. The four default cases
converted input scalar `arith.mulf ... : f32` into
`arith.mulf ... : vector<16xbf16>`. Replacing only the epilogue helper call
with its vector-linearization portion, omitting the arithmetic cast, left
`arith.mulf ... : vector<16xf32>` in all four corresponding cases.
Thus, neither disabling BF16 emulation nor selecting FP32 output disables
the epilogue's separate precision conversion. The inspected generator has
no epilogue-multiply-precision argument; `accum_type="f32"` controls the
matmul contraction accumulator, not this cast.

The cast-disabled cross-attention FP32-output case was then compiled for
`npu2`. It failed during AIEVec legalization in `aiecc`:

```text
aievec.mul_elem conversion is not supported for AIE2p.
failed to legalize operation 'aievec.mul_elem'
vector<16xf32>, vector<16xf32> -> vector<16xf32>
```

Removing the transform therefore preserves FP32 in intermediate AIR but
is **not a working FP32 epilogue solution on the tested toolchain**.
No cast-disabled binary was executed or used for performance/quality claims.
This result is specific to this XDNA AIE2P vector path, not all Triton
backends or every possible scalar/custom AIE implementation.

The [precision-trace evidence](evidence/qk-epilogue-precision-trace.json)
records the eight before/after comparisons and the compile failure.

## Direct MLIR-AIR tiled attention experiment

The hot path now has an **opt-in experimental** direct AIR implementation in
[`examples/air_attention.py`](../examples/air_attention.py). QK, scale,
online softmax and AV execute tile-by-tile in one XRT dispatch per attention
call. The host ABI contains only BF16 Q/K/V and the final BF16 output.
There are no complete score/probability host buffers or intermediate
readbacks. Production block code and defaults remain unchanged.

The custom AIR schedule reuses MIT-licensed AMD AIE microkernels from
MLIR-AIR revision `508ca731ef0384fd3729ac1688e0b5d9a0ef5efe`. This is direct
AIR orchestration, not Triton attention compilation or a claim of newly
authored microkernels. The pinned sources, compile flags, source/artifact
digests, and full measurement counters are recorded in the
[sampler evidence](evidence/air-attention-model-probe.json) and
[complete-hot-path evidence](evidence/air-attention-hotpath-probe.json).
See the [reproduction commands](../anima_xdna_poc/README.md#opt-in-direct-mlir-air-attention).

### Schedule and device constraints

Both 16-head Anima shapes use query length 1024, head depth 128, a
32-query/64-key tile, four query cores per head, and two simultaneous heads.
Self-attention has 1024 keys; cross-attention has 512. Q/K/V and the output
are staged through memtiles; score tiles, numerator and online-softmax row
state stay in core memory. Explicit buffers total 53,504 bytes/core,
excluding a 4 KiB stack and compiler allocation padding.

K and V have separate memtile staging allocations and alternate through
one core buffer. Sharing the inbound memtile allocation between distinct
K/V channels caused device timeouts in an earlier attempt; separate
allocations resolved repeated execution. Four simultaneous heads failed
placement with insufficient shim DMA capacity. The measured two-head
schedule executes successfully; the CLI does not silently fall back.

K/V are streamed again for every 128-query group. Eliminating full matrix
readbacks is therefore **not** a claim of eliminating internal DMA or
retaining all heads' K/V permanently on chip. Masks are explicitly rejected.

### Complete hot path and four-step sampler

The real-model conditions are unchanged: Turbo V1.1, 512x512, four
Euler/simple steps, CFG 1, seed `700755787614899`, established prompts,
ten CPU threads, BF16 model, and QKV chaining. The paired control is this
checkout's 19-dispatch/block runtime, not the separately installed optimized
runtime behind earlier user observations.

Three warmed sampler runs per mode rotated their execution order. Input
capture, tensor comparisons, text/model setup and separate VAE decode are
excluded. The sampler ranges did not overlap:

| Measurement | Control | Direct AIR |
|---|---:|---:|
| Warm four-step sampler median | 27.095 s | 18.765 s |
| Three-run range | 26.136-27.101 s | 18.388-19.157 s |
| XRT dispatches/block | 19 | 17 |
| XRT dispatches/four steps | 2,128 | 1,904 |
| H2D synchronized BO sizes/four steps | 15.354 GiB | 6.604 GiB |
| D2H synchronized BO sizes/four steps | 32.758 GiB | 16.133 GiB |

The measured sampler median fell by **8.330 s / 30.74%**. This is not a
12-second result or a full browser/API prompt measurement. VAE decoding
was separate, about 3.5 seconds in the capture runs. Sync byte counts are
cache-maintenance exposure on the unified-memory device, not physical
discrete-device bus traffic.

Twelve private actual Q/K/V captures cover self/cross attention at blocks
0, 13 and 27 of steps 0 and 3. Each complete attention path was warmed three
times and measured 21 times/mode with alternating control/AIR order.
The control includes existing NPU QK, CPU BF16 scale/FP32 softmax, and NPU AV;
all host preparation and output conversion are inside the timed call:

| Whole attention wall, median of six case medians | Control | Direct AIR |
|---|---:|---:|
| Self | 44.823 ms | 20.173 ms |
| Cross | 28.952 ms | 12.332 ms |
| Self H2D / D2H synchronized buffers/call | 64 / 96 MiB | 12 / 4 MiB |
| Cross H2D / D2H synchronized buffers/call | 36 / 64 MiB | 8 / 4 MiB |

All twelve controls reproduced their captured attention outputs bitwise;
all 21 repeated outputs per case/mode were bitwise stable. The hot-path
case medians ranged from 44.180-65.936 ms control versus 19.567-21.461 ms
AIR for self, and 28.418-33.320 ms versus 11.816-15.402 ms for cross.

In the median sampler profiles, summed self QK/scale/softmax/AV spans fell
from 5.695 s to 2.181 s, and cross spans from 3.593 s to 1.381 s. The tiny
AIR-mode scale/softmax host spans are identity-handle bookkeeping, not CPU
matrix processing. Across the entire sampler, individually measured NumPy
copy time fell from 0.733 s to 0.305 s; H2D sync from 0.236 s to 0.117 s,
D2H sync from 0.335 s to 0.248 s, XRT start from 0.117 s to 0.088 s, and
XRT wait from 9.366 s to 7.967 s. Wait includes device execution/runtime
waiting, not pure compute. These are nested counters, not additive
components of wall time. Stage spans do not cover every allocation and
sampler boundary, so the full 8.330-second difference is not attributed
solely to a measured DMA or softmax component.

### Numerical outcome: not production-ready

The prototype uses BFP16-emulated BF16 matmuls, BF16 block outputs and
online-softmax state, with scale combined into the exponential path. This
changes rounding/order relative to the control's full BF16 score matrix
and FP32 host softmax. Successful compilation and lower latency do not
establish equivalent attention.

Actual attention output NRMS against the separate BF16 CPU reference
ranged from **0.922%-5.397% self** and **3.133%-3.893% cross**. Only 3 of 12
cases passed the additional explicit 2% attention-output CPU gate. Against
captured NPU attention, ranges were 0.820%-5.479% self and 2.468%-3.624%
cross. The FP32 SDPA comparisons are also preserved separately.

All 28 blocks at all four steps were compared for both same-input replay
and independent sampler trajectories. AIR's final block NRMS against the
same-input NPU control was 1.190%, 4.278%, 5.268% and 2.727% across steps.
The unchanged BF16 CPU chain policy (10% maximum intermediate / 2% final)
passed step 0 and failed steps 1-3 for **both control and AIR**. These
pre-existing control failures do not excuse the additional AIR drift.

With independent sampler feedback, final latent NRMS versus control was
**29.035%**; all three timed AIR runs reproduced that same changed latent.
Decoded RGB MAE was **15.975/255**, not image equivalence. The prototype is
therefore retained only as an explicit experiment; no production switch
was enabled and no quality or 12-second target was declared achieved.
The next required work is numerical fidelity of the matmul/online-softmax
path before increasing concurrency or integrating it into production.

During validation an initial process-local AIR host hook also bypassed
CPU-oracle softmax. The hook was restricted to `runner_device="xdna2"`,
all four CPU chains were recomputed without probe hooks, and all 112 AIR
same-input replay comparisons were rechecked unchanged. The evidence
contains only corrected CPU results, records that recovery, and retains
the original unaffected sampler timings and image/latent measurements.

### User-directed live deployment

After reviewing the numerical limitations, the user explicitly requested
AIR as the **standard route in their actual ComfyUI environment** so that
they can evaluate generated images themselves. The runtime now has a native,
instance-scoped AIR attention callback, selected by
`ANIMA_XDNA_AIR_ATTENTION_DIR` and `ANIMA_XDNA_ATTENTION_BACKEND`; see the
[native runtime instructions](../anima_xdna_poc/README.md#native-comfyui-air-execution).
This supersedes the earlier experiment-only integration for that local
deployment, not the numerical findings or the repository's unconfigured
baseline default.

The live deployment uses persistent copies of the measured self/cross ELFs,
with SHA-256 verification, rather than paths into session scratch storage.
It retains the prior custom-node junction as a backup, does not modify
its original checkout or upgrade the normal Python environment's compiler
packages, and allows an explicit baseline restart. Runtime diagnostics name
the selected backend and first use emits the precision warning.

In the actual ComfyUI interpreter (the older AIR/AIE compiler packages still
installed), both precompiled ELFs executed and all four real-input
28-block native chains reproduced the prototype's measured per-block
control differences. Each chain used 476 dispatches, i.e. 17 per block,
without host QK/softmax stages. These replay checks are compatibility and
integration evidence, not new warm-sampler performance measurements or a
quality pass.

The running normal ComfyUI server also completed actual API-workflow
generation with the native nodes, KSampler and VAE decode. At the original
fixed seed its saved 512x512 RGB image was **pixel-identical to the measured
AIR prototype image**, not the control image (MAE versus control remained
15.975/255). A second, different-seed request confirmed resident runtime reuse,
`attention_backend="air_experimental"` and 476 dispatches per model evaluation.

These normal-environment observations were a 56.22-second cold prompt and
a 28.98-second resident prompt, with roughly 31.6 and 24.1 seconds of
sampling respectively; the resident request used seed `700755787614900`.
They are single operational checks, not a repeated paired benchmark.
In particular, the isolated environment's 18.765-second median must **not**
be presented as the measured speed of the deployed normal environment.
The local launcher/configuration and generated images are retained outside
the repository for the user's direct evaluation.

### Host AdaLN and lightweight AIR finite checks

A later profile of the deployed AIR route (Turbo V1.1, 512x512, four
Euler/simple steps, CFG 1, seed `700755787614899`, ten CPU threads, three
warmed sampler runs each) found two host-side costs:

- `torch.isfinite(t).all()` on every AIR Q/K/V input and output cost about
  1.2 s/sampler in elementwise ATen ops. The checks now reduce once in FP32
  (`isfinite(t.sum(dtype=float32))`), which still rejects any NaN/Inf.
- The six single-row AdaLN GEMV dispatches per block (that deployment's GEMM
  layout cannot use pair chaining) were dominated by fixed dispatch cost.
  `ANIMA_XDNA_ADALN_DEVICE=host` (the new default) runs them on the host in
  BF16 from the packed, LoRA-effective weights; `xdna` restores the NPU path.

| Measurement | Before | Finite check only | + host AdaLN |
|---|---:|---:|---:|
| Warm four-step sampler median | 12.658 s | 11.507 s | 10.881 s |
| XRT dispatches/model evaluation | 476 | 476 | 308 |
| Decoded image vs before (RGB MAE) | - | 0 (bitwise) | 11.91/255 |

The finite-check change is output-identical. Host AdaLN is not: on real
inputs its modulation differed from the NPU path by 0.25% relative L2
(median), while its error against an FP32 computation from the same weights
was 0.17% versus the NPU path's 0.21%. That bf16-rounding-level change is
amplified by the four-step trajectory into a visibly different fixed-seed
image; it is not a weight or layout error (the unpacked weights were
bitwise equal to the loaded model's).

These are three warmed runs per configuration in separate processes, not
an interleaved paired benchmark. The modified configuration was measured
on a session-local copy of the deployed node, which also includes local GEMM
layout optimizations absent from this repository. The production node was
not modified. Text encoding, loading, and VAE decoding are outside the
sampler medians; default FP32 VAE decode separately took a 2.909 s median
before the changes and 2.870 s with them.

In the first instrumented before/after runs, sampler wall time was
12.776 / 10.925 s and summed XRT `wait2` time was 5.629 / 5.082 s.
Wait includes device execution and runtime waiting; it is **not** pure NPU
compute, and the ratio to wall time is not NPU utilization. The remaining
wall time cannot all be assigned to CPU arithmetic either.
`ff.proj_out` still used four dispatches per block (448 per four-step
sample), taking 1.954 s in the modified run including its host handling.
Reducing that split is a dispatch-reduction candidate, not a demonstrated
speedup or a reason to repeat the unsuccessful MLP/elementwise fusion.

#### Actual-workload AVX-512 BF16 verification

On 2026-11-05, separate diagnostic processes traced the real Qwen text
encoding, warmed four-step sampler, and default VAE decode on an AMD Ryzen
AI 9 365 (Zen 5), using PyTorch `2.14.1+cpu`, oneDNN `3.12.0`, and ten CPU
threads. Both the unchanged production node and the modified copy completed
normally; each traced sampler reproduced its own warmup latent bitwise.
Verbose tracing was separate from the latency measurements above.

The check used `torch.backends.mkldnn.verbose(torch.backends.mkldnn.VERBOSE_ON)`
around each actual workflow phase, with additional markers around the host
AdaLN pairs. The following are **executed primitive records**, not just
CPU support flags or synthetic GEMM results:

| Actual operation | Configuration | Executed oneDNN implementation | Data type | Calls |
|---|---|---|---|---:|
| MLP GELU, `1x1024x8192` | Both | `jit:avx512_core_bf16` | BF16 | 112 per sampler |
| AdaLN first linear, `1x2048:2048x256` | Host AdaLN | `brg_matmul:avx512_core_bf16` | BF16 input/weight/output | 336 per sampler |
| AdaLN second linear, `1x256:256x6144` | Host AdaLN | `brg_matmul:avx512_core_bf16` | BF16 input/weight/output | 336 per sampler |
| Default VAE convolutions | Both | `jit:avx512_core` / `jit_1x1:avx512_core` | FP32 | 35 per decode |

Representative raw execution lines (the last field is diagnostic time in
milliseconds, not a benchmark):

```text
onednn_verbose,v1,primitive,exec,cpu,eltwise,jit:avx512_core_bf16,forward_training,data:bf16::blocked:abc::f0,attr-scratchpad:user,alg:eltwise_gelu_erf alpha:0 beta:0,1x1024x8192,1.0466
onednn_verbose,v1,primitive,exec,cpu,matmul,brg_matmul:avx512_core_bf16,undef,src:bf16::blocked:ab::f0 wei:bf16::blocked:ba::f0 dst:bf16::blocked:ab::f0,attr-scratchpad:user,,1x2048:2048x256,0.0796
onednn_verbose,v1,primitive,exec,cpu,matmul,brg_matmul:avx512_core_bf16,undef,src:bf16::blocked:ab::f0 wei:bf16::blocked:ba::f0 dst:bf16::blocked:ab::f0,attr-scratchpad:user,,1x256:256x6144,0.1314
```

**AVX-512 BF16 is being used:** the existing production sampler selects a
BF16-capable GELU kernel, and the new host AdaLN path executes all 672
linears with the native BF16 matmul implementation. The production trace
did **not** contain those CPU matmuls: its AdaLN still runs on XDNA.
GELU is not a BF16 dot product, and no claim is made that every host
operation uses BF16 instructions. In particular, the VAE remains FP32,
and no oneDNN execution records appeared during Qwen text encoding;
oneDNN logging alone cannot identify the ISA of non-oneDNN operations.
The trace also contains FP32 GELU records with the `_bf16` ISA suffix,
so the data-type fields must be checked as well as the implementation name.
The earlier synthetic-op check was insufficient to establish these
real-workload distinctions.

## Native INT8 GEMM feasibility (2026-11-05)

This is a standalone hardware probe, not a production path. Production
remains BF16 (`quantization_scheme="none"`). The probe used the same
compiler stack as the deployed wide32 library: mlir-air
`0.0.1.2026102020+508ca73`, mlir-aie `1.4.5.dev51+ge040370`, llvm-aie
`22.0.0.2026101201+83ba9ea9`, Triton-XDNA `3.6.0.2026093004+75679dc`, and
XRT `2.21.75`. Kernels used `tl.dot` on `int8` operands with
`accum_type="i32"` and no contract input cast, which keeps the operands
signed. The wide32 transform was reused (`l1_m=64`, `l1_n=128`, `l2_k=256`,
`l1_k=32`, 512x512 blocks) unless noted otherwise.

**INT8 is native:** the core LLVM IR loads raw `<64 x i8>` vectors directly
into `llvm.aie2p.I512.I512.ACC2048.mac.conf`, and nothing converts them to
BF16. Every INT8 run gave int32 output bitwise equal to the CPU integer
matmul, with zero mismatches. This held for random data and for the real
block-0 fixtures. Because of this, the quality of any INT8 scheme can be
simulated exactly on the CPU.

A whole-K load fails at `K=8192` with Triton's "Maximum allowed number of
elements is 1048576" error. A K-loop kernel (`acc = tl.dot(a, b, acc)`,
`k_loop=True`, `BLOCK_K == l2_k`) compiles and removes the production 4x
`K=2048` split.

Times are the median `kernel_sync` of 21 warm runs with the weight resident
and no ComfyUI process running.

| Shape (M,N,K) | BF16 kernel | INT8 kernel | INT8 schedule | Speedup |
|---|---:|---:|---|---:|
| MLP `proj_in` 1024,8192,2048 | 7.03 ms (production) | 3.79 ms | `l2_k=512`, `l1_k=64` | 1.85x |
| Attention 1024,2048,2048 | 2.31 ms (production) | 1.54 ms | wide32 | 1.51x |
| MLP `proj_out` 1024,2048,8192 | 5.42 ms (BF16 K-loop) / 4 x 2.31 ms (production split) | 3.76 ms | wide32 K-loop | 1.44x / 2.46x |

On the same `proj_in` shape, the INT8 wide32 schedule took 4.95 ms and
`l1_k=64` took 3.97 ms. A BF16 build with `l1_k=64` stayed at 6.99 ms. The
best effective INT8 throughput is about 9 TOPS, well below the int8 peak,
so the schedule is not yet tuned.

A **BF16 K-loop** `proj_out` is a separate candidate. Its kernel time is
5.42 ms against 9.25 ms for the production split. It also needs no host
partial sums, and it reduces those dispatches from 448 to 112 per sampler.

Numerical error on real block-0 inputs is the NRMSE against FP64
computed from the same BF16 inputs. The W8A8 row uses int8 activations
quantized per token and int8 weights quantized per output channel, run on
the NPU. The other quantized rows are exact CPU simulations.

| Layer | Production BF16/BFP16 | W8A8 per-token / per-channel | W8A8 per-tensor activation | W8-only |
|---|---:|---:|---:|---:|
| `attn1.q` | 0.57% | 1.55% | 2.78% | 0.80% |
| `attn1.out` | 0.29% | 0.61% | 0.61% | 0.45% |
| `attn2.out` | 0.20% | 0.47% | 0.57% | 0.20% |
| `ff.proj_in` | 0.48% | 1.22% | 1.25% | 0.75% |
| `ff.proj_out` | 0.40% | 1.26% | 2.12% | 0.67% |

W8A8 error is about 2.5-3x the error of the current BFP16 path, and its
cosine similarity stayed at or above 0.99988. This initial probe did not
measure generated images; the follow-up below does.

The initial synthetic host-cost probe used `approximate="tanh"` GELU,
**not** the `approximate="none"` (erf) GELU in the actual block. With ten
threads, its fp32 -> BF16 -> GELU step on the 1024x8192 MLP middle took 4.5 ms.
Doing int32 dequantization, GELU, and per-row int8 requantization with
stock PyTorch takes 13.4 ms. `torch.quantize_per_channel` is slower still,
at 28 ms for the quantization step alone. Over 28 blocks and 4 steps, this
extra host work would add about 1 s per sampler unless the dequantization
and quantization are fused into one host kernel or moved to the NPU. The
matched erf-GELU measurements below supersede these host-cost estimates.

## ComfyUI BF16 K-loop and fused INT8 MLP experiments (2026-11-06)

Both experiments ran the real ComfyUI loaders, text encoder, sampler and
FP32 VAE through a Python harness, not a standalone GEMM simulation.
An isolated copy of the deployed node included the host AdaLN and
lightweight finite checks above. The production install, packed-weight
format and defaults were not changed. The attention backend remained
the existing **experimental AIR** implementation, with its previously
documented quality limitations.

Conditions: Anima Turbo V1.1, 512x512, four Euler/simple steps, CFG 1,
seed `700755787614899`, ten PyTorch threads, Ryzen AI 9 365 / XDNA 2.
The positive prompt was
`a cheerful anime girl under cherry blossoms, detailed illustration, soft daylight`;
the negative prompt was `worst quality, low quality, blurry, jpeg artifacts`.
Each comparison warmed both modes, then alternated their execution order
for five measured samples per mode. Sampler times **exclude model loading,
text encoding and VAE decoding**. Every mode reproduced its own warmup
latent bitwise across all five measured samples.

### Single-dispatch BF16 proj_out

Only `ff.proj_out` changed: the four `K=2048` dispatches plus host partial
sum became one `K=8192` K-loop dispatch. Inputs and weights remained BF16,
accumulation/output storage remained FP32, and the final output still
rounded to BF16. Full weights were assembled from the same packed-cache
chunks and retained in XRT BOs after warmup.

| Metric per four-step sample | Four-way split | Single K-loop |
|---|---:|---:|
| Median sampler | 12.621 s | 11.113 s |
| Median complete `proj_out` stage | 2.278 s | 0.883 s |
| All NPU dispatches | 1,232 | 896 |
| `proj_out` dispatches | 448 | 112 |
| `proj_out` D2H bytes | 3,758,096,384 | 939,524,096 |

This is **1.508 s / 11.95% less sampler time** in the matched comparison,
not the standalone GEMM speedup extrapolated to the whole sampler.
Do not compare this absolute baseline directly with earlier profiling
runs under different process/thermal conditions.

The images were valid but **not numerically or visually identical**.
For the same block-0 `proj_out` input, the BF16 output NRMSE was only
0.00292%, with maximum absolute difference 0.00390625. Across the complete
sampler, however, latent NRMSE was 23.394%; RGB MAE was 10.618/255 and
maximum pixel difference was 224/255. The fixed-seed images visibly
differed in the hand, hair and blossoms. This is a demonstrated speedup,
not evidence of quality equivalence or approval for automatic deployment.

### Fused INT8 host middle

The dedicated C++/AVX-512 host operation combines:

1. INT32 accumulator dequantization using per-token activation scales
   and per-output-channel weight scales.
2. BF16 rounding, erf-GELU, and BF16 output rounding.
3. Per-token absolute maximum, symmetric scale selection, and
   round-to-nearest-even INT8 requantization to [-127, 127].

It uses a 65,536-entry FP32 lookup table generated by the installed
PyTorch BF16 `F.gelu(..., approximate="none")`. BF16 has only 65,536 bit
patterns, so the lookup preserves that reference activation instead of
substituting tanh-GELU. Each OpenMP worker keeps one row of intermediate
values in scratch storage, avoiding multiple full-tensor temporaries.
The table occupies 256 KiB; ten 8,192-element FP32 scratch rows occupy
320 KiB. Weight quantization and table initialization are outside warm
timings. Input activation quantization remains dynamic and is included
in the complete MLP and sampler measurements.

The fused quantized tensor **and scales were bitwise identical** to the
unfused PyTorch reference on real block-0 NPU INT32 accumulators, random
inputs, zero rows, large values and tiny values. Invalid scales and
nonfinite intermediate values raised explicit errors. The two-NPU-GEMM
MLP output also matched the unfused INT8 path bitwise.

Interleaved microbenchmarks, 31 measured iterations, ten host threads:

| Boundary | BF16 reference | Unfused W8A8 | Fused W8A8 |
|---|---:|---:|---:|
| Host middle, 1024x8192, actual erf-GELU | 2.244 ms | 14.200 ms | 1.327 ms |
| Complete MLP: input handling, two resident NPU GEMMs, host middle, final BF16 output | 17.719 ms (BF16 K-loop) | 27.961 ms | 13.819 ms |

Fusion reduced the quantized host-middle cost by **10.7x**. The complete
quantized MLP was 22.0% faster than the BF16 K-loop MLP in this isolated
real-data measurement. Its output NRMSE versus that BF16 MLP was 1.856%;
this quantization difference is distinct from any fusion error.

### Full ComfyUI sampler with fused W8A8 MLPs

The second matched experiment quantized both MLP linears in all 28
blocks, while leaving attention and AdaLN unchanged. INT8 inputs and
weights ran on the NPU with INT32 accumulation; the fused middle ran on
the CPU, and `proj_out` dequantized back to BF16 before the existing gated
residual. No MLP was moved to a CPU matmul.

| Median per four-step sample | BF16 K-loop | Fused W8A8 MLP |
|---|---:|---:|
| Sampler | 11.068 s | 10.817 s |
| `ff.proj_in` stage | 1.232 s | 0.878 s |
| `ff.gelu` stage (including dequant/requant in INT8) | 0.127 s | 0.169 s |
| `ff.proj_out` stage | 0.887 s | 0.716 s |
| All NPU dispatches | 896 | 896 |

The additional whole-sampler improvement was only **0.251 s / 2.27%**
in this run, much smaller than the isolated MLP improvement. Thus the
quantization overhead problem is resolved for this probe, but a large
end-to-end INT8 gain has **not** been established.

A separate complete sampler pass using the unfused PyTorch INT8 middle
produced a latent **bitwise identical** to the fused INT8 pass. Against
the BF16 K-loop reference, the INT8 latent NRMSE was 26.735%, RGB MAE
14.247/255 and maximum pixel difference 228/255. The images retained the
prompt's subject but differed in fine details and pose. Only one
prompt/seed was evaluated; these measurements are not a general image
quality acceptance test.

Persistent session-local evidence is under `files\int8`: `kloop_e2e.py`,
`fused_middle.cpp`, `fused_middle.py`, `fused_middle_probe.py`,
`fused_middle_report.json`, and the `kloop-e2e` / `int8-fused-e2e` directories
containing reports, latents and PNGs. The native DLL was built with MSVC
14.44 using `/LD /O2 /MD /std:c++17 /EHsc /arch:AVX512 /fp:strict /openmp`;
the wrapper checks AVX-512 availability and tensor layouts before use.
These remain experimental session artifacts, not a new production
dependency or an enabled quantization mode.

## INT8 full-section profile and fused MLP entry/exit (2026-11-06)

Same real-ComfyUI conditions as the section above: Anima Turbo V1.1,
512x512, four Euler/simple steps, CFG 1, the same seed and prompts, ten
PyTorch threads, experimental AIR attention, host AdaLN, and W8A8 MLPs
with the fused host middle. A new harness timed every stage the block
executes, the NPU runner calls inside the AIR attention stage, and the
time *between* stages, so the components below sum to the measured
sampler time. After one warmup per mode, the two modes alternated
(ABBAABBAAB) for five measured samples each. Sampler times **exclude
model loading, text encoding and VAE decoding**. The stage timers are
active in both modes, so absolute times include their (small) cost.

### Where the INT8 sampler time goes

Mean of five measured four-step samples. "Before" is the INT8 W8A8
configuration from the previous section; "After" adds the fused MLP
entry/exit described below. Before the change, the MLP stage timers also
contain the host quantization (0.218 s) and dequantization (0.082 s).

| Component | Before | After |
|---|---:|---:|
| NPU AIR attention stages (`attn1` + `attn2`) | 2.819 s (26.5%) | 2.807 s |
| NPU Q/K/V chain stages | 1.971 s (18.5%) | 1.991 s |
| NPU INT8 MLP stages (`proj_in` + `proj_out`) | 1.530 s (14.4%) | 1.209 s |
| NPU attention out-projection (BF16) | 0.953 s (8.9%) | 0.956 s |
| Host Q/K RMSNorm | 0.875 s (8.2%) | 0.875 s |
| Host RoPE (self-attention only) | 0.540 s (5.1%) | 0.567 s |
| Block time outside every stage timer | 0.474 s (4.5%) | 0.498 s |
| Host LayerNorm + modulation | 0.329 s (3.1%) | 0.331 s |
| Host gated residuals | 0.229 s (2.2%) | 0.232 s |
| Host AdaLN (SiLU + two BF16 GEMVs) | 0.218 s (2.1%) | 0.217 s |
| Host fused dequant + GELU + requant | 0.186 s (1.7%) | 0.187 s |
| ComfyUI sampler outside the model forward | 0.179 s (1.7%) | 0.187 s |
| Forward-call overhead (lock/validation) | 0.143 s (1.3%) | 0.148 s |
| Host head layout | 0.099 s (0.9%) | 0.099 s |
| Embedding, time embedding and final layer | 0.088 s (0.8%) | 0.094 s |
| Chain overhead outside blocks | 0.017 s (0.2%) | 0.016 s |
| **Sampler mean** | **10.650 s** | **10.413 s** |

With the fused entry/exit, NPU stage walls total 6.96 s (67%), host-only
stages 2.51 s (24%), and time outside every stage timer 0.94 s (9%).
All 896 dispatches per sample are unchanged. The profile shows:

- Only 2.07 s of the 2.81 s AIR attention stage is `runner.run`
  (1.274 s for the 1024-token self-attention, 0.794 s for the 512-token
  cross-attention). The remaining 0.74 s (26%) is host work around the
  dispatches.
- The BF16 out-projection stages take 0.956 s. The NPU kernel is 0.554 s
  of that (2.47-2.48 ms per call) and the copy/H2D/D2H counters add
  0.09 s. About 0.31 s is host work those counters do not cover; the
  source shows a zero-filled padded input copy and an FP32-to-BF16 output
  conversion on this path, but this has not been broken down yet.
- Q/K RMSNorm, RoPE and head layout together take 1.54 s (14.8%). They
  are eager PyTorch operations with several full-tensor FP32/BF16
  temporaries (for example 2.6 ms for one self-attention Q RMSNorm).
- The Q/K/V chain stages (1.99 s) have no sub-timers yet.

The "before" sampler here (10.652 s median) is 0.165 s faster than the
10.817 s of the previous section's run, inside the run-to-run variation
of about 0.3 s. Compare absolute times only within one comparison.

### Fused MLP entry and exit

Two further OpenMP/AVX-512 host operations replace the unfused PyTorch
steps around the INT8 MLP:

- **Entry.** `F.layer_norm` stays in PyTorch (0.21 ms, and its reduction
  order is not worth replicating). One kernel then applies the
  BF16-rounded modulation, `bf16(bf16(ln * bf16(1 + scale)) + shift)`,
  checks finiteness, finds each token's absolute maximum, and writes the
  INT8 activation (round-to-nearest-even, [-127, 127]) and per-token
  scale directly as the NPU input.
- **Exit.** The `proj_out` INT32 accumulators are dequantized with the
  per-token and per-output-channel scales, rounded to BF16, multiplied by
  the gate, rounded, added to the residual and rounded again in a single
  pass that writes the new hidden state. The intermediate BF16 MLP output
  and gate product are never materialized.

BF16 rounding uses an integer round-to-nearest-even implementation that
matches PyTorch's conversion for finite values; `vcvtneps2bf16` was not
used because its denormal handling differs. Isolated CPU-only
microbenchmark, ten threads, median of 60 runs:

| Operation | PyTorch reference | Fused |
|---|---:|---:|
| Modulation + INT8 quantization | 1.83 ms | 0.38 ms |
| Dequantization + gated residual | 1.03 ms | 0.37 ms |

A 22-case probe compared both kernels with the PyTorch reference. Outputs
were **bitwise identical** for random data at several magnitudes, an
outlier, a zero row, tiny (1e-30) values, all-zero input, strided
gate/shift/scale views, accumulators spanning the full INT32 range and a
zero gate. NaN/Inf inputs, a NaN modulation scale, zero or NaN
dequantization scales, and wrong dtype or shape raised explicit errors
instead of falling back.

| Four-step sample, five alternating runs | INT8 | INT8 + fused entry/exit |
|---|---:|---:|
| Median sampler | 10.652 s | 10.418 s |
| Per-pair sampler difference | - | -0.22, -0.18, -0.24, -0.30, -0.25 s |
| MLP entry (`norm3` LayerNorm/modulation + `proj_in`) | 0.948 s | 0.684 s |
| MLP exit (`proj_out` + `ff.gated_residual`) | 0.734 s | 0.657 s |
| All NPU dispatches | 896 | 896 |

The sampler improved by **0.234 s / 2.19%**, matching the roughly 0.24 s
predicted from the microbenchmark (about 2.1 ms per block over 112
blocks). The stage-level savings add up to 0.34 s, but about 0.1 s of it
was offset by slightly slower unmodified stages in this run (largest:
`norm1` LayerNorm/modulation +0.030 s, `attn1.q_rope` +0.027 s,
`attn1.qkv_chain` +0.020 s). The cause was not investigated, so the
sampler-level alternating comparison is the number to rely on.

The final latent is **bitwise identical** to the earlier INT8 latent from
a separate process (`torch.equal` true, NRMSE 0, maximum difference 0),
and the decoded PNG has the same SHA-256. All ten measured samples also
reproduced their mode's warmup latent bitwise. The fusion therefore
changes speed only; the INT8 quality caveats above (26.7% latent NRMSE
against the BF16 K-loop from one prompt/seed, and the AIR attention's
29% NRMSE against control) are unchanged. With the FP32 VAE decode
(single 3.42 s measurement) one image takes about 13.8 s, excluding text
encoding and model loading.

### Remaining host-side targets

Candidates identified from this profile; the first is measured in the
next section. The following estimates are not measured speedups.

1. **Fused Q/K RMSNorm + RoPE writing the AIR input layout directly**
   (1.54 s including head layout). The entry kernel moves the same 4 MB
   tensors in 0.38 ms, so about 0.5 ms per call (roughly 0.2 s per
   sampler) is a plausible target. Bitwise equality requires matching
   PyTorch's `mean` reduction order; if that cannot be matched, the
   kernel needs an explicit error bound and a new latent-quality
   measurement.
2. **Itemize the host work around NPU dispatches**: 0.74 s in the AIR
   stages, about 0.31 s in the out-projection stages, 0.50 s of block
   time outside every stage timer, and the Q/K/V chain (1.99 s with no
   sub-timers). Finer instrumentation should come before kernel choices.
3. **INT8 attention projections.** The out-projection kernel is 0.554 s
   of its 0.956 s, so even a 2x faster kernel recovers under 0.3 s, and
   quantizing attention carries more quality risk than the MLP.

Persistent session-local evidence is under `files\int8`: `int8_e2e.py`
(profile and A/B harness), `int8_profile_table.py`, `fused_io.cpp`,
`fused_io.py`, `fused_io_probe.py`, `fused_io_report.json`, and the
`int8-io-e2e` directory with the report, `profile.md`, latents and PNGs.
`fused_io.dll` was built with the same MSVC toolchain and flags as
`fused_middle.dll`; the wrapper checks AVX-512 availability, dtypes,
shapes and contiguity before use. These remain experimental session
artifacts. The production node, packed weights and defaults are
unchanged, and no quantization mode is enabled.

## Fused host Q/K RMSNorm, RoPE and AIR input layout (2026-11-06)

The next experiment adds one dedicated CPU call per attention to the
previous INT8 + fused MLP entry/exit configuration. It consumes the
token-major BF16 Q/K/V projection outputs, normalizes Q and K, applies
split-half RoPE for self-attention, and writes contiguous head-major
Q/K/V tensors directly for AIR. Cross-attention omits RoPE. The V tensor
is only rearranged; it is neither normalized nor quantized.

This is **host fusion**, not a new NPU kernel or another quantization
change. Attention GEMMs, AIR attention, MLPs, AdaLN, gated residuals and
the AIR output layout operation are unchanged. Existing AIR input/output
finite checks remain enabled. The native call uses OpenMP with ten
threads and AVX-512, with newly owned output buffers rather than shared
scratch outputs. It accepts both the actual 2-D QKV-chain outputs and
batch-one 3-D tensors, for 16 heads, depth 128, 1024 queries and either
1024 or 512 keys.

### Matching the reference arithmetic

The deployed PyTorch 2.14.1+cpu build
(`5c4886908584029761b579af026dcfb627c84070`) uses an eight-lane FP32
reduction order for the 128-element mean, despite the CPU supporting
AVX-512. A sixteen-lane or tree reduction is not bitwise equivalent.
The kernel therefore accumulates squared values in four eight-lane
accumulators, combines them left-to-right, and sums the resulting eight
lanes serially before dividing by 128. Reciprocal square root uses
division by square root, not an approximate reciprocal instruction.

The existing BF16 rounding after normalization, after multiplication by
the learned weight, and after RoPE is preserved. RoPE uses separate FP32
multiplications and addition, without FMA contraction. The DLL is built
with `/LD /O2 /MD /std:c++17 /EHsc /arch:AVX512 /fp:strict /openmp`.
The Python wrapper checks AVX-512 support and the installed PyTorch mean
reduction contract at initialization; an incompatible reduction raises
an error rather than selecting a silent fallback.

The final CPU probe passed 61 checks, covering both key lengths,
2-D/3-D inputs, storage offsets, signed zeros, BF16 subnormals, outliers,
zero rows, zero/negative weights, identity/quarter-turn RoPE, and
1/4/10 threads. It compares BF16 bit patterns, including signed zeros,
and checks input immutability and independent output ownership.
Invalid shapes/dtypes/strides, nonfinite inputs (including unusual NaN
payloads), variance overflow and invalid thread counts are rejected.

Interleaved CPU microbenchmarks, 60 measured calls per mode after warmup,
including allocation and contiguous Q/K/V output preparation:

| Complete attention-input preparation | PyTorch | Fused |
|---|---:|---:|
| Self-attention, 1024 queries/keys | 8.284 ms | 1.184 ms |
| Cross-attention, 1024 queries / 512 keys | 3.404 ms | 0.639 ms |

### Matched real-ComfyUI result

Conditions remain Turbo V1.1, 512x512, four Euler/simple steps, CFG 1,
seed `700755787614899`, the same prompts, host AdaLN and experimental
AIR attention. The baseline is `int8-io`, not the original BF16 model.
Both modes warm up, then run in alternating order (ABBAABBAAB), five
samples each. During the fused warmup only, every prepared Q/K/V tensor
is compared bitwise with the reference: 112 self-attention and 112
cross-attention calls, covering all 28 blocks and all four steps.
These extra comparisons are disabled for the timed samples.

| Per four-step sampler | INT8 + fused MLP I/O | Plus fused Q/K preparation |
|---|---:|---:|
| Median sampler, excluding VAE | 10.493 s | 9.282 s |
| Individual sampler times | 10.493, 10.433, 10.424, 10.804, 10.940 s | 9.214, 9.281, 9.282, 9.614, 9.478 s |
| Self-attention input preparation, mean total | 1.116 s | 0.154 s |
| Cross-attention input preparation, mean total | 0.391 s | 0.099 s |
| Combined input preparation, mean total | 1.507 s | 0.253 s |
| AIR attention stages, mean total | 2.854 s | 2.727 s |
| Inner AIR `runner.run`, mean total | 2.071 s | 2.067 s |
| NPU dispatches | 896 | 896 |

The median sampler improvement is **1.210 s / 11.54%**. All five matched
pairs improved, by 1.279, 1.152, 1.142, 1.190 and 1.462 s. The last two
pairs were slower in absolute terms in both modes; they remain included.
A preceding run before the final invalid-NaN-input guard gave a similar
10.420 -> 9.212 s result (-11.60%); the table above uses the final DLL.

Input preparation itself fell by 1.254 s (83.2%). In the baseline its
stage sum includes Q/K layout views, RMSNorm and RoPE, while the
remaining contiguous copies occur inside the AIR stage. The fused sum
already includes all three contiguous input tensors, including V.
Consequently the combined preparation + AIR boundary is the fair
accounting comparison: 4.361 -> 2.981 s mean. The unchanged AIR output
layout operation is excluded from that boundary. Some gains are offset
elsewhere (for example QKV-chain time +0.063 s and block time outside
stage timers +0.080 s), so use the sampler result for the overall gain.
**`runner.run` includes copies and synchronization; it is not a pure
device-kernel timer.** No NPU-kernel speedup is claimed here.

The saved final FP32 latent is bitwise identical to the earlier
`int8-io` latent, with NRMSE and maximum absolute difference both zero.
All ten timed samples reproduce their mode's warmup latent. The FP32
VAE decode produces the same PNG SHA-256 as the previous INT8 result;
identical latents share that decode rather than decoding twice.
The single VAE measurement was 3.777 s, giving an approximate
sampler-plus-VAE time of **13.1 s**, excluding model loading, text
encoding and image saving. This is a sum of the sampler median and one
VAE measurement, not an independently measured end-to-end median.
There is no added output difference for this prompt/seed; the previously
documented INT8 and AIR quality limitations remain unchanged.

Persistent session-local evidence under `files\int8`:
`fused_qk.cpp`, `fused_qk.py`, `fused_qk_probe.py`,
`fused_qk_report.json`, the extended `int8_e2e.py` and
`int8_profile_table.py`, and `int8-qk-final` containing `report.json`,
`profile.md`, latents and PNGs. The report records source and DLL hashes,
PyTorch build identity, per-stage times and verification counts.
The final `fused_qk.dll` SHA-256 is
`424290e3949b9d43e936fd7257e60088d2ae2bf99b689cbf4d3ec053c664806d`.

With the same Python environment and environment variables as the
previous experiment, run from the session's `files\int8` directory:

```powershell
python fused_qk_probe.py
python int8_e2e.py --out int8-qk-repeat --runs 5 `
  --modes int8-io int8-qk `
  --reference int8-io-e2e\latent_int8-io.pt --verify-qk
```

The harness fails if the real-input comparisons, reference latent or
repeat latents change. This remains an isolated experiment: production
files, defaults, packed weights and NPU binaries were not modified.

## Native INT8 QKV and attention output projections (2026-11-06)

The next isolated experiment extends W8A8 from the MLP to both
self-attention and cross-attention projections. It retains the previous
fused host Q/K preparation as its baseline (`int8-qk`) and compares two
new modes: `int8-attn-out` quantizes only attention output projections;
`int8-attn` also quantizes Q, K and V projections.
**AIR QK/scale/softmax/AV remains the existing BF16 implementation.**
Production defaults, the installed node, packed weights and deployed
NPU binaries are unchanged.

The compact machine-readable results are in
[`evidence/int8-attention-projection-probe.json`](evidence/int8-attention-projection-probe.json).
Implementation sources, compiled artifacts, complete profiles and images
remain in the persistent session's `files\int8` directory.

### Native projections and fused host boundaries

Activations use symmetric per-token INT8 quantization and weights use
symmetric per-output-channel quantization, both with
`scale = max(absmax, 1e-12) / 127`, round-to-nearest-even and range
`[-127, 127]`. Weights are quantized once and retained in XRT BOs after
warmup. Matrix products accumulate in INT32. Dequantization preserves
`bf16((float(accumulator) * row_scale) * weight_scale)` before subsequent
BF16 operations.

QKV chaining is retained: three INT8 GEMMs are compiled into one
multi-launch ELF with **one XRT dispatch per attention**, not three
separate host launches. Self-attention shares one quantized input across
Q/K/V. Cross-attention uses one quantized query input and one quantized
context shared by K/V. Shapes `(M,N,K)` are:

| Projection | Shape |
|---|---|
| Self Q/K/V and cross Q | 1024, 2048, 2048 |
| Cross K/V | 512, 2048, 1024 |
| Self/cross output projection | 1024, 2048, 2048 |

The new QKV ELFs reuse the native INT8 `tl.dot` kernel and wide32
schedule: 512x512 blocks, 64x128 core tiles, `l2_k=256`, `l1_k=32`,
`accum_type="i32"` and no contract input cast. Their lowered LLVM IR
loads `<64 x i8>` vectors into the AIE2P integer MAC intrinsic. Output
projections reuse the previously verified `i8-sq2048-wide32` ELF.
Standalone repeated random/saturation checks cover 33 complete matrix
outputs, all bitwise equal to the exact integer oracle.

The integration avoids standalone PyTorch quantize/dequantize passes:

- The existing fused modulation + quantization operation is reused for
  `norm1` and `norm2`; LayerNorm and host AdaLN GEMVs remain unchanged.
- A new native operation dequantizes INT32 Q/K/V, applies the validated
  RMSNorm/RoPE arithmetic, and writes head-major BF16 AIR inputs. It
  reuses `fused_qk.cpp` rather than implementing a second reduction order.
- AIR output layout conversion and per-token quantization share one
  native pass, without a separate full BF16 token-major tensor.
- The existing fused dequantization + BF16 gate + residual operation is
  reused for attention output projections.

The fixed-shape wrappers reject invalid inputs rather than falling back.
INT32 QKV outputs borrow shared BO storage only until the next dispatch;
the host preparation consumes them synchronously and returns newly owned
BF16 tensors. The new host probe passes 82 checks, including bit patterns,
RNE ties, subnormals, storage offsets, output ownership, thread counts,
invalid scales, NaN payloads, overflow and shape/dtype/stride rejection.
The DLL uses the same strict-floating-point AVX-512/OpenMP build flags
as the previous fusion.

During each real warmup, every new host boundary is compared bitwise
with its PyTorch reference. Every quantized projection also checks three
spread-out rows and 32 output channels against an exact full-K integer
oracle: 1,120 projection checks across the two new modes per comparison.
These checks do not claim the quantized output matches BF16; they verify
the chosen quantization scheme and its native implementation agree.
All extra verification is disabled for timed samples.

### Matched sampler performance

Conditions remain Turbo V1.1, 512x512, four Euler/simple steps, CFG 1,
seed `700755787614899`, the cherry-blossom prompt above and ten threads.
After warming all three modes, six samples per mode use balanced orders
`ABC, ACB, CAB, CBA, BCA, BAC`, where A is `int8-qk`, B is
`int8-attn-out` and C is `int8-attn`. Each mode occupies each execution
position twice. Loading, text encoding, VAE and saving are excluded.

| Per four-step sampler | Previous INT8 MLP + fused Q/K | + INT8 attention output | + INT8 QKV and output |
|---|---:|---:|---:|
| Median sampler | 9.336 s | 8.747 s | **7.474 s** |
| Reduction against matched baseline | - | 0.589 s / 6.31% | **1.862 s / 19.94%** |
| Individual times, seconds | 9.372, 9.226, 9.267, 9.354, 9.319, 10.380 | 8.782, 8.591, 8.712, 8.646, 8.786, 9.467 | 7.407, 7.473, 7.520, 7.457, 7.476, 8.107 |
| Dispatches | 896 | 896 | 896 |
| Model forwards | 4 | 4 | 4 |

Both candidates improve in all six paired comparisons. Full projection
INT8 saves 1.965, 1.753, 1.747, 1.897, 1.843 and 2.273 s. The last
iteration is slower for all modes and is retained, not discarded.
The new baseline is measured alongside the candidates; do not use the
previous experiment's 9.282 s as the denominator.

Mean profile totals, not medians:

| Component | Baseline | Output only | QKV + output |
|---|---:|---:|---:|
| QKV projection chains | 2.133 s | 2.036 s | 1.143 s |
| Attention output projections | 0.968 s | 0.551 s | 0.547 s |
| Q/K/V preparation, including dequantization when needed | 0.252 s | 0.248 s | 0.325 s |
| Attention LayerNorm + modulation / quantization | 0.294 s | 0.310 s | 0.184 s |
| AIR output layout / layout + quantization | 0.069 s | 0.088 s | 0.098 s |
| Attention gated residual / fused dequantization + residual | 0.183 s | 0.159 s | 0.134 s |
| AIR attention stages | 2.705 s | 2.674 s | 2.662 s |
| Inner AIR runner | 2.080 s | 2.079 s | 2.070 s |
| MLP projections + fused middle | 1.412 s | 1.408 s | 1.399 s |
| Block overhead outside stages | 0.657 s | 0.533 s | 0.301 s |
| Complete sampler mean | 9.486 s | 8.831 s | 7.573 s |

This is the benefit of **INT8 projections plus fused host boundaries and
their integration**, not a device-only GEMM speedup. QKV/output stage
times include host work and transfers; block overhead also decreases.
The AIR runner remains approximately 2.07 s and includes copies and
synchronization, not only device execution. No Softmax or AIR-kernel
acceleration is claimed, and dispatch count does not decrease.

All 18 timed samples reproduce their own warmup latent bitwise. The
baseline latent and decoded PNG also match the previous `int8-qk`
experiment exactly. FP32 VAE single-decode measurements were 4.670,
4.791 and 4.762 s respectively. The full projection variant therefore
has an estimated sampler-plus-VAE time of **12.24 s** (7.474 + 4.762).
This sum is **not an end-to-end median**, and still excludes loading,
text encoding and saving.

### Output changes and limits

The speedup is not output-equivalent. Two additional prompt/seed cases
were run through all three modes, with one timed repeat per mode and
separate FP32 VAE decodes. They check reproducibility and output changes,
not the six-sample performance estimate.

| Prompt/seed case | Output-only latent NRMSE | Full projection latent NRMSE | Output-only RGB MAE / 255 | Full projection RGB MAE / 255 |
|---|---:|---:|---:|---:|
| Cherry blossoms, `700755787614899` | 40.32% | 36.24% | 21.264 | 18.240 |
| Blue-haired portrait, `42` | 32.99% | 30.09% | 16.433 | 16.302 |
| Mountain village/lake, `314159265` | 20.25% | 30.92% | 6.896 | 10.899 |

Each comparison uses the corresponding **existing INT8 MLP + BF16
attention-projection baseline**, not an original FP32/BF16 model.
All outputs are finite, reproducible and decode to images, but visual
inspection shows changed hair, clothing and flowers in the first case,
portrait details in the second, and buildings/foreground in the
landscape. NRMSE/MAE measure output difference, not perceptual quality.
The smaller error of full projection INT8 in some cases does not show
that quantizing more layers improves quality. Three cases do not
establish general quality equivalence or justify automatic deployment.
The baseline's existing experimental AIR and MLP quantization
limitations also remain.

### Persistent implementation and reproduction

New session-local sources are `int8_attention_runner.py`,
`int8_attention_probe.py`, `fused_attention.cpp`, `fused_attention.py`,
`fused_attention_probe.py` and `int8_attention_summary.py`; the existing
`int8_e2e.py` and profile formatter now support the two new modes.
The authoritative measurement directory is `int8-attention-final`.
The additional cases are in `int8-attention-quality-portrait` and
`int8-attention-quality-landscape`. Each contains its report, FP32
latents and PNGs. `int8-attention-final\implementation.zip` pins the
experiment scripts, dependent host DLLs and five required INT8 ELFs;
extract its contents back into a session `files\int8` directory with
the existing node/model/environment setup, not into the production node.
Source, DLL, ELF and archive hashes are recorded in the evidence JSON.

With the earlier experiment's environment variables and artifacts, run
from the session `files\int8` directory. Compile the QKV ELFs with the
newer compiler environment used in the native INT8 feasibility probe;
run the host probe and ComfyUI harness with the production Python venv:

```powershell
& $compilerPython int8_attention_probe.py
# Build in this directory after setting the VS x64 environment in the same cmd.exe:
# cl /nologo /LD /O2 /MD /std:c++17 /EHsc /arch:AVX512 /fp:strict /openmp fused_attention.cpp /Fe:fused_attention.dll
& $python fused_attention_probe.py
& $python int8_e2e.py --out int8-attention-repeat --runs 6 `
  --modes int8-qk int8-attn-out int8-attn `
  --reference int8-qk-final\latent_int8-qk.pt `
  --verify-qk --verify-attention
```

For the supplementary cases, use the exact prompts/seeds in the evidence
JSON, `--runs 1`, and omit `--reference` (the reference above belongs only
to the original prompt/seed). The harness retains its original default
modes, requires all modes to reproduce their own warmups, rejects missing
or incomplete verification, and checks 896 dispatches/four forwards.
The public runtime still rejects INT8 requests; this experiment does not
add an installable production quantization mode.

## Exact INT8 GEMM schedule retune (2026-11-06)

After the native INT8 projections, four of the five INT8 GEMM artifacts
still used the original wide32 schedule (`l2_k=256`, `l1_k=32`); only
`proj_in` had been retuned to `l2_k=512`, `l1_k=64`. This experiment
applies the same two schedule knobs to the remaining shapes. INT32
accumulation is exact, so a schedule change must not change one output
bit. Each new artifact is compared bitwise with the integer oracle, and
the full ComfyUI latent and decoded PNG are compared bitwise with the
previous schedule. Production defaults, the installed node, packed weights
and deployed NPU binaries are unchanged.

The compact machine-readable results are in
[`evidence/int8-gemm-schedule-retune.json`](evidence/int8-gemm-schedule-retune.json).
Sources, compiled artifacts and the complete report remain in the
persistent session's `files\int8` directory (`int8-l1k64-ab`).

### NPU-side ideas that did not pay off

- **Shrinking the INT32 output is a small lever.** Reading the 33.5 MB INT32
  `proj_in` output back costs 0.23 ms (`d2h_sync` median) after a 3.79 ms
  kernel, so the readback is not the bottleneck. Writing it inside the kernel
  may cost more: at every matched schedule in the sweep below, the `proj_out`
  K-loop (the same 34.4 GOP, but an 8.4 MB output) is 0.64-1.19 ms faster than
  `proj_in`. Output volume and loop structure (K=2048 against K=8192) are
  confounded in these data. If the whole 0.74 ms gap at the best schedules
  were output writes, removing it would save about 0.083 s per sampler
  (112 calls), roughly 1.2% of the 6.99 s sampler. That is an estimate, not a
  measurement.
- **An in-kernel BF16 epilogue is slower, and it floors instead of rounding
  to nearest.** A probe kernel stored
  `(accumulator.to(float32) * SCALE).to(bfloat16)` for `proj_in` with scale
  1.0. The output halves to 16.8 MB, but the kernel median is 13.19 ms against
  3.79 ms for the INT32 output (about 3.5x slower, 2.60 TOPS; a rebuild with a
  byte-identical ELF measured 12.30 ms). Only 50.27% of its outputs equal the
  round-to-nearest-even BF16 reference, the NRMSE against FP64 is 0.33%, and
  the maximum absolute error against the unrounded reference is 8,174. A
  bit-level comparison of one device run on the probe's inputs (8,388,608
  outputs, 99.5% of them inexact in BF16) found the output equal to a
  round-toward-negative-infinity reference in every element (0 mismatches),
  against 50.36% for round-toward-zero and 0.49% for round-toward-positive-
  infinity. The largest accumulator is 1,290,372, below 2^24, so the
  INT32-to-FP32 conversion is exact and the floor comes from the BF16
  narrowing. The result reproduced on a second run. The behavior was measured
  for this kernel and these inputs only. The epilogue is not used.

### Standalone schedule sweep

Every artifact is bitwise equal to the integer oracle. Times are the median
`kernel_sync` of 21 warm runs of the standalone probe, under the same
conditions as the feasibility probe above. All schedules use the 512x512 block
and 64x128 core tile.

| Shape (M,N,K) | `l2_k` / `l1_k` | Kernel median | Effective TOPS |
|---|---|---:|---:|
| Attention output 1024,2048,2048 | 256 / 32 (previous) | 1.536 ms | 5.59 |
| | 256 / 64 | **1.197 ms** (-22.1%) | 7.18 |
| | 512 / 64 | 1.232 ms | 6.97 |
| `proj_out` K-loop 1024,2048,8192 | 256 / 32 (previous) | 3.759 ms | 9.14 |
| | 256 / 64 | 3.324 ms | 10.34 |
| | 512 / 64 | **3.055 ms** (-18.7%) | 11.25 |
| `proj_in` 1024,8192,2048 (already used) | 256 / 32 | 4.953 ms | 6.94 |
| | 256 / 64 | 3.966 ms | 8.66 |
| | 512 / 64 | 3.794 ms | 9.06 |

Rebuilding the attention-output and `proj_out` artifacts later gave
byte-identical ELFs, and repeating the 21-run bench gave 1.255 ms (+4.9%) and
2.868 ms (-6.1%). Standalone differences of about 5% between rows, such as 1.197
against 1.232 ms, are therefore within run-to-run variation. The 19-22% gains
of the best schedules over the previous one are well outside it, and the matched
sampler A/B below confirms them.

`l2_k=1024` does not compile for the 512x512 block. For both the
attention-output and `proj_in` shapes, the `air-to-aie` pass fails with
`'aie.dma_bd' op ... out of bounds access in buffer, for index 262143 in memref
of length 131072`.

QKV chains use three launches in one ELF and the `l2_k=256`, `l1_k=64`
schedule chosen from the 1024,2048,2048 rows above (`l2_k=512` was within
run-to-run variation). The two cross K/V
launches (512,2048,1024) were not swept separately. The standalone runner
medians below include host staging, synchronization, XRT launch/wait and
output sync. The probe compared 33 output matrices with the integer oracle
(15 for each chain, from three random repeats and two saturated repeats of
three projections, plus 3 for the attention-output artifact), and all were
bitwise exact:

| Chain | Previous schedule | `l1_k=64` | Change |
|---|---:|---:|---:|
| Self Q/K/V, one dispatch | 5.409 ms | **4.399 ms** | -18.7% |
| Cross Q/K/V, one dispatch | 3.844 ms | **3.119 ms** | -18.9% |

### Matched sampler performance

The harness gained an `int8-attn-l1k64` mode. It is identical to
`int8-attn`, except that `proj_out`, attention output and both QKV chains
load the retuned ELFs; `proj_in` is unchanged. Both modes keep independent
resident weights in one process. Conditions are Turbo V1.1, 512x512, four
Euler/simple steps, CFG 1, seed `700755787614899`, the cherry-blossom prompt,
ten threads, host AdaLN and the pinned AIR attention ELFs. After one verified
warmup per mode, six samples per mode alternate their order (`AB, BA, AB, BA,
AB, BA`). Loading, text encoding, VAE and saving are excluded.

| Per four-step sampler | Previous INT8 schedule | Retuned schedule |
|---|---:|---:|
| Median sampler | 7.392 s | **6.994 s** |
| Reduction against the matched baseline | - | **0.398 s / 5.39%** |
| Mean sampler | 7.408 s | 7.054 s (-4.77%) |
| Individual times, seconds | 7.421, 7.361, 7.380, 7.504, 7.404, 7.375 | 6.953, 6.972, 7.148, 7.270, 7.015, 6.969 |
| Dispatches / model forwards | 896 / 4 | 896 / 4 |

All six paired comparisons improve: -469, -389, -233, -234, -389 and -406 ms.
The earlier three-mode run measured 7.474 s for the same baseline schedule;
this two-mode run measured 7.392 s (1.1% lower). The 5.39% figure uses the
matched in-run baseline, not the earlier measurement.

Mean profile timers show where the saving appears; AIR and `proj_in` are
unchanged:

| Per sampler (seconds) | Previous | Retuned |
|---|---:|---:|
| Self QKV chains | 0.627 | 0.515 |
| Cross QKV chains | 0.445 | 0.397 |
| Self / cross attention output | 0.263 / 0.260 | 0.228 / 0.225 |
| `proj_out` | 0.583 | 0.472 |
| `proj_in` | 0.593 | 0.593 |
| AIR runner (1024 / 512 queries) | 1.266 / 0.788 | 1.267 / 0.789 |

The five changed runner timers sum to a 0.341 s reduction, against a 0.353 s
mean sampler reduction (unrounded 353.3 ms); the 12 ms difference is not
attributed to a specific timer. These are real-flow runner timers including
host staging, not pure device time.

**Output identity.** The retuned latent and the decoded PNG
(`df4043656c71999b38324b5b048a6b337121ca9fa43981a8193351a61381a7cf`)
are bitwise identical to the previous schedule, and every timed sample
reproduces its own warmup latent. Both modes passed all INT32 projection and
fused host boundary checks during their warmups (34 check categories, 17 per
mode, each covering all 112 calls). This run is therefore an exact speedup
relative to the INT8 baseline. It makes **no new quality claim**, and the
INT8/AIR approximation limits above still apply.

**VAE and end-to-end.** One FP32 VAE decode in this run took 3.07 s. It is a
single sample, and the FP32 decodes recorded elsewhere in this document range
from 2.9 to 4.8 s. The retuned sampler plus this decode is about 10.06 s, and
the same sampler plus the 2.9-4.8 s range is 9.9-11.8 s. Neither is an
end-to-end median, and both still exclude loading, text encoding and saving.

### Reproduction

From the session `files\int8` directory. The first three commands use the
compiler environment of the INT8 probes (`run_batch.ps1` selects it and sets
`XRT_DEV_DIR` and `TRITON_CACHE_DIR`; set the same two variables for the
rounding check). The last two use the production Python venv and the earlier
experiment's environment variables:

```powershell
& $compilerPython int8_attention_probe.py --l2-k 256 --l1-k 64 "--tag=-l1k64" `
  --out-artifact i8-sq2048-l1k64 --out int8_attention_kernel_report-l1k64.json
.\run_batch.ps1 -ConfigList ('i8-sq2048-l1k64|--rows 1024 --columns 2048 --inner 2048 --l1-k 64;' +
  'i8-proj_out-kloop-l2k512-l1k64|--rows 1024 --columns 2048 --inner 8192 --kloop --l2-k 512 --l1-k 64;' +
  'i8bf16-proj_in-l2k512-l1k64|--rows 1024 --columns 8192 --inner 2048 --epilogue bf16 --scale 1.0 --l2-k 512 --l1-k 64')
& $compilerPython int8_bf16_rounding_check.py --artifact build\i8bf16-proj_in-l2k512-l1k64 `
  --out bench\i8bf16-rounding-check.json
& $python int8_e2e.py --out int8-l1k64-ab --runs 6 `
  --modes int8-attn int8-attn-l1k64 --verify-attention
& $python int8_schedule_summary.py --out int8-gemm-schedule-retune.json
```

`run_batch.ps1` compiles a configuration only if its build directory has no
ELF, then runs the 21-run bench. Building the same three configurations again
under different artifact names gave ELFs byte-identical to the pinned ones
(`rebuild_check` in the evidence file), and the repeated benches differed from
the originals by 5-7% in kernel median. The summary script re-verifies source,
ELF, latent and PNG hashes, the compile-failure logs, the rebuild check and
the BF16 rounding check before writing the evidence.
`int8-l1k64-ab\implementation.zip` pins the changed scripts, including the
rounding check, the sweep, epilogue, rounding-check and rebuild results, the
two `l2_k=1024` compile logs, the four retuned ELFs and the epilogue ELF. It
extends the earlier `int8-attention-final\implementation.zip` rather than
replacing it.

## AIR attention schedule scale-out: K/V buffering and a 16-core column split (2026-11-06)

The AIR attention stage is the largest block left in the INT8 sampler: its
self- and cross-attention stage timers sum to 2.359 s of the 7.086 s pinned
median in the matched A/B below (33.3%). This experiment changes only the
**schedule** of the existing MLIR-AIR attention kernel: how many core buffers
hold K/V, how Q reaches the cores, how many cores share a head, and how the
memtile buffers are split. Every build links the same compiled kernel object
(`kernel_sha256` `490249c8...`, MLIR-AIR `508ca731...`), so the arithmetic is
unchanged by construction, and each working build is compared bitwise with
the pinned production ELF. Softmax and the attention matmuls stay BF16 on the
NPU; nothing here is quantized. Production defaults, the installed node,
packed weights and deployed NPU binaries are unchanged, and **nothing in this
section is deployed**.

The compact machine-readable results are in
[`evidence/air-attention-schedule-scaleout.json`](evidence/air-attention-schedule-scaleout.json).
Sources, compiled artifacts, logs and the complete reports remain in the
persistent session's `files\air` and `files\int8` directories
(`int8-nq8-ab`).

**Result.** In an in-process A/B of three AIR schedules (eight timed runs
per mode, VAE excluded), the 16-core variant with separate K and V buffers
(`nq8pp`) lowers the median sampler from 7.086 s to **6.056 s** (-1.030 s,
-14.54%). All eight paired comparisons are faster (median paired delta
-954 ms, -13.47%), and the latent and decoded PNG are bitwise identical to
the pinned mode. Separate K and V buffers alone (`pp`) give 6.628 s (-6.46%).

### Design space

| Parameter | Production | Varied here |
|---|---|---|
| `kv_buffers` | 1: K and V alternate through one core buffer | 2: separate K and V core buffers ("ping-pong") |
| `q_mode` | `pair`: a 64-row Q pair is broadcast to two cores, each copies its 32-row half | `direct`: one 32-row Q transfer per core |
| `query_cores` | 4 (128 query rows per head group) | 8 (256 rows) |
| `parallel_heads` | 2 (8 core tiles) | 2 (16 core tiles); 1 in some diagnostics |
| Memtile (L2) buffers | split by the compiler | `air.alloc(split=False)` plus explicit per-column Q and output splits |

Shapes are unchanged: 16 heads, 1024 queries, depth 128, a 32-query/64-key
tile, 1024 keys for self-attention and 512 for cross-attention.

**Core memory.** The explicit core buffers are the Q tile (8 KiB), the K tile
(16 KiB), the score tile (4 KiB), the numerator (8 KiB), four 64-byte row-state
vectors and, in `pair` mode, a 16 KiB Q-pair buffer. That is the 53,504 bytes
recorded for the production schedule above, plus a 4 KiB stack, in the 64 KiB
data memory of a compute tile. A second 16 KiB K/V buffer on top of the Q-pair
buffer would need 69,888 bytes, more than 65,536, and no recorded build
combines them. `direct` Q frees the 16 KiB pair buffer, so `direct` Q with two
K/V buffers needs exactly the same 53,504 bytes. This is arithmetic from the
builder's nominal allocations (no compiler padding), not a compiler trace.

K/V are streamed once per query group, so raising the group from 128 to 256
rows halves the number of K/V passes per head while using twice as many
cores. That is a design-level explanation, not a measured traffic reduction.

### Placement

| Build | Shim / memory / core tiles |
|---|---:|
| Production schedule, `pp` (self and cross) | 6 / 8 / 8 |
| `nq8-ns-os2`, `nq8-pp-colsplit` (self and cross) | 8 / 8 / 16 |

The device model has 8 columns of 1 shim, 1 memory and 4 core tiles (8 / 8 / 32
in total), and `aircc` runs with `merge-logical-tiles=false`, so every logical
shim tile occupies a whole physical shim tile. The 16-core builds therefore use
**all 8 shim tiles** and all 8 memory tiles. Larger variants fail at placement:
four parallel heads (`pp4-k1024`) need 12 logical shim tiles and 8 memory
tiles, and the 16-core build with Q and output split by row pair
(`nq8-pp-qs2-os2-k1024`) needs 10 shim tiles. Scaling out along these axes
(four heads, or 16 cores per head) is blocked by shim DMA capacity on this
device.

### Device-only launch time

`air_state3.py` launches a resident ELF back to back and times one XRT run
(create, start, wait) on already loaded buffers, so host staging is excluded.
Device time depends on a second variable (next subsection), so each build
alternates two controlled states: `none` (nothing else running; the fast
state) and `spin:4` (four busy CPU processes; the slow state). Every phase is
100 launches after a 0.6 s settle. The fast and slow values are the means of
the per-phase medians (two or three `none` phases and one or two `spin:4`
phases per build; the evidence file lists every phase).

| Self-attention (1024 keys) | Fast state | Slow state | Slow / fast | Fast vs production | Slow vs production |
|---|---:|---:|---:|---:|---:|
| Production ELF | 7.471 ms | 10.244 ms | 1.371 | - | - |
| `base` (rebuilt, byte-identical ELF) | 7.527 ms | 10.256 ms | 1.362 | +0.8% | +0.1% |
| `comp` compute-only diagnostic | 5.647 ms | 7.506 ms | 1.329 | -24.4% | -26.7% |
| `dma` DMA-only diagnostic | 5.367 ms | 7.280 ms | 1.357 | -28.2% | -28.9% |
| `pp` (separate K/V buffers) | 6.013 ms | 7.251 ms | 1.206 | -19.5% | -29.2% |
| `nq8-pp-colsplit` | **3.194 ms** | **4.269 ms** | 1.337 | **-57.2%** | **-58.3%** |

| Cross-attention (512 keys) | Fast state | Slow state | Slow / fast | Fast vs production | Slow vs production |
|---|---:|---:|---:|---:|---:|
| Production ELF | 4.531 ms | 6.216 ms | 1.372 | - | - |
| `pp` | 3.607 ms | 4.737 ms | 1.313 | -20.4% | -23.8% |
| `nq8-pp-colsplit` | **2.315 ms** | **3.021 ms** | 1.305 | **-48.9%** | **-51.4%** |

The `base` ELF is the production ELF, so its row shows the repeat noise of
this method (+0.8% fast, +0.1% slow). The three fast phases of `pp-k1024`
measured 5.317, 6.452 and 6.271 ms for no identified reason, so its fast-state
saving is understated and its slow/fast ratio (1.21) is not comparable with
the others.

The two diagnostics are not functional kernels. `comp` loads K/V once and
reuses them for every block (no per-block K/V traffic); `dma` streams K/V every
block but replaces the compute with a small copy. Each takes 5.4-5.6 ms in the
fast state, below the full `base` at 7.527 ms and above half of it, which
suggests that the single shared K/V buffer lets compute and K/V transfer
overlap only partly, and that separate buffers recover part of the gap. This is
an interpretation of the timings, not a hardware trace.

### Ablation

Standalone `air_bench.py` medians without state control mix both device
states, so only large differences are meaningful: the byte-identical
production and `base` ELFs measured 8.423 ms (21 runs) and 7.634 ms (60 runs),
a 9% difference caused by the state mix alone. Every working build below is
bitwise equal to the production ELF output in this bench.

| Build | Cores | K/V buffers | Q | Runs | Median | Min |
|---|---:|---:|---|---:|---:|---:|
| Self (1024 keys): production ELF | 8 | 1 | pair | 21 | 8.423 ms | 7.410 ms |
| `base` | 8 | 1 | pair | 60 | 7.634 ms | 7.108 ms |
| `direct` | 8 | 1 | direct | 60 | 7.644 ms | 7.140 ms |
| `pp` | 8 | 2 | direct | 60 | 5.620 ms | 5.198 ms |
| `nq8-ns-os2` | 16 | 1 | pair | 20 | 5.845 ms | 5.764 ms |
| `nq8h1-ns-os2` (one head at a time) | 8 | 1 | pair | 20 | 10.287 ms | 7.364 ms |
| `nq8-pp-colsplit` | 16 | 2 | direct | 20 | 4.220 ms | 4.144 ms |
| Cross (512 keys): production ELF | 8 | 1 | pair | 21 | 6.060 ms | 5.110 ms |
| `pp` | 8 | 2 | direct | 60 | 4.184 ms | 3.348 ms |
| `nq8-pp-colsplit` | 16 | 2 | direct | 20 | 2.957 ms | 2.897 ms |

`direct` Q alone changes nothing (7.644 against 7.634 ms). The gains come from
separate K/V buffers (`pp`, -26.4% against `base`) and from the 16 cores
(`nq8-ns-os2`, -23.4%), and they compound (`nq8-pp-colsplit`, -44.7%) rather
than add. The 256-row group with only eight cores (`nq8h1-ns-os2`) is not
faster than `base` (its median is noisy; the minimum is 7.364 ms), which is
consistent with the gain coming from the 16 cores rather than from the larger
group alone.

### The slow device state

Production self-attention launches, 100 per condition:

| Condition during the launches | Median |
|---|---:|
| `none` | 7.305 ms |
| `spin:1` (one busy process) | 7.731 ms |
| `spin:4` / `spin:10` / `spin:20` | 10.244 / 10.159 / 11.808 ms |
| `stream:64:1` (one process summing a 64 KiB array) | 8.804 ms |
| `copy:4096:1` (one process copying a 4 MiB array) | 9.167 ms |
| `inproc_sum:1` / `:4` / `:10` (the launching process sums a 4 MiB tensor after every launch with 1 / 4 / 10 threads) | 7.494 / 9.196 / 10.179 ms |

Four or more busy CPU processes (pure ALU spin, no memory traffic) lift the
launches from about 7.3-7.5 ms to 10.2 ms. One spinning process does not, one
memory-heavy process lifts them partway, and so does multithreaded host work
by the launching process itself, as in the sampler (ten torch threads). Across
the builds in the tables above, slow over fast is 1.30-1.37 on 8 of 9 builds
and 1.21 for `pp-k1024`. The near-constant ratio is what a lower NPU clock
would produce, but no clock was read: attributing it to clock or power
management is a hypothesis.

The sampler most likely mixes both states. The per-call AIR runner times in
the A/B below (pinned 9.271 ms self, 5.891 ms cross) lie between the
fast-state and slow-state expectations (device time plus 0.78 ms of host
staging for self and 0.54 ms for cross: 8.25-11.02 ms and 5.07-6.76 ms). The
state during the sampler was not measured, so the tables above do not say
which state a real run is in.

### NPU power-mode probe

Because the slow state resembles power management, the NPU power mode was
temporarily changed with `xrt-smi configure --pmode`. This was an explicitly
approved system change; the original `Default` mode was restored and
re-measured. The production ELFs were timed in five alternating 40-launch
phases, `none` and `other_sum` (the CPU sums an unrelated 4 MiB BF16 tensor
after every launch). Values are the median of the last 20 launches of each
phase:

| Mode | Self `none` (3 phases) | Self `other_sum` (2 phases) | Cross `none` (3 phases) | Cross `other_sum` (2 phases) |
|---|---|---|---|---|
| Default | 7.683, 7.282, 7.599 ms | 10.071, 10.118 ms | 6.032, 6.115, 5.759 ms | 6.040, 6.178 ms |
| Performance | 7.823, 7.422, 7.726 ms | 10.226, 10.168 ms | 6.059, 5.881, 5.948 ms | 6.146, 6.163 ms |
| Turbo | 7.484, 8.800, 8.337 ms | 9.910, 9.907 ms | 5.825, 5.744, 5.706 ms | 5.890, 5.896 ms |
| Default again (after restore) | 7.823, 7.439, 7.682 ms | 10.110, 10.097 ms | 6.081, 5.813, 5.860 ms | 6.136, 6.112 ms |

No mode removes the slow state: on self-attention `other_sum` stays at
9.9-10.2 ms in every mode against 7.3-8.8 ms for `none`. Turbo has the lowest
`other_sum` values (self 9.910 and 9.907 ms against 10.071 and 10.118 ms for
Default), but its self `none` phases were not lower (7.484, 8.800 and
8.337 ms against 7.683, 7.282 and 7.599 ms). On cross-attention even the
`none` phases measured 5.7-6.1 ms in this probe, so it cannot show a mode
effect there. The probe is a negative result for the power mode as a lever, and
the cause of the slow state remains unidentified.

### 16-core hangs and the compiler cause

Six 16-core builds compile but hang on the device: `nq8-k1024`, `nq8-dma-k1024`,
`nq8-comp-k1024`, `nq8h1-k1024`, `nq8h1-comp-k1024` and `nq8h1-os2-k1024`. Each
returns `ERT_CMD_STATE_TIMEOUT` with every `fatal_error` field zero (a plain
bench returns after about 11 s, and the NPU recovers). The DMA-only and
compute-only builds hang as well, so neither the kernel nor the K/V stream
causes it. After reproducing hangs again, 20 launches of
`nq8-pp-colsplit-k1024` gave a median of 4.211 ms (earlier 4.220 ms) and the
same output hash, so the device was healthy.

The placed IR differs between hanging and working builds in the shim-side
output transfers:

| Build | Result | Output gets | Transfer size | Distinct head offsets | Distinct row offsets |
|---|---|---:|---|---:|---:|
| `nq8-k1024` | hangs | 16 | [1,256,128] | 9 | 1 |
| `nq8h1-k1024` | hangs | 8 | [1,256,128] | 8 | 1 |
| `nq8h1-ns-os2` | works | 2 | [1,128,128] | 1 | 2 |
| `nq8-ns-os2` | works | 4 | [1,128,128] | 2 | 2 |
| `nq8-pp-colsplit` | works | 4 | [1,128,128] | 2 | 2 |

**Observation.** In the hanging builds each shim-side output get requests
[1,256,128] at a different offset per column in the head dimension and a single
row offset. In the working builds it requests [1,128,128] with the head fixed
per group and varying row offsets.

**Inference (not traced on the device).** Pass `air-split-l2-memref` (`aircc`
pass 024) applies its split offset to the head dimension instead of the row
dimension and does not shrink the transfer, so the shim waits for data that is
never sent.

**Workaround.** Allocate every L2 buffer with `air.alloc(split=False)` and
split the Q and output buffers explicitly per herd column (`--no-split
--q-split 2 --out-split 2 --split-axis column`). An explicit split without
`no_split` is split again by the compiler and still hangs
(`nq8h1-os2-k1024`). No upstream fix was tested.

Three further builds fail in `air-to-aie`; regenerating them reproduced the
original logs and MLIR:

| Build | Configuration | Error |
|---|---|---|
| `pp4-k1024` | 4 parallel heads, separate K/V buffers, direct Q (12 logical shim tiles) | `no ShimNOCTile has sufficient DMA capacity for 1 input/0 output channels` |
| `nq8-pp-qs2-os2-k1024` | 16 cores, Q and output split by row pair (10 logical shim tiles) | the same message |
| `nq8-pp-k1024` | 16 cores, separate K/V buffers, direct Q, no explicit splits | `'air.channel' op tile (?, ?) MM2S channel 0 streams to different destinations for two circuit-switched flows, so each would receive the other's data` |

The first two exceed the shim-tile budget (8 physical shim tiles, no merging of
logical tiles). The cause of the third was not investigated.

### Matched in-process sampler A/B

The harness `int8_e2e_air.py` switches the AIR attention backend inside one
process, so the three modes share resident INT8 weights and differ only in the
two AIR attention ELFs (self and cross): `int8-attn-l1k64` is the pinned
production pair, `-pp` the separate K/V buffer pair at four query cores, and
`-nq8pp` the 16-core pair. Conditions are Turbo V1.1, 512x512, four
Euler/simple steps, CFG 1, seed `700755787614899`, the cherry-blossom prompt,
ten threads, host AdaLN, and the INT8 projections and MLPs with the retuned
schedules. After three verified warmups per mode, eight timed samples per mode
rotate their order (A = pinned, B = `pp`, C = `nq8pp`: ABC, ACB, CAB, CBA, BCA,
BAC, ABC, ACB). Loading, text encoding, VAE and saving are excluded.

| Per four-step sampler | Pinned | `pp` | `nq8pp` |
|---|---:|---:|---:|
| Median | 7.0856 s | 6.6281 s | **6.0557 s** |
| Difference of medians against pinned | - | -457.5 ms (-6.46%) | **-1030.0 ms (-14.54%)** |
| Mean | 7.0264 s | 6.6621 s | 6.0310 s |
| Min-max | 6.740-7.162 s | 6.356-7.046 s | 5.673-6.284 s |
| Individual times, seconds | 7.143, 6.740, 6.840, 7.009, 7.162, 7.030, 7.141, 7.146 | 6.606, 6.356, 6.643, 6.613, 6.549, 6.699, 6.784, 7.046 | 5.862, 5.673, 5.913, 6.057, 6.054, 6.216, 6.284, 6.189 |
| Dispatches / model forwards | 896 / 4 | 896 / 4 | 896 / 4 |

| Paired comparison (same iteration) | Median delta | Mean delta | Faster pairs |
|---|---:|---:|---:|
| `pp` - pinned | -370.2 ms (-5.23%) | -364.3 ms | 8 / 8 |
| `nq8pp` - pinned | **-954.2 ms (-13.47%)** | -995.4 ms | 8 / 8 |
| `nq8pp` - `pp` | -619.4 ms (-9.34%) | -631.1 ms | 8 / 8 |

The percentages are relative to the median of the first mode in each pair.
Per-pair deltas in ms: `pp` - pinned -537, -384, -197, -395, -613, -332, -356
and -100; `nq8pp` - pinned -1281, -1067, -928, -951, -1108, -815, -857 and
-957; `nq8pp` - `pp` -744, -683, -730, -556, -495, -483, -501 and -857.

The difference of medians (-14.54%) and the median of paired deltas (-13.47%)
are different statistics; the paired one is the more conservative. The saving
is larger in the first two iterations (-1281 and -1067 ms) than in the last
three (-815, -857 and -957 ms); no cause was investigated. Absolute medians
drift between sessions: the pinned mode measured 6.994 s in the retune A/B
above, 7.189 s in the earlier two-mode A/B and 7.086 s here, so modes are
compared only inside one A/B. There are eight runs per mode and no statistical
test.

The earlier two-mode A/B (`pp` against pinned; two warmups, eight runs) gave
7.189 s against 6.720 s (-6.51%) with paired deltas of -575, -456, -437, -599,
-300, -600, -369 and -555 ms (median -505.5 ms, 8 / 8 faster). It ran with a
previous version of the harness, before the `nq8pp` mode was added, so the
harness hash recorded in that report no longer matches the file; its other
pinned hashes match.

Median profile timers per sampler (ms; 112 self and 112 cross calls):

| Timer | Pinned | `pp` | `nq8pp` |
|---|---:|---:|---:|
| AIR runner, self-attention (1024 keys) | 1038.4 | 784.0 | 521.0 |
| AIR runner, cross-attention (512 keys) | 659.7 | 540.4 | 384.3 |
| `attn1.air_attention` stage (self) | 1415.5 | 1153.4 | 882.4 |
| `attn2.air_attention` stage (cross) | 943.3 | 825.8 | 653.8 |
| Wrapper residual, self (stage - runner) | 366.5 | 362.8 | 354.3 |
| Wrapper residual, cross (stage - runner) | 280.6 | 281.1 | 264.5 |
| AIR attention stages as a share of the sampler median | 33.3% | 29.9% | 25.4% |

Per call, the runner takes 9.271 / 7.000 / 4.652 ms for self-attention and
5.891 / 4.825 / 3.431 ms for cross-attention (pinned / `pp` / `nq8pp`); the
wrapper residual takes 3.272 / 3.239 / 3.164 ms and 2.505 / 2.510 / 2.362 ms.
The two AIR stage timers fall by 822.6 ms (2358.8 to 1536.2 ms) of the
1030.0 ms difference. The rest is spread over other timers, the largest being
`block_overhead` (325.2 to 223.2 ms), and was not attributed. These are medians
of components, so they are not additive.

**Unexplained wrapper residual.** The residual is the stage timer minus the
runner timer, that is the host work in `AIRAttention.run` around
`MultiLaunchRunner.run`: the shape checks, a finite check of each of the three
inputs, the contiguous copies and array views, the output allocation, the
output clone and a finite check of the output. It does not depend on the
schedule (0.65, 0.64 and 0.62 s per sampler), so it grows from 9.1% to 10.2% of
the sampler as the kernel gets faster. It is about 2.3-2.8 times the
non-runner overhead of a standalone wrapper bench with the `pp` artifacts
(median of 60 runs, ten threads, each step timed separately):

| Standalone wrapper bench | Self | Cross |
|---|---:|---:|
| Full wrapper call | 9.232 ms | 6.363 ms |
| Inner runner | 8.065 ms | 5.316 ms |
| Inner runner minus buffer copy and syncs | 7.286 ms | 4.776 ms |
| Non-runner overhead (full - inner) | 1.167 ms | 1.047 ms |
| Finite check, query / key (value not timed) | 0.408 / 0.171 ms | 0.381 / 0.161 ms |
| Finite check, output | 0.122 ms | 0.125 ms |
| Array preparation | 0.075 ms | 0.073 ms |
| Output clone | 0.192 ms | 0.167 ms |

The step medians do not add up exactly to the overhead. Why the real sampler
spends more per call than the standalone bench is not explained; the bench
feeds contiguous random inputs and does not run alongside the rest of the
sampler.

### Output identity

The latent of every mode is bitwise identical to the pinned mode's, and so is
the decoded PNG
(`df4043656c71999b38324b5b048a6b337121ca9fa43981a8193351a61381a7cf`, the same
hash as in the retune section above). Every timed sample reproduces its own
warmup latent. All three modes passed the INT32 projection and fused host
boundary checks during their warmups (51 check categories, 17 per mode, each
covering all 112 calls). Those counters cover the INT8 projection and boundary
kernels, not the AIR attention itself; its outputs enter the latent comparison
above and the standalone checks below.

- **Standalone benches.** Every working build reproduces the production ELF
  output bit for bit on the bench input (seed 7, scale 1.0), except
  `base-k512`, whose ELF is byte-identical to the production cross ELF.
- **Six-condition sweep.** `nq8-pp-colsplit` was compared with the production
  ELFs on three inputs per kernel (seed/scale 11/1.0, 12/6.0 and 13/0.05; 1024-
  and 512-key kernels), three launches each. Every output is bitwise equal to
  the production output on the same input (0 mismatched elements), and the
  evidence generator also requires each launch to be finite and equal to its
  repeats. Output hash prefixes: self `cb87e9fa7627`, `746d700166e8` and
  `11eed08e7fe5`; cross `5bf23824915f`, `5ac7a5b53676` and `e471395f50bf`.
- **Rebuild check.** The six working builds (`base`, `pp` and `nq8-pp-colsplit`,
  1024 and 512 keys) were compiled again under other names. All six ELFs are
  byte-identical to the originals, and the two `base` ELFs equal the production
  ELFs. The module text is identical after normalizing the absolute kernel-object
  path (`link_with`), which is the only reason the raw module hashes differ.

Against the earlier INT8 MLP + BF16 attention-projection baseline latent, the
NRMSE is 0.3624 (36.24%; max abs 3.853, MAE 0.2914) in all three modes. It
equals the full-projection figure recorded for this prompt and seed in "Output
changes and limits" above, so it reflects the INT8 projections and not the
attention schedule. The schedules change data movement and core count, not
arithmetic. This experiment makes **no new quality claim**, and the INT8/AIR
approximation limits above still apply.

**VAE and end-to-end (estimate).** A standalone VAE decode (`baseline` variant
of the VAE bench, ten torch threads; the bench file does not record the
precision) of a latent with the same 1x16x1x64x64 shape as the A/B outputs
(512x512 image) took 3.085 s for the first decode and 4.280, 3.774, 3.921,
3.520 and 3.877 s for five warm decodes (median 3.877 s). Adding the first
decode and the warm median to the sampler medians gives **estimates** of
10.17-10.96 s for the pinned mode and 9.14-9.93 s for `nq8pp`. These sums exclude
model loading, text encoding and image saving, and no ComfyUI end-to-end run
was timed with these artifacts. The single in-harness decode of this A/B
(5.743 s; 4.487 s in the earlier two-mode A/B) is noisy and is not used.

### Session-patched node

The harness imports session-patched copies of `air_attention.py`, `chain.py`
and `block.py` from the deployed node. Against the deployed node the diffs are
+15/-4, +6/-0 and +23/-1 lines; they carry the host AdaLN and lightweight
finite-check changes documented in "Host AdaLN and lightweight AIR finite
checks" above. The only change made for this experiment is in
`air_attention.py`: `AttentionShape` accepts `query_cores` of 4 or 8, where the
deployed check is `query_cores != 4`. The repository HEAD differs from the
deployed node in other respects (for example it has no
`ANIMA_XDNA_GEMM_LAYOUT_DIR` handling in `chain.py`), so its diff counts (+2/-3,
+7/-1 and +39/-19) include unrelated differences. Both diffs are in the
implementation archive. The repository sources and the production install are
unchanged.

### Limits

- Outputs equal the production ELF bit for bit on the tested inputs and across
  the three sampler modes. This is not a claim about image quality against the
  BF16 model, and the INT8 baseline already differs from it.
- Absolute sampler medians drift between sessions (the pinned mode measured
  6.994, 7.189 and 7.086 s in different runs), so modes are compared only inside
  one A/B with rotated or alternating run order and paired deltas.
- There are eight runs per mode, with eight of eight negative paired deltas; no
  statistical test was run.
- Sampler medians exclude the VAE, loading, text encoding and saving. Every
  VAE-inclusive figure is an estimate from separate measurements, not a timed
  end-to-end run.
- The slow device state is measured, but its attribution to clock or power
  management is a hypothesis, not a clock reading, and the state during the
  sampler was not measured.
- The `air-split-l2-memref` cause is read from the compiler output and the
  working workaround. It was not traced on the device, and no upstream fix was
  tested.
- The `nq8pp` artifacts need the `AttentionShape.query_cores` change, which
  exists only in the session-patched node copy.
- The earlier two-mode `pp` A/B ran with a previous version of
  `int8_e2e_air.py`; its recorded harness hash no longer matches the file.

### Remaining levers

All figures here are unmeasured estimates, not results.

- **Wrapper trimming (host work only; the device arithmetic is untouched).**
  The wrapper residual is 0.62 s per sampler in the `nq8pp` mode (354.3 +
  264.5 ms, 10.2% of the sampler). Instrument the real sampler first to explain
  the 2.3-2.8 times gap to the standalone bench, then trim the steps listed
  above; the query finite check is the largest single standalone step.
- **Cross-attention K/V reuse across the four steps.** The cross K/V
  projections (512x2048x1024 each) are a third of the cross QKV chain's
  multiply-accumulates by shape arithmetic (K and V: 2 x 1.07 G; Q: 4.29 G).
  With CFG 1 the sampler makes one forward pass per step, so the text context
  is the same in all four steps. The retuned chain timer is about 0.40 s per
  sampler, so reusing K/V in three of four steps could save up to roughly
  0.1 s if the chain time scales with the multiply-accumulates. It needs a
  Q-only chain artifact and a guard that compares the context before reuse.
- **Host load and the slow state.** A thread-count sweep inside the harness
  needs no system change and would show whether the sampler's own ten torch
  threads push the NPU into the slow state. CPU affinity or power-plan changes
  would need explicit approval and a restore plan.
- **A measured VAE-inclusive ComfyUI run** with the `nq8pp` artifacts.
- **Productionizing `nq8pp`.** It needs the `query_cores` change in the
  repository and the node, and the two variant ELFs with their manifests (self
  and cross) in the production artifact directory. This needs explicit approval
  and a rollback copy.
- **Further core scale-out is blocked.** The 16-core kernel already uses all
  eight shim tiles, and the two designs that asked for more shim capacity
  failed placement.

### Reproduction

From the session `files\air` directory (variant builds and device benches) and
`files\int8` directory (sampler harness and summary). Variant builds use the
compiler environment of the earlier AIR work (`$compilerPython`); benches and
the harness use the production Python venv (`$python`). `$airUpstream` holds the
pinned upstream attention sources (`air_variant.py` checks the `attn_npu2.cc`
and `zero.cc` digests), `$pinnedAir` the production AIR attention artifacts
(`self\` and `cross\`, each with `aie.elf` and `manifest.json`), `$gemmLayoutDir`
the precompiled `wide32` GEMM library directory used by the earlier INT8 runs,
`$files` the session `files` directory, `$repo` this repository and
`$deployedNode` the deployed `anima_xdna_poc` directory:

```powershell
$env:XRT_DEV_DIR = "<XRT_SDK_DIR>"
$env:TRITON_CACHE_DIR = "$files\air\triton-cache"
Set-Location "$files\air"
$nq8 = @('--nq', '8', '--parallel-heads', '2', '--q-mode', 'direct', '--kv-buffers', '2',
  '--q-split', '2', '--out-split', '2', '--no-split', '--split-axis', 'column')
foreach ($keys in 1024, 512) {
  & $compilerPython air_variant.py --keys $keys --source-dir $airUpstream `
    --work-dir "build\base-k$keys"
  & $compilerPython air_variant.py --keys $keys --kv-buffers 2 --q-mode direct `
    --source-dir $airUpstream --work-dir "build\pp-k$keys"
  & $compilerPython air_variant.py --keys $keys @nq8 --source-dir $airUpstream `
    --work-dir "build\nq8-pp-colsplit-k$keys"
}
& $python air_bench.py --artifact "$pinnedAir\self" --save-output out\self-pinned.npy `
  --out bench\pinned-self.json
& $python air_bench.py --artifact build\nq8-pp-colsplit-k1024 --runs 20 `
  --reference-output out\self-pinned.npy --out bench\var-nq8-pp-colsplit-k1024.json
& $python air_state3.py --artifact build\nq8-pp-colsplit-k1024 --launches 100 `
  --conds "none,spin:4,none,spin:4" --out bench\state3-nq8-pp-colsplit-k1024.json
& $python make_air_dir.py --self-build build\pp-k1024 --cross-build build\pp-k512 `
  --out pp-dir
& $python make_air_dir.py --self-build build\nq8-pp-colsplit-k1024 `
  --cross-build build\nq8-pp-colsplit-k512 --out nq8-dir

Set-Location "$files\int8"
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'air'
$env:ANIMA_XDNA_ADALN_DEVICE = 'host'
$env:ANIMA_XDNA_GEMM_LAYOUT_DIR = $gemmLayoutDir
$env:ANIMA_XDNA_AIR_ATTENTION_DIR = $pinnedAir
& $python int8_e2e_air.py --out int8-nq8-ab --runs 8 `
  --modes int8-attn-l1k64 int8-attn-l1k64-pp int8-attn-l1k64-nq8pp `
  --air-pp-dir "$files\air\pp-dir" --air-nq8-dir "$files\air\nq8-dir" --verify-attention
& $python air_scaleout_summary.py `
  --out "$repo\docs\evidence\air-attention-schedule-scaleout.json" `
  --repo $repo --deployed-node $deployedNode
```

The other variants in the ablation use the same command shapes with their own
options, and the state bench ran the same phases for every build (see
`air_variant.py --help`). Helper scripts in `files\air`:

- `equiv_sweep.ps1 -Variant nq8-pp-colsplit -Tag <tag>` runs the six-condition
  sweep against the production artifacts (three launches per input).
- `rebuild_check.ps1` rebuilds the six working variants under `repro-` names
  and compares ELF and module digests (about three minutes).
- `regen_failed_builds.ps1` re-runs the three builds that fail in `air-to-aie`
  and `regen_hang_logs.ps1` re-runs four of the six hanging builds (the other
  two keep their original logs). The second script deliberately provokes four
  device timeouts; the health check described above followed it.
- `pmode_probe.ps1` changes the NPU power mode with `xrt-smi configure --pmode`,
  so it needs explicit approval. It restores the original mode in a `finally`
  block, and its phases use `air_state2.py`.

The default harness reference is the earlier INT8 baseline latent. The summary
script re-verifies the source, ELF, latent and PNG hashes, the bench
equalities, the compile-failure and hang logs, the rebuild check, the sweep
and both A/B reports before writing the evidence file.
`int8-nq8-ab\implementation.zip` (250 members, SHA-256
`8b15a442fd0f2bf93c90fa804a85b9495ce07853546f49c06d973fa5401f7679`, stored in
the evidence file as `implementation_archive_sha256`) pins the builder, the
bench, state, probe and helper scripts with their results, the built variants
with compile and hang logs, the assembled `pp-dir` and `nq8-dir`, the sampler
harnesses and both A/B reports, the standalone VAE bench, the evidence generator
and the patched node files with their diffs. The archive is not committed.

## VAE decode: BF16, channels_last and an upsample stride fix (2026-11-06)

After the AIR scale-out the warmed sampler takes about 6.1 s, and the default
FP32 VAE decode of its 512x512 latent adds about 2.8 s on the CPU. This
experiment checks three things: whether the decode can use the AVX-512 BF16
fast paths, whether BF16 adds data-type conversion work, and how much it
changes the output. Every run builds its own `comfy.sd.VAE` instance in a
session process. ComfyUI, its launch flags, the node, the model files and the
production defaults are unchanged, and **nothing in this section is
deployed**.

The compact machine-readable results are in
[`evidence/vae-bf16-channels-last.json`](evidence/vae-bf16-channels-last.json).
Scripts, oneDNN and profiler logs, PNGs and the full reports remain in the
persistent session's `files\vae` and `files\int8` (`int8-vae-e2e`)
directories.

**Result.** The A/B ran in the INT8 sampler harness: the `nq8pp` mode, eight
timed runs, both VAEs decoding the same sampled latent in rotated order.

- The median of sampler plus VAE decode falls from 8.832 s with the FP32 VAE to
  **7.322 s** with BF16+clfix: a median paired delta of -1.541 s (8 of 8 runs
  faster) and -17.1% on the medians.
- The decode alone falls from 2.762 s to 1.219 s (-55.9%).
- This is the first **measured** VAE-inclusive figure for these artifacts. It
  still excludes model loading, text encoding and image saving.
- BF16 is not bitwise equal to the FP32 VAE. On this image the PSNR is 49.0 dB,
  23% of pixels differ, and the largest difference is 40 levels.

### Variants

| Variant | Change |
|---|---|
| `fp32` | `comfy.sd.VAE(dtype=float32)`, the ComfyUI default on this CPU |
| `bf16` | `comfy.sd.VAE(dtype=bfloat16)`, what `--bf16-vae` selects |
| `fp32-cl`, `bf16-cl` | adds `channels_last(_3d)` Conv3d/Conv2d weights and a `channels_last_3d` decoder input |
| `fp32-clfix`, `bf16-clfix` | adds an `nn.Upsample` forward wrapper that restrides a `channels_last` N=1 input to `(c*h*w, 1, w*c, c)` with `as_strided`: zero copy, same values |

### Code path

These findings come from reading ComfyUI 0.38.0 (`170594057a22`); it was not
modified.

- **Causal convolutions.** A single-frame latent is decoded without
  `feat_cache`, so every `CausalConv3d` takes the `causal_zero` path in
  `comfy/ops.py`. The weight is sliced to the input depth (kd=1), and
  `conv3d` runs on a one-frame input.
- **Upsample layout.** `Resample` rearranges `b c t h w -> (b t) c h w` for
  `nn.Upsample(nearest-exact)` and `Conv2d`. With T=1 and a
  `channels_last_3d` tensor, the size-1 batch dimension keeps the channel
  stride. `suggest_memory_format()` therefore reports a contiguous tensor, and
  the upsample allocates an NCHW output (see the stride table below).
- **RMS norm.** `RMS_norm` is `F.normalize(x, dim=1) * scale * gamma`. Its
  channel reduction (`linalg_vector_norm`) is strided in NCDHW and contiguous
  in `channels_last`.

### oneDNN execution trace (one decode per variant)

The trace comes from `torch.backends.mkldnn.verbose` around one warm decode,
with oneDNN v3.12.0, ISA "Intel AVX-512 with Intel DL Boost and bfloat16
support" and ten OpenMP threads. Times are diagnostic per-primitive exec
times, not benchmarks.

| Variant | Convolution implementations (calls) | Conv ms | Reorders (calls / ms) | Data-type-changing reorders | oneDNN total ms |
|---|---|---:|---:|---:|---:|
| `fp32` | `jit:avx512_core` (32), `jit_1x1:avx512_core` (3) | 2102.6 | 105 / 556.0 | 0 | 2658.5 |
| `fp32-cl` | `brg_conv_fwd:avx512_core` (32), `jit_1x1:avx512_core` (3) | 1685.6 | 41 / 17.5 | 0 | 1703.0 |
| `bf16` | `jit_bf16:avx512_core_bf16` (33), `jit_bf16_1x1:avx512_core_bf16` (4) | 864.9 | 111 / 123.7 | 0 | 1012.2 |
| `bf16-cl` | `brg_conv_fwd:avx512_core_bf16` (33), 1x1 BF16 (4) | 884.9 | 43 / 9.0 | 0 | 920.1 |

- **BF16 path.** With `--bf16-vae` semantics the VAE convolutions run the
  native AVX-512 BF16 kernels. The mid-block attention runs
  `brg_matmul:avx512_core_bf16` (2 calls, 23.7 ms). The FP32 trace has no
  oneDNN matmul records.
- **Conversions.** All BF16 primitives are bf16 to bf16, and no reorder in any
  trace changes the data type. BF16 adds **no conversion work** inside oneDNN.
  In the profiler, `aten::_to_copy` is about 1 ms per decode in every
  variant.
- **Layout reorders.** The overhead is layout reorders. The default NCDHW
  activations are reordered into and out of the blocked `nChw16c` layout
  around every convolution: 556 ms in FP32 and 124 ms in BF16.
  `channels_last` removes them (17.5 ms and 9.0 ms), and it also lets FP32 use
  the faster `brg_conv_fwd` kernels.
- **FP32 call counts.** In FP32, two small convolutions take PyTorch's
  `slow_conv3d` path (2.6 ms) instead of oneDNN, so the convolution counts
  differ.

### Profiler (one warm decode, self CPU ms)

| Operator | `fp32` | `bf16` | `bf16-cl` | `bf16-clfix` |
|---|---:|---:|---:|---:|
| Profiled decode | 3086.7 | 1778.3 | 1524.0 | 1378.7 |
| `mkldnn_convolution` | 2251.3 | 1209.1 | 976.8 | 1056.8 |
| `linalg_vector_norm` (RMS norm) | 262.2 | 259.5 | 14.4 | 13.2 |
| `copy_` | 13.7 | 8.6 | 184.9 | 8.6 |
| `_upsample_nearest_exact2d` | 21.6 | 33.7 | 66.0 | 6.5 |
| `mul` | 132.2 | 61.8 | 62.7 | 63.5 |
| `add` | 105.6 | 53.4 | 63.1 | 64.3 |
| `silu` | 59.5 | 51.6 | 53.2 | 52.4 |
| `_to_copy` | 0.9 | 0.7 | 0.8 | 1.2 |

Profiled times include profiler overhead.

- `channels_last` turns the strided RMS-norm reduction into a contiguous one
  (260 ms to 14 ms).
- It also exposes the upsample problem: `copy_` jumps to 185 ms.

### Upsample stride fix

Input and output strides of the three decoder upsamples, as logged by
`vae_probe.py --mode strides`:

| Upsample | Variant | Input stride | Output stride | Output `channels_last` |
|---|---|---|---|---|
| 64 -> 128 (384 ch) | `bf16-cl` | (384, 1, 24576, 384) | (6291456, 16384, 128, 1) | no |
| 64 -> 128 (384 ch) | `bf16-clfix` | (1572864, 1, 24576, 384) | (6291456, 1, 49152, 384) | yes |
| 128 -> 256 (384 ch) | `bf16-cl` | (384, 1, 49152, 384) | (25165824, 65536, 256, 1) | no |
| 128 -> 256 (384 ch) | `bf16-clfix` | (6291456, 1, 49152, 384) | (25165824, 1, 98304, 384) | yes |
| 256 -> 512 (192 ch) | `bf16-cl` | (192, 1, 49152, 192) | (50331648, 262144, 512, 1) | no |
| 256 -> 512 (192 ch) | `bf16-clfix` | (12582912, 1, 49152, 192) | (50331648, 1, 98304, 192) | yes |

- **The cause.** The batch stride of 384 or 192 on a size-1 dimension is
  harmless for addressing, but it makes the layout heuristic choose NCHW. The
  following `Conv2d` then receives NCHW and returns `channels_last`, so copies
  run in both directions.
- **The fix.** Restriding only the size-1 dimension addresses the same
  elements, so values are unchanged. The upsample then keeps `channels_last`:
  `copy_` falls from 184.9 ms to 8.6 ms, and the upsample, including its
  internal copies, from 198.7 ms to 6.5 ms.
- **Limit.** The wrapper assumes N=1 after the rearrange.

### Standalone in-process A/B

This A/B decodes the `nq8pp` latent with all four VAEs resident in one
process: ten threads, two warm decodes each, then eight rounds in rotated
order.

| Variant | Median ms | Min ms | Median paired delta vs `fp32` | Ratio of medians |
|---|---:|---:|---:|---:|
| `fp32` | 2937.2 | 2851.3 | - | - |
| `fp32-clfix` | 2478.1 | 2396.8 | -472.3 ms | 0.844 |
| `bf16` | 1933.8 | 1793.5 | -1045.1 ms | 0.658 |
| `bf16-clfix` | **1622.3** | 1543.4 | **-1363.3 ms** | **0.552** |

Every variant produced one pixel hash across the eight rounds.

### Output difference against the FP32 VAE

The comparison uses three INT8 latents: the `nq8pp` sampler output, and the
portrait and landscape latents of the earlier attention-quality runs. Pixels
are converted to uint8 with round-to-nearest.

| Latent | Variant | MAE (/255) | Max | PSNR dB | Pixels >= 1 level | > 2 | > 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| `nq8pp` | `bf16` | 0.303 | 41 | 48.98 | 23.12% | 1.31% | 0.17% |
| `nq8pp` | `bf16-clfix` | 0.300 | 40 | 49.03 | 22.97% | 1.28% | 0.17% |
| portrait | `bf16` | 0.309 | 50 | 49.13 | 23.60% | 1.42% | 0.14% |
| portrait | `bf16-clfix` | 0.308 | 41 | 49.15 | 23.49% | 1.43% | 0.15% |
| landscape | `bf16` | 0.362 | 39 | 46.76 | 22.64% | 2.60% | 0.36% |
| landscape | `bf16-clfix` | 0.358 | 58 | 46.90 | 22.50% | 2.60% | 0.34% |

- **FP32 baselines.** A repeated FP32 decode is bitwise identical. A 20-thread
  FP32 decode differs from the 10-thread one by at most one level in
  0.001-0.002% of pixels.
- **`fp32-clfix`** is in the same range: at most one level, in 0.005-0.007% of
  pixels.
- **BF16** changes the output well beyond thread-order noise.
- **The ?8 difference images.** The differences concentrate in high-frequency
  detail (foliage and buildings in the landscape). This is a visual
  observation, not a metric. No perceptual or quality-equivalence claim is
  made.

### End-to-end in the sampler harness

`int8_e2e_vae.py` is `int8_e2e_air.py` with in-loop VAE decodes. Each timed
`nq8pp` sample (one warmup, eight runs) is decoded once by the FP32 VAE
and once by the BF16+clfix VAE, in rotated order, after two warm decodes per
VAE. Pixels are converted by truncation, as in ComfyUI's `SaveImage`.

| | FP32 VAE | BF16+clfix VAE |
|---|---:|---:|
| Sampler median (shared) | 6.116 s | 6.116 s |
| VAE decode median (min-max) | 2.762 s (2.676-2.862) | **1.219 s** (1.194-1.240) |
| Sampler + VAE median | 8.832 s | **7.322 s** |
| Median paired delta (range) | - | **-1.541 s** (-1.625 to -1.458), 8 of 8 negative |
| Image vs FP32 VAE | - | MAE 0.302, max 40, PSNR 49.03 dB, 23.06% of pixels differ |

**Integrity checks.**

- Every sampler made 896 NPU dispatches.
- Every timed sample was bitwise equal to its warmup.
- The latent is bitwise equal to the `int8-nq8-ab` latent of the AIR
  scale-out above.
- The FP32 PNG is byte-identical to that A/B's image.
- Each VAE produced a single pixel hash across the eight runs.

**Comparison with earlier figures.**

- The sampler median (6.116 s) comes from a different process than the 6.056 s
  of the AIR A/B, and the two are not compared.
- The measured 8.83 s with the FP32 VAE replaces the earlier **estimate** of
  9.14-9.93 s, which was built from separate standalone decodes.

### Reproduction

From the session `files\vae` and `files\int8` directories. The placeholders
are as in the AIR scale-out reproduction above. In addition:

- `$comfyRoot` is the ComfyUI checkout.
- `$vaeFile` is `qwen_image_vae.safetensors`.
- The ComfyUI root and the extra model-path file are set at the top of
  `vae_probe.py`.

```powershell
Set-Location "$files\vae"
foreach ($variant in 'fp32', 'bf16', 'fp32-cl', 'bf16-cl') {
  cmd /c "`"$python`" vae_probe.py --mode onednn --variant $variant > onednn-$variant.log 2>&1"
}
& $python parse_onednn.py onednn-fp32.log onednn-bf16.log onednn-bf16-cl.log onednn-fp32-cl.log
foreach ($variant in 'fp32', 'bf16', 'bf16-cl', 'bf16-clfix') {
  cmd /c "`"$python`" vae_probe.py --mode profile --variant $variant --out profile-$variant.json > profile-$variant.log 2>&1"
}
foreach ($variant in 'bf16-cl', 'bf16-clfix') {
  cmd /c "`"$python`" vae_probe.py --mode strides --variant $variant > strides-$variant.log 2>&1"
}
& $python vae_probe.py --mode ab --variants fp32,fp32-clfix,bf16,bf16-clfix --out ab-t10.json
& $python vae_probe.py --mode quality --variants fp32,fp32-clfix,bf16,bf16-clfix `
  --latent "$files\int8\int8-nq8-ab\latent_int8-attn-l1k64-nq8pp.pt" `
  --latent "$files\int8\int8-attention-quality-portrait\latent_int8-attn.pt" `
  --latent "$files\int8\int8-attention-quality-landscape\latent_int8-attn.pt" `
  --out quality\quality.json

Set-Location "$files\int8"
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'air'
$env:ANIMA_XDNA_ADALN_DEVICE = 'host'
$env:ANIMA_XDNA_GEMM_LAYOUT_DIR = $gemmLayoutDir
$env:ANIMA_XDNA_AIR_ATTENTION_DIR = $pinnedAir
& $python int8_e2e_vae.py --out int8-vae-e2e --runs 8 --modes int8-attn-l1k64-nq8pp `
  --air-nq8-dir "$files\air\nq8-dir" --verify-attention
& $python "$files\vae\vae_summary.py" --out "$repo\docs\evidence\vae-bf16-channels-last.json" `
  --repo $repo --comfy $comfyRoot --vae-file $vaeFile
```

**What the summary script checks.** It re-verifies the following before
writing the evidence file:

- the recorded harness hash;
- the eight runs (896 dispatches, bitwise warmup repeats);
- one pixel hash per VAE;
- the latent and FP32 PNG against `int8-nq8-ab`;
- the stride logs;
- the absence of data-type-changing reorders.

It also writes `files\vae\implementation.zip` with fixed member timestamps:
49 members, SHA-256
`6516996eb0da340fb6c12b6fa1139c772f3cde445198baa34a1bff5ab53d0c73`, stored
in the evidence file. The archive holds the probe, parser, summary and
harness scripts, every log, report and PNG of this section, and the
end-to-end latent. It is not committed.

The `vae_probe.py` docstring was extended (with the `strides` mode and the
`-clfix` variants) after the oneDNN, profile, A/B and quality runs. The code
is unchanged, so the recorded source hash is that of the documented file.

### Limits

- **Scope.** One machine, one 512x512 single-frame latent shape, ten torch
  threads. Other resolutions, thread counts and video latents were not
  measured.
- **Timing scope.** The end-to-end figures cover the warmed sampler and the
  VAE decode in one process. Loading, text encoding and saving are excluded.
- **Statistics.** There are eight runs per variant, all with negative paired
  deltas; no statistical test was run.
- **Absolute decode times.** These depend on the process and on how many VAEs
  are resident. For `bf16-clfix`:
  - 1.22 s median in the harness, with two VAEs resident;
  - 1.62 s in the standalone A/B, with four resident;
  - 1.30-1.41 s for standalone warm decodes.

  Compare variants only inside one run.
- **Output difference.** BF16 changes the output (PSNR 46.8-49.2 dB on three
  latents). `fp32-clfix` keeps FP32 precision and gives a smaller speedup
  (-472 ms in the standalone A/B); it was not timed end to end.
- **Production adoption.** It would need the `--bf16-vae` launch flag, which
  is a production change needing approval. It would also need a node-side
  patch that applies the `channels_last` weights, the decoder-input layout and
  the upsample restride when the VAE loads. Neither exists in the repository or
  the install.

## Anima 1024x1024 by tiling XDNA dispatches (2026-11-16)

This change makes the standard BF16 path generate 1024×1024 images: latent
`[1,16,1,128,128]`, a 64×64 patch grid and 4096 image tokens. AIR attention
and the INT8 profile were unchanged by it and remained 512×512-only; the
[next section](#air-attention-at-4096-keys-for-1024x1024-2026-11-16) adds an
AIR path for 4096 tokens.

The compact results are in
[`evidence/anima-1024-tiling.json`](evidence/anima-1024-tiling.json).

**Result.**

- **Numerics.** Base v1.0 on the deterministic synthetic 4096-token input
  passes the strict 5% chain gate over 28 blocks. The worst block NRMS is
  1.41% (block 13) and the final NRMS is 0.97%.
- **ComfyUI.** A real ComfyUI Turbo V1.1 prompt produced a correct
  1024×1024 image without fallback.
- **Speed.** One 28-block pass takes 54.3 s, so a CFG 1 sampler step takes
  about 55 s.
- **512×512 behaviour.** The 1024-token path is bit-for-bit unchanged.

### Design

A direct 4096-token attention kernel crashes `aircc` (0xC0000005). Larger
kernels would also need separate resident weight sets. Instead, every XDNA
dispatch is split into 1024-token tiles:

| Operation | 4096-token execution |
|---|---|
| Linear and Q/K/V projections | 4 row tiles of 1024 against the same resident weights |
| Self-attention QK | per query tile, 1024 × 1024 per key tile |
| Self-attention AV | per query tile, 4 key tiles summed in FP32 on the host |
| Cross-attention | per query tile against the 512 context keys |
| Query tiles | concatenated by a host operation before the output projection |

Each tile uses a kernel shape that the 512×512 path already compiles and
validates, so both resolutions share one weight cache and one kernel cache.
A block takes 76 dispatches (2,128 per 28-block pass).

Several invariants keep this safe:

- Each tile's output is materialized before the next dispatch, because
  resident output buffers are reused.
- Row counts above 1024 must be a multiple of 1024; anything else raises
  `UnsupportedTensor`.
- At 4096 tokens, AIR attention raised an error that recommended
  `ANIMA_XDNA_ATTENTION_BACKEND=baseline` (superseded by the next section).
  The INT8 profile requires AIR and its fused host kernels accept at most 1024
  rows, so it cannot run at 4096 tokens either.
- With one tile, the dispatch sequence is the one used before this change.

The ComfyUI wrapper accepts both latent shapes and derives the patch grid,
token count, RoPE and the residual reshape from the latent.

### Hardware chain validation (Base v1.0, synthetic input)

| Blocks | Dispatches | Cached run | Worst block NRMS | Final NRMS | Gate |
|---|---:|---:|---:|---:|---|
| 0-1 | 76 | 2.04 s | 0.19% | 0.19% | match |
| 0-4 | 304 | 6.86 s | 0.93% | 0.93% | match |
| 0-28 | 2,128 | 54.27 s | 1.41% (block 13) | 0.97% | match |

**Timing breakdown.** In the 28-block run:

- Blocks take 1.80-2.10 s each.
- Kernel execution and waits account for 20.5 s, and host operations for
  11.7 s.
- Every weight was a resident hit: 2,576 hits, with no allocation and no
  weight population.
- The one-time populate/validate step took 176 s, and the CPU oracle 107 s.

**512×512 regression.** The same synthetic Base 28-block chain at 1024 tokens
stops at block 21 under the strict 5% transient gate (NRMS 0.0715185,
max_abs 189.5). An export of the unmodified repository head gives the
identical failure. It is a pre-existing Base transient-gate behaviour, like
the real-fixture Base failure documented above, and this change did not
introduce it.

### ComfyUI generation (Turbo V1.1)

- **Software.** ComfyUI `170594057a22` with `--cpu`, an isolated base
  directory and the repository worktree, with attention backend `baseline`
  and host AdaLN.
- **Workflow.** Load Anima (BF16) → Load/Attach XDNA (`Auto (from MODEL)`) →
  KSampler, followed by the default FP32 VAE decode.
- **Settings.** Euler/simple, 4 steps, CFG 1, seed 700755787614899,
  `EmptyCosmosLatentVideo` at 1024×1024 with length 1, and the
  `qwen_3_06b_base` text encoder.

Results:

- The prompt executed in **250.8 s**. That includes model loading, cache
  verification, the first-use setup and the VAE decode.
- The first sampler step took 66.6 s and later steps 53-54 s; tqdm reported
  an average of 55.8 s/it.
- The image is a correct 1024×1024 RGB image, and runtime status reported a
  verified weight-cache hit.
- Free system memory dropped to about 1.1 GB of 23.6 GB during sampling.

**Using it in an existing install.** In a ComfyUI install, Python must import
the updated `anima_xdna_poc`. An editable install or a `.pth` file that puts
an older copy first on `sys.path` silently keeps the 512×512-only runtime;
`PYTHONPATH` does not override a `.pth` insertion. Update the deployed custom
node copy before starting ComfyUI.

### Limits

- **Scope.** One machine and one run per measurement; there is no
  statistical claim.
- **Base with CFG > 1.** Not run end to end. Two passes per step imply about
  110 s per step.
- **Inputs.** The chain gate used the synthetic input. No real captured
  4096-token fixture exists.
- **Memory.** The memory headroom on 24 GB systems is small. Close other
  applications before generating at 1024×1024.

## AIR attention at 4096 keys for 1024x1024 (2026-11-16)

The tiling change above runs 1024×1024 with baseline attention only. This
change adds an **opt-in experimental** AIR fused-attention path for the same
4096 image tokens. It needs one more AIR artifact, `self4096`, that the
repository generator [`examples/air_attention.py`](../examples/air_attention.py)
builds with the `nq8pp` schedule of the
[scale-out section](#air-attention-schedule-scale-out-kv-buffering-and-a-16-core-column-split-2026-11-06).
The runtime dispatches it once per 1024-query tile. Baseline attention stays
the default and there is no silent fallback. Usage is described in the
[README](../anima_xdna_poc/README.md#air-attention-at-1024x1024).

The compact results are in
[`evidence/air-attention-4096-keys.json`](evidence/air-attention-4096-keys.json).

**Result.**

- **Numerics.** Base v1.0 on the deterministic synthetic 4096-token input
  passes the 28-block chain with a 5% per-block gate and a stricter 2% final
  gate. The worst block NRMS is 1.49% (block 13) and the final NRMS is 1.04%;
  the tiled baseline-attention chain had 1.41% and 0.97%.
- **Speed.** One 28-block pass takes 18.6-19.9 s, against 54.3 s with
  baseline attention (2.7-2.9× faster), and needs 1,232 dispatches instead of
  2,128.
- **ComfyUI.** A real Turbo V1.1 prompt at 1024×1024 executed in 108.0 s cold
  and 82.3 s warm, against 250.8 s cold with baseline attention.
- **Quality.** AIR is not control-equivalent. For the same seed, the decoded
  image differs from the baseline-attention image by a mean absolute error of
  22.1/255. Both images are coherent and show no tile seams.
- **512×512 behaviour.** Per-block error statistics of the AIR chain are
  exactly equal with and without this change.
- **INT8.** The INT8 profile stays 512×512-only.

### Design

Self-attention uses a new kernel with 1024 queries and 4096 keys. Its `nq8pp`
schedule runs eight query cores per head and two heads at a time (16 cores),
with two K/V core buffers, direct Q tiles and column-split memtile buffers.
The nominal explicit core buffers total 53,504 bytes per core; they depend on
the tile sizes only, not on the key count. Cross-attention keeps the unchanged
512-key `cross` artifact. A 4096-token call is four dispatches of each kernel,
one per 1024-query tile, and the four tiles of a call share one upload of K
and V:

| Dispatches per block | Tiled baseline | AIR |
|---|---:|---:|
| Linear and projections (4 row tiles) | 36 | 36 |
| Self-attention | 32 | 4 |
| Cross-attention | 8 | 4 |
| Total | 76 | 44 |
| 28-block pass | 2,128 | 1,232 |

At 512×512 the AIR chain still takes 11 dispatches per block. The `aircc`
crash noted in the tiling section came from an untiled 4096 × 4096 Triton QK
head chain. `self4096` is a directly orchestrated MLIR-AIR kernel that reuses
the pinned upstream microkernels, and it compiled in 25.0-27.4 s in the
recorded builds.

| Artifact | Keys | Used for | ELF SHA-256 |
|---|---:|---|---|
| `self4096` | 4096 | 1024×1024 self-attention (new) | `ba53bb0f0242c3858bb1de0fbc67187b354c38b8326dff92363c0a893b563f5c` |
| `self` | 1024 | 512×512 self-attention (unchanged `nq8pp`) | `dde8ae3533003a61036ad18ae153a342743a3d05cf6ee4f56108a540cdfa8ef2` |
| `cross` | 512 | cross-attention at both sizes (unchanged `nq8pp`) | `c849bec474984f677a34b18648f42e1749b2b71ff042ec090cc8033125dd2d34` |

The `self4096` manifest records `kernel_sha256`
`490249c83ab26777aeed6b044c6f1bca521d10a307932cff9dc01f8b07530943`, equal to
that of the 1024- and 512-key `nq8pp` builds in the scale-out evidence. Three
builds produced an identical `self4096` ELF: the validated artifact (built by
the repository generator before the validation runs), the private variant
builder of the scale-out section, and a fresh repository-generator rerun on
the final tree, whose kernel digest matched as well. The `module_sha256` in a
manifest is not an invariant: the MLIR embeds the kernel object path, so it
differs between work directories while the kernel and ELF digests do not.

Several invariants keep this safe:

- K and V upload with the first tile of a call and are reused only by the
  later tiles of that call (`static_indices` 1 and 2); nothing is reused
  across calls.
- Each tile's output is copied out before the next dispatch, because the
  scratch output buffer is reused.
- The backend accepts batch 1, 16 heads of depth 128, 1024 or 4096 image
  tokens, a 512-token context and no mask. Anything else raises
  `UnsupportedTensor`; there is no fallback.
- Each resolution opens only its own artifacts: `self` and `cross` at
  512×512, `self4096` and `cross` at 1024×1024. A missing `self4096` raises
  `FileNotFoundError` when 1024×1024 is first used, and 512×512 does not need
  it. A manifest whose key count does not match its role raises `ValueError`
  and leaves the runners that are already open untouched.
- The first use at each resolution logs one `EXPERIMENTAL AIR attention
  ACTIVE` warning.
- The INT8 profile requires 1024 image tokens and raises `UnsupportedTensor`
  at other sizes, so it cannot silently run at 1024×1024.

### Kernel micro-benchmark

One artifact at a time ran through `MultiLaunchRunner` on random normal BF16
Q/K/V (seed 7, scaled by the input scale) for 16 heads and 1024 queries. The
error is against FP32 scaled-dot-product attention of the same BF16 inputs;
the rounding floor is the NRMS of rounding that FP32 reference to BF16.
"Device launch" is XRT start and wait only; "runner run" also includes host
staging. Values are medians (min-max) in milliseconds over repeated launches;
the run counts were not recorded:

| Kernel | Input scale | Device launch | Runner run | NRMS | Rounding floor |
|---|---:|---|---|---:|---:|
| `self4096` (`nq8pp`, 4096 keys) | 1 | 9.77 (9.30-11.93) | 14.26 (14.11-14.51) | 4.482% | 0.165% |
| Pinned schedule, 4096 keys | 1 | 24.52 (24.12-25.58) | 31.84 (26.50-36.58) | 4.482% | 0.165% |
| `self4096` | 3 | 10.89 (10.43-11.94) | 14.41 (14.18-14.76) | 4.001% | 0.162% |
| `self` (`nq8pp`, 1024 keys) | 1 | 4.27 (4.19-4.32) | 5.00 (4.81-5.21) | 4.085% | 0.166% |
| `self` (`nq8pp`, 1024 keys) | 3 | 4.25 (4.12-4.34) | 5.25 (5.05-5.59) | 3.726% | 0.160% |

- The pinned schedule (4 query cores, one K/V buffer and `pair` Q: the
  production schedule of the scale-out section) is included for comparison
  only; it did not run through the chain or ComfyUI. At the same NRMS, the
  `nq8pp` kernel is about 2.5× faster by device launch (24.52 vs 9.77 ms) and
  about 2.2× faster by runner run (31.84 vs 14.26 ms).
- The NRMS is 23-27 times the rounding floor in every row, so the error does
  not come from rounding the output to BF16. The manifest records the
  precision: BF16 online-softmax state and block outputs, and BFP16-emulated
  BF16 matrix multiplies. No amount is attributed to either.
- Device time depends on host load; these are single-session medians.

### Hardware chain validation (Base v1.0, synthetic input)

All runs use `--image-tokens 4096`, the deterministic synthetic seed-0 input
and a verified weight-cache hit. Block ranges are end-exclusive, and all three
runs passed their gates:

| Run | Dispatches | Cached runs | Worst block NRMS | Final NRMS | Gates (block/final) |
|---|---:|---|---:|---:|---|
| AIR, blocks 0-1 | 44 | 633.7 and 640.2 ms | 0.19% | 0.19% | 5% / 2% |
| AIR, blocks 0-28 | 1,232 | 18.60 and 19.93 s | 1.49% (block 13) | 1.04% (block 27) | 5% / 2% |
| Tiled baseline attention, blocks 0-28 | 2,128 | 54.27 s (one run) | 1.41% (block 13) | 0.97% | 5% / 5% |

The baseline row is the run in the tiling section on the same input. The
largest absolute error of the AIR chain is 0.1289 at block 13 and 0.3438 at the
final block; the baseline had 0.1172 and 0.375 at the same blocks. The AIR
runs are 2.72× (19.93 s) and 2.92× (18.60 s) faster than the baseline run.

**Timing breakdown.** In the 28-block AIR run:

- Blocks take 669.2-818.7 ms each (the first 688.1 ms), against 1.80-2.10 s
  with baseline attention.
- Every weight was a resident hit: 1,456 hits, with no allocation and no
  weight population.
- The one-time populate/validate step took 140.7 s and the CPU oracle 111.0 s
  (176 s and 107 s with baseline attention).
- The staging counters per 28-block pass were:

  | Counter | Baseline attention | AIR |
  |---|---:|---:|
  | H2D staging | 38.64 GB | 6.34 GB (6.1× lower) |
  | D2H staging | 66.71 GB | 15.03 GB (4.4× lower) |
  | Host operations | 11,669.9 ms | 2,675.8 ms |
  | Host copy | 154.4 ms | 162.6 ms |
  | Cache sync | 184.6 ms | 178.7 ms |
  | Resident hits | 2,576 | 1,456 |
  | Kernel and wait | 20,494.2 ms | 5,098.7 ms (not comparable) |

  Sizes are decimal gigabytes. The baseline stages score and probability
  tensors through the host for scale and softmax; the fused kernel has no host
  softmax stage. An AIR attention call is recorded as one stage: its wall time
  is a stage time and its Q/K/V and output sizes count in the staging
  counters, but it adds nothing to the kernel-and-wait counter. That counter
  is therefore not comparable between the two runs; the staging counters, the
  host-operation time and the stage profile below are.

### Per-block stage profile

This is one `--profile` run each, in stage wall milliseconds per block. The
baseline column is the mean of blocks 0 and 1 of a two-block run without the
CPU oracle (block wall 1,688.7 and 1,702.3 ms); the AIR column is block 0 of a
one-block run (block wall 639.8 ms). The groups sum to the total up to
rounding, which is slightly below the separately measured block wall time:

| Group | Baseline attention | AIR |
|---|---:|---:|
| Self-attention, NPU | 709.1 | 74.6 (fused) |
| Self-attention, host scale/softmax | 233.9 | - |
| Cross-attention, NPU | 103.9 | 21.1 |
| Cross-attention, host scale/softmax | 26.4 | - |
| Linear and FFN, NPU | 465.5 | 454.4 |
| Other host | 125.4 | 88.6 |
| **Total** | 1,664.3 | 638.6 |

- Attention is 1,073.3 ms (about 64%) of a baseline block, and
  self-attention alone is 943.0 ms (about 57%). With AIR it is 95.7 ms, about
  11× lower.
- BF16 linears are 454.4 ms, about 71%, of an AIR block. This change leaves
  them unchanged, and they are now the dominant cost.

**512×512 regression.** The AIR chain at 1024 tokens (Base v1.0, synthetic
input, blocks 0-4, both gates set to 1.0) ran twice from an export of the
unmodified repository head and twice from the working tree, with one cached
run each. Every run took 11 dispatches per block (44 in total). The per-block
max_abs, mean_abs, RMS, reference RMS and NRMS are exactly equal between the
head export and the working tree in both pairs; the worst is block 3 with
NRMS 0.8475% (max_abs 0.0547). The cached runs took 568.4 and 572.4 ms for the
head and 569.0 and 542.0 ms for this change. The second pair also printed the
imported package path of each run. The AIR artifact directory of these runs
was not recorded.

### ComfyUI generation (Turbo V1.1)

- **Software.** ComfyUI 0.38.0 (`170594057a22`) with `--cpu`, an isolated base
  directory and the repository worktree, with host AdaLN, QKV chaining and
  attention backend `air` (`baseline` for the control run).
- **Workflow.** Load Anima (BF16) → Load/Attach Anima XDNA Model
  (`Auto (from MODEL)`) → KSampler, followed by the default FP32 VAE decode.
- **Settings.** Euler/simple, 4 steps, CFG 1, `EmptyCosmosLatentVideo` at
  1024×1024 with length 1 and the `qwen_3_06b_base` text encoder. The
  positive prompt is "a cheerful anime girl under cherry blossoms, detailed
  illustration, soft daylight" and the negative prompt is "worst quality, low
  quality, blurry, jpeg artifacts".

| | Baseline attention, cold | AIR, cold | AIR, warm |
|---|---:|---:|---:|
| Seed | 700755787614899 | 700755787614899 | 700755787614900 |
| Prompt executed | 250.8 s | 108.0 s (wall 110.1 s) | 82.3 s (wall 85.1 s) |
| First sampler step | 66.6 s | 24.8 s | not recorded |
| Later sampler steps | 53-54 s | 19.9 s (second step) | about 17.6 s |

- "Cold" is the first prompt after the server starts: model loading, cache
  verification, first-use setup and the VAE decode are included. "Warm" is a
  second prompt on the same server. No warm baseline prompt was timed.
- The cold prompt is 2.32× faster and the first step 2.7× faster. Later steps
  are about 2.7× faster (19.9 vs 53-54 s) and the warm AIR steps about 3.0×
  faster (17.6 s).
- About 12 s of the warm prompt lies outside the four sampler steps (82.3 s
  minus 4 × 17.6 s, an estimate). The FP32 VAE decode is part of it and was
  not timed separately.
- Runtime Status after both AIR prompts reported `attention_backend`
  `air_experimental`, 8 calls, 8 chain runs, 7 resident reuses, 1,232
  dispatches for the last call, 6.34 GB H2D and 15.03 GB D2H staging, 1,456
  resident hits and no error. The first call took 24.7 s and the last call
  17.6 s (chain 17.3 s, preprocess 0.24 s, postprocess 0.014 s).
- Free system memory dropped to about 1 GiB of 23.6 GiB during sampling
  (approximate).

**Image comparison.** The cold AIR image and the cold baseline image use the
same seed. Over the decoded 1024×1024×3 8-bit RGB pixels, the mean absolute
error is 22.13/255, the RMS error 43.74 (NRMS 23.52%) and the PSNR 15.31 dB;
4.54% of the pixels are identical. A visual check found both images coherent
with no tile seams or artifacts: the composition matches and the details
differ. The [512×512 AIR experiment](#numerical-outcome-not-production-ready)
measured a fixed-seed latent NRMS of 29.035% and a decoded RGB MAE of
15.975/255. Those figures are not directly comparable, because the resolution
and the seed differ. The latent difference at 1024×1024 was not measured.

**Using it in an existing install.** Python must import the updated
`anima_xdna_poc`; see the tiling section above for the `.pth` and editable
install caveat. An older copy keeps AIR 512×512-only, and a 1024×1024 prompt
then raises an error. Put `self4096\` (with `aie.elf` and `manifest.json`)
next to `self\` and `cross\` in the directory that
`ANIMA_XDNA_AIR_ATTENTION_DIR` names, and set
`ANIMA_XDNA_ATTENTION_BACKEND=air` before the server starts; the repository
default stays baseline. Only a directory with the `nq8pp` `self`, `cross` and
`self4096` was tested. A directory that mixes pinned-schedule artifacts with
`self4096` was not.

### Reproduction

Set placeholders only in the current shell; do not commit paths or captures.
Builds use the compiler environment of the earlier AIR work
(`$compilerPython`); everything else uses the production Python venv
(`$python`). `$repo` is this repository, `$airUpstream` the pinned upstream
attention sources (the generator checks the `attn_npu2.cc` and `zero.cc`
digests), `$airDir` an artifact directory that already holds the `nq8pp`
`self\` and `cross\` artifacts (each with `aie.elf` and `manifest.json`),
`$checkpoint` the Base v1.0 Diffusers transformer safetensors and `$scratch` a
scratch directory:

```powershell
$env:XRT_DEV_DIR = "<XRT_SDK_DIR>"
$env:TRITON_CACHE_DIR = "<TRITON_CACHE_DIR>"
Set-Location $repo
$chainMain = 'import sys; from anima_xdna_poc.cli import chain_main; sys.exit(chain_main(sys.argv[1:]))'

# 1. Build self4096 (25-30 s).
& $compilerPython -m examples.air_attention --keys 4096 --schedule nq8pp `
  --parallel-heads 2 --source-dir $airUpstream --work-dir "$airDir\self4096"

# 2. AIR chain: all 28 blocks, then a one-block stage profile.
$env:ANIMA_XDNA_AIR_ATTENTION_DIR = $airDir
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'air'
anima-xdna-chain $checkpoint --image-tokens 4096 --max-final-nrms 0.02
anima-xdna-chain $checkpoint --image-tokens 4096 --start-block 0 --end-block 1 `
  --max-final-nrms 0.02 --profile

# 3. Baseline-attention chain and a two-block stage profile.
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'baseline'
anima-xdna-chain $checkpoint --image-tokens 4096 --runs 1
anima-xdna-chain $checkpoint --image-tokens 4096 --start-block 0 --end-block 2 `
  --no-oracle --runs 1 --profile

# 4. 512x512 regression: the head export and the working tree, same arguments.
git -C $repo archive --format=zip --output "$scratch\head.zip" 571696a2e01a89e525a29bfd2c7670647e3545d7
Expand-Archive "$scratch\head.zip" "$scratch\head"
$regression = '--image-tokens', '1024', '--start-block', '0', '--end-block', '4',
  '--warmups', '0', '--runs', '1', '--max-block-nrms', '1', '--max-final-nrms', '1'
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'air'
foreach ($root in "$scratch\head", $repo) {
  Set-Location $root
  & $python -c $chainMain $checkpoint @regression
}
```

`anima-xdna-chain` runs the installed package, which must be the updated one.
From an uninstalled checkout, replace it with `& $python -c $chainMain` run
from `$repo`. Step 4 uses that form so that each working directory supplies its
own package. Run the step 4 loop twice and compare the printed per-block errors
between the head export and the working tree.

The kernel benchmark is the private `air_check.py` from the archive below. It
takes `--artifact <directory> --scale <1 or 3> --out <json>` and uses seed 7,
with defaults of 2 warmups and 8 runs; the other rows of the table change only
the artifact and the scale. For ComfyUI, start a fresh isolated `--cpu` server
for each backend (`baseline`, or `air` with `ANIMA_XDNA_AIR_ATTENTION_DIR` set
to `$airDir`), submit the workflow above with seed 700755787614899 through the
`/prompt` API and read the executed time and the sampler step times. On the AIR
server, submit a second prompt with seed 700755787614900 for the warm time,
then run a one-node Runtime Status prompt, and compare the two cold PNGs with a
per-pixel script. The private drivers (`e2e_1024.py` for baseline attention,
`e2e_air.py` for AIR, `status_air.py` and `compare_outputs.py`) are in the
archive.

`air4096\implementation.zip` (57 members, SHA-256
`9cb34de96c27bb9e3fd260f4292d0d6ede03d2531380ce4c92572bce0a0d7bea`, stored in
the evidence file as `implementation_archive_sha256`) pins the benches and
builders, the ComfyUI drivers and comparison scripts, the saved chain,
regression and baseline ComfyUI results with the two PNGs, the validated
artifact directory, the other two `self4096` builds and the evidence generator.
The archive is not committed.

### Limits

- **Scope.** One machine and one run per measurement; there is no statistical
  claim. The AIR chain has two timed 28-block runs and the baseline chain one.
- **Quality.** AIR remains opt-in and experimental, and BF16 online softmax is
  not quality-equivalent to the control. The image comparison uses one seed;
  there is no latent-space or CPU-reference comparison at 1024×1024.
- **Warm baseline.** No warm baseline-attention prompt was timed, so the warm
  comparison is AIR against the cold baseline.
- **Gates.** The 28-block AIR run used the stricter 2% final gate and the
  baseline run 5%. Both used 5% per block.
- **Schedule.** Only `nq8pp` was validated through the chain and ComfyUI. The
  pinned-schedule 4096-key kernel was only benchmarked as a kernel (31.84 vs
  14.26 ms per runner run), and a mixed artifact directory is untested.
- **Inputs.** The chain used the synthetic input; there is no real captured
  4096-token fixture. Base with CFG > 1 was not run: two passes of 18.6-19.9 s
  imply about 37-40 s per step.
- **INT8.** The INT8 profile stays 512×512-only and now raises an explicit
  error at other sizes.
- **Install.** An existing install needs the updated node copy and a
  `self4096` artifact in its AIR directory.
- **Memory.** About 1 GiB of 23.6 GiB remained free during sampling.
- **Saved logs.** The AIR ComfyUI timings and Runtime Status values come from
  the driver's console output, which was not saved; the archive pins the
  drivers and the cold-run PNG. The 4096 warning text was finalized after the
  hardware chain and ComfyUI runs, so the saved chain stderr shows the earlier
  wording (a log string only).
- **What remains.** BF16 linears are about 71% of an AIR block, and 15.03 GB
  of device-to-host staging per pass remains. This change addresses neither.

## Cache-backed MODEL loader and 512x512 memory (2026-11-17)

**Result.** The new opt-in **Load Anima XDNA (Cache-backed)** node avoids
allocating ComfyUI's duplicate 28-block Parameters. In a paired 512x512
Turbo V1.1 experiment, peak process working set fell from **15.357 GiB to
11.757 GiB**, a **3.600 GiB (23.44%)** reduction. Both first and repeat
generations matched the original loader's latents bitwise and its decoded
RGB pixels exactly. This is a loader/storage change, not INT8 quantization.
Evidence: [`evidence/cache-backed-loader-512-memory.json`](evidence/cache-backed-loader-512-memory.json).

### Construction and safety

The loader uses safetensors shape/dtype metadata to detect the native Anima
architecture without creating block tensors. It constructs ComfyUI's Anima
with zero host transformer blocks, loads only the 125 host Parameters, then
installs 28 parameter-free block sentinels. A sentinel raises if executed:
the existing diffusion wrapper must run those blocks from the verified XDNA
cache. No full ComfyUI block MODEL is created and subsequently stripped, and
no shared upstream MODEL is mutated.

The existing cache builder and verifier still check source fingerprints,
packed payloads and architecture; a missing cache is built using the normal
streaming path. The original source checkpoint remains required. Host layers
and cache are loaded from the same selected source, whose file identity is
checked before and after preparation. Missing/unexpected host tensors,
wrong shapes, extra block tensors, unsupported architectures and changed
source files raise explicit errors.

The patch/time embeddings, LLM adapter and final projection remain BF16
Parameters. Their computation follows ComfyUI's `unet_manual_cast` policy,
just like **Load Anima (BF16)**: FP32 host computation on this CPU. An initial
prototype incorrectly set the compute dtype to `None`, causing output
differences. That version was rejected; the measurements below are from the
corrected implementation and a fresh matched pair.

Normal MODEL clones share host layers and a reference-counted XDNA attachment.
As first released, the loader refused live LoRA/weight patches, weight hooks,
GPU placement and checkpoint export/merging; standard LoRA nodes are now
supported by the [follow-up below](#cache-backed-loader-with-standard-lora-nodes-2026-11-17).
Re-attaching this MODEL is rejected; it already contains the wrapper.
Explicit unload releases an attachment, and the final reference closes cache
and device resources. An unloaded attachment cannot sample again without
reloading. The existing loader is unchanged.

### Measurement

Each variant ran in a separate fresh standalone ComfyUI Python process,
invoking the actual loader, CLIP, KSampler and VAEDecode nodes. This was
**not** an HTTP server/UI prompt-executor measurement. Each process generated
two images sequentially with the same seed. The packed disk cache was a
verified hit in both processes; "first" does not mean a cold disk-cache build.

- Ryzen AI 9 365, XDNA 2 `npu2`, 25,359,659,008 physical RAM bytes.
- ComfyUI `170594057a22673349ddf0a3d88624b7fa5865bb`, Python 3.13.9,
  PyTorch `2.14.1+cpu`, XRT SDK 2.21.75.
- Turbo V1.1, 512x512, 4 steps, Euler/simple, CFG 1, seed
  `700755787614899`; Qwen 3 0.6B and the default FP32 Qwen Image VAE.
- BF16 AIR `nq8pp` self/cross artifacts, host AdaLN, QKV chaining,
  10 PyTorch intra-op threads and one inter-op thread. No INT8 profile,
  GEMM-layout override or BF16 VAE patch.
- Positive: "a cheerful anime girl under cherry blossoms, detailed
  illustration, soft daylight". Negative: "worst quality, low quality,
  blurry, jpeg artifacts".

Windows `GetProcessMemoryInfo` supplied process-lifetime peak working set and
peak private commit through final unload/GC. Current working set,
`PrivateUsage` and system available physical memory were also sampled at a
requested 50 ms interval; scheduling can lengthen the actual interval.

| Metric | Original BF16 loader + attach | Cache-backed loader |
|---|---:|---:|
| ComfyUI block Parameter bytes | 3,875,565,568 | 0 |
| ComfyUI non-block Parameter bytes | 306,572,288 | 306,572,288 |
| Peak working set, bytes | 16,489,283,584 | 12,624,310,272 |
| Peak working set, GiB | 15.357 | 11.757 |
| Peak private commit, bytes | 16,061,812,736 | 9,940,877,312 |
| Peak private commit, GiB | 14.959 | 9.258 |
| First sampler, seconds | 22.152 | 20.425 |
| Repeat sampler, seconds | 17.119 | 16.473 |

Working set is resident RAM; private commit is a different OS quantity.
The 5.701 GiB private-commit reduction includes allocation/lifetime effects
and must not be presented as the amount of physical RAM saved. XRT BOs,
mapped cache bytes and Parameter bytes are separate descriptions of memory:
do not add them to the OS counters or to one another.

Both variants ran four chains per image (eight total), with 308 dispatches
per chain and no additional weight population in the last resident call.
Within each process, the repeat latent was also bitwise identical to the
first. Across loaders, both comparisons had latent max error/NRMS zero and
RGB MAE zero. Explicit runtime unload closed both runtimes; after model GC,
private commit was about 1.63 GiB (original) / 1.74 GiB (cache-backed).

These are single observations, not a performance benchmark. Equal outputs
establish parity with the **existing AIR path**, not equivalence to baseline
attention or a CPU-only model.

### Use and reproduction

Update the node package actually imported by ComfyUI, then restart with
`--cpu`. Replace the original loader/attach pair with
**Load Anima XDNA (Cache-backed)** (`LoadAnimaXDNACache`), select the same
native checkpoint, and connect `MODEL` directly to KSampler.
`rebuild_cache`, `cache_dir` and `qkv_chaining` retain their existing meanings.
The Runtime Status node reports `model_block_parameters_omitted=true`,
zero block Parameter bytes and policy `cache_backed_no_comfy_block_parameters`.

To reproduce the pair, use the same environment/artifacts and settings
above, and separate fresh processes. In one, call
`LoadAnimaBF16.load` followed by `LoadAttachAnimaXDNAModel.attach`; in the
other, call `LoadAnimaXDNACache.load`. Use the real `CLIPLoader`,
`CLIPTextEncode`, `EmptyCosmosLatentVideo`, `KSampler` and `VAEDecode` nodes
in both, retain the same objects between two same-seed generations, record
OS counters during loading/sampling/decoding, and compare saved latent
tensors and RGB arrays. Do not compare PNG file bytes, since metadata can
differ. End with explicit runtime unload, model unload and GC.

The private `implementation.zip` archive has 18 members, 2,707,934 bytes and
SHA-256 `d182c741b15842ae127eca463238a35a99aea75b2d97aa46e4e2575b55c70d5e`.
It pins the measurement/recording scripts, lifecycle smoke, corrected-pair
console logs, memory traces, latents and PNGs. It contains no model weights
and is not committed. Keep paths and captures local; use placeholders when
adapting the scripts.

**Limits.** One machine, checkpoint, seed and process pair. No 1024x1024
memory run, cold-cache-build peak, INT8 combination, CFG > 1, live-LoRA or
CPU-only reference was measured. System available memory includes other
applications and the OS cache, so it is only observational. The normal
installed node copy and production launcher were not modified.

## Cache-backed loader with standard LoRA nodes (2026-11-17)

**Result.** Standard **Load LoRA** / **Load LoRA Model Only** nodes can now
follow **Load Anima XDNA (Cache-backed)**. In a 512x512 Turbo V1.1 run with
one LoRA, peak process working set was **11.917 GiB**, versus **16.520 GiB**
for the original BF16 loader + LoRA + attach workflow (4.604 GiB / 27.9%
less). All 11 LoRA latents across four processes, including repeats and
LoRA prompts after switching, were bitwise identical, as were their RGB
pixels. The base prompt after switching matched the earlier cache-backed
base latent bitwise. Evidence:
[`evidence/cache-backed-lora-512.json`](evidence/cache-backed-lora-512.json).

### Design

- **Keys.** Each parameter-free block sentinel exposes its 20 tensors as BF16
  `meta` placeholders in `state_dict`. ComfyUI's standard LoRA key map and
  `add_patches` therefore accept block keys, while no block storage is
  allocated. Host-layer patches are applied by ComfyUI normally; block
  patches are never applied by ComfyUI, because the sentinels have no
  Parameters, and are consumed by the XDNA runtime instead.
- **Runtime.** `pre_run` selects a runtime by the MODEL's `patches_uuid`.
  An unpatched MODEL uses the base runtime. A patched MODEL validates the
  same patch contract as the original attach path, reads base block tensors
  from the original checkpoint on demand (file identity re-checked), and
  builds or reuses the effective BF16 packed cache keyed by the checkpoint
  and LoRA content. One runtime per patch set is shared by later prompts
  and clones. The lookup is dynamic, because ComfyUI copies wrappers before
  `pre_run`.
- **Switching.** The newly selected runtime suspends the previously resident
  one. Its AIR runners, XRT buffers and session close, and its packed-cache
  mapping is released. The next use remaps through the in-process verified
  lease and re-checks the payload identity; it does not re-verify the full
  payload.
- **Contract.** Supported patches are the original workflow's: ordinary
  additive 2-D `LoRAAdapter` and the hybrid Turbo Q/K-norm `diff`, at any
  finite strength. LoHa/LoKr/OFT/DoRA, reshape/mid-weight LoRA, other block
  diff/bias patches, weight hooks, bypass LoRA injection (block submodule
  lookup raises), GPU placement and checkpoint saving/merging raise instead
  of being ignored. The original loader is
  unchanged.

A development run without the mapping release showed why it is needed:
after switching from LoRA to base, the suspended LoRA payload stayed mapped
and peak working set rose to 15.804 GiB. With the release, the whole
four-prompt run peaked at 11.917 GiB with unchanged times and outputs.

### Measurement

Settings, environment, prompts and memory counters match the
[cache-backed memory experiment](#cache-backed-model-loader-and-512x512-memory-2026-11-17).
The LoRA file was `anima-highres-aesthetic-boost.safetensors`: 138,662,176
bytes, SHA-256
`db5b2dcc4e1afa215058b7a85fb9377124c2e9aabd48c25e595af7199207c299`,
448 block patches, no host-layer keys, `LoraLoaderModelOnly` strength 1.0.
Each variant ran in a fresh standalone ComfyUI Python process using the real
nodes (not HTTP/UI). Order: cache cold, original, cache warm without mapping
release, then cache warm with the final code. The original workflow sampled
LoRA twice; cache-backed runs sampled LoRA, LoRA, base, LoRA with the same
seed, keeping the base MODEL for switching.

| Metric | Original BF16 + LoRA + attach | Cache-backed + LoRA |
|---|---:|---:|
| Peak working set through LoRA prompts, bytes | 17,738,522,624 | 12,795,494,400 |
| Peak working set, GiB | 16.520 | 11.917 |
| Peak private commit, bytes | 22,681,952,256 | 15,806,545,920 |
| Minimum system available, LoRA prompts | 204,800 bytes | 6.097 GiB |
| Loader seconds | 27.66 | 7.31 |
| First LoRA sampler seconds | 26.6 | 35.8 |
| Repeat LoRA sampler seconds | 16.2 | 15.7 |
| Base after switch / LoRA again, seconds | — | 21.5 / 18.5 |

The original workflow verifies the effective cache during attach (inside
"Loader seconds"); the cache-backed loader does it lazily in the first LoRA
prompt (warm hit: 15.5 s, of which 12.7 s identifies the effective tensors).
In the cold run, the first LoRA prompt took 46.0 s, including a 24.9 s
effective-cache build; later prompts took 15.6 / 23.8 / 18.6 s. All
runtimes closed after explicit unload.

The original run exhausted available memory, so its working set was limited
by paging; treat the difference as observational. Cache-backed LoRA peak
working set is only 0.16 GiB above the earlier cache-backed base-only run.
Its higher peak private commit (14.721 versus 9.258 GiB) is attributed to the
existing effective-cache identification, which recomputes and hashes every
effective tensor even on a cache hit; the original LoRA workflow shares that
path. The peak was transient: 50 ms `PrivateUsage` samples never exceeded
10,103,123,968 bytes.

### Use

Connect **Load Anima XDNA (Cache-backed)** → **Load LoRA** /
**Load LoRA Model Only** (chaining allowed) → KSampler under ComfyUI
`--cpu`. Do not attach again. Expect the first prompt with a new LoRA or
strength to take longer; repeats reuse its runtime. **Anima XDNA Runtime
Status** reports the base runtime for a LoRA MODEL until it has sampled once.

The private `implementation-lora.zip` archive has 42 members, 9,266,331
bytes and SHA-256
`dd30d8b430fa3d933afa6548f24d95c169d462c215a6d2234f51194dd4e8eb3d`. It
pins the measurement/recording scripts, console logs, result and memory
traces, latents and PNGs for the four runs, without model or LoRA weights,
and is not committed.

**Limits.** One machine, checkpoint, LoRA, seed and run per variant. No
1024x1024, CFG > 1, chained-LoRA, host-key LoRA or CPU-only measurement.
Post-GC counters were recorded but not compared. System available memory
includes other applications and the OS cache.

## INT8 at 1024x1024 with host/NPU overlap (2026-11-17)

**Result.** The INT8 profile now accepts 4096 image tokens (1024×1024). With
**Load Anima XDNA (Cache-backed)**, Turbo V1.1 and four Euler steps at CFG 1,
a warm prompt takes **23.4–24.8 s** sampling (about 5.8 s per step) plus
about 6.8 s decode. The first prompt of a fresh process takes about **49 s**
sampling, against **71.4 s** for cache-backed AIR BF16 in a fresh process,
because the first four forwards run the verified sequential path with
boundary checks. For context, the earlier legacy-loader AIR BF16 whole
prompt took 108.0 s cold and 82.3 s warm (not directly comparable: it
includes loading, text encoding and decode). Overlapping host work with the
NPU is bitwise identical to the sequential INT8 schedule and shortens warm
block time by about **10%** (2.6–2.8 s). INT8 is **not** quality-equivalent
to BF16 (see below). Evidence:
[`evidence/int8-1024-tiled-overlap.json`](evidence/int8-1024-tiled-overlap.json).

### Tiled INT8

The 512×512 INT8 kernels (1024-row GEMMs, 1024-key projections) run once per
1024-row tile of the 4096-token block, as in the
[tiling section](#anima-1024x1024-by-tiling-xdna-dispatches-2026-11-16). The
fused host kernels keep their 1024-row shape and are called per tile into
slices of one output tensor. Attention between the tiled QKV and output
projections is AIR BF16 at 4096 keys, so every tile's K/V must exist before
the first query tile. This needs the `self4096` artifact in
`ANIMA_XDNA_AIR_ATTENTION_DIR` (see
[AIR attention at 4096 keys](#air-attention-at-4096-keys-for-1024x1024-2026-11-16)).
It is validated when present and optional for 512×512; a 1024×1024 run
without it fails when the AIR attention runner opens it. Masked attention and
token counts other than 1024 and 4096 are rejected with explicit errors;
there is no fallback.

### Host/NPU overlap

A probe showed that `pyxrt`'s `wait2()` holds the GIL: a monitor thread
stalled for up to 4.75 ms during a 4.53 ms NPU job, and a worker-thread
variant took 5.03 ms, the sum of the NPU (4.53 ms) and host (0.47 ms) times. The working pattern is single-threaded: `run.start()`,
host work for the previous job, then `run.wait2()`. With 1.25 ms of host work
per 1024×2048×8192 job, a serial 5.51 ms pair became 4.33 ms, against 4.53
ms for the NPU alone.

Only one NPU job is ever in flight. Runners used by the overlapped schedule
lazily allocate a second output buffer (slot = tile % 2), so a finished
tile's accumulator stays valid while the next tile runs; inputs are copied
into the input buffer at `start`. Schedule per block:

- **QKV:** start QKV(t+1), then run `qkv_prepare(t)`.
- **Attention output:** quantize tile t+1 while out(t) runs, and run the
  gated residual of tile t while out(t+1) runs.
- **MLP:** NPU order `in0, in1, out0, in2, out1, …`; GELU of a finished `in`
  job and the gated residual of a finished `out` job run behind the next job.
  The GELU output is consumed by the `out` launch of its own tile before
  another GELU can replace it; the code asserts this.
- **Not overlapped:** the AIR attention itself (about 10.2–10.6 s per warm
  prompt, 44% of overlapped block time). The host is idle during it. The
  [next section](#air-attention-overlap-at-1024x1024-2026-11-17) overlaps it.

Overlap is active when `ANIMA_XDNA_INT8_OVERLAP` is not `0` (default `1`),
only for tiled blocks, and only after the verified first prompt (its four
forwards run the sequential schedule with boundary checks).

### Measurement

Each variant ran in a fresh standalone ComfyUI Python process with the real
nodes (not an HTTP/UI prompt-executor run): Ryzen AI 9 365, 25,359,659,008
physical RAM bytes, Turbo V1.1, seed `700755787614899`, four Euler/simple
steps, CFG 1, `int8-attn-l1k64-nq8pp`, AIR `nq8pp`, host AdaLN, BF16
channels-last VAE and the prompts of the previous sections.

| Variant | Sampling seconds (run 0 / 1 / 2) | Latent |
|---|---:|---|
| INT8, sequential (`…OVERLAP=0`) | 48.99 / 26.02 / 27.63 | `0107a682…` |
| INT8, overlapped | 49.04 / 23.43 / 24.80 | `0107a682…` |
| AIR BF16, cache-backed (one run) | 71.40 | different |

All eight 1024×1024 INT8 latents are bitwise identical, including an earlier
two-run sequential process (50.54 / 25.91 s) that used the default at the
time. Warm sampling ranges do not overlap between the two schedules
(23.4–24.8 s against 25.9–27.6 s). Overlapped warm block time was 22.96 and
24.32 s, against 25.54 and 27.16 s sequentially. Host time hidden behind the
NPU in the first overlapped warm run was 1.16 s (attn1 QKV), 0.57 s (attn2
QKV), 0.45 s / 0.39 s (attn1 / attn2 output), 0.31 s (MLP in) and 0.64 s (MLP
out). Attn1 QKV is host-bound: per-tile host preparation is longer than the
NPU job, so a faster NPU would not help it. The 512×512 INT8 run with the
flag set was bitwise identical to the sequential one (latent `4e4de447…`;
14.9 / 5.6 s against 16.0 / 5.5 s sampling): the 1024-token path does not use
the overlapped schedule.

Memory peaks during sampling (GiB, 23.6 GiB total; one process per variant;
sampled every 0.1–0.2 s):

| Metric | AIR BF16 | INT8 cold | INT8 warm |
|---|---:|---:|---:|
| Peak working set | 13.10 | 11.77 | 10.66 |
| Peak private bytes | 11.35 | 10.34 | 9.57 |
| Minimum system available | 3.63 | 5.07 | 6.13 |

The overlapped process measured the same within noise (cold 11.79 GiB working
set, 5.09 GiB minimum available; warm 10.69–10.75 GiB and 6.09–6.16 GiB).
Lifetime peak working set including decode was 13.49 GiB for AIR BF16 and
11.78–11.81 GiB for INT8. The packed BF16 cache is a file-backed mapping that
counts toward working set, which is why INT8 lowers private bytes (about
1.0 GiB cold, 1.8 GiB warm) more than it lowers the cache-backed working set.
The cold/warm difference was not decomposed. The memory saving is therefore
modest: it moves the cache-backed 1024×1024 run from 3.6 GiB to 5–6 GiB of
free system memory, and no INT8 execution cache or BF16-mapping release was
attempted.

**Quality.** Against the AIR BF16 image of the same seed, the decoded
1024×1024 INT8 RGB differs by MAE 24.32/255, normalized RMS 24.94% (relative
to the reference RMS) and PSNR 14.87 dB. INT8 is therefore a different,
faster result, not an equivalent one; no visual-quality judgment,
latent-space comparison or multi-seed statistics were made. Use the BF16 path
where fidelity matters.

### Use

- Requires the `self4096` AIR artifact next to `self` and `cross` in
  `ANIMA_XDNA_AIR_ATTENTION_DIR`, as for 1024×1024 AIR BF16, plus the usual
  INT8 environment (the INT8 profile already requires
  `ANIMA_XDNA_ATTENTION_BACKEND=air`).
- Set `ANIMA_XDNA_INT8_OVERLAP=0` to run the sequential schedule.
- Existing installs need the new code and `self4096` copied in; this change
  does not modify an installed ComfyUI copy.

The private `implementation-int8-1024.zip` archive has 46 members, 23,372,218
bytes and SHA-256
`d232b98f2f224d823e36032f07987270d742ef792dab069bcd4e756f4daf1fcc`. It pins
the measurement script (SHA-256
`c99814364920317ed3e6b1d687b5281bf82447c34b0608e7472f78c75e4420c2`), the
overlap probe (SHA-256
`a946879bdf303efcb1eead54289d8498db8e0fafc5cf71c703d857f2c8d026fa`),
console logs, result/memory traces, latents and PNGs, without model weights,
and is not committed. Keep paths and captures local.

**Limits.** One machine, seed and prompt; two to three runs per setting. No
CFG > 1, LoRA, CPU-only or HTTP/UI 1024×1024 measurement. The BF16 baseline
is one cold run. Separate processes may differ by thermal state or
background load, so the roughly 10% gain is a measured range, not a bound.

## AIR attention overlap at 1024x1024 (2026-11-17)

**Result.** In the overlapped INT8 1024×1024 schedule, AIR attention tiles now
alternate with the attention output projection on the NPU, and AIR's host
work runs behind the next NPU job. Warm sampling was **21.2–22.7 s** (three
warm prompts in two fresh processes), against 23.4–24.8 s for the previous
overlapped schedule and 25.5 s for that schedule re-measured in the same
session. Against the sequential schedule (25.9–27.6 s warm), mean warm
sampling is about 18% lower. Exposed AIR time per warm prompt fell from
10.2–11.1 s to 6.9–7.8 s. All 1024×1024 latents remain bitwise identical
(`0107a682…`), and 512×512 is unchanged. Evidence:
[`evidence/int8-1024-air-overlap.json`](evidence/int8-1024-air-overlap.json).

### Where AIR time went

A private probe of one AIR call with random BF16 inputs (10 threads) split
the time like this:

| Part (ms per call) | Self, 4096 keys | Cross, 512 keys |
|---|---:|---:|
| Whole call | 62.3 | 19.8 |
| Kernel, four 1024-row tiles | 46.65 | 11.44 |
| Finiteness checks (inputs + output) | 4.48 + 4.44 | 1.84 + 2.49 |
| Query layout and copies into/out of the buffers | 4.45 | not split |
| Host total (whole call minus kernel) | ≈15.6 | ≈8.4 |

Over 112 block calls per prompt, the kernels alone take about 5.2 s (self)
plus 1.3 s (cross), and the host part about 2.7 s, all of it with the NPU idle.

A second probe launched an AIR tile and an INT8 `proj_out` GEMM on separate
hardware contexts at the same time. Together they took 12.53 ms, against
13.12 ms back to back and 10.96 ms for the AIR tile alone, so the NPU does
not run them concurrently to any useful degree. The schedule therefore keeps
one NPU job in flight and hides host work, not NPU work.

### Design

- **Resident AIR buffers.** Each AIR runner allocates its query tiles, K/V and
  two output slots once as XRT buffer objects mapped as BF16 tensors. The
  host-side Q/K/V preparation writes straight into them, so the staging copies
  disappear. `start(tile, slot, upload_kv)` syncs K/V (first tile only) and the
  query tile, then launches without waiting. `finish` waits and syncs the output
  slot back. The buffers take about 56 MB (self) and 28 MB (cross) and replace
  the 40 MB and 12 MB sequential buffer sets, which are released.
- **Schedule.** After the tiled QKV phase, the NPU order per block is `air0,
  air1, out0, air2, out1, air3, out2, out3`, the same two-stage order as the
  MLP. Each finished AIR tile is quantized behind the next job, before AIR
  writes that output slot again. Each `out` job's gated residual also runs
  behind the next job. The `out` launch must consume its own tile's
  quantization; the code asserts this. If host work fails mid-schedule, the
  job in flight is waited for before the error propagates.
- **Finiteness.** The overlapped path drops AIR's separate finiteness passes.
  The fused Q/K/V preparation already rejects non-finite Q/K/V, and the
  head-major quantization of the AIR output rejects any non-finite value with
  an error. The verified first prompt still uses the sequential AIR call with
  its checks, and so does 512×512.

The gate is unchanged: overlap runs when `ANIMA_XDNA_INT8_OVERLAP` is not `0`
(default `1`), only for tiled blocks, and only after the four verified
forwards.

### Measurement

The setup matched the previous section: a fresh standalone ComfyUI process
per variant with the real nodes, **Load Anima XDNA (Cache-backed)**, Turbo
V1.1, seed `700755787614899`, four Euler/simple steps, CFG 1,
`int8-attn-l1k64-nq8pp` and AIR `nq8pp`. To separate code from machine state,
the previous commit was re-measured in the same session from an export of
that commit.

| Variant | Sampling s (run 0 / 1 / 2) | Warm block s | Latent |
|---|---:|---:|---|
| AIR overlap, process A | 54.55 / 21.34 / 22.66 | 20.91 / 22.22 | `0107a682…` |
| AIR overlap, process B | 52.28 / 21.22 | 20.78 | `0107a682…` |
| Previous overlap, re-measured | 52.13 / 25.54 | 25.07 | `0107a682…` |
| Previous overlap, previous section | 49.04 / 23.43 / 24.80 | 22.96 / 24.32 | `0107a682…` |

The cold first prompt was 2–5 s slower in every process measured this
session, including the previous commit (52.1 s), so that shift comes from
machine state, not this change. The first prompt runs mostly the sequential
verified path, so it is not expected to gain much.

Exposed NPU wait per warm prompt (s):

| Stage | AIR overlap | Previous overlap |
|---|---:|---:|
| Self-attention AIR | 5.55–6.35 | 7.47–8.10 |
| Cross-attention AIR | 1.31–1.41 | 2.52–2.95 |
| Attention output projections | 1.24–1.39 | 0.83–0.95 |
| Sum | 8.10–9.15 | 11.02–11.94 |

The output projections now expose more wait, because less host work sits
behind each `out` job. The net attention saving is about 2–4 s per prompt.
Host work hidden behind AIR in a warm prompt was 0.15 s (self) and 0.19 s
(cross); host work hidden behind the output projections was 0.25 s and
0.19 s. Exposed AIR time is now within 0.4–1.3 s of the probe's kernel-only
time (6.5 s). What remains is mostly the per-tile buffer syncs and launch.

Sampling-phase memory peaks were unchanged within noise. In process A, the
cold run peaked at 11.81 GiB working set and 10.29 GiB private, with
4.87 GiB minimum available. Warm runs peaked at 10.35 GiB, 9.69 GiB and
6.32 GiB. The re-measured previous commit gave 11.82 / 10.37 / 4.86 GiB cold
and 10.75 / 9.68 / 5.94 GiB warm.

At 512×512 the overlap does not apply. One process gave 15.29 / 5.64 s
sampling (previous: 14.87 / 5.57 s), latent `4e4de447…` bitwise identical,
and 8.01 / 7.05 GiB private peaks (previous: 8.00 / 7.03 GiB).

### Use and reproduction

No new setting: `ANIMA_XDNA_INT8_OVERLAP=0` still selects the sequential
schedule. As before, 1024×1024 needs `self4096` beside `self` and `cross`, and
an installed ComfyUI copy needs the new code copied in.

The private `implementation-air-overlap.zip` archive has 35 members, 17,470,236
bytes and SHA-256
`0fa4606d28534ae073c65f504e3903ac1859d17f173ba877e8dd50c7d3058542`. It pins:

- the code patch against the previous commit;
- the unchanged measurement script (SHA-256
  `c99814364920317ed3e6b1d687b5281bf82447c34b0608e7472f78c75e4420c2`);
- the AIR probes (SHA-256
  `40867cfaa994ccad14d655ff3de85a10056a6c49f804b7b1782fccbad8b22cb2` and
  `8d8a1390b1eb3aab7ecbf2086ab6d8fb305e67509ea39e89d1a9b2bf601dd95e`);
- the concurrency probe (SHA-256
  `45b0ce18372ccaaa5ef9de633da515e978cb56e9975bf5aae17bb33f326e0b64`);
- console logs, result and memory traces, latents and PNGs.

It contains no model weights and is not committed. Keep paths and captures
local.

**Limits.** One machine, seed and prompt; one to three warm runs per variant.
No CFG > 1, LoRA or HTTP/UI measurement. Warm times of the same code varied
by up to 2.1 s between runs and processes, so the gain is a measured range,
not a bound. Ideas not tried: caching cross-attention K/V per
block (the cross QKV projection recomputes the context K/V for every tile)
and fewer per-tile buffer syncs.

## Comfy Desktop CPU/NPU integration (2026-11-18)

**Scope.** Comfy Desktop 1.1.9 launched the existing ComfyUI 0.38.0
(`170594057a22673349ddf0a3d88624b7fa5865bb`) Git installation with frontend
1.53.10, Python 3.13.9 and PyTorch 2.14.1+cpu. The Anima runtime was unchanged
from `0e115695c8373186463036629ad7477b6c8dbde4`. This validates Desktop's
tracked-instance integration, not an upgrade to Desktop's bundled backend
or Python. The existing GPU instance and command-line launchers were retained.

**Configuration.** Desktop's Add Existing Instance action registered the
existing installation and external XDNA virtual environment. Startup Args
explicitly included `--cpu`, loopback listening, `--preview-method none`
and `--cache-classic`. Instance environment variables reproduced the
`int8-attn-l1k64-nq8pp` launcher, including host AdaLN, 10 threads, AIR
`self4096` and the BF16/clfix Qwen Image VAE. Desktop generated its own
model-path YAML and used the existing shared model/input/output directories.
No GPU backend, runtime code modification or NPU power-mode change was needed.
See the [setup guide](comfy-desktop.md) for the complete settings.

**Validation.** The actual Desktop-launched Python process and
`/system_stats` both confirmed CPU mode and the intended interpreter.
The runtime log confirmed INT8/AIR hooks, cache-backed block-parameter
omission, 4096-token AIR execution and successful first-prompt INT8 checks.
The following prompts used Anima Turbo V1.1, Load Anima XDNA (Cache-backed),
batch 1, four Euler/simple steps and CFG 1:

| Submission | Resolution | Server execution time | Match to prior launcher output |
|---|---|---:|---|
| API, first prompt in the process | 1024x1024 | 74.892 s | Exact latent and RGB |
| API, resident runtime | 1024x1024 | 26.041 s | Exact latent and RGB |
| API, resolution regression | 512x512 | 7.092 s | Exact latent and RGB |
| Embedded Desktop frontend, `app.queuePrompt` | 1024x1024 | 27.977 s | Exact latent and RGB |

Each row ran the sampler rather than returning a cached sampler result.
The embedded frontend loaded the cache-backed node, submitted the workflow,
and displayed its decoded image. A separate 1024x1024 UI workflow was saved
without replacing existing workflows.

Times come from ComfyUI history's `execution_start`/`execution_success`
timestamps and include VAE decoding and image/latent saving, but not Desktop
startup or time spent opening the UI. These are individual functional checks,
not a controlled speed comparison with the previously observed 33-second
command-line runs. Do not attribute the timing difference to Desktop.
There was no 1024x1024 CPU-only benchmark. Desktop-specific LoRA and
other-model validation were not part of this check. Exact output parity
refers to the same experimental INT8/AIR profile, not standard BF16 quality.

Compact hashes and settings are in
[`evidence/comfy-desktop-integration.json`](evidence/comfy-desktop-integration.json).
The local API harness, frontend submission script and result collector are
pinned there by SHA-256. Machine paths, logs, workflow captures, latents and
screenshots remain local and are not committed.

## One-shot Windows installer validation (2026-11-23)

**Scope.** `tools/install_windows.ps1 -RuntimeProfile int8` built a separate,
new installation on the same machine as the Desktop record above. It used
Python 3.13.9 from python.org, ComfyUI
`170594057a22673349ddf0a3d88624b7fa5865bb` with the installer's startup patch,
PyTorch 2.14.1+cpu, the XRT SDK 2.21.75 and the alpha.3 runtime bundle
(`anima-xdna-int8-runtime-0.2.0-alpha.3-win-x64.zip`, SHA-256
`d5d98af3f8b6264ccd3a903581fe76a70223bafbb9692ef8e6c3bfd93aeb9d6f`), supplied
locally with `-RuntimeBundlePath` before the release existed. The four
toolchain wheels came from a local `-WheelDirectory` at the versions in
`tools/windows-cp313-constraints.txt`. Three were the published upstream
wheels; the validated `mlir-air` nightly is no longer published upstream, so
it was repacked from the validated environment's installed files. This
validates the installer with these inputs, not wheel availability for other
users. The existing deployed installation, its Desktop instance and models
were not modified; `-ModelsDirectory` pointed to the existing model root.

**Installer result.** The final run reused the ComfyUI checkout and virtual
environment from an earlier interrupted run and exited with code 0. The probe
reported target `npu2` and runtime `xrt`, and the `--quick-test-for-ci` load
reported the installer-written `xdna-runtime\anima-xdna.json`. That file
contains only the profile, XRT SDK path and a relative Triton cache directory.

**Generation parity.** The server was started as Desktop starts it, with
`main.py --cpu --listen 127.0.0.1 --preview-method none --cache-classic` and
without `XRT_DEV_DIR`, `PYTHONUTF8` or any `ANIMA_XDNA_*` variable. The
custom node applied the configuration file. The Triton cache started empty
and compiled without `PYTHONUTF8`. The local API harness used Anima Turbo
V1.1, Load Anima XDNA (Cache-backed), batch 1, four Euler/simple steps and
CFG 1:

| Prompt | Resolution | Server time, run 1 | Server time, run 2 | Match to Desktop record |
|---|---|---:|---:|---|
| First prompt in the process (run 1), new seed (run 2) | 1024x1024 | 78.37 s | 59.16 s | Exact latent and RGB |
| Resident runtime | 1024x1024 | 59.27 s | 59.11 s | Exact latent and RGB |
| Resolution regression | 512x512 | 12.55 s | 13.06 s | Exact latent and RGB |

The two runs were in one server process. The run 1 first prompt includes the
Triton compilation and first-prompt INT8 checks. The new installation was not
registered in Comfy Desktop for this check; the server command matches the
Startup Args documented in the [setup guide](comfy-desktop.md).

**Timing.** These times are much slower than the Desktop record
(26.0 s at 1024x1024 and 7.1 s at 512x512 for the resident runtime). Warm
1024x1024 sampling ran at about 13.3 s/it. The configuration file is not the
cause: restarting the same installation with the eleven explicit Desktop
variables, differing only in a separate Triton cache, gave 14.1 s/it,
62.88 s at 1024x1024 and 13.48 s at 512x512, with the same output hashes. The
runtime bundle payload, host DLLs and Python package versions were identical
to the Desktop-validated installation. The cause was not identified.
During one 1024x1024 sampling run, about 1.6–3.4 GB of memory was available
and the disk read about 230–280 MB/s for about 16 s, which is consistent with
memory pressure from other running applications but was not confirmed. The
Desktop-validated installation was not rerun for a same-day comparison. No
NPU power-mode or other system setting was changed, and there was no
1024x1024 CPU-only run.

Compact hashes and settings are in
[`evidence/one-shot-installer-validation.json`](evidence/one-shot-installer-validation.json).
Machine paths, logs, latents and images remain local and are not committed.

## Anima 768x768 by zero-padding the tail tile (2026-12-01)

**Result.** The runtime now accepts a 768×768 latent (`[1,16,1,96,96]`,
2304 image tokens) with baseline attention, with experimental AIR attention
that has a new `self2304` artifact, and with the experimental INT8 profile
that has the same artifact. In fresh ComfyUI processes (Turbo V1.1, four
Euler/simple steps, CFG 1), warm INT8 sampling took **20.4 s**, against
**31.7–32.1 s** for INT8 at 1024×1024 in the same session. AIR BF16 took
76.2 s on its second prompt and baseline attention took 192.5 s on its only
prompt. The 512×512 chain errors are exactly equal to the repository head,
and the 1024×1024 INT8 latent is bitwise identical to the
[earlier record](#int8-at-1024x1024-with-hostnpu-overlap-2026-11-17). This
session ran on battery power and was slower than the earlier sections (see
[Conditions](#conditions)). Evidence:
[`evidence/anima-768-padded-tail.json`](evidence/anima-768-padded-tail.json).

### Design

2304 tokens are two full 1024-token tiles and a 256-token tail. Instead of
compiling 256-row kernels, the runtime zero-pads the tail to a full tile and
drops the padded part afterwards, so every kernel and resident weight of the
512×512 path is reused:

- **Rows.** A padded Linear or query row only adds an output row, which is
  sliced off. The real rows are computed exactly as before.
- **Reduction dimension.** Padding an inner dimension (the baseline AV
  product over the last key tile) adds exact zero products.
- **Columns.** Padded output columns (the baseline QK scores of the last key
  tile) are sliced off before scale, mask and softmax, so the softmax sees
  exactly the 2304 real keys.
- **AIR keys.** The AIR kernel's online softmax runs over every compiled key,
  so zero keys would receive probability mass. Keys therefore cannot be
  padded: self-attention uses a dedicated `self2304` artifact (2304 keys,
  36 key tiles of 64) from the existing generator. Its three 1024-query
  dispatches share resident K/V, and the last one zero-pads its 256 real
  queries and drops the 768 padded output rows. Cross-attention uses the
  unchanged 512-key `cross` artifact.
- **INT8.** The INT8 GEMMs and fused host kernels keep their 1024-row shape.
  A tail activation is padded with zero values and unit scales, because the
  fused kernels reject non-positive scales. The 256-row entry and exit use a
  separately sized `FusedIO` instance, and the host/NPU overlap schedule is
  unchanged.

The padded tile does a full tile of Linear work for 256 real rows, so
768×768 Linear time is about 3/4, not 9/16, of 1024×1024 (see the profile
below). Dispatches per block:

| Path | 768×768 | 1024×1024 |
|---|---:|---:|
| Baseline attention (chain) | 51 | 76 |
| AIR BF16 (chain) | 33 | 44 |
| INT8 profile (ComfyUI) | 24 | 32 |

Other token counts are still rejected with explicit errors. The AIR warning
names the resolution and says that the last query tile is zero-padded.

### Conditions

All measurements ran on the Ryzen AI 9 365 with 23.6 GiB of memory, on
battery power with the Balanced power scheme, using production Python 3.13.9
and PyTorch 2.14.1+cpu with 10 threads. The device was slower than in the
earlier sections: the same one-block AIR stage profile at 4096 tokens took
822.5 ms against 639.8 ms in the
[AIR 4096-key section](#air-attention-at-4096-keys-for-1024x1024-2026-11-16),
and warm INT8 1024×1024 sampling took 31.7–32.1 s against 21.2–22.7 s in the
[AIR overlap section](#air-attention-overlap-at-1024x1024-2026-11-17).
Compare the 768×768 times only with the same-session references below.

### Hardware chain validation (Base v1.0, synthetic input)

All runs use `--image-tokens 2304`, the deterministic synthetic seed-0 input
and a verified weight-cache hit. Block ranges are end-exclusive, and all runs
passed their gates:

| Run | Dispatches | Cached runs | Worst block NRMS | Final NRMS | Gates (block/final) |
|---|---:|---|---:|---:|---|
| AIR, blocks 0-1 | 33 | 599.0 and 602.7 ms | 0.217% | 0.217% | 5% / 2% |
| AIR, blocks 0-28 | 924 | 17.78 and 18.36 s | 1.859% (block 26) | 1.847% (block 27) | 5% / 2% |
| Baseline attention, blocks 0-28 | 1,428 | 38.80 s (one run) | 1.736% (block 26) | 1.724% (block 27) | 5% / 5% |

The largest absolute error is 0.328 for AIR at blocks 26 and 27, and 0.258
and 0.266 for the baseline. The AIR runs are 2.11× (18.36 s) and 2.18×
(17.78 s) faster than the baseline run. AIR blocks take 626.1–680.8 ms,
baseline blocks 1,341–1,474 ms. The populate/validate step took 95.3 s and
the CPU oracle 59.9 s (123.4 s and 59.6 s with baseline attention). Per
28-block pass:

| Counter | Baseline attention | AIR |
|---|---:|---:|
| H2D staging | 23.34 GB | 4.43 GB |
| D2H staging | 41.57 GB | 11.10 GB |
| Host operations | 5,853.9 ms | 1,511.4 ms |
| Resident hits | 1,764 | 1,092 |

AIR made no allocation; its host copy was 124.3 ms and its cache sync
153.8 ms.

**Stage profile.** One-block `--profile` AIR runs in stage wall milliseconds,
at 2304 tokens and, as a same-session reference, at 4096 tokens:

| Group | 2304 tokens | 4096 tokens |
|---|---:|---:|
| Self-attention, AIR | 48.8 (3 dispatches) | 105.1 (4) |
| Cross-attention, AIR | 32.0 (3) | 31.2 (4) |
| Linear and FFN, NPU | 469.8 (27) | 604.1 (36) |
| Other host | 45.4 | 80.8 |
| **Block wall** | 602.3 | 822.5 |

The 4096-token NRMS was 0.19%, as in the earlier section.

**512×512 regression.** The AIR chain at 1024 tokens (Base v1.0, synthetic
input, blocks 0-4, both gates set to 1.0) ran twice from an export of the
repository head `6150d6e529abc13e616c58f3f52ade48942378ed` and twice from the
working tree. Every run took 11 dispatches per block (44 in total), and the
per-block max_abs, mean_abs, RMS, reference RMS and NRMS were exactly equal
in both pairs; the worst is block 3 with NRMS 0.8475% (max_abs 0.0547). The
cached runs took 775.5 and 777.2 ms for the head and 749.5 and 748.3 ms for
the working tree.

### ComfyUI generation (Turbo V1.1)

Each variant ran in a fresh standalone Python process that called the real
ComfyUI 0.38.0 (`170594057a22`) nodes directly, not through the HTTP prompt
executor: **Load Anima XDNA (Cache-backed)** with Turbo V1.1, the prompts of
the earlier sections, `EmptyCosmosLatentVideo` 768×768 with length 1, seed
700755787614899 for every prompt, four Euler/simple steps and CFG 1. INT8
used `int8-attn-l1k64-nq8pp`, host AdaLN and the BF16 channels-last/clfix
VAE; AIR BF16 and baseline attention used the default VAE decode. Every run
passed with no observer error and no runtime error.

| Variant | Loader | Sampling (run 0 / 1 / 2) | Decode | Dispatches per forward |
|---|---:|---|---|---:|
| INT8, 768×768 | 11.85 s | 48.02 / 20.40 / 20.44 s | 3.79 / 3.25 / 3.26 s | 672 |
| INT8, 1024×1024 (reference) | 13.59 s | 76.11 / 32.09 / 31.66 s | 9.69 / 8.90 / 9.06 s | 896 |
| AIR BF16, 768×768 | 15.39 s | 82.81 / 76.16 s | 12.12 / 11.05 s | 924 |
| Baseline attention, 768×768 | 16.01 s | 192.52 s | 12.09 s | 1,428 |

- Run 0 decode includes loading the VAE.
- **INT8.** The three latents (`0e1759f1…`) and images are bitwise identical.
  The first forward took 16.94 s (the checked sequential path) and warm
  forwards 4.97–5.05 s. Per forward: 2,980,052,992 H2D and 9,160,359,936 D2H
  staging bytes and 840 resident hits. In the second prompt, AIR
  self-attention took 4.03 s and cross-attention 1.69 s (8.52 s and 2.21 s at
  1024×1024), and 2.60 s of host work ran hidden behind NPU jobs (for
  example 0.77 s of attn1 QKV preparation), so the host/NPU overlap schedule
  is active on the tiled 768×768 path.
- **INT8 1024×1024.** The latent `0107a682…` is bitwise identical to the
  earlier record, so the change leaves the 4096-token INT8 path unchanged.
- **AIR BF16.** Both latents (`6281c72c…`) are identical. The first forward
  took 24.20 s and the last 18.89 s, with 4.43 GB H2D and 11.10 GB D2H
  staging and 1,092 resident hits per forward.
- **Baseline attention.** The first forward took 58.11 s and the last
  44.53 s, with 23.34 GB H2D and 41.57 GB D2H staging and 1,764 resident hits
  per forward.

Memory during sampling (GiB, sampled every 0.1–0.2 s):

| Metric | INT8 cold | INT8 warm | INT8 1024×1024 cold / warm | AIR BF16 | Baseline |
|---|---:|---:|---:|---:|---:|
| Peak working set | 10.48 | 9.63 | 11.72 / 10.34 | 11.45–11.93 | 12.52 |
| Peak private bytes | 8.49 | 7.65 | 10.33 / 9.67 | 9.44–9.95 | 10.74 |
| Minimum system available | 4.79 | 5.64 | 3.57 / 4.96 | 3.27–3.70 | 2.92 |

The decode peaks were 12.21 GiB working set with 2.98 GiB available for AIR
BF16 and 12.99 GiB with 2.50 GiB available for baseline attention.

**Quality.** Over the decoded 768×768×3 8-bit RGB pixels of run 0 (NRMS
relative to the reference image RMS):

| Comparison | RGB MAE | RGB NRMS | PSNR | Identical pixels | Latent NRMS |
|---|---:|---:|---:|---:|---:|
| AIR BF16 vs baseline attention | 16.92/255 | 16.74% | 17.69 dB | 0.53% | 30.09% |
| INT8 vs AIR BF16 | 21.78/255 | 20.61% | 15.89 dB | 0.50% | 39.14% |
| INT8 vs baseline attention | 21.51/255 | 19.72% | 16.27 dB | not recorded | not recorded |

For context, AIR against baseline attention was MAE 15.975/255 (latent NRMS
29.035%) at 512×512 and 22.1/255 at 1024×1024, and INT8 against AIR BF16 was
24.32/255 at 1024×1024; seeds and resolutions differ, so these are not
directly comparable. A visual check of the three images found each coherent,
with no tile seams or padding artifacts at the tile boundaries: the
composition matches and details differ. Neither AIR nor INT8 is
quality-equivalent to baseline attention.

### Use

- **Baseline attention.** Needs only the updated code.
- **AIR BF16 and INT8.** Put `self2304\` (with `aie.elf` and
  `manifest.json`) next to `self\` and `cross\` in the directory that
  `ANIMA_XDNA_AIR_ATTENTION_DIR` names. A 768×768 prompt without it raises an
  error when the runner opens; 512×512 and 1024×1024 do not need it. The
  generator records an absolute `elf_path`. When you copy the artifact, set
  it to `aie.elf`, as in the bundled manifests (a relative path resolves
  beside the manifest), and keep the manifest UTF-8 without BOM.
- **Runtime bundle.** The alpha.3 INT8 runtime bundle and its installer do
  not include `self2304`; add it to `xdna-runtime\air-attention-nq8pp\` by
  hand. The installer copies files individually and leaves an added
  `self2304` in place. The alpha.4 bundle and installer include it; see the
  [alpha.4 record](#768x768-in-comfy-desktop-and-the-alpha4-runtime-bundle-2026-12-03).
- **Existing installs.** Python must import the updated `anima_xdna_poc` and
  custom node; an older copy rejects 768×768 with an unsupported-shape error.
  This change does not modify an installed copy.

### Reproduction

Set placeholders only in the current shell; do not commit paths or captures.
`$compilerPython`, `$python`, `$repo`, `$airUpstream`, `$airDir`,
`$checkpoint` and `$scratch` are as in the reproduction of the
[AIR 4096-key section](#air-attention-at-4096-keys-for-1024x1024-2026-11-16):

```powershell
$env:XRT_DEV_DIR = "<XRT_SDK_DIR>"
$env:TRITON_CACHE_DIR = "<TRITON_CACHE_DIR>"
Set-Location $repo
$chainMain = 'import sys; from anima_xdna_poc.cli import chain_main; sys.exit(chain_main(sys.argv[1:]))'

# 1. Build self2304 (about 51 s).
& $compilerPython -m examples.air_attention --keys 2304 --schedule nq8pp `
  --parallel-heads 2 --source-dir $airUpstream --work-dir "$airDir\self2304"

# 2. AIR chain: all 28 blocks, then one-block stage profiles at 2304 and 4096 tokens.
$env:ANIMA_XDNA_AIR_ATTENTION_DIR = $airDir
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'air'
& $python -c $chainMain $checkpoint --image-tokens 2304 --max-final-nrms 0.02
foreach ($tokens in 2304, 4096) {
  & $python -c $chainMain $checkpoint --image-tokens $tokens --start-block 0 `
    --end-block 1 --max-final-nrms 0.02 --profile
}

# 3. Baseline-attention chain.
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'baseline'
& $python -c $chainMain $checkpoint --image-tokens 2304 --runs 1

# 4. 512x512 regression: the head export and the working tree, same arguments.
git -C $repo archive --format=zip --output "$scratch\head.zip" 6150d6e529abc13e616c58f3f52ade48942378ed
Expand-Archive "$scratch\head.zip" "$scratch\head"
$regression = '--image-tokens', '1024', '--start-block', '0', '--end-block', '4',
  '--warmups', '0', '--runs', '1', '--max-block-nrms', '1', '--max-final-nrms', '1'
$env:ANIMA_XDNA_ATTENTION_BACKEND = 'air'
foreach ($root in "$scratch\head", $repo) {
  Set-Location $root
  & $python -c $chainMain $checkpoint @regression
}
```

Run the step 4 loop twice and compare the printed per-block errors. The
ComfyUI runs used a private driver (`measure_768.py`, SHA-256
`c795019608072c755fd126d6424ae0c6e0537b63fb879eb12d341de31efcaa1e`) that
puts the working tree first on `sys.path`, sets the backend environment of
each variant, calls the nodes above in one process per variant, saves each
latent and PNG, and samples process and system memory on a background thread.
The driver, its results and the images are not committed.

### Limits

- **Scope.** One machine, seed and prompt, on battery power; there is no
  statistical claim. The baseline chain and the baseline ComfyUI prompt ran
  once each.
- **Inputs.** The chain used the synthetic input; there is no real captured
  2304-token fixture.
- **Not run at 768×768.** CFG > 1, Base in ComfyUI, LoRA, the HTTP/UI prompt
  executor and Comfy Desktop.
- **Schedule.** Only the `nq8pp` `self2304` artifact was built and tested.
- **Cost of padding.** The tail tile spends a full tile of Linear and query
  work on 256 real rows. Dedicated 256-row kernels were not attempted.

## Base v1.0 at 1024x1024: 30, 24 and 20 Euler steps (2026-12-01)

Reducing only the step count cut median warm **sampling** time by 20.0%
at 24 steps and 33.0% at 20 steps versus the 30-step control. This is
the cache-backed Base model at CFG 2 on XDNA 2, not the four-step Turbo
workload. No runtime or workflow defaults changed.

| Euler steps | XDNA chain evaluations per image | Median sampler (s) | Median VAE decode (s) |
|---:|---:|---:|---:|
| 30 | 60 | 341.41 | 5.77 |
| 24 | 48 | 273.10 | 6.20 |
| 20 | 40 | 228.84 | 5.99 |

Use `LoadAnimaXDNACache` with the Base v1.0 checkpoint, `int8-attn-l1k64-nq8pp`,
4096-key AIR self-attention and host/NPU overlap. Keep the two prompts in the
[evidence JSON](evidence/base-1024-step-sweep.json), Qwen encoder/VAE,
1024x1024 latent (batch 1), Euler/simple, CFG 2 and denoise 1 fixed. Do not
apply CFG Override or sampler caching. In one standalone ComfyUI node process,
run and decode a separate five-step warm-up first: the initial four wrapper
forwards check INT8 boundaries without overlap. Then run all three step counts
per seed in the order recorded in the JSON. Each measured sample had positive
`attn1.air_hidden_host_ms` and two `chain_runs` per step.

Medians use three seeds, one image per seed and setting. Sampling excludes
model loading, text encoding, VAE decode and PNG saving. Every same-seed
comparison was faster at fewer steps, but the 30-step controls ranged from
320.48 to 342.37 s. The nine original PNGs are kept outside Git.

**Quality.** The user compared the PNGs visually: against 30 steps, 24 and
20 steps differ in fine detail but keep the basic quality, and 24 and 20
steps could not be told apart. This is one viewer, three seeds and one
prompt. Decoded 8-bit RGB differences between same-seed images, as ranges
over the three seeds:

| Same-seed pair | RGB MAE (/255) | PSNR (dB) |
|---|---:|---:|
| 30 vs 24 | 3.93–5.77 | 26.72–30.84 |
| 30 vs 20 | 6.94–9.14 | 23.58–26.55 |
| 24 vs 20 | 4.71–5.82 | 26.82–29.29 |

By pixels, 30 vs 20 is the largest difference, but 24 vs 20 is about as
large as 30 vs 24: pixel differences do not single out the pair the viewer
found identical. They are recorded only as a scale for later comparisons.

## Base v1.0 at 1024x1024: LazyCache at 20 Euler steps (2026-12-01)

Applying ComfyUI's LazyCache node to the 20-step workload of the
[step-count sweep](#base-v10-at-1024x1024-30-24-and-20-euler-steps-2026-12-01)
cut median warm **sampling** time by 40.0%, 50.0% and 55.1% at reuse
thresholds 0.1, 0.2 and 0.3 versus the 20-step control without LazyCache.
A skipped step reuses the output change (denoised minus input) of the last
evaluated step instead of running the model for either CFG branch, so time
fell in proportion to the evaluated steps: 11.32–11.38 s per evaluated step
in every run. The user rejected all three thresholds for quality, so
LazyCache is not adopted. No runtime or workflow defaults changed.

| LazyCache reuse threshold | Skipped of 20 steps, per seed | XDNA chain evaluations per image | Median sampler (s) | Median VAE decode (s) |
|---|---:|---:|---:|---:|
| none (control) | 0, 0, 0 | 40 | 227.27 | 5.82 |
| 0.1 | 8, 8, 9 | 24, 24, 22 | 136.29 | 5.86 |
| 0.2 | 10, 10, 10 | 20 | 113.60 | 5.77 |
| 0.3 | 11, 11, 11 | 18 | 102.05 | 5.82 |

Keep everything from the step-count sweep at 20 steps (model, profile, AIR
attention with overlap, prompts, latent, Euler/simple, CFG 2, denoise 1 and
seeds; see the [evidence JSON](evidence/base-1024-lazycache-sweep.json))
with two differences. Each LazyCache run applies the stock node from
`comfy_extras/nodes_easycache.py` of ComfyUI 0.38.0 to a clone of the
cache-backed MODEL with `start_percent` 0.15, `end_percent` 0.95 and
`verbose` off; controls sample a plain clone. The separate warm-up is a full
20-step control. Seeds and thresholds ran in the order recorded in the JSON.

LazyCache acts only on steps whose sigma is at most its start sigma
(0.944444) and above its end sigma (0.136364). With the shift-3 flow sigmas
of the simple scheduler these are steps 5–19: in float32, step 4's sigma is
one unit in the last place above the start sigma and step 20's equals the
end sigma. Step 5 is always evaluated to relate output change to input
change, so steps 6–19 are the candidates. For each candidate LazyCache adds
an estimate of the relative output change since the last evaluated step to
a running sum, skips the step while the sum stays below the threshold, and
resets the sum when it evaluates a step; higher thresholds therefore skip
more. Two extra predict-noise wrappers, registered outside and inside
LazyCache's, recorded which steps reached the model. In every run the
skipped steps lay in the window, each saved two `chain_runs` (both CFG
branches), and LazyCache's log reported the same count.

The three controls produced PNGs bit-identical to the 20-step images of the
step-count sweep and sampled 0.5–0.7% faster than there (227.24–227.55 s
versus 228.45–228.91 s). Medians use three seeds, one image per seed and
setting. Sampling excludes model loading, text encoding, VAE decode and PNG
saving. The twelve original PNGs are kept outside Git.

**Quality.** The user compared the PNGs visually and accepted none of the
thresholds: already at 0.1, outlines are blurred and the images look
unfinished, a severe loss of quality. This is one viewer, three seeds and
one prompt. Decoded 8-bit RGB differences from the same-seed control, as
ranges over the three seeds:

| LazyCache reuse threshold | RGB MAE vs control (/255) | PSNR vs control (dB) |
|---|---:|---:|
| 0.1 | 13.72–18.91 | 19.36–21.91 |
| 0.2 | 17.88–21.43 | 18.36–19.90 |
| 0.3 | 21.67–25.70 | 16.92–18.35 |

Every LazyCache image departs further from its 20-step control than the
20-step images departed from 30 steps (MAE 6.94–9.14 in the step-count
sweep). This measures departure from the control, not quality. So far the
accepted images were within MAE 9.14 of their reference and the rejected
ones at least 13.72 away; with one viewer and one prompt, this is a scale,
not a threshold.

## Base v1.0 at 1024x1024: CFG 1 late in 20 Euler steps (2026-12-01)

Running the last 6, 10 or 14 of the 20 steps of the
[step-count sweep](#base-v10-at-1024x1024-30-24-and-20-euler-steps-2026-12-01)
at CFG 1 instead of 2 cut median warm **sampling** time by 14.9%, 24.8% and
34.8% versus the 20-step CFG 2 control. At CFG 1 ComfyUI evaluates only the
positive prompt, so such a step runs one XDNA chain instead of two, and time
followed the chain count: 5.71–5.76 s per chain evaluation in eleven of the
twelve runs. In those steps the negative prompt has no effect and guidance
toward the prompt is weaker. The user judged that all three keep the basic
quality; only CFG 1 in the last 14 steps showed subtle changes. No runtime or
workflow defaults changed.

| Steps at CFG 1 | XDNA chain evaluations per image | Median sampler (s) | Median VAE decode (s) |
|---|---:|---:|---:|
| none (control) | 40 | 228.63 | 5.79 |
| last 6 (15–20) | 34 | 194.53 | 5.69 |
| last 10 (11–20) | 30 | 171.82 | 5.88 |
| last 14 (7–20) | 26 | 149.09 | 5.85 |

Keep everything from the step-count sweep at 20 steps (model, profile, AIR
attention with overlap, prompts, latent, Euler/simple, CFG 2, denoise 1 and
seeds; see the [evidence JSON](evidence/base-1024-cfg-override-sweep.json))
with two differences. Each CFG 1 run applies the stock CFG Override node from
`comfy_extras/nodes_custom_sampler.py` of ComfyUI 0.38.0 to a clone of the
cache-backed MODEL with `cfg` 1.0, `end_percent` 1.0 and `start_percent`
0.675, 0.475 or 0.275; controls sample a plain clone. The separate warm-up is
a full 20-step control. Seeds and settings ran in the order recorded in the
JSON.

CFG Override replaces the sampler's CFG for each model call whose sigma lies
between the sigmas of `end_percent` and `start_percent`; `end_percent` 1.0
maps to sigma 0, so every step from the start onward is included. With the
shift-3 flow sigmas of the simple scheduler, step k has the sigma of percent
0.05(k−1). Each `start_percent` lies halfway between two steps, so float
rounding cannot move a boundary step: 0.675 bounds sigma at 0.590909 and
selects steps 15–20, 0.475 (0.768293) steps 11–20 and 0.275 (0.887755)
steps 7–20. With CFG exactly 1 and `disable_cfg1_optimization` unset,
ComfyUI's `sampling_function` drops the unconditional (negative-prompt)
branch, so the model runs one latent instead of the two-way CFG batch. Two
extra predict-noise wrappers, registered outside and inside CFG Override's,
recorded each step's sigma, the CFG the guider used and the `chain_runs` it
added: in every run the CFG 1 steps were exactly the intended ones and added
one `chain_runs` each, every other step two.

The three controls produced PNGs bit-identical to the 20-step images of the
step-count sweep and to the LazyCache controls. The first measured run, seed
700755787614899's control, took 221.04 s (5.53 s per chain evaluation):
3.3–3.5% faster than the other two controls here and 2.7–3.4% faster than the
six earlier 20-step controls (227.24–228.91 s); the cause was not identified.
Its same-seed reductions are therefore smaller (12.2%, 22.3% and 32.7%) than
for the other two seeds (14.6–15.0%, 24.5–25.0% and 34.8%). Medians use three
seeds, one image per seed and setting. Sampling excludes model loading, text
encoding, VAE decode and PNG saving. The twelve original PNGs are kept
outside Git.

**Quality.** The user compared the PNGs visually and judged that all three
settings keep the basic quality. Only CFG 1 in the last 14 steps showed subtle
changes, without breaking the image: in seed 20261201 a fine detail, whether
the mouth is open or closed, changed. This is one viewer, three seeds and one
prompt. Decoded 8-bit RGB differences from the same-seed control, as ranges
over the three seeds:

| Steps at CFG 1 | RGB MAE vs control (/255) | PSNR vs control (dB) |
|---|---:|---:|
| last 6 | 1.49–2.25 | 34.28–39.06 |
| last 10 | 2.55–3.29 | 31.76–34.62 |
| last 14 | 4.64–6.36 | 27.26–28.83 |

All three stay closer to their control than the accepted 20-step images were
to 30 steps (MAE 6.94–9.14) and far from the rejected LazyCache images (MAE
13.72 and above). This measures departure from the control, not quality: the
change the viewer noticed is in seed 20261201, whose last-14 image has the
lowest MAE of the three seeds (4.64).

## Base v1.0 at 1024x1024: first steps at 512x512 (2026-12-01)

Running the first 4, 6 or 10 of the 20 steps of the recommended setting at
512x512 and the rest at 1024x1024 cut warm **sampling** time by 24.9%, 30.6%
and 41.9% against the 1024x1024 control of seed 700755787614899: an XDNA
chain evaluation took 1.45–1.57 s at 512x512 instead of 5.29–5.77 s at
1024x1024. The user rejected all three splits: the differences are extreme
and every split shows a marked loss of quality. This two-stage method is not
adopted, and the sweep was stopped at the user's request after six of its
twelve measured runs. No runtime or workflow defaults changed.

| Seed | Steps at 512x512 | XDNA chain evaluations at 512 / 1024 | Sampler (s) | 512x512 stage (s) | 1024x1024 stage (s) |
|---|---|---:|---:|---:|---:|
| 700755787614899 | none (control) | 0 / 26 | 142.22 | – | – |
| 700755787614899 | 1–4 | 8 / 18 | 106.86 | 11.59 | 95.26 |
| 700755787614899 | 1–6 | 12 / 14 | 98.68 | 18.54 | 80.13 |
| 700755787614899 | 1–10 | 16 / 10 | 82.58 | 25.01 | 57.57 |
| 424242 | 1–4 | 8 / 18 | 116.02 | 12.51 | 103.50 |
| 424242 | 1–6 | 12 / 14 | 99.64 | 18.80 | 80.84 |

Every run, control included, used the recommended setting from the
[CFG Override sweep](#base-v10-at-1024x1024-cfg-1-late-in-20-euler-steps-2026-12-01):
its model, profile, AIR attention with overlap, prompts, Euler/simple, CFG 2
and 20 steps, with CFG Override (`cfg` 1.0, `start_percent` 0.275,
`end_percent` 1.0) so that steps 7–20 run at CFG 1; see the
[evidence JSON](evidence/base-1024-two-stage-sweep.json). The control is one
`KSampler` at 1024x1024. A two-stage run chains three stock ComfyUI 0.38.0
nodes: `KSamplerAdvanced` on an empty 512x512 latent with `start_at_step` 0,
`end_at_step` k and no leftover noise, which returns step k's x0 estimate
because ComfyUI then sets the final sigma to 0; `LatentUpscale` (bilinear,
crop disabled, under 1 ms) to 1024x1024; and a second `KSamplerAdvanced` with
the same seed from `start_at_step` k to the end. ComfyUI re-noises the
upscaled latent with the seed's 1024x1024 noise at step k+1's sigma
(0.923077, 0.875 or 0.75 for k 4, 6 or 10). Every run therefore makes the 20
model calls of one sigma schedule with 26 chain evaluations; only the latent
size of steps 1..k changes. Predict-noise wrappers confirmed each step's
sigma, effective CFG, latent width and chain evaluations in every run. The
separate warm-up was a two-stage run with k 6, so the 512x512 and 1024x1024
AIR runners were both open, in one process, before the first measured run.
Seeds and splits ran in the planned order recorded in the JSON until the
stop. No measured run logged an error or warning, and AIR host/NPU overlap
was active in each.

The control produced a PNG bit-identical to the same-seed last-14 image of
the CFG Override sweep, in 142.22 s instead of 148.69 s there. As with the
first measured run of that sweep, the first two runs here were faster: 5.47
and 5.29 s per 1024x1024 chain evaluation against 5.72–5.77 s in the later
runs; the cause was not identified. Against the recommended setting's
149.09 s median from the CFG Override sweep, the five two-stage runs took
22.2–28.3% (k 4), 33.2–33.8% (k 6) and 44.6% (k 10) less sampling time.
Sampling excludes model loading, text encoding, VAE decode and PNG saving.
The six PNGs are kept outside Git.

**Quality.** The user reviewed the images finished before the stop and
rejected all three splits: the differences are extreme and every split shows
a marked loss of quality. This is one viewer, two seeds and one prompt.
Stage 1 starts from the seed's 512x512 noise, so the composition can differ
from the 1024x1024 image by design. Decoded 8-bit RGB differences from the
same-seed image of the recommended setting, taken from the CFG Override sweep
because this sweep stopped before seed 424242's control:

| Seed | Steps at 512x512 | RGB MAE vs reference (/255) | PSNR vs reference (dB) |
|---|---|---:|---:|
| 700755787614899 | 1–4 | 14.54 | 22.56 |
| 700755787614899 | 1–6 | 22.54 | 18.87 |
| 700755787614899 | 1–10 | 31.87 | 15.73 |
| 424242 | 1–4 | 22.22 | 18.31 |
| 424242 | 1–6 | 28.78 | 16.09 |

The departure grows with k and starts at the level of the rejected LazyCache
images (MAE 13.72 and above), well beyond the settings accepted so far (MAE
9.14 and below). This measures departure from the reference, not quality.

## AIR attention time breakdown: K/V DMA, softmax and matmul (2026-12-03)

**Result.** One `self4096` dispatch (16 heads × 1024 queries × 4096 keys,
11.95 ms) is limited by core compute, not by K/V DMA. In private rebuilds of
the shipped kernel, streaming every K/V block without computing took 8.22 ms
(69%), while computing every block on one reused K/V block per launch
iteration took 12.04 ms, no less than the full kernel. Core compute
(10.69 ms) splits into softmax 29%, the QK matmul 27%, the PV matmul 23%,
output rescaling 11% and zeroing the score tile 7%; the two matmuls issue a
MAC in only 29% and 34% of their cycles. Two upstream compile options,
`QK_PRETRANSPOSE` and `FUSED_MERGE` with the zero-free QK matmul, cut a
dispatch by 5.2–5.5% with bitwise-identical output on the test input. At the
recommended setting that would save at most 1.8–1.9 s of 149 s sampling.
Even infinitely fast core compute would save at most 31% of a dispatch,
about 10.9 s (7.3%) per image, before the unchanged K/V DMA becomes the
limit. Nothing was deployed; artifacts, runtime and defaults are unchanged.
Evidence:
[`evidence/air-attention-breakdown.json`](evidence/air-attention-breakdown.json).

### Method

A private harness kept outside Git (SHA-256 digests in the JSON) rebuilt
`self4096` from the pinned upstream sources with the `nq8pp` settings of the
repository generator; without options it reproduces the shipped kernel
object (`490249c8…`) and ELF (`ba53bb0f…`). Each variant changes only the
core loop or the compile defines:

- `dma`: cores receive every K and V block and read one element of it; no
  scores or outputs are computed.
- `comp`: one K and one V block per launch iteration, reused by all 64 key
  blocks; all per-block computation runs.
- `cs_<phase>`: `comp` without one per-block call, so the output is
  meaningless; `cs_all` drops every per-block call.
- `pre` and `fused`: the full kernel with `QK_PRETRANSPOSE`, or with
  `QK_PRETRANSPOSE`, `FUSED_MERGE` and `matmul_a_b_bf16_z`; `f_comp` and
  `fcs_<phase>` are the `comp` and skip variants of `fused`.

Each variant ran in its own process through Triton's `MultiLaunchRunner` on
random BF16 inputs (seed 7): 5 warm-up and 31 timed dispatches on resident
buffers, timing `xrt.run` creation, argument setting, start and `wait2`.
Set A (13 variants) and set B (10 variants) each ran three rounds in rotated
order; times are the mean of the three per-round medians. A dispatch runs
2,048 blocks of 32 queries × 64 keys on each of its 16 cores.

Builds that read the AIE core timer (`read_tm`) to time each phase did not
finish (`ERT_CMD_STATE_TIMEOUT`), even when reading it only at the start and
end of each tile. The same marks kept in a software counter ran (12.80 ms)
and matched the reference outside the record cells, so phase times come
from the subtractive builds instead.

### Timing

| Variant | Set A (ms) | Set B (ms) | Set A relative to `base` |
|---|---:|---:|---:|
| `base` (shipped kernel) | 11.945 | 11.958 | 100% |
| `comp` (compute only) | 12.041 | 11.973 | 100.8% |
| `dma` (K/V DMA only) | 8.216 | – | 68.8% |
| `cs_all` (fixed floor) | 1.355 | 1.361 | 11.3% |
| `pre` | 12.451 | – | 104.2% |
| `fused` | 11.284 | 11.342 | 94.5% |

`dma` streams the 128 MiB of K and V of a dispatch in 8.216 ms, about
16.3 GB/s including the launch and the Q and output transfers.

Removing one call from `comp` (set A) or `f_comp` (set B) gives the cost of
each phase. Compute is `comp` minus `cs_all`: 10.686 ms, 97.8% of it covered
by the phases; with the fused options 10.013 ms, 99.6% covered.

| Phase | Upstream calls per block | ms per dispatch | Share of compute | Static cycles per block | Implied clock (MHz) | With fused options (ms) |
|---|---|---:|---:|---:|---:|---:|
| Zero score tile | `zero_fill_g_bf16` | 0.712 | 6.7% | 423 | 1217 | not called |
| QK matmul | `matmul_a_b_bf16` | 2.891 | 27.1% | 1763 | 1249 | 3.455 incl. K transpose |
| Softmax | `fused_softmax`, `exp_g_minus_u`, `sum_g` | 3.111 | 29.1% | 1797 | 1183 | 2.700 |
| Rescale output | `mul_r_gp` | 1.143 | 10.7% | 572 | 1025 | 1.191 |
| PV matmul | `matmul_g_b_bf16` | 2.504 | 23.4% | 1500 | 1227 | 2.494 |
| Row-sum update | `accum_sp_r_s`, `vector_copy_32elems` | 0.065 | 0.6% | 27 | – | 0.136 |
| Normalise (per tile) | `div_gp_sp` | 0.022 | 0.2% | – | – | not run |

Static cycles count the VLIW bundles of the disassembled kernel object that
one block executes, weighted by loop trip counts; without stalls each bundle
takes one cycle. As a check, each matmul call executes 512 `vmac`, the
262,144 MACs of its shape. The implied clock divides static cycles by the
measured time per block. Stalls only add cycles, so the array clock is at
least 1249 MHz; the nearest level of the amdxdna driver's NPU4 clock table
is 1267 MHz. The DPM level was not read. Over all phases, 6,082 static
cycles against 5.218 microseconds of measured compute per block imply
1166 MHz.

### Where the cycles go

- **Matmuls.** The kernel is compiled with
  `AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`. Besides its 512 `vmac`, each
  matmul call converts its BF16 operands with 512 `vconv.bfp16ebs8` and runs
  256 `vmul` and 1024 (QK) or 512 (PV) `vshuffle`, so only 29% (QK) and 34%
  (PV) of its static cycles issue a MAC. The conversion runs inside every
  call, so the same Q tile is converted again for each of its 64 key blocks.
- **Softmax.** `exp_g_minus_u` (629 cycles) runs eight iterations of a
  76-bundle loop body that is not software-pipelined and has about 12 spill
  stores per iteration. `sum_g` (865 cycles) reduces each of the 32 rows
  horizontally and stores each sum as a 16-bit scalar. `fused_softmax`
  itself takes 303 cycles.
- **Zeroing.** `zero_vectorized` in the upstream `zero.cc` loops while
  `c + r < c_end`, so the last full 32-element vector of the 2,048-element
  score tile falls to its scalar tail: 32 16-bit stores, each followed by
  six idle bundles, 224 of the call's 423 cycles. `neg_inf_vectorized` has
  the same bound.
- **Rescale.** `mul_r_gp` is 572 straight-line bundles, 218 of them without
  an operation, and its measured time implies the lowest clock of all
  phases (1025 MHz): it loses the most cycles to stalls or call overhead.

### Fused options

`QK_PRETRANSPOSE` alone made a dispatch 4.2% slower. With `FUSED_MERGE` and
`matmul_a_b_bf16_z` added, the QK phase including the K transpose took
3.455 ms (set B) against 3.603 ms for zeroing plus the QK matmul (set A),
and softmax, now one `exp_sum_g` sweep for the exponentials and row sums,
took 2.700 ms instead of 3.111 ms; the other phases changed by less than
0.08 ms. The whole dispatch was 0.62–0.66 ms (5.2–5.5%) faster in both sets.
The outputs of `pre` (3 processes) and `fused` (6) were bitwise identical
to that of the shipped kernel. `QK_PRETRANSPOSE` transposes each K block in
place in the core buffer, which is safe here only because DMA refills K
before every block. Using the options would need new `self4096`, `self` and
`cross` artifacts, which today share one kernel object, and the chain and
ComfyUI validation of the
[4096-key section](#air-attention-at-4096-keys-for-1024x1024-2026-11-16);
`self` and `cross` were not measured.

### Projection to the recommended setting

At the
[recommended setting](#base-v10-at-1024x1024-cfg-1-late-in-20-euler-steps-2026-12-01)
(26 chain evaluations, 149.09 s median sampling), each chain evaluation runs
112 `self4096` dispatches (about 1.34 s) and 28 cross-attention calls
(0.32 s, from the [2026-11-17 probe](#where-air-time-went)): about 29% of
its 5.71–5.76 s. Upper bounds per image, assuming that every millisecond
saved on the NPU shortens sampling:

| Change | ms per dispatch | s per image | Share of sampling |
|---|---:|---:|---:|
| Fused options, `self4096` only | 0.62–0.66 | 1.79–1.92 | 1.2–1.3% |
| Infinitely fast core compute, data movement unchanged | 3.73 | 10.9 | 7.3% |

**Limits.** One machine, synthetic random inputs and three rounds of 31
dispatches per variant; no statistical claim. A subtractive delta is the
cost of one call with the others in place. Real-model inputs, the `self`
and `cross` artifacts and the DPM level were not measured; end-to-end
figures are projections, not measurements.

## 768x768 in Comfy Desktop and the alpha.4 runtime bundle (2026-12-03)

**Problem.** A 768×768 prompt failed in the existing Comfy Desktop instance.
Its custom node was a copy from before the
[768×768 change](#anima-768x768-by-zero-padding-the-tail-tile-2026-12-01)
and rejected the latent `(1, 16, 1, 96, 96)` as unsupported, and its AIR
directory had no `self2304` artifact, which no released runtime bundle
contained.

**Desktop instance.** The custom node was replaced with this branch's code,
keeping the old copy as a backup, and `self2304` was added to the AIR
directory. A server started with the instance's own Python environment,
launch arguments (with a separate port, output directory and in-memory
database), explicit `ANIMA_XDNA_*` variables and model paths then ran
Anima Turbo V1.1 with Load Anima XDNA (Cache-backed), the INT8 profile and
AIR attention, batch 1, Euler/simple and CFG 1, in one process:

| Prompt | Steps | Server time | Latent and RGB |
|---|---:|---:|---|
| 768×768, reference seed, first prompt | 4 | 58.81 s | Identical to the 768×768 record |
| 768×768, new seed | 6 | 25.16 s | Finite, 768×768×3 |
| 1024×1024, reference seed | 4 | 27.77 s | Identical to the 1024×1024 records |

The first prompt includes loading the models and runtime. The AIR warning
named 2304 image tokens and the zero-padded last query tile. The Desktop
window itself was not used for this check.

**Runtime bundle.** `tools/package_int8_runtime.ps1` now packs, and
`tools/install_int8_runtime.ps1` installs, `self2304`; the installer pins
the `v0.2.0-alpha.4` release asset. A bundle packed locally from the
Desktop instance's runtime lists 44 payload files in its manifest. 42 are
byte-identical to the alpha.3 bundle; the two new files are
`self2304\aie.elf` (554,608 bytes) and `self2304\manifest.json`
(1,156 bytes), identical to the files used in the Desktop run above. The
installer requires the bundle's file list to match its own list exactly, so
each installer version accepts only its own bundle; the rejection of the
alpha.3 bundle was checked below.

**Installer checks.** `install_int8_runtime.ps1` ran on stub ComfyUI
directories with the local alpha.4 bundle:

| Case | Result |
|---|---|
| New installation | Exit 0; all 44 payload files with matching hashes; no backup |
| Second run | Exit 0; nothing changed; no backup |
| alpha.3 bundle with the new installer | Exit 1, "Bundle manifest does not contain exactly the required INT8 runtime files."; nothing installed |
| alpha.3 installation by the previous installer, then the new installer | Exit 0; only `self2304` added; no backup |

**One-shot upgrade.** The installation created by `install_windows.ps1
-RuntimeProfile int8` in the
[2026-11-23 record](#one-shot-windows-installer-validation-2026-11-23)
(package `0.2.0a3`, alpha.3 bundle) was upgraded by rerunning the updated
script with the same install root and `-RuntimeBundlePath` set to the local
alpha.4 bundle. It exited with code 0 after 56 s, reused the ComfyUI
checkout and virtual environment, installed package `0.2.0a4` and added
`self2304` without creating a backup. The probe reported `npu2`, and the
quick test loaded the configuration file. The installed node's Python files
matched this branch. The installation's own `run-xdna.ps1`, with only the
output directory added, then ran the same prompts:

| Prompt | Steps | Server time | Latent and RGB |
|---|---:|---:|---|
| 768×768, reference seed, first prompt | 4 | 55.25 s | Identical to the 768×768 record |
| 768×768, new seed | 6 | 55.73 s | Identical to the Desktop run |
| 1024×1024, reference seed | 4 | 59.64 s | Identical to the 1024×1024 records |

As in the 2026-11-23 record, this installation ran about twice as slowly as
the Desktop instance, for a cause that was not identified; compare outputs,
not times.

**Limits.** One machine and one seed per case; parity is against the same
experimental INT8/AIR profile, not a quality claim. Both installer paths used
a locally supplied alpha.4 bundle because the `v0.2.0-alpha.4` release was
not yet published. The default download and asset-digest check were
subsequently verified in the [publication check below](#alpha4-published-runtime-download-2026-12-04).
Locally packed zip files are not byte-reproducible; the
published asset's digest is authoritative.

Compact hashes and results are in
[`evidence/comfy-desktop-768-alpha4.json`](evidence/comfy-desktop-768-alpha4.json).
Machine paths, logs, latents and images remain local and are not committed.

## Alpha.4 published runtime download (2026-12-04)

The [v0.2.0-alpha.4 prerelease](https://github.com/uppiy47g/anima-xdna-comfyui/releases/tag/v0.2.0-alpha.4)
is published at commit `45c685344e976ce0755f29e692ec3b21a97aca22`,
without merging the 768x768 pull request. It contains the runtime ZIP,
the `0.2.0a4` wheel and the source distribution. The published runtime ZIP
is the exact local bundle checked above, with SHA-256
`091352057f1f458fe2881482bd76f19c83117a779c5f30ba277a753202e4ceb1`.
GitHub's reported asset digest matches that hash.

`tools/install_int8_runtime.ps1 -ComfyUIRoot <TEST_ROOT>` was run in
Windows PowerShell 5.1 without `-BundlePath`, using isolated stub ComfyUI
directories. This exercised the real public release lookup, download,
archive digest check, per-file validation and installation:

| Case | Result |
|---|---|
| Fresh default download | Exit 0; all 44 installed files match the published bundle; no backup |
| Default-download rerun | Exit 0; all file contents and modification times unchanged; no backup |
| Upgrade from alpha.3 | Exit 0; all 42 existing files and modification times unchanged; only the two `self2304` files added; no backup |

The upgrade fixture was first installed with the previous installer and
the alpha.3 local bundle, then upgraded with the new installer using its
default download. `install_windows.ps1 -RuntimeProfile int8` delegates to
this same runtime installer when `-RuntimeBundlePath` is omitted. The
full one-shot installer was not rerun in this follow-up; its earlier
local-bundle upgrade and generation checks are recorded above. The tag
and updated checkout must be used until the pull request is merged;
the old alpha.3 installer still pins the alpha.3 bundle.

Published asset hashes and results are recorded under
`published_download_verification` in
[`evidence/comfy-desktop-768-alpha4.json`](evidence/comfy-desktop-768-alpha4.json).
This follow-up checks distribution and installation, not image quality.

## Packed INT4 weights on Strix: Turbo V1.1 at 512x512 (2026-12-04)

This is an isolated experiment, not an installed ComfyUI profile. The native
Turbo checkpoint is unchanged. The cache and all model-derived tensors and
images remain local. See the [machine-readable evidence](evidence/turbo-w4a8-512.json).

**What actually runs on the NPU.** The host transfers two signed INT4 weights
per byte. On the tested Strix, `__AIE_ARCH__ == 21` selects the arch-21
[AIE API specialization](https://github.com/Xilinx/aie_api/blob/main/include/aie_api/detail/aie2p/mmul_8_4.hpp).
However, the installed Peano `aie2p_vmult.h` implementation of
`mac_4x16_16x16_conf(v64int8, int, v256int4, ...)` unpacks the two halves and
performs two `4x8x16` MACs. The core LLVM IR has two
`llvm.aie2p.unpack.I1024.I8.I4` calls; the object disassembly contains
`vldb.unpack` and `vmac`. We therefore describe this as **packed W4A8 with
on-core unpack and INT32 accumulation**, not an unpack-free native INT4 MAC.
Neither CPU matmul nor an existing W8 projection ELF supplies sampler outputs.
On fixed random signed inputs, every INT32 output matched the CPU integer
reference for all four required `(M,N,K)` shapes, including `K=8192`.

**Cache and release.** In each of 28 blocks, the two MLP projections and the
eight self/cross Q/K/V/output matrices use symmetric signed INT4. Each output
channel has a float32 scale `max(absmax, 1e-12) / 7`; ties round to even,
the range is `[-7,7]`, and the even output channel occupies the low nibble.
The host layout groups 64 channels and 256 K values, then 16-channel and
16-K microtiles. The existing per-token symmetric INT8 activation quantizer
and BF16 block boundaries are unchanged; AdaLN and norms remain BF16.
The disk cache key includes the checkpoint SHA-256, scheme and layout
version. A fresh process verified all 28 block payload hashes and reused them
without quantizing again.

The 280 projection weights took 880,803,840 bytes (840 MiB) instead of
3,523,215,360 BF16 bytes, plus 2,981,888 bytes of scales. The full block
cache, including retained BF16 tensors and metadata, was 1,236,214,975
bytes. The standalone builder did not instantiate the diffusion model. All
560 source block tensor references were released before the cache was
published. Process working set before build / lifetime peak / after build
was 199 / 553 / 362 MiB. This measures the builder, not the sampler.

**Matched images.** Three fresh processes generated one 512x512 image each:
Turbo V1.1, the [cherry-blossom prompt pair](#cache-backed-model-loader-and-512x512-memory-2026-11-17),
seed `700755787614899`, batch 1, four Euler/simple steps, CFG 1, denoise 1,
no LoRA. Initial noise and model fingerprint were identical. Each run used
the same Qwen 3 0.6B encoder and **FP32** Qwen Image VAE, no clfix. A used
standard BF16 projections and baseline attention; B and C both used BF16 AIR
attention, host AdaLN and the existing fused activation boundaries. C issued
1,120 W4 projection calls; on the first use of each of its 280 weights, 3 rows
by 6 columns were additionally checked against CPU integer dots.

| Candidate vs reference | Final latent NRMSE | Decoded RGB MAE (of 255) | PSNR (dB) |
|---|---:|---:|---:|
| B: W8A8 vs A: standard BF16 | 35.06% | 19.69 | 17.32 |
| C: W4A8 vs B: W8A8 | **62.45%** | **42.16** | **13.22** |
| C: W4A8 vs A: standard BF16 | 61.96% | 41.78 | 13.33 |

The W4 image still depicts a girl beneath blossoms, but the dark, clean hair
and line work in A/B became pale and mottled in C; eye colour, expression
and background detail also changed. This is not a subtle pixel shift. B vs C
isolates the numerical change to the projection weights; A vs C includes the
attention-backend change. A single seed is not a general quality verdict.

| Run | First four-step sampler (s) | VAE decode (s) | Process peak working set through sampling (GiB) |
|---|---:|---:|---:|
| A: standard BF16 | 31.69 | 2.88 | 10.65 |
| B: W8A8 | 16.67 | 2.88 | 8.80 |
| C: W4A8 | 73.75 | 2.83 | 3.03 |

These are first runs, **not** warm speed benchmarks. C used a single-core
experimental projection schedule, separate Q/K/V dispatches, shared I/O
buffers and no mapped BF16 projection cache; B used the tuned INT8 schedule.
The speed and process-memory differences cannot be attributed to bit width
alone. Working set is not a measurement of total system or NPU memory. INT32
accumulators do not enter the VAE: C applied the activation and weight scales
at the same block boundaries as B. No BF16 accumulation variant was tested.

**Reproduction.** The session artifact `w4a8-experiment.zip` contains source
only (hash in the evidence). Extract to a writable ASCII experiment directory.
Use the pinned Windows XDNA Python/SDK and existing INT8/AIR runtime bundle;
put this revision's `comfyui_xdna_nodes` and `anima_xdna_poc` on `PYTHONPATH`
with the matching four fused host DLLs alongside their Python wrappers. Set
`W4_COMFY`, `W4_MODEL`, `W4_ENCODER` and `W4_VAE` to the local ComfyUI root,
native Turbo checkpoint, Qwen encoder and Qwen VAE. From the experiment
directory, using that Python:

```powershell
foreach ($shape in '64 128 512','512 2048 1024','1024 2048 2048','1024 8192 2048','1024 2048 8192') {
    $dims = $shape.Split(' ')
    python w4_hw.py build @dims
    if ($LASTEXITCODE) { throw "GEMM check failed: $shape" }
}
$cache = Join-Path $env:USERPROFILE '.cache\anima-xdna\experimental-w4'
python w4_cache.py $env:W4_MODEL $cache
if ($LASTEXITCODE) { throw 'Cache creation failed' }
python w4_cache.py $env:W4_MODEL $cache
if ($LASTEXITCODE) { throw 'Cache verification failed' }
foreach ($mode in 'bf16','w8','w4') {
    python sample.py $mode
    if ($LASTEXITCODE) { throw "Generation failed: $mode" }
}
python compare.py
```

Inspect `comparison.png` at full size; `differences-x4.png` shows absolute
channel differences multiplied by four and clipped for display. Metrics are
computed on the **unamplified** decoded RGB and original sampler latents.

### One versus four W4 projection cores (2026-12-04)

**Four cores cut resident four-step sampling from 69.99 to 29.63 seconds
(2.36x), with bit-identical latents and decoded RGB.** Only the W4 projection
schedule changed. The new schedule broadcasts one activation tile to four
cores; each receives packed weights for a different 64-channel output tile.
Each core still reduces its entire K dimension in the original order, using
the exact same `w4.o` as the one-core control. There is no cross-core partial
sum. The linked compute ELFs occupy tile `(0,2)` in the control and tiles
`(0,2)` through `(3,2)` in the four-core variant. Neither QKV dispatch
chaining nor the BF16 AIR attention schedule changed in this comparison.

| Median seconds per 512x512, four-step Turbo sample | One core | Four cores | Speedup |
|---|---:|---:|---:|
| First sample, empty resident weight buffers | 76.81 | 35.06 | 2.19x |
| Resident sample, after four model forwards | 69.99 | 29.63 | 2.36x |
| Of resident sampler: wall time in W4 projection calls | 65.75 | 25.07 | 2.62x |
| Of projection wall: XRT job setup, submission and wait | 59.78 | 17.88 | 3.34x |

These are nested wall timers, not additive. Four fresh processes ran in
1/4/4/1-core order. Each sampled twice with the same initial noise, for two
first and two resident observations per core count. First samples used the
verified disk cache and uploaded 840 MiB of weights in step 1; resident
samples uploaded no weights. Sampling excludes cache verification and VAE
decode. Peak process working set through sampling stayed around 3.0 GiB in
all four processes. This tests one device, prompt and seed, not linear
scaling with core count or a change in W4 quality versus BF16.

**Correctness gate.** Both variants ran each of the four full projection
shapes four times. Every INT32 element matched the exact CPU dot product.
Each generation made the same 1,120 W4 projection calls. All eight final
latents matched the original one-core W4 hash; within each process, the first
and resident latents were also compared element by element. Each process
decoded its resident latent with the same FP32 VAE: all four RGB arrays
matched the original W4 PNG pixel for pixel. See the [per-shape ELF hashes,
individual runs and output hashes](evidence/turbo-w4a8-core-ab.json).

**Reproduction.** The source-only session artifact `w4a8-core-ab.zip` includes
the original W4 harness plus `multicore.py`, `mc_sample.py` and `mc_report.py`.
Use the preceding experiment's environment, verified one-core ELFs, cache and
original W4 reference outputs. Keep the archive beside the extracted scripts
for the report hash. From that directory, in fresh output directories:

```powershell
$env:W4_EVIDENCE = Join-Path $repo 'docs\evidence\turbo-w4a8-512.json'
foreach ($shape in '64 512 512','512 2048 1024','1024 2048 2048','1024 8192 2048','1024 2048 8192') {
    $dims = $shape.Split(' ')
    python multicore.py build @dims
    if ($LASTEXITCODE) { throw "Core or integer-output gate failed: $shape" }
}
$run = 0
foreach ($cores in 1,4,4,1) {
    $run++
    python mc_sample.py $cores $run
    if ($LASTEXITCODE) { throw "A/B generation failed: $run" }
}
python mc_report.py
```

### All 32 W4 projection cores (2026-12-04)

**All 32 compute cores cut resident four-step sampling from 28.49 to 16.76
seconds (1.70x) versus four cores, with bit-identical latents and decoded
RGB.** Strix has eight columns, each with four compute tiles (rows 2-5), one
memtile and one shim. The new projection schedule uses an 8x4 herd: each
column owns 64 output channels and each row 32 activation rows. Every core
still reduces its entire K dimension in the original order with the same
`w4.o`; there is no cross-core partial sum. All four projection ELFs link
compute tiles in columns 0-7 and rows 2-5. QKV chaining, the BF16 AIR
attention schedule and every other setting stayed as in the four-core test.

| Median seconds per 512x512, four-step Turbo sample | Four cores | 32 cores | Speedup |
|---|---:|---:|---:|
| First sample, empty resident weight buffers | 35.26 | 23.08 | 1.53x |
| Resident sample, after four model forwards | 28.49 | 16.76 | 1.70x |
| Of resident sampler: wall time in W4 projection calls | 24.12 | 12.44 | 1.94x |
| Of projection wall: XRT job setup, submission and wait | 17.06 | 5.22 | 3.27x |

These are nested wall timers, not additive. Four fresh processes ran in
4/32/32/4-core order. Each sampled twice with the same initial noise, as in
the four-core test. First samples uploaded 840 MiB of weights in step 1;
resident samples uploaded none. Peak process working set stayed around
3.0 GiB in all four processes. The four-core medians reproduce the earlier
test (29.63 s resident) within 4%. Compared with that test's one-core median
(69.99 s, a different process set), 32 cores are 4.2x faster.

**Routing.** Only flows within a column routed, as in the production INT8
GEMMs. A first design broadcast each activation row from one shim across all
eight columns; physical routing failed with `tile op arbiter 0 has used up
all its msels`. Sending all 32 core outputs directly to shims would need 32
S2MM channels, but the eight shims have 16. The working schedule therefore
gives each column its own activation stream into its memtile, which splits
the rows across the four cores. Each column's packed weights stream from its
shim and are broadcast down the column. The four core outputs are gathered in
the column's memtile and drained over one shim channel. Inputs still stream
in 256-K chunks. A variant that streamed each column's weights as one
contiguous K strip crashed `aircc.exe` (`0xC0000005`) at 1024x8192x2048 and
was not used.

| Projection `(M,N,K)` | Four cores, warm ms | 32 cores, warm ms | Speedup |
|---|---:|---:|---:|
| 512x2048x1024 | 5.29 | 3.49 | 1.52x |
| 1024x2048x2048 | 14.08 | 8.25 | 1.71x |
| 1024x8192x2048 | 50.67 | 27.73 | 1.83x |
| 1024x2048x8192 | 34.58 | 16.61 | 2.08x |

These standalone per-call medians include host packing and output layout.
They exclude the CPU reference.

**Where the time went.** The resident sampler spent 12.44 s in W4 projection
calls, of which XRT took 5.22 s. Host work inside those calls stayed at about
7.1 s for both core counts, and about 4.3 s was spent outside projection
calls. After this change, the largest W4 cost is host-side activation
quantization and layout, not NPU compute. More cores cannot remove that.

**Correctness gate.** The 32-core ELF for each full projection shape ran four
times. Every INT32 element matched the exact CPU dot product. Each generation
made the same 1,120 W4 projection calls. All eight final latents matched the
original one-core W4 hash, and all four decoded RGB arrays matched the
original W4 PNG pixel for pixel. See the [per-shape ELF hashes, individual
runs and output hashes](evidence/turbo-w4a8-all-core.json).

**Reproduction.** The source-only session artifact `w4a8-all-core.zip` adds
`mc32.py` and `all_report.py` to the four-core archive and extends
`mc_sample.py`. Use the four-core experiment's environment and verified
four-core ELFs. Keep the archive beside the extracted scripts for the report
hash. From that directory:

```powershell
foreach ($shape in '512 2048 1024','1024 2048 2048','1024 8192 2048','1024 2048 8192') {
    $dims = $shape.Split(' ')
    python mc32.py build chunked @dims
    if ($LASTEXITCODE) { throw "Core or integer-output gate failed: $shape" }
}
$run = 0
foreach ($cores in 4,32,32,4) {
    $run++
    python mc_sample.py $cores $run all chunked
    if ($LASTEXITCODE) { throw "A/B generation failed: $run" }
}
python all_report.py
```

## Persistent INT8 W8A8 weight cache and warm 512x512 profile (2026-12-04)

This is an isolated experiment, not an installed ComfyUI profile. The
production `int8-attn-l1k64-nq8pp` path, this revision's `anima_xdna_poc` and
`comfyui_xdna_nodes`, and the native Turbo checkpoint are unchanged; the
experiment patches them from session scripts. See the
[machine-readable evidence](evidence/w8-int8-cache-memory.json).

**With a persistent INT8 weight cache, the W8A8 sampler never maps the BF16
packed cache. The process working-set peak through the first sample fell
from 8.92 to 4.88 GiB, the first four-step sample took 13.19 instead of
17.19 seconds, and the latent and decoded RGB stayed bit-identical.** Private
bytes (commit charge) did not fall. The warm sample median was 5.83 s versus
5.99 s.

**Cache.** Today each W8A8 process quantizes its 280 projection weights from
the mapped BF16 packed cache. The experiment builds them once instead. It
uses the same `quant_rows` expressions as `OptimizedInt8Runtime`
(`attention_weight` and `int8_project_start`) on the same packed BF16
tensors: round to nearest even, `[-127,127]`, and one float32 scale per output
channel. It stores them in the layouts the GEMMs receive. Each of the 28
block files also holds that block's BF16 AdaLN linears and norms. The cache
key hashes the BF16 cache key and payload hash, the scheme, the schedule
(`l1k64`) and the source of `quant_rows`. Opening the cache checks the BF16
manifest's source guard against the checkpoint, the identity, the Turbo V1.1
fingerprint and the SHA-256 of all 28 block files. Building from a BF16 cache
hit took 15.04 s, with a builder peak working set of 4.33 GiB.

| INT8 cache content | Bytes |
|---|---:|
| INT8 projection weights (280) | 1,761,607,680 |
| Float32 scales | 2,981,888 |
| BF16 AdaLN linears | 352,321,536 |
| BF16 norms | 28,672 |
| Total on disk, with safetensors headers | 2,117,545,697 |

The BF16 packed payload it replaces at run time is 3,963,645,952 bytes. In
the patched process, the cache-backed loader opened the INT8 cache instead
of `PackedWeightCache`, which was never constructed. Each of the 280 weights
was read once, in the first sample, and uploaded to its resident XRT buffer.

**A copy-on-write trap.** The first INT8-cache process reached 38.36 GiB of
private bytes in step 1. In safetensors 0.8.0, `get_tensor` returns a view into
a copy-on-write mapping of the whole block file. Each retained scale, AdaLN
or norm tensor therefore kept its own committed mapping of a 75 MB file. The
loader now copies every retained tensor before closing the file. Only the
corrected loader is reported below.

**Memory.** Two fresh processes, each with a first sample followed by six warm
samples:

| Process memory (GiB) | BF16 packed cache | INT8 cache |
|---|---:|---:|
| Before sampler: working set / peak | 1.54 / 5.15 | 1.55 / 2.73 |
| Before sampler: private | 2.85 | 2.84 |
| Step 1 of first sample: working set / private | 8.69 / 6.41 | 4.72 / 6.04 |
| Peak working set through all samples | 8.92 | 4.88 |
| After six warm samples: working set / private | 7.58 / 5.23 | 3.99 / 5.33 |
| After model close and FP32 VAE decode: working set / private | 3.88 / 5.34 | 3.95 / 5.40 |

The working-set reduction of about 4 GiB is the file-backed BF16 mapping that
the production path keeps open while sampling. Those pages are not commit
charge, so private bytes are about the same in both modes. From before the
sampler to the end of the first sample they grow by 2.6 GiB (BF16 cache) and
2.8 GiB (INT8 cache), with a step-1 high of 6.41 and 6.04 GiB. Contributors
include the XRT buffers holding
1.64 GiB of INT8 weights, the 0.33 GiB of BF16 AdaLN host copies, the AIR and
activation buffers, and allocator retention; they were not separated. Task
Manager's default *Memory* column (private working set) was not recorded.

| Seconds | BF16 packed cache | INT8 cache |
|---|---:|---:|
| Model prepare (cache-backed loader) | 7.31 (6.50) | 1.62 (1.60) |
| Of which INT8 cache open and SHA-256 check | - | 1.50 |
| First four-step sample | 17.19 (17.59) | 13.19 (13.23) |
| Warm four-step sample, median of six | 5.99 | 5.83 |
| FP32 VAE decode | 2.96 | 2.94 |

Parenthesized values are from an earlier single-sample process of the same
mode. The BF16 path's first sample includes quantizing 280 weights; both
include the first-forward attention verification. Five processes ran in this
order: BF16 cache, INT8 cache without the copy, INT8 cache, INT8 cache
profile, BF16 cache profile. **Every process and every warm repeat produced
latent `4e4de447...` and RGB `13999516...`**, the hashes of the W8A8 image in
the [INT4 experiment](#packed-int4-weights-on-strix-turbo-v11-at-512x512-2026-12-04).

### Warm W8A8 profile at 512x512

The warm samples ran in one process per mode, not as an interleaved A/B. They
used the runtime's stage timers plus a timer around the AIR runner. Medians
per four-step sample, INT8 cache process (896 NPU dispatches):

| Stage, summed over 4 forwards x 28 blocks | ms |
|---|---:|
| AIR attention, stage wall | 1,592.8 |
| Of which inner AIR runner (1,024 / 512 keys: 599.4 / 432.9) | 1,032.0 |
| Of which wrapper residual | 560.0 |
| Q/K/V chains (runner 921.0) | 949.2 |
| MLP proj_in (kernel wait 513.1) | 600.5 |
| MLP proj_out (kernel wait 378.0) | 480.9 |
| Attention output projections (kernel wait 353.0) | 460.8 |
| **NPU stages** | **4,088.8** |
| Host Q/K RMSNorm, RoPE and AIR input layout (`qkv_prepare`) | 298.2 |
| Host LayerNorm, modulation and quantize | 232.4 |
| Host dequantize and gated residual | 199.1 |
| Host AdaLN linear pairs | 187.5 |
| Host MLP middle: dequantize, GELU, quantize | 165.0 |
| Host AIR output layout and quantize | 83.7 |
| Host SiLU | 15.1 |
| **Host stages** | **1,181.9** |
| Block overhead outside stage timers | 212.3 |
| Forward preprocess / postprocess / unattributed | 72.7 / 20.3 / 99.4 |
| Sampler outside model forwards | 136.2 |

These are medians of components, so they do not add up exactly to the 5,831 ms
sample. In the BF16-cache process, the NPU and host totals are within 3%
(4,106.3 and 1,216.0 ms) and single stages within 9%. The exception is the
unattributed forward time (188.6 ms). In
production, `chain.run_range` calls `PackedWeightCache.block_weights` before
it starts each block timer. That call rebuilds the block's meta tensors and
norm copies on every forward, and each tensor lookup scans all 644 manifest
records. This costs 23.4 ms per forward, against 0.7 ms with the INT8
cache's memoized block weights.

**NPU idle time.** The time spent waiting on or calling the NPU is at most
3,197 ms per sample. That is the projection kernel waits plus the Q/K/V and
AIR runner calls, including their transfers. The rest, at least 2,634 ms (45%),
is host work while the NPU idles, because 512x512 runs each block's stages one
after another. The [1024x1024 overlap](#int8-at-1024x1024-with-hostnpu-overlap-2026-11-17)
hides host work behind NPU jobs across query tiles; 512x512 has a single
1,024-row tile.

**Candidate host reductions (not implemented).** Ordered by expected size,
exact ones first:

- *AIR wrapper residual, up to 560 ms.* Writing prepared Q/K/V into the
  resident buffers that `AIRAttention.resident`/`start`/`finish` already use
  at 1024x1024 would remove the staging copies at 512x512. The residual is
  about 2.5 ms per call, still more than the standalone bench explains (see
  the [scale-out section](#air-attention-schedule-scale-out-kv-buffering-and-a-16-core-column-split-2026-11-06)).
  Any finite check that is dropped must first be shown redundant.
- *AdaLN, about 203 ms (linear pairs plus SiLU).* With fixed weights, this
  depends only on the timestep embedding. A per-timestep cache is exact but
  saves time only when the same timesteps recur, for example in repeated
  generations with the same steps and scheduler.
- *Production `block_weights` rebuild, about 94 ms.* Memoize per block or index
  the manifest records. Exact.
- *Host epilogues on the NPU, up to 979 ms.* Moving Q/K preparation, modulation
  and quantize, gated residual, the GELU middle or the AIR output layout to
  the NPU would change output bits. Each would need the quality gates used for
  the [QK/scale experiment](#real-model-qkscale-experiment-turbo-v11-four-steps).
- *VAE decode, 2.9 s FP32 on the CPU per image.* This is outside the sampler
  and is the largest remaining CPU job. The
  [BF16+clfix variant](#vae-decode-bf16-channels_last-and-an-upsample-stride-fix-2026-11-06)
  already halves it, with a measured output change.

**Limits.** One prompt, seed and resolution. Memory is per-process
working set and private bytes from `psutil`, not system or NPU memory. The
cache is valid only for the `l1k64` INT8 schedule and the BF16 cache it was
derived from; LoRA is not supported. Warm timings come from one process per
mode.

**Reproduction.** The source-only session artifact `w8-int8-cache.zip` (hash
in the evidence) contains the W4 experiment's sources plus `w8_cache.py`,
`sample_w8c.py`, `prof_report.py` and `w8c_report.py`, and extends
`sample.py` with the `w8c` mode and `W8_REPEATS`. Use the
[INT4 experiment](#packed-int4-weights-on-strix-turbo-v11-at-512x512-2026-12-04)'s
environment. The BF16 packed cache must already exist. Keep the archive
beside the extracted scripts for the report hash. From that directory:

```powershell
python w8_cache.py $env:W4_MODEL
if ($LASTEXITCODE) { throw 'INT8 cache creation failed' }
$env:W8_REPEATS = '6'
foreach ($mode in 'w8c','w8') {
    python sample.py $mode *> "run-$mode-prof.log"
    if ($LASTEXITCODE) { throw "Generation or hash gate failed: $mode" }
}
python prof_report.py w8c w8
python w8c_report.py
```

## Exact host reductions in the 512x512 W8A8 path (2026-12-04)

Revision `8c1fdca` implements the three exact candidates from the
[warm W8A8 profile](#warm-w8a8-profile-at-512x512) in `anima_xdna_poc`. See
the [machine-readable evidence](evidence/exact-cpu-reductions.json).

**The warm four-step 512x512 sample fell from 5.98 to 5.01 s (-16%) on the
production BF16 packed cache, and from 5.94 to 5.00 s with the experimental
INT8 cache. Every process and warm repeat kept latent `4e4de447...` and RGB
`13999516...`.** The first sample after load fell from 16.95 to 15.79 s and
from 13.64 to 12.23 s.

**Changes.**

- *AIR attention through resident buffers at 512x512.* With a single
  1,024-row query tile, the `int8-attn` modes called `AIRAttention.run`. That
  copied Q/K/V into staging buffers, checked every input and the output for
  non-finite values and cloned the output. Now
  `FusedAttention.prepare(out=...)` writes the prepared Q/K/V straight into
  the buffers that `AIRAttention.resident`, `start` and `finish` already use
  at 1024x1024. This is the same path the tiled code takes. Skipping the
  finiteness checks relies on the same argument: `prepare` and the head-major
  quantizer reject non-finite values. The first-forward boundary checks still
  compare the prepared tensors bit for bit. Each runner gets two resident
  output slots, about 8 MB.
- *AdaLN timestep cache.* The SiLU and AdaLN GEMV pair depend only on the
  timestep embedding and the block's AdaLN weights. `OptimizedInt8Runtime`
  now keeps each block's modulation, keyed on the packed-cache key and the
  embedding's exact bytes. A repeated timestep, as in a later generation with
  the same steps and scheduler, reuses the earlier tensor. `+0.0` and `-0.0`
  are distinct keys. The cache is an LRU of 32 timesteps. Each timestep holds
  84 BF16 `[1,6144]` tensors, about 1 MiB, so the cache uses at most about
  33 MiB. The first generation after load computes every entry.
- *Memoized `block_weights`.* `PackedWeightCache` indexes manifest records by
  identifier instead of scanning all 644 records on each lookup. It also
  keeps each block's meta tensors and norm copies, instead of rebuilding them
  on every forward. The index is rebuilt when the manifest changes, and the
  memo is dropped when the cache is closed or its mapping is released.

**Profile.** Warm medians per four-step sample, ms, summed over 4 forwards x
28 blocks. One process per column; the INT8 cache columns isolate the AIR
change by also running `8c1fdca` with `ADALN_CACHE_TIMESTEPS = 0`:

| Stage | INT8 cache, `d9f3812` | INT8 cache, no AdaLN cache | INT8 cache, `8c1fdca` | BF16 cache, `d9f3812` | BF16 cache, `8c1fdca` |
|---|---:|---:|---:|---:|---:|
| **Sampler** | **5,943.2** | **5,153.9** | **5,002.3** | **5,983.1** | **5,008.1** |
| AIR attention stage | 1,617.3 | 918.3 | 914.0 | 1,598.7 | 917.8 |
| Of which inner AIR runner | 1,034.1 | 915.9 | 911.7 | 1,038.3 | 915.4 |
| Of which wrapper residual | 582.0 | 2.4 | 2.3 | 563.4 | 2.4 |
| Host `qkv_prepare` | 309.5 | 276.4 | 285.0 | 313.8 | 285.6 |
| Host AdaLN linear pairs + SiLU | 226.1 | 190.8 | 0 | 194.2 | 0 |
| Host LayerNorm, modulation and quantize | 245.0 | 336.4 | 354.9 | 251.0 | 365.0 |
| NPU stages | 4,120.3 | 3,404.8 | 3,413.0 | 4,100.0 | 3,410.7 |
| Host stages | 1,243.1 | 1,230.9 | 1,063.5 | 1,207.0 | 1,106.3 |
| Block overhead outside stage timers | 231.9 | 107.6 | 99.6 | 211.2 | 104.4 |
| `block_weights` gap per forward | 0.8 | 0.7 | 0.7 | 23.0 | 0.9 |

By sampler medians, the AIR change saves 789 ms and the AdaLN cache 152 ms
with the INT8 cache. The block-weight memo closes the 22 ms per forward gap
that separated the two caches, so they now run within 6 ms of each other. The
first `8c1fdca` INT8-cache process, not in the table, gave a 4.95 s median.

The [unexplained wrapper residual](#air-attention-schedule-scale-out-kv-buffering-and-a-16-core-column-split-2026-11-06)
of 2.4-2.6 ms per call is gone: 0.01 ms per call remains. The inner runner
also fell by 0.5 ms per call because it no longer copies its inputs. In
exchange, `LayerNorm, modulation and quantize` grew by 91-114 ms (0.3 ms per
call) in every `8c1fdca` process, including the one without the AdaLN cache.
So the growth follows the AIR change, not the removed GEMV. The cause was not
found. A standalone probe showed no page faults in `F.layer_norm`, and its time
grew after unrelated memory traffic. That points to cache locality, but this
was not shown in the real process.

**Memory.** The peak working set is reached while loading and did not change:
4.86 GiB with the INT8 cache and 8.95 GiB with the BF16 cache. After six warm
samples, the INT8 cache processes held 3.66 GiB working set and 4.96 GiB
private, down from 4.11 and 5.45 GiB. The BF16 cache processes held 7.70 and
5.33 GiB, up from 7.51 and 5.15 GiB. These are single processes per variant,
and the differences were not attributed.

**Limits.** One prompt, seed and resolution, at batch 1 and CFG 1. With CFG,
both batch items of a step share one timestep embedding, so the second would
hit the AdaLN cache within the same forward; this was not measured. The runs
were sequential, one process per variant, not interleaved. Order: `8c1fdca`
INT8, `d9f3812` INT8, `8c1fdca` BF16, `d9f3812` BF16, `8c1fdca` INT8,
`8c1fdca` INT8 without the AdaLN cache. The NPU-idle argument of the earlier
profile still holds: at 512x512, the remaining host stages run while the NPU
waits.

**Reproduction.** The source-only session artifact `exact-cpu-reductions.zip`
(hash in the evidence) holds the
[INT8 cache experiment](#persistent-int8-w8a8-weight-cache-and-warm-512x512-profile-2026-12-04)'s
harness: `sample.py`, `sample_w8c.py`, `w8_cache.py`, `w4_cache.py` and
`w4_hw.py`. It adds a `prof_report.py` that counts the resident-path
`.air_runner_ms` timers, and `exact_report.py`. Create three sibling
directories, `base`, `noadaln` and `exact`. Each holds the extracted
archive plus `anima_xdna_poc` (with its built DLLs) and `comfyui_xdna_nodes`,
from `d9f3812`, from `8c1fdca` with `ADALN_CACHE_TIMESTEPS = 0`, and from
`8c1fdca`. Use the INT4 experiment's environment variables. Then, from each
directory:

```powershell
$env:W8_REPEATS = '6'
foreach ($mode in 'w8c','w8') {
    python sample.py $mode *> "run-$mode.log"
    if ($LASTEXITCODE) { throw "Generation or hash gate failed: $mode" }
}
python prof_report.py w8c w8
```

The `noadaln` directory needs only `w8c`. Run `exact_report.py` from `exact`.
It expects the session's log and JSON names: `exact\run-w8c-1.log`, `base` and
`exact` `run-<mode>-2.log` with `<mode>-2.json`, and `noadaln\run-w8c.log` with
`w8c.json`.

## Desktop persistent INT8 weights at 512, 768 and 1024 (2026-12-04)

The cache-backed loader in the installed INT8/AIR profile now derives one
resolution-independent cache from the verified native Turbo V1.1 BF16 entry.
It writes 28 safetensors files in a temporary directory, then publishes them
together. The 28 block files have the same hashes as the standalone INT8 cache
experiment. The BF16 cache remains available for rollback. On a hit, startup
verifies the parent and all derived block hashes but does not map the BF16
payload for sampling. The loader owns copies of retained tensors rather than
pinning whole safetensors mappings. Derived block identity is checked again
when tensors are read. Effective block LoRAs use their original packed path.

**Desktop A/B.** The same registered installation and saved cache-backed
workflow were run headlessly on loopback, before and after deployment, in a
fresh server process per mode. Each process generated one image at each size
in ascending order: Turbo V1.1, seed `700755787614899`, batch 1, CFG 1, four
Euler/simple steps, the same prompt and Qwen Image BF16+clfix VAE. RGB hashes
are over the decoded 8-bit pixels, not the PNG container. Memory was read from
the process listening on the server port, not the Windows venv launcher.
Working set is sampled after the saved image, and peak working set is
cumulative since process start. This is not a GPU/NPU memory measurement or
a speed benchmark. All three decoded images matched their respective control
pixel for pixel. Working set fell from 9.56 to 5.90 GiB (512), 9.59 to
5.89 GiB (768), and 9.88 to 6.29 GiB (1024). Private bytes did not show a
comparable reduction. See the [per-size memory and pixel hashes](evidence/desktop-int8-weights.json).

**Reproduction.** With both caches already built, start the INT8 instance
with `ANIMA_XDNA_INT8_WEIGHT_CACHE=0` for the BF16-backed control. Queue the
fixed-seed workflow at 512, 768 and 1024, changing both latent dimensions.
Restart with the override removed and repeat the same order. Check for
`verified INT8 weight cache hit`, compare decoded RGB and record server
process memory immediately after each prompt completes. No workflow edits
are needed to select the cache.

## 512x768 portrait generation on NPU (2026-12-13)

**Result.** Width 512, height 768 now runs through the installed ComfyUI
INT8 launcher with the existing Turbo V1.1 cache-backed loader. The latent
is `[1,16,1,96,64]`, with 1536 image tokens. Two independently executed
four-step prompts with the same seed produced bitwise-identical finite FP32
latents and pixel-identical 512x768 RGB images. Subsequent 512x512 and
768x768 prompts also completed in the same process.

**Implementation.** The wrapper's supported shape list now includes the
portrait latent. `rotary_embedding` accepts an explicit height-by-width
grid; the wrapper supplies 48x32 instead of inferring a square from 1536.
Square callers keep their previous coordinates. The existing BF16 and INT8
tiling handles 1024 real rows followed by 512 real rows padded to 1024,
dropping the padded output. AIR queries are padded the same way, but keys
are not: self-attention requires a new 1536-key `self1536` artifact.

The artifact was built with the existing `nq8pp` schedule (8 query cores,
two parallel heads), verified by ELF digest and installed alongside `self`,
`cross`, `self2304` and `self4096`. Compilation took 52.25 s. The ELF is
721,040 bytes, SHA-256
`5f7053940738490c323bcb884222ab588201b358acb70b5aaa875416158cfe30`.
The four changed installed Python files were backed up before replacement;
the launch scripts, packed weights and existing artifacts were left unchanged.
No release was published: alpha.4 still lacks `self1536`.

**Execution.** ComfyUI 0.38.0, Python 3.13.9, PyTorch 2.14.1+cpu,
`int8-attn-l1k64-nq8pp`, BF16 VAE clfix, Turbo V1.1, Euler/simple,
four steps, CFG 1, seed `314159265`. The positive prompt was
`a peaceful mountain village beside a turquoise lake, cherry blossom trees, detailed watercolor illustration, soft morning light, portrait composition`;
negative prompt empty. Requests used the local HTTP prompt API and a
repeat-conditioning node to force sampling rather than reuse the sampler's
cached output. A runtime probe depending on the sampler output recorded
each completed chain's dispatch count.

| Prompt | ComfyUI `Prompt executed` | NPU dispatches in last forward |
|---|---:|---:|
| 512x768, first | 50.16 s | 448 |
| 512x768, same-seed repeat | 12.99 s | 448 |
| 512x512, subsequent | 7.02 s | 224 |
| 768x768, subsequent | 18.17 s | 672 |

These are single observations, not matched benchmark medians. Prompt time
includes executed loading, sampling, VAE decoding and saving. Later prompts
reuse models and caches. The first portrait performed four boundary-checked
forwards; the repeat ran after those checks. Its latent SHA-256 is
`2c921d105008e19c86837058fbb354e8bc175bf2ac91f5cecd1eb34d8022ddd1`
and decoded RGB SHA-256 is
`a94ce63135cda2be6386add2aee80c164ddde07a8b585121d3d72d32d4464100`
for both runs. The inspected portrait was coherent, with no obvious tile
seams; this is not a quality-equivalence measurement.

**Reproduction.** Build and install the artifact using
[AIR attention at rectangular resolutions](../anima_xdna_poc/README.md#air-attention-at-rectangular-resolutions),
update the installed node source, and restart the usual INT8 launcher.
Use `EmptyCosmosLatentVideo` width 512, height 768, length 1, batch_size 1.
Force a second sampler execution (rather than accepting cached output) for
repeatability checks. The private HTTP driver is pinned by SHA-256
`78005832e62be48716e0bc78a99bfdbe4dc6cb8e5b6b252701d636fcd6773d93`;
paths, captures, binaries and the driver remain outside git.
Machine-readable results are in
[`evidence/anima-512x768-portrait.json`](evidence/anima-512x768-portrait.json).

**Limits.** Only one prompt/seed and the INT8 Turbo path were exercised on
hardware. Baseline BF16, AIR-only portrait generation, CFG > 1, LoRA, other
models and a new 1024x1024 hardware run were not tested here. Existing square
generation succeeded, but no pre-update square captures were compared.
CPU tests cover rectangular RoPE coordinates, CFG batch splitting, token
validation, missing artifacts, padded tails and sequential/overlapped INT8
parity; all 155 tests passed with five optional skips. AIR module verification
also passed separately in the compiler environment. AIR/INT8 remain
experimental and not quality-equivalent to the original path.

### Extension to 768x512, 768x1024 and 1024x768

The reverse 768x512 orientation reuses `self1536`, with a 32x48 rather
than 48x32 RoPE grid. The added 768x1024 and 1024x768 sizes use 3072
tokens, with 64x48 and 48x64 grids respectively. All three 1024-row
query/Linear tiles are full at 3072 tokens, so no tail padding is needed.
Both orientations share the newly built `self3072` AIR artifact while
retaining different positional coordinates.

The installed INT8 environment generated all three sizes twice through the
HTTP API. Each same-seed pair had bitwise-identical finite FP32 latents and
pixel-identical RGB images at the exact requested dimensions. Runtime
snapshots showed AIR active, no runtime error and four additional wrapper
calls per prompt; repeat-conditioning forced actual resampling. All three
first-run images were inspected, without obvious tiling seams.

The configuration was the same as above except that the positive prompt
omitted the final `, portrait composition`. The six runs were performed in
a fresh server process in the order below:

| Output (width x height) | Latent shape | First / repeat prompt | Last-forward NPU dispatches |
|---|---|---:|---:|
| 768x512 | `[1,16,1,64,96]` | 42.47 / 13.51 s | 448 |
| 768x1024 | `[1,16,1,128,96]` | 22.42 / 21.68 s | 672 |
| 1024x768 | `[1,16,1,96,128]` | 22.29 / 22.03 s | 672 |

These are ComfyUI `Prompt executed` observations, not benchmark medians.
Only the first 768x512 prompt includes initial model loading and the first
four boundary-checked forwards; subsequent sizes reuse the model and caches.
The 3072-key `nq8pp` artifact compiled in 25.76 s, is 721,040 bytes and has
SHA-256 `5436ce3400555c8208d6a3b8dffac7c4222c3aa1b5a5ab7d9c92de3caa819ef2`.
The three further changed installed source files were backed up before
replacement. Existing artifacts and launchers were retained. The alpha.4
bundle includes neither rectangular artifact.

The private driver SHA-256 is
`9f16d1b58b52ca90423545d03e1e63fc9a5de75a698eeccdadc85b27d2b1b304`;
its input prompt template SHA-256 is
`064aadcf988ae985773f5cf5e64a8813aed0d104c796767e9f4691f3011e46a4`.
The evidence JSON's `rectangular_extension` records image/latent hashes,
grid sizes, timings and dispatches. The CPU suite again ran 155 tests with
no failures and five optional skips; AIR module verification, including
3072 keys, also passed in the compiler environment.

This remains a single-prompt, single-seed INT8 experiment per size. No
BF16/FP32 quality control, CFG > 1, LoRA or other model was tested in this
extension. Repeatability does not establish equivalence to the original
pipeline. The test server was stopped afterwards; the installed source and
artifacts remain available through the usual launcher.

## 512x1024 and 1024x512 on NPU (2026-12-17)

Both orientations use two full 1024-row tiles and one shared `self2048`
AIR artifact. The height-by-width RoPE grids are 64x32 and 32x64 respectively.
The `nq8pp` build took 30.10 s. See the [build commands](../anima_xdna_poc/README.md#air-attention-at-rectangular-resolutions);
the alpha.4 bundle does not include this artifact.

The installed INT8 launcher used the same Turbo V1.1 settings and prompt
as the 768x512 extension above. Each size ran twice with the same seed
and forced resampling, then once with `LoadImage` reading the first PNG
and `VAEEncode` replacing the empty latent (`denoise=0.5`, same Qwen VAE).
The six prompts ran in the order shown, in one fresh ComfyUI process.

| Width x height | Latent | Text-to-image first / repeat | Image-to-image |
|---|---|---:|---:|
| 512x1024 | `[1,16,1,128,64]` | 46.94 / 13.34 s | 15.18 s |
| 1024x512 | `[1,16,1,64,128]` | 13.34 / 13.16 s | 15.18 s |

All six prompts produced finite FP32 latents and nonblank RGB images
at the requested size. Each added four wrapper calls with 448 NPU
dispatches in the last forward. Both text-to-image repeats matched
the initial latent and RGB hashes exactly. Each image-to-image result
differed from its input. These are individual `Prompt executed` times;
the first includes loading and initial boundary checks. One prompt and
seed are not a quality comparison with BF16. See `aspect_2_1` in the
[evidence JSON](evidence/anima-512x768-portrait.json) for hashes and conditions.

## NPU-only denoising feasibility: Turbo V1.1 (2026-12-19)

The release of [FastFlowLM's NPU inference engine and kernel sources](https://github.com/ROCm/FastFlowLM/tree/c4447f9f4e44ba26671d63b3b49a0d3de61c6568/flm-dev-kit)
prompted us to explore NPU-only denoising for image generation. The
hybrid Anima sampler already ran its large matrix products on XDNA 2.
Could the intermediate tensors stay on the NPU all the way through the
next Euler update? We used the existing MLIR-AIR, Peano and XRT toolchain
to investigate, starting with a BF16 buffer shared between two NPU
kernels without a host readback. This first experiment tested the handoff
in isolation, not a complete Anima block or sampler.
[Measurements and probe hashes](evidence/npu-denoising-feasibility.json).

**Boundary.** Keep tokenization, Qwen and the Anima text adapter on CPU up
to the prepared `[1,512,1024]` context, and decode the returned latent with
the CPU VAE. For a strict denoising path, start with noise and the schedule
as inputs. Run all latent, timestep, DiT and sampler tensor arithmetic on
the NPU, including the first step and cache misses. CPU orchestration,
weight loading, dispatch, waits and cancellation are not inference math.
Use fixed RoPE tables for a fixed grid. A CPU reference may run separately
for validation but must not supply any production intermediate.

**Measured control.** Run the installed cache-backed INT8/AIR nodes
headlessly with `--cpu`, using the [1024 workflow](../examples/workflows/anima_xdna_cache_backed_1024.json)
prompts, fixed seed `700755787614899`, eight Euler/simple steps, CFG 1,
batch 1, no LoRA. Use `nodes.common_ksampler` twice in one inference-mode
process, resetting only the profile counters before each sample. Time each
call separately from loading, CLIP encoding and VAE decode. The first took
80.065 s (including four forwards with reference checks); the warm repeat
took 44.665 s. Each had 8 forwards and 7,168 NPU dispatches. Both finite
latents matched bit for bit. One CPU VAE decode of the repeat took 5.858 s.
These are individual timings for the hybrid baseline.

Warm `OptimizedInt8Runtime.stages` entries with zero dispatches, grouped
by suffix across 8 steps, 28 blocks and four 1024-query tiles per block:

| Host operation | Calls | Summed wall ms |
|---|---:|---:|
| LayerNorm, modulation and quantization | 672 | 4,167.3 |
| QKV dequantization, Q/K RMSNorm, self RoPE and head layout | 1,792 | 3,850.2 |
| Dequantization and gated residual | 2,688 | 1,803.2 |
| MLP dequantization, BF16 erf-GELU and row quantization | 896 | 1,787.8 |
| AIR output layout and row quantization | 1,792 | 757.2 |

The 12.366 s sum is **not** removable latency. Tile work overlaps NPU
execution, and these timers omit other CPU work, including context
quantization inside the cross-QKV stage. `SharedRuntime.forward` also
spent 160 ms before and 344 ms after the chains. Stage counters report
31.0625 GiB to device and 91 GiB from device per warm sample. These are
logical buffer sync sizes on shared memory, not measured bus traffic or
memory capacity.

**Transport probe.** Use `AIRAttentionBackend` with `self` or `self4096`
as producer and `cross` as consumer. For each producer, fill fixed random
K/V pairs and vary one BF16 `[16,1024,128]` query tile eight times. For
the control, call `finish`, copy the result to the consumer query and run
normally. For the test, zero and sync the ordinary consumer query, rerun
the producer into a separate output slot, call `wait2()` only, then bind
that output BO as argument 0 of the second `pyxrt.run`. Keep the consumer
K/V resident and read back only its final result. All 16 results matched
the copied controls bitwise and differed from the zero-query control.
This tests BO handoff, not a valid self-to-cross model shortcut, zero
physical memory traffic, or compatibility of arbitrary ELF pairs.

**Next implementation gates:**

1. Start at 512x512, one 1024-row tile. Chain `ff.proj_in` to a new
   NPU dequantize/GELU/requantize kernel and `ff.proj_out`. Keep both
   INT8 values and FP32 row scales in BOs. At 1024x1024 this boundary
   alone accounts for 28 GiB read back and 7 GiB uploaded. Check the
   INT32 inputs, BF16 rounding points, 8192-wide row maxima, ties-to-even
   and zero rows against `FusedMiddle`. Its 256 KiB host lookup table
   needs a different storage or evaluation strategy on the NPU.
2. Keep hidden states, skips, gates and scales resident through one
   block, then all 28. Port the other four host groups above, context
   quantization and SiLU/AdaLN. `install_profile` requires host AdaLN;
   a warm cache hides 672 linear pairs computed on the first sample.
   Separate cross K/V from Q to reuse it per block for unchanged
   conditioning. Preserve full K/V across query tiles at 4096 tokens.
3. Replace the wrapper's patch projection (68 to 2048), timestep embedding
   and normalization, final AdaLN/LayerNorm, projection (2048 to 64) and
   unpatchify. A MODEL wrapper alone still leaves ComfyUI FLOW prediction,
   Euler updates and latent format conversion on CPU. Use a dedicated
   sampler path to own that loop, returning the final VAE-ready latent.
4. Reject unsupported configurations rather than falling back. Trace
   both cold and warm runs for CPU tensor operations and intermediate
   BO syncs, including work outside `execution.host`. Compare per-stage
   outputs, step latents and decoded RGB against the same INT8/AIR
   control before scaling to 1024x1024. Repeatability is not BF16 parity.

## 512x512 AIR MLP and gated residuals (2026-12-19)

Phase 1 and the residual part of Phase 2 run on Strix. This is a
**correctness experiment**, not a replacement for the faster hybrid path.
The [measurements, hashes and counters](evidence/air-mlp-512.json) compare
against the existing INT8/AIR profile, not BF16 or another application.

Use this source revision for the node and the existing
[INT8/AIR installation](../README.md#enabling-the-experimental-int8-profile)
for its DLLs, weights and projection/attention artifacts. From the source
root with the XDNA Python environment active (MLIR-AIR, Peano, Triton-XDNA,
PyTorch and XRT), build in a fresh, short ASCII directory outside the checkout:

```powershell
$work = "<ABSOLUTE_BUILD_DIRECTORY>"
python -B -m examples.air_mlp --work-dir $work
if ($LASTEXITCODE) { throw "AIR MLP build failed" }
$env:ANIMA_XDNA_AIR_MLP_DIR = $work
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

The root and `residual` subdirectory each need their own `manifest.json`
and `aie.elf`. The runtime checks kind, shape, kernel name and SHA-256 before
opening XRT. Use only trusted local builds. The variable must be set before
node import; other grids are refused. Remove it and restart for the control.
The ordinary runtime bundle does not supply these two ELFs. Some development
builds hit an `aircc.exe` access violation on Windows; a failed build is not
usable. The recorded pair was built together in a clean directory.

**Design.** The [FastFlowLM Gemma3 GELU design](https://github.com/ROCm/FastFlowLM/tree/c4447f9f4e44ba26671d63b3b49a0d3de61c6568/flm-dev-kit/FLM_Xclbin/Gemma3/gemma_npu_lm_bin)
informed the tiled lookup approach. No FastFlowLM runtime is required.
Two groups of four cores process eight tokens at a time. Accumulators and
outputs use direct shim DMA; parameters broadcast from separate L2 buffers.
The MLP kernel consumes eight 1024-element chunks per row. It rounds the
FP32 dequantization to BF16, applies erf-GELU using a 6656-byte signed BF16
table and short tails, then computes the 8192-element absolute maximum.
For quantization, eight exponent steps below the peak even the largest
possible ratio rounds to zero. A local table therefore needs at most 1025
magnitudes per row, retaining FP32 division and nearest-even rounding.

The INT32 `ff.proj_in` output, INT8 GELU values, FP32 row scales and INT32
`ff.proj_out` output are passed as XRT BOs without host synchronization.
The second kernel rounds projection, gated product and residual sum to BF16
separately. It also handles both attention exits. The first four forwards
still read attention output projections for the CPU oracle. Each block
uploads its first skip, then alternates two BOs for the next two skips,
avoiding 224 additional 4 MiB uploads per image. Results are still read back
for host normalization and independent block checkpoints.

**Matched run.** Use the feasibility control's model, prompts, seed,
Euler/simple, CFG 1 and `--cpu`, but set the latent to `[1,16,1,64,64]`
and use four steps. Run `nodes.common_ksampler` twice in each fresh process,
resetting counters only; decode both on the CPU with Qwen BF16/clfix.
The first call includes four checked forwards. Hash contiguous raw latent
bytes and `(image * 255).clamp(0, 255).byte()` in NHWC order.

| Path | First sampler (s) | Repeat (s) | NPU dispatches per image |
|---|---:|---:|---:|
| INT8/AIR control | 12.349 | 4.996 | 896 |
| AIR MLP + three gated residuals | 79.196 | 69.755 | 1344 |

All four latents and decoded RGB arrays matched bitwise. This is one seed,
one machine and one warm repeat per path. Warm logical sync sizes fell from
12,213,813,248 to 7,046,430,720 bytes device-to-host and from 4,521,459,712
to 4,060,872,704 bytes host-to-device. These are not physical bus counters.
The scalar FP32 middle still took 31.69 s and the three residual stages
33.84 s combined. Next gates are LayerNorm, modulation, Q/K RMSNorm, RoPE,
layout and quantization. AdaLN, patch/timestep/final layers and Euler also
still use the CPU; the text encoder/adapter and VAE remain on CPU by design.

**Phase 2 LayerNorm gate (not passed).** In a separate four-step control,
shadow all three `entry` calls per block without feeding the candidate back
into the model. Subtract the FP32 row mean, multiply by the reciprocal
square root of the mean squared centered values plus `1e-6`, then round to
BF16. Apply the same `FusedIO.modulate_quantize` with the original shift
and scale. Compared with `F.layer_norm`, this CPU two-pass candidate changed
107,838 BF16 values, 645 INT8 values across 254 of 336 calls and one FP32
row scale. Even the quantized boundary is sensitive to reduction and rounding
order. Do not substitute that algorithm in the AIR path; first match the
deployed CPU reduction and rounding on captured inputs.

## 512x512 complete NPU block (2026-12-19)

Phases 2 and 3 reached **one complete transformer block**, not a complete
NPU denoiser. [Recorded runs and hashes](evidence/air-block-512.json).
The opt-in replaces block 0 on every forward, including the first. It
requires the cache-backed loader, native BF16 Turbo V1.1, its verified INT8
weight cache, no LoRA, batch 1, 1024 image tokens and 512 unmasked context
tokens. Invalid inputs or missing artifacts stop execution; there is no
CPU retry. Blocks 1–27 still use the hybrid INT8/AIR path.

**Build and run.** Use the same source checkout, toolchain and installed
INT8/AIR dependencies as in the MLP experiment. In a fresh shell, choose
a new short ASCII directory outside the checkout:

```powershell
$work = "<ABSOLUTE_BLOCK_BUILD_DIRECTORY>"
python -B -m examples.air_block --work-dir $work
if ($LASTEXITCODE) { throw "AIR block build failed" }
$env:ANIMA_XDNA_AIR_BLOCK_DIR = $work
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

Keep `ANIMA_XDNA_AIR_MLP_DIR` unset, `ANIMA_XDNA_INT8_WEIGHT_CACHE=1`
and the profile's `ANIMA_XDNA_ADALN_DEVICE=host` for the remaining blocks.
The new block does **not** use host AdaLN. Each of `silu`, `down`, `up`,
`norm`, `context`, `heads`, `heads512`, `av`, `mlp` and `residual` needs
its own trusted `manifest.json` and `aie.elf`. The six-argument residual
reads the gate directly from the modulation BO; the earlier five-argument
MLP experiment is not interchangeable. Unset the block variable and restart
for the control. No new binaries are included in the runtime bundle.

**Boundary.** The CPU supplies BF16 hidden state, context, embedded timestep
and shared modulation, packs FP32 cosine/sine rows, validates inputs, loads
weights and drives XRT. The block uses 31 launches:

| Operation | Launches |
|---|---:|
| SiLU and context quantization | 2 |
| Three pairs of AdaLN GEMVs and three LayerNorm/modulation/quantization passes | 9 |
| Self and cross attention: QKV chain, three head preparations, AIR attention, AV layout/quantization and output projection each | 14 |
| MLP projections and dequantize/GELU/requantize | 3 |
| Gated residuals | 3 |

Intermediate tensors, including row scales, stay in XRT BOs. Strided DMA
handles head layouts; two hidden-state BOs alternate across the residuals.
Each launch waits for completion without host readback. At the block exit
the CPU reads, copies and checks one `[1,1024,2048]` BF16 result. The
standalone first/repeat took 2739/2662 ms, uploading 81,936,384/6,307,840
bytes and downloading 4,194,304 bytes each. These are logical sync sizes,
not physical bus traffic. The surrounding model's patch/timestep and final
layers, RoPE table construction, FLOW conversion and Euler update are not
part of this block. Text encoding and VAE decode remain on CPU by design.

**Precision.** Instead of the two-pass candidate above, LayerNorm follows
the measured eight-lane Welford reduction, widens intermediate multiply-adds,
uses integer square root with FP32 rounding and applies `x * inv - mean * inv`
before BF16 rounding. Q/K preparation applies RMSNorm and, for self attention,
split-half RoPE. Explicit compiler-rt FP32 addition avoids differences in
the native scalar reductions. Peano uses `-Oz` for `norm` to fit instruction
memory and `-O2` otherwise.

The first captured input alone missed a failure: sequential GEMV accumulation
changed one `norm3.up` element on the third input and one `norm2.down` element
on the fourth. Accumulating the high word of each BF16 pair first, as in the
host's AVX-512 BF16 dot product, with rounded FP32 addition fixed both.
For a separate diagnostic replay, capture the control's block 0 inputs on
all four forwards, rerun each against the verified cache and read back each
gated residual. All 12 BF16 arrays matched the corresponding hybrid checkpoints
bitwise. These extra reads are excluded from the normal measurements.

**Integrated run.** Repeat the preceding four-step ComfyUI protocol with
seed `700755787614899`, using fresh processes and the same cached weights.
Sampler times exclude model loading, text encoding and CPU VAE decode.

| Path | First sampler (s) | Repeat (s) | Dispatches per image | First four forwards: hybrid checks |
|---|---:|---:|---:|---:|
| INT8/AIR control | 11.586 | 4.925 | 896 | 1904 |
| NPU block 0 + 27 hybrid blocks | 22.283 | 15.442 | 988 | 1836 |

All four latent hashes and all four decoded RGB hashes matched their
respective controls. The 1836 checks cover only the remaining hybrid
blocks. This is one seed on one host, not a general accuracy guarantee or
a comparison with the BF16 baseline. One development process exited with
an access violation after sampling; the cause was not established. The
experimental runtime now releases XRT resources before interpreter teardown.
Both final experimental processes exited normally. The next section extends
this experiment to all 28 blocks and updates the `down` kernel.

## 512x512 resident NPU chain (2026-12-19)

Phase 4 runs all 28 Turbo V1.1 transformer blocks on Strix, including the
first forward. [Measurements and hashes](evidence/air-chain-512.json).
This is not yet NPU-only denoising: ComfyUI still performs the outer model
operations and Euler updates on CPU. Text encoding and VAE decode remain
on CPU by design.

**Reproduce.** Use the source node from this revision, the same XDNA build
environment and INT8/AIR dependencies as above. Use a fresh, short ASCII
build directory outside the checkout. Do not reuse the earlier `down` ELF.

```powershell
$work = "<ABSOLUTE_CHAIN_BUILD_DIRECTORY>"
python -B -m examples.air_block --work-dir $work
if ($LASTEXITCODE) { throw "AIR chain build failed" }
Remove-Item Env:ANIMA_XDNA_AIR_BLOCK_DIR, Env:ANIMA_XDNA_AIR_MLP_DIR -ErrorAction SilentlyContinue
$env:ANIMA_XDNA_INT8_WEIGHT_CACHE = "1"
$env:ANIMA_XDNA_AIR_CHAIN_DIR = $work
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

Use **Load Anima XDNA (Cache-backed)** with native BF16 Turbo V1.1, no
LoRA, 512x512 and unmasked 512-token context. Keep the launcher's profile
settings, including `ANIMA_XDNA_ADALN_DEVICE=host`: this setting is checked
by the parent profile, but the chain bypasses the hybrid block hooks and
does not instantiate the four fused CPU helpers. Only the full range
`[0,28)` is supported. To return to hybrid, remove `ANIMA_XDNA_AIR_CHAIN_DIR`
and restart. No local build products or captured tensors are distributed.

**Residency.** Before the first dispatch, the verified INT8 cache supplies
28 distinct sets of projection weights, scales, BF16 AdaLN weights and Q/K
parameters. Their XRT BOs total 2,117,599,232 bytes, excluding scratch and
runtime overhead. Residency means reuse of device-accessible BOs, not storage
of all weights in on-chip SRAM. A cache key becomes reusable only after all
sets load. Session suspension releases the BOs; reopening repopulates them.
The host checks cancellation between weight sets and between blocks.

Each forward uploads the five inputs once and runs SiLU and text-context
quantization once, then 29 launches per block (814 total). Two 4 MiB
hidden-state BOs alternate across all 84 residuals. The CPU waits for each
launch but never reads or repacks intermediate activations. Blocks 0–26
expose metrics only. Block 27 returns one owned BF16 tensor. The hybrid
warm-up oracle is deliberately not run inside this path.

**Accuracy.** Replaying the first input with the earlier GEMV exposed the
first mismatch in block 1, `norm2.down`. The host accumulates each 2048-wide
dot product as four 512-wide FP32 partial sums, combining them in order.
Across all 336 down projections, simulation of the old sequential reduction
changed 45 BF16 elements; pairwise tree combination changed 5; ordered
combination changed none. The new `anima_block_down_v2` implements the
ordered reduction while preserving high-word-first BF16 pairs.

For a separate diagnostic, capture the four control chain inputs and each
block's output. Replay each input through the resident chain, reading each
block's final residual for comparison only, never feeding it back. All 112
BF16 outputs matched bitwise. The evidence records a digest per step over
the concatenated 28 raw SHA-256 digests in block order. These diagnostic
reads are **not** included in the runs below.

**Normal execution.** Use the preceding four-step `common_ksampler` protocol
with seed `700755787614899`, CFG 1, Euler/simple and CPU Qwen VAE. Run
twice without closing the model. Compare with the [hybrid control](evidence/air-block-512.json)
from the single-block experiment. Both final latents and decoded RGB arrays
matched that control bitwise. This is one seed and one host, not a claim
of general equivalence or of parity with the unquantized model.

| Resident chain | Sampler (s) | CPU VAE (s) | Chain H2D bytes | Chain D2H bytes |
|---|---:|---:|---:|---:|
| First | 295.982 | 1.460 | 2,142,830,592 | 16,777,216 |
| Repeat | 293.683 | 1.356 | 25,231,360 | 16,777,216 |

Each image used 3,256 NPU launches. The repeat uploaded only 6,307,840
input bytes per step and no weights. These are logical sync sizes, not
hardware traffic counters. LayerNorm with modulation and quantization alone
took 144.83 s of the repeat. The warm hybrid sampler took 4.925 s.

## 512x512 NPU denoising loop (2026-12-19)

Phase 5 runs **VAE-format input through VAE-format output** on Strix for
Turbo V1.1. [Measurements and hashes](evidence/air-denoise-512.json).
ComfyUI still prepares the input shape, noise and schedule on CPU. The CPU
also runs Qwen and the Anima text adapter, prepares fixed RoPE and frequency
tables, validates inputs, controls XRT and progress, and decodes with the
VAE. The default path does no CPU model or sampler arithmetic between the
input upload and final download. This is a correctness experiment, not a
speedup.

**Reproduce.** Build the Phase 4 chain as above, then the 15 denoising ELFs
in a separate fresh, short ASCII directory with the same environment:

```powershell
$den = "<ABSOLUTE_DENOISE_BUILD_DIRECTORY>"
python -B -m examples.air_denoise --work-dir $den
if ($LASTEXITCODE) { throw "AIR denoise build failed" }
$env:ANIMA_XDNA_AIR_CHAIN_DIR = "<ABSOLUTE_CHAIN_BUILD_DIRECTORY>"
$env:ANIMA_XDNA_AIR_DENOISE_DIR = $den
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

Use **Load Anima XDNA (Cache-backed)** with no LoRA as in Phase 4. Select
ComfyUI's plain `euler` without options, CFG exactly 1, one positive
conditioning with only the `[1,512,1024]` adapted text context, no mask,
a batch-1 512x512 latent and a decreasing schedule in (0, 1] ending at 0.
Custom sampler or prediction wrappers, patches, altered FLOW sampling,
non-Wan21 formats and unsupported shapes are rejected. Remove both
variables and restart to return to hybrid.

**ComfyUI boundary.** `SAMPLER_SAMPLE` would miss both latent conversions.
The `OUTER_SAMPLE` wrapper instead replaces `inner_sample` on just the
current CFG guider and removes the override in `finally`. ComfyUI retains
model preparation, `pre_run`, conditioning and cleanup. Anima's text
adapter does not need a normalized latent. Bypassing the wrapper to call
the hybrid model forward is rejected in this mode.

**Device boundary.** Before mixing in noise, `nonzero` reduces the
magnitudes of the 4,096 FP32 values per channel, ignoring the sign bit of
zero. `latent` checks all 16 flags on device. Only an entirely empty input
skips normalization; otherwise **all** channels use `(x - mean) / std`.
The constants come from the active Wan21 format, with scale factor 1.
The final Euler result needs no inverse FLOW scaling at sigma zero.
`latent` writes `x * std + mean` into the idle Euler buffer before download.
The input and output transforms matched ComfyUI bitwise on signed zeros,
a single nonzero last element and a random tensor (65,536 values each).

**Kernels.** `examples/air_denoise.cc` uses software FP32 arithmetic,
integer fused multiply-add and square root, a SLEEF-style exponential,
4-lane dot products and 8-lane LayerNorm moments. An unsplit final
projection timed out once on the second step. `patch0/1` and `flinear0/1`
now each cover 512 tokens using disjoint DMA offsets in the same BOs.
Each half took 1.87–1.97 s in isolation; both complete projections matched
the four captured hybrid steps bitwise. Keeping all contexts open then
failed to create an AIR attention context (`0xc01e0009`). The runtime
opens the `nonzero`, `latent` and `ingest` contexts only for their
respective dispatches; the BOs stay resident.

**Timestep features.** The NPU uses binary64 Taylor series on [0, 1] and
rounds to FP32. The matching hybrid control uses NumPy binary64 sin/cos of the same FP32
arguments, rounded to FP32. This is not a general correct-rounding claim.
For the empty input the stock host vector library differed in 82, 72, 70
and 71 of the 2,048 features. Against stock hybrid the default image had
18.8 dB RGB PSNR (39.0 dB for the nonzero input).
`ANIMA_XDNA_AIR_DENOISE_SINUSOID=host` is a **verification mode**, not
NPU-only: it prepares all timestep features on the CPU before the loop
and matches the stock hybrid control for these inputs.

**Execution.** Before dispatch, upload the raw latent, noise, context,
format parameters, tables, sigma pairs and, on first use, weights. Four
launches prepare the initial latent and context. Each step runs 825
launches (824 with host sin/cos), including 29 per block. The Euler update
writes to the other of two device buffers. A final conversion makes 3,305
launches per four-step image (3,301 with host sin/cos). Optional progress
copies of `x0` and `x` never feed the loop. With `callback=None`, the only
readback is the 262,144-byte FP32 VAE input.

**Boundary comparison.** Use the Phase 4 prompt, seed `700755787614899`,
four steps and Euler/simple. Run `nodes.common_ksampler` with two FP32
inputs of shape `[1,16,1,64,64]`: zeros at `denoise=1`, and a deterministic
nonzero input at `denoise=0.5` with flattened element `i` equal to
`((i % 257) - 128) / 64`. The second schedule starts at 0.75, so noise
mixing retains 25% of the normalized input rather than hiding a missing
conversion. Run each against both hybrid controls with identical noise.

Trace `CFGGuider.outer_sample`, `AIRBlock._upload`, `AIRDenoise._download`
and `vae.decode` using raw contiguous tensor hashes. The input hash
survived through upload. The last download, sampler result and actual VAE
argument had identical hashes. No `BaseModel.process_latent_in/out` or
`Wan21.process_in/out` calls occurred on the sampler thread in the six
resident runs. The hybrid controls called both pairs for nonzero inputs
and the output pair only for zeros. All four `x0`/`x` callback pairs,
final latent and decoded RGB matched the respective control bitwise.
Repeating with `latent_preview.prepare_callback` returning `None` left
both NPU outputs unchanged. Callback hashes concatenate raw SHA-256
digests of `x0` then `x` in step order before hashing again.

| Sin/cos | Input | Callback | Sampler (s) | CPU VAE (s) | H2D bytes | D2H bytes |
|---|---|---|---:|---:|---:|---:|
| NPU | Nonzero, cold | Yes | 327.244 | 1.436 | 2,157,470,272 | 2,359,296 |
| NPU | Zero, warm | Yes | 324.333 | 1.290 | 2,626,112 | 2,359,296 |
| NPU | Zero, warm | No | 323.811 | 1.406 | 2,626,112 | 262,144 |
| NPU | Nonzero, cold | No | 326.989 | 1.381 | 2,157,470,272 | 262,144 |
| Host | Nonzero, cold | Yes | 328.063 | 1.489 | 2,157,503,040 | 2,359,296 |
| Host | Zero, warm | Yes | 325.175 | 1.313 | 2,658,880 | 2,359,296 |

Cold means the first sample after model loading. Sizes are logical sync
bytes, not bus counters. In the warm NPU run with progress, the 336 block
LayerNorm, modulation and quantization launches took 143.27 s; both
projections together took 30.72 s. These are individual measurements on
one machine and one seed, not evidence of general parity with BF16.

## 512x512 vector block normalization (2026-12-19)

Phase 6 starts with an **optional, approximate** replacement for the three
`layer_norm_modulation` launches in each resident transformer block.
The reference `norm` ELF, AdaLN GEMVs, final denoiser `fnorm`, attention
and all other stages stay unchanged. [Measurements and hashes](evidence/air-fast-norm-512.json).

**Reproduce.** Keep the Phase 4 chain directory and, for full NPU denoising,
the Phase 5 denoising directory. In the same build environment, use a
separate short ASCII directory:

```powershell
$fast = "<ABSOLUTE_FAST_BUILD_DIRECTORY>"
python -B -m examples.air_block --work-dir $fast --stages norm_fast
if ($LASTEXITCODE) { throw "AIR fast normalization build failed" }
$env:ANIMA_XDNA_AIR_FAST_NORM_DIR = Join-Path $fast "norm_fast"
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

The variable selects the directory **containing** `manifest.json` and
`aie.elf`, not its parent. It requires `ANIMA_XDNA_AIR_CHAIN_DIR`. Only
the selected normalization kernel is opened. A missing, incompatible or
corrupt fast artifact is an error, not permission to retry on CPU or use
the reference ELF. Remove the fast variable and restart to return to the
reference chain. The default chain build does not build `norm_fast`.

**Arithmetic.** For each 2,048-wide BF16 row, 32-lane products accumulate
the sum and sum of squares in FP32. If the variance estimate is at most
0.001 times the squared mean, recompute from centered BF16 values to avoid
cancellation. Use `invsqrt` with epsilon `1e-6`. Split the normalization
gain and reciprocal quantization scale into three BF16 terms, accumulating
from smallest to largest. Round the modulation factor, normalized value,
product and shifted value to BF16. Divide the row peak (floored at `1e-12`)
by 127 for the FP32 scale. Adding `1.5 * 2^23` to the scaled values gives
unit FP32 spacing; pack the low bytes without saturation. Reduction order
and reciprocal arithmetic differ from the CPU-compatible reference.

**Routing.** Eight independent column streams use four cores each. A
column splits 32 tokens across four cores; each core receives the shift
and scale and eight tokens in one transfer. It reuses the modulation
factor, then returns 4,096 packed words and eight scale words together.
Four separate memtile buffers per column let two shim streams drain values
and scales into the existing BOs. A shared output buffer timed out, as
did a sequential parameter refeed lowered to only one shim transfer.
Explicitly emitting four transfers per column worked. No extra XRT
dispatch, CPU normalization or intermediate download is required.

**Matched stage timings.** Replay block 0's three inputs (the block input
and the first two residual outputs) on each of four captured steps. For
each input precompute the corresponding pair of AdaLN linear layers plus
`temb` once and pass the same BF16 tensors to both implementations.
Time the 10-thread CPU `F.layer_norm(..., (2048,), eps=1e-6)` and AVX-512
`FusedIO.modulate_quantize` together. Time `AIRBlock._dispatch` from run
construction through `wait2` with resident BOs, excluding diagnostic
uploads and reads. Neither side includes the AdaLN GEMVs. Discard the
initial call and four warmups per input before 28 measured repetitions
each. Repeat with alternating CPU/NPU calls after four warmup pairs.

| 336 calls per device | CPU median / p95 (ms) | NPU median / p95 (ms) |
|---|---:|---:|
| Separate bursts | 0.426 / 0.580 | 1.079 / 1.141 |
| Alternating | 0.446 / 0.613 | 1.146 / 1.225 |

CPU parity was **not** reached. In a separate continuous 100-call test
after 11 warmups, a control copying every other 64-byte input vector
and emitting unit scales with the same DMA schedule took 0.571 ms median;
the vector kernel took 0.783 ms. These include host launch, data movement
and device work, not a measurement of fixed XRT overhead. Do not subtract
the control from the end-to-end timings.

**Full loop.** The Phase 5 zero input, same noise, NPU sin/cos and no
progress callbacks gave the following warm runs. The reference is the
previously recorded run, not a new paired series. Times exclude CPU VAE.

| Kernel | 336 block normalization calls (s) | Mean per call (ms) | Sampler (s) |
|---|---:|---:|---:|
| Reference | 143.046 | 425.733 | 323.811 |
| Fast | 0.345 | 1.027 | 184.458 |

Both ran 3,305 dispatches with 2,626,112 logical H2D bytes and just the
final 262,144-byte download. The stage was 414x faster; the sampler was
43.0% shorter. The stage now accounts for under 0.2% of the sampler.
Q/K/V preparation alone took 69.88 s in the fast run.

**Numerical comparison.** In a separate diagnostic run, read back both
inputs and outputs at every block normalization and recompute the CPU
result on those same inputs without feeding it back. Of 704,643,072 INT8
entries, 5,846 differed by one and none by more; one of 344,064 FP32
scales differed. Maximum per-call relative L2 error after dequantization
was 0.103%. This is a local comparison, not an error bound across steps.
The diagnostic and normal fast runs produced identical latent and RGB
bytes. Against the reference NPU run the final latent relative L2 error
was **31.76%** and RGB PSNR was **17.83 dB**. Hair and clothing details
changed despite the small local differences. One seed does not establish
perceptual equivalence or general quality.

## 512x512 vector QKV preparation (2026-12-19)

The second Phase 6 opt-in replaces `heads` and `heads512` in the resident
chain. It does **not** change the INT8 projection GEMMs, AIR attention,
AV quantization or how the fixed RoPE table is made. It is independent of
fast block normalization. [Measurements and hashes](evidence/air-fast-qkv-512.json).

**Reproduce.** Keep the Phase 4 chain and Phase 5 denoising directories.
For the measured comparison, also keep the preceding `norm_fast` selection
on both sides. Build in a short ASCII path in the same AIR/Peano environment:

```powershell
$qkv = "<ABSOLUTE_FAST_QKV_BUILD_DIRECTORY>"
python -B -m examples.air_block --work-dir $qkv --stages heads_fast heads512_fast
if ($LASTEXITCODE) { throw "AIR fast QKV build failed" }
$env:ANIMA_XDNA_AIR_FAST_QKV_DIR = $qkv
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

Unlike the single `norm_fast` directory, `$qkv` is the **parent** of
`heads_fast` (1,024 tokens) and `heads512_fast` (512 tokens). Each must
contain its own manifest and `aie.elf`. The runtime checks both kinds,
shapes, kernel symbols and ELF digests before opening XRT contexts. No
fallback or extra contexts: only the selected pair is opened. The default
chain build still emits the reference pair. Remove the QKV variable and
restart to restore it. Rebuilding the fast pair in another directory gave
identical objects and ELFs. Moving shared vector helpers to `air_vector.h`
also preserved the `norm_fast` object, all 32 core ELFs and the comparison
results for its 15 replay cases, though that rebuild's outer ELF differed.
The full runs below used the original measured `norm_fast` ELF.

**Arithmetic and layout.** Split 32 INT32 accumulators into unsigned low
and signed high halves. Construct FP32 values with mantissa units of one
and 65,536 respectively, remove their biases, then add. This avoids a
single-bias conversion that would lose large dot products. Multiply first
by the row scale, then by the channel scales with Peano's
`mul_elem_32_accuracy_safe`, and round to BF16. V stops here. For each
128-wide Q/K head, accumulate squares in 32 FP32 lanes, combine four
groups of eight and sum lanes in order. Apply `invsqrt` with epsilon
`1e-6`, round to BF16, apply the BF16 norm weights and round again.
Self-attention Q/K also rotate paired 64-wide halves, using each half's own
cosine and sine values. The inverse and rotary factors each use three BF16
components with FP32 accumulation. This is approximate even with the
reference reduction order.

Eight columns each process eight tokens per group, two per core. One shim
stream carries the accumulators; the other sends 2,048 weight scales, 88
words of padded norm weights and mode, eight row scales and eight rotary
rows. The column memtile distributes the shared prefix plus each core's
two rotary and accumulator rows. The return DMA transposes the four
cores' results to contiguous BF16 `[16, tokens, 128]` for the existing
attention BOs. The six XRT arguments and launch counts are unchanged.

**Isolated replay.** Recreate the two attention inputs at block 0 from
the block input and first residual at each of four captured steps. Use
the corresponding BF16 AdaLN parameters, quantize the modulated activations
and context, then form INT32 projections with the cached INT8 weights.
Exclude this setup, uploads and diagnostic reads. Compare the same tensors
with `prepare_reference` and time three resident NPU launches through
`wait2` versus one 10-thread AVX-512 `FusedAttention.prepare` into
preallocated outputs. After four warmups per burst, measure 28 repetitions
per input (112 triples per row below). Times are median / p95 in ms.

| Q/K/V | CPU | NPU |
|---|---:|---:|
| Self, 1024/1024/1024 | 1.373 / 1.583 | 5.092 / 5.289 |
| Cross, 1024/512/512 | 0.824 / 0.961 | 4.181 / 4.394 |

The NPU is still slower than the fused CPU stage in isolation. Its benefit
here is relative to the scalar **NPU** path, without an intermediate host
round trip. For the 24 replay outputs, changing from fast products and
tree reduction to the selected arithmetic reduced numerical differences
from 415 to 216 out of 41,943,040 BF16 values. Separate probes used zeros,
signed 16-bit boundaries, large dot products, a last-channel impulse and
different rotary halves. Unit-scale V matched numerically at both token
counts, including INT32 minimum and maximum.

**Full loop.** Use the same 512x512 Turbo V1.1 prompt, seed
`700755787614899`, zero input, noise, NPU timestep features and four
Euler/simple steps at CFG 1 without progress callbacks. Compare one warm
run against the preceding recorded warm run, not an interleaved series.
Sampler time excludes text encoding and CPU VAE decode.

| Warm run | Self preparation (s) | Cross preparation (s) | Total preparation (s) | Sampler (s) |
|---|---:|---:|---:|---:|
| Fast block norm | 47.280 | 22.601 | 69.881 | 184.458 |
| Fast block norm + fast QKV | 0.499 | 0.397 | 0.896 | 115.195 |

The 672 calls were **78.0x faster** in aggregate. The sampler was 37.5%
shorter than with fast normalization alone and 64.4% shorter than the
323.811 s Phase 5 reference. Both warm runs used 3,305 dispatches,
2,626,112 logical H2D bytes and only the final 262,144-byte download.
CPU VAE decode took 1.284 s with both fast stages.

**Accuracy.** In a separate diagnostic run, read back the actual inputs and
outputs of each Q/K/V triple and recompute `prepare_reference` without
feeding CPU results back. All outputs were finite. Across 1,174,405,120
BF16 values, 6,616 differed numerically; another 6,158,756 differed only
in the sign of zero. The maximum per-call relative L2 error was 0.0101%.
Diagnostic and normal runs agreed byte-for-byte on latent and RGB.
Compared with fast normalization alone, however, final latent relative
L2 error was **33.07%** and RGB PSNR **17.29 dB**. The framing was similar
but hair, clothing and blossoms changed. This one seed does not establish
equivalent image quality.

## 512x512 vector projections, residuals and GELU (2026-12-19)

The third Phase 6 opt-in replaces six kernels in the full NPU denoising
loop. It does not replace the INT8 GEMMs, attention or Euler update.
[Measurements and hashes](evidence/air-fast-denoise-512.json).

**Reproduce.** Keep the Phase 4 chain and Phase 5 denoising directories
and the same optimized INT8/AIR profile. For the measured comparison,
keep fast block normalization and fast QKV enabled on **both** sides.
Use the same AIR/Peano environment and a short ASCII build path:

```powershell
$fast = "<ABSOLUTE_FAST_DENOISE_BUILD_DIRECTORY>"
python -B -m examples.air_denoise --work-dir $fast --stages patch0_fast patch1_fast flinear0_fast flinear1_fast
if ($LASTEXITCODE) { throw "AIR fast projection build failed" }
python -B -m examples.air_block --work-dir $fast --stages residual_fast mlp_fast
if ($LASTEXITCODE) { throw "AIR fast residual and GELU build failed" }
$env:ANIMA_XDNA_AIR_FAST_DENOISE_DIR = $fast
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

Each of the six subdirectories must contain its own `manifest.json` and
`aie.elf`. A missing or incompatible kernel is an error, not a fallback.
The default builds still emit the reference stages. Remove only the new
variable and restart to restore them. The two earlier fast settings are
independent. No extra XRT contexts or intermediate host copies are needed.

**Arithmetic and placement.** The eight-core input and output projections
still write two 512-token halves into one BO each. For the input, a
strided weight DMA reads the first 64 BF16 coefficients of each 68-wide
row, skipping four zero mask inputs. Both kernels split FP32 operands into
three BF16 components and accumulate across 32 FP32 lanes. Their reduction
order differs from the reference. Output projection stays FP32 until the
existing unpatchify and Euler kernel.

Gated residuals reuse the 32-core QKV schedule but return token-major
rows. Each core gets two hidden and accumulator rows, channel scales,
the gate slice of the modulation BO and the group's row scales. Round
to BF16 after dequantization, gate multiplication and residual addition.

For GELU each of 32 cores receives one 8,192-wide row in four 2,048-wide
parts, then quantizes the entire row with one FP32 scale. Emit the four
scale transfers explicitly and drain INT8 values and scales separately
through the column memtile. The BF16 erf-GELU table has 3,328 signed
entries. On Strix `vldb.4x16`, duplicating 128-bit groups returned the
wrong entries; duplicating each **256-bit** group fixed the gather.
For values with magnitude half the row maximum, compute the reference
division once per row and select its signed INT8 result. This avoids
rounding to the wrong side of 63.5 with a reciprocal. On the same random
probe, this reduced code differences from 1,367 to 1 out of 8,388,608.

**Device checks.** Replay both projections for four captured steps.
Initialize the destination with NaNs and check that either half alone
writes only its own tokens. Exercise signed INT32 extrema, zero and
negative gates, nonfinite or nonpositive row scales, both signs of every
GELU table entry and half-peak ties for all 128 BF16 significands.
Rebuilding in another directory reproduced all six objects, all 96 core
ELFs and the numerical summaries for all 12 replay cases. Two outer ELFs
(`flinear1_fast`, `residual_fast`) differed. After sharing vector helpers,
the 15 normalization and 30 QKV replay summaries matched the previous
builds. The full comparison used the earlier measured norm and QKV ELFs.

**Full loop.** Compare one warm run with the preceding recorded warm run,
not an interleaved series. Use Turbo V1.1 at 512x512, the same blossom
prompt and seed `700755787614899`, zero initial latent, identical noise
and sigmas, NPU timestep features, four Euler/simple steps, CFG 1 and no
progress callbacks. Stage times include XRT launch through `wait2`.
Sampler time excludes model preparation, text encoding and CPU VAE decode.

| Stage | Launches | Fast norm + QKV (s) | Plus all six kernels (s) |
|---|---:|---:|---:|
| Input projection | 8 | 15.248 | 0.058 |
| Output projection | 8 | 15.663 | 0.085 |
| Gated residuals | 336 | 26.526 | 0.459 |
| GELU and requantization | 112 | 25.333 | 0.523 |
| Selected stages | 464 | 82.770 | 1.125 |
| Entire sampler | 3,305 | 115.195 | 33.019 |

The sampler took **71.3% less time** than the preceding fast run and
**89.8% less** than the 323.811 s Phase 5 reference. Both warm runs
uploaded 2,626,112 logical bytes and downloaded only the final 262,144-byte
latent. CPU VAE decode took 1.569 s in the new run. The largest remaining
groups were the block AdaLN up projections (10.732 s) and AV layout and
quantization (10.144 s).

**Accuracy.** In a separate diagnostic run, read each operation's own
inputs and outputs, comparing both projection halves together. Recompute
the four operations on CPU without feeding results back. All 456 output
groups were finite. GELU matched all 939,524,096 INT8 codes and 114,688
FP32 scales. Residuals differed at 12 of 704,643,072 BF16 values. Maximum
per-call relative L2 errors were 0.00307% for input projection, 0.0000186%
for output projection and 0.0000907% for residuals. The diagnostic and
normal runs produced identical latent and RGB bytes. Against fast norm
and QKV alone, however, final latent relative L2 error was **29.69%** and
RGB PSNR **18.11 dB**. A hand appeared near the collar and the ribbon
changed color. This one seed does not establish equivalent quality.

## 512x512 four-step NPU denoising (2026-12-19)

The fourth Phase 6 option batches timestep-dependent projections, caches
their results and replaces AV layout/quantization and final LayerNorm.
[Measurements and hashes](evidence/air-fast-steps-512.json).

**Reproduce.** Keep the Phase 4 and 5 directories and the optimized
INT8/AIR profile. For the measured setup also keep `ANIMA_XDNA_AIR_FAST_NORM_DIR`,
`ANIMA_XDNA_AIR_FAST_QKV_DIR` and `ANIMA_XDNA_AIR_FAST_DENOISE_DIR` set as
above. Build into a fresh short ASCII path in the same AIR/Peano environment:

```powershell
$steps = "<ABSOLUTE_FAST_STEPS_BUILD_DIRECTORY>"
python -B -m examples.air_block --work-dir $steps --stages av_fast
if ($LASTEXITCODE) { throw "AIR AV build failed" }
python -B -m examples.air_denoise --work-dir $steps --stages fnorm_fast tlin1_4 tlin2_4 adown_4 aup_4 down_4 up_4
if ($LASTEXITCODE) { throw "AIR four-step build failed" }
$env:ANIMA_XDNA_AIR_FAST_STEPS_DIR = $steps
$env:ANIMA_XDNA_AIR_DENOISE_SINUSOID = "npu"
powershell -ExecutionPolicy Bypass -File "<COMFYUI_ROOT>\run-xdna-int8.ps1"
```

Use the cache-backed Turbo V1.1 model without LoRA, batch 1, 512x512,
Euler/simple, four steps and CFG 1. The flag requires the full NPU
denoising loop and all eight compatible manifests and ELFs. The original
experiment required four steps; the current runtime groups variable-length
schedules into four-row batches. Remove the flag and restart to restore the
single-step kernels. The other fast options are independent. With this
flag off, a repeat of the preceding configuration reproduced its 3,305
dispatches and exact latent and RGB hashes.

**Schedule.** All four time inputs are known before denoising. Generate
sin/cos, RMSNorm and SiLU for each using XRT sub-BOs, then share a weight
tile across all four rows in each of 172 GEMMs instead of 688 GEMVs.
The two time MLP and two final AdaLN projections use FP32 inputs split
into three BF16 components and four FP32 accumulators. The final up
projection uses the first 4,096 values of each **6,144-wide** bias row.
For the 84 block down/up pairs, pack BF16 weights once on upload as
`[N/8,K,8]`. The 4x8 outer product uses all 32 lanes, odd/even K pairs
and at most 512 terms per partial sum. Round to BF16 before and after
adding the time bias. Dynamic 128-bit extracts duplicated rows 2 and 3
into rows 0 and 1 on this Peano build; use four constant indices.

Cache **one** complete set of modulations, not hidden states or images:
84 four-row BF16 matrices of width 6,144 and one four-row FP32 matrix
of width 4,096 (4 MiB total). Each block reads the same row for both
normalization and the residual gate. The key includes the resident block
identity, pre/post weight digest and exact FP32 schedule bytes. The
verification-only host sinusoid mode also keys on the actual feature
bytes. Invalidate before replacing buffers, publish only after a finite
final download, and release with the resident session. On a hit, skip
all 184 time dispatches. Euler still consumes fresh sigma pairs.
`last_denoise.time_cache_hit` is `true`, `false` or `null` (cache disabled).
Grouped preparation precedes `step_ms` and is included in `total_ms`.

AV uses 32 cores. A strided input DMA reads BF16 `[16,1024,128]` in
token order, followed by the same half-peak tie correction as fast GELU.
The eight-core final LayerNorm subtracts the mean before squaring,
uses epsilon `1e-6` and keeps normalization, scale and shift in FP32.
No new resident contexts or intermediate host synchronizations are needed.

**Full loop.** Use the previous blossom prompt, seed `700755787614899`,
zero latent, denoise 1, NPU sin/cos and no progress callback. Time
`common_ksampler`, excluding model preparation, text encoding and CPU
VAE decode. The first call includes device setup and weight upload, not
building the INT8 cache. Clear just the schedule key for a forced miss,
then run three identical hits without clearing it. Stage totals include
XRT dispatch through `wait2`; the hit column is the middle run by sampler
time. The previous fast run and hybrid control are historical, not
interleaved with these runs.

| Seconds unless noted | Previous warm | First call | Resident miss | Resident hit |
|---|---:|---:|---:|---:|
| Time features and all AdaLN | 16.202 | 0.344 | 0.349 | 0 |
| AV layout and quantization | 10.144 | 0.192 | 0.194 | 0.193 |
| Final LayerNorm | 1.314 | 0.056 | 0.054 | 0.053 |
| Dispatches | 3,305 | 2,789 | 2,789 | 2,605 |
| Entire sampler | 33.019 | 7.739 | 5.528 | 5.283 |

Hits took 5.310, 5.283 and 5.230 s, a median **84.0% shorter** than
the preceding fast run and **7.3% longer** than the 4.925 s hybrid
control. CPU VAE decode took 1.331 s on the median sampler run. Each
normal run downloaded only the 262,144-byte latent. Changing just the
seed, then just the prompt relative to baseline, produced two different
images. Each hit matched its forced recomputation in latent and RGB
bytes. Denoise 0.5 and then restoring 1.0 both missed, as expected for
a one-entry cache. Restoring 1.0 reproduced the original result.

**Numerical checks.** Replay four captured timesteps plus synthetic
zero, near-constant, outlier and signed tie rows; check that nonfinite
AV inputs flag their scales. Rebuilding produced matching objects and
88 core ELFs for the eight new kernels. Five outer ELFs differed, but all
18 replay output summaries matched. The 15 earlier fast block norm cases
also reproduced their error summaries.

In a separate diagnostic miss, read each kernel's inputs and outputs
and compare with CPU operations on those inputs, never writing the CPU
results back. All 400 groups were finite. AV matched all 469,762,048
INT8 codes and 229,376 FP32 scales. The 168 block GEMMs differed in
57 BF16 values; maximum per-call relative L2 error was 0.01552%.
Final LayerNorm's maximum was 0.00000883%. The diagnostic latent and
RGB matched normal execution. Against the **previous** fast mode, final
latent relative L2 was **33.96%**, RGB MAE **19.29** and PSNR **16.91 dB**.
The hand near the collar disappeared and the ribbon changed from blue
to red. The cache itself did not introduce these differences. One seed
does not establish quality equivalence.

## Cache-backed loader execution modes (2026-12-19)

The existing `LoadAnimaXDNACache` node now selects `Hybrid` (default),
`NPU Fast` or `NPU Reference` per MODEL. Use the [kernel layout and
build commands](../comfyui_xdna_nodes/README.md#npu-preset-installation)
with the INT8/AIR profile, not the process-wide experiment variables.
Switching to a different NPU preset releases the previous XRT session;
returning to Fast requires another weight upload and schedule fill.

**Installed workflow check.** The standalone launcher and registered
Desktop instance shared the same node, Python environment and 42 extra
ELFs. Start them separately, using isolated ports and output directories.
The second run used the instance's environment, launch arguments and
model directories, not the Desktop window. On both servers a headless
browser loaded `examples/workflows/anima_xdna_cache_backed_1024.json`
unchanged: the first four widgets and MODEL connection survived, the new
combo defaulted to Hybrid, and all three choices serialized correctly.

For generation, use the same prompt at **512x512**, Turbo V1.1, Euler/simple,
CFG 1, four steps, batch 1, no LoRA. Keep the normal progress callback,
save the latent and PNG, and change the seed by one for the second Fast
sample. Warm `last_denoise.total_ms` was **5.385 s** via the launcher
and **5.271 s** with Desktop settings (one sample each, not a benchmark
comparison). The corresponding server prompt times were 7.15 and 6.77 s.
The two launches matched in raw latent and decoded RGB bytes at both
Fast seeds and in Hybrid. The launcher also reproduced the reference
result, restored the Fast result after switching back, and, before the
variable-step update, rejected a three-step Fast prompt.
[Checks and hashes](evidence/loader-execution-modes-512.json).

## Variable-step NPU Fast (2026-12-19)

Use the same installed workflow and change KSampler `steps`. The Fast
runtime accepts any valid Euler schedule: at least one step, with strictly
decreasing FP32 sigmas from at most 1 to a final zero. No new ELFs are
needed. The four rows are a kernel layout, not a step count. For five
steps the second group projects step 5 four times but consumes only its
first row. No padding row runs the 28 blocks, Euler update or callback.

Cache the most recent complete schedule through 32 steps (eight groups,
32 MiB of modulation buffers). Above 32, compute each group immediately
before use and overwrite the same four-row slot; `time_cache_hit` is
`null`. Returning to a shorter schedule then requires a fresh fill.
With NPU sin/cos, expect 5 fixed dispatches, 650 per actual step and
184 per group of up to four steps on a miss or when streaming.

**Installed workflow check.** Keep the progress callback and seed
`700755787614899` from the preceding check. Run the
[recorded sequences](evidence/air-variable-steps-512.json) in separate
processes using the launcher and the registered Desktop backend settings.
All 15 samples produced finite latents and 512x512 images. The two
launches matched in latent and RGB bytes at 3, 4 and 5 steps. Four steps
also matched the previous fixed-step implementation. At five steps,
changing the seed and restoring it reused both groups and reproduced
the uncached result. The 32-step repeat skipped 1,472 dispatches; the
33-step run streamed nine groups and performed 33 Euler updates.
These are functional checks, not a comparison of image quality or speed.

## Public verification ladder

Set placeholders only in the current shell; do not commit paths or captures.

```powershell
$env:XRT_DEV_DIR = "<XRT_SDK_DIR>"
$env:ANIMA_XDNA_CHECKPOINT = "<DIFFUSERS_TRANSFORMER_SAFETENSORS>"
$env:ANIMA_XDNA_CHAIN_FIXTURE = "<CAPTURED_REAL_BLOCK_INPUT_PT>"
```

1. **Dependency/device probe:** `anima-xdna-probe`
   Pass: reports `ready`, target `npu2`, runtime `xrt`.
2. **Unit tests without hardware inputs:**
   `python -m unittest discover -s tests -v`
   Pass: all unit tests pass; explicitly gated hardware tests may skip.
3. **Single Linear hardware:** `anima-xdna-linear $env:ANIMA_XDNA_CHECKPOINT`
   Pass: real XRT execution and numerical comparison pass; no CPU fallback.
4. **Block hardware:**
   `anima-xdna-block $env:ANIMA_XDNA_CHECKPOINT --image-tokens 1024 --context-tokens 512 --runs 2`
   Pass: default 19-dispatch block satisfies its single-block numerical gate;
   `qkv_chaining=false` selects the 23-dispatch control path.
5. **28-block chain:**
   `anima-xdna-chain $env:ANIMA_XDNA_CHECKPOINT --fixture $env:ANIMA_XDNA_CHAIN_FIXTURE --start-block 0 --end-block 28 --warmups 1 --runs 3 --profile`
   The current chain uses 532 dispatches. Turbo passes with
   `--max-block-nrms 0.10 --max-final-nrms 0.02` using the captured real
   preprocessing fixture. Base retains its strict 5% gate; the real Base
   fixture currently exposes the documented 7.828% transient CPU-oracle
   mismatch, while the old/new XDNA output parity remains bitwise exact.
   Turbo's default synthetic seed-0 input is not covered and was correctly
   rejected at 9.61% final normalized RMS.
6. **ComfyUI registration:** start isolated ComfyUI, then:
   `Invoke-RestMethod http://127.0.0.1:8190/object_info/LoadAttachAnimaXDNAModel`
   Pass: object info returns category `Anima XDNA 2`; repeat for
   `AnimaXDNARuntimeStatus` and `AnimaXDNAUnload`.
7. **Final image:** run the standard 512×512 Base or Turbo workflow with the wrapper
   insertion. Pass: status shows 532 NPU dispatches per non-CFG chain, a second
   call shows 644 resident hits and zero weight population, and an image is
   decoded without fallback.

## Limitations and troubleshooting

Only Base v1.0, Turbo V1.1, WAI Nova Anima Turbo LoRA Ver V1.0, Radiance
Turbo Anima v2.0, and the fixed shapes above are validated. Other Preview/Aesthetic
checkpoints, unsupported LoRA types, LLLite, runtime ModelPatcher transformer
patches, INT8 outside the experimental profile, training,
resolutions other than 512×512, 512×768, 768×512, 512×1024, 1024×512, 768×768, 768×1024,
1024×768 and 1024×1024 (baseline attention, or AIR or INT8 with a matching
`self1536`, `self2048`, `self2304`, `self3072` or `self4096` artifact), other
context sizes, and user batches above one are rejected. CFG batch 2 is
executed sequentially on the single-tenant NPU.

## WAI Nova Anima Turbo LoRA Ver V1.0

The validated 5,628,192,370-byte safetensors is a full ComfyUI checkpoint,
not a LoRA delta: 685 `model.diffusion_model.*`, 311 `cond_stage_model.*`,
and 194 `first_stage_model.*` tensors. Its 560 BF16 transformer-block tensors
match the existing 28-block Anima 2B schema. The canonical block fingerprint
is `b462ef63ecdcbe8e4b981e55f3a66a432a66a5fc1fc2c7cb043da8df5dc44ad5`;
the packed-cache key is
`9b9cad017254a1d54f27d533ae47fcf52e77149ef4fcd90db57b4e0db3bcfdf1`.

Real XDNA validation used the existing Turbo preprocessing fixture. The
532-dispatch chained and 644-dispatch control paths matched bitwise at every
block. The worst intermediate CPU-oracle NRMS was 0.109668 at block 13,
slightly above the Turbo V1.1 0.10 gate, while final NRMS was 0.014393 and
remained below the 0.02 final gate. This wider intermediate drift is recorded
as a model-specific limitation rather than silently widening the Turbo gate.

A controlled 512x512, four-step Euler/simple, CFG-1 ComfyUI run produced valid
RGB images with the established prompt and separate Qwen/VAE nodes. The cold
prompt completed in 88.29 seconds (16.28 seconds/iteration); a second prompt
with seed changed from 424242 to 424243 forced sampling while reusing the
attached runtime and completed in 54.25 seconds (11.59 seconds/iteration).
These are a single cold/resident pair, not a stable speed benchmark or a
same-seed image-equivalence test.

## Radiance Turbo Anima v2.0

The validated 4,182,282,440-byte checkpoint contains 685
`model.diffusion_model.*` tensors. Its 560 transformer-block tensors use F16
source storage and match the existing 28-block Anima 2B schema. The raw source
block fingerprint is
`b874ac8651bde5bd0ea8bfb5403ae64ce340a2c525d6669abb0f14711fb85110`;
after the same explicit BF16 normalization used by the packed cache, its
execution fingerprint is
`c075e104021963603810bf7b91b5e051d50f47ed0f63291c4e78a62b46d0595c`.
That normalized fingerprint matched the BF16 ComfyUI MODEL exactly. The raw
identity remains distinct and produced cache key
`02af9642883592b7a1f7de8b3a634cd4e45dab455029f6638577db0a64fc1c1e`.

Validation used a preprocessing fixture captured from Radiance itself. The
532-dispatch chained and 644-dispatch control paths matched bitwise, as did
cached and uncached execution. Worst intermediate CPU-oracle NRMS was
0.084199 at block 13 and final NRMS was 0.014452, passing the standard 0.10
intermediate and 0.02 final gates.

A controlled 512x512, four-step Euler/simple, CFG-1 ComfyUI run produced valid
RGB images. The cold prompt completed in 92.78 seconds; a second prompt with a
different seed forced sampling while reusing the attached runtime and
completed in 46.77 seconds. The log explicitly reported reuse of the verified
BF16 packed cache and that the F16 checkpoint remained unchanged.

- **`dependency unavailable`:** use the same Python 3.13 environment for
  ComfyUI, `pyxrt`, Triton-XDNA, and this package.
- **`NPU unavailable`:** verify Device Manager/driver, `XRT_DEV_DIR`, and
  `anima-xdna-probe`. Do not substitute a CPU success.
- **Compiler path/CP932 failure:** move checkout/cache to an ASCII user path.
- **Checkpoint mismatch:** choose the exact matching Base source, or use the
  same native Turbo file for MODEL and XDNA source. The full digest check is
  intentionally expensive once per attachment and cannot be disabled.
- **Unsupported patches:** remove unsupported LoRA types or LLLite; they are
  rejected rather than ignored.
- **Cache corruption:** run `anima-xdna-cache verify <checkpoint>`, then an
  explicit `rebuild` if verification reports the exact failure.
- **Low Task Manager utilization:** use CLI dispatch/kernel timings and wrapper
  diagnostics; Task Manager is not a direct AIE counter.

The next integration work is safe ModelPatcher-aware LoRA materialization and
optional INT8 layouts, followed by moving host norms/softmax/elementwise stages
onto AIE. Neither is implemented or implied by this report.
