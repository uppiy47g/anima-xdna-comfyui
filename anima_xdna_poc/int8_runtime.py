"""Opt-in runtime integration for the measured INT8/AIR sampler profile.

The implementation reuses the same block-boundary transformations validated by
the end-to-end harness. It is installed only when the explicit profile
environment variable is set; unsupported artifacts or boundaries fail loudly.
"""

import atexit
from collections import OrderedDict, defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import block, chain
from .air_attention import AIRAttentionBackend, IMAGE_TOKENS
from .air_block import AIRBlock
from .air_mlp import AIRMLP
from .errors import UnsupportedTensor
from .xdna import _ResidentKernelRunner
from .fused_middle import FusedMiddle
from .fused_io import FusedIO
from .fused_qk import FusedQK, reference_prepare
from .fused_attention import (
    FusedAttention,
    dequantize_reference,
    prepare_reference,
    quantize_reference,
)
from .int8_attention_runner import Int8QKVRunner
from .int8_weights import projection, quant_rows


PROFILE = "int8-attn-l1k64-nq8pp"
SYNC_FIELDS = ("host_copy_ms", "h2d_sync_ms", "kernel_sync_ms", "d2h_sync_ms")
COUNT_FIELDS = ("dispatches", "h2d_bytes", "d2h_bytes")
TUNED_DIRS = {
    "in": "i8-proj_in-l2k512-l1k64",
    "out": "i8-proj_out-kloop-l2k512-l1k64",
    "attn-out": "i8-sq2048-l1k64",
    "qkv-self": "i8-qkv-shared-l1k64",
    "qkv-cross": "i8-qkv-cross-l1k64",
}
ATTN_INT8_MODES = {PROFILE}
FULL_ATTN_MODES = {PROFILE}
TUNED_MODES = {PROFILE}
QK_MODES = {PROFILE}
IO_MODES = {PROFILE}
# Tiled blocks hide host work behind the NPU; the sequential path stays the reference.
OVERLAP_ENV = "ANIMA_XDNA_INT8_OVERLAP"
OVERLAP_DEFAULT = "1"
DENOISE_ENV = "ANIMA_XDNA_AIR_DENOISE_DIR"
DENOISE_SINUSOID_ENV = "ANIMA_XDNA_AIR_DENOISE_SINUSOID"
# Distinct embedded timesteps whose AdaLN modulations stay cached (about 1 MB each at 28 blocks).
ADALN_CACHE_TIMESTEPS = 32

def persistent_weights_enabled():
    setting = os.environ.get("ANIMA_XDNA_INT8_WEIGHT_CACHE", "1")
    if setting not in ("0", "1"):
        raise ValueError("ANIMA_XDNA_INT8_WEIGHT_CACHE must be '0' or '1'")
    return _runtime is not None and setting == "1"


def bitwise_equal(got, expected):
    if got.dtype != expected.dtype or got.shape != expected.shape:
        return False
    return torch.equal(got.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


INT8_TOKENS = IMAGE_TOKENS


def require_int8_tokens(inputs, *, fixed_grid=False):
    """Accept the supported image grids; larger grids run as padded 1024-row tiles."""
    tokens = inputs.hidden_states.shape[1]
    if fixed_grid and tokens != 1024:
        raise UnsupportedTensor("Experimental AIR block and MLP kernels require 512x512; no fallback")
    if tokens not in INT8_TOKENS:
        raise UnsupportedTensor(
            "The optimized INT8 profile requires 1024, 1536, 2048, 2304, 3072 or 4096 image tokens "
            f"(512x512, 512x768/768x512, 512x1024/1024x512, 768x768, 768x1024/1024x768 or 1024x1024); got {tokens}. "
            "Unset the profile for other resolutions"
        )


def artifact_key(mode, stage):
    if mode not in TUNED_MODES or stage not in TUNED_DIRS:
        raise ValueError(f"Unsupported INT8 artifact stage: {mode}/{stage}")
    return "l1k64/" + stage


def schedule_name(mode):
    if mode not in TUNED_MODES:
        raise ValueError(f"Unsupported INT8 schedule: {mode}")
    return "l1k64"


def _artifact_paths():
    root = Path(os.environ["ANIMA_XDNA_INT8_ARTIFACT_DIR"]).expanduser().resolve()
    paths = {f"l1k64/{stage}": root / dirname for stage, dirname in TUNED_DIRS.items()}
    gemm_shapes = {
        "in": {"rows": 1024, "columns": 8192, "inner": 2048},
        "out": {"rows": 1024, "columns": 2048, "inner": 8192},
        "attn-out": {"rows": 1024, "columns": 2048, "inner": 2048},
    }
    for stage, shape in gemm_shapes.items():
        path = paths[f"l1k64/{stage}"]
        manifest_path = path / "manifest.json"
        elf = path / "aie.elf"
        if not manifest_path.is_file() or not elf.is_file() or not (path / "elf_kernel_name.txt").is_file():
            raise FileNotFoundError(f"Missing INT8 artifact l1k64/{stage}: {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("status") != "compiled" or manifest.get("dtype") != "i8"
                or manifest.get("shape") != shape or manifest.get("schedule", {}).get("l1_k") != 64):
            raise ValueError(f"Incompatible INT8 GEMM artifact {stage}: {path}")
        if manifest.get("elf_sha256") and hashlib.sha256(elf.read_bytes()).hexdigest() != manifest["elf_sha256"]:
            raise ValueError(f"INT8 GEMM artifact hash mismatch: {path}")
    for stage, shared in (("qkv-self", True), ("qkv-cross", False)):
        path = paths[f"l1k64/{stage}"]
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file() or not (path / "aie.elf").is_file():
            raise FileNotFoundError(f"Missing INT8 artifact l1k64/{stage}: {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("status") != "compiled" or manifest.get("dtype") != "i8"
                or manifest.get("kind") != "native_int8_qkv" or manifest.get("shared_input") is not shared):
            raise ValueError(f"Incompatible INT8 QKV artifact {stage}: {path}")
    return paths


class QuantizedActivation:
    def __init__(self, values, scales):
        self.values, self.scales = values, scales


def tile_activation(activation, start, end):
    """Rows ``start:end`` of ``activation`` as one full 1024-row kernel tile.

    A short tail tile (768x768's last 256 rows) is padded with zero values and
    unit scales (the fused kernels reject non-positive scales); its padded
    output rows are dropped at the gated residual.
    """
    values, scales = activation.values[start:end], activation.scales[start:end]
    missing = block.XDNA_TOKEN_TILE - (end - start)
    if missing > 0:
        values = torch.cat((values, values.new_zeros(missing, values.shape[1])))
        scales = torch.cat((scales, scales.new_ones(missing, scales.shape[1])))
    return QuantizedActivation(values, scales)


class AttentionAccumulator:
    def __init__(self, value, row_scale, weight_scale, device_value=None):
        self.value, self.row_scale, self.weight_scale = value, row_scale, weight_scale
        self.device_value = device_value


def install_profile(profile=PROFILE):
    """Install the explicit optimized profile once, refusing unknown or incomplete setups."""
    global _runtime
    if profile != PROFILE:
        raise ValueError(f"Unsupported optimized profile: {profile!r}")
    if os.environ.get("ANIMA_XDNA_ATTENTION_BACKEND") != "air":
        raise RuntimeError("The optimized INT8 profile requires ANIMA_XDNA_ATTENTION_BACKEND=air")
    if os.environ.get("ANIMA_XDNA_ADALN_DEVICE") != "host":
        raise RuntimeError("The optimized INT8 profile requires ANIMA_XDNA_ADALN_DEVICE=host")
    if not os.environ.get("ANIMA_XDNA_AIR_ATTENTION_DIR"):
        raise RuntimeError("The optimized INT8 profile requires ANIMA_XDNA_AIR_ATTENTION_DIR")
    if not os.environ.get("ANIMA_XDNA_GEMM_LAYOUT_DIR"):
        raise RuntimeError("The optimized INT8 profile requires ANIMA_XDNA_GEMM_LAYOUT_DIR")
    air_directory = Path(os.environ["ANIMA_XDNA_AIR_ATTENTION_DIR"]).expanduser().resolve()
    # Larger self-attention artifacts are optional for 512x512 use.
    for keys, name in ((AIRAttentionBackend.CONTEXT_TOKENS, "cross"), *AIRAttentionBackend.SELF_ARTIFACTS.items()):
        manifest_path = air_directory / name / "manifest.json"
        elf = air_directory / name / "aie.elf"
        if keys > 1024 and not manifest_path.exists() and not elf.exists():
            continue
        if not manifest_path.is_file() or not elf.is_file():
            raise FileNotFoundError(f"Missing optimized AIR {name} artifact: {manifest_path.parent}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        shape = manifest.get("shape", {})
        variant = manifest.get("variant", {})
        if (shape.get("keys") != keys or shape.get("query_cores") != 8
                or variant.get("kv_buffers") != 2 or variant.get("q_mode") != "direct"):
            raise ValueError(f"Incompatible optimized AIR {name} manifest: {manifest_path}")
        if hashlib.sha256(elf.read_bytes()).hexdigest() != manifest.get("elf_sha256"):
            raise ValueError(f"Optimized AIR {name} ELF hash mismatch: {elf}")
    gemm_layout = Path(os.environ["ANIMA_XDNA_GEMM_LAYOUT_DIR"]).expanduser().resolve()
    if not gemm_layout.is_dir():
        raise FileNotFoundError(f"Missing optimized GEMM layout directory: {gemm_layout}")
    if _runtime is not None:
        return _runtime
    torch.set_num_threads(int(os.environ.get("ANIMA_XDNA_NUM_THREADS", "10")))
    runtime = OptimizedInt8Runtime(_artifact_paths())
    _runtime = runtime
    try:
        runtime.install()
    except Exception:
        _runtime = None
        raise
    if runtime.air_block or runtime.air_mlp:
        # Release process-wide BOs and kernels before pyxrt module teardown.
        atexit.register(runtime.close)
    print(f"[Anima XDNA] Optimized experimental profile active: {PROFILE}; BF16 AIR attention is unchanged.")
    return _runtime


_runtime = None


def loader_denoise_runner(*, fast):
    """Bind a model-local preset without changing the process-wide hybrid hooks."""
    if not persistent_weights_enabled():
        raise RuntimeError("NPU modes require the INT8/AIR profile and ANIMA_XDNA_INT8_WEIGHT_CACHE=1")
    if _runtime.air_chain_dir or _runtime.air_mlp or _runtime.air_block:
        raise RuntimeError("Remove the process-wide AIR chain, block or MLP experiment and restart for loader presets")
    root = _runtime.artifacts["l1k64/in"].parent.parent / "air-denoise-512"
    for name in ("chain", "denoise", "fast") if fast else ("chain", "denoise"):
        if not (root / name).is_dir():
            raise FileNotFoundError(f"Missing NPU denoising kernels: {root / name}. Install them or select Hybrid.")
    return partial(_runtime._run_resident_denoise, root=root, fast=root / "fast" if fast else None)


class OptimizedInt8Runtime:
    def __init__(self, artifact_paths):
        self.mode = PROFILE
        self.artifacts = artifact_paths
        self.current = None
        self.int8_runners = {}
        self.int8_templates = {}
        self.int8_scales = {}
        self.middle_input = None
        self.middle_scale = None
        self.pending_exit = None
        mlp_dir = os.environ.get("ANIMA_XDNA_AIR_MLP_DIR", "").strip()
        block_dir = os.environ.get("ANIMA_XDNA_AIR_BLOCK_DIR", "").strip()
        self.air_chain_dir = os.environ.get("ANIMA_XDNA_AIR_CHAIN_DIR", "").strip()
        if sum(map(bool, (mlp_dir, block_dir, self.air_chain_dir))) > 1:
            raise ValueError("Select only one of ANIMA_XDNA_AIR_CHAIN_DIR, ANIMA_XDNA_AIR_BLOCK_DIR "
                             "and ANIMA_XDNA_AIR_MLP_DIR")
        self.air_denoise_dir = os.environ.get(DENOISE_ENV, "").strip()
        self.denoise_sinusoid = os.environ.get(DENOISE_SINUSOID_ENV, "npu").strip() or "npu"
        if self.denoise_sinusoid not in ("npu", "host"):
            raise ValueError(f"{DENOISE_SINUSOID_ENV} must be 'npu' or 'host'")
        if self.air_denoise_dir and not self.air_chain_dir:
            raise ValueError(f"{DENOISE_ENV} requires ANIMA_XDNA_AIR_CHAIN_DIR for the resident blocks")
        self.fast_norm_dir = os.environ.get("ANIMA_XDNA_AIR_FAST_NORM_DIR", "").strip()
        if self.fast_norm_dir and not self.air_chain_dir:
            raise ValueError("ANIMA_XDNA_AIR_FAST_NORM_DIR requires ANIMA_XDNA_AIR_CHAIN_DIR")
        self.fast_qkv_dir = os.environ.get("ANIMA_XDNA_AIR_FAST_QKV_DIR", "").strip()
        if self.fast_qkv_dir and not self.air_chain_dir:
            raise ValueError("ANIMA_XDNA_AIR_FAST_QKV_DIR requires ANIMA_XDNA_AIR_CHAIN_DIR")
        self.fast_denoise_dir = os.environ.get("ANIMA_XDNA_AIR_FAST_DENOISE_DIR", "").strip()
        if self.fast_denoise_dir and not self.air_denoise_dir:
            raise ValueError(f"ANIMA_XDNA_AIR_FAST_DENOISE_DIR requires {DENOISE_ENV}")
        self.fast_steps_dir = os.environ.get("ANIMA_XDNA_AIR_FAST_STEPS_DIR", "").strip()
        if self.fast_steps_dir and not self.air_denoise_dir:
            raise ValueError(f"ANIMA_XDNA_AIR_FAST_STEPS_DIR requires {DENOISE_ENV}")
        if self.air_chain_dir:
            if os.environ.get("ANIMA_XDNA_INT8_WEIGHT_CACHE", "1") != "1":
                raise ValueError("Resident AIR requires ANIMA_XDNA_INT8_WEIGHT_CACHE=1")
            print("[Anima XDNA] Experimental 512x512 Turbo: all 28 blocks resident on NPU.")
            if self.fast_norm_dir:
                print("[Anima XDNA] Fast vector block LayerNorm enabled; results may differ from the reference.")
            if self.fast_qkv_dir:
                print("[Anima XDNA] Fast vector QKV preparation enabled; results may differ from the reference.")
        if self.air_denoise_dir:
            features = "NPU" if self.denoise_sinusoid == "npu" else "CPU (verification only)"
            print(f"[Anima XDNA] Experimental 512x512 Turbo: NPU Euler denoising; timestep sin/cos on {features}.")
            if self.fast_denoise_dir:
                print("[Anima XDNA] Fast vector projections, residuals and GELU enabled; results may differ.")
            if self.fast_steps_dir:
                print("[Anima XDNA] Four-row NPU AdaLN GEMMs, schedule cache, fast AV and final norm enabled; results may differ.")
        self.air_block = AIRBlock(block_dir, artifact_paths) if block_dir else None
        if self.air_block:
            print("[Anima XDNA] Experimental 512x512 Turbo: block 0 on NPU; blocks 1-27 remain hybrid.")
        self.air_mlp = AIRMLP(mlp_dir) if mlp_dir else None
        self.fused = None if self.air_mlp or self.air_chain_dir else FusedMiddle()
        if self.air_mlp:
            print("[Anima XDNA] Experimental AIR MLP active: 512x512 only; slower than the CPU middle.")
        self.io = None if self.air_chain_dir else FusedIO()
        self.tail_io = {}
        self.qk = None if self.air_chain_dir else FusedQK()
        self.attention_host = None if self.air_chain_dir else FusedAttention()
        self.qkv_runners = {}
        self.attention_scales = {}
        self.attention_weights = {}
        self.adaln_cache = OrderedDict()
        self.verify_qk = False
        self.verify_attention = not self.air_chain_dir
        self.overlap = os.environ.get(OVERLAP_ENV, OVERLAP_DEFAULT) == "1"
        self.qk_verified_calls = defaultdict(int)
        self.attention_verified_calls = defaultdict(int)
        self._originals = None
        self.reset()

    def close(self):
        self.uninstall()
        if self.air_block is not None:
            self.air_block.close()
        self.air_block = None
        self.air_mlp = None
        self._release_hybrid_runners()

    def _release_hybrid_runners(self):
        for runner in self.int8_runners.values():
            runner.close()
        for runner in self.qkv_runners.values():
            runner.close()
        self.int8_runners.clear()
        self.qkv_runners.clear()
        # A cached scale also marks the corresponding runner's weight BO as populated.
        self.int8_scales.clear()
        self.int8_templates.clear()
        self.attention_weights.clear()
        self.attention_scales.clear()
        self.adaln_cache.clear()

    def reset(self):
        self.stages = defaultdict(lambda: defaultdict(float))
        self.blocks = defaultdict(float)
        self.sub = defaultdict(float)
        self.forwards = []
        self.dispatches = 0
        self.block_wall_ms = 0.0
        self.stage_sum_ms = 0.0

    def timed(self, key, function):
        started = time.perf_counter()
        try:
            return function()
        finally:
            self.sub[key] += (time.perf_counter() - started) * 1000

    def overlapped(self):
        return self.overlap and not self.verify_attention

    def launch(self, run_key, hidden_key, begin, complete):
        """Book launch+wait as exposed time and the gap in between as host work hidden behind the NPU."""
        started = time.perf_counter()
        state = begin()
        launched = time.perf_counter()

        def finish():
            waiting = time.perf_counter()
            payload = complete(state)
            done = time.perf_counter()
            exposed = (launched - started) + (done - waiting)
            self.sub[run_key] += exposed * 1000
            self.sub[hidden_key] += (waiting - launched) * 1000
            return payload, exposed * 1000

        return finish

    @staticmethod
    def linear_metric(name, wall_ms, attention_out, profile):
        return block.StageMetric(
            name=name, device="xdna", wall_ms=wall_ms,
            dispatches=1, estimated_flops=2 * 1024 * 2048 * (2048 if attention_out else 8192),
            transfer_bytes=profile["h2d_bytes"] + profile["d2h_bytes"],
            resident_hits=int(profile["resident_hit"]),
            **{k: profile[k] for k in (
                "h2d_bytes", "d2h_bytes", "allocation_count", "host_copy_ms",
                "h2d_sync_ms", "kernel_sync_ms", "d2h_sync_ms",
                "weight_population_ms", "weight_population_bytes",
            )},
        )

    def mlp_projection(self, stage):
        index, cache = self.current
        akey = artifact_key(self.mode, stage)
        key = (akey, cache.manifest["cache_key"], index, stage)
        name, inner, columns = (
            ("ff.net.0.proj.weight", 2048, 8192) if stage == "in" else ("ff.net.2.weight", 8192, 2048)
        )
        if akey not in self.int8_runners:
            self.int8_runners[akey] = _ResidentKernelRunner(str(self.artifacts[akey]))
            self.int8_templates[akey] = (
                np.empty((inner, columns), dtype=np.int8),
                np.empty((1024, columns), dtype=np.int32),
            )
        runner = self.int8_runners[akey]
        weight, output = self.int8_templates[akey]
        if key not in self.int8_scales:
            q_weight, self.int8_scales[key] = projection(cache, index, name)
            weight = q_weight.numpy()
        return runner, str(key), weight, output, self.int8_scales[key]

    def int8_project_start(self, value, stage, slot=None, scale=None):
        """Launch one projection; a slot's accumulator is valid until that slot runs again."""
        runner, key, weight, output, weight_scale = self.mlp_projection(stage)
        inner = weight.shape[0]
        if stage == "in":
            if isinstance(value, QuantizedActivation):
                q, row_scale = value.values, value.scales
            else:
                q, row_scale = self.timed("int8_in.quantize_ms", lambda: quant_rows(value.reshape(1024, inner)))
        else:
            row_scale = self.middle_scale if scale is None else scale
            if value.dtype != torch.int8 or row_scale is None:
                raise ValueError("INT8 proj_out requires quantized GELU output and scale")
            q = value.reshape(1024, inner)
        arrays = [q.numpy(), weight, output]
        options = {"static_indices": {1}, "scratch_indices": {2}, "output_index": 2}
        if slot is None:
            begin = lambda: runner.run(arrays, key, **options)
            complete = lambda state: state
        else:
            begin = lambda: runner.start(arrays, key, slot=slot, **options)
            complete = runner.finish
        launched = self.launch(f"int8_{stage}.npu_run_ms", f"int8_{stage}.hidden_host_ms", begin, complete)

        def finish():
            (result, profile), exposed = launched()
            return (torch.from_numpy(result), row_scale, weight_scale), dict(profile, exposed_ms=exposed)

        return finish

    def air_residual(self, execution, prefix, accumulator, scales, sw, gate, hidden):
        started = time.perf_counter()
        air = self.air_mlp
        # norm2 and norm3 only read the preceding skip; its BO is still current.
        reuse_hidden = prefix in ("attn2", "ff")
        result = air.residual(accumulator, scales, sw, gate, hidden, reuse_hidden=reuse_hidden)
        resident_scales = scales is air.scales
        upload = air.modulation.size() + (0 if resident_scales else air.rows.size())
        if not reuse_hidden:
            upload += air.hidden.size()
        download = air.output.size()
        execution.metrics.append(block.StageMetric(
            prefix + ".gated_residual", "xdna", (time.perf_counter() - started) * 1000, 1, 0,
            upload + download, upload, download, external_bound_edges=1 + int(resident_scales) + int(reuse_hidden),
            avoided_h2d_bytes=air.hidden.size() if reuse_hidden else 0,
            avoided_d2h_bytes=0 if self.verify_attention and prefix != "ff" else accumulator.size()))
        return result

    def air_feed_forward(self, execution, activation, gate, hidden):
        options = {"static_indices": {1}, "scratch_indices": {2}, "output_index": 2}
        started = time.perf_counter()
        runner, key, weight, output, sw = self.mlp_projection("in")
        pending = runner.start([activation.values.numpy(), weight, output], key, **options)
        accumulator, profile = runner.finish_device(pending)
        execution.metrics.append(self.linear_metric(
            "ff.proj_in", (time.perf_counter() - started) * 1000, False, profile))

        started = time.perf_counter()
        values, scales = self.air_mlp.run(accumulator, activation.scales, sw)
        upload = self.air_mlp.rows.size() + self.air_mlp.weights.size()
        execution.metrics.append(block.StageMetric(
            "ff.air_gelu", "xdna", (time.perf_counter() - started) * 1000, 1, 0,
            upload, upload, 0, external_bound_edges=2,
            avoided_d2h_bytes=accumulator.size(), avoided_h2d_bytes=values.size()))

        started = time.perf_counter()
        runner, key, weight, output, sw = self.mlp_projection("out")
        pending = runner.start([None, weight, output], key, bound_input=values, **options)
        result, profile = runner.finish_device(pending)
        execution.metrics.append(self.linear_metric(
            "ff.proj_out", (time.perf_counter() - started) * 1000, False, profile))
        return self.air_residual(execution, "ff", result, scales, sw, gate, hidden)

    def int8_project(self, value, stage):
        (accumulator, scale, weight_scale), profile = self.int8_project_start(value, stage)()
        columns = 8192 if stage == "in" else 2048
        if stage == "in":
            self.middle_input = (accumulator, scale, weight_scale)
            return accumulator.reshape(1, 1024, columns), profile
        if self.mode in IO_MODES:
            self.pending_exit = (accumulator, scale, weight_scale)
            return accumulator.reshape(1, 1024, columns), profile
        dequantized = self.timed(
            "int8_out.dequant_ms", lambda: accumulator.float().mul_(scale).mul_(weight_scale).bfloat16())
        return dequantized.reshape(1, 1024, columns), profile

    def io_for(self, rows):
        """The 1024-row FusedIO, or a cached instance sized for a short tail tile."""
        if rows == self.io.rows:
            return self.io
        if rows not in self.tail_io:
            self.tail_io[rows] = FusedIO(rows, self.io.columns, self.io.threads)
        return self.tail_io[rows]

    def modulate_quantize(self, normalized, shift, scale):
        """FusedIO entry for 1024 tokens; owned full-size outputs from 1024-row tiles above that."""
        rows = normalized.shape[1]
        if rows == self.io.rows:
            return self.io.modulate_quantize(normalized, shift, scale)
        values = torch.empty(rows, self.io.columns, dtype=torch.int8)
        scales = torch.empty(rows, 1, dtype=torch.float32)
        for start, end in block._row_tiles(rows):
            tile_values, tile_scales = self.io_for(end - start).modulate_quantize(
                normalized[:, start:end], shift, scale)
            values[start:end].copy_(tile_values)
            scales[start:end].copy_(tile_scales)
        return values, scales

    def adaln_modulation(self, execution, prefix, embedded):
        """SiLU + AdaLN GEMV pair, reused for a bit-identical ``embedded`` timestep.

        The result depends only on ``embedded`` and this block's effective AdaLN weights,
        which the packed cache key identifies, so a repeated timestep (a later generation
        on the same schedule) returns the tensor computed before. Callers never mutate it.
        """
        pair_names = (prefix + ".linear_1.weight", prefix + ".linear_2.weight")

        def compute():
            activated = execution.host(prefix + ".silu", lambda: F.silu(embedded))
            return execution.host(
                prefix + ".adaln_linear_pair", lambda: execution.adaln_runner(activated, pair_names))

        index, cache = self.current if self.current is not None else (None, None)
        if cache is None or index is None:
            return compute()
        key = (cache.manifest["cache_key"], embedded.dtype, tuple(embedded.shape),
               embedded.detach().contiguous().view(torch.uint8).numpy().tobytes())
        entries = self.adaln_cache.get(key)
        if entries is None:
            entries = self.adaln_cache[key] = {}
            while len(self.adaln_cache) > ADALN_CACHE_TIMESTEPS:
                self.adaln_cache.popitem(last=False)
        else:
            self.adaln_cache.move_to_end(key)
        modulation = entries.get((index, prefix))
        if modulation is None:
            modulation = entries[(index, prefix)] = compute()
        return modulation

    def entry(self, execution, hidden, embedded, temb, prefix="norm3"):
        """Fuse modulation and quantization; LayerNorm and the GEMV pair stay unchanged."""
        if execution.adaln_runner is None:
            raise ValueError("int8-io requires host AdaLN (ANIMA_XDNA_ADALN_DEVICE=host)")
        modulation = self.adaln_modulation(execution, prefix, embedded)

        def normalize():
            combined = modulation + temb
            shift, scale, gate = combined.chunk(3, dim=-1)
            normalized = F.layer_norm(hidden, (execution.config.hidden_size,), eps=1e-6)
            values, scales = self.timed(
                "io.modulate_quantize_ms" if prefix == "norm3" else prefix + ".modulate_quantize_ms",
                lambda: self.modulate_quantize(normalized, shift, scale))
            if self.verify_attention and prefix != "norm3":
                reference = normalized * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
                self.check_boundary(prefix + ".entry_quantize", (values, scales), quant_rows(reference.squeeze(0)))
            return QuantizedActivation(values, scales), gate.unsqueeze(1)

        return execution.host(prefix + ".layer_norm_modulation", normalize)

    def exit(self, gate, hidden, out=None):
        accumulator, row_scale, weight_scale = self.pending_exit
        self.pending_exit = None
        # A padded tail tile keeps only its real rows.
        rows = hidden.shape[1]
        return self.timed(
            "io.dequant_gated_residual_ms",
            lambda: self.io_for(rows).dequant_gated_residual(
                accumulator[:rows], row_scale[:rows], weight_scale, gate, hidden, out=out),
        )

    def check_boundary(self, name, actual, expected):
        if len(actual) != len(expected) or not all(bitwise_equal(a, b) for a, b in zip(actual, expected)):
            raise AssertionError(f"{self.mode}/{name} changed reference bits at block {self.current[0]}")
        self.attention_verified_calls[f"{self.mode}/{name}"] += 1

    def attention_weight(self, prefix, names):
        index, cache = self.current
        key = f"{schedule_name(self.mode)}:{cache.manifest['cache_key']}:{index}:{prefix}"
        if key in self.attention_scales:
            return key, self.attention_weights.get(key), self.attention_scales[key]
        weights, scales = [], []
        for name in names:
            quantized, scale = projection(cache, index, name)
            weights.append(quantized.numpy())
            scales.append(scale)
        self.attention_scales[key] = scales
        if self.verify_attention:
            self.attention_weights[key] = weights
        return key, weights, scales

    def check_projection(self, name, accumulator, activation, weight):
        # Full random/saturation matrices are checked separately; every real
        # warmup dispatch additionally checks spread-out rows/channels exactly.
        rows = [0, activation.shape[0] // 2, activation.shape[0] - 1]
        columns = list(range(0, 2048, 67)) + [2047]
        expected = activation[rows].double() @ torch.from_numpy(weight[:, columns]).double()
        actual = accumulator[rows][:, columns]
        self.check_boundary(name, (actual,), (expected.to(torch.int32),))

    def attention_qkv_start(self, execution, prefix, hidden, context, slot=None):
        """Launch the INT8 QKV chain; finish() returns (accumulators, row_scales, weight_scales).

        slot=None runs to completion. 0 or 1 launches into that output slot without waiting
        once the block's weights are resident; the first call always runs to completion.
        """
        if not isinstance(hidden, QuantizedActivation):
            raise TypeError("INT8 QKV requires the fused quantized norm input")
        shared = prefix == "attn1"
        started = time.perf_counter()
        if shared:
            if hidden is not context:
                raise ValueError("Self QKV requires a shared quantized input")
            kv = hidden
        else:
            kv = QuantizedActivation(*self.timed(
                prefix + ".context_quantize_ms", lambda: self.attention_host.quantize(context)))
        names = tuple(prefix + ".to_" + part + ".weight" for part in ("q", "k", "v"))
        key, weights, scales = self.attention_weight(prefix + ".qkv", names)
        rkey = (schedule_name(self.mode), prefix)
        if rkey not in self.qkv_runners:
            self.qkv_runners[rkey] = Int8QKVRunner(
                self.artifacts[artifact_key(self.mode, "qkv-self" if shared else "qkv-cross")], shared)
        runner = self.qkv_runners[rkey]
        query_np = hidden.values.numpy()
        context_np = query_np if shared else kv.values.numpy()
        if slot is None or key not in runner.populated:
            if slot:
                raise ValueError("INT8 QKV weights must be populated before using output slot 1")
            begin = lambda: runner.run(query_np, context_np, weights, key)
            complete = lambda state: state
        else:
            begin = lambda: runner.start(query_np, context_np, key, slot)
            complete = runner.finish
        prepared_ms = (time.perf_counter() - started) * 1000
        launched = self.launch(
            prefix + ".int8_qkv_runner_ms", prefix + ".int8_qkv_hidden_host_ms", begin, complete)

        def finish():
            (accumulators, profile), exposed = launched()
            row_scales = (hidden.scales, kv.scales, kv.scales)
            if self.verify_attention:
                for name, acc, activation, weight in zip(
                    ("q", "k", "v"), accumulators, (hidden.values, kv.values, kv.values), weights,
                ):
                    self.check_projection(prefix + "." + name, acc, activation, weight)
                if not shared:
                    self.check_boundary(prefix + ".context_quantize", (kv.values, kv.scales),
                                        quantize_reference(context.reshape(512, 1024)))
            wall = (time.perf_counter() - started) * 1000 if slot is None else prepared_ms + exposed
            execution.metrics.append(block.StageMetric(
                name=prefix + ".qkv_chain", device="xdna", wall_ms=wall, dispatches=1,
                estimated_flops=sum(2 * m * n * k for m, n, k in runner.shapes),
                transfer_bytes=profile["h2d_bytes"] + profile["d2h_bytes"],
                **{name: profile[name] for name in (
                    "h2d_bytes", "d2h_bytes", "allocation_count", "resident_hits", "weight_population_bytes",
                )},
            ))
            return accumulators, row_scales, scales

        return finish

    def attention_qkv(self, execution, prefix, hidden, context):
        return self.attention_qkv_start(execution, prefix, hidden, context)()

    def attention_air(self, execution, prefix, hidden, context, rotary, weights):
        """One 1024-row attention call with Q/K/V prepared straight into AIR's resident buffers.

        prepare() rejects nonfinite Q/K/V and the head-major quantization rejects nonfinite
        AIR output, so AIRAttention.run's finiteness passes and staging copies are skipped.
        The returned output aliases a resident slot until this runner's next launch.
        """
        accumulators, row_scales, weight_scales = self.attention_qkv(execution, prefix, hidden, context)
        keys = accumulators[1].shape[0]
        air = execution.attention_runner.runner_for(hidden.values.shape[0], keys)
        queries, key, value = air.resident(1)
        prepared = execution.host(
            prefix + ".qkv_prepare",
            lambda: self.attention_host.prepare(
                accumulators, row_scales, weight_scales, *weights, rotary, out=(queries[0], key, value)),
        )
        if self.verify_attention:
            expected = prepare_reference(accumulators, row_scales, weight_scales, *weights, rotary)
            self.check_boundary(prefix + ".prepare", prepared, expected)
        started = time.perf_counter()
        output = self.timed(prefix + ".air_runner_ms", lambda: air.finish(air.start(0, 0, True)))
        self.air_metric(execution, prefix, (time.perf_counter() - started) * 1000, 1, keys)
        return output

    def attention_out_start(self, prefix, activation, slot=None):
        """Launch the INT8 output projection; finish() returns (AttentionAccumulator, profile)."""
        if not isinstance(activation, QuantizedActivation):
            raise TypeError("INT8 output projection requires the fused AIR layout/quantization input")
        stage = artifact_key(self.mode, "attn-out")
        if stage not in self.int8_runners:
            self.int8_runners[stage] = _ResidentKernelRunner(str(self.artifacts[stage]))
            self.int8_templates[stage] = (
                np.empty((2048, 2048), dtype=np.int8), np.empty((1024, 2048), dtype=np.int32),
            )
        key, weights, scales = self.attention_weight(prefix + ".out", (prefix + ".to_out.0.weight",))
        placeholder, output = self.int8_templates[stage]
        runner = self.int8_runners[stage]
        arrays = [activation.values.numpy(), weights[0] if weights is not None else placeholder, output]
        options = {"static_indices": {1}, "scratch_indices": {2}, "output_index": 2}
        if self.air_mlp:
            # Keep the existing warm-up oracle, then stop reading back the INT32 output.
            pending = runner.start(arrays, key, **options)

            def finish_air():
                accumulator = None
                if self.verify_attention:
                    result, profile = runner.finish(pending)
                    accumulator = torch.from_numpy(result)
                    self.check_projection(prefix + ".out", accumulator, activation.values, weights[0])
                else:
                    _, profile = runner.finish_device(pending)
                return AttentionAccumulator(
                    accumulator, activation.scales, scales[0], pending["output_bo"]), profile

            return finish_air
        if slot is None:
            begin = lambda: runner.run(arrays, key, **options)
            complete = lambda state: state
        else:
            begin = lambda: runner.start(arrays, key, slot=slot, **options)
            complete = runner.finish
        launched = self.launch(
            prefix + ".int8_out_runner_ms", prefix + ".int8_out_hidden_host_ms", begin, complete)

        def finish():
            (result, profile), exposed = launched()
            accumulator = torch.from_numpy(result)
            if self.verify_attention:
                self.check_projection(prefix + ".out", accumulator, activation.values, weights[0])
            return AttentionAccumulator(accumulator, activation.scales, scales[0]), dict(
                profile, exposed_ms=exposed)

        return finish

    def attention_out(self, prefix, activation):
        return self.attention_out_start(prefix, activation)()

    def attention_quantize_layout(self, prefix, output):
        values, scales = self.attention_host.quantize(output, head_major=True)
        if self.verify_attention:
            expected = quantize_reference(output.transpose(0, 1).reshape(1024, 2048))
            self.check_boundary(prefix + ".layout_quantize", (values, scales), expected)
        return QuantizedActivation(values, scales)

    def attention_exit(self, prefix, attended, gate, hidden, out=None):
        if not isinstance(attended, AttentionAccumulator):
            return hidden + gate * attended
        # A padded tail tile keeps only its real rows.
        rows = hidden.shape[1]
        value, row_scale = attended.value[:rows], attended.row_scale[:rows]
        result = self.timed(
            prefix + ".dequant_gated_residual_ms",
            lambda: self.io_for(rows).dequant_gated_residual(
                value, row_scale, attended.weight_scale, gate, hidden, out=out),
        )
        if self.verify_attention:
            projected = dequantize_reference(value, row_scale, attended.weight_scale)
            self.check_boundary(prefix + ".dequant_residual", (result,), (hidden + gate * projected.unsqueeze(0),))
        return result

    def gated_attention(self, execution, prefix, attended, gate, hidden):
        if not self.air_mlp:
            return execution.host(prefix + ".gated_residual",
                                  lambda: self.attention_exit(prefix, attended, gate, hidden))
        result = self.air_residual(execution, prefix, attended.device_value, attended.row_scale,
                                   attended.weight_scale, gate, hidden)
        if self.verify_attention:
            projected = dequantize_reference(attended.value, attended.row_scale, attended.weight_scale)
            self.check_boundary(prefix + ".dequant_residual", (result,), (hidden + gate * projected.unsqueeze(0),))
        return result

    def run_io(self, execution, inputs):
        """Single-tile INT8 block, optionally chaining MLP and residual BOs on the NPU."""
        hidden = inputs.hidden_states
        checkpoints = []
        if self.mode in FULL_ATTN_MODES:
            normalized, gate = self.entry(execution, hidden, inputs.embedded_timestep, inputs.temb, "norm1")
        else:
            normalized, gate = execution.adaln("norm1", hidden, inputs.embedded_timestep, inputs.temb)
        attended = execution.attention("attn1", normalized, normalized, inputs.image_rotary_emb, None)
        hidden = self.gated_attention(execution, "attn1", attended, gate, hidden)
        checkpoints.append(("self_attention", hidden))

        if self.mode in FULL_ATTN_MODES:
            normalized, gate = self.entry(execution, hidden, inputs.embedded_timestep, inputs.temb, "norm2")
        else:
            normalized, gate = execution.adaln("norm2", hidden, inputs.embedded_timestep, inputs.temb)
        attended = execution.attention(
            "attn2", normalized, inputs.encoder_hidden_states, None, inputs.attention_mask)
        hidden = self.gated_attention(execution, "attn2", attended, gate, hidden)
        checkpoints.append(("cross_attention", hidden))

        activation, gate = self.entry(execution, hidden, inputs.embedded_timestep, inputs.temb)
        if self.air_mlp:
            hidden = self.air_feed_forward(execution, activation, gate, hidden)
        else:
            accumulator = execution.linear("ff.proj_in", activation, "ff.net.0.proj.weight")
            quantized = execution.host("ff.gelu", lambda: accumulator)
            execution.linear("ff.proj_out", quantized, "ff.net.2.weight")
            hidden = execution.host("ff.gated_residual", lambda: self.exit(gate, hidden))
        checkpoints.append(("feed_forward", hidden))
        return block.BlockResult(hidden, tuple(execution.metrics), checkpoints=tuple(checkpoints))

    def attention_tiled(self, execution, prefix, tiles, normalized, context, rotary, gate, hidden):
        """Attention over 1024-row tiles; AIR needs every K/V row, so projections finish first.

        With overlap, the next tile's NPU job runs while the host prepares the current one.
        Prepared Q/K/V go straight into AIR's resident buffers, and AIR tiles then share the
        NPU with the output projection (see ``attention_air_overlapped``).
        """
        shared = prefix == "attn1"
        tokens = hidden.shape[1]
        count = len(tiles)
        overlap = self.overlapped()
        weights = (execution.weights[prefix + ".norm_q.weight"], execution.weights[prefix + ".norm_k.weight"])
        if overlap:
            air = execution.attention_runner.runner_for(tokens, tokens if shared else context.shape[-2])
            queries, key, value = air.resident(count)
        else:
            query = torch.empty(16, tokens, 128, dtype=torch.bfloat16)
            key = value = None

        def qkv_start(index):
            start, end = tiles[index]
            tile = tile_activation(normalized, start, end)
            return self.attention_qkv_start(
                execution, prefix, tile, tile if shared else context, index % 2 if overlap else None)

        pending = qkv_start(0) if overlap else None
        for index, (start, end) in enumerate(tiles):
            accumulators, row_scales, weight_scales = (pending if overlap else qkv_start(index))()
            if overlap and index + 1 < count:
                pending = qkv_start(index + 1)
            # Prepared Q/K/V hold a full (zero-padded) tile; only ``rows`` are real.
            rows = end - start
            tile_rotary = None if rotary is None else tuple(
                block._pad_to(part[start:end], block.XDNA_TOKEN_TILE) for part in rotary)
            prepared = execution.host(
                prefix + ".qkv_prepare",
                lambda: self.attention_host.prepare(
                    accumulators, row_scales, weight_scales, *weights, tile_rotary),
            )
            if self.verify_attention:
                expected = prepare_reference(accumulators, row_scales, weight_scales, *weights, tile_rotary)
                self.check_boundary(prefix + ".prepare", prepared, expected)
            if overlap:
                queries[index].copy_(prepared[0])
            else:
                query[:, start:end] = prepared[0][:, :rows]
            if shared:
                if key is None:
                    key = torch.empty_like(query)
                    value = torch.empty_like(query)
                key[:, start:end] = prepared[1][:, :rows]
                value[:, start:end] = prepared[2][:, :rows]
            elif index == 0:
                # Cross K/V come from the shared 512-token context, so tile 0 is complete.
                if overlap:
                    key.copy_(prepared[1])
                    value.copy_(prepared[2])
                else:
                    key, value = prepared[1], prepared[2]
        if overlap:
            return self.attention_air_overlapped(execution, prefix, tiles, air, key.shape[1], gate, hidden)
        started = time.perf_counter()
        output = execution.attention_runner(query, key, value)
        self.air_metric(execution, prefix, (time.perf_counter() - started) * 1000, count, key.shape[1])
        result = torch.empty_like(hidden)
        for index, (start, end) in enumerate(tiles):
            attended = execution.host(
                prefix + ".av_layout_quantize",
                lambda: self.attention_quantize_layout(
                    prefix, block._pad_to(output[:, start:end].contiguous(), block.XDNA_TOKEN_TILE, dim=1)),
            )
            accumulator = execution.linear(prefix + ".out", attended, prefix + ".to_out.0.weight")
            execution.host(
                prefix + ".gated_residual",
                lambda: self.attention_exit(
                    prefix, accumulator, gate, hidden[:, start:end], out=result[:, start:end]),
            )
        return result

    @staticmethod
    def air_metric(execution, prefix, wall_ms, count, keys):
        heads, depth = execution.config.num_heads, execution.config.head_dim
        query_bytes = 2 * heads * 1024 * count * depth
        h2d = query_bytes + 2 * (2 * heads * keys * depth)
        execution.metrics.append(block.StageMetric(
            prefix + ".air_attention", execution.runner_device, wall_ms, count,
            4 * heads * 1024 * count * keys * depth, h2d + query_bytes, h2d, query_bytes,
        ))

    def attention_air_overlapped(self, execution, prefix, tiles, air, keys, gate, hidden):
        """NPU order air0, air1, out0, air2, out1, ...: AIR tiles share the NPU with the output projection.

        Each AIR tile writes one of two resident output slots and is quantized while the next
        job runs, before AIR reuses that slot; out t's gated residual hides the same way.
        prepare() already rejected nonfinite Q/K/V and the head-major quantization rejects
        nonfinite AIR output, so no separate finiteness pass is needed here.
        """
        result = torch.empty_like(hidden)
        attended = None
        air_ms = 0.0

        def launch_job(kind, index):
            nonlocal attended
            if kind == "in":
                return self.launch(
                    prefix + ".air_runner_ms", prefix + ".air_hidden_host_ms",
                    lambda: air.start(index, index % 2, index == 0), air.finish)
            if attended is None or attended[0] != index:
                raise AssertionError("Attention out launch must consume the AIR output of its own tile")
            quantized = attended[1]
            attended = None
            return self.attention_out_start(prefix, quantized, index % 2)

        def settle(kind, index, outcome):
            nonlocal attended, air_ms
            if kind == "in":
                output, exposed = outcome
                air_ms += exposed
                if index == len(tiles) - 1:
                    self.air_metric(execution, prefix, air_ms, len(tiles), keys)
                attended = (index, execution.host(
                    prefix + ".av_layout_quantize", lambda: self.attention_quantize_layout(prefix, output)))
                return
            accumulator, profile = outcome
            execution.metrics.append(self.linear_metric(prefix + ".out", profile["exposed_ms"], True, profile))
            start, end = tiles[index]
            execution.host(
                prefix + ".gated_residual",
                lambda: self.attention_exit(
                    prefix, accumulator, gate, hidden[:, start:end], out=result[:, start:end]),
            )

        self.two_stage(len(tiles), launch_job, settle)
        return result

    @staticmethod
    def two_stage(count, launch_job, settle):
        """Run in/out job pairs per tile in NPU order in0, in1, out0, in2, out1, ...

        After a job finishes the next one starts first, then the host settles the finished
        one, unless the next job is that tile's own out job, which needs the settled result.
        If settling fails, the job still in flight is waited for before the error propagates.
        """
        order = [("in", index) for index in range(min(2, count))]
        for index in range(count):
            order.append(("out", index))
            if index + 2 < count:
                order.append(("in", index + 2))
        pending = launch_job(*order[0])
        for position, (kind, index) in enumerate(order):
            outcome = pending()
            pending = None
            following = order[position + 1] if position + 1 < len(order) else None
            try:
                if following is None:
                    settle(kind, index, outcome)
                elif following == ("out", index):
                    settle(kind, index, outcome)
                    pending = launch_job(*following)
                else:
                    pending = launch_job(*following)
                    settle(kind, index, outcome)
            except BaseException:
                if pending is not None:
                    try:
                        pending()
                    except Exception:
                        pass
                raise

    def feed_forward_tiled(self, execution, tiles, activation, gate, hidden):
        """MLP over 1024-row tiles so the INT32 GEMM intermediates stay tile-sized."""
        result = torch.empty_like(hidden)
        if self.overlapped():
            return self.feed_forward_overlapped(execution, tiles, activation, gate, hidden, result)
        for start, end in tiles:
            tile = tile_activation(activation, start, end)
            accumulator = execution.linear("ff.proj_in", tile, "ff.net.0.proj.weight")
            quantized = execution.host("ff.gelu", lambda: accumulator)
            execution.linear("ff.proj_out", quantized, "ff.net.2.weight")
            execution.host(
                "ff.gated_residual",
                lambda: self.exit(gate, hidden[:, start:end], out=result[:, start:end]),
            )
        return result

    def feed_forward_overlapped(self, execution, tiles, activation, gate, hidden, result):
        """NPU order in0, in1, out0, in2, out1, ...: each job's host work hides behind the next job.

        After a job finishes the next one starts first, then GELU (in) or the gated residual
        (out) of the finished job runs. GELU output and its row scale are consumed by the very
        next out launch, before another GELU can reuse the fused-kernel buffers.
        """
        middle = None

        def launch_job(kind, index):
            nonlocal middle
            if kind == "in":
                start, end = tiles[index]
                return self.int8_project_start(tile_activation(activation, start, end), "in", index % 2)
            if middle is None or middle[0] != index:
                raise AssertionError("MLP out launch must consume the GELU output of its own tile")
            _, quantized, row_scale = middle
            middle = None
            return self.int8_project_start(quantized, "out", index % 2, scale=row_scale)

        def settle(kind, index, outcome):
            nonlocal middle
            payload, profile = outcome
            start, end = tiles[index]
            execution.metrics.append(self.linear_metric(
                "ff.proj_in" if kind == "in" else "ff.proj_out", profile["exposed_ms"], False, profile))
            if kind == "in":
                self.middle_input = payload
                quantized = execution.host("ff.gelu", lambda: payload)
                middle = (index, quantized, self.middle_scale.clone())
            else:
                self.pending_exit = payload
                execution.host(
                    "ff.gated_residual",
                    lambda: self.exit(gate, hidden[:, start:end], out=result[:, start:end]),
                )

        self.two_stage(len(tiles), launch_job, settle)
        return result

    def run_io_tiled(self, execution, inputs):
        """Block body above 1024 tokens: the 512x512 kernels run once per (zero-padded) 1024-row tile."""
        if inputs.attention_mask is not None or execution.attention_runner is None:
            raise ValueError("Tiled INT8 attention requires unmasked AIR attention; no fallback")
        hidden = inputs.hidden_states
        tiles = block._row_tiles(hidden.shape[1])
        checkpoints = []
        normalized, gate = self.entry(execution, hidden, inputs.embedded_timestep, inputs.temb, "norm1")
        hidden = self.attention_tiled(
            execution, "attn1", tiles, normalized, None, inputs.image_rotary_emb, gate, hidden)
        checkpoints.append(("self_attention", hidden))
        normalized, gate = self.entry(execution, hidden, inputs.embedded_timestep, inputs.temb, "norm2")
        hidden = self.attention_tiled(
            execution, "attn2", tiles, normalized, inputs.encoder_hidden_states, None, gate, hidden)
        checkpoints.append(("cross_attention", hidden))
        activation, gate = self.entry(execution, hidden, inputs.embedded_timestep, inputs.temb)
        hidden = self.feed_forward_tiled(execution, tiles, activation, gate, hidden)
        checkpoints.append(("feed_forward", hidden))
        return block.BlockResult(hidden, tuple(execution.metrics), checkpoints=tuple(checkpoints))

    def _record_block(self, index, wall, result):
        self.block_wall_ms += wall
        self.blocks[index] += wall
        self.dispatches += result.dispatch_count
        for metric in result.metrics:
            row = self.stages[metric.name]
            row["count"] += 1
            row["wall_ms"] += metric.wall_ms
            self.stage_sum_ms += metric.wall_ms
            for field in SYNC_FIELDS + COUNT_FIELDS:
                row[field] += getattr(metric, field)

    def _run_resident_chain(self, session, inputs):
        require_int8_tokens(inputs, fixed_grid=True)
        result = self._resident_blocks(session).run_chain(
            inputs, session._packed_cache, session._air_attention, self._model_wrapper.SharedRuntime._interrupt)
        for profile in result.blocks:
            self._record_block(profile.index, profile.wall_ms, profile.result)
        return result

    def _resident_blocks(self, session, *, root=None, fast=None):
        if session._resident_blocks is None:
            if root is None:
                directory = self.air_chain_dir
                options = dict(fast_norm_dir=self.fast_norm_dir, fast_qkv_dir=self.fast_qkv_dir,
                               fast_denoise_dir=self.fast_denoise_dir, fast_steps_dir=self.fast_steps_dir)
            else:
                # Strix cannot keep the hybrid projection contexts open alongside the full loop.
                self._release_hybrid_runners()
                directory = root / "chain"
                options = {} if fast is None else dict(fast_norm_dir=fast / "norm_fast", fast_qkv_dir=fast,
                                                       fast_denoise_dir=fast, fast_steps_dir=fast)
            session._resident_blocks = AIRBlock(directory, self.artifacts, **options)
            atexit.register(session._resident_blocks.close)
        return session._resident_blocks

    def _run_resident_denoise(self, session, plan, *, root=None, fast=None):
        from .air_denoise import AIRDenoise

        resident = self._resident_blocks(session, root=root, fast=fast)
        if resident.denoise is None:
            if root is None:
                directory, fast = self.air_denoise_dir, self.fast_denoise_dir
            else:
                directory = root / "denoise"
            resident.denoise = AIRDenoise(directory, resident, fast_denoise_dir=fast)
        result = resident.denoise.run(
            plan, session._packed_cache, session._air_attention, self._model_wrapper.SharedRuntime._interrupt)
        for profile in result.blocks:
            self._record_block(profile.index, profile.wall_ms, profile.result)
        for metric in result.stages:
            self._record_metric(metric)
        return result

    def _record_metric(self, metric):
        self.dispatches += metric.dispatches
        row = self.stages[metric.name]
        row["count"] += 1
        row["wall_ms"] += metric.wall_ms
        self.stage_sum_ms += metric.wall_ms
        for field in SYNC_FIELDS + COUNT_FIELDS:
            row[field] += getattr(metric, field)

    def install(self):
        if self._originals is not None:
            return
        from comfyui_xdna_nodes import model_wrapper

        self._model_wrapper = model_wrapper
        original_block = chain.run_xdna_block
        original_linear = block._BlockExecution.linear
        original_host = block._BlockExecution.host
        original_run = block._BlockExecution.run
        original_attention = block._BlockExecution.attention
        original_forward = model_wrapper.SharedRuntime.forward
        self._originals = (
            original_block, original_linear, original_host, original_run,
            original_attention, original_forward, chain.run_resident_chain,
            chain.run_resident_denoise, chain.denoise_sinusoid,
        )
        runtime = self

        def run_block(*a, **kw):
            require_int8_tokens(a[2], fixed_grid=runtime.air_mlp is not None or runtime.air_block is not None)
            runtime.current = (kw["block_index"], kw["packed_cache"])
            started = time.perf_counter()
            try:
                if runtime.air_block is not None and kw["block_index"] == 0:
                    result = runtime.air_block.run(a[2], kw["packed_cache"], kw["attention_runner"])
                else:
                    result = original_block(*a, **kw)
            finally:
                runtime.current = None
            wall = (time.perf_counter() - started) * 1000
            runtime._record_block(kw["block_index"], wall, result)
            return result

        def linear(execution, name, value, weight_name):
            attention_out = name in ("attn1.out", "attn2.out") and runtime.mode in ATTN_INT8_MODES
            if not attention_out and name not in ("ff.proj_in", "ff.proj_out"):
                return original_linear(execution, name, value, weight_name)
            if not attention_out and weight_name not in ("ff.net.2.weight", "ff.net.0.proj.weight"):
                raise ValueError(weight_name)
            started = time.perf_counter()
            if attention_out:
                prefix = name.split(".")[0]
                if weight_name != prefix + ".to_out.0.weight":
                    raise ValueError(weight_name)
                result, profile = runtime.attention_out(prefix, value)
            else:
                result, profile = runtime.int8_project(value, "in" if name == "ff.proj_in" else "out")
            execution.metrics.append(runtime.linear_metric(
                name, (time.perf_counter() - started) * 1000, attention_out, profile))
            return result

        def host(execution, name, operation):
            if name != "ff.gelu":
                return original_host(execution, name, operation)

            def middle():
                accumulator, row_scale, weight_scale = runtime.middle_input
                quantized, scale = runtime.fused(accumulator, row_scale, weight_scale)
                runtime.middle_scale = scale
                return quantized.reshape(1, 1024, 8192)

            return original_host(execution, name, middle)

        def run(execution, inputs):
            if runtime.mode in IO_MODES:
                if inputs.hidden_states.shape[1] > block.XDNA_TOKEN_TILE:
                    return runtime.run_io_tiled(execution, inputs)
                return runtime.run_io(execution, inputs)
            return original_run(execution, inputs)

        def attention(execution, prefix, hidden, context, rotary, mask):
            if runtime.mode not in QK_MODES:
                return original_attention(execution, prefix, hidden, context, rotary, mask)
            if mask is not None or execution.attention_runner is None:
                raise ValueError("Fused QK experiment requires unmasked AIR attention; no fallback")
            weights = (execution.weights[prefix + ".norm_q.weight"], execution.weights[prefix + ".norm_k.weight"])
            if runtime.mode in FULL_ATTN_MODES:
                output = runtime.attention_air(execution, prefix, hidden, context, rotary, weights)
            else:
                query, key, value = execution.qkv(prefix, hidden, context)
                prepared = execution.host(
                    prefix + ".qkv_prepare",
                    lambda: runtime.qk(query, key, value, *weights, rotary),
                )
                if runtime.verify_qk:
                    expected = reference_prepare(query, key, value, *weights, rotary)
                    for name, actual, reference in zip(("query", "key", "value"), prepared, expected):
                        if not bitwise_equal(actual, reference):
                            raise AssertionError(f"{prefix} {name} fused preparation changed bits at block {runtime.current[0]}")
                    runtime.qk_verified_calls[prefix] += 1
                started = time.perf_counter()
                output = execution.attention_runner(*prepared)
                wall = (time.perf_counter() - started) * 1000
                h2d = sum(x.numel() for x in prepared) * 2
                d2h = output.numel() * 2
                execution.metrics.append(block.StageMetric(
                    prefix + ".air_attention", execution.runner_device, wall, 1,
                    4 * execution.config.num_heads * prepared[0].shape[1] * prepared[1].shape[1]
                    * execution.config.head_dim, h2d + d2h, h2d, d2h,
                ))
            if runtime.mode in ATTN_INT8_MODES:
                attended = execution.host(
                    prefix + ".av_layout_quantize", lambda: runtime.attention_quantize_layout(prefix, output))
            else:
                attended = execution.host(
                    prefix + ".av_layout",
                    lambda: output.transpose(0, 1).reshape(1, hidden.shape[1], execution.config.hidden_size),
                )
            return execution.linear(prefix + ".out", attended, prefix + ".to_out.0.weight")

        def forward(runtime_self, *a, **kw):
            if runtime.air_denoise_dir:
                raise UnsupportedTensor("NPU denoising requires the outer sampler wrapper; no hybrid forward fallback")
            started = time.perf_counter()
            output = original_forward(runtime_self, *a, **kw)
            wall = (time.perf_counter() - started) * 1000
            d = runtime_self.diagnostics
            runtime.forwards.append({
                "wall_ms": wall, "preprocess_ms": d.last_preprocess_ms, "chain_ms": d.last_chain_ms,
                "postprocess_ms": d.last_postprocess_ms, "total_ms": d.last_total_ms,
            })
            if runtime.verify_attention and len(runtime.forwards) == 4:
                runtime.verify_attention = False
                runtime.attention_weights.clear()
                print("[Anima XDNA] Optimized INT8 boundary checks passed for four Anima forwards.")
            return output

        if self.air_chain_dir:
            chain.run_resident_chain = self._run_resident_chain
            if self.air_denoise_dir:
                chain.run_resident_denoise = self._run_resident_denoise
                chain.denoise_sinusoid = self.denoise_sinusoid
        else:
            chain.run_xdna_block = run_block
            block._BlockExecution.linear = linear
            block._BlockExecution.host = host
            block._BlockExecution.run = run
            block._BlockExecution.attention = attention
        model_wrapper.SharedRuntime.forward = forward
        print("[Anima XDNA] Optimized INT8/AIR execution hooks installed.")

    def uninstall(self):
        if self._originals is None:
            return
        (
            chain.run_xdna_block,
            block._BlockExecution.linear,
            block._BlockExecution.host,
            block._BlockExecution.run,
            block._BlockExecution.attention,
            self._model_wrapper.SharedRuntime.forward,
            chain.run_resident_chain,
            chain.run_resident_denoise,
            chain.denoise_sinusoid,
        ) = self._originals
        self._originals = None

    def instrument_air(self, backend):
        if backend is None or not backend.runners:
            raise AssertionError("AIR runners must exist before instrumentation")
        for keys, attention in backend.runners.items():
            inner = attention.runner
            original = inner.run

            def timed_run(*a, _original=original, _keys=keys, **kw):
                started = time.perf_counter()
                try:
                    return _original(*a, **kw)
                finally:
                    self.sub[f"air.runner_run_ms.{_keys}"] += (time.perf_counter() - started) * 1000

            inner.run = timed_run
