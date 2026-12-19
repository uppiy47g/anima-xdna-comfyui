"""Experimental 512x512 Turbo Euler denoising loop resident on the NPU.

The text context, VAE latent, noise and sigma schedule enter once. The
only intermediate downloads are optional progress copies of x and x0.
"""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Callable, Optional

import torch

from .air_mlp import _artifact
from .block import StageMetric
from .chain import ChainBlockProfile, ResidentBlockMetrics
from .errors import ExecutionFailure, UnsupportedTensor
from .int8_weights import Int8WeightCache


# Kernel name: (rows, words) of its first input, as written by examples/air_denoise.py.
_SHAPES = {
    "nonzero": (16, 4096), "latent": (16, 4096),
    "ingest": (32, 2048), "sinusoid": (1024, 1024), "tnorm": (2048, 2048),
    "tlin1": (512, 4096), "tlin2": (1536, 4096), "adown": (64, 4096), "aup": (128, 4096),
    "patch0": (8, 8704), "patch1": (8, 8704), "fnorm": (1024, 1024),
    "flinear0": (8, 8192), "flinear1": (8, 8192), "update": (16, 2048),
}
_FAST_PROJECTIONS = {
    "patch0": (2048, 8192), "patch1": (2048, 8192),
    "flinear0": (8, 8192), "flinear1": (8, 8192),
}
_FAST_STEPS = {"tlin1": "tlin1_4", "tlin2": "tlin2_4", "adown": "adown_4", "aup": "aup_4",
               "fnorm": "fnorm_fast"}
HOST_WEIGHTS = {
    "x_embedder.proj.1.weight": (2048, 68),
    "t_embedder.1.linear_1.weight": (2048, 2048),
    "t_embedder.1.linear_2.weight": (6144, 2048),
    "t_embedding_norm.weight": (2048,),
    "final_layer.adaln_modulation.1.weight": (256, 2048),
    "final_layer.adaln_modulation.2.weight": (4096, 256),
    "final_layer.linear.weight": (64, 2048),
}
LATENT_SHAPE = (1, 16, 1, 64, 64)
_LATENT_BYTES = 16 * 64 * 64 * 4
_HIDDEN = 1024 * 2048 * 2
_TIME_ROWS = 4
# Each AdaLN row costs 1 MiB. Stream longer schedules through one group.
_MAX_CACHED_STEPS = 32


def timestep_frequencies():
    """The constant table of ComfyUI's ``Timesteps(2048)``, computed by the same expression."""
    half = 1024
    exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32)
    return torch.exp(exponent / (half - 0.0))


@dataclass(frozen=True)
class DenoisePlan:
    """Inputs fixed before the loop. ``latent`` and the returned samples use VAE format."""

    noise: torch.Tensor
    latent: torch.Tensor
    latent_mean: torch.Tensor
    latent_std: torch.Tensor
    sigmas: torch.Tensor
    context: torch.Tensor
    rope: tuple
    weights: dict
    # Verification only: CPU (MKL) sinusoidal features per step instead of NPU sin/cos.
    sinusoids: Optional[torch.Tensor] = None
    callback: Optional[Callable] = None


@dataclass(frozen=True)
class DenoiseResult:
    samples: torch.Tensor
    blocks: tuple
    stages: tuple
    step_ms: tuple
    time_cache_hit: Optional[bool] = None


def _tensor(value, shape, dtype, name):
    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
            or value.dtype != dtype or value.device.type != "cpu"):
        raise UnsupportedTensor(f"NPU denoising requires CPU {dtype} {name} {shape}")
    if not torch.isfinite(value).all():
        raise UnsupportedTensor(f"NPU denoising requires finite {name}")


def validate_plan(plan):
    _tensor(plan.noise, LATENT_SHAPE, torch.float32, "noise")
    _tensor(plan.latent, LATENT_SHAPE, torch.float32, "latent")
    _tensor(plan.latent_mean, (1, 16, 1, 1, 1), torch.float32, "latent mean")
    _tensor(plan.latent_std, (1, 16, 1, 1, 1), torch.float32, "latent std")
    if not (plan.latent_std > 0).all():
        raise UnsupportedTensor("NPU denoising requires positive latent std")
    sigmas = plan.sigmas
    if (not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or sigmas.numel() < 2
            or sigmas.dtype != torch.float32 or sigmas.device.type != "cpu"):
        raise UnsupportedTensor("NPU denoising requires a CPU float32 sigma schedule with at least one step")
    # The sinusoid series covers [0, 1]; a final sigma of zero makes the inverse scaling exact.
    if (not torch.isfinite(sigmas).all() or sigmas[-1].item() != 0.0 or not (sigmas[:-1] > 0).all()
            or not (sigmas <= 1).all() or not (sigmas[1:] < sigmas[:-1]).all()):
        raise UnsupportedTensor("NPU denoising requires decreasing sigmas in (0, 1] ending at 0")
    _tensor(plan.context, (1, 512, 1024), torch.bfloat16, "context")
    if not isinstance(plan.rope, tuple) or len(plan.rope) != 2:
        raise UnsupportedTensor("NPU denoising requires a cosine/sine RoPE pair")
    for part in plan.rope:
        _tensor(part, (1024, 128), torch.float32, "RoPE table")
    if set(plan.weights) != set(HOST_WEIGHTS):
        raise UnsupportedTensor("NPU denoising requires exactly the Anima pre/post weights")
    for name, shape in HOST_WEIGHTS.items():
        _tensor(plan.weights[name], shape, torch.bfloat16, name)
    if plan.sinusoids is not None:
        _tensor(plan.sinusoids, (sigmas.numel() - 1, 2048), torch.float32, "sinusoidal features")


def weight_key(weights):
    digest = hashlib.sha256()
    for name in sorted(HOST_WEIGHTS):
        digest.update(name.encode())
        digest.update(weights[name].contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class AIRDenoise:
    """Single-flight loop sharing the resident blocks' device, BOs and dispatcher."""

    def __init__(self, directory, block, *, fast_denoise_dir=None):
        root = Path(directory).expanduser().resolve()
        fast = Path(fast_denoise_dir).expanduser().resolve() if fast_denoise_dir else None
        steps = Path(block.fast_steps_dir).expanduser().resolve() if block.fast_steps_dir else None
        artifacts = {}
        for name, (rows, width) in _SHAPES.items():
            stage, path = name, root / name
            if fast is not None and name in _FAST_PROJECTIONS:
                stage = name + "_fast"
                path = fast / stage
                rows, width = _FAST_PROJECTIONS[name]
            elif steps is not None and name in _FAST_STEPS:
                stage = _FAST_STEPS[name]
                path = steps / stage
            artifacts[name] = _artifact(path, f"anima_denoise_{stage}_v1", width, f"main:anima_{stage}", rows)
        self.block = block
        xrt = block.xrt
        self.boundary = {}
        kernels = {}
        for name, (path, symbol) in artifacts.items():
            elf = xrt.elf(path)
            if name in ("nonzero", "latent", "ingest"):
                self.boundary[name] = (elf, symbol)
                continue
            context = xrt.hw_context(block.device, elf)
            kernels["denoise." + name] = (elf, context, xrt.ext.kernel(context, symbol))
        block.kernels.update(kernels)
        self.weights = {}
        self.weight_key = None
        self.schedule_key = None
        self.modulations = {}

    def close(self):
        self.boundary.clear()
        self.weights.clear()
        self.weight_key = None
        self.schedule_key = None
        self.modulations.clear()

    def _boundary(self, label, name, *args):
        # Keeping these contexts open alongside the loop exhausts Strix XRT
        # contexts when AIR opens both attention runners. BOs outlive the call.
        elf, symbol = self.boundary[name]
        xrt = self.block.xrt
        context = xrt.hw_context(self.block.device, elf)
        self.block._dispatch(label, xrt.ext.kernel(context, symbol), *args)

    def _host_weights(self, weights):
        key = weight_key(weights)
        if key == self.weight_key:
            return 0
        self.weight_key = None
        self.weights.clear()
        size = sum(self.block._upload(name, weights[name], pool=self.weights) for name in HOST_WEIGHTS)
        self.weight_key = key
        return size

    def _download(self, bo, label):
        started = time.perf_counter()
        bo.sync(self.block.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        value = torch.frombuffer(bo.map(), dtype=torch.float32, count=_LATENT_BYTES // 4)
        value = value.view(LATENT_SHAPE).clone()
        if not torch.isfinite(value).all():
            raise ExecutionFailure(f"Nonfinite NPU denoising {label}")
        self.block.metrics.append(StageMetric(label, "xdna", (time.perf_counter() - started) * 1000,
                                              0, 0, _LATENT_BYTES, d2h_bytes=_LATENT_BYTES))
        return value

    def _row(self, matrix, index):
        """Bind one timestep without mapping or synchronizing the parent BO."""
        size = matrix.size() // _TIME_ROWS
        return self.block.xrt.bo(matrix, size, index * size)

    def _time(self, plan, sigmas, indices, interrupt, *, slot=0):
        """Prepare one reference step or a shared four-row time projection."""
        block, w = self.block, self.weights
        bo, run = block._bo, block._dispatch
        count = len(indices)
        if plan.sinusoids is None:
            features = bo("denoise.sinusoid", count * 8192)
        else:
            features = block.buffers[f"denoise.sinusoid{indices[0]}"]
        embedding, embedded = bo("denoise.embedding", 8192), bo("embedded", 4096)
        activation, silu = bo("denoise.act", count * 8192), bo("silu", count * 4096)
        for row, index in enumerate(indices):
            x, act, activated = features, activation, silu
            if count == _TIME_ROWS:
                interrupt()
                x, act, activated = (self._row(matrix, row) for matrix in (features, activation, silu))
            if plan.sinusoids is None:
                run("denoise.sinusoid", "denoise.sinusoid", block.buffers["denoise.frequency"], sigmas[index], x)
            run("denoise.t_norm", "denoise.tnorm", x, w["t_embedding_norm.weight"], embedding, embedded, act)
            run("chain.silu", "silu", embedded, activated)
        middle, down = bo("denoise.middle", count * 8192), bo("denoise.down", count * 1024)
        temb, temb16 = bo("denoise.temb", count * 24576), bo("temb", count * 12288)
        final = bo((slot, "denoise.modulation"), count * 16384, pool=self.modulations)
        run("denoise.t_linear_1", "denoise.tlin1", w["t_embedder.1.linear_1.weight"], features, middle)
        run("denoise.t_linear_2", "denoise.tlin2", w["t_embedder.1.linear_2.weight"], middle, temb, temb16)
        run("denoise.final_adaln_down", "denoise.adown", w["final_layer.adaln_modulation.1.weight"], activation, down)
        run("denoise.final_adaln_up", "denoise.aup", w["final_layer.adaln_modulation.2.weight"], down, temb, final)
        if count == _TIME_ROWS:
            lower = bo("down", count * 512)
            for index, weights in enumerate(block.weights):
                interrupt()
                for norm in ("norm1", "norm2", "norm3"):
                    out = bo((slot, index, norm), count * 12288, pool=self.modulations)
                    run(norm + ".down", "down", weights[norm + ".linear_1.weight"], silu, lower)
                    run(norm + ".up", "up", weights[norm + ".linear_2.weight"], lower, temb16, out)
        return final

    def run(self, plan, cache, backend, interrupt):
        validate_plan(plan)
        if not isinstance(cache, Int8WeightCache):
            raise UnsupportedTensor("NPU denoising requires the verified native Turbo V1.1 INT8 cache; no fallback")
        if backend is None:
            raise UnsupportedTensor("NPU denoising requires the AIR attention backend")
        block, w = self.block, self.weights
        bo, run = block._bo, block._dispatch
        steps = plan.sigmas.numel() - 1
        grouped = bool(block.fast_steps_dir)
        cacheable = grouped and steps <= _MAX_CACHED_STEPS
        started = time.perf_counter()
        block.metrics = []
        # Invalidate before any BO can be overwritten. Only publish on a
        # complete sample, including the final finite-output check.
        previous, self.schedule_key = self.schedule_key, None
        population = block._weights(cache, 28, interrupt) + self._host_weights(plan.weights)
        population_ms = (time.perf_counter() - started) * 1000 if population else 0
        key = hit = None
        if cacheable:
            features = None if plan.sinusoids is None else plan.sinusoids.contiguous().numpy().tobytes()
            key = (block.weight_key, self.weight_key, plan.sigmas.contiguous().numpy().tobytes(), features)
            hit = key == previous
        upload = population
        upload += block._upload("context", plan.context)
        upload += block._upload("rope", torch.cat(plan.rope, dim=1))
        upload += block._upload("denoise.noise", plan.noise)
        upload += block._upload("denoise.latent", plan.latent)
        params = torch.zeros(16, 4, dtype=torch.float32)
        params[:, 0] = plan.latent_mean.flatten()
        params[:, 1] = plan.latent_std.flatten()
        upload += block._upload("denoise.format_in", params)
        params[:, 2] = 1
        upload += block._upload("denoise.format_out", params)
        batches = {}
        if not hit:
            if plan.sinusoids is None:
                upload += block._upload("denoise.frequency", timestep_frequencies())
            if grouped:
                for start in range(0, steps, _TIME_ROWS):
                    # Repeat the last valid input only inside the fixed-width GEMM.
                    indices = [min(start + row, steps - 1) for row in range(_TIME_ROWS)]
                    batches[start] = indices
                    if plan.sinusoids is not None:
                        upload += block._upload(f"denoise.sinusoid{start}", plan.sinusoids[indices])
        sigmas = []
        for i in range(steps):
            # One small BO per step, so nothing is uploaded inside the loop.
            pair = torch.zeros(4, dtype=torch.float32)
            pair[:2] = plan.sigmas[i:i + 2]
            upload += block._upload(f"denoise.sigma{i}", pair)
            sigmas.append(block.buffers[f"denoise.sigma{i}"])
            if not grouped and plan.sinusoids is not None:
                upload += block._upload(f"denoise.sinusoid{i}", plan.sinusoids[i].contiguous())
        b = block.buffers
        block.metrics.append(StageMetric("denoise.upload", "xdna", (time.perf_counter() - started) * 1000,
                                         0, 0, upload, h2d_bytes=upload, weight_population_bytes=population,
                                         weight_population_ms=population_ms))
        x, following = bo("denoise.x0", _LATENT_BYTES), bo("denoise.x1", _LATENT_BYTES)
        flags = bo("denoise.flags", 16 * 4 * 4)
        self._boundary("denoise.nonzero", "nonzero", b["denoise.latent"], flags)
        self._boundary("denoise.latent_in", "latent", b["denoise.latent"], b["denoise.format_in"], flags, following)
        self._boundary("denoise.noise_scaling", "ingest", b["denoise.noise"], following, sigmas[0], x)
        run("attn2.context_quantize", "context", b["context"], bo("context.q", 512 * 1024), bo("context.scales", 512 * 4))
        stages, profiles, step_ms = [], [], []
        final = bo("denoise.final", 1024 * 2048 * 4)
        output, denoised = bo("denoise.output", _LATENT_BYTES), bo("denoise.denoised", _LATENT_BYTES)
        for i in range(steps):
            if grouped:
                group, row = divmod(i, _TIME_ROWS)
                slot = group if cacheable else 0
                if i in batches:
                    self._time(plan, sigmas, batches[i], interrupt, slot=slot)
            step_started = time.perf_counter()
            interrupt()
            if grouped:
                modulation = self._row(self.modulations[slot, "denoise.modulation"], row)
            else:
                modulation = self._time(plan, sigmas, (i,), interrupt)
            hidden, skip = bo("hidden", _HIDDEN), bo("skip", _HIDDEN)
            for part in range(2):
                run("denoise.patch_embed", f"denoise.patch{part}", w["x_embedder.proj.1.weight"], x, hidden)
            stages.extend(block.metrics)
            block.metrics = []
            for index in range(28):
                interrupt()
                block_started = time.perf_counter()
                rows = None
                if grouped:
                    rows = tuple(self._row(self.modulations[slot, index, norm], row)
                                 for norm in ("norm1", "norm2", "norm3"))
                hidden, skip = block._block(backend, block.weights[index], hidden, skip, rows)
                profiles.append(ChainBlockProfile(index, (time.perf_counter() - block_started) * 1000,
                                                  ResidentBlockMetrics(tuple(block.metrics))))
                block.metrics = []
            run("denoise.final_norm", "denoise.fnorm", hidden, modulation, final)
            for part in range(2):
                run("denoise.final_linear", f"denoise.flinear{part}", w["final_layer.linear.weight"], final, output)
            run("denoise.euler", "denoise.update", x, output, sigmas[i], following, denoised)
            if plan.callback is not None:
                # Monitoring only: nothing downloaded here feeds back into the loop.
                plan.callback(i, self._download(denoised, "denoise.callback_denoised"),
                              self._download(x, "denoise.callback_x"), steps)
            x, following = following, x
            stages.extend(block.metrics)
            block.metrics = []
            step_ms.append((time.perf_counter() - step_started) * 1000)
        # At sigma zero CONST inverse scaling is the identity. Reuse the idle Euler BO.
        self._boundary("denoise.latent_out", "latent", x, b["denoise.format_out"], flags, following)
        samples = self._download(following, "denoise.download")
        stages.extend(block.metrics)
        block.metrics = []
        self.schedule_key = key
        return DenoiseResult(samples, tuple(profiles), tuple(stages), tuple(step_ms), hit)
