"""Experimental 512x512 Turbo block 0 or resident 28-block chain."""

import hashlib
import json
from pathlib import Path
import time

import torch

from .air_mlp import _artifact, _check_scale
from .block import BlockResult, StageMetric
from .chain import ChainBlockProfile, ChainResult, ResidentBlockMetrics
from .errors import ExecutionFailure, UnsupportedTensor
from .int8_attention_runner import qkv_shapes
from .int8_weights import Int8WeightCache


_SHAPES = {
    "silu": (8, 128), "down": (128, 2048), "up": (96, 8192),
    "norm": (1024, 1024), "context": (512, 512), "av": (1024, 1024),
    "heads": (1024, 2048), "heads512": (512, 2048),
    "mlp": (1024, 8192), "residual": (1024, 2048),
}
_HIDDEN = 1024 * 2048 * 2


def _artifacts(directory, projections, fast_norm_dir=None, fast_qkv_dir=None, fast_denoise_dir=None,
               fast_steps_dir=None):
    root = Path(directory).expanduser().resolve()
    qkv = Path(fast_qkv_dir).expanduser().resolve() if fast_qkv_dir else None
    kernels = {}
    for name, (rows, width) in _SHAPES.items():
        stage, path = name, root / name
        if fast_steps_dir and name in ("down", "up"):
            stage = name + "_4"
            path = Path(fast_steps_dir).expanduser().resolve() / stage
            rows = 32 if name == "down" else 96
            kernels[name] = _artifact(path, f"anima_denoise_{stage}_v1", 8192, f"main:anima_{stage}", rows)
            continue
        if name == "av" and fast_steps_dir:
            stage = "av_fast"
            path = Path(fast_steps_dir).expanduser().resolve() / stage
        elif name == "norm" and fast_norm_dir:
            stage, path = "norm_fast", Path(fast_norm_dir).expanduser().resolve()
        elif name in ("heads", "heads512") and qkv is not None:
            stage = name + "_fast"
            path = qkv / stage
        elif name in ("mlp", "residual") and fast_denoise_dir:
            stage = name + "_fast"
            path = Path(fast_denoise_dir).expanduser().resolve() / stage
        version = "v2" if name == "down" else "v1"
        kernels[name] = _artifact(path, f"anima_block_{stage}_{version}", width, f"main:anima_{stage}", rows)
    for stage in ("in", "out", "attn-out", "qkv-self", "qkv-cross"):
        path = projections["l1k64/" + stage]
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if stage.startswith("qkv"):
            shapes = tuple(tuple(shape) for shape in manifest["shapes"])
            if shapes != qkv_shapes(stage == "qkv-self"):
                raise ValueError(f"Incompatible AIR block {stage} shapes: {path}")
        elf = path / "aie.elf"
        if hashlib.sha256(elf.read_bytes()).hexdigest() != manifest.get("elf_sha256"):
            raise ValueError(f"AIR block {stage} ELF integrity check failed: {elf}")
        kernels[stage] = (str(elf), manifest["elf_kernel_name"])
    return kernels


def _validate(inputs, cache):
    if not isinstance(cache, Int8WeightCache):
        raise UnsupportedTensor("AIR blocks require the verified native Turbo V1.1 INT8 cache; no fallback")
    if (inputs.attention_mask is not None or not isinstance(inputs.image_rotary_emb, tuple)
            or len(inputs.image_rotary_emb) != 2):
        raise UnsupportedTensor("AIR blocks require unmasked attention and a cosine/sine pair")
    for tensor, shape, dtype in (
        (inputs.hidden_states, (1, 1024, 2048), torch.bfloat16),
        (inputs.encoder_hidden_states, (1, 512, 1024), torch.bfloat16),
        (inputs.embedded_timestep, (1, 2048), torch.bfloat16),
        (inputs.temb, (1, 6144), torch.bfloat16),
        (inputs.image_rotary_emb[0], (1024, 128), torch.float32),
        (inputs.image_rotary_emb[1], (1024, 128), torch.float32),
    ):
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape
                or tensor.device.type != "cpu" or tensor.dtype != dtype):
            raise UnsupportedTensor(f"AIR blocks require CPU {dtype} input {shape}")
        if not torch.isfinite(tensor).all():
            raise UnsupportedTensor("AIR blocks require finite inputs")


class AIRBlock:
    """Single-flight block. The caller owns the chain lock and the two AIR attention runners."""

    # Optional whole-loop extension sharing these kernels and BOs.
    denoise = None
    fast_steps_dir = None

    def __init__(self, directory, projections, *, fast_norm_dir=None, fast_qkv_dir=None, fast_denoise_dir=None,
                 fast_steps_dir=None):
        self.fast_steps_dir = fast_steps_dir
        artifacts = _artifacts(directory, projections, fast_norm_dir, fast_qkv_dir, fast_denoise_dir, fast_steps_dir)
        import pyxrt

        self.xrt = pyxrt
        self.device = pyxrt.device(0)
        self.kernels = {}
        for name, (path, symbol) in artifacts.items():
            elf = pyxrt.elf(path)
            context = pyxrt.hw_context(self.device, elf)
            self.kernels[name] = (elf, context, pyxrt.ext.kernel(context, symbol))
        self.buffers = {}
        self.weights = []
        self.weight_key = None

    def close(self):
        if self.denoise is not None:
            self.denoise.close()
        self.denoise = None
        self.buffers.clear()
        self.weights.clear()
        self.kernels.clear()
        self.device = None
        self.weight_key = None

    def _bo(self, name, size, *, pool=None):
        if pool is None:
            pool = self.buffers
        if name not in pool:
            pool[name] = self.xrt.ext.bo(self.device, size)
        bo = pool[name]
        if bo.size() != size:
            raise ExecutionFailure(f"AIR block BO {name} changed size")
        return bo

    def _upload(self, name, tensor, *, pool=None):
        bo = self._bo(name, tensor.nbytes, pool=pool)
        torch.frombuffer(bo.map(), dtype=tensor.dtype, count=tensor.numel()).copy_(tensor.flatten())
        bo.sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return tensor.nbytes

    def _weights(self, cache, count, interrupt):
        key = (cache.manifest["cache_key"], count)
        if key == self.weight_key:
            return 0
        self.weight_key = None
        self.weights.clear()
        loaded = []
        size = 0
        for index in range(count):
            if interrupt:
                interrupt()
            pool = {}
            size += self._populate(cache, index, pool)
            loaded.append(pool)
        self.weights = loaded
        self.weight_key = key
        return size

    def _populate(self, cache, index, pool):
        size = 0
        for i in range(1, 4):
            for layer, shape in ((1, (256, 2048)), (2, (6144, 256))):
                name = f"norm{i}.linear_{layer}.weight"
                weight, = cache.read(index, name)
                if weight.shape != shape or weight.dtype != torch.bfloat16:
                    raise UnsupportedTensor(f"Invalid BF16 AdaLN weight: {name}")
                if self.fast_steps_dir:
                    # Pack each eight-output panel once for the 4x8 outer product.
                    weight = weight.reshape(-1, 8, shape[1]).transpose(1, 2).contiguous()
                size += self._upload(name, weight, pool=pool)
        projections = {"ff.net.0.proj": (2048, 8192), "ff.net.2": (8192, 2048)}
        for prefix, mode in (("attn1", 2), ("attn2", 1)):
            for part in ("q", "k", "v"):
                inner = 1024 if prefix == "attn2" and part != "q" else 2048
                projections[f"{prefix}.to_{part}"] = (inner, 2048)
                # Fixed kernel ABI: BF16 norm weights followed by a raw 16-bit mode.
                params = torch.zeros(2048, dtype=torch.int16)
                if part != "v":
                    weight, = cache.read(index, f"{prefix}.norm_{part}.weight")
                    if weight.shape != (128,) or weight.dtype != torch.bfloat16:
                        raise UnsupportedTensor("Invalid AIR Q/K normalization weight")
                    params[:128].copy_(weight.view(torch.int16))
                    params[128] = mode
                size += self._upload(f"{prefix}.{part}.params", params, pool=pool)
            projections[f"{prefix}.to_out.0"] = (2048, 2048)
        for name, shape in projections.items():
            weight, scale = cache.read(index, name + ".weight", name + ".weight.scale")
            if weight.shape != shape or weight.dtype != torch.int8:
                raise UnsupportedTensor(f"Invalid AIR block projection: {name}")
            _check_scale(scale, (1, shape[1]))
            size += self._upload(name, weight, pool=pool)
            size += self._upload(name + ".scale", scale, pool=pool)
        return size

    def _dispatch(self, name, symbol, *args):
        started = time.perf_counter()
        kernel = self.kernels[symbol][2] if isinstance(symbol, str) else symbol
        job = self.xrt.run(kernel)
        for index, bo in enumerate(args):
            job.set_arg(index, bo)
        job.start()
        job.wait2()
        ms = (time.perf_counter() - started) * 1000
        self.metrics.append(StageMetric(name, "xdna", ms, 1, 0, 0, kernel_sync_ms=ms))

    def _attention(self, backend, prefix, activation, scales, weights):
        b = self.buffers
        shared = prefix == "attn1"
        keys = 1024 if shared else 512
        args = [activation]
        parts = []
        for part in ("q", "k", "v"):
            rows = 1024 if part == "q" else keys
            if part == "k" and not shared:
                args.append(b["context.q"])
            acc = self._bo(f"{part}.acc.{rows}", rows * 2048 * 4)
            args.extend((weights[f"{prefix}.to_{part}"], acc))
            parts.append((part, rows, acc))
        self._dispatch(prefix + ".qkv_chain", "qkv-self" if shared else "qkv-cross", *args)
        prepared = []
        for part, rows, acc in parts:
            out = self._bo(f"{part}.heads.{rows}", rows * 2048 * 2)
            self._dispatch(f"{prefix}.{part}_prepare", "heads" if rows == 1024 else "heads512",
                           acc, scales if rows == 1024 else b["context.scales"],
                           weights[f"{prefix}.to_{part}.scale"], weights[f"{prefix}.{part}.params"], b["rope"], out)
            prepared.append(out)
        av = self._bo("av", _HIDDEN)
        attention = backend.runner_for(1024, keys)
        self._dispatch(prefix + ".air_attention", attention.runner.kernel, *prepared, av)
        self._dispatch(prefix + ".av_layout_quantize", "av", av, activation, scales)
        result = self._bo("projection", 2 * _HIDDEN)
        name = prefix + ".to_out.0"
        self._dispatch(prefix + ".out", "attn-out", activation, weights[name], result)
        return result, scales, weights[name + ".scale"]

    def _mlp(self, activation, scales, weights):
        acc = self._bo("ff.acc", 1024 * 8192 * 4)
        values = self._bo("ff.values", 1024 * 8192)
        middle_scales = self._bo("ff.scales", 4096)
        result = self._bo("projection", 2 * _HIDDEN)
        self._dispatch("ff.proj_in", "in", activation, weights["ff.net.0.proj"], acc)
        self._dispatch("ff.air_gelu", "mlp", acc, scales, weights["ff.net.0.proj.scale"], values, middle_scales)
        self._dispatch("ff.proj_out", "out", values, weights["ff.net.2"], result)
        return result, middle_scales, weights["ff.net.2.scale"]

    def _prepare(self, inputs, cache, backend, count, interrupt, label):
        if self.fast_steps_dir:
            raise UnsupportedTensor("Four-step AdaLN requires the full NPU denoising loop")
        _validate(inputs, cache)
        if backend is None:
            raise UnsupportedTensor("AIR blocks require the AIR attention backend")
        started = time.perf_counter()
        weights = self._weights(cache, count, interrupt)
        weight_ms = (time.perf_counter() - started) * 1000 if weights else 0
        upload = weights
        upload += self._upload("hidden", inputs.hidden_states)
        upload += self._upload("context", inputs.encoder_hidden_states)
        upload += self._upload("embedded", inputs.embedded_timestep)
        upload += self._upload("temb", inputs.temb)
        upload += self._upload("rope", torch.cat(inputs.image_rotary_emb, dim=1))
        b = self.buffers
        activated = self._bo("silu", 4096)
        self.metrics = [StageMetric(label + ".upload", "xdna", (time.perf_counter() - started) * 1000,
                                    0, 0, upload, h2d_bytes=upload, weight_population_bytes=weights,
                                    weight_population_ms=weight_ms, resident_hits=0 if weights else count)]
        # All blocks share the same timestep and text context for this forward.
        self._dispatch(label + ".silu", "silu", b["embedded"], activated)
        self._dispatch("attn2.context_quantize", "context", b["context"],
                       self._bo("context.q", 512 * 1024), self._bo("context.scales", 512 * 4))
        return b["hidden"], self._bo("skip", _HIDDEN)

    def _block(self, backend, weights, hidden, skip, modulations=None):
        b = self.buffers
        activation = self._bo("activation", 1024 * 2048)
        scales = self._bo("scales", 4096)
        for index, prefix in enumerate(("attn1", "attn2", "ff"), 1):
            norm = f"norm{index}"
            if modulations is None:
                down = self._bo("down", 512)
                modulation = self._bo("modulation", 12288)
                self._dispatch(norm + ".down", "down", weights[norm + ".linear_1.weight"], b["silu"], down)
                self._dispatch(norm + ".up", "up", weights[norm + ".linear_2.weight"], down, b["temb"], modulation)
            else:
                modulation = modulations[index - 1]
            self._dispatch(norm + ".layer_norm_modulation", "norm", hidden, modulation, activation, scales)
            if prefix == "ff":
                projection = self._mlp(activation, scales, weights)
            else:
                projection = self._attention(backend, prefix, activation, scales, weights)
            self._dispatch(prefix + ".gated_residual", "residual", *projection, modulation, hidden, skip)
            hidden, skip = skip, hidden
        return hidden, skip

    def _download(self, hidden, label):
        started = time.perf_counter()
        hidden.sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        result = torch.frombuffer(hidden.map(), dtype=torch.bfloat16, count=1024 * 2048)
        output = result.view(1, 1024, 2048).clone()
        if not torch.isfinite(output).all():
            raise ExecutionFailure(f"Nonfinite AIR {label} output")
        self.metrics.append(StageMetric(label + ".download", "xdna", (time.perf_counter() - started) * 1000,
                                        0, 0, _HIDDEN, d2h_bytes=_HIDDEN))
        return BlockResult(output, tuple(self.metrics))

    def run(self, inputs, cache, backend):
        hidden, skip = self._prepare(inputs, cache, backend, 1, None, "block0")
        hidden, _ = self._block(backend, self.weights[0], hidden, skip)
        return self._download(hidden, "block0")

    def run_chain(self, inputs, cache, backend, interrupt):
        started = time.perf_counter()
        hidden, skip = self._prepare(inputs, cache, backend, 28, interrupt, "chain")
        profiles = []
        for index in range(27):
            interrupt()
            hidden, skip = self._block(backend, self.weights[index], hidden, skip)
            wall = (time.perf_counter() - started) * 1000
            profiles.append(ChainBlockProfile(index, wall, ResidentBlockMetrics(tuple(self.metrics))))
            self.metrics = []
            started = time.perf_counter()
        interrupt()
        hidden, _ = self._block(backend, self.weights[27], hidden, skip)
        result = self._download(hidden, "chain")
        profiles.append(ChainBlockProfile(27, (time.perf_counter() - started) * 1000, result))
        return ChainResult(result.output, tuple(profiles))
