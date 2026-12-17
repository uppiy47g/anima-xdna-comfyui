"""Faithful one-block Anima/Cosmos CPU oracle and XDNA adapter."""

from dataclasses import dataclass
from contextlib import nullcontext
import math
import time
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F

from .block_checkpoint import AnimaBlockConfig, AnimaBlockWeights
from .errors import NumericalMismatch, PrototypeError, UnsupportedTensor
from .linear import cpu_linear, prepare_linear


LinearRunner = Callable[
    [str, torch.Tensor, torch.Tensor, Optional[str]], torch.Tensor
]
BatchedRunner = Callable[[str, torch.Tensor, torch.Tensor], torch.Tensor]
QKVRunner = Callable[
    [str, torch.Tensor, torch.Tensor, tuple[str, str, str], tuple[torch.Tensor, ...]],
    dict[str, Any],
]
LinearPairRunner = Callable[
    [str, torch.Tensor, tuple[str, str], tuple[torch.Tensor, torch.Tensor]],
    dict[str, Any],
]
AttentionRunner = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
AdaLNRunner = Callable[[torch.Tensor, tuple[str, str]], torch.Tensor]

# Largest token extent per XDNA dispatch. Larger images (for example the
# 4096-token 1024x1024 latent) are tiled into the 1024-token kernel shapes that
# are validated for 512x512, so resident weights and compiled kernels are
# shared across resolutions. A single 4096x4096 attention chain crashes aircc.
# A shorter tail tile (768x768 has 2304 = 2 x 1024 + 256 tokens) is zero-padded
# to the full tile, which is exact for the real rows and needs no new shapes.
XDNA_TOKEN_TILE = 1024


def _tile_ranges(size: int) -> tuple[tuple[int, int], ...]:
    tile = XDNA_TOKEN_TILE
    return tuple((start, min(start + tile, size)) for start in range(0, size, tile))


def _row_tiles(rows: int) -> tuple[tuple[int, int], ...]:
    # Resident Linear weights are bound to one row count, so callers pad every
    # tile to ``_tile_extent(rows)`` rows.
    return _tile_ranges(rows)


def _tile_extent(size: int) -> int:
    """Rows each tile of ``size`` is dispatched with: one tile, or full tiles."""
    return size if size <= XDNA_TOKEN_TILE else XDNA_TOKEN_TILE


def _pad_to(value: torch.Tensor, size: int, dim: int = 0) -> torch.Tensor:
    """Zero-pad ``value`` along ``dim`` to ``size``; unchanged when already that size."""
    missing = size - value.shape[dim]
    if missing == 0:
        return value
    if missing < 0:
        raise UnsupportedTensor(f"cannot pad {value.shape[dim]} rows to {size}")
    shape = list(value.shape)
    shape[dim] = missing
    return torch.cat((value, value.new_zeros(shape)), dim=dim)


@dataclass(frozen=True)
class BlockInputs:
    hidden_states: torch.Tensor
    encoder_hidden_states: torch.Tensor
    embedded_timestep: torch.Tensor
    temb: torch.Tensor
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor]
    attention_mask: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class StageMetric:
    name: str
    device: str
    wall_ms: float
    dispatches: int
    estimated_flops: int
    transfer_bytes: int
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    allocation_count: int = 0
    resident_hits: int = 0
    host_copy_ms: float = 0.0
    h2d_sync_ms: float = 0.0
    kernel_sync_ms: float = 0.0
    d2h_sync_ms: float = 0.0
    weight_population_ms: float = 0.0
    weight_population_bytes: int = 0
    activation_pool_allocations: int = 0
    activation_pool_hits: int = 0
    external_bound_edges: int = 0
    avoided_h2d_bytes: int = 0
    avoided_d2h_bytes: int = 0


@dataclass(frozen=True)
class BlockResult:
    output: torch.Tensor
    metrics: tuple[StageMetric, ...]
    artifact_caches: tuple[str, ...] = ()
    checkpoints: tuple[tuple[str, torch.Tensor], ...] = ()

    @property
    def dispatch_count(self) -> int:
        return sum(metric.dispatches for metric in self.metrics)


def deterministic_block_inputs(
    config: AnimaBlockConfig,
    image_tokens: int,
    context_tokens: int,
    seed: int = 0,
    masked_context_tokens: int = 0,
) -> BlockInputs:
    if image_tokens <= 0 or context_tokens <= 0:
        raise UnsupportedTensor("image and context token counts must be positive")
    if not 0 <= masked_context_tokens < context_tokens:
        raise UnsupportedTensor(
            "masked context token count must be non-negative and smaller than context tokens"
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16)

    hidden = sample(1, image_tokens, config.hidden_size, scale=0.02)
    context = sample(1, context_tokens, config.context_dim, scale=0.02)
    embedded = sample(1, config.hidden_size, scale=0.02)
    temb = sample(1, 3 * config.hidden_size, scale=0.02)
    cos, sin = rotary_embedding(config, image_tokens)
    mask = None
    if masked_context_tokens:
        mask = torch.ones(1, 1, 1, context_tokens, dtype=torch.bool)
        mask[..., -masked_context_tokens:] = False
    return BlockInputs(hidden, context, embedded, temb, (cos, sin), mask)


def rotary_embedding(
    config: AnimaBlockConfig,
    image_tokens: int,
    *,
    grid_shape: Optional[tuple[int, int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if grid_shape is None:
        side = math.isqrt(image_tokens)
        if side * side != image_tokens:
            raise UnsupportedTensor(
                "image token count must be a square unless a (height, width) RoPE grid is supplied"
            )
        grid_shape = (side, side)
    if (
        len(grid_shape) != 2
        or any(type(size) is not int or size <= 0 for size in grid_shape)
        or math.prod(grid_shape) != image_tokens
    ):
        raise UnsupportedTensor(
            f"RoPE grid must have positive (height, width) matching {image_tokens} image tokens; "
            f"got {grid_shape}"
        )
    height, width = grid_shape
    dim_h = config.head_dim // 6 * 2
    dim_w = config.head_dim // 6 * 2
    dim_t = config.head_dim - dim_h - dim_w
    dims = (dim_t, dim_h, dim_w)
    factors = tuple(
        scale ** (dimension / (dimension - 2))
        for scale, dimension in zip(config.rope_scale, dims)
    )
    coordinates = (
        torch.zeros(image_tokens, dtype=torch.float32),
        torch.arange(height, dtype=torch.float32).view(height, 1).expand(height, width).flatten(),
        torch.arange(width, dtype=torch.float32).view(1, width).expand(height, width).flatten(),
    )
    pieces = []
    for coordinate, dimension, factor in zip(coordinates, dims, factors):
        powers = torch.arange(0, dimension, 2, dtype=torch.float32) / dimension
        pieces.append(coordinate[:, None] / ((10000.0 * factor) ** powers[None, :]))
    frequencies = torch.cat(pieces * 2, dim=-1)
    return frequencies.cos(), frequencies.sin()


def _validate_inputs(config: AnimaBlockConfig, inputs: BlockInputs) -> None:
    expected = {
        "hidden_states": (1, inputs.hidden_states.shape[1], config.hidden_size),
        "encoder_hidden_states": (1, inputs.encoder_hidden_states.shape[1], config.context_dim),
        "embedded_timestep": (1, config.hidden_size),
        "temb": (1, 3 * config.hidden_size),
    }
    for name, shape in expected.items():
        tensor = getattr(inputs, name)
        if tuple(tensor.shape) != shape:
            raise UnsupportedTensor(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    sequence = inputs.hidden_states.shape[1]
    for name, tensor in zip(("cos", "sin"), inputs.image_rotary_emb):
        if tuple(tensor.shape) != (sequence, config.head_dim):
            raise UnsupportedTensor(
                f"RoPE {name} has shape {tuple(tensor.shape)}, "
                f"expected {(sequence, config.head_dim)}"
            )
    if inputs.attention_mask is not None:
        expected_mask = (1, 1, 1, inputs.encoder_hidden_states.shape[1])
        if tuple(inputs.attention_mask.shape) != expected_mask:
            raise UnsupportedTensor(
                f"attention_mask has shape {tuple(inputs.attention_mask.shape)}, "
                f"expected {expected_mask}"
            )


def _cpu_runner(_: str, inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    shape = inputs.shape
    prepared = prepare_linear(inputs.reshape(-1, shape[-1]), weight)
    return cpu_linear(prepared).reshape(*shape[:-1], weight.shape[0])


class _BlockExecution:
    def __init__(
        self,
        config: AnimaBlockConfig,
        weights: AnimaBlockWeights,
        runner: LinearRunner,
        runner_device: str,
        batched_runner: Optional[BatchedRunner] = None,
        qkv_runner: Optional[QKVRunner] = None,
        linear_pair_runner: Optional[LinearPairRunner] = None,
        attention_runner: Optional[AttentionRunner] = None,
        adaln_runner: Optional[AdaLNRunner] = None,
    ):
        self.config = config
        self.weights = weights
        self.runner = runner
        self.runner_device = runner_device
        self.batched_runner = batched_runner
        self.qkv_runner = qkv_runner
        self.linear_pair_runner = linear_pair_runner
        self.attention_runner = attention_runner
        self.adaln_runner = adaln_runner
        self.metrics: list[StageMetric] = []

    def host(self, name: str, operation: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        result = operation()
        self.metrics.append(
            StageMetric(name, "host", (time.perf_counter() - started) * 1000, 0, 0, 0)
        )
        return result

    def linear(
        self,
        name: str,
        inputs: torch.Tensor,
        weight_name: Union[str, "_AttentionWeight"],
    ) -> torch.Tensor:
        weight = (
            weight_name.tensor
            if isinstance(weight_name, _AttentionWeight)
            else self.weights[weight_name]
        )
        rows = inputs.numel() // inputs.shape[-1]
        started = time.perf_counter()
        try:
            result = self.runner(
                name,
                inputs,
                weight,
                None if isinstance(weight_name, _AttentionWeight) else weight_name,
            )
        except PrototypeError as error:
            raise type(error)(f"{name}: {error}") from error
        elapsed = (time.perf_counter() - started) * 1000
        flops = 2 * rows * weight.shape[0] * weight.shape[1]
        transfer = (inputs.numel() + weight.numel() + result.numel()) * 2
        self.metrics.append(
            StageMetric(
                name,
                self.runner_device,
                elapsed,
                getattr(self.runner, "last_dispatches", 1),
                flops,
                transfer,
                getattr(self.runner, "last_h2d_bytes", 0),
                getattr(self.runner, "last_d2h_bytes", 0),
                getattr(self.runner, "last_allocation_count", 0),
                getattr(self.runner, "last_resident_hits", 0),
                getattr(self.runner, "last_host_copy_ms", 0.0),
                getattr(self.runner, "last_h2d_sync_ms", 0.0),
                getattr(self.runner, "last_kernel_sync_ms", 0.0),
                getattr(self.runner, "last_d2h_sync_ms", 0.0),
                getattr(self.runner, "last_weight_population_ms", 0.0),
                getattr(self.runner, "last_weight_population_bytes", 0),
            )
        )
        return result

    def qkv(
        self,
        prefix: str,
        hidden: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        names = (
            prefix + ".to_q.weight",
            prefix + ".to_k.weight",
            prefix + ".to_v.weight",
        )
        if self.qkv_runner is None:
            return (
                self.linear(prefix + ".q", hidden, names[0]),
                self.linear(prefix + ".k", context, names[1]),
                self.linear(prefix + ".v", context, names[2]),
            )
        weights = tuple(self.weights[name] for name in names)
        started = time.perf_counter()
        try:
            profile = self.qkv_runner(
                prefix, hidden, context, names, weights
            )
        except PrototypeError as error:
            raise type(error)(f"{prefix}.qkv_chain: {error}") from error
        elapsed = (time.perf_counter() - started) * 1000
        rows = (
            hidden.numel() // hidden.shape[-1],
            context.numel() // context.shape[-1],
            context.numel() // context.shape[-1],
        )
        flops = sum(
            2 * row_count * weight.shape[0] * weight.shape[1]
            for row_count, weight in zip(rows, weights)
        )
        transfer = sum(
            weight.numel() * 2 for weight in weights
        )
        transfer += hidden.numel() * 2
        if hidden is not context:
            transfer += context.numel() * 2
        transfer += sum(output.numel() * 2 for output in profile["outputs"])
        self.metrics.append(
            StageMetric(
                prefix + ".qkv_chain",
                self.runner_device,
                elapsed,
                profile["dispatches"],
                flops,
                transfer,
                profile["h2d_bytes"],
                profile["d2h_bytes"],
                profile["allocation_count"],
                profile["resident_hits"],
                weight_population_bytes=profile["weight_population_bytes"],
            )
        )
        return profile["outputs"]

    def adaln(
        self,
        prefix: str,
        hidden: torch.Tensor,
        embedded: torch.Tensor,
        temb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        activated = self.host(prefix + ".silu", lambda: F.silu(embedded))
        pair_names = (prefix + ".linear_1.weight", prefix + ".linear_2.weight")
        if self.adaln_runner is not None:
            # Single-row AdaLN GEMVs are weight-bandwidth bound; host BF16 avoids
            # two NPU dispatches whose fixed cost dominates their arithmetic.
            modulation = self.host(
                prefix + ".adaln_linear_pair",
                lambda: self.adaln_runner(activated, pair_names),
            )
        elif self.linear_pair_runner is not None:
            weights = (self.weights[pair_names[0]], self.weights[pair_names[1]])
            started = time.perf_counter()
            try:
                profile = self.linear_pair_runner(
                    prefix, activated, pair_names, weights
                )
            except UnsupportedTensor:
                profile = None
            if profile is not None:
                elapsed = (time.perf_counter() - started) * 1000
                rows = activated.numel() // activated.shape[-1]
                flops = (
                    2 * rows * weights[0].shape[0] * weights[0].shape[1]
                    + 2 * rows * weights[1].shape[0] * weights[1].shape[1]
                )
                transfer = (
                    activated.numel()
                    + weights[0].numel()
                    + weights[1].numel()
                    + profile["output"].numel()
                ) * 2
                self.metrics.append(
                    StageMetric(
                        prefix + ".linear_pair",
                        self.runner_device,
                        elapsed,
                        profile["dispatches"],
                        flops,
                        transfer,
                        profile["h2d_bytes"],
                        profile["d2h_bytes"],
                        profile["allocation_count"],
                        profile["resident_hits"],
                        weight_population_bytes=profile[
                            "weight_population_bytes"
                        ],
                        activation_pool_allocations=profile[
                            "activation_pool_allocations"
                        ],
                        activation_pool_hits=profile["activation_pool_hits"],
                        external_bound_edges=profile["external_bound_edges"],
                        avoided_h2d_bytes=profile["avoided_h2d_bytes"],
                        avoided_d2h_bytes=profile["avoided_d2h_bytes"],
                    )
                )
                modulation = profile["output"]
            else:
                modulation = self.linear(
                    prefix + ".linear_1", activated, pair_names[0]
                )
                modulation = self.linear(
                    prefix + ".linear_2", modulation, pair_names[1]
                )
        else:
            modulation = self.linear(prefix + ".linear_1", activated, pair_names[0])
            modulation = self.linear(prefix + ".linear_2", modulation, pair_names[1])

        def normalize() -> tuple[torch.Tensor, torch.Tensor]:
            combined = modulation + temb
            shift, scale, gate = combined.chunk(3, dim=-1)
            normalized = F.layer_norm(hidden, (self.config.hidden_size,), eps=1e-6)
            return (
                normalized * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1),
                gate.unsqueeze(1),
            )

        return self.host(prefix + ".layer_norm_modulation", normalize)

    def rms_norm(self, name: str, value: torch.Tensor, weight_name: str) -> torch.Tensor:
        weight = self.weights[weight_name]

        def normalize() -> torch.Tensor:
            variance = value.float().pow(2).mean(-1, keepdim=True)
            normalized = value * torch.rsqrt(variance + 1e-6)
            return normalized.to(torch.bfloat16) * weight

        return self.host(name, normalize)

    def attention(
        self,
        prefix: str,
        hidden: torch.Tensor,
        context: torch.Tensor,
        rotary: Optional[tuple[torch.Tensor, torch.Tensor]],
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cfg = self.config
        if self.attention_runner is not None and mask is not None:
            raise UnsupportedTensor("AIR attention does not support masks; no fallback")
        query, key, value = self.qkv(prefix, hidden, context)
        query, key, value = self.host(
            prefix + ".qkv_layout",
            lambda: tuple(
                tensor.view(1, -1, cfg.num_heads, cfg.head_dim).transpose(1, 2)
                for tensor in (query, key, value)
            ),
        )
        query = self.rms_norm(prefix + ".q_rms_norm", query, prefix + ".norm_q.weight")
        key = self.rms_norm(prefix + ".k_rms_norm", key, prefix + ".norm_k.weight")

        if rotary is not None:
            def apply_rope(value: torch.Tensor) -> torch.Tensor:
                cos, sin = (part[None, None] for part in rotary)
                first, second = value.reshape(*value.shape[:-1], 2, -1).unbind(-2)
                rotated = torch.cat((-second, first), dim=-1)
                return (value.float() * cos + rotated.float() * sin).to(value.dtype)

            query = self.host(prefix + ".q_rope", lambda: apply_rope(query))
            key = self.host(prefix + ".k_rope", lambda: apply_rope(key))

        if self.attention_runner is not None:
            started = time.perf_counter()
            output = self.attention_runner(
                query.squeeze(0), key.squeeze(0), value.squeeze(0),
            )
            elapsed = (time.perf_counter() - started) * 1000
            h2d = (query.numel() + key.numel() + value.numel()) * 2
            d2h = output.numel() * 2
            self.metrics.append(StageMetric(
                prefix + ".air_attention", self.runner_device, elapsed,
                len(_tile_ranges(query.shape[2])),
                4 * cfg.num_heads * query.shape[2] * key.shape[2] * cfg.head_dim,
                h2d + d2h, h2d, d2h,
            ))
            attended = self.host(
                prefix + ".av_layout",
                lambda: output.transpose(0, 1).reshape(
                    1, hidden.shape[1], cfg.hidden_size,
                ),
            )
            return self.linear(prefix + ".out", attended, prefix + ".to_out.0.weight")

        scale = cfg.head_dim**-0.5
        tokens = query.shape[2]
        extent = _tile_extent(tokens)
        # Padded query rows only produce extra output rows, which are dropped.
        pieces = [
            self._attend(
                prefix, _pad_to(query[:, :, start:end], extent, dim=2),
                key, value, mask, scale,
            )[:, : end - start]
            for start, end in _tile_ranges(tokens)
        ]
        attended = (
            pieces[0]
            if len(pieces) == 1
            else self.host(
                prefix + ".query_tile_concat", lambda: torch.cat(pieces, dim=1)
            )
        )
        return self.linear(prefix + ".out", attended, prefix + ".to_out.0.weight")

    def _attend(
        self,
        prefix: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor],
        scale: float,
    ) -> torch.Tensor:
        cfg = self.config
        rows = query.shape[2]
        if self.batched_runner is None:
            score_heads = []
            for head in range(cfg.num_heads):
                scores = self.linear(
                    f"{prefix}.qk.head{head}",
                    query[:, head],
                    _AttentionWeight(key[:, head].squeeze(0)),
                )
                score_heads.append(scores)
            scores = self.host(
                prefix + ".qk_scale_stack",
                lambda: torch.stack(score_heads, dim=1) * scale,
            )
        else:
            scores = self.batched(
                prefix + ".qk_batched",
                query.squeeze(0),
                key.squeeze(0).transpose(1, 2),
            ).unsqueeze(0)
            scores = self.host(prefix + ".qk_scale", lambda: scores * scale)
        if mask is not None:
            scores = self.host(
                prefix + ".mask",
                lambda: scores.masked_fill(~mask, float("-inf")),
            )
        probabilities = self.host(
            prefix + ".softmax",
            lambda: torch.softmax(scores.float(), dim=-1).to(torch.bfloat16),
        )
        if self.batched_runner is None:
            output_heads = []
            for head in range(cfg.num_heads):
                output_heads.append(
                    self.linear(
                        f"{prefix}.av.head{head}",
                        probabilities[:, head],
                        _AttentionWeight(value[:, head].transpose(1, 2).squeeze(0)),
                    )
                )
            return self.host(
                prefix + ".av_layout",
                lambda: torch.stack(output_heads, dim=1)
                .transpose(1, 2)
                .reshape(1, rows, cfg.hidden_size),
            )
        output = self.batched(
            prefix + ".av_batched",
            probabilities.squeeze(0),
            value.squeeze(0),
        )
        return self.host(
            prefix + ".av_layout",
            lambda: output.transpose(0, 1).reshape(1, rows, cfg.hidden_size),
        )

    def batched(
        self,
        name: str,
        inputs: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        started = time.perf_counter()
        try:
            result = self.batched_runner(name, inputs, weights)
        except PrototypeError as error:
            raise type(error)(f"{name}: {error}") from error
        elapsed = (time.perf_counter() - started) * 1000
        heads, rows, inner = inputs.shape
        columns = weights.shape[-1]
        self.metrics.append(
            StageMetric(
                name,
                self.runner_device,
                elapsed,
                getattr(self.batched_runner, "last_dispatches", 1),
                2 * heads * rows * inner * columns,
                (inputs.numel() + weights.numel() + result.numel()) * 2,
                getattr(self.batched_runner, "last_h2d_bytes", 0),
                getattr(self.batched_runner, "last_d2h_bytes", 0),
                getattr(self.batched_runner, "last_allocation_count", 0),
                getattr(self.batched_runner, "last_resident_hits", 0),
                getattr(self.batched_runner, "last_host_copy_ms", 0.0),
                getattr(self.batched_runner, "last_h2d_sync_ms", 0.0),
                getattr(self.batched_runner, "last_kernel_sync_ms", 0.0),
                getattr(self.batched_runner, "last_d2h_sync_ms", 0.0),
                getattr(self.batched_runner, "last_weight_population_ms", 0.0),
                getattr(self.batched_runner, "last_weight_population_bytes", 0),
            )
        )
        return result

    def run(self, inputs: BlockInputs) -> BlockResult:
        hidden = inputs.hidden_states
        checkpoints = []
        normalized, gate = self.adaln(
            "norm1", hidden, inputs.embedded_timestep, inputs.temb
        )
        attended = self.attention(
            "attn1", normalized, normalized, inputs.image_rotary_emb, None
        )
        hidden = self.host("attn1.gated_residual", lambda: hidden + gate * attended)
        checkpoints.append(("self_attention", hidden))

        normalized, gate = self.adaln(
            "norm2", hidden, inputs.embedded_timestep, inputs.temb
        )
        attended = self.attention(
            "attn2",
            normalized,
            inputs.encoder_hidden_states,
            None,
            inputs.attention_mask,
        )
        hidden = self.host("attn2.gated_residual", lambda: hidden + gate * attended)
        checkpoints.append(("cross_attention", hidden))

        normalized, gate = self.adaln(
            "norm3", hidden, inputs.embedded_timestep, inputs.temb
        )
        feed_forward = self.linear(
            "ff.proj_in", normalized, "ff.net.0.proj.weight"
        )
        feed_forward = self.host(
            "ff.gelu",
            lambda: F.gelu(feed_forward, approximate="none"),
        )
        feed_forward = self.linear(
            "ff.proj_out", feed_forward, "ff.net.2.weight"
        )
        hidden = self.host("ff.gated_residual", lambda: hidden + gate * feed_forward)
        checkpoints.append(("feed_forward", hidden))
        return BlockResult(
            hidden,
            tuple(self.metrics),
            checkpoints=tuple(checkpoints),
        )


class _AttentionWeight:
    """Marker carrying a dynamic attention matrix through the Linear runner API."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


def run_cpu_block(
    config: AnimaBlockConfig,
    weights: AnimaBlockWeights,
    inputs: BlockInputs,
) -> BlockResult:
    _validate_inputs(config, inputs)

    def runner(
        name: str,
        value: torch.Tensor,
        weight,
        weight_name: Optional[str],
    ) -> torch.Tensor:
        return _cpu_runner(name, value, weight)

    return _BlockExecution(config, weights, runner, "host").run(inputs)


def run_xdna_block(
    config: AnimaBlockConfig,
    weights: AnimaBlockWeights,
    inputs: BlockInputs,
    session=None,
    resident_key: Optional[str] = None,
    batched_attention: bool = True,
    packed_cache=None,
    block_index: Optional[int] = None,
    qkv_chaining: bool = True,
    activation_chaining: bool = True,
    attention_runner: Optional[AttentionRunner] = None,
    host_adaln: bool = False,
) -> BlockResult:
    _validate_inputs(config, inputs)
    from .xdna import XDNASession

    caches: set[str] = set()
    session_scope = XDNASession() if session is None else nullcontext(session)
    with session_scope as active_session:
        def runner(
            name: str,
            value: torch.Tensor,
            weight: torch.Tensor,
            weight_name: Optional[str],
        ) -> torch.Tensor:
            shape = value.shape
            flattened = value.reshape(-1, shape[-1])
            outputs = []
            profiles = []
            extent = _tile_extent(flattened.shape[0])
            for row_start, row_end in _row_tiles(flattened.shape[0]):
                rows = _pad_to(flattened[row_start:row_end], extent)
                partials = []
                for start in range(0, shape[-1], 2048):
                    end = min(start + 2048, shape[-1])
                    operation_key = f"{resident_key}:{name}:k{start}"
                    if (
                        resident_key is not None
                        and hasattr(active_session, "has_resident")
                        and active_session.has_resident(operation_key)
                    ):
                        dispatched = active_session.dispatch_resident_input(
                            rows[:, start:end],
                            operation_key,
                        )
                    else:
                        if (
                            packed_cache is not None
                            and block_index is not None
                            and weight_name is not None
                        ):
                            prepared = packed_cache.prepared(
                                block_index,
                                weight_name,
                                start,
                                rows[:, start:end],
                                weight.shape[0],
                            )
                        else:
                            prepared = prepare_linear(
                                rows[:, start:end],
                                weight[:, start:end],
                            )
                        if resident_key is not None and hasattr(
                            active_session, "dispatch_resident"
                        ):
                            dispatched = active_session.dispatch_resident(
                                prepared,
                                operation_key,
                            )
                        else:
                            dispatched = active_session.dispatch(prepared)
                    partials.append(
                        dispatched.output_fp32.clone()
                        if shape[-1] > 2048
                        else dispatched.output_fp32
                    )
                    profiles.append(dispatched)
                    if dispatched.artifact_cache:
                        caches.add(dispatched.artifact_cache)
                # Materialize before the next tile reuses resident output buffers.
                outputs.append(
                    torch.stack(partials).sum(dim=0)[: row_end - row_start].to(torch.bfloat16)
                )
            runner.last_dispatches = len(profiles)
            for field in (
                "h2d_bytes",
                "d2h_bytes",
                "allocation_count",
                "host_copy_ms",
                "h2d_sync_ms",
                "kernel_sync_ms",
                "d2h_sync_ms",
                "weight_population_ms",
                "weight_population_bytes",
            ):
                setattr(runner, "last_" + field, sum(getattr(p, field) for p in profiles))
            runner.last_resident_hits = sum(p.resident_hit for p in profiles)
            output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
            return output.reshape(*shape[:-1], weight.shape[0])

        def dispatch_batched_tile(
            name: str,
            value: torch.Tensor,
            weight: torch.Tensor,
        ):
            if hasattr(active_session, "dispatch_head_chain"):
                return active_session.dispatch_head_chain(
                    value,
                    weight,
                    f"{resident_key or 'block'}:{name}",
                )
            if resident_key is not None and hasattr(
                active_session, "dispatch_batched_resident"
            ):
                return active_session.dispatch_batched_resident(
                    value,
                    weight,
                    f"{resident_key}:{name}",
                )
            return active_session.dispatch_batched(value, weight)

        def batched_runner(
            _: str,
            value: torch.Tensor,
            weight: torch.Tensor,
        ) -> torch.Tensor:
            heads, rows, inner = value.shape
            columns = weight.shape[-1]
            row_extent, column_extent, inner_extent = (
                _tile_extent(size) for size in (rows, columns, inner)
            )
            tiles = [
                (row_tile, column_tile, inner_tile)
                for row_tile in _tile_ranges(rows)
                for column_tile in _tile_ranges(columns)
                for inner_tile in _tile_ranges(inner)
            ]
            profiles = []
            output = None
            if len(tiles) > 1:
                output = torch.empty(heads, rows, columns, dtype=torch.bfloat16)
            accumulated = None
            for (row_start, row_end), (column_start, column_end), (
                inner_start,
                inner_end,
            ) in tiles:
                tile_name = (
                    _
                    if len(tiles) == 1
                    else f"{_}:r{row_start}:c{column_start}:k{inner_start}"
                )
                # Tails are zero-padded to the full tile: padded inner terms add
                # exact zeros and padded rows/columns are sliced off below.
                dispatched = dispatch_batched_tile(
                    tile_name,
                    _pad_to(
                        _pad_to(value[:, row_start:row_end, inner_start:inner_end], row_extent, 1),
                        inner_extent, 2,
                    ),
                    _pad_to(
                        _pad_to(weight[:, inner_start:inner_end, column_start:column_end], inner_extent, 1),
                        column_extent, 2,
                    ),
                )
                profiles.append(dispatched)
                if dispatched.artifact_cache:
                    caches.add(dispatched.artifact_cache)
                if output is None:
                    continue
                tile = (
                    slice(None),
                    slice(row_start, row_end),
                    slice(column_start, column_end),
                )
                real = (
                    slice(None),
                    slice(0, row_end - row_start),
                    slice(0, column_end - column_start),
                )
                if inner_start == 0 and inner_end == inner:
                    output[tile] = dispatched.output_bf16[real]
                    continue
                # Inner tiles accumulate in FP32; outputs may alias reused buffers.
                if inner_start == 0:
                    accumulated = dispatched.output_fp32[real].clone()
                else:
                    accumulated += dispatched.output_fp32[real]
                if inner_end == inner:
                    output[tile] = accumulated.to(torch.bfloat16)
            batched_runner.last_dispatches = len(profiles)
            for field in (
                "h2d_bytes",
                "d2h_bytes",
                "allocation_count",
                "host_copy_ms",
                "h2d_sync_ms",
                "kernel_sync_ms",
                "d2h_sync_ms",
                "weight_population_ms",
                "weight_population_bytes",
            ):
                setattr(
                    batched_runner,
                    "last_" + field,
                    sum(getattr(p, field) for p in profiles),
                )
            batched_runner.last_resident_hits = sum(
                int(p.resident_hit) for p in profiles
            )
            return profiles[0].output_bf16 if output is None else output

        def qkv_runner(
            prefix: str,
            hidden: torch.Tensor,
            context: torch.Tensor,
            weight_names: tuple[str, str, str],
            projection_weights: tuple[torch.Tensor, ...],
        ) -> dict[str, Any]:
            if resident_key is None or not hasattr(
                active_session, "dispatch_qkv_chain"
            ):
                raise UnsupportedTensor(
                    "resident Q/K/V chaining requires a fingerprint-scoped XDNA session"
                )
            shared_input = hidden is context
            flat_hidden = hidden.reshape(-1, hidden.shape[-1])
            flat_context = context.reshape(-1, context.shape[-1])
            chain_key = (
                f"{packed_cache.manifest['cache_key'] if packed_cache is not None else resident_key}:"
                f"{resident_key}:{prefix}:qkv"
            )
            results = []
            extent = _tile_extent(flat_hidden.shape[0])
            for start, end in _row_tiles(flat_hidden.shape[0]):
                tile = _pad_to(flat_hidden[start:end], extent)
                sources = (
                    (tile, tile, tile)
                    if shared_input
                    else (tile, flat_context, flat_context)
                )
                prepared = []
                for flattened, weight, weight_name in zip(
                    sources, projection_weights, weight_names
                ):
                    if flattened.shape[1] > 2048:
                        raise UnsupportedTensor(
                            "resident Q/K/V chaining supports input widths up to 2048"
                        )
                    if (
                        packed_cache is not None
                        and block_index is not None
                    ):
                        item = packed_cache.prepared(
                            block_index,
                            weight_name,
                            0,
                            flattened,
                            weight.shape[0],
                        )
                    else:
                        item = prepare_linear(flattened, weight)
                    prepared.append(item)
                results.append(
                    active_session.dispatch_qkv_chain(
                        tuple(prepared),
                        chain_key,
                        shared_input=shared_input,
                    )
                )
            if len(results) == 1:
                return results[0]
            merged = {
                field: sum(result[field] for result in results)
                for field in results[0]
                if field != "outputs"
            }
            tiles = _row_tiles(flat_hidden.shape[0])
            # Padded tail rows are dropped; for cross-attention only Q is row-tiled.
            tiled = tuple(
                torch.cat([
                    result["outputs"][index][: end - start]
                    for result, (start, end) in zip(results, tiles)
                ])
                for index in range(3 if shared_input else 1)
            )
            # Cross-attention K/V depend only on the context, so every tile
            # recomputes the same values; keep the first tile's copy.
            merged["outputs"] = (
                tiled
                if shared_input
                else (tiled[0], *results[0]["outputs"][1:])
            )
            return merged

        def linear_pair_runner(
            prefix: str,
            value: torch.Tensor,
            weight_names: tuple[str, str],
            pair_weights: tuple[torch.Tensor, torch.Tensor],
        ) -> dict[str, Any]:
            if resident_key is None or not hasattr(
                active_session, "dispatch_linear_pair_chain"
            ):
                raise UnsupportedTensor(
                    "resident linear-pair chaining requires a fingerprint-scoped "
                    "XDNA session"
                )
            flattened = value.reshape(-1, value.shape[-1])
            if flattened.shape[1] > 2048 or pair_weights[0].shape[0] > 2048:
                raise UnsupportedTensor(
                    "resident linear-pair chaining supports widths up to 2048"
                )
            prepared = []
            pair_inputs = (
                flattened,
                torch.empty(
                    flattened.shape[0],
                    pair_weights[0].shape[0],
                    dtype=torch.bfloat16,
                ),
            )
            for item_input, weight, weight_name in zip(
                pair_inputs, pair_weights, weight_names
            ):
                if packed_cache is not None and block_index is not None:
                    item = packed_cache.prepared(
                        block_index,
                        weight_name,
                        0,
                        item_input,
                        weight.shape[0],
                    )
                else:
                    item = prepare_linear(item_input, weight)
                prepared.append(item)
            profile = active_session.dispatch_linear_pair_chain(
                prepared[0],
                prepared[1],
                f"{packed_cache.manifest['cache_key'] if packed_cache is not None else resident_key}:"
                f"{resident_key}:{prefix}:linear_pair",
            )
            profile["output"] = profile["output"].reshape(
                *value.shape[:-1], pair_weights[1].shape[0]
            )
            return profile

        def adaln_runner(
            value: torch.Tensor,
            weight_names: tuple[str, str],
        ) -> torch.Tensor:
            value = value.to(torch.bfloat16)
            for weight_name in weight_names:
                if packed_cache is not None and block_index is not None:
                    weight = packed_cache.host_linear(block_index, weight_name)
                else:
                    weight = weights[weight_name]
                    if weight.is_meta:
                        raise UnsupportedTensor(
                            f"host AdaLN requires materialized weight {weight_name}"
                        )
                value = F.linear(value, weight.to(torch.bfloat16))
            return value

        result = _BlockExecution(
            config,
            weights,
            runner,
            "xdna2",
            batched_runner if batched_attention else None,
            qkv_runner
            if resident_key is not None and qkv_chaining
            else None,
            linear_pair_runner=linear_pair_runner
            if resident_key is not None and activation_chaining
            else None,
            attention_runner=attention_runner,
            adaln_runner=adaln_runner if host_adaln else None,
        ).run(inputs)
    return BlockResult(
        result.output,
        result.metrics,
        tuple(sorted(caches)),
        result.checkpoints,
    )


def compare_block_outputs(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[float, float]:
    difference = (actual.float() - expected.float()).abs()
    max_error = difference.max().item()
    mean_error = difference.mean().item()
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as error:
        raise NumericalMismatch(
            f"NPU block output differs from the CPU oracle "
            f"(max_abs_error={max_error:.6g}, mean_abs_error={mean_error:.6g}, "
            f"rtol={rtol}, atol={atol}): {error}"
        ) from error
    return max_error, mean_error
