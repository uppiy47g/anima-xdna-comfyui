"""Resident multi-block Anima execution for future ComfyUI integration."""

import atexit
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from typing import Callable, Optional, Union

import torch

from .block import BlockInputs, BlockResult, StageMetric, run_cpu_block, run_xdna_block
from .block_checkpoint import (
    AnimaBlockConfig,
    AnimaBlockWeights,
    LINEAR_SHAPES,
    load_checkpoint_config,
    load_block_weights,
)
from .errors import NumericalMismatch, UnsupportedTensor
from .xdna import ResidentXDNASession
from .weight_cache import CacheStatus, PackedWeightCache
from .int8_weights import Int8WeightCache, open_int8_weights


@dataclass(frozen=True)
class ResidentBlockMetrics:
    """Intermediate hidden states never leave the two device buffers."""

    metrics: tuple[StageMetric, ...]

    @property
    def dispatch_count(self) -> int:
        return sum(metric.dispatches for metric in self.metrics)


@dataclass(frozen=True)
class ChainBlockProfile:
    index: int
    wall_ms: float
    result: Union[BlockResult, ResidentBlockMetrics]


@dataclass(frozen=True)
class ChainResult:
    output: torch.Tensor
    blocks: tuple[ChainBlockProfile, ...]

    @property
    def wall_ms(self) -> float:
        return sum(block.wall_ms for block in self.blocks)

    @property
    def dispatch_count(self) -> int:
        return sum(block.result.dispatch_count for block in self.blocks)


@dataclass(frozen=True)
class BlockError:
    index: int
    max_abs_error: float
    mean_abs_error: float
    rms_error: float
    reference_rms: float
    normalized_rms_error: float


@dataclass(frozen=True)
class ChainValidation:
    cpu: ChainResult
    xdna: ChainResult
    errors: tuple[BlockError, ...]


# Installed only by the explicit full-chain INT8/AIR profile.
run_resident_chain: Optional[Callable[..., ChainResult]] = None
# Installed only with ANIMA_XDNA_AIR_DENOISE_DIR: the whole sampler loop on the NPU.
run_resident_denoise: Optional[Callable] = None
denoise_sinusoid = "npu"


class AnimaXDNAChainRuntime:
    """Load one checkpoint/config and execute block ranges with resident XRT BOs."""

    def __init__(
        self,
        checkpoint: Path,
        config: Optional[Path] = None,
        cache_host_weights: bool = True,
        weight_cache: bool = True,
        cache_dir: Optional[Path] = None,
        rebuild_cache: bool = False,
        qkv_chaining: bool = True,
        activation_chaining: bool = True,
        effective_tensor_provider: Optional[
            Callable[[str], torch.Tensor]
        ] = None,
    ):
        self.checkpoint = Path(checkpoint)
        self.config: AnimaBlockConfig = load_checkpoint_config(
            self.checkpoint, config
        )
        self.cache_host_weights = cache_host_weights
        self.weight_cache_enabled = weight_cache
        self.cache_dir = cache_dir
        self.rebuild_cache = rebuild_cache
        self.qkv_chaining = qkv_chaining
        self.activation_chaining = activation_chaining
        self.effective_tensor_provider = effective_tensor_provider
        self._weights: dict[int, AnimaBlockWeights] = {}
        self._session: Optional[ResidentXDNASession] = None
        self._packed_cache: Optional[Union[PackedWeightCache, Int8WeightCache]] = None
        self.cache_status: Optional[CacheStatus] = None
        self._fixture_captured = False
        self._resident_blocks = None
        air_directory = os.environ.get("ANIMA_XDNA_AIR_ATTENTION_DIR", "").strip()
        backend = os.environ.get("ANIMA_XDNA_ATTENTION_BACKEND", "baseline")
        if backend not in ("air", "baseline"):
            raise UnsupportedTensor(f"unknown attention backend: {backend!r}")
        if backend == "air" and not air_directory:
            raise UnsupportedTensor("AIR attention requires ANIMA_XDNA_AIR_ATTENTION_DIR")
        self.attention_backend = "air_experimental" if backend == "air" else "baseline"
        adaln_device = os.environ.get("ANIMA_XDNA_ADALN_DEVICE", "host").strip() or "host"
        if adaln_device not in ("host", "xdna"):
            raise UnsupportedTensor(f"unknown AdaLN device: {adaln_device!r}")
        self.adaln_device = adaln_device
        self._air_attention = None
        if backend == "air":
            from .air_attention import AIRAttentionBackend

            self._air_attention = AIRAttentionBackend(air_directory)

    def __enter__(self):
        if self._session is not None:
            raise RuntimeError("AnimaXDNAChainRuntime is already open")
        self._session = ResidentXDNASession()
        self._session.__enter__()
        return self

    @property
    def is_open(self) -> bool:
        return self._session is not None

    def prepare_weight_cache(self, *, int8_weights: bool = False) -> Optional[CacheStatus]:
        self._ensure_packed_cache(0, 28, int8_weights=int8_weights)
        return self.cache_status

    @property
    def source_identity(self) -> Optional[dict]:
        if self._packed_cache is None or self._packed_cache.manifest is None:
            return None
        return self._packed_cache.manifest["descriptor"]["source_identity"]

    @property
    def execution_identity(self) -> Optional[dict]:
        if self._packed_cache is None:
            return None
        return self._packed_cache.execution_identity

    @property
    def base_execution_identity(self) -> Optional[dict]:
        if self._packed_cache is None or self._packed_cache.manifest is None:
            return None
        return self._packed_cache.manifest["descriptor"].get(
            "base_execution_identity",
            self._packed_cache.execution_identity,
        )

    def close_session(self):
        """Release XRT resources and the payload mapping; reopening remaps lazily."""
        if self._resident_blocks is not None:
            atexit.unregister(self._resident_blocks.close)
            self._resident_blocks.close()
            self._resident_blocks = None
        if self._air_attention is not None:
            self._air_attention.close()
        if self._session is not None:
            self._session.__exit__(None, None, None)
            self._session = None
        if self._packed_cache is not None:
            self._packed_cache.release_mapping()

    def close(self):
        self.close_session()
        if self._packed_cache is not None:
            self._packed_cache.close()
            self._packed_cache = None
        self._weights.clear()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _ensure_packed_cache(self, start: int, end: int, *, int8_weights: bool = False) -> None:
        if not self.weight_cache_enabled:
            return
        if self._packed_cache is not None:
            return
        cache = PackedWeightCache(
            self.checkpoint,
            self.config,
            0,
            28,
            self.cache_dir,
            effective_tensor_provider=self.effective_tensor_provider,
        )
        if int8_weights and self.effective_tensor_provider is None:
            self._packed_cache, self.cache_status = open_int8_weights(cache, self.rebuild_cache)
        else:
            self.cache_status = cache.open(self.rebuild_cache)
            self._packed_cache = cache
        cache.effective_tensor_provider = None
        self.effective_tensor_provider = None

    def weights(self, index: int, source: bool = False) -> AnimaBlockWeights:
        if not 0 <= index < 28:
            raise UnsupportedTensor(f"block index must be in [0, 27], got {index}")
        if self._packed_cache is not None and not source:
            return self._packed_cache.block_weights(index)
        loaded = self._weights.get(index)
        if loaded is None:
            loaded = load_block_weights(self.checkpoint, self.config, index)
            if self.cache_host_weights:
                self._weights[index] = loaded
        return loaded

    def _retain_resident_metadata(
        self,
        index: int,
        weights: AnimaBlockWeights,
    ) -> None:
        tensors = {}
        for name, tensor in weights.tensors.items():
            if name in LINEAR_SHAPES:
                tensors[name] = torch.empty(
                    tensor.shape,
                    dtype=tensor.dtype,
                    device="meta",
                )
            else:
                tensors[name] = tensor.clone()
        self._weights[index] = AnimaBlockWeights(weights.prefix, tensors)

    @staticmethod
    def _next_inputs(inputs: BlockInputs, hidden: torch.Tensor) -> BlockInputs:
        return BlockInputs(
            hidden,
            inputs.encoder_hidden_states,
            inputs.embedded_timestep,
            inputs.temb,
            inputs.image_rotary_emb,
            inputs.attention_mask,
        )

    def _capture_fixture(self, inputs: BlockInputs) -> None:
        if self._fixture_captured:
            return
        target_value = os.environ.get("ANIMA_XDNA_CHAIN_FIXTURE")
        if not target_value:
            return
        if not target_value.isascii():
            raise UnsupportedTensor(
                "ANIMA_XDNA_CHAIN_FIXTURE must use an ASCII cache path"
            )
        target = Path(target_value)
        if target.exists():
            raise FileExistsError(
                f"refusing to overwrite captured Anima inputs: {target}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hidden_states": inputs.hidden_states.detach().cpu(),
            "encoder_hidden_states": inputs.encoder_hidden_states.detach().cpu(),
            "embedded_timestep": inputs.embedded_timestep.detach().cpu(),
            "temb": inputs.temb.detach().cpu(),
            "cos": inputs.image_rotary_emb[0].detach().cpu(),
            "sin": inputs.image_rotary_emb[1].detach().cpu(),
            "attention_mask": (
                None
                if inputs.attention_mask is None
                else inputs.attention_mask.detach().cpu()
            ),
        }
        fd, temporary_name = tempfile.mkstemp(
            prefix=target.name + ".", suffix=".tmp", dir=target.parent
        )
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        self._fixture_captured = True

    @staticmethod
    def _validate_range(start: int, end: int) -> None:
        if not 0 <= start < end <= 28:
            raise UnsupportedTensor(
                f"block range must satisfy 0 <= start < end <= 28, got [{start}, {end})"
            )

    def run_range(
        self,
        inputs: BlockInputs,
        start: int = 0,
        end: int = 28,
    ) -> ChainResult:
        self._validate_range(start, end)
        if self._session is None:
            raise RuntimeError("AnimaXDNAChainRuntime must be entered before execution")
        if self._air_attention is not None:
            self._air_attention.validate(self.config, inputs)
        self._capture_fixture(inputs)
        if run_resident_chain is not None:
            if (start, end) != (0, 28):
                raise UnsupportedTensor("Resident AIR requires all 28 blocks; no partial range")
            self._ensure_packed_cache(start, end, int8_weights=True)
            return run_resident_chain(self, inputs)
        self._ensure_packed_cache(start, end)
        hidden = inputs.hidden_states
        profiles = []
        for index in range(start, end):
            block_inputs = self._next_inputs(inputs, hidden)
            weights = self.weights(index)
            started = time.perf_counter()
            result = run_xdna_block(
                self.config,
                weights,
                block_inputs,
                session=self._session,
                resident_key=f"block{index}",
                packed_cache=self._packed_cache,
                block_index=index,
                qkv_chaining=self.qkv_chaining,
                activation_chaining=self.activation_chaining,
                attention_runner=self._air_attention,
                host_adaln=self.adaln_device == "host",
            )
            wall_ms = (time.perf_counter() - started) * 1000
            hidden = result.output
            profiles.append(ChainBlockProfile(index, wall_ms, result))
            if self._packed_cache is None:
                self._retain_resident_metadata(index, weights)
        return ChainResult(hidden, tuple(profiles))

    def run_denoise(self, plan, *, runner=None):
        """Run a whole fixed-shape sampler loop on the NPU; see ``air_denoise``."""
        if self._session is None:
            raise RuntimeError("AnimaXDNAChainRuntime must be entered before execution")
        if runner is None:
            runner = run_resident_denoise
        if runner is None:
            raise UnsupportedTensor("NPU denoising requires ANIMA_XDNA_AIR_DENOISE_DIR; no fallback")
        if self._air_attention is None:
            raise UnsupportedTensor("NPU denoising requires the AIR attention backend")
        self._air_attention.validate(self.config, SimpleNamespace(
            hidden_states=torch.empty(1, 1024, 0), encoder_hidden_states=plan.context, attention_mask=None))
        self._ensure_packed_cache(0, 28, int8_weights=True)
        return runner(self, plan)

    def run_cpu_range(
        self,
        inputs: BlockInputs,
        start: int = 0,
        end: int = 28,
    ) -> ChainResult:
        self._validate_range(start, end)
        hidden = inputs.hidden_states
        profiles = []
        for index in range(start, end):
            block_inputs = self._next_inputs(inputs, hidden)
            started = time.perf_counter()
            result = run_cpu_block(
                self.config, self.weights(index, source=True), block_inputs
            )
            wall_ms = (time.perf_counter() - started) * 1000
            hidden = result.output
            profiles.append(ChainBlockProfile(index, wall_ms, result))
        return ChainResult(hidden, tuple(profiles))

    def validate_range(
        self,
        inputs: BlockInputs,
        start: int = 0,
        end: int = 28,
        max_normalized_rms_error: float = 5e-2,
        max_final_normalized_rms_error: Optional[float] = None,
    ) -> ChainValidation:
        if run_resident_chain is not None:
            raise UnsupportedTensor("Resident AIR does not read back intermediate blocks for validation")
        self._validate_range(start, end)
        if self._session is None:
            raise RuntimeError("AnimaXDNAChainRuntime must be entered before execution")
        if self._air_attention is not None:
            self._air_attention.validate(self.config, inputs)
        self._capture_fixture(inputs)
        self._ensure_packed_cache(start, end)
        cpu_hidden = inputs.hidden_states
        xdna_hidden = inputs.hidden_states
        cpu_profiles = []
        xdna_profiles = []
        errors = []
        for index in range(start, end):
            cpu_inputs = self._next_inputs(inputs, cpu_hidden)
            xdna_inputs = self._next_inputs(inputs, xdna_hidden)
            weights = self.weights(index, source=True)
            started = time.perf_counter()
            cpu_result = run_cpu_block(self.config, weights, cpu_inputs)
            cpu_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            xdna_result = run_xdna_block(
                self.config,
                weights,
                xdna_inputs,
                session=self._session,
                resident_key=f"block{index}",
                packed_cache=self._packed_cache,
                block_index=index,
                qkv_chaining=self.qkv_chaining,
                activation_chaining=self.activation_chaining,
                attention_runner=self._air_attention,
                host_adaln=self.adaln_device == "host",
            )
            xdna_ms = (time.perf_counter() - started) * 1000
            cpu_hidden = cpu_result.output
            xdna_hidden = xdna_result.output
            difference = (xdna_hidden.float() - cpu_hidden.float()).abs()
            rms = difference.square().mean().sqrt().item()
            reference_rms = cpu_hidden.float().square().mean().sqrt().item()
            normalized = rms / max(reference_rms, 1e-12)
            errors.append(
                BlockError(
                    index,
                    difference.max().item(),
                    difference.mean().item(),
                    rms,
                    reference_rms,
                    normalized,
                )
            )
            cpu_profiles.append(ChainBlockProfile(index, cpu_ms, cpu_result))
            xdna_profiles.append(ChainBlockProfile(index, xdna_ms, xdna_result))
            if self._packed_cache is None:
                self._retain_resident_metadata(index, weights)
        worst = max(errors, key=lambda item: item.normalized_rms_error)
        if worst.normalized_rms_error > max_normalized_rms_error:
            raise NumericalMismatch(
                f"28-block normalized RMS error exceeded "
                f"{max_normalized_rms_error:.4g} at block {worst.index}: "
                f"{worst.normalized_rms_error:.6g} "
                f"(max_abs={worst.max_abs_error:.6g})"
            )
        final_limit = (
            max_normalized_rms_error
            if max_final_normalized_rms_error is None
            else max_final_normalized_rms_error
        )
        final = errors[-1]
        if final.normalized_rms_error > final_limit:
            raise NumericalMismatch(
                f"final normalized RMS error exceeded {final_limit:.4g} at "
                f"block {final.index}: {final.normalized_rms_error:.6g} "
                f"(max_abs={final.max_abs_error:.6g})"
            )
        return ChainValidation(
            ChainResult(cpu_hidden, tuple(cpu_profiles)),
            ChainResult(xdna_hidden, tuple(xdna_profiles)),
            tuple(errors),
        )
