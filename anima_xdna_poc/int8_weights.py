"""Verified, resolution-independent W8A8 projection weights for the cache-backed loader."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .block_checkpoint import AnimaBlockWeights, LINEAR_SHAPES, NORM_SHAPES
from .checkpoint_schema import validated_variant
from .weight_cache import CacheIntegrityError, _EntryLock, _file_guard


FORMAT = "w8-rne127-f32-kn-l1k64-v1"
PROJECTIONS = tuple(name for name in LINEAR_SHAPES if not name.startswith("norm"))


def quant_rows(tensor):
    value = tensor.float()
    scale = value.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    return torch.round(value / scale).clamp_(-127, 127).to(torch.int8), scale


def projection(cache, block, name):
    if isinstance(cache, Int8WeightCache):
        return cache.read(block, name, name + ".scale")
    packed = cache.tensor(f"{block}:{name}:k0")
    if name == "ff.net.2.weight" and cache.config.mlp_dim > 2048:
        chunks = [packed]
        chunks.extend(cache.tensor(f"{block}:{name}:k{k}") for k in range(2048, cache.config.mlp_dim, 2048))
        packed = torch.cat(chunks)
    q, scale = quant_rows(packed.T)
    return q.T.contiguous(), scale.T.contiguous()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _block_file(index):
    return f"block_{index:02}.safetensors"


def _build(source, entry, identity):
    with tempfile.TemporaryDirectory(dir=entry.parent) as tmp:
        stage = Path(tmp) / "cache"
        stage.mkdir()
        hashes = {}
        for i in source.blocks:
            tensors = {name: source.norm(i, name) for name in NORM_SHAPES}
            for name in LINEAR_SHAPES:
                if name.startswith("norm"):
                    tensors[name] = source.host_linear(i, name)
                else:
                    tensors[name], tensors[name + ".scale"] = projection(source, i, name)
            path = stage / _block_file(i)
            save_file(tensors, str(path))
            hashes[path.name] = _sha256(path)
            del tensors
            source.release_mapping()
        (stage / "manifest.json").write_text(json.dumps({"identity": identity, "blocks": hashes}), encoding="utf-8")
        stage.rename(entry)


class Int8WeightCache:
    def __init__(self, path, source, guards):
        self.path = path
        self._guards = guards
        self.manifest = source.manifest
        self.execution_identity = source.execution_identity
        self.records = {r["id"]: r for r in self.manifest["tensors"]}
        self._weights = {}
        self._host_linears = {}

    def read(self, index, *names):
        # A retained safetensors view can pin the whole copy-on-write file mapping on Windows.
        path = self.path / _block_file(index)
        expected = self._guards[path.name]
        if _file_guard(path) != expected:
            raise CacheIntegrityError(f"INT8 block changed after verification: {path}")
        with safe_open(path, framework="pt", device="cpu") as f:
            tensors = tuple(f.get_tensor(name).clone() for name in names)
        if _file_guard(path) != expected:
            raise CacheIntegrityError(f"INT8 block changed while reading: {path}")
        return tensors

    def block_weights(self, index):
        if index not in self._weights:
            tensors = {}
            for name in LINEAR_SHAPES:
                record = self.records[f"{index}:{name}:k0"]
                tensors[name] = torch.empty(record["source_shape"], dtype=torch.bfloat16, device="meta")
            tensors.update(zip(NORM_SHAPES, self.read(index, *NORM_SHAPES)))
            self._weights[index] = AnimaBlockWeights(f"transformer_blocks.{index}.", tensors)
        return self._weights[index]

    def host_linear(self, index, name):
        key = (index, name)
        if key not in self._host_linears:
            self._host_linears[key], = self.read(index, name)
        return self._host_linears[key]

    def release_mapping(self):
        self._host_linears.clear()
        self._weights.clear()

    close = release_mapping


def open_int8_weights(source, rebuild):
    """Keep the original cache for non-native-Turbo weights and effective LoRA variants."""
    started = time.perf_counter()
    status = source.open(rebuild, map_payload=False)
    execution = source.execution_identity
    if (source.effective_tensor_provider is not None or execution["source_dtypes"] != ["BF16"]
            or validated_variant(execution["block_fingerprint"]) != "Turbo V1.1"):
        return source, status
    entry = status.path / FORMAT
    identity = {"format": FORMAT, "source_key": status.key, "payload_sha256": source.manifest["payload_sha256"]}
    try:
        with _EntryLock(source.root / f"{status.key}.lock"):
            hit = entry.exists()
            pack_ms = 0.0
            if not hit:
                pack_start = time.perf_counter()
                _build(source, entry, identity)
                pack_ms = (time.perf_counter() - pack_start) * 1000
            verify_start = time.perf_counter()
            manifest = source._read_manifest(entry)
            names = {_block_file(i) for i in source.blocks}
            if manifest.get("identity") != identity or set(manifest.get("blocks", {})) != names:
                raise CacheIntegrityError(f"INT8 weight cache identity or block list mismatch: {entry}")
            guards = {}
            for name in sorted(names):
                path = entry / name
                guard = _file_guard(path)
                if _sha256(path) != manifest["blocks"][name] or _file_guard(path) != guard:
                    raise CacheIntegrityError(f"INT8 weight cache checksum mismatch: {path}")
                guards[name] = guard
            verify_ms = (time.perf_counter() - verify_start) * 1000
        cache = Int8WeightCache(entry, source, guards)
    finally:
        source.close()
    reason = "verified INT8 weight cache hit" if hit else "built INT8 weight cache"
    print(f"[Anima XDNA] {reason}: {entry}")
    tensors_per_block = len(LINEAR_SHAPES) + len(NORM_SHAPES) + len(PROJECTIONS)
    return cache, replace(
        status, path=entry, hit=hit, reason=reason, packed_bytes=sum(g["size"] for g in guards.values()),
        tensor_count=len(names) * tensors_per_block, padding_bytes=0,
        timings=replace(status.timings, pack_ms=status.timings.pack_ms + pack_ms,
                        verify_ms=status.timings.verify_ms + verify_ms, total_ms=(time.perf_counter() - started) * 1000),
    )
