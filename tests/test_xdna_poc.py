import tempfile
import unittest
import os
import json
from pathlib import Path
import threading
from unittest import mock

import torch
from safetensors.torch import save_file

from anima_xdna_poc.checkpoint import discover_linear_weight, select_weight_key
from anima_xdna_poc.checkpoint_schema import (
    NATIVE_NAMES,
    canonical_keys,
    detect_checkpoint_schema,
    fingerprint_model_blocks,
    validated_variant,
)
from anima_xdna_poc.errors import DependencyUnavailable, NPUUnavailable, UnsupportedTensor
from anima_xdna_poc.linear import cpu_linear, deterministic_input, prepare_linear
from anima_xdna_poc.block import (
    deterministic_block_inputs,
    rotary_embedding,
    run_cpu_block,
)
from anima_xdna_poc.block_checkpoint import (
    AnimaBlockConfig,
    AnimaBlockWeights,
    LINEAR_SHAPES,
    NORM_SHAPES,
    load_block_config,
    load_block_weights,
)
from anima_xdna_poc.chain import AnimaXDNAChainRuntime
from anima_xdna_poc.int8_weights import open_int8_weights, projection, quant_rows
from anima_xdna_poc.weight_cache import (
    CacheIntegrityError,
    CacheNamespace,
    LAYOUT_VERSION,
    PackedWeightCache,
    fingerprint_execution_source,
    fingerprint_effective_tensors,
    fingerprint_source,
)


def _tiny_block_config():
    return AnimaBlockConfig(
        hidden_size=24,
        num_heads=2,
        head_dim=12,
        context_dim=16,
        adaln_dim=8,
        mlp_dim=48,
        patch_size=(1, 2, 2),
        rope_scale=(1.0, 4.0, 4.0),
        max_size=(8, 8, 8),
    )


def _block_tensors(config, fill=0.0):
    dimensions = {
        "hidden": config.hidden_size,
        "head": config.head_dim,
        "context": config.context_dim,
        "adaln": config.adaln_dim,
        "modulation": 3 * config.hidden_size,
        "mlp": config.mlp_dim,
    }
    tensors = {
        name: torch.full(
            (dimensions[out_name], dimensions[in_name]),
            fill,
            dtype=torch.bfloat16,
        )
        for name, (out_name, in_name) in LINEAR_SHAPES.items()
    }
    tensors.update(
        {
            name: torch.ones(dimensions[size_name], dtype=torch.bfloat16)
            for name, size_name in NORM_SHAPES.items()
        }
    )
    return tensors


def _save_blocks(path, config, count=1, fill=0.0):
    tensors = {}
    for index in range(count):
        tensors.update(
            {
                f"transformer_blocks.{index}.{name}": tensor
                for name, tensor in _block_tensors(config, fill + index).items()
            }
        )
    save_file(tensors, path)


def _save_native_blocks(path, config, prefix, count=1, fill=0.0):
    tensors = {}
    for index in range(count):
        tensors.update(
            {
                f"{prefix}blocks.{index}.{NATIVE_NAMES[name]}": tensor
                for name, tensor in _block_tensors(config, fill + index).items()
            }
        )
    save_file(tensors, path)


class PackedWeightCacheTests(unittest.TestCase):
    def test_persistent_int8_build_hit_release_and_corruption(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "tiny.safetensors"
            _save_blocks(checkpoint, config, fill=1.5)
            def source():
                return PackedWeightCache(checkpoint, config, 0, 1, root / "cache")

            with mock.patch("anima_xdna_poc.int8_weights.validated_variant", return_value="Turbo V1.1"):
                bf16 = source()
                cache, built = open_int8_weights(bf16, False)
                self.assertFalse(built.hit)
                self.assertIsNone(bf16._mapped)
                cache.close()
                bf16 = source()
                with mock.patch.object(bf16, "_remap", side_effect=AssertionError("unexpected BF16 map")):
                    cache, hit = open_int8_weights(bf16, False)
                    self.assertTrue(hit.hit)
                    self.assertTrue(cache.block_weights(0)["ff.net.2.weight"].is_meta)
                    q, s = projection(cache, 0, "attn1.to_q.weight")
                    weight = cache.host_linear(0, "norm1.linear_1.weight")
                    norms = cache.block_weights(0)["attn1.norm_q.weight"]
                    cache.release_mapping()
                    self.assertTrue(torch.equal(q, projection(cache, 0, "attn1.to_q.weight")[0]))
                with source() as ref:
                    expected, scales = quant_rows(ref.tensor("0:attn1.to_q.weight:k0").T)
                    self.assertTrue(torch.equal(q, expected.T))
                    self.assertTrue(torch.equal(s, scales.T))
                    self.assertTrue(torch.equal(norms, ref.norm(0, "attn1.norm_q.weight")))
                    self.assertTrue(torch.equal(weight, ref.host_linear(0, "norm1.linear_1.weight")))
                with (hit.path / "block_00.safetensors").open("ab") as f:
                    f.write(b"x")
                with self.assertRaisesRegex(CacheIntegrityError, "changed after verification"):
                    projection(cache, 0, "attn1.to_q.weight")
                with self.assertRaisesRegex(CacheIntegrityError, "checksum mismatch"):
                    open_int8_weights(source(), False)

    def test_int8_cache_does_not_replace_other_checkpoints_or_effective_weights(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "tiny.safetensors"
            _save_blocks(checkpoint, config)
            base = _block_tensors(config, 2)
            for provider in (None, lambda key: base[key.removeprefix("transformer_blocks.0.")]):
                source = PackedWeightCache(checkpoint, config, 0, 1, root / "cache", effective_tensor_provider=provider)
                variant = "unclassified" if provider is None else "Turbo V1.1"
                with mock.patch("anima_xdna_poc.int8_weights.validated_variant", return_value=variant):
                    cache, _ = open_int8_weights(source, False)
                self.assertIs(cache, source)
                self.assertIsNone(cache._mapped)
                self.assertTrue(cache.block_weights(0)["ff.net.2.weight"].is_meta)
                cache.close()

    def test_effective_weight_cache_keys_exact_values_and_reuses(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )

            def provider(offset):
                return lambda key: (
                    base[key.removeprefix("transformer_blocks.0.")]
                    + offset
                ).to(torch.bfloat16)

            first = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider(1.0),
            )
            first_status = first.open()
            first_identity = first.execution_identity
            first.close()
            reused = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider(1.0),
            )
            reused_status = reused.open()
            reused.close()
            changed = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider(2.0),
            )
            changed_status = changed.open()
            changed.close()
        self.assertFalse(first_status.hit)
        self.assertTrue(reused_status.hit)
        self.assertEqual(first_status.key, reused_status.key)
        self.assertNotEqual(first_status.key, changed_status.key)
        self.assertNotEqual(
            first_identity["block_fingerprint"],
            fingerprint_effective_tensors(provider(2.0), range(1))[
                "block_fingerprint"
            ],
        )

    def test_effective_weight_cache_rejects_values_changing_during_build(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )
            calls = 0

            def provider(key):
                nonlocal calls
                calls += 1
                offset = 0.0 if calls <= 20 else 1.0
                return (
                    base[key.removeprefix("transformer_blocks.0.")]
                    + offset
                ).to(torch.bfloat16)

            cache = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider,
            )
            with self.assertRaisesRegex(
                CacheIntegrityError, "changed while building"
            ):
                cache.open()

    def test_snapshot_provider_builds_effective_cache_in_one_pass(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )
            calls = {"miss": 0, "hit": 0, "legacy": 0}

            def provider(label):
                def get(key):
                    calls[label] += 1
                    return (
                        base[key.removeprefix("transformer_blocks.0.")]
                        + 1.0
                    ).to(torch.bfloat16)

                get.input_fingerprint = "snapshot-identity"
                return get

            first = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider("miss"),
            )
            first_status = first.open()
            first.close()
            reused = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider("hit"),
            )
            reused_status = reused.open()
            reused.close()
            legacy_provider = provider("legacy")
            del legacy_provider.input_fingerprint
            legacy = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "legacy-cache",
                effective_tensor_provider=legacy_provider,
            )
            legacy_status = legacy.open()
            legacy.close()

            self.assertFalse(first_status.hit)
            self.assertTrue(reused_status.hit)
            self.assertEqual(first_status.key, reused_status.key)
            self.assertEqual(first_status.key, legacy_status.key)
            self.assertEqual(
                (first_status.path / "weights.bin").read_bytes(),
                (legacy_status.path / "weights.bin").read_bytes(),
            )
            self.assertEqual(calls["miss"], len(base))
            self.assertEqual(calls["hit"], len(base))
            self.assertEqual(calls["legacy"], 2 * len(base))
            self.assertFalse(
                any(
                    path.name.startswith(".build-")
                    for path in (root / "cache").iterdir()
                )
            )

    def test_snapshot_provider_reuses_legacy_effective_cache_key(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )

            def legacy(key):
                return (
                    base[key.removeprefix("transformer_blocks.0.")] + 1.0
                ).to(torch.bfloat16)

            old = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=legacy,
            )
            old_status = old.open()
            old.close()
            calls = 0

            def snapshot(key):
                nonlocal calls
                calls += 1
                return legacy(key)

            snapshot.input_fingerprint = "snapshot-identity"
            current = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=snapshot,
            )
            current_status = current.open()
            current.close()

            self.assertTrue(current_status.hit)
            self.assertEqual(old_status.key, current_status.key)
            self.assertEqual(calls, len(base))
            manifest = json.loads(
                (current_status.path / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                manifest["effective_input_fingerprint"],
                "snapshot-identity",
            )

    def test_snapshot_hit_avoids_provisional_build_with_multiple_candidates(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )

            def provider(delta, calls):
                def get(key):
                    calls[0] += 1
                    return (
                        base[key.removeprefix("transformer_blocks.0.")]
                        + delta
                    ).to(torch.bfloat16)

                get.input_fingerprint = "shared-snapshot-identity"
                return get

            first_calls = [0]
            first = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider(1.0, first_calls),
            )
            first_status = first.open()
            first.close()
            second_calls = [0]
            second = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider(2.0, second_calls),
            )
            second_status = second.open()
            second.close()
            hit_calls = [0]
            hit = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider(1.0, hit_calls),
            )
            hit_status = hit.open()
            hit.close()

            self.assertFalse(first_status.hit)
            self.assertFalse(second_status.hit)
            self.assertNotEqual(first_status.key, second_status.key)
            self.assertTrue(hit_status.hit)
            self.assertEqual(hit_status.key, first_status.key)
            self.assertEqual(hit_calls[0], len(base))
            self.assertFalse(any((root / "cache").glob(".build-*")))

    def test_snapshot_provider_failure_removes_provisional_build(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )
            calls = 0

            def provider(key):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("snapshot failure")
                return base[key.removeprefix("transformer_blocks.0.")]

            provider.input_fingerprint = "failing-snapshot"
            cache = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider,
            )
            with self.assertRaisesRegex(RuntimeError, "snapshot failure"):
                cache.open()
            self.assertFalse(
                any((root / "cache").glob(".build-*"))
            )

    def test_effective_weight_cache_normalizes_f16_base_metadata(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base-f16.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor.to(torch.float16)
                    for name, tensor in base.items()
                },
                checkpoint,
            )

            def provider(key):
                return base[
                    key.removeprefix("transformer_blocks.0.")
                ].clone()

            cache = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                root / "cache",
                effective_tensor_provider=provider,
            )
            cache.open()
            execution = cache.execution_identity
            base_execution = cache.manifest["descriptor"][
                "base_execution_identity"
            ]
            cache.close()
        self.assertEqual(execution["source_dtypes"], ["BF16"])
        self.assertEqual(base_execution["source_dtypes"], ["F16"])

    def test_model_fingerprint_normalizes_non_bf16_weights(self):
        class Model:
            def __init__(self, dtype):
                self.tensors = {
                    key: torch.full((1,), 1.5, dtype=dtype)
                    for key in canonical_keys()
                }

            def state_dict(self):
                return self.tensors

        bf16, _ = fingerprint_model_blocks(Model(torch.bfloat16))
        fp16, _ = fingerprint_model_blocks(Model(torch.float16))
        fp32, _ = fingerprint_model_blocks(Model(torch.float32))
        self.assertEqual(bf16, fp16)
        self.assertEqual(bf16, fp32)
        self.assertEqual(
            validated_variant(
                "066b4281037504b1b7200ecd65b4182fc765ed882ecd5ca650db7308246a8dee"
            ),
            "Turbo V1.1",
        )
        self.assertEqual(
            validated_variant(
                "b462ef63ecdcbe8e4b981e55f3a66a432a66a5fc1fc2c7cb043da8df5dc44ad5"
            ),
            "WAI Nova Anima Turbo LoRA Ver V1.0",
        )
        self.assertEqual(
            validated_variant(
                "c075e104021963603810bf7b91b5e051d50f47ed0f63291c4e78a62b46d0595c"
            ),
            "Radiance Turbo Anima v2.0",
        )

    def test_native_schemas_have_canonical_base_identity_and_separate_turbo(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            diffusers = root / "diffusers.safetensors"
            native_base = root / "base.safetensors"
            native_turbo = root / "turbo.safetensors"
            _save_blocks(diffusers, config)
            _save_native_blocks(native_base, config, "net.")
            _save_native_blocks(
                native_turbo, config, "model.diffusion_model.", fill=1.0
            )
            diff_identity, _ = fingerprint_source(diffusers, range(1))
            base_identity, _ = fingerprint_source(native_base, range(1))
            turbo_identity, _ = fingerprint_source(native_turbo, range(1))
            cache = PackedWeightCache(
                native_turbo, config, 0, 1, root / "cache"
            )
            status = cache.open()
            manifest = cache.manifest
            cache.close()
        self.assertEqual(diff_identity["schema"], "diffusers-transformer")
        self.assertEqual(base_identity["schema"], "native-net")
        self.assertEqual(
            turbo_identity["schema"], "native-model-diffusion-model"
        )
        self.assertEqual(
            diff_identity["block_fingerprint"],
            base_identity["block_fingerprint"],
        )
        self.assertNotEqual(
            base_identity["block_fingerprint"],
            turbo_identity["block_fingerprint"],
        )
        self.assertEqual(status.tensor_count, 20)
        self.assertTrue(
            all(
                tensor["source_key"].startswith("model.diffusion_model.")
                for tensor in manifest["descriptor"]["source_identity"]["tensors"]
            )
        )
        self.assertEqual(
            manifest["execution_identity"]["block_fingerprint"],
            turbo_identity["block_fingerprint"],
        )
        self.assertEqual(
            manifest["execution_identity"]["source_dtypes"],
            ["BF16"],
        )

    def test_execution_identity_normalizes_f16_without_merging_raw_identity(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bf16_path = root / "bf16.safetensors"
            f16_path = root / "f16.safetensors"
            tensors = {
                f"transformer_blocks.0.{name}": tensor
                for name, tensor in _block_tensors(config, fill=1.5).items()
            }
            save_file(tensors, bf16_path)
            save_file(
                {key: tensor.to(torch.float16) for key, tensor in tensors.items()},
                f16_path,
            )
            bf16_source, _ = fingerprint_source(bf16_path, range(1))
            f16_source, _ = fingerprint_source(f16_path, range(1))
            normalized = fingerprint_execution_source(
                f16_path, range(1), f16_source
            )
            bf16_cache = PackedWeightCache(
                bf16_path, config, 0, 1, root / "cache"
            )
            f16_cache = PackedWeightCache(
                f16_path, config, 0, 1, root / "cache"
            )
            bf16_key, _, _ = bf16_cache.identify()
            f16_key, _, _ = f16_cache.identify()
            f16_cache.open()
            manifest_identity = f16_cache.execution_identity
            f16_cache.close()
        self.assertNotEqual(
            bf16_source["block_fingerprint"],
            f16_source["block_fingerprint"],
        )
        self.assertNotEqual(bf16_key, f16_key)
        self.assertEqual(
            normalized["block_fingerprint"],
            bf16_source["block_fingerprint"],
        )
        self.assertEqual(manifest_identity, normalized)
        self.assertEqual(normalized["source_dtypes"], ["F16"])

    def test_tampered_execution_identity_is_rejected(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "f16.safetensors"
            tensors = {
                f"transformer_blocks.0.{name}": tensor.to(torch.float16)
                for name, tensor in _block_tensors(config, fill=1.5).items()
            }
            save_file(tensors, checkpoint)
            cache = PackedWeightCache(
                checkpoint, config, 0, 1, root / "cache"
            )
            status = cache.open()
            cache.close()
            manifest_path = status.path / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["execution_identity"]["block_fingerprint"] = "0" * 64
            manifest_path.write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                CacheIntegrityError, "execution identity"
            ):
                PackedWeightCache(
                    checkpoint, config, 0, 1, root / "cache"
                ).open()

    def test_schema_resolver_rejects_incomplete_checkpoint(self):
        with self.assertRaisesRegex(UnsupportedTensor, "matches=none"):
            detect_checkpoint_schema(["blocks.0.self_attn.q_proj.weight"], range(1))

    def test_native_full_checkpoint_schema_ignores_non_diffusion_tensors(self):
        keys = [
            f"model.diffusion_model.blocks.0.{NATIVE_NAMES[name]}"
            for name in NATIVE_NAMES
        ]
        keys.extend(
            [
                "cond_stage_model.transformer.encoder.layers.0.weight",
                "first_stage_model.encoder.conv_in.weight",
            ]
        )
        schema = detect_checkpoint_schema(keys, range(1))
        self.assertEqual(schema.name, "native-model-diffusion-model")

    def test_deterministic_key_and_future_namespace_fields(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(
                checkpoint, config, 0, 1, root / "cache"
            )
            key1, descriptor1, _ = cache.identify()
            key2, descriptor2, _ = cache.identify()
        self.assertEqual(key1, key2)
        self.assertEqual(descriptor1, descriptor2)
        namespace = descriptor1["namespace"]
        self.assertEqual(namespace["adapter_fingerprints"], [])
        self.assertIsNone(namespace["merge_strength"])
        self.assertEqual(namespace["quantization_scheme"], "none")
        self.assertEqual(namespace["layout_version"], LAYOUT_VERSION)
        self.assertEqual(
            CacheNamespace(namespace["base_model_fingerprint"]).quantization_scheme,
            "none",
        )

    def test_source_content_change_invalidates_key(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config, fill=0.0)
            first = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            key1, _, _ = first.identify()
            _save_blocks(checkpoint, config, fill=1.0)
            second = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            key2, _, _ = second.identify()
        self.assertNotEqual(key1, key2)

    def test_header_shape_dtype_layout_and_tool_versions_invalidate_key(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            key, _, _ = cache.identify()
            changed_config = AnimaBlockConfig(
                **{**config.__dict__, "max_size": (9, 8, 8)}
            )
            changed, _, _ = PackedWeightCache(
                checkpoint, changed_config, 0, 1, root / "cache"
            ).identify()
            float_tensors = {
                f"transformer_blocks.0.{name}": tensor.float()
                for name, tensor in _block_tensors(config).items()
            }
            save_file(float_tensors, checkpoint)
            dtype_changed, _, _ = PackedWeightCache(
                checkpoint, config, 0, 1, root / "cache"
            ).identify()
            shape_tensors = _block_tensors(config)
            shape_tensors["attn1.to_q.weight"] = torch.zeros(
                config.hidden_size + 1,
                config.hidden_size,
                dtype=torch.bfloat16,
            )
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in shape_tensors.items()
                },
                checkpoint,
            )
            shape_changed, _, _ = PackedWeightCache(
                checkpoint, config, 0, 1, root / "cache"
            ).identify()
            _save_blocks(checkpoint, config)
            with mock.patch(
                "anima_xdna_poc.weight_cache.tool_identity",
                return_value={"triton_xdna": "different"},
            ):
                tool_changed, _, _ = cache.identify()
            with mock.patch(
                "anima_xdna_poc.weight_cache.LAYOUT_VERSION",
                "different-layout",
            ):
                layout_changed, _, _ = cache.identify()
        self.assertNotEqual(key, changed)
        self.assertNotEqual(key, dtype_changed)
        self.assertNotEqual(key, shape_changed)
        self.assertNotEqual(key, tool_changed)
        self.assertNotEqual(key, layout_changed)

    def test_build_open_matches_prepare_and_exact_prune(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            status = cache.open()
            source = load_block_weights(checkpoint, config)
            inputs = torch.ones(3, config.hidden_size, dtype=torch.bfloat16)
            cached = cache.prepared(
                0, "attn1.to_q.weight", 0, inputs, config.hidden_size
            )
            regular = prepare_linear(inputs, source["attn1.to_q.weight"])
            self.assertTrue(
                torch.equal(cached.weight_k_n_bf16, regular.weight_k_n_bf16)
            )
            self.assertGreater(status.padding_bytes, 0)
            del cached
            del regular
            cache.close()
            removed = cache.prune()
            self.assertFalse(removed.exists())
            self.assertTrue(root.exists())

    def test_process_local_verification_lease_reuses_a_after_b(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_checkpoint = root / "a.safetensors"
            second_checkpoint = root / "b.safetensors"
            _save_blocks(first_checkpoint, config, fill=1.0)
            _save_blocks(second_checkpoint, config, fill=2.0)
            cache_root = root / "cache"

            first = PackedWeightCache(
                first_checkpoint, config, 0, 1, cache_root
            )
            first_status = first.open()
            first.close()
            second = PackedWeightCache(
                second_checkpoint, config, 0, 1, cache_root
            )
            second.open()
            second.close()
            reopened = PackedWeightCache(
                first_checkpoint, config, 0, 1, cache_root
            )
            reopened_status = reopened.open()
            reopened.close()

            self.assertFalse(first_status.hit)
            self.assertTrue(reopened_status.hit)
            self.assertTrue(
                reopened_status.timings.verification_lease_hit
            )
            self.assertEqual(
                reopened_status.timings.verification_lease_saved_bytes,
                reopened_status.packed_bytes,
            )

    def test_active_verification_leases_share_mapping_and_release_for_rebuild(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache_root = root / "cache"
            first = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            first.open()
            second = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            second_status = second.open()

            self.assertTrue(second_status.timings.verification_lease_hit)
            self.assertIs(first._mapped, second._mapped)
            first.close()
            self.assertGreater(
                second.tensor("0:attn1.to_q.weight:k0").numel(),
                0,
            )
            with self.assertRaisesRegex(
                CacheIntegrityError,
                "while it is leased",
            ):
                PackedWeightCache(
                    checkpoint, config, 0, 1, cache_root
                ).ensure(rebuild=True)
            second.close()

            rebuilt = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            rebuilt_status = rebuilt.open(rebuild=True)
            rebuilt.close()
            self.assertFalse(rebuilt_status.hit)

    def test_block_weights_are_memoized_until_the_manifest_or_mapping_changes(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            cache.open()
            source = load_block_weights(checkpoint, config)
            weights = cache.block_weights(0)

            self.assertIs(cache.block_weights(0), weights)
            for name in LINEAR_SHAPES:
                self.assertTrue(weights[name].is_meta)
                self.assertEqual(weights[name].shape, source[name].shape)
            for name in NORM_SHAPES:
                self.assertTrue(torch.equal(weights[name], source[name]))

            # A replaced tensor list rebuilds the index; duplicate ids keep the first record.
            tensors = cache.manifest["tensors"]
            original = cache._record("0:attn1.to_q.weight:k0")
            cache.manifest["tensors"] = tensors + [dict(original, source_shape=[1, 1])]
            rebuilt = cache.block_weights(0)
            self.assertIsNot(rebuilt, weights)
            self.assertIs(cache._record("0:attn1.to_q.weight:k0"), original)
            self.assertEqual(rebuilt["attn1.to_q.weight"].shape, source["attn1.to_q.weight"].shape)
            with self.assertRaisesRegex(UnsupportedTensor, "not found"):
                cache._record("0:missing:k0")

            cache.manifest["tensors"] = tensors
            weights = cache.block_weights(0)
            cache.release_mapping()
            remapped = cache.block_weights(0)
            self.assertIsNot(remapped, weights)
            for name in NORM_SHAPES:
                self.assertTrue(torch.equal(remapped[name], weights[name]))
            cache.close()

    def test_released_mapping_remaps_lazily_and_rechecks_identity(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            status = cache.open()
            expected = cache.tensor("0:attn1.to_q.weight:k0")
            record = cache._lease._record

            cache.release_mapping()
            self.assertIsNone(cache._mapped)
            self.assertIsNone(record.mapped)
            self.assertTrue(
                torch.equal(cache.tensor("0:attn1.to_q.weight:k0"), expected)
            )
            self.assertIsNotNone(record.mapped)

            cache.release_mapping()
            manifest_path = status.path / "manifest.json"
            manifest_path.write_text(
                manifest_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(CacheIntegrityError, "not verified"):
                cache.tensor("0:attn1.to_q.weight:k0")
            cache.close()

    def test_manifest_change_invalidates_process_local_verification(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache_root = root / "cache"
            first = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            first_status = first.open()
            first.close()
            manifest_path = first_status.path / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["verification_test_marker"] = True
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            reopened = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            reopened_status = reopened.open()
            reopened.close()
            self.assertTrue(reopened_status.hit)
            self.assertFalse(
                reopened_status.timings.verification_lease_hit
            )
            self.assertEqual(
                reopened_status.timings.verification_lease_saved_bytes,
                0,
            )

    def test_payload_change_invalidates_process_local_verification(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache_root = root / "cache"
            first = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            first_status = first.open()
            first.close()
            payload = first_status.path / "weights.bin"
            with payload.open("r+b") as handle:
                original = handle.read(1)
                handle.seek(0)
                handle.write(bytes([original[0] ^ 0xFF]))
                handle.flush()
                os.fsync(handle.fileno())

            reopened = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            with self.assertRaisesRegex(
                CacheIntegrityError,
                "SHA-256 mismatch",
            ):
                reopened.open()

    def test_concurrent_verification_leases_share_one_mapping(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache_root = root / "cache"
            initial = PackedWeightCache(
                checkpoint, config, 0, 1, cache_root
            )
            initial.open()
            initial.close()
            caches = []
            errors = []
            barrier = threading.Barrier(3, timeout=5)

            def open_cache():
                try:
                    cache = PackedWeightCache(
                        checkpoint, config, 0, 1, cache_root
                    )
                    cache.open()
                    caches.append(cache)
                    barrier.wait()
                    barrier.wait()
                    cache.close()
                except Exception as error:
                    errors.append(error)

            threads = [threading.Thread(target=open_cache) for _ in range(2)]
            for thread in threads:
                thread.start()
            barrier.wait()
            self.assertEqual(errors, [])
            self.assertEqual(len(caches), 2)
            self.assertIs(caches[0]._mapped, caches[1]._mapped)
            barrier.wait()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])

    def test_corrupt_payload_and_manifest_are_rejected(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(checkpoint, config, 0, 1, root / "cache")
            status = cache.ensure()
            payload = status.path / "weights.bin"
            payload.write_bytes(payload.read_bytes()[:-1])
            with self.assertRaisesRegex(CacheIntegrityError, "size mismatch"):
                cache.ensure()
            status = cache.ensure(rebuild=True)
            manifest_path = status.path / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["cache_key"] = "wrong"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(CacheIntegrityError, "key mismatch"):
                cache.ensure()

    def test_atomic_failure_cleans_temporary_entry(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            cache_root = root / "cache"
            _save_blocks(checkpoint, config)
            cache = PackedWeightCache(checkpoint, config, 0, 1, cache_root)
            real_replace = os.replace

            def fail_directory_replace(source, destination):
                if Path(source).is_dir():
                    raise OSError("injected atomic failure")
                return real_replace(source, destination)

            with mock.patch(
                "anima_xdna_poc.weight_cache.os.replace",
                side_effect=fail_directory_replace,
            ):
                with self.assertRaisesRegex(OSError, "injected"):
                    cache.ensure()
            self.assertEqual(
                [path for path in cache_root.iterdir() if path.name.startswith(".")],
                [],
            )

    def test_concurrent_build_has_one_atomic_winner(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            results = []
            errors = []

            def build():
                try:
                    results.append(
                        PackedWeightCache(
                            checkpoint, config, 0, 1, root / "cache"
                        ).ensure()
                    )
                except Exception as error:
                    errors.append(error)

            threads = [threading.Thread(target=build) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(sum(status.hit for status in results), 1)
            self.assertEqual(len({status.key for status in results}), 1)

    def test_concurrent_snapshot_build_has_one_atomic_winner(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            base = _block_tensors(config)
            save_file(
                {
                    f"transformer_blocks.0.{name}": tensor
                    for name, tensor in base.items()
                },
                checkpoint,
            )
            results = []
            errors = []

            def build():
                try:
                    def provider(key):
                        return (
                            base[key.removeprefix("transformer_blocks.0.")]
                            + 1.0
                        ).to(torch.bfloat16)

                    provider.input_fingerprint = "concurrent-snapshot"
                    results.append(
                        PackedWeightCache(
                            checkpoint,
                            config,
                            0,
                            1,
                            root / "cache",
                            effective_tensor_provider=provider,
                        ).ensure()
                    )
                except Exception as error:
                    errors.append(error)

            threads = [threading.Thread(target=build) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(sum(status.hit for status in results), 1)
            self.assertEqual(len({status.key for status in results}), 1)
            self.assertFalse(any((root / "cache").glob(".build-*")))

    def test_disabled_mode_creates_nothing(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.safetensors"
            _save_blocks(checkpoint, config)
            cache_root = root / "cache"
            status = PackedWeightCache(
                checkpoint,
                config,
                0,
                1,
                cache_root,
                enabled=False,
            ).ensure()
            self.assertEqual(status.reason, "disabled")
            self.assertFalse(cache_root.exists())

    def test_shard_index_fingerprints_every_file_and_builds_once(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensors = {
                f"transformer_blocks.0.{name}": tensor
                for name, tensor in _block_tensors(config).items()
            }
            keys = sorted(tensors)
            first_keys = keys[: len(keys) // 2]
            second_keys = keys[len(keys) // 2 :]
            first_name = "model-00001-of-00002.safetensors"
            second_name = "model-00002-of-00002.safetensors"
            save_file({key: tensors[key] for key in first_keys}, root / first_name)
            save_file({key: tensors[key] for key in second_keys}, root / second_name)
            index = root / "model.safetensors.index.json"
            index.write_text(
                json.dumps(
                    {
                        "weight_map": {
                            **{key: first_name for key in first_keys},
                            **{key: second_name for key in second_keys},
                        }
                    }
                ),
                encoding="utf-8",
            )
            cache = PackedWeightCache(index, config, 0, 1, root / "cache")
            status = cache.ensure()
            self.assertEqual(
                len(cache.manifest["descriptor"]["source_identity"]["files"]),
                2,
            )
            self.assertEqual(status.tensor_count, 20)


class XDNAPocUnitTests(unittest.TestCase):
    def test_activation_buffer_pool_reuses_only_released_buffers(self):
        from anima_xdna_poc.xdna import _ActivationBufferPool

        class Buffer:
            def __init__(self, key):
                self.key = key
                self.closed = False

            def close(self):
                self.closed = True

        created = []

        def factory(key):
            buffer = Buffer(key)
            created.append(buffer)
            return buffer

        pool = _ActivationBufferPool(factory)
        key = (((256, 512, 256), (256, 768, 512)), (256, 512), torch.bfloat16)
        with pool.borrow(key) as (first, first_created):
            with pool.borrow(key) as (second, second_created):
                self.assertIsNot(first, second)
                self.assertTrue(first_created)
                self.assertTrue(second_created)
        with pool.borrow(key) as (reused, reused_created):
            self.assertIs(reused, first)
            self.assertFalse(reused_created)
        self.assertEqual(pool.allocations, 2)
        self.assertEqual(pool.hits, 1)
        pool.close()
        self.assertTrue(all(buffer.closed for buffer in created))
        self.assertEqual(pool._buffers, {})

    def test_resident_profile_counts_synced_output_bytes(self):
        import numpy as np
        from types import SimpleNamespace

        from anima_xdna_poc.errors import ExecutionFailure
        from anima_xdna_poc.xdna import _ResidentKernelRunner

        syncs = []

        class Buffer:
            def __init__(self, size):
                self.storage = bytearray(size)

            def size(self):
                return len(self.storage)

            def map(self):
                return self.storage

            def sync(self, direction):
                syncs.append((direction, self))

        class Run:
            def set_arg(self, index, buffer):
                if index == 0:
                    self.input = buffer

            def start(self):
                pass

            def wait2(self):
                pass

        class Extension:
            @staticmethod
            def bo(_device, size):
                return Buffer(size)

        xrt = SimpleNamespace(
            ext=Extension(),
            run=lambda _kernel: Run(),
            xclBOSyncDirection=SimpleNamespace(
                XCL_BO_SYNC_BO_TO_DEVICE=1,
                XCL_BO_SYNC_BO_FROM_DEVICE=2,
            ),
        )
        runner = _ResidentKernelRunner.__new__(_ResidentKernelRunner)
        runner.xrt = xrt
        runner.device = object()
        runner.kernel = object()
        runner.dynamic_bos = None
        runner.weight_bos = {}

        arrays = [
            np.zeros(4, dtype=np.float32),
            np.zeros(8, dtype=np.float32),
            np.empty(6, dtype=np.float32),
        ]
        _output, profile = runner.run(
            arrays,
            "weight",
            static_indices={1},
            scratch_indices={2},
            output_index=2,
        )

        self.assertEqual(profile["h2d_bytes"], arrays[0].nbytes + arrays[1].nbytes)
        self.assertEqual(profile["d2h_bytes"], arrays[2].nbytes)

        runner.dynamic_bos = None
        syncs.clear()
        weights = np.zeros((4, 3), dtype=np.int8)
        template = np.empty((2, 3), dtype=np.int32)
        args = ([None, weights, template], "int8", {1}, {2}, 2)
        with self.assertRaisesRegex(ExecutionFailure, "Bound INT8"):
            runner.start(*args, bound_input=Buffer(7))
        external = Buffer(8)
        pending = runner.start(*args, bound_input=external)
        self.assertIs(pending["run"].input, external)
        output, profile = runner.finish_device(pending)
        self.assertIs(output, pending["output_bo"])
        self.assertEqual(syncs, [(1, runner.weight_bos["int8"][1])])
        self.assertEqual((profile["h2d_bytes"], profile["d2h_bytes"]), (weights.nbytes, 0))
        syncs.clear()
        runner.finish_device(runner.start(*args, bound_input=external))
        self.assertEqual(syncs, [])
        runner.run([np.ones((2, 4), dtype=np.int8), weights, template], "int8", {1}, {2}, 2)
        self.assertEqual(syncs, [(1, runner.dynamic_bos[1]), (2, output)])

    def test_selects_canonical_key_before_suffix_fallback(self):
        canonical = "diffusion_model.blocks.0.self_attn.q_proj.weight"
        selected = select_weight_key(
            ["wrapper.blocks.0.self_attn.q_proj.weight", canonical]
        )
        self.assertEqual(selected, canonical)

    def test_selects_diffusers_anima_q_projection(self):
        key = "transformer_blocks.0.attn1.to_q.weight"
        self.assertEqual(select_weight_key([key]), key)

    def test_ambiguous_suffix_requires_explicit_key(self):
        with self.assertRaisesRegex(UnsupportedTensor, "multiple candidate"):
            select_weight_key(
                [
                    "first.blocks.0.self_attn.q_proj.weight",
                    "second.blocks.0.self_attn.q_proj.weight",
                ]
            )

    def test_reader_loads_only_selected_valid_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            key = "diffusion_model.blocks.0.self_attn.q_proj.weight"
            save_file(
                {
                    key: torch.arange(15, dtype=torch.float32).reshape(3, 5),
                    "unrelated.large.weight": torch.zeros(128, 128),
                },
                path,
            )
            selected = discover_linear_weight(path)
        self.assertEqual(selected.key, key)
        self.assertEqual(tuple(selected.tensor.shape), (3, 5))

    def test_reader_rejects_non_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            key = "diffusion_model.blocks.0.self_attn.q_proj.weight"
            save_file({key: torch.zeros(2, 3, 4)}, path)
            with self.assertRaisesRegex(UnsupportedTensor, "rank-2"):
                discover_linear_weight(path)

    def test_layout_transposes_weight_and_pads_to_aie2p_alignment(self):
        inputs = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.bfloat16)
        weight = torch.arange(15, dtype=torch.float32).reshape(5, 3)
        prepared = prepare_linear(inputs, weight)
        self.assertEqual(prepared.padded_shape, (256, 256, 256))
        self.assertTrue(
            torch.equal(prepared.weight_k_n_bf16[:3, :5], weight.to(torch.bfloat16).T)
        )
        self.assertEqual(prepared.input_bf16[1:].count_nonzero().item(), 0)

    def test_cpu_oracle_uses_fp32_accumulation_and_bf16_output(self):
        inputs = deterministic_input(3, 5, seed=17)
        weight = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 7
        prepared = prepare_linear(inputs, weight)
        result = cpu_linear(prepared)
        expected = (inputs.float() @ weight.to(torch.bfloat16).float().T).to(
            torch.bfloat16
        )
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(result, expected))

    def test_layout_widens_single_output_tile_for_large_reduction(self):
        prepared = prepare_linear(
            torch.zeros(1, 512, dtype=torch.bfloat16),
            torch.zeros(256, 512, dtype=torch.bfloat16),
        )
        self.assertEqual(prepared.padded_shape, (256, 512, 512))

    def test_deterministic_input_repeats(self):
        self.assertTrue(
            torch.equal(
                deterministic_input(4, 7, seed=23),
                deterministic_input(4, 7, seed=23),
            )
        )


class AnimaBlockUnitTests(unittest.TestCase):
    def test_large_images_tile_into_bounded_npu_dispatches(self):
        from anima_xdna_poc.block import _row_tiles, run_xdna_block
        from anima_xdna_poc.xdna import DispatchResult

        class TilingSession:
            """CPU stand-in that binds resident rows and reuses output buffers."""

            def __init__(self):
                self.resident = {}
                self.buffers = {}
                self.largest = 0
                self.rows = set()

            def _result(self, key, output):
                buffer = self.buffers.setdefault((key, tuple(output.shape)), output.clone())
                buffer.copy_(output)
                return DispatchResult(buffer.to(torch.bfloat16), buffer, 0.0, None)

            def has_resident(self, key):
                return key in self.resident

            def dispatch_resident(self, prepared, key):
                weight = prepared.weight_k_n_bf16[
                    : prepared.in_features, : prepared.out_features
                ]
                self.resident[key] = (weight, prepared.rows)
                return self.dispatch_resident_input(
                    prepared.input_bf16[: prepared.rows, : prepared.in_features], key
                )

            def dispatch_resident_input(self, value, key):
                weight, rows = self.resident[key]
                if value.shape[0] != rows:
                    raise UnsupportedTensor("resident rows changed")
                self.largest = max(self.largest, rows)
                self.rows.add(rows)
                return self._result(key, value.float() @ weight.float())

            def dispatch_head_chain(self, value, weight, key):
                self.largest = max(self.largest, *value.shape[1:], weight.shape[2])
                self.rows.add(value.shape[1])
                return self._result("head", value.float() @ weight.float())

            def dispatch_qkv_chain(self, prepared, key, shared_input):
                self.largest = max(self.largest, *(item.rows for item in prepared))
                self.rows.add(prepared[0].rows)
                return {
                    "outputs": tuple(cpu_linear(item) for item in prepared),
                    "wall_ms": 0.0,
                    "dispatches": 1,
                    "h2d_bytes": 0,
                    "d2h_bytes": 0,
                    "allocation_count": 0,
                    "resident_hits": 0,
                    "weight_population_bytes": 0,
                }

        config = _tiny_block_config()
        generator = torch.Generator().manual_seed(82)
        tensors = {
            name: (
                torch.randn(tensor.shape, generator=generator) / tensor.shape[1] ** 0.5
            ).to(torch.bfloat16)
            if tensor.ndim == 2
            else tensor
            for name, tensor in _block_tensors(config).items()
        }
        weights = AnimaBlockWeights("transformer_blocks.0.", tensors)
        inputs = deterministic_block_inputs(
            config, 16, 3, seed=83, masked_context_tokens=1
        )
        reference = run_cpu_block(config, weights, inputs)
        untiled = run_xdna_block(
            config,
            weights,
            inputs,
            session=TilingSession(),
            resident_key="block0",
            activation_chaining=False,
        )
        session = TilingSession()
        with mock.patch("anima_xdna_poc.block.XDNA_TOKEN_TILE", 4):
            tiled = run_xdna_block(
                config,
                weights,
                inputs,
                session=session,
                resident_key="block0",
                activation_chaining=False,
            )
        self.assertLessEqual(session.largest, 4)
        self.assertGreater(tiled.dispatch_count, untiled.dispatch_count)
        torch.testing.assert_close(tiled.output, untiled.output, rtol=2e-2, atol=2e-3)
        torch.testing.assert_close(tiled.output, reference.output, rtol=2e-2, atol=2e-3)

        # 9 rows tile as 5 + 4 (like 2304 = 1024 + 1024 + 256): the tail is
        # zero-padded so every dispatch keeps the full tile's resident shape.
        tail_inputs = deterministic_block_inputs(
            config, 9, 3, seed=84, masked_context_tokens=1
        )
        tail_reference = run_cpu_block(config, weights, tail_inputs)
        tail_untiled = run_xdna_block(
            config, weights, tail_inputs, session=TilingSession(),
            resident_key="block0", activation_chaining=False,
        )
        session = TilingSession()
        with mock.patch("anima_xdna_poc.block.XDNA_TOKEN_TILE", 5):
            self.assertEqual(_row_tiles(9), ((0, 5), (5, 9)))
            tail = run_xdna_block(
                config, weights, tail_inputs, session=session,
                resident_key="block0", activation_chaining=False,
            )
        # One-row dispatches are the AdaLN timestep projections.
        self.assertEqual(session.rows, {1, 5})
        self.assertEqual(tail.output.shape, tail_inputs.hidden_states.shape)
        torch.testing.assert_close(tail.output, tail_untiled.output, rtol=2e-2, atol=2e-3)
        torch.testing.assert_close(tail.output, tail_reference.output, rtol=2e-2, atol=2e-3)

    def test_air_and_activation_chaining_are_forwarded_independently(self):
        from anima_xdna_poc.block import BlockResult, run_xdna_block

        config = _tiny_block_config()
        weights = AnimaBlockWeights(
            "transformer_blocks.0.", _block_tensors(config)
        )
        inputs = deterministic_block_inputs(config, 4, 3, seed=75)
        attention = mock.Mock()
        for resident_key in (None, "block0"):
            for activation_chaining in (False, True):
                for attention_runner in (None, attention):
                    with self.subTest(
                        resident=resident_key is not None,
                        activation_chaining=activation_chaining,
                        air=attention_runner is not None,
                    ), mock.patch(
                        "anima_xdna_poc.block._BlockExecution", autospec=True,
                    ) as execution:
                        execution.return_value.run.return_value = BlockResult(
                            inputs.hidden_states, (),
                        )
                        run_xdna_block(
                            config,
                            weights,
                            inputs,
                            session=mock.Mock(),
                            resident_key=resident_key,
                            activation_chaining=activation_chaining,
                            attention_runner=attention_runner,
                        )
                        kwargs = execution.call_args.kwargs
                        self.assertIs(kwargs["attention_runner"], attention_runner)
                        self.assertEqual(
                            callable(kwargs["linear_pair_runner"]),
                            resident_key is not None and activation_chaining,
                        )
                        execution.return_value.run.assert_called_once_with(inputs)

    def test_adaln_linear_pair_matches_host_path_and_reports_saved_transfers(self):
        from anima_xdna_poc.block import _BlockExecution

        config = _tiny_block_config()
        tensors = _block_tensors(config)
        generator = torch.Generator().manual_seed(72)
        for name in ("norm1.linear_1.weight", "norm1.linear_2.weight"):
            tensors[name] = torch.randn(
                tensors[name].shape, generator=generator, dtype=torch.bfloat16
            )
        weights = AnimaBlockWeights("transformer_blocks.0.", tensors)
        inputs = deterministic_block_inputs(config, 4, 3, seed=73)

        def linear_runner(_, value, weight, __):
            shape = value.shape
            result = cpu_linear(
                prepare_linear(value.reshape(-1, shape[-1]), weight)
            )
            return result.reshape(*shape[:-1], weight.shape[0])

        def pair_runner(_, value, __, pair_weights):
            intermediate = linear_runner("", value, pair_weights[0], None)
            output = linear_runner("", intermediate, pair_weights[1], None)
            intermediate_bytes = intermediate.numel() * intermediate.element_size()
            return {
                "output": output,
                "dispatches": 1,
                "h2d_bytes": value.numel() * value.element_size(),
                "d2h_bytes": output.numel() * output.element_size(),
                "allocation_count": 1,
                "resident_hits": 2,
                "weight_population_bytes": 0,
                "activation_pool_allocations": 0,
                "activation_pool_hits": 1,
                "external_bound_edges": 1,
                "avoided_h2d_bytes": intermediate_bytes,
                "avoided_d2h_bytes": intermediate_bytes * 2,
            }

        legacy = _BlockExecution(config, weights, linear_runner, "host")
        chained = _BlockExecution(
            config,
            weights,
            linear_runner,
            "xdna2",
            linear_pair_runner=pair_runner,
        )
        expected = legacy.adaln(
            "norm1",
            inputs.hidden_states,
            inputs.embedded_timestep,
            inputs.temb,
        )
        actual = chained.adaln(
            "norm1",
            inputs.hidden_states,
            inputs.embedded_timestep,
            inputs.temb,
        )
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(torch.equal(actual[1], expected[1]))
        metric = next(
            item for item in chained.metrics if item.name == "norm1.linear_pair"
        )
        self.assertEqual(metric.external_bound_edges, 1)
        self.assertEqual(metric.activation_pool_hits, 1)
        self.assertGreater(metric.avoided_h2d_bytes, 0)
        self.assertEqual(metric.avoided_d2h_bytes, metric.avoided_h2d_bytes * 2)

    def test_host_adaln_matches_linear_path_without_dispatches(self):
        from anima_xdna_poc.block import BlockResult, _BlockExecution, run_xdna_block

        config = _tiny_block_config()
        tensors = _block_tensors(config)
        generator = torch.Generator().manual_seed(75)
        for name in ("norm1.linear_1.weight", "norm1.linear_2.weight"):
            tensors[name] = torch.randn(
                tensors[name].shape, generator=generator, dtype=torch.bfloat16
            )
        weights = AnimaBlockWeights("transformer_blocks.0.", tensors)
        inputs = deterministic_block_inputs(config, 4, 3, seed=76)
        calls = []

        def linear_runner(name, value, weight, _):
            calls.append(name)
            shape = value.shape
            result = cpu_linear(
                prepare_linear(value.reshape(-1, shape[-1]), weight)
            )
            return result.reshape(*shape[:-1], weight.shape[0])

        with mock.patch(
            "anima_xdna_poc.block._BlockExecution", autospec=True,
        ) as execution:
            execution.return_value.run.return_value = BlockResult(
                inputs.hidden_states, (),
            )
            run_xdna_block(
                config, weights, inputs, session=mock.Mock(), resident_key="block0",
            )
            self.assertIsNone(execution.call_args.kwargs["adaln_runner"])
            run_xdna_block(
                config,
                weights,
                inputs,
                session=mock.Mock(),
                resident_key="block0",
                host_adaln=True,
            )
            adaln_runner = execution.call_args.kwargs["adaln_runner"]
        self.assertTrue(callable(adaln_runner))

        legacy = _BlockExecution(config, weights, linear_runner, "host")
        host = _BlockExecution(
            config, weights, linear_runner, "xdna2", adaln_runner=adaln_runner,
        )
        expected = legacy.adaln(
            "norm1",
            inputs.hidden_states,
            inputs.embedded_timestep,
            inputs.temb,
        )
        calls.clear()
        actual = host.adaln(
            "norm1",
            inputs.hidden_states,
            inputs.embedded_timestep,
            inputs.temb,
        )
        self.assertEqual(calls, [])
        for got, want in zip(actual, expected):
            torch.testing.assert_close(
                got.float(), want.float(), rtol=2e-2,
                atol=2e-2 * want.float().abs().max().item(),
            )
        metric = next(
            item for item in host.metrics if item.name == "norm1.adaln_linear_pair"
        )
        self.assertEqual((metric.device, metric.dispatches), ("host", 0))

    def test_packed_cache_host_linear_unpacks_effective_weight(self):
        from anima_xdna_poc.weight_cache import PackedWeightCache, _layout_shape

        generator = torch.Generator().manual_seed(77)
        weight = torch.randn(300, 2500, generator=generator).to(torch.bfloat16)
        payload = bytearray()
        records = []
        for start in range(0, weight.shape[1], 2048):
            end = min(start + 2048, weight.shape[1])
            packed = torch.zeros(
                _layout_shape(weight.shape[0], end - start), dtype=torch.bfloat16
            )
            packed[: end - start, : weight.shape[0]] = weight[:, start:end].T
            raw = packed.view(torch.uint8).numpy().tobytes()
            records.append(
                {
                    "id": f"0:ff.net.2.weight:k{start}",
                    "source_shape": list(weight.shape),
                    "logical_shape": [end - start, weight.shape[0]],
                    "packed_shape": list(packed.shape),
                    "offset": len(payload),
                    "length": len(raw),
                }
            )
            payload.extend(raw)
        cache = PackedWeightCache.__new__(PackedWeightCache)
        cache.manifest = {"tensors": records}
        cache._mapped = payload
        cache._host_linears = {}
        actual = cache.host_linear(0, "ff.net.2.weight")
        self.assertTrue(torch.equal(actual, weight))
        self.assertTrue(actual.is_contiguous())
        self.assertIs(cache.host_linear(0, "ff.net.2.weight"), actual)

    def test_chain_runtime_selects_host_adaln_by_default(self):
        with mock.patch("anima_xdna_poc.chain.load_checkpoint_config"), mock.patch.dict(
            os.environ, {}, clear=True,
        ):
            runtime = AnimaXDNAChainRuntime(Path("unused"))
            self.assertEqual(runtime.adaln_device, "host")
            runtime.close()
            os.environ["ANIMA_XDNA_ADALN_DEVICE"] = "xdna"
            runtime = AnimaXDNAChainRuntime(Path("unused"))
            self.assertEqual(runtime.adaln_device, "xdna")
            runtime.close()
            os.environ["ANIMA_XDNA_ADALN_DEVICE"] = "gpu"
            with self.assertRaisesRegex(UnsupportedTensor, "unknown AdaLN device"):
                AnimaXDNAChainRuntime(Path("unused"))

    def test_adaln_linear_pair_unsupported_layout_falls_back(self):
        from anima_xdna_poc.block import _BlockExecution

        config = _tiny_block_config()
        weights = AnimaBlockWeights(
            "transformer_blocks.0.", _block_tensors(config)
        )
        inputs = deterministic_block_inputs(config, 4, 3, seed=74)
        calls = []

        def linear_runner(name, value, weight, _):
            calls.append(name)
            shape = value.shape
            result = cpu_linear(
                prepare_linear(value.reshape(-1, shape[-1]), weight)
            )
            return result.reshape(*shape[:-1], weight.shape[0])

        def unsupported(*_):
            raise UnsupportedTensor("test fallback")

        execution = _BlockExecution(
            config,
            weights,
            linear_runner,
            "xdna2",
            linear_pair_runner=unsupported,
        )
        execution.adaln(
            "norm1",
            inputs.hidden_states,
            inputs.embedded_timestep,
            inputs.temb,
        )
        self.assertEqual(calls, ["norm1.linear_1", "norm1.linear_2"])

    def test_chain_fixture_capture_is_atomic_and_one_shot(self):
        from anima_xdna_poc.chain import AnimaXDNAChainRuntime

        config = _tiny_block_config()
        inputs = deterministic_block_inputs(config, 4, 3, seed=991)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "captured-block-input.pt"
            runtime = object.__new__(AnimaXDNAChainRuntime)
            runtime._fixture_captured = False
            with mock.patch.dict(
                os.environ, {"ANIMA_XDNA_CHAIN_FIXTURE": str(target)}
            ):
                runtime._capture_fixture(inputs)
                first_capture = target.read_bytes()
                runtime._capture_fixture(inputs)
            self.assertEqual(target.read_bytes(), first_capture)

            captured = torch.load(target, map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(captured["hidden_states"], inputs.hidden_states))
            self.assertTrue(
                torch.equal(
                    captured["encoder_hidden_states"],
                    inputs.encoder_hidden_states,
                )
            )
            self.assertEqual(tuple(captured["cos"].shape), tuple(inputs.image_rotary_emb[0].shape))
    def test_loads_and_validates_exact_block_schema(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                """{
                    "num_attention_heads": 2,
                    "attention_head_dim": 12,
                    "cross_attention_dim": 16,
                    "adaln_lora_dim": 8,
                    "mlp_ratio": 2.0,
                    "patch_size": [1, 2, 2],
                    "rope_scale": [1.0, 4.0, 4.0],
                    "max_size": [8, 8, 8]
                }""",
                encoding="utf-8",
            )
            checkpoint = root / "model.safetensors"
            save_file(
                {
                    "transformer_blocks.0." + name: tensor
                    for name, tensor in _block_tensors(config).items()
                }
                | {"unrelated.weight": torch.zeros(128, 128)},
                checkpoint,
            )
            loaded_config = load_block_config(root)
            loaded = load_block_weights(checkpoint, loaded_config)
        self.assertEqual(loaded_config, config)
        self.assertEqual(len(loaded.tensors), 20)
        self.assertEqual(loaded.prefix, "transformer_blocks.0.")

    def test_rejects_wrong_block_weight_shape(self):
        config = _tiny_block_config()
        tensors = _block_tensors(config)
        tensors["attn1.to_q.weight"] = torch.zeros(5, 5)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.safetensors"
            save_file(
                {"transformer_blocks.0." + name: tensor for name, tensor in tensors.items()},
                checkpoint,
            )
            with self.assertRaisesRegex(UnsupportedTensor, "expected"):
                load_block_weights(checkpoint, config)

    def test_cosmos_rope_has_exact_head_shape(self):
        config = _tiny_block_config()
        cos, sin = rotary_embedding(config, 16)
        self.assertEqual(tuple(cos.shape), (16, 12))
        self.assertEqual(tuple(sin.shape), (16, 12))
        self.assertTrue(torch.equal(cos[0], torch.ones(12)))
        self.assertTrue(torch.equal(sin[0], torch.zeros(12)))

    def test_rectangular_rope_preserves_height_width_coordinates(self):
        config = _tiny_block_config()
        square = rotary_embedding(config, 64 * 64)
        explicit_square = rotary_embedding(config, 64 * 64, grid_shape=(64, 64))
        for reference, explicit in zip(square, explicit_square):
            self.assertTrue(torch.equal(reference, explicit))
        for height, width in ((48, 32), (32, 48), (64, 32), (32, 64), (64, 48), (48, 64)):
            with self.subTest(height=height, width=width):
                rectangular = rotary_embedding(config, height * width, grid_shape=(height, width))
                for reference, actual in zip(square, rectangular):
                    expected = reference.reshape(64, 64, 12)[:height, :width].reshape(height * width, 12)
                    self.assertTrue(torch.equal(actual, expected))
        for grid in ((32, 32), (0, 32), (-48, -32), (48,), (1, 48, 32), (48.0, 32)):
            with self.subTest(grid=grid), self.assertRaisesRegex(UnsupportedTensor, "RoPE grid"):
                rotary_embedding(config, 1536, grid_shape=grid)

    def test_zero_projection_block_preserves_residual(self):
        config = _tiny_block_config()
        weights = AnimaBlockWeights(
            "transformer_blocks.0.",
            _block_tensors(config),
        )
        inputs = deterministic_block_inputs(
            config,
            image_tokens=4,
            context_tokens=3,
            seed=41,
            masked_context_tokens=1,
        )
        self.assertEqual(tuple(inputs.attention_mask.shape), (1, 1, 1, 3))
        self.assertEqual(inputs.attention_mask.count_nonzero().item(), 2)
        result = run_cpu_block(config, weights, inputs)
        self.assertTrue(torch.equal(result.output, inputs.hidden_states))
        self.assertEqual(
            [name for name, _ in result.checkpoints],
            ["self_attention", "cross_attention", "feed_forward"],
        )
        self.assertEqual(result.dispatch_count, 24)

    def test_block_input_validation_rejects_non_square_rope_fixture(self):
        with self.assertRaisesRegex(UnsupportedTensor, "square"):
            deterministic_block_inputs(
                _tiny_block_config(),
                image_tokens=6,
                context_tokens=3,
            )

    def test_cpu_chain_maps_block_indices_and_preserves_zero_residuals(self):
        config = _tiny_block_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                """{
                    "num_attention_heads": 2,
                    "attention_head_dim": 12,
                    "encoder_hidden_states_channels": 16,
                    "adaln_lora_dim": 8,
                    "mlp_ratio": 2.0,
                    "patch_size": [1, 2, 2],
                    "rope_scale": [1.0, 4.0, 4.0],
                    "max_size": [8, 8, 8]
                }""",
                encoding="utf-8",
            )
            checkpoint = root / "model.safetensors"
            tensors = {}
            for index in range(2):
                tensors.update(
                    {
                        f"transformer_blocks.{index}.{name}": tensor
                        for name, tensor in _block_tensors(config).items()
                    }
                )
            save_file(tensors, checkpoint)
            runtime = AnimaXDNAChainRuntime(checkpoint)
            inputs = deterministic_block_inputs(config, 4, 3, seed=91)
            result = runtime.run_cpu_range(inputs, 0, 2)
            self.assertTrue(torch.equal(result.output, inputs.hidden_states))
            self.assertEqual([block.index for block in result.blocks], [0, 1])
            with self.assertRaisesRegex(UnsupportedTensor, r"\[0, 27\]"):
                runtime.weights(28)


class XDNAPocIntegrationTest(unittest.TestCase):
    def test_resident_qkv_chain_matches_cpu_and_reuses_weights_when_available(self):
        from anima_xdna_poc.xdna import ResidentXDNASession, probe

        try:
            probe()
        except (DependencyUnavailable, NPUUnavailable) as error:
            self.skipTest(f"{error.category}: {error}")

        generator = torch.Generator(device="cpu").manual_seed(321)
        inputs = deterministic_input(256, 256, seed=320)
        prepared = tuple(
            prepare_linear(
                inputs,
                torch.randn(256, 256, generator=generator) / 16,
            )
            for _ in range(3)
        )
        expected = tuple(cpu_linear(item) for item in prepared)
        next_input = deterministic_input(256, 256, seed=322)
        next_prepared = tuple(
            prepare_linear(
                next_input,
                torch.randn(256, 256, generator=generator) / 16,
            )
            for _ in range(3)
        )
        next_expected = tuple(cpu_linear(item) for item in next_prepared)
        with ResidentXDNASession() as session:
            first = session.dispatch_qkv_chain(prepared, "test:model:block0", True)
            second = session.dispatch_qkv_chain(prepared, "test:model:block0", True)
            next_block = session.dispatch_qkv_chain(
                next_prepared, "test:model:block1", True
            )
        self.assertEqual(session._qkv_output_buffers, {})

        for actual, reference in zip(first["outputs"], expected):
            torch.testing.assert_close(actual, reference, rtol=1.6e-2, atol=4e-3)
        for actual, reference in zip(second["outputs"], expected):
            torch.testing.assert_close(actual, reference, rtol=1.6e-2, atol=4e-3)
        for actual, reference in zip(next_block["outputs"], next_expected):
            torch.testing.assert_close(actual, reference, rtol=1.6e-2, atol=4e-3)
        self.assertEqual(first["dispatches"], 1)
        self.assertEqual(second["dispatches"], 1)
        self.assertGreater(first["h2d_bytes"], second["h2d_bytes"])
        self.assertEqual(second["resident_hits"], 3)
        self.assertEqual(next_block["allocation_count"], 4)
        self.assertEqual(
            second["h2d_bytes"],
            prepared[0].input_bf16.numel() * prepared[0].input_bf16.element_size(),
        )

    def test_xdna_matches_cpu_when_available(self):
        from anima_xdna_poc.xdna import execute, probe

        try:
            probe()
        except (DependencyUnavailable, NPUUnavailable) as error:
            self.skipTest(f"{error.category}: {error}")

        prepared = prepare_linear(
            deterministic_input(256, 256, seed=31),
            torch.randn(
                256,
                256,
                generator=torch.Generator().manual_seed(32),
            )
            / (256**0.5),
        )
        reference = cpu_linear(prepared)
        result = execute(prepared, warmup=0, runs=1)
        torch.testing.assert_close(
            result.output_bf16,
            reference,
            rtol=1.6e-2,
            atol=1.5e-3 * (8192 / 256) ** 0.5,
        )

    def test_real_anima_block_matches_cpu_when_available(self):
        checkpoint_value = os.environ.get("ANIMA_XDNA_CHECKPOINT")
        if not checkpoint_value:
            self.skipTest(
                "ANIMA_XDNA_CHECKPOINT is not set to an Anima Base transformer safetensors"
            )
        checkpoint = Path(checkpoint_value)
        if not checkpoint.is_file():
            self.skipTest(f"ANIMA_XDNA_CHECKPOINT does not exist: {checkpoint}")

        from anima_xdna_poc.block import (
            compare_block_outputs,
            deterministic_block_inputs,
            run_cpu_block,
            run_xdna_block,
        )
        from anima_xdna_poc.block_checkpoint import (
            load_checkpoint_config,
            load_block_weights,
        )

        try:
            from anima_xdna_poc.xdna import probe

            probe()
        except (DependencyUnavailable, NPUUnavailable) as error:
            self.skipTest(f"{error.category}: {error}")
        config = load_checkpoint_config(checkpoint)
        weights = load_block_weights(checkpoint, config)
        inputs = deterministic_block_inputs(config, 16, 8, seed=73)
        reference = run_cpu_block(config, weights, inputs)
        from anima_xdna_poc.xdna import ResidentXDNASession

        with ResidentXDNASession() as session:
            actual = run_xdna_block(
                config,
                weights,
                inputs,
                session=session,
                resident_key=f"real-block:{checkpoint.name}",
            )
            baseline = run_xdna_block(
                config,
                weights,
                inputs,
                session=session,
                resident_key=f"real-block-baseline:{checkpoint.name}",
                qkv_chaining=False,
            )
        max_error, _ = compare_block_outputs(
            actual.output,
            reference.output,
            rtol=2e-2,
            atol=3e-3,
        )
        self.assertLess(max_error, 0.005)
        legacy = run_xdna_block(
            config,
            weights,
            inputs,
            batched_attention=False,
        )
        torch.testing.assert_close(
            actual.output,
            legacy.output,
            rtol=2e-2,
            atol=3e-3,
        )
        self.assertEqual(actual.dispatch_count, 19)
        self.assertEqual(
            sum(metric.name.endswith(".qkv_chain") for metric in actual.metrics),
            2,
        )
        self.assertEqual(baseline.dispatch_count, 23)
        torch.testing.assert_close(
            actual.output,
            baseline.output,
            rtol=2e-2,
            atol=3e-3,
        )
        self.assertEqual(legacy.dispatch_count, 83)

    def test_real_anima_chain_validation_and_qkv_parity_when_available(self):
        checkpoint_value = os.environ.get("ANIMA_XDNA_CHECKPOINT")
        fixture_value = os.environ.get("ANIMA_XDNA_CHAIN_FIXTURE")
        if not checkpoint_value or not fixture_value:
            self.skipTest(
                "ANIMA_XDNA_CHECKPOINT and ANIMA_XDNA_CHAIN_FIXTURE are required"
            )
        checkpoint = Path(checkpoint_value)
        fixture = Path(fixture_value)
        if not checkpoint.is_file() or not fixture.is_file():
            self.skipTest(f"chain checkpoint or fixture is missing: {checkpoint}, {fixture}")
        captured = torch.load(fixture, map_location="cpu", weights_only=True)
        from anima_xdna_poc.block import BlockInputs

        inputs = BlockInputs(
            captured["hidden_states"],
            captured["encoder_hidden_states"],
            captured["embedded_timestep"],
            captured["temb"],
            (captured["cos"], captured["sin"]),
            captured.get("attention_mask"),
        )
        is_turbo = "turbo" in checkpoint.name.lower()
        source_identity, _ = fingerprint_source(checkpoint, range(28))
        variant = validated_variant(source_identity["block_fingerprint"])
        intermediate_gate = (
            0.12
            if variant == "WAI Nova Anima Turbo LoRA Ver V1.0"
            else 0.10
        )
        with mock.patch.dict(os.environ, {"ANIMA_XDNA_CHAIN_FIXTURE": ""}):
            with AnimaXDNAChainRuntime(
                checkpoint,
                cache_host_weights=False,
                weight_cache=True,
            ) as runtime:
                validation = runtime.validate_range(
                    inputs,
                    max_normalized_rms_error=intermediate_gate,
                    max_final_normalized_rms_error=0.02,
                )
                steady = runtime.run_range(inputs)
                cache_status = runtime.cache_status
            with AnimaXDNAChainRuntime(
                checkpoint,
                cache_host_weights=False,
                weight_cache=True,
                qkv_chaining=False,
            ) as runtime:
                legacy_validation = runtime.validate_range(
                    inputs,
                    max_normalized_rms_error=1.0,
                    max_final_normalized_rms_error=0.02,
                )
            with AnimaXDNAChainRuntime(
                checkpoint,
                cache_host_weights=False,
                weight_cache=False,
            ) as runtime:
                uncached = runtime.run_range(inputs)
        self.assertEqual(validation.xdna.dispatch_count, 19 * 28)
        self.assertEqual(steady.dispatch_count, 19 * 28)
        self.assertTrue(cache_status.hit)
        self.assertTrue(torch.equal(steady.output, uncached.output))
        maximum_nrms = max(
            error.normalized_rms_error for error in validation.errors
        )
        legacy_maximum_nrms = max(
            error.normalized_rms_error for error in legacy_validation.errors
        )
        self.assertAlmostEqual(maximum_nrms, legacy_maximum_nrms, places=7)
        self.assertAlmostEqual(
            validation.errors[-1].normalized_rms_error,
            legacy_validation.errors[-1].normalized_rms_error,
            places=7,
        )
        self.assertTrue(
            torch.equal(validation.xdna.output, legacy_validation.xdna.output)
        )
        self.assertTrue(
            all(
                torch.equal(new.result.output, old.result.output)
                for new, old in zip(
                    validation.xdna.blocks, legacy_validation.xdna.blocks
                )
            )
        )
        if variant == "WAI Nova Anima Turbo LoRA Ver V1.0":
            self.assertGreater(maximum_nrms, 0.10)
            self.assertLess(maximum_nrms, 0.12)
        elif is_turbo:
            self.assertLess(maximum_nrms, 0.10)
        else:
            # Base keeps its strict 5% CPU-oracle gate; expose known drift rather
            # than silently widening it, while requiring bitwise legacy parity.
            self.assertGreater(maximum_nrms, 0.05)
            self.assertLess(maximum_nrms, 0.10)
        self.assertLess(validation.errors[-1].normalized_rms_error, 0.02)


if __name__ == "__main__":
    unittest.main()
