from collections import OrderedDict, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from anima_xdna_poc import block
from anima_xdna_poc.int8_runtime import (
    PROFILE,
    AttentionAccumulator,
    OptimizedInt8Runtime,
    QuantizedActivation,
    _artifact_paths,
    bitwise_equal,
    install_profile,
    quant_rows,
    require_int8_tokens,
)
from anima_xdna_poc.errors import UnsupportedTensor
from anima_xdna_poc.fused_attention import FusedAttention
from anima_xdna_poc.vae_optimization import _restrided_upsample_forward, optimize_vae

_PROFILE = {
    "h2d_bytes": 0, "d2h_bytes": 0, "allocation_count": 0, "host_copy_ms": 0.0, "h2d_sync_ms": 0.0,
    "kernel_sync_ms": 0.0, "d2h_sync_ms": 0.0, "weight_population_ms": 0.0,
    "weight_population_bytes": 0, "resident_hit": True,
}


class _FakeNPU:
    """One launch in flight; each (stage, slot) output is overwritten in place by its next launch."""

    def __init__(self, events):
        self.events = events
        self.buffers = {}
        self.busy = None

    def launch(self, stage, slot, compute, label):
        assert self.busy is None, f"{label} launched while {self.busy} is still running"
        self.events.append(f"start:{label}")
        buffer = self.buffers.setdefault((stage, slot or 0), torch.zeros_like(compute))
        buffer.copy_(compute)
        self.busy = label

        def finish():
            assert self.busy == label
            self.busy = None
            self.events.append(f"finish:{label}")
            return buffer

        return finish

class OptimizedProfileTests(unittest.TestCase):
    def test_quant_rows_uses_symmetric_per_row_int8(self):
        value = torch.tensor([[0.0, -2.0, 1.0], [1e-14, -1e-14, 0.0]])

        quantized, scales = quant_rows(value)

        self.assertEqual(quantized.dtype, torch.int8)
        self.assertTrue(torch.equal(quantized, torch.tensor([[0, -127, 64], [1, -1, 0]], dtype=torch.int8)))
        self.assertTrue(torch.equal(scales, torch.tensor([[2.0 / 127], [1e-12 / 127]])))

    def test_bitwise_equal_requires_matching_shape_dtype_and_bits(self):
        value = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
        same = value.clone()
        changed = torch.tensor([1.0, -1.0], dtype=torch.bfloat16)

        self.assertTrue(bitwise_equal(value, same))
        self.assertFalse(bitwise_equal(value, changed))
        self.assertFalse(bitwise_equal(value, value.float()))
        self.assertFalse(bitwise_equal(value, value[:1]))

    def test_artifact_paths_rejects_missing_root(self):
        with patch.dict(os.environ, {"ANIMA_XDNA_INT8_ARTIFACT_DIR": "not-an-artifact-directory"}):
            with self.assertRaises(FileNotFoundError):
                _artifact_paths()

    def test_profile_requires_explicit_runtime_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ATTENTION_BACKEND=air"):
                install_profile(PROFILE)

    def test_profile_accepts_only_the_validated_token_counts(self):
        for tokens in (1024, 1536, 2048, 2304, 3072, 4096):
            require_int8_tokens(SimpleNamespace(hidden_states=torch.empty(1, tokens, 1)))
        for tokens in (512, 2560, 9216):
            with self.assertRaisesRegex(UnsupportedTensor, "512x1024/1024x512"):
                require_int8_tokens(SimpleNamespace(hidden_states=torch.empty(1, tokens, 1)))

    def _air_directory(self, root, optional=None, keys=None):
        for name, length in (("self", 1024), ("cross", 512), (optional, keys)):
            if name is None:
                continue
            directory = root / name
            directory.mkdir()
            elf = directory / "aie.elf"
            elf.write_bytes(name.encode())
            manifest = {
                "shape": {"keys": length, "query_cores": 8},
                "variant": {"kv_buffers": 2, "q_mode": "direct"},
                "elf_sha256": hashlib.sha256(name.encode()).hexdigest(),
            }
            (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _install_with_air_directory(self, root):
        environment = {
            "ANIMA_XDNA_ATTENTION_BACKEND": "air",
            "ANIMA_XDNA_ADALN_DEVICE": "host",
            "ANIMA_XDNA_AIR_ATTENTION_DIR": str(root),
            "ANIMA_XDNA_GEMM_LAYOUT_DIR": str(root),
        }
        with patch.dict(os.environ, environment, clear=True), patch(
            "anima_xdna_poc.int8_runtime._artifact_paths", side_effect=FileNotFoundError("artifacts")
        ):
            install_profile(PROFILE)

    def test_profile_validates_the_optional_large_self_attention_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._air_directory(root)
            with self.assertRaisesRegex(FileNotFoundError, "artifacts"):
                self._install_with_air_directory(root)
        for keys in (1536, 2048, 2304, 3072, 4096):
            name = f"self{keys}"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._air_directory(root, name, keys)
                with self.assertRaisesRegex(FileNotFoundError, "artifacts"):
                    self._install_with_air_directory(root)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._air_directory(root, name, 1024)
                with self.assertRaisesRegex(ValueError, f"Incompatible optimized AIR {name} manifest"):
                    self._install_with_air_directory(root)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._air_directory(root, name, keys)
                (root / name / "aie.elf").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, f"{name} ELF hash mismatch"):
                    self._install_with_air_directory(root)

    def _tiled_runtime(self, overlap=False):
        runtime = OptimizedInt8Runtime.__new__(OptimizedInt8Runtime)
        runtime.sub = defaultdict(float)
        runtime.overlap = overlap
        runtime.verify_attention = False
        runtime.mode = PROFILE
        runtime.tail_io = {}
        return runtime

    def test_tiled_modulate_quantize_assembles_each_1024_row_tile(self):
        class FakeIO:
            created = []

            def __init__(self, rows=1024, columns=4, threads=10):
                self.rows, self.columns, self.threads = rows, columns, threads
                self.calls = []
                FakeIO.created.append(rows)

            def modulate_quantize(self, normalized, shift, scale):
                assert normalized.shape == (1, self.rows, self.columns) and normalized.is_contiguous()
                self.calls.append(normalized.data_ptr())
                values = normalized[0].float().to(torch.int8)
                return values, normalized[0, :, :1].float()

        for tokens, tiles in ((1536, 2), (2048, 2), (2304, 3), (3072, 3), (4096, 4)):
            runtime = self._tiled_runtime()
            runtime.io = FakeIO()
            FakeIO.created.clear()
            normalized = (torch.arange(tokens * 4).reshape(1, tokens, 4) % 100).bfloat16()

            with patch("anima_xdna_poc.int8_runtime.FusedIO", FakeIO):
                runtime.modulate_quantize(normalized, None, None)
                values, scales = runtime.modulate_quantize(normalized, None, None)

            calls = len(runtime.io.calls) + sum(len(io.calls) for io in runtime.tail_io.values())
            self.assertEqual(calls, 2 * tiles)
            self.assertEqual(FakeIO.created, [tokens % 1024] if tokens % 1024 else [])
            self.assertTrue(torch.equal(values, normalized[0].float().to(torch.int8)))
            self.assertTrue(torch.equal(scales, normalized[0, :, :1].float()))
        self.assertEqual(runtime.modulate_quantize(normalized[:, :1024].contiguous(), None, None)[0].shape, (1024, 4))

    def test_padded_tail_tile_exits_keep_only_the_real_rows(self):
        class FakeIO:
            def __init__(self, rows=1024, columns=2, threads=10):
                self.rows, self.columns, self.threads = rows, columns, threads

            def dequant_gated_residual(self, accumulator, row_scale, weight_scale, gate, hidden, out=None):
                assert accumulator.shape == (self.rows, self.columns) and accumulator.is_contiguous()
                assert row_scale.shape == (self.rows, 1) and hidden.shape == (1, self.rows, self.columns)
                return out.copy_(hidden + gate * (accumulator * row_scale * weight_scale).unsqueeze(0))

        runtime = self._tiled_runtime()
        runtime.io = FakeIO()
        accumulator = torch.arange(1024 * 2, dtype=torch.int32).reshape(1024, 2)
        row_scale = torch.arange(1024).float().reshape(1024, 1) + 1
        weight_scale = torch.tensor([[0.5, 2.0]])
        hidden = torch.ones(1, 256, 2)
        gate = torch.full((1, 1, 2), 0.25)
        expected = hidden + gate * (accumulator[:256] * row_scale[:256] * weight_scale).unsqueeze(0)

        with patch("anima_xdna_poc.int8_runtime.FusedIO", FakeIO):
            runtime.pending_exit = (accumulator, row_scale, weight_scale)
            mlp = runtime.exit(gate, hidden, out=torch.empty_like(hidden))
            attention = runtime.attention_exit(
                "attn1", AttentionAccumulator(accumulator, row_scale, weight_scale), gate, hidden,
                out=torch.empty_like(hidden))

        self.assertTrue(torch.equal(mlp, expected))
        self.assertTrue(torch.equal(attention, expected))
        self.assertEqual(list(runtime.tail_io), [256])

    def test_tiled_feed_forward_runs_every_tile_into_its_own_output_rows(self):
        for tokens in (4096, 3072, 2304, 2048, 1536):
            runtime = self._tiled_runtime()
            seen = []

            def fake_exit(gate, hidden, out=None):
                seen.append(hidden.shape)
                out.copy_(hidden + gate)

            runtime.exit = fake_exit
            execution = SimpleNamespace(
                linear=lambda name, value, weight_name: seen.append((name, value)) or value,
                host=lambda name, operation: operation(),
            )
            activation = QuantizedActivation(
                torch.arange(tokens * 2, dtype=torch.int32).reshape(tokens, 2).to(torch.int8),
                torch.arange(tokens).float().reshape(tokens, 1) + 2)
            hidden = torch.arange(tokens * 2).reshape(1, tokens, 2).bfloat16()
            gate = torch.ones(1, 1, 2).bfloat16()

            result = runtime.feed_forward_tiled(execution, block._row_tiles(tokens), activation, gate, hidden)

            self.assertTrue(torch.equal(result, hidden + gate))
            projections = [item for item in seen if isinstance(item[0], str)]
            self.assertEqual([name for name, _ in projections], ["ff.proj_in", "ff.proj_out"] * len(block._row_tiles(tokens)))
            self.assertEqual([shape[1] for shape in seen if isinstance(shape, torch.Size)],
                             [end - start for start, end in block._row_tiles(tokens)])
            tiles = [value for name, value in projections if name == "ff.proj_in"]
            for tile, (start, end) in zip(tiles, block._row_tiles(tokens)):
                # A short tail is padded with zero values and unit scales (kernels reject scale 0).
                padding = 1024 - (end - start)
                self.assertTrue(torch.equal(tile.values, torch.cat(
                    (activation.values[start:end], torch.zeros(padding, 2, dtype=torch.int8)))))
                self.assertTrue(torch.equal(tile.scales, torch.cat(
                    (activation.scales[start:end], torch.ones(padding, 1)))))

    def _overlapped_feed_forward(self, rows):
        events = []
        npu = _FakeNPU(events)
        runtime = self._tiled_runtime(overlap=True)
        starts = {"in": 0, "out": 0}
        gelus, exits = [0], [0]
        gelu_values = torch.zeros(1024, 2, dtype=torch.int8)
        gelu_scales = torch.zeros(1024, 1)

        def project_start(value, stage, slot=None, scale=None):
            index = starts[stage]
            starts[stage] += 1
            if stage == "in":
                compute, row_scale = value.values.float() + 1, value.scales
            else:
                compute, row_scale = value.reshape(1024, 2).float() * 3, scale
            finish = npu.launch(stage, slot, compute, f"{stage}{index}")
            return lambda: ((finish(), row_scale, torch.ones(1, 2)), dict(_PROFILE, exposed_ms=0.0))

        def host(name, operation):
            if name != "ff.gelu":
                return operation()
            events.append(f"gelu{gelus[0]}")
            gelus[0] += 1
            accumulator, scale, _ = runtime.middle_input
            gelu_values.copy_((accumulator * 2).to(torch.int8))
            gelu_scales.copy_(scale + 1)
            runtime.middle_scale = gelu_scales
            return gelu_values.reshape(1, 1024, 2)

        def exit_(gate, hidden, out=None):
            events.append(f"exit{exits[0]}")
            exits[0] += 1
            accumulator, scale, _ = runtime.pending_exit
            runtime.pending_exit = None
            real = hidden.shape[1]
            out.copy_((hidden.float() + accumulator[:real].reshape(1, real, 2)
                       * scale[:real].reshape(1, real, 1)).bfloat16())

        runtime.int8_project_start = project_start
        runtime.exit = exit_
        execution = SimpleNamespace(host=host, metrics=[])
        activation = QuantizedActivation(
            (torch.arange(rows * 2).reshape(rows, 2) % 31).to(torch.int8),
            torch.arange(rows).reshape(rows, 1).float() % 3 + 1,
        )
        hidden = (torch.arange(rows * 2).reshape(1, rows, 2) % 17).bfloat16()
        result = runtime.feed_forward_tiled(execution, block._row_tiles(rows), activation, None, hidden)
        return result, events, execution.metrics, activation, hidden

    def test_overlapped_feed_forward_orders_jobs_and_reads_current_slots(self):
        for count in (1, 2, 3, 4):
            rows = 1024 * count
            result, events, metrics, activation, hidden = self._overlapped_feed_forward(rows)

            for start, end in block._row_tiles(rows):
                accumulator = (activation.values[start:end].float() + 1) * 2
                middle = accumulator.to(torch.int8).reshape(1024, 2).float() * 3
                scale = activation.scales[start:end] + 1
                expected = (hidden[:, start:end].float() + middle.reshape(1, 1024, 2) * scale.reshape(1, 1024, 1)).bfloat16()
                self.assertTrue(torch.equal(result[:, start:end], expected), (count, start))
            self.assertEqual([m.name for m in metrics].count("ff.proj_out"), count)
            if count == 1:
                self.assertEqual(events, ["start:in0", "finish:in0", "gelu0", "start:out0", "finish:out0", "exit0"])
            if count == 3:
                full, full_events = result, events
            if count == 2:
                two_tiles, two_tile_events = result, events
            if count == 4:
                self.assertEqual(events, [
                    "start:in0", "finish:in0", "start:in1", "gelu0", "finish:in1", "start:out0", "gelu1",
                    "finish:out0", "start:in2", "exit0", "finish:in2", "start:out1", "gelu2",
                    "finish:out1", "start:in3", "exit1", "finish:in3", "start:out2", "gelu3",
                    "finish:out2", "start:out3", "exit2", "finish:out3", "exit3",
                ])
        # 768x768: the zero-padded 256-row tail reproduces those rows of a full three-tile run.
        tail, events, _, _, _ = self._overlapped_feed_forward(2304)
        self.assertTrue(torch.equal(tail, full[:, :2304]))
        self.assertEqual(events, full_events)
        portrait, events, _, _, _ = self._overlapped_feed_forward(1536)
        self.assertTrue(torch.equal(portrait, two_tiles[:, :1536]))
        self.assertEqual(events, two_tile_events)

    def test_prepare_writes_into_given_outputs_and_rejects_shared_storage(self):
        attention = FusedAttention.__new__(FusedAttention)
        attention.threads = 1
        destinations = []
        # The native call receives Q/K/V destination pointers just before (rows, keys, threads).
        attention.prepare_function = lambda *args: destinations.append(args[-6:-3]) or 0
        inputs = (
            tuple(torch.zeros(rows, 2048, dtype=torch.int32) for rows in (1024, 512, 512)),
            tuple(torch.ones(rows, 1) for rows in (1024, 512, 512)),
            tuple(torch.ones(1, 2048) for _ in range(3)),
            torch.ones(128, dtype=torch.bfloat16), torch.ones(128, dtype=torch.bfloat16),
        )
        out = tuple(torch.empty(16, rows, 128, dtype=torch.bfloat16) for rows in (1024, 512, 512))

        result = attention.prepare(*inputs, out=out)
        fresh = attention.prepare(*inputs)

        self.assertTrue(all(actual is expected for actual, expected in zip(result, out)))
        self.assertEqual(destinations, [tuple(x.data_ptr() for x in out), tuple(x.data_ptr() for x in fresh)])
        with self.assertRaisesRegex(ValueError, "must not share storage"):
            attention.prepare(*inputs, out=(out[0], out[1], out[1]))
        with self.assertRaisesRegex(ValueError, r"out key requires contiguous \(16, 512, 128\)"):
            attention.prepare(*inputs, out=(out[0], out[0].clone(), out[2]))
        self.assertEqual(len(destinations), 2)

    def test_single_tile_attention_prepares_into_resident_air_buffers(self):
        for keys in (1024, 512):
            runtime = self._tiled_runtime()
            accumulators = tuple(torch.zeros(rows, 2048, dtype=torch.int32) for rows in (1024, keys, keys))
            runtime.attention_qkv = lambda execution, prefix, hidden, context: (accumulators, "rows", "scales")
            prepared = []

            def prepare(values, row_scales, weight_scales, query_weight, key_weight, rotary, out=None):
                assert values is accumulators and (row_scales, weight_scales) == ("rows", "scales")
                for index, tensor in enumerate(out):
                    tensor.fill_(index + 1)
                prepared.append(out)
                return out

            class FakeAIR:
                def __init__(self):
                    self.query = torch.zeros(16, 1024, 128, dtype=torch.bfloat16)
                    self.key = torch.zeros(16, keys, 128, dtype=torch.bfloat16)
                    self.value = torch.zeros_like(self.key)
                    self.output = torch.zeros_like(self.query)
                    self.launches = []

                def resident(self, tiles):
                    assert tiles == 1
                    return (self.query,), self.key, self.value

                def start(self, tile, slot, upload_kv):
                    self.launches.append((tile, slot, upload_kv))
                    self.output.copy_(self.query + self.key[:, :1] + self.value[:, :1])
                    return "pending"

                def finish(self, pending):
                    assert pending == "pending"
                    return self.output

            air = FakeAIR()
            runtime.attention_host = SimpleNamespace(prepare=prepare)
            execution = SimpleNamespace(
                attention_runner=SimpleNamespace(runner_for=lambda queries, k: air if (queries, k) == (1024, keys) else None),
                config=SimpleNamespace(num_heads=16, head_dim=128), runner_device="xdna", metrics=[],
                host=lambda name, operation: operation(),
            )
            hidden = QuantizedActivation(torch.zeros(1024, 2048, dtype=torch.int8), torch.ones(1024, 1))

            output = runtime.attention_air(execution, "attn1", hidden, hidden, None, ("q", "k"))

            self.assertIs(output, air.output)
            self.assertEqual([tuple(map(id, item)) for item in prepared], [(id(air.query), id(air.key), id(air.value))])
            self.assertEqual(air.launches, [(0, 0, True)])
            self.assertTrue(torch.equal(output, torch.full_like(output, 6)))
            self.assertIn("attn1.air_runner_ms", runtime.sub)
            # Same accounting as the former per-call AIRAttention.run path.
            (metric,) = execution.metrics
            query_bytes, kv_bytes = 2 * 16 * 1024 * 128, 2 * 2 * 16 * keys * 128
            self.assertEqual(
                (metric.name, metric.dispatches, metric.estimated_flops,
                 metric.transfer_bytes, metric.h2d_bytes, metric.d2h_bytes),
                ("attn1.air_attention", 1, 4 * 16 * 1024 * keys * 128,
                 2 * query_bytes + kv_bytes, query_bytes + kv_bytes, query_bytes),
            )

    def test_adaln_modulation_reuses_only_bit_identical_timesteps(self):
        runtime = OptimizedInt8Runtime.__new__(OptimizedInt8Runtime)
        runtime.adaln_cache = OrderedDict()
        calls, stages = [], []

        def adaln_runner(activated, names):
            calls.append(names)
            return activated * len(calls)

        def host(name, operation):
            stages.append(name)
            return operation()

        execution = SimpleNamespace(host=host, adaln_runner=adaln_runner)
        cache_a, cache_b = (SimpleNamespace(manifest={"cache_key": key}) for key in "ab")

        def modulation(embedded, index=3, cache=cache_a, prefix="norm1"):
            runtime.current = (index, cache)
            return runtime.adaln_modulation(execution, prefix, embedded)

        timestep = torch.tensor([[0.5, -1.0]], dtype=torch.bfloat16)
        first = modulation(timestep)
        self.assertIs(modulation(timestep.clone()), first)
        self.assertEqual(stages, ["norm1.silu", "norm1.adaln_linear_pair"])
        self.assertEqual(calls, [("norm1.linear_1.weight", "norm1.linear_2.weight")])
        for variant in (dict(prefix="norm2"), dict(index=4), dict(cache=cache_b)):
            self.assertIsNot(modulation(timestep, **variant), first)
        # 0.0 and -0.0 compare equal but differ in bits; only bit-identical inputs are reused.
        zero = torch.zeros(1, 2, dtype=torch.bfloat16)
        self.assertIsNot(modulation(-zero), modulation(zero))
        self.assertEqual(len(calls), 6)
        runtime.current = None
        runtime.adaln_modulation(execution, "norm1", timestep)
        self.assertEqual(len(calls), 7)

        runtime.adaln_cache.clear()
        with patch("anima_xdna_poc.int8_runtime.ADALN_CACHE_TIMESTEPS", 2):
            one, two, three = (torch.full((1, 2), value, dtype=torch.bfloat16) for value in (1, 2, 3))
            kept, dropped = modulation(one), modulation(two)
            self.assertIs(modulation(one), kept)
            modulation(three)
            self.assertEqual(len(runtime.adaln_cache), 2)
            self.assertIs(modulation(one), kept)
            self.assertIsNot(modulation(two), dropped)

    def test_overlapped_attention_matches_sequential_and_hides_host_work(self):
        def run(overlap, tokens):
            events = []
            npu = _FakeNPU(events)
            runtime = self._tiled_runtime(overlap=overlap)
            counts = {"qkv": 0, "prepare": 0, "quantize": 0, "out": 0, "exit": 0}
            rotaries = []

            def count(name):
                counts[name] += 1
                return counts[name] - 1

            def qkv_start(execution, prefix, tile, context, slot=None):
                finish = npu.launch("qkv", slot, tile.values.float() + 1, f"qkv{count('qkv')}")
                return lambda: ((finish(),), tile.scales, None)

            def prepare(accumulators, row_scales, weight_scales, *rest):
                events.append(f"prepare{count('prepare')}")
                rotaries.append(rest[-1])
                query = accumulators[0].reshape(1, 1024, 1).expand(16, 1024, 128).bfloat16()
                return query, query * 2, query * 3

            def quantize(prefix, tile):
                events.append(f"quantize{count('quantize')}")
                values = tile[0, :, :1].float().clamp(-100, 100).to(torch.int8)
                return QuantizedActivation(values, torch.ones(1024, 1))

            def out_start(prefix, attended, slot=None):
                finish = npu.launch("out", slot, attended.values.float() * 3 + 1, f"out{count('out')}")
                return lambda: (
                    AttentionAccumulator(finish(), attended.scales, torch.ones(1, 1)),
                    dict(_PROFILE, exposed_ms=0.0),
                )

            def attention_exit(prefix, accumulator, gate, hidden, out=None):
                events.append(f"exit{count('exit')}")
                real = hidden.shape[1]
                out.copy_((hidden.float() + gate.float() * accumulator.value[:real].reshape(1, real, 1)).bfloat16())
                return out

            def air(query, key, value):
                events.append("air")
                return (query.float() + key.float() + value.float()).bfloat16()

            class FakeAIR:
                """Resident AIR buffers; each output slot is overwritten by its next launch."""

                def __init__(self):
                    self.queries = [torch.zeros(16, 1024, 128, dtype=torch.bfloat16) for _ in range(4)]
                    self.key = torch.zeros(16, tokens, 128, dtype=torch.bfloat16)
                    self.value = torch.zeros_like(self.key)

                def resident(self, tiles):
                    return tuple(self.queries[:tiles]), self.key, self.value

                def start(self, tile, slot, upload_kv):
                    assert upload_kv == (tile == 0)
                    rows = slice(tile * 1024, (tile + 1) * 1024)
                    key, value = (block._pad_to(part[:, rows], 1024, dim=1) for part in (self.key, self.value))
                    compute = (self.queries[tile].float() + key.float() + value.float()).bfloat16()
                    return npu.launch("air", slot, compute, f"air{tile}")

                def finish(self, pending):
                    return pending()

            class Backend:
                def __call__(self, query, key, value):
                    return air(query, key, value)

                @staticmethod
                def runner_for(queries, keys):
                    assert (queries, keys) == (tokens, tokens)
                    return fake_air

            fake_air = FakeAIR()
            runtime.attention_qkv_start = qkv_start
            runtime.attention_host = SimpleNamespace(prepare=prepare)
            runtime.attention_quantize_layout = quantize
            runtime.attention_out_start = out_start
            runtime.attention_exit = attention_exit
            execution = SimpleNamespace(
                weights={"attn1.norm_q.weight": 1, "attn1.norm_k.weight": 1},
                config=SimpleNamespace(num_heads=16, head_dim=128), runner_device="xdna",
                attention_runner=Backend(), metrics=[], host=lambda name, operation: operation(),
                linear=lambda name, attended, weight_name: out_start("attn1", attended)()[0],
            )
            normalized = QuantizedActivation(
                (torch.arange(tokens).reshape(tokens, 1) % 50).to(torch.int8), torch.ones(tokens, 1))
            hidden = (torch.arange(tokens * 4).reshape(1, tokens, 4) % 13).bfloat16()
            gate = torch.full((1, 1, 4), 0.5).bfloat16()
            cosine = torch.arange(tokens * 128).reshape(tokens, 128).float() + 1
            result = runtime.attention_tiled(
                execution, "attn1", block._row_tiles(tokens), normalized, None, (cosine, -cosine), gate, hidden)
            return result, events, execution.metrics, rotaries

        results = {}
        for tokens in (4096, 3072, 2304, 2048, 1536):
            sequential, _, sequential_metrics, rotaries = run(False, tokens)
            overlapped, events, metrics, _ = run(True, tokens)
            results[tokens] = sequential, events

            self.assertTrue(torch.equal(overlapped, sequential))
            tiles = len(block._row_tiles(tokens))
            query_bytes = 2 * 16 * 1024 * tiles * 128
            for collected in (sequential_metrics, metrics):
                air_metrics = [m for m in collected if m.name == "attn1.air_attention"]
                self.assertEqual([(m.dispatches, m.h2d_bytes, m.d2h_bytes) for m in air_metrics],
                                 [(tiles, query_bytes + 2 * 2 * 16 * tokens * 128, query_bytes)])
            for (start, end), (cos, sin) in zip(block._row_tiles(tokens), rotaries):
                # Rotary for a short tail is zero-padded to the 1024-row kernel tile.
                expected = block._pad_to(torch.arange(tokens * 128).reshape(tokens, 128)[start:end].float() + 1, 1024)
                self.assertTrue(torch.equal(cos, expected))
                self.assertTrue(torch.equal(sin, -expected))
        # Every mocked stage is row-wise, so smaller grids must reproduce the first rows.
        for tokens in (1536, 2048, 2304, 3072):
            self.assertTrue(torch.equal(results[tokens][0], results[4096][0][:, :tokens]))
        self.assertEqual(results[4096][1], [
            "start:qkv0",
            "finish:qkv0", "start:qkv1", "prepare0",
            "finish:qkv1", "start:qkv2", "prepare1",
            "finish:qkv2", "start:qkv3", "prepare2",
            "finish:qkv3", "prepare3",
            "start:air0",
            "finish:air0", "start:air1", "quantize0",
            "finish:air1", "start:out0", "quantize1",
            "finish:out0", "start:air2", "exit0",
            "finish:air2", "start:out1", "quantize2",
            "finish:out1", "start:air3", "exit1",
            "finish:air3", "start:out2", "quantize3",
            "finish:out2", "start:out3", "exit2",
            "finish:out3", "exit3",
        ])

    def test_two_stage_waits_for_the_job_in_flight_when_settling_fails(self):
        events = []
        npu = _FakeNPU(events)

        def settle(kind, index, outcome):
            raise RuntimeError("nonfinite")

        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            OptimizedInt8Runtime.two_stage(
                3, lambda kind, index: npu.launch(kind, index % 2, torch.zeros(1), f"{kind}{index}"), settle)
        self.assertEqual(events, ["start:in0", "finish:in0", "start:in1", "finish:in1"])
        self.assertIsNone(npu.busy)

    def test_vae_conversion_sets_bf16_and_channels_last(self):
        class FakeVAEModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv3d = torch.nn.Conv3d(2, 2, 1)
                self.conv2d = torch.nn.Conv2d(2, 2, 1)
                self.upsample = torch.nn.Upsample(scale_factor=2, mode="nearest-exact")

            def decode(self, value):
                return value

        model = FakeVAEModel()
        vae = SimpleNamespace(first_stage_model=model, vae_dtype=torch.float32)

        self.assertIs(optimize_vae(vae), vae)
        self.assertIs(vae.vae_dtype, torch.bfloat16)
        self.assertTrue(model.conv3d.weight.is_contiguous(memory_format=torch.channels_last_3d))
        self.assertTrue(model.conv2d.weight.is_contiguous(memory_format=torch.channels_last))
        value = torch.rand(1, 2, 1, 4, 5)
        self.assertTrue(model.decode(value).is_contiguous(memory_format=torch.channels_last_3d))
        self.assertIs(optimize_vae(vae), vae)

    def test_restride_preserves_upsample_values_and_layout(self):
        upsample = torch.nn.Upsample(scale_factor=2, mode="nearest-exact")
        value = torch.rand(1, 4, 3, 5).contiguous(memory_format=torch.channels_last)
        expected = upsample(value)

        actual = _restrided_upsample_forward(upsample.forward)(value)

        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))


if __name__ == "__main__":
    unittest.main()
