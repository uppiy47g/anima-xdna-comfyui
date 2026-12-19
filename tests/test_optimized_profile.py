from collections import OrderedDict, defaultdict
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from anima_xdna_poc import air_block, air_denoise, block, chain
from anima_xdna_poc.air_block import AIRBlock
from anima_xdna_poc.air_denoise import AIRDenoise, DenoisePlan, HOST_WEIGHTS, LATENT_SHAPE, validate_plan
from anima_xdna_poc.air_mlp import AIRMLP
from anima_xdna_poc.int8_weights import Int8WeightCache
from anima_xdna_poc.int8_runtime import (
    PROFILE,
    AttentionAccumulator,
    OptimizedInt8Runtime,
    QuantizedActivation,
    _artifact_paths,
    bitwise_equal,
    install_profile,
    loader_denoise_runner,
    quant_rows,
    require_int8_tokens,
)
from anima_xdna_poc.errors import UnsupportedTensor
from anima_xdna_poc.fused_attention import FusedAttention
from anima_xdna_poc.vae_optimization import _restrided_upsample_forward, optimize_vae
from examples.air_mlp import write_table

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

    def test_air_mlp_rejects_otherwise_valid_larger_grids(self):
        require_int8_tokens(SimpleNamespace(hidden_states=torch.empty(1, 1024, 1)), fixed_grid=True)
        for tokens in (1536, 2048, 2304, 3072, 4096):
            with self.assertRaisesRegex(UnsupportedTensor, "512x512"):
                require_int8_tokens(SimpleNamespace(hidden_states=torch.empty(1, tokens, 1)), fixed_grid=True)

    def test_air_modes_are_exclusive_and_chain_requires_cache(self):
        for first, second in (("MLP", "BLOCK"), ("CHAIN", "MLP"), ("CHAIN", "BLOCK")):
            env = {f"ANIMA_XDNA_AIR_{mode}_DIR": mode for mode in (first, second)}
            with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, "only one"):
                OptimizedInt8Runtime({})
        with patch.dict(os.environ, {"ANIMA_XDNA_AIR_CHAIN_DIR": "chain", "ANIMA_XDNA_INT8_WEIGHT_CACHE": "0"},
                        clear=True), self.assertRaisesRegex(ValueError, "INT8_WEIGHT_CACHE"):
            OptimizedInt8Runtime({})
        for stage in ("NORM", "QKV"):
            with patch.dict(os.environ, {f"ANIMA_XDNA_AIR_FAST_{stage}_DIR": "fast"}, clear=True):
                with self.assertRaisesRegex(ValueError, "CHAIN_DIR"):
                    OptimizedInt8Runtime({})

    def test_fast_norm_requires_its_own_artifact_and_never_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"ANIMA_XDNA_AIR_CHAIN_DIR": directory, "ANIMA_XDNA_AIR_FAST_NORM_DIR": str(root / "fast")}
            with patch.dict(os.environ, env, clear=True):
                runtime = OptimizedInt8Runtime({})
            session = SimpleNamespace(_resident_blocks=None)
            for name in ("norm", "fast"):
                stage = root / name
                stage.mkdir()
                (stage / "aie.elf").write_bytes(b"reference")
                (stage / "manifest.json").write_text(json.dumps({
                    "kind": "anima_block_norm_v1", "shape": [1024, 1024], "kernel": "main:anima_norm",
                    "elf_sha256": hashlib.sha256(b"reference").hexdigest(),
                }), encoding="utf-8")
            with patch("anima_xdna_poc.air_block._SHAPES", {"norm": (1024, 1024)}):
                with self.assertRaisesRegex(ValueError, "anima_block_norm_fast_v1"):
                    runtime._resident_blocks(session)
            self.assertIsNone(session._resident_blocks)

    def test_fast_qkv_requires_both_token_counts_before_opening_xrt(self):
        shapes = {"heads": (1024, 2048), "heads512": (512, 2048)}
        with tempfile.TemporaryDirectory() as directory, patch("anima_xdna_poc.air_block._SHAPES", shapes):
            root = Path(directory)
            env = {"ANIMA_XDNA_AIR_CHAIN_DIR": str(root / "chain"), "ANIMA_XDNA_AIR_FAST_QKV_DIR": directory}
            with patch.dict(os.environ, env, clear=True):
                runtime = OptimizedInt8Runtime({})
            session = SimpleNamespace(_resident_blocks=None)

            def write_stage(name, rows):
                stage = root / name
                stage.mkdir(exist_ok=True)
                (stage / "aie.elf").write_bytes(b"vector")
                manifest = {
                    "kind": f"anima_block_{name}_v1", "shape": [rows, 2048], "kernel": f"main:anima_{name}",
                    "elf_sha256": hashlib.sha256(b"vector").hexdigest(),
                }
                (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            write_stage("heads_fast", 1024)
            with self.assertRaisesRegex(FileNotFoundError, "heads512_fast"):
                runtime._resident_blocks(session)
            write_stage("heads512_fast", 1024)
            with self.assertRaisesRegex(ValueError, "anima_block_heads512_fast_v1"):
                runtime._resident_blocks(session)
            write_stage("heads512_fast", 512)
            (root / "heads512_fast" / "aie.elf").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity"):
                runtime._resident_blocks(session)
            self.assertIsNone(session._resident_blocks)

    def test_fast_denoise_selects_all_six_kernels_alongside_norm_and_qkv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fast = root / "fast"
            projections = {}
            for name in ("in", "out", "attn-out", "qkv-self", "qkv-cross"):
                path = root / name
                path.mkdir()
                (path / "aie.elf").write_bytes(b"gemm")
                (path / "manifest.json").write_text(json.dumps({
                    "shapes": air_block.qkv_shapes(name == "qkv-self"), "elf_kernel_name": name,
                    "elf_sha256": hashlib.sha256(b"gemm").hexdigest(),
                }), encoding="utf-8")
                projections["l1k64/" + name] = path

            def artifact(path, kind, width, symbol, rows):
                return str(path / "aie.elf"), symbol

            with patch.object(air_block, "_artifact", side_effect=artifact):
                kernels = air_block._artifacts(root, projections, root / "norm_fast", root / "qkv", fast)
            self.assertEqual(Path(kernels["norm"][0]).parent, root / "norm_fast")
            self.assertEqual(Path(kernels["heads512"][0]).parent, root / "qkv" / "heads512_fast")
            self.assertEqual(Path(kernels["av"][0]).parent, root / "av")
            device, _, _, _ = self._air_device(28)
            device.xrt.elf = lambda path: path
            device.xrt.hw_context = Mock()
            device.xrt.ext.kernel = lambda context, symbol: symbol
            with patch.object(air_denoise, "_artifact", side_effect=artifact):
                AIRDenoise(root, device, fast_denoise_dir=fast)
            kernels.update({name: (elf, symbol) for name, (elf, _, symbol) in device.kernels.items()})
            selected = {key: symbol for key, (path, symbol) in kernels.items() if Path(path).parent.parent == fast}
            self.assertEqual(selected, {
                "mlp": "main:anima_mlp_fast", "residual": "main:anima_residual_fast",
                "denoise.patch0": "main:anima_patch0_fast", "denoise.patch1": "main:anima_patch1_fast",
                "denoise.flinear0": "main:anima_flinear0_fast", "denoise.flinear1": "main:anima_flinear1_fast",
            })
            self.assertEqual(Path(kernels["denoise.update"][0]).parent, root / "update")

            steps = root / "steps"
            device.fast_steps_dir = steps
            with patch.object(air_block, "_artifact", side_effect=artifact), \
                    patch.object(air_denoise, "_artifact", side_effect=artifact):
                kernels = air_block._artifacts(root, projections, fast_denoise_dir=fast, fast_steps_dir=steps)
                AIRDenoise(root, device, fast_denoise_dir=fast)
            kernels.update({name: (elf, symbol) for name, (elf, _, symbol) in device.kernels.items()})
            selected = {key: symbol for key, (path, symbol) in kernels.items() if Path(path).parent.parent == steps}
            self.assertEqual(selected, {
                "av": "main:anima_av_fast", "down": "main:anima_down_4", "up": "main:anima_up_4",
                "denoise.tlin1": "main:anima_tlin1_4", "denoise.tlin2": "main:anima_tlin2_4",
                "denoise.adown": "main:anima_adown_4", "denoise.aup": "main:anima_aup_4",
                "denoise.fnorm": "main:anima_fnorm_fast",
            })
            self.assertEqual(Path(kernels["denoise.patch0"][0]).parent, fast / "patch0_fast")

    def test_loader_presets_require_installed_kernels_and_do_not_change_global_hooks(self):
        with patch("anima_xdna_poc.int8_runtime._runtime", None), self.assertRaisesRegex(RuntimeError, "INT8/AIR"):
            loader_denoise_runner(fast=True)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory) / "air-denoise-512"
            (root / "chain").mkdir(parents=True)
            (root / "denoise").mkdir()
            with (
                patch("anima_xdna_poc.int8_runtime.FusedMiddle"),
                patch("anima_xdna_poc.int8_runtime.FusedIO"),
                patch("anima_xdna_poc.int8_runtime.FusedQK"),
                patch("anima_xdna_poc.int8_runtime.FusedAttention"),
            ):
                runtime = OptimizedInt8Runtime({"l1k64/in": Path(directory) / "profile" / "in"})
            runtime._model_wrapper = Mock()
            runtime.int8_runners["in"] = runner = Mock()
            runtime.int8_scales["in"] = object()
            with (
                patch("anima_xdna_poc.int8_runtime._runtime", runtime),
                patch("anima_xdna_poc.int8_runtime.AIRBlock") as factory,
                patch.object(air_denoise, "AIRDenoise") as loop,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "fast"):
                    loader_denoise_runner(fast=True)
                reference = loader_denoise_runner(fast=False)
                (root / "fast").mkdir()
                fast = loader_denoise_runner(fast=True)
                loop.return_value.run.return_value = SimpleNamespace(blocks=(), stages=())
                for call, selected in ((fast, root / "fast"), (reference, None)):
                    session = SimpleNamespace(_resident_blocks=None, _packed_cache=Mock(), _air_attention=Mock())
                    factory.return_value.denoise = None
                    with patch("anima_xdna_poc.int8_runtime.atexit.register"):
                        call(session, Mock())
                    self.assertEqual(factory.call_args.args[0], root / "chain")
                    self.assertEqual(factory.call_args.kwargs.get("fast_steps_dir"), selected)
                    loop.assert_called_with(root / "denoise", factory.return_value, fast_denoise_dir=selected)
                runner.close.assert_called_once()
                self.assertFalse(runtime.int8_scales)
                self.assertIsNone(chain.run_resident_denoise)
                self.assertIsNone(chain.run_resident_chain)

    def test_fast_steps_rejects_reference_weight_layout_before_xrt(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(air_block, "_SHAPES", {"down": (128, 2048)}):
            stage = Path(directory) / "down_4"
            stage.mkdir()
            (stage / "manifest.json").write_text(json.dumps({
                "kind": "anima_denoise_down_4_v1", "shape": [128, 2048], "kernel": "main:anima_down_4",
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "anima_denoise_down_4_v1"):
                AIRBlock(directory, {}, fast_steps_dir=directory)

    def test_fast_denoise_rejects_old_patch_layout_and_incomplete_pair_before_xrt(self):
        shapes = {name: air_denoise._SHAPES[name] for name in ("patch0", "patch1")}
        with tempfile.TemporaryDirectory() as directory, patch.object(air_denoise, "_SHAPES", shapes):
            root = Path(directory)
            stage = root / "patch0_fast"
            stage.mkdir()
            (stage / "aie.elf").write_bytes(b"patch")
            device = Mock(fast_steps_dir=None)
            for shape, error, message in (([8, 8704], ValueError, "Incompatible"),
                                          ([2048, 8192], FileNotFoundError, "patch1_fast")):
                (stage / "manifest.json").write_text(json.dumps({
                    "kind": "anima_denoise_patch0_fast_v1", "shape": shape, "kernel": "main:anima_patch0_fast",
                    "elf_sha256": hashlib.sha256(b"patch").hexdigest(),
                }), encoding="utf-8")
                with self.assertRaisesRegex(error, message):
                    AIRDenoise(root / "reference", device, fast_denoise_dir=root)
            device.xrt.elf.assert_not_called()

    def test_vector_gelu_lookup_reads_both_banks_for_every_signed_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gelu.h"
            write_table(path, vector=True)
            table = [int(x) for x in path.read_text(encoding="ascii").split("{")[1].split("}")[0].split(",")]
        bits = torch.arange(0x3a80, 0x4100, dtype=torch.int32)
        x = torch.cat((bits, bits | 0x8000)).to(torch.int16).view(torch.bfloat16)
        expected = torch.nn.functional.gelu(x).view(torch.uint16).tolist()
        for bank in (0, 1):
            # vldb.4x16 uses a 256-bit bank word, not the 128-bit AIE2 layout.
            actual = [table[(i // 16) * 32 + bank * 16 + i % 16] for i in range(len(expected))]
            self.assertEqual(actual, expected)

    def test_air_block_checks_stage_shape_and_digest_before_opening_xrt(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory) / "silu"
            stage.mkdir()
            (stage / "aie.elf").write_bytes(b"changed")
            for rows, error in ((1024, "Incompatible"), (8, "integrity")):
                (stage / "manifest.json").write_text(json.dumps({
                    "kind": "anima_block_silu_v1", "shape": [rows, 128], "kernel": "main:anima_silu",
                    "elf_sha256": hashlib.sha256(b"original").hexdigest(),
                }), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    AIRBlock(directory, {})

    def test_air_block_invalidates_resident_weights_on_failed_replacement(self):
        device = AIRBlock.__new__(AIRBlock)
        device.weight_key = ("old", 1)
        device.weights = [{}]
        cache = Mock(spec=Int8WeightCache)
        cache.manifest = {"cache_key": "new"}
        cache.read.side_effect = [(torch.zeros(256, 2048, dtype=torch.bfloat16),), (torch.zeros(1),)]
        device._upload = Mock(return_value=1)
        with self.assertRaisesRegex(UnsupportedTensor, "AdaLN"):
            device._weights(cache, 1, None)
        device._upload.assert_called_once()
        self.assertIsNone(device.weight_key)

    def test_air_block_routes_only_block_zero_and_never_retries_on_cpu(self):
        runtime = self._tiled_runtime()
        runtime.reset()
        runtime._originals = runtime.air_mlp = None
        runtime.air_chain_dir = ""
        runtime.air_block = Mock()
        inputs = SimpleNamespace(hidden_states=torch.empty(1, 1024, 1))
        options = dict(packed_cache=object(), attention_runner=object())
        result = block.BlockResult(inputs.hidden_states, ())
        runtime.air_block.run.return_value = result
        with patch.object(chain, "run_xdna_block", return_value=result) as hybrid:
            runtime.install()
            try:
                chain.run_xdna_block(None, None, inputs, block_index=0, **options)
                runtime.air_block.run.assert_called_once_with(inputs, options["packed_cache"], options["attention_runner"])
                chain.run_xdna_block(None, None, inputs, block_index=1, **options)
                runtime.air_block.run.side_effect = UnsupportedTensor("missing cache")
                with self.assertRaisesRegex(UnsupportedTensor, "missing cache"):
                    chain.run_xdna_block(None, None, inputs, block_index=0, **options)
                self.assertIsNone(runtime.current)
                hybrid.assert_called_once_with(None, None, inputs, block_index=1, **options)
            finally:
                runtime.uninstall()

    def test_air_block_rejects_unsupported_inputs_before_allocating(self):
        device = AIRBlock.__new__(AIRBlock)
        cache = Mock(spec=Int8WeightCache)
        inputs = SimpleNamespace(attention_mask=None, image_rotary_emb=None)
        with self.assertRaisesRegex(UnsupportedTensor, "verified"):
            device.run(inputs, object(), object())
        with self.assertRaisesRegex(UnsupportedTensor, "cosine"):
            device.run(inputs, cache, object())
        inputs.image_rotary_emb = (None, None)
        inputs.attention_mask = torch.ones(1)
        with self.assertRaisesRegex(UnsupportedTensor, "unmasked"):
            device.run(inputs, cache, object())
        inputs.attention_mask = None
        inputs.encoder_hidden_states = inputs.embedded_timestep = inputs.temb = None
        for hidden in (torch.empty(1, 1024, 2048), torch.empty(1, 512, 2048, dtype=torch.bfloat16)):
            inputs.hidden_states = hidden
            with self.assertRaisesRegex(UnsupportedTensor, "bfloat16"):
                device.run(inputs, cache, object())

    def _air_device(self, count):
        events = []

        class Buffer:
            def __init__(self, device, size):
                self.size = lambda: size
                self.storage = None

            def sync(self, direction):
                events.append((direction, self))

            def map(self):
                if self.storage is None:
                    self.storage = bytearray(self.size())
                return self.storage

        def job(kernel):
            args = {}
            return SimpleNamespace(set_arg=args.__setitem__, start=lambda: events.append(("start", kernel)),
                                   wait2=lambda: events.append(("done", list(args.values()))))

        device = AIRBlock.__new__(AIRBlock)
        device.device = object()
        def view(parent, size, offset):
            self.assertLessEqual(offset + size, parent.size())
            return SimpleNamespace(parent=parent, size=lambda: size, offset=offset)

        device.xrt = SimpleNamespace(ext=SimpleNamespace(bo=Buffer), bo=view, run=job, xclBOSyncDirection=SimpleNamespace(
            XCL_BO_SYNC_BO_TO_DEVICE="upload", XCL_BO_SYNC_BO_FROM_DEVICE="download"))
        device.kernels = defaultdict(lambda: (None, None, object()))
        device.buffers = {}
        device.weights = [defaultdict(object) for _ in range(count)]
        cache = Mock(spec=Int8WeightCache)
        cache.manifest = {"cache_key": "warm"}
        device.weight_key = ("warm", count)
        inputs = block.BlockInputs(
            torch.zeros(1, 1024, 2048, dtype=torch.bfloat16), torch.zeros(1, 512, 1024, dtype=torch.bfloat16),
            torch.zeros(1, 2048, dtype=torch.bfloat16), torch.zeros(1, 6144, dtype=torch.bfloat16),
            (torch.ones(1024, 128), torch.zeros(1024, 128)))
        return device, inputs, cache, events

    def test_air_chain_no_intermediate_sync_and_correct_weights(self):
        device, inputs, cache, events = self._air_device(28)
        interrupt = Mock()
        result = device.run_chain(inputs, cache, Mock(), interrupt)
        self.assertEqual(interrupt.call_count, 28)
        cache.read.assert_not_called()
        self.assertEqual(result.dispatch_count, 814)
        self.assertEqual([event for event, _ in events], ["upload"] * 5 + ["start", "done"] * 814 + ["download"])
        calls = iter(a for event, a in events if event == "done")
        previous = device.buffers["hidden"]
        self.assertEqual(len(result.blocks), 28)
        for i, profile in enumerate(result.blocks):
            args = {m.name: next(calls) for m in profile.result.metrics if m.dispatches}
            self.assertIs(args["norm1.layer_norm_modulation"][0], previous)
            self.assertIs(args["norm1.down"][0], device.weights[i]["norm1.linear_1.weight"])
            self.assertIs(args["attn2.qkv_chain"][4], device.weights[i]["attn2.to_k"])
            self.assertIs(args["ff.proj_out"][1], device.weights[i]["ff.net.2"])
            self.assertIs(args["ff.gated_residual"][2], device.weights[i]["ff.net.2.scale"])
            previous = args["ff.gated_residual"][-1]
            self.assertIs(previous, device.buffers["hidden" if i % 2 else "skip"])
        self.assertIs(previous, events[-1][1])
        self.assertIs(result.blocks[-1].result.output, result.output)
        self.assertEqual(sum(m.h2d_bytes for p in result.blocks for m in p.result.metrics), 6307840)
        self.assertEqual(sum(m.d2h_bytes for p in result.blocks for m in p.result.metrics), 4194304)

    def test_resident_chain_reuses_only_fully_populated_weights(self):
        device, inputs, cache, events = self._air_device(28)
        cache.manifest["cache_key"] = "replaced"
        device._populate = Mock(return_value=1024)
        interrupt = Mock(side_effect=[None, InterruptedError()])
        with self.assertRaises(InterruptedError):
            device.run_chain(inputs, cache, Mock(), interrupt)
        self.assertIsNone(device.weight_key)
        self.assertFalse(events)
        device._populate.reset_mock()
        self.assertEqual(device._weights(cache, 28, None), 28 * 1024)
        self.assertEqual(device._weights(cache, 28, None), 0)
        self.assertEqual([c.args[1] for c in device._populate.call_args_list], list(range(28)))
        self.assertEqual(len({id(pool) for pool in device.weights}), 28)
        device.close()
        self.assertFalse(device.weights)
        self.assertIsNone(device.weight_key)

    def test_resident_chain_hook_bypasses_hybrid_and_releases_on_suspend(self):
        with patch.dict(os.environ, {"ANIMA_XDNA_AIR_CHAIN_DIR": "chain"}, clear=True):
            runtime = OptimizedInt8Runtime({})
        session = chain.AnimaXDNAChainRuntime.__new__(chain.AnimaXDNAChainRuntime)
        session._session = SimpleNamespace(__exit__=Mock())
        session._resident_blocks = None
        session._air_attention = Mock()
        session._packed_cache = Mock(spec=Int8WeightCache)
        session.config = object()
        session._fixture_captured = True
        session.weight_cache_enabled = True
        inputs = SimpleNamespace(hidden_states=torch.empty(1, 1024, 1))
        with patch("anima_xdna_poc.int8_runtime.AIRBlock") as factory, patch.object(chain, "run_xdna_block") as hybrid:
            runtime.install()
            try:
                with self.assertRaisesRegex(UnsupportedTensor, "partial"):
                    session.run_range(inputs, 1, 28)
                with self.assertRaisesRegex(UnsupportedTensor, "validation"):
                    session.validate_range(inputs)
                factory.assert_not_called()
                factory.return_value.run_chain.return_value = chain.ChainResult(inputs.hidden_states, ())
                session.run_range(inputs)
                factory.return_value.run_chain.side_effect = InterruptedError()
                with self.assertRaises(InterruptedError):
                    session.run_range(inputs)
                factory.assert_called_once_with("chain", {}, fast_norm_dir="", fast_qkv_dir="", fast_denoise_dir="",
                                                fast_steps_dir="")
                hybrid.assert_not_called()
            finally:
                session.close_session()
                runtime.close()
            factory.return_value.close.assert_called_once()
            self.assertIsNone(session._resident_blocks)
            self.assertIsNone(chain.run_resident_chain)

    def test_air_block_keeps_intermediates_on_device(self):
        device, inputs, cache, events = self._air_device(1)
        result = device.run(inputs, cache, Mock())
        cache.read.assert_not_called()
        self.assertEqual([event for event, _ in events], ["upload"] * 5 + ["start", "done"] * 31 + ["download"])
        calls = dict(zip((m.name for m in result.metrics if m.dispatches), (a for e, a in events if e == "done")))
        self.assertIs(calls["attn1.qkv_chain"][2], calls["attn1.q_prepare"][0])
        self.assertIs(calls["attn2.context_quantize"][1], calls["attn2.qkv_chain"][3])
        for prefix, next_norm in (("attn1", "norm2"), ("attn2", "norm3")):
            attention = calls[prefix + ".air_attention"]
            self.assertEqual(attention[:3], [calls[f"{prefix}.{p}_prepare"][-1] for p in "qkv"])
            self.assertIs(attention[-1], calls[prefix + ".av_layout_quantize"][0])
            self.assertIs(calls[prefix + ".gated_residual"][-1], calls[next_norm + ".layer_norm_modulation"][0])
        self.assertIs(calls["ff.air_gelu"][-2], calls["ff.proj_out"][0])
        self.assertIs(calls["ff.air_gelu"][-1], calls["ff.gated_residual"][1])
        self.assertIs(calls["norm3.up"][-1], calls["ff.gated_residual"][3])
        self.assertIs(events[-1][1], calls["ff.gated_residual"][-1])
        self.assertEqual(sum(m.d2h_bytes for m in result.metrics), 4 << 20)
        events[-1][1].map()[0] = 1
        self.assertEqual(result.output[0, 0, 0].item(), 0)

    def test_air_mlp_checks_both_artifacts_before_opening_xrt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            residual = root / "residual"
            residual.mkdir()
            for path, kind, width, name in (
                (root, "anima_mlp_i32_bf16_i8_v1", 8192, "main:anima_mlp"),
                (residual, "anima_residual_i32_bf16_v1", 2048, "main:anima_residual"),
            ):
                (path / "aie.elf").write_bytes(b"original")
                (path / "manifest.json").write_text(json.dumps({
                    "kind": kind, "shape": [1024, width], "kernel": name,
                    "elf_sha256": hashlib.sha256(b"original").hexdigest(),
                }), encoding="utf-8")
            (residual / "aie.elf").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity"):
                AIRMLP(root)
            (root / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                AIRMLP(root)

    def test_air_feed_forward_keeps_both_accumulators_values_and_scales_on_device(self):
        def bo(size):
            return SimpleNamespace(size=lambda: size)

        runtime = self._tiled_runtime()
        first, last = Mock(), Mock()
        acc, values, result = bo(32 << 20), bo(8 << 20), bo(8 << 20)
        first.finish_device.return_value = (acc, _PROFILE)
        last.finish_device.return_value = (result, _PROFILE)
        sw_in, sw_out = object(), object()
        runtime.mlp_projection = Mock(side_effect=[
            (first, "in", "w1", "y1", sw_in), (last, "out", "w2", "y2", sw_out)])
        air = runtime.air_mlp = SimpleNamespace(
            rows=bo(4096), weights=bo(32768), scales=bo(4096), modulation=bo(12288),
            hidden=bo(4 << 20), output=bo(4 << 20), residual=Mock())
        air.run = Mock(return_value=(values, air.scales))
        activation = QuantizedActivation(torch.zeros(1, dtype=torch.int8), object())
        execution = SimpleNamespace(metrics=[])
        gate, hidden = object(), object()
        updated = runtime.air_feed_forward(execution, activation, gate, hidden)
        self.assertIs(updated, air.residual.return_value)
        air.run.assert_called_once_with(acc, activation.scales, sw_in)
        self.assertIs(last.start.call_args.kwargs["bound_input"], values)
        air.residual.assert_called_once_with(result, air.scales, sw_out, gate, hidden, reuse_hidden=True)
        first.finish.assert_not_called()
        last.finish.assert_not_called()
        self.assertEqual([(m.name, m.d2h_bytes) for m in execution.metrics], [
            ("ff.proj_in", 0), ("ff.air_gelu", 0), ("ff.proj_out", 0), ("ff.gated_residual", 4 << 20)])
        self.assertEqual(execution.metrics[-1].h2d_bytes, air.modulation.size())

    def test_air_attention_reads_back_projection_only_for_boundary_checks(self):
        runtime = self._tiled_runtime()
        runtime.air_mlp = Mock()
        runner = Mock()
        output = object()
        runner.start.return_value = {"output_bo": output}
        runner.finish.return_value = (torch.zeros(1, dtype=torch.int32).numpy(), _PROFILE)
        runner.finish_device.return_value = (output, _PROFILE)
        runtime.int8_runners = {"l1k64/attn-out": runner}
        runtime.int8_templates = {"l1k64/attn-out": (object(), object())}
        runtime.attention_weight = Mock(return_value=("key", [object()], [object()]))
        runtime.check_projection = Mock()
        activation = QuantizedActivation(torch.zeros(1, dtype=torch.int8), object())
        for verify in (True, False):
            runtime.verify_attention = verify
            attended, _ = runtime.attention_out("attn1", activation)
            self.assertIs(attended.device_value, output)
            self.assertEqual(attended.value is not None, verify)
        runner.finish.assert_called_once()
        runner.finish_device.assert_called_once()
        runtime.check_projection.assert_called_once()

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

    @staticmethod
    def _denoise_plan(**changes):
        values = dict(
            noise=torch.zeros(LATENT_SHAPE), latent=torch.zeros(LATENT_SHAPE),
            latent_mean=torch.zeros(1, 16, 1, 1, 1), latent_std=torch.ones(1, 16, 1, 1, 1),
            sigmas=torch.tensor([1.0, 0.5, 0.0]), context=torch.zeros(1, 512, 1024, dtype=torch.bfloat16),
            rope=(torch.ones(1024, 128), torch.zeros(1024, 128)),
            weights={name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in HOST_WEIGHTS.items()},
        )
        values.update(changes)
        return DenoisePlan(**values)

    def test_denoise_plan_requires_a_flow_schedule_ending_at_zero(self):
        validate_plan(self._denoise_plan())
        for sigmas in ([1.0, 0.5, 0.1], [1.5, 0.5, 0.0], [1.0, 1.0, 0.0], [1.0]):
            with self.assertRaisesRegex(UnsupportedTensor, "sigma"):
                validate_plan(self._denoise_plan(sigmas=torch.tensor(sigmas)))
        weights = {name: torch.zeros(shape, dtype=torch.bfloat16)
                   for name, shape in HOST_WEIGHTS.items() if name != "final_layer.linear.weight"}
        with self.assertRaisesRegex(UnsupportedTensor, "pre/post"):
            validate_plan(self._denoise_plan(weights=weights))
        with self.assertRaisesRegex(UnsupportedTensor, "sinusoidal"):
            validate_plan(self._denoise_plan(sinusoids=torch.zeros(3, 2048)))
        for invalid in (torch.ones(16), torch.zeros(1, 16, 1, 1, 1), torch.full((1, 16, 1, 1, 1), torch.nan)):
            with self.assertRaisesRegex(UnsupportedTensor, "latent std"):
                validate_plan(self._denoise_plan(latent_std=invalid))

    def test_denoise_loop_uploads_once_and_downloads_only_callbacks(self):
        device, _, cache, events = self._air_device(28)
        kernels = defaultdict(object)
        device.xrt.elf = lambda path: path
        device.xrt.hw_context = Mock(side_effect=lambda dev, elf: object())
        device.xrt.ext.kernel = lambda context, symbol: kernels[symbol]
        with patch("anima_xdna_poc.air_denoise._artifact",
                   side_effect=lambda path, kind, width, symbol, rows: (path, symbol)):
            loop = AIRDenoise("denoise", device)
        seen = []
        plan = self._denoise_plan(callback=lambda i, x0, x, total: seen.append((i, total, x0.shape, x.shape)))
        interrupt = Mock()
        result = loop.run(plan, cache, Mock(), interrupt)
        starts = [i for i, (event, _) in enumerate(events) if event == "start"]
        self.assertLess(max(i for i, (event, _) in enumerate(events) if event == "upload"), starts[0])
        self.assertEqual(len(starts), 2 * (28 * 29 + 13) + 5)
        self.assertEqual(interrupt.call_count, 2 * 29)
        self.assertEqual(seen, [(i, 2, LATENT_SHAPE, LATENT_SHAPE) for i in range(2)])
        calls = [(events[i][1], events[i + 1][1]) for i in starts]
        check, = [args for k, args in calls if k is kernels["main:anima_nonzero"]]
        before, after = [args for k, args in calls if k is kernels["main:anima_latent"]]
        ingest, = [args for k, args in calls if k is kernels["main:anima_ingest"]]
        self.assertIs(check[0], device.buffers["denoise.latent"])
        self.assertIs(before[0], check[0])
        self.assertIs(before[2], check[1])
        self.assertIs(ingest[1], before[3])
        for args, direction in ((before, 0), (after, 1)):
            params = torch.frombuffer(args[1].map(), dtype=torch.float32).view(16, 4)
            self.assertTrue((params[:, 2] == direction).all())
        updates = [args for k, args in calls if k is kernels["main:anima_update"]]
        # The next step reads the Euler result in place; nothing returns through the host.
        for part in range(2):
            patches = [args for k, args in calls if k is kernels[f"main:anima_patch{part}"]]
            projections = [args for k, args in calls if k is kernels[f"main:anima_flinear{part}"]]
            self.assertIs(patches[1][1], updates[0][3])
            self.assertIs(projections[1][2], updates[1][1])
        self.assertIs(updates[1][0], updates[0][3])
        self.assertEqual([event for event, _ in events].count("download"), 5)
        self.assertIs(after[0], updates[1][3])
        self.assertIsNot(after[0], after[3])
        self.assertIs(events[-1][1], after[3])
        self.assertEqual(result.samples.shape, LATENT_SHAPE)
        host = sum(t.nbytes for t in plan.weights.values())
        self.assertEqual(result.stages[0].weight_population_bytes, host)
        events.clear()
        again = loop.run(self._denoise_plan(sigmas=torch.tensor([0.75, 0.0]), latent=torch.ones(LATENT_SHAPE)),
                         cache, Mock(), Mock())
        self.assertEqual(again.stages[0].weight_population_bytes, 0)
        self.assertEqual([event for event, _ in events].count("download"), 1)
        self.assertEqual(events[-1], ("download", events[-2][1][-1]))

    def _four_step_loop(self):
        device, _, cache, events = self._air_device(28)
        device.fast_steps_dir = "steps"
        device.xrt.elf = lambda path: path
        device.xrt.hw_context = lambda dev, elf: object()
        device.xrt.ext.kernel = lambda context, symbol: symbol
        with patch.object(air_denoise, "_artifact", side_effect=lambda path, kind, width, symbol, rows: (path, symbol)):
            device.denoise = AIRDenoise("denoise", device)
        plan = self._denoise_plan(sigmas=torch.tensor([1., 0.9, 0.75, 0.5, 0.]))
        return device.denoise, plan, cache, events

    def test_four_step_gemms_share_weights_and_bind_distinct_modulation_rows(self):
        loop, plan, cache, events = self._four_step_loop()
        device = loop.block
        result = loop.run(plan, cache, Mock(), Mock())
        self.assertFalse(result.time_cache_hit)
        self.assertEqual(len(result.blocks), 112)
        self.assertEqual(sum(bo.size() for bo in loop.modulations.values()), 4 * 1024**2)
        self.assertEqual([e for e, _ in events].count("download"), 1)
        calls = defaultdict(list)
        for i, (event, kernel) in enumerate(events):
            if event == "start":
                calls[kernel].append(events[i + 1][1])
        for name in ("tlin1", "tlin2", "adown", "aup"):
            self.assertEqual(len(calls[f"main:anima_{name}_4"]), 1)
        down, up, norm, residual = (calls[device.kernels[k][2]] for k in ("down", "up", "norm", "residual"))
        self.assertEqual((len(down), len(up), len(norm), len(residual)), (84, 84, 336, 336))
        self.assertEqual(len({id(args[-1]) for args in up}), 84)
        for i, args in enumerate(norm):
            step, panel = divmod(i, 84)
            index, prefix = divmod(panel, 3)
            weights = device.weights[index]
            self.assertIs(down[panel][0], weights[f"norm{prefix + 1}.linear_1.weight"])
            self.assertIs(up[panel][0], weights[f"norm{prefix + 1}.linear_2.weight"])
            self.assertIs(args[1].parent, up[panel][-1])
            self.assertEqual(args[1].offset, step * 12288)
            self.assertIs(args[1], residual[i][3])
        final = calls["main:anima_aup_4"][0][-1]
        self.assertEqual([args[1].offset for args in calls["main:anima_fnorm_fast"]], [i * 16384 for i in range(4)])
        self.assertTrue(all(args[1].parent is final for args in calls["main:anima_fnorm_fast"]))
        events.clear()
        changed = replace(plan, noise=plan.noise + 1, context=plan.context + 1, latent=plan.latent + 1)
        again = loop.run(changed, cache, Mock(), Mock())
        self.assertTrue(again.time_cache_hit)
        self.assertEqual([e for e, _ in events].count("download"), 1)
        self.assertEqual([e for e, _ in events].count("start"), 2605)
        self.assertFalse(any(m.name in ("chain.silu", "denoise.sinusoid", "denoise.t_norm", "denoise.t_linear_1",
                                        "denoise.t_linear_2", "denoise.final_adaln_down", "denoise.final_adaln_up")
                             for m in again.stages))
        self.assertFalse(any(m.name.endswith((".up", ".down")) for p in again.blocks for m in p.result.metrics))
        device.close()
        self.assertFalse(loop.modulations)
        self.assertIsNone(loop.schedule_key)

    def test_fast_schedule_pads_time_rows_but_not_euler_steps(self):
        loop, plan, cache, events = self._four_step_loop()
        device = loop.block
        for steps in (1, 3, 5, 6, 8):
            with self.subTest(steps=steps):
                events.clear()
                seen = []
                current = replace(plan, sigmas=torch.linspace(1., 0., steps + 1),
                                  callback=lambda i, x0, x, total: seen.append((i, total)))
                result = loop.run(current, cache, Mock(), lambda: None)
                self.assertFalse(result.time_cache_hit)
                self.assertEqual(seen, [(i, steps) for i in range(steps)])
                self.assertEqual(len(result.blocks), 28 * steps)
                self.assertEqual(len(result.step_ms), steps)
                calls = defaultdict(list)
                for i, (event, kernel) in enumerate(events):
                    if event == "start":
                        calls[kernel].append(events[i + 1][1])
                updates = calls["main:anima_update"]
                self.assertEqual(len(updates), steps)
                for i, args in enumerate(updates):
                    pair = torch.frombuffer(args[2].map(), dtype=torch.float32, count=2)
                    self.assertTrue(torch.equal(pair, current.sigmas[i:i + 2]))
                    if i:
                        self.assertIs(args[0], updates[i - 1][3])
                features = calls["main:anima_sinusoid"]
                self.assertEqual(len(features), 4 * ((steps + 3) // 4))
                for i, args in enumerate(features):
                    self.assertIs(args[1], updates[min(i, steps - 1)][2])
                    self.assertEqual(args[2].offset, i % 4 * 8192)
                finals = calls["main:anima_aup_4"]
                up = calls[device.kernels["up"][2]]
                norm = calls[device.kernels["norm"][2]]
                self.assertEqual(len(finals), (steps + 3) // 4)
                self.assertEqual(len({id(args[-1]) for args in up}), 84 * len(finals))
                for i, args in enumerate(calls["main:anima_fnorm_fast"]):
                    group, row = divmod(i, 4)
                    self.assertIs(args[1].parent, finals[group][-1])
                    self.assertEqual(args[1].offset, row * 16384)
                    for panel in range(84):
                        value = norm[i * 84 + panel][1]
                        self.assertIs(value.parent, up[group * 84 + panel][-1])
                        self.assertEqual(value.offset, row * 12288)
        events.clear()
        hit = loop.run(replace(current, callback=None), cache, Mock(), lambda: None)
        self.assertTrue(hit.time_cache_hit)
        self.assertNotIn(("start", "main:anima_aup_4"), events)
        self.assertEqual(sum(event == "download" for event, _ in events), 1)
        changed = current.sigmas.clone()
        changed[6] -= 0.01
        self.assertFalse(loop.run(replace(current, sigmas=changed), cache, Mock(), lambda: None).time_cache_hit)

    def test_fast_long_schedule_streams_groups_and_does_not_reuse_overwritten_rows(self):
        loop, plan, cache, events = self._four_step_loop()
        host = torch.arange(5 * 2048, dtype=torch.float32).view(5, 2048)
        longer = replace(plan, sigmas=torch.linspace(1., 0., 6), sinusoids=host)
        loop.run(plan, cache, Mock(), lambda: None)
        with patch.object(air_denoise, "_MAX_CACHED_STEPS", 4):
            for _ in range(2):
                events.clear()
                result = loop.run(longer, cache, Mock(), lambda: None)
                self.assertIsNone(result.time_cache_hit)
                starts = [k for event, k in events if event == "start"]
                self.assertEqual([k for k in starts if k in ("main:anima_tlin1_4", "main:anima_update")],
                                 ["main:anima_tlin1_4"] + ["main:anima_update"] * 4
                                 + ["main:anima_tlin1_4", "main:anima_update"])
                groups = [events[i + 1][1][1] for i, entry in enumerate(events)
                          if entry == ("start", "main:anima_tlin1_4")]
                for bo, expected in zip(groups, (host[:4], host[4:].expand(4, -1))):
                    self.assertTrue(torch.equal(torch.frombuffer(bo.map(), dtype=torch.float32).view(4, -1), expected))
                self.assertEqual(sum(bo.size() for bo in loop.modulations.values()), 4 * 1024**2)
        self.assertFalse(loop.run(plan, cache, Mock(), lambda: None).time_cache_hit)

    def test_four_step_cache_invalidates_exact_inputs_and_interrupted_replacement(self):
        loop, plan, cache, events = self._four_step_loop()

        def run(p, interrupt=lambda: None):
            events.clear()
            return loop.run(p, cache, Mock(), interrupt).time_cache_hit

        self.assertFalse(run(plan))
        self.assertTrue(run(replace(plan, sigmas=plan.sigmas.clone())))
        alternate = replace(plan, sigmas=plan.sigmas.clone())
        alternate.sigmas.view(torch.int32)[1] -= 1
        with self.assertRaises(InterruptedError):
            run(alternate, Mock(side_effect=[None] * 5 + [InterruptedError()]))
        self.assertIsNone(loop.schedule_key)
        self.assertFalse(run(plan))
        self.assertFalse(run(alternate))
        self.assertFalse(run(plan))
        plan.weights["t_embedding_norm.weight"][0] = 1
        self.assertFalse(run(plan))
        cache.manifest["cache_key"] = "new-model"
        keys = tuple(loop.block.weights[0])

        def reload_weights(cache, index, pool):
            pool.update({name: object() for name in keys})
            return 1

        with patch.object(loop.block, "_populate", side_effect=reload_weights) as populate:
            self.assertFalse(run(plan))
            self.assertEqual(populate.call_count, 28)
        host = replace(plan, sinusoids=torch.zeros(4, 2048))
        self.assertFalse(run(host))
        self.assertTrue(run(host))
        host.sinusoids[2, 4] = 1
        self.assertFalse(run(host))
        self.assertFalse(run(plan))

    def test_denoise_requires_resident_chain_and_restores_hooks(self):
        for name in ("DENOISE", "STEPS"):
            with patch.dict(os.environ, {"ANIMA_XDNA_AIR_CHAIN_DIR": "chain", f"ANIMA_XDNA_AIR_FAST_{name}_DIR": "fast"},
                            clear=True), self.assertRaisesRegex(ValueError, "requires ANIMA_XDNA_AIR_DENOISE_DIR"):
                OptimizedInt8Runtime({})
        env = {"ANIMA_XDNA_AIR_DENOISE_DIR": "den"}
        with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, "CHAIN_DIR"):
            OptimizedInt8Runtime({})
        env["ANIMA_XDNA_AIR_CHAIN_DIR"] = "chain"
        with patch.dict(os.environ, {**env, "ANIMA_XDNA_AIR_DENOISE_SINUSOID": "cpu"}, clear=True):
            with self.assertRaisesRegex(ValueError, "'npu' or 'host'"):
                OptimizedInt8Runtime({})
        with patch.dict(os.environ, {**env, "ANIMA_XDNA_AIR_DENOISE_SINUSOID": "host"}, clear=True):
            runtime = OptimizedInt8Runtime({})
        runtime.install()
        try:
            self.assertEqual(chain.run_resident_denoise, runtime._run_resident_denoise)
            self.assertEqual(chain.denoise_sinusoid, "host")
            with self.assertRaisesRegex(UnsupportedTensor, "no hybrid forward fallback"):
                runtime._model_wrapper.SharedRuntime.forward(Mock())
        finally:
            runtime.close()
        self.assertIsNone(chain.run_resident_denoise)
        self.assertEqual(chain.denoise_sinusoid, "npu")


if __name__ == "__main__":
    unittest.main()
