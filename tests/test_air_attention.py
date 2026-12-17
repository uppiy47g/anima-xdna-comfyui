import importlib.util
import json
import hashlib
import os
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import torch

from examples.air_attention import AIRAttention, AttentionShape, build_module
from anima_xdna_poc.air_attention import AIRAttentionBackend
from anima_xdna_poc.block import _BlockExecution
from anima_xdna_poc.chain import AnimaXDNAChainRuntime
from anima_xdna_poc.errors import UnsupportedTensor


class AIRAttentionTests(unittest.TestCase):
    def test_live_deployment_keeps_quality_and_timing_limits_explicit(self):
        root = Path(__file__).resolve().parents[1]
        live = json.loads(
            (root / "docs" / "evidence" / "air-attention-live-deployment.json").read_text()
        )
        measured = json.loads(
            (root / "docs" / "evidence" / "air-attention-model-probe.json").read_text()
        )
        air_capture = next(c for c in measured["captures"] if c["mode"] == "air_attention")
        self.assertEqual(live["attention_backend"], "air_experimental")
        self.assertFalse(live["deployment"]["silent_fallback"])
        self.assertFalse(live["limitations"]["quality_pass"])
        self.assertFalse(live["limitations"]["twelve_second_goal_achieved"])
        self.assertEqual(live["native_replay"]["dispatches_per_step"], [476] * 4)
        self.assertTrue(live["native_replay"]["all_112_block_control_nrms_match_measured_air_prototype"])
        generation = live["normal_comfyui_generation"]
        self.assertEqual(generation["cold"]["image_rgb_sha256"], air_capture["image_rgb_sha256"])
        self.assertEqual(generation["cold"]["rgb_mae_vs_control"], air_capture["image_rgb_mae_vs_baseline"])
        self.assertTrue(generation["cold"]["pixel_equal_to_measured_air_prototype"])
        self.assertEqual(generation["resident"]["runtime_diagnostics"]["last_dispatches"], 476)
        self.assertEqual(generation["resident"]["status"], "success")

    def test_native_attention_skips_full_score_and_probability_pipeline(self):
        cfg = SimpleNamespace(num_heads=16, head_dim=128, hidden_size=2048)
        hidden = torch.zeros(1, 1024, 2048, dtype=torch.bfloat16)
        context = torch.zeros(1, 512, 2048, dtype=torch.bfloat16)
        output = torch.ones(16, 1024, 128, dtype=torch.bfloat16)
        attention = Mock(return_value=output)
        execution = _BlockExecution(
            cfg, None, Mock(), "xdna2", Mock(), attention_runner=attention,
        )
        execution.qkv = Mock(return_value=(hidden, context, context))
        execution.rms_norm = Mock(side_effect=lambda name, value, weight: value)
        execution.linear = Mock(side_effect=lambda name, value, weight: value)
        got = execution.attention("attn2", hidden, context, None, None)
        self.assertTrue(bool((got == 1).all()))
        args = attention.call_args.args
        self.assertEqual([tuple(a.shape) for a in args], [
            (16, 1024, 128), (16, 512, 128), (16, 512, 128),
        ])
        execution.batched_runner.assert_not_called()
        names = [m.name for m in execution.metrics]
        self.assertIn("attn2.air_attention", names)
        self.assertNotIn("attn2.softmax", names)
        self.assertNotIn("attn2.qk_scale", names)
        metric = next(m for m in execution.metrics if m.name == "attn2.air_attention")
        self.assertEqual((metric.dispatches, metric.h2d_bytes, metric.d2h_bytes),
                         (1, 8 * 1024**2, 4 * 1024**2))
        with self.assertRaisesRegex(UnsupportedTensor, "masks"):
            execution.attention("attn2", hidden, context, None, torch.ones(1))
        attention.assert_called_once()

    def test_air_metric_counts_one_dispatch_per_query_tile(self):
        cfg = SimpleNamespace(num_heads=16, head_dim=128, hidden_size=2048)
        hidden = torch.zeros(1, 4096, 2048, dtype=torch.bfloat16)
        context = torch.zeros(1, 512, 2048, dtype=torch.bfloat16)
        attention = Mock(return_value=torch.ones(16, 4096, 128, dtype=torch.bfloat16))
        execution = _BlockExecution(
            cfg, None, Mock(), "xdna2", Mock(), attention_runner=attention,
        )
        execution.qkv = Mock(return_value=(hidden, context, context))
        execution.rms_norm = Mock(side_effect=lambda name, value, weight: value)
        execution.linear = Mock(side_effect=lambda name, value, weight: value)
        execution.attention("attn2", hidden, context, None, None)
        self.assertEqual([tuple(a.shape) for a in attention.call_args.args], [
            (16, 4096, 128), (16, 512, 128), (16, 512, 128),
        ])
        metric = next(m for m in execution.metrics if m.name == "attn2.air_attention")
        self.assertEqual((metric.dispatches, metric.h2d_bytes, metric.d2h_bytes),
                         (4, 20 * 1024**2, 16 * 1024**2))

    def test_configuration_selects_air_or_explicit_baseline(self):
        env = {
            "ANIMA_XDNA_AIR_ATTENTION_DIR": "private-artifacts",
            "ANIMA_XDNA_ATTENTION_BACKEND": "air",
        }
        with patch("anima_xdna_poc.chain.load_checkpoint_config"), patch.dict(os.environ, env):
            runtime = AnimaXDNAChainRuntime(Path("unused"))
            self.assertEqual(runtime.attention_backend, "air_experimental")
            self.assertIsInstance(runtime._air_attention, AIRAttentionBackend)
            runtime.close()
            with patch.dict(os.environ, {"ANIMA_XDNA_ATTENTION_BACKEND": "baseline"}):
                runtime = AnimaXDNAChainRuntime(Path("unused"))
                self.assertEqual(runtime.attention_backend, "baseline")
                self.assertIsNone(runtime._air_attention)
                runtime.close()
            with patch.dict(os.environ, {"ANIMA_XDNA_AIR_ATTENTION_DIR": ""}):
                with self.assertRaisesRegex(UnsupportedTensor, "requires"):
                    AnimaXDNAChainRuntime(Path("unused"))

    def test_public_default_is_baseline_even_with_air_artifacts(self):
        with patch("anima_xdna_poc.chain.load_checkpoint_config"), patch.dict(
            os.environ, {"ANIMA_XDNA_AIR_ATTENTION_DIR": "private-artifacts"}, clear=True,
        ):
            runtime = AnimaXDNAChainRuntime(Path("unused"))
            self.assertEqual(runtime.attention_backend, "baseline")
            self.assertIsNone(runtime._air_attention)
            runtime.close()
            del os.environ["ANIMA_XDNA_AIR_ATTENTION_DIR"]
            runtime = AnimaXDNAChainRuntime(Path("unused"))
            self.assertEqual(runtime.attention_backend, "baseline")
            runtime.close()
            os.environ["ANIMA_XDNA_ATTENTION_BACKEND"] = "unknown"
            with self.assertRaisesRegex(UnsupportedTensor, "unknown attention backend"):
                AnimaXDNAChainRuntime(Path("unused"))

    def test_public_launcher_and_prerelease_keep_explicit_opt_in(self):
        root = Path(__file__).resolve().parents[1]
        launcher = (root / "examples" / "run_comfyui_xdna.ps1").read_text()
        self.assertIn('[string]$AttentionBackend = "baseline"', launcher)
        self.assertIn("$env:ANIMA_XDNA_ATTENTION_BACKEND = $AttentionBackend", launcher)
        self.assertIn('if ($AttentionBackend -eq "air")', launcher)
        self.assertIn("-AttentionBackend air requires -AIRAttentionDirectory.", launcher)
        self.assertIn('version = "0.2.0a4"', (root / "pyproject.toml").read_text())
        notes = (root / "docs" / "releases" / "0.2.0-alpha.1.md").read_text()
        for warning in ("29.035%", "15.975/255", "27.095", "18.765", "28.98"):
            self.assertIn(warning, notes)
        runtime_notes = (root / "docs" / "releases" / "0.2.0-alpha.2.md").read_text()
        self.assertIn("versioned Windows x64 runtime bundle", runtime_notes)
        self.assertIn("self4096", (root / "docs" / "releases" / "0.2.0-alpha.3.md").read_text())
        self.assertIn("self2304", (root / "docs" / "releases" / "0.2.0-alpha.4.md").read_text())
        installer = (root / "tools" / "install_int8_runtime.ps1").read_text()
        self.assertIn('$releaseTag = "v0.2.0-alpha.4"', installer)
        self.assertIn('@("self", "cross", "self2304", "self4096")', installer)
        packager = (root / "tools" / "package_int8_runtime.ps1").read_text()
        self.assertIn('"self2304"', packager)
        self.assertIn("$asset.digest", installer)

    def test_backend_rejects_masks_and_cleans_partial_loads(self):
        backend = AIRAttentionBackend(Path("private-artifacts"))
        config = SimpleNamespace(num_heads=16, head_dim=128)
        inputs = SimpleNamespace(
            hidden_states=torch.empty(1, 1024, 1),
            encoder_hidden_states=torch.empty(1, 512, 1),
            attention_mask=None,
        )
        backend.validate(config, inputs)
        inputs.attention_mask = torch.ones(1)
        with self.assertRaisesRegex(UnsupportedTensor, "masks"):
            backend.validate(config, inputs)
        first = Mock(shape=AttentionShape(1024))
        with patch("anima_xdna_poc.air_attention.AIRAttention", side_effect=[first, ValueError("bad ELF")]):
            with self.assertRaisesRegex(ValueError, "bad ELF"):
                backend._open()
        first.close.assert_called_once()
        self.assertEqual(backend.runners, {})

    def test_backend_validates_and_routes_by_resolution(self):
        backend = AIRAttentionBackend(Path("private-artifacts"))
        config = SimpleNamespace(num_heads=16, head_dim=128)

        def inputs(tokens, context=512):
            return SimpleNamespace(
                hidden_states=torch.empty(1, tokens, 1),
                encoder_hidden_states=torch.empty(1, context, 1),
                attention_mask=None,
            )

        image_tokens = (1024, 1536, 2048, 2304, 3072, 4096)
        for tokens in image_tokens:
            backend.validate(config, inputs(tokens))
        for tokens, context in ((2560, 512), (512, 512), (4096, 256)):
            with self.subTest(tokens=tokens, context=context):
                with self.assertRaisesRegex(UnsupportedTensor, "512x1024/1024x512"):
                    backend.validate(config, inputs(tokens, context))

        runners = {keys: Mock(shape=AttentionShape(keys)) for keys in (512, *image_tokens)}
        for keys, runner in runners.items():
            runner.run.return_value = keys
        backend.runners.update(runners)
        backend._announced.update(image_tokens)

        def call(tokens, keys):
            return backend(torch.empty(1, tokens, 1), torch.empty(1, keys, 1), torch.empty(1, keys, 1))

        for tokens in image_tokens:
            self.assertEqual(call(tokens, tokens), tokens)
            self.assertEqual(call(tokens, 512), 512)
        for tokens, keys in (
            (2560, 2560), (2048, 1024), (4096, 1024), (1024, 4096), (4096, 256), (2304, 1024), (1536, 2304),
            (3072, 4096),
        ):
            with self.subTest(tokens=tokens, keys=keys):
                with self.assertRaisesRegex(UnsupportedTensor, "unsupported AIR attention shape"):
                    call(tokens, keys)

    def test_backend_opens_each_resolution_once_and_shares_cross_attention(self):
        backend = AIRAttentionBackend(Path("private-artifacts"))
        opened = []
        wrong_keys = {"self4096": 1024}

        def open_runner(manifest):
            name = manifest.parent.name
            opened.append(name)
            keys = {
                "self": 1024, "self1536": 1536, "self2048": 2048, "self2304": 2304,
                "self3072": 3072, "self4096": 4096, "cross": 512,
            }[name]
            return Mock(shape=AttentionShape(wrong_keys.get(name, keys)))

        with patch("anima_xdna_poc.air_attention.AIRAttention", side_effect=open_runner):
            with self.assertLogs("anima_xdna_poc.air_attention", "WARNING") as logs:
                backend._open(1024)
                backend._open(1024)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("29.035%", logs.output[0])
            resident = dict(backend.runners)
            self.assertEqual(sorted(resident), [512, 1024])

            with self.assertRaisesRegex(ValueError, "incorrect key length"):
                backend._open(4096)
            self.assertEqual(backend.runners, resident)
            for runner in resident.values():
                runner.close.assert_not_called()

            wrong_keys.clear()
            with self.assertLogs("anima_xdna_poc.air_attention", "WARNING") as logs:
                backend._open(4096)
            self.assertIn("1024x1024", logs.output[0])
            self.assertIn("4 1024-query dispatches", logs.output[0])
            self.assertIn("not quality-equivalent", logs.output[0])
            with self.assertLogs("anima_xdna_poc.air_attention", "WARNING") as logs:
                backend._open(2304)
            self.assertIn("768x768", logs.output[0])
            self.assertIn("3 1024-query dispatches", logs.output[0])
            self.assertIn("zero-padded", logs.output[0])
            self.assertIn("16.9/255", logs.output[0])
            with self.assertLogs("anima_xdna_poc.air_attention", "WARNING") as logs:
                backend._open(1536)
                backend._open(1536)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("512x768", logs.output[0])
            self.assertIn("768x512", logs.output[0])
            self.assertIn("2 1024-query dispatches", logs.output[0])
            self.assertIn("zero-padded", logs.output[0])
            with self.assertLogs("anima_xdna_poc.air_attention", "WARNING") as logs:
                backend._open(2048)
                backend._open(2048)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("512x1024 or 1024x512", logs.output[0])
            self.assertIn("2 1024-query dispatches", logs.output[0])
            self.assertNotIn("zero-padded", logs.output[0])
            with self.assertLogs("anima_xdna_poc.air_attention", "WARNING") as logs:
                backend._open(3072)
                backend._open(3072)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("768x1024 or 1024x768", logs.output[0])
            self.assertIn("3 1024-query dispatches", logs.output[0])
            self.assertNotIn("zero-padded", logs.output[0])
        self.assertEqual(opened, ["self", "cross", "self4096", "self4096", "self2304", "self1536", "self2048", "self3072"])
        self.assertEqual(sorted(backend.runners), [512, 1024, 1536, 2048, 2304, 3072, 4096])
        self.assertIs(backend.runners[512], resident[512])
        backend.close()
        self.assertEqual(backend.runners, {})
        self.assertEqual(backend._announced, set())

    def test_rectangles_require_their_own_artifact_without_fallback(self):
        for tokens in (1536, 2048, 3072):
            with self.subTest(tokens=tokens):
                backend = AIRAttentionBackend(Path("private-artifacts"))
                with patch("anima_xdna_poc.air_attention.AIRAttention", side_effect=FileNotFoundError) as open_runner:
                    with self.assertRaises(FileNotFoundError):
                        backend.runner_for(tokens, tokens)
                self.assertEqual(open_runner.call_args.args[0], backend.directory / f"self{tokens}" / "manifest.json")
                self.assertEqual(backend.runners, {})
                self.assertEqual(backend._announced, set())

    def test_elf_is_digest_verified_before_opening_xrt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "aie.elf").write_bytes(b"test-elf")
            manifest = {
                "shape": AttentionShape(512).__dict__,
                "artifacts": {"elf_path": "aie.elf", "elf_kernel_name": "main:anima_attention"},
                "elf_sha256": hashlib.sha256(b"test-elf").hexdigest(),
            }
            file = path / "manifest.json"
            file.write_text(json.dumps(manifest), encoding="utf-8")
            module = SimpleNamespace(MultiLaunchRunner=Mock())
            with patch.dict("sys.modules", {"triton.backends.amd_triton_npu.multilaunch": module}):
                runner = AIRAttention(file)
                module.MultiLaunchRunner.assert_called_once_with(
                    str(path / "aie.elf"), "main:anima_attention",
                )
                runner.close()
                module.MultiLaunchRunner.reset_mock()
                (path / "aie.elf").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "integrity"):
                    AIRAttention(file)
                module.MultiLaunchRunner.assert_not_called()

    def test_recorded_sampler_dispatch_and_sync_reduction(self):
        root = Path(__file__).resolve().parents[1]
        evidence = json.loads(
            (root / "docs" / "evidence" / "air-attention-model-probe.json").read_text()
        )
        self.assertEqual(evidence["status"], "completed")
        self.assertFalse(evidence["methodology"]["production_enabled"])
        self.assertFalse(evidence["implementation"]["full_score_probability_host_buffers"])
        self.assertEqual(evidence["conditions"]["modes"], ["baseline", "air_attention"])
        self.assertEqual(evidence["conditions"]["seed"], 700755787614899)
        self.assertTrue(evidence["cpu_oracle_recovery"]["all_112_air_replay_comparisons_unchanged"])
        self.assertEqual(len(evidence["timing_runs"]), 6)
        for mode, dispatches, h2d, d2h in (
            ("baseline", 2128, 16485711872, 35173433344),
            ("air_attention", 1904, 7090470912, 17322475520),
        ):
            runs = [r for r in evidence["timing_runs"] if r["mode"] == mode]
            self.assertEqual(len(runs), 3)
            self.assertEqual(
                statistics.median(r["sampler_wall_ms"] for r in runs),
                evidence["timing_medians_ms"][mode],
            )
            for run in runs:
                self.assertEqual(run["dispatches_per_step"], [dispatches // 4] * 4)
                self.assertEqual(run["profile"]["dispatches"], dispatches)
                sizes = run["profile"]["instrumented_sync_bytes"]
                self.assertEqual(sizes["h2d_sync_bytes"], h2d)
                self.assertEqual(sizes["d2h_sync_bytes"], d2h)
                if mode == "air_attention":
                    stages = run["profile"]["stages"]
                    self.assertNotIn("attn1.qk_batched", stages)
                    self.assertNotIn("attn2.av_batched", stages)
                    self.assertEqual(stages["attn1.air_attention"]["dispatches"], 112)
                    self.assertEqual(stages["attn2.air_attention"]["dispatches"], 112)

    def test_recorded_accuracy_retains_failed_gates_and_all_blocks(self):
        root = Path(__file__).resolve().parents[1]
        evidence = json.loads(
            (root / "docs" / "evidence" / "air-attention-model-probe.json").read_text()
        )
        air = next(c for c in evidence["captures"] if c["mode"] == "air_attention")
        self.assertAlmostEqual(
            air["final_latent_vs_baseline"]["normalized_rms"], 0.29035156183571814,
        )
        self.assertFalse(air["final_latent_vs_baseline"]["bitwise_equal"])
        self.assertGreater(air["image_rgb_mae_vs_baseline"], 15)
        for comparison in (air, evidence["fixed_input_replays"][0]):
            self.assertEqual(len(comparison["steps"]), 4)
            for step in comparison["steps"]:
                self.assertEqual(
                    [c["block"] for c in step["vs_baseline"]], list(range(28)),
                )
        self.assertEqual(len(evidence["cpu_oracles"]), 4)
        for errors, gate in (
            [(o["baseline_vs_cpu"], o["turbo_cpu_gate"]) for o in evidence["cpu_oracles"]]
            + [(s["vs_cpu"], s["turbo_cpu_gate"]) for s in evidence["fixed_input_replays"][0]["steps"]]
        ):
            self.assertEqual([c["block"] for c in errors], list(range(28)))
            self.assertEqual(gate["max_intermediate_nrms"], 0.10)
            self.assertEqual(gate["max_final_nrms"], 0.02)
            self.assertEqual(
                gate["passed"],
                max(e["normalized_rms"] for e in errors) <= 0.10
                and errors[-1]["normalized_rms"] <= 0.02,
            )
        for run in evidence["timing_runs"]:
            if run["mode"] == "air_attention":
                self.assertEqual(
                    run["final_latent_vs_baseline"], air["final_latent_vs_baseline"],
                )

    def test_recorded_hotpath_measures_whole_calls_and_preserves_roundtrip_counts(self):
        root = Path(__file__).resolve().parents[1]
        evidence = json.loads(
            (root / "docs" / "evidence" / "air-attention-hotpath-probe.json").read_text()
        )
        self.assertEqual(evidence["status"], "completed")
        self.assertEqual((evidence["runs"], evidence["warmups"]), (21, 3))
        self.assertEqual(len(evidence["cases"]), 12)
        self.assertFalse(evidence["all_attention_cpu_gates_passed"])
        self.assertEqual(evidence["summary"]["cpu_gate_passed_cases"], 3)
        for case in evidence["cases"]:
            self.assertTrue(case["control_vs_captured"]["bitwise_equal"])
            self.assertTrue(all(case["repeat_outputs_bitwise_stable"].values()))
            self.assertEqual(
                case["cpu_gate_passed"],
                case["air_vs_cpu"]["normalized_rms"] <= 0.02,
            )
            self_attention = case["attention"] == "attn1"
            shape = AttentionShape(1024 if self_attention else 512)
            for mode in ("baseline", "air_attention"):
                samples = case["timing_samples"][mode]
                self.assertEqual(len(samples), 21)
                self.assertEqual(
                    statistics.median(s["wall_ms"] for s in samples),
                    case["timing_medians_ms"][mode],
                )
                for sample in samples:
                    low = sample["xrt"]
                    self.assertEqual(low["xrt_start_ms_calls"], 2 if mode == "baseline" else 1)
                    self.assertEqual(low["xrt_wait_ms_calls"], 2 if mode == "baseline" else 1)
                    if mode == "air_attention":
                        self.assertEqual(low["h2d_sync_bytes"], shape.h2d_bytes)
                        self.assertEqual(low["d2h_sync_bytes"], shape.d2h_bytes)
                    else:
                        self.assertEqual(low["h2d_sync_bytes"], (64 if self_attention else 36) * 1024**2)
                        self.assertEqual(low["d2h_sync_bytes"], (96 if self_attention else 64) * 1024**2)

    def test_fixed_shape_and_host_sync_budget(self):
        for keys, h2d in (
            (512, 8 * 1024**2), (1024, 12 * 1024**2), (1536, 16 * 1024**2),
            (2048, 20 * 1024**2), (2304, 22 * 1024**2), (3072, 28 * 1024**2), (4096, 36 * 1024**2),
        ):
            shape = AttentionShape(keys)
            self.assertEqual(shape.h2d_bytes, h2d)
            self.assertEqual(shape.d2h_bytes, 4 * 1024**2)
            self.assertEqual(shape.core_working_bytes, 53504)
            self.assertLess(shape.core_working_bytes + 4096, 64 * 1024)
        nq8 = AttentionShape(1024, query_cores=8)
        self.assertEqual(nq8.query_group, 256)
        self.assertEqual(nq8.h2d_bytes, 12 * 1024**2)
        for kwargs in (
            {"keys": 256}, {"keys": 512, "depth": 64},
            {"keys": 512, "parallel_heads": 4}, {"keys": 512, "query_cores": 16},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AttentionShape(**kwargs)

    def test_runner_has_only_qkv_and_output_buffers(self):
        attention = AIRAttention.__new__(AIRAttention)
        attention.shape = AttentionShape(512)

        def run(arrays, **kwargs):
            self.assertEqual(len(arrays), 4)
            self.assertTrue(all(a.flags.c_contiguous for a in arrays))
            self.assertEqual([a.nbytes for a in arrays], [4194304, 2097152, 2097152, 4194304])
            self.assertEqual(kwargs["intermediate_indices"], {3})
            self.assertEqual(kwargs["output_indices"], {3})
            arrays[3].fill(1)
            return {3: arrays[3]}

        attention.runner = Mock()
        attention.runner.run.side_effect = run
        q = torch.ones(16, 1024, 128, dtype=torch.bfloat16)
        k = torch.ones(16, 512, 128, dtype=torch.bfloat16)
        output = attention.run(q, k, k)
        self.assertEqual(output.shape, q.shape)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(bool((output == 1).all()))
        attention.runner.run.assert_called_once()
        strided_q = q.transpose(1, 2).contiguous().transpose(1, 2)
        self.assertFalse(strided_q.is_contiguous())
        self.assertTrue(torch.equal(attention.run(strided_q, k, k), output))
        for invalid in (q.float(), q[:8], q[:, :0], q * float("nan")):
            with self.subTest(dtype=invalid.dtype, shape=invalid.shape):
                with self.assertRaises(ValueError):
                    attention.run(invalid, k, k)

    def test_long_query_is_tiled_and_reuses_key_value_only_within_a_call(self):
        attention = AIRAttention.__new__(AIRAttention)
        attention.shape = AttentionShape(512)
        calls = []

        def run(arrays, **kwargs):
            calls.append(kwargs)
            queries.append(arrays[0].copy())
            self.assertEqual(kwargs["bo_key"], "attention")
            self.assertEqual(kwargs["intermediate_indices"], {3})
            self.assertEqual(kwargs["output_indices"], {3})
            arrays[3][...] = arrays[0]
            return {3: arrays[3]}

        queries = []
        attention.runner = Mock()
        attention.runner.run.side_effect = run
        q = torch.randn(16, 4096, 128).to(torch.bfloat16)
        k = torch.ones(16, 512, 128, dtype=torch.bfloat16)
        output = attention.run(q, k, k)
        self.assertEqual(output.shape, q.shape)
        self.assertTrue(torch.equal(output, q))
        self.assertEqual(
            [kwargs.get("static_indices") for kwargs in calls], [None, {1, 2}, {1, 2}, {1, 2}],
        )
        calls.clear()
        attention.run(q, k, k)
        self.assertIsNone(calls[0].get("static_indices"))
        # 768x768: 2304 = 1024 + 1024 + 256 rows; the tail tile is zero-padded.
        calls.clear()
        queries.clear()
        output = attention.run(q[:, :2304], k, k)
        self.assertTrue(torch.equal(output, q[:, :2304]))
        self.assertEqual(
            [kwargs.get("static_indices") for kwargs in calls], [None, {1, 2}, {1, 2}],
        )
        self.assertEqual([array.shape for array in queries], [(16, 1024, 128)] * 3)
        self.assertFalse(queries[2][:, 256:].astype("float32").any())
        attention.shape = AttentionShape(1536)
        calls.clear()
        queries.clear()
        key = q[:, :1536]
        output = attention.run(q[:, :1536], key, key)
        self.assertTrue(torch.equal(output, q[:, :1536]))
        self.assertEqual([kwargs.get("static_indices") for kwargs in calls], [None, {1, 2}])
        self.assertEqual([array.shape for array in queries], [(16, 1024, 128)] * 2)
        self.assertFalse(queries[1][:, 512:].astype("float32").any())
        with self.assertRaises(ValueError):
            attention.run(q[:, :, :64], k, k)

    def test_resident_launches_reuse_key_value_and_alternate_output_slots(self):
        syncs = []

        class FakeBO:
            def __init__(self, size):
                self.memory = bytearray(size)

            def map(self):
                return memoryview(self.memory)

            def sync(self, direction):
                syncs.append((direction, self))

        class FakeRun:
            def __init__(self, kernel):
                self.args = {}

            def set_arg(self, index, bo):
                self.args[index] = bo

            def start(self):
                self.args[3].memory[:] = self.args[0].memory

            def wait2(self):
                pass

        xrt = SimpleNamespace(
            ext=SimpleNamespace(bo=lambda device, size: FakeBO(size)), run=FakeRun,
            xclBOSyncDirection=SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE="h2d", XCL_BO_SYNC_BO_FROM_DEVICE="d2h"),
        )
        attention = AIRAttention.__new__(AIRAttention)
        attention.shape = AttentionShape(512)
        attention.runner = SimpleNamespace(_xrt=xrt, device=None, kernel=None, _bos={"attention": None}, unload=Mock())
        attention._init_resident()

        queries, key, value = attention.resident(2)
        self.assertEqual(attention.runner._bos, {})
        self.assertEqual([tuple(q.shape) for q in queries], [(16, 1024, 128)] * 2)
        self.assertEqual((tuple(key.shape), key.dtype), ((16, 512, 128), torch.bfloat16))
        self.assertEqual([d for d, _ in syncs], ["h2d", "h2d"])
        syncs.clear()
        queries[0].fill_(1)
        queries[1].fill_(2)
        first = attention.finish(attention.start(0, 0, True))
        second = attention.finish(attention.start(1, 1, False))
        self.assertTrue(bool((first == 1).all()) and bool((second == 2).all()))
        kv = attention._kv_bos
        self.assertEqual(syncs, [
            ("h2d", kv[0]), ("h2d", kv[1]), ("h2d", attention._query_bos[0]), ("d2h", attention._output_bos[0]),
            ("h2d", attention._query_bos[1]), ("d2h", attention._output_bos[1]),
        ])
        attention.runner._bos["attention"] = None
        self.assertIs(attention.resident(1)[0][0], queries[0])
        self.assertEqual(attention.runner._bos, {})
        for invalid in ((2, 0, False), (0, 2, False)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                attention.start(*invalid)
        with self.assertRaises(ValueError):
            attention.resident(5)
        attention.close()
        self.assertEqual((attention._queries, attention._output_bos), ([], []))
        attention.runner.unload.assert_called_once()

    @unittest.skipUnless(importlib.util.find_spec("air"), "MLIR-AIR bindings not installed")
    def test_direct_air_module_keeps_intermediates_on_device(self):
        for keys, query_cores in (
            (512, 4), (1024, 4), (1024, 8), (1536, 8), (2048, 8), (2304, 8), (3072, 8), (4096, 8),
        ):
            with self.subTest(keys=keys, query_cores=query_cores), tempfile.TemporaryDirectory() as directory:
                shape = AttentionShape(keys, query_cores=query_cores)
                module = build_module(shape, Path(directory) / "attention.o")
                self.assertTrue(module.operation.verify())
                text = str(module)
                entry = next(
                    line for line in text.splitlines()
                    if "func.func @anima_attention(" in line
                )
                self.assertEqual(entry.count("memref<"), 4)
                self.assertNotIn(f"memref<16x1024x{keys}xbf16", text)
                for line in text.splitlines():
                    if "memref.alloc()" in line:
                        self.assertTrue(", 1 : i32>" in line or ", 2 : i32>" in line)
                self.assertIn("memref<32x64xbf16, 2 : i32>", text)
                self.assertIn("memref<32x128xbf16, 2 : i32>", text)
                self.assertIn("memref<128x128xbf16, 1 : i32>", text)
                for kernel in ("matmul_a_b_bf16", "fused_softmax", "matmul_g_b_bf16"):
                    self.assertIn("func.call @" + kernel, text)


if __name__ == "__main__":
    unittest.main()
