"""512x512 AIR MLP and gated residuals. Intermediate MLP tensors stay in XRT BOs."""

import hashlib
import json
from pathlib import Path

import torch

from .errors import ExecutionFailure, UnsupportedTensor


def _artifact(root, kind, width, kernel, rows=1024):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    elf = root / "aie.elf"
    if (manifest.get("kind") != kind or manifest.get("shape") != [rows, width]
            or manifest.get("kernel") != kernel):
        raise ValueError(f"Incompatible AIR manifest for {kind}: {root}")
    if hashlib.sha256(elf.read_bytes()).hexdigest() != manifest.get("elf_sha256"):
        raise ValueError(f"AIR ELF integrity check failed: {elf}")
    return str(elf), kernel


def _check_scale(value, shape):
    if (value.device.type != "cpu" or value.dtype != torch.float32 or value.shape != shape
            or not torch.isfinite(value).all() or not (value > 0).all()):
        raise UnsupportedTensor(f"AIR requires positive finite CPU float32 scales {shape}")


class AIRMLP:
    def __init__(self, directory):
        root = Path(directory).expanduser().resolve()
        middle = _artifact(root, "anima_mlp_i32_bf16_i8_v1", 8192, "main:anima_mlp")
        residual = _artifact(root / "residual", "anima_residual_i32_bf16_v1", 2048, "main:anima_residual")
        import pyxrt

        self.xrt = pyxrt
        self.device = pyxrt.device(0)
        self.elf = pyxrt.elf(middle[0])
        self.context = pyxrt.hw_context(self.device, self.elf)
        self.kernel = pyxrt.ext.kernel(self.context, middle[1])
        self.residual_elf = pyxrt.elf(residual[0])
        self.residual_context = pyxrt.hw_context(self.device, self.residual_elf)
        self.residual_kernel = pyxrt.ext.kernel(self.residual_context, residual[1])
        self.rows = pyxrt.ext.bo(self.device, 1024 * 4)
        self.weights = pyxrt.ext.bo(self.device, 8192 * 4)
        self.values = pyxrt.ext.bo(self.device, 1024 * 8192)
        self.scales = pyxrt.ext.bo(self.device, 1024 * 4)
        self.modulation = pyxrt.ext.bo(self.device, 3072 * 4)
        self.hidden = pyxrt.ext.bo(self.device, 1024 * 2048 * 2)
        self.output = pyxrt.ext.bo(self.device, 1024 * 2048 * 2)

    def _upload(self, bo, value):
        torch.frombuffer(bo.map(), dtype=value.dtype, count=value.numel()).copy_(value.flatten())
        bo.sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    def _dispatch(self, kernel, args):
        job = self.xrt.run(kernel)
        for index, bo in enumerate(args):
            job.set_arg(index, bo)
        job.start()
        job.wait2()

    def run(self, accumulator, row_scale, weight_scale):
        if accumulator.size() != 1024 * 8192 * 4:
            raise UnsupportedTensor("AIR MLP expects a 1024x8192 INT32 accumulator BO")
        _check_scale(row_scale, (1024, 1))
        _check_scale(weight_scale, (1, 8192))
        self._upload(self.rows, row_scale)
        self._upload(self.weights, weight_scale)
        self._dispatch(self.kernel, (accumulator, self.rows, self.weights, self.values, self.scales))
        return self.values, self.scales

    def residual(self, accumulator, rows, weight_scale, gate, hidden, *, reuse_hidden=False):
        """Reuse the preceding residual's BO only for consecutive stages of one block."""
        if accumulator.size() != 1024 * 2048 * 4:
            raise UnsupportedTensor("AIR residual expects a 1024x2048 INT32 accumulator BO")
        _check_scale(weight_scale, (1, 2048))
        if (gate.numel() != 2048 or hidden.shape != (1, 1024, 2048)
                or any(x.device.type != "cpu" or x.dtype != torch.bfloat16 for x in (gate, hidden))):
            raise UnsupportedTensor("AIR residual requires CPU BF16 gate and hidden state")
        if rows is not self.scales:
            _check_scale(rows, (1024, 1))
            self._upload(self.rows, rows)
            rows = self.rows
        packed = torch.frombuffer(self.modulation.map(), dtype=torch.float32, count=3072)
        packed[:2048].copy_(weight_scale.flatten())
        packed[2048:].view(torch.bfloat16).copy_(gate.flatten())
        self.modulation.sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        if not reuse_hidden:
            self._upload(self.hidden, hidden)
        self._dispatch(self.residual_kernel, (accumulator, rows, self.modulation, self.hidden, self.output))
        self.output.sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        # Block checkpoints must survive reuse of this output BO.
        result = torch.frombuffer(self.output.map(), dtype=torch.bfloat16, count=1024 * 2048)
        if not torch.isfinite(result).all():
            raise ExecutionFailure("AIR residual returned nonfinite values")
        self.hidden, self.output = self.output, self.hidden
        return result.view(1, 1024, 2048).clone()
