"""Build the fixed 512x512 INT8 MLP middle and residual for a Strix NPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch


def build_module(obj):
    from air import api as air
    from air.api.types import i16, i32

    cols, cores, width, chunk = 2, 4, 8192, 1024
    group = cols * cores
    link = str(obj)
    save_scale = air.extern("save_scale", link_with=link, scalars=[i32])
    activate = air.extern("activate", link_with=link, scalars=[i32])
    quantize = air.extern("quantize", link_with=link)
    acc = air.tensor([1024, width], i32)
    rows = air.tensor([1024], i32)
    weights = air.tensor([width], i32)
    # DMA words carry four signed bytes, or the bit pattern of a float.
    q = air.tensor([1024, width // 4], i32)
    scales = air.tensor([1024], i32)
    rin = air.channel("Rows", size=[cols])
    win = air.channel("Weights", size=[cols])
    data = air.channel("Data", size=[cols, cores])
    params = air.channel("Params", size=[cols, 1, 1], broadcast_shape=[cols, cores, 1])
    results = air.channel("Results", size=[cols, cores])
    factors = air.channel("Factors", size=[cols, cores])
    with air.launch([range(1024 // group), range(1)], name="anima_mlp") as launch:

        @launch.body
        def _(batch, _unused):
            for c in range(cols):
                start = batch * group + c * cores
                for j in range(cores):
                    data.put(acc[start + j, :], indices=[c, j])
                rin.put(rows[start:start + cores], indices=[c])
                win.put(weights, indices=[c])
            with air.segment([range(cols), range(1)], name="mlp_segment") as seg:

                @seg.body
                def _(col, _unused):
                    r = air.alloc([chunk], i32, scope=seg.private(), split=False)
                    w = air.alloc([width], i32, scope=seg.private(), split=False)
                    rin.get(r[:cores], indices=[col])
                    win.get(w, indices=[col])
                    params.put(r, indices=[col, 0, 0])
                    params.put(w, indices=[col, 0, 0])
                    with air.herd([range(1), range(cores)], name="mlp_core",
                                  shape=(1, cores), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            x = air.alloc([chunk], i32, scope=herd.private())
                            sx = air.alloc([1], i32, scope=herd.private())
                            sw = air.alloc([chunk], i32, scope=herd.private())
                            tmp = air.alloc([width], i16, scope=herd.private())
                            out = air.alloc([width // 4], i32, scope=herd.private())
                            scale = air.alloc([1], i32, scope=herd.private())
                            params.get(sw, indices=[col, row, 0])
                            save_scale(sw, sx, row)
                            for i in air.sequential(0, width // chunk):
                                data.get(x, indices=[col, row])
                                params.get(sw, indices=[col, row, 0])
                                activate(x, sx, sw, tmp, i)
                            quantize(tmp, out, scale)
                            results.put(out, indices=[col, row])
                            factors.put(scale, indices=[col, row])
            for c in range(cols):
                start = batch * group + c * cores
                for j in range(cores):
                    results.get(q[start + j, :], indices=[c, j])
                    factors.get(scales[start + j:start + j + 1], indices=[c, j])
    return launch.build(target="npu2")


def build_residual(obj, *, device_gate=False):
    from air import api as air
    from air.api.types import i32

    cols, cores = 2, 4
    link = str(obj)
    residual = air.extern("residual", link_with=link, scalars=[i32])
    stash = air.extern("stash", link_with=link, scalars=[i32])
    acc = air.tensor([1024, 2048], i32)
    rows = air.tensor([1024], i32)
    # Either a host-packed weight/gate pair or a gate slice of the AdaLN BO.
    modulation = air.tensor([2048 if device_gate else 3072], i32)
    if device_gate:
        gates = air.tensor([3072], i32)
        gin = air.channel("Gates", size=[cols])
    hidden = air.tensor([1024, 1024], i32)
    result = air.tensor([1024, 1024], i32)
    data = air.channel("Data", size=[cols, cores])
    rin = air.channel("Rows", size=[cols])
    win = air.channel("Modulation", size=[cols])
    skip = air.channel("Hidden", size=[cols])
    params = air.channel("Params", size=[cols, 1, 1], broadcast_shape=[cols, cores, 1])
    outputs = air.channel("Outputs", size=[cols, cores])
    with air.launch([range(1024 // (cols * cores)), range(1)], name="anima_residual") as launch:

        @launch.body
        def _(batch, _unused):
            for c in range(cols):
                start = batch * (cols * cores) + c * cores
                for j in range(cores):
                    data.put(acc[start + j, :], indices=[c, j])
                rin.put(rows[start:start + cores], indices=[c])
                win.put(modulation, indices=[c])
                if device_gate:
                    gin.put(gates[2048:3072], indices=[c])
                skip.put(hidden[start:start + cores, :], indices=[c])
            with air.segment([range(cols), range(1)], name="res_segment") as seg:

                @seg.body
                def _(col, _unused):
                    scales = air.alloc([1024], i32, scope=seg.private(), split=False)
                    weights = air.alloc([2048 if device_gate else 3072], i32, scope=seg.private(), split=False)
                    skips = air.alloc([4096], i32, scope=seg.private(), split=False)
                    rin.get(scales[:cores], indices=[col])
                    win.get(weights, indices=[col])
                    if device_gate:
                        gate = air.alloc([1024], i32, scope=seg.private(), split=False)
                        gin.get(gate, indices=[col])
                    skip.get(skips, indices=[col])
                    params.put(scales, indices=[col, 0, 0])
                    params.put(weights, indices=[col, 0, 0])
                    if device_gate:
                        params.put(gate, indices=[col, 0, 0])
                    params.put(skips, indices=[col, 0, 0])
                    with air.herd([range(1), range(cores)], name="res_core",
                                  shape=(1, cores), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            x = air.alloc([2048], i32, scope=herd.private())
                            part = air.alloc([1024], i32, scope=herd.private())
                            p = air.alloc([8192], i32, scope=herd.private())
                            out = air.alloc([1024], i32, scope=herd.private())
                            data.get(x, indices=[col, row])
                            for i in air.sequential(0, 8):
                                params.get(part, indices=[col, row, 0])
                                stash(part, p, i)
                            residual(x, p, out, row)
                            outputs.put(out, indices=[col, row])
            for c in range(cols):
                start = batch * (cols * cores) + c * cores
                for j in range(cores):
                    outputs.get(result[start + j, :], indices=[c, j])
    return launch.build(target="npu2")


def write_table(path, *, vector=False):
    # Outside [2^-10, 8), BF16 erf-GELU rounds to x/2, x or zero
    # for normal model activations. Keep the two signs separate.
    indices = torch.arange(0x3a80, 0x4100, dtype=torch.int32)
    x = torch.cat((indices, indices | 0x8000)).to(torch.int16).view(torch.bfloat16)
    values = torch.nn.functional.gelu(x, approximate="none").view(torch.uint16)
    if vector:
        # AIE2P vldb.4x16 selects alternating copies of each 256-bit bank word.
        values = values.view(-1, 16).repeat(1, 2).flatten()
    alignment = "alignas(64) " if vector else ""
    path.write_text(alignment + "static const unsigned short lut[] = {" +
                    ",".join(map(str, values.tolist())) + "};\n", encoding="ascii")


def compile_mlp(work):
    from triton.backends.amd_triton_npu.driver import find_peano_root

    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_suffix(".cc").resolve()
    obj = work / "mlp.o"
    write_table(work / "gelu.h")
    compiler = Path(find_peano_root()) / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")
    subprocess.run([str(compiler), "-O2", "-std=c++20", "--target=aie2p-none-unknown-elf",
                    "-I", str(work), "-c", str(source), "-o", str(obj)], check=True)
    compile_kernel(work, build_module(obj), "anima_mlp_i32_bf16_i8_v1", 8192)
    compile_kernel(work / "residual", build_residual(obj), "anima_residual_i32_bf16_v1", 2048)


def compile_kernel(work, module, kind, width, rows=1024):
    from triton.backends.amd_triton_npu.driver import _aircc_compile

    work.mkdir(parents=True, exist_ok=True)
    path = work / "mlp.mlir"
    path.write_text(str(module), encoding="utf-8")
    previous = Path.cwd()
    try:
        os.chdir(work)
        artifacts = _aircc_compile(
            str(path), "elf", "npu2", str(work), bf16_emulation=False, stack_size=4096,
            runtime_loop_tiling_sizes=(1, 1), extra_args=["--omit-ping-pong-transform=all"],
        )
    finally:
        os.chdir(previous)
    manifest = {
        "kind": kind, "shape": [rows, width],
        "kernel": artifacts["elf_kernel_name"],
        "elf_sha256": hashlib.sha256((work / "aie.elf").read_bytes()).hexdigest(),
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    compile_mlp(parser.parse_args().work_dir)
