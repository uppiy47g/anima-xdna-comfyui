"""Build the FP32 pre/post and sampler kernels for the 512x512 NPU denoising loop."""

import argparse
import os
from pathlib import Path
import subprocess

from .air_mlp import compile_kernel


def _whole(a, b, c, j, t):
    return t


def _token(a, b, c, j, t):
    return t[a * 8 + c * 4 + j, :]


def _slice(a, b, c, j, t):
    return t[c * 4 + j, :]


def _channel(a, b, c, j, t):
    return t[a, :]


def build_grid(obj, name, function, grid, inputs, outputs, params=(), *, cores=(2, 4), chunk=1024):
    """Each launch point feeds every core its own regions and an optional broadcast.

    ``inputs`` and ``outputs`` are ``(shape, words, access)``, where ``access(a, b, c, j, t)``
    selects the region of tensor ``t`` that core ``(c, j)`` uses at launch point ``(a, b)``.
    ``params`` are ``(shape, words, access)`` regions sent once per column and broadcast to
    its cores, which receive them in ``chunk``-word parts concatenated into one buffer.
    All tensors are DMA words; the kernel gets inputs, the broadcast buffer, outputs and its row.
    """
    from air import api as air
    from air.api.types import i32

    cols, rows = cores
    link = str(obj)
    op = air.extern(function, link_with=link, scalars=[i32])
    sources = [air.tensor(shape, i32) for shape, _, _ in inputs]
    broadcasts = [air.tensor(shape, i32) for shape, _, _ in params]
    results = [air.tensor(shape, i32) for shape, _, _ in outputs]
    into = [air.channel(f"In{i}", size=[cols, rows]) for i in range(len(inputs))]
    out = [air.channel(f"Out{i}", size=[cols, rows]) for i in range(len(outputs))]
    sizes = [-(-max(chunk, words) // chunk) * chunk for _, words, _ in params]
    if params:
        stash = air.extern("stash", link_with=link, scalars=[i32])
        loaders = [air.channel(f"Load{i}", size=[cols]) for i in range(len(params))]
        fanout = air.channel("Params", size=[cols, 1, 1], broadcast_shape=[cols, rows, 1])

    with air.launch([range(grid[0]), range(grid[1])], name="anima_" + name) as launch:

        @launch.body
        def _(a, b):
            for c in range(cols):
                for j in range(rows):
                    for channel, tensor, (_, _, access) in zip(into, sources, inputs):
                        channel.put(access(a, b, c, j, tensor), indices=[c, j])
                for loader, tensor, (_, _, access) in zip(loaders if params else (), broadcasts, params):
                    loader.put(access(a, b, c, 0, tensor), indices=[c])
            with air.segment([range(cols), range(1)], name=name + "_segment") as seg:

                @seg.body
                def _(col, _unused):
                    if params:
                        staged = [air.alloc([size], i32, scope=seg.private(), split=False) for size in sizes]
                        for loader, buffer, (_, words, _) in zip(loaders, staged, params):
                            loader.get(buffer[:words], indices=[col])
                        for buffer in staged:
                            fanout.put(buffer, indices=[col, 0, 0])
                    with air.herd([range(1), range(rows)], name=name + "_core",
                                  shape=(1, rows), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            args = [air.alloc([words], i32, scope=herd.private()) for _, words, _ in inputs]
                            for channel, buffer in zip(into, args):
                                channel.get(buffer, indices=[col, row])
                            if params:
                                p = air.alloc([sum(sizes)], i32, scope=herd.private())
                                part = air.alloc([chunk], i32, scope=herd.private())
                                for i in air.sequential(0, sum(sizes) // chunk):
                                    fanout.get(part, indices=[col, row, 0])
                                    stash(part, p, i)
                                args.append(p)
                            produced = [air.alloc([words], i32, scope=herd.private()) for _, words, _ in outputs]
                            op(*args, *produced, row)
                            for channel, buffer in zip(out, produced):
                                channel.put(buffer, indices=[col, row])
            for c in range(cols):
                for j in range(rows):
                    for channel, tensor, (_, _, access) in zip(out, results, outputs):
                        channel.get(access(a, b, c, j, tensor), indices=[c, j])
    return launch.build(target="npu2")


def _gemv(items, k, rows, mode, bias=False):
    """FP32 MKL GEMV over BF16 weights; each core takes ``rows`` weight rows per point."""
    words = rows * k // 2
    params = [([k], k, _whole)]
    if bias:
        params.append(([items, rows], rows * 4, lambda a, b, c, j, t: t[a * 8 + c * 4:a * 8 + c * 4 + 4, :]))
    outputs = [([items, rows], rows, _token)]
    if mode == 3:
        outputs.append(([items, rows // 2], rows // 2, _token))
    return dict(function="gemv", grid=(items // 8, 1), macros=dict(GEMV_K=k, GEMV_ROWS=rows, GEMV_MODE=mode),
                inputs=[([items, words], words, _token)], outputs=outputs, params=params)


def _gemm4(k, n, rows, mode, *, bf16=False):
    """A [4,K] timestep matrix shares each tile of the [N,K] weights."""
    items, words = n // rows, rows * k // 2
    stride = 2 if bf16 else 1
    params = [([4, k // stride], 4 * k // stride, _whole)]
    if mode == 2:
        # One bias slice for all four cores in the column.
        size = rows // stride
        # Both layers read the 6144-wide timestep projection; the final
        # layer uses only its first 4096 channels, not a shorter row stride.
        params.append(([4, 6144 // stride], 16 * size, lambda a, b, c, j, t:
                       t[:, (a * 8 + c * 4) * size:(a * 8 + c * 4 + 4) * size]))

    def result(divisor):
        size = rows // divisor
        return ([4, n // divisor], 4 * size, lambda a, b, c, j, t:
                t[:, (a * 8 + c * 4 + j) * size:(a * 8 + c * 4 + j + 1) * size])

    outputs = [result(stride)]
    if mode == 3:
        outputs.append(result(2))
    return dict(function="gemm4", grid=(items // 8, 1),
                macros=dict(GEMM_K=k, GEMM_ROWS=rows, GEMM_MODE=mode, GEMM_BF16=int(bf16)),
                inputs=[([items, words], words, _token)], outputs=outputs, params=params)


def _projections(part, *, fast=False):
    # Bound individual XRT command times. Both halves use the full BOs; only
    # their DMA offsets differ, including the strided NCHW reads of x.
    row = part * 32
    token = part * 512
    patch_weights = ([8, 8704], 8704, _slice)
    if fast:
        patch_weights = ([2048, 34], 8192, lambda a, b, c, j, t:
                         t[(c * 4 + j) * 256:(c * 4 + j + 1) * 256, :32])
    return {
        f"patch{part}": dict(
            function="patch", grid=(16, 2), macros=dict(PATCH=1),
            inputs=[patch_weights,
                    ([16, 64, 64], 1024, lambda a, b, c, j, t:
                     t[:, 2 * a + row:2 * a + row + 2, 32 * b:32 * b + 32])],
            outputs=[([1024, 1024], 2048, lambda a, b, c, j, t:
                      t[32 * a + 16 * b + token:32 * a + 16 * b + token + 16,
                        (c * 4 + j) * 128:(c * 4 + j) * 128 + 128])]),
        f"flinear{part}": dict(
            function="flinear", grid=(256, 1), macros=dict(FLINEAR=2),
            inputs=[([8, 8192], 8192, _slice),
                    ([1024, 2048], 4096, lambda a, b, c, j, t: t[2 * a + token:2 * a + token + 2, :])],
            outputs=[([1024, 64], 16, lambda a, b, c, j, t:
                      t[2 * a + token:2 * a + token + 2, (c * 4 + j) * 8:(c * 4 + j) * 8 + 8])]),
    }


# Sizes are DMA words.
STAGES = {
    "nonzero": dict(function="nonzero", grid=(16, 1), cores=(1, 1), macros=dict(NONZERO=1),
                    inputs=[([16, 4096], 4096, _channel)], outputs=[([16, 4], 4, _channel)]),
    "latent": dict(function="latent", grid=(16, 1), cores=(1, 1), macros=dict(LATENT=1),
                   inputs=[([16, 4096], 4096, _channel), ([16, 4], 4, _channel), ([16, 4], 64, _whole)],
                   outputs=[([16, 4096], 4096, _channel)]),
    # x = sigma0 * noise + (1 - sigma0) * latent, NCHW rows of 2048 values.
    "ingest": dict(function="ingest", grid=(32, 1), cores=(1, 1), macros=dict(INGEST=1),
                   inputs=[([32, 2048], 2048, _channel)] * 2 + [([4], 4, _whole)],
                   outputs=[([32, 2048], 2048, _channel)]),
    "sinusoid": dict(function="sinusoid", grid=(1, 1), cores=(1, 1), macros=dict(SINUSOID=1),
                     inputs=[([1024], 1024, _whole), ([4], 4, _whole)],
                     outputs=[([2048], 2048, _whole)]),
    # RMSNorm(sinusoid) -> FP32, its BF16 copy for the blocks, and SiLU for the final AdaLN.
    "tnorm": dict(function="tnorm", grid=(1, 1), cores=(1, 1), macros=dict(TNORM=1),
                  inputs=[([2048], 2048, _whole), ([1024], 1024, _whole)],
                  outputs=[([2048], 2048, _whole), ([1024], 1024, _whole), ([2048], 2048, _whole)]),
    "tlin1": _gemv(512, 2048, 4, 1),
    "tlin2": _gemv(1536, 2048, 4, 3),
    "adown": _gemv(64, 2048, 4, 0),
    "aup": _gemv(128, 256, 32, 2, bias=True),
    **_projections(0), **_projections(1),
    "fnorm": dict(function="fnorm", grid=(128, 1), macros=dict(FNORM=1),
                  inputs=[([1024, 1024], 1024, _token)], params=[([4096], 4096, _whole)],
                  outputs=[([1024, 2048], 2048, _token)]),
    # One patch row: NCHW slices and the [32 tokens][64] model output.
    "update": dict(function="update", grid=(32, 1), cores=(1, 1), macros=dict(UPDATE=1),
                   inputs=[([16, 64, 64], 2048, lambda a, b, c, j, t: t[:, 2 * a:2 * a + 2, :]),
                           ([1024, 64], 2048, lambda a, b, c, j, t: t[32 * a:32 * a + 32, :]),
                           ([4], 4, _whole)],
                   outputs=[([16, 64, 64], 2048, lambda a, b, c, j, t: t[:, 2 * a:2 * a + 2, :])] * 2),
}

FAST_PROJECTIONS = {name + "_fast": stage for part in range(2)
                    for name, stage in _projections(part, fast=True).items()}
FAST_STEPS = {
    "fnorm_fast": dict(STAGES["fnorm"], function="fnorm_fast", macros=dict(FNORM_FAST=1)),
    "tlin1_4": _gemm4(2048, 2048, 4, 1),
    "tlin2_4": _gemm4(2048, 6144, 4, 3),
    "adown_4": _gemm4(2048, 256, 4, 0),
    "aup_4": _gemm4(256, 4096, 32, 2),
    "down_4": _gemm4(2048, 256, 8, 0, bf16=True),
    "up_4": _gemm4(256, 6144, 64, 2, bf16=True),
}


def compile_denoise(work, selected, optimize="-O2"):
    from triton.backends.amd_triton_npu.driver import find_peano_root

    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    compiler = Path(find_peano_root()) / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")
    stages = {**STAGES, **FAST_PROJECTIONS, **FAST_STEPS}
    for name in selected:
        fast = name in FAST_PROJECTIONS
        stage = stages[name]
        source = Path(__file__).with_name("air_projection_fast.cc") if fast else Path(__file__).with_suffix(".cc")
        directory = work / name
        directory.mkdir(exist_ok=True)
        obj = directory / "denoise.o"
        macros = dict(stage["macros"])
        if stage.get("params"):
            macros["CHUNK"] = 1024
        subprocess.run([str(compiler), optimize, "-std=c++20", "-ffp-contract=off",
                        "--target=aie2p-none-unknown-elf",
                        *[f"-D{key}={value}" for key, value in macros.items()],
                        "-c", str(source), "-o", str(obj)], check=True)
        module = build_grid(obj, name, stage["function"], stage["grid"], stage["inputs"], stage["outputs"],
                            stage.get("params", ()), cores=stage.get("cores", (2, 4)))
        first = stage["inputs"][0]
        compile_kernel(directory, module, f"anima_denoise_{name}_v1", first[1], first[0][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stages", nargs="+", choices=[*STAGES, *FAST_PROJECTIONS, *FAST_STEPS], default=list(STAGES))
    parser.add_argument("--optimize", default="-O2", choices=("-O2", "-Os", "-Oz"))
    args = parser.parse_args()
    compile_denoise(args.work_dir, args.stages, args.optimize)
