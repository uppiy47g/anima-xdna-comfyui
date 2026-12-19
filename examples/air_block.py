"""Build fixed 512x512 single-block AIR kernels, including the MLP middle."""

import argparse
import os
from pathlib import Path
import subprocess

import torch

from .air_mlp import build_module, build_residual, compile_kernel, write_table


# One row per core. Sizes are DMA words, including pairs of BF16 elements.
# Each side input broadcasts a constant vector or four adjacent token rows.
def build_rows(obj, name, function, rows, source_words, output_words, params=(), *, quant=False):
    from air import api as air
    from air.api.types import i32

    cols, cores = 2, 4
    chunk = 128 if name == "up" else 1024
    link = str(obj)
    op = air.extern(function, link_with=link, scalars=[i32])
    stash = air.extern("stash_block", link_with=link, scalars=[i32])
    source = air.tensor([16, rows, 64] if name == "av" else [rows, source_words], i32)
    inputs = [air.tensor([rows, width] if per_row else [width], i32) for width, per_row in params]
    sizes = [max(chunk, width * (cores if per_row else 1)) for width, per_row in params]
    output = air.tensor([16, rows, 64] if function == "prepare_heads" else [rows, output_words], i32)
    data = air.channel("Data", size=[cols, cores])
    results = air.channel("Results", size=[cols, cores])
    if quant:
        scales = air.tensor([rows], i32)
        factors = air.channel("Factors", size=[cols, cores])
    if params:
        loaders = [air.channel(f"Load{i}", size=[cols]) for i in range(len(params))]
        broadcast = air.channel("Params", size=[cols, 1, 1], broadcast_shape=[cols, cores, 1])

    with air.launch([range(rows // 8), range(1)], name="anima_" + name) as launch:

        @launch.body
        def _(batch, _unused):
            for c in range(cols):
                first = batch * 8 + c * cores
                for j in range(cores):
                    token = first + j
                    data.put(source[:, token, :] if name == "av" else source[token, :], indices=[c, j])
                for i, (width, per_row) in enumerate(params):
                    tensor = inputs[i]
                    loaders[i].put(tensor[first:first + cores, :] if per_row else tensor, indices=[c])
            with air.segment([range(cols), range(1)], name="block_segment") as seg:

                @seg.body
                def _(col, _unused):
                    if params:
                        buffers = [air.alloc([size], i32, scope=seg.private(), split=False) for size in sizes]
                        for i, (width, per_row) in enumerate(params):
                            count = width * (cores if per_row else 1)
                            loaders[i].get(buffers[i][:count], indices=[col])
                        for buffer in buffers:
                            broadcast.put(buffer, indices=[col, 0, 0])
                    with air.herd([range(1), range(cores)], name="block_core",
                                  shape=(1, cores), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            x = air.alloc([source_words], i32, scope=herd.private())
                            y = air.alloc([output_words], i32, scope=herd.private())
                            data.get(x, indices=[col, row])
                            args = [x]
                            if params:
                                p = air.alloc([sum(sizes)], i32, scope=herd.private())
                                part = air.alloc([chunk], i32, scope=herd.private())
                                for i in air.sequential(0, sum(sizes) // chunk):
                                    broadcast.get(part, indices=[col, row, 0])
                                    stash(part, p, i)
                                args.append(p)
                            args.append(y)
                            if quant:
                                scale = air.alloc([1], i32, scope=herd.private())
                                args.append(scale)
                            op(*args, row)
                            results.put(y, indices=[col, row])
                            if quant:
                                factors.put(scale, indices=[col, row])
            for c in range(cols):
                for j in range(cores):
                    token = batch * 8 + c * cores + j
                    dest = output[:, token, :] if function == "prepare_heads" else output[token, :]
                    results.get(dest, indices=[c, j])
                    if quant:
                        factors.get(scales[token:token + 1], indices=[c, j])
    return launch.build(target="npu2")


def build_fast_norm(obj, *, av=False):
    """Stream 128 tokens per column in four 32-token memtile groups."""
    from air import api as air
    from air.api.types import i32

    cols, cores, rows = 8, 4, 8
    group = cores * rows
    link = str(obj)
    normalize = air.extern("av_fast" if av else "normalize_fast", link_with=link, scalars=[i32])
    hidden = air.tensor([16, 1024, 64] if av else [1024, 1024], i32)
    if not av:
        params = air.tensor([3072], i32)
        modulation = air.channel("Modulation", size=[cols])
    output = air.tensor([1024, 512], i32)
    scales = air.tensor([1024], i32)
    source = air.channel("Source", size=[cols])
    data = air.channel("Data", size=[cols, cores])
    packed = air.channel("Packed", size=[cols, cores])
    results = air.channel("Results", size=[cols])
    factors = air.channel("Factors", size=[cols])

    stripe = 1024 // cols
    with air.launch([range(1), range(1)], name="anima_av_fast" if av else "anima_norm_fast") as launch:

        @launch.body
        def _(_batch, _unused):
            for c in range(cols):
                if av:
                    source.put(hidden[:, c * stripe:(c + 1) * stripe, :].transpose(1, 0, 2), indices=[c])
                    continue
                source.put(hidden[c * stripe:(c + 1) * stripe, :], indices=[c])
                # Unroll: air.sequential coalesces these identical transfers
                # to a single DMA, leaving later groups waiting for params.
                for _repeat in range(stripe // group):
                    modulation.put(params[:2048], indices=[c])
            with air.segment([range(cols), range(1)], name="norm_segment") as seg:

                @seg.body
                def _(col, _unused):
                    x = air.alloc([group, 1024], i32, scope=seg.private(), split=False)
                    if not av:
                        p = air.alloc([2048], i32, scope=seg.private(), split=False)
                    # Separate locks per producer: the two drains must not
                    # read another core's unfinished output.
                    outputs = [
                        air.alloc([rows * 513], i32, scope=seg.private(), split=False)
                        for _ in range(cores)
                    ]
                    source.get(x, indices=[col])
                    if not av:
                        modulation.get(p, indices=[col])
                    for j in air.parallel(0, cores):
                        if not av:
                            data.put(p, indices=[col, j])
                        data.put(x[j * rows:j * rows + rows, :], indices=[col, j])
                    with air.herd([range(1), range(cores)], name="norm_core",
                                  shape=(1, cores), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            tokens = air.alloc([(0 if av else 2048) + rows * 1024], i32, scope=herd.private())
                            result = air.alloc([rows * 513], i32, scope=herd.private())
                            data.get(tokens, indices=[col, row])
                            normalize(tokens, result, rows)
                            packed.put(result, indices=[col, row])
                    # One return stream per core leaves two memtile inputs
                    # for the hidden states and modulation parameters.
                    for j, y in enumerate(outputs):
                        packed.get(y, indices=[col, j])
                        results.put(y[:rows * 512], indices=[col])
                        factors.put(y[rows * 512:], indices=[col])
            for c in range(cols):
                results.get(output[c * stripe:(c + 1) * stripe, :], indices=[c])
                factors.get(scales[c * stripe:(c + 1) * stripe], indices=[c])
    return launch.build(target="npu2")


def build_fast_projection_rows(obj, name, tokens):
    """Dequantize two tokens per core, returning head-major QKV or token-major residuals."""
    from air import api as air
    from air.api.types import i32

    cols, cores, rows = 8, 4, 2
    group = cores * rows
    link = str(obj)
    residual = name == "residual_fast"
    prepare = air.extern("residual_fast" if residual else "prepare_fast", link_with=link, scalars=[i32])
    acc = air.tensor([tokens, 2048], i32)
    sx = air.tensor([tokens], i32)
    sw = air.tensor([2048], i32)
    params = air.tensor([3072 if residual else 1024], i32)
    aux_words = 1024 if residual else 256
    aux = air.tensor([1024, aux_words], i32)
    output = air.tensor([tokens, 1024] if residual else [16, tokens, 64], i32)
    source = air.channel("Source", size=[cols])
    side = air.channel("Side", size=[cols])
    data = air.channel("Data", size=[cols, cores])
    packed = air.channel("Packed", size=[cols, cores])
    results = air.channel("Results", size=[cols])
    # 64 words of BF16 weights and a mode word, padded so the eight row
    # scales end on a 32-word boundary before the first rotary vector.
    param_words = 1024 if residual else 88
    shared = 2048 + param_words + group

    with air.launch([range(tokens // (cols * group)), range(1)], name="anima_" + name) as launch:

        @launch.body
        def _(batch, _unused):
            for c in range(cols):
                start = (batch * cols + c) * group
                source.put(acc[start:start + group, :], indices=[c])
                if residual:
                    side.put(aux[start:start + group, :], indices=[c])
                side.put(sw, indices=[c])
                side.put(params[2048:3072] if residual else params[:param_words], indices=[c])
                side.put(sx[start:start + group], indices=[c])
                if not residual:
                    side.put(aux[start:start + group, :], indices=[c])
            with air.segment([range(cols), range(1)], name="heads_segment") as seg:

                @seg.body
                def _(col, _unused):
                    x = air.alloc([group, 2048], i32, scope=seg.private(), split=False)
                    p = air.alloc([shared], i32, scope=seg.private(), split=False)
                    r = air.alloc([group, aux_words], i32, scope=seg.private(), split=False)
                    y = air.alloc([group, 16, 64], i32, scope=seg.private(), split=False)
                    source.get(x, indices=[col])
                    for buffer in ((r, p) if residual else (p, r)):
                        side.get(buffer, indices=[col])
                    for j in air.parallel(0, cores):
                        # The residual prefix ends in eight scalar scales, so
                        # send it last to keep both vector inputs aligned.
                        if not residual:
                            data.put(p, indices=[col, j])
                        data.put(r[j * rows:j * rows + rows, :], indices=[col, j])
                        data.put(x[j * rows:j * rows + rows, :], indices=[col, j])
                        if residual:
                            data.put(p, indices=[col, j])
                    with air.herd([range(1), range(cores)], name="heads_core",
                                  shape=(1, cores), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            inputs = air.alloc([shared + rows * (aux_words + 2048)], i32, scope=herd.private())
                            heads = air.alloc([rows * 1024], i32, scope=herd.private())
                            data.get(inputs, indices=[col, row])
                            prepare(inputs, heads, row)
                            packed.put(heads, indices=[col, row])
                    for j in air.parallel(0, cores):
                        packed.get(y[j * rows:j * rows + rows, :, :], indices=[col, j])
                    results.put(y if residual else y.transpose(1, 0, 2), indices=[col])
            for c in range(cols):
                start = (batch * cols + c) * group
                results.get(output[start:start + group, :] if residual else output[:, start:start + group, :],
                            indices=[c])
    return launch.build(target="npu2")


def build_fast_mlp(obj):
    """Stream four parts of an 8192-wide token before computing its one INT8 scale."""
    from air import api as air
    from air.api.types import i16, i32

    cols, cores, width, chunk = 8, 4, 8192, 2048
    parts = width // chunk
    link = str(obj)
    activate = air.extern("activate_fast", link_with=link, scalars=[i32, i32])
    quantize = air.extern("quantize_fast", link_with=link)
    acc = air.tensor([1024, width], i32)
    sx = air.tensor([1024], i32)
    sw = air.tensor([width], i32)
    output = air.tensor([1024, width // 4], i32)
    scales = air.tensor([1024], i32)
    source = air.channel("Source", size=[cols])
    side = air.channel("Side", size=[cols])
    data = air.channel("Data", size=[cols, cores])
    packed = air.channel("Packed", size=[cols, cores])
    results = air.channel("Results", size=[cols])
    factors = air.channel("Factors", size=[cols])
    with air.launch([range(1024 // (cols * cores)), range(1)], name="anima_mlp_fast") as launch:

        @launch.body
        def _(batch, _unused):
            for c in range(cols):
                start = (batch * cols + c) * cores
                source.put(acc[start:start + cores, :], indices=[c])
                for i in range(parts):
                    side.put(sw[i * chunk:(i + 1) * chunk], indices=[c])
                    side.put(sx[start:start + cores], indices=[c])
            with air.segment([range(cols), range(1)], name="mlp_segment") as seg:

                @seg.body
                def _(col, _unused):
                    x = air.alloc([cores, width], i32, scope=seg.private(), split=False)
                    p = air.alloc([parts, chunk + cores], i32, scope=seg.private(), split=False)
                    outputs = [air.alloc([width // 4 + 1], i32, scope=seg.private(), split=False)
                               for _ in range(cores)]
                    source.get(x, indices=[col])
                    side.get(p, indices=[col])
                    for j in air.parallel(0, cores):
                        for i in range(parts):
                            data.put(x[j, i * chunk:(i + 1) * chunk], indices=[col, j])
                            data.put(p[i, :], indices=[col, j])
                    with air.herd([range(1), range(cores)], name="mlp_core",
                                  shape=(1, cores), link_with=link) as herd:

                        @herd.body
                        def _(_unused, row):
                            tile = air.alloc([chunk * 2 + cores], i32, scope=herd.private())
                            tmp = air.alloc([width], i16, scope=herd.private())
                            out = air.alloc([width // 4 + 1], i32, scope=herd.private())
                            for part in air.sequential(0, parts):
                                data.get(tile, indices=[col, row])
                                activate(tile, tmp, row, part)
                            quantize(tmp, out)
                            packed.put(out, indices=[col, row])
                    for j, y in enumerate(outputs):
                        packed.get(y, indices=[col, j])
                        results.put(y[:width // 4], indices=[col])
                        factors.put(y[width // 4:], indices=[col])
            for c in range(cols):
                start = (batch * cols + c) * cores
                results.get(output[start:start + cores, :], indices=[c])
                factors.get(scales[start:start + cores], indices=[c])
    return launch.build(target="npu2")


def compile_block(work, selected):
    from triton.backends.amd_triton_npu.driver import find_peano_root

    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    compiler = Path(find_peano_root()) / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")
    if "mlp" in selected or "residual" in selected:
        write_table(work / "gelu.h")
    if "mlp_fast" in selected:
        write_table(work / "gelu_fast.h", vector=True)
    if "silu" in selected:
        patterns = torch.arange(0x3a80, 0x4300, dtype=torch.int32)
        x = torch.cat((patterns, patterns | 0x8000)).to(torch.int16).view(torch.bfloat16)
        values = torch.nn.functional.silu(x).view(torch.uint16)
        (work / "silu.h").write_text("static const unsigned short silu_lut[] = {" +
                                     ",".join(map(str, values.tolist())) + "};\n", encoding="ascii")
    for name in selected:
        directory = work / name
        directory.mkdir(exist_ok=True)
        obj = directory / "block.o"
        source = "air_mlp.cc" if name in ("mlp", "residual") else "air_block.cc"
        if name in ("norm_fast", "av_fast"):
            source = "air_norm_fast.cc"
        elif name in FAST_HEADS:
            source = "air_heads_fast.cc"
        elif name in ("mlp_fast", "residual_fast"):
            source = "air_mlp_fast.cc"
        macro = "PREPARE" if name.startswith("heads") else name.upper()
        subprocess.run([str(compiler), "-Oz" if name == "norm" else "-O2",
                        "-std=c++20", "--target=aie2p-none-unknown-elf",
                        "-D" + macro, "-I", str(work), "-c", str(Path(__file__).with_name(source)),
                        "-o", str(obj)], check=True)
        if name == "mlp":
            module, rows, width = build_module(obj), 1024, 8192
        elif name == "residual":
            module, rows, width = build_residual(obj, device_gate=True), 1024, 2048
        elif name in ("norm_fast", "av_fast"):
            module, rows, width = build_fast_norm(obj, av=name == "av_fast"), 1024, 1024
        elif name == "mlp_fast":
            module, rows, width = build_fast_mlp(obj), 1024, 8192
        elif name in FAST_HEADS or name == "residual_fast":
            rows, width = FAST_HEADS.get(name, 1024), 2048
            module = build_fast_projection_rows(obj, name, rows)
        else:
            function, rows, words, outputs, params, quant = STAGES[name]
            module = build_rows(obj, name, function, rows, words, outputs, params, quant=quant)
            width = words
        version = "v2" if name == "down" else "v1"
        compile_kernel(directory, module, f"anima_block_{name}_{version}", width, rows)


HEAD_PARAMS = ((1, True), (2048, False), (1024, False), (256, True))
FAST_HEADS = {"heads_fast": 1024, "heads512_fast": 512}
STAGES = {
    "norm": ("normalize", 1024, 1024, 512, ((3072, False),), True),
    "silu": ("silu", 8, 128, 128, (), False),
    "down": ("gemv", 128, 2048, 1, ((1024, False),), False),
    "up": ("gemv", 96, 8192, 32, ((128, False), (32, True)), False),
    "context": ("quant", 512, 512, 256, (), True),
    "heads": ("prepare_heads", 1024, 2048, 1024, HEAD_PARAMS, False),
    "heads512": ("prepare_heads", 512, 2048, 1024, HEAD_PARAMS, False),
    "av": ("quant", 1024, 1024, 512, (), True),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    names = [*STAGES, "mlp", "residual"]
    parser.add_argument("--stages", nargs="+", choices=[*names, "norm_fast", "av_fast", *FAST_HEADS, "mlp_fast", "residual_fast"],
                        default=names)
    args = parser.parse_args()
    compile_block(args.work_dir, args.stages)
