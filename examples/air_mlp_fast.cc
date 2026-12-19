#include "air_vector.h"

#ifdef RESIDUAL_FAST
extern "C" void residual_fast(const float *__restrict data, Vec *__restrict out, int core) {
    set_rnd(rnd_conv_even);
    const auto *hidden = reinterpret_cast<const Vec *>(data);
    const auto *acc = reinterpret_cast<const v16int32 *>(hidden + 2 * 64);
    const auto *sw = reinterpret_cast<const v32float *>(acc + 2 * 128);
    const auto *gate = reinterpret_cast<const Vec *>(sw + 64);
    const float *scales = reinterpret_cast<const float *>(gate + 64) + core * 2;
    for (int row = 0; row < 2; ++row) {
        auto sx = (v32float)splat(scales[row]);
        unsigned bits = __builtin_bit_cast(unsigned, scales[row]);
        if (!bits || bits >= 0x7f800000) {
            // Carry a failed activation to the existing finite-output check.
            for (int i = 0; i < 64; ++i)
                out[row * 64 + i] = (Vec)broadcast_s32(0x7f807f80);
            continue;
        }
        for (int i = 0; i < 64; ++i) {
            int j = row * 64 + i;
            Vec projected = dequantize(acc + 2 * j, sx, sw[i]);
            Vec gated = to_v32bfloat16(mul_elem_32(gate[i], projected));
            out[j] = to_v32bfloat16(add(ups(hidden[j]), ups(gated)));
        }
    }
}
#endif

#ifdef MLP_FAST
#include "gelu_fast.h"

static inline v64int8 lookup16(v16int32 offsets) {
    v64int8 a, b;
    load_lut_2x_int8(lut, lut, offsets, a, b);
    return shuffle(a, b, T16_16x4_lo);
}

static inline Vec gelu(Vec x) {
    auto bits = (v32int16)x;
    auto zero = broadcast_to_v32int16(short(0));
    auto first = broadcast_to_v32int16(short(0x3a80));
    auto last = broadcast_to_v32int16(short(0x40ff));
    auto magnitude = bits & broadcast_to_v32int16(short(0x7fff));
    auto negative = lt(bits, zero);
    auto index = sub(min(last, max(first, magnitude)), first);
    index = add(index, sel(zero, broadcast_to_v32int16(short(0x680)), negative));
    // Bound every index before the gather, including lanes handled by the tails.
    auto offsets = (v32int32)ups_to_v32acc32(index, 2);
    auto a = lookup16(extract_v16int32(offsets, 0));
    auto b = lookup16(extract_v16int32(offsets, 1));
    auto y = (v32int16)shuffle(a, b, T256_2x2_lo);
    auto half = sub(bits, broadcast_to_v32int16(short(128)));
    half = sel(half, zero, lt(magnitude, broadcast_to_v32int16(short(256))));
    y = sel(y, half, lt(magnitude, first));
    y = sel(y, sel(bits, zero, negative), lt(last, magnitude));
    auto invalid = lt(broadcast_to_v32int16(short(0x7f7f)), magnitude)
                 | lt(broadcast_to_v32int16(short(0x7eff)), bits);
    return (Vec)sel(y, broadcast_to_v32int16(short(0x7f80)), invalid);
}

extern "C" void activate_fast(const float *__restrict data, Vec *__restrict tmp, int core, int chunk) {
    set_rnd(rnd_conv_even);
    const auto *acc = reinterpret_cast<const v16int32 *>(data);
    const auto *sw = reinterpret_cast<const v32float *>(data + 2048);
    float scale = data[4096 + core];
    unsigned bits = __builtin_bit_cast(unsigned, scale);
    if (!bits || bits >= 0x7f800000) {
        for (int i = 0; i < 64; ++i)
            tmp[chunk * 64 + i] = (Vec)broadcast_s32(0x7f807f80);
        return;
    }
    auto sx = (v32float)splat(scale);
    for (int i = 0; i < 64; ++i)
        tmp[chunk * 64 + i] = gelu(dequantize(acc + 2 * i, sx, sw[i]));
}

extern "C" void quantize_fast(const Vec *__restrict tmp, v32int8 *__restrict out) {
    set_rnd(rnd_conv_even);
    clr_sat();
    Vec peak = broadcast_zero_to_v32bfloat16();
    for (int i = 0; i < 256; ++i)
        peak = max(peak, abs(tmp[i]));
    quantize_row<256, true>(tmp, peak, out, reinterpret_cast<float *>(out + 256));
}
#endif
