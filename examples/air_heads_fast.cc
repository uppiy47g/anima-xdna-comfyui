#include "air_vector.h"

static inline void rms_norm(Vec *v, const Vec *weight) {
    Acc squares = mul_elem_32(v[0], v[0]);
    for (int i = 1; i < 4; ++i)
        squares = mac_elem_32(v[i], v[i], squares);
    // Match the reference: accumulate four groups of eight, then lanes 0..7.
    auto a = (v16float)extract_v16accfloat(squares, 0);
    auto b = (v16float)extract_v16accfloat(squares, 1);
    auto lanes = add((v16accfloat)a, (v16accfloat)shift(a, a, 8));
    lanes = add(add(lanes, (v16accfloat)b), (v16accfloat)shift(b, b, 8));
    auto total = lanes;
    for (int i = 1; i < 8; ++i)
        total = add(total, (v16accfloat)shift((v16float)lanes, (v16float)lanes, i));
    Gain inverse(invsqrt(extract_elem((v16float)total, 0) / 128.f + 1.e-6f));
    for (int i = 0; i < 4; ++i) {
        Vec scaled = to_v32bfloat16(inverse.apply(v[i]));
        v[i] = to_v32bfloat16(mul_elem_32(scaled, weight[i]));
    }
}

static inline void rotate(Vec *v, const Acc *rope) {
    for (int i = 0; i < 2; ++i) {
        Vec a = v[i], b = v[i + 2];
        v[i] = to_v32bfloat16(sub(Gain(rope[i]).apply(a), Gain(rope[i + 4]).apply(b)));
        v[i + 2] = to_v32bfloat16(add(Gain(rope[i + 2]).apply(b), Gain(rope[i + 6]).apply(a)));
    }
}

extern "C" void prepare_fast(const float *__restrict data, Vec *__restrict out, int core) {
    set_rnd(rnd_conv_even);
    // The column shares scales and the padded norm/mode prefix. Each core
    // then receives just its own two rotary rows and two accumulator rows.
    constexpr int rows = 2, params = 88, shared = 2048 + params + rows * 4;
    const auto *sw = reinterpret_cast<const v32float *>(data);
    const auto *weight = reinterpret_cast<const Vec *>(data + 2048);
    const int mode = reinterpret_cast<const unsigned short *>(weight)[128];
    const auto *sx = data + 2048 + params + core * rows;
    const auto *rope = reinterpret_cast<const Acc *>(data + shared);
    const auto *acc = reinterpret_cast<const v16int32 *>(data + shared + rows * 256);
    for (int row = 0; row < rows; ++row) {
        auto row_scale = (v32float)splat(sx[row]);
        Vec *v = out + row * 64;
        for (int i = 0; i < 64; ++i)
            v[i] = dequantize(acc + row * 128 + i * 2, row_scale, sw[i]);
        if (!mode) continue;
        for (int h = 0; h < 16; ++h) {
            rms_norm(v + h * 4, weight);
            if (mode == 2) rotate(v + h * 4, rope + row * 8);
        }
    }
}
