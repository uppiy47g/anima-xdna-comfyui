#include "air_vector.h"

#ifdef AV_FAST
extern "C" void av_fast(const Vec *__restrict x, v32int8 *__restrict out, int rows) {
    set_rnd(rnd_conv_even);
    clr_sat();
    constexpr int n = 2048 / 32;
    auto *scales = reinterpret_cast<float *>(out + rows * n);
    for (int row = 0; row < rows; ++row) {
        // Reduce magnitudes as bits so a NaN cannot disappear in an FP max.
        v32int16 peak = broadcast_to_v32int16(short(0));
        for (int i = 0; i < n; ++i)
            peak = max(peak, (v32int16)abs(x[row * n + i]));
        peak = min(peak, broadcast_to_v32int16(short(0x7f80)));
        quantize_row<n, true>(x + row * n, (Vec)peak, out + row * n, scales + row);
    }
}
#else
// One 2048-channel BF16 token per row. The output ABI matches the resident
// INT8 projections: signed bytes and one FP32 scale, in separate buffers.
static inline void normalize_row(Vec *__restrict x, const Vec *__restrict params,
                                 v32int8 *__restrict out, float *scale) {
    constexpr int n = 2048 / 32;
    const auto one = broadcast_one_to_v32bfloat16();
    Acc sum = splat(0), squares = splat(0);
    for (int i = 0; i < n; ++i) {
        Vec v = x[i];
        sum = mac_elem_32(v, one, sum);
        squares = mac_elem_32(v, v, squares);
    }
    float mean = sum_lanes(sum) / 2048.f;
    float mean_square = mean * mean;
    float var = sum_lanes(squares) / 2048.f - mean_square;
    if (var <= mean_square * 0.001f) {
        // Avoid catastrophic cancellation on nearly constant rows.
        squares = splat(0);
        for (int i = 0; i < n; ++i) {
            Vec d = to_v32bfloat16(sub(ups(x[i]), splat(mean)));
            squares = mac_elem_32(d, d, squares);
            x[i] = d;
        }
        var = sum_lanes(squares) / 2048.f;
        mean = 0.f;
    }
    float inverse = invsqrt(var + 1.e-6f);
    Gain norm(inverse);
    Acc offset = splat(mean * inverse);
    Vec peak = broadcast_zero_to_v32bfloat16();
    for (int i = 0; i < n; ++i) {
        Vec y = to_v32bfloat16(sub(norm.apply(x[i]), offset));
        Vec product = to_v32bfloat16(mul_elem_32(y, params[n + i]));
        Vec result = to_v32bfloat16(add(ups(product), ups(params[i])));
        x[i] = result;
        peak = max(peak, abs(result));
    }
    quantize_row<n>(x, peak, out, scale);
}

extern "C" void normalize_fast(Vec *data, v32int8 *out, int rows) {
    set_rnd(rnd_conv_even);
    clr_sat();
    for (int i = 64; i < 128; ++i)
        data[i] = to_v32bfloat16(add(splat(1.f), ups(data[i])));
    auto *scales = reinterpret_cast<float *>(out + rows * 64);
    for (int i = 0; i < rows; ++i)
        normalize_row(data + 128 + i * 64, data, out + i * 64, scales + i);
}
#endif
