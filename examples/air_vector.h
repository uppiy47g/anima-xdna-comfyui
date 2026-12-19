#pragma once

using Vec = v32bfloat16;
using Acc = v32accfloat;

static inline Acc splat(float x) {
    auto v = broadcast_float(x);
    return (Acc)concat(v, v);
}

static inline float sum_lanes(Acc x) {
    auto v = (v16float)add(extract_v16accfloat(x, 0), extract_v16accfloat(x, 1));
    for (int i = 8; i; i >>= 1)
        v = (v16float)add((v16accfloat)v, (v16accfloat)shift(v, v, i));
    return extract_elem(v, 0);
}

// Split the signed dot product into two 16-bit fields. In the two FP32
// binades a mantissa unit is respectively 1 and 65536. Biasing the signed
// high field keeps the whole INT32 range valid, not just small dot products.
static inline Acc widen(v32int16 digits, int exponent, float bias) {
    auto e = (v32int16)broadcast_s32(exponent * 0x10001);
    auto lo = shuffle(digits, e, INTLV_lo_16o32);
    auto hi = shuffle(digits, e, INTLV_hi_16o32);
    return sub((Acc)concat(lo, hi), splat(bias));
}

static inline v32float as_float(const v16int32 *x) {
    auto a = (v32int16)x[0], b = (v32int16)x[1];
    auto lo = shuffle(a, b, DINTLV_lo_16o32);
    auto hi = shuffle(a, b, DINTLV_hi_16o32) ^ (v32int16)broadcast_s32(0x80008000);
    return (v32float)add(widen(lo, 0x4b00, 0x1p23f), widen(hi, 0x5300, 0x1.01p39f));
}

static inline Vec dequantize(const v16int32 *acc, v32float sx, v32float sw) {
    Acc scaled = mul_elem_32_accuracy_safe(as_float(acc), sx);
    return to_v32bfloat16(mul_elem_32_accuracy_safe((v32float)scaled, sw));
}

// Retain the low part of a row multiplier rather than rounding the entire
// normalization or quantization gain to a single BF16.
struct Gain {
    Vec hi, mid, lo;

    explicit Gain(float x) : Gain(splat(x)) {}

    explicit Gain(Acc value) {
        hi = to_v32bfloat16(value);
        Acc remainder = sub(value, ups(hi));
        mid = to_v32bfloat16(remainder);
        lo = to_v32bfloat16(sub(remainder, ups(mid)));
    }

    Acc apply(Vec x) const {
        return mac_elem_32(x, hi, mac_elem_32(x, mid, mul_elem_32(x, lo)));
    }
};

template<int n, bool correct_half_peak = false>
static inline void quantize_row(const Vec *x, Vec peak, v32int8 *out, float *scale) {
    for (int i = 16; i; i >>= 1)
        peak = max(peak, shift(peak, peak, i));
    float maximum = float(extract_elem(peak, 0));
    float divisor = (maximum < 1.e-12f ? 1.e-12f : maximum) / 127.f;
    *scale = divisor;
    Vec half;
    v64int8 half_code;
    if constexpr (correct_half_peak) {
        if (__builtin_bit_cast(unsigned, maximum) >= 0x7f800000) {
            __builtin_memset(out, 0, n * sizeof(*out));
            return;
        }
        // At half the peak, multiplying by a reciprocal can round 63.5
        // to the wrong side of the tie. Divide once for both signs.
        float value = maximum * 0.5f;
        half = to_v32bfloat16(splat(value));
        half_code = broadcast_s8(char(float2fix(value / divisor)));
    }
    Gain quant(inv(divisor));
    // At 1.5 * 2^23 the FP32 spacing is one. The bias has a zero low byte,
    // so a non-saturating pack extracts the signed integer directly.
    const Acc bias = splat(12582912.f);
    for (int i = 0; i < n; ++i) {
        auto q = (v32acc32)add(quant.apply(x[i]), bias);
        auto codes = to_v32int8(q, 0);
        if constexpr (correct_half_peak) {
            unsigned long long negative = lt((v32int16)x[i], broadcast_to_v32int16(short(0)));
            unsigned long long at_half = eq(abs(x[i]), half);
            auto adjusted = sel(half_code, neg(half_code), negative);
            codes = extract_v32int8(sel(set_v64int8(0, codes), adjusted, at_half), 0);
        }
        out[i] = codes;
    }
}
