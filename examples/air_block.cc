// Scalar reference kernels for the fixed 512x512 block, compiled separately
// so Peano only links the tables and soft-float routines used by each ELF.
using half_bits = unsigned short;

static inline float expand(unsigned x) {
    return __builtin_bit_cast(float, x << 16);
}

static inline half_bits rounded(float x) {
    unsigned b = __builtin_bit_cast(unsigned, x);
    return (b + 0x7fff + ((b >> 16) & 1)) >> 16;
}

// Use compiler-rt round-to-nearest rather than the native scalar add's
// reduced precision in the statistics reductions.
extern "C" float __addsf3(float, float);

extern "C" void stash_block(const int *part, int *p, int chunk) {
#ifdef UP
    constexpr int size = 128;
#else
    constexpr int size = 1024;
#endif
    __builtin_memcpy(p + chunk * size, part, size * sizeof(int));
}

// Correctly rounded sqrt of a positive normal FP32 value. Both normalization
// paths add epsilon first. Extract one bit of the root per pair of input bits.
static float root(float x) {
    unsigned b = __builtin_bit_cast(unsigned, x);
    if (b >= 0x7f800000) return expand(0x7fc0);
    int exponent = int(b >> 23) - 127;
    unsigned bits = ((b & 0x7fffff) | 0x800000) << (7 + (exponent & 1));
    unsigned rem = 0, q = 0;
    for (int i = 0; i < 24; ++i) {
        rem = (rem << 2) | (bits >> 30);
        bits <<= 2;
        q <<= 1;
        unsigned trial = (q << 1) + 1;
        if (rem >= trial) {
            rem -= trial;
            ++q;
        }
    }
    return __builtin_bit_cast(float, (unsigned((exponent >> 1) + 126) << 23) + q + (rem > q));
}

#if defined(SILU)
#include "silu.h"
extern "C" void silu(const half_bits *x, half_bits *out, int) {
    for (int i = 0; i < 256; ++i) {
        unsigned b = x[i], m = b & 0x7fff;
        if (m < 0x3a80) out[i] = rounded(expand(b) * 0.5f);
        else if (m >= 0x4300) out[i] = b & 0x8000 ? 0 : b;
        else out[i] = silu_lut[m - 0x3a80 + (b >> 15) * 0x880];
    }
}
#endif

#if defined(UP) || defined(DOWN)
extern "C" void gemv(const half_bits *w, const half_bits *x, half_bits *out, int row) {
#ifdef DOWN
    constexpr int width = 2048, outputs = 2, chunk = 512;
#else
    constexpr int width = 256, outputs = 64, chunk = 256;
#endif
    for (int i = 0; i < outputs; ++i) {
        float sum = 0;
        // The reference GEMV reduces 512-wide K panels in order. Within
        // each panel VDPBF16PS accumulates the high word of each pair first.
        for (int start = 0; start < width; start += chunk) {
            float partial = 0;
            for (int j = start; j < start + chunk; j += 2) {
                partial = __addsf3(partial, expand(w[i * width + j + 1]) * expand(x[j + 1]));
                partial = __addsf3(partial, expand(w[i * width + j]) * expand(x[j]));
            }
            sum = __addsf3(sum, partial);
        }
        half_bits value = rounded(sum);
#ifdef UP
        value = rounded(__addsf3(expand(value), expand(x[width + row * outputs + i])));
#endif
        out[i] = value;
    }
}
#endif

template<int width>
static void pack(const half_bits *x, int *out, float *scale) {
    unsigned peak = 0;
    for (int i = 0; i < width; ++i) {
        unsigned m = x[i] & 0x7fff;
        peak = m > peak ? m : peak;
    }
    float maximum = expand(peak);
    float divisor = (maximum < 1.e-12f ? 1.e-12f : maximum) / 127.f;
    *scale = peak >= 0x7f80 ? expand(0x7f80) : divisor;
    set_rnd(rnd_conv_even);
    for (int i = 0; i < width; i += 4) {
        unsigned word = 0;
        for (int j = 0; j < 4; ++j)
            word |= (unsigned(float2fix(expand(x[i + j]) / divisor)) & 255) << (8 * j);
        out[i / 4] = word;
    }
}

#if defined(AV) || defined(CONTEXT)
extern "C" void quant(const half_bits *x, int *out, float *scale, int) {
#ifdef AV
    pack<2048>(x, out, scale);
#else
    pack<1024>(x, out, scale);
#endif
}
#endif

#ifdef NORM
struct Moments {
    float mean, sum;
};

// The deployed CPU BF16 LayerNorm uses eight FP32 lanes, two half-vectors
// per chunk and fused updates. Widen only the intermediate multiply-add.
static inline float madd(float a, float b, float c) {
    return float(double(a) * double(b) + double(c));
}

static Moments merge(Moments a, Moments b, float fraction, float count) {
    float delta = __addsf3(b.mean, -a.mean);
    float step = delta * fraction;
    return {__addsf3(a.mean, step), madd(delta * count, step, __addsf3(a.sum, b.sum))};
}

static Moments lane_stats(const half_bits *x) {
    Moments groups[4];
    for (int i = 0; i < 4; ++i) {
        Moments group = {};
        for (int j = 0; j < 4; ++j) {
            const auto *v = x + i * 512 + (j / 2) * 256 + (j % 2) * 8;
            Moments m = {expand(*v), 0.f};
            for (int k = 1; k < 16; ++k) {
                float y = expand(v[k * 16]);
                float delta = __addsf3(y, -m.mean);
                m.mean = madd(delta, 1.f / fix2float(k + 1), m.mean);
                m.sum = madd(delta, __addsf3(y, -m.mean), m.sum);
            }
            group = merge(group, m, 1.f / fix2float(j + 1), fix2float(j * 16));
        }
        groups[i] = group;
    }
    return merge(merge(groups[0], groups[1], .5f, 64.f),
                 merge(groups[2], groups[3], .5f, 64.f), .5f, 128.f);
}

extern "C" void normalize(half_bits *x, const half_bits *params, int *out, float *scale, int) {
    Moments all = {};
    for (int i = 0; i < 8; ++i) {
        auto lane = lane_stats(x + i);
        float d = __addsf3(lane.mean, -all.mean);
        float c = 1.f / fix2float(i + 1);
        all.mean = __addsf3(all.mean, c * d);
        all.sum = __addsf3(all.sum, __addsf3(lane.sum, d * d * c * fix2float(i * 256)));
    }
    float inv = 1.f / root(__addsf3(all.sum / 2048.f, 1.e-6f));
    float offset = all.mean * inv;
    for (int i = 0; i < 2048; ++i) {
        float normalized = expand(rounded(__addsf3(expand(x[i]) * inv, -offset)));
        float factor = expand(rounded(1.f + expand(params[2048 + i])));
        x[i] = rounded(expand(rounded(normalized * factor)) + expand(params[i]));
    }
    pack<2048>(x, out, scale);
}
#endif

#ifdef PREPARE
extern "C" void prepare_heads(const int *acc, const float *params, half_bits *out, int row) {
    set_rnd(rnd_conv_even);
    const float sx = params[row];
    const float *sw = params + 1024;
    const auto *weight = reinterpret_cast<const half_bits *>(params + 3072);
    const int mode = weight[128];  // 0: value, 1: RMSNorm, 2: RMSNorm and RoPE
    const float *cosine = params + 4096 + row * 256;
    const float *sine = cosine + 128;
    for (int h = 0; h < 16; ++h) {
        auto *v = out + h * 128;
        for (int i = 0; i < 128; ++i) {
            int c = h * 128 + i;
            v[i] = rounded(fix2float(acc[c]) * sx * sw[c]);
        }
        if (!mode) continue;
        float total = 0;
        for (int i = 0; i < 8; ++i) {
            float lane = 0;
            for (int j = 0; j < 32; j += 8) {
                float sum = 0;
                for (int k = 0; k < 128; k += 32) {
                    float y = expand(v[i + j + k]);
                    sum = __addsf3(sum, y * y);
                }
                lane = __addsf3(lane, sum);
            }
            total = __addsf3(total, lane);
        }
        float inv = 1.f / root(__addsf3(total / 128.f, 1.e-6f));
        for (int i = 0; i < 128; ++i)
            v[i] = rounded(expand(rounded(expand(v[i]) * inv)) * expand(weight[i]));
        if (mode == 2) {
            for (int i = 0; i < 64; ++i) {
                float a = expand(v[i]), b = expand(v[i + 64]);
                v[i] = rounded(__addsf3(a * cosine[i], -b * sine[i]));
                v[i + 64] = rounded(__addsf3(b * cosine[i + 64], a * sine[i + 64]));
            }
        }
    }
}
#endif
