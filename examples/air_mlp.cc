#include "gelu.h"

static inline unsigned short bf16(float x) {
    unsigned bits = __builtin_bit_cast(unsigned, x);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

static inline float expand(unsigned short x) {
    return __builtin_bit_cast(float, unsigned(x) << 16);
}

static inline unsigned short gelu(float x) {
    unsigned b = bf16(x);
    unsigned m = b & 0x7fff;
    if (m >= 0x7f80 || (b >= 0x7f00 && b < 0x8000)) return 0x7f80;
    if (m < 0x3a80) return m < 0x100 ? 0 : b - 128;
    if (m >= 0x4100) return b & 0x8000 ? 0 : b;
    return lut[m - 0x3a80 + (b >> 15) * 0x680];
}

extern "C" void save_scale(const float *params, float *sx, int row) {
    *sx = params[row];
}

extern "C" void activate(const int *acc, const float *sx, const float *sw,
                         unsigned short *tmp, int chunk) {
    set_rnd(rnd_conv_even);
    for (int i = 0; i < 1024; ++i)
        tmp[chunk * 1024 + i] = gelu(fix2float(acc[i]) * *sx * sw[i]);
}

extern "C" void quantize(const unsigned short *tmp, int *out, float *out_scale) {
    unsigned peak = 0;
    for (int i = 0; i < 8192; ++i) {
        unsigned m = tmp[i] & 0x7fff;
        peak = m > peak ? m : peak;
    }
    if (peak >= 0x7f80) {
        *out_scale = expand(0x7f80);
        __builtin_memset(out, 0, 8192);
        return;
    }
    float maximum = expand(peak);
    float scale = (maximum < 1.0e-12f ? 1.0e-12f : maximum) / 127.0f;
    *out_scale = scale;

    // Eight BF16 exponent steps below the peak, even 127/256 rounds to zero.
    // Keep the reference FP32 division (including ties) once per magnitude.
    unsigned char codes[1025];
    unsigned base = peak > 1024 ? peak - 1024 : 0;
    for (unsigned m = base; m <= peak; ++m)
        codes[m - base] = float2fix(expand(m) / scale);
    for (int i = 0; i < 8192; i += 4) {
        unsigned word = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned b = tmp[i + j];
            unsigned m = b & 0x7fff;
            int q = m < base ? 0 : codes[m - base];
            word |= (unsigned(b & 0x8000 ? -q : q) & 255) << (8 * j);
        }
        out[i / 4] = word;
    }
}

extern "C" void stash(const int *part, int *params, int chunk) {
    __builtin_memcpy(params + chunk * 1024, part, 1024 * sizeof(int));
}

extern "C" void residual(const int *acc, const float *params, unsigned short *out, int row) {
    set_rnd(rnd_conv_even);
    const float sx = params[row];
    const unsigned sx_bits = __builtin_bit_cast(unsigned, sx);
    if (sx_bits == 0 || sx_bits >= 0x7f800000) {
        out[0] = 0x7f80;  // Propagate invalid activation scales to the host finiteness check.
        return;
    }
    const float *sw = params + 1024;
    const auto *gate = reinterpret_cast<const unsigned short *>(sw + 2048);
    const auto *hidden = gate + (row + 1) * 2048;
    for (int i = 0; i < 2048; ++i) {
        const auto projected = bf16(fix2float(acc[i]) * sx * sw[i]);
        const auto gated = bf16(expand(gate[i]) * expand(projected));
        out[i] = bf16(expand(hidden[i]) + expand(gated));
    }
}
