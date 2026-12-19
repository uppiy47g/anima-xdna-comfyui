#include "air_vector.h"

#ifdef PATCH
// One half patch row, 16 adjacent pixel pairs in each of two NCHW rows.
// The weight DMA skips the four zero mask inputs of every 68-wide row.
extern "C" void patch(const Vec *__restrict w, const float *__restrict x,
                      unsigned short *__restrict out, int) {
    set_rnd(rnd_conv_even);
    for (int t = 0; t < 16; ++t) {
        alignas(64) float patch[64];
        for (int c = 0; c < 16; ++c)
            for (int m = 0; m < 2; ++m)
                for (int n = 0; n < 2; ++n)
                    patch[c * 4 + m * 2 + n] = x[c * 64 + m * 32 + 2 * t + n];
        const auto *v = reinterpret_cast<const Acc *>(patch);
        Gain a(v[0]), b(v[1]);
        for (int o = 0; o < 256; ++o) {
            float y = sum_lanes(add(a.apply(w[2 * o]), b.apply(w[2 * o + 1])));
            unsigned bits = __builtin_bit_cast(unsigned, y);
            out[t * 256 + o] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        }
    }
}
#endif

#ifdef FLINEAR
extern "C" void flinear(const Vec *__restrict w, const Acc *__restrict x,
                        float *__restrict out, int) {
    set_rnd(rnd_conv_even);
    for (int t = 0; t < FLINEAR; ++t) {
        for (int o = 0; o < 8; ++o) {
            Acc total = splat(0);
            for (int k = 0; k < 64; ++k)
                total = add(total, Gain(x[t * 64 + k]).apply(w[o * 64 + k]));
            out[t * 8 + o] = sum_lanes(total);
        }
    }
}
#endif
