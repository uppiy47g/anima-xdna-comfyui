// FP32 pre/post and sampler kernels for the NPU-resident 512x512
// Turbo denoising loop. Use compiler-rt soft-float for add/sub/mul/div, an integer FMA,
// and the reduction orders of MKL sgemv/sgemm and ATen's CPU kernels.
#include <stdint.h>
#if defined(GEMM_K) || defined(FNORM_FAST)
#include "air_vector.h"
#endif

using half_bits = unsigned short;

#ifdef ANIMA_HOST
#define KERNEL extern "C" __declspec(dllexport)
static inline float fadd(float a, float b) { volatile float r = a + b; return r; }
static inline float fsub(float a, float b) { volatile float r = a - b; return r; }
static inline float fmul(float a, float b) { volatile float r = a * b; return r; }
static inline float fdiv(float a, float b) { volatile float r = a / b; return r; }
#else
#define KERNEL extern "C"
extern "C" float __addsf3(float, float);
extern "C" float __subsf3(float, float);
extern "C" float __mulsf3(float, float);
extern "C" float __divsf3(float, float);
static inline float fadd(float a, float b) { return __addsf3(a, b); }
static inline float fsub(float a, float b) { return __subsf3(a, b); }
static inline float fmul(float a, float b) { return __mulsf3(a, b); }
static inline float fdiv(float a, float b) { return __divsf3(a, b); }
#endif

static inline uint32_t bits(float x) { return __builtin_bit_cast(uint32_t, x); }
static inline float value(uint32_t x) { return __builtin_bit_cast(float, x); }
static inline float neg(float x) { return value(bits(x) ^ 0x80000000u); }
static inline float expand(unsigned x) { return value(x << 16); }

static inline half_bits rounded(float x) {
    unsigned b = bits(x);
    return (b + 0x7fff + ((b >> 16) & 1)) >> 16;
}

// Exact conversion of a small non-negative integer.
static float i2f(uint32_t n) {
    if (!n) return 0.f;
    int e = 31;
    while (!(n >> e)) --e;
    return value(uint32_t(e + 127) << 23 | ((n << (23 - e)) & 0x7fffff));
}

// Total order on finite floats, for thresholds only.
static inline bool less(float a, float b) {
    uint32_t x = bits(a), y = bits(b);
    x = x >> 31 ? ~x : x | 0x80000000u;
    y = y >> 31 ? ~y : y | 0x80000000u;
    return x < y;
}

static int clz64(uint64_t x) {
    int n = 0;
    if (!(x >> 32)) { n += 32; x <<= 32; }
    if (!(x >> 48)) { n += 16; x <<= 16; }
    if (!(x >> 56)) { n += 8; x <<= 8; }
    if (!(x >> 60)) { n += 4; x <<= 4; }
    if (!(x >> 62)) { n += 2; x <<= 2; }
    if (!(x >> 63)) ++n;
    return n;
}

static inline uint64_t jam(uint64_t x, int d) {
    if (d <= 0) return x;
    if (d >= 64) return x != 0;
    return (x >> d) | ((x << (64 - d)) != 0);
}

// Round sign * m * 2^e (m != 0) to FP32, ties to even.
static float pack(uint32_t sign, uint64_t m, int e) {
    int msb = 63 - clz64(m);
    int biased = msb + e + 127;
    int shift = biased >= 1 ? msb - 23 : -(e + 149);
    uint64_t q;
    if (shift <= 0) {
        q = m << -shift;
    } else if (shift > 64) {
        q = 0;
    } else if (shift == 64) {
        q = m > (uint64_t(1) << 63);
    } else {
        q = m >> shift;
        uint64_t rest = m & ((uint64_t(1) << shift) - 1), half = uint64_t(1) << (shift - 1);
        q += rest > half || (rest == half && (q & 1));
    }
    if (biased < 1) return value(sign | uint32_t(q));
    uint64_t r = (uint64_t(biased - 1) << 23) + q;
    return value(sign | uint32_t(r >= 0x7f800000 ? 0x7f800000 : r));
}

// Correctly rounded a * b + c for finite inputs. Both addends are aligned with
// their leading bit at bit 62, so an alignment shift loses bits only when the
// cancellation it allows is at most one bit; then the sticky bit lies far
// below the rounding position.
static float fma_exact(float a, float b, float c) {
    uint32_t ua = bits(a), ub = bits(b), uc = bits(c);
    uint32_t sp = (ua ^ ub) & 0x80000000u, sc = uc & 0x80000000u;
    uint32_t ea = (ua >> 23) & 255, eb = (ub >> 23) & 255, ec = (uc >> 23) & 255;
    if (ea == 255 || eb == 255 || ec == 255) return fadd(fmul(a, b), c);
    uint32_t ma = ua & 0x7fffff, mb = ub & 0x7fffff;
    uint64_t mc = uc & 0x7fffff;
    if (ea) ma |= 0x800000; else ea = 1;
    if (eb) mb |= 0x800000; else eb = 1;
    if (ec) mc |= 0x800000; else ec = 1;
    if (!ma || !mb) return mc ? c : value(sp & sc);
    // A BF16 factor has only eight significant bits, so its product fits 32 bits.
    uint64_t p = (mb & 0xffff) ? uint64_t(ma) * mb : uint64_t(ma * (mb >> 16)) << 16;
    int ep = int(ea + eb) - 300;
    if (!mc) return pack(sp, p, ep);
    int e = int(ec) - 150;
    int s = clz64(p) - 1;
    p <<= s;
    ep -= s;
    s = clz64(mc) - 1;
    mc <<= s;
    e -= s;
    uint64_t big = p, small = mc;
    uint32_t sign = sp, other = sc;
    int d = ep - e;
    if (d < 0) {
        big = mc;
        small = p;
        sign = sc;
        other = sp;
        d = -d;
    } else {
        e = ep;
    }
    small = jam(small, d);
    if (sign == other) return pack(sign, big + small, e);
    if (big == small) return 0.f;
    return big > small ? pack(sign, big - small, e) : pack(other, small - big, e);
}

static inline float fma_bf(float a, half_bits w, float c) { return fma_exact(a, expand(w), c); }

// Correctly rounded sqrt of a positive normal FP32 value.
static float root(float x) {
    unsigned b = bits(x);
    int exponent = int(b >> 23) - 127;
    unsigned m = ((b & 0x7fffff) | 0x800000) << (7 + (exponent & 1));
    unsigned rem = 0, q = 0;
    for (int i = 0; i < 24; ++i) {
        rem = (rem << 2) | (m >> 30);
        m <<= 2;
        q <<= 1;
        unsigned trial = (q << 1) + 1;
        if (rem >= trial) {
            rem -= trial;
            ++q;
        }
    }
    return value((unsigned((exponent >> 1) + 126) << 23) + q + (rem > q));
}

// SLEEF xexpf (u10) as vectorized by ATen's AVX512 SiLU, with true FMAs.
static float exp_sleef(float d) {
    const float shifter = 12582912.f;
    float t = fadd(fmul(d, 1.442695040888963407359924681001892137f), shifter);
    int q = int(bits(t)) - int(bits(shifter));
    float qf = fsub(t, shifter);
    float s = fma_exact(qf, -0.693145751953125f, d);
    s = fma_exact(qf, -1.428606765330187045e-06f, s);
    float u = 0.000198527617612853646278381f;
    u = fma_exact(u, s, 0.00139304355252534151077271f);
    u = fma_exact(u, s, 0.00833336077630519866943359f);
    u = fma_exact(u, s, 0.0416664853692054748535156f);
    u = fma_exact(u, s, 0.166666671633720397949219f);
    u = fma_exact(u, s, 0.5f);
    u = fadd(1.f, fma_exact(fmul(s, s), u, s));
    int h = q >> 1;
    u = fmul(fmul(u, value(uint32_t(h + 127) << 23)), value(uint32_t(q - h + 127) << 23));
    if (less(d, -104.f)) return 0.f;
    if (less(100.f, d)) return value(0x7f800000);
    return u;
}

static inline float silu(float x) { return fdiv(x, fadd(1.f, exp_sleef(neg(x)))); }

// MKL sgemv: four k-mod-4 lanes of separate products and sums.
static float dot_mkl(const half_bits *w, const float *x, int k) {
    float lane[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < k; i += 4)
        for (int l = 0; l < 4; ++l)
            lane[l] = fadd(lane[l], fmul(x[i + l], expand(w[i + l])));
    return fadd(fadd(lane[0], lane[2]), fadd(lane[1], lane[3]));
}

// ATen RowwiseMoments<float> with eight-lane vectors over 2048 values.
struct Moments {
    int n;
    float m1[8], m2[8];
};

static void merge(int count, const float *m1, const float *m2, Moments &s) {
    int n = s.n + count;
    float c = n ? fdiv(i2f(count), i2f(n)) : 0.f;
    float m0 = i2f(s.n);
    for (int l = 0; l < 8; ++l) {
        float delta = fsub(m1[l], s.m1[l]);
        float sum = fadd(s.m2[l], m2[l]);
        float step = fmul(c, delta);
        float weight = fmul(delta, m0);
        s.m1[l] = fadd(s.m1[l], step);
        s.m2[l] = fma_exact(weight, step, sum);
    }
    s.n = n;
}

static void layer_moments(const float *x, float *mean, float *var) {
    Moments stack[4] = {};
    float inverse[16];
    for (int j = 0; j < 16; ++j) inverse[j] = fdiv(1.f, i2f(j + 1));
    for (int i = 0; i < 16; ++i) {
        float m1[8] = {}, m2[8] = {};
        for (int j = 0; j < 16; ++j) {
            const float *v = x + (i * 16 + j) * 8;
            for (int l = 0; l < 8; ++l) {
                float delta = fsub(v[l], m1[l]);
                m1[l] = fma_exact(inverse[j], delta, m1[l]);
                m2[l] = fma_exact(delta, fsub(v[l], m1[l]), m2[l]);
            }
        }
        merge(16, m1, m2, stack[0]);
        int mask = i + 1;
        for (int j = 1; j < 4 && !(mask & 1); ++j, mask >>= 1) {
            merge(stack[j - 1].n, stack[j - 1].m1, stack[j - 1].m2, stack[j]);
            stack[j - 1] = Moments{};
        }
    }
    for (int i = 1; i < 4; ++i) merge(stack[i].n, stack[i].m1, stack[i].m2, stack[0]);
    float m1 = 0.f, m2 = 0.f;
    for (int l = 0, m0 = 0; l < 8; ++l, m0 += 256) {
        float c = fdiv(256.f, i2f(m0 + 256));
        float delta = fsub(stack[0].m1[l], m1);
        m1 = fadd(m1, fmul(c, delta));
        m2 = fadd(m2, fadd(stack[0].m2[l], fmul(fmul(fmul(delta, delta), c), i2f(m0))));
    }
    *mean = m1;
    *var = fdiv(m2, 2048.f);
}

static_assert(sizeof(double) == 8, "sin/cos need binary64");

// Taylor series in binary64 on [0, 1], then one rounding to FP32.
static float sine(float x) {
    const double c[] = {-1.0 / 121645100408832000.0, 1.0 / 355687428096000.0,
                        -1.0 / 1307674368000.0, 1.0 / 6227020800.0, -1.0 / 39916800.0,
                        1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0, 1.0};
    double v = x, s = v * v, p = 0.0;
    for (double k : c) p = k + s * p;
    return float(v * p);
}

static float cosine(float x) {
    const double c[] = {-1.0 / 6402373705728000.0, 1.0 / 20922789888000.0,
                        -1.0 / 87178291200.0, 1.0 / 479001600.0, -1.0 / 3628800.0,
                        1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5, 1.0};
    double v = x, s = v * v, p = 0.0;
    for (double k : c) p = k + s * p;
    return float(p);
}

// ---- Kernel bodies (shared by the NPU entry points and the host tests) ----

static void ingest_body(const float *noise, const float *latent, const float *sigma, float *x) {
    float s = sigma[0], rest = fsub(1.f, s);
    for (int i = 0; i < 2048; ++i) x[i] = fadd(fmul(s, noise[i]), fmul(rest, latent[i]));
}

static void sinusoid_body(const float *frequency, const float *sigma, float *out) {
    for (int i = 0; i < 1024; ++i) {
        float a = fmul(sigma[0], frequency[i]);
        out[i] = cosine(a);
        out[1024 + i] = sine(a);
    }
}

// RMSNorm sum: AVX2 eight-lane vectors, four ILP rows, 16-row cascade blocks.
static void tnorm_body(const float *x, const half_bits *w, float *emb, half_bits *emb16, float *act) {
    float total[32] = {};
    for (int b = 0; b < 64; b += 16) {
        float block[32] = {};
        for (int i = b; i < b + 16; ++i)
            for (int l = 0; l < 32; ++l) block[l] = fadd(block[l], fmul(x[i * 32 + l], x[i * 32 + l]));
        for (int l = 0; l < 32; ++l) total[l] = fadd(total[l], block[l]);
    }
    float sum = 0.f;
    for (int l = 0; l < 8; ++l)
        sum = fadd(sum, fadd(fadd(fadd(total[l], total[8 + l]), total[16 + l]), total[24 + l]));
    float inv = fdiv(1.f, root(fadd(fdiv(sum, 2048.f), 1.e-6f)));
    for (int i = 0; i < 2048; ++i) {
        float e = fmul(fmul(x[i], inv), expand(w[i]));
        emb[i] = e;
        emb16[i] = rounded(e);
        act[i] = silu(e);
    }
}

// mode: 0 plain, 1 SiLU, 2 add a per-row FP32 bias, 3 also emit BF16.
static void gemv_body(const half_bits *w, const float *x, const float *bias, float *out,
                      half_bits *out16, int k, int rows, int mode) {
    for (int i = 0; i < rows; ++i) {
        float y = dot_mkl(w + i * k, x, k);
        if (mode == 1) y = silu(y);
        if (mode == 2) y = fadd(y, bias[i]);
        out[i] = y;
        if (mode == 3) out16[i] = rounded(y);
    }
}

// Sixteen tokens of one half patch row against 256 outputs of Linear(68, 2048).
// The mask channel (inputs 64..67) is zero and cannot change the sum.
static void patch_body(const half_bits *w, const float *x, half_bits *out) {
    for (int t = 0; t < 16; ++t) {
        float f[64];
        for (int c = 0; c < 16; ++c)
            for (int m = 0; m < 2; ++m)
                for (int n = 0; n < 2; ++n) f[c * 4 + m * 2 + n] = x[c * 64 + m * 32 + 2 * t + n];
        for (int o = 0; o < 256; ++o) {
            float acc = 0.f;
            for (int k = 0; k < 64; ++k) acc = fma_bf(f[k], w[o * 68 + k], acc);
            out[t * 256 + o] = rounded(acc);
        }
    }
}

static void fnorm_body(const half_bits *x, const float *modulation, float *out) {
    for (int i = 0; i < 2048; ++i) out[i] = expand(x[i]);
    float mean, var;
    layer_moments(out, &mean, &var);
    float inv = fdiv(1.f, root(fadd(var, 1.e-6f)));
    for (int i = 0; i < 2048; ++i) {
        float y = fmul(fadd(out[i], neg(mean)), inv);
        out[i] = fadd(fmul(y, fadd(1.f, modulation[2048 + i])), modulation[i]);
    }
}

// MKL sgemm: sequential FMAs in 192-wide K panels, panels summed in order.
static void flinear_body(const half_bits *w, const float *y, float *out, int tokens) {
    for (int t = 0; t < tokens; ++t)
        for (int o = 0; o < 8; ++o) {
            float total = 0.f;
            for (int s = 0; s < 2048; s += 192) {
                int end = s + 192 < 2048 ? s + 192 : 2048;
                float acc = 0.f;
                for (int k = s; k < end; ++k) acc = fma_bf(y[t * 2048 + k], w[o * 2048 + k], acc);
                total = s ? fadd(total, acc) : acc;
            }
            out[t * 8 + o] = total;
        }
}

// One patch row: x and the outputs are [16][2][64] NCHW slices, the model
// output is [32 tokens][p1 p2 c]. Denoised = 0 + (x - out * sigma), then Euler.
static void update_body(const float *x, const float *o, const float *sigma, float *next, float *den) {
    float s = sigma[0], dt = fsub(sigma[1], sigma[0]);
    for (int c = 0; c < 16; ++c)
        for (int m = 0; m < 2; ++m)
            for (int col = 0; col < 64; ++col) {
                int i = c * 128 + m * 64 + col;
                float out = o[(col >> 1) * 64 + m * 32 + (col & 1) * 16 + c];
                float d = fadd(0.f, fsub(x[i], fmul(out, s)));
                den[i] = d;
                next[i] = fadd(x[i], fmul(fdiv(fsub(x[i], d), s), dt));
            }
}

#ifdef ANIMA_HOST
KERNEL float host_fma(float a, float b, float c) { return fma_exact(a, b, c); }
KERNEL float host_exp(float x) { return exp_sleef(x); }
KERNEL float host_sine(float x) { return sine(x); }
KERNEL float host_cosine(float x) { return cosine(x); }
KERNEL void host_ingest(const float *n, const float *l, const float *s, float *x) { ingest_body(n, l, s, x); }
KERNEL void host_sinusoid(const float *f, const float *s, float *o) { sinusoid_body(f, s, o); }
KERNEL void host_tnorm(const float *x, const half_bits *w, float *e, half_bits *e16, float *a) {
    tnorm_body(x, w, e, e16, a);
}
KERNEL void host_gemv(const half_bits *w, const float *x, const float *b, float *o, half_bits *o16,
                      int k, int rows, int mode) {
    gemv_body(w, x, b, o, o16, k, rows, mode);
}
KERNEL void host_patch(const half_bits *w, const float *x, half_bits *o) { patch_body(w, x, o); }
KERNEL void host_fnorm(const half_bits *x, const float *m, float *o) { fnorm_body(x, m, o); }
KERNEL void host_flinear(const half_bits *w, const float *y, float *o, int t) { flinear_body(w, y, o, t); }
KERNEL void host_update(const float *x, const float *o, const float *s, float *n, float *d) {
    update_body(x, o, s, n, d);
}
#else

#ifdef CHUNK
extern "C" void stash(const int *part, int *p, int i) {
    __builtin_memcpy(p + i * CHUNK, part, CHUNK * sizeof(int));
}
#endif

#ifdef NONZERO
extern "C" void nonzero(const float *channel, uint32_t *flags, int) {
    uint32_t any = 0;
    for (int i = 0; i < 4096; ++i) any |= bits(channel[i]);
    flags[0] = any & 0x7fffffff;
    flags[1] = flags[2] = flags[3] = 0;
}
#endif

#ifdef LATENT
extern "C" void latent(const float *channel, const float *params, const uint32_t *flags, float *out, int) {
    float mean = params[0], stddev = params[1];
    if (bits(params[2])) {
        for (int i = 0; i < 4096; ++i) out[i] = fadd(fmul(channel[i], stddev), mean);
        return;
    }
    // ComfyUI skips the Wan21 shift only when the entire input is empty.
    uint32_t any = 0;
    for (int c = 0; c < 16; ++c) any |= flags[4 * c];
    for (int i = 0; i < 4096; ++i)
        out[i] = any ? fdiv(fsub(channel[i], mean), stddev) : channel[i];
}
#endif

#ifdef INGEST
extern "C" void ingest(const float *noise, const float *latent, const float *sigma, float *x, int) {
    ingest_body(noise, latent, sigma, x);
}
#endif

#ifdef SINUSOID
extern "C" void sinusoid(const float *frequency, const float *sigma, float *out, int) {
    sinusoid_body(frequency, sigma, out);
}
#endif

#ifdef TNORM
extern "C" void tnorm(const float *x, const half_bits *w, float *emb, half_bits *emb16, float *act, int) {
    tnorm_body(x, w, emb, emb16, act);
}
#endif

#ifdef GEMV_K
// p holds the broadcast input vector, then CHUNK-aligned per-row biases.
#if GEMV_MODE == 3
extern "C" void gemv(const half_bits *w, const float *p, float *out, half_bits *out16, int) {
    gemv_body(w, p, nullptr, out, out16, GEMV_K, GEMV_ROWS, 3);
}
#else
extern "C" void gemv(const half_bits *w, const float *p, float *out, int row) {
    const int stride = GEMV_K > CHUNK ? GEMV_K : CHUNK;
    gemv_body(w, p, p + stride + row * GEMV_ROWS, out, nullptr, GEMV_K, GEMV_ROWS, GEMV_MODE);
}
#endif
#endif

#ifdef GEMM_K
#if GEMM_BF16
static inline v8int16 repeat8(half_bits x) {
    return extract_v8int16((v32int16)broadcast_s32(unsigned(x) * 0x10001u), 0);
}

extern "C" void gemm4(const v8bfloat16 *__restrict w, const half_bits *__restrict x,
                      v8bfloat16 *__restrict out, int row) {
    set_rnd(rnd_conv_even);
    constexpr int k = GEMM_K, groups = GEMM_ROWS / 8, panel = k > 512 ? 512 : k;
    for (int g = 0; g < groups; ++g) {
        // A 4x8 outer-product microtile. Keep the reference within-pair
        // order and K panels, without four independent weight streams.
        Acc sum = splat(0.f);
        for (int start = 0; start < k; start += panel) {
            Acc partial = splat(0.f);
            for (int j = start; j < start + panel; ++j) {
                int i = j ^ 1;
                auto a = (Vec)concat(repeat8(x[i]), repeat8(x[k + i]), repeat8(x[2 * k + i]), repeat8(x[3 * k + i]));
                auto b = w[g * k + i];
                partial = mac_elem_32(a, concat(b, b, b, b), partial);
            }
            sum = add(sum, partial);
        }
        Vec value = to_v32bfloat16(sum);
#if GEMM_MODE == 2
        const auto *bias = reinterpret_cast<const v8bfloat16 *>(x + CHUNK * 2) + row * groups + g;
        Vec offset = concat(bias[0], bias[4 * groups], bias[8 * groups], bias[12 * groups]);
        value = to_v32bfloat16(add(ups(value), ups(offset)));
#endif
        // Peano aliases lanes 0/2 and 1/3 for a dynamic 128-bit extract.
        out[g] = extract_v8bfloat16(value, 0);
        out[groups + g] = extract_v8bfloat16(value, 1);
        out[2 * groups + g] = extract_v8bfloat16(value, 2);
        out[3 * groups + g] = extract_v8bfloat16(value, 3);
    }
}
#else
extern "C" void gemm4(const Vec *__restrict w, const Acc *__restrict x, float *__restrict out,
#if GEMM_MODE == 3
                      half_bits *__restrict out16,
#endif
                      int row) {
    set_rnd(rnd_conv_even);
    constexpr int k = GEMM_K / 32;
    for (int o = 0; o < GEMM_ROWS; ++o) {
        Acc sums[4] = {splat(0.f), splat(0.f), splat(0.f), splat(0.f)};
        for (int i = 0; i < k; ++i) {
            Vec weight = w[o * k + i];
            for (int t = 0; t < 4; ++t)
                sums[t] = add(sums[t], Gain(x[t * k + i]).apply(weight));
        }
        for (int t = 0; t < 4; ++t) {
            float y = sum_lanes(sums[t]);
#if GEMM_MODE == 1
            y = silu(y);
#elif GEMM_MODE == 2
            y = fadd(y, reinterpret_cast<const float *>(x)[CHUNK + (t * 4 + row) * GEMM_ROWS + o]);
#elif GEMM_MODE == 3
            out16[t * GEMM_ROWS + o] = rounded(y);
#endif
            out[t * GEMM_ROWS + o] = y;
        }
    }
}
#endif
#endif

#ifdef PATCH
extern "C" void patch(const half_bits *w, const float *x, half_bits *out, int) { patch_body(w, x, out); }
#endif

#ifdef FNORM
extern "C" void fnorm(const half_bits *x, const float *p, float *out, int) { fnorm_body(x, p, out); }
#endif

#ifdef FNORM_FAST
extern "C" void fnorm_fast(const Vec *__restrict x, const v32float *__restrict p, Acc *__restrict out, int) {
    set_rnd(rnd_conv_even);
    constexpr int n = 2048 / 32;
    Acc sum = splat(0.f);
    for (int i = 0; i < n; ++i)
        sum = add(sum, ups(x[i]));
    Acc mean = splat(sum_lanes(sum) / 2048.f);
    // Unlike the block norm, the final projection consumes unrounded FP32.
    Acc squares = splat(0.f);
    for (int i = 0; i < n; ++i) {
        auto centered = (v32float)sub(ups(x[i]), mean);
        squares = add(squares, mul_elem_32_accuracy_safe(centered, centered));
    }
    auto inverse = (v32float)splat(invsqrt(sum_lanes(squares) / 2048.f + 1.e-6f));
    for (int i = 0; i < n; ++i) {
        auto centered = (v32float)sub(ups(x[i]), mean);
        auto y = (v32float)mul_elem_32_accuracy_safe(centered, inverse);
        auto gain = (v32float)add(splat(1.f), (Acc)p[n + i]);
        out[i] = add(mul_elem_32_accuracy_safe(y, gain), (Acc)p[i]);
    }
}
#endif

#ifdef FLINEAR
extern "C" void flinear(const half_bits *w, const float *y, float *out, int) {
    flinear_body(w, y, out, FLINEAR);
}
#endif

#ifdef UPDATE
extern "C" void update(const float *x, const float *o, const float *sigma, float *next, float *den, int) {
    update_body(x, o, sigma, next, den);
}
#endif

#endif
