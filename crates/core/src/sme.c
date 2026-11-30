#include <stddef.h>
#include <stdint.h>
#if defined(__clang__) && __has_include(<arm_sme.h>) // GCC has the header but not these attributes
#include <arm_sme.h>
#include <sys/sysctl.h>

__attribute__((target("sme"))) __arm_locally_streaming
static int width(void) { return svcntsw(); }

int shivai_sme_available(void) {
    int enabled = 0;
    size_t size = sizeof(enabled);
    return !sysctlbyname("hw.optional.arm.SME_F32F32", &enabled, &size, NULL, 0)
        && enabled && width() == 16;
}

typedef struct { const float *row; int64_t x; const float *w; } shivai_tap;

#define SHIVAI_TILE(v, LOAD)                                                       \
    if (tiles > v) svmopa_za32_f32_m(v, p##v, tail, LOAD, wv);

// One output row of n positions: position i reads input x = tap.x + stride * i of each tap's
// channel-planar row (cin rows of iw floats) and its sums go to out + i * ostride. Off-row x are
// masked lanes, never loaded; stride 2 loads pairs (row buffers hold one float of slack).
__attribute__((target("sme"))) __arm_locally_streaming __arm_new("za")
void shivai_sme_conv_row(const shivai_tap *taps, size_t ntaps, size_t cin, size_t iw,
                         size_t stride, size_t n, size_t cols, float *out, size_t ostride) {
    svbool_t all = svptrue_b32();
    for (size_t i0 = 0; i0 < n; i0 += 64) {
        int64_t m = n - i0 < 64 ? (int64_t)(n - i0) : 64, tiles = (m + 15) / 16;
        for (size_t col = 0; col < cols; col += 16) {
            svbool_t tail = svwhilelt_b32((uint64_t)col, (uint64_t)cols);
            svzero_za();
            for (size_t t = 0; t < ntaps; t++) {
                int64_t s = (int64_t)stride, x0 = taps[t].x + s * (int64_t)i0;
                int64_t lo = x0 >= 0 ? 0 : (s - 1 - x0) / s;
                int64_t hi = x0 >= (int64_t)iw ? 0 : ((int64_t)iw - x0 + s - 1) / s;
                if (hi > m) hi = m;
                if (lo >= hi) continue;
#define SHIVAI_MASK(v) svbic_z(all, svwhilelt_b32_s64(16 * v, hi), svwhilelt_b32_s64(16 * v, lo))
                svbool_t p0 = SHIVAI_MASK(0), p1 = SHIVAI_MASK(1), p2 = SHIVAI_MASK(2), p3 = SHIVAI_MASK(3);
                // Masked lanes may address outside the row: form the address as an integer.
                uintptr_t a = (uintptr_t)taps[t].row + (uintptr_t)x0 * sizeof(float);
                const float *w = taps[t].w + col;
                if (stride == 1)
                    for (size_t c = 0; c < cin; c++, a += iw * sizeof(float)) {
                        const float *x = (const float *)a;
                        svfloat32_t wv = svld1_f32(tail, w + c * cols);
                        SHIVAI_TILE(0, svld1_f32(p0, x))
                        SHIVAI_TILE(1, svld1_f32(p1, x + 16))
                        SHIVAI_TILE(2, svld1_f32(p2, x + 32))
                        SHIVAI_TILE(3, svld1_f32(p3, x + 48))
                    }
                else
                    for (size_t c = 0; c < cin; c++, a += iw * sizeof(float)) {
                        const float *x = (const float *)a;
                        svfloat32_t wv = svld1_f32(tail, w + c * cols);
                        SHIVAI_TILE(0, svget2(svld2_f32(p0, x), 0))
                        SHIVAI_TILE(1, svget2(svld2_f32(p1, x + 32), 0))
                        SHIVAI_TILE(2, svget2(svld2_f32(p2, x + 64), 0))
                        SHIVAI_TILE(3, svget2(svld2_f32(p3, x + 96), 0))
                    }
            }
            float *o = out + i0 * ostride + col;
            for (int64_t r = 0; r < m && r < 16; r++)
                svst1_hor_za32(0, r, tail, o + r * ostride);
            for (int64_t r = 16; r < m && r < 32; r++)
                svst1_hor_za32(1, r - 16, tail, o + r * ostride);
            for (int64_t r = 32; r < m && r < 48; r++)
                svst1_hor_za32(2, r - 32, tail, o + r * ostride);
            for (int64_t r = 48; r < m; r++)
                svst1_hor_za32(3, r - 48, tail, o + r * ostride);
        }
    }
}
#else
int shivai_sme_available(void) { return 0; }
void shivai_sme_conv_row(const void *taps, size_t ntaps, size_t cin, size_t iw, size_t stride,
                         size_t n, size_t cols, float *out, size_t ostride) {}
#endif
