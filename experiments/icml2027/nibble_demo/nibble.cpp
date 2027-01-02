// Generated-input feasibility study for archive M, requiring AVX-512F.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>

namespace {
using Byte = std::uint8_t;
using std::size_t;
constexpr size_t block = 64, bytes = 160, dims = 480;
constexpr __mmask16 all = 0xffff;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline __m512i expand(const Byte* at) {
    return _mm512_maskz_cvtepu8_epi32(all, _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(at)));
}

inline __m512 repeat4(const float* at) {
    return _mm512_maskz_broadcast_f32x4(all, _mm_loadu_ps(at));
}

// VPERMPS uses only the four least-significant index bits. Repeating each
// 4-value table four times reduces that to two bits for the low-rate group.
inline __m512 select16(__m512i code, __m512 levels) {
    return _mm512_maskz_permutexvar_ps(all, code, levels);
}

inline bool valid(size_t n, size_t code_bytes) {
    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
    return n && n <= static_cast<size_t>(limit) / (dims * sizeof(float))
        && n % block == 0 && n * bytes == code_bytes;
}
}  // namespace

extern "C" int nibble_one(size_t n, const Byte* codes, size_t code_bytes,
                          const float* high, const float* low,
                          const float* direction, float offset,
                          float* out, size_t out_bytes) noexcept {
    if (!valid(n, code_bytes) || out_bytes != n * sizeof(float)) return 1;
    if (!codes || !high || !low || !direction || !out) return 2;
    alignas(64) __m512 tables[320];
    // Directions and bias already include the scale of 1/640.
    // First 160 projected coordinates have one nibble each. For the next
    // 320 coordinates combine each adjacent pair into one 16-entry table.
    const __m512i upper = _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    for (size_t j = 0; j < 160; ++j) {
        tables[j] = _mm512_mul_ps(_mm512_set1_ps(direction[j]), _mm512_loadu_ps(high + 16*j));
        const auto a = _mm512_mul_ps(_mm512_set1_ps(direction[160+2*j]), repeat4(low + 8*j));
        const auto b = _mm512_mul_ps(_mm512_set1_ps(direction[161+2*j]), repeat4(low + 8*j+4));
        tables[160+j] = _mm512_add_ps(a, select16(upper, b));
    }

    for (size_t event = 0; event < n; event += block) {
        __m512 s[4][4] = {};
        for (size_t j = 0; j < bytes; j += 2) {
            const Byte* row = codes + event * bytes + j * block;
            #pragma GCC unroll 4
            for (size_t g = 0; g < 4; ++g) {
                const auto a = expand(row + 16*g);
                const auto b = expand(row + 16*g + block);
                s[0][g] = _mm512_add_ps(s[0][g], select16(a, tables[2*j]));
                s[1][g] = _mm512_add_ps(s[1][g], select16(
                    _mm512_maskz_srli_epi32(all, a, 4), tables[2*j+1]));
                s[2][g] = _mm512_add_ps(s[2][g], select16(b, tables[2*j+2]));
                s[3][g] = _mm512_add_ps(s[3][g], select16(
                    _mm512_maskz_srli_epi32(all, b, 4), tables[2*j+3]));
            }
        }
        for (size_t g = 0; g < 4; ++g) {
            const auto a = _mm512_add_ps(s[0][g], s[1][g]);
            const auto b = _mm512_add_ps(s[2][g], s[3][g]);
            const auto dots = _mm512_add_ps(_mm512_add_ps(a, b), _mm512_set1_ps(offset));
            _mm512_storeu_ps(out + event + 16*g, dots);
        }
    }
    return 0;
}

// Materialize only a temporary tile [480, n]. The caller supplies the
// exact code slice for that tile and reuses the work buffer across tiles.
extern "C" int nibble_tile(size_t n, const Byte* codes, size_t code_bytes,
                           const float* high, const float* low,
                           float* out, size_t out_bytes) noexcept {
    if (!valid(n, code_bytes) || out_bytes != n * dims * sizeof(float)) return 1;
    if (!codes || !high || !low || !out) return 2;
    for (size_t event = 0; event < n; event += block) {
        const Byte* base = codes + event * bytes;
        for (size_t j = 0; j < 80; ++j) {
            const auto a = _mm512_loadu_ps(high + 32*j);
            const auto b = _mm512_loadu_ps(high + 32*j + 16);
            float* row = out + (2*j) * n + event;
            for (size_t g = 0; g < block; g += 16) {
                const auto id = expand(base + j * block + g);
                _mm512_storeu_ps(row + g, select16(id, a));
                _mm512_storeu_ps(row + g + n, select16(_mm512_maskz_srli_epi32(all, id, 4), b));
            }
        }
        for (size_t j = 0; j < 80; ++j) {
            const auto a = repeat4(low + 16*j);
            const auto b = repeat4(low + 16*j + 4);
            const auto c = repeat4(low + 16*j + 8);
            const auto d = repeat4(low + 16*j + 12);
            float* row = out + (160 + 4*j) * n + event;
            for (size_t g = 0; g < block; g += 16) {
                const auto id = expand(base + (80+j) * block + g);
                _mm512_storeu_ps(row + g, select16(id, a));
                _mm512_storeu_ps(row + g + n, select16(_mm512_maskz_srli_epi32(all, id, 2), b));
                _mm512_storeu_ps(row + g + 2*n, select16(_mm512_maskz_srli_epi32(all, id, 4), c));
                _mm512_storeu_ps(row + g + 3*n, select16(_mm512_maskz_srli_epi32(all, id, 6), d));
            }
        }
    }
    return 0;
}
