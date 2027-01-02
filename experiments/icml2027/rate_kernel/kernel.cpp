// One 80-byte block from M. Independent queries are contiguous lanes.
// Each lane starts with the caller's FP64 partial sum, in archive byte order.
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {
using std::size_t;
using Byte = std::uint8_t;
constexpr size_t width = 160, block = 80, alphabet = 256, tile = 256, batch = 32;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(block % 4 == 0 && width == 2 * block);

inline void accumulate(size_t events, size_t lanes, size_t first,
                       const Byte* codes, const double* tables,
                       double* __restrict sums) noexcept {
    // Up to 64 KiB of partial sums, 40 KiB of codes and four 64 KiB
    // slot tables per tile. Reuse each sum across four successive bytes.
    for (size_t begin = 0; begin < events; begin += tile) {
        const size_t end = begin + tile < events ? begin + tile : events;
        for (size_t j = 0; j < block; j += 4) {
            const double* base = tables + j * alphabet * lanes;
            for (size_t e = begin; e < end; ++e) {
                const Byte* key = codes + e * width + first + j;
                const double* a = base + key[0] * lanes;
                const double* b = base + (alphabet + key[1]) * lanes;
                const double* c = base + (2 * alphabet + key[2]) * lanes;
                const double* d = base + (3 * alphabet + key[3]) * lanes;
                double* row = sums + e * lanes;
                // Vectorize only across independent queries. Every score
                // follows exactly four FP64 additions without reassociation.
                for (size_t q = 0; q < lanes; ++q) {
                    double v = row[q] + a[q];
                    v += b[q];
                    v += c[q];
                    row[q] = v + d[q];
                }
            }
        }
    }
}
}  // namespace

// The binding owns all arrays and supplies a fresh, non-aliasing sums buffer.
// Check the layout and byte counts before taking any interior pointer.
extern "C" int rate_add(size_t events, size_t lanes, size_t first,
                        const Byte* codes, size_t code_bytes,
                        const double* tables, size_t table_bytes,
                        double* sums, size_t sum_bytes) noexcept {
    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
    if (!events || events > static_cast<std::size_t>(limit) / (batch * sizeof(double))
        || !lanes || lanes > batch || (first != 0 && first != block)) return 1;
    if (!codes || !tables || !sums
        || reinterpret_cast<std::uintptr_t>(tables) % alignof(double)
        || reinterpret_cast<std::uintptr_t>(sums) % alignof(double)) return 2;
    if (code_bytes != events * width || table_bytes != block * alphabet * lanes * sizeof(double)
        || sum_bytes != events * lanes * sizeof(double)) return 3;
    if (lanes == batch) accumulate(events, batch, first, codes, tables, sums);
    else accumulate(events, lanes, first, codes, tables, sums);
    return 0;
}
