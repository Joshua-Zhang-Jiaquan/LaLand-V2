// One bounded, prefix-only feature row. No persistent table or heap allocation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using I = std::int32_t;
using U = std::uint32_t;
constexpr I leading = 15, max_slots = 96, fields = 40, vocab = 248070;
static_assert(sizeof(double) == 8 && sizeof(float) == 4 &&
              std::numeric_limits<double>::is_iec559 && std::numeric_limits<float>::is_iec559);
}

// Sort by (word, slot). The smallest slot supplies the leading log probability
// and statistics. A reused posting keeps its channel flags but is counted once.
extern "C" I sketch_compact(I t, I width, I contextual, I ranks, I known,
                     const U *ids, const I *pos, const I *exact, const I *agree,
                     const U *counts, const I *last, const U *top, const double *scores,
                     const I *rank, const float *dictionary,
                     I *words, I *rep, double *lp, I *meta, double *logs,
                     std::int64_t *totals) noexcept {
    if (t < 0 || t > 524288 || width < 0 || width > max_slots ||
        ranks < 0 || ranks > vocab || known < 0 || known > vocab) return -1;
    U order[leading + max_slots];
    bool unique[max_slots] = {};
    I slots = 0;
    const U reserved = top[leading];
    if (reserved >= vocab) return -1;
    for (I slot = 0; slot < width + leading; ++slot) {
        const U id = ids[slot];
        if (slot < leading) {
            if (id != top[slot] || id == reserved) return -1;
        } else {
            const I k = slot - leading;
            if (pos[k] < 0 || id == reserved) continue;
            unique[k] = true;
            for (I j = 0; j < k; ++j) {
                if (pos[j] == pos[k] && ids[leading+j] != reserved) {
                    unique[k] = false;
                    break;
                }
            }
        }
        if (id >= vocab) return -1;
        order[slots++] = (id << 8) | static_cast<U>(slot);
    }
    std::sort(order, order + slots);
    I m = 0, distinct = 0, supported = 0;
    for (I q = 0; q < slots; ++m) {
        const I id = static_cast<I>(order[q] >> 8), slot = order[q] & 255;
        const bool lead = slot < leading, seen = counts[slot] > 0;
        const I latest = last[slot];
        if ((!lead && !seen) || seen != (latest >= 0) || counts[slot] > static_cast<U>(t) ||
            latest < -1 || latest >= t) return -2;
        if (lead) {
            lp[m] = scores[slot];
        } else {
            if (id >= ranks || rank[id] < 0 || rank[id] >= known) return -3;
            lp[m] = dictionary[rank[id]];
        }
        I flags = 0, n = 0, span = 0, bits = 0, best = 0, newest = -1;
        I strength = -1, representative = -1;
        while (q < slots && static_cast<I>(order[q] >> 8) == id) {
            const I k = static_cast<I>(order[q++] & 255) - leading;
            if (k < 0) continue;
            flags |= 1 << (k / 32);
            if (!unique[k]) continue;
            const I p = pos[k], e = exact[k], a = agree[k];
            if (p >= t || e < 0 || e > 16 || e > p || a < 0 || a > 64) return -4;
            const I score = 65*e + a;
            if (score > strength || (score == strength && p > representative)) {
                strength = score;
                representative = p;
                span = e;
            }
            newest = std::max(newest, p);
            best = std::max(best, a);
            bits += a;
            ++n;
        }
        if ((n > 0) != (flags != 0) || n > static_cast<I>(counts[slot]) ||
            newest > latest || (!contextual && ((flags & 6) || best))) return -5;
        words[m] = id;
        rep[m] = representative;
        I *a = meta + 7*m;
        a[0] = slot; a[1] = seen; a[2] = n; a[3] = span;
        a[4] = bits; a[5] = best; a[6] = flags;
        // One small NumPy log2 call transforms these exact integer arguments.
        double *v = logs + 4*m;
        v[0] = 1. + counts[slot]; v[1] = t - latest;
        v[2] = 1. + n; v[3] = t - newest;
        distinct += n;
        supported += n > 0;
    }
    totals[0] = slots - leading;
    totals[1] = distinct;
    totals[2] = supported;
    return m >= leading ? m : -1;
}

// Preserve the original operation order in FP64 and convert to FP32 once.
extern "C" I sketch_expand(I m, I contextual, I size, double high, double entropy,
                    const I *words, const double *lp, const I *meta, const double *logs,
                    const double *frequency, float *x) noexcept {
    if (m < leading || m > leading+max_slots || size < 0 || size > vocab) return -1;
    const double peak = std::min(1., -high/8.), uncertainty = entropy/12.;
    for (I j = 0; j < m; ++j) {
        const I *a = meta + 7*j;
        const I slot = a[0], n = a[2], suffix = a[3], flags = a[6];
        const double *v = logs + 4*j;
        if (words[j] < 0 || words[j] >= size) return -1;
        const double common = frequency[words[j]];
        const double s = std::min(1., -lp[j]/16.), span = suffix/16.;
        const double f = v[0]/12., recent = a[1] ? 1. - v[1]/19. : 0.;
        const double posted = n > 0, last = n ? 1. - v[3]/19. : 0.;
        const double mean = contextual && n ? (double(a[4])/n)/32. - 1. : 0.;
        const double best = contextual && n ? a[5]/32. - 1. : 0.;
        const bool lex = flags & 1, sem = flags & 2, extra = flags & 4;
        const double values[] = {
            1., s, s*s, double(slot == 0), double(slot < leading),
            slot < leading ? 1./(1. + slot) : 0., peak, uncertainty, common,
            double(a[1]), f, recent, f*recent, posted, v[2]/7., last, span,
            double(suffix >= 1), double(suffix >= 2), double(suffix >= 4),
            double(suffix >= 8), double(suffix == 16), mean, best,
            double(lex), double(sem), double(extra), double(sem && !lex),
            double(extra && !sem && !lex), s*f, s*recent, s*span, s*best,
            s*posted, uncertainty*posted, f*span, span*best, recent*span,
            (1. - common)*best, (1. - common)*span
        };
        static_assert(sizeof(values) == fields * sizeof(double));
        for (I k = 0; k < fields; ++k) {
            if (!std::isfinite(values[k]) || std::abs(values[k]) > std::numeric_limits<float>::max())
                return -6;
            x[fields*j+k] = static_cast<float>(values[k]);
        }
    }
    return 0;
}
