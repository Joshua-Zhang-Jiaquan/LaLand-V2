// One serial stream. A posting p becomes visible only once ID[p] is known.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
using Id = std::uint32_t;
using Word = std::uint64_t;
constexpr Id WIDTH = 1u << 19, MASK = WIDTH - 1, LIMIT = 248070, EXTRA = 256;
constexpr Id UNIGRAM = 1u << 18, HASHED = 1u << 17;
static_assert(LIMIT <= UNIGRAM && WIDTH == 524288 && 3 * 19 <= 64);

Id bucket(Word key) noexcept {
#ifdef SHORT_ONE_BUCKET
    (void)key;
    return 0;
#else
    // Overflow is defined on unsigned words. The hash never establishes equality.
    return static_cast<Id>((key * 0x9e3779b97f4a7c15ULL) >> (64 - 17));
#endif
}

struct Reader {
    Id ids[WIDTH];
    Word links[WIDTH];
    Id heads[UNIGRAM + 2 * HASHED];
    Id n, end;

    template <unsigned J>
    Word key(Id p) const noexcept {
        Word k = ids[p - 1];
        if constexpr (J >= 2) k |= Word(ids[p - 2]) << 18;
        if constexpr (J >= 3) k |= Word(ids[p - 3]) << 36;
        return k;
    }

    template <unsigned J>
    static Id slot(Word k) noexcept {
        if constexpr (J == 1) return static_cast<Id>(k);
        return UNIGRAM + (J - 2) * HASHED + bucket(k);
    }

    template <unsigned J>
    Word insert() noexcept {
        Id& head = heads[slot<J>(key<J>(n))];
        const Word older = head;
        head = n;  // p >= J, leaving slot zero available as the chain terminator.
        return older << (19 * (J - 1));
    }

    void append(Id y) noexcept {
        Word previous = 0;
        if (n >= 1) previous |= insert<1>();
        if (n >= 2) previous |= insert<2>();
        if (n >= 3) previous |= insert<3>();
        ids[n] = y;
        links[n] = previous;
        ++n;
    }

    template <unsigned J>
    void row(Id left, Id* out) const noexcept {
        const Word query = key<J>(n);
        Id p = heads[slot<J>(query)];
        Id votes = 0;
        // Links go strictly backwards, including through unrelated colliding keys.
        while (p >= left + J) {
            if (key<J>(p) == query) {
                out[1 + votes * 2] = p;
                out[2 + votes * 2] = ids[p];
                if (++votes == 4) break;
            }
            p = (links[p] >> (19 * (J - 1))) & MASK;
        }
        out[0] = votes;
    }
};
static_assert(sizeof(Reader) == (8u << 20) + 8);
}  // namespace

extern "C" {
int short_create(const Id* ids, std::size_t n, void** output) noexcept {
    if (!output || !ids || n < 4 || n > WIDTH - EXTRA) return 1;
    auto* r = new (std::nothrow) Reader;
    if (!r) return 2;
    std::memset(r->heads, 0, sizeof(r->heads));
    r->n = 0;
    r->end = static_cast<Id>(n) + EXTRA;
    for (std::size_t i = 0; i < n; ++i) {
        const Id y = ids[i];
        if (y >= LIMIT) {
            delete r;
            return 1;
        }
        r->append(y);
    }
    *output = r;
    return 0;
}

void short_destroy(void* ptr) noexcept { delete static_cast<Reader*>(ptr); }
Id short_position(const Reader* r) noexcept { return r->n; }
std::size_t short_storage() noexcept { return sizeof(Reader); }

int short_append(Reader* r, Id token) noexcept {
    if (!r || token >= LIMIT || r->n == r->end) return 1;
    r->append(token);
    return 0;
}

int short_lookup(const Reader* r, Id left, Id* output) noexcept {
    if (!r || !output || left > r->n) return 1;
    r->row<1>(left, output);
    r->row<2>(left, output + 9);
    r->row<3>(left, output + 18);
    return 0;
}
}
