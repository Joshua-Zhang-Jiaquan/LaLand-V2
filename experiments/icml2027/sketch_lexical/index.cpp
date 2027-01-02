// Lexical subset of sketch_index. No context keys or semantic posting lists.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
using Word = std::uint32_t;
using Pos = std::int32_t;
constexpr Word limit = 524288, vocab = 248070, slots = 8, buckets = 32768;
using Bucket = Pos[slots];

struct Index {
    Word size, capacity;
    Word *ids;
    Word counts[vocab];
    Pos last[vocab];
    Bucket lex[4][buckets];
};

static_assert(sizeof(Index) == 16 + 8 * vocab + 32 * 4 * buckets, "requires 64-bit layout");

// Hash newest first. Only the table key gets the final avalanche.
Word bucket(Word h) noexcept {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return (h ^ (h >> 16)) & (buckets - 1);
}

template <class Visit>
void suffixes(const Index &s, Visit visit) noexcept {
    Word h = 2166136261u, n = 0;
    for (Word row = 0; row < 4; ++row) {
        const Word length = 1u << row;
        if (s.size < length) break;
        while (n < length) {
            ++n;
            h = (h ^ s.ids[s.size - n]) * 16777619u;
        }
        visit(row, length, bucket(h));
    }
}

void append(Index &s, Word word) noexcept {
    const Pos t = static_cast<Pos>(s.size);
    suffixes(s, [&](Word row, Word, Word key) {
        auto &list = s.lex[row][key];
        std::memmove(list + 1, list, (slots - 1) * sizeof(Pos));
        list[0] = t;
    });
    s.ids[t] = word;
    ++s.counts[word];
    s.last[word] = t;
    ++s.size;
}

bool valid(const Word *ids, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (ids[i] >= vocab) return false;
    }
    return true;
}
}  // namespace

extern "C" {
std::size_t lex_storage(Word capacity) noexcept {
    if (!capacity || capacity > limit) return 0;
    return sizeof(Index) + capacity * sizeof(Word);
}

Index *lex_create(Word capacity) noexcept {
    if (!lex_storage(capacity)) return nullptr;
    auto *s = new (std::nothrow) Index;
    if (!s) return nullptr;
    s->ids = new (std::nothrow) Word[capacity];
    if (!s->ids) {
        delete s;
        return nullptr;
    }
    s->size = 0;
    s->capacity = capacity;
    std::memset(s->counts, 0, sizeof s->counts);
    std::memset(s->last, 0xff, sizeof s->last);
    std::memset(s->lex, 0xff, sizeof s->lex);
    return s;
}

void lex_destroy(Index *s) noexcept {
    delete[] s->ids;
    delete s;
}

Word lex_position(const Index *s) noexcept { return s->size; }

int lex_append(Index *s, Word word) noexcept {
    if (s->size == s->capacity || word >= vocab) return 1;
    append(*s, word);
    return 0;
}

int lex_extend(Index *s, const Word *ids, std::size_t n) noexcept {
    // Check the whole chunk before committing the first token.
    if (n > s->capacity - s->size || !valid(ids, n)) return 1;
    for (std::size_t i = 0; i < n; ++i) append(*s, ids[i]);
    return 0;
}

void lex_lookup(const Index *s, Pos *out) noexcept {
    std::memset(out, 0xff, 4 * sizeof(Bucket));
    suffixes(*s, [&](Word row, Word length, Word key) {
        Pos *write = out + slots * row;
        for (Pos p : s->lex[row][key]) {
            if (p < 0) break;
            // Collisions consume bucket space but cannot count as exact matches.
            if (std::memcmp(s->ids + p - length, s->ids + s->size - length,
                            length * sizeof(Word)) == 0) *write++ = p;
        }
    });
}

int lex_evidence(const Index *s, const Pos *pos, std::size_t n, Word *words,
                 Pos *exact, Pos *agreement) noexcept {
    if (n > 96) return 1;
    const Pos t = static_cast<Pos>(s->size);
    for (std::size_t i = 0; i < n; ++i) {
        const Pos p = pos[i];
        if (p < -1 || p >= t) return 1;
        words[i] = p < 0 ? 0 : s->ids[p];
        agreement[i] = p < 0 ? 0 : 64;
        Pos k = 0;
        while (k < 16 && k < p && s->ids[t - 1 - k] == s->ids[p - 1 - k]) ++k;
        exact[i] = k;
    }
    return 0;
}

int lex_stats(const Index *s, const Word *words, std::size_t n, Word *counts, Pos *last) noexcept {
    if (!valid(words, n)) return 1;
    for (std::size_t i = 0; i < n; ++i) {
        counts[i] = s->counts[words[i]];
        last[i] = s->last[words[i]];
    }
    return 0;
}
}  // extern "C"
