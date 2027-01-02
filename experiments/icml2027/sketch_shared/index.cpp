// Fixed global lexical history and a local semantic suffix. All reads are prefix-only.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
using Word = std::uint32_t;
using Code = std::uint64_t;
using Pos = std::int32_t;
constexpr Word limit = 524288, vocab = 248070, slots = 8;
constexpr Word lexical = 32768, semantic = 4096;
using Bucket = Pos[slots];

using Count = std::uint16_t;
constexpr Word local_limit = 4096;
static_assert(local_limit <= UINT16_MAX);

struct Index {
    Word size, capacity, cut;
    Word *ids;           // global positions
    Code *codes;         // local positions
    Count *inclusive;    // local count of ids[cut + p] through local position p
    Word counts[vocab];
    Pos last[vocab];
    Bucket lex[4][lexical];
    Bucket sem[8][semantic];
};

static_assert(sizeof(Index) == 40 + 8 * vocab + 32 * (4 * lexical + 8 * semantic),
              "requires the registered 64-bit layout");

void push(Bucket &bucket, Pos position) noexcept {
    std::memmove(bucket + 1, bucket, (slots - 1) * sizeof(Pos));
    bucket[0] = position;
}

// Word-wise FNV recurrence, newest token first. Avalanche only the table key.
Word bucket(Word h) noexcept {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return (h ^ (h >> 16)) & (lexical - 1);
}

template <class Visit>
void suffixes(const Word *ids, Word size, Visit visit) noexcept {
    Word h = 2166136261u, n = 0;
    for (Word row = 0; row < 4; ++row) {
        const Word length = 1u << row;
        if (size < length) break;
        while (n < length) {
            ++n;
            h = (h ^ ids[size - n]) * 16777619u;
        }
        visit(row, length, bucket(h));
    }
}

Code rotate(Code code) noexcept {
    return (code >> 8) | (code << 56);
}

Word slice(Code code, Word row) noexcept {
    return (code >> (16 * row)) & (semantic - 1);
}

void append(Index &s, Word word, Code code) noexcept {
    const Pos t = static_cast<Pos>(s.size);
    suffixes(s.ids, s.size, [&](Word row, Word, Word key) { push(s.lex[row][key], t); });
    if (s.size >= s.cut) {
        const Pos cut = static_cast<Pos>(s.cut);
        const Pos p = t - cut;
        for (Word row = 0; row < 4; ++row) {
            push(s.sem[row][slice(code, row)], p);
            push(s.sem[row + 4][slice(rotate(code), row)], p);
        }
        s.codes[p] = code;
        const Pos previous = s.last[word];
        s.inclusive[p] = previous < cut ? 1 : 1 + s.inclusive[previous - cut];
    }
    s.ids[t] = word;
    ++s.counts[word];
    s.last[word] = t;
    ++s.size;
}

void codes(const Index &s, Code code, Word offset, Pos *out) noexcept {
    for (Word row = 0; row < 4; ++row) {
        std::memcpy(out + slots * row, s.sem[offset + row][slice(code, row)], sizeof(Bucket));
    }
}

void lookup(const Index &s, Word base, Pos *out) noexcept {
    std::memset(out, 0xff, 4 * sizeof(Bucket));
    if (s.size <= base) return;
    suffixes(s.ids + base, s.size - base, [&](Word row, Word length, Word key) {
        Pos *write = out + slots * row;
        for (Pos t : s.lex[row][key]) {
            // The local stream's insertions form a suffix of this bucket's insertions.
            // All earlier entries, including collisions, are older than the cutoff.
            if (t < static_cast<Pos>(base + length)) break;
            if (std::memcmp(s.ids + t - length, s.ids + s.size - length,
                            length * sizeof(Word)) == 0) {
                *write++ = t - static_cast<Pos>(base);
            }
        }
    });
}

bool valid(const Word *words, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (words[i] >= vocab) return false;
    }
    return true;
}
}  // namespace

extern "C" {
std::size_t shared_storage(Word total, Word local) noexcept {
    if (total > limit || !local || local > total || local > local_limit) return 0;
    return sizeof(Index) + total * sizeof(Word) + local * (sizeof(Code) + sizeof(Count));
}

void shared_destroy(Index *s) noexcept {
    delete[] s->ids;
    delete[] s->codes;
    delete[] s->inclusive;
    delete s;
}

Index *shared_create(Word total, Word local) noexcept {
    if (!shared_storage(total, local)) return nullptr;
    auto *s = new (std::nothrow) Index;
    if (!s) return nullptr;
    s->ids = new (std::nothrow) Word[total];
    s->codes = new (std::nothrow) Code[local];
    s->inclusive = new (std::nothrow) Count[local];
    if (!s->ids || !s->codes || !s->inclusive) {
        shared_destroy(s);
        return nullptr;
    }
    s->size = 0;
    s->capacity = total;
    s->cut = total - local;
    std::memset(s->counts, 0, sizeof s->counts);
    std::memset(s->last, 0xff, sizeof s->last);
    std::memset(s->lex, 0xff, sizeof s->lex);
    std::memset(s->sem, 0xff, sizeof s->sem);
    return s;
}

Word shared_position(const Index *s) noexcept { return s->size; }

int shared_past(Index *s, const Word *ids, std::size_t n) noexcept {
    if (s->size > s->cut || n > s->cut - s->size || !valid(ids, n)) return 1;
    for (std::size_t i = 0; i < n; ++i) append(*s, ids[i], 0);
    return 0;
}

int shared_append(Index *s, Word word, Code code) noexcept {
    if (s->size < s->cut || s->size == s->capacity || word >= vocab) return 1;
    append(*s, word, code);
    return 0;
}

int shared_extend(Index *s, const Word *ids, const Code *pre, std::size_t n) noexcept {
    if (s->size < s->cut || n > s->capacity - s->size || !valid(ids, n)) return 1;
    for (std::size_t i = 0; i < n; ++i) append(*s, ids[i], pre[i]);
    return 0;
}

void shared_lexical(const Index *s, int local, Pos *out) noexcept {
    lookup(*s, local ? s->cut : 0, out);
}

void shared_first(const Index *s, Code query, Pos *out) noexcept {
    lookup(*s, s->cut, out);
    codes(*s, query, 0, out + 4 * slots);
}

void shared_second(const Index *s, Code query, Pos *out) noexcept {
    codes(*s, rotate(query), 4, out);
}

int shared_evidence(const Index *s, int local, const Pos *positions, std::size_t n,
                    Code query, Word *words, Code *prior, Pos *exact, Pos *agreement) noexcept {
    if (n > 96 || (!local && query)) return 1;
    const Word base = local ? s->cut : 0;
    const Pos t = s->size < base ? 0 : static_cast<Pos>(s->size - base);
    const Word *ids = s->ids + base;
    for (std::size_t i = 0; i < n; ++i) {
        const Pos p = positions[i];
        if (p < -1 || p >= t) return 1;
        if (p == -1) {
            words[i] = 0;
            prior[i] = 0;
            exact[i] = agreement[i] = 0;
            continue;
        }
        words[i] = ids[p];
        prior[i] = local ? s->codes[p] : 0;
        Pos k = 0;
        while (k < 16 && k < p && ids[t - 1 - k] == ids[p - 1 - k]) ++k;
        exact[i] = k;
        agreement[i] = 64 - __builtin_popcountll(query ^ prior[i]);
    }
    return 0;
}

int shared_stats(const Index *s, int local, const Word *words, std::size_t n,
                 Word *counts, Pos *last) noexcept {
    if (!valid(words, n)) return 1;
    const Pos cut = static_cast<Pos>(s->cut);
    for (std::size_t i = 0; i < n; ++i) {
        const Pos p = s->last[words[i]];
        if (!local) {
            counts[i] = s->counts[words[i]];
            last[i] = p;
        } else if (p >= cut) {
            counts[i] = s->inclusive[p - cut];
            last[i] = p - cut;
        } else {
            counts[i] = 0;
            last[i] = -1;
        }
    }
    return 0;
}
}  // extern "C"
