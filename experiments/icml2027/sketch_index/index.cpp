// Fixed postings over accepted positions. No allocation during insertion.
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

struct Index {
    Word size, capacity;
    Word *ids;
    Code *codes;
    Word counts[vocab];
    Pos last[vocab];
    Bucket lex[4][lexical];
    Bucket sem[8][semantic];
};

static_assert(sizeof(Index) == 24 + 8 * vocab + 32 * (4 * lexical + 8 * semantic),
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
    for (Word row = 0; row < 4; ++row) {
        push(s.sem[row][slice(code, row)], t);
        push(s.sem[row + 4][slice(rotate(code), row)], t);
    }
    s.ids[t] = word;
    s.codes[t] = code;
    ++s.counts[word];
    s.last[word] = t;
    ++s.size;
}

void codes(const Index &s, Code code, Word offset, Pos *out) noexcept {
    for (Word row = 0; row < 4; ++row) {
        std::memcpy(out + slots * row, s.sem[offset + row][slice(code, row)], sizeof(Bucket));
    }
}

// This helper receives only the committed IDs and the four lexical tables.
void lexical_only(const Word *ids, Word size, const Bucket (&tables)[4][lexical],
                  Pos *out) noexcept {
    std::memset(out, 0xff, 4 * sizeof(Bucket));
    suffixes(ids, size, [&](Word row, Word length, Word key) {
        Pos *write = out + slots * row;
        for (Pos t : tables[row][key]) {
            if (t < 0) break;
            // Every posting in this table had a prefix of at least 'length'.
            if (std::memcmp(ids + t - length, ids + size - length, length * sizeof(Word)) == 0) *write++ = t;
        }
    });
}

void first(const Index &s, Code code, Pos *out) noexcept {
    lexical_only(s.ids, s.size, s.lex, out);
    codes(s, code, 0, out + 4 * slots);
}

bool valid(const Word *words, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (words[i] >= vocab) return false;
    }
    return true;
}
}  // namespace

extern "C" {
std::size_t sketch_storage(Word capacity) noexcept {
    if (!capacity || capacity > limit) return 0;
    return sizeof(Index) + capacity * (sizeof(Word) + sizeof(Code));
}

Index *sketch_create(Word capacity) noexcept {
    if (!sketch_storage(capacity)) return nullptr;
    auto *s = new (std::nothrow) Index;
    if (!s) return nullptr;
    s->ids = new (std::nothrow) Word[capacity];
    s->codes = new (std::nothrow) Code[capacity];
    if (!s->ids || !s->codes) {
        delete[] s->ids;
        delete[] s->codes;
        delete s;
        return nullptr;
    }
    s->size = 0;
    s->capacity = capacity;
    std::memset(s->counts, 0, sizeof s->counts);
    std::memset(s->last, 0xff, sizeof s->last);
    std::memset(s->lex, 0xff, sizeof s->lex);
    std::memset(s->sem, 0xff, sizeof s->sem);
    return s;
}

void sketch_destroy(Index *s) noexcept {
    delete[] s->ids;
    delete[] s->codes;
    delete s;
}

Word sketch_position(const Index *s) noexcept { return s->size; }

void sketch_lexical(const Index *s, Pos *out) noexcept {
    lexical_only(s->ids, s->size, s->lex, out);
}

void sketch_first(const Index *s, Code query, Pos *out) noexcept { first(*s, query, out); }

void sketch_second(const Index *s, Code query, Pos *out) noexcept {
    codes(*s, rotate(query), 4, out);
}

int sketch_append(Index *s, Word word, Code code) noexcept {
    if (s->size == s->capacity || word >= vocab) return 1;
    append(*s, word, code);
    return 0;
}

// Validate the whole chunk before any mutation. Query each position before storing it.
int sketch_extend(Index *s, const Word *ids, const Code *pre, std::size_t n, Pos *one,
                  const Code *queries, Pos *two) noexcept {
    if (n > s->capacity - s->size || !valid(ids, n)) return 1;
    for (std::size_t i = 0; i < n; ++i) {
        if (one) first(*s, pre[i], one + 8 * slots * i);
        if (two) codes(*s, rotate(queries[i]), 4, two + 4 * slots * i);
        append(*s, ids[i], pre[i]);
    }
    return 0;
}

// Read only the supplied postings. Positions are relative to this prefix.
int sketch_evidence(const Index *s, const Pos *positions, std::size_t n, Code query,
                    Word *words, Code *prior, Pos *exact, Pos *agreement) noexcept {
    const Pos t = static_cast<Pos>(s->size);
    if (n > 96) return 1;
    for (std::size_t i = 0; i < n; ++i) {
        const Pos p = positions[i];
        if (p < -1 || p >= t) return 1;
        if (p == -1) {
            words[i] = 0;
            prior[i] = 0;
            exact[i] = agreement[i] = 0;
            continue;
        }
        words[i] = s->ids[p];
        prior[i] = s->codes[p];
        Pos k = 0;
        while (k < 16 && k < p && s->ids[t - 1 - k] == s->ids[p - 1 - k]) ++k;
        exact[i] = k;
        agreement[i] = 64 - __builtin_popcountll(query ^ prior[i]);
    }
    return 0;
}

int sketch_stats(const Index *s, const Word *words, std::size_t n,
                 Word *counts, Pos *last) noexcept {
    if (!valid(words, n)) return 1;
    for (std::size_t i = 0; i < n; ++i) {
        counts[i] = s->counts[words[i]];
        last[i] = s->last[words[i]];
    }
    return 0;
}
}  // extern "C"
