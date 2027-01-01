#ifndef LALAND_SUFFIX_PACKED_INDEX_HPP
#define LALAND_SUFFIX_PACKED_INDEX_HPP

#include "../suffix_native/index.hpp"

// This index is for the bounded vocabulary and window of the F2 pilot.
// Appends and reads belong to a single serial stream.
namespace suffix_packed {

using suffix_native::Key;
using suffix_native::Position;
using suffix_native::Result;
using suffix_native::Token;

template <class Hash = suffix_native::BucketHash>
class BasicIndex {
    using Word = std::uint64_t;
    using Slot = std::uint32_t;
    static constexpr Slot max_width = 1u << 19;
    static constexpr Slot max_id = (1u << 18) - 1;
    static constexpr Slot shift_gap = 18;
    static constexpr Slot shift_head = 37;
    static constexpr Slot shift_tag = 57;
    static constexpr Word gap_mask = Word(max_width - 1) << shift_gap;
    static constexpr Word head_mask = Word(2 * max_width - 1) << shift_head;
    static constexpr Word tag_mask = ~Word{} << shift_tag;
    static_assert((max_id | gap_mask | head_mask | tag_mask) == ~Word{});
    static_assert((gap_mask >> shift_gap) + 1 == max_width);

    // A slot simultaneously stores a token occurrence and an unrelated bucket head.
    // Always preserve the other field, even if the head or a link aliases this word.
    std::unique_ptr<Word[]> words_;
    Position position_ = 0;
    const Slot h_;
    Slot cursor_ = 0;

    static Slot width(Position h) {
        if (h < 16 || h > max_width) throw std::invalid_argument("invalid packed horizon");
        return static_cast<Slot>(h);
    }

    Slot behind(Slot slot, Slot n) const noexcept {
        return slot >= n ? slot - n : h_ - (n - slot);
    }

    Slot age(Slot slot) const noexcept {
        return cursor_ >= slot ? cursor_ - slot : h_ - (slot - cursor_);
    }

    Slot token(Slot slot) const noexcept { return words_[slot] & max_id; }
    Slot gap(Slot slot) const noexcept { return (words_[slot] & gap_mask) >> shift_gap; }
    Slot head(Slot bucket) const noexcept { return (words_[bucket] & head_mask) >> shift_head; }

    void set_gap(Slot slot, Slot n) noexcept {
        words_[slot] = (words_[slot] & ~gap_mask) | (Word(n) << shift_gap);
    }

    void set_head(Slot bucket, Slot encoded) noexcept {
        words_[bucket] = (words_[bucket] & ~head_mask) | (Word(encoded) << shift_head);
    }

    Key key_at(Slot end) const noexcept {
        return {token(behind(end, 4)), token(behind(end, 3)),
                token(behind(end, 2)), token(behind(end, 1))};
    }

    bool equal(Slot slot, Word hash, const Key& query) const noexcept {
        return ((words_[slot] ^ hash) & tag_mask) == 0 && key_at(slot) == query;
    }

    void expire() noexcept {
        // Before the write, this is the oldest successor with a complete key.
        const Slot slot = cursor_ >= h_ - 4 ? cursor_ - (h_ - 4) : cursor_ + 4;
        const Slot bucket = Hash{}(key_at(slot)) % h_;
        if (head(bucket) == slot + 1) set_head(bucket, 0);
        // An interior tail reference expires by absolute age. Never follow it
        // to a reused word, even after many complete laps of this ring.
    }

    void trim(Slot first, Word hash, const Key& query) noexcept {
        // The incoming successor has age 0. Its four-token key and those of
        // previous candidates must still fit after the pending append.
        const Slot limit = static_cast<Slot>(std::min<Position>(position_ - 4, h_ - 5));
        Slot prior = 0, prior_age = 0;
        unsigned matches = 0;
        for (Slot a = first; a <= limit;) {
            const Slot slot = behind(cursor_, a);
            const Slot jump = gap(slot);
            if (equal(slot, hash, query) && ++matches == 4) {
                // The fourth older exact match is displaced. Keep any links to
                // older, *different* keys in the same bucket.
                const Slot after = a + jump;
                set_gap(prior, jump && after <= limit ? after - prior_age : 0);
                break;
            }
            if (!jump) break;
            prior = slot;
            prior_age = a;
            a += jump;  // Cumulative ages fit in 20 bits even on the final jump.
        }
    }

public:
    explicit BasicIndex(Position horizon)
        : words_(std::make_unique<Word[]>(width(horizon))), h_(static_cast<Slot>(horizon)) {}

    BasicIndex(const BasicIndex&) = delete;
    BasicIndex& operator=(const BasicIndex&) = delete;

    Position position() const noexcept { return position_; }
    Slot horizon() const noexcept { return h_; }
    std::size_t array_bytes() const noexcept { return std::size_t(h_) * sizeof(Word); }
    std::size_t storage_bytes() const noexcept { return array_bytes() + sizeof(*this); }

    template <class Integer>
    void append(Integer id) {
        static_assert(std::is_integral_v<Integer> && !std::is_same_v<Integer, bool> &&
                      sizeof(Integer) <= sizeof(Token), "expected an integer token");
        if (static_cast<Word>(id) > max_id) throw std::invalid_argument("invalid packed ID");
        if (position_ == std::numeric_limits<Position>::max()) {
            throw std::overflow_error("position exhausted");
        }
        if (position_ >= h_) expire();
        Word fields = static_cast<Word>(id);
        if (position_ >= 4) {
            const auto key = key_at(cursor_);
            const Word hash = Hash{}(key);
            const Slot bucket = hash % h_;
            const Slot previous = head(bucket);
            if (previous) {
                const Slot distance = age(previous - 1);
                if (!distance || distance > h_ - 5) throw std::logic_error("stale head");
                trim(distance, hash, key);
                fields |= Word(distance) << shift_gap;
            }
            fields |= hash & tag_mask;
            set_head(bucket, cursor_ + 1);
        }
        words_[cursor_] = (words_[cursor_] & head_mask) | fields;
        ++position_;
        if (++cursor_ == h_) cursor_ = 0;
    }

    Result lookup() const {
        Result out;
        if (position_ < 5) return out;
        const auto query = key_at(cursor_);
        const Word hash = Hash{}(query);
        const Slot encoded = head(hash % h_);
        if (!encoded) return out;
        const Slot visible = static_cast<Slot>(std::min<Position>(position_, h_));
        const Slot first = age(encoded - 1);
        if (!first || first > visible - 4) throw std::logic_error("stale posting");
        for (Slot a = first; a <= visible - 4;) {
            const Slot slot = behind(cursor_, a);
            if (equal(slot, hash, query)) {
                Slot n = 4;
                const Slot limit = std::min<Slot>(16, visible - a);
                while (n < limit && token(behind(slot, n + 1)) ==
                                    token(behind(cursor_, n + 1))) {
                    ++n;
                }
                out.items[out.count++] = {position_ - a, token(slot), n};
                if (out.count == out.items.size()) break;
            }
            const Slot jump = gap(slot);
            if (!jump) break;
            a += jump;
        }
        return out;
    }
};

using Index = BasicIndex<>;
static_assert(sizeof(Index) == 24, "expected 64-bit ABI");

}  // namespace suffix_packed
#endif
