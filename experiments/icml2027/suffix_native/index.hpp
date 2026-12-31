#ifndef LALAND_SUFFIX_NATIVE_INDEX_HPP
#define LALAND_SUFFIX_NATIVE_INDEX_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace suffix_native {

using Token = std::uint64_t;
using Position = std::uint64_t;
using Key = std::array<Token, 4>;

struct Candidate {
    Position position;
    Token token;
    std::uint32_t length;
};

struct Result {
    std::array<Candidate, 4> items{};
    std::size_t count = 0;
};

// Hashes address buckets only. Equality always compares the actual four IDs.
struct BucketHash {
    std::uint64_t operator()(const Key& key) const noexcept {
        std::uint64_t x = 0x243f6a8885a308d3ULL;
        for (Token id : key) {
            x ^= id + 0x9e3779b97f4a7c15ULL;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 29;
        }
        return x;
    }
};

// A single owner appends and reads one stream. Every successful operation
// after construction uses only fixed arrays and bounded stack temporaries.
template <class Hash = BucketHash>
class BasicIndex {
    using Slot = std::uint32_t;
    static constexpr Slot empty = std::numeric_limits<Slot>::max();

    struct Record {
        Slot next = empty;
        std::array<Slot, 3> older{empty, empty, empty};
    };

    struct Location {
        Slot bucket;
        Slot previous;
        Slot current;
    };

    static_assert(sizeof(Record) == 16, "unexpected posting layout");
    static_assert(sizeof(std::size_t) >= 8, "64-bit address space required");
    static_assert(sizeof(Token) + sizeof(Slot) + sizeof(Record) == 28, "payload layout");

    const Slot horizon_;
    Slot cursor_ = 0;
    Position position_ = 0;
    std::unique_ptr<Token[]> ring_;
    std::unique_ptr<Slot[]> heads_;
    std::unique_ptr<Record[]> records_;

    static Slot check_horizon(std::uint64_t h) {
        if (h < 16 || h > empty) throw std::invalid_argument("invalid token horizon");
        return static_cast<Slot>(h);
    }

    Slot behind(Slot end, Slot n) const noexcept {
        // All distances are at most 16 and never exceed the horizon.
        return end >= n ? end - n : horizon_ - (n - end);
    }

    Key key_at(Slot end) const noexcept {
        return {ring_[behind(end, 4)], ring_[behind(end, 3)],
                ring_[behind(end, 2)], ring_[behind(end, 1)]};
    }

    Location locate(const Key& key) const noexcept {
        const Slot bucket = static_cast<Slot>(Hash{}(key) % horizon_);
        Slot previous = empty;
        Slot current = heads_[bucket];
        while (current != empty && key_at(current) != key) {
            previous = current;
            current = records_[current].next;
        }
        return {bucket, previous, current};
    }

    void replace(const Location& loc, Slot successor) noexcept {
        if (loc.previous == empty) {
            heads_[loc.bucket] = successor;
        } else {
            records_[loc.previous].next = successor;
        }
    }

    void expire() {
        // The key starting at the outgoing token loses its observed successor
        // four positions later. Its IDs must still be intact during lookup.
        const Slot s = cursor_ >= horizon_ - 4 ? cursor_ - (horizon_ - 4) : cursor_ + 4;
        const auto loc = locate(key_at(s));
        if (loc.current == empty) throw std::logic_error("missing outgoing key");
        auto& entry = records_[loc.current];
        if (loc.current == s) {
            if (entry.older[0] != empty) throw std::logic_error("incorrect expiry order");
            replace(loc, entry.next);
            entry = Record{};
            return;
        }
        // When present, this is necessarily the oldest member. If displaced
        // by four newer postings it will never be needed again.
        for (auto& slot : entry.older) {
            if (slot == s) {
                slot = empty;
                return;
            }
        }
        if (entry.older.back() == empty) throw std::logic_error("missing outgoing posting");
    }

    void insert() noexcept {
        const auto loc = locate(key_at(cursor_));
        Record fresh;
        if (loc.current != empty) {
            // Promote the incoming ring slot to represent this exact key.
            // The displaced slot retains its token, but owns no chain link.
            auto& old = records_[loc.current];
            fresh.next = old.next;
            fresh.older = {loc.current, old.older[0], old.older[1]};
            old = Record{};
        }
        records_[cursor_] = fresh;
        replace(loc, cursor_);
    }

public:
    explicit BasicIndex(std::uint64_t horizon)
        : horizon_(check_horizon(horizon)),
          ring_(std::make_unique<Token[]>(horizon_)),
          heads_(std::make_unique<Slot[]>(horizon_)),
          records_(std::make_unique<Record[]>(horizon_)) {
        std::fill_n(heads_.get(), horizon_, empty);
    }

    BasicIndex(const BasicIndex&) = delete;
    BasicIndex& operator=(const BasicIndex&) = delete;

    Position position() const noexcept { return position_; }
    Slot horizon() const noexcept { return horizon_; }

    std::size_t array_bytes() const noexcept {
        return std::size_t(horizon_) * (sizeof(Token) + sizeof(Slot) + sizeof(Record));
    }

    std::size_t storage_bytes() const noexcept { return sizeof(*this) + array_bytes(); }

    template <class Integer>
    void append(Integer token) {
        static_assert(std::is_integral_v<Integer> && !std::is_same_v<Integer, bool>
                      && sizeof(Integer) <= sizeof(Token), "expected an integer token");
        if constexpr (std::is_signed_v<Integer>) {
            if (token < 0) throw std::invalid_argument("negative token");
        }
        if (position_ == std::numeric_limits<Position>::max()) {
            throw std::overflow_error("position exhausted");
        }
        if (position_ >= horizon_) expire();
        ring_[cursor_] = static_cast<Token>(token);
        if (position_ >= 4) insert();
        ++position_;
        if (++cursor_ == horizon_) cursor_ = 0;
    }

    Result lookup() const {
        Result out;
        if (position_ < 5) return out;
        const auto query = key_at(cursor_);
        const Slot head = locate(query).current;
        if (head == empty) return out;
        const Position left = position_ > horizon_ ? position_ - horizon_ : 0;
        Position newer = position_;
        for (std::size_t j = 0; j < out.items.size(); ++j) {
            const Slot slot = j == 0 ? head : records_[head].older[j - 1];
            if (slot == empty) break;
            const Slot age = cursor_ >= slot ? cursor_ - slot : horizon_ - (slot - cursor_);
            if (age > position_) throw std::logic_error("invalid posting age");
            const Position absolute = position_ - age;
            if (absolute < left + 4 || absolute >= newer || key_at(slot) != query) {
                throw std::logic_error("inconsistent exact posting");
            }
            Slot n = 4;
            const Position limit = std::min<Position>(16, absolute - left);
            while (n < limit &&
                   ring_[behind(slot, n + 1)] == ring_[behind(cursor_, n + 1)]) {
                ++n;
            }
            out.items[out.count++] = {absolute, ring_[slot], n};
            newer = absolute;
        }
        return out;
    }
};

using Index = BasicIndex<>;

}  // namespace suffix_native
#endif
