// Fixed-width C boundary for optional parity testing and Python integration.
#include "index.hpp"

#ifdef SUFFIX_FORCE_COLLISIONS
struct ConstantHash {
    std::uint64_t operator()(const suffix_native::Key&) const noexcept { return 0; }
};
using Handle = suffix_native::BasicIndex<ConstantHash>;
#else
using Handle = suffix_native::Index;
#endif

extern "C" {

Handle* suffix_create(std::uint64_t horizon) noexcept {
    try {
        return new Handle(horizon);
    } catch (...) {
        return nullptr;
    }
}

void suffix_destroy(Handle* index) noexcept { delete index; }

std::uint64_t suffix_position(const Handle* index) noexcept { return index->position(); }

std::size_t suffix_storage(const Handle* index) noexcept { return index->storage_bytes(); }

int suffix_append(Handle* index, std::uint64_t token) noexcept {
    try {
        index->append(token);
        return 0;
    } catch (...) {
        return -1;
    }
}

int suffix_extend(Handle* index, const std::uint64_t* tokens, std::size_t count) noexcept {
    try {
        if (count > std::numeric_limits<std::uint64_t>::max() - index->position()) return -1;
        for (std::size_t i = 0; i < count; ++i) index->append(tokens[i]);
        return 0;
    } catch (...) {
        return -1;
    }
}

int suffix_lookup(const Handle* index, std::uint64_t* triples) noexcept {
    try {
        const auto result = index->lookup();
        for (std::size_t i = 0; i < result.count; ++i) {
            triples[3 * i] = result.items[i].position;
            triples[3 * i + 1] = result.items[i].token;
            triples[3 * i + 2] = result.items[i].length;
        }
        return static_cast<int>(result.count);
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
