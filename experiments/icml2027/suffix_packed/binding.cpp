// Preserve the fixed C calling convention of suffix_native.native.Library.
#include "index.hpp"

#ifdef SUFFIX_FORCE_COLLISIONS
struct SingleBucket {
    std::uint64_t operator()(const suffix_native::Key&) const noexcept { return 0; }
};
using Handle = suffix_packed::BasicIndex<SingleBucket>;
#else
using Handle = suffix_packed::Index;
#endif

extern "C" {

unsigned suffix_packed_abi() noexcept { return 1u; }

Handle* suffix_create(std::uint64_t width) noexcept {
    try { return new Handle(width); }
    catch (...) { return nullptr; }
}

void suffix_destroy(Handle* handle) noexcept { delete handle; }
std::uint64_t suffix_position(const Handle* handle) noexcept { return handle->position(); }
std::size_t suffix_storage(const Handle* handle) noexcept { return handle->storage_bytes(); }

int suffix_append(Handle* handle, std::uint64_t id) noexcept {
    try { handle->append(id); }
    catch (...) { return -1; }
    return 0;
}

int suffix_extend(Handle* handle, const std::uint64_t* ids, std::size_t size) noexcept {
    if (size > std::numeric_limits<std::uint64_t>::max() - handle->position()) return -1;
    for (std::size_t i = 0; i < size; ++i) {
        if (ids[i] >= (1u << 18)) return -1;
    }
    try {
        for (std::size_t i = 0; i < size; ++i) handle->append(ids[i]);
        return 0;
    } catch (...) { return -1; }
}

int suffix_lookup(const Handle* handle, std::uint64_t* output) noexcept {
    try {
        const auto r = handle->lookup();
        for (std::size_t i = 0; i < r.count; ++i) {
            const auto& x = r.items[i];
            output[3*i] = x.position;
            output[3*i+1] = x.token;
            output[3*i+2] = x.length;
        }
        return static_cast<int>(r.count);
    } catch (...) { return -1; }
}

}  // extern "C"
