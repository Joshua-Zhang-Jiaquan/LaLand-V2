// Count bucket visits. Compile against the separately instrumented test headers only.
#include "index.hpp"
#include <iostream>

namespace {
using suffix_native::Position;
using suffix_native::Result;
struct OneBucket {
    std::uint64_t operator()(const suffix_native::Key&) const noexcept { return 0; }
};

template <class Index>
void watch(Position width, bool rare) {
    Index index(width);
    for (Position j = 0; j < width; ++j) {
        index.append((rare && j >= width - 4) ? 1 : 0);
    }
    visits = 0;
    const Result result = index.lookup();
    const Position actual = visits;
    // Direct suffix scan, independent of tags, links, ring positions and hashes.
    auto id = [=](Position p) -> Position { return rare && p >= width - 4 ? 1 : 0; };
    std::size_t matches = 0;
    for (Position j = width; j > 4 && matches < 4;) {
        --j;
        Position n = 0;
        while (n < 16 && n < j && id(j - n - 1) == id(width - n - 1)) ++n;
        if (n < 4) continue;
        const auto& c = result.items[matches++];
        if (c.position != j || c.token != id(j) || c.length != n) {
            throw std::logic_error("direct suffix scan differs");
        }
    }
    if (result.count != matches) throw std::logic_error("incorrect posting count");
    std::cout << width << ' ' << rare << ' ' << actual << ' ' << matches << '\n';
}

template <class Index>
void bounds() {
    for (int invalid : {0, 15, 524289, -1}) {
        try { Index must_fail(invalid); }
        catch (const std::invalid_argument&) { continue; }
        throw std::logic_error("invalid width accepted");
    }
    Index index(16);
    index.append(0);
    index.append(262143);
    for (int invalid : {-1, 262144}) {
        try { index.append(invalid); }
        catch (const std::invalid_argument&) { continue; }
        throw std::logic_error("invalid ID accepted");
    }
    if (index.position() != 2) throw std::logic_error("failed append was committed");
    for (int i = 0; i < 32768; ++i) {
        index.append(i % 29 < 9 ? i % 7 : 0);
        if (index.lookup().count > 4) throw std::logic_error("too many postings");
    }
}
}  // namespace

int main() {
    bounds<suffix_packed::BasicIndex<OneBucket>>();
    for (Position h : {4096,16384,65536,131072,262144,524288}) {
        for (const bool rare : {false,true}) {
            watch<suffix_native::BasicIndex<OneBucket>>(h, rare);
            watch<suffix_packed::BasicIndex<OneBucket>>(h, rare);
        }
    }
}
