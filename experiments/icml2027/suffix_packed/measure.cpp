// All input arrays and both indexes are prepared independently of the clocks.
// The stream generator, output checksum and clock methods are copied verbatim
// into this temporary header from the pinned native benchmark by bench.py.
#include "index.hpp"
#include <chrono>
#include <ctime>
#include <iostream>
#include <string>
#include <vector>

namespace fixture {
#include "native_fixture.hpp"
}

namespace {
using namespace fixture;

struct Measurement {
    Time fill, online;
    Digest output;
};

void compare(const Result& a, const Result& b) {
    if (a.count != b.count) throw std::logic_error("different number of candidates");
    for (std::size_t i = 0; i < a.count; ++i) {
        const auto& x = a.items[i];
        const auto& y = b.items[i];
        if (x.position != y.position || x.token != y.token || x.length != y.length) {
            throw std::logic_error("different posting");
        }
    }
}

Digest check(Word h, const std::vector<Word>& input) {
    suffix_native::Index native(h);
    suffix_packed::Index packed(h);
    if (native.array_bytes() != 28 * h || native.storage_bytes() != 28 * h + 40 ||
        packed.array_bytes() != 8 * h || packed.storage_bytes() != 8 * h + 24) {
        throw std::logic_error("unexpected index storage");
    }
    Digest out;
    for (Word i = 0; i < input.size(); ++i) {
        const auto expected = native.lookup();
        compare(expected, packed.lookup());
        if (i >= h) out.consume(expected);
        native.append(input[i]);
        packed.append(input[i]);
    }
    compare(native.lookup(), packed.lookup());
    if (native.position() != input.size() || packed.position() != input.size()) {
        throw std::logic_error("lost positions");
    }
    return out;
}

template <class Path>
Measurement time_one(Word h, const std::vector<Word>& input, const Digest& expected) {
    Path index(h);
    Digest digest;
    const Time a = now();
    for (Word i = 0; i < h; ++i) index.append(input[i]);
    const Time b = now();
    for (Word i = h; i < input.size(); ++i) {
        digest.consume(index.lookup());
        index.append(input[i]);
    }
    const Time c = now();
    if (!(digest == expected) || index.position() != input.size()) {
        throw std::logic_error("timed stream changed");
    }
    return {elapsed(a, b), elapsed(b, c), digest};
}

void run(Word h, const std::string& pattern) {
    if ((h != 4096 && h != 16384 && h != 65536 && h != 131072 && h != 262144 &&
         h != 524288) ||
        (pattern != "uniform" && pattern != "doubled" && pattern != "cyclic")) {
        throw std::invalid_argument("unregistered setting");
    }
    const Word steps = std::max<Word>(65536, h);
    const auto input = generated(h + steps, pattern);
    const Digest expected = check(h, input);
    // The first pair is always a warmup. Retain its raw times too.
    for (int pair = 0; pair <= 8; ++pair) {
        for (int index = 0; index < 2; ++index) {
            const bool small = (pair + index) % 2 != 0;
            const auto m = small ? time_one<suffix_packed::Index>(h, input, expected)
                                 : time_one<suffix_native::Index>(h, input, expected);
            std::cout << pair << ' ' << (small ? "packed" : "native") << ' '
                      << m.fill.wall << ' ' << m.fill.cpu << ' ' << m.online.wall << ' '
                      << m.online.cpu << ' ' << m.output.active << ' ' << m.output.candidates
                      << ' ' << m.output.checksum << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("expected horizon and stream name");
        run(std::stoull(argv[1]), argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
