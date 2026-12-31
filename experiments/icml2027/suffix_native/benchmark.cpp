// Linux CPU benchmark. Only the fixed artificial streams in DESIGN.md are accepted.
#include "index.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
using Word = std::uint64_t;
using Index = suffix_native::Index;
using Result = suffix_native::Result;
using Clock = std::chrono::steady_clock;

Word splitmix(Word& seed) {
    Word n = (seed += 0x9e3779b97f4a7c15ULL);
    n = (n ^ (n >> 30)) * 0xbf58476d1ce4e5b9ULL;
    n = (n ^ (n >> 27)) * 0x94d049bb133111ebULL;
    return n ^ (n >> 31);
}

std::vector<Word> generated(std::size_t count, const std::string& pattern) {
    std::vector<Word> values(count);
    Word seed = 20261231;
    for (std::size_t i = 0; i < count; ++i) {
        Word token = splitmix(seed) % 248070;
        if (pattern == "doubled" && i % 64 >= 32) token = values[i - 32];
        if (pattern == "cyclic") token = i % 257;
        values[i] = token;
    }
    return values;
}

struct Digest {
    Word candidates = 0;
    Word active = 0;
    Word checksum = 14695981039346656037ULL;

    void add(Word v) noexcept { checksum = (checksum ^ v) * 1099511628211ULL; }

    void consume(const Result& result) noexcept {
        active += result.count != 0;
        candidates += result.count;
        add(result.count);
        for (std::size_t i = 0; i < result.count; ++i) {
            const auto& x = result.items[i];
            add(x.position);
            add(x.token);
            add(x.length);
        }
    }

    bool operator==(const Digest& d) const noexcept {
        return checksum == d.checksum && candidates == d.candidates && active == d.active;
    }
};

struct Time {
    Word wall;
    Word cpu;
};

Time now() {
    timespec time{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0) {
        throw std::runtime_error("missing process clock");
    }
    const auto t = Clock::now().time_since_epoch();
    return {static_cast<Word>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count()),
            Word(time.tv_sec) * 1000000000ULL + Word(time.tv_nsec)};
}

Time elapsed(Time a, Time b) { return {b.wall - a.wall, b.cpu - a.cpu}; }

Word bytes(const std::string& field) {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.compare(0, field.size(), field) == 0) {
            return std::stoull(line.substr(field.size())) * 1024;
        }
    }
    throw std::runtime_error("missing Linux process counter");
}

struct Trial {
    Time setup, fill, stream;
    Digest digest;
};

Trial measure(std::size_t h, const std::vector<Word>& data) {
    Digest digest;
    const Time t0 = now();
    Index index(h);
    const Time t1 = now();
    for (std::size_t i = 0; i < h; ++i) index.append(data[i]);
    const Time t2 = now();
    for (std::size_t i = h; i < data.size(); ++i) {
        digest.consume(index.lookup());
        index.append(data[i]);
    }
    const Time t3 = now();
    if (index.position() != data.size() || index.array_bytes() != 28 * h ||
        index.storage_bytes() != sizeof(index) + 28 * h) {
        throw std::logic_error("position or storage mismatch");
    }
    return {elapsed(t0, t1), elapsed(t1, t2), elapsed(t2, t3), digest};
}

void emit_time(Time dt) {
    std::cout << "[" << dt.wall << "," << dt.cpu << "]";
}

void run(std::size_t h, const std::string& pattern) {
    const Word initial = bytes("VmRSS:");
    const auto steps = std::max<std::size_t>(h, 65536);
    const auto data = generated(h + steps, pattern);
    const Digest expected = measure(h, data).digest;
    std::array<Trial, 7> trials{};
    for (auto& trial : trials) {
        trial = measure(h, data);
        if (!(trial.digest == expected)) throw std::logic_error("unstable output");
    }
    const Word high = bytes("VmHWM:");
    std::cout << "{\"horizon\":" << h << ",\"steps\":" << steps
              << ",\"pattern\":\"" << pattern << "\",\"input_bytes\":"
              << data.capacity() * sizeof(Word)
              << ",\"array_bytes\":" << h * 28
              << ",\"handle_bytes\":" << sizeof(Index)
              << ",\"result_bytes\":" << sizeof(Result)
              << ",\"initial_rss_bytes\":" << initial
              << ",\"peak_rss_bytes\":" << high
              << ",\"active\":" << expected.active
              << ",\"candidates\":" << expected.candidates
              << ",\"checksum\":\"" << expected.checksum << "\",\"trials\":[";
    bool first = true;
    for (const auto& trial : trials) {
        if (!first) std::cout << ",";
        first = false;
        std::cout << "{\"setup\":";
        emit_time(trial.setup);
        std::cout << ",\"fill\":";
        emit_time(trial.fill);
        std::cout << ",\"stream\":";
        emit_time(trial.stream);
        std::cout << "}";
    }
    std::cout << "]}\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("expected horizon and trace");
        const auto h = std::stoull(argv[1]);
        const std::string pattern = argv[2];
        if ((h != 4096 && h != 16384 && h != 65536 && h != 524288) ||
            (pattern != "uniform" && pattern != "doubled" && pattern != "cyclic")) {
            throw std::invalid_argument("unregistered benchmark case");
        }
        run(h, pattern);
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
