// One append-only prefix. A posting is the absolute position of its accepted successor.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
using Id = std::uint32_t;
using Hash = std::uint64_t;
constexpr Id LIMIT = 248070, MAXIMUM = 1u << 19, EXTRA = 256;
constexpr Id MASK = MAXIMUM - 1, TOKEN = (1u << 18) - 1;
static_assert(LIMIT <= TOKEN + 1 && 18 + 4 * 19 == 94);

// No unaligned loads, packed ABI or bit fields. All shifts operate on unsigned words.
struct Entry {
    Id lo, middle, hi;
    constexpr Id token() const noexcept { return lo & TOKEN; }

    template <Id J>
    constexpr Id prior() const noexcept {
        static_assert(J >= 1 && J <= 4);
        if constexpr (J == 1) return (lo >> 18) | ((middle & 31u) << 14);
        if constexpr (J == 2) return (middle >> 5) & MASK;
        if constexpr (J == 3) return (middle >> 24) | ((hi & 2047u) << 8);
        return hi >> 11;
    }
};

constexpr Entry pack(Id y, Id a, Id b, Id c, Id d) noexcept {
    return {y | (a << 18), (a >> 14) | (b << 5) | (c << 24), (c >> 8) | (d << 11)};
}

constexpr bool check_bits() noexcept {
    // Check each isolated bit against zero and its complement against full fields.
    for (Id bit = 0; bit < 94; ++bit) {
        for (Id fill = 0; fill < 2; ++fill) {
            Id fields[] = {fill * TOKEN, fill * MASK, fill * MASK, fill * MASK, fill * MASK};
            if (bit < 18) fields[0] ^= 1u << bit;
            else fields[1 + (bit - 18) / 19] ^= 1u << ((bit - 18) % 19);
            const auto p = pack(fields[0], fields[1], fields[2], fields[3], fields[4]);
            if (p.token() != fields[0] || p.prior<1>() != fields[1] ||
                p.prior<2>() != fields[2] || p.prior<3>() != fields[3] ||
                p.prior<4>() != fields[4] || (p.hi >> 30)) return false;
        }
    }
    return true;
}
static_assert(sizeof(Entry) == 12 && check_bits());

constexpr Hash SEED = 0x243f6a8885a308d3ULL;
Hash extend(Hash h, Id y) noexcept {
    // Same mixing steps as suffix_native, newest symbol first for suffix reuse.
    h ^= y + 0x9e3779b97f4a7c15ULL;
    h *= 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 29);
}

struct Reader {
    Entry* stream;
    Id* heads;
    Id n, capacity;

    ~Reader() { delete[] stream; delete[] heads; }

    Id bucket(Id j, Hash h) const noexcept {
        const Id size = capacity / 4;
#ifdef JOINT_ONE_BUCKET
        (void)h;
        return (j - 1) * size;
#else
        return (j - 1) * size + static_cast<Id>(h % size);
#endif
    }

    void append(Id y) noexcept {
        Id links[4] = {};
        Hash h = SEED;
        for (Id j = 1; j <= 4 && j <= n; ++j) {
            h = extend(h, stream[n-j].token());
            Id& head = heads[bucket(j, h)];
            links[j-1] = head;
            head = n;  // Zero remains the terminator because every successor has n >= j.
        }
        stream[n++] = pack(y, links[0], links[1], links[2], links[3]);
    }

    template <Id J>
    void row(Id left, Id* out, Id& probes) const noexcept {
        if (n <= left + J) return;
        Hash h = SEED;
        for (Id k = 1; k <= J; ++k) h = extend(h, stream[n-k].token());
        Id p = heads[bucket(J, h)];
        constexpr Id stride = J == 4 ? 3 : 2;
        while (p >= left + J) {
            ++probes;
            Id length = 0;
            while (length < J && stream[p-length-1].token() == stream[n-length-1].token())
                ++length;
            if (length == J) {
                Id* fields = out + 1 + out[0] * stride;
                fields[0] = p;
                fields[1] = stream[p].token();
                if constexpr (J == 4) {
                    while (length < 16 && length < p-left &&
                           stream[p-length-1].token() == stream[n-length-1].token())
                        ++length;
                    fields[2] = length;
                }
                if (++out[0] == 4) break;
            }
            p = stream[p].prior<J>();
        }
    }
};
static_assert(sizeof(Reader) == 24, "expected 64-bit pointers");
}  // namespace

extern "C" {
int joint_create(const Id* prefix, std::size_t n, void** output) noexcept {
    if (!prefix || !output || n < 4 || n > MAXIMUM-EXTRA) return 1;
    const auto cap = static_cast<Id>(n)+EXTRA;
    auto* r = new (std::nothrow) Reader{nullptr, nullptr, 0, cap};
    if (!r) return 2;
    r->stream = new (std::nothrow) Entry[cap];
    r->heads = new (std::nothrow) Id[4*(cap/4)]();
    if (!r->stream || !r->heads) { delete r; return 2; }
    for (std::size_t i = 0; i < n; ++i) {
        const Id y = prefix[i];
        if (y >= LIMIT) { delete r; return 1; }
        r->append(y);
    }
    *output = r;
    return 0;
}

void joint_destroy(void* p) noexcept { delete static_cast<Reader*>(p); }
Id joint_position(const Reader* r) noexcept { return r->n; }
Id joint_capacity(const Reader* r) noexcept { return r->capacity; }
std::size_t joint_storage(const Reader* r) noexcept {
    return sizeof(Reader) + r->capacity*sizeof(Entry) + 4*(r->capacity/4)*sizeof(Id);
}

int joint_append(Reader* r, Id y) noexcept {
    if (!r || r->n >= r->capacity || y >= LIMIT) return 1;
    r->append(y);
    return 0;
}

int joint_lookup(const Reader* r, Id left, Id short_left, Id short_only, Id* out) noexcept {
    if (!r || !out || left > short_left || short_left > r->n || short_only > 1) return 1;
    // One count and four triples, three counts with four pairs each, four probe counts.
    std::memset(out, 0, 44*sizeof(Id));
    if (!short_only) r->row<4>(left, out, out[43]);
    if (!out[0]) {
        r->row<1>(short_left, out+13, out[40]);
        r->row<2>(short_left, out+22, out[41]);
        r->row<3>(short_left, out+31, out[42]);
    }
    return 0;
}
}
