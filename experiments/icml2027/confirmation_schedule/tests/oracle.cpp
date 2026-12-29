// Independent CPU oracle from the installed PyTorch headers. No libtorch linkage.
#include <ATen/core/PhiloxRNGEngine.h>
#include <cstdint>
#include <iostream>

int main() {
    uint64_t key, row, offset;
    unsigned groups;
    while (std::cin >> key >> row >> offset >> groups) {
        at::Philox4_32 stream(key, row, offset);
        for (unsigned i = 0; i < groups * 4; i++) {
            std::cout << stream() << ' ';
        }
        std::cout << '\n';
    }
}
