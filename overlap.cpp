// Exact overlap of two byte streams. See LM_REVIEW.md for the coverage argument.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>

using std::size_t;
using Hash = std::uint64_t;
constexpr size_t block = 64;
constexpr Hash base = 257;

std::string read_bytes(const char* path) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    std::string data(std::istreambuf_iterator<char>(file), {});
    if (data.empty()) throw std::runtime_error(std::string("Empty input: ") + path);
    return data;
}

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: overlap TRAIN HELD_OUT [OUTPUT_MASK_128]\n";
        return 2;
    }
    const auto train = read_bytes(argv[1]);
    const auto held = read_bytes(argv[2]);
    std::unordered_multimap<Hash, size_t> positions;
    for (size_t j = 0; j + block <= held.size(); j += block) {
        Hash key = 0;
        for (size_t k = 0; k < block; ++k)
            key = key * base + static_cast<unsigned char>(held[j + k]);
        positions.emplace(key, j);
    }

    // Unsigned arithmetic wraps modulo 2^64. Verify candidates before extending.
    Hash power = 1, hash = 0;
    for (size_t i = 0; i < block; ++i) power *= base;
    std::string mask128(held.size(), 0), mask256(held.size(), 0);
    size_t longest = 0;
    for (size_t i = 0; i < train.size(); ++i) {
        hash = hash * base + static_cast<unsigned char>(train[i]);
        if (i >= block) hash -= power * static_cast<unsigned char>(train[i - block]);
        if (i + 1 < block) continue;
        const size_t t = i + 1 - block;
        auto [it, end] = positions.equal_range(hash);
        for (; it != end; ++it) {
            const size_t j = it->second;
            if (train.compare(t, block, held, j, block) != 0) continue;
            size_t left = 0, right = block;
            while (left < j && left < t && held[j-left-1] == train[t-left-1]) ++left;
            while (right < held.size()-j && right < train.size()-t &&
                   held[j+right] == train[t+right]) ++right;
            const size_t length = left + right;
            if (length < 128) continue;
            longest = std::max(longest, length);
            std::fill_n(mask128.begin() + (j - left), length, 1);
            if (length >= 256) std::fill_n(mask256.begin() + (j - left), length, 1);
        }
    }
    std::cout << argv[1] << " vs " << argv[2] << " held_bytes=" << held.size()
              << " longest_ge128=" << longest << std::fixed << std::setprecision(3);
    for (const auto* mask : {&mask128, &mask256}) {
        auto count = std::count(mask->begin(), mask->end(), 1);
        std::cout << (mask == &mask128 ? " ge128=" : " ge256=")
                  << count << " (" << 100.0 * count / held.size() << "%)";
    }
    std::cout << '\n';
    if (argc == 4) {
        std::ofstream out(argv[3], std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(mask128.data(), mask128.size());
        out.close();
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
