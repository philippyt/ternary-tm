#pragma once
#include <cstdint>

namespace dttm {

// Fast pure-integer xorshift64* PRNG for automaton stochastic transitions.
struct FastRNG {
    uint64_t state;

    explicit FastRNG(uint64_t seed = 0x9E3779B97F4A7C15ULL)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ULL;
    }

    inline uint32_t next_u32() {
        return static_cast<uint32_t>(next_u64() >> 32);
    }

    // Returns uniform integer in [0, bound - 1] without floating point.
    inline uint32_t bounded(uint32_t bound) {
        return static_cast<uint32_t>((static_cast<uint64_t>(next_u32()) * bound) >> 32);
    }

    // Returns true with probability num / den (pure integer).
    inline bool bernoulli(uint32_t num, uint32_t den) {
        if (num == 0) return false;
        if (num >= den) return true;
        return bounded(den) < num;
    }
};

} // namespace dttm
