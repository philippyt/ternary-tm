#pragma once
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace utm {

static inline int ctz32(uint32_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(x);
#endif
}

static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

static inline int popcnt32(uint32_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
}

static inline int popcnt64(uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

struct FastRNG {
    uint64_t s[4];

    explicit FastRNG(uint64_t seed = 42) { reseed(seed); }

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    void reseed(uint64_t seed) {
        uint64_t x = seed ^ 0xA5A5A5A55A5A5A5AULL;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t res = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }

    inline uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32); }

    inline uint32_t bounded(uint32_t bound) {
        return bound <= 1 ? 0U : static_cast<uint32_t>((static_cast<uint64_t>(next_u32()) * bound) >> 32);
    }

    inline bool bernoulli(uint32_t num, uint32_t den) {
        if (num == 0) return false;
        if (num >= den) return true;
        return bounded(den) < num;
    }
};

// Pure-integer deterministic SplitMix64 Drop-Clause skip (~3 CPU cycles)
static inline bool drop_clause_skip(uint64_t seed, int k, uint32_t drop_num, uint32_t drop_den) {
    if (seed == 0 || drop_num == 0 || drop_den <= 1) return false;
    uint64_t z = seed ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    if ((drop_den & (drop_den - 1)) == 0) {
        return (static_cast<uint32_t>(z) & (drop_den - 1U)) < drop_num;
    }
    return (static_cast<uint32_t>(z) % drop_den) < drop_num;
}

} // namespace utm
