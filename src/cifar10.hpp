#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "rng.hpp"

namespace dttm {

struct Image32 {
    uint8_t label = 0;
    // Planar RGB: [3][32 * 32]
    std::array<uint8_t, 3 * 32 * 32> px{};

    inline uint8_t at(int c, int y, int x) const {
        return px[c * 1024 + y * 32 + x];
    }
};

struct Cifar10Dataset {
    std::vector<Image32> train;
    std::vector<Image32> test;

    static void load_batch(const std::string& path, std::vector<Image32>& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("Failed to open CIFAR-10 batch: " + path);
        }
        constexpr size_t rec_size = 1 + 3072;
        std::array<uint8_t, rec_size> buf{};
        while (f.read(reinterpret_cast<char*>(buf.data()), rec_size)) {
            Image32 img;
            img.label = buf[0];
            std::copy(buf.begin() + 1, buf.end(), img.px.begin());
            out.push_back(img);
        }
    }

    static Cifar10Dataset load(const std::string& dir) {
        Cifar10Dataset ds;
        ds.train.reserve(50000);
        ds.test.reserve(10000);
        for (int b = 1; b <= 5; ++b) {
            load_batch(dir + "/data_batch_" + std::to_string(b) + ".bin", ds.train);
        }
        load_batch(dir + "/test_batch.bin", ds.test);
        return ds;
    }
};

// Pure-integer data augmentation: random horizontal flip + random shift + optional brightness/contrast jitter.
inline Image32 augment_image(const Image32& src, FastRNG& rng, bool hflip = true, int max_shift = 3, bool color_jitter = false) {
    Image32 dst;
    dst.label = src.label;
    bool flip = hflip && (rng.next_u32() & 1U);
    int dy = (max_shift > 0) ? (static_cast<int>(rng.bounded(2 * max_shift + 1)) - max_shift) : 0;
    int dx = (max_shift > 0) ? (static_cast<int>(rng.bounded(2 * max_shift + 1)) - max_shift) : 0;

    // Pure-integer contrast scale in [14..18]/16 and brightness delta in [-16..+16]
    int c_scale = color_jitter ? (14 + static_cast<int>(rng.bounded(5))) : 16;
    int b_delta = color_jitter ? (static_cast<int>(rng.bounded(33)) - 16) : 0;

    auto reflect = [](int v) {
        if (v < 0) return -v;
        if (v >= 32) return 62 - v;
        return v;
    };

    for (int c = 0; c < 3; ++c) {
        const uint8_t* sp = src.px.data() + c * 1024;
        uint8_t* dp = dst.px.data() + c * 1024;
        int ch_delta = color_jitter ? (b_delta + static_cast<int>(rng.bounded(9)) - 4) : 0;
        for (int y = 0; y < 32; ++y) {
            int sy = reflect(y + dy);
            for (int x = 0; x < 32; ++x) {
                int rx = flip ? (31 - x) : x;
                int sx = reflect(rx + dx);
                int v = sp[sy * 32 + sx];
                if (color_jitter) {
                    v = (((v - 128) * c_scale) >> 4) + 128 + ch_delta;
                    if (v < 0) v = 0;
                    else if (v > 255) v = 255;
                }
                dp[y * 32 + x] = static_cast<uint8_t>(v);
            }
        }
    }
    return dst;
}

inline Image32 flip_horizontal(const Image32& src) {
    Image32 dst;
    dst.label = src.label;
    for (int c = 0; c < 3; ++c) {
        const uint8_t* sp = src.px.data() + c * 1024;
        uint8_t* dp = dst.px.data() + c * 1024;
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                dp[y * 32 + x] = sp[y * 32 + (31 - x)];
            }
        }
    }
    return dst;
}

inline Image32 shift_image(const Image32& src, int dx, int dy) {
    Image32 dst;
    dst.label = src.label;
    for (int c = 0; c < 3; ++c) {
        const uint8_t* sp = src.px.data() + c * 1024;
        uint8_t* dp = dst.px.data() + c * 1024;
        for (int y = 0; y < 32; ++y) {
            int sy = y + dy;
            if (sy < 0) sy = 0; else if (sy >= 32) sy = 31;
            for (int x = 0; x < 32; ++x) {
                int sx = x + dx;
                if (sx < 0) sx = 0; else if (sx >= 32) sx = 31;
                dp[y * 32 + x] = sp[sy * 32 + sx];
            }
        }
    }
    return dst;
}

// Pure-integer fixed-point bilinear center-crop zoom (crop_margin pixels off each edge -> 32x32).
// Zero floats: uses 8-bit fractional coordinates (0..256) for crisp scale-invariant TTA!
inline Image32 zoom_image(const Image32& src, int crop_margin = 2, int dx = 0, int dy = 0) {
    Image32 dst;
    dst.label = src.label;
    const int span = std::max(4, 31 - 2 * crop_margin);
    for (int c = 0; c < 3; ++c) {
        const uint8_t* sp = src.px.data() + c * 1024;
        uint8_t* dp = dst.px.data() + c * 1024;
        for (int y = 0; y < 32; ++y) {
            int uy = (crop_margin + dy) * 256 + (y * span * 256) / 31;
            if (uy < 0) uy = 0;
            if (uy > 31 * 256) uy = 31 * 256;
            int y0 = uy >> 8;
            int y1 = std::min(31, y0 + 1);
            int fy = uy & 255;
            int iy = 256 - fy;
            for (int x = 0; x < 32; ++x) {
                int ux = (crop_margin + dx) * 256 + (x * span * 256) / 31;
                if (ux < 0) ux = 0;
                if (ux > 31 * 256) ux = 31 * 256;
                int x0 = ux >> 8;
                int x1 = std::min(31, x0 + 1);
                int fx = ux & 255;
                int ix = 256 - fx;
                int top = ix * sp[y0 * 32 + x0] + fx * sp[y0 * 32 + x1];
                int bot = ix * sp[y1 * 32 + x0] + fx * sp[y1 * 32 + x1];
                int val = (iy * top + fy * bot + 32768) >> 16;
                dp[y * 32 + x] = static_cast<uint8_t>(val < 0 ? 0 : (val > 255 ? 255 : val));
            }
        }
    }
    return dst;
}

} // namespace dttm
