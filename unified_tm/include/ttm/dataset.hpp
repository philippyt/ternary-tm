#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "ttm/tensor.hpp"

namespace ttm {

struct ImageDataset {
    int H = 0, W = 0, C = 0, num_classes = 0;
    std::vector<Image> items;

    static ImageDataset load_utmi(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open UTMI file: " + path);
        char magic[4];
        is.read(magic, 4);
        if (std::memcmp(magic, "UTMI", 4) != 0) throw std::runtime_error("Bad UTMI magic: " + path);
        int32_t hdr[5];
        is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        int N = hdr[0], H = hdr[1], W = hdr[2], C = hdr[3], n_cls = hdr[4];
        std::vector<uint8_t> labels(N);
        is.read(reinterpret_cast<char*>(labels.data()), N);
        const size_t img_sz = static_cast<size_t>(C) * H * W;
        std::vector<uint8_t> raw(static_cast<size_t>(N) * img_sz);
        is.read(reinterpret_cast<char*>(raw.data()), raw.size());

        ImageDataset ds;
        ds.H = H;
        ds.W = W;
        ds.C = C;
        ds.num_classes = n_cls;
        ds.items.resize(N);
        for (int i = 0; i < N; ++i) {
            ds.items[i].H = H;
            ds.items[i].W = W;
            ds.items[i].C = C;
            ds.items[i].label = static_cast<int>(labels[i]);
            ds.items[i].px.assign(raw.data() + static_cast<size_t>(i) * img_sz,
                                  raw.data() + static_cast<size_t>(i + 1) * img_sz);
        }
        return ds;
    }
};

struct SparseDataset {
    int N = 0;
    int D = 0;
    int num_classes = 0;
    std::vector<int32_t> labels;
    std::vector<int64_t> indptr;
    std::vector<uint32_t> indices;

    static SparseDataset load_utms(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open UTMS file: " + path);
        char magic[4];
        is.read(magic, 4);
        if (std::memcmp(magic, "UTMS", 4) != 0) throw std::runtime_error("Bad UTMS magic: " + path);
        int32_t h3[3];
        int64_t nnz = 0;
        is.read(reinterpret_cast<char*>(h3), sizeof(h3));
        is.read(reinterpret_cast<char*>(&nnz), sizeof(nnz));
        SparseDataset ds;
        ds.N = h3[0];
        ds.D = h3[1];
        ds.num_classes = h3[2];
        ds.labels.resize(ds.N);
        ds.indptr.resize(static_cast<size_t>(ds.N) + 1);
        ds.indices.resize(static_cast<size_t>(nnz));
        is.read(reinterpret_cast<char*>(ds.labels.data()), ds.labels.size() * sizeof(int32_t));
        is.read(reinterpret_cast<char*>(ds.indptr.data()), ds.indptr.size() * sizeof(int64_t));
        is.read(reinterpret_cast<char*>(ds.indices.data()), ds.indices.size() * sizeof(uint32_t));
        return ds;
    }
};

}
