// TP2's prompt and wide-window selector, including the two-card output and ties across warps.
// Run under compute-sanitizer --tool racecheck --kernel-name kns=k_idx_select to check shared memory reuse.
#include "kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace fnx;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> T* managed(size_t count) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, count * sizeof(T)));
    return p;
}

// The CPU selects from the scorer's actual 16-bit keys. Equal scores keep the lowest pool indices.
std::vector<int> reference(const uint16_t* scores, int length, int card) {
    std::vector<int> pools(length / 4), cells;
    std::iota(pools.begin(), pools.end(), 0);
    std::stable_sort(pools.begin(), pools.end(), [&](int i, int j) { return scores[i] > scores[j]; });
    pools.resize(QSA_TOP_K / 4);
    std::sort(pools.begin(), pools.end());
    for (int j : pools)
        if (j % NCARD == card)
            for (int r = 0; r < 4; ++r) cells.push_back(j / NCARD * 4 + r);
    if (length / 4 % NCARD == card)
        for (int r = 0; r < length % 4; ++r) cells.push_back(length / 4 / NCARD * 4 + r);
    return cells;
}
}  // namespace

int main() {
    constexpr int rows = 33, stride = 8201, pages = (stride + KVP_BLOCKS - 1) / KVP_BLOCKS;
    constexpr int width = QSA_HEADS * QSA_KEY;
    int *pos = managed<int>(1), *pt = managed<int>(pages);
    std::iota(pt, pt + pages, 0);
    KvPages g{pt, KVP_BLOCKS * QSA_KEY, kvp_rows(0), 0};
    auto* keys = managed<uint16_t>(pages * g.page);
    auto* q = managed<float>(rows * width);
    auto* scores = managed<uint16_t>(rows * stride);
    auto* cells = managed<int>(2 * rows * qsa_maxsel());
    auto* counts = managed<int>(2 * rows);
    std::mt19937 rng(19);
    for (size_t j = 0; j < pages * g.page; ++j) keys[j] = (uint16_t) (0x3800 + rng() % 1024);
    int checked = 0;
    for (bool zero : {true, false}) {
        for (int j = 0; j < width; ++j) q[j] = zero ? 0.f : (int(rng() % 257) - 128) / 128.f;
        for (int j = 1; j < rows; ++j) std::copy_n(q, width, q + j * width);
        for (int pools : {513, 4096, 8192}) {
            for (int t : {1, 9, MAXT, rows}) {
                *pos = pools * 4 - 1 - t / 2;
                qsa_select(q, keys, g, scores, cells, counts, stride, pos, t, 0, nullptr,
                           cells + rows * qsa_maxsel(), counts + rows);
                check(cudaDeviceSynchronize());
                for (int r = 0; r < t; ++r) {
                    const int length = *pos + r + 1;
                    for (int card = 0; card < NCARD; ++card) {
                        const int at = card * rows + r;
                        if (length / 4 <= QSA_TOP_K / 4) {
                            if (counts[at] != -1) throw std::runtime_error("expected dense attention");
                            continue;
                        }
                        const auto want = reference(scores + r * stride, length, card);
                        if (counts[at] != (int) want.size() || !std::equal(want.begin(), want.end(), cells + at * qsa_maxsel())) {
                            std::printf("mismatch at length %d, row %d/%d, card %d, zero %d\n", length, r, t, card, zero);
                            return 1;
                        }
                        ++checked;
                    }
                }
            }
        }
    }
    for (void* p : std::vector<void*>{pos, pt, keys, q, scores, cells, counts}) check(cudaFree(p));
    std::printf("TP2 QSA matched %d card rows\n", checked);
}
