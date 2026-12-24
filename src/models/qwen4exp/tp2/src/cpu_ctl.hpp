// FNX_CPU_SHARE: the decode graph's control block, page-locked host memory the graph's kernels and the host thread
// that computes the missed experts on the CPU (cpu_share.cpp) both reach. Plain data only: included by CUDA and host
// sources. GPU writes: seq / topi / flag / act; host writes: epoch / done / out.
#pragma once

#include <cstdint>

#include "model.hpp"

namespace fnx {

constexpr int CS_MAXP = MAXT * TOPK;   // pairs in a window

struct alignas(64) CpuCtl {
    // ---- host -> device, before the window's graph is launched
    alignas(16) int epoch;
    // ---- device -> host: layer l's routing is in topi / flag (and act[l & 1] was copied earlier in the stream)
    int seq[NL];
    int topi[NL][CS_MAXP];             // pair e's expert
    unsigned char flag[NL][CS_MAXP];   // 2: the pair is computed on the CPU (the GPU leaves its part row alone)
    // ---- host -> device: layer l's CPU rows are in out[l & 1] at row e (pair index)
    int done[NL];
    // ---- device-written MoE input rows (layer parity), host-written output rows (pair index)
    alignas(16) float act[2][MAXT * N];
    alignas(16) float out[2][CS_MAXP * N];
    // ---- FNX_CPU_STATS: the merge kernel's wait cycles for each layer of the last window
    unsigned dbg_spin[NL];
};

}  // namespace fnx
