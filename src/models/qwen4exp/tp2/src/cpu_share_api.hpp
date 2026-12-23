// FNX_CPU_SHARE: the CPU share's interface (cpu_share.cpp): the engine builds a CpuShareConfig once, then the decode
// window's graph runs with cpu_share_ctl()'s pointer and the host answers its layers in cpu_share_service() while the
// graph executes. No std types cross this boundary (cpu_share.cpp is a C++20 target, the engine C++17).
#pragma once

#include <cstddef>
#include <cstdint>

#include "cpu_ctl.hpp"

namespace fnx {

struct CpuShareConfig {
    int device = 0;                           // the CUDA device of the card's control block
    int n_layers = 0;
    int n_embd = 0, n_ff = 0;                 // per-card geometry (NCARD == 1)
    const int* gu_type = nullptr;             // [n_layers] ggml type of the gate|up experts
    const int* d_type = nullptr;              // [n_layers] ggml type of the down experts
    const size_t* gu_stride = nullptr;        // [n_layers] bytes per expert gate|up
    const size_t* d_stride = nullptr;         // [n_layers] bytes per expert down
    const char* const* host_gu = nullptr;     // [n_layers * NEXP] the live host-copy table (mapped host memory; the
    const char* const* host_dn = nullptr;     // engine updates it when an expert swaps in or out; null: in a VRAM slot)
    const unsigned char* layer_live = nullptr; // [n_layers] 0: every expert in a VRAM slot (no plan to wait for)
    int workers = 0;                          // 0: every physical core but the host's
    int cpu_pct = 70;                         // percent of a window's missed experts computed on the CPU
};

struct CpuShare;

// null (with a line on stderr) when a layer's format or host copies do not fit the CPU path
CpuShare* cpu_share_create(const CpuShareConfig& cfg);
void cpu_share_destroy(CpuShare* s);
void cpu_share_begin(CpuShare* s);            // a new window's epoch, before its graph is launched
void cpu_share_service(CpuShare* s, int T);   // while the window's graph runs: answer each layer's routing in turn
void cpu_share_window(CpuShare* s, float gpu_ms, double wall_ms);   // FNX_CPU_STATS: a finished window's times
CpuCtl* cpu_share_ctl(CpuShare* s);           // the control block as the kernels see it
int cpu_share_pct(CpuShare* s);

}  // namespace fnx
