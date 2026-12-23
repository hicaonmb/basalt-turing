// FNX_CPU_SHARE: the missed routed experts computed on the CPU from their page-locked host copies while the decode
// window's graph runs on the card. The graph's router marks each missed job CPU (cache_plan, moe.cuh), copies the
// layer's MoE input rows into the control block and raises seq[layer]; this file's service loop sees it, runs the
// layer's experts through basalt's CPU expert pool (native GGUF arithmetic, kernels_cpu) into the control block's
// output rows, and raises done[layer], which the graph's merge kernel waits on before the ring sums the layer.
#include <cuda_runtime.h>

#include "cpu_share_api.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

namespace fnx {

namespace {

using basalt::kernels::cpu::ExpertJobMulti;
using basalt::kernels::cpu::ExpertPool;
using basalt::kernels::cpu::NativeFmt;
constexpr int kPoolNt = basalt::kernels::cpu::MAXT;   // the pool's tokens per job (8)

// the host address of a device-mapped pointer (the same under UVA; cudaPointerGetAttributes reports the host side)
const uint8_t* host_view(const void* p, bool& ok) {
    ok = false;
    if (!p) return nullptr;
    cudaPointerAttributes a{};
    const cudaError_t e = cudaPointerGetAttributes(&a, p);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (a.type != cudaMemoryTypeHost) return nullptr;
    ok = true;
    return (const uint8_t*) (a.hostPointer ? a.hostPointer : p);
}

}  // namespace

struct CpuShare {
    CpuCtl* host = nullptr;
    CpuCtl* dev = nullptr;
    ExpertPool* pool = nullptr;
    std::vector<NativeFmt> fmt;            // [NL]
    std::vector<ExpertJobMulti> jobs;      // [CS_MAXP]
    std::vector<uint8_t> nact;             // [MAXT * act_stride]
    const char* const* gu_tab = nullptr;   // [NL * NEXP] the live host-copy table (mapped host memory)
    const char* const* dn_tab = nullptr;
    std::vector<unsigned char> layer_live;   // [NL] 0: the layer's experts are all in VRAM (no plan)
    size_t act_stride = 0;
    int epoch = 0;
    int cpu_pct = 0;
    int workers = 0;
    bool stats = false;
    bool dbg_pending = false;
    long long st_win = 0, st_jobs = 0, st_cpu_ns = 0, st_svc_ns = 0, st_spin_ns = 0;
    long long st_poll_ns = 0, st_prep_ns = 0, st_pool_ns = 0, st_layers = 0, st_spin_cyc = 0;
    long long st_gpu_ns = 0, st_wall_ns = 0;
};

CpuShare* cpu_share_create(const CpuShareConfig& cfg) {
    if (cfg.n_layers != NL || cfg.n_embd != N || cfg.n_ff <= 0) {
        std::fprintf(stderr, "fnx: cpu share: off (geometry %d layers, n_embd %d, n_ff %d does not match the build)\n", cfg.n_layers,
                     cfg.n_embd, cfg.n_ff);
        return nullptr;
    }
    if (!cfg.gu_type || !cfg.d_type || !cfg.gu_stride || !cfg.d_stride || !cfg.host_gu || !cfg.host_dn) {
        std::fprintf(stderr, "fnx: cpu share: off (no configuration)\n");
        return nullptr;
    }
    CpuShare* s = new CpuShare();
    s->cpu_pct = cfg.cpu_pct;
    s->stats = std::getenv("FNX_CPU_STATS") != nullptr;
    s->layer_live.assign((size_t) NL, 1);
    if (cfg.layer_live)
        for (int l = 0; l < NL; ++l) s->layer_live[(size_t) l] = cfg.layer_live[l];
    s->fmt.resize((size_t) NL);
    for (int l = 0; l < NL; ++l) {
        NativeFmt& f = s->fmt[(size_t) l];
        std::string err;
        if (!basalt::kernels::cpu::native_fmt(cfg.gu_type[l], cfg.d_type[l], cfg.n_embd, cfg.n_ff, f, err, 0.f, -1)) {
            std::fprintf(stderr, "fnx: cpu share: off (layer %d: %s)\n", l, err.c_str());
            cpu_share_destroy(s);
            return nullptr;
        }
        if (f.down_off != cfg.gu_stride[l] || (size_t) f.d_row * (size_t) f.n_embd != cfg.d_stride[l]) {
            std::fprintf(stderr, "fnx: cpu share: off (layer %d: strides %zu + %zu do not match the format's %zu + %zu)\n", l,
                         cfg.gu_stride[l], cfg.d_stride[l], f.down_off, (size_t) f.d_row * (size_t) f.n_embd);
            cpu_share_destroy(s);
            return nullptr;
        }
    }
    s->act_stride = basalt::kernels::cpu::native_act_stride();
    s->nact.resize((size_t) MAXT * s->act_stride);
    s->jobs.resize((size_t) CS_MAXP);
    // the live host-copy table: entries are read per job (a swap moves buffers between experts); null entries are
    // experts in VRAM slots, which the plan never sends to the CPU
    {
        bool ok = false;
        host_view(cfg.host_gu, ok);
        if (!ok) {
            std::fprintf(stderr, "fnx: cpu share: off (the host-copy table is not page-locked host memory)\n");
            cpu_share_destroy(s);
            return nullptr;
        }
        host_view(cfg.host_dn, ok);
        if (!ok) {
            std::fprintf(stderr, "fnx: cpu share: off (the host-copy table is not page-locked host memory)\n");
            cpu_share_destroy(s);
            return nullptr;
        }
        s->gu_tab = cfg.host_gu;
        s->dn_tab = cfg.host_dn;
    }
    cudaSetDevice(cfg.device);
    void* hp = nullptr;
    const cudaError_t e = cudaHostAlloc(&hp, sizeof(CpuCtl), cudaHostAllocMapped);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fnx: cpu share: off (page-locked control block: %s)\n", cudaGetErrorString(e));
        cpu_share_destroy(s);
        return nullptr;
    }
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(hp);
        std::fprintf(stderr, "fnx: cpu share: off (the control block has no device pointer)\n");
        cpu_share_destroy(s);
        return nullptr;
    }
    std::memset(hp, 0, sizeof(CpuCtl));
    s->host = (CpuCtl*) hp;
    s->dev = (CpuCtl*) dp;
    int workers = cfg.workers;
    if (workers <= 0) {
        const std::vector<int> cores = basalt::kernels::cpu::physical_cores(true);
        workers = (int) cores.size();
    }
    if (workers < 1) workers = 1;
    s->workers = workers;
    try {
        s->pool = new ExpertPool(workers);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fnx: cpu share: off (the CPU pool: %s)\n", ex.what());
        cudaFreeHost(hp);
        cpu_share_destroy(s);
        return nullptr;
    }
    std::fprintf(stderr, "fnx: cpu share: %d workers, %d%% of a window's missed experts on the CPU (%zu bytes an activation, ctl %zu KiB)\n",
                 workers, s->cpu_pct, s->act_stride, sizeof(CpuCtl) >> 10);
    return s;
}

void cpu_share_destroy(CpuShare* s) {
    if (!s) return;
    delete s->pool;
    s->pool = nullptr;
    if (s->host) cudaFreeHost(s->host);
    s->host = nullptr;
    s->dev = nullptr;
    delete s;
}

CpuCtl* cpu_share_ctl(CpuShare* s) { return s ? s->dev : nullptr; }
int cpu_share_pct(CpuShare* s) { return s ? s->cpu_pct : 0; }

void cpu_share_begin(CpuShare* s) {
    if (!s) return;
    if (s->dbg_pending) {   // the previous window's merge waits are in the control block now
        for (int l = 0; l < NL; ++l) s->st_spin_cyc += *(volatile const unsigned*) &s->host->dbg_spin[l];
        s->dbg_pending = false;
    }
    if (++s->epoch == 0) s->epoch = 1;   // seq is zero-initialised: epoch never repeats its initial value
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile int*) &s->host->epoch = s->epoch;
}

void cpu_share_window(CpuShare* s, float gpu_ms, double wall_ms) {
    if (!s || !s->stats) return;
    s->st_gpu_ns += (long long) (gpu_ms * 1e6);
    s->st_wall_ns += (long long) (wall_ms * 1e6);
}

void cpu_share_service(CpuShare* s, int T) {
    if (!s) return;
    using namespace basalt::kernels::cpu;
    CpuCtl* ctl = s->host;
    const int epoch = s->epoch;
    const int P = T * TOPK;
    if (P > CS_MAXP) return;
    const auto svc0 = std::chrono::steady_clock::now();
    long long win_jobs = 0, win_cpu_ns = 0, win_spin_ns = 0;
    int gexp[CS_MAXP];
    int gcnt[CS_MAXP];
    int gpair[CS_MAXP][MAXT];
    int gtok[CS_MAXP][MAXT];
    for (int l = 0; l < NL; ++l) {
        if (!s->layer_live[(size_t) l]) continue;   // all its experts in VRAM slots: no plan, no CPU jobs
        const auto w0 = std::chrono::steady_clock::now();
        long long spins = 0;
        while (*(volatile const int*) &ctl->seq[l] != epoch) {
            basalt::platform::cpu_relax();
            if ((++spins & ((1ll << 27) - 1)) == 0)
                std::fprintf(stderr, "fnx: cpu share: waiting for layer %d's routing (epoch %d)\n", l, epoch);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto r0 = std::chrono::steady_clock::now();
        int ng = 0;
        for (int e = 0; e < P; ++e) {
            if (ctl->flag[l][e] != 2) continue;
            const int w = ctl->topi[l][e];
            const int t = e / TOPK;
            int g = 0;
            while (g < ng && gexp[g] != w) ++g;
            if (g == ng) {
                gexp[ng] = w;
                gcnt[ng] = 0;
                ++ng;
            }
            gpair[g][gcnt[g]] = e;
            gtok[g][gcnt[g]] = t;
            ++gcnt[g];
        }
        const auto r1 = std::chrono::steady_clock::now();
        auto r2 = r1;
        if (ng > 0) {
            const NativeFmt& f = s->fmt[(size_t) l];
            bool used[MAXT] = {};
            for (int g = 0; g < ng; ++g)
                for (int r = 0; r < gcnt[g]; ++r) used[gtok[g][r]] = true;
            const float* act = ctl->act[l & 1];
            for (int t = 0; t < T; ++t)
                if (used[t]) native_quant_act(f, act + (size_t) t * N, s->nact.data() + (size_t) t * s->act_stride);
            float* out = ctl->out[l & 1];
            // the pool's jobs hold at most kPoolNt tokens (basalt::kernels::cpu::MAXT, 8): a wider window's expert is
            // split into jobs of up to kPoolNt tokens
            int nj = 0;
            for (int g = 0; g < ng; ++g) {
                const size_t idx = (size_t) l * NEXP + (size_t) gexp[g];
                const uint8_t* bg = (const uint8_t*) s->gu_tab[idx];
                const uint8_t* bd = (const uint8_t*) s->dn_tab[idx];
                if (!bg || !bd) {   // not in RAM any more (the plan only sends experts with host copies here)
                    for (int r = 0; r < gcnt[g]; ++r) std::memset(out + (size_t) gpair[g][r] * N, 0, (size_t) N * sizeof(float));
                    continue;
                }
                for (int off = 0; off < gcnt[g]; off += kPoolNt) {
                    const int cnt = gcnt[g] - off < kPoolNt ? gcnt[g] - off : kPoolNt;
                    ExpertJobMulti& j = s->jobs[(size_t) nj++];
                    j = ExpertJobMulti{};
                    j.blob = bg;
                    j.down = bd;
                    j.nt = cnt;
                    for (int r = 0; r < cnt; ++r) {
                        j.nact[r] = s->nact.data() + (size_t) gtok[g][off + r] * s->act_stride;
                        j.out[r] = out + (size_t) gpair[g][off + r] * N;
                    }
                }
            }
            r2 = std::chrono::steady_clock::now();
            s->pool->run_split_multi_native(f, s->jobs.data(), nj, true);
            win_jobs += ng;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile int*) &ctl->done[l] = epoch;
        const auto r3 = std::chrono::steady_clock::now();
        if (s->stats) {
            s->st_poll_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(r0 - w0).count();
            s->st_prep_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(r2 - r0).count();
            s->st_pool_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(r3 - r2).count();
            ++s->st_layers;
        }
        win_spin_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(r0 - w0).count();
        win_cpu_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(r3 - r0).count();
    }
    s->dbg_pending = true;
    if (s->stats) {
        s->st_jobs += win_jobs;
        s->st_cpu_ns += win_cpu_ns;
        s->st_spin_ns += win_spin_ns;
        s->st_svc_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - svc0).count();
        if (++s->st_win % 16 == 0) {
            const double w = 16.0, nl = (double) (s->st_layers > 0 ? s->st_layers : 1);
            std::fprintf(stderr,
                         "fnx: cpu share: %lld windows (last 16): %.2f cpu experts/win, cpu %.2f ms/win, service %.2f ms/win (spin %.2f)\n"
                         "fnx: cpu share:   per layer: host poll %.1f us, prep %.1f us, pool %.1f us; gpu merge wait %.1f kcyc; "
                         "gpu %.2f ms/win, wall %.2f ms/win\n",
                         s->st_win, (double) s->st_jobs / w, (double) s->st_cpu_ns / 1e6 / w, (double) s->st_svc_ns / 1e6 / w,
                         (double) s->st_spin_ns / 1e6 / w, (double) s->st_poll_ns / 1e3 / nl, (double) s->st_prep_ns / 1e3 / nl,
                         (double) s->st_pool_ns / 1e3 / nl, (double) s->st_spin_cyc / 1e3 / nl, (double) s->st_gpu_ns / 1e6 / w,
                         (double) s->st_wall_ns / 1e6 / w);
            s->st_jobs = s->st_cpu_ns = s->st_svc_ns = s->st_spin_ns = 0;
            s->st_poll_ns = s->st_prep_ns = s->st_pool_ns = s->st_layers = s->st_spin_cyc = 0;
            s->st_gpu_ns = s->st_wall_ns = 0;
        }
    }
}

}  // namespace fnx
