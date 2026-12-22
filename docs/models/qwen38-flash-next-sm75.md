# Qwen3.8-Flash-Next on one Turing card (sm_75)

`bin/basalt-tp2` built with `-DBASALT_TP2_NCARD=1 -DBASALT_TP2_Q4LITE=0` runs **Qwen3.8-Flash-Next** on one NVIDIA
Turing card (`sm_75`, for example an RTX 2080 Ti 22 GB). It is the same opt-in TP2 executable as the
[Qwen4-35B-A3B two-card port](qwen4-35b-a3b-tp2.md), now for the Flash-Next geometry and one card. The Blackwell
`bin/basalt` engine and its `.basalt` packs are unchanged.

## Build

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON \
  -DBASALT_TP2_NCARD=1 -DBASALT_TP2_Q4LITE=0
cmake --build --preset release --target basalt-tp2
```

`BASALT_TP2_NCARD` (default `2`) and `BASALT_TP2_Q4LITE` (default `1`) select the card count and the model geometry;
`0` for `BASALT_TP2_Q4LITE` is Flash-Next (48 layers, 512 experts, top-10, FF 640, 24 query / 2 KV heads, head dim 256).
The build needs a CUDA toolkit that compiles `sm_75` kernels.

## Prerequisites

- One `sm_75` card with 22 GB of VRAM (the IQ3_S set holds 38.2 GiB of routed experts, the rest in host RAM).
- A native GGUF set for the model, either as one file or as the two shards of the GSQ-RCO `IQ3_S` pack; dense tensors
  are converted to Q8_0/F32 at load and the Q2_0 down experts are repacked to Q4_0, so no offline conversion is needed.
- A tokenizer pack built with `tools/tp2_meta_pack.py` (a tokenizer whose `<think>` is a control token), and optionally
  an MTP runtime directory (`--mtp`), for example Strata's `mtp/rt` or one built by `tools/convert/qwen4_mtp_lr288.py`.
- `FNX_MTP_EXPERTS=q2_0` when the MTP runtime holds the Strata `Q2_0` experts.

## Run

```sh
BASALT_TP2_BIN=bin/basalt-tp2 BASALT_TP2_NCARD=1 \
FNX_L39_ZERO_HEADS=0 FNX_EXPERT_RAM_GIB=30 FNX_MTP_EXPERTS=q2_0 \
FNX_PF_FAST_ROWS=256 FNX_EXPERT_PROFILE=/path/to/routes-fnext.bin \
python3 -m serve.server --engine-bin tools/tp2_engine.py \
  --config /path/to/flash-next-tp1.json --host 0.0.0.0 --port 8110
```

The config sets `native` to the GGUF file (or a directory of shards), `mtp` to the draft runtime, `max-context 8192`,
`spec 8`, `lookup 15` and `conversation-cache-mib 512`. For a 262,144-token context use `max-context 262144` with
`FNX_KV_STREAM=1` and `FNX_PF_STAGE_MIB=1300` (see the streaming section below).

## What the single-card build adds

- **Flash-Next geometry on `sm_75`:** the single-card split (`card_split.hpp` allows one card), `EC_POOLS` 8 for the
  IQ3_S set's seven `(gate|up, down)` quant-size pairs, `HCB_THREADS = N / 4` (640 for N=2560), the `ffs = 640` MoE
  down kernels (`k_moe_down_iq4_nl_640`, `k_moe_down_q4_0_640`), and the sm_75 prompt defaults for IQ files: f16
  accumulation, the tensor-core GDN scan and the int8 prompt attention are on by default for Flash-Next on `sm_75`
  (`FNX_PF_F16ACC=0`, `FNX_PFX_GDN_TC=0`, `FNX_PFX_ATTN_I8=0` turn each off).
- **Short-prompt fast path (`FNX_PF_FAST_ROWS=256`):** a plain-text prompt of at most 256 tokens runs through decode
  windows instead of the batched prompt path, moving only the experts it routes to. With a draft layer each window
  also feeds the draft layer's own K/V rows from the window's residual rows and the tokens after them, so the draft
  state matches a prompt read's. Short-prompt first tokens drop from 5.0-7.6 s to 0.8-1.2 s with MTP drafting on, and
  the output is identical to the prompt path.
- **sm_75 MoE kernels:** `k_moe_down_q4_0_8l` (8 lanes a row for 512-wide Q4_0 down experts), a shared-memory
  `k_moe_down_640_sm` for the 640-wide Q4_0/IQ4_NL down experts, and fast gate/up paths for IQ3_S, IQ3_XXS and IQ2_S
  (`Iq3W`/`Iq2W`: the codebook is staged in shared memory once per block, signs are applied with SWAR masks, and each
  weight block is decoded once for every token in the job). `k_q8s` uses streaming `__ldcs` loads for one-row-per-warp
  matrices of 1024 rows or more. The prompt MoE `HMMA` kernels skip token tiles past the row count.
- **CPU share (`FNX_CPU_SHARE`, default on for one card):** `cpu_share.cpp` computes the missed experts on the host
  from their page-locked copies while the decode window's graph runs, using the mainline CPU expert pool. The router
  marks a share of the misses CPU (`FNX_CPU_FRAC`, default 70%), publishes the layer's pairs in a page-locked control
  block (`cpu_ctl.hpp`), and the graph's `k_cpu_merge` waits for the host's rows and writes them into the partial sums.
  The CPU stack gains `native_down_rows_at` and `q4_0_gguf_rows_multi_avx2` for the repacked Q4_0 down experts.
  `FNX_CPU_STATS=1` prints per-window host and GPU timings.
- **Prefill staging by lending slots (`FNX_PF_STAGE_BORROW`, default on):** the two prefill stages live in the expert
  arena's coldest slots (or its last slots when not streaming) and are lent to the prompt pass, so decode keeps their
  VRAM the rest of the time. `pf_stage_bytes` sizes the stages from each layer's exact RAM-expert bytes and the
  borrowed slot count with a fixed-point iteration; `pf_stage_reborrow` recomputes both at every staged pass from the
  cache's current placement. `FNX_PF_STAGE_MIB` (1300 on a 22 GB card; the stages cap at the largest layer's RAM
  experts, 955 MiB each for this set) removes the remaining in-place layer reads. `FNX_PF_STAGE_DEBUG=1` prints the
  per-layer sizing.
- **KV streaming (`FNX_KV_STREAM=1`, default 0, one card, int8 K/V):** the K/V rows live in each lane's page-locked,
  mapped host memory (13 slots × K and V regions, 544 bytes per position for int8) and the pool pages hold only the
  pooled QSA keys (159,744 bytes a page). A long prompt copies the host prefix into a one-layer VRAM stage before each
  pass and mirrors the new rows back; decode keeps a 4-position block cache in VRAM (`FNX_KV_CACHE_BLOCKS`, default
  2048, 0 turns it off), resolved per window before attention. State save/restore includes the host K/V rows. The
  262,144-token context uses 1367 pool pages and a 262,464-position pool.
- **MTP planner calibration:** the adaptive chain length uses the geometry's cost model (round 19 ms, verify row
  4.5 ms, draft call 1.5 ms for Flash-Next on one card; the q4lite defaults are unchanged) and reads
  `FNX_DRAFT_ROUND_MS`, `FNX_DRAFT_ROW_MS`, `FNX_DRAFT_CALL_MS`.

## Benchmark

Measured on one RTX 2080 Ti 22 GB at its 250 W power limit, the GSQ-RCO `IQ3_S` set, greedy decoding, thinking off,
and expert placement from the route profile. Decode is the engine's reported throughput.

| Configuration | Metric | Before | After |
| --- | --- | ---: | ---: |
| 8K context, MTP `spec 8`, short prompts | Decode zh / en | 40.4 / 28.9 tok/s | **56.7 / 56.6 tok/s** |
| 8K context, MTP `spec 8`, short prompts | Decode zh / en (second run) | 40.5 / 29.0 tok/s | **53.0 / 57.9 tok/s** |
| 8K context, MTP `spec 8`, 40-67-token prompts | First token | 5.0-7.6 s | **0.8-1.2 s** |
| 8K context, 3,055-token prompt | Prefill | 487 tok/s (6.2 s) | **797 tok/s (3.8 s)** |
| 8K context, 6,175-token prompt | Prefill | 686 tok/s (9.0 s) | **1,435 tok/s (4.3 s)** |
| 8K context, 28,536-token prompt | Prefill | 706 tok/s (40.4 s) | **1,326 tok/s (21.5 s)** |
| 256K streaming, 254,636-token prompt | Prefill | 645 tok/s (396.1 s) | **1,316 tok/s (193.5 s)** |
| 256K streaming, after prefill | First decode rounds | 36.0 tok/s (60.2 ms/round) | 35.4 tok/s (61.3 ms/round) |
| 256K streaming, same prompt again | Decode | 43.8 tok/s (49.5 ms/round) | **47.8 tok/s (45.4 ms/round)** |

- The 8K decode steps are cumulative: CPU share and MTP planner 46.4 / 50.4 tok/s, then the basic-round kernels
  (`k_cpu_merge`, IQ2_S gate|up, `k_moe_down_640_sm`) 54.3-55.6 / 57.2-58.1 tok/s.
- Prefill numbers use `FNX_PF_STAGE_MIB=1300` and the short-prompt fast path; 3,055 and 6,175 tokens read in 3.6 s
  and 4.0 s passes (40,375 MiB of experts copied in, 0 MiB read in place), and the 40-67-token prompts go through
  decode windows at 0.78-1.15 s first token.
- Streaming prefill: 28,536 tokens read in 21.5 s (1,326 tok/s) and 254,636 tokens in 193.5 s (1,316 tok/s), with zero
  in-place layer reads (`FNX_PF_STAGE_MIB=1300`, slots 2351, stages borrow 1,026 slots). A 47,264-token needle prompt
  reads in 34.8 s (1,358 tok/s) and answers correctly.
- 256K streaming: cold decode after a full prefill is 61.3 ms a round (35.4 tok/s); the same prompt again reuses
  254,632 tokens (769 ms read) and decodes at 45.4 ms a round (47.8 tok/s). The gap is the lent slots returned empty
  plus cold block/expert cache state, and it decays over rounds.
- Quality gate: 10/10 (math 7006652, needle 3K/6K 7391, zh prose/explain, en code, JSON, instruction, logic,
  thinking comparison all correct); the 47K needle test hits 7391.
- Tested and not kept: block cache 4096 at 256K (67.3 ms cold / 48.5 ms warm, slots 2326, worse than 2048),
  `FNX_Q8S_R2MIN=2048` with `FNX_HC1=8` (no change), `FNX_PF_ROWS=4096 FNX_PF_PASS=4` (255K prefill unchanged, fewer
  slots), `FNX_PF_JOB=128` (slower IQ3_S), and an IQ dequantization rewrite with `half2` packing (mixed speed,
  changed numerics).

## Limits

- The streaming and CPU-share paths are single-card only; the two-card TP2 build keeps the Qwen4-35B-A3B defaults.
- `FNX_KV_STREAM` needs int8 K/V and one card; multi-lane windows and the prompt path clear the decode block cache.
- The tokenizer pack must mark `<think>` as a control token.
- This executable's kernels are the sm_75 set; the Blackwell engine and its models are untouched.
