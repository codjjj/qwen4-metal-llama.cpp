# Qwen4-35B-A3B on Apple Silicon (M1 Pro 32 GB): Lossless Metal & Speculative Serving Optimizations

This fork (`qwen4-opt-p5`) optimizes **100% lossless stock public GGUF** inference of `Qwen4-35B-A3B` (`AD-IQ2_XS`, 22.56 GiB on disk, `Q6_K` dense + `Q5_K` HyperConn + `IQ2_XS`/`IQ2_S`/`IQ3_XXS` 256-expert top-8 MoE) on **Apple M1 Pro (32 GB unified memory, `MTLGPUFamilyApple7`, 16 GPU cores, 200 GB/s)** with:

- **Zero disk modification & 100% lossless weights** (stock public GGUF, `llama-perplexity` within baseline self-variance, 26.7K 3-Needle NIAH 3/3 PASS)
- **`~14.0–14.6 GiB` peak RSS and `0 MB` swap growth** (safe alongside desktop apps on a 32 GB Mac via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` + `GGML_METAL_NO_RESIDENCY=1`)
- **Zero Xcode requirement** (builds with macOS CommandLineTools only via runtime Metal shader compilation)
- **Drop-in `llama-server`** with thinking/reasoning, tool calling, prompt/GDN caching, and **8 concurrent streams (`-np 8`)**

---

## 1. Benchmark Results on Apple M1 Pro 32 GB (`516785f`)

All benchmarks below were measured on the same Apple M1 Pro 32 GB (`macOS 26.6.2`, Metal 4, quiet host `load 4.4–7.7`, `free_pct 78–84%`, **`0 MB` swap growth** verified per run) using stock `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf` + `dflash2-Qwen4-35B-A3B-cf-Q4_K.gguf` (`-fa on -ctk q4_0 -ctv q4_0 -c 32768`).

### 1.1 External SOTA Comparison (M1 Pro 32 GB, Stock 35B-A3B)

| Engine / Build | Model Format | Peak RAM / Swap (32 GB Mac) | Plain `tg32` | Code (W1 / Cached W2) | Thinking (W3) | Prose (W4) | Agentic Refactor (W5) | 26.7K NIAH (3-Needle) | `-np 8` Aggregate | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Upstream `llama.cpp` (pre-opt baseline) | Stock GGUF `AD-IQ2_XS` | ~14 GiB / 0 MB | ~21.6 t/s | ~21.6 t/s | ~21.6 t/s | ~21.6 t/s | ~21.6 t/s | 3/3 | — | No DFlash-2, no Apple7 Qwen4/IQ2/HC/GDN kernels |
| `mometal` (MIT, audited commit) | MLX 4-bit only (no GGUF) | ~18.2 GiB wired (est.) | **Crashes on M1 Pro** | — | — | — | — | — | 1 stream only | `HyperConn::init` hard-wires 512-thread TG on Apple7 (`qwen4_hc.mm:123-126`); no 2/3-bit MoE |
| `Splash-M1 1.8.0-m1` (Apache-2.0, prebuilt) | Repacked GGUF (`AD-IQ2_XS`) | 15.78 GiB arena floor; **+1.4 GB swap** under `--max-memory 17G` | N/A (spec-only) | **6.9 t/s** (`17G` cap, 6% experts in RAM); `32–35 t/s` README @ `~27 GB` | — | — | — | — | 1 stream | Private Metal arena consumes 15.78 GiB before experts; OOM/swap-aborted uncapped on busy 32 GB Mac |
| Our Phase-4 (`fbc829b`, paired quiet) | Stock GGUF `AD-IQ2_XS` + `cf-Q4_K` | 14.0 GiB / 0 MB | 34.2 t/s | 51.9 / 55.6 t/s | 34.0 t/s | 35.5 t/s | 131.5 t/s | 3/3 | — | `AVG4 = 44.2`, `AVG5 = 61.7 t/s` |
| **Our Phase-5 (`516785f`, default `repack=0`)** | **Stock GGUF `AD-IQ2_XS` + `cf-Q4_K`** | **14.5 GiB / 0 MB** | **38.3 t/s** *(39.1 peak)* | **56.8 / 65.8 t/s** | **48.3 t/s** | **39.4 t/s** *(42.6 Dyn)* | **134.4 t/s** *(142.3 Dyn)* | **3/3 PASS** (`306.2 pp / 49.6 tg`) | **84.5 t/s** *(94.2 peak)* | **`AVG4 = 52.6 t/s` (+19.0% vs P4, 2.44× vs upstream), `AVG5 = 68.9 t/s` (3.19× vs upstream)** |

*Attribution: built on [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) together with upstream community PRs for Qwen4 layer capture (`#33695`), shared draft/target compute buffers (`#34202`, Aman Gupta), coalesced Metal async readback blits (`#34279`, Farrukh Hijaz), and Q1_0 2-stage output shortlist (`#34304`, Michael Haar). Dynamic-FM `iq_grp` tiling was inspired by `Splash-M1`'s `moe_mma_live_rows` concept (Apache-2.0), and the opt-in verify-width planner was inspired by `mometal`'s `DynHorizon` concept (MIT).*

### 1.2 Paired ABBA `llama-bench` (`516785f` vs Phase-4 `fbc829b`, Stock `AD-IQ2_XS`, 0 MB Swap)

| Test | Phase-4 `fbc829b` | Phase-5 Default (`repack=0`, 0 B RAM) | Gain (`repack=0`) | Phase-5 Opt-In (`LLAMA_REPACK_HC_Q5K=1`, +110 MiB) | Gain (`repack=1`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tg32` | 34.22 t/s (29.2 ms) | **38.30 t/s** (26.1 ms) | **+11.91%** | 37.38 t/s (26.7 ms) | +9.24% |
| `pp1` | 33.08 t/s (30.2 ms) | **38.13 t/s** (26.2 ms) | **+15.29%** | 35.15 t/s (28.5 ms) | +6.25% |
| `pp2` | 45.80 t/s (43.7 ms) | **52.86 t/s** (37.8 ms) | **+15.41%** | 49.99 t/s (40.0 ms) | +9.16% |
| `pp3` | 58.42 t/s (51.3 ms) | **70.15 t/s** (42.8 ms) | **+20.06%** | 67.05 t/s (44.7 ms) | +14.76% |
| `pp4` | 67.36 t/s (59.4 ms) | **81.21 t/s** (49.3 ms) | **+20.56%** | 75.20 t/s (53.2 ms) | +11.63% |
| `pp5` | 75.75 t/s (66.0 ms) | **95.87 t/s** (52.2 ms) | **+26.56%** | 94.71 t/s (52.8 ms) | +25.04% |
| `pp6` | 94.36 t/s (63.6 ms) | **111.44 t/s** (53.8 ms) | **+18.09%** | 109.67 t/s (54.7 ms) | +16.22% |
| `pp7` | 104.93 t/s (66.7 ms) | **124.12 t/s** (56.4 ms) | **+18.28%** | **127.15 t/s** (55.1 ms) | **+21.17%** |
| `pp8` | 115.28 t/s (69.4 ms) | 126.79 t/s (63.1 ms) | +9.99% | **135.52 t/s** (59.0 ms) | **+17.56%** |
| `pp16` | 140.29 t/s (114.0 ms) | **156.47 t/s** (102.3 ms) | **+11.53%** | 147.22 t/s (108.7 ms) | +4.94% |
| `pp17` | 112.99 t/s (150.5 ms) | 122.71 t/s (138.5 ms) | +8.60% | **141.82 t/s** (119.9 ms) | **+25.52%** |
| `pp32` | 183.29 t/s (174.6 ms) | 187.10 t/s (171.0 ms) | +2.08% | **225.17 t/s** (142.1 ms) | **+22.85%** |
| `pp33` | 151.07 t/s (218.4 ms) | 163.24 t/s (202.2 ms) | +8.06% | **175.13 t/s** (188.4 ms) | **+15.93%** |
| `pp64` | 246.03 t/s (260.1 ms) | 244.84 t/s (261.4 ms) | -0.48% | **272.11 t/s** (235.2 ms) | **+10.60%** |
| `pp512` | 335.92 t/s (1524 ms) | **355.94 t/s** (1438 ms) | **+5.96%** | 352.83 t/s (1451 ms) | +5.03% |

*(Combined single-CB GPU decode `unsplit_cb_gpu`: `min = 24.70 ms`, `last = 26.71 ms` — `MUL_MAT_ID` all 40 MoE layers `5.48 ms`, `MUL_MAT` all 435 dense passes `17.48 ms`, `GATED_DELTA_NET` 30 layers `1.67 ms`.)*

---

## 2. Key Technical Optimizations

1. **Track A — Metal Step Overhead & Per-Width Reusable Graph Cache (`ggml-metal-context.m`, `llama-context.cpp`)**:
   - **Geometric 3-CB chunking `[256, 1024, rest]`** (1 CB for `<=512` nodes) cuts inter-CB GPU bubbles **10.8×** (`0.715 → 0.066 ms`), paired with a proactive quantized-`MUL_MAT`/`MUL_MAT_ID` `>=128`-token heavy-prefill fallback to 256-node chunks + reactive `>250 ms` hysteresis guard to stay safely below macOS's 2s Metal GPU watchdog on sustained 26.7K prefill.
   - **Adaptive IMP-cached spin-poll completion sync** (`__builtin_arm_yield()`): automatically spins ONLY on short waits (`<=25 ms`, e.g., 6–7 ms DFlash-2 draft rounds) and blocks directly on `>25 ms` target decode steps so no CPU core is wasted.
   - **Bounded 10-slot shared-buffer per-width graph + scheduler cache (`LLAMA_GRAPH_CACHE_SIZE=10`, `<44 MiB` host, 0 extra GPU bytes)**: eliminates `~4.8 ms` graph rebuilds whenever speculative verify width changes (`graph reallocs 21/0 → 0/0`, DFlash-2 `0% → 83%` reuse, **6/6 bit-exact SHA parity** vs `=1` across W1–W5 + 26.7K NIAH).

2. **Track B1 — Apple7 Dense `Q6_K`/`Q5_K`/`Q4_K`, HyperConn & 4-Row `vec4` Gated Delta Net (`mul_mv.metal`, `mul_mv_mma.metal`, `gated_delta_net.metal`, `misc.metal`)**:
   - **4-row `vec4` `GATED_DELTA_NET`** (`NROW=4`, `th_max=1024`, single `k`/`q` load + overlapped `simd_sum`): **-43% at `M=1`**, **-65% (`2.84×`) at `M=4`**.
   - **Apple7 `0x3C00` FP16 decode (`1 + q/64`)** for `Q4_K`/`Q5_K` MMA, `nibble6_operand` (`0x3C00 - 1.5h`) + 64-bit `packed_ushort4` scales for `Q6_K`, small-N split-K (`_sk`) for `Q4_K`/`Q5_K`/`Q6_K` and `MUL_MAT_SWIGLU` (**-61% `Q6_K` SwiGLU `M=1`**, **-49% `M=4`**), half-block `Q6_K` MMA (`-25%..-33%`), cooperative-SiLU `HC_UP_PRE` (`-40%`), and 1-barrier `HC_POST_NORM` + 1-barrier `mul_mv` reduction.
   - **Opt-in lossless `LLAMA_REPACK_HC_Q5K=1`** (`tile4_q5_K` 704B SoA permutation for `hc_*_down_inject`, +110 MiB Metal RAM, fail-closed guarded): wins `+10.6%..+25.5%` on `pp17..pp64`, left default-off because native `repack=0` wins at speculative verify widths `M=1..8` with 0 extra RAM.

3. **Track B2 — Apple7 `IQ2_XS`/`IQ2_S`/`IQ3_XXS` MoE Kernels & Verify-Width Cliff Elimination (`mul_mv.metal`, `mul_mm.metal`, `ggml-metal-common.cpp`, `ggml-metal-device.cpp`, `-188` net LOC)**:
   - Pre-expanded `half4` threadgroup SRAM LUTs (`8/16/2 KB`) + 3-ALU `popcount` sign parity (eliminating Apple7 constant-pool thrash) + `y16`/`y32` occupancy split (`th_max 576→768`): cuts warm `M=1` `MUL_MAT_ID` **`8.16 → 5.28 ms` (`1.55×`, `IQ2_S` down `2.30×`)**.
   - Lowered grouped `iq_grp` threshold (`ne21 >= 6 → >= 3`) + dynamic hybrid `NTILE ∈ {8, 16, 32}` / `FM_MAX ∈ {1, 2, 4}` + unconditional `IQ2_S` `half4` LUT + `R_OUTER=2`: eliminates all MoE cliffs at `M=3..5`, `8→9`, `16→17`, and `32→33` (`pp5 +26.6%`, real-text MoE trace replay `-17%..-43%`).

4. **Track D — Speculative Verify Fast-Paths & Opt-In `DynHorizon` Planner (`common/speculative.cpp`, `common/sampling.cpp`, `tools/server/server-context.cpp`)**:
   - Eliminated redundant target sampler cloning on non-checkpoint verify steps and added a **bit-exact direct-logits greedy argmax fast-path** in `common_sampler_sample_and_accept_n` (avoids copying 248K×12 B = 3 MB per verified token).
   - Opt-in **`LLAMA_DFLASH2_DYN_HORIZON=1`**: load-invariant online Bayes-optimal verify width planner + cliff-aware suffix burst capping (`65→64`, boosting W5 refactor to `140–142 tok/s` and W4 prose to `42.6 tok/s`). Completely inert when unset.

---

## 3. Verification & Honest Negative Results

- **Correctness**:
  - `test-backend-ops -b MTL0 -o MUL_MAT,MUL_MAT_ID,GATED_DELTA_NET,DSV4_HC_PRE,DSV4_HC_POST,RMS_NORM`: **4,623 / 4,623 PASS**.
  - Exhaustive Metal-vs-FP64-CPU verifiers: **156/156 PASS** on `IQ2`/`IQ3` including deterministic skewed `FM=3,4` and cut boundaries `{11,12,36,37}` (`rel_l2 = 9e-8..4e-7`); **253/253 PASS** on dense/HC/GDN (`rel_l2 = 6e-8..1.3e-6`).
  - `llama-perplexity --kl-divergence` (4 chunks × 512 tok): Track A = `0.000000` KLD; Track B2 = `0.000000` KLD; Track B1 = `0.0415` KLD (smaller than unmodified Phase-4's own `-ub 256` vs `-ub 512` self-KLD `0.0522` from 2-bit MoE router 1-ULP sensitivity), with identical/slightly lower PPL (`4.536` vs `4.571`).
  - Graph cache parity (`LLAMA_GRAPH_CACHE_SIZE=10` vs `=1`): **6/6 bit-exact SHA match** across W1–W5 and 26.7K 3-Needle NIAH (**3/3 PASS**).
  - Deployed tool-call suite (`--jinja`, 4-tool schema covering single call, tool selection, typed array/enum, parallel 2-tool call, and 2 negative no-tool controls): **8/8 PASS (100%)**, steady-state median wall `1,487 ms`, mean decode `53.9 tok/s`.
  - Flash Attention over quantized K/V rows (`q4_0`): confirmed active on Metal (`quantized fa_rows` landed in Phase 4) with zero disabled warnings on both `-np 1` and `-np 8` server loads.
  - Concurrency profiles: single-user serving runs `-np 1 -c 32768 --cache-ram 1024 --spec-type ngram-simple,draft-dflash2 --spec-draft-n-max 7`; concurrent 8-stream serving runs `-np 8 -c 32768 --cache-ram 0 --spec-type draft-dflash2 --spec-draft-n-max 3` (both are benchmarked in `scripts/bench-qwen4-apple-silicon.sh`). For local desktop daemons, pass `--host 127.0.0.1 --cors-origins localhost --api-key-file <path>` to prevent cross-origin browser requests.
- **Documented Negative Results (intentionally NOT shipped)**:
  - **Lossless 3-bit bit-plane transcode of hot 25% `IQ2_XS` experts**: despite real decode routing skew passing `71.33%` (73.48% on `IQ2_XS` layers), expanding 74 B → 108 B/block (`+45.9%` DRAM traffic) ran at `0.65×` vs our final `y16` `half4` LUT kernel — skipped to save `0.8 GB` RAM and keep decode faster.
  - **Zero-shmem `constant` LUTs on Apple7**: regressed due to Apple7's 8 KB L1D cache thrashing under 32-lane divergent gathers; threadgroup SRAM `half4` LUTs won decisively.
  - **Repacking dense `Q6_K → Q4_K` (`S1Q4K`)**: shifted target hidden states and cut stock DFlash-2 code acceptance length from `3.81 → 1.90` (`53.1 → 30.7 tok/s`), proving 100% lossless stock GGUF beats lossy dense repacks end-to-end.
  - **Parallel GCD `madvise` PLE prefetch**: regressed steady-state verify (`2.19 → 3.99 ms`) due to XNU `vm_map_lock` contention; warm sorted `llama_prefetch_rows` is already `0.15 ms`.

---

## 4. Reproduce

```bash
# Build (no Xcode required; CommandLineTools only)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build --target llama-server llama-bench llama-perplexity test-backend-ops -j4

# Run full reproducible benchmark + 26.7K NIAH + memory safety check
./scripts/bench-qwen4-apple-silicon.sh \
  /path/to/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  /path/to/dflash2-Qwen4-35B-A3B-cf-Q4_K.gguf
```

### Runtime Environment Knobs

| Env Var | Default | Description |
| --- | --- | --- |
| `GGML_METAL_NO_RESIDENCY=1` | `0` | Prevents Metal residency sets from wiring 14+ GiB on 32 GB Macs (essential for 0 MB swap) |
| `LLAMA_GRAPH_CACHE_SIZE` | `10` | Per-width reusable graph cache slots (`1` disables) |
| `GGML_METAL_N_NODES_CHUNK` | adaptive `3-CB` | Override command-buffer chunk size (`256` restores legacy chunking) |
| `GGML_METAL_POWER_SAVE_WAIT` | `0` | Set `1` to disable adaptive short-wait spin-poll |
| `LLAMA_REPACK_HC_Q5K` | `0` | Set `1` (+110 MiB Metal RAM) to repack `hc_*_down_inject` for `+10–25%` `pp17..pp64` |
| `LLAMA_DFLASH2_DYN_HORIZON` | `0` | Set `1` to enable online Bayes-optimal verify width planner + `65→64` burst capping |
| `LLAMA_SPEC_PROF` | `0` | Set `1`/`2` for per-width speculative step timing profiler |
