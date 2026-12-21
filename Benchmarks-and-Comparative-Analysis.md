# Comparative Benchmarks: WayraLLM Performance Dashboard

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Executive Performance Scorecard

On entry-level consumer hardware (**AMD Radeon RX 6400 4 GB VRAM + Ryzen 5 3600 + 31 GB DDR4**), WayraLLM eliminates the traditional trade-off between model capacity and decode speed:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               KEY PERFORMANCE BREAKTHROUGHS                            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  • 57.5× Faster than Upstream AirLLM on MoE       (OLMoE: 1.2 ──> 69.0 tok/s)          │
│  • 9.1× Faster than llama.cpp on Code Edits       (Muse 30B: 1.86 ──> 16.99 tok/s)     │
│  • 81% Host RAM Reduction for 42B MoE Models      (PhiMoE: 26.0 GiB ──> 4.8 GiB)       │
│  • Fits MTP Speculative Drafter on 4 GB VRAM      (Qwen4: 34.5 tok/s vs llama.cpp OOM) │
│  • Sub-550 MB VRAM Footprint for 42B Parameters   (PhiMoE: 502 MiB VRAM peak)          │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

All throughput measurements reflect **steady-state cached decode tokens per second** (excluding process startup and prompt prefill), verified across paired, fresh-process AB/BA runs under identical stopping conditions.

---

## 2. Workload-Specific Benchmark Tables

Rather than forcing disparate model architectures into an unwieldy master table, WayraLLM benchmarks are split into focused, workload-specific matrices:

### Benchmark 1: OLMoE-1B-7B — Fine-Grained Active Slot Acceleration
*16 layers, 64 experts, top-8 routing (1B active / 7B total parameters). Compares active VRAM slot caching vs. sequential disk re-reading.*

| Engine | Configuration | Decode Speed | Peak VRAM | Host RAM | Win vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AirLLM (Upstream)** | Hook layer-streaming | **1.2 tok/s** | 2,100 MiB | 14.5 GiB | Baseline (Re-reads disk every token) |
| **llama.cpp** | `-ngl 13` (13 GPU / 3 CPU) | **73.0 tok/s** | 3,980 MiB | 4.2 GiB | 60.8× faster (<100 MiB VRAM free) |
| **WayraLLM** | Python Slot Runtime | **17.2 tok/s** | 2,840 MiB | 4.2 GiB | 14.3× faster (Dynamic host bank) |
| **WayraLLM** | `WayraOlmoePipeline` (Fused C++) | **69.0 tok/s** | **3,520 MiB** | 4.2 GiB | **57.5× faster** (94.5% llama.cpp speed, **460 MiB less VRAM**) |

👉 *[Read the Full OLMoE Technical Deep Dive](Benchmarks-OLMoE-1B-7B)*

---

### Benchmark 2: Muse Glimmer 1.5 30B — Breaking the DDR4 Bandwidth Ceiling
*Dense 30B (52 layers, hybrid SWA-2048/NoPE attention). Hardware streaming ceiling on Ryzen 3600 DDR4 is ~2.56 passes/s.*

| Engine | Execution Mode | Decode Speed | Peak VRAM | Host RAM | Win vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AirLLM (Upstream)** | Standard PyTorch | *Unsupported* | — | — | No native GGUF or SWA ring cache |
| **llama.cpp** | `-ngl 8` (Raw Single-Token Decode) | **1.86 tok/s** | 3,108 MiB | 24.5 GiB | Raw unbatched baseline |
| **WayraLLM** | Native C++ (Raw Single-Token Decode) | **1.85 tok/s** | **2,799 MiB** | 24.5 GiB | Bit-exact parity; **309 MiB less VRAM** |
| **WayraLLM** | Native + DFlash-2 Fixed Draft (`n=3`) | **6.53 tok/s** | 3,830 MiB | 24.5 GiB | **3.5× faster** than llama.cpp |
| **WayraLLM** | **Native + DFlash-2 Adaptive Draft (`n=15`)** | **16.99 tok/s** | **3,830 MiB** | 24.5 GiB | **9.1× faster** than llama.cpp on code edits |
| **WayraLLM** | Verbatim Copy-Span Burst Verification | **35–55 tok/s** | **3,830 MiB** | 24.5 GiB | Up to **29× faster** on copied code spans (<=64 tok) |

👉 *[Read the Full Muse Glimmer Technical Deep Dive](Benchmarks-Muse-Glimmer-30B)*

---

### Benchmark 3: Phi-3.5-MoE-42B — Consumer PC Memory Wall (16 GB RAM)
*32 layers, 16 experts, top-2 routing (6.6B active / 42B total parameters). Tests consumer PC survival under modest RAM budgets.*

| Engine | Configuration | Decode Speed | Peak VRAM | Host RAM | 16 GB PC Survival Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **AirLLM (Upstream)** | Default Layer Streaming | **0.2 tok/s** | 1,850 MiB | 24.0 GiB | Capped by 4.88 s/token `clean_memory()` heap scan |
| **llama.cpp** | Q4_K_M GGUF | **1.8 tok/s** | 3,500 MiB | 26.0 GiB | **CRASHES (Host OOM / Kernel Swap Storm)** |
| **WayraLLM** | `FastNF4Linear` (DMA-Streamed) | **1.84 tok/s** | **502 MiB** | **4.8 GiB** | **RUNS STABLY** (Fits easily on 8–16 GB PCs) |
| **WayraLLM** | `FastNF4Linear` (In-VRAM Compute) | **7.49 tok/s** | **502 MiB** | **4.8 GiB** | **4.1× faster** than llama.cpp; 502 MB VRAM |

👉 *[Read the Full Phi-3.5-MoE Technical Deep Dive](Benchmarks-Phi-3.5-MoE-42B)*

---

### Benchmark 4: Qwen4-35B-A3B — Speculative MTP Drafter on 4 GB VRAM
*41 layers, 256 experts, top-8 routing (~3B active parameters), hybrid DeltaNet SSM + MoE. Evaluates speculative MTP headroom on entry-level GPUs.*

| Engine | Speculative MTP Setup | Decode Speed | Peak VRAM | Free VRAM | Multi-Token Status on 4 GB GPU |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **AirLLM (Upstream)** | Standard Streaming (No MTP) | **0.3 tok/s** | 2,200 MiB | — | Unquantized expert loads; no drafter |
| **llama.cpp** | Trunk with `-cmoe` (No MTP) | **21.0 tok/s** | 3,595 MiB | 485 MiB | Stable baseline without drafter |
| **llama.cpp** | Trunk + MTP Draft Model | *Crashed* | >4,080 MiB | 0 MiB | **CRASHES (Device CUDA/ROCm OOM)** |
| **WayraLLM** | `WayraQwen4SlotEngine` (No MTP) | **21.0 tok/s** | 3,210 MiB | 870 MiB | Compact slots (6.44 MB/layer) |
| **WayraLLM** | **`WayraQwen4SlotEngine` + MTP Drafter** | **34.5 tok/s** | **3,514 MiB** | **565 MiB** | **RUNS STABLY** (**1.64× faster than llama.cpp**) |

👉 *[Read the Full Qwen4 Technical Deep Dive](Benchmarks-Qwen4-35B-A3B)*

---

## 3. Comparative Architecture Teardown: Why the Gaps Exist

### 3.1 WayraLLM vs. Upstream AirLLM
Upstream AirLLM proved that 70B models could run in 4 GB VRAM, but its default enforcement of `clean_memory_per_layer=True` (`gc.collect()` + `malloc_trim` + `empty_cache`) incurred a blocking 152.6 ms stall after every layer. On Phi-3.5-MoE, this wasted **4.88 seconds per token**. WayraLLM eliminates this dead time through caching allocator recycling and active slot staging, boosting OLMoE decode from 1.2 to **69.0 tok/s** (**57.5× faster**).

### 3.2 WayraLLM vs. llama.cpp
* **When llama.cpp Wins:** On small MoE models that fit predominantly in VRAM (like OLMoE with 13 resident GPU layers), llama.cpp's mature compute graphs edge out WayraLLM by ~5% (73.0 vs. 69.0 tok/s).
* **Where WayraLLM Wins Definitively:**
  1. **Working Memory Margins:** On Qwen4-35B, attaching an MTP drafter pushes llama.cpp over the 4 GB VRAM boundary into device OOM crashes. WayraLLM's 6.44 MB/layer slot compacting leaves **565 MiB free**, unlocking **34.5 tok/s**.
  2. **Host RAM Feasibility:** On Phi-3.5-MoE, llama.cpp demands ~26 GiB contiguous host RAM, crashing 16 GB consumer systems. WayraLLM compresses the host bank to **4.8 GiB**, enabling smooth execution.
  3. **Speculative Diffusion:** On Muse Glimmer 30B, raw single-token decode is bound by DDR4 bandwidth (1.86 tok/s). WayraLLM's DFlash-2 adaptive drafter and verbatim copy spans reach **16.99 tok/s** on code edits (**9.1× faster than llama.cpp**).

### 3.3 WayraLLM vs. ocak
ocak (`crates/ocak-engine` at commit `68f84bd`) reaches 75–84 tok/s on an RX 6700 XT (12 GB VRAM) using hand-written Vulkan GLSL compute shaders. However:
1. **Architecture Whitelists:** ocak enforces a strict native architecture filter (`crates/ocak-engine/src/config.rs:is_native_arch`). Neither `muse-glimmer` nor `olmoe` is supported natively, falling back to a managed `llama-server` process.
2. **Speculative Link Saturation:** ocak tested overlapping expert prefetching with attention by running the router on pre-attention residuals. On Qwen4, this architectural shortcut produced a **14% decode slowdown** due to routing mispredictions and bus contention. WayraLLM strictly enforces demand-driven, asynchronous DMA transfers on dedicated streams, delivering verified C++/ROCm speed on 4 GB hardware.

---

## 4. Deep-Dive Sub-Pages

For complete profiling traces, kernel disassembly audits, and quantization sensitivity sweeps:
* **[OLMoE-1B-7B Benchmark Deep Dive](Benchmarks-OLMoE-1B-7B)** — Slot cache runtime, fused C++ pipeline, and NF4 block size sweeps.
* **[Muse Glimmer 1.5 30B Benchmark Deep Dive](Benchmarks-Muse-Glimmer-30B)** — DDR4 bandwidth ceilings, zero-spill 8×8 AVX2 kernels, and DFlash-2 multi-token yield.
* **[Phi-3.5-MoE-42B Benchmark Deep Dive](Benchmarks-Phi-3.5-MoE-42B)** — 16 GB PC memory feasibility, host bank compression, and DMA vs. compute trade-offs.
* **[Qwen4-35B-A3B Benchmark Deep Dive](Benchmarks-Qwen4-35B-A3B)** — Active expert slot compaction, in-VRAM MTP drafting, and local OpenAI server benchmarks.
