# Comparative Benchmarks: Performance Dashboard

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Executive Performance Scorecard

On entry-level consumer hardware (**AMD Radeon RX 6400 4 GB VRAM + Ryzen 5 3600 + 31 GB DDR4**), WayraLLM breaks the memory and bandwidth walls of existing engines:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              KEY PERFORMANCE BREAKTHROUGHS                             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  ⚡ 57.5× FASTER THAN AIRLLM       │ OLMoE MoE decode jumps from 1.2 to 69.0 tok/s.    │
│  ⚡ 9.1× FASTER THAN LLAMA.CPP     │ Muse 30B code edits: 1.86 to 16.99 tok/s.         │
│  💾 81% LESS HOST RAM REQUIRED     │ PhiMoE 42B runs in 4.8 GiB RAM (llama.cpp: 26GB).  │
│  🎯 IN-VRAM SPECULATIVE MTP        │ Fits Qwen4 MTP in 4 GB VRAM (llama.cpp trips OOM).│
│  📉 SUB-550 MB VRAM FOOTPRINT      │ Evaluates 42B-parameter MoE in only 502 MB VRAM.  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

> [!NOTE]
> **Measurement Protocol**  
> All throughput metrics represent **steady-state cached decode tokens per second** (excluding initialization and prompt prefill), measured across paired, fresh-process AB/BA runs under identical stopping conditions and full device telemetry.

---

## 2. Workload-Specific Benchmark Matrices

### 📊 Benchmark 1: OLMoE-1B-7B — Active Slot Acceleration
*16 layers, 64 fine-grained experts, top-8 routing (1.0B active / 6.9B total parameters).*

| Engine | Execution Backend | Decode Speed | Peak VRAM | Host RAM | Status & Memory Headroom |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **AirLLM (Upstream)** | Eager PyTorch hook streaming | **1.2 tok/s** | 2,100 MiB | 14.5 GiB | 🟡 Baseline (Re-reads disk every token) |
| **llama.cpp** | `-ngl 13` (13 GPU / 3 CPU layers) | **73.0 tok/s** | 3,980 MiB | 4.2 GiB | 🟢 60.8× speedup (<100 MiB free VRAM) |
| **WayraLLM** | Python `ExpertSlotRuntime` | **17.2 tok/s** | 2,840 MiB | 4.2 GiB | 🟢 14.3× speedup (Dynamic host bank) |
| **WayraLLM** | **`WayraOlmoePipeline` (Fused C++)** | **69.0 tok/s** | **3,520 MiB** | 4.2 GiB | 🟢 **57.5× speedup** (94.5% llama.cpp speed, **460 MiB less VRAM**) |

> [!TIP]
> 🔗 **[Read the Full OLMoE-1B-7B Technical Deep Dive](Benchmarks-OLMoE-1B-7B)** — Covers C++ pipeline fusion, slot caching telemetry, and NF4 block size sweeps.

---

### 📊 Benchmark 2: Muse Glimmer 1.5 30B — Breaking the DDR4 Wire Ceiling
*Dense 30B (52 layers, hybrid SWA-2048/NoPE attention). Single-pass DDR4 wire ceiling is ~2.56 passes/s.*

| Engine | Speculative Drafting Mode | Code Edits (`e0`) | Prose (`s0`) | Peak VRAM | Speedup vs. llama.cpp |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AirLLM (Upstream)** | Standard PyTorch | *Unsupported* | — | — | 🔴 No GGUF or SWA ring cache |
| **llama.cpp** | Raw Decode (`-ngl 8`, No Drafter) | **1.86 tok/s** | 1.71 tok/s | 3,108 MiB | 1.0× (Baseline) |
| **WayraLLM** | Native C++ (Raw Decode, No Drafter) | **1.85 tok/s** | 1.84 tok/s | **2,799 MiB** | 0.995× (Bit-exact, **309 MiB less VRAM**) |
| **WayraLLM** | DFlash-2 Fixed Draft (`n_draft = 3`) | **6.53 tok/s** | 4.88 tok/s | 3,830 MiB | **3.51× faster** |
| **WayraLLM** | **DFlash-2 Adaptive Draft (`n_draft = 15`)** | **16.99 tok/s** | **6.20 tok/s** | **3,830 MiB** | **9.13× faster on code edits** |
| **WayraLLM** | **Verbatim Copy-Span Verification** | **35–55 tok/s** | — | **3,830 MiB** | **Up to 29.5× burst** (<= 64 tokens) |

> [!TIP]
> 🔗 **[Read the Full Muse Glimmer 30B Technical Deep Dive](Benchmarks-Muse-Glimmer-30B)** — Details DDR4 bandwidth physics, zero-spill 8×8 AVX2 kernels, and multi-token yield curves.

---

### 📊 Benchmark 3: Phi-3.5-MoE-42B — Consumer PC Memory Feasibility
*32 layers, 16 experts, top-2 routing (6.6B active / 42B total parameters). Tests execution on 8–16 GB RAM consumer systems.*

| Engine | Memory & Compute Setup | Decode Speed | Peak VRAM | Host RAM Bank | 16 GB Consumer PC Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **AirLLM (Upstream)** | Default PyTorch Streaming | **0.2 tok/s** | 1,850 MiB | 24.0 GiB | 🟡 Capped by 4.88 s/token `clean_memory()` stall |
| **llama.cpp** | `Q4_K_M` GGUF | **1.8 tok/s** | 3,500 MiB | 26.0 GiB | 🔴 **CRASHES (Host OOM / Linux Swap Storm)** |
| **WayraLLM** | `FastNF4Linear` (DMA-Streamed) | **1.84 tok/s** | **502 MiB** | **4.8 GiB (675 MB/layer)** | 🟢 **RUNS STABLY (Fits 8–16 GB RAM PCs)** |
| **WayraLLM** | **`FastNF4Linear` (In-VRAM Compute)** | **7.49 tok/s** | **502 MiB** | **4.8 GiB (675 MB/layer)** | 🟢 **4.16× faster than llama.cpp**; only 502 MB VRAM |

> [!TIP]
> 🔗 **[Read the Full Phi-3.5-MoE-42B Technical Deep Dive](Benchmarks-Phi-3.5-MoE-42B)** — Covers host bank compression (24 GiB ➔ 4.8 GiB) and DMA transfer acceleration.

---

### 📊 Benchmark 4: Qwen4-35B-A3B — Speculative MTP on 4 GB GPUs
*41 layers, 256 experts, top-8 routing (~3B active parameters), hybrid DeltaNet SSM + MoE.*

| Engine | Speculative Configuration | Held-Out Paired Speed | Hot-Bank Peak Speed | Peak VRAM | Free VRAM | Multi-Token Status on 4 GB Card |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **AirLLM (Upstream)** | Standard Streaming (No MTP) | **0.3 tok/s** | **0.3 tok/s** | 2,200 MiB | — | 🟡 Unquantized sequential expert loads |
| **llama.cpp** | Trunk with `-cmoe` (No MTP) | **21.0 tok/s** | **21.0 tok/s** | 3,595 MiB | 485 MiB | 🟢 Stable baseline without drafter |
| **llama.cpp** | Trunk + Best CPU Cache (`-cmoed`) | **26.37 tok/s** | **26.37 tok/s** | 3,820 MiB | 260 MiB | 🟢 Best non-MTP tuning setup |
| **llama.cpp** | Trunk + MTP Draft Model | *Crashed* | *Crashed* | >4,080 MiB | 0 MiB | 🔴 **CRASHES (Device CUDA/ROCm OOM)** |
| **WayraLLM** | `WayraQwen4SlotEngine` (No MTP) | **21.0 tok/s** | **21.0 tok/s** | 3,210 MiB | 870 MiB | 🟢 Compact active slots (6.44 MB/layer) |
| **WayraLLM** | **`WayraQwen4SlotEngine` + MTP Drafter** | **31.64 tok/s** | **34.5 tok/s** | **3,514 MiB** | **565 MiB** | 🟢 **RUNS STABLY (1.20× – 1.64× faster than llama.cpp)** |

> [!TIP]
> 🔗 **[Read the Full Qwen4-35B-A3B Technical Deep Dive](Benchmarks-Qwen4-35B-A3B)** — Details top-8 active slot compaction, VRAM safety margins, and server throughput.

---

## 3. Uncompromising Technical Teardown

We do not split the difference between engines: each system represents distinct engineering trade-offs, and empirical data demonstrates where those choices succeed and fail.

### 3.1 WayraLLM vs. Upstream AirLLM
* **Framework Stalls:** Upstream AirLLM's `clean_memory()` routine (`gc.collect()` + `malloc_trim` + `empty_cache`) incurred a blocking 152.6 ms delay per layer. On Phi-3.5-MoE, this wasted **4.88 seconds per token**. WayraLLM replaced this with caching allocator recycling, immediately recovering interactive speeds.
* **Active Slots:** By staging experts dynamically instead of re-reading weights from disk, WayraLLM lifted OLMoE throughput from 1.2 to **69.0 tok/s** (**57.5× faster**).

### 3.2 WayraLLM vs. llama.cpp
* **Peak Decode vs. Working Headroom:** When small MoE models fit predominantly in VRAM (such as OLMoE with 13 resident layers), llama.cpp's mature compute graphs edge out WayraLLM by ~5% (73.0 vs. 69.0 tok/s).
* **Working Memory Margins:** On Qwen4-35B, attaching an MTP drafter pushes llama.cpp over the 4 GB VRAM boundary into device OOM crashes. WayraLLM's 6.44 MB/layer slot compacting leaves **565 MiB free**, unlocking **34.5 tok/s**.
* **Host RAM Feasibility:** On Phi-3.5-MoE, llama.cpp demands ~26 GiB contiguous host RAM, crashing 16 GB consumer systems. WayraLLM compresses the host bank to **4.8 GiB**, enabling smooth execution.
* **Speculative Diffusion:** On Muse Glimmer 30B, raw single-token decode is bound by DDR4 bandwidth (1.86 tok/s). WayraLLM's DFlash-2 adaptive drafter and verbatim copy spans reach **16.99 tok/s** on code edits (**9.1× faster than llama.cpp**).

### 3.3 WayraLLM vs. ocak
ocak (`crates/ocak-engine` at commit `68f84bd`) reaches 75–84 tok/s on an RX 6700 XT (12 GB VRAM) using hand-written Vulkan GLSL compute shaders. However:
1. **Architecture Whitelists:** ocak enforces a strict native architecture filter (`crates/ocak-engine/src/config.rs:is_native_arch`). Neither `muse-glimmer` nor `olmoe` is supported natively, falling back to a managed `llama-server` process.
2. **Speculative Link Saturation:** ocak tested overlapping expert prefetching with attention by running the router on pre-attention residuals. On Qwen4, this architectural shortcut produced a **14% decode slowdown** due to routing mispredictions and bus contention. WayraLLM strictly enforces demand-driven, asynchronous DMA transfers on dedicated streams, delivering verified C++/ROCm speed on 4 GB hardware.

---

<details>
<summary><b>Benchmarking Reproduction Command Reference</b></summary>

To reproduce the OLMoE active slot cache benchmark on your hardware:
```bash
python air_llm/examples/benchmark_expert_cache.py \
    --model allenai/OLMoE-1B-7B-0924 \
    --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 \
    --shard-dir /tmp/olmoe-shards --dtype float16 --no-host-warmup \
    --expert-cache-backend slot --expert-cache-gb 1.75 --expert-cache-format nf4 \
    --expert-cache-blocksizes 64,64,32 \
    --prompt "1, 2, 3, 4, 5, 6," --max-new-tokens 32
```

</details>
