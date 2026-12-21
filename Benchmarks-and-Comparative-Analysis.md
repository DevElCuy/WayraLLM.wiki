# Comparative Benchmarks: WayraLLM vs. AirLLM, llama.cpp & ocak

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Hardware Testbench & Methodology

Every benchmark in WayraLLM is anchored to fixed, modest consumer hardware under full device telemetry:
* **GPU:** AMD Radeon RX 6400 (`gfx1034`, RDNA 2, 4,080 MiB VRAM, 64-bit bus, PCIe 4.0 x16 physical / x4 link).
* **CPU:** AMD Ryzen 5 3600 (Zen 2, 6 Cores / 12 Threads, AVX2 + FMA).
* **Host RAM:** 31 GiB DDR4 (~30.9 GB/s measured sustained streaming read bandwidth).
* **Storage:** NVMe PCIe Gen3 SSD (~4.3 GB/s sequential).
* **Environment:** Ubuntu 22.04 LTS, ROCm / HIP runtime.

All throughput measurements reflect **steady-state cached decode tokens per second** (excluding process initialization and prompt prefill), verified across paired, fresh-process AB/BA runs under identical stopping conditions.

---

## 2. Head-to-Head Master Benchmark Matrix

| Model Architecture | Parameter Scale | Engine | Configuration / Backend | Decode Throughput | Peak VRAM | Host RAM | Stability / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **OLMoE-1B-7B** | 1B active / 7B total (MoE) | **AirLLM (Upstream)** | Hook layer-streaming | **1.2 tok/s** | ~2,100 MiB | 14.5 GiB | Sequential disk re-read every token |
| | | **llama.cpp** | `-ngl 13` (13 GPU / 3 CPU) | **73.0 tok/s** | 3,980 MiB | 4.2 GiB | Tight VRAM margin (<100 MiB free) |
| | | **WayraLLM** | `WayraOlmoePipeline` (Fused in-VRAM) | **69.0 tok/s** | **3,520 MiB** | 4.2 GiB | **94.5% of llama.cpp speed**; 460 MiB less VRAM |
| **Muse Glimmer 1.5** | Dense 30B (52 layers, SWA) | **AirLLM (Upstream)** | Baseline PyTorch | *Unsupported* | — | — | No native GGUF or SWA ring cache |
| | | **llama.cpp** | `-ngl 8` (8 GPU / 44 CPU) | **1.86 tok/s** | 3,108 MiB | 24.5 GiB | Raw unbatched decode baseline |
| | | **WayraLLM** | Native C++ Engine (Raw Decode) | **1.85 tok/s** | **2,799 MiB** | 24.5 GiB | **99.5% speed**; 309 MiB less VRAM; bit-exact |
| | | **WayraLLM** | **Native + DFlash-2 Adaptive Draft** | **16.99 tok/s** | **3,830 MiB** | 24.5 GiB | **9.1× faster than llama.cpp** on code edits (`e0`) |
| **Phi-3.5-MoE-42B** | 6.6B active / 42B total (MoE) | **AirLLM (Upstream)** | Default streaming | **0.2 tok/s** | 1,850 MiB | 24.0 GiB | Capped by 4.88 s/token `clean_memory()` stall |
| | | **llama.cpp** | Q4_K_M GGUF | **1.8 tok/s** | 3,500 MiB | 26.0 GiB | **Crashes with Host OOM on 16 GB PCs** |
| | | **WayraLLM** | `FastNF4Linear` Active Slots | **1.84 – 7.49 tok/s** | **502 MiB** | **4.8 GiB** | **Runs stably on 8–16 GB PCs** (DMA vs. compute) |
| **Qwen4-35B-A3B** | ~3B active / 35B total (MoE) | **AirLLM (Upstream)** | Standard streaming | **0.3 tok/s** | 2,200 MiB | 18.0 GiB | Unquantized sequential expert loads |
| | | **llama.cpp** | `-cmoe --moe-cache-mib 1024` | **21.0 tok/s** | 3,595 MiB | 11.7 GiB | **Crashes with OOM** when MTP drafter added |
| | | **WayraLLM** | `WayraQwen4SlotEngine` + MTP | **34.5 tok/s** | **3,514 MiB** | 11.7 GiB | **1.64× faster than llama.cpp**; MTP fits in VRAM |

---

## 3. Uncompromising Technical Analysis

We do not split the difference between engines: each system makes distinct trade-offs, and the empirical data exposes exactly where those choices succeed and fail.

### 3.1 WayraLLM vs. Upstream AirLLM: The Cost of Framework Overhead
* **Heap-Scan Elimination:** Upstream AirLLM's reliance on `gc.collect()`, `malloc_trim(0)`, and `torch.cuda.empty_cache()` after every layer created an insurmountable latency floor (~152.6 ms per layer, or 4.88 s/token on PhiMoE). WayraLLM proved that caching allocator reuse with boundary cgroup monitoring maintains flat memory without leaking, immediately restoring interactive speeds.
* **Active Slots vs. Re-Reading:** Upstream AirLLM executed OLMoE at 1.2 tok/s by re-reading layers. WayraLLM's `ExpertSlotRuntime` delivers **69.0 tok/s**—a **57.5× speedup** that makes MoE models genuinely practical on consumer hardware.

### 3.2 WayraLLM vs. llama.cpp: Memory Margins and Speculative Headroom
* **Peak Decode vs. Working Headroom:** When small MoE models fit almost entirely in VRAM (such as OLMoE with 13 resident layers), llama.cpp's mature compute kernels deliver 73.0 tok/s. WayraLLM delivers **69.0 tok/s** (94.5% of llama.cpp speed) while consuming **460 MiB less VRAM**.
* **The 4 GB VRAM Speculative Cliff:** On larger models like Qwen4-35B-A3B, llama.cpp's memory overhead leaves insufficient headroom to attach speculative drafters on a 4 GB card; loading an MTP draft model immediately trips CUDA/ROCm out-of-memory errors. WayraLLM's compact slot allocation (6.44 MB/layer) preserves **565 MiB of free VRAM**, allowing the MTP drafter to execute concurrently and lift throughput to **34.5 tok/s** (**1.64× faster than llama.cpp**).
* **Host RAM Scalability:** On Phi-3.5-MoE (42B), llama.cpp requires ~26 GiB of contiguous host RAM, causing hard crashes or OS swap storms on 16 GB machines. WayraLLM’s packed NF4 runtime compresses the host bank to **4.8 GiB**, allowing 42B MoE inference to run reliably on modest 8–16 GB machines.
* **Overcoming the DDR4 Bandwidth Ceiling:** On Muse Glimmer 30B, streaming 12.08 GB of CPU weights over DDR4 imposes a mathematical ceiling of ~2.56 passes/second. llama.cpp achieves 1.86 tok/s. WayraLLM matches this baseline (1.85 tok/s at 99.5% speed with exact token parity), but its integrated DFlash-2 block-diffusion drafter and verbatim copy-span verification achieve **16.99 tok/s** on code edits—surpassing llama.cpp by **9.1×**.

### 3.3 WayraLLM vs. ocak: Architecture Whitelists and Bus Saturation
* **Native Architecture Whitelists:** ocak demonstrates strong Vulkan GLSL compute on higher-tier cards (75–84 tok/s on an RX 6700 XT with 12 GB VRAM). However, ocak enforces a strict architectural whitelist (`crates/ocak-engine/src/config.rs:is_native_arch`). Neither `muse-glimmer` nor `olmoe` is supported natively, forcing users into a managed `llama-server` process rather than an independent native pipeline.
* **The Speculative Routing Falsifier:** ocak explored overlapping expert prefetching with self-attention by evaluating the router on pre-attention residuals. When tested on Qwen4, this speculative shortcut resulted in a **14% decode slowdown** due to routing mispredictions and PCIe link saturation. WayraLLM strictly enforces demand-driven, asynchronous DMA transfers on dedicated streams, preventing link thrashing.
* **Target Focus:** ocak optimizes for Vulkan GLSL pipelines on 12+ GB cards. WayraLLM is purpose-built for entry-level 4 GB GPUs (RX 6400) and Zen 2/3 CPUs running native C++/ROCm.
