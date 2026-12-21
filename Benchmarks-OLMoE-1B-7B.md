# Benchmark Deep Dive: OLMoE-1B-7B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Page:** [Comparative Benchmarks Dashboard](Benchmarks-and-Comparative-Analysis)

---

## 1. Architecture & Workload Scope

* **Model Checkpoint:** `allenai/OLMoE-1B-7B-0924` (Git revision `6d84c48`).
* **Architecture:** 16 decoder layers, 64 fine-grained experts, top-8 routing, 1.0B active / 6.9B total parameters.
* **Hardware Baseline:** AMD Radeon RX 6400 (4,080 MiB VRAM), AMD Ryzen 5 3600 (6C/12T), 31 GiB DDR4 RAM, NVMe SSD.
* **Core Question:** Can an active expert slot cache overcome the 1.2 tok/s sequential disk-streaming bottleneck of upstream AirLLM and approach the performance of pure resident C++ engines within a 4 GB VRAM envelope?

---

## 2. Decode Latency & Memory Breakdown

| Metric | Upstream AirLLM | WayraLLM (Python Slot Cache) | WayraLLM (`WayraOlmoePipeline` C++) | llama.cpp (`-ngl 13`) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Throughput** | **1.2 tok/s** | **17.2 tok/s** | **69.0 tok/s** | **73.0 tok/s** |
| **Step Latency** | ~833 ms | ~58.1 ms | **14.5 ms** | **13.7 ms** |
| **Peak VRAM Allocated** | 2,100 MiB | 2,840 MiB | **3,520 MiB** | 3,980 MiB |
| **Free VRAM Headroom** | 1,980 MiB | 1,240 MiB | **560 MiB** | <100 MiB (Critical) |
| **Host RAM Bank** | 14.5 GiB | 4.2 GiB | **4.2 GiB** | 4.2 GiB |
| **Relative Speed** | 1.0× (Baseline) | **14.3×** | **57.5×** | 60.8× |

### Observations:
* **The 57.5× Acceleration:** Upstream AirLLM re-reads expert weights synchronously on every token pass, capping decode at 1.2 tok/s. Staging routed experts from a paged host RAM bank into fixed VRAM slots unlocks 17.2 tok/s in Python. Fusing the 13 resident layers into a consolidated C++ compute pipeline (`WayraOlmoePipeline`) achieves **69.0 tok/s**—within 5.5% of llama.cpp's pure C++ graph execution.
* **The VRAM Safety Margin:** llama.cpp allocates 3,980 MiB on the 4,080 MiB card, leaving less than 100 MiB for KV cache growth or OS display buffers. WayraLLM uses **3,520 MiB**, preserving a **560 MiB safety buffer** that prevents ROCm GTT driver evictions.

---

## 3. NF4 Block Size Quantization Sensitivity

On OLMoE, routed experts can be packed into NF4 (4-bit NormalFloat) to accelerate PCIe host-to-device transfers. We evaluated full 16-layer Wikitext-2 perplexity across 4,096 tokens against the unquantized BF16 baseline (PPL = 10.857):

| NF4 Block Sizing `(gate, up, down)` | Wikitext-2 PPL | PPL vs. BF16 | Expert File Size | Decode Miss Latency |
| :--- | :---: | :---: | :---: | :---: |
| **64 / 64 / 64** | 11.127 | +2.49% | 42.19 MiB | **12.82 ms** |
| **64 / 64 / 32** (WayraLLM Default) | **11.060** | **+1.87%** | 43.75 MiB | **13.19 ms** |
| **32 / 32 / 32** | 11.045 | +1.74% | 46.88 MiB | 14.17 ms |

### Architectural Takeaway:
Tightening the `down_proj` block size to 32 recovers **~25% of the quantization loss** for only a +3.7% byte increase (paired $t = -3.13$ over 8 chunks). Consequently, WayraLLM defaults to `(64, 64, 32)` for OLMoE.
