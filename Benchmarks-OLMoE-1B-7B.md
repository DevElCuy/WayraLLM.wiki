# Benchmark Deep Dive: OLMoE-1B-7B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Workload Specification

<p align="left">
  <img src="https://img.shields.io/badge/Model-OLMoE--1B--7B--0924-blue?style=flat-square" alt="Model">
  <img src="https://img.shields.io/badge/Architecture-16_Layers_%7C_64_Experts_%7C_Top--8-purple?style=flat-square" alt="Arch">
  <img src="https://img.shields.io/badge/Active_Compute-1.0B_Active_%2F_6.9B_Total-orange?style=flat-square" alt="Compute">
  <img src="https://img.shields.io/badge/Engine_Speed-69.0_tok%2Fs-brightgreen?style=flat-square" alt="Speed">
</p>

* **Model Checkpoint:** `allenai/OLMoE-1B-7B-0924` (Git commit `6d84c48`).
* **Hardware Sizing:** 13 layers resident in AMD Radeon RX 6400 VRAM + 3 layers streamed through CPU host DDR4.
* **Core Question:** Can an active expert slot cache overcome upstream AirLLM's 1.2 tok/s sequential disk-streaming bottleneck and match pure resident C++ engines inside a 4 GB VRAM envelope?

---

## 2. Decode Latency & Telemetry Breakdown

| Evaluation Metric | Upstream AirLLM | WayraLLM (Python Slot Cache) | WayraLLM (`WayraOlmoePipeline` C++) | llama.cpp (`-ngl 13`) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Throughput** | **1.2 tok/s** | **17.2 tok/s** | **69.0 tok/s** | **73.0 tok/s** |
| **Step Latency** | ~833.0 ms | ~58.1 ms | **14.5 ms** | **13.7 ms** |
| **Peak VRAM Allocated** | 2,100 MiB | 2,840 MiB | **3,520 MiB** | 3,980 MiB |
| **Free VRAM Safety Margin** | 1,980 MiB | 1,240 MiB | **560 MiB (Safe)** | <100 MiB (Critical) |
| **Host RAM Footprint** | 14.5 GiB | 4.2 GiB | **4.2 GiB** | 4.2 GiB |
| **Speedup vs. AirLLM** | 1.0× (Baseline) | **14.3×** | **57.5×** | 60.8× |

> [!NOTE]
> ### Key Engineering Insights
> 1. **The 57.5× Acceleration:** Upstream AirLLM re-reads expert weights from disk on every token, capping decode at 1.2 tok/s. Staging routed experts into fixed VRAM slots unlocks 17.2 tok/s in Python. Fusing the 13 resident layers into a consolidated C++ pipeline (`WayraOlmoePipeline`) delivers **69.0 tok/s**—reaching **94.5% of llama.cpp's pure C++ speed**.
> 2. **The VRAM Safety Margin:** llama.cpp allocates 3,980 MiB on the 4,080 MiB card, leaving less than 100 MiB of headroom. WayraLLM allocates **3,520 MiB**, preserving a **560 MiB buffer** that protects against driver page eviction to host memory.

---

## 3. NF4 Block Size Quantization Sensitivity Sweep

On OLMoE, routed experts can be packed into NF4 (4-bit NormalFloat) to accelerate host-to-device transfers. We measured full 16-layer Wikitext-2 perplexity across 4,096 tokens against the unquantized BF16 baseline (PPL = 10.857):

| NF4 Block Sizing `(gate, up, down)` | Wikitext-2 PPL | PPL Delta vs. BF16 | Expert Size | Single-Expert Miss Latency |
| :--- | :---: | :---: | :---: | :---: |
| **64 / 64 / 64** | 11.127 | +2.49% | 42.19 MiB | **12.82 ms** |
| **64 / 64 / 32** (WayraLLM Default) | **11.060** | **+1.87%** | 43.75 MiB | **13.19 ms** |
| **32 / 32 / 32** | 11.045 | +1.74% | 46.88 MiB | 14.17 ms |

> [!TIP]
> **Why `(64, 64, 32)` is Default:**  
> Shrinking only the `down_proj` block size to 32 recovers **~25% of the quantization quality gap** for only a +3.7% byte overhead (paired $t = -3.13$ over 8 chunks).

---

<details>
<summary><b>Exact Command to Reproduce OLMoE Benchmark</b></summary>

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
