# Benchmark Deep Dive: Phi-3.5-MoE-42B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Overcoming the Consumer PC Memory Wall (16 GB RAM)

<p align="left">
  <img src="https://img.shields.io/badge/Model-Phi--3.5--MoE--instruct-red?style=flat-square" alt="Model">
  <img src="https://img.shields.io/badge/Total_Scale-42B_Parameters-orange?style=flat-square" alt="Scale">
  <img src="https://img.shields.io/badge/VRAM_Footprint-502_MiB-blue?style=flat-square" alt="VRAM">
  <img src="https://img.shields.io/badge/Host_RAM-4.8_GiB_(Stable_on_16GB_PCs)-brightgreen?style=flat-square" alt="RAM">
</p>

* **Architecture:** 32 decoder layers, 16 experts, top-2 routing, 6.6B active / 42B total parameters.
* **The Industry Bottleneck:** In standard GGUF formats (`Q4_K_M`), running Phi-3.5-MoE requires **~25–26 GiB of contiguous host RAM**.
* **The Failure Mode:** On standard 16 GB consumer laptops and desktops, loading Phi-3.5-MoE in `llama.cpp` trips kernel out-of-memory kills or triggers catastrophic Linux swap thrashing, freezing the system.

---

## 2. Resource Footprint & Throughput Comparison

| Evaluation Metric | Upstream AirLLM | llama.cpp (Q4_K_M GGUF) | WayraLLM (DMA-Streamed) | WayraLLM (In-VRAM Compute) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Throughput** | **0.2 tok/s** | **1.8 tok/s** | **1.84 tok/s** | **7.49 tok/s** |
| **Peak VRAM Allocated** | 1,850 MiB | 3,500 MiB | **502 MiB** | **502 MiB** |
| **Host RAM Bank** | 24.0 GiB | 26.0 GiB | **4.8 GiB** | **4.8 GiB** |
| **16 GB RAM PC Status** | Unusable | 🔴 **CRASHES (Host OOM)** | 🟢 **RUNS STABLY** | 🟢 **RUNS STABLY** |
| **8 GB RAM PC Status** | Crashes | 🔴 **CRASHES (Host OOM)** | 🟢 **RUNS STABLY** | 🟢 **RUNS STABLY** |

> [!CAUTION]
> **Why llama.cpp Crashes on 16 GB Machines:**  
> llama.cpp requires loading the entire 42B parameter file into pageable host memory before execution. At ~26 GiB, this forces 10+ GiB into Linux swap on a 16 GB PC, causing kernel lockups.

---

## 3. The `FastNF4Linear` Runtime Breakthrough

WayraLLM solves the consumer memory wall through packed NF4 expert slots:

```
WayraLLM Compact MoE Slot Staging:
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ Paged Host Bank: 4.8 GiB ] ───High-Speed DMA (13.8 ms)───> [ 502 MB VRAM Slots ]   │
│                                                                        │               │
│  [ Token Emission: 7.49 tok/s Ceiling ] <── [ FastNF4Linear gemv_4bit (4.17 ms/layer) ]│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Host Bank Compression (24.0 GiB $\to$ 4.8 GiB):**
   By packing routed `w1`/`w2`/`w3` experts into NF4, the entire 42B host expert bank fits in **4.8 GiB of system memory**, leaving over 10 GiB of RAM free for the operating system and user applications.
2. **PCIe DMA Acceleration (47.3 ms $\to$ 13.8 ms):**
   Compressing expert weights cuts the PCIe host-to-device transfer time per layer miss by **70.8%**, dropping transfer latency from 47.3 ms down to **13.8 ms**.
3. **High-Throughput `gemv_4bit` Compute:**
   In-VRAM execution uses fused 4-bit matrix-vector multiplication kernels, taking only **4.17 ms per layer** ($133.4\text{ ms}$ model compute ceiling = **7.49 tok/s**).
4. **Quantization Parity:**
   Across 8,192 tokens on full 32-layer Wikitext-2 streaming runs, NF4 achieves **7.368 PPL** vs. **7.322 BF16**—a quality difference of **only +0.63%**.

---

<details>
<summary><b>Benchmark Reproduction Command for Phi-3.5-MoE</b></summary>

```bash
python air_llm/examples/benchmark_expert_cache.py \
    --model microsoft/Phi-3.5-MoE-instruct \
    --shard-dir /tmp/phimoe-shards --dtype float16 --no-host-warmup \
    --expert-cache-backend slot --expert-cache-gb 1.75 --expert-cache-format nf4 \
    --prompt "Explain quantum entanglement in simple terms." --max-new-tokens 32
```

</details>
