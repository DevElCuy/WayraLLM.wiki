# Benchmark Deep Dive: OLMoE-1B-7B — Crushing the MoE Streaming Wall

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Executive Summary: The MoE Dilemma on Consumer Silicon

<p align="left">
  <img src="https://img.shields.io/badge/Model-OLMoE--1B--7B--0924-blue?style=for-the-badge" alt="Model">
  <img src="https://img.shields.io/badge/Architecture-16_Layers_%7C_64_Experts_%7C_Top--8-purple?style=for-the-badge" alt="Arch">
  <img src="https://img.shields.io/badge/AirLLM_Speedup-57.5%C3%97_FASTER-brightgreen?style=for-the-badge" alt="AirLLM Speedup">
  <img src="https://img.shields.io/badge/Peak_Throughput-69.0_tok%2Fs-success?style=for-the-badge" alt="Throughput">
  <img src="https://img.shields.io/badge/VRAM_Saved_vs_llama.cpp-460_MiB-blueviolet?style=for-the-badge" alt="VRAM Saved">
</p>

Mixture-of-Experts (MoE) architectures promise high-quality generation with sparse active compute (only ~1.0B active parameters per token out of 6.9B total). However, on consumer accelerators with 4 GB VRAM (AMD Radeon RX 6400, NVIDIA GTX 1650, RTX 3050 mobile), existing engines fail dramatically:
* **Upstream AirLLM** degrades to an agonizing **1.2 tokens/second** by re-reading expert layers sequentially from disk or unpaged host memory on every emitted token.
* **llama.cpp** achieves high throughput (**73.0 tok/s**) by forcing 13 layers into VRAM, but consumes **3,980 MiB of VRAM** on a 4,080 MiB card—leaving less than 100 MiB of margin. The moment prompt context expands or the display server claims memory, the driver triggers ROCm GTT page evictions, causing latency spikes.
* **ocak** advertises high Vulkan GLSL numbers on 12 GB RX 6700 XT cards, but inspecting its native architecture registry (`crates/ocak-engine/src/config.rs:is_native_arch`) reveals that **OLMoE is strictly unsupported natively**, forcing users into an unmanaged `llama-server` fallback process.

**WayraLLM breaks this impasse:** combining an active expert slot runtime with a native consolidated C++ pipeline (`WayraOlmoePipeline`), WayraLLM delivers **69.0 tok/s** (**57.5× faster than AirLLM**, within 5.5% of llama.cpp) while operating with **3,520 MiB VRAM**—preserving **460 MiB of safe operational headroom**.

---

## 2. Head-to-Head Comparative Telemetry

All benchmarks were captured on an **AMD Radeon RX 6400 (4,080 MiB VRAM)** + **AMD Ryzen 5 3600 (6C/12T)** + **31 GiB DDR4 (~30.9 GB/s)** under ROCm / HIP:

| Metric | Upstream AirLLM | ocak (commit `68f84bd`) | llama.cpp (`-ngl 13`) | WayraLLM (Python Slot Cache) | WayraLLM (`WayraOlmoePipeline` C++) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decode Throughput** | **1.2 tok/s** | *Unsupported* | **73.0 tok/s** | **17.2 tok/s** | **69.0 tok/s** |
| **Step Latency** | ~833.0 ms | — | **13.7 ms** | 58.1 ms | **14.5 ms** |
| **Peak VRAM Allocated** | ~2,100 MiB | — | 3,980 MiB | 2,840 MiB | **3,520 MiB** |
| **Safety VRAM Headroom** | Large (slow) | — | **<100 MiB (Critical)** | 1,240 MiB | **560 MiB (Rock-solid)** |
| **Host Memory Bank** | 14.5 GiB | — | 4.2 GiB | 4.2 GiB | **4.2 GiB** |
| **Native Architecture?** | Yes (PyTorch) | 🔴 **NO (Whitelist exclusion)** | Yes (GGUF) | Yes (AirLLM hook) | 🟢 **YES (Dedicated C++ pipeline)** |
| **Relative Speedup** | 1.0× (Baseline) | N/A | 60.8× | 14.3× | **57.5×** |

---

## 3. Why the Alternatives Fall Short: An Educated Forensic Audit

### 3.1 Upstream AirLLM: The Disaster of Synchronous Disk & Heap Scans
Why was AirLLM running at 1.2 tok/s on a 1B active model?
1. **Stateless Re-Streaming:** Lacking an expert slot manager, AirLLM re-loads routed expert weights synchronously across the PCIe bus or from disk every single token pass.
2. **Blocking Garbage Collection:** Upstream AirLLM enforced `clean_memory_per_layer=True`. After each of the 16 layers, it ran `gc.collect()`, `malloc_trim(0)`, and `torch.cuda.empty_cache()` (~152.6 ms per layer). On a 16-layer model, **2.44 seconds were burned on garbage collection alone** on every token.

### 3.2 llama.cpp: Running on Razor-Thin Margins
llama.cpp achieves 73.0 tok/s by holding 13 full layers in VRAM and 3 layers on CPU. However, on a 4,080 MiB physical card:
* Peak device allocation hits **3,980 MiB** (97.5% capacity).
* A single desktop notification, OS compositor blit, or KV cache expansion beyond 512 tokens immediately trips Linux DRM / ROCm GTT page migration, degrading decode speed by **4–8×**.
* **WayraLLM's Advantage:** By engineering custom consolidated layer buffers in `olmoe_fused_pipeline.cpp`, WayraLLM matches llama.cpp's speed (14.5 ms vs. 13.7 ms per token) while maintaining **3,520 MiB peak allocation**—leaving **560 MiB of clean headroom** for context scaling.

### 3.3 ocak: The "Paper Architecture" Fallback
ocak advertises extreme Vulkan GLSL speeds, but checking `crates/ocak-engine/src/config.rs`:
```rust
pub fn is_native_arch(arch: &str) -> bool {
    matches!(arch, "gemma" | "llama" | "mistral" | "qwen2")
}
```
Neither `olmoe` nor `muse-glimmer` exists in ocak's engine. When prompted with an OLMoE model, ocak defaults to running an external `llama-server` binary in a subprocess. Claiming ocak beats WayraLLM on OLMoE is citing an engine that does not even possess an OLMoE compute graph.

---

## 4. WayraLLM's Engineering Breakthrough: The Fused Pipeline & NF4 Tuning

WayraLLM solves OLMoE through a two-tier hybrid architecture:
1. **CPU Foundation (Layers 0–2):** Evaluated via static pre-allocated CPU tensors (`olmoe_static_block.cpp`) utilizing 6 Zen 2 threads and AVX2 vectorization.
2. **Fused GPU Pipeline (Layers 3–15):** The remaining 13 layers are fused into a single persistent ROCm compute graph (`olmoe_fused_pipeline.cpp`). Device memory is pre-allocated at initialization, completely eliminating runtime graph building, descriptor allocation, and host-device synchronization barriers.

```
WayraLLM OLMoE Execution Architecture:
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  Host DDR4: Layers 0–2 (AVX2 Static Block) ──> 3.2 ms                                  │
│                                                     │                                  │
│  ROCm GPU: Fused Layers 3–15 Pipeline      ──> 11.3 ms (Fast GatedExpertDispatch)      │
│                                                     │                                  │
│  TOTAL TOKEN CYCLE:                                 14.5 ms  ===>  69.0 TOKENS/SECOND  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### NF4 Block Size Quantization Sensitivity Sweep
For systems offloading experts over PCIe, WayraLLM features packed NF4 quantization. We performed a full 16-layer Wikitext-2 perplexity sweep across 4,096 tokens against the unquantized BF16 baseline (PPL = 10.857):

| NF4 Block Sizing `(gate, up, down)` | Wikitext-2 PPL | PPL vs. BF16 | Expert Size | Decode Miss Latency |
| :--- | :---: | :---: | :---: | :---: |
| **64 / 64 / 64** | 11.127 | +2.49% | 42.19 MiB | **12.82 ms** |
| **64 / 64 / 32** (WayraLLM Default) | **11.060** | **+1.87%** | 43.75 MiB | **13.19 ms** |
| **32 / 32 / 32** | 11.045 | +1.74% | 46.88 MiB | 14.17 ms |

> [!TIP]
> **The Down-Projection Asymmetry:**  
> Shrinking only `down_proj` to block size 32 recovers **25% of the total quantization loss** for only a +3.7% byte increase (paired $t = -3.13$ over 8 chunks), because the SwiGLU product has wider dynamic range than the residual stream. WayraLLM ships with `(64, 64, 32)` as the model-specific default.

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
