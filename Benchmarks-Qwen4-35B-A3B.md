# Benchmark Deep Dive: Qwen4-35B-A3B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Page:** [Comparative Benchmarks Dashboard](Benchmarks-and-Comparative-Analysis)

---

## 1. Architecture & The Speculative Headroom Challenge

* **Model Checkpoint:** `Qwen/Qwen4-35B-A3B`.
* **Architecture:** 41 layers, 256 total experts, top-8 routing (~3B active parameters per token), hybrid DeltaNet SSM + MoE.
* **The Speculative VRAM Bottleneck:** On an entry-level 4 GB GPU (RX 6400 with 4,080 MiB VRAM), running the Qwen4 trunk model in GGUF consumes ~3.59 GiB of VRAM. While raw autoregressive decode succeeds, attaching a secondary Multi-Token Prediction (MTP) draft model immediately exceeds device memory, tripping hard CUDA/ROCm out-of-memory errors in standard engines.

---

## 2. Resource Headroom & Throughput Comparison

| Metric | Upstream AirLLM | llama.cpp (Trunk Only) | llama.cpp (+ MTP Drafter) | WayraLLM (`WayraQwen4SlotEngine` + MTP) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Throughput** | **0.3 tok/s** | **21.0 tok/s** | *Crashed* | **34.5 tok/s** |
| **Step Latency** | ~3,300 ms | 47.6 ms | — | **28.9 ms** |
| **Peak VRAM Allocated** | 2,200 MiB | 3,595 MiB | >4,080 MiB | **3,514 MiB** |
| **Free VRAM Headroom** | 1,880 MiB | 485 MiB | **0 MiB (OOM)** | **565 MiB (Safe)** |
| **Host RAM Footprint** | 18.0 GiB | 11.7 GiB | 11.7 GiB | **11.7 GiB** |
| **Speedup vs. llama.cpp** | 0.014× | 1.0× (Baseline) | — | **1.64× faster** |

---

## 3. The `WayraQwen4SlotEngine` Architecture

WayraLLM enables concurrent MTP speculative decoding on 4 GB cards through active expert slot compaction:

1. **Top-8 Active Slot Footprint (6.44 MB/layer):**
   Rather than staging all experts into static GPU buffers, WayraLLM allocates fixed slots only for the top-8 routed experts per layer, requiring a compact active footprint of only **6.44 MB per layer**.
2. **In-VRAM MTP Co-Existence:**
   Compacting the trunk working set leaves **565 MiB of free VRAM**—ample space to host the MTP draft weights, KV caches, and intermediate activation tensors without driver page eviction.
3. **Layer Compute Floor:**
   Single-layer forward execution on the RX 6400 takes **0.706 ms** ($28.94\text{ ms}$ model compute ceiling), sustaining **34.5 tokens/second** in steady-state generation.
4. **OpenAI Server Integration:**
   The hardened server (`server.py`) wraps the slot engine with an adaptive hot-expert bank, streaming Server-Sent Events (SSE) directly to local client applications.
