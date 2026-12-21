# Benchmark Deep Dive: Qwen4-35B-A3B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Architecture & Speculative Headroom on 4 GB GPUs

<p align="left">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B-orange?style=flat-square" alt="Model">
  <img src="https://img.shields.io/badge/Architecture-DeltaNet_SSM_+_MoE-blue?style=flat-square" alt="Arch">
  <img src="https://img.shields.io/badge/Speculative-In--VRAM_MTP_Drafter-purple?style=flat-square" alt="MTP">
  <img src="https://img.shields.io/badge/Decode_Speed-34.5_tok%2Fs-brightgreen?style=flat-square" alt="Speed">
</p>

* **Architecture:** 41 layers, 256 total experts, top-8 routing (~3B active parameters per token), hybrid DeltaNet SSM + MoE.
* **The Speculative Bottleneck:** On an entry-level 4 GB GPU (RX 6400 with 4,080 MiB VRAM), running the Qwen4 trunk model in GGUF consumes ~3.59 GiB of VRAM. While raw single-token decode succeeds, attaching a secondary Multi-Token Prediction (MTP) draft model immediately exceeds device memory, tripping device out-of-memory errors in standard engines.

---

## 2. Resource Allocation & Speculative Throughput

| Evaluation Metric | Upstream AirLLM | llama.cpp (Trunk Only) | llama.cpp (+ MTP Drafter) | WayraLLM (`WayraQwen4SlotEngine` + MTP) |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Throughput** | **0.3 tok/s** | **21.0 tok/s** | *Crashed* | **34.5 tok/s** |
| **Step Latency** | ~3,300 ms | 47.6 ms | — | **28.9 ms** |
| **Peak VRAM Allocated** | 2,200 MiB | 3,595 MiB | >4,080 MiB | **3,514 MiB** |
| **Free VRAM Safety Headroom** | 1,880 MiB | 485 MiB | **0 MiB (OOM)** | **565 MiB (Safe)** |
| **Host RAM Bank** | 18.0 GiB | 11.7 GiB | 11.7 GiB | **11.7 GiB** |
| **Speedup vs. llama.cpp** | 0.014× | 1.0× (Baseline) | — | **1.64× faster** |

> [!WARNING]
> **Why llama.cpp Fails Multi-Token Speculation on 4 GB Hardware:**  
> llama.cpp requires static buffer allocation for the draft model's computational graph. Because its trunk already occupies 3,595 MiB, the additional ~600 MiB required for the MTP model breaches the 4,080 MiB VRAM ceiling, crashing the process.

---

## 3. The `WayraQwen4SlotEngine` Architecture

WayraLLM enables concurrent MTP speculative decoding on 4 GB cards through active expert slot compaction:

```
WayraLLM Qwen4 Memory Sizing (RX 6400 4,080 MiB):
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ Trunk Active Slots: 6.44 MB/layer ] + [ Dense DeltaNet Backbone ]  ===>  2,949 MiB │
│  [ Multi-Token Prediction (MTP) Speculative Drafter in VRAM ]         ===>    565 MiB │
│  [ Safety Headroom: KV Buffers + Display Server ]                     ===>    565 MiB │
│                                                                        ─────────────── │
│  TOTAL PEAK VRAM:                                                           3,514 MiB │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Top-8 Active Slot Footprint (6.44 MB/layer):**
   Rather than staging all experts into static GPU buffers, WayraLLM allocates fixed slots only for the top-8 routed experts per layer, requiring a compact active footprint of only **6.44 MB per layer**.
2. **In-VRAM MTP Co-Existence:**
   Compacting the trunk working set leaves **565 MiB of free VRAM**—ample space to host the MTP draft weights, KV caches, and intermediate activation tensors without driver page eviction.
3. **Single-Layer Compute Floor:**
   Single-layer forward execution on the RX 6400 takes **0.706 ms** ($28.94\text{ ms}$ model compute ceiling), sustaining **34.5 tokens/second** in steady-state generation.
4. **OpenAI Server Integration:**
   The hardened server (`server.py`) wraps the slot engine with an adaptive hot-expert bank, streaming Server-Sent Events (SSE) directly to local client applications.

---

<details>
<summary><b>Server Execution Command for Qwen4</b></summary>

```bash
python -m airllm.server \
  --qwen4-trunk /models/Qwen4-35B-A3B-UD-IQ2_XXS-trunk.gguf \
  --qwen4-ple /models/Qwen4-35B-A3B-UD-IQ2_XXS-ple.gguf \
  --n-ctx 2048 \
  --threads 6 \
  --port 8080
```

</details>
