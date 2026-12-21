# Benchmark Deep Dive: Muse Glimmer 1.5 30B — Shattering the DDR4 Bandwidth Ceiling

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Executive Summary: The Memory Bandwidth Trap

<p align="left">
  <img src="https://img.shields.io/badge/Model-Muse--Glimmer--1.5--30B-purple?style=for-the-badge" alt="Model">
  <img src="https://img.shields.io/badge/Architecture-Dense_30B_(SWA_+_NoPE)-blue?style=for-the-badge" alt="Arch">
  <img src="https://img.shields.io/badge/Code_Edits-16.99_tok%2Fs-brightgreen?style=for-the-badge" alt="Code Edits">
  <img src="https://img.shields.io/badge/Speedup_vs_llama.cpp-9.1%C3%97_FASTER-success?style=for-the-badge" alt="Speedup">
  <img src="https://img.shields.io/badge/Copy_Span_Burst-35--55_tok%2Fs-orange?style=for-the-badge" alt="Copy Spans">
</p>

Dense 30B models like `Muse-Glimmer-1.5-30B` (52 decoder layers, $N = 6,656$, $N_{\text{ff}} = 19,968$) cannot fit into a 4 GB consumer GPU. On an entry-level testbench (AMD Radeon RX 6400 4 GB + Ryzen 5 3600 + 31 GB DDR4):
* Layers 48..51 and the 202,048 vocabulary head sit in GPU VRAM (~3,830 MiB).
* Layers 0..47 (13.70 GB of `Q4_K` weights) must stream from host DDR4 system RAM on every verification pass.

Under standard dense autoregressive decoding:
$$\text{Compute-Free Hardware Ceiling} = \frac{\text{Sustained DDR4 Streaming Bandwidth (GB/s)}}{\text{Active Streamed Weights (GB)}} = \frac{30.9\text{ GB/s}}{12.08\text{ GB (raw)}} \approx \mathbf{2.56\text{ passes/second}}.$$

Even with a theoretical zero-latency compute kernel, raw single-token generation is mathematically capped at **~2.56 tok/s**.
* **llama.cpp** accepts this physical ceiling as fate, crawling along at **1.86 tokens/second**.
* **Upstream AirLLM** cannot even load Muse Glimmer: it lacks GGUF tensor support, possesses no Sliding Window Attention (SWA) ring cache, and has no native engine.
* **ocak** explicitly whitelists only standard Llama/Gemma models; `muse-glimmer` is completely absent from its engine.

**WayraLLM solves the bandwidth problem:** by combining a zero-spill 8×8 AVX2 CPU kernel with the official 5-layer DFlash-2 block-diffusion drafter and verbatim copy-span matching, WayraLLM achieves **16.99 tok/s** on 512-token whole-file code edits—**surpassing llama.cpp by 9.1×** with 100% identical token parity.

---

## 2. Head-to-Head Comparative Telemetry

| Metric | Upstream AirLLM | ocak (commit `68f84bd`) | llama.cpp (`-ngl 8`) | WayraLLM (Raw Native C++) | WayraLLM (DFlash-2 Adaptive `n=15`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Code Edits Throughput (`e0`)** | *Unsupported* | *Unsupported* | **1.86 tok/s** | **1.85 tok/s** | **16.99 tok/s (9.13× faster)** |
| **Interactive Throughput (`s0`)** | *Unsupported* | *Unsupported* | **1.71 tok/s** | **1.84 tok/s** | **6.20 tok/s (3.62× faster)** |
| **Verbatim Copy-Span Burst** | — | — | **1.86 tok/s** | **1.85 tok/s** | **35–55 tok/s (29× burst)** |
| **Cycle Latency per Pass** | — | — | ~537.6 ms | ~540.6 ms | ~629.1 ms (for 15 tokens!) |
| **Peak VRAM Allocated** | — | — | 3,108 MiB | **2,799 MiB** | 3,830 MiB (with drafter) |
| **VRAM Saved vs. llama.cpp** | — | — | 0 MiB | **309 MiB Saved** | N/A (drafter added) |
| **Token Parity vs. FP32** | — | — | Baseline | **12/12 Identical** | Target-verified exact |

---

## 3. Forensic Teardown of the Alternatives

### 3.1 Upstream AirLLM: Completely Unprepared for SWA & GGUF
AirLLM was built for straightforward Hugging Face Transformer checkpoints. Muse Glimmer features:
1. An interleaved Sliding Window Attention (SWA-2048) schedule across 39 of its 52 layers.
2. A 202,048 vocabulary matrix where embeddings and heads are independent (2.5 GiB each in BF16).
Upstream AirLLM allocates both matrices in VRAM, instantly exhausting 4 GB cards before generation begins. It has zero native C++ support, no ring cache, and no speculative drafters.

### 3.2 llama.cpp: Trapped Behind the DDR4 Wall
llama.cpp runs Muse Glimmer at 1.86 tok/s. Why can't it go faster?
* It evaluates tokens one at a time. Every token forces all 48 CPU layers to be re-read from DDR4.
* It does not integrate DFlash-2 block diffusion.
* It lacks verbatim copy-span detection, meaning when a model outputs a 200-token prompt quote or repeated code block, llama.cpp still re-streams 13.7 GB of DDR4 200 separate times!

### 3.3 ocak: Source-Confirmed Exclusion
ocak’s Vulkan GLSL architecture table (`crates/ocak-engine/src/config.rs`) does not implement `muse-glimmer`. When fed a Muse Glimmer GGUF, it raises an unsupported architecture exception and delegates execution to `llama-server`.

---

## 4. WayraLLM's Engineering Breakthroughs

### Breakthrough A: The Zero-Spill 8×8 AVX2 Tiled Kernel
In standard C++ implementations, compiling wide-batch `Q4_K` GEMVs (`dot_q4k<4>`) triggered severe compiler register spilling:
* The compiler generated a 2,240-byte stack frame (`sub $0x8c0, %rsp`), spilling `%ymm5`/`%ymm11` and float accumulators into memory on *every inner-loop iteration*.
* Loops in chunks of 4 inside each row forced batches of $T = 5..8$ to sweep 13.70 GB of DDR4 **twice** (jumping latency from 481 ms to 1,016 ms).

**WayraLLM’s Kernel Implementation:**
We engineered an aligned 8×8 tiled AVX2 kernel with explicit register allocation and transposition (`transpose8`):
* Evaluates $T = 8$ across 48 CPU layers in **531.2 ms** cold from DDR4 (**11.05 ms/layer**).
* Marginal cost per additional verified token dropped from ~100 ms down to **9.7 ms/token**.

```
AVX2 Marginal Token Compute Scaling (Ryzen 5 3600 DDR4):
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  T = 1 (Single Token Pass):         481.0 ms                                           │
│  T = 4 (Four-Token Batch):          548.2 ms  (Marginal: 22.4 ms/token)                │
│  T = 8 (Eight-Token Batch, Ours):   531.2 ms  (Marginal:  9.7 ms/token)  <== ZERO SPILL│
│  T = 8 (Legacy C++ Kernel):         956.0 ms  (Double DRAM Sweep Cliff)                │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Breakthrough B: DFlash-2 Adaptive Drafting (`wmg_draft_p`)
WayraLLM integrates the official 5-layer DFlash-2 block-diffusion drafter. Rather than using a fixed draft length that wastes compute on difficult tokens, WayraLLM queries `wmg_draft_p` to sample candidate probabilities:
* When probability is high (predictable code syntax), it drafts and verifies **15 tokens in one single pass**.
* On structured code edits (`e0`, `e2`, `e5`), DFlash-2 achieves **14.55 accepted tokens per pass**!
$$\text{Effective Throughput} = \frac{14.55\text{ accepted tokens}}{0.629\text{ s per cycle}} = \mathbf{16.99\text{ tokens/second}}.$$

### Breakthrough C: GPU Verbatim Copy-Span Acceleration
Programming workflows involve reproducing long contiguous spans of code from the prompt. WayraLLM tracks prompt substrings:
1. When output continues an existing prompt span and the drafter confirms the first 8 tokens, WayraLLM speculatively drafts up to **64 tokens**.
2. The entire span is verified in **a single GPU pass**, delivering **35–55 tok/s burst decode**.

---

<details>
<summary><b>Server Execution Command for Muse Glimmer</b></summary>

```bash
cd air_llm
export LLAMA_CPP=/path/to/llama.cpp
export LD_LIBRARY_PATH="$LLAMA_CPP/build-hip/bin:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash airllm/csrc/build_muse.sh

python -m airllm.server \
  --muse-model /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-drafter /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-cpu-layers 48 \
  --muse-prefill-batch 224 \
  --n-draft 15 \
  --port 8080
```

</details>
