# Benchmark Deep Dive: Muse Glimmer 1.5 30B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Page:** [Comparative Benchmarks Dashboard](Benchmarks-and-Comparative-Analysis)

---

## 1. Architecture & The Physical Bandwidth Ceiling

* **Model Checkpoint:** `meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
* **Architecture:** 52 decoder layers (39 Sliding Window Attention with window 2048 + 13 NoPE layers), $N = 6,656$, $N_{\text{ff}} = 19,968$.
* **Hardware Sizing:**
  * 4 GPU layers (48..51) + 202,048 LM head resident in RX 6400 VRAM (~3,830 MiB).
  * 48 CPU layers (0..47) streamed from host DDR4: $48 \times 285.4\text{ MB} = \mathbf{13.70\text{ GB per pass}}$.
* **Hardware Ceiling Calculation:**
  $$\text{Maximum Compute-Free Passes/s} = \frac{\text{DDR4 Bandwidth (GB/s)}}{\text{Streamed CPU Weights (GB)}} = \frac{30.9\text{ GB/s}}{12.08\text{ GB (raw)}} \approx \mathbf{2.56\text{ passes/s}}.$$
  Under raw autoregressive decode (1 token per pass), throughput is strictly capped at **~2.5 tok/s**. Reaching interactive speeds requires **multi-token speculative drafting**.

---

## 2. End-to-End Decode Performance Across Engines

| Engine / Mode | Speculative Setup | 512-Token Code Edit (`e0`) | 192-Token Interactive | Peak VRAM | Speedup vs. llama.cpp |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **llama.cpp** | Raw Decode (`-ngl 8`) | **1.86 tok/s** | 1.71 tok/s | 3,108 MiB | 1.0× (Baseline) |
| **WayraLLM Native** | Raw Decode (No drafter) | **1.85 tok/s** | 1.84 tok/s | **2,799 MiB** | 0.995× (Bit-exact, 309 MiB less VRAM) |
| **WayraLLM Native** | DFlash-2 Fixed Draft (`n=3`) | **6.53 tok/s** | 4.88 tok/s | 3,830 MiB | **3.51× faster** |
| **WayraLLM Native** | **DFlash-2 Adaptive Draft (`n=15`)** | **16.99 tok/s** | 6.20 tok/s | 3,830 MiB | **9.13× faster** |
| **WayraLLM Native** | Verbatim Copy-Span Burst | **35–55 tok/s** | — | 3,830 MiB | Up to **29.5× burst** |

---

## 3. The Zero-Spill 8×8 AVX2 CPU Kernel

In legacy C++ engines, compiling batched `Q4_K` GEMV kernels (`dot_q4k<4>`) resulted in:
* Inner-loop stack spilling: compiler generated `sub $0x8c0, %rsp`, spilling `%ymm5`/`%ymm11` and float accumulators to the stack on every iteration.
* The `T >= 5` Double-DRAM Cliff: looping over tokens in chunks of 4 inside each row forced $T = 5..8$ verification passes to sweep 13.70 GB of DDR4 **twice** (jumping latency from 481 ms to 1,016 ms).

WayraLLM introduced an **aligned 8×8 tiled AVX2 kernel** with explicit register allocation and transposition (`transpose8`). On the Ryzen 5 3600:
* Executes $T = 8$ across 48 CPU layers in **531.2 ms** cold from DDR4 (**11.05 ms/layer**).
* Marginal cost per additional verified token dropped from ~100 ms to **9.7 ms/token**.

---

## 4. Measured DFlash-2 Multi-Token Yield

By integrating the official 5-layer DFlash-2 block-diffusion drafter with adaptive probability gating (`wmg_draft_p`):

| Workload Class | Prompt Fixtures | Fixed Draft (`n=3`) | Chain 8 Yield | Chain 15 Yield | Tree 7 Yield |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Structured Code Edits** | `e0`, `e2`, `e5` | 2.84 tok/pass | **8.89 tok/pass** | **14.55 tok/pass** | 8.42 tok/pass |
| **Open-Ended Prose** | `s0`, `s2`, `s4` | 2.12 tok/pass | 3.42 tok/pass | 4.21 tok/pass | **4.21 tok/pass** (+34%) |

On whole-file code editing, where predictable syntax and verbatim spans dominate, DFlash-2 achieves near-100% acceptance, yielding **14.55 accepted tokens per 629 ms pass** ($\mathbf{16.99\text{ tok/s}}$).
