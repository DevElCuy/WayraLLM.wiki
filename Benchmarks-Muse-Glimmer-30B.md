# Benchmark Deep Dive: Muse Glimmer 1.5 30B

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Hardware Physics: The DDR4 Bandwidth Ceiling

<p align="left">
  <img src="https://img.shields.io/badge/Model-Muse--Glimmer--1.5--30B-purple?style=flat-square" alt="Model">
  <img src="https://img.shields.io/badge/Attention-SWA--2048_+_NoPE-blue?style=flat-square" alt="Attention">
  <img src="https://img.shields.io/badge/DDR4_Streaming-13.70_GB%2Fpass-orange?style=flat-square" alt="Streaming">
  <img src="https://img.shields.io/badge/Code_Edit_Speed-16.99_tok%2Fs-brightgreen?style=flat-square" alt="Speed">
</p>

* **Placement:** 4 GPU layers (48..51) + 202,048 LM head in RX 6400 VRAM (~3,830 MiB); 48 CPU layers (0..47) streamed from host DDR4 ($48 \times 285.4\text{ MB} = \mathbf{13.70\text{ GB per pass}}$).
* **Physical Wire Floor:**
  $$\text{Compute-Free Wire Ceiling} = \frac{\text{Sustained DDR4 Read Bandwidth (GB/s)}}{\text{Active Streaming Bytes (GB)}} = \frac{30.9\text{ GB/s}}{12.08\text{ GB (raw weights)}} \approx \mathbf{2.56\text{ passes/s}}.$$
  Under standard autoregressive decoding (1 token per pass), generation is bound to **~2.5 tok/s**. Surpassing this physical wire limit requires **multi-token speculative drafting**.

---

## 2. End-to-End Decode Performance Across Engines

| Engine / Configuration | Speculative Drafter | 512-Token Code Edit (`e0`) | 192-Token Interactive | Peak VRAM | Speedup vs. llama.cpp |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **llama.cpp** | Raw Decode (`-ngl 8`, No Drafter) | **1.86 tok/s** | 1.71 tok/s | 3,108 MiB | 1.0× (Baseline) |
| **WayraLLM Native** | Raw Decode (No Drafter) | **1.85 tok/s** | 1.84 tok/s | **2,799 MiB** | 0.995× (**309 MiB less VRAM**) |
| **WayraLLM Native** | DFlash-2 Fixed Draft (`n_draft = 3`) | **6.53 tok/s** | 4.88 tok/s | 3,830 MiB | **3.51× faster** |
| **WayraLLM Native** | **DFlash-2 Adaptive Draft (`n_draft = 15`)** | **16.99 tok/s** | **6.20 tok/s** | 3,830 MiB | **9.13× faster** |
| **WayraLLM Native** | **Verbatim Copy-Span Verification** | **35–55 tok/s** | — | 3,830 MiB | **Up to 29.5× burst** |

---

## 3. The Zero-Spill 8×8 AVX2 CPU Kernel

In legacy C++ engines, evaluating wide-batch quantized GEMVs (`dot_q4k<4>`) triggered severe register pressure on x86_64:
* Inner-loop stack spilling: compiler generated `sub $0x8c0, %rsp`, spilling `%ymm5`/`%ymm11` and float accumulators on every iteration.
* The $T \ge 5$ Double-DRAM Cliff: looping over tokens in chunks of 4 inside each row forced $T = 5..8$ verification passes to sweep 13.70 GB of DDR4 **twice** (jumping latency from 481 ms to 1,016 ms).

> [!NOTE]
> ### WayraLLM's Aligned 8×8 Tile Solution
> WayraLLM implements an **aligned 8×8 tiled AVX2 kernel** with explicit register allocation and transposition (`transpose8`). On our Ryzen 5 3600:
> * Executes $T = 8$ across 48 CPU layers in **531.2 ms** cold from DDR4 (**11.05 ms/layer**).
> * Marginal cost per additional verified token dropped from ~100 ms to **9.7 ms/token**.

---

## 4. DFlash-2 Multi-Token Yield by Workload

By integrating the official 5-layer DFlash-2 block-diffusion drafter with adaptive probability gating (`wmg_draft_p`):

| Workload Class | Target Fixtures | Fixed Draft (`n=3`) | Chain 8 Yield | Chain 15 Yield | Tree 7 Yield |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Structured Code Edits** | `e0`, `e2`, `e5` | 2.84 tok/pass | **8.89 tok/pass** | **14.55 tok/pass** | 8.42 tok/pass |
| **Open-Ended Prose** | `s0`, `s2`, `s4` | 2.12 tok/pass | 3.42 tok/pass | 4.21 tok/pass | **4.21 tok/pass** (+34%) |

> [!TIP]
> **Why Code Edits Achieve 16.99 tok/s:**  
> Whole-file code edits exhibit strong local syntax predictability. DFlash-2 achieves near-100% acceptance, yielding **14.55 accepted tokens per 629 ms pass** ($\mathbf{16.99\text{ tok/s}}$).

---

<details>
<summary><b>Server Execution Command for Muse Glimmer</b></summary>

```bash
python -m airllm.server \
  --muse-model /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-drafter /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-cpu-layers 48 \
  --muse-prefill-batch 224 \
  --n-draft 15 \
  --port 8080
```

</details>
