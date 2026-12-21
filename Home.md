# WayraLLM Technical Wiki

<p align="left">
  <a href="https://github.com/DevElCuy/WayraLLM"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="Repository"></a>
  <a href="https://www.alphaxiv.org/@fernando-paredes-garcia"><img src="https://img.shields.io/badge/Maintainer-Fernando_Paredes_Garc%C3%ADa-007EC6?style=for-the-badge&logo=arxiv" alt="alphaXiv Profile"></a>
  <img src="https://img.shields.io/badge/Hardware_Class-4GB_GPU_%7C_16--32GB_RAM-success?style=for-the-badge" alt="Hardware Envelope">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge" alt="License">
</p>

Welcome to the official technical wiki for **WayraLLM**, an open-source high-performance inference engine and architectural fork of [AirLLM](https://github.com/lyogavin/airllm), maintained by [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia).

---

> [!IMPORTANT]
> **Core Engineering Charter**  
> WayraLLM is engineered specifically for **commodity consumer hardware**: running large language models and 30B–70B+ Mixture-of-Experts (MoE) architectures at interactive, production-grade speeds on **entry-level 4 GB VRAM GPUs and 16–32 GB host RAM**.

---

## Navigation & Technical Chapters

| Chapter | Focus Area | Key Highlights |
| :--- | :--- | :--- |
| 📖 **[Architecture & Fork Heritage](Architecture-and-Fork-Heritage)** | Engine Internals & Heritage | Eliminating AirLLM's 152 ms per-layer GC stall; active expert slot runtimes; zero-spill AVX2 CPU kernels. |
| 🤖 **[Model Zoo & Recent Additions](Model-Zoo-and-Recent-Additions)** | Living Model Registry | Muse Glimmer 1.5 30B, Qwen4-35B-A3B, OLMoE, Phi-3.5-MoE, and tracking `git log` for live updates. |
| 📊 **[Comparative Benchmarks Dashboard](Benchmarks-and-Comparative-Analysis)** | Empirical Performance | Head-to-head metrics vs. AirLLM, llama.cpp, and ocak on RX 6400 (4 GB) + Ryzen 5 3600. |
| ├── 🔬 **[OLMoE-1B-7B Teardown](Benchmarks-OLMoE-1B-7B)** | Fine-Grained MoE Slots | 1.2 ➔ **69.0 tok/s** (57.5× speedup); projection-tuned NF4 blocks `(64, 64, 32)`. |
| ├── 🔬 **[Muse Glimmer 30B Teardown](Benchmarks-Muse-Glimmer-30B)** | Speculative Block Diffusion | Breaking the DDR4 wire ceiling: **16.99 tok/s** on code edits (**9.1× faster** than llama.cpp). |
| ├── 🔬 **[Phi-3.5-MoE-42B Teardown](Benchmarks-Phi-3.5-MoE-42B)** | Consumer RAM Accessibility | Running 42B MoE in **502 MB VRAM** and **4.8 GB RAM** without host OOM crashes. |
| └── 🔬 **[Qwen4-35B-A3B Teardown](Benchmarks-Qwen4-35B-A3B)** | In-VRAM Speculative MTP | Active slots leave 565 MB free; runs MTP drafter concurrently at **34.5 tok/s** in 4 GB VRAM. |
| 🚀 **[Serving & Speculative Engines](Serving-and-Speculative-Engines)** | Production Chat API | Local OpenAI REST server (`server.py`), DFlash-2 adaptive drafting, and 64-token verbatim copy spans. |

---

## Architectural Principles

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               WAYRALLM SYSTEM PILLARS                                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  1. HARD VRAM CEILING     │ Strictly enforced <= 3,900 MiB footprint on 4 GB cards.    │
│  2. NO PINNED OOMs        │ Zero unswappable pinned memory demands on 16 GB machines.  │
│  3. ACTIVE EXPERT SLOTS   │ Preallocated VRAM slots + fused C++ DMA staging pipelines. │
│  4. SPECULATIVE VERIFY    │ DFlash-2 block diffusion & MTP yielding 3-15 tokens/pass.  │
│  5. VERBATIM COPY SPANS   │ Single-pass GPU verification up to 64 copied prompt tokens.│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

> [!TIP]
> **Tracking New Models**  
> WayraLLM is in active, rapid development. New model architectures and kernel improvements land directly in the repository:
> ```bash
> git log --oneline -n 15
> ```

---

<details>
<summary><b>Standard Testbench Hardware Reference</b></summary>

* **GPU:** AMD Radeon RX 6400 (`gfx1034`, RDNA 2, 4,080 MiB VRAM, 64-bit bus, PCIe 4.0 x16 physical / x4 link).
* **CPU:** AMD Ryzen 5 3600 (Zen 2, 6 Cores / 12 Threads, AVX2 + FMA, 16 `ymm` registers).
* **Host RAM:** 31 GiB DDR4 (~30.9 GB/s measured sustained streaming read bandwidth).
* **Storage:** NVMe PCIe Gen3 SSD (~4.3 GB/s sequential).
* **Environment:** Ubuntu 22.04 LTS, ROCm / HIP runtime.

</details>
