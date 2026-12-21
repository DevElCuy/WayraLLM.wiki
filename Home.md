# WayraLLM GitHub Wiki

Welcome to the official technical wiki for **WayraLLM**.

**WayraLLM** is an open-source high-performance inference engine and architectural fork of [AirLLM](https://github.com/lyogavin/airllm), maintained by [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia). The project is engineered to run cutting-edge local language models and multi-billion-parameter Mixture-of-Experts (MoE) architectures at interactive, production-grade speeds on modest consumer hardware—specifically 4 GB entry-level GPUs and 16–32 GB host RAM.

---

## Wiki Navigation

1. [Home](Home) — Mission, Hardware Bounds, and Core Engineering Principles
2. [Architecture & Fork Heritage](Architecture-and-Fork-Heritage) — From sequential disk-streaming to active expert slot caching and compiled native kernels
3. [Model Zoo & Recent Additions](Model-Zoo-and-Recent-Additions) — Qualified model architectures (Muse Glimmer 1.5, Qwen4-35B-A3B, OLMoE, Phi-3.5-MoE) and using the Git commit log as the living registry
4. [Comparative Benchmarks Dashboard](Benchmarks-and-Comparative-Analysis) — Empirical performance matrix vs. AirLLM, llama.cpp, and ocak on RX 6400 (4 GB) + Ryzen 5 3600
   * [OLMoE-1B-7B Benchmark Deep Dive](Benchmarks-OLMoE-1B-7B) — Active slot caching and NF4 projection tuning
   * [Muse Glimmer 1.5 30B Benchmark Deep Dive](Benchmarks-Muse-Glimmer-30B) — Breaking DDR4 bandwidth ceilings with DFlash-2 block diffusion
   * [Phi-3.5-MoE-42B Benchmark Deep Dive](Benchmarks-Phi-3.5-MoE-42B) — Running 42B MoE stably on 16 GB RAM consumer PCs
   * [Qwen4-35B-A3B Benchmark Deep Dive](Benchmarks-Qwen4-35B-A3B) — In-VRAM MTP speculative drafting on 4 GB GPUs
5. [Serving & Speculative Engines](Serving-and-Speculative-Engines) — DFlash-2 block diffusion drafting, copy-span verification, MTP, and OpenAI-compatible server

---

## Core Engineering Principles

* **Strict Hardware Envelope:** Generation operates within a verified $\le 3,900\text{ MiB}$ VRAM ceiling on 4 GB-class cards (AMD Radeon RX 6400, NVIDIA GTX 1650, RTX 3050 mobile) without driver eviction to system RAM.
* **No Pinned Memory Panics:** Never default to or mandate multi-gigabyte unswappable pinned host RAM allocations that cause kernel panics or swap storms on 16 GB consumer PCs.
* **Empirical Verification Over Averages:** Every speed claim is verified through paired, fresh-process dual-horizon benchmarks (128–192 tokens interactive and 1,000+ tokens extended) with full device telemetry and exact logit tolerances.

---

## Quick Links

* **Repository:** [https://github.com/DevElCuy/WayraLLM](https://github.com/DevElCuy/WayraLLM)
* **Maintainer Profile:** [Fernando Paredes García (alphaXiv)](https://www.alphaxiv.org/@fernando-paredes-garcia)
