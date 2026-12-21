# Architecture & Fork Heritage: Evolving Beyond AirLLM

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Upstream AirLLM: The Foundation and Its Computational Walls

Upstream [AirLLM](https://github.com/lyogavin/airllm) established a vital proof-of-concept: 70B-parameter dense models can execute on a single 4 GB consumer GPU by sequentially reading layers from disk or memory-mapped files.

However, upstream AirLLM treated memory offloading as a pure PyTorch hook abstraction. In practice, this imposed severe throughput ceilings:
1. **The `clean_memory()` Heap-Scan Bottleneck:** By default, upstream AirLLM enforced `clean_memory_per_layer=True`. After *every single layer forward pass*, it executed `gc.collect()`, glibc `malloc_trim(0)`, and `torch.cuda.empty_cache()`. Measured on an AMD Ryzen 5 3600, this compound routine takes **~152.6 ms per call**:
   * On a 32-layer model (Phi-3.5-MoE): $32 \times 152.6\text{ ms} = \mathbf{4.88\text{ s}}$ **wasted per token** on heap traversal alone. The absolute maximum decode speed with zero compute was **0.20 tok/s**.
   * On an 80-layer model (Llama-70B): $80 \times 152.6\text{ ms} = \mathbf{12.21\text{ s}}$ **wasted per token**, capping decode at **0.08 tok/s**.
2. **Stateless MoE Streaming:** Lacking an active expert cache or slot runtime, MoE architectures re-read routed experts from disk on every token, ignoring temporal expert locality.
3. **Eager Dispatch Overhead:** Upstream AirLLM relied entirely on eager PyTorch tensor calls, lacking compiled C++ compute kernels, zero-spill CPU quantization tiles, or speculative verification.

---

## 2. The WayraLLM Architecture: Re-Engineering for Real-World Speed

WayraLLM does not compromise between accessibility and throughput. It preserves AirLLM's low-VRAM mandate while completely re-architecting the execution path:

```
Upstream AirLLM:
  [ NVMe / Disk ] ──(Sync Read)──> [ Eager PyTorch Layer ] ──> [ clean_memory() 152ms stall ] ──> 0.1-0.4 tok/s

WayraLLM:
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ 1. Active Slot Runtime: Paged Host Bank <─DMA─> Hot VRAM Slots (FastNF4Linear gemv)    │
  │ 2. Fused Pipeline: In-VRAM Layer Pipeline + Zero-Spill AVX2 CPU Kernels                │
  │ 3. Speculative Verification: DFlash-2 Block Diffusion & Qwen4 MTP Engine (3-15x yield) │
  │ 4. Local OpenAI Chat Server: Async Request Bounds, SWA Ring Cache & Adaptive Drafter   │
  └────────────────────────────────────────────────────────────────────────────────────────┘
                                           │
                                           ▼
                              17 to 69+ tokens/second
```

### Core Breakthroughs:
* **Active Slot Runtime (`ExpertSlotRuntime` & `FastNF4Linear`):** Preallocates fixed GPU expert slots in VRAM and manages an asynchronous host RAM expert bank. Dense weights stay resident on the accelerator; routed experts are staged via high-speed `gemv_4bit` kernels.
* **Allocator Recycling:** Replaces per-layer garbage collection flushes with PyTorch caching allocator reuse and periodic cgroup headroom checks, reclaiming **4.88 to 12.2 seconds of dead time per token**.
* **Native Compiled C++ Engines (`wayra_muse.cpp`, `libwayra_muse.so`):** Purpose-built C++/ROCm execution engines featuring zero-spill 8×8 AVX2 tiled quantization kernels, eliminating inner-loop `%rsp` stack spills and multi-sweep DRAM bottlenecks.
* **Speculative Diffusion & Adaptive Drafting:** Native integration of DFlash-2 (block diffusion) and Qwen4 MTP (Multi-Token Prediction), allowing single-sweep verification of up to 15 drafted tokens or 64-token verbatim copy spans.
