# Architecture & Fork Heritage: Evolving Beyond AirLLM

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Upstream AirLLM: The Foundation and Its Computational Limits

Upstream [AirLLM](https://github.com/lyogavin/airllm) established a vital proof-of-concept for the open-source community: 70B-parameter dense models can physically execute on a single 4 GB consumer GPU by sequentially streaming layers from disk.

However, upstream AirLLM implemented layer offloading as a pure PyTorch hook abstraction. In production, this imposed severe throughput bottlenecks:

```
Upstream AirLLM Execution Loop (0.1 – 0.4 tok/s):
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ NVMe / SSD ] ──Sync I/O──> [ Host RAM ] ──PCIe H2D──> [ Eager PyTorch Layer ]       │
│                                                                 │                      │
│  [ Next Token ] <── [ clean_memory() ~152.6 ms Heap Scan Stall ] <─────────────────────┘
└────────────────────────────────────────────────────────────────────────────────────────┘
```

> [!CAUTION]
> ### The 152.6 ms Per-Layer Heap Scan Stall
> In upstream AirLLM, `clean_memory_per_layer=True` was enforced by default. After *every single layer forward pass*, it executed `gc.collect()`, glibc `malloc_trim(0)`, and `torch.cuda.empty_cache()`.
>
> On an AMD Ryzen 5 3600 with PyTorch ROCm:
> * `gc.collect()`: **51.03 ms** per call
> * `malloc_trim(0)`: **0.05 ms** per call
> * `torch.cuda.empty_cache()`: **3.43 ms** per call
> * Full compound latency: **~152.6 ms per call**
>
> **Cumulative Impact on Generation:**
> * On a 32-layer model (Phi-3.5-MoE): $32 \times 152.6\text{ ms} = \mathbf{4.88\text{ seconds}}$ **wasted per token** on memory sweeps alone. Theoretical maximum decode was **0.20 tok/s**.
> * On an 80-layer model (Llama-70B): $80 \times 152.6\text{ ms} = \mathbf{12.21\text{ seconds}}$ **wasted per token**, capping decode at **0.08 tok/s**.

---

## 2. The WayraLLM Architecture: Re-Engineering for Real-World Speed

WayraLLM does not compromise between hardware accessibility and execution speed. It preserves AirLLM's low-VRAM mandate while completely replacing the internal execution engine:

```
WayraLLM High-Throughput Pipeline (17 – 69+ tok/s):
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ Paged Host Bank ] ──Async Stream──> [ Hardware-Aligned Hot VRAM Expert Slots ]      │
│                                                       │                                │
│  [ FastNF4Linear gemv_4bit ] <────────────────────────┘                                │
│         │                                                                              │
│         ▼                                                                              │
│  [ Fused C++ Pipeline / Native AVX2 Kernels ] ──> [ DFlash-2 Adaptive Drafter (3-15 tok)│
│                                                                 │                      │
│  [ Next Verification Sweep ] <── [ Zero-Spill 8x8 Tile Kernel ] <──────────────────────┘
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Four Core Architectural Breakthroughs

### 1. Active Expert Slot Runtime (`ExpertSlotRuntime`)
* Rather than re-reading all expert weights from disk on every token, WayraLLM preallocates fixed, hardware-aligned expert slots directly in VRAM.
* An asynchronous host memory manager stages routed experts on demand, while dense attention weights remain accelerator-resident.
* On OLMoE, this transforms throughput from **1.2 tok/s** to **17.2 tok/s** (Python) and **69.0 tok/s** (fused C++ pipeline).

### 2. Elimination of Garbage Collection Stalls
* Replaces the 152 ms per-layer blocking flush with PyTorch caching allocator recycling and boundary cgroup headroom checks.
* Reclaims **4.88 to 12.2 seconds of dead time per emitted token** while maintaining completely flat memory allocation over 1,000+ uninterrupted decode steps.

### 3. Native Consolidated C++ Compute (`wayra_muse.cpp`, `libwayra_muse.so`)
* Purpose-built C++/ROCm execution engines featuring custom **zero-spill 8×8 AVX2 tiled quantization kernels**.
* Eliminates compiler register spills to the stack (`%rsp`) inside innermost loops and prevents the $T \ge 5$ double DRAM sweep cliff.

### 4. Speculative Diffusion & Verbatim Copy Spans
* Integrates official block-diffusion drafters (DFlash-2) and Multi-Token Prediction (MTP).
* Employs probability-gated adaptive drafting (`wmg_draft_p`) to verify 3, 7, or 15 tokens per DDR4 sweep, alongside GPU verification of up to 64-token copied prompt spans at **35–55 tok/s**.

---

<details>
<summary><b>Detailed Layer Forward-Pass Profiling Breakdown (Synchronized CUDA Events)</b></summary>

Synchronized CUDA event profiling of OLMoE Layer 0 forward pass under WayraLLM:
* `input_layernorm`: **0.042 ms**
* `self_attn` (Q/K/V/O projections + RoPE + SDPA): **0.808 ms**
* `post_attention_layernorm`: **0.044 ms**
* `router` (`mlp.gate` + topk): **0.076 ms**
* `experts` (`GatedExpertDispatch` running top-8 routed experts): **1.578 ms**
* `residuals_and_dispatch`: **0.880 ms**
* **Total single-layer decode latency:** **3.428 ms** ($\implies \mathbf{18.2\text{ tok/s}}$ across 16 layers before pipelining).

</details>
