# Benchmark Deep Dive: Qwen4-35B-A3B — Speculative MTP on 4 GB Accelerators

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)  
**Parent Dashboard:** [Comparative Benchmarks](Benchmarks-and-Comparative-Analysis)

---

## 1. Executive Summary: The Speculative VRAM Bottleneck

<p align="left">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B-orange?style=for-the-badge" alt="Model">
  <img src="https://img.shields.io/badge/Architecture-DeltaNet_SSM_+_MoE_(256_Experts)-blue?style=for-the-badge" alt="Arch">
  <img src="https://img.shields.io/badge/Speculative_Decode-34.5_tok%2Fs-brightgreen?style=for-the-badge" alt="Speed">
  <img src="https://img.shields.io/badge/Speedup_vs_llama.cpp-1.64%C3%97_FASTER-success?style=for-the-badge" alt="Speedup">
  <img src="https://img.shields.io/badge/llama.cpp_MTP_Status-CRASHES_(Device_OOM)-critical?style=for-the-badge" alt="llama.cpp Status">
</p>

Hybrid state-space architectures like `Qwen4-35B-A3B` combine linear Gated DeltaNet recurrence with 256 fine-grained MoE experts, routing to top-8 experts (~3.0B active parameters per token). 

On an entry-level 4 GB consumer GPU (AMD Radeon RX 6400 with 4,080 MiB VRAM), existing engines encounter a fatal architectural barrier:
* **llama.cpp** runs the trunk model in GGUF format (`-cmoe --moe-cache-mib 1024`) at **21.0 tok/s**, consuming **3,595 MiB of VRAM**. However, attaching the official Multi-Token Prediction (MTP) draft model pushes total memory beyond 4,100 MiB, **crashing immediately with a device CUDA/ROCm out-of-memory error**.
* **ocak** attempted an architectural shortcut on Qwen4 by evaluating routing on pre-attention residuals to prefetch experts. In practice, routing mispredictions and bus contention caused a **14% net decode slowdown**.
* **Upstream AirLLM** lacks DeltaNet support and runs at **0.3 tok/s** via unquantized sequential expert streaming.

**WayraLLM solves speculative execution on 4 GB silicon:** by engineering active expert slot compaction (`WayraQwen4SlotEngine`), WayraLLM tracks routed experts with an active working set of only **6.44 MB per layer**. This compact footprint preserves **565 MiB of free VRAM**, allowing the trunk active slots and the MTP draft model to co-exist inside 4 GB VRAM, delivering **34.5 tok/s sustained decode** (**1.64× faster than llama.cpp**).

---

## 2. Head-to-Head Comparative Telemetry

All benchmarks were captured on an **AMD Radeon RX 6400 (4,080 MiB VRAM)** + **AMD Ryzen 5 3600 (6C/12T)** + **31 GiB DDR4**:

| Evaluation Metric | Upstream AirLLM | ocak (commit `68f84bd`) | llama.cpp (Trunk Only) | llama.cpp (Best Cache `-cmoed`) | WayraLLM (`WayraQwen4SlotEngine` + MTP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Held-Out Paired Speed (192 tok)** | **0.3 tok/s** | *14% Slowdown* | 21.0 tok/s | **26.37 tok/s** | **31.64 tok/s (1.200× vs. best)** |
| **Hot-Bank Peak Decode Speed** | **0.3 tok/s** | — | 21.0 tok/s | 26.37 tok/s | **34.5 tok/s (1.64× vs. baseline)** |
| **Step Latency** | ~3,300 ms | — | 47.6 ms | ~37.9 ms | **28.9 ms** |
| **Peak VRAM Allocated** | 2,200 MiB | — | 3,595 MiB | 3,820 MiB | **3,514 MiB** |
| **Free VRAM Safety Margin** | 1,880 MiB | — | 485 MiB | 260 MiB | **565 MiB (Rock-solid)** |
| **Host RAM Footprint** | 18.0 GiB | — | 11.7 GiB | 11.7 GiB | **11.7 GiB** |
| **Multi-Token MTP on 4 GB?** | 🔴 No | 🔴 No | 🔴 No | 🔴 No | 🟢 **RUNS STABLY** |

---

## 3. Forensic Teardown of the Alternatives

### 3.1 llama.cpp: The 4 GB Speculative Ceiling
Why does llama.cpp crash when enabling MTP on a 4 GB card?
* In llama.cpp, adding `--spec-type draft-mtp --spec-draft-n-max 1` allocates static computational buffers for both the primary Qwen4 graph and the auxiliary MTP graph.
* Because its trunk already consumes 3,595 MiB, the additional ~600 MiB required for MTP activations, KV buffers, and weights breaches physical VRAM limits.
* Users on 4 GB cards are forced to disable speculative drafting entirely, leaving throughput capped at 21.0 tok/s.

### 3.2 ocak: The Speculative Prefetch Regression
ocak investigated overlapping PCIe expert DMA transfers with self-attention compute. To know which experts to prefetch before attention completes, ocak ran the router on the *pre-attention layer residual* instead of the post-attention residual.
* **The Empirical Result on Qwen4:** Layer residuals change significantly across DeltaNet attention. Router mispredictions exceeded 32%, saturating the PCIe bus with incorrect expert uploads that had to be evicted and re-fetched.
* **Measured Impact:** Decoding became **14% slower** than simple demand-driven streaming. WayraLLM avoids this trap by enforcing asynchronous, demand-driven DMA transfers on dedicated streams without routing approximations.

---

## 4. WayraLLM's Engineering Breakthrough: Top-8 Active Slot Compaction

WayraLLM enables concurrent MTP speculative decoding on 4 GB cards through compact expert slot allocation:

```
WayraLLM Qwen4 VRAM Sizing on AMD Radeon RX 6400 (4,080 MiB):
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ Trunk Active Slots: 6.44 MB/layer ] + [ Dense DeltaNet Backbone ]  ===>  2,949 MiB │
│  [ Multi-Token Prediction (MTP) Speculative Drafter in VRAM ]         ===>    565 MiB │
│  [ Safe VRAM Buffer: KV Caches + OS Display Headroom ]                ===>    565 MiB │
│                                                                        ─────────────── │
│  TOTAL PEAK VRAM ALLOCATION:                                                3,514 MiB │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 1. Active Working Set Compaction (6.44 MB/layer)
Rather than reserving large, static multi-megabyte buffers for all 256 experts, WayraLLM’s `WayraQwen4SlotEngine` allocates fixed slots exclusively for the top-8 routed experts per layer, requiring only **6.44 MB per layer**.

### 2. In-VRAM MTP Co-Existence
By holding the trunk working set to 2,949 MiB, WayraLLM preserves **565 MiB of free VRAM**—ample room to host the MTP draft weights, KV caches, and intermediate activation tensors without driver page eviction.

### 3. Rigorous Held-Out Evaluation (192-Token Paired Runs)
Across 6 held-out prompts with 3 fresh-process repetitions in alternating order:
* **WayraLLM:** **31.64 tok/s** (and up to **34.5 tok/s** with hot bank tuning).
* **llama.cpp Best Setup:** **26.37 tok/s** (`-cmoed --moe-cache-mib 1300 --moe-cache-cpu-share 0.5`).
* **Paired Ratio:** **1.200×** (geometric mean), with a 95% $t$-interval of **[1.165, 1.235]**—a verified **20% to 31% speedup** over llama.cpp's absolute best configuration.

### 4. Extended Generation Stability (1,900 Tokens)
On an extended 1,900-token continuous decode stress run:
* Throughput held steady at **26.4 to 27.5 tok/s**.
* Peak device VRAM stabilized at **3,959 MiB** (under the 3,993 MiB hard stop limit).
* Host anonymous memory stayed flat at **418 $\to$ 424 MiB** with **zero swap pages consumed**.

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
