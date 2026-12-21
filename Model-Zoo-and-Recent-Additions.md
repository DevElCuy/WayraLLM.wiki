# Model Zoo & Recent Additions

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Living Model Registry: The Git Commit Log

> [!IMPORTANT]
> **WayraLLM's primary development focus is rapidly onboarding and qualifying new local AI models.**  
> Because architecture adapters, native C++ kernels, and quantization bindings are merged continuously, **the Git commit log is the most authoritative and up-to-date place to track the latest model additions**:
>
> ```bash
> git log --oneline -n 25
> ```
>
> Every model added to WayraLLM undergoes strict preflight qualification, enforcing bitwise token parity, oracle logit bounds ($\text{rel err} \le 0.07$), and verified VRAM headroom before any release claim is published.

---

## 2. Recent Major Local AI Additions

### 2.1 Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B`)
* **Architecture:** 52 decoder layers (39 Sliding Window Attention with window 2048 + 13 full-context NoPE layers), $N = 6,656$, $N_{\text{ff}} = 19,968$, 202,048 vocabulary.
* **Engine Implementation:**
  * **Native C++ Core:** Dedicated runtime (`csrc/wayra_muse.cpp`, `csrc/libwayra_muse.so`) with an in-memory SWA ring cache.
  * **Adaptive Speculative Drafter:** Official 5-layer DFlash-2 block-diffusion drafter with dynamic chain sizing (3, 7, or 15 tokens per step based on `wmg_draft_p`).
  * **Verbatim Copy Spans:** Single-pass GPU verification of up to 64 tokens that repeat prompt code or conversation history.
  * **Zero-Spill 8×8 AVX2 Kernel:** Eliminates `%rsp` stack spills and $T \ge 5$ double DRAM sweeps, executing 48 CPU layers at $T=8$ in 531 ms cold from DDR4.
  * **Performance:** **16.99 tok/s** on 512-token code edits (**2.84× faster** than raw decode) on an AMD Radeon RX 6400 (4 GB VRAM) streaming 48 layers from host DDR4.

### 2.2 Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`)
* **Architecture:** 41 layers, 256 total experts, top-8 routing (~3B active parameters per token), hybrid DeltaNet SSM + MoE.
* **Engine Implementation:**
  * **Active Expert Slot Engine (`WayraQwen4SlotEngine`):** Compact active expert working set of only **6.44 MB per layer**.
  * **In-VRAM MTP Drafter:** Fits trunk active slots and the Multi-Token Prediction (MTP) draft model inside 4,080 MiB VRAM with **565 MB of safety headroom**.
  * **OpenAI Server Integration:** Async-bounded local chat server (`server.py`) with an adaptive hot-expert bank.
  * **Performance:** **34.5 tok/s** sustained decode on RX 6400 + Ryzen 5 3600.

### 2.3 OLMoE-1B-7B (`allenai/OLMoE-1B-7B-0924`)
* **Architecture:** 16 decoder layers, 64 fine-grained experts, top-8 routing (1B active / 7B total parameters).
* **Engine Implementation:**
  * **`WayraOlmoePipeline`:** Fused C++ pipeline holding 13 layers resident in VRAM and streaming 3 layers through CPU DDR4.
  * **Packed NF4 Slots:** Projection-tuned quantization blocks `(64, 64, 32)` for `(gate, up, down)`, reducing expert miss latency to **12.8 ms** while tracking within 1.87% of BF16 perplexity.
  * **Performance:** **69.0 tok/s** on RX 6400 (**94.5% of llama.cpp speed** while saving 460 MB of VRAM).

### 2.4 Phi-3.5-MoE-42B (`microsoft/Phi-3.5-MoE-instruct`)
* **Architecture:** 32 decoder layers, 16 experts, top-2 routing (6.6B active / 42B total parameters).
* **Engine Implementation:**
  * **Packed NF4 Slot Runtime (`FastNF4Linear`):** High-throughput `gemv_4bit` active slots reducing host RAM requirements from 24.0 GiB to **4.8 GiB**.
  * **Accessibility Breakthrough:** Runs comfortably in **only 502 MB VRAM**, making 42B-parameter MoE models accessible on entry-level 8–16 GB RAM PCs where other engines fail with host OOMs.

---

## 3. Maintained Scale Flagships

WayraLLM actively maintains upstream AirLLM’s extreme-scale layer-streaming capabilities:
* **DeepSeek-V3 (671B):** Runs in **~12 GB VRAM**.
* **Kimi K3 (2.8T MXFP4):** Largest open-weights model, running in **under 4 GB VRAM**.
* **Qwen3.8-Flash-Next (125B MoE + 51B n-gram PLE):** Runs in **5.95 GB VRAM** with file-mapped host tables.
* **Streamed LoRA Training:** Fine-tune 125B models on a single 6 GB GPU.
