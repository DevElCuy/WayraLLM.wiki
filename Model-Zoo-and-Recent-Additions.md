# Model Zoo & Recent Additions

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

> [!IMPORTANT]
> **Living Model Registry: Track the Git Commit Log**  
> WayraLLM is aggressively focused on onboarding cutting-edge local AI models. Architecture adapters, compiled C++ engines, and quantization bindings are committed directly to `main`.
>
> The Git commit log is the definitive, authoritative source for newly qualified checkpoints:
> ```bash
> git log --oneline -n 20
> ```
> Every model addition enforces bitwise token verification, oracle logit bounds ($\text{rel err} \le 0.07$), and verified memory headroom before merging.

---

## Qualified Local AI Models

### 1. Muse Glimmer 1.5 30B
<p align="left">
  <img src="https://img.shields.io/badge/Architecture-Dense_30B_(SWA_+_NoPE)-purple?style=flat-square" alt="Arch">
  <img src="https://img.shields.io/badge/Drafter-DFlash--2_Block_Diffusion-blue?style=flat-square" alt="Drafter">
  <img src="https://img.shields.io/badge/Code_Edits-16.99_tok%2Fs-brightgreen?style=flat-square" alt="Speed">
  <img src="https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square" alt="Status">
</p>

* **Model ID:** `meta-models/Muse-Glimmer-1.5-30B` (GGUF `Q4_K`)
* **Architecture:** 52 decoder layers (39 Sliding Window Attention with window 2048 + 13 NoPE layers), $N = 6,656$, $N_{\text{ff}} = 19,968$, 202,048 vocabulary.
* **WayraLLM Capabilities:**
  * Native C++ consolidated runtime (`csrc/wayra_muse.cpp`, `libwayra_muse.so`) with dedicated SWA ring caching.
  * Official 5-layer DFlash-2 block-diffusion drafter with adaptive chain length verification (3, 7, or 15 tokens per step).
  * Verbatim copy-span matching: verifies up to 64 copied tokens in a single GPU pass (**35–55 tok/s burst**).
  * Aligned 8×8 AVX2 tiled quantization kernel: eliminates stack spills and executes 48 CPU layers at $T=8$ in **531.2 ms** cold from DDR4.
  * **Verified Throughput:** **16.99 tok/s** on 512-token code edits (**2.84× faster** than raw decode) on an RX 6400 (4 GB VRAM) streaming 48 layers from host DDR4.

---

### 2. Qwen4-35B-A3B
<p align="left">
  <img src="https://img.shields.io/badge/Architecture-DeltaNet_SSM_+_MoE-orange?style=flat-square" alt="Arch">
  <img src="https://img.shields.io/badge/Active_Weights-~3B_Active-blue?style=flat-square" alt="Active">
  <img src="https://img.shields.io/badge/Decode_Speed-34.5_tok%2Fs-brightgreen?style=flat-square" alt="Speed">
  <img src="https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square" alt="Status">
</p>

* **Model ID:** `Qwen/Qwen4-35B-A3B`
* **Architecture:** 41 layers, 256 total experts, top-8 routing (~3B active parameters per token), hybrid DeltaNet SSM + MoE.
* **WayraLLM Capabilities:**
  * Active expert slot engine (`WayraQwen4SlotEngine`): compact active working set of only **6.44 MB per layer**.
  * In-VRAM MTP Drafter: fits trunk active slots and the Multi-Token Prediction (MTP) draft model inside 4,080 MiB VRAM with **565 MB of safety headroom**.
  * Native OpenAI REST server (`server.py`) with an adaptive hot-expert bank.
  * **Verified Throughput:** **34.5 tok/s** sustained decode on RX 6400 + Ryzen 5 3600.

---

### 3. OLMoE-1B-7B
<p align="left">
  <img src="https://img.shields.io/badge/Architecture-Fine--Grained_MoE_(64_Experts)-blueviolet?style=flat-square" alt="Arch">
  <img src="https://img.shields.io/badge/Active_Weights-1.0B_Active-blue?style=flat-square" alt="Active">
  <img src="https://img.shields.io/badge/Decode_Speed-69.0_tok%2Fs-brightgreen?style=flat-square" alt="Speed">
  <img src="https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square" alt="Status">
</p>

* **Model ID:** `allenai/OLMoE-1B-7B-0924`
* **Architecture:** 16 decoder layers, 64 fine-grained experts, top-8 routing (1.0B active / 6.9B total parameters).
* **WayraLLM Capabilities:**
  * Consolidated C++ execution pipeline (`WayraOlmoePipeline`) holding 13 layers in VRAM and streaming 3 layers via DDR4.
  * Packed NF4 expert slots with projection-tuned block sizes `(64, 64, 32)` for `(gate, up, down)`, cutting expert miss latency to **12.8 ms** at only +1.87% PPL delta vs. BF16.
  * **Verified Throughput:** **69.0 tok/s** on RX 6400 (**94.5% of llama.cpp speed** with 460 MB less VRAM).

---

### 4. Phi-3.5-MoE-42B
<p align="left">
  <img src="https://img.shields.io/badge/Architecture-Dense_Attention_+_MoE-red?style=flat-square" alt="Arch">
  <img src="https://img.shields.io/badge/Peak_VRAM-502_MiB-blue?style=flat-square" alt="VRAM">
  <img src="https://img.shields.io/badge/Host_RAM-4.8_GiB_(Fits_8--16GB_PCs)-brightgreen?style=flat-square" alt="RAM">
  <img src="https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square" alt="Status">
</p>

* **Model ID:** `microsoft/Phi-3.5-MoE-instruct`
* **Architecture:** 32 decoder layers, 16 experts, top-2 routing (6.6B active / 42B total parameters).
* **WayraLLM Capabilities:**
  * Packed NF4 slot runtime (`FastNF4Linear`): high-speed `gemv_4bit` active slot caching reducing the host model bank from 24.0 GiB to **4.8 GiB**.
  * **Consumer RAM Accessibility:** Runs comfortably in **only 502 MB VRAM** and **4.8 GB RAM**, enabling stable 42B MoE generation on modest 8–16 GB RAM consumer PCs where other engines crash with host OOMs.
  * **Verified Throughput:** **1.84 tok/s** DMA-streamed; **7.49 tok/s** model compute ceiling.

---

## Maintained Scale Flagships

WayraLLM maintains upstream AirLLM’s ultra-large-model layer-streaming capabilities:
* **DeepSeek-V3 (671B):** Runs in **~12 GB VRAM**.
* **Kimi K3 (2.8T MXFP4):** The largest open-weights model, running in **under 4 GB VRAM**.
* **Qwen3.8-Flash-Next (125B MoE + 51B n-gram PLE):** Runs in **5.95 GB VRAM** with host-mapped tables.
* **Streamed LoRA Training:** Fine-tune 125B models on a single 6 GB GPU.
