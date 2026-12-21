# Serving & Speculative Engines: Multi-Token Acceleration

**Project:** **WayraLLM** (`https://github.com/DevElCuy/WayraLLM`)  
**Maintainer:** [Fernando Paredes García](https://www.alphaxiv.org/@fernando-paredes-garcia)

---

## 1. Local OpenAI-Compatible Server (`airllm.server`)

<p align="left">
  <img src="https://img.shields.io/badge/API-OpenAI_v1_Chat_Completions-blue?style=flat-square" alt="API">
  <img src="https://img.shields.io/badge/Protocol-Streaming_SSE-success?style=flat-square" alt="Protocol">
  <img src="https://img.shields.io/badge/Concurrency-Async_Bounded-orange?style=flat-square" alt="Concurrency">
  <img src="https://img.shields.io/badge/Status-Production_Hardened-brightgreen?style=flat-square" alt="Status">
</p>

WayraLLM includes a production-hardened local chat server implementing the OpenAI `/v1/chat/completions` REST API with streaming Server-Sent Events (SSE), connection limits, Bearer authentication (`WAYRA_API_KEY`), and integrated speculative execution.

### Launching the Server (Muse Glimmer 1.5 30B Example)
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

### Querying via `curl` (Streaming Response)
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [
      {"role": "system", "content": "You are a concise programming assistant."},
      {"role": "user", "content": "Write an optimized quicksort function in modern C++."}
    ],
    "max_tokens": 512,
    "stream": true
  }'
```

---

## 2. Speculative Diffusion: DFlash-2 Adaptive Drafting

On models where weights must stream over DDR4 (such as 48 CPU layers of Muse Glimmer 30B), raw autoregressive decoding is physically constrained by memory bandwidth (~2.56 passes/second max). To break past this hardware floor without modifying model weights or degrading accuracy, WayraLLM integrates the official 5-layer DFlash-2 block-diffusion drafter:

```
Adaptive Multi-Token Verification Pipeline:
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ Step Start ] ──> [ DFlash-2 Drafts 15 Tokens ] ──> [ Query Probabilities: wmg_draft_p ]
│                                                                  │                     │
│  ┌───────────────────────────────────────────────────────────────┘                     │
│  ▼                                                                                     │
│  Confidence High (Code/Syntax)    ──> Verify 15 Tokens in 1 DDR4 Pass  ==> 16.99 tok/s │
│  Confidence Medium                ──> Verify 7 Tokens in 1 DDR4 Pass   ==>  9.50 tok/s │
│  Confidence Low (Open Prose)      ──> Verify 3 Tokens in 1 DDR4 Pass   ==>  6.20 tok/s │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

* **Adaptive Sizing (`wmg_draft_p`):** At each step, the drafter generates 15 candidate tokens and samples the per-step top probability. WayraLLM dynamically selects whether to verify **3, 7, or 15 tokens** based on an expected-cost optimization formula. When confidence is high (e.g. structured code syntax), it verifies 15 tokens in a single DDR4 sweep; when confidence drops, it shrinks to 3 tokens to avoid wasted work.
* **Measured Multi-Token Yield:**
  * **Code Edits (`e0`, `e2`):** `chain 8` accepts **8.89** (`e0`) / **6.15** (`e2`) tokens/pass; `chain 15` accepts **14.55** (`e0`) / **7.62** (`e2`) tokens/pass.
  * **Prose (`s0`, `s4`):** `tree 7` accepts **3.81** (`s0`) / **4.21** (`s4`) tokens/pass.

---

## 3. Verbatim Copy-Span Verification

In real-world programming and agentic workflows, models frequently reproduce large contiguous blocks of text from the prompt (e.g. quoting an existing class definition, applying a small patch, or echoing context).

WayraLLM implements an automatic **verbatim copy-span detector**:
1. When the output begins matching a prompt substring or prior conversation history, the engine identifies the matching suffix.
2. If the draft model confirms the first 8 tokens, WayraLLM speculatively proposes up to **64 tokens** from the historical span.
3. The entire 64-token span is verified in a single GPU pass, achieving **35–55 tok/s burst throughput**.

> [!TIP]
> ### Real-World Speedup
> On an AMD Radeon RX 6400 with 48 CPU layers:
> A 512-token whole-file code edit decoded at **16.99 tok/s** vs. **5.97 tok/s** without copy spans and adaptive drafting (**2.84× end-to-end speedup**), with **100% bitwise token agreement**.

---

<details>
<summary><b>Python Client Streaming Example</b></summary>

```python
import openai

client = openai.OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

response = client.chat.completions.create(
    model="muse-glimmer-1.5-30b",
    messages=[{"role": "user", "content": "Explain AVX2 register packing in 3 bullet points."}],
    stream=True,
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

</details>
