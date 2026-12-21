# Poodle Metal

Native speculative inference for **LoyalAI Underdog Poodle 4B on Apple Silicon**. This research fork of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3e09b6332076c062356d4fd3201247cb2d2b8d7d) combines prompt-derived guesses with DFlash, verifies them against the full target vocabulary and accelerates quantized matrix products in Metal.

**[Explore the study](https://vedantxn.github.io/poodle-metal/)** · [Research paper](output/pdf/poodle-metal.pdf) · [Results and limitations](poodle/V5.md) · [Build and run](poodle/README.md) · [LaTeX source](poodle/paper/poodle-metal.tex) · [Replication archive](output/pdf/poodle-metal-replication.zip)

## Results on one M4 MacBook Air

On 200 synthetic prompts V5 achieved **1.3441× decode throughput over stock DFlash** (95% paired interval 1.305–1.386×) and **15.6% lower mean request latency**. The stock server already used the same seven-token DFlash drafter. Every V5 response matched the stock text, token IDs and stopping reason across 600 paired generations.

| Engine | Decode tokens/s | Mean request | Checks passed |
|---|---:|---:|---:|
| Stock DFlash | 53.66 | 1501 ms | 534/600 |
| V4 with literal edits and Metal optimizations | 69.73 | 1286 ms | 534/600 |
| V5 with ordered JSON field proposals | 72.12 | 1267 ms | 534/600 |

The prompt mix is equally divided among writing, code, JSON calls and literal edits. Writing and code alone reached 1.159×. Both suites were used in prior experiments. These measurements cover one 16 GB Mac, one model pair and one greedy request at a time. See the [raw records](poodle/results/v5/validation.jsonl) and [manifest](poodle/results/v5/lock.json).

## Try it locally

Follow the [setup guide](poodle/README.md) to build the server and prepare the two model files. V5 is opt-in.

~~~sh
.venv/bin/python poodle/run.py --mode v5 'Serialize these measurements as a single JSON object. Keep the field order. Output only the object. No code fences.
site="B2", count=7, open=true'
~~~

On the test Mac this produced `{"site":"B2","count":7,"open":true}`. The field proposer requires a response that begins with an opening brace. Code fences, reordered fields or an unexpected prefix can prevent it from activating. The target model still controls the final response.

## Inspect the implementation

- [Prompt fields](common/poodle-fields.h) and [literal substitutions](common/poodle-edit.h) build tentative continuations from the request.
- [Native routing](common/speculative.cpp) selects a candidate, with lookup and neural drafting as fallbacks.
- [Indexed scoring](src/llama-graph.cpp) reduces the draft vocabulary. The target retains full-vocabulary verification.
- [Metal kernels](ggml/src/ggml-metal/kernels/mul_mv_mma.metal) and [packed weight loaders](ggml/src/ggml-metal/kernels/dequantize.h) handle the quantized projections.
- [Study materials](poodle/paper/README.md) include reproduction commands. The [upstream README](README-upstream.md) documents general llama.cpp usage.

Independent research by Vedant Nayak. This repository has no affiliation with LoyalAI or the llama.cpp maintainers.
