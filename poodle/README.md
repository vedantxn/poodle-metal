# Poodle Metal

An experimental Apple Silicon inference engine for LoyalAI Underdog Poodle 4B. The native changes live in llama.cpp, ggml and Metal. The Python tools run the server, prepare the auxiliary model and analyze measurements. See [the measured results](RESULTS.md).

## V5 experiment

Read [the paper](../output/pdf/poodle-metal.pdf) or [the benchmark report](V5.md). The field proposer uses explicit key-value assignments in the user's request and validates every guess with the target. After building the server and preparing the model pair, run this command from the repository root.

~~~sh
.venv/bin/python poodle/run.py --mode v5 'Serialize these measurements as a single JSON object. Keep the field order. Output only the object. No code fences.
site="B2", count=7, open=true'
~~~

The default mode stays unchanged. To check the archived comparison without running inference, use `python3 poodle/v5_report.py poodle/results/v5`. See [replication instructions](paper/README.md) for independent measurements.

## V4 experiment

[The V4 report](V4.md) compares the new draft shortlist and wider Metal kernels to V3 and stock DFlash. Try `.venv/bin/python poodle/run.py --mode v4 "Explain why a compass points north."` after setup. The default mode is unchanged.

## V3 experiment

[The V3 report](V3.md) separates gains from quoted replacements from results on writing, code and JSON tasks. V3 is opt-in. With the model files in place, try this from the repository root.

~~~sh
.venv/bin/python poodle/run.py --mode v3 "Replace 'Friday' with 'Monday'. Return only the revised message.

Hi Ravi, the studio is booked for Friday. Please bring your drawings and a list of any materials you need. We will set up the tables before everyone arrives."
~~~

## V2 experiment

See [the V2 report](V2.md) for the direct comparison with stock DFlash and V1. Run the benchmarked V2 configuration explicitly with `.venv/bin/python poodle/run.py --mode v2 "Explain how a compass works."` The original modes remain available.

## Try a prompt

From the repository root on the development Mac, run

```sh
.venv/bin/python poodle/run.py "Explain in one sentence why a bicycle needs gears."
.venv/bin/python poodle/run.py --mode edit "Replace blue with green. Return only the revised text. The house near the bridge has a blue door."
```

The command starts a private, single-slot loopback server, sends one prompt and shuts it down. A new process incurs model loading and Metal compilation. The printed speed covers decoding only. To keep the server warm, run it directly. This example enables the edit configuration.

```sh
export MODEL="$HOME/Library/Application Support/Paws/models/Underdog-Poodle-4B.Q4_K_M.gguf"
export LLAMA_API_KEY="$(openssl rand -hex 32)"
POODLE_K=32768 POODLE_ADAPT=1 POODLE_GREEDY=1 build-metal/bin/llama-server \
  --host 127.0.0.1 --port 18539 -m "$MODEL" -ngl 99 -np 1 -c 4096 -fa on \
  --no-webui --reasoning off --jinja --cache-ram 0 --spec-type ngram-simple,draft-dflash \
  --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 7 \
  --spec-draft-model .lab/dflash.gguf --spec-draft-n-max 7
```

Use the same key for the Authorization bearer header when sending requests. Use temperature zero. The launcher reads the development selection from `.lab/validation-lock.json` in auto mode. Without the DFlash file it selects the built-in MTP head. Use `--mode fixed` to disable adaptive scheduling with DFlash while retaining the indexed kernel, greedy verification and split tuning. This diagnostic mode has no independent parity guarantee. The `plain`, `lookup` and `dflash` controls run the untouched reference. `edit` and `mtp` use the fork. No installation into Paws, model replacement or cloud services are required.

## Build from source

The reference revision is [3e09b633](https://github.com/ggml-org/llama.cpp/commit/3e09b6332076c062356d4fd3201247cb2d2b8d7d). Use an Apple Silicon Mac with Command Line Tools, git, uv and curl. Run commands from the root. The setup downloads dependencies and the official DFlash drafter plus tokenizer assets. Supply the target GGUF separately. The helper checks the drafter's published LFS digest, then uses upstream's converter. The fork keeps model files local.

```sh
uv venv --python 3.11
uv pip install -r poodle/requirements.txt
export PATH="$PWD/.venv/bin:$PATH"
export MODEL="$HOME/Library/Application Support/Paws/models/Underdog-Poodle-4B.Q4_K_M.gguf"
poodle/build-stock.sh
poodle/build.sh
python poodle/prepare_draft.py
shasum -a 256 "$MODEL" .lab/dflash.gguf
```

| File | SHA-256 on the test Mac |
|---|---|
| [Poodle Q4_K_M](https://huggingface.co/mradermacher/Underdog-Poodle-4B-GGUF/tree/77febe894cf5c1efba5558cbd406202690bb8a8c) | `6068fc8fe09a94a8f53a815d06365c857847ec4966307acd7c6b0e4f625da686` |
| [Official DFlash](https://huggingface.co/LoyalAI/Underdog-Poodle-4B-DFlash/tree/3cb1ba97ee5da4ab68f921c2316652dcba0ddfe8) converted to Q8_0 | `1461bd6e42087c38ab86f3f09c9d7bf64320c66b06e49a0d2a39d9da0f329982` |

## Native implementation

- [Speculative decoding](../common/speculative.cpp) and [policy](../common/poodle.h) track proposals, accepted lengths and elapsed costs. With adaptation active, short matches fall through to a neural draft. Repeated costly misses back off to standard decoding. After good runs the scheduler can use 15 proposals if configured. The initial cost estimate of 32 ms per ordinary token is specific to this machine. DFlash and MTP require different context wiring and are separate launch profiles. Each can switch between lookup, its own predictor and ordinary decoding during a request.
- [Graph construction](../src/llama-graph.cpp) replaces a supported greedy draft head with an indexed Q6_K projection. The input includes high special IDs, prompt and recent tokens plus low BPE ranks. Rank is only a proxy for frequency. The IDs are sorted for contiguous reads and refreshed on graph reuse. A batched GPU argmax maps compact scores back to original token IDs. The target still scores all 248,320 tokens. The [context](../src/llama-context.cpp) rejects shortlist installation on the ordinary target, and skips raw-logit transfers from compact tensors.
- [ggml](../ggml/src/ggml.c) includes a CPU reference callback. [Metal dispatch](../ggml/src/ggml-metal/ggml-metal-ops.cpp) recognizes the callback by identity. [Indexed SIMD matrix multiplication](../ggml/src/ggml-metal/kernels/mul_mv_mma.metal) remaps the weight load for each fragment, preserving compact stores. [The alternate kernel](../ggml/src/ggml-metal/kernels/mul_mv.metal) unpacks weights once for a tile of positions and supports experimental dense verification. Its Q4_K path scales in float. The faster upstream dense implementation remains the default.
- [Sampling](../common/sampling.cpp) has an opt-in ARM NEON reduction for full-vocabulary greedy verification. It checks for the default sampler chain with no active grammar, penalties, probabilities or logit biases. Other chains use normal sampling. [Server timing](../tools/server/server-context.cpp) and [Metal timing](../ggml/src/ggml-metal/ggml-metal-context.m) are opt-in.

| Variable | Behavior when set |
|---|---|
| `POODLE_K` | Draft shortlist of 4096, 8192, 16384 or 32768. Omit to use the full head. |
| `POODLE_STATIC=1` | Fixed shortlist control without prompt or history. |
| `POODLE_ADAPT=1` | Adjust shortlist, backoff and draft length at single concurrency. |
| `POODLE_GREEDY=1` | Try the fast target greedy path for speculative verification. |
| `POODLE_SPLIT=4` | Tune groups splitting the reduction dimension of small Q4_K and Q6_K products. Other tested values were 1, 2, 8 and 16. Changes floating-point summation order. |
| `POODLE_VERIFY=1` | Experimental dense verification path. Slower overall on the test Mac. |
| `POODLE_SCALAR=1` | Force the non-MMA shortlist kernel. |
| `POODLE_TRACE=1` | Log GPU intervals, CPU waits, sampling and speculative block timings. Adds synchronization and logging overhead. |

## Reproduce

The default benchmark runs with no prompt reuse and one request at a time. Keep the Mac connected to AC. Each run name must be fresh. Reference configuration names have no fork flags. For example, `ng7df7+n6` is a six-token lookup key and up to seven proposals followed by DFlash with seven proposals. `+bs` selects upstream backend sampling. The other suffixes correspond to the native settings above.

```sh
poodle/test.sh
poodle/kernels.sh
python poodle/bench.py rerun-edits base ng16 df7 ng7df7+n6+k=32768+greedy+adapt --split original --rounds 2
python poodle/compare.py .lab/rerun-edits.jsonl
python poodle/bench.py stock2 base df7 df7+bs ng7df7+n6 --block 20
python poodle/bench.py fork2 ng7df7+n6+k=32768+greedy+adapt+split=4 df7+k=32768+greedy+split=4 ng15df7+n6+k=32768+greedy+adapt+split=4 --block 20
caffeinate -i poodle/validate.sh repeat stock2 fork2
```

The comparison script checks completeness, binary fingerprints and the frozen configuration. Results stay in `.lab/`. A changed machine, build or run order can produce different rankings. The original edit prompts come from the earlier Paws experiment. The current binary includes subsequent sampler and tuning work, so reruns are replications rather than bit-identical replays of the exploratory binary.

## Attribution

This is a local fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), under its existing [MIT license](../LICENSE). Its [speculative decoding implementations](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/docs/speculative.md), Metal MMA primitives, MTP and prompt lookup are prior work. See also [reduced draft vocabulary work](https://github.com/ggml-org/llama.cpp/issues/25187), [LoyalAI's released models](https://huggingface.co/LoyalAI), [Husky](https://husky.underdog.ai) and [the Inkling Metal write-up](https://www.yuggupta.com/blog/inkling-metal). No model weights are distributed.

### Interrupted runs and diagnostics

A stopped test can continue with the same `poodle/bench.py` arguments plus `--resume`. The runner verifies order, split, repetition, block, binary hashes and the frozen pair against the recorded prefix. Complete the comparison with `python poodle/compare.py .lab/validation.jsonl df7 ng7df7+n6+k=32768+greedy+adapt+split=4 --json .lab/validation-summary.json --release` for the pair selected on this Mac. The release option validates the data locally. It has no network or publication action.

After a run named `validation`, use `python poodle/report.py` to refresh the local tables from `.lab/`. The optional `python poodle/diagnose.py` replays only differing cases with components disabled and saves [diagnostics](results/diagnostics.json). This post-test comparison is for investigating token differences. It has no role in model or configuration selection.
