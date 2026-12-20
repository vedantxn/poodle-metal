# Poodle 4B on a 16 GB Apple M4

Measured locally on 20 December 2026 using the same Q4_K_M target model. Temperature zero, thinking off, full GPU offload, single request, 4,096-token context, AC power. Each server received two warmups. HTTP times include prompt evaluation, decoding and local transport. They exclude server launch and weight loading.

## The three original editing tasks

The first experiment enabled upstream `ngram-simple` in build b13368. Six quiet pairs gave a 2.84× median gain in decoding and 56.6% lower full request time. The older experiment also recorded a third round affected by concurrent inference. Including it reduced the median to 2.71×. This is a narrow editing result.

The earlier lookup searched for the last four tokens in the prompt and proposed the next 16. The model accepted 137 of 144 proposed email tokens, 172 of 208 JSON tokens and 151 of 160 Python tokens in each quiet round. Most of the output was copied. Its pilot tests on original writing and tool JSON were 10% and 14% slower than plain decoding.

I repeated the same [chat requests](original.json) with the pinned upstream revision and a development build of the fork. Each cell is the median of two runs. The expected answers were fixed before timing. All 24 responses matched exactly, with zero cached prompt tokens.

| Edit | Plain | Stock lookup | Stock DFlash | Fork | Fork vs plain |
|---|---:|---:|---:|---:|---:|
| Correct two spelling mistakes in an email | 30.88 | 80.77 | 97.95 | 121.52 | 3.93× |
| Change a JSON setting | 30.84 | 85.64 | 99.41 | 114.37 | 3.71× |
| Extend a Python filter | 30.86 | 91.96 | 98.98 | 127.03 | 4.12× |

The units are tokens per second. The combined statistic uses the median of six paired ratios, which can differ from the ratio of two medians.

| Comparison | Fork decode gain | Reduction in total response time |
|---|---:|---:|
| Plain, one token at a time | 3.94× | 63.4% |
| Stock prompt lookup, four-token key, 16-token proposal | 1.38× | 17.2% |
| Stock DFlash, seven-token proposal | 1.24× | 12.9% |

The fork used a six-token lookup key, seven-token proposal, DFlash, 32,768-token dynamic draft head, adaptive scheduling and the greedy verifier. No split override was used. The fork and stock DFlash peaked around 3.8 GiB of sampled process RSS, compared with about 2.9 GiB for plain decoding. RSS does not measure all unified GPU memory. The derivative engine requires the extra 685 MB DFlash file for this configuration. The fork ran first in both randomized rounds. The results describe three specific long edits and have no generalization guarantee. [Original rerun data](results/original.jsonl)

## What the implementation changed

The preliminary 1.12× was a separate 12-prompt development comparison. Earlier DFlash plus dynamic 32K draft scores reached 58.83 tokens/s against 52.56 for stock DFlash. A static 16K shortlist got 42.67, compared with 55.65 for the dynamic 16K variant. These were exploratory sequential runs, sensitive to machine load. [Shortlist sweep](results/shortlist.jsonl) · [Early screen](results/screen.jsonl) · [Reduction tuning](results/tiles.jsonl)

The indexed Metal kernel scored eight positions across 32,768 candidates in 2.00 ms, versus 6.71 ms for full scoring of 248,320 rows. Reducing work on the draft head does not remove the full target pass. In a separate [12-request trace](results/trace.json), 69 blocks had median draft time 10.59 ms, verification interval 57.32 ms and sampling time 2.34 ms. The verification interval includes sampling and synchronization. Median GPU command-buffer time and CPU wait for noninitial blocks were 63.21 and 60.46 ms respectively. These intervals overlap and must not be summed.

The independent dense Q4_K and Q6_K kernel was slower overall. Eight-position full output scoring took 44.18 ms versus 6.71 ms on the upstream implementation. The dense override stays off. Each microbenchmark used three warmups and 15 timed synchronous calls per shape. Correctness checked 1,024 evenly spaced rows against a double-accumulation CPU reference over the stored quantized weights. The maximum relative L2 error on the new indexed paths was below 0.000001. The stock layer-zero Q4_K path exceeded the 0.002 tolerance at 4, 8 and 16 positions, reaching 0.00947. The experimental Q4_K kernel uses float scaling and passed. This small test does not establish a model quality difference. [Default dense and indexed data](results/kernels-0.csv) · [Experimental dense data](results/kernels-1.csv)

## Evaluation rules

The synthetic [fixture generator](cases.py) covers writing and short reasoning, small Python functions, tool JSON and document edits. The 40 development and 100 held-out prompts are disjoint. Several templates repeat with different fields. The benchmark measures short completions, with a 96-token cap. The longer original chat edits are separate. No apps are controlled.

Configuration selection uses geometric mean decode throughput over 40 development prompts. The fork selection prefers configurations with at least the reference's number of passed checks. Both binaries and settings are frozen before testing. Three repetitions alternate the two servers in 20-request blocks with randomized request order and a randomized starting arm per round. The harness waits for other local inference jobs, retries detected overlaps and checks for uncached prompts. It takes the median over repetitions for each prompt, then the geometric mean of paired speed ratios. Intervals use 10,000 bootstrap resamples of prompts with replacement. Repeated templates can make these intervals optimistic.

The strict checks use expected JSON, exact edited text, Python syntax tree identity, and a keyword plus word limit for writing. The last check is only a proxy. Supplemental Python examples use a restricted interpreter. Token equality examines complete returned token sequences, including results that failed the task itself. Matching a baseline cannot establish that either answer is correct.

The target is 2.4× against the strongest tuned upstream configuration, with a 1.8× floor, lower overall end-to-end time, no task family over 5% worse and no quality loss. Improvements on the three long edits alone do not qualify.

## Held-out comparison

The frozen comparison was `df7` versus `ng7df7+n6+k=32768+greedy+adapt+split=4`. Each handled 100 prompts three times. The table shows geometric mean decode rates in tokens/s and arithmetic means of per-prompt median request times in milliseconds.

| Group | Stock | Fork | Speed ratio, 95% interval | Stock ms | Fork ms | Token mismatches |
|---|---:|---:|---:|---:|---:|---:|
| All | 52.26 | 59.93 | 1.147× (1.117–1.177) | 1029 | 948 | 9/300 |
| Writing | 25.37 | 28.71 | 1.132× (1.062–1.201) | 1422 | 1282 | 9/75 |
| Code | 53.94 | 61.94 | 1.148× (1.106–1.184) | 576 | 560 | 0/75 |
| Tool | 69.42 | 78.39 | 1.129× (1.075–1.183) | 901 | 834 | 0/75 |
| Edit | 78.54 | 92.56 | 1.179× (1.116–1.249) | 1217 | 1114 | 0/75 |

Stock and fork passed 267 and 270 of 300 strict checks respectively. On the 75 code trials, the supplementary functional check passed 75 and 75. The token cap was reached 0 and 0 times.

Mean prompt processing was 408.8 versus 403.6 ms. Peak sampled process RSS was 3888 versus 3888 MiB. Proposal acceptance was 53.4% versus 56.0% across all measured requests.

Speed target of 2.4× missed. Minimum of 1.8× missed.

The development runs were interrupted by other work on the Mac. The harness waited for active inference jobs and retried detected overlaps. Thermal and background load can still vary, especially between development runs. Use the alternating held-out comparison to estimate the incremental gain.

[Frozen selection](results/validation-lock.json) · [Complete metrics and failed gates](results/validation-summary.json) · [Paired replies and timings](results/validation.jsonl) · [Stock development data](results/devstock.jsonl) · [Fork development data](results/devfork.jsonl)

### Token differences and interruptions

Each engine was internally consistent across three repeats. Nine of 300 paired responses differed, all on the same three writing prompts. The first 13, 8 and 22 tokens matched on writing-17, writing-18 and writing-27 respectively. No differences appeared in code, tool JSON or edits. The three extra passed checks reflect one newsletter response repeated three times. Stock produced 31 words and the fork 28 against a 30-word limit. This does not establish a general quality improvement.

In [post-test replays](results/diagnostics.json), adaptive scheduling alone reproduced all three fork answers. With scheduling fixed, the shortlist, greedy verifier and reduction tuning combined matched stock DFlash on all three. Plain decoding agreed with stock DFlash once and the fork twice. Changing the schedule can change verification batch shapes. The replays isolate the setting associated with the divergence, without establishing its precise floating-point cause. These replays were excluded from selection and speed estimates.

The first 320 requests were preserved when the benchmark paused for a resident Paws server. The resumed runner checked the frozen configuration, binary hashes and recorded request order. The last 280 requests allowed idle Paws residency, with process CPU-time checks before and after each request to detect overlapping inference. Two sleep interruptions were detected and retried. The monitor cannot rule out every competing GPU workload.
