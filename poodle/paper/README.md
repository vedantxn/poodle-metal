# Prompt-derived drafts and DFlash on Apple Silicon

The manuscript is an independent preprint. It has no arXiv identifier. The paper source archive contains the self-contained LaTeX files and three vector figures. The separate replication archive adds the native engine patches, scripts, model preparation instructions and measurements. Neither archive contains model weights.

## Rebuild the paper

With TeX Live or Tectonic, compile the file `poodle-metal.tex` in its directory. The tables come from `numbers.tex`. All three plots are PDF vector graphics.

~~~sh
tectonic poodle-metal.tex
~~~

## Verify the data

Run these commands from the replication archive root or the root of the fork with Python 3.11 or newer. The offline check requires only the standard library. Run without Python's optimization flag to keep assertions enabled.

~~~sh
python3 poodle/v5_report.py poodle/results/v5 > checked.json
python3 poodle/v5_transfer.py poodle/results/v5/transfer.json
python3 poodle/v4_report.py poodle/results/v4 > checked-v4.json
~~~

The report verifies all scheduled prompts, the three engine identities, cache flags, token counts, timings and grading. It recomputes the paired metrics and identifies mismatches. For example, in `checked.json`, see `combined.all.v5.vs_stock.predicted_per_second` for the primary estimate and interval. The separate V4 comparison and supplemental probes do not enter that estimate. Recreate the PDF figures and numeric macros from the completed V5 archive with ReportLab 5.1.3 and Python 3.12.

~~~sh
uv run --no-project --python 3.12 --with reportlab==5.1.3 poodle/paper/measurements.py
cd poodle/paper
tectonic poodle-metal.tex
~~~

## Build the native implementation from the replication archive

Use an Apple Silicon Mac, Xcode Command Line Tools, Git and uv. Start in the extracted archive root. The patch sequence builds V4 first, then V5. The provided patches reproduce the native files under common, ggml, src and tools/server from the upstream revision below.

~~~sh
git clone https://github.com/ggml-org/llama.cpp.git engine
cd engine
git checkout --detach 3e09b6332076c062356d4fd3201247cb2d2b8d7d
cp -R ../poodle .
uv venv --python 3.11
export PATH="$PWD/.venv/bin:$PATH"
uv pip install -r poodle/requirements.txt
bash poodle/build-stock.sh
git apply ../native-v4.patch
bash poodle/build.sh
mkdir -p .lab/v5
cp build-metal/bin/llama-server .lab/v5/v4
git apply ../native-v5.patch
bash poodle/build.sh
bash poodle/test.sh
~~~

Obtain the Q4_K_M GGUF from [the pinned target distribution](https://huggingface.co/mradermacher/Underdog-Poodle-4B-GGUF/tree/77febe894cf5c1efba5558cbd406202690bb8a8c). The preparation command downloads tokenizer assets and the official [DFlash drafter](https://huggingface.co/LoyalAI/Underdog-Poodle-4B-DFlash) and converts the latter to Q8_0. The full target and draft digests are in `poodle/results/v5/lock.json`.

~~~sh
export MODEL="/path/to/Underdog-Poodle-4B.Q4_K_M.gguf"
python poodle/prepare_draft.py
python poodle/run.py --mode v5 'Output one JSON object, in order. team="Cobalt", seats=6, available=true.'
~~~

See `poodle/V5.md` for the exact timing protocol. The original runner checks binary hashes against the preceding archive. Compiler versions and build metadata can change executable digests. A rebuild with different hashes is a new experiment. Keep the original archive and hashes intact. The scripts for a new measurement use a separate local manifest.

## Files

- `poodle/results/v5/validation.jsonl` contains the 1,800 main requests. Each row records the case, split, repetition, variant, token sequence, text, stop reason and timings. Prompt definitions appear in `poodle/cases.py` and `poodle/fresh.py`.
- `poodle/results/v5/development.jsonl` contains the 40-prompt screening comparison. It is excluded from the main table.
- `poodle/results/v5/probes.json` and `transfer.json` contain wording and format diagnostics. They include the prompts and individual completions.
- `poodle/results/v4/metal.json` contains the kernel comparison. The previous lock files are included for provenance.
- The two patches modify the MIT-licensed llama.cpp source. See LICENSE. Third-party software and model weights retain their own licenses.

## Time a locally rebuilt engine

The following commands validate both model digests and the 1,800-request schedule, then start an independent comparison. The runner fingerprints the three local binaries and records an independent lock in a timestamped folder under .lab. Keep the Mac plugged in. Use only the check command if you wish to verify the setup without running inference.

~~~sh
python poodle/replicate.py --check-only
caffeinate -is python poodle/replicate.py
~~~
