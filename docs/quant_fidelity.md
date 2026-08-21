# Exact KL + PPL quantization fidelity benchmark

`tools/quant_fidelity.py` compares MLX quantized checkpoints against a higher-precision reference and writes both JSON and a compact Markdown size/quality table.

The defaults intentionally follow the public Qwen3.8 protocol in `avlp12/qwen38_alis_mlx`:

- **KL:** teacher-forced, non-overlapping `ctx=2048` windows, full-vocabulary `KL(reference || target)`, no top-k approximation, Top-1 agreement, 512-token block SEM.
- **PPL:** teacher-forced strided scoring with `ctx=2048`, `stride=1024`; only the newly covered suffix is scored, so every next token is counted once.
- **Paired comparison:** reference and target use the exact same token sequence. Token SHA-256 values are recorded.
- **Quality-loss percentage:** `ΔPPL % = (target_ppl / reference_ppl - 1) * 100`.

The tool additionally reports p95/p99/max KL, Top-1 flip rate, paired delta-NLL confidence intervals, local base/sidecar/total weight size, and a size-vs-KL Pareto status.

## Corpus layout

Prepare UTF-8 files such as:

```text
eval_corpus/
  en.txt
  ko.txt
  code.txt
```

The default slices are `en,ko,code`. Use `--slices en,code` if needed.

For direct comparison with the published Qwen3.8 numbers, construct the corpus the same way as `avlp12/qwen38_alis_mlx/harness/build_eval_corpus.py`:

- English: first 150,000 characters of WikiText-2 raw test.
- Korean: the author's Korean-Wikipedia raw dump from byte offset 40,000,000, filtering short lines, first 60,000 characters.
- Code: the listed CPython standard-library files with the same per-file cap, first 130,000 characters total.

The Korean source dump is not bundled here, so byte-for-byte reproduction requires the same source. The recorded token hashes make mismatches explicit.

## Example: Qwen3.8 AXQ / oQe / Q6 comparison

```bash
python tools/quant_fidelity.py \
  --ref /path/to/Qwen3.8-27B-BF16 \
  --target axq4=/path/to/AX-Qwen3.8-27B-MLX-AXQ-4bit-MTP \
  --target axq6=/path/to/AX-Qwen3.8-27B-MLX-AXQ-6bit-MTP \
  --target oq4e=/path/to/Qwen3.8-27B-oQ4e-mtp \
  --target q6=/path/to/Qwen3.8-27B-6bit \
  --corpus-dir /path/to/eval_corpus \
  --out results/qwen38-fidelity.json
```

It produces:

```text
results/qwen38-fidelity.json
results/qwen38-fidelity.md
```

The Markdown summary contains:

```text
Model | Total GiB | Exact KL | ΔPPL % | Top-1 agree | Pareto
```

`Total GiB` includes local MTP/draft/DFlash safetensor sidecars when present. Those sidecars add deployment size but do not change the base model's teacher-forced logits.

## FP32 mode

By default the KL path reproduces the implementation detail in `avlp12/qwen38_alis_mlx/harness/kl_eval.py`: normalization happens in the model output dtype, then log-probabilities are cast to FP32.

Use `--strict-fp32-kl` to cast logits to FP32 before `logsumexp`. Do not mix default and strict-FP32 runs in the same published comparison.

## Memory

Exact full-vocabulary KL requires the reference and one target to be resident together plus the current full-vocabulary activations. Qwen3.8-27B BF16 plus an 18–21 GiB target can be tight on 96 GB unified memory; 128 GB is the safer class.

PPL is lighter. The reference strided NLL is computed once and reused for all targets.

If exact KL does not fit, do not silently replace it with top-k KL and call the result equivalent.

## Interpreting results

For the goal “lowest quality loss at the smallest deployable size”, rank primarily by:

1. **Exact KL** — lower means the full predictive distribution is closer to BF16.
2. **ΔPPL %** — lower is better and is the easiest percentage to read.
3. **Total GiB** — includes speculative sidecars used in real deployment.
4. **Top-1 agreement** — useful sanity check, but less sensitive than KL.

A row marked `dominated` is both no smaller and no better in KL than another measured row.

## Provenance

The protocol and statistical choices are adapted from the MIT-licensed `avlp12/qwen38_alis_mlx` harness, especially `harness/kl_eval.py`, `harness/ppl_eval.py`, and `harness/compare_ppl.py`.
