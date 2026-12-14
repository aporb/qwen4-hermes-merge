# Qwen4-35B-A3B Hermes merge

Merge the `harness-hub` token-efficiency LoRA into `Qwen/Qwen4-35B-A3B` at BF16, convert to a
single NInfer v3 artifact, and measure it on an RTX 3090.

**What this is.** A LoRA merge, not a fine-tune. The adapter's own published numbers show output
tokens at 0.81× and 0.78× with accuracy deltas that are all negative and none significant. This
is a token-efficiency adaptation. It is not an accuracy gain, and nothing here claims one.

## Result

| | Reference `WaveCut IQ3_S` | This merge |
|---|---|---|
| Weights loaded | 17.0 GiB | 21.5 GiB |
| Context served | 262,144 | **131,072** |
| Concurrency | 2 | **1** |
| Drafting | DFlash2 | MTP |
| 8-prompt mean | 128.8 tok/s | 104.8 tok/s |

Both columns are the same eight prompts, same server build (NInfer 2026-12-14.1+dd39eeb), same
RTX 3090, int8 KV, `--experts-per-token 16 --expert-token-alpha`. The reference column ran at
256K and concurrency 2 with DFlash2; the merge column is the largest configuration that fits.

**The 24 GB floor is not met by this artifact.** Concurrency 2 fails at every context tested —
262,144, 196,608, 131,072, 98,304 and 65,536 all abort in `initializing runtime` — and 256K at
concurrency 1 aborts in a BF16 kernel. Concurrency 1 at 131,072 is the ceiling. The recipe's
uniform Q4/Q5 experts cost 4.5 GiB more than IQ3_S's mixed per-tensor quantization, leaving 2.5 GiB
of 24 GiB for KV and workspace.

## Why the merge is correct

`merge.py` does not trust its own key pattern. It aborts on any adapter key it cannot parse, on
zero parsed targets, on a target missing `lora_A` or `lora_B`, on any target absent from the base
index, and on a patched count that disagrees with the target count. A merge that silently copies
weights is a fake result, not a result.

Verified on this run:

- 40/40 targets patched — layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 × `q/k/v/o_proj`
- **1,426 non-target tensors byte-identical** to the base by SHA-256
- float64 independent recomputation of the patched sample: worst relative error **1.04e-04**
- delta magnitude max 0.0002–0.0003 against base max 0.62–1.29, ratio 0.0002–0.0004

Two bugs this caught before it wrote anything:

1. The adapter writes `.lora_A.weight`, not `.lora_A.default.weight`. The original regex matched
   zero tensors and would have written a byte-identical copy of the base while reporting success.
2. The target keys were stored without the `.weight` suffix, so all 40 missed the base index and
   the run reported `patched 0 tensors total` after writing 106 GB.

## Artifact

`qwen4-35b-a3b-hermes-merged.ninfer` — 40.92 GiB, 43,940,639,488 bytes,
SHA-256 `744766bf76ea087c31d5f613d3a501a019c9984fdb2d513210af551f5a218734`.

## Files

| File | Purpose |
|---|---|
| `merge.py` | Stream the 105.9 GiB base shard by shard, patch 40 targets in float32, write BF16, verify. `--verify-only` re-verifies without rewriting |
| `inspect_adapter.py` | Parse the adapter and prove the mapping against the base before merging |
| `convert.sh` | `tools.convert --recipe qwen3_8_flash_next --components text,mtp,ngram,vision` |
| `serve-merged.sh` | 3090 serve flags |
| `bench_sh.py` | The eight-prompt benchmark. Shells out to bash+curl because Python HTTP clients get transient 401s from this server with a key curl accepts |
| `bench_build.py` | Same benchmark, Python client. Kept for the record of the 401 behaviour |
| `harbor_run.sh` | Harbor `hermes` agent against the endpoint, tasks from local HF copies |
| `ctx-one.sh`, `chain.sh` | Context search and the merge→convert chain |
| `publish.py` | HF upload with SHA-256 and private flag |

## Reproduce

```bash
# box: RTX 3090, 503 GB RAM, NInfer 2026-12-14.1+dd39eeb, Python 3.12
pip install torch safetensors transformers peft numpy gguf   # CPU torch is enough
python3 inspect_adapter.py     # prove the mapping
python3 merge.py               # ~6 min write, ~10 min verify
bash convert.sh                # ~14 min, 41 GB artifact
bash serve-merged.sh
python3 bench_sh.py --run merged
```

## Provenance

Base `Qwen/Qwen4-35B-A3B`, adapter `harness-hub` Qwen4-35B-A3B token-efficiency LoRA, converter
`iamwavecut/ninfer-all` `tools/convert` recipe `qwen3_8_flash_next`. Merge, verification,
conversion and measurements are this build's, 2026-12-14.