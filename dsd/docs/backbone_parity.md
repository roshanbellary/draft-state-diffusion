# Backbone parity against the released MDLM weights

Checked 2026-11-11. **Verdict: the ported DiT in `dsd/dit.py` computes the same function as upstream
MDLM's `models/dit.py` on the released OpenWebText checkpoint.** No bug was found and `dit.py` was not
changed.

Three independent lines of evidence agree: direct logit comparison, perplexity on real text, and
deliberately altered attention conventions.

## Setup

- **Checkpoint:** `kuleshov-group/mdlm-owt` from Hugging Face, a single `model.safetensors`
  (678,522,728 bytes, SHA-256 matching the LFS oid). 131 fp32 tensors under the prefix `backbone.`:
  130 parameters plus the `rotary_emb.inv_freq` buffer. `config.json`: vocab 50258, length 1024,
  12 blocks, 12 heads, `cond_dim` 128, `time_conditioning: false`.
- **Load:** strict `load_state_dict` into `DiT(DiTConfig.small(vocab_size=50258))` via
  `map_upstream_state_dict`, with no missing, unexpected or shape-mismatched keys (169,627,218
  parameters). The mapping helper needed no change.
- **Text:** the last 2,000 documents of the last OpenWebText parquet shard
  (`Skylion007/openwebtext`), GPT-2 BPE, wrapped as `[BOS] + 1022 tokens + [EOS]` blocks as upstream does.
- **Run:** CPU, fp32, 16 cores, about 6 minutes, as a batch job. Do not run this on the login node:
  it needs roughly 20 GB of RAM at `--batch-size 16` (estimated), well over the per-user memory cap there.

## 1. Direct logit parity

Upstream's unmodified `models/dit.py` was run with only `flash_attn` replaced by an in-memory stub
(rotary written from the flash-attn 2.5.6 kernel source, the version upstream pins; attention as an
explicit softmax(qkᵀ/√d)v) and with real `einops`, so upstream's own q/k/v unpacking is used.

| Case | Max abs logit diff | Max \|logit\| | Max log-prob diff | Argmax agreement |
|---|---|---|---|---|
| text, mask 0.1, sigma 0 | 2.7e-5 | 79.0 | 4.0e-5 | 100% |
| text, mask 0.5, sigma 0 | 2.5e-5 | 78.6 | 3.6e-5 | 100% |
| text, mask 0.9, sigma 0 | 1.6e-5 | 77.2 | 2.5e-5 | 100% |
| text, mask 1.0, sigma 0 | 4.3e-6 | 13.8 | 4.2e-6 | 100% |
| text, mask 0.5, sigma (0.3, 2.0) | 3.1e-5 | 78.4 | 5.5e-5 | 100% |
| uniform random ids, sigma 0 | 2.1e-5 | 22.1 | 2.4e-5 | 100% |
| text, length 64, mask 0.5 | 3.2e-5 | 76.9 | 4.1e-5 | 100% |
| text, length 333, mask 0.5 | 2.9e-5 | 77.8 | 3.3e-5 | 100% |

## 2. Language-model behaviour with the released weights

**NELBO** (`dsd.mdlm.estimate_nelbo_bpc`, 256 blocks, 262,144 tokens, time conditioning off):
3.176 nats per token, perplexity **23.95**. Upstream reports about 23. The estimate is coarse:
standard error 0.116 nats, so ±2 SE is perplexity 19.0 to 30.2.

**Masked-token prediction** (32 blocks):

| Mask rate | Cross-entropy (nats) | Top-1 accuracy |
|---|---|---|
| 0.05 | 1.092 | 0.740 |
| 0.15 | 1.243 | 0.713 |
| 0.30 | 1.701 | 0.638 |
| 0.50 | 2.567 | 0.507 |
| 0.70 | 3.958 | 0.330 |
| 0.90 | 5.845 | 0.132 |
| 0.99 | 7.134 | 0.053 |

## 3. Altered attention conventions

Mask rate 0.5, 8 blocks. The variant harness with default settings reproduces the port's logits exactly.

| Variant | Cross-entropy (nats) | Top-1 accuracy |
|---|---|---|
| **port as implemented** | **2.376** | **0.533** |
| rotary base 1e5 | 2.615 | 0.496 |
| rotary base 1e3 | 4.509 | 0.319 |
| reversed rotation direction | 6.449 | 0.122 |
| attention scale 1/d instead of 1/√d | 7.391 | 0.031 |
| no rotary | 7.613 | 0.050 |
| rotary also on v | 7.636 | 0.081 |
| interleaved pairs (2m, 2m+1) | 7.664 | 0.048 |
| slots read as (k, q, v) | 8.088 | 0.031 |
| slots read as (q, v, k) | 10.620 | 0.000 |
| slots read as (v, k, q) | 11.586 | 0.019 |

The implemented convention is the best of all tested. A base of 1e5 degrades only mildly, so this
functional check alone would not pin the base; the logit parity does.

## 4. Position diagnostics (mask rate 0.5)

- **Offset invariance:** shifting all positions by 1, 37 or 1000 changes logits by at most 9.4e-4
  (logits up to 78), as expected for rotary embeddings.
- **By position quartile:** cross-entropy 2.40 / 2.37 / 2.31 / 2.43 nats, with no positional breakdown.
- **Order matters:** with positions permuted, cross-entropy rises to 7.99 nats, above the unigram
  entropy of 6.43, so the model is using position.
- **Short context:** first 128 tokens only, 2.67 nats.

## Not covered

- bf16 and GPU behaviour. Upstream casts the rotary cos/sin tables to bf16 in training, so fp32
  inference sees slightly different tables than training did.
- The real flash_attn CUDA kernel; the comparison uses a stub written from its source.
- The 27-class text8 output head.
- Time-conditioned operation with trained weights: the checkpoint was trained with sigma zeroed, so
  the nonzero-sigma case tests code-path parity only.
- `load_upstream_ema_shadow` and Lightning `.ckpt` loading; the release has no separate EMA list.
- Whether the evaluation documents are held out: upstream holds out the last 100k documents, and
  these are held out only if the parquet order matches upstream's dataset order.

## Rerunning

`scripts/parity_check.py` is rerunnable and takes the checkpoint with `--ckpt`; see its `--help`. It
needs the checkpoint, tokenized evaluation blocks, a copy of upstream's `models/dit.py` and `einops`
on disk (compute nodes may have no internet). `tiktoken` is needed only to tokenize new text and is
imported only inside the script. Run it as a CPU batch job.
