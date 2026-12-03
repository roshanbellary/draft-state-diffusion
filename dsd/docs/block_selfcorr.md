# Exact self-correction for block diffusion (branch `block-selfcorr`)

Idea 5 of the slate: draft K versions of a block quickly with large-block diffusion, score them
with the AR mode (block size 1) of the same network, and resample one with weights that make the
result a sample from the AR mode. Code: `dsd/selfcorr.py` (samplers), `dsd/block_lm.py` (KV cache,
draft and AR modes), `dsd/blockdit.py` (model and checkpoint registry). Evaluation:
`scripts/eval_selfcorr.py`. Tests: `tests/test_selfcorr.py`.

## Method

For a block x of L′ tokens after the clean prefix c, the target is the AR mode of the network,
p_AR(x | c) = ∏ᵢ p(xᵢ | c, x₍<ᵢ₎) with the mask id excluded. It is normalized. The drafter's
marginal q(x) sums over reveal orders and is intractable, so the weight is defined on the whole
drafting trajectory τ (which positions were revealed at which step, and the tokens drawn there):

    w(τ) = p_AR(x | c) · r(τ | x) / q(τ)        E_q[w f(x)] = E_{p_AR}[f(x)]   for any normalized r

* **Ancestral reveals** (MDLM / BlockGen sampler): each masked position is revealed with probability
  (α_s − α_t)/(1 − α_t), independently of the tokens. Take r = that same position process; the
  position terms cancel and log w = log p_AR(x) − Σᵢ log p_θ(xᵢ | state when i was revealed).
  The reveal positions are already random, so no extra position sampler is needed.
* **Plackett–Luce reveals** (confidence-ordered unmasking made stochastic): n_k positions per step,
  chosen in order by Gumbel-top-k on log max-probability / τ_pos; r = the same schedule with a
  uniformly random order. Both position terms are kept.
* **Naive weights** (ablation): q(τ) replaced by ∏ᵢ p_θ(xᵢ | all-mask block). Biased.

Selection among K drafts: SNIS (resample ∝ w), independent MH (chain over the K drafts, accept with
min(1, w_new/w_cur)), best-of-K by p_AR (heuristic), or none (= the plain drafter). The chosen block
is committed and its keys/values enter the cache in the next block's first draft call.

Cost per block: `steps` drafting calls on K rows in parallel + 1 AR-mode call (one pass, 2L′ query
tokens: the block and one mask query per position). Sequential NFE = steps + 1; compute ≈ K×.

Exactness is per block: with K → ∞ each block is drawn from p_AR(· | c), so the sequence is drawn
from the AR mode. With finite K, SNIS is biased toward the drafter by O(1/K) and IMH by its
starting point (candidate 0, every block).

* The drafter must cover the target's support, so a nucleus on the drafter is refused for SNIS/IMH
  (`--top-p` < 1 raises); a nucleus goes on the target (`--target-top-p`). Drafter temperature is
  fine: q(τ) uses the distribution actually sampled.
* Position 0 is fixed to BOS for every method (data blocks start with it; BD3-LM's sampler does
  the same). In the first block it is context: it adds nothing to q, r or p_AR.

## Models and data (released checkpoints; nothing is retrained)

All are OpenWebText, GPT-2 tokenizer, length 1024, 12 × 768 DiT, 1M steps. Revisions are pinned in
`dsd/blockdit.py`.

| name | role | source |
|---|---|---|
| `blockgen-multi16` | **main model**: drafter (block 16) and target (block 1) in one network; trained 5% block 1, 95% block 16, shared clean KV cache | `jdeschena/blockgen` `blockgen/multi_block_size/16/owt/0.05_0.95/absorb` |
| `blockgen-multi16-uw` | block sizes 1, 2, 4, 8, 16 at 20% each: one network for the ESS-vs-block-size sweep | `…/multi_block_size/16/owt/uniform/absorb` |
| `blockgen-single16` | traditional block diffusion, BlockGen code base | `…/single_block_size/16/owt/absorb` |
| `bd3lm-4`, `bd3lm-8`, `bd3lm-16` | traditional block diffusion (BD3-LM), no AR mode | `kuleshov-group/bd3lm-owt-block_size{4,8,16}` |
| `blockgen-ar` | traditional AR, same data and architecture (causal) | `jdeschena/blockgen` `baselines/owt/ar` |

Data: OpenWebText as in MDLM / BD3-LM / BlockGen (`train[:-100000]`, validation = last 100,000
documents, `[BOS] … [EOS]` blocks of 1024 with wrapping). `dsd/owt_data.py` already prepares it
from `Skylion007/openwebtext`; BlockGen used its mirror `jdeschena/openwebtext`, which has the same
documents in the same order (checked at offsets 0, 4,000,000 and 8,013,768). The validation split is
used for MAUVE references and for the AR-mode perplexity sanity check; sampling is unconditional.
For a small disk: `python -m dsd.owt_data --out-dir data/owt_sliver --sliver-docs 2000` (last
parquet file only, about 300 MB transient, 4 MB kept).

`blockdit.py` is our implementation, not a copy: the BlockGen repository has no license file. Its
layers are the MDLM DiT layers already ported in `dit.py`; the parameter names equal upstream's, so
the safetensors load strictly. `scripts/parity_blockgen.py` compares logits with the upstream
BlockGen code (fetched at a pinned commit, not vendored) and BD3-LM's own HF modeling code.

## Baselines

| baseline | how | notes |
|---|---|---|
| AR | `--method ar --drafter blockgen-ar`; also `--drafter blockgen-multi16` (its block-1 mode = the target) | released checkpoints |
| block diffusion | `--method block` with `blockgen-multi16`, `blockgen-single16`, `bd3lm-{4,8,16}` | released checkpoints under BlockGen's ancestral sampler (linspace schedule, no first-hitting, no nucleus). For BD3-LM this is not the BD3-LM paper's protocol: label it "BD3-LM weights, BlockGen sampler" |
| S2D2 | `--method s2d2 --drafter blockgen-multi16` | training-free; re-implemented on the same network (its code targets SDAR/LLaDA2/Fast-dLLM v2, no OWT model): draft, verify the first mask span with block size 1, accept min(1, p_AR/p_draft), residual resample, top up to the step budget by confidence. Routing policy: verify whenever the first mask span has ≥ `--s2d2-min-span` tokens (per sample; default 1 = always). The verifier uses the drafter's temperature/top-p, as the reference. The reference's extra store-KV pass per block is folded into the next call, as for every method |
| BlockGen ARPC | upstream code and checkpoint (`scripts/sample/owt/blockgen_absorb_ar_then_arpc.sh`) on GPU | needs `flash_attn`, Lightning, Hydra (their env) |
| EDLM-style external AR | `--method selfcorr --target blockgen-ar`: block-level SNIS with an AR model as the target | EDLM releases no checkpoint; this is the closest same-data analogue, not EDLM itself |
| MDLM / ReMDM | E0 results of the OWT slate (`results/owt/{mdlm,remdm}`) | full-sequence models; E0 used nucleus p = 0.9: compare with `--top-p 0.9` for block/AR/S2D2 and `--target-top-p 0.9` for selfcorr |

## Experiment grid (GPU)

* Main: `blockgen-multi16`, L′ = 16, steps ∈ {1, 2, 4, 8, 16} per block, K ∈ {2, 4, 8, 16},
  select ∈ {snis, imh}; plus `block`, `s2d2`, `ar` at matched sequential NFE.
* Ablations: `--weight naive`; `--select argmax_ar`; `--position-rule plackett_luce`;
  `--target blockgen-ar`.
* ESS vs block size: `blockgen-multi16-uw`, L′ ∈ {2, 4, 8, 16}, K = 8.
* Metrics: gen-PPL (GPT-2 Large) with entropy vs sequential NFE and wall-clock; ESS/K and IMH
  acceptance vs block size; NLL of samples under the AR mode (a diagnostic only: it is the
  selfcorr target, so it favours selfcorr and best-of-K by construction).
* Sampling defaults follow BlockGen (temperature 1, no nucleus, 1,024 tokens, unconditional).

## CPU check (done before any GPU job)

`pytest tests/test_selfcorr.py` (tiny model, enumeration and Monte Carlo against exact p_AR) and,
with the released weights, `scripts/parity_blockgen.py`, the AR-mode perplexity of
`blockgen-multi16` and `blockgen-ar` on the sliver, and one short run of each method
(`--seq-len 64`). On CPU the parity script uses a pure-torch stand-in for `flash_attn`, so the
rotary convention is checked independently only by re-running it on a GPU node (the `check` stage
of `scripts/selfcorr_grid.sh`).

Reviewed before the CPU run by an independent agent (2026-11-30): no blocker; its should-fix
items (drafter nucleus, batched scoring, parity coverage, test power, S2D2 verifier transform,
BOS at position 0, sliver overwrite guard) are fixed.
