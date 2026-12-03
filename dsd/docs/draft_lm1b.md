# Draft-state diffusion on LM1B: uniform vs spiked drafts

Experiment on branch `draft-lm1b`. How to run it: `../../AGENTS.md`. Code: `dsd/draft_state.py`,
`dsd/train_draft_state.py`, `dsd/lm1b_data.py`, `dsd/data_sources.py`, `scripts/eval_lm1b.py`.

## Question

Does adding a visible draft stage between "final" and "mask" help a masked-diffusion LM? Here the
drafts come from a fixed kernel with no teacher, so the network sees a tentative token before it
commits. Two arms, differing only in the draft kernel
`K(d|x) = p·1[d=x] + (1-p)/(V-1)·1[d≠x]`:

| arm | config | p = P(d = x) | credit H(d\|x) per token |
|---|---|---|---|
| uniform | `configs/draft_lm1b_uniform.yaml` | 1/V ≈ 3.3e-5 | log V = 10.326 nats |
| spiked | `configs/draft_lm1b_spike_half.yaml` | 0.5 | ln 2 + 0.5·ln(V−1) = 5.856 nats |

The comparison point is MDLM's **published** LM1B result (literature-reported, not rerun here):
test PPL ≤ 27.04 after 1M steps × 512 × 128 (33B tokens), with the same data recipe.

## Model: identical to MDLM except the embedding

- Backbone: MDLM `model=small` DiT (12 layers, hidden 768, 12 heads, cond_dim 128, dropout 0.1).
  Time conditioning is off, as in MDLM.
- Input embedding: **2V+1 = 61,045 rows**. Ids 0..V−1 are finals, V..2V−1 are drafts (the draft of
  v is V+v), and 2V is the mask. Upstream MDLM on LM1B uses BERT's own `[MASK]` (id 103) as its mask,
  so its embedding has V rows. Here id 103 is an ordinary class, as it is in the data (it never
  occurs in LM1B text).
- One shared V-way output head. At a mask it is read as the proposal p(d_i | z_t), at a draft as
  the review p(x_i | z_t). Finals are never scored.
- Parameter count: 162,734,650, against 139,292,986 for an upstream-equivalent MDLM DiT small. The
  difference is (V+1)·768 = 23,441,664, all in the embedding. The output head (V wide) has the same
  shape as upstream's; upstream forces the [MASK] logit to −∞.

## Process and objective (continuous time)

Each position moves final → draft → mask. The draft value `d_i ~ K(·|x_i)` is drawn once per
sequence. Stage marginals:

    α(t) = (1−t)²,  β(t) = 2t(1−t),  m(t) = t²        (exact endpoints at t = 0 and t = 1)

The exact reverse rates are M→D at 2/t (target d_i) and D→F at 1/t (target x_i). With exact stage
rates, the stage terms cancel (outline Eq. 10), leaving

    L(x,d) = E_t E_{z_t} Σ_i [ 1[M]·(2/t)·(−log p(d_i|z_t)) + 1[D]·(1/t)·(−log p(x_i|z_t)) ]

Training uses MDLM's time sampling: antithetic, t ∈ [1e-3, 1].

**Reported bound** `B = E_d L − H(d|x)`. This is the outline's draft-entropy correction (Eq. 12–13)
with a uniform π̃. Without a teacher there is no partition A, so `I(A;d|x) = 0` and B is the fully
marginal NELBO. The credit does not depend on θ, so training optimises the uncorrected L.

Consistency checks, all tested in `tests/test_draft_state.py`:

- `∫ m(t)·2/t dt = ∫ β(t)/t dt = 1`: every token is proposed once and reviewed once in
  expectation.
- In the uniform arm the optimal proposal is uniform, so the mask term equals the credit (log V)
  exactly. **On the cluster, the uniform arm's logged training `mask_term` should approach about
  10.34 nats** (ln V × (1 + 1e-3), because training samples t ≥ 1e-3).

Held-out bounds sample t from (0, 1] with no eps truncation (`DraftState.sample_eval_t`). Both
integrands are bounded, so the estimate covers the full integral. Truncating at eps = 1e-3 would
add about eps × mask term, roughly +1% PPL in the uniform arm.

Padding follows MDLM `data=lm1b`. Pad positions are noised and fed to the network but carry no loss
and no credit. The loss is the sum over non-pad tokens divided by their count, and test PPL is
token-weighted over non-pad tokens, including [CLS]/[SEP], as upstream.

## Sampler (`draft_state.sample`, exactly NFE calls, NFE ≥ 2)

The sampler uses a uniform grid from 1 to 0. Between t and s the exact per-position stage
posterior is:

- from M: stay `s²/t²`, go to D with `2s(t−s)/t²`, go to F with `(t−s)²/t²`;
- from D: stay `s/t`, go to F with `(t−s)/t`.

Each position makes at most one transition per step. The two-jump M→F mass is folded into M→D,
because in the uniform arm the proposal head carries no information about x, so a token must be
reviewed before it becomes final. In the second-to-last step every remaining mask becomes a draft,
and the last step (s = 0) finalises all drafts. Probabilities and draws are float64.

## Data (MDLM `data=lm1b`, verified in upstream `configs/data/lm1b.yaml` and `dataloader.py`)

- Source: statmt.org r13output tarball (sha256 pinned), the same files the HF `lm1b` builder reads.
  Train is `news.en-*` (30,301,028 sentences); test is `news.en.heldout-*` (306,688). The HF
  parquet mirror `dvruette/lm1b` is a fallback.
- Preprocessing: upstream's `lm1b_detokenizer`, then bert-base-uncased with
  `add_special_tokens, padding='max_length', truncation, max_length=128`, one sentence per example
  (`wrap: False`).
- Batches are random sentences drawn with replacement. Upstream uses shuffled epochs; this is a
  minor deviation.

## Deviations from MDLM, and choices to know about

| Topic | MDLM | Here |
|---|---|---|
| Held-out split | validates on **test** every 10k steps, `checkpoint_monitor` keeps best val | monitor curve on a fixed 10k-sentence test subset, **no selection**; the report uses the last-step EMA weights (`final.pt`) on the full test split |
| Tokenizer impl | `BertTokenizer` (slow) | `BertTokenizerFast`, checked against the pure-Python one (`BertTokenizerLegacy` under transformers ≥ 5) on 2,000 sentences per split (mismatches recorded in `manifest.json`) |
| Mask id | BERT `[MASK]` = 103, embedding V rows | separate mask id 2V, embedding 2V+1 rows |
| Held-out t | t ∈ [1e-3, 1] (bias of about −eps·CE for the log-linear schedule) | t ∈ (0, 1], unbiased |
| Optimizer / schedule / EMA / clip / bf16 / batch / steps | AdamW 3e-4, constant after 2500 warmup, EMA 0.9999, clip 1, bf16, 512, 1M | same (single GPU, no gradient accumulation) |
| Attention | flash-attn | SDPA (ported backbone, see `dsd/README.md`) |
| Process | 2-state, log-linear schedule | 3-state, α/β/m above |

`*_nelbo_bpc` keys written by the generic training loop hold **bits per token** of B on LM1B.
PPL is in `test_extra.ppl` of `report.json` and in `results/lm1b/<arm>.json`.

## Status

Unit tests and a CPU smoke run (train → `final.pt` → eval) pass. No GPU run has been made; the
throughput and memory at batch 512 on a B200 are not yet measured.
