# Teacher-draft model fine-tuned from an MDLM checkpoint

Code for experiments E1 and E2 of `brainstorming/10-openwebtext-experiment-slate.md`.
The formulation is the outline's (`brainstorming/02-method.md`); this note records how it is
implemented, where it departs from the outline, and what was checked.

| path | role |
|---|---|
| `dsd/teacher_draft.py` | arms, draft kernels, loss, bound, sampler, checkpoint readers |
| `dsd/train_teacher_draft.py` | training CLI on the shared loop of `dsd/train_mdlm.py` |
| `dsd/draft_diagnostics.py` | W→C / C→W / net repair, self drafts, errors in final context |
| `configs/td_owt_*.yaml`, `configs/td_smoke.yaml` | the four OpenWebText arms; a CPU smoke config |
| `scripts/check_step0.py` | step-0 equivalence and step-0 bounds on real MDLM weights |
| `scripts/bench_teacher_draft.py`, `slurm/bench_teacher_draft.sbatch` | cost per step relative to the MDLM control |
| `enumeration/ct_enum.py`, `ct_checks.py`, `test_ct_enumeration.py` | exact checks of the continuous-time process |
| `tests/test_teacher_draft.py` | unit tests, the enumeration cross-check, the training smoke test |

## Arms

All arms are one module with one loss scale, one data path and one optimizer setup.

| arm (`model.arm`, `model.draft_source`) | what it is | new parameters |
|---|---|---|
| `visible`, `teacher` | proposed method | 2·hidden + 1 (1,537) |
| `hidden`, `teacher` | H1 control: draft status not visible to the network | 1 |
| `visible`, `uniform` | H3 control: wrong drafts uniform over the other tokens | 1,537 |
| `mdlm` | E1 matched control: plain MDLM continued from the same checkpoint | 0 |

The draft-state arms keep the checkpoint's single output head, so every arm is parameter-matched to
the MDLM control (the fairness rule in `04-experiment-plan.md` asks for a parameter-matched MDLM).

## Decisions

**Continuous time, not the outline's finite-step process.** The process is the one already in
`dsd/draft_state.py`: stage marginals α = (1−t)², β = 2t(1−t), m = t², reverse rates 2/t and 1/t.
Reasons: the source MDLM is a continuous-time model without time conditioning, so one fine-tuned
model serves every step count (the outline needs a separate model per N); the loss, estimator and
sampler were already tested; and the bound is verified for this process in `enumeration/ct_*`.
The outline's finite-step statements stay verified by `enumeration/checks.py`.

**One shared head, no separate review projection.** The head read at a mask is the proposal, read at
a draft it is the review, as in `draft_state.py`. A second head would add 38.6M parameters at GPT-2
vocabulary size and would start as a copy of the first. The review gets one extra learned scalar,
`copy_logit`, added to the logit of the draft's own value (zero at step 0): a direct "keep the draft"
path that the pretrained network does not have, since MDLM never trains outputs at visible tokens.

**Visible arm: zero-gate initialisation.** A draft with value d reads
`E[mask] + gate ⊙ (E[d] − E[mask]) + status`, with `gate` and `status` learned vectors that start at
zero. At step 0 a draft is a mask to the network, so:

- every output equals the source MDLM's on the sequence with drafts masked (bit-identical, tested);
- the proposal starts as the MDLM denoising distribution, and so does the review;
- drafts reuse the trained token embeddings; no new embedding rows.

`gate`, `status` and `copy_logit` train at `new_param_lr_mult` (default 10) times the schedule's
rate, because at a fine-tuning rate a zero-initialised vector would otherwise take most of the run
to open. This multiplier is a guess and has not been tuned.

**Hidden arm.** Drafts read `E[d]`, exactly as a final token (tested: the trunk's hidden states do
not change when a draft is relabelled final). Transition rules, losses, kernel and the `copy_logit`
are the same as in the visible arm. Consequences to keep in mind when reading H1:

- there is no gate to initialise; at step 0 the network is still the source MDLM function, but it
  treats drafts as trusted context, and its review is the checkpoint's untrained output at a visible
  token. The hidden arm therefore starts from a worse point than the visible arm. This is inherent:
  showing a draft as a mask is itself a status signal.
- the sampler still knows which positions are drafts (it applies the review to them); only the
  network input is status-blind, as `04` specifies.

**Partition: a hash of the sequence, not a fresh random half (departure from the outline).** With a
random partition per draw, the reported bound B exceeds the fully marginal bound by I(A; d | x)
(outline Eq. 14). The outline already notes the gap is zero for a fixed deterministic partition.
Making A a fixed pseudo-random function of the sequence (`model.partition: hash`, the default) keeps
the variety of partitions across sequences and makes H(A | x) = 0, so the gap is exactly zero and
the credit is the exact H(d | x). `partition: random` gives the outline's version. In the toy
enumeration the gap with a random partition is 0.15 nats over two tokens at ρ = 0.3, so it is not
negligible for a perplexity comparison.

**Teacher.** The frozen source MDLM (`teacher`, default `init_from`). Two no-gradient trunk passes
per batch; the head is evaluated only at each pass's masked half, in chunks, so memory does not
scale with batch × length × vocabulary. `π̃_i ∝ 1[v ≠ x_i, v ≠ mask](softmax_i(v) + ε)`, ε = 1e-7.
Corruption indicators are iid Bernoulli(ρ), independent of A. At ρ = 0 the teacher is not run.

**Vocabulary layout** is the checkpoint's: R input rows, W logits, `mask_id`; the mask logit is
forced to −∞ when it is inside the output. Covers upstream MDLM with BERT (mask 103 inside the
vocabulary), with GPT-2 (mask 50257) and this repository's text8 MDLM.

**MDLM control** is upstream MDLM: mask probability (1−1e-3)·t, loss −log p(x_i | z_t)/t (tested
equal to `dsd.mdlm.MDLM` with the same weights).

**Sampler.** As `draft_state.sample`: exactly NFE calls, every token is reviewed once before it is
final. Only positions that change in a step are decoded (a dense float64 softmax at length 1024 and
GPT-2 vocabulary would not fit). Optional nucleus `top_p`. Returns each position's first draft.

## Bound

`B = E_u[L(x, u) − H(x, A)] ≥ −log p_θ(x)`, with `H(x, A) = Σ_i [h(ρ) + ρ·H(π̃_i)]`.
`estimate_bound` reports B (`nelbo_nats`, `ppl`), the proposal term, the review term and the
credit, token-weighted over non-pad tokens, with t stratified on (0, 1] (no eps truncation). The
teacher passes on held-out text are part of the variational distribution, not of the model.

For the MDLM control `estimate_bound` is the MDLM NELBO (credit 0) under the same estimator.

## What was verified

Exact enumeration (`enumeration/ct_checks.py`, |V| = 3, L = 1, 2, 3, 10 scenarios, 7,028
assertions, worst relative error 8e-11, which is the finite-difference check; the rest are ≤ 4e-15):

| check | result |
|---|---|
| stage marginals solve the forward equations, exact endpoints, reverse rates 2/t and 1/t | holds |
| the sampler ends all final with total mass 1 (dynamic programming = sum over event orders) | holds |
| the loss as coded (time integral, weights 2/t and 1/t) = NELBO from its definition | holds |
| kernel normalised, P(d_i ≠ x_i) = ρ, Eq. 5 = enumerated entropy | holds |
| NLL ≤ B_marg ≤ B ≤ E_u L for every x, arbitrary and optimal heads | holds |
| E_u L − B_marg = H(d\|x), B − B_marg = I(A;d\|x), zero for uniform / fixed partition / ρ = 0 | holds |
| g* = (1−ρ)q(x_i\|z) + ρE[π̃_i\|z]; optimal heads minimise the loss; L = 1 is tight | holds |
| ρ = 0: status-blind proposal + copy review is masked diffusion (any-order NELBO), exact with true conditionals | holds |

Example (`ct-L2-comp`, dependent data, context-dependent kernel, complementary masking, ρ = 0.3,
optimal heads, nats, data average): NLL 1.928 ≤ B_marg 1.938 ≤ B 2.088 ≤ E_u L 3.551, with
H(d|x) = 1.612 and I(A;d|x) = 0.150. With uniform drafts the optimal model has B_marg = NLL; with
teacher drafts it does not (0.011 nats here): the teacher-draft latent costs a little even at the
optimum.

Implementation against the enumeration (`test_monte_carlo_bound_and_sampler_match_enumeration`):
tiny networks (3 tokens, L = 2) are tabulated and handed to the enumeration code; the Monte-Carlo
loss and credit of `nelbo_terms` agree with the exact values within sampling error, the hashed
partition's credit equals the exact H(d | x, A(x)), and the sampler's law approaches the exact law
of the continuous-time model as NFE grows. Numbers are in the results section below.

Unit tests (`tests/test_teacher_draft.py`): three vocabulary layouts; kernels (wrong fraction = ρ in
both halves, credit = brute-force entropy, wrong draws follow π̃, a prediction never depends on the
position's own token, padding, ρ = 0); step-0 bit-equality; hidden-status invisibility; MDLM arm =
`dsd.mdlm`; loss, padding, bound estimator; sampler (NFE, every token reviewed once, chunking does
not change the draws); diagnostics; checkpoint formats; configs identical apart from the arm; train
→ checkpoint → bound → samples → diagnostics; stop-and-resume reproduces the uninterrupted run.

## Results of the checks on real weights

Job 10726593 (`slurm/bench_teacher_draft.sbatch`, b200-mig90, 5.4 minutes), commit e5f02a3, on the
third-party LM1B MDLM `checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors` (BERT layout).
Raw output: `results/teacher_draft/{step0,bench_*}.json` (gitignored).

**Step-0 equivalence** (`scripts/check_step0.py`, 8 packed test blocks, stages drawn at t = 0.5):

| arm | reference | largest logit difference | bit-identical |
|---|---|---|---|
| visible (gate = 0) | source MDLM on the blocks with drafts masked | 0.0 | yes |
| hidden | source MDLM on the ids with drafts shown as tokens | 0.0 | yes |

**Step-0 bounds** on 2,048 packed LM1B test blocks, 2 draws each, ρ = 0.25, nats per token:

| arm at step 0 | B | proposal | review | credit |
|---|---|---|---|---|
| MDLM control | 3.539 (PPL 34.4) | 3.539 | – | – |
| teacher drafts, visible | 8.248 | 6.408 | 3.542 | 1.701 |
| teacher drafts, hidden | 6.317 | 5.538 | 2.480 | 1.701 |
| uniform drafts, visible | 8.517 | 8.119 | 3.542 | 3.144 |

- The visible review term at step 0 (3.542) equals the MDLM NELBO (3.539) up to sampling noise, as
  it should: with the gate closed a review is an MDLM denoising step, and every token is reviewed once.
- The draft-state arms start 2.8 to 5.0 nats per token above the MDLM they were built from. All of
  that has to be recovered by fine-tuning: the proposal must learn the kernel's wrong tokens, and the
  review must learn to use the drafts. Whether it is recovered is the E2 question, not shown here.
- The hidden arm starts lower than the visible one because it already reads drafts (75% correct) as
  context. Starting points differ by construction; compare the arms after training, not early.

**Monte-Carlo estimator against exact values** (tiny tabulated networks, 3 tokens, L = 2, ρ = 0.3):

| arm | exact E_x E_u L | `nelbo_terms`, 12 seeds × 180,000 sequences |
|---|---|---|
| visible | 4.7538 | 4.7597 ± 0.0038 |
| hidden | 4.9986 | 4.9975 ± 0.0030 |

The credit agrees to four decimals (e.g. exact 1.5959, estimated 1.5960). Total-variation distance of
the sampler's law (100,000 samples) to the exact continuous-time law, visible arm: 0.077 at NFE 2,
0.028 at NFE 4, 0.0065 at NFE 16, 0.0032 at NFE 64 (sampling noise is about 0.003).

**Cost per training step** (`scripts/bench_teacher_draft.py`, DiT small, random weights, bf16, one
b200-mig90 slice; one micro-batch = kernel + forward + backward + AdamW + EMA):

| layout, length, micro-batch | MDLM control | uniform visible | teacher visible | teacher hidden | peak memory, teacher arms |
|---|---|---|---|---|---|
| BERT, 128, 512 | 3.09 it/s | 2.87 (1.08×) | 1.50 (2.06×) | 1.51 (2.05×) | 53 GB (MDLM 49 GB) |
| GPT-2, 1024, 16 | 9.76 it/s | 8.85 (1.10×) | 4.68 (2.09×) | 4.72 (2.07×) | 19 GB (17 GB) |
| GPT-2, 1024, 32 | 5.23 it/s | 4.74 (1.10×) | 2.44 (2.14×) | 2.47 (2.11×) | 34 GB (30 GB) |
| GPT-2, 1024, 64 | 2.72 it/s | 2.46 (1.11×) | 1.26 (2.16×) | 1.26 (2.15×) | 64 GB (57 GB) |

- A teacher arm costs about 2.1× the MDLM control per step, more than the two extra forward passes
  alone: the teacher's head, softmax, entropy and sampling run over every position and the whole
  vocabulary. Computing the credit only at evaluation would remove most of that; not done.
- At length 1024 the MDLM control processes about 175,000 tokens per second on this slice. An
  effective batch of 512 is 8 micro-batches of 64: about 0.34 optimizer steps per second for the
  control and 0.16 for a teacher arm.

**Fine-tuning pilot on real weights** (`scripts/td_lm1b_pilot.py`, `slurm/td_lm1b_pilot.sbatch`):
a CPU dry run (2 steps) completed every stage. The GPU run (job 10728274, 2,000 steps per arm) had
not started when this was written; its output goes to `results/teacher_draft/pilot.json`.

## Launching E1 and E2

```bash
cd dsd
python -m dsd.train_teacher_draft --config configs/td_owt_mdlm_control.yaml    --init-from <mdlm ckpt>   # E1
python -m dsd.train_teacher_draft --config configs/td_owt_teacher_visible.yaml --init-from <mdlm ckpt>   # E2
python -m dsd.train_teacher_draft --config configs/td_owt_teacher_hidden.yaml  --init-from <mdlm ckpt>
python -m dsd.train_teacher_draft --config configs/td_owt_uniform_visible.yaml --init-from <mdlm ckpt>
```

- `--init-from` / `--teacher` override the config's checkpoint paths; `--resume`, `--stop-at`,
  `--max-steps`, `--out-dir`, `--data-dir`, `--seed` as in `dsd.train_mdlm`.
- Checkpoint formats read: `.safetensors` or a plain state dict (with or without a `backbone.`
  prefix), an upstream Lightning checkpoint (positional EMA), and this repository's checkpoints.
  EMA weights are used when present.
- `dataset: owt` must be registered in `dsd/data_sources.py` (Stream A). A source needs
  `train_batch`, `blocks(split)`, `monitor_split`, `report_splits`, `describe`.
- `batch_size` is the micro-batch; the effective batch is `batch_size × grad_accum`.
- The numbers in `configs/td_owt_*.yaml` for batch, accumulation, steps, learning rate and cadence
  are placeholders to be fixed by the E1 pilot. Keep the four files identical apart from
  `model.arm`, `model.draft_source` and `out_dir` (a test checks this).
- Saved checkpoints load with `load_teacher_draft(path)`; `meta["train_cfg"]` holds the teacher and
  init specs for rebuilding the kernel at evaluation (`build_kernel(model.cfg, spec, device)`).
  The state dict is the upstream DiT under `backbone.*` plus `gate`, `status`, `copy_logit`.

## Not done / not verified

- No training run beyond CPU smoke tests; nothing here says whether fine-tuning works.
- `new_param_lr_mult`, ρ, ε, the learning rate and the number of steps are untuned.
- The Hugging Face layout of the official OpenWebText checkpoint was not read here (Stream A);
  the reader handles a `backbone.` prefix and a flat state dict.
- The finite-NFE sampler is a discretisation of the continuous-time model, not its exact law.
- The draft dwell schedule is fixed (α, β, m above); the occupancy sweep of H4 is not implemented.
