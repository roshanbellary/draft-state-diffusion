# ProSeCo baseline on text8

ProSeCo is "Learn from Your Mistakes: Self-Correcting Masked Diffusion Models" (Schiff et al.,
arXiv 2602.11590; code `kuleshov-group/proseco`). `dsd/proseco.py` is a **reimplementation** on our
DiT backbone and must be labelled as such in results. It follows the upstream code where the paper and
the code differ. Upstream code was read, never run or imported.

**Status:** only CPU runs on tiny models have been executed (the tests, smoke runs, and the
diagnostic runs in "Cold-start cipher" below, which found that the faithful recipe trains much more
slowly than MDLM at that scale). Nothing has run on a GPU, in bf16, or at the 12-layer size.

## Commands (from `dsd/`, with the existing `text8/.venv`)

```bash
PY=../text8/.venv/bin/python

# tests (CPU, about 20 s)
$PY -m pytest tests/test_proseco.py -q

# smoke training: 2 layers / 128 wide, 400 CPU steps, about 2.5 minutes -> checkpoints/proseco_smoke/
$PY -m dsd.train_proseco --config configs/proseco_smoke.yaml

# real training run (GPU job; not yet run). --resume continues from <out_dir>/last.pt
$PY -m dsd.train_proseco --config configs/proseco_text8.yaml
$PY -m dsd.train_proseco --config configs/proseco_text8.yaml --resume
#   overrides: --seed N  --out-dir DIR  --max-steps N  --stop-at N

# training-dynamics diagnostics (CPU, smoke scale; --device cuda exists but is untested)
$PY scripts/proseco_diagnostics.py --name recipe --out-root /some/scratch/dir --seeds 0 1 2
$PY scripts/proseco_diagnostics.py --summarize /some/scratch/dir

# evaluation through the common harness; --nfe is the TOTAL number of network calls
$PY -m dsd.evaluate --sampler dsd.proseco:make_proseco \
    --sampler-arg ckpt=checkpoints/proseco_text8/best.pt \
    --model proseco --checkpoint seed0 --nfe 8 16 32 64 --seed 0 \
    --evaluator-ckpt ../text8/checkpoints/evaluator/best.pt --bound
#   adapter arguments (--sampler-arg k=v):
#     device=auto|cpu|cuda  use_ema=true  amp=true  bound=mdlm_term|none  bound_mc=1
#     corrector_steps=3  corrector_every_n_steps=1  corrector_start_iter=0
#     corrector_sampling=select_top_k|argmax|sample  corrector_top_k=25
#     corrector_prior_is_argmax=true  nucleus_p=1.0
```

`train_proseco` reuses the loop of `train_mdlm` (same data, seeding, optimizer, EMA, bf16, `best.pt` /
`last.pt`, bit-identical `--resume` on CPU). The model options live under `model:` in the config; every
other key of `proseco_text8.yaml` is identical to `mdlm_text8.yaml`, and a test checks that.

## The method as implemented

One network, tied weights, two modes. The network is not told which mode it is in: an unmasking input
contains mask ids and a corrector input never does (time conditioning is off, as upstream).

**Training step** (`ProSeCo.losses`, upstream `_forward_pass_diffusion`):

1. Draw `t` stratified over `[sampling_eps_training, 1]` (0.1 in the recipe), mask `x0` with
   probability `(1 - 1e-3) t` per position to get `x_t`.
2. First pass on `x_t`: log-softmax over the 27 symbols at every position, **without** SUBS copy-over.
   MDLM term: `-log p(x0_i | x_t) / t` at masked positions, 0 elsewhere. This equals the SUBS loss.
3. Draft `y` = argmax of the first pass at **every** position, built under `no_grad`. Unmasked
   positions are drafted too, so they can also be wrong. (`use_model_outputs_as_corrector_input: false`
   keeps `x0` at unmasked positions instead.)
4. Second pass on `y`, again a plain log-softmax. Corrector term over all positions, weighted by the
   same `1/t`: with `corrector_loss_errors_upweighted` (paper Eq. 11) it is `-log p(x0_i | y)` where
   `y_i != x0_i` and `-p(x0_i | y)` where `y_i == x0_i`; without it, `-log p(x0_i | y)` everywhere.
5. Loss = `mdlm_loss_weight * MDLM + corrector_loss_weight * corrector`, averaged over positions.

With the upweighted form the corrector term is negative at positions the draft got right, so the
logged `corrector` value is not a cross-entropy and can go below zero.

**Sampling** (`proseco_sample`, upstream `_diffusion_sample` / `_corrector_denoise`), per unmasking step:

1. One call: SUBS probabilities for the current sequence `x` (decoded tokens copied, masks predicted).
2. If the step has a corrector loop: `y` = argmax of those probabilities, then `S` times
   {one call on `y`; update `y`}. The update is `argmax` (every position), `sample`, or
   `select_top_k` (paper Algorithm 4: only the `k` most confident positions whose argmax differs from
   the current token change). Afterwards the already-decoded positions of `x` take their value from
   `y`, and the last corrector output replaces the probabilities of 1.
3. MDLM ancestral step with the probabilities in hand. The last step goes to `t = 0` and unmasks
   everything that is left by sampling.

With `corrector_steps=0` this is exactly `dsd.mdlm.ancestral_sample` (tested, same random stream).

## NFE-splitting rule

The harness passes a total budget `nfe`; every network call counts 1. With `S = corrector_steps`:

> Use the largest number of loops `K` such that `U = nfe - S*K >= 1` unmasking steps still contain at
> least `K` eligible steps (`i % corrector_every_n_steps == 0` and `i >= corrector_start_iter`,
> `i = 1..U`). The loops run at the **last** `K` eligible steps. Total calls `= U + S*K = nfe`, always.

With a loop at every step this is `K = nfe // (1 + S)` and `U = K + nfe % (1 + S)`: the paper's
"`T/4` unmasking steps with `S = 3`" when `nfe` divides, otherwise the leftover calls are extra
unmasking steps at the start that get no loop. If `nfe <= S` no loop fits and the sampler is MDLM.

| `nfe` | default (`S=3`, every step) | `S=1`, every step | `S=2`, every 2nd step |
|---|---|---|---|
| 8 | 2 unmask + 6 corrector | 4 + 4 | 4 + 4 |
| 16 | 4 + 12 | 8 + 8 | 8 + 8 |
| 32 | 8 + 24 | 16 + 16 | 16 + 16 |
| 64 | 16 + 48 | 32 + 32 | 32 + 32 |

The split actually used is returned by `proseco_sample`, kept in `sampler.last_split`, and written to
the result file as `sampler_info.nfe_split` (`unmask_nfe`, `corrector_nfe`, `loop_steps`, the calls
counted while sampling, and `corrector_changed_tokens`). A test counts calls with a forward hook.

At 8 NFE the default leaves 2 unmasking steps for 256 characters. Whether ProSeCo is better served by
fewer or shorter loops at low NFE is a search question (below), not something this rule decides.

## Training cost relative to MDLM

Per optimizer step, same batch:

| | forward passes | backward passes | activation memory |
|---|---|---|---|
| MDLM | 1 | 1 | 1x |
| ProSeCo | 2 (masked pass, corrector pass) | 2 (both passes carry gradient; nothing flows between them) | about 2x (both graphs are alive at `backward`) |
| ProSeCo + frozen-draft control | 3 (one extra `no_grad` pass of the frozen model) | 2 | about 2x plus the frozen model's weights |

So the multiplier is **2.0x network compute per step** (2 forward + 2 backward passes against 1 + 1),
and equal-step training is twice MDLM's compute. The argmax and
the loss are negligible. This is from the structure of the step; the wall-clock ratio has not been
measured on a GPU. On the CPU smoke config ProSeCo ran at 3.2 it/s; no same-session MDLM timing was
taken. Sampling costs the same per network call as MDLM, and each validation costs three passes per
block instead of one.

## Held-out bound

The paper reports no likelihood bound for ProSeCo, and `04-experiment-plan.md` lists its Bound-BPC
cell as "n/c". What the adapter exposes as `bound_bpc` is the **MDLM-term NELBO of the tied network**:
the continuous-time MDLM bound (SUBS, `t` in `[1e-3, 1]`, the same estimator and draws as
`dsd.mdlm.nelbo_bpc`) of the network used as a plain masked-diffusion denoiser. It is a valid bound
for sampling without corrector steps only. `sampler_info.bound` says so in every result file, and
`--sampler-arg bound=none` removes the hook so the harness records "n/c".

Minimum training time: the recipe trains `t >= 0.1` only, so the bound's `t < 0.1` part rests on
inputs with fewer masks than the network ever saw. The hook also returns `untrained_t_part_bpc`, the
part of the estimate that comes from draws with `t < sampling_eps_training`. In the smoke run this was
0.41 of 4.12 BPC (smoke model, 200 test blocks; not a result).

## Common-frozen-draft control (hook only)

`ProSeCo.losses(..., draft_source=fn)` and `train_proseco.train(cfg, draft_source=fn)` replace the
corrector input at the one place it is built. `fn(x0=, xt=, t=, sigma=, model_draft=, generator=)`
returns `(B, L)` int64 ids in `[0, 27)`. `FrozenMDLMDraft(teacher)` is a ready source: a frozen MDLM's
argmax at masked positions, `x0` elsewhere. There is no CLI flag, config key or experiment for it yet.
Validation metrics always use the model's own drafts.

## Deviations from upstream and the paper

"Verified-equivalent" means a test re-derives the upstream formula and compares.

| Topic | Upstream / paper | Here | Label |
|---|---|---|---|
| MDLM term | `d3pm` + `subs_masking` log-softmax, loss at masked positions | same; equals `MDLM.nll` on shared weights | verified-equivalent |
| Mask class | mask logit pushed to -1e6 | 27 output classes, no mask class | verified-equivalent (same argument as `dsd/README.md`) |
| Draft | argmax of the first pass at all positions, `no_grad` | same | verified-equivalent |
| Corrector term | `1/t` weight, Eq. 11 upweighting, all positions | same | verified-equivalent (hand-computed case and re-derivation) |
| Stop-gradient | draft built under `no_grad` | same; test: zero corrector gradient on first-pass-only parameters | verified-equivalent |
| Training time range | `[0.1, 1]` in train mode, `[1e-3, 1]` in eval mode | same | verified-equivalent |
| Weight zero / start step | second pass still runs with weight 0 | second pass skipped when its weight is 0 or before `corrector_training_start_step` | deliberate (same gradients, less compute) |
| Top-k confidence | paper Alg. 4 ranks by logit, code by probability | probability, as the code | deliberate (follows code) |
| Corrector loop start | paper Alg. 2 takes the argmax of the logits; code uses SUBS output, so decoded tokens are kept | as the code | deliberate (follows code) |
| Early stop of a loop | loop stops spending calls once `y` stops changing (`use_cache`) | all `S` calls are always made and counted | deliberate: the harness needs exactly `nfe` calls. Samples are unchanged for `argmax` / `select_top_k`; our NFE is upstream's maximum, so ProSeCo is charged at least what upstream would report |
| Denoiser cache | skips a call when a step changed nothing | no cache, one call per step | deliberate (as in our MDLM sampler) |
| Time grid, last step | `t` from 1 to 1e-5 | `t` from 1 to 0, last step unmasks by sampling | deliberate (as in our MDLM sampler) |
| Discarded draw | samples an unmasking step before the loop and throws it away | not drawn | deliberate (same distribution, different random stream) |
| NFE budget | paper divides unmasking steps by `1 + S` | rule above; identical when `nfe` divides | deliberate |
| Nucleus | evaluation script uses `nucleus_p=0.9` | option, default 1.0 | deliberate (our MDLM sampler has no nucleus; use the same value for all methods) |
| Sampler defaults | code: `corrector_steps=0`, `argmax`; paper OWT: `S=3`, every step, top-k 100 of 1024 | `S=3`, every step, `select_top_k` with `k=25` of 256 | deliberate; `k` is a scaled guess and needs a search |
| Sampling precision | float64 optional | always float64, `torch.multinomial` | deliberate |
| Corrector time input | grid from 1 down inside each loop, while training conditions on the masking time | same grid; reaches the network only if `time_conditioning` is on | unverified (inert in the recipe; the train/sample mismatch is upstream's) |
| Checkpoint selection | default monitor `val/nll`; which checkpoint the paper samples from is not stated | `select_metric: mdlm_nelbo` (EMA, val split); `corrector_loss` and `total_loss` available | unverified |
| Validation corrector metrics | `val/corrector_nll` over `[1e-3, 1]` | computed over the training range `[0.1, 1]` | deliberate (the `1/t` weight on every position makes smaller times dominate) |
| Dropout in the draft pass | first pass in train mode | same | verified-equivalent by construction |
| Autocast | backbone under bf16, softmax in fp32 | caller-chosen bf16 on CUDA, softmax in fp32 | unverified (no GPU run) |
| Vocabulary, data, validation split, optimizer, EMA | OpenWebText conventions | as `dsd/README.md` (27 symbols + mask, random crops, val split) | deliberate (project spec) |
| Guidance, block-autoregressive sampling, LLaDA fine-tuning, uniform-noise variants | present | not ported | left out |

## Things that could not be pinned down

- **Which checkpoint upstream evaluates.** The paper says "an EMA checkpoint"; the script has a
  placeholder. We select by validation MDLM-term NELBO.
- **Drafts at unmasked positions.** With the recipe's settings the draft at an unmasked position is
  the first pass's raw output there, and nothing in the first-pass loss trains that output; only
  weight tying with the corrector pass does. This matches upstream line for line (re-checked against
  `_forward_pass_diffusion`, `forward` and `_loss`). What it does to training at small scale is in
  "Cold-start cipher" below.
- **`use_model_argmax_output`** is set by the upstream training script but read nowhere in the code;
  `use_argmax_for_corrector` (default true) is the flag that is used. Same behaviour either way.

## Cold-start cipher (why the smoke run looked stuck)

Investigated with `scripts/proseco_diagnostics.py` (the real training loop plus per-term gradient
norms, clipping statistics, a like-for-like metric and per-position-type draft errors). Everything
here is the 2-layer / 128-wide smoke model on CPU, batch 32, 3 seeds per row, EMA weights, 256
validation blocks; nothing is a result. "MDLM loss, t >= 0.1" is the MDLM term averaged over
`t ~ U[0.1, 1]`, the same quantity for every model whatever range it was trained on.

**What happens.** In the faithful recipe the tied network converges within about 100 steps to a
self-consistent *substitution cipher* at visible positions: the first pass maps a visible `a` to `n`
and a visible `n` to `a` (in one run: a-n, c-u, f-r, g-t, h-y, i-o, e-space, ...), so the draft is
wrong at about 99% of unmasked positions, and the corrector pass, the same function applied again,
maps it back and is right at about 70 to 90% of them. Any involution is a fixed point of "second pass on
the argmax of the first pass must return x0"; the identity is only one of them. The
`corrector_loss_errors_upweighted` form (Eq. 11) pushes away from the identity at a cold start: with
an uninformative draft (the same symbol everywhere), positions where that symbol is right get the
weak `-p` gradient and all others the full `-log p`, so the network learns to answer a symbol with a
*different* one. While in the cipher the MDLM term sits at the unigram level (about 4.1 bits) for
600 to more than 1600 steps, then learns with the cipher still in place, and the corrector makes
masked-position drafts worse (error 0.90 after against 0.76 before, at 1600 steps).

| configuration (one change from the recipe) | steps | MDLM loss, t >= 0.1 (bits) | draft error, unmasked |
|---|---|---|---|
| MDLM, trained on `[1e-3, 1]` (corrector weight 0) | 400 | 3.453 ± 0.041 | n/a |
| MDLM, trained on `[0.1, 1]` (corrector weight 0) | 400 | 3.349 ± 0.014 | n/a |
| **ProSeCo recipe** | 400 | 4.075 ± 0.087 | 0.990 |
| recipe, gradient clipping off | 400 | 4.113 ± 0.017 | 1.000 |
| recipe, `corrector_loss_weight: 0.1` | 400 | 3.565 ± 0.039 | 0.997 |
| recipe, `corrector_training_start_step: 200` | 400 | 3.509 ± 0.014 | 0.987 |
| recipe, `corrector_loss_errors_upweighted: false` (paper Algorithm 1) | 400 | 3.638 ± 0.078 | 0.415 ± 0.218 |
| recipe, `use_model_outputs_as_corrector_input: false` | 400 | 3.740 ± 0.373 (3.37, 3.73, 4.12) | n/a (x0 is used) |
| MDLM, trained on `[0.1, 1]` | 1600 | 2.985 ± 0.018 | n/a |
| **ProSeCo recipe** | 1600 | 3.545 ± 0.430 (3.31, 3.29, 4.04) | 0.993 |
| recipe, `corrector_loss_errors_upweighted: false` | 1600 | 3.089 ± 0.008 | 0.062 |

What this rules in and out, at this scale:

- Not the time range: MDLM trained on `[0.1, 1]` is no worse than MDLM trained on `[1e-3, 1]`, also on
  the full-range bound (3.277 ± 0.018 against 3.393 ± 0.049 at 400 steps) and on its `t < 0.1` part
  (0.280 against 0.298 bits). The earlier "0.41 BPC from t < 0.1" was the unigram level, not
  extrapolation.
- Not the parameterization: with the corrector weight at 0 the loss and its gradient are those of
  SUBS (a test trains both and compares the weights).
- Not gradient clipping: the corrector gradient is 2.5 to 3 times the MDLM gradient early on and
  clipping is active on 80 to 100% of steps (MDLM alone: 0 to 35% after warmup), but turning
  clipping off changes nothing. The two gradients are orthogonal in the recipe (cosine -0.13 to
  0.15) and aligned without upweighting (0.15 to 0.44).
- Delaying the corrector does not prevent the cipher: started at step 200 on a partly trained
  model, the MDLM training loss jumps back up by about 0.1 bit and the cipher forms anyway.
- Without upweighting the identity forms (24 of 27 symbols by 1600 steps), the corrector no longer
  harms masked-position drafts, and the gap to MDLM shrinks steadily (0.29 bits at 400 steps, 0.10
  at 1600) but has not closed.
- Drafting only masked positions is not a reliable fix: one seed in three stalled the same way.

**Not established:** whether a 12-layer model on the real schedule (lr 3e-4, 2500 warmup steps,
dropout 0.1, bf16) enters the cipher, and if so whether it leaves it. Upstream trains exactly this
objective on OpenWebText and reports that it works, so either a large model escapes or never
enters; no run here can tell. Before a full run, train a few thousand steps and read
`draft_err_unmasked` in the training log (raw weights; added for this purpose) and
`val_draft_error_unmasked` / `val_corrected_error_masked` in the history: a healthy run has the
first falling towards 0 and the corrected error at masked positions no higher than the draft error
there. If `draft_err_unmasked` stays near 1 while the corrector loss falls, the run is in the cipher.
The defaults in `configs/proseco_text8.yaml` are still the upstream recipe; switching
`corrector_loss_errors_upweighted` off is a move from the paper's Eq. 11 (used for its OpenWebText
model) to its Algorithm 1 (upstream's config default) and must be reported as such.

## Hyperparameters that need a search on text8

Training: `sampling_eps_training` (0.1 comes from length-1024 OpenWebText),
`corrector_loss_errors_upweighted`, `use_model_outputs_as_corrector_input`, and possibly
`corrector_loss_weight`. Each value is a full training run at 2x MDLM cost.

Sampling, per NFE in {8, 16, 32, 64}: `corrector_steps`, `corrector_every_n_steps`,
`corrector_sampling`, `corrector_top_k`, and `corrector_start_iter`. These need no retraining. Select
on validation-side metrics, and give the other methods the same search budget (fairness rule).
