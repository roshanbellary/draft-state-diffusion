# Copy process on OpenWebText (round 3)

Roshan's copy-draft forward process (branch `copy-draft-noise`, `brainstorming/12-copy-draft-process.md`,
`dsd/dsd/draft_state.py`, `enumeration/copy_enum.py`) made trainable in the OpenWebText fine-tune setup of
rounds 1 and 2 (`dsd/dsd/teacher_draft.py`) and samplable under the published protocol
(`dsd/dsd/draft_samplers.py`). Status: code and CPU tests only; nothing has been trained on a GPU.

## Process

Per position, continuous time t in [0, 1], V tokens:

    F(x) --2/(1-t)--> D(x) --g/V to each other token--> D(v') ... --1/(1-t)--> M

- Stage marginals are those of rounds 1 and 2: final (1-t)^2, draft 2t(1-t), mask t^2.
- A token enters the draft stage as a copy of the true token. While a draft it is replaced by a uniformly
  random token at rate g (`model.renoise_g`).
- A draft at time t was never re-noised with probability c(t) = (1 - e^{-gt}) / (gt), so it shows the
  true token with probability c + (1-c)/V. The wrong-draft rate therefore rises with the noise level:
  about gt/2 for small gt. With g = 0.5 it is 0 at t = 0, 0.12 at t = 0.5, 0.21 at t = 1; with g = 0.25,
  0.06 and 0.12.
- There is no draft kernel and no teacher, so training runs no extra forward passes, and no credit term.

## Bound

The exact continuous-time ELBO of that chain, with the shared head read as p(x_i | z_t) at masks and at
drafts (at a draft the learned `copy_logit` is added to the logit of the shown token, as before). With
u = (1-c)/V, k = 1 + c/u, per position and unit time:

| transition | true reverse rate | integrand |
|---|---|---|
| M -> D(v) | (2/t) w(v), w(v) = c 1[v=x] + u | (2/t) KL(w ‖ c p + u) |
| D(v) -> F(v) | rho 1[v=x], rho = 1 / (t (c+u)) | rho (p_v - 1[v=x] (1 + log p_v)) |
| D(v) -> D(v') | (g/V) times 1/k (v = x), k (v' = x) or 1 | rate-KL against (g/V) s_v', s_v' = p_v/k + 1 - p_v + p_v' (k-1) |

`mask_term` in logs and reports is the first row, `draft_term` the sum of the other two; `credit` is 0 and
`bound_bits` is the loss. `wrong_frac` is the fraction of drafts that show a wrong token.

`teacher_draft.copy_rows_loss` computes this with one log-softmax and one softplus-and-sum over the
vocabulary (float32) and per-row float64 algebra; `copy_rows_loss_chunked` evaluates it 2,048 rows at a
time and keeps only the gradient with respect to the logits, so memory does not grow with the extra terms.

## Sampler

`draft_samplers.sample_draft` dispatches on `model.cfg.process`; `scripts/eval_owt.py --config draft` and
`slurm/submit_owt_arms.sh` work unchanged. Same time grid, call counting and caching as for rounds 1 and 2.
Differences that follow from the process:

- A new draft is drawn from the proposal with probability c(t) and is a uniformly random token otherwise.
- A draft is not re-sampled when it becomes final. It is confirmed at its current value at rate
  p_v / (t (c+u)), or re-drawn (stays a draft) at rate (g/V) sum_{v'} s_v'. Within a step each draft's chain
  is simulated with the network output frozen, so it can be re-drawn and confirmed in one step.
- `changed_frac` in the results is re-draws per finalised token, not "reviews that changed the draft".
- `--redraft-eta` and `--review-temperature` are available; the first multiplies the confirmation rate by
  the factor that keeps the stage marginals in the kernel sampler (a heuristic here, untuned).
- Review ablations (`--ablation`) and `scripts/diag_td_owt.py` are not implemented for this process.

## Run

Configs `configs/td_owt_r3_copy_g025.yaml` and `td_owt_r3_copy_g05.yaml`: the round-1 recipe (20,000 steps,
effective batch 256, lr 1e-4, EMA 0.999, from the official MDLM checkpoint), identical to
`td_owt_teacher_visible.yaml` except `model.process`, `model.renoise_g` and `out_dir` (a test checks this).

```bash
# from dsd/ in the pinned worktree .claude/worktrees/runs-r3
../text8/.venv/bin/python scripts/preflight_td_owt.py --arms mdlm_control r3_copy_g025 r3_copy_g05
sbatch --time=24:00:00 --job-name=td-r3-copy-g025 \
    --export=ALL,CONFIG=configs/td_owt_r3_copy_g025.yaml,WANDB_RUN_GROUP=E4-r3 slurm/train_td_owt.sbatch
sbatch --time=24:00:00 --job-name=td-r3-copy-g05 \
    --export=ALL,CONFIG=configs/td_owt_r3_copy_g05.yaml,WANDB_RUN_GROUP=E4-r3 slurm/train_td_owt.sbatch
RUN=td_owt_r3 ARMS="copy_g025 copy_g05" bash slurm/submit_owt_arms.sh     # after training
```

## What is verified, and what is not

Verified on CPU (`tests/test_teacher_draft.py`, `tests/test_draft_samplers.py`, `enumeration/copy_checks.py`):

- `copy_rows_loss` equals `draft_state.copy_token_loss` (the closed form that `copy_checks.py` checks against
  the generic rate-KL formula and against exact likelihoods) to 1e-9 with float64 logits and to 2e-4
  absolute + 2e-5 relative with float32 logits, for V = 3, 27, 500 and g = 0, 0.25, 2; chunked and plain
  evaluation give the same values and gradients.
- On a 3-token, length-2 network turned into a table: the Monte-Carlo bound of the training code equals the
  exact ELBO of `copy_enum.nelbo` within 5 standard errors, the ELBO is above the exact negative
  log-likelihood of the reverse chain, and the protocol sampler's law converges to that chain's law.
- Step 0 from an MDLM checkpoint is the source MDLM on the sequence with drafts shown as masks, bit for bit.
- End to end on synthetic data: train from a checkpoint, resume, load, sample.

Not verified:

- Nothing has run on a GPU: memory at micro-batch 64 and the step time are unmeasured. If it does not fit,
  lower `batch_size` and raise `grad_accum` together (that breaks the config-identity test on purpose).
- float32 accuracy at V = 50,257 was checked on random logits only (absolute error below 2e-3 on values up
  to 2e4).
- The sampler's speed. Every draft needs its p_v in every step, a pass over one third of the logits.
