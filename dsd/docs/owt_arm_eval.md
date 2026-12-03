# Sample-quality evaluation of the fine-tuned arms on OpenWebText

How the E1 control and the E2 draft arms (`dsd/train_teacher_draft.py`) are scored so that their rows
sit beside the released checkpoints' (E0). Code: `dsd/dsd/draft_samplers.py`, `dsd/scripts/eval_owt.py`,
`dsd/scripts/owt_table.py`, `dsd/slurm/submit_owt_arms.sh`; tests: `dsd/tests/test_draft_samplers.py`.

**Status:** built and tested on CPU. No arm has been evaluated: training had not finished when this was
written, and nothing here has run on a GPU (see "Not verified").

## Protocol (unchanged from E0)

5,000 samples of length 1024, one sampling seed; gen-PPL (GPT-2 Large), unigram entropy and MAUVE as in
`dsd/dsd/owt_metrics.py`; step budgets T = 32, 64, 128, 256, 512, 1024; every network call counted.
Headline nucleus variant: the published protocol's (`--precision upstream`: p = 0.9, the cumulative sum in
bf16 on upstream's (1, 1024, V) tensor shape). `--precision exact` (float64) is the robustness check.

## How each arm is evaluated

| arm | `--config` | sampler |
|---|---|---|
| MDLM control | `mdlm` (or `remdm`) | `upstream_samplers.sample`, the function that samples the released MDLM |
| teacher + visible, teacher + hidden, uniform + visible | `draft` | `draft_samplers.sample_draft` |

`eval_owt.py` recognises a training checkpoint (`final.pt`, EMA weights) and loads it. The control's
backbone is wrapped as an `UpstreamDenoiser` (`as_upstream`), so there is one code path for the released
MDLM and the control: loaded with the released weights it draws the same samples (tested on tiny models).
`eval_owt.py bound` also accepts the control and gives its validation perplexity under the upstream
protocol. The draft arms' bounds need the teacher kernel and come from the training report.

## The draft sampler

It keeps upstream's conventions wherever the draft process has a counterpart.

- **Time grid:** T steps on `linspace(1, 1e-5, T + 1)`.
- **One step t → s**, all positions in parallel from one network call:
  - a mask becomes a draft with probability `1 − (s/t)²`, its value drawn from the proposal read at the mask;
  - a draft becomes final with probability `(t − s)/t`, its value drawn from the review read at the draft.
  The two-jump mask → final mass is folded into mask → draft, so every token is reviewed once.
- **Finishing call:** after the last step one more call, like upstream's noise removal. Remaining drafts
  (about L/T² positions; 16.5 per sample measured at T = 8) are reviewed and take the argmax. A position
  that is still a mask (probability about 1e-10) takes the proposal's argmax unreviewed; `unreviewed`
  counts them.
- **Budget:** at most T + 1 calls for budget T, the same as MDLM's T steps plus noise removal.
- **One call** is one forward pass of the backbone on one sequence. Proposals and reviews of a step read
  the same call, so drafting does not double the number of calls.
- **Caching and NFE:** as upstream, the network is re-run only for sequences whose stage or value changed;
  `nfe` is the per-sample number of calls. A draft arm changes twice per token, so its cache saves less
  than MDLM's at large T: expected calls are about T·(1 − e^(−2L/T)) + 1 against T·(1 − e^(−L/T)) + 1,
  i.e. about 886 against 649 at T = 1024 and 504 against 444 at T = 512. Compare models at equal
  measured NFE where this matters.

### Nucleus at proposal and review

Every sampled token, proposal or review, is drawn by `upstream_samplers.sample_tokens`, the function
behind the MDLM and ReMDM rows:

- `upstream`: logits − logsumexp, exp, sort and cumulative sum in the dtype the network returns (bf16 on
  GPU), the cumulative sum evaluated on a (1, 1024, V) tensor so it does not depend on our batch size;
  the categorical draw in float64. `exact`: all of it in float64.
- The mask logit is removed as upstream does.
- A review first adds the learned `copy_logit` to the logit of the draft's own value. The sum is formed in
  float32 and cast back to the network's dtype, so the filter sees logits of the same dtype as a proposal's.
  In bf16 the resolution at typical logit magnitudes is about 0.06, so the copy logit enters rounded.
- The finishing call uses the argmax (of the review, copy logit included), no nucleus, as noise removal.

## Diagnostics for the draft arms

- **Free statistics** in every result: `changed_frac` (reviews that changed the draft), `reviews_per_token`,
  `sampler_stats.draft_occupancy` / `mask_occupancy` (mean share of positions in each stage over the
  steps), `final_call_reviews`, `unreviewed`.
- **First drafts** (`--score-drafts`): the value each position held when it was first proposed is stored
  with the samples (`aux_first_draft`); the all-drafts sequence is scored for gen-PPL and entropy
  (`drafts` in the result), next to the committed sample.
- **Review ablations** (`--ablation`), as in the LM1B work:
  - `hide_others`: a review is read from a forward pass in which the other positions' drafts are masks;
  - `random_self`: a review is read from a pass in which its own draft value is replaced by a uniformly
    random token (the copy logit follows the replaced value).
  At length 1024 one extra pass per review is unaffordable, so the reviews of a sequence in a step are
  split into `--ablation-groups` groups (default 1), one extra pass per group. Within a group the reviewed
  drafts still see each other (`hide_others`) or each other's replaced values (`random_self`): with one
  group about L/T of the other drafts stay visible, against several hundred hidden. `--ablation-groups 0`
  is exact. Extra passes are reported as `ablation_forwards_per_sample` and are not part of NFE.

## Remasking on top of a draft arm

ReMDM returns unmasked tokens to the mask state at sampling time, with the unmasking probability raised so
the marginals stay those of the trained process. The analogue here returns a **final token to the draft
stage, keeping its value** (it stays visible as a draft and is reviewed again), not to the mask stage:

- final → draft with probability σ per step;
- draft → final with probability `dt/t + σ·α(t)/β(t)`, which leaves the sampler's stage recursion unchanged;
- cap `σ = min(η, 2s/(1 − t))`, the largest value that keeps the draft → final probability at most 1.

It is implemented because it is small (`--redraft-eta η`, default 0 = off), and tested only for
well-formedness. η is untuned, there is no loop schedule, and it is not part of any planned comparison.
Caveat: the model never saw a wrong token flagged as a draft after having been final, the same
train/sample mismatch as for self-drafts. Running upstream ReMDM on the control is already possible
(`--config remdm` on the control checkpoint).

## Commands

From `dsd/`, after training (`checkpoints/td_owt_r1_<arm>/final.pt`):

```bash
bash slurm/submit_owt_arms.sh                       # four arms, published-protocol nucleus
PRECISION=exact bash slurm/submit_owt_arms.sh       # float64 nucleus, results named <arm>-exact
ABLATIONS="hide_others random_self" ARMS="teacher_visible teacher_hidden uniform_visible" \
    bash slurm/submit_owt_arms.sh                   # review ablations at T = 32 and 128
DRY_RUN=1 bash slurm/submit_owt_arms.sh             # print the sbatch lines only
python scripts/owt_table.py --markdown --compare mdlm remdm proseco td-mdlm-control \
    td-teacher-visible td-teacher-hidden td-uniform-visible
```

Single runs:

```bash
python scripts/eval_owt.py bound  --ckpt checkpoints/td_owt_r1_mdlm_control/final.pt --name td-mdlm-control
python scripts/eval_owt.py sample --config mdlm  --ckpt checkpoints/td_owt_r1_mdlm_control/final.pt    --name td-mdlm-control    --T 32 64 128 256 512 1024
python scripts/eval_owt.py sample --config draft --ckpt checkpoints/td_owt_r1_teacher_visible/final.pt --name td-teacher-visible --T 32 64 128 256 512 1024 --score-drafts
python scripts/eval_owt.py sample --config draft --ckpt checkpoints/td_owt_r1_teacher_hidden/final.pt  --name td-teacher-hidden  --T 32 64 128 256 512 1024 --score-drafts
python scripts/eval_owt.py sample --config draft --ckpt checkpoints/td_owt_r1_uniform_visible/final.pt --name td-uniform-visible --T 32 64 128 256 512 1024 --score-drafts
```

Results land in `results/owt/<name>/T<T>_seed<seed>.json`, the layout `owt_table.py` reads. wandb: job
type `eval-owt`, group `E2-eval`, tag `e2-eval`, run names that state the result name, nucleus variant,
budgets, batch and seed. `--arm-step0 visible|hidden` builds an arm at step 0 on a released checkpoint
(pipeline checks only).

## Projected cost (GPU-slice hours on `b200-mig90`, batch 128)

From E0: about 2.7 ms per sequence forward and about 12 minutes of scoring per budget.

| what | per arm | basis |
|---|---|---|
| control, six budgets | 7.0 h | E0 MDLM row, measured |
| draft arm, six budgets, with first-draft scoring | about 8.7 h | 7.0 h sampling at the expected NFE, 1.2 h scoring, about 0.5 h for the first drafts |
| both ablations at T = 32 and 128 | about 3.2 h | twice the forward passes, four scored result sets |

Four arms, one nucleus variant: about 33 slice-hours. Both variants: about 66 slice-hours (33 B200
GPU-hours). Ablations for the three draft arms in one variant: about 10 slice-hours more. The draft-arm
figures are projections; `--max-hours` in the submit helper stops a budget whose first batch projects far
above them.

## Not verified

- Nothing ran on a GPU. The bf16 path (autocast logits, the copy-logit cast, the upstream-shape cumulative
  sum on review rows) is exercised only through code shared with E0; CPU tests run in float32.
- Speed, memory at batch 128 (the cache holds 13 GB of logits, as in E0) and the NFE estimates.
- No trained arm was evaluated. End to end was proven with the official MDLM checkpoint in the visible and
  hidden arms at step 0 (CPU, length 1024, T = 8 and 4), plus the ablation and re-drafting options once each.
- The grouped ablations are approximations of the per-review ones; only `--ablation-groups 0` is exact.
