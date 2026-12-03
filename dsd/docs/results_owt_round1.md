# OpenWebText results: baselines (E0) and round 1 (E1, E2)

Committed record of the numbers in `dsd/results/owt/` and `dsd/checkpoints/td_owt_r1_*/report.json`,
which are gitignored. Every number below was generated from those files on 2026-11-22; nothing is
copied by hand. Plan: `brainstorming/10-openwebtext-experiment-slate.md`. Narrative and
interpretation: `brainstorming/11-progress-log.md`. Later rounds are not in this file.

## Protocol

- OpenWebText in MDLM's format: GPT-2 tokens, length-1024 blocks, last 100,000 documents as validation
  (`dsd/dsd/owt_data.py`).
- Sample metrics: 5,000 samples of length 1024 per row, **one sampling seed** (seed 1). Gen-PPL under
  GPT-2 Large, unigram token entropy, MAUVE against 5,000 validation blocks, computed as in the ReMDM
  and ProSeCo evaluation code (`dsd/dsd/owt_metrics.py`, `dsd/scripts/eval_owt.py`).
- T is the step budget; NFE is the measured number of network calls per sample.
- Nucleus p = 0.9 as in the published protocol: evaluated in bf16 on upstream's tensor shape. Its result
  depends on that precision, so the same setting is used for every row. The exact float64 variant was
  run for the released MDLM and ReMDM only (last table of the E0 section).
- Released checkpoints: the official MDLM and ProSeCo OpenWebText checkpoints. ReMDM is a sampler on
  the MDLM checkpoint.

## E0: released checkpoints under our evaluation

Checkpoint and data checks (output of `scripts/owt_table.py`):

```
bound_mdlm: val PPL 22.92 (t in [1e-3, 1], upstream protocol), 22.86 (t in (0, 1]); published 23.21; 110473 blocks
bound_proseco: val PPL 23.24 (t in [1e-3, 1], upstream protocol), 23.18 (t in (0, 1]); published None; 110473 blocks
bound_td-mdlm-control: val PPL 22.90 (t in [1e-3, 1], upstream protocol), 22.83 (t in (0, 1]); published None; 110473 blocks
data: gen-PPL 14.81, entropy 5.441, MAUVE(real vs real) 0.955; published {'mauve': 1.0, 'gen_ppl': 14.8, 'entropy': 5.44}; n = 5000
```

`bound_td-mdlm-control` is the round-1 control (see below), evaluated the same way.

Published-protocol nucleus. The last column is the number published by each method's paper, where one exists:

| name | T | seeds | n | MAUVE | gen-PPL | entropy | NFE | samples/s | published (MAUVE, gen-PPL, entropy) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mdlm | 32 | 1 | 5000 | 0.007 | 100.9 | 5.598 | 33.0 | 10.719 | - |
| mdlm | 64 | 1 | 5000 | 0.010 | 72.7 | 5.549 | 65.0 | 5.672 | - |
| mdlm | 128 | 1 | 5000 | 0.016 | 60.3 | 5.506 | 129.0 | 2.920 | 0.015, 61.5, 5.52 |
| mdlm | 256 | 1 | 5000 | 0.024 | 54.7 | 5.482 | 252.3 | 1.508 | 0.023, 55.8, 5.49 |
| mdlm | 512 | 1 | 5000 | 0.035 | 52.4 | 5.467 | 444.1 | 0.859 | 0.031, 53.0, 5.48 |
| mdlm | 1024 | 1 | 5000 | 0.039 | 51.1 | 5.454 | 649.0 | 0.571 | 0.042, 51.3, 5.46 |
| proseco | 32 | 1 | 5000 | 0.006 | 118.4 | 5.634 | 32.0 | 6.170 | - |
| proseco | 64 | 1 | 5000 | 0.037 | 40.8 | 5.541 | 63.8 | 3.736 | - |
| proseco | 128 | 1 | 5000 | 0.311 | 23.0 | 5.450 | 126.8 | 2.109 | 0.295, 23.1, 5.45 |
| proseco | 256 | 1 | 5000 | 0.602 | 16.5 | 5.367 | 251.8 | 1.130 | 0.557, 16.5, 5.39 |
| proseco | 512 | 1 | 5000 | 0.653 | 13.3 | 5.298 | 500.4 | 0.586 | 0.597, 13.2, 5.29 |
| proseco | 1024 | 1 | 5000 | 0.615 | 10.9 | 5.221 | 992.2 | 0.307 | 0.604, 10.9, 5.22 |
| remdm | 32 | 1 | 5000 | 0.007 | 94.6 | 5.579 | 33.0 | 10.019 | - |
| remdm | 64 | 1 | 5000 | 0.019 | 60.9 | 5.506 | 65.0 | 5.280 | - |
| remdm | 128 | 1 | 5000 | 0.067 | 42.7 | 5.427 | 129.0 | 2.708 | 0.057, 42.5, 5.43 |
| remdm | 256 | 1 | 5000 | 0.193 | 30.7 | 5.335 | 256.9 | 1.373 | 0.216, 30.5, 5.34 |
| remdm | 512 | 1 | 5000 | 0.345 | 21.7 | 5.205 | 512.1 | 0.693 | 0.350, 21.1, 5.21 |
| remdm | 1024 | 1 | 5000 | 0.387 | 28.7 | 5.368 | 956.2 | 0.380 | 0.403, 28.6, 5.38 |

Exact float64 nucleus (no published counterpart):

| name | T | seeds | n | MAUVE | gen-PPL | entropy | NFE | samples/s | published (MAUVE, gen-PPL, entropy) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mdlm-exact | 32 | 1 | 5000 | 0.008 | 67.9 | 5.476 | 33.0 | 9.733 | - |
| mdlm-exact | 64 | 1 | 5000 | 0.015 | 50.3 | 5.425 | 65.0 | 5.394 | - |
| mdlm-exact | 128 | 1 | 5000 | 0.023 | 42.4 | 5.380 | 129.0 | 2.848 | - |
| mdlm-exact | 256 | 1 | 5000 | 0.037 | 38.8 | 5.354 | 252.3 | 1.490 | - |
| mdlm-exact | 512 | 1 | 5000 | 0.038 | 37.2 | 5.332 | 444.1 | 0.855 | - |
| mdlm-exact | 1024 | 1 | 5000 | 0.047 | 36.4 | 5.317 | 649.0 | 0.570 | - |
| remdm-exact | 32 | 1 | 5000 | 0.008 | 64.0 | 5.459 | 33.0 | 8.689 | - |
| remdm-exact | 64 | 1 | 5000 | 0.024 | 42.9 | 5.385 | 65.0 | 4.748 | - |
| remdm-exact | 128 | 1 | 5000 | 0.082 | 31.2 | 5.301 | 129.0 | 2.487 | - |
| remdm-exact | 256 | 1 | 5000 | 0.193 | 23.2 | 5.203 | 256.9 | 1.274 | - |
| remdm-exact | 512 | 1 | 5000 | 0.187 | 16.6 | 5.046 | 512.1 | 0.646 | - |
| remdm-exact | 1024 | 1 | 5000 | 0.432 | 21.7 | 5.243 | 956.1 | 0.372 | - |

Regenerate: `python scripts/owt_table.py --markdown` from `dsd/`. Jobs: `bash slurm/submit_owt_e0.sh`.

## Round 1: fine-tuning from the official MDLM checkpoint

Four arms from the same checkpoint, which is also the frozen teacher. Settings shared by all arms
(from `report.json`): micro-batch 64 × grad_accum 4, 20,000 optimizer steps, lr 0.0001 after
500 warmup steps, EMA decay 0.999, wrong-draft fraction ρ = 0.25, **one training seed**
(seed 0). `final.pt` is the EMA at the last step; no checkpoint selection. Model and design:
`dsd/docs/teacher_draft.md`. Configs: `dsd/configs/td_owt_*.yaml`.

### Likelihood bound on validation

From `checkpoints/td_owt_r1_<arm>/report.json` (`valid_extra`), one Monte-Carlo draw per block. The bound
is proposal + review − credit; for the control it is the MDLM bound.

| arm | PPL (≤) | bound, nats/token | proposal term | credit | review term | blocks | parameters |
|---|---|---|---|---|---|---|---|
| MDLM control | 23.04 | 3.137 | 3.137 | – | – | 4096 | 169,627,218 |
| teacher drafts, visible status | 39.10 | 3.666 | 4.657 | 1.743 | 0.752 | 4096 | 169,628,755 |
| teacher drafts, hidden status | 41.35 | 3.722 | 4.670 | 1.743 | 0.794 | 4096 | 169,627,219 |
| uniform drafts, visible status | 29.47 | 3.383 | 6.125 | 3.269 | 0.527 | 4096 | 169,628,755 |

### Sample quality beside the baselines

Column names: `mdlm`, `remdm`, `proseco` are the released checkpoints (E0); `td-mdlm-control` is the E1
control; `td-teacher-visible`, `td-teacher-hidden`, `td-uniform-visible` are the E2 arms.

**gen-PPL**

| T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 100.9 | 94.6 | 118.4 | 108.4 | 111.4 | 145.6 | 181.9 |
| 64 | 72.7 | 60.9 | 40.8 | 77.4 | 86.4 | 112.2 | 152.8 |
| 128 | 60.3 | 42.7 | 23.0 | 64.1 | 75.4 | 97.4 | 140.4 |
| 256 | 54.7 | 30.7 | 16.5 | 58.0 | 70.2 | 89.8 | 135.4 |
| 512 | 52.4 | 21.7 | 13.3 | 54.9 | 68.5 | 86.9 | 132.5 |
| 1024 | 51.1 | 28.7 | 10.9 | 53.3 | 67.3 | 85.8 | 132.3 |

**MAUVE**

| T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.007 | 0.007 | 0.006 | 0.007 | 0.006 | 0.005 | 0.005 |
| 64 | 0.010 | 0.019 | 0.037 | 0.010 | 0.008 | 0.006 | 0.005 |
| 128 | 0.016 | 0.067 | 0.311 | 0.018 | 0.011 | 0.007 | 0.006 |
| 256 | 0.024 | 0.193 | 0.602 | 0.019 | 0.014 | 0.008 | 0.006 |
| 512 | 0.035 | 0.345 | 0.653 | 0.029 | 0.015 | 0.008 | 0.006 |
| 1024 | 0.039 | 0.387 | 0.615 | 0.028 | 0.017 | 0.008 | 0.006 |

**entropy**

| T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 5.598 | 5.579 | 5.634 | 5.604 | 5.618 | 5.624 | 5.651 |
| 64 | 5.549 | 5.506 | 5.541 | 5.556 | 5.581 | 5.590 | 5.641 |
| 128 | 5.506 | 5.427 | 5.450 | 5.515 | 5.553 | 5.564 | 5.631 |
| 256 | 5.482 | 5.335 | 5.367 | 5.490 | 5.535 | 5.542 | 5.629 |
| 512 | 5.467 | 5.205 | 5.298 | 5.468 | 5.519 | 5.529 | 5.625 |
| 1024 | 5.454 | 5.368 | 5.221 | 5.453 | 5.506 | 5.520 | 5.621 |

**NFE (network calls per sample)**

| T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 33.0 | 33.0 | 32.0 | 33.0 | 33.0 | 33.0 | 33.0 |
| 64 | 65.0 | 65.0 | 63.8 | 65.0 | 65.0 | 65.0 | 65.0 |
| 128 | 129.0 | 129.0 | 126.8 | 129.0 | 129.0 | 129.0 | 129.0 |
| 256 | 252.3 | 256.9 | 251.8 | 252.3 | 256.9 | 256.9 | 256.9 |
| 512 | 444.1 | 512.1 | 500.4 | 444.1 | 503.8 | 503.8 | 503.8 |
| 1024 | 649.0 | 956.2 | 992.2 | 649.0 | 886.8 | 886.9 | 886.9 |

**reviews that changed the draft (fraction)**

| T | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- |
| 32 | 0.261 | 0.227 | 0.279 |
| 64 | 0.248 | 0.214 | 0.273 |
| 128 | 0.240 | 0.207 | 0.270 |
| 256 | 0.236 | 0.203 | 0.268 |
| 512 | 0.233 | 0.201 | 0.266 |
| 1024 | 0.232 | 0.200 | 0.266 |

**first drafts: gen-PPL**

| T | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- |
| 32 | 525.9 | 527.7 | 3777.9 |
| 64 | 401.1 | 399.5 | 3372.0 |
| 128 | 340.0 | 338.6 | 3167.5 |
| 256 | 309.0 | 305.7 | 3076.6 |
| 512 | 296.6 | 293.2 | 3013.7 |
| 1024 | 288.9 | 286.8 | 2981.7 |

**first drafts: entropy**

| T | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- |
| 32 | 5.765 | 5.770 | 6.112 |
| 64 | 5.725 | 5.732 | 6.098 |
| 128 | 5.696 | 5.703 | 6.088 |
| 256 | 5.676 | 5.679 | 6.084 |
| 512 | 5.661 | 5.666 | 6.080 |
| 1024 | 5.649 | 5.658 | 6.076 |

**draft-stage occupancy (mean over steps)**

| T | td-teacher-visible | td-teacher-hidden | td-uniform-visible |
| --- | --- | --- | --- |
| 32 | 0.341 | 0.341 | 0.341 |
| 64 | 0.337 | 0.337 | 0.337 |
| 128 | 0.335 | 0.335 | 0.335 |
| 256 | 0.334 | 0.334 | 0.334 |
| 512 | 0.334 | 0.334 | 0.334 |
| 1024 | 0.333 | 0.334 | 0.334 |

"First drafts" scores the sequence made of each position's draft token at the moment it was proposed,
before any review.

Regenerate: `python scripts/owt_table.py --markdown --compare mdlm remdm proseco td-mdlm-control td-teacher-visible td-teacher-hidden td-uniform-visible`
from `dsd/`. Jobs: `bash slurm/submit_owt_arms.sh` (see `dsd/docs/owt_arm_eval.md`).

## Caveats

- One training seed and one sampling seed per row; there is no seed spread, so small gaps are not
  established.
- The exact-nucleus variant was not run for the round-1 arms.
- Correction diagnostics (wrong-to-correct and correct-to-wrong review rates) were not computed for
  round 1 when this file was written.
- The review ablations (hide other drafts; randomise the reviewed draft) at length 1024 were still
  running when this file was written and are not included.
- The likelihood table uses 4,096 validation blocks; the `bound_*` lines above use all 110,473.
