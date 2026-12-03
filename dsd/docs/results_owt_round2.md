# OpenWebText results: round 2 (wrong-draft rate)

Committed record of the numbers in `dsd/results/owt/`, `dsd/results/owt_diag/` and
`dsd/checkpoints/td_owt_r2_*/report.json`, which are gitignored. Every number below was generated from
those files on 2026-11-27; nothing is copied by hand. Baselines, round 1 and the protocol:
`dsd/docs/results_owt_round1.md`. Narrative and interpretation: `brainstorming/11-progress-log.md`
(entry of 2026-11-26).

## What round 2 changes

Round 1 trained every draft arm with a wrong-draft fraction ρ = 0.25, while the model's own drafts at
sampling time are wrong far more often. Round 2 repeats the teacher-draft, visible-status arm with a
higher rate, everything else unchanged (20,000 steps from the official MDLM checkpoint, effective
batch 256, lr 1e-4, EMA 0.999, one training seed):

- `td-teacher-visible-rho050`: ρ = 0.5 for every sequence (`configs/td_owt_r2_teacher_visible_rho050.yaml`);
- `td-teacher-visible-rho-mixed`: ρ(x) uniform on [0, 1), a hash of the sequence, not given to the
  model (`configs/td_owt_r2_teacher_visible_rho_mixed.yaml`).

## Likelihood bound on validation

From `report.json` (`valid_extra`), one Monte-Carlo draw per block. Bound = proposal + review − credit.

| arm | PPL (≤) | bound, nats/token | proposal term | credit | review term | blocks |
|---|---|---|---|---|---|---|
| MDLM control (round 1) | 23.04 | 3.137 | 3.137 | – | – | 4096 |
| teacher, visible, ρ = 0.25 (round 1) | 39.10 | 3.666 | 4.657 | 1.743 | 0.752 | 4096 |
| teacher, visible, ρ = 0.5 | 58.80 | 4.074 | 5.714 | 3.054 | 1.413 | 4096 |
| teacher, visible, ρ(x) ~ U[0, 1) | 61.54 | 4.120 | 5.592 | 2.870 | 1.397 | 4096 |

## Sample quality

5,000 samples of length 1024 per cell, one sampling seed, nucleus p = 0.9 in bf16 as in round 1.
Regenerate from `dsd/`: `python scripts/owt_table.py --markdown --compare mdlm remdm proseco td-mdlm-control td-teacher-visible td-teacher-visible-rho-mixed td-teacher-visible-rho050`

gen-PPL
T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | --- | --- | --- | --- | ---
32 | 100.9 | 94.6 | 118.4 | 108.4 | 111.4 | 102.3 | 98.4
64 | 72.7 | 60.9 | 40.8 | 77.4 | 86.4 | 81.1 | 79.5
128 | 60.3 | 42.7 | 23.0 | 64.1 | 75.4 | 72.8 | 70.6
256 | 54.7 | 30.7 | 16.5 | 58.0 | 70.2 | 68.9 | 66.7
512 | 52.4 | 21.7 | 13.3 | 54.9 | 68.5 | 66.9 | 64.6
1024 | 51.1 | 28.7 | 10.9 | 53.3 | 67.3 | 65.7 | 63.8

MAUVE
T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | --- | --- | --- | --- | ---
32 | 0.007 | 0.007 | 0.006 | 0.007 | 0.006 | 0.006 | 0.006
64 | 0.010 | 0.019 | 0.037 | 0.010 | 0.008 | 0.008 | 0.008
128 | 0.016 | 0.067 | 0.311 | 0.018 | 0.011 | 0.011 | 0.012
256 | 0.024 | 0.193 | 0.602 | 0.019 | 0.014 | 0.011 | 0.014
512 | 0.035 | 0.345 | 0.653 | 0.029 | 0.015 | 0.014 | 0.014
1024 | 0.039 | 0.387 | 0.615 | 0.028 | 0.017 | 0.015 | 0.017

entropy
T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | --- | --- | --- | --- | ---
32 | 5.598 | 5.579 | 5.634 | 5.604 | 5.618 | 5.555 | 5.575
64 | 5.549 | 5.506 | 5.541 | 5.556 | 5.581 | 5.535 | 5.550
128 | 5.506 | 5.427 | 5.450 | 5.515 | 5.553 | 5.523 | 5.528
256 | 5.482 | 5.335 | 5.367 | 5.490 | 5.535 | 5.515 | 5.509
512 | 5.467 | 5.205 | 5.298 | 5.468 | 5.519 | 5.505 | 5.495
1024 | 5.454 | 5.368 | 5.221 | 5.453 | 5.506 | 5.498 | 5.488

NFE (network calls per sample)
T | mdlm | remdm | proseco | td-mdlm-control | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | --- | --- | --- | --- | ---
32 | 33.0 | 33.0 | 32.0 | 33.0 | 33.0 | 33.0 | 33.0
64 | 65.0 | 65.0 | 63.8 | 65.0 | 65.0 | 65.0 | 65.0
128 | 129.0 | 129.0 | 126.8 | 129.0 | 129.0 | 129.0 | 129.0
256 | 252.3 | 256.9 | 251.8 | 252.3 | 256.9 | 256.9 | 256.9
512 | 444.1 | 512.1 | 500.4 | 444.1 | 503.8 | 503.7 | 503.7
1024 | 649.0 | 956.2 | 992.2 | 649.0 | 886.8 | 886.7 | 886.7

reviews that changed the draft (fraction)
T | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | ---
32 | 0.261 | 0.890 | 0.538
64 | 0.248 | 0.797 | 0.525
128 | 0.240 | 0.667 | 0.518
256 | 0.236 | 0.562 | 0.514
512 | 0.233 | 0.503 | 0.512
1024 | 0.232 | 0.465 | 0.511

first drafts: gen-PPL
T | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | ---
32 | 525.9 | 4163.4 | 1473.0
64 | 401.1 | 2736.4 | 1233.0
128 | 340.0 | 1575.6 | 1101.7
256 | 309.0 | 978.9 | 1027.4
512 | 296.6 | 738.4 | 988.3
1024 | 288.9 | 619.8 | 969.4

first drafts: entropy
T | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | ---
32 | 5.765 | 6.147 | 5.917
64 | 5.725 | 6.061 | 5.890
128 | 5.696 | 5.959 | 5.868
256 | 5.676 | 5.879 | 5.850
512 | 5.661 | 5.831 | 5.838
1024 | 5.649 | 5.801 | 5.832

draft-stage occupancy (mean over steps)
T | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | ---
32 | 0.341 | 0.341 | 0.341
64 | 0.337 | 0.337 | 0.337
128 | 0.335 | 0.335 | 0.335
256 | 0.334 | 0.334 | 0.334
512 | 0.334 | 0.334 | 0.334
1024 | 0.333 | 0.334 | 0.334

## Review ablations

"hide_others": the other draft positions are shown as masks when a draft is reviewed.
"random_self": the reviewed position's own draft is replaced by a random token. T = 32 and 128 only.
Each ablation costs one extra forward pass per review step (last table).

gen-PPL
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 111.4 | 171.6 | 1221.6 | 102.3 | 197.8 | 105.4 | 98.4 | 163.8 | 229.7
64 | 86.4 | - | - | 81.1 | - | - | 79.5 | - | -
128 | 75.4 | 115.9 | 308.2 | 72.8 | 177.3 | 91.2 | 70.6 | 120.3 | 118.7
256 | 70.2 | - | - | 68.9 | - | - | 66.7 | - | -
512 | 68.5 | - | - | 66.9 | - | - | 64.6 | - | -
1024 | 67.3 | - | - | 65.7 | - | - | 63.8 | - | -

MAUVE
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 0.006 | 0.005 | 0.005 | 0.006 | 0.005 | 0.006 | 0.006 | 0.005 | 0.005
64 | 0.008 | - | - | 0.008 | - | - | 0.008 | - | -
128 | 0.011 | 0.005 | 0.006 | 0.011 | 0.005 | 0.008 | 0.012 | 0.005 | 0.007
256 | 0.014 | - | - | 0.011 | - | - | 0.014 | - | -
512 | 0.015 | - | - | 0.014 | - | - | 0.014 | - | -
1024 | 0.017 | - | - | 0.015 | - | - | 0.017 | - | -

entropy
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 5.618 | 5.612 | 5.971 | 5.555 | 5.623 | 5.420 | 5.575 | 5.558 | 5.621
64 | 5.581 | - | - | 5.535 | - | - | 5.550 | - | -
128 | 5.553 | 5.548 | 5.740 | 5.523 | 5.642 | 5.483 | 5.528 | 5.513 | 5.555
256 | 5.535 | - | - | 5.515 | - | - | 5.509 | - | -
512 | 5.519 | - | - | 5.505 | - | - | 5.495 | - | -
1024 | 5.506 | - | - | 5.498 | - | - | 5.488 | - | -

NFE (network calls per sample)
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 33.0 | 33.0 | 33.0 | 33.0 | 33.0 | 33.0 | 33.0 | 33.0 | 33.0
64 | 65.0 | - | - | 65.0 | - | - | 65.0 | - | -
128 | 129.0 | 129.0 | 129.0 | 129.0 | 129.0 | 129.0 | 129.0 | 129.0 | 129.0
256 | 256.9 | - | - | 256.9 | - | - | 256.9 | - | -
512 | 503.8 | - | - | 503.7 | - | - | 503.7 | - | -
1024 | 886.8 | - | - | 886.7 | - | - | 886.7 | - | -

reviews that changed the draft (fraction)
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 0.261 | 0.304 | 0.848 | 0.890 | 0.753 | 0.936 | 0.538 | 0.624 | 0.865
64 | 0.248 | - | - | 0.797 | - | - | 0.525 | - | -
128 | 0.240 | 0.291 | 0.768 | 0.667 | 0.562 | 0.868 | 0.518 | 0.618 | 0.826
256 | 0.236 | - | - | 0.562 | - | - | 0.514 | - | -
512 | 0.233 | - | - | 0.503 | - | - | 0.512 | - | -
1024 | 0.232 | - | - | 0.465 | - | - | 0.511 | - | -

first drafts: gen-PPL
T | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | ---
32 | 525.9 | 4163.4 | 1473.0
64 | 401.1 | 2736.4 | 1233.0
128 | 340.0 | 1575.6 | 1101.7
256 | 309.0 | 978.9 | 1027.4
512 | 296.6 | 738.4 | 988.3
1024 | 288.9 | 619.8 | 969.4

first drafts: entropy
T | td-teacher-visible | td-teacher-visible-rho-mixed | td-teacher-visible-rho050
--- | --- | --- | ---
32 | 5.765 | 6.147 | 5.917
64 | 5.725 | 6.061 | 5.890
128 | 5.696 | 5.959 | 5.868
256 | 5.676 | 5.879 | 5.850
512 | 5.661 | 5.831 | 5.838
1024 | 5.649 | 5.801 | 5.832

draft-stage occupancy (mean over steps)
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 0.341 | 0.341 | 0.341 | 0.341 | 0.341 | 0.341 | 0.341 | 0.341 | 0.341
64 | 0.337 | - | - | 0.337 | - | - | 0.337 | - | -
128 | 0.335 | 0.335 | 0.335 | 0.335 | 0.335 | 0.335 | 0.335 | 0.335 | 0.335
256 | 0.334 | - | - | 0.334 | - | - | 0.334 | - | -
512 | 0.334 | - | - | 0.334 | - | - | 0.334 | - | -
1024 | 0.333 | - | - | 0.334 | - | - | 0.334 | - | -

ablation forward passes per sample
T | td-teacher-visible | td-teacher-visible-hide_others | td-teacher-visible-random_self | td-teacher-visible-rho-mixed | td-teacher-visible-rho-mixed-hide_others | td-teacher-visible-rho-mixed-random_self | td-teacher-visible-rho050 | td-teacher-visible-rho050-hide_others | td-teacher-visible-rho050-random_self
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
32 | 0.0 | 31.5 | 31.5 | 0.0 | 31.5 | 31.5 | 0.0 | 31.5 | 31.5
64 | 0.0 | - | - | 0.0 | - | - | 0.0 | - | -
128 | 0.0 | 119.6 | 119.6 | 0.0 | 119.6 | 119.6 | 0.0 | 119.6 | 119.6
256 | 0.0 | - | - | 0.0 | - | - | 0.0 | - | -
512 | 0.0 | - | - | 0.0 | - | - | 0.0 | - | -
1024 | 0.0 | - | - | 0.0 | - | - | 0.0 | - | -

## Correction diagnostics

`scripts/diag_td_owt.py` on 512 validation blocks at t in [0.1, 0.25, 0.5, 0.75, 0.9, 0.97]. Fractions of reviewed
draft positions. "Wrong" means different from the held-out true token. w2c: wrong drafts the review
corrects (fraction of wrong drafts); c2w: correct drafts it breaks (fraction of correct drafts); net
repair = wrong before − wrong after. "Kernel drafts" come from the training kernel; "own drafts" are
sampled from the model's proposal head at masked positions.

| arm | drafts and review | wrong before | w2c | c2w | net repair | wrong after |
|---|---|---|---|---|---|---|
| round 1, ρ = 0.25 | kernel drafts, sampled review | 0.250 | 0.336 | 0.122 | -0.008 | 0.258 |
| round 1, ρ = 0.25 | kernel drafts, greedy review | 0.250 | 0.365 | 0.019 | +0.077 | 0.173 |
| round 1, ρ = 0.25 | own drafts, sampled review | 0.825 | 0.077 | 0.049 | +0.055 | 0.770 |
| round 1, ρ = 0.25 | own drafts, greedy review | 0.825 | 0.080 | 0.012 | +0.063 | 0.761 |
| round 1, ρ = 0.25 | own drafts, 10% of the context final, sampled review | 0.856 | 0.060 | 0.057 | +0.043 | 0.813 |
| ρ = 0.5 | kernel drafts, sampled review | 0.499 | 0.332 | 0.268 | +0.031 | 0.468 |
| ρ = 0.5 | kernel drafts, greedy review | 0.500 | 0.376 | 0.060 | +0.159 | 0.342 |
| ρ = 0.5 | own drafts, sampled review | 0.874 | 0.129 | 0.096 | +0.101 | 0.773 |
| ρ = 0.5 | own drafts, greedy review | 0.875 | 0.144 | 0.025 | +0.123 | 0.752 |
| ρ = 0.5 | own drafts, 10% of the context final, sampled review | 0.899 | 0.102 | 0.113 | +0.081 | 0.818 |
| ρ(x) ~ U[0, 1) | kernel drafts, sampled review | 0.508 | 0.324 | 0.184 | +0.074 | 0.434 |
| ρ(x) ~ U[0, 1) | kernel drafts, greedy review | 0.509 | 0.375 | 0.046 | +0.168 | 0.341 |
| ρ(x) ~ U[0, 1) | own drafts, sampled review | 0.804 | 0.066 | 0.080 | +0.038 | 0.767 |
| ρ(x) ~ U[0, 1) | own drafts, greedy review | 0.804 | 0.075 | 0.023 | +0.056 | 0.749 |
| ρ(x) ~ U[0, 1) | own drafts, 10% of the context final, sampled review | 0.895 | 0.112 | 0.200 | +0.079 | 0.816 |

Learned scalars at the end of training:

| arm | gate | copy logit |
|---|---|---|
| round 1, ρ = 0.25 | 0.778 | 2.159 |
| ρ = 0.5 | 0.731 | 1.356 |
| ρ(x) ~ U[0, 1) | 0.717 | 0.685 |

## Caveats

- One training seed and one sampling seed per row; there is no seed spread, so small gaps (including
  the T = 32 gap to the control) are not established.
- Gen-PPL should be read with entropy: the round-2 arms have lower entropy than the control at T = 32.
- The exact-nucleus variant was not run for any fine-tuned arm.
- The likelihood table uses 4,096 validation blocks.
- The round-2 evaluation ran on full `dgx-b200` GPUs, round 1 on `b200-mig90` slices; the code and
  settings are the same.
