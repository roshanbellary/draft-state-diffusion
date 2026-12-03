# OpenWebText: hardening batch (2026-12-02)

Checks of the headline result (teacher drafts, visible status, ρ = 0.5, repeated review at η = 0.2)
that were run after the paper draft was written. Earlier results: `results_owt_round1.md`,
`results_owt_round2.md` and the consolidated `paper_results.md`. Day-by-day record with job IDs:
`brainstorming/11-progress-log.md`. The paper (`paper/main.tex`) incorporates this page.

Protocol as everywhere else: length 1024, 5,000 samples, bf16 nucleus (`--precision upstream`),
gen-PPL under GPT-2 Large, unigram entropy (data 5.441), MAUVE against 5,000 validation blocks.
Raw files: `results/owt/<name>/T<T>_seed<seed>.json` (not in git).

## Summary

| question | answer |
|---|---|
| Do we beat ProSeCo at equal diversity? | On gen-PPL only at T = 32; ProSeCo is 4–14% ahead from T = 64. On MAUVE, with each model at its best nucleus p, we are ahead at every T ≤ 256. |
| Was ReMDM helped or hurt by using the released MDLM? | Helped: on our matched 20k-step control it is worse at every T. |
| Does the tag matter at ρ = 0.5 without repeated review? | Yes: hidden is 43–67 gen-PPL worse. |
| Does η = 0.2 hold on sampling seeds not used to choose it? | gen-PPL and entropy yes; MAUVE at T = 128 is 0.43, not the 0.535 of the selection seed. |
| How noisy is MAUVE for the baselines? | About ±0.01 at T = 128; ours is up to ±0.06. |
| Does a higher wrong-draft rate or longer training help? | Not evaluated: both checkpoints were trained, their sample evaluations were cancelled when experiments were closed for the submission. |

## 1. Nucleus sweep (quality against diversity)

Sampling seed 1. Cells: gen-PPL / entropy / MAUVE. "ours" is ρ = 0.5 visible with η = 0.2
(`td-teacher-visible-rho050-redraft02[-p*]`); ProSeCo is the released checkpoint (`proseco[-p*]`);
ReMDM is capped remasking at η = 0.04 on the released MDLM (`remdm[-p*]`). p = 0.9 is the published
protocol.

| p | model | T = 32 | T = 64 | T = 128 | T = 256 |
|---|---|---|---|---|---|
| 0.8 | ours | 32.0 / 5.352 / .045 | 20.9 / 5.277 / .201 | 15.3 / 5.185 / .369 | 12.0 / 5.092 / .352 |
| 0.85 | ours | 41.2 / 5.436 / .028 | 25.7 / 5.367 / .215 | 18.2 / 5.291 / .500 | 13.8 / 5.208 / .556 |
| 0.9 | ours | 52.9 / 5.501 / .016 | 31.4 / 5.433 / .181 | 20.9 / 5.356 / .535 | 15.2 / 5.272 / .633 |
| 0.95 | ours | 75.3 / 5.577 / .011 | 42.6 / 5.511 / .106 | 27.0 / 5.439 / .448 | 18.6 / 5.358 / .692 |
| 1.0 | ours | 114.5 / 5.659 / .007 | 65.9 / 5.604 / .027 | 42.1 / 5.546 / .156 | 29.1 / 5.485 / .576 |
| 0.8 | ProSeCo | 60.2 / 5.433 / .007 | 24.7 / 5.367 / .057 | 15.3 / 5.268 / .255 | 11.4 / 5.170 / .357 |
| 0.85 | ProSeCo | 82.2 / 5.531 / .007 | 30.9 / 5.455 / .052 | 18.4 / 5.362 / .325 | 13.6 / 5.273 / .480 |
| 0.9 | ProSeCo | 118.4 / 5.634 / .006 | 40.8 / 5.541 / .037 | 23.0 / 5.450 / .311 | 16.5 / 5.367 / .602 |
| 0.95 | ProSeCo | 183.3 / 5.735 / .005 | 57.7 / 5.631 / .024 | 30.4 / 5.538 / .221 | 21.2 / 5.465 / .592 |
| 1.0 | ProSeCo | 339.1 / 5.858 / .005 | 100.6 / 5.736 / .011 | 48.3 / 5.645 / .081 | 32.0 / 5.576 / .382 |
| 0.8 | ReMDM | 32.9 / 5.212 / .012 | 22.1 / 5.120 / .055 | 15.8 / 4.992 / .125 | 11.4 / 4.829 / .123 |
| 0.85 | ReMDM | 59.1 / 5.450 / .010 | 37.3 / 5.355 / .036 | 25.7 / 5.244 / .169 | 17.9 / 5.106 / .252 |
| 0.9 | ReMDM | 94.6 / 5.579 / .007 | 60.9 / 5.506 / .019 | 42.7 / 5.427 / .067 | 30.7 / 5.335 / .193 |
| 0.95 | ReMDM | 155.4 / 5.692 / .006 | 106.7 / 5.642 / .008 | 84.6 / 5.602 / .012 | 69.6 / 5.560 / .023 |
| 1.0 | ReMDM | 225.6 / 5.764 / .005 | 174.5 / 5.736 / .006 | 161.2 / 5.730 / .006 | 177.4 / 5.753 / .007 |

- **gen-PPL at equal entropy** (pairs of runs that land at nearly the same entropy):
  T = 32, ours 41.2 at 5.436 against ProSeCo 60.2 at 5.433; T = 64, 25.7 against 24.7 at 5.367;
  T = 128, 20.9 at 5.356 against 18.4 at 5.362; T = 256, 15.2 at 5.272 against 13.6 at 5.273.
- **Best MAUVE over p**: ours .045 / .215 / .500 / .692; ProSeCo .007 / .057 / .325 / .606; ReMDM
  .012 / .055 / .169 / .252. The best p was read off this one seed for all three; the margin over
  ProSeCo at T = 256 is within the seed spread of our MAUVE (section 4).

## 2. ReMDM on the matched control

`remdm-on-control`: the published ReMDM sampler on `checkpoints/td_owt_r1_mdlm_control/final.pt`.

| | T = 32 | T = 64 | T = 128 | T = 256 |
|---|---|---|---|---|
| ReMDM, released MDLM | 94.6 / 5.579 / .007 | 60.9 / 5.506 / .019 | 42.7 / 5.427 / .067 | 30.7 / 5.335 / .193 |
| ReMDM, MDM control (20k ft) | 103.8 / 5.587 / .007 | 66.3 / 5.513 / .012 | 47.0 / 5.434 / .050 | 33.8 / 5.339 / .135 |

## 3. Hidden status at ρ = 0.5, default sampler

`td-teacher-hidden-rho050` (config `td_owt_r2_teacher_hidden_rho050.yaml`, validation PPL 67.45)
against `td-teacher-visible-rho050` (58.80), no repeated review, sampling seed 1.

| | T = 32 | T = 64 | T = 128 | T = 256 |
|---|---|---|---|---|
| visible | 98.4 / 5.575 / .006 | 79.5 / 5.550 / .008 | 70.6 / 5.528 / .012 | 66.7 / 5.509 / .014 |
| hidden | 165.5 / 5.586 / .005 | 132.6 / 5.561 / .005 | 116.3 / 5.537 / .005 | 109.6 / 5.522 / .005 |

## 4. Sampling seeds

MAUVE per sampling seed (1, 2, 3); gen-PPL and entropy do not move (sd ≤ 0.4 and ≤ 0.004).

| | T = 32 | T = 64 | T = 128 | T = 256 |
|---|---|---|---|---|
| ours, η = 0.2 | .016, .017, .019 | .181, .148, .204 | .535, .423, .440 | .633, .621, .653 |
| ProSeCo | .006, .006, .006 | .037, .038, .038 | .311, .322, .318 | .602, .610, (seed 3 not in yet) |
| ReMDM | .007, .007, .007 | .019, .017, .017 | .067, .076, .063 | .193, .234, (seed 3 not in yet) |

η = 0.2 was chosen on seed 1. On seeds 2 and 3 our gen-PPL is 53.1 / 31.4 / 20.9 / 15.2 and MAUVE
.018 / .176 / .431 / .637, so the seed-1 MAUVE at T = 128 is optimistic by about 0.1.

## 5. Trained, not evaluated

| checkpoint | config | validation PPL |
|---|---|---|
| `checkpoints/td_owt_r2_teacher_visible_rho075` | `td_owt_r2_teacher_visible_rho075.yaml`, 20k steps | 88.5 (ρ = 0.5: 58.80) |
| `checkpoints/td_owt_r2_teacher_visible_rho050_40k` | the ρ = 0.5 run resumed from step 20,000 to 40,000 | 57.96 |

To evaluate one (from `dsd/`, about 3 hours on a slice):

```bash
sbatch --job-name=owt-rho075-rd02 --time=05:00:00 --export=ALL,STAGE=sample,ARGS="--config draft --ckpt checkpoints/td_owt_r2_teacher_visible_rho075/final.pt --name td-teacher-visible-rho075-redraft02 --redraft-eta 0.2 --T 32 64 128 256 --seed 1 --num-samples 5000 --batch 128 --fwd-batch 128 --precision upstream" slurm/eval_owt.sbatch
```

## 6. Open: sampling after the merge of `main`

128 samples at T = 32, η = 0.2 drawn after the merge (`check-merge-redraft02`) differ from the cached
pre-merge samples in 98.9% of tokens, while the statistics agree (gen-PPL 54.3 on 128 samples against
52.9 on 5,000; entropy 5.508 against 5.501). The merge did not change the code path of `sample_draft`
for these arms. Whether two identical runs give identical tokens was not tested (the two check jobs
were cancelled). Every number in the paper's main table was produced before the merge; sections 1–3
of this page were produced after it.
