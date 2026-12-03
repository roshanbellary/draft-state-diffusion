# Draft-State Diffusion

Code, experiment records and manuscript source for the paper **"Draft-State Diffusion: Visible
Tentative Tokens for Discrete Sequence Generation"** (CIS 6270 Discrete Generative Models, Fall 2026,
Project 2).

In masked diffusion a token is final once it is unmasked. Draft-state diffusion adds a third
per-position stage, *draft*, between mask and final. The reverse process *proposes* a draft at a
masked position and later *reviews* it, keeping or replacing its value, and the denoiser sees which
tokens are drafts. Training corrupts sequences with drafts that are wrong with probability ρ, the
wrong values drawn from a frozen masked-diffusion teacher, under a likelihood bound corrected by the
exact entropy of the draft variable. An optional sampler, *redraft*, returns final tokens to the
draft stage with their values kept, so they are reviewed again.

Main results (details, uncertainty and caveats in the paper):

- **OpenWebText**, teacher drafts, visible status, ρ = 0.5, redraft η = 0.2: gen-PPL 53.2 / 31.4 /
  21.0 / 15.3 at 32 / 64 / 128 / 256 steps (sd ≤ 0.2 over three training seeds), against 94.6 / 60.9 /
  42.7 / 30.7 for ReMDM and 118.4 / 40.8 / 23.0 / 16.5 for ProSeCo. MAUVE at 128 steps is
  0.51 ± 0.05 against 0.07 and 0.31. Unigram entropy is about 0.09 nats below ProSeCo, η was chosen
  on these metrics, and the advantage is gone by 512 steps.
- A status-blind (hidden) control trained on identical corruptions is worse on OpenWebText at every
  step budget.
- **Codons**, without remasking: the share of well-formed genes is 0.37 / 0.68 / 0.80 at 16 / 64 / 256
  steps against 0.00 / 0.01 / 0.38 for the masked-diffusion control. Masked diffusion with its best
  remasking strength is ahead beyond 16 steps. **DNA** is close to a tie.
- Likelihood bounds are worse than masked diffusion on every dataset.

## Contents

1. [Repository layout](#1-repository-layout)
2. [Setup](#2-setup)
3. [Checks that run on a CPU in minutes](#3-checks-that-run-on-a-cpu-in-minutes)
4. [Data and pretrained components](#4-data-and-pretrained-components)
5. [Reproducing the experiments](#5-reproducing-the-experiments)
6. [Regenerating the tables and figures](#6-regenerating-the-tables-and-figures)
7. [From the paper to the code](#7-from-the-paper-to-the-code)
8. [Tracing a number to its run](#8-tracing-a-number-to-its-run)
9. [Implementation notes and restrictions](#9-implementation-notes-and-restrictions)
10. [Attribution](#10-attribution)

## 1. Repository layout

```
dsd/                        model code; the commands of sections 4-6 run from here
  dsd/                      Python package
    teacher_draft.py          the method: arms, draft kernels, loss, bound (paper Sec. 4.1-4.2)
    draft_samplers.py         sampler, repeated review (redraft), review ablations (Sec. 4.3, Alg. 2)
    train_teacher_draft.py    training CLI for the draft arms and the MDM control (Alg. 1)
    train_mdlm.py             shared training loop; masked diffusion from scratch (DNA, codons, text8)
    upstream_ckpt.py          loader for the released MDLM and ProSeCo checkpoints
    upstream_samplers.py      MDLM, ReMDM and ProSeCo samplers under the published protocol
    draft_diagnostics.py      review repair and damage rates
    owt_data.py, dna_data.py, codon_data.py, lm1b_data.py, data_sources.py     datasets
    owt_metrics.py            gen-PPL, unigram entropy, MAUVE
    bio_metrics.py, bio_judge.py   k-mer, gene-structure and diversity metrics; autoregressive judge
    dit.py, ema.py            DiT backbone and EMA, ported from MDLM
    mdlm.py, noise.py         masked diffusion (MDLM) reimplemented: stage-1 models for DNA and codons, text8
    draft_state.py            earlier teacher-free model (LM1B and text8, App. D)
    remdm.py, proseco.py      ReMDM and ProSeCo reimplemented at text8 scale (not behind paper numbers)
    selfcorr.py, block*.py    block self-correction, a side experiment that is not in the paper
  configs/                  one YAML per training run
  scripts/                  evaluation, diagnostics, tables and figures
  slurm/                    job scripts as submitted on the training cluster
  tests/                    unit tests
  docs/                     result records and design notes; docs/figures/ holds generated output
  results/                  small committed raw results (copy-process sweeps, side experiment)
enumeration/                exact checks on tiny vocabularies (App. A)
text8/                      text8 data and evaluation pipeline (copy-process experiment, App. D)
paper/                      manuscript source: main.tex, references.bib, figures/, make_figures.py
scripts/                    shared SLURM launcher
```

Each of `dsd/`, `text8/`, `enumeration/` and `dsd/slurm/` has its own README with more detail.

## 2. Setup

Developed with Python 3.12 and PyTorch 2.7. Tests, exact checks and figure regeneration run on a
CPU. Training and sampling need a CUDA GPU (section 9 lists what was used).

```bash
python3 -m venv text8/.venv && source text8/.venv/bin/activate
pip install -r text8/requirements.txt       # torch>=2.7, numpy, pyyaml, pytest
pip install -r dsd/requirements-lm1b.txt    # transformers, tokenizers, huggingface_hub, pyarrow, wandb
pip install safetensors mauve-text faiss-cpu scikit-learn matplotlib   # released weights, MAUVE, figures
```

The environment lives at `text8/.venv` because the job scripts in `dsd/slurm/` call
`../text8/.venv/bin/python` by default; set `PYTHON=<interpreter>` to use another one. On a B200 the
PyTorch build must support CUDA 12.8 or later. Weights & Biases logging is off unless you run
`wandb login`.

## 3. Checks that run on a CPU in minutes

None of these needs data, a checkpoint or a GPU.

```bash
# exact enumeration of the process, loss and bound (paper App. A)
cd enumeration
python ct_checks.py       # continuous-time process of the paper: 7,028 assertions, about 10 s
python run_checks.py      # finite-step formulation of the outline: 233 scenario-checks, about 30 s
python -m pytest -q       # the same checks with negative controls, about 1 min

# unit tests of the implementation
cd ../dsd   && python -m pytest tests -q     # about 7 min on 4 cores
cd ../text8 && python -m pytest tests -q     # about 15 s

# every figure of the paper as a vector PDF (section 6 also regenerates the tables)
cd ../dsd && python ../paper/make_figures.py
```

One test of the side experiment, `test_selfcorrection_converges_to_ar` in
`dsd/tests/test_selfcorr.py`, needs several GB of memory. On a small machine skip it with
`python -m pytest tests -q -k "not converges_to_ar"`; nothing in the paper depends on it.

The tests that tie the implementation to the paper are in `dsd/tests/test_teacher_draft.py` and
`dsd/tests/test_draft_samplers.py`:

- the Monte-Carlo loss and the sampler's law against the exact enumeration
  (`test_monte_carlo_bound_and_sampler_match_enumeration`);
- the draft kernel: wrong fraction equal to ρ, credit equal to the brute-force entropy, no position
  sees its own token (`test_teacher_kernel`, `test_uniform_kernel`);
- the visible arm at initialization reproduces the source masked-diffusion model bit for bit
  (`test_step0_equivalence_visible`), and the hidden arm cannot tell a draft from a final token
  (`test_hidden_status_is_invisible`);
- the MDM control equals the reference MDLM (`test_mdlm_arm_matches_dsd_mdlm`);
- step probabilities of the sampler and of redraft, and the count of network calls
  (`test_draft_step_probs`, `test_runs_counts_calls_and_is_deterministic`);
- a full run on synthetic data: train, checkpoint, bound, samples, diagnostics, stop and resume
  (`test_train_from_checkpoint_end_to_end`);
- compared arms differ only in the intended config keys (`test_shipped_owt_configs`,
  `test_round2_hidden_config_differs_from_visible_only_in_arm`).

`dsd/tests/test_bio.py` covers the DNA and codon splits and metrics.

## 4. Data and pretrained components

Prepared data goes to `dsd/data/`, checkpoints to `dsd/checkpoints/`, results to `dsd/results/`.
All three are gitignored. Commands run from `dsd/`.

| Dataset | Source | Command | Result |
|---|---|---|---|
| OpenWebText | Hugging Face `Skylion007/openwebtext` (80 parquet files, about 24 GB) | `python -m dsd.owt_data --out-dir data/owt --workers 30` | GPT-2 tokens in length-1024 blocks; the last 100,000 documents are validation, as in MDLM. `train.npy` is about 18 GB. `--splits valid` prepares validation only. |
| DNA (hg38) | `hg38.ml.fa.gz` and `sequences_human.bed` from the Basenji bucket | `python -m dsd.dna_data --out-dir data/dna` | 1024-bp windows over {A, C, G, T, N} in the HyenaDNA / Caduceus interval split: 2,196,705 / 248,784 / 218,320 train / validation / test. |
| Codons | Ensembl release 116, `Homo_sapiens.GRCh38.cds.all.fa.gz` | `python -m dsd.codon_data --out-dir data/codon` | One gene per row over 64 codons plus BOS, EOS, PAD; split by gene: 17,609 / 1,017 / 937. |
| text8 (App. D) | `text8.zip`, SHA-256 checked | `cd ../text8 && python -m text8_pipeline.prepare_data` | 90M / 5M / 5M characters. |
| LM1B (App. D) | statmt.org tarball, or the Hugging Face mirror with `--source parquet` | `python -m dsd.lm1b_data --out-dir data/lm1b --workers 8` | 30,301,028 train and 306,688 test sentences, BERT tokens, length 128. |

Each command writes a `manifest.json` with counts and checksums. Filtering and split rules are in
the docstring of each data module.

Pretrained components (downloaded, never trained here):

```bash
python -c "from huggingface_hub import hf_hub_download as d
d('kuleshov-group/mdlm-owt', 'model.safetensors', local_dir='checkpoints/mdlm_owt_official')
d('kuleshov-group/proseco-owt', 'model.safetensors', local_dir='checkpoints/proseco_owt_official')"
```

- `kuleshov-group/mdlm-owt`: the released MDLM. It is the initialization and frozen teacher of every
  OpenWebText arm, the MDLM baseline, and the model ReMDM samples from.
- `kuleshov-group/proseco-owt`: the released ProSeCo checkpoint (baseline).
- `gpt2-large` and the `gpt2` tokenizer are fetched by `transformers` at evaluation time (gen-PPL
  and MAUVE features). On nodes without internet, fetch them once on a login node.

DNA and codons have no released checkpoint: stage 1 of section 5.2 trains the masked-diffusion model
that serves as initialization, teacher and baseline.

## 5. Reproducing the experiments

### 5.1 OpenWebText (Table 2, Tables 5-6, Figures 2-5)

**Training.** One arm per run, 20,000 steps at effective batch 256 (64 × 4), from the released MDLM.
On one 90 GB B200 slice the control took about 8 hours and a teacher arm about 17.

| Arm in the paper | Config in `dsd/configs/` |
|---|---|
| MDM control (20k ft) | `td_owt_mdlm_control.yaml` |
| teacher, visible, ρ = 0.25 | `td_owt_teacher_visible.yaml` |
| teacher, hidden, ρ = 0.25 | `td_owt_teacher_hidden.yaml` |
| uniform, visible, ρ = 0.25 | `td_owt_uniform_visible.yaml` |
| teacher, visible, ρ = 0.5 (headline; training seeds 0, 1, 2) | `td_owt_r2_teacher_visible_rho050.yaml` |
| teacher, hidden, ρ = 0.5 | `td_owt_r2_teacher_hidden_rho050.yaml` |
| teacher, visible, ρ ~ U | `td_owt_r2_teacher_visible_rho_mixed.yaml` |
| copy process, uniform re-noise g = 0.5 and 2 (App. D) | `td_owt_r3_copy_g05.yaml`, `td_owt_r3_copy_g2.yaml` |
| copy process, self re-noise g = 2 (App. D) | `owt_copy_self_g2.yaml` |

```bash
cd dsd
python -m dsd.train_teacher_draft --config configs/td_owt_r2_teacher_visible_rho050.yaml   # seed 0
python -m dsd.train_teacher_draft --config configs/td_owt_r2_teacher_visible_rho050.yaml \
    --seed 1 --out-dir checkpoints/td_owt_r2_teacher_visible_rho050_seed1                  # seed 1
# --resume continues from <out_dir>/last.pt

# as submitted on the cluster (SEED=<n> appends _seed<n> to the output directory)
sbatch --time=24:00:00 --job-name=td-rho050 \
    --export=ALL,CONFIG=configs/td_owt_r2_teacher_visible_rho050.yaml slurm/train_td_owt.sbatch
```

A run writes `final.pt` (EMA weights at the last step; no checkpoint selection), `last.pt` (for
resuming), `config.json` and `report.json` (validation bound, its proposal and review terms, and
the entropy credit).

**Sampling and evaluation.** `dsd/scripts/eval_owt.py` has three stages: `sample` (draw samples,
then gen-PPL under GPT-2 Large, unigram entropy and MAUVE), `bound` (validation perplexity bound of
an MDLM-type checkpoint) and `data` (the same metrics on held-out text). Defaults are the protocol
of the paper: 5,000 samples of length 1024, sampling seed 1, nucleus p = 0.9 with
`--precision upstream`. The validation bound of a draft arm needs the teacher kernel and is read
from the `report.json` of its training run.

```bash
# baselines under the same pipeline
python scripts/eval_owt.py bound  --ckpt checkpoints/mdlm_owt_official --name mdlm
python scripts/eval_owt.py data   --num-samples 5000
python scripts/eval_owt.py sample --config mdlm    --ckpt checkpoints/mdlm_owt_official    --T 32 64 128 256 512 1024
python scripts/eval_owt.py sample --config remdm   --ckpt checkpoints/mdlm_owt_official    --T 32 64 128 256 512 1024
python scripts/eval_owt.py sample --config proseco --ckpt checkpoints/proseco_owt_official --T 32 64 128 256 512 1024
python scripts/eval_owt.py sample --config remdm   --ckpt checkpoints/mdlm_owt_official \
    --remdm-eta 0.1 --name remdm-eta01 --T 32 64 128 256            # ReMDM strength sweep (Table 5)

# MDM control: it is an MDLM, so it uses the MDLM sampler
python scripts/eval_owt.py bound  --ckpt checkpoints/td_owt_r1_mdlm_control/final.pt --name td-mdlm-control
python scripts/eval_owt.py sample --config mdlm --ckpt checkpoints/td_owt_r1_mdlm_control/final.pt \
    --name td-mdlm-control --T 32 64 128 256

# a draft arm with the default sampler (one review per draft)
CK=checkpoints/td_owt_r2_teacher_visible_rho050/final.pt
python scripts/eval_owt.py sample --config draft --ckpt $CK --name td-teacher-visible-rho050 \
    --T 32 64 128 256 --score-drafts

# headline: repeated review at eta = 0.2 (other strengths: change --redraft-eta and --name)
python scripts/eval_owt.py sample --config draft --ckpt $CK --name td-teacher-visible-rho050-redraft02 \
    --redraft-eta 0.2 --T 32 64 128 256 --seed 1

# review ablations (Table 6) and review diagnostics (App. D)
python scripts/eval_owt.py sample --config draft --ckpt $CK --name td-teacher-visible-rho050-hide_others \
    --ablation hide_others --T 32 128                                # also: --ablation random_self
python scripts/diag_td_owt.py --ckpt $CK --name td-teacher-visible-rho050

# one table from the result files
python scripts/owt_table.py --markdown --compare mdlm remdm proseco td-mdlm-control \
    td-teacher-visible-rho050 td-teacher-visible-rho050-redraft02
```

Results are written to `dsd/results/owt/<name>/T<T>_seed<seed>.json`, and samples are cached under
`dsd/results/owt/samples/`, so an interrupted run resumes. Give every sampler setting its own
`--name`. The cluster equivalents are in `dsd/slurm/`: `submit_owt_e0.sh` (baselines),
`submit_owt_arms.sh` (arms and ablations) and `eval_owt.sbatch` (one stage per job); `dsd/slurm/README.md`
describes them.

### 5.2 DNA and codons (Table 3, Figure 3b-c, Figures 6-7)

Three stages per modality: a masked-diffusion model from scratch, three arms fine-tuned from it
(MDM control, visible ρ = 0.5, hidden ρ = 0.5), and samples at equal step budgets. The step counts
of the paper are passed as environment variables; the values in the YAML files are pilot defaults.

```bash
cd dsd
python -m dsd.dna_data --out-dir data/dna && python -m dsd.codon_data --out-dir data/codon

# DNA: 80k steps for stage 1, 20k for the judge, 20k for each arm
MOD=dna GPU=0        MDLM_STEPS=80000  bash scripts/bio_run.sh mdlm       # -> checkpoints/mdlm_dna/best.pt
MOD=dna GPU=0        JUDGE_STEPS=20000 bash scripts/bio_run.sh judge      # autoregressive judge
MOD=dna GPUS="0 1 2" FT_STEPS=20000    bash scripts/bio_run.sh finetune   # three arms, one GPU each
MOD=dna GPUS="0 1 2"                   bash scripts/bio_run.sh eval       # T x eta x 3 sampling seeds

# codons: the same four lines with MOD=codon, MDLM_STEPS=30000, JUDGE_STEPS=5000, FT_STEPS=4000

python scripts/bio_bounds.py --modality dna --out results/bio/reports/bounds_dna.json   # test bounds
python scripts/bio_summary.py --results-dir results/bio            # mean and sd over sampling seeds
python scripts/cross_modality.py --bio-results results/bio         # Table 3 cells and Figure 3
```

`bio_run.sh eval` samples T ∈ {16, 32, 64, 128, 256}, η ∈ {0, 0.05, 0.1, 0.2} and sampling seeds
0, 1, 2 with 512 samples per cell: redraft for the draft arms, ReMDM at the same η for the MDM
checkpoints. `bio_run.sh pilot` is a short run of every stage to measure throughput.
`bio_run.sh setup` also installs packages with `apt-get` and `pip`; it was written for a root cloud
VM, so on other machines use the two data commands above.

### 5.3 Appendix experiments

- **LM1B from scratch** (uniform and spiked draft kernels, 1M steps): job scripts in `dsd/slurm/`,
  method in `dsd/docs/draft_lm1b.md`, configs `draft_lm1b_{uniform,spike_half}.yaml`.
- **Copy process on text8**: configs `copy_text8_g*.yaml`, driver `dsd/scripts/copy_gpu_sweep.sh`,
  results in
  `dsd/results/copy_sweep_2026-11-28/all.json`.
- **Copy process with self re-noise on OpenWebText**: `dsd/scripts/owt_copy_run.sh`, results in
  `dsd/results/owt_copy_2026-11-30/`.

## 6. Regenerating the tables and figures

```bash
cd dsd
python ../paper/make_figures.py     # every figure as a vector PDF in paper/figures/
python scripts/paper_figures.py     # PNG copies and the tables: docs/figures/tables.md
python scripts/cross_modality.py    # docs/figures/cross_modality.{png,md}
```

Each takes under a minute on a CPU. The regenerated tables are identical to the committed ones, and
the PDFs differ from the committed ones only in their creation date. The paper compiles with
`cd paper && latexmk -pdf main.tex`.

The scripts read numbers that are committed in the repository, because the raw OpenWebText result
files are not tracked (section 8). With the raw files present,
`python scripts/paper_figures.py --results-dir results/owt` and
`python scripts/cross_modality.py --bio-results results/bio` recompute from them instead.

In the table, scripts are in `dsd/scripts/` and records in `dsd/docs/`.

| Paper item | Produced by | Numbers come from |
|---|---|---|
| Figure 1, method overview | TikZ in `paper/main.tex` | |
| Table 2, OpenWebText | `paper_figures.py` → `figures/tables.md` (the LaTeX table is typeset from it) | `REGISTRY` in `paper_figures.py`; each series names its record |
| Figure 2, quality against diversity | `paper_figures.py` → `owt_quality_diversity` | same |
| Figure 3 and Table 3, cross-modality, DNA, codons | `cross_modality.py` → `cross_modality.{pdf,md}` | the registry and `figures/bio_headline.json`; bounds in `paper_results.md` section 5 |
| Figure 4, forward processes | `paper_figures.py` → `owt_forward_processes` | registry |
| Figure 5 and Table 5, strength sweeps | `paper_figures.py` → `owt_best_with_redraft`, `figures/tables.md` | registry |
| Table 6, review ablations; review diagnostics | | `results_owt_round2.md` |
| Figures 6-7, DNA and codons against steps | `paper_figures.py` → `bio_{dna,codon}_quality_vs_steps` | series transcribed from the output of `bio_summary.py` |
| Table 4, settings | | `dsd/configs/*.yaml` |
| Baseline reproduction, nucleus sweep, seeds (App. D) | | `results_owt_round1.md`, `results_owt_hardening.md` |

`dsd/docs/paper_results.md` is the consolidated record of every experiment, including the ones that
did not work.

## 7. From the paper to the code

All paths are under `dsd/dsd/`.

| Paper | Code |
|---|---|
| Eq. 1, stages final / draft / mask | `FINAL`, `DRAFT`, `MASK` in `draft_state.py`; `TeacherDraft.compose` |
| Eq. 2, teacher draft kernel with hashed partition | `TeacherKernel`, `hash_partition` in `teacher_draft.py`; `UniformKernel` for the uniform control; `hash_rho` for the ρ ~ U arm |
| Eq. 3, stage marginals (1−t)², 2t(1−t), t² | `TeacherDraft.q_stage` |
| Eq. 4, loss with weights 2/t (proposal) and 1/t (review) | `TeacherDraft.nll`, `TeacherDraft.loss` |
| Eq. 5, bound with the draft-entropy credit | `TeacherKernel.sample` (credit), `nelbo_terms`, `estimate_bound` |
| Gate, status vector, copy logit; visible, hidden and MDM arms | `TeacherDraft.trunk`, `TeacherDraft.logits_at`, `TeacherDraftConfig.arm` |
| Alg. 1, training step | `train_teacher_draft.py` on the loop in `train_mdlm.py` |
| Alg. 2, sampler and redraft | `draft_step_probs`, `sample_draft` in `draft_samplers.py` |
| MDLM, ReMDM and ProSeCo samplers | `sample`, `sample_remdm`, `remdm_step_probs`, `sample_proseco` in `upstream_samplers.py` |
| Review ablations and diagnostics | `ablated_inputs` in `draft_samplers.py`; `draft_diagnostics.py` |
| Text metrics; DNA and codon metrics | `owt_metrics.py`; `bio_metrics.py`, `bio_judge.py` |
| Copy processes (App. D) | `model.process: copy` in `teacher_draft.py`; `sample_copy` in `draft_samplers.py` |

Design decisions and what was checked for each are in `dsd/docs/teacher_draft.md` (model) and
`dsd/docs/owt_arm_eval.md` (sampler and evaluation). The exact checks behind App. A are listed check
by check in `enumeration/README.md`.

## 8. Tracing a number to its run

**In the repository**

- Configurations: one YAML per run in `dsd/configs/`. The training seed is the `seed` key (0), or
  `--seed`; sampling seeds are `--seed` of the evaluation scripts.
- Result records: `dsd/docs/results_owt_round1.md` (generated from the raw files),
  `results_owt_round2.md`, `results_owt_hardening.md` and the consolidated `paper_results.md`.
- The registry in `dsd/scripts/paper_figures.py`: every plotted series with a `src` field naming
  the record it was transcribed from (listed again at the end of `dsd/docs/figures/tables.md`).
- Raw numbers that are small enough to track: `dsd/docs/figures/bio_headline.json` (DNA and codon
  cells, mean and sd over three sampling seeds), `dsd/results/copy_sweep_2026-11-28/all.json`,
  `dsd/results/owt_copy_2026-11-30/` (with log tails) and `dsd/figs/lm1b_*.csv`.

**Not in the repository**

- Checkpoints. The OpenWebText checkpoints are on the training cluster under `dsd/checkpoints/`
  with the directory names given in the configs (`out_dir`). The DNA and codon checkpoints were lost
  with the cloud instance they were trained on; their configurations and sample-level results are
  kept, and section 5.2 retrains them.
- Raw OpenWebText result files (`dsd/results/owt/<name>/T<T>_seed<seed>.json`) and SLURM logs
  (`dsd/slurm/logs/`), which stay on the cluster. Every job log starts with the git commit it ran from.
- Training and evaluation curves were also logged to Weights & Biases (project
  `draft-state-diffusion`).

## 9. Implementation notes and restrictions

- **Run from `dsd/`.** Paths in configs and job scripts are relative to it.
- **Hardware.** OpenWebText arms were trained on an NVIDIA B200 (a 90 GB slice or a full GPU); a
  teacher arm peaks at about 64 GB at micro-batch 64. On a smaller GPU lower `batch_size` and raise
  `grad_accum` so their product stays 256. DNA and codon models were trained on H200 GPUs. A teacher
  arm costs 1.9-2.2 times a control step, since the frozen teacher runs twice per batch.
- **SLURM scripts are site-specific.** Partitions and QOS names (`b200-mig90`, `dgx-b200`,
  `genoa-std-mem`) belong to the cluster used; override them with `sbatch --partition=... --qos=...`
  or run the Python commands of section 5 directly.
- **Step budget and network calls.** A budget of T steps makes at most T + 1 calls. Calls are
  skipped for sequences that did not change, and every result file stores the measured number.
- **Nucleus precision.** `--precision upstream` evaluates the nucleus filter in bf16 on the tensor
  shape of the released code, as the published protocol does. The result depends on it: a float64
  nucleus (`--precision exact`) lowers MDLM's gen-PPL at T = 128 from 60.3 to 42.4. Compare models
  only at the same setting. DNA and codon samples use the full distribution in float64.
- **Checkpoints that are evaluated.** Fine-tuned arms use the EMA weights at the last step, without
  selection. Stage-1 models for DNA and codons keep the EMA with the best validation bound.
- **Bounds across stages.** `train_mdlm` reports the bound with diffusion times on [1e-3, 1],
  `train_teacher_draft` on (0, 1]. They are not comparable; `dsd/scripts/bio_bounds.py` scores every
  checkpoint with one estimator, and `dsd/scripts/eval_owt.py bound` reports both ranges.
- **Hashed partition.** `model.partition: hash` makes the teacher's masking pattern a function of
  the sequence, which makes the entropy credit exact. `partition: random` leaves a gap in the bound.
- **New parameters.** The gate, status vector and copy logit start at zero and train at ten times
  the base learning rate (`new_param_lr_mult`). This multiplier was not tuned.
- **Matched arms.** Arms that are compared must differ only in the documented config keys; tests
  fail otherwise. Do not edit a config other than `out_dir`.
- **Redraft is a heuristic.** It changes the sampled distribution, and η was chosen on the reported
  samples. It has a one-step unit test and no enumeration check.
- **Sampled tokens across code versions.** After a merge, 128 samples drawn with the same seed
  differed token by token from the cached ones while their statistics agreed
  (`dsd/docs/results_owt_hardening.md`, section 6). Expect matching metrics, not identical samples.
- **Baselines.** MDLM, ReMDM and ProSeCo numbers come from the released checkpoints, sampled with
  our reimplementation of the published samplers. This reproduces the published gen-PPL to within 3%
  at T ≥ 128 (`dsd/docs/results_owt_round1.md`). `dsd/dsd/remdm.py` and `proseco.py` are separate
  text8-scale reimplementations and are not behind any number in the paper.
- **Data.** The OpenWebText grouping differs from upstream in which tokens are dropped at batch
  boundaries, about 0.05% of them (`owt_data.py`). The DNA split is by interval, not by chromosome.
- **Side material.** Block self-correction
  (`dsd/docs/block_selfcorr.md`, `dsd/results/selfcorr/`) and the LM1B figures in `dsd/figs/` are
  kept for the record and are not needed to reproduce the paper.

## 10. Attribution

**Code**

- [MDLM](https://github.com/kuleshov-group/mdlm) (Sahoo et al., 2024), commit `c112c52`, Apache-2.0.
  `dsd/dsd/dit.py` and `dsd/dsd/ema.py` are ported from it with the changes listed at the top of
  each file; see `dsd/NOTICE` and `dsd/third_party/LICENSE-MDLM-Apache-2.0`. The schedule, SUBS
  parameterization and loss in `noise.py` and `mdlm.py` follow MDLM and are rewritten.
- [ReMDM](https://github.com/kuleshov-group/remdm) (Wang et al., 2025) and
  [ProSeCo](https://github.com/kuleshov-group/proseco) (Schiff et al., 2026): sampler update rules
  and the evaluation protocol are reimplemented from the published code; no file is copied.
- The paper uses the ICML 2026 style files (`paper/icml2026.sty`, `paper/icml2026.bst`).

**Pretrained models**

- `kuleshov-group/mdlm-owt` (MDLM, OpenWebText) and `kuleshov-group/proseco-owt` (ProSeCo).
- GPT-2 and GPT-2 Large (Radford et al., 2019) as tokenizer and evaluator, through Hugging Face
  `transformers`. MAUVE (Pillutla et al., 2021) through the `mauve-text` package.
- `ArsenyIvanov/mdlm-lm1b`, a third-party LM1B MDLM, for the bit-for-bit initialization check and the
  LM1B comparison only. BD3-LM checkpoints `kuleshov-group/bd3lm-owt-block_size{4,8,16}` for the
  side experiment that is not in the paper.

**Data and benchmarks**

- OpenWebText (Gokaslan and Cohen, 2019), with the split and block format of MDLM.
- GRCh38 / hg38 (Schneider et al., 2017) in the Basenji files (Kelley et al., 2018), with the
  interval split used by HyenaDNA (Nguyen et al., 2023) and Caduceus (Schiff et al., 2024).
- Ensembl release 116 human coding sequences (Dyer et al., 2025).
- text8 (Mahoney, 2011) and the One Billion Word benchmark, LM1B (Chelba et al., 2013).

Full references are in `paper/references.bib`.
