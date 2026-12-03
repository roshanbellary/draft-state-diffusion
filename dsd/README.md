# dsd: model code (DiT backbone + MDLM baseline on text8)

Our own small codebase: the DiT backbone
is ported from MDLM (Apache-2.0), everything else is rewritten. MDLM here is a **reimplementation**
and must be labelled as such in results. It is the baseline, the future frozen teacher, and the
checkpoint a ReMDM sampler will run on. Depends only on torch, numpy, pyyaml (pytest for tests) and
on the sibling `text8/` pipeline, which is imported, not copied.

**Status (2026-11-22):** this file documents the text8 MDLM baseline, which has only been run as CPU
smoke tests on tiny models. The code that has run on GPUs at the 12-layer size, in bf16, is the
later work listed under "Other baselines and checks" below: draft-state diffusion on LM1B and the
teacher-draft model with its OpenWebText evaluation.

## Layout

```
dsd/
  NOTICE, third_party/LICENSE-MDLM-Apache-2.0    attribution for the ported files
  configs/mdlm_text8.yaml     real config (12L / 768d / 12 heads, 92.4M params) -- not yet run
  configs/mdlm_smoke.yaml     tiny CPU smoke config (never for results)
  dsd/
    dit.py          DiT backbone (ported): DiTConfig, DiT, upstream state-dict mapping helpers
    ema.py          parameter EMA (ported)
    noise.py        log-linear schedule
    mdlm.py         MDLMConfig, MDLM (q_xt, SUBS, loss), nelbo_bpc, ancestral_sample, load_mdlm
    train_mdlm.py   training CLI
    adapters.py     make_mdlm: sampler factory for text8_pipeline.evaluate
    evaluate.py     passthrough to text8_pipeline.evaluate that fixes the import path
    _paths.py       puts ../text8 on sys.path
  tests/
  checkpoints/ results/       gitignored
```

## Commands (run from `dsd/`, using the existing `text8/.venv`)

```bash
PY=../text8/.venv/bin/python

# tests (CPU, about 30 s)
$PY -m pytest tests -q

# smoke training run: 2 layers / 128 wide, 400 CPU steps, about 1 minute -> checkpoints/mdlm_smoke/
$PY -m dsd.train_mdlm --config configs/mdlm_smoke.yaml

# real training run (GPU job; not yet run). --resume continues from <out_dir>/last.pt
$PY -m dsd.train_mdlm --config configs/mdlm_text8.yaml
$PY -m dsd.train_mdlm --config configs/mdlm_text8.yaml --resume
#   overrides: --seed N  --out-dir DIR  --max-steps N  --stop-at N

# evaluate a checkpoint through the common harness (one JSON per NFE and eval seed)
$PY -m dsd.evaluate --sampler dsd.adapters:make_mdlm \
    --sampler-arg ckpt=checkpoints/mdlm_text8/best.pt \
    --model mdlm --checkpoint seed0 --nfe 8 16 32 64 --seed 0 \
    --evaluator-ckpt ../text8/checkpoints/evaluator/best.pt --bound
#   equivalent, from text8/:  PYTHONPATH=../dsd .venv/bin/python -m text8_pipeline.evaluate <same arguments>
#   adapter arguments (--sampler-arg k=v): device=auto|cpu|cuda  use_ema=true  amp=true  bound_mc=1
```

`dsd.evaluate` adds nothing but the import path; results go to `text8/results/<model>/<checkpoint>/`
unless `--out-dir` is given. The training script writes `best.pt` (model + EMA weights, lowest
validation NELBO), `last.pt` (adds optimizer and RNG state), `config.json` and `report.json`.
At full size expect about 0.75 GB for `best.pt` and 1.5 GB for `last.pt`.

## Conventions

- Ids `0..26` are the text8 symbols as in `text8/`, id `27` is the mask. The network reads 28 ids
  and has 27 output classes. No BOS/EOS; an example is 256 raw characters.
- Training draws crops at random offsets of the train split (`random_offset: true`, the same scheme
  as the evaluator); validation and test use the fixed non-overlapping blocks.
- Checkpoints are selected by the EMA weights' NELBO on evenly spaced **validation** blocks, with
  the same noise at every evaluation. The test split is read only for `report.json`.
- NELBO values are in bits per character. `nelbo_bpc` returns one unbiased estimate per sequence.
- Random numbers come from explicit generators (data crops, diffusion noise, sampling), so a run is
  a function of its seed, and a resumed run is bit-identical to an uninterrupted one on CPU.

## Using the pieces

```python
from dsd.mdlm import load_mdlm, ancestral_sample, nelbo_bpc, make_generator
model, meta = load_mdlm("checkpoints/mdlm_text8/best.pt", device="cuda")   # frozen, EMA weights
log_p = model.log_p_x0(xt, sigma)          # (B, L, 27) SUBS log-probabilities, one network call
ids, calls = ancestral_sample(model, 64, 256, nfe=32, generator=make_generator(0, model.device))
```

The backbone is independent of MDLM: `DiT(cfg)(indices, cond, extra_emb=None, heads=None)`.
`cond` is any per-sequence scalar (MDLM passes sigma or zeros; a fixed-N model can pass k/N).
`extra_emb` is an optional `(B, L, hidden)` tensor added to the token embeddings, for example a
status embedding owned by the calling module. `DiTConfig.extra_heads = {"review": 27}` adds named
output heads on the shared trunk; `heads=["main", "review"]` returns all of them from one pass.
Extra heads live inside the backbone module, so the optimizer and the EMA (which cover every
parameter of the model) pick them up.

## Mapping from an upstream MDLM checkpoint

The default `DiT` has the same parameter names, shapes and registration order as upstream's
`models.dit.DIT`:

| upstream key (Lightning `state_dict`) | here |
|---|---|
| `backbone.vocab_embed.embedding` `(V, 768)` | `vocab_embed.embedding` |
| `backbone.sigma_map.mlp.{0,2}.{weight,bias}` | `sigma_map.mlp.{0,2}.{weight,bias}` |
| `backbone.rotary_emb.inv_freq` (buffer) | `rotary_emb.inv_freq` |
| `backbone.blocks.{i}.norm1.weight`, `.norm2.weight` | same under `blocks.{i}` |
| `backbone.blocks.{i}.attn_qkv.weight` `(3d, d)`, `.attn_out.weight` | same |
| `backbone.blocks.{i}.mlp.{0,2}.{weight,bias}` | same |
| `backbone.blocks.{i}.adaLN_modulation.{weight,bias}` | same |
| `backbone.output_layer.{norm_final.weight, linear.*, adaLN_modulation.*}` | `output_layer.*` |
| `ema.shadow_params` (list, in `backbone.parameters()` order) | by position |

So: build `DiT(DiTConfig.small(vocab_size=V, out_dim=None))` with `V` = upstream vocabulary + 1 mask
id (50258 for `mdlm-owt`), then `load_state_dict(map_upstream_state_dict(ckpt["state_dict"]))`, or
`load_upstream_ema_shadow(model, ckpt["ema"]["shadow_params"])` for the EMA weights. With
`vocab_size=50258` the model has 169,627,218 parameters. **Checked on the released `kuleshov-group/mdlm-owt` weights**
(2026-11-11, see `docs/backbone_parity.md`): the file is a single `model.safetensors` under the
`backbone.` prefix, the strict load has no missing or unexpected keys, and logits match upstream's
own `models/dit.py` to fp32 round-off, which confirms the rotary convention (dimension `m` paired
with `m + d/2`, applied to q and k only) and the q/k/v packing order of `attn_qkv`. Still untested
on real files: `load_upstream_ema_shadow` and Lightning `.ckpt` loading, and anything in bf16 or on GPU.

Our text8 model uses `out_dim=27`, i.e. `output_layer.linear` has 27 rows instead of 28.

## Differences from upstream MDLM

"Equivalent" means the same mathematics, checked by a test that re-derives the upstream formula.

| Topic | Upstream | Here | Status |
|---|---|---|---|
| Vocabulary | 35 ids (8 specials + 27), BOS/EOS wrapping, 254 characters per block | 27 symbols + mask, 256 raw characters | deliberate deviation (project spec) |
| Output classes | `vocab_size` logits, mask logit pushed to -1e6 | 27 logits, no mask class | equivalent (tested against the upstream formula on a 28-output model) |
| SUBS | carry-over for unmasked positions, -1e6 as log 0 | same | equivalent (tested) |
| Loss | `-log p(x0) * sigma'/expm1(sigma)`, averaged over tokens | same; equals `1/t` at masked positions | equivalent (tested) |
| Schedule | log-linear, eps 1e-3 | same | equivalent (tested) |
| Time sampling | stratified over the batch, `t in [1e-3, 1]` | same | equivalent (tested) |
| NELBO estimate | one `t` per sequence, EMA weights | same estimator; strata are assigned to sequences in random order so each per-sequence value is unbiased; optional `n_mc` draws | deliberate deviation, same expectation |
| NELBO approximations | no prior or reconstruction term; `t` truncated at 1e-3; schedule ends at mask probability 0.999 | inherited unchanged | inherited, unverified how much they move the number (expected about 1e-3 relative) |
| Time conditioning | off by default (`sigma` zeroed) | off by default (`time_conditioning: false`); `true` feeds `sigma(t)` | equivalent default; the choice for the teacher is open |
| Sampler grid | `t` from 1 to 1e-5; default `ddpm_cache` uses mask probability `t` and skips network calls when nothing changed | `t` from 1 to 0 with mask probability `(1 - eps) t`, one call per step, no caching | deliberate deviation (the harness needs exactly `nfe` calls) |
| Last step | positions still masked at `t = 1e-5` are filled by an extra argmax call (`noise_removal`) | the last step goes to `t = 0`, where the stay-masked probability is exactly 0, so every remaining position is **sampled** from `p(x0 | x_t)`; no extra call | deliberate deviation |
| Sampling precision | float32 Gumbel-style draw | float64 probabilities and `torch.multinomial` | deliberate deviation (07 note) |
| Attention | `flash_attn` | `F.scaled_dot_product_attention` + explicit rotary | unverified against upstream weights; block tested against a hand-written attention |
| Token lookup | `embedding[x]` | `F.embedding` (same values; reproducible gradients on CPU) | equivalent |
| Autocast | bf16 hard-coded inside the backbone | bf16 chosen by the caller on CUDA; LayerNorm and the conditioning MLP in fp32 | unverified (no GPU); backbone checked under CPU bf16 autocast only |
| EMA | decay 0.9999 with warm-up `min(decay, (1+n)/(10+n))`, over backbone parameters | same rule, over all model parameters, keyed by name | equivalent (tested) |
| Optimizer | AdamW 3e-4, betas (0.9, 0.999), wd 0, clip 1.0, 2500 warmup then constant | same defaults; `lr_schedule: cosine` available; warmup is `(step+1)/warmup` instead of `step/warmup` | equivalent up to the one-step warmup offset |
| Training data | fixed blocks (or the `text8-crop` variant) | random-offset crops by default | deliberate deviation (judgment call) |
| Validation split | text8 validation uses the **test** split | validation split; test only in the final report | deliberate deviation (project rule) |
| `scale_by_sigma` | config flag, used only by the SEDD parameterization | not ported | left out |

Left out on purpose: the D3PM/SEDD parameterizations, the discrete-time (`T > 0`) loss, the
analytic and semi-autoregressive samplers, importance sampling / change of variables, DDP,
and our method.

## Other baselines and checks

- **ReMDM** (sampler on an MDLM checkpoint): `dsd/remdm.py`, usage and deviations in `docs/remdm.md`.
- **ProSeCo** (training and sampler): `dsd/proseco.py`, `dsd/train_proseco.py`, `configs/proseco_*.yaml`,
  usage and deviations in `docs/proseco.md`.
- **Backbone parity** against the released MDLM weights: `scripts/parity_check.py`, results in
  `docs/backbone_parity.md`.
- **Training jobs:** `slurm/train_mdlm.sbatch`, see `slurm/README.md`.
- **Draft-state diffusion on LM1B** (uniform vs spiked drafts, teacher-free): `dsd/draft_state.py`,
  `dsd/train_draft_state.py`, `dsd/lm1b_data.py`, `configs/draft_lm1b_*.yaml`; method in
  `docs/draft_lm1b.md`, SLURM jobs in `slurm/`. The training loop now takes
  `dataset: text8 | lm1b` (`dsd/data_sources.py`); text8 behaviour is unchanged.
- **Teacher-draft model** (fine-tuned from an MDLM checkpoint; teacher or uniform drafts, visible or
  hidden draft status, and an MDLM control arm in one module): `dsd/teacher_draft.py`,
  `dsd/train_teacher_draft.py`, `dsd/draft_diagnostics.py`, `configs/td_owt_*.yaml`; design and checks
  in `docs/teacher_draft.md`. Exact enumeration of the process and bound: `../enumeration/`.
- **OpenWebText** (GPT-2 tokens, length 1024, MDLM's split): data in `dsd/owt_data.py`
  (`dataset: owt` in the training loop), released-checkpoint loading in `dsd/upstream_ckpt.py`,
  the MDLM, ReMDM and ProSeCo samplers under the published protocol in `dsd/upstream_samplers.py`,
  the sampler for our arms in `dsd/draft_samplers.py`, metrics in `dsd/owt_metrics.py`. Evaluation:
  `scripts/eval_owt.py`, tables with `scripts/owt_table.py`; see `docs/owt_arm_eval.md`.
- **Results on OpenWebText** (baseline reproduction and the first fine-tuning round):
  `docs/results_owt_round1.md`; how to run: the top-level `README.md`.
- **Experiment tracking:** optional Weights & Biases logging in `dsd/tracking.py`.
