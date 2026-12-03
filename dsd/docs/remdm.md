# ReMDM sampler (`dsd/dsd/remdm.py`)

ReMDM (Wang, Schiff, Sahoo, Kuleshov, "Remasking Discrete Diffusion Models with Inference-Time
Scaling", arXiv 2503.00307) is a sampler only. It runs on an MDLM checkpoint with no retraining and
lets tokens that are already unmasked be masked again, so that later steps can revise them.

This is a **reimplementation** of the update rules of `kuleshov-group/remdm`
(`diffusion.py::_ddpm_caching_update`, `_dfm_caching_update`) on our reimplemented MDLM. Label
results accordingly.

**Status:** correctness only. There is no trained text8 MDLM yet, so nothing here says anything
about sample quality, and no hyperparameter has been tuned. Only CPU runs on tiny random or
40-step models have been executed.

## Usage

Run from `dsd/` with the existing `text8/.venv`.

```bash
PY=../text8/.venv/bin/python

# tests (CPU, about 10 s)
$PY -m pytest tests/test_remdm.py -q

# evaluate one setting through the common harness (one JSON per NFE and eval seed)
$PY -m dsd.evaluate --sampler dsd.remdm:make_remdm \
    --sampler-arg ckpt=checkpoints/mdlm_text8/best.pt \
    --sampler-arg strategy=cap --sampler-arg eta=0.04 \
    --model remdm-cap --checkpoint seed0-eta0.04 --nfe 8 16 32 64 --seed 0 \
    --evaluator-ckpt ../text8/checkpoints/evaluator/best.pt
```

The result path is `<out-dir>/<model>/<checkpoint>/nfe<NFE>_seed<SEED>.json`, so a sweep must put
the hyperparameters into `--model` or `--checkpoint`, otherwise settings overwrite each other.
`--model` defaults to `remdm-<strategy>`. The configuration is recorded in the result under
`sampler_info.remdm` (the values the strategy uses) and `sampler_info.remdm_config` (everything).

Sampler arguments (`--sampler-arg key=value`):

| Argument | Default | Used by | Meaning |
|---|---|---|---|
| `ckpt` | required | all | MDLM checkpoint written by `dsd.train_mdlm` |
| `strategy` | `cap` | | `mdlm`, `cap`, `rescale`, `conf`, `loop`, `fb`, `dfm` (`remdm-cap` etc. and `forward-backward` are accepted) |
| `eta` | upstream script value: cap 0.008, rescale 0.015, conf 1.0, loop 0.02 | cap, rescale, conf, loop | remasking strength |
| `t_on`, `t_off` | 0.55, 0.05 | loop | remasking phase, in time |
| `alpha_on` | 0.9 | loop | fraction unmasked during the remasking phase |
| `nucleus_p` | 1.0 (off) | all | upstream's nucleus filter; upstream runs 0.9 |
| `dfm_scale`, `dfm_power` | 10, 0.25 | dfm | corrector schedule |
| `device`, `use_ema`, `amp`, `bound_mc` | as `dsd.adapters:make_mdlm` | all | |

`--bound` works and reports the MDLM NELBO of the checkpoint. It is a property of the model, not of
the sampler, so it is the same number as for `dsd.adapters:make_mdlm`.

From Python:

```python
from dsd.mdlm import load_mdlm, make_generator
from dsd.remdm import ReMDMConfig, remdm_sample, describe_plan
model, _ = load_mdlm("checkpoints/mdlm_text8/best.pt", device="cuda")
stats = {}
ids, calls = remdm_sample(model, 64, 256, nfe=32, cfg=ReMDMConfig(strategy="cap", eta=0.04),
                          generator=make_generator(0, model.device), stats=stats)
stats["remasked_per_token"]      # how often a token was remasked, on average
describe_plan(32, ReMDMConfig(strategy="loop"))   # rows of t, s, alpha_t, alpha_s, sigma
```

`describe_plan` needs no model; use it to see what a setting does at a given NFE before spending
compute on it.

## The step

`m_t` is the probability that a token is masked at time `t`, `alpha_t = 1 - m_t`, `x_theta` is the
SUBS prediction `p(x0_i | z_t)` and `sigma` the remasking probability. For a step `t -> s`
(paper eq. 6):

| `z_t` | outcome | probability |
|---|---|---|
| unmasked | stays | `1 - sigma` |
| unmasked | masked | `sigma` |
| masked | symbol `v` | `x_theta(v) * (alpha_s - (1 - sigma) alpha_t) / (1 - alpha_t)` |
| masked | stays masked | `(1 - alpha_s - sigma alpha_t) / (1 - alpha_t)` |

with `0 <= sigma <= sigma_max = min(1, (1 - alpha_s) / alpha_t)`. `sigma = 0` is the MDLM ancestral
step. Masked positions are unmasked faster by exactly the amount that is remasked, so the fraction
masked at time `s` stays `m_s` (not for `conf`, see below).

Schedule and grid are those of `dsd.mdlm.ancestral_sample`: `m_t = (1 - eps) t` with `eps = 1e-3`,
and `nfe` uniform steps from `t = 1` to `t = 0`, one network call each.

**How remaining masks are resolved.** On the last step `s = 0`, so `alpha_s = 1`,
`sigma_max = 0` and the stay-masked probability is 0: nothing is remasked and every masked position
is filled by sampling from `x_theta`. The output therefore never contains the mask id and no extra
call is spent. This is the same rule as `ancestral_sample`. Upstream instead stops at `t = 1e-5` and
fills what is left with one more network call and an argmax.

## Strategies

| `strategy` | `sigma` for the step `t -> s` | Upstream name |
|---|---|---|
| `mdlm` | `0` | `mdlm` |
| `cap` | `min(eta, sigma_max)` | `remdm-cap` |
| `rescale` | `eta * sigma_max` | `remdm-rescale` |
| `conf` | position `i`: `eta * w_i * sigma_max`, `w = softmax(-psi)` over the unmasked positions of the sequence, `0` at masked positions | `remdm-conf` (`eta = 1`) |
| `loop` | `eta` if `t_off <= s < t <= t_on`, else `0`, on the loop schedule below | `remdm-loop` |
| `fb` | `(alpha_s - alpha_t) / alpha_t` | `forward-backward` |
| `dfm` | `beta_t (alpha_s - alpha_t) / alpha_t`, `beta_t = dfm_scale * (t (1 - t)) ** dfm_power` | `sampling.dfm=true` |

Every `sigma` is then clamped to `[0, sigma_max]`.

- **conf.** `psi_i` is the model probability of the token at position `i` at the moment it was
  unmasked (after the nucleus filter, as upstream). It is forgotten when the token is remasked. The
  weights sum to 1 over a sequence, so with `eta = 1` at most about one token per sequence is
  remasked per step, and because the probabilities are in `[0, 1]` the softmax is close to uniform.
  Masked positions use `sigma = 0`, as upstream, so this strategy alone does not keep the masked
  fraction exactly at `m_s`.
- **loop.** Uses its own schedule: `alpha` rises linearly from 0 at `t = 1` to `alpha_on` at
  `t = t_on`, is held at `alpha_on` down to `t_off`, then rises linearly to 1 at `t = 0`. Steps
  inside the plateau have `alpha_t = alpha_s = alpha_on`, so a masked position is unmasked with
  probability `eta * alpha_on / (1 - alpha_on)` and an unmasked one is remasked with `eta`. `eta`
  must be at most `min(1, (1 - alpha_on) / alpha_on)`; larger values are rejected.
- **fb, dfm.** The two correctors upstream ships, written as `sigma` schedules (paper
  propositions 4.2 and 4.3). They have no `eta`.

## Our regime: NFE 8-64 at length 256

The paper samples length 1024 with 128-4096 steps. Our regime has 2 to 3 orders of magnitude fewer
steps, which changes what the defaults do. The numbers below come from `describe_plan`.

- **`eta` defaults are placeholders.** With `cap`, a token is remasked about `eta * nfe` times over
  a run. Upstream's 0.008 at 1024 steps is about 8 times per token; at NFE 32 it is 0.25, and at
  NFE 8 it is 0.06, which is nearly MDLM. The paper's own setting for fewer steps than tokens is
  larger (`eta_cap = 0.04` for 128-512 steps, as read from the HTML version). `eta` has to be swept
  per NFE.
- **Each remasked token costs unmasking budget.** A remasked token must be unmasked again within
  the same `nfe` steps, so with few steps strong remasking leaves more tokens to be filled jointly
  in late steps. Expect the best `eta` to be far below `sigma_max` at NFE 8.
- **loop phases are counted in steps.** The plateau takes a fraction `t_on - t_off` of the steps.
  With the defaults at NFE 8: four steps bring `alpha` to 0.9 (0.25, 0.5, 0.75, 0.9), three steps
  remask at `eta`, and one last step unmasks the remaining 10%. `t_off = 0.05` is below the last
  grid time whenever `nfe < 20`, so the third phase is always that single step. At NFE 32 it is 15
  / 15 / 2 steps. Sweep `t_on` (how many steps are taken away from first-pass generation) and
  `alpha_on` together with `eta`.
- **fb and dfm sit at the clamp.** At NFE 8 `fb` remasks everything unmasked in the second
  step, then 50% falling to 17% per step, and `dfm` remasks everything in steps 2-4 and 75% to 17%
  after that. They are included as upstream's reference correctors, not as candidates.
- **Nucleus sampling** is off by default. Upstream uses `p = 0.9` over 50k tokens; over 27
  characters it removes a much larger share of the alternatives, and it lowers entropy, which our
  metrics measure directly. Treat it as a separate axis and apply it to MDLM too
  (`strategy=mdlm nucleus_p=0.9`) when comparing.

## Deviations from upstream

"Verified-equivalent" means a test in `tests/test_remdm.py` re-derives the upstream or paper formula
and compares. Nothing was compared against running upstream code, which was read but not executed.

| Topic | Upstream | Here | Label |
|---|---|---|---|
| Transition for unmasked / masked `z_t` | `q_xs`, `q_xs_2` in `_ddpm_caching_update` | `transition_weights` (unnormalized), `transition_probs` | verified-equivalent |
| `cap`, `rescale` remasking probability | `min(eta, (1-alpha_s)/alpha_t)`; `eta * min(1, (1-alpha_s)/alpha_t)`; `eta` resp. 1 when `alpha_t = 0` | same | verified-equivalent |
| `conf` weights and bookkeeping | `softmax(conf)`, 0 at masked; `conf = -p(x_s)` on unmasking, `-inf` on remasking | same | verified-equivalent |
| `conf` precision | confidence stored in bf16 | float64 | deliberate |
| `conf` strength | none | `eta` multiplies the weights (default 1 = upstream), result clamped to `sigma_max` | deliberate (extension for sweeps) |
| Nucleus filter | keeps classes with cumulative probability `<= p`, so the class that crosses `p` is dropped | same rule | verified-equivalent |
| Nucleus default | 0.9 in every script | off (1.0) | deliberate |
| Masking schedule | `m_t = t` in the sampler | `m_t = (1 - eps) t`, as our MDLM sampler | deliberate |
| Time grid | `t` from 1 to `1e-5` | `t` from 1 to 0 | deliberate |
| Final clean-up | one extra network call, argmax at masked positions | last step has `sigma = 0` and unmasks by sampling; no extra call | deliberate |
| NFE | `ddpm_cache` skips the network when a step changed nothing; clean-up call not counted in `steps` | exactly `nfe` calls, none skipped | deliberate |
| Clamp to `sigma_max` | not applied to `fb`; negative probabilities are never drawn by the Gumbel-argmax | every `sigma` clamped to `[0, sigma_max]`; changes `fb` only where its `sigma` is invalid (the last step on upstream's grid) | deliberate |
| `loop` plateau probabilities | `eta`, `eta alpha_on / (1 - alpha_on)` | same | verified-equivalent |
| `loop` phase boundaries | phase chosen by `t` alone; a step that crosses `t_on` overshoots `alpha_on`, a plateau step that crosses `t_off` keeps remasking, and the third phase needs a grid time `<= t_off` | continuous schedule clamped at the boundaries; a step remasks only if it lies inside `[t_off, t_on]`; the last step always goes to `alpha = 1` | verified-equivalent when `t_on` and `t_off` are grid times (tested at NFE 20); deliberate otherwise |
| `loop` schedule | `alpha(1) = 0` | same (no `1 - eps` factor) | verified-equivalent |
| `loop` `eta` range | unchecked | rejected above `min(1, (1 - alpha_on) / alpha_on)` | deliberate |
| `loop` time conditioning | network is given `sigma(t)` of the raw time | given the noise level whose masking probability is `m_t` of the loop schedule | deliberate; has no effect while `time_conditioning` is off (our default and upstream's) |
| `fb` | `sigma = (alpha_s - alpha_t) / alpha_t` | same, clamped | verified-equivalent up to the clamp |
| `dfm` | adaptive step `min(1/steps, 1/(a_t/t + b_t/(1-t)))`, so more network calls than `steps`; `a_t = 10 (t(1-t))^0.25 + 1`, `b_t = a_t - 1` | uniform grid with `sigma = b_t (alpha_s - alpha_t) / alpha_t` clamped to `sigma_max` | deliberate (the harness needs a fixed NFE); the `sigma` form is verified, the behaviour under clamping is unverified against upstream |
| Categorical draw | float64 Gumbel-argmax, `torch.rand_like` on the global RNG | float64 `torch.multinomial` with an explicit generator, one call per step | deliberate; same distribution |
| `eta` defaults | script values for 1024 steps | same values, as placeholders | unverified for our regime |
| Sample quality | MAUVE / generative perplexity on OpenWebText | not measured | unverified (no trained text8 MDLM) |
| Parity with upstream code or checkpoints | | not run | unverified |

Also tested: with `strategy=mdlm`, or `eta = 0` for `cap`, `rescale` and `conf`, the sampler returns
the same ids as `ancestral_sample` for the same seed (the masked rows are bit-identical); `loop` with
`eta = 0` is an MDLM sampler on the loop schedule, which is a different time grid.

Not implemented: combinations of strategies (the paper combines `conf` with `cap` or `rescale`, and
`loop` with `conf`; upstream's code has only the four separate samplers), and upstream's
semi-autoregressive, analytic and autoregressive samplers.

## What to sweep first

Once a trained MDLM exists, per NFE in {8, 16, 32, 64}, with MDLM (`strategy=mdlm`) as the reference
on the same checkpoint and seeds:

1. `cap` with `eta` in {0.01, 0.02, 0.04, 0.08, 0.16}: the paper's choice below `T = L`, one knob.
2. `rescale` with `eta` in {0.05, 0.1, 0.2, 0.4}.
3. `loop` at NFE 32 and 64 only: `eta` in {0.02, 0.05, 0.1} x `t_on` in {0.35, 0.55} with
   `alpha_on = 0.9`, `t_off = 0.05`; then `alpha_on` in {0.8, 0.95} at the best point.
4. `conf` with `eta` in {1, 4, 16}.
5. `nucleus_p = 0.9` on the best setting and on MDLM.

Select on validation-side metrics, then report the chosen setting on the fixed eval seeds. Check
`remasked_per_token` (attribute `last_stats` of the sampler) for each setting: values near 0 mean
the run is MDLM.
