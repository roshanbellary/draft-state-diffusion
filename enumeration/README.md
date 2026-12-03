# Exact-enumeration checks (milestone M1, hypothesis H5)

CPU-only, exact (no sampling) numerical verification of the draft-state diffusion
formulation in `brainstorming/sources/outline.tex` on toy problems with |V| = 3.
All arithmetic is float64. Equalities are tested with relative tolerance `1e-10`,
inequalities with slack `1e-10` (`EQ_TOL`, `INEQ_SLACK` in `checks.py`); observed
errors are around `1e-15`.

## Run

```bash
cd enumeration
# one-time setup (system python has no numpy; python3-venv is missing, so use uv)
uv venv .venv && uv pip install --python .venv/bin/python numpy pytest

.venv/bin/python run_checks.py          # table of every check, exit status 1 on failure (~20 s)
.venv/bin/python run_checks.py -v -k L2-comp-N4   # one scenario, with per-x bounds
.venv/bin/python -m pytest -q           # same checks as tests + negative controls (~1 min)
```

Files: `dsd_enum.py` (state space, schedule, draft kernels, forward/reverse kernels,
exact likelihood, NELBOs, optimal heads, base masked-diffusion model), `checks.py`
(scenarios and checks), `run_checks.py` (runner), `test_enumeration.py` (pytest).

## Scenarios

| Name | L | N | Drafts | Notes |
|---|---|---|---|---|
| `L1-comp-N2`, `L1-comp-N4`, `L1-comp-N5-randsched` | 1 | 2, 4, 5 | complementary, rho = 0.3 | default schedule and a random interior schedule |
| `L1-single-N4`, `L1-uniform-N4`, `L1-rho0-N4` | 1 | 4 | single-pass rho' = 0.6 / uniform / rho = 0 | |
| `L2-comp-N2`, `L2-comp-N4`, `L2-comp-N3-randsched` | 2 | 2, 4, 3 | complementary, random tabular teacher | dependent data, context-dependent kernel |
| `L2-comp-N3-exactteacher` | 2 | 3 | complementary, teacher = true data conditional | |
| `L2-single-N4`, `L2-single-N3-randsched` | 2 | 4, 3 | single-pass, rho' = 0.6 / 0.4 | |
| `L2-uniform-N4` | 2 | 4 | uniform drafts | zero-gap case |
| `L2-fixedA-N4`, `L2-fixedA-single-N3` | 2 | 4, 3 | fixed partition A = {1} | zero-gap case |
| `L2-rho0-N4`, `L2-rho0-single-N3` | 2 | 4, 3 | rho = 0 | base-model coincidence |
| `L3-comp-N3` | 3 | 3 | complementary | extra, beyond the M1 list |

The L = 2 data distribution is a fixed non-product 3x3 table. The teacher is a random
table `pi_i(. | visible values)`; for L = 2 position 1's draft distribution depends on
whether position 2 was visible in its pass and on position 2's value. Every bound check
is run with an **arbitrary** (random Dirichlet) tabular reverse model and with the
**optimal** heads computed exactly from the joint.

## Check -> equation map

| Check id | Outline reference | What is verified |
|---|---|---|
| `forward_normalization` | Eq. 6 | every `q(z_k \| z_{k-1}, x, u)` is a stochastic matrix; `a_k, b_k` in [0,1] |
| `stage_marginals` | Eq. 7 | multiplying the Eq. 6 kernels reproduces `(alpha_k, beta_k, m_k)` on `(x_i,F), (d_i,D), M` at every k, jointly over positions |
| `all_mask_endpoint` | Sec. 4.2, App. A.1 | `z_N = M^L` with probability 1; every forward path passes through the draft stage at every position (fact 1 of the credit argument) |
| `reverse_probabilities` | Eq. 8, App. A.2 | `r^MD, r^DF` in [0,1] wherever defined; `r_1^DF = 1`; the Bayes posterior `q(z_{k-1} \| z_k, x, u)` computed from the forward joint equals Eq. 9 with oracle heads |
| `reverse_normalization` | Eq. 9 | every `p_theta(z_{k-1} \| z_k)` is a stochastic matrix |
| `sampler_all_final` | Sec. 4.4, App. A.2 | exact law of the sampler from `M^L`: all mass on all-final states, `sum_x p_theta(x) = 1`, stage law at step k equals iid `(alpha_k, beta_k, m_k)`, independent of the 0/0 convention |
| `draft_kernel` | Eq. 3, Eq. 4 | `K` and `r_phi` normalised; `c_i` iid Bernoulli(rho) independent of A (complementary/uniform); smoothing denominator >= (\|V\|-1) eps |
| `draft_entropy` | Eq. 5 | closed form equals enumerated `H(d \| x, A)`; uniform-control formula; credit = 0 at rho = 0 |
| `nelbo_geq_nll` | Eq. 2, 10, 11 | Eq. 10 as written equals the NELBO computed from its definition by enumerating all forward paths; `-log p_theta(x) <= L(theta; x, u)` for every u (also off-support d) |
| `corrected_bound_B` | Eq. 12, 13 | brute-force NELBO of the mixture `q(z_{1:N} \| x, A)` equals `E_d L - H_phi(x, A)`; `NLL <= B <= E_u L` |
| `gap_identities` | Eq. 14 | `E_u L - B_marg = H(d\|x)`, `B - B_marg = I(A;d\|x) >= 0`, `NLL <= B_marg <= B`, with `B_marg` from brute-force path enumeration; `I(A;d\|x) = I(A;d\|c,x)` under complementary masking; gap asserted non-trivial for L >= 2 |
| `zero_gap` | Eq. 14 bullets | uniform drafts and fixed partition: `I(A;d\|x) = 0`, `B = B_marg` |
| `single_pass_gap` | text after Eq. 14 | `I(A;c\|x) = L[h(rho'/2) - h(rho')/2]` and it lower-bounds `B - B_marg` |
| `rho0_base_model` | text after Eq. 14, App. A.7 | credit = 0, `E_u L = B = B_marg`; see "rho = 0" below |
| `optimal_heads` | Sec. 4.4, App. A.5 | `g* = (1-rho) q(x_i\|z_k) + rho E[pi~_i \| z_k]`; `(g*, h*)` minimise Eq. 11 (perturbations never lower it) |
| `L1_tightness` | extra, not in outline | L = 1, optimal heads: `p_theta = p_data`, `B_marg = NLL`, `E_u L - NLL = H(d\|x)` |

`exact NLL` is `-log` of the probability the reverse sampler assigns to
`((x_1,F),...,(x_L,F))`, obtained by multiplying the N reverse matrices from `M^L`.

## Result

All checks pass (233 scenario-checks, about 72k assertions, worst relative error
~1e-14). No equation in the outline was found to be wrong.

Example (`L2-comp-N4`, optimal heads, nats, averaged over data):
`NLL 1.947 <= B_marg 2.004 <= B 2.153 <= E_u L 3.616`, with `H(d|x) = 1.612` and
`I(A;d|x) = 0.150`. Single-pass at matched incorrect fraction (`L2-single-N4`,
rho' = 0.6): `I(A;d|x) = 0.596`, of which `I(A;c|x) = 0.549`.

## Interpretations made (not fixed by the outline)

1. **Schedule boundary.** "interior a_k = b_k = 2/N, then a_{N-1} = 1 and b_N = 1":
   `a_N` is unspecified (irrelevant since `alpha_{N-1} = 0`; set to 1) and `b_{N-1}` is
   taken as 2/N. The checks also run with random interior schedules.
2. **0/0 in Eq. 8.** `r_k^MD` is undefined when `m_k = 0` (always at k = 1) and `r_k^DF`
   when `beta_k = 0` (k = N). Any fill value gives the same sampler law; verified with 0 and 1.
3. **Forward kernel off-support.** Eq. 6 defines transitions only out of `(x_i,F)` and
   `(d_i,D)`; other states are left fixed.
4. **Single-pass masking.** For i in A: Eq. 3 with rho' and the teacher pass that masks A.
   For i not in A: `d_i = x_i`. The credit is the Eq. 5 summand over i in A only. Applying
   Eq. 5 to all L positions over-credits and **violates the bound** (negative-control
   test; e.g. `L1-single-N4`, x = 0: NLL 0.693, valid B 0.968, naive value 0.446).
   The outline's closed form for `g*` does not apply as written under single-pass.
5. **Fixed partition.** Implemented as a point mass on A (replacing `2^{-L}` in Eq. 4).
6. **Complementary passes.** Position i is predicted from the pass that masks its own
   half, so A and its complement give the same kernel; at L = 1 the kernel cannot depend
   on A at all, so the complementary gap is trivially zero there.
7. **rho = 0 "coincides with the base model".** Interpreted and verified as: with a
   status-blind proposal head and a copy review head, the draft-state model has exactly
   the same `p_theta(x)` and the same NELBO as a discrete-time absorbing-mask model whose
   mask schedule is `m_k` (reveal probability `(m_k - m_{k-1})/m_k = r_k^MD`); and the
   optimal draft-state heads at rho = 0 are exactly that (g* status-blind and equal to
   the optimal masked-diffusion denoiser, h* = copy). No vanishing-draft-dwell limit is
   needed for this finite-step statement; the dwell only changes the shape of `m_k`
   (note `m_1 = 0`, so one of the N evaluations reveals nothing new). With an arbitrary
   status-aware model the two differ, as expected.
8. **Infinite bounds.** If a head has an exact zero (optimal copy head at rho = 0, or
   ineligible single-pass positions), `L(theta; x, u) = +inf` for u outside the support
   of `r_phi`. The check requires both computations to return +inf and `r_phi(u|x) = 0`.

## Negative controls (in `test_enumeration.py`)

The checks are shown to fail when they should: a schedule without `a_{N-1} = 1`
(endpoint), a wrong reverse stage probability (Eq. 10 no longer equals the NELBO), a
credit scaled by 5% (Eq. 12-14), and the naive single-pass credit above.

## Continuous-time process (`ct_enum.py`, `ct_checks.py`, `test_ct_enumeration.py`)

The models in `dsd/dsd/draft_state.py` and `dsd/dsd/teacher_draft.py` train the
continuous-time version: forward hazards 2/(1-t) and 1/(1-t), stage marginals
`alpha = (1-t)^2`, `beta = 2t(1-t)`, `m = t^2` (exact endpoints, so App. A.6's endpoint
problem does not arise), reverse rates 2/t and 1/t, heads that do not depend on t.

```bash
.venv/bin/python ct_checks.py                         # table, about 6 s
.venv/bin/python -m pytest -q test_ct_enumeration.py  # + negative controls, about 1.5 min
```

With `tau = -log t` the reverse rates are constants, so the reverse process is a
time-homogeneous jump process and every quantity is an exact finite sum over its embedded
jump chain (next event at a given mask with probability `2/(2 n_M + n_D)`, at a given draft
with `1/(2 n_M + n_D)`). The exact likelihood is the absorption probability of that chain.

Scenarios (|V| = 3): `ct-L1-comp`, `ct-L1-uniform`, `ct-L1-rho0`, `ct-L2-comp`,
`ct-L2-comp-rho25`, `ct-L2-comp-exactteacher`, `ct-L2-uniform`, `ct-L2-fixedA`, `ct-L2-rho0`,
`ct-L3-comp`. Data, teachers and kernels are the ones above. Models: arbitrary random
time-independent heads, and the optimal heads.

| Check id | What is verified |
|---|---|
| `ct_schedule` | the marginals solve the forward equations (finite differences); exact endpoints; Bayes reverse rates are 2/t and 1/t; every token is proposed once and reviewed once in expectation |
| `ct_sampler` | the sampler ends all final with `sum_x p_theta(x) = 1`; dynamic programming over the jump chain equals the brute-force sum over event orders and draft values |
| `ct_loss_formula` | the loss as coded, `int E sum_i [1[M](2/t)CE_g + 1[D](1/t)CE_h] dt` (exact quadrature), equals the NELBO from its definition (expectation over reverse paths), by two independent computations |
| `ct_draft_kernel` | Eq. 3 normalised, `P(d_i != x_i) = rho`, Eq. 5 = enumerated entropy |
| `ct_bounds` | `NLL <= B_marg <= B <= E_u L` per x; `B` = brute-force NELBO of the mixture; `E_u L - B_marg = H(d\|x)`, `B - B_marg = I(A;d\|x)`; zero gap for uniform drafts, a fixed partition, rho = 0 and L = 1; non-trivial otherwise |
| `ct_optimal_heads` | `g* = (1-rho) q(x_i\|z) + rho E[pi~_i\|z]`; perturbing the optimal heads never lowers the loss; at L = 1, `p_theta = p_data` and `B_marg = NLL` |
| `ct_rho0_masked_diffusion` | rho = 0: zero credit, all bounds coincide; a status-blind proposal with a copy review has the any-order masked-diffusion NELBO; with the true conditionals the model is exact and the bound tight; the optimal heads are exactly that |

All pass: 7,028 assertions over 10 scenarios; errors are at most 4e-15 except the
finite-difference identities (8e-11). Example (`ct-L2-comp`, optimal heads, nats, data
average): `NLL 1.928 <= B_marg 1.938 <= B 2.088 <= E_u L 3.551`, `H(d|x) = 1.612`,
`I(A;d|x) = 0.150`: the same entropies as the finite-step `L2-comp-N4`, since the kernel
is the same.

Two observations:

1. With uniform drafts the optimal model is exact and `B_marg = NLL`. With teacher drafts
   and L >= 2 it is not (`B_marg - NLL = 0.011` nats in `ct-L2-comp`): the teacher-draft
   latent costs a little even at the optimum.
2. The partition gap `I(A;d|x)` is zero when A is a deterministic function of x.
   `dsd/dsd/teacher_draft.py` uses that (`partition: hash`): A is a pseudo-random hash of
   the sequence, so B is the fully marginal bound. Checked for a partition that is the same
   for every x (`ct-L2-fixedA`) and for one that is a function of x
   (`test_partition_as_a_function_of_x_has_no_gap`, arbitrary heads only: the optimal heads
   for an x-dependent partition are not computed).

Negative controls: a halved mask weight breaks `ct_loss_formula`; a credit scaled by 5%
puts B below the exact NLL; an unnormalised head breaks `ct_sampler`.

The Monte-Carlo estimator and the neural implementation are tied to these exact values in
`dsd/tests/test_teacher_draft.py::test_monte_carlo_bound_and_sampler_match_enumeration`.

## Not covered

The vanishing-dwell limit as a limit, the finite-step Monte Carlo estimator (uniform k
times N), and the finite-NFE sampler of the continuous-time model as an exact law (it is a
discretisation; the test above only checks that it converges).
