#!/usr/bin/env python
"""Exact checks of the continuous-time draft-state process (``ct_enum.py``).

    python ct_checks.py            # table of every check, exit status 1 on failure
    python ct_checks.py -k L2      # only scenarios whose name contains the string

This is the process that ``dsd/dsd/draft_state.py`` and
``dsd/dsd/teacher_draft.py`` train; the finite-step process of the outline is
checked by ``checks.py``. Every bound check runs with an arbitrary (random)
time-independent tabular model and with the optimal heads.
"""
from __future__ import annotations

import argparse
import functools
import math
import sys
from dataclasses import dataclass

import numpy as np

import ct_enum as CT
import dsd_enum as E
from checks import EQ_TOL, NONTRIVIAL, P_DATA_L1, P_DATA_L2, P_DATA_L3, Report  # noqa: F401


class Scenario:
    def __init__(self, name, L, rho, mode, *, teacher="tabular", fixed_A=None, seed=0, V=3):
        self.name, self.L, self.rho, self.mode, self.V = name, L, rho, mode, V
        self.space = E.Space(V, L)
        self.p_data = {1: P_DATA_L1, 2: P_DATA_L2, 3: P_DATA_L3}[L]
        rng = np.random.default_rng(seed)
        if mode == "uniform":
            tch = None
        elif teacher == "tabular":
            tch = E.TabularTeacher(V, L, rng)
        else:
            tch = E.ExactConditionalTeacher(V, L, self.p_data)
        p_A = None
        if fixed_A is not None:
            p_A = np.zeros(1 << L)
            p_A[fixed_A] = 1.0
        self.dm = E.DraftModel(V, L, rho, mode, tch, eps=1e-3, p_A=p_A)
        self.random_partition = fixed_A is None
        self._rng_model = np.random.default_rng(seed + 1000)

    def __repr__(self):
        return self.name

    @functools.cached_property
    def arbitrary(self):
        return CT.CTModel.random(self.space, self._rng_model)

    @functools.cached_property
    def _optimal(self):
        return CT.optimal_heads(self.space, self.dm, self.p_data)

    @property
    def optimal(self):
        return self._optimal[0]

    @functools.lru_cache(maxsize=None)
    def bounds(self, model_name: str) -> CT.Bounds:
        return CT.Bounds(self.space, self.dm, getattr(self, model_name), self.p_data)

    model_names = ("arbitrary", "optimal")


def build_scenarios():
    S = Scenario
    return [
        S("ct-L1-comp", 1, 0.3, "complementary", seed=1),
        S("ct-L1-uniform", 1, 0.3, "uniform", seed=2),
        S("ct-L1-rho0", 1, 0.0, "complementary", seed=3),
        # dependent L = 2 data, context-dependent kernel under complementary masking
        S("ct-L2-comp", 2, 0.3, "complementary", seed=11),
        S("ct-L2-comp-rho25", 2, 0.25, "complementary", seed=12),
        S("ct-L2-comp-exactteacher", 2, 0.3, "complementary", teacher="exact", seed=13),
        S("ct-L2-uniform", 2, 0.3, "uniform", seed=16),
        S("ct-L2-fixedA", 2, 0.3, "complementary", fixed_A=0b01, seed=17),
        S("ct-L2-rho0", 2, 0.0, "complementary", seed=19),
        S("ct-L3-comp", 3, 0.3, "complementary", seed=30),
    ]


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #


def check_schedule(sc) -> Report:
    """Stage marginals solve the forward equations; exact endpoints; the
    reverse rates are 2/t and 1/t; every token is proposed once and reviewed
    once in expectation."""
    r = Report()
    h = 1e-6
    for t in np.linspace(0.02, 0.98, 25):
        a, b, m = CT.alpha(t), CT.beta(t), CT.mask_prob(t)
        r.close("marginals sum to 1", a + b + m, 1.0)
        l1, l2 = CT.forward_hazards(t)
        da = (CT.alpha(t + h) - CT.alpha(t - h)) / (2 * h)
        db = (CT.beta(t + h) - CT.beta(t - h)) / (2 * h)
        r.close("d alpha/dt = -l1 alpha", da, -l1 * a, tol=1e-7)
        r.close("d beta/dt = l1 alpha - l2 beta", db, l1 * a - l2 * b, tol=1e-7)
        rmd, rdf = CT.reverse_rates(t)
        r.close("reverse M->D rate = 2/t", rmd, 2 / t)
        r.close("reverse D->F rate = 1/t", rdf, 1 / t)
    r.close("all final at t = 0", [CT.alpha(0.0), CT.beta(0.0), CT.mask_prob(0.0)], [1, 0, 0])
    r.close("all mask at t = 1", [CT.alpha(1.0), CT.beta(1.0), CT.mask_prob(1.0)], [0, 0, 1])
    xs, ws = np.polynomial.legendre.leggauss(8)
    ts, ws = 0.5 * (xs + 1), 0.5 * ws
    r.close("int m(t) 2/t dt = 1", float((ws * CT.mask_prob(ts) * 2 / ts).sum()), 1.0)
    r.close("int beta(t) 1/t dt = 1", float((ws * CT.beta(ts) / ts).sum()), 1.0)
    return r


def check_sampler(sc) -> Report:
    """The continuous-time sampler ends all final with total mass 1; dynamic
    programming over the jump chain agrees with the sum over event orders."""
    r = Report()
    orders = list(CT.event_orders(sc.L))
    r.close("event-order probabilities sum to 1", sum(CT.order_probability(sc.space, o) for o in orders), 1.0)
    r.true("number of orders = (2L)! / 2^L", len(orders) == math.factorial(2 * sc.L) // 2 ** sc.L)
    for name in sc.model_names:
        px = CT.sample_distribution(sc.space, getattr(sc, name))
        r.close(f"{name}: sum_x p_theta(x) = 1", sum(px.values()), 1.0)
        if sc.L <= 2:
            bf = CT.sample_distribution_bruteforce(sc.space, getattr(sc, name))
            r.close(f"{name}: DP = brute force", [px[x] for x in sc.space.xs], [bf[x] for x in sc.space.xs])
    return r


def check_loss_formula(sc) -> Report:
    """The loss as coded (time integral with weights 2/t and 1/t) equals the
    NELBO from its definition (expectation over reverse paths)."""
    r = Report()
    model = sc.arbitrary
    for x in sc.space.xs:
        for d in sc.space.xs:
            integral = CT.cond_nelbo_integral(sc.space, model, x, d)
            jump = CT.cond_nelbo_jump(sc.space, model, x, d)
            r.close(f"integral = jump chain x={x} d={d}", integral, jump)
            if sc.L <= 2:
                r.close(f"jump chain = path enumeration x={x} d={d}", jump,
                        CT.cond_nelbo_paths(sc.space, model, x, d))
    return r


def check_draft_kernel(sc) -> Report:
    """Eq. 3-5 for the kernel used here (the kernel does not depend on the process)."""
    r = Report()
    for x in sc.space.xs:
        for A in range(1 << sc.L):
            if sc.dm.p_A[A] == 0:
                continue
            tot = 0.0
            for i in range(sc.L):
                K = sc.dm.K(i, x, A)
                r.close("K normalised", K.sum(), 1.0)
                r.close("P(d_i != x_i) = rho", 1.0 - K[x[i]], sc.rho)
                tot += E.entropy(K)
            r.close("Eq. 5 closed form = enumerated H(d | x, A)", sc.dm.closed_form_entropy(x, A), tot)
    return r


def check_bounds(sc) -> Report:
    """NLL <= B_marg <= B <= E_u L per x; B equals the brute-force NELBO of the
    mixture minus nothing else; the gap identities of Eq. 14."""
    r = Report()
    nontrivial = False
    for name in sc.model_names:
        b = sc.bounds(name)
        for x in sc.space.xs:
            if not math.isfinite(b.EL[x]):
                r.true(f"{name}: infinite bound only off the kernel's support x={x}", sc.rho == 0.0)
                continue
            r.leq(f"{name}: NLL <= B_marg x={x}", b.nll[x], b.B_marg[x])
            r.leq(f"{name}: B_marg <= B x={x}", b.B_marg[x], b.B[x])
            r.leq(f"{name}: B <= E_u L x={x}", b.B[x], b.EL[x])
            r.close(f"{name}: E_u L - B = E_A H(d|x,A) x={x}", b.EL[x] - b.B[x], b.H_d_A[x])
            r.close(f"{name}: E_u L - B_marg = H(d|x) x={x}", b.EL[x] - b.B_marg[x], b.H_d[x])
            r.close(f"{name}: B - B_marg = I(A;d|x) x={x}", b.B[x] - b.B_marg[x], b.I_A_d[x])
            if sc.L <= 2:
                mix = sum(sc.dm.p_A[A] * CT.mixture_nelbo_bruteforce(sc.space, sc.dm, getattr(sc, name), x, A)
                          for A in range(1 << sc.L) if sc.dm.p_A[A] > 0)
                r.close(f"{name}: B = brute-force mixture NELBO x={x}", b.B[x], mix)
            nontrivial |= b.I_A_d[x] > NONTRIVIAL
    zero_gap = sc.mode == "uniform" or not sc.random_partition or sc.rho == 0.0 or sc.L == 1
    if zero_gap:
        b = sc.bounds("arbitrary")
        for x in sc.space.xs:
            r.close(f"I(A;d|x) = 0 x={x}", b.I_A_d[x], 0.0)
    else:
        r.true("the partition gap is non-trivial in this scenario", nontrivial)
    return r


def check_optimal_heads(sc) -> Report:
    """g* closed form; (g*, h*) minimise the expected loss; at L = 1 the model
    is exact and the marginal bound is tight."""
    r = Report()
    opt, g_formula, reach_g, reach_h = sc._optimal
    r.close("g* = (1-rho) q(x_i|z) + rho E[pi~_i|z]", opt.g[reach_g], g_formula[reach_g])
    base = CT.expected_loss(sc.space, sc.dm, opt, sc.p_data)
    rng = np.random.default_rng(7)
    for trial in range(4):
        pert = CT.CTModel(opt.g.copy(), opt.h.copy())
        target = pert.g if trial % 2 == 0 else pert.h
        reach = reach_g if trial % 2 == 0 else reach_h
        noise = rng.dirichlet(np.ones(sc.V), size=target.shape[:2])
        target[reach] = 0.9 * target[reach] + 0.1 * noise[reach]
        r.leq(f"optimal heads minimise E L (perturbation {trial})", base,
              CT.expected_loss(sc.space, sc.dm, pert, sc.p_data))
    if sc.L == 1:
        b = sc.bounds("optimal")
        for x in sc.space.xs:
            r.close(f"L=1: p_theta = p_data x={x}", b.p_theta[x], sc.p_data[x])
            r.close(f"L=1: B_marg = NLL x={x}", b.B_marg[x], b.nll[x])
    return r


def check_rho0(sc) -> Report:
    """rho = 0: the credit vanishes and all bounds coincide; a status-blind
    proposal with a copy review is masked diffusion (any-order NELBO, the
    same p_theta); the optimal heads are exactly that with the true
    conditionals, so the model is exact and the bound is tight."""
    r = Report()
    exact = E.ExactConditionalTeacher(sc.V, sc.L, sc.p_data)
    rng = np.random.default_rng(5)
    table = {}

    def random_denoiser(i, vis):
        key = (i, vis)
        if key not in table:
            table[key] = rng.dirichlet(np.ones(sc.V))
        return table[key]

    def exact_denoiser(i, vis):
        masked = sum(1 << j for j in range(sc.L) if vis[j] is None)
        x = tuple(0 if v is None else v for v in vis)
        return exact(i, x, masked)

    for label, den in (("random", random_denoiser), ("exact", exact_denoiser)):
        model = CT.status_blind_model(sc.space, den)
        b = CT.Bounds(sc.space, sc.dm, model, sc.p_data)
        for x in sc.space.xs:
            r.close(f"{label}: credit = 0 x={x}", b.H_d_A[x], 0.0)
            r.close(f"{label}: E_u L = B = B_marg x={x}", [b.EL[x], b.B[x]], [b.B_marg[x], b.B_marg[x]])
            r.close(f"{label}: B = any-order masked-diffusion NELBO x={x}", b.B[x],
                    CT.any_order_nll(sc.space, den, x))
            if label == "exact":
                r.close(f"exact: p_theta = p_data x={x}", b.p_theta[x], sc.p_data[x])
                r.close(f"exact: B = NLL x={x}", b.B[x], b.nll[x])
    opt = sc.optimal
    ref = CT.status_blind_model(sc.space, exact_denoiser)
    _, _, reach_g, reach_h = sc._optimal
    r.close("optimal g* at rho = 0 is the status-blind true conditional", opt.g[reach_g], ref.g[reach_g])
    r.close("optimal h* at rho = 0 copies the draft", opt.h[reach_h], ref.h[reach_h])
    return r


@dataclass
class Check:
    id: str
    ref: str
    fn: object
    applies: object = lambda sc: True


CHECKS = [
    Check("ct_schedule", "App. A.6 (hazards, endpoints), reverse rates", check_schedule),
    Check("ct_sampler", "Sec. 4.4: the sampler ends all final, mass 1", check_sampler),
    Check("ct_loss_formula", "Eq. 10 in continuous time", check_loss_formula),
    Check("ct_draft_kernel", "Eq. 3, Eq. 5", check_draft_kernel),
    Check("ct_bounds", "Eq. 12-14: NLL <= B_marg <= B <= E_u L and the gaps", check_bounds),
    Check("ct_optimal_heads", "Sec. 4.4, App. A.5", check_optimal_heads),
    Check("ct_rho0_masked_diffusion", "App. A.7 (MDLM limiting case)", check_rho0, lambda sc: sc.rho == 0.0),
]


def applicable(scenarios=None):
    scenarios = build_scenarios() if scenarios is None else scenarios
    return [(sc, ch) for sc in scenarios for ch in CHECKS if ch.applies(sc)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", default="", help="substring filter on scenario names")
    args = ap.parse_args(argv)
    n_fail = n_assert = 0
    worst = 0.0
    for sc in [s for s in build_scenarios() if args.k in s.name]:
        print(f"\n== {sc.name}  (L={sc.L}, rho={sc.rho}, mode={sc.mode}"
              f"{', fixed A' if not sc.random_partition else ''})")
        for ch in CHECKS:
            if not ch.applies(sc):
                continue
            rep = ch.fn(sc)
            n_fail += not rep.passed
            n_assert += rep.n
            worst = max(worst, rep.max_err)
            print(f"  [{'PASS' if rep.passed else 'FAIL'}] {ch.id:<26} {rep.n:>6} assertions  "
                  f"max rel err {rep.max_err:8.1e}   ({ch.ref})")
            for f in rep.failures[:8]:
                print(f"         FAILED: {f}")
        print("  data-averaged values in nats (E_x):")
        print(f"    {'model':<10} {'NLL':>9} {'B_marg':>9} {'B':>9} {'E_u L':>9} {'H(d|x)':>9} {'I(A;d|x)':>9}")
        for name in sc.model_names:
            b = sc.bounds(name)
            vals = [b.avg(v) for v in (b.nll, b.B_marg, b.B, b.EL, b.H_d, b.I_A_d)]
            print(f"    {name:<10} " + " ".join(f"{v:9.4f}" for v in vals))
    print(f"\n{n_assert} assertions, {n_fail} failed checks, worst relative error {worst:.1e}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
