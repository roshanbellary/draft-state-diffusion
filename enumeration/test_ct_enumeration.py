"""pytest entry point for the continuous-time checks, plus negative controls.

    cd enumeration && .venv/bin/python -m pytest -q test_ct_enumeration.py
"""
import numpy as np
import pytest

import ct_checks as C
import ct_enum as CT
import dsd_enum as E

SCENARIOS = C.build_scenarios()
CASES = C.applicable(SCENARIOS)


@pytest.mark.parametrize("sc,ch", CASES, ids=[f"{sc.name}::{ch.id}" for sc, ch in CASES])
def test_check(sc, ch):
    rep = ch.fn(sc)
    assert rep.n > 0, "check made no assertions"
    assert not rep.failures, f"{len(rep.failures)} failed assertions, first: {rep.failures[:5]}"


def test_required_cases_are_covered():
    by = lambda **kw: [s for s in SCENARIOS if all(getattr(s, k) == v for k, v in kw.items())]
    assert by(L=1, mode="complementary") and by(L=2, mode="complementary") and by(L=2, mode="uniform")
    assert by(L=2, rho=0.0) and [s for s in by(L=2) if not s.random_partition]
    # dependent data and a context-dependent kernel in the L = 2 complementary scenario
    sc = next(s for s in SCENARIOS if s.name == "ct-L2-comp")
    p = np.array([[sc.p_data[(i, j)] for j in range(3)] for i in range(3)])
    assert np.max(np.abs(p - np.outer(p.sum(1), p.sum(0)))) > 1e-2
    assert np.max(np.abs(sc.dm.pi_tilde(0, (0, 1), 0b01) - sc.dm.pi_tilde(0, (0, 1), 0b11))) > 1e-2
    assert np.max(np.abs(sc.dm.pi_tilde(0, (0, 1), 0b01) - sc.dm.pi_tilde(0, (0, 2), 0b01))) > 1e-2
    b = sc.bounds("optimal")
    assert b.avg(b.I_A_d) > 1e-2  # the partition gap is real with a random partition


def _fresh(name="ct-L2-comp"):
    return next(s for s in C.build_scenarios() if s.name == name)


# --------------------------------------------------------------------------- #
# negative controls: the checks must be able to fail
# --------------------------------------------------------------------------- #


def test_negative_control_wrong_loss_weight(monkeypatch):
    """Weights 1/t and 1/t (instead of 2/t and 1/t) do not give the NELBO."""
    sc = _fresh()
    x, d = (0, 1), (1, 1)
    good = CT.cond_nelbo_integral(sc.space, sc.arbitrary, x, d)
    monkeypatch.setattr(CT, "mask_prob", lambda t: 0.5 * t ** 2)  # halves the mask weight
    bad = CT.cond_nelbo_integral(sc.space, sc.arbitrary, x, d)
    assert abs(good - CT.cond_nelbo_jump(sc.space, sc.arbitrary, x, d)) < 1e-12
    assert abs(bad - good) > 1e-2
    assert C.check_loss_formula(sc).failures


def test_negative_control_overcredit():
    """A credit 5% too large breaks the ordering of the bounds for the optimal model."""
    sc = _fresh("ct-L2-uniform")
    orig = E.DraftModel.closed_form_entropy
    try:
        E.DraftModel.closed_form_entropy = lambda self, x, A: 1.05 * orig(self, x, A)
        b = CT.Bounds(sc.space, sc.dm, sc.optimal, sc.p_data)
    finally:
        E.DraftModel.closed_form_entropy = orig
    assert any(b.B[x] < b.nll[x] - 1e-6 for x in sc.space.xs)


def test_negative_control_unnormalised_head():
    """A head that does not sum to one is caught by the sampler check."""
    sc = _fresh()
    sc.arbitrary.g[:] *= 0.9
    assert C.check_sampler(sc).failures


def test_optimal_model_is_not_exact_beyond_one_token():
    """With teacher drafts and L >= 2 the marginal bound is not tight even for
    the optimal heads (the extra latent costs something); with uniform drafts
    it is. Recorded so that a change in either direction is noticed."""
    comp = _fresh("ct-L2-comp").bounds("optimal")
    assert comp.avg(comp.B_marg) - comp.avg(comp.nll) > 1e-3
    uni = _fresh("ct-L2-uniform").bounds("optimal")
    assert abs(uni.avg(uni.B_marg) - uni.avg(uni.nll)) < 1e-9


def test_partition_as_a_function_of_x_has_no_gap():
    """``partition: hash`` in dsd/teacher_draft.py: A = f(x). For every x the
    bound with the point-mass partition f(x) is valid and equals the fully
    marginal bound (the same model for all x; the kernel changes with x)."""
    sc = _fresh()
    f = {x: (3 * x[0] + x[1] + 1) % 4 for x in sc.space.xs}  # an arbitrary map to the 4 partitions
    assert len(set(f.values())) == 4
    for A in range(4):
        p_A = np.zeros(4)
        p_A[A] = 1.0
        dm = E.DraftModel(sc.V, sc.L, sc.rho, "complementary", sc.dm.teacher, eps=1e-3, p_A=p_A)
        b = CT.Bounds(sc.space, dm, sc.arbitrary, sc.p_data)
        for x in [x for x in sc.space.xs if f[x] == A]:
            assert b.nll[x] <= b.B[x] + 1e-10
            assert abs(b.B[x] - b.B_marg[x]) < 1e-10 and abs(b.I_A_d[x]) < 1e-12
            assert abs(b.EL[x] - b.B[x] - dm.closed_form_entropy(x, A)) < 1e-10


def test_rate_as_a_function_of_x_keeps_the_bound_valid():
    """``rho_dist: uniform_hash`` in dsd/teacher_draft.py: the wrong-draft rate
    rho = g(x) and the partition A = f(x) are both functions of the sequence.
    q(d | x) is then one fixed kernel, so for every x the bound with that x's
    (rate, partition) is valid, equals the fully marginal bound, and its
    credit is the closed-form entropy. The model is the same for all x."""
    sc = _fresh()
    rates = [0.0, 0.07, 0.5, 0.93, 1.0]
    g = {x: rates[(2 * x[0] + 5 * x[1]) % len(rates)] for x in sc.space.xs}
    f = {x: (3 * x[0] + x[1] + 1) % 4 for x in sc.space.xs}
    assert len(set(g.values())) >= 3 and len(set(f.values())) == 4
    nll = CT.Bounds(sc.space, sc.dm, sc.arbitrary, sc.p_data).nll  # depends on the model only
    seen = 0
    for A in range(4):
        for rho in rates:
            xs = [x for x in sc.space.xs if f[x] == A and g[x] == rho]
            if not xs:
                continue
            p_A = np.zeros(4)
            p_A[A] = 1.0
            dm = E.DraftModel(sc.V, sc.L, rho, "complementary", sc.dm.teacher, eps=1e-3, p_A=p_A)
            b = CT.Bounds(sc.space, dm, sc.arbitrary, sc.p_data)
            for x in xs:
                seen += 1
                assert abs(b.nll[x] - nll[x]) < 1e-12
                assert b.nll[x] <= b.B[x] + 1e-10
                assert abs(b.B[x] - b.B_marg[x]) < 1e-10 and abs(b.I_A_d[x]) < 1e-12
                assert abs(b.EL[x] - b.B[x] - dm.closed_form_entropy(x, A)) < 1e-10
                if rho == 0.0:  # no drafts are wrong: the credit vanishes
                    assert abs(dm.closed_form_entropy(x, A)) < 1e-12
    assert seen == len(sc.space.xs)
    # averaged over the data the mixed-rate bound is still an upper bound on the NLL
    avg_B = sum(sc.p_data[x] * CT.Bounds(
        sc.space, E.DraftModel(sc.V, sc.L, g[x], "complementary", sc.dm.teacher, eps=1e-3,
                               p_A=np.eye(4)[f[x]]), sc.arbitrary, sc.p_data).B[x] for x in sc.space.xs)
    assert avg_B >= sum(sc.p_data[x] * nll[x] for x in sc.space.xs) - 1e-10
