"""pytest entry point: one test per (scenario, check), plus negative controls.

    cd enumeration && .venv/bin/python -m pytest -q
"""
import math

import numpy as np
import pytest

import checks as C
import dsd_enum as E

SCENARIOS = C.build_scenarios()
CASES = C.applicable(SCENARIOS)


@pytest.mark.parametrize("sc,ch", CASES, ids=[f"{sc.name}::{ch.id}" for sc, ch in CASES])
def test_check(sc, ch):
    rep = ch.fn(sc)
    assert rep.n > 0, "check made no assertions"
    assert not rep.failures, f"{len(rep.failures)} failed assertions, first: {rep.failures[:5]}"


def test_required_cases_are_covered():
    """The M1 list: L=1, dependent L=2 with a context-dependent kernel, both maskings,
    uniform, fixed partition and rho=0 must all be present."""
    names = {sc.name for sc in SCENARIOS}
    by = lambda **kw: [s for s in SCENARIOS if all(getattr(s, k) == v for k, v in kw.items())]
    assert by(L=1, mode="complementary") and by(L=2, mode="complementary")
    assert by(L=2, mode="single_pass") and by(L=2, mode="uniform")
    assert [s for s in by(L=2) if not s.random_partition]
    assert by(L=2, rho=0.0) and by(L=1, rho=0.0)
    assert len(names) == len(SCENARIOS)
    # dependent data: joint is not the product of its marginals
    p = np.array([[C.P_DATA_L2[(i, j)] for j in range(3)] for i in range(3)])
    assert abs(p.sum() - 1) < 1e-12
    assert np.max(np.abs(p - np.outer(p.sum(1), p.sum(0)))) > 1e-2
    # context-dependent kernel: pi-tilde for position 0 changes with the partition
    sc = next(s for s in SCENARIOS if s.name == "L2-comp-N4")
    x = (0, 1)
    assert np.max(np.abs(sc.dm.pi_tilde(0, x, 0b01) - sc.dm.pi_tilde(0, x, 0b11))) > 1e-2
    # ... and with the other position's value
    assert np.max(np.abs(sc.dm.pi_tilde(0, (0, 1), 0b01) - sc.dm.pi_tilde(0, (0, 2), 0b01))) > 1e-2


# --------------------------------------------------------------------------- #
# negative controls: the checks must be able to fail
# --------------------------------------------------------------------------- #


def _fresh(name="L2-comp-N4"):
    return next(s for s in C.build_scenarios() if s.name == name)


def test_negative_control_broken_endpoint():
    """A schedule without a_{N-1} = 1 does not end all-mask; the endpoint check must notice."""
    sc = _fresh("L1-comp-N4")
    a, b = sc.sched.a.copy(), sc.sched.b.copy()
    a[sc.N - 1] = 0.5
    a[sc.N] = 0.5
    sc.sched = E.Schedule(a, b)
    assert C.check_all_mask_endpoint(sc).failures


def test_negative_control_wrong_reverse_stage_probability():
    """If the model used a wrong stage probability, the stage KLs would not cancel and
    Eq. 10 would no longer equal the true NELBO."""
    sc = _fresh("L1-comp-N4")

    class Wrong(E.Schedule):
        def r_MD(self, k, fill=0.0):
            return 0.9 * super().r_MD(k, fill)

    sc.sched = Wrong(sc.sched.a, sc.sched.b)
    rep = C.check_conditional_nelbo(sc)
    assert any("Eq.10 == brute-force" in f for f in rep.failures)


def test_negative_control_wrong_credit():
    """Scaling the entropy credit by 5% must break the Eq. 12/13 identity."""
    sc = _fresh("L2-comp-N4")
    orig = sc.dm.closed_form_entropy
    sc.dm.closed_form_entropy = lambda x, A: 1.05 * orig(x, A)
    assert C.check_corrected_bound(sc).failures
    assert C.check_gap_identities(sc).failures


def test_negative_control_unconditional_credit_under_single_pass():
    """Caveat recorded in the README: applying the Eq. 5 summand to *all* positions under
    single-pass masking (instead of only i in A) over-credits and violates the bound."""
    sc = _fresh("L1-single-N4")
    b = sc.bounds("optimal")
    rho = sc.dm.rho
    violated = False
    for x in sc.space.xs:
        naive_credit = E.binary_entropy(rho) + rho * E.entropy(sc.dm.pi_tilde(0, x, 0b1))
        if b.EuL[x] - naive_credit < b.nll[x] - 1e-3:
            violated = True
    assert violated


def test_report_detects_mismatch():
    R = C.Report()
    R.close("a", 1.0, 1.0 + 1e-8)
    R.leq("b", 1.0 + 1e-8, 1.0)
    R.close("c", math.inf, math.inf)
    assert len(R.failures) == 3
    assert not C.Report().passed  # an empty report is not a pass
