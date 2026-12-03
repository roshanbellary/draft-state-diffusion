"""Scenarios and checks for the exact-enumeration milestone (M1 / H5).

Each check is a function ``check(scenario) -> Report``.  A Report collects many
individual assertions (equalities with an explicit tolerance, inequalities with
an explicit slack) and records the worst error.  Nothing is sampled.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

import dsd_enum as E

EQ_TOL = 1e-10  # |lhs - rhs| <= EQ_TOL * max(1, |lhs|, |rhs|)
INEQ_SLACK = 1e-10  # lhs <= rhs + INEQ_SLACK
NONTRIVIAL = 1e-4  # a quantity that must be visibly non-zero for a check to be non-vacuous


# --------------------------------------------------------------------------- #
# report object
# --------------------------------------------------------------------------- #


@dataclass
class Report:
    n: int = 0
    max_err: float = 0.0
    failures: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures and self.n > 0

    def close(self, name, a, b, tol=EQ_TOL):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        self.n += 1
        if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            self.failures.append(f"{name}: non-finite or shape mismatch")
            return
        scale = max(1.0, float(np.max(np.abs(a), initial=0.0)), float(np.max(np.abs(b), initial=0.0)))
        err = float(np.max(np.abs(a - b), initial=0.0))
        self.max_err = max(self.max_err, err / scale)
        if err > tol * scale:
            self.failures.append(f"{name}: |diff| = {err:.3e} (lhs={a.ravel()[:4]}, rhs={b.ravel()[:4]})")

    def leq(self, name, a, b, slack=INEQ_SLACK):
        """Assert a <= b."""
        self.n += 1
        if math.isnan(a) or math.isnan(b):
            self.failures.append(f"{name}: nan")
            return
        if a > b + slack:
            self.failures.append(f"{name}: {a!r} > {b!r} (violation {a - b:.3e})")

    def true(self, name, cond):
        self.n += 1
        if not cond:
            self.failures.append(f"{name}: false")

    def note(self, text):
        self.notes.append(text)


# --------------------------------------------------------------------------- #
# scenarios
# --------------------------------------------------------------------------- #

P_DATA_L1 = {(0,): 0.5, (1,): 0.3, (2,): 0.2}
# Dependent (non-product) two-token distribution over V = {0,1,2}.
P_DATA_L2 = {
    (0, 0): 0.30, (0, 1): 0.05, (0, 2): 0.05,
    (1, 0): 0.02, (1, 1): 0.20, (1, 2): 0.08,
    (2, 0): 0.10, (2, 1): 0.05, (2, 2): 0.15,
}  # fmt: skip


# Dependent three-token distribution (fixed seed), used for one extra scenario in which
# positions in the same half of the partition are predicted without seeing each other.
P_DATA_L3 = dict(zip(itertools.product(range(3), repeat=3),
                     np.random.default_rng(2026).dirichlet(np.full(27, 0.7))))


class Scenario:
    def __init__(self, name, L, N, rho, mode, *, schedule="default", teacher="tabular",
                 fixed_A=None, seed=0, V=3):
        self.name, self.L, self.N, self.rho, self.mode = name, L, N, rho, mode
        self.V = V
        self.fixed_A = fixed_A
        self.space = E.Space(V, L)
        self.p_data = {1: P_DATA_L1, 2: P_DATA_L2, 3: P_DATA_L3}[L]
        rng = np.random.default_rng(seed)
        self.sched = E.Schedule.default(N) if schedule == "default" else E.Schedule.random(N, rng)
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
        return E.ReverseModel.random(self.space, self.N, self._rng_model)

    @functools.cached_property
    def _optimal(self):
        return E.optimal_heads(self.space, self.sched, self.dm, self.p_data)

    @property
    def optimal(self):
        return self._optimal[0]

    @functools.cached_property
    def info(self):
        return {x: E.DraftInfo(self.space, self.dm, x) for x in self.space.xs}

    @functools.cached_property
    def paths(self):
        """paths[x][d] = dict(path -> q(path | x, d)), by direct expansion of Eq. 6."""
        return {x: {d: E.enumerate_paths(self.space, self.sched, x, d) for d in self.space.xs}
                for x in self.space.xs}

    @functools.lru_cache(maxsize=None)
    def bounds(self, model_name: str) -> "Bounds":
        return Bounds(self, getattr(self, model_name))

    @property
    def model_names(self):
        return ("arbitrary", "optimal")


class Bounds:
    """All likelihood/bound quantities of one (scenario, reverse model) pair."""

    def __init__(self, sc: Scenario, model: E.ReverseModel, fill: float = 0.0):
        sp, sched, dm = sc.space, sc.sched, sc.dm
        self.sc, self.model = sc, model
        self.P = {k: E.reverse_matrix(sp, sched, model, k, fill) for k in range(1, sched.N + 1)}
        self.dist = E.sampler_distributions(sp, sched, self.P)
        self.nll = {x: -math.log(self.dist[0][sp.clean(x)]) for x in sp.xs}
        nA = 1 << sp.L
        self.A_support = [A for A in range(nA) if dm.p_A[A] > 0]
        # Eq. 10 as written, for every d (L depends on u only through d).
        self.L_formula = {x: {d: E.cond_nelbo_formula(sp, sched, model, x, d) for d in sp.xs} for x in sp.xs}
        # Same quantity from the NELBO definition, by brute-force path enumeration.
        self.L_brute = {x: {d: E.nelbo_bruteforce(sp, sched, self.P, sc.paths[x][d]) for d in sp.xs}
                        for x in sp.xs}
        self.r = {x: {A: {d: dm.r_d(d, x, A) for d in sp.xs} for A in self.A_support} for x in sp.xs}
        # E_{d | x, A} L(theta; x, (A, d))
        self.EdL = {x: {A: sum(w * self.L_formula[x][d] for d, w in self.r[x][A].items() if w > 0)
                        for A in self.A_support} for x in sp.xs}
        self.H_cf = {x: {A: dm.closed_form_entropy(x, A) for A in self.A_support} for x in sp.xs}
        # Uncorrected average (Eq. 11 integrand) and corrected bound B (Eq. 13), as written.
        self.EuL = {x: sum(dm.p_A[A] * self.EdL[x][A] for A in self.A_support) for x in sp.xs}
        self.B = {x: sum(dm.p_A[A] * (self.EdL[x][A] - self.H_cf[x][A]) for A in self.A_support)
                  for x in sp.xs}
        # Brute-force NELBO of the mixture q(z_{1:N} | x, A)  (Eq. 12).
        self.nelbo_A = {
            x: {A: E.nelbo_bruteforce(sp, sched, self.P,
                                      E.mix_paths((self.r[x][A][d], sc.paths[x][d]) for d in sp.xs))
                for A in self.A_support}
            for x in sp.xs
        }
        # Brute-force NELBO of the fully marginal q(z_{1:N} | x): B_marg.
        self.B_marg = {
            x: E.nelbo_bruteforce(sp, sched, self.P, E.mix_paths(
                (dm.p_A[A] * self.r[x][A][d], sc.paths[x][d]) for A in self.A_support for d in sp.xs))
            for x in sp.xs
        }

    def avg(self, per_x: dict) -> float:
        return sum(p * per_x[x] for x, p in self.sc.p_data.items())


def build_scenarios():
    S = Scenario
    return [
        # |V| = 3, L = 1
        S("L1-comp-N2", 1, 2, 0.3, "complementary", seed=1),
        S("L1-comp-N4", 1, 4, 0.3, "complementary", seed=2),
        S("L1-comp-N5-randsched", 1, 5, 0.3, "complementary", schedule="random", seed=3),
        S("L1-single-N4", 1, 4, 0.6, "single_pass", seed=4),
        S("L1-uniform-N4", 1, 4, 0.3, "uniform", seed=5),
        S("L1-rho0-N4", 1, 4, 0.0, "complementary", seed=6),
        # dependent L = 2 data with a context-dependent draft kernel
        S("L2-comp-N2", 2, 2, 0.3, "complementary", seed=10),
        S("L2-comp-N4", 2, 4, 0.3, "complementary", seed=11),
        S("L2-comp-N3-randsched", 2, 3, 0.25, "complementary", schedule="random", seed=12),
        S("L2-comp-N3-exactteacher", 2, 3, 0.3, "complementary", teacher="exact", seed=13),
        S("L2-single-N4", 2, 4, 0.6, "single_pass", seed=14),
        S("L2-single-N3-randsched", 2, 3, 0.4, "single_pass", schedule="random", seed=15),
        S("L2-uniform-N4", 2, 4, 0.3, "uniform", seed=16),
        S("L2-fixedA-N4", 2, 4, 0.3, "complementary", fixed_A=0b01, seed=17),
        S("L2-fixedA-single-N3", 2, 3, 0.6, "single_pass", fixed_A=0b01, seed=18),
        S("L2-rho0-N4", 2, 4, 0.0, "complementary", seed=19),
        S("L2-rho0-single-N3", 2, 3, 0.0, "single_pass", seed=20),
        # extra: L = 3, where the partition has genuinely different shapes
        S("L3-comp-N3", 3, 3, 0.3, "complementary", seed=30),
    ]


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #


def check_forward_normalization(sc) -> Report:
    """Every forward kernel q(z_k | z_{k-1}, x, u) is a stochastic matrix (Eq. 6)."""
    R = Report()
    sp, sched = sc.space, sc.sched
    R.true("a_k in [0,1]", np.all((sched.a[1:] >= 0) & (sched.a[1:] <= 1)))
    R.true("b_k in [0,1]", np.all((sched.b[1:] >= 0) & (sched.b[1:] <= 1)))
    for x in sp.xs:
        for d in sp.xs:
            for k in range(1, sched.N + 1):
                T = E.fwd_matrix(sp, sched, k, x, d)
                R.true(f"T>=0 x={x} d={d} k={k}", np.all(T >= 0))
                R.close(f"rows sum to 1 x={x} d={d} k={k}", T.sum(1), np.ones(sp.n))
    return R


def check_stage_marginals(sc) -> Report:
    """Propagating Eq. 6 kernels reproduces the Eq. 7 recursions at every step."""
    R = Report()
    sp, sched = sc.space, sc.sched
    R.close("alpha+beta+m = 1", sched.alpha + sched.beta + sched.m, np.ones(sched.N + 1))
    for x in sp.xs:
        for d in sp.xs:
            v = np.zeros(sp.n)
            v[sp.clean(x)] = 1.0
            for k in range(1, sched.N + 1):
                v = v @ E.fwd_matrix(sp, sched, k, x, d)
                want = np.zeros(sp.n)
                for z, p in E.marginal_states(sp, sched, k, x, d):
                    want[sp.index[z]] += p
                R.close(f"q(z_k|x,u) x={x} d={d} k={k}", v, want)
    return R


def check_all_mask_endpoint(sc) -> Report:
    """z_N = M^L exactly (Section 4.2), from the kernels and from the path enumeration."""
    R = Report()
    sp, sched = sc.space, sc.sched
    R.close("alpha_N = 0", sched.alpha[-1], 0.0)
    R.close("beta_N = 0", sched.beta[-1], 0.0)
    R.close("m_N = 1", sched.m[-1], 1.0)
    for x in sp.xs:
        for d in sp.xs:
            v = np.zeros(sp.n)
            v[sp.clean(x)] = 1.0
            for k in range(1, sched.N + 1):
                v = v @ E.fwd_matrix(sp, sched, k, x, d)
            R.close(f"q(z_N = M^L | x,u) x={x} d={d}", v[sp.all_mask], 1.0)
            paths = sc.paths[x][d]
            R.close(f"path probs sum to 1 x={x} d={d}", sum(paths.values()), 1.0)
            R.true(f"all paths end all-mask x={x} d={d}", all(p[-1] == sp.all_mask for p in paths))
            # Fact 1 of the entropy-credit argument: every position visits the draft stage.
            ok = all(
                all(any(sp.states[zi][i] == sp.D(d[i]) for zi in p) for i in range(sp.L)) for p in paths
            )
            R.true(f"every position visits draft stage x={x} d={d}", ok)
    return R


def check_reverse_probabilities(sc) -> Report:
    """Eq. 8 ratios lie in [0,1] and equal the exact Bayes posterior of the forward chain."""
    R = Report()
    sp, sched = sc.space, sc.sched
    n_defined = 0
    for k in range(1, sched.N + 1):
        if sched.m[k] > 0:
            r = sched.r_MD(k)
            R.leq(f"r_MD[{k}] >= 0", 0.0, r, 0.0)
            R.leq(f"r_MD[{k}] <= 1", r, 1.0, 1e-15)
            n_defined += 1
        if sched.beta[k] > 0:
            r = sched.r_DF(k)
            R.leq(f"r_DF[{k}] >= 0", 0.0, r, 0.0)
            R.leq(f"r_DF[{k}] <= 1", r, 1.0, 1e-15)
            n_defined += 1
    R.true("some ratio defined", n_defined > 0)
    R.close("r_DF[1] = 1 (step 1 finalises every draft)", sched.r_DF(1), 1.0)
    # Bayes: q(z_{k-1} | z_k, x, u) equals Eq. 9 with oracle heads g = delta_{d_i}, h = delta_{x_i}.
    for x in sp.xs:
        for d in sp.xs:
            g = np.zeros((sched.N + 1, sp.n, sp.L, sp.V))
            h = np.zeros_like(g)
            for i in range(sp.L):
                g[:, :, i, d[i]] = 1.0
                h[:, :, i, x[i]] = 1.0
            oracle = E.ReverseModel(g, h, "oracle")
            prev = np.zeros(sp.n)
            prev[sp.clean(x)] = 1.0
            for k in range(1, sched.N + 1):
                T = E.fwd_matrix(sp, sched, k, x, d)
                joint = prev[:, None] * T  # [z_{k-1}, z_k]
                cur = joint.sum(0)
                P = E.reverse_matrix(sp, sched, oracle, k)
                for zi in np.nonzero(cur > 0)[0]:
                    R.close(f"posterior x={x} d={d} k={k} z={sp.states[zi]}", joint[:, zi] / cur[zi], P[zi])
                prev = cur
    return R


def check_reverse_normalization(sc) -> Report:
    """Every reverse kernel p_theta(z_{k-1} | z_k) is a stochastic matrix (Eq. 9)."""
    R = Report()
    sp, sched = sc.space, sc.sched
    for name in sc.model_names:
        model = getattr(sc, name)
        R.close(f"{name}: g normalised", model.g[1:].sum(-1), np.ones(model.g[1:].shape[:-1]))
        R.close(f"{name}: h normalised", model.h[1:].sum(-1), np.ones(model.h[1:].shape[:-1]))
        for fill in (0.0, 1.0):
            for k in range(1, sched.N + 1):
                P = E.reverse_matrix(sp, sched, model, k, fill)
                R.true(f"{name}: P>=0 k={k} fill={fill}", np.all(P >= 0))
                R.close(f"{name}: rows sum to 1 k={k} fill={fill}", P.sum(1), np.ones(sp.n))
    return R


def check_sampler(sc) -> Report:
    """The reverse sampler is a normalised generator that ends all-final (Section 4.4)."""
    R = Report()
    sp, sched = sc.space, sc.sched
    final_states = [zi for zi, z in enumerate(sp.states) if all(sp.stage(s) == "F" for s in z)]
    for name in sc.model_names:
        model = getattr(sc, name)
        dists = {}
        for fill in (0.0, 1.0):
            P = {k: E.reverse_matrix(sp, sched, model, k, fill) for k in range(1, sched.N + 1)}
            dist = E.sampler_distributions(sp, sched, P)
            dists[fill] = dist
            R.close(f"{name}: z_0 all final (fill={fill})", dist[0][final_states].sum(), 1.0)
            R.close(f"{name}: sum_x p_theta(x) = 1 (fill={fill})",
                    sum(dist[0][sp.clean(x)] for x in sp.xs), 1.0)
            # The sampler's joint stage law at step k equals the forward one: iid (alpha_k, beta_k, m_k).
            for k in range(sched.N + 1):
                got = {}
                for zi, z in enumerate(sp.states):
                    key = tuple(sp.stage(s) for s in z)
                    got[key] = got.get(key, 0.0) + dist[k][zi]
                stp = sched.stage_prob(k)
                for key, val in got.items():
                    R.close(f"{name}: stage law k={k} {key} (fill={fill})", val,
                            math.prod(stp[s] for s in key))
        for k in range(sched.N + 1):
            R.close(f"{name}: sampler law independent of 0/0 convention k={k}", dists[0.0][k], dists[1.0][k])
    return R


def check_draft_kernel(sc) -> Report:
    """Eq. 3-4: K and r_phi are normalised; c_i are iid Bernoulli(rho) independent of A."""
    R = Report()
    sp, dm = sc.space, sc.dm
    for x in sp.xs:
        info = sc.info[x]
        R.close(f"sum_u r(u|x) = 1 x={x}", info.joint.sum(), 1.0)
        for A in range(1 << sp.L):
            for i in range(sp.L):
                K = dm.K(i, x, A)
                R.true(f"K >= 0 x={x} A={A} i={i}", np.all(K >= 0))
                R.close(f"K normalised x={x} A={A} i={i}", K.sum(), 1.0)
                if dm.eligible(i, A):
                    R.close(f"P(d_i != x_i | x, A) = rho x={x} A={A} i={i}", 1.0 - K[x[i]], dm.rho)
                    R.close(f"pi-tilde(x_i) = 0 x={x} A={A} i={i}", dm.pi_tilde(i, x, A)[x[i]], 0.0)
                else:
                    R.close(f"ineligible position keeps x_i x={x} A={A} i={i}", K[x[i]], 1.0)
                if dm.mode in ("complementary", "single_pass") and dm.eligible(i, A):
                    R.leq(f"denominator >= (V-1) eps x={x} A={A} i={i}",
                          (sp.V - 1) * dm.eps, dm.pi_tilde_denominator(i, x, A), 1e-15)
            if dm.p_A[A] > 0 and dm.mode != "single_pass":
                # law of c given (x, A): product of Bernoulli(rho)
                pc = info.joint_c[A] / info.pA[A]
                want = np.array([
                    math.prod(dm.rho if (c >> i) & 1 else 1 - dm.rho for i in range(sp.L))
                    for c in range(1 << sp.L)])
                R.close(f"c | x,A iid Bernoulli(rho) x={x} A={A}", pc, want)
        if dm.mode != "single_pass":
            R.close(f"I(A;c|x) = 0 x={x}", info.I_A_c, 0.0)
    return R


def check_draft_entropy(sc) -> Report:
    """Eq. 5 closed form equals the enumerated H(d | x, A); uniform-control formula."""
    R = Report()
    sp, dm = sc.space, sc.dm
    for x in sp.xs:
        info = sc.info[x]
        for A in range(1 << sp.L):
            if dm.p_A[A] == 0:
                continue
            R.close(f"H(d|x,A) x={x} A={A}", dm.closed_form_entropy(x, A), info.H_d_given_A(A))
            if dm.mode == "uniform":
                want = sp.L * (E.binary_entropy(dm.rho) + dm.rho * math.log(sp.V - 1))
                R.close(f"uniform credit x={x} A={A}", info.H_d_given_A(A), want)
            if dm.rho == 0.0:
                R.close(f"credit vanishes at rho=0 x={x} A={A}", dm.closed_form_entropy(x, A), 0.0)
        R.close(f"I(A;d|x) = H(d|x) - H(d|x,A) x={x}", info.I_A_d, info.H_d - info.H_d_given_A_avg)
    return R


def check_conditional_nelbo(sc) -> Report:
    """Eq. 10 equals the NELBO definition and upper-bounds the exact NLL for every fixed u."""
    R = Report()
    sp = sc.space
    for name in sc.model_names:
        b = sc.bounds(name)
        for x in sp.xs:
            for d in sp.xs:
                if math.isinf(b.L_formula[x][d]) or math.isinf(b.L_brute[x][d]):
                    # A head with an exact zero (e.g. the optimal copy review at rho = 0)
                    # makes the bound +inf for a u outside the support of r_phi.  Both
                    # computations must then agree that it is +inf, and r_phi(u|x) must be 0.
                    R.true(f"{name}: both +inf x={x} d={d}",
                           b.L_formula[x][d] == math.inf and b.L_brute[x][d] == math.inf)
                    R.true(f"{name}: +inf only off-support x={x} d={d}",
                           all(b.r[x][A][d] == 0.0 for A in b.A_support))
                    continue
                R.close(f"{name}: Eq.10 == brute-force NELBO x={x} d={d}", b.L_formula[x][d], b.L_brute[x][d])
                # holds for *any* fixed u, including draft vectors outside the support of r_phi
                R.leq(f"{name}: NLL <= L(x,u) x={x} d={d}", b.nll[x], b.L_formula[x][d])
            R.leq(f"{name}: NLL <= E_u L x={x}", b.nll[x], b.EuL[x])
    return R


def check_corrected_bound(sc) -> Report:
    """Eq. 12-13: mixture NELBO = E_d L - H_phi(x,A); B = E_u[L - H_phi] >= exact NLL."""
    R = Report()
    sp, dm = sc.space, sc.dm
    for name in sc.model_names:
        b = sc.bounds(name)
        for x in sp.xs:
            for A in b.A_support:
                R.close(f"{name}: NELBO[q(.|x,A)] == E_d L - H_phi x={x} A={A}",
                        b.nelbo_A[x][A], b.EdL[x][A] - b.H_cf[x][A])
                R.leq(f"{name}: NLL <= NELBO[q(.|x,A)] x={x} A={A}", b.nll[x], b.nelbo_A[x][A])
            R.close(f"{name}: B == E_A NELBO[q(.|x,A)] x={x}", b.B[x],
                    sum(dm.p_A[A] * b.nelbo_A[x][A] for A in b.A_support))
            R.leq(f"{name}: NLL <= B x={x}", b.nll[x], b.B[x])
            R.leq(f"{name}: B <= E_u L x={x}", b.B[x], b.EuL[x])
    return R


def check_gap_identities(sc) -> Report:
    """Eq. 14: E_u L - B_marg = H(d|x) and B - B_marg = I(A;d|x) >= 0; B_marg >= NLL."""
    R = Report()
    sp, dm = sc.space, sc.dm
    for name in sc.model_names:
        b = sc.bounds(name)
        for x in sp.xs:
            info = sc.info[x]
            R.close(f"{name}: E_u L - B_marg == H(d|x) x={x}", b.EuL[x] - b.B_marg[x], info.H_d)
            R.close(f"{name}: B - B_marg == I(A;d|x) x={x}", b.B[x] - b.B_marg[x], info.I_A_d)
            R.leq(f"{name}: I(A;d|x) >= 0 x={x}", 0.0, info.I_A_d)
            R.leq(f"{name}: NLL <= B_marg x={x}", b.nll[x], b.B_marg[x])
            R.leq(f"{name}: B_marg <= B x={x}", b.B_marg[x], b.B[x])
    if dm.mode != "single_pass":
        for x in sp.xs:
            info = sc.info[x]
            R.close(f"I(A;d|x) == I(A;d|c,x) x={x}", info.I_A_d, info.I_A_d_given_c)
    # Guard against a vacuous test: with a random partition and a contextual
    # teacher at L = 2 the gap must be visibly non-zero.
    if sc.L >= 2 and sc.random_partition and dm.rho > 0 and dm.mode != "uniform":
        R.true("gap I(A;d|x) is non-trivial for some x",
               max(sc.info[x].I_A_d for x in sp.xs) > NONTRIVIAL)
    return R


def check_zero_gap(sc) -> Report:
    """Uniform drafts or a fixed partition: I(A;d|x) = 0 and B = B_marg exactly."""
    R = Report()
    sp = sc.space
    for x in sp.xs:
        R.close(f"I(A;d|x) = 0 x={x}", sc.info[x].I_A_d, 0.0)
        for name in sc.model_names:
            b = sc.bounds(name)
            R.close(f"{name}: B == B_marg x={x}", b.B[x], b.B_marg[x])
    if sc.mode == "uniform":
        for x in sp.xs:
            for i in range(sp.L):
                ref = sc.dm.pi_tilde(i, x, 0)
                for A in range(1 << sp.L):
                    R.close(f"pi-tilde independent of A x={x} i={i} A={A}", sc.dm.pi_tilde(i, x, A), ref)
    return R


def check_single_pass_gap(sc) -> Report:
    """Single-pass: I(A;c|x) = L[h(rho'/2) - h(rho')/2] and it lower-bounds the gap B - B_marg."""
    R = Report()
    sp, dm = sc.space, sc.dm
    want = sp.L * (E.binary_entropy(dm.rho / 2) - 0.5 * E.binary_entropy(dm.rho))
    for x in sp.xs:
        info = sc.info[x]
        R.close(f"I(A;c|x) closed form x={x}", info.I_A_c, want)
        R.leq(f"I(A;c|x) <= I(A;d|x) x={x}", info.I_A_c, info.I_A_d)
        R.close(f"chain rule I(A;d|x) = I(A;c|x) + I(A;d|c,x) x={x}", info.I_A_d,
                info.I_A_c + info.I_A_d_given_c)
        for name in sc.model_names:
            b = sc.bounds(name)
            R.leq(f"{name}: I(A;c|x) <= B - B_marg x={x}", want, b.B[x] - b.B_marg[x])
        if dm.rho > 0:
            R.true(f"single-pass gap is strictly positive x={x}", info.I_A_c > NONTRIVIAL)
    return R


def check_rho0(sc) -> Report:
    """rho = 0: credit vanishes, the three bounds coincide, and the model reduces to
    an absorbing-mask (MDLM-like) model with mask schedule m_k."""
    R = Report()
    sp, sched, dm = sc.space, sc.sched, sc.dm
    for x in sp.xs:
        R.close(f"H(d|x) = 0 x={x}", sc.info[x].H_d, 0.0)
        for name in sc.model_names:
            b = sc.bounds(name)
            R.close(f"{name}: E_u L == B x={x}", b.EuL[x], b.B[x])
            R.close(f"{name}: B == B_marg x={x}", b.B[x], b.B_marg[x])
    # --- base model with mask schedule mbar_k = m_k -------------------------
    md = E.MaskedDiffusion(sp.V, sp.L, sched.m)
    for k in range(1, sched.N + 1):
        if sched.m[k] > 0:
            R.close(f"r_MD[{k}] == MDLM reveal prob (m_k - m_(k-1))/m_k", sched.r_MD(k), md.s(k))
    rng = np.random.default_rng(777)
    xt_random = rng.dirichlet(np.ones(sp.V), size=(sched.N + 1, md.n, sp.L))
    xt_opt = md.optimal_xtheta(sc.p_data)
    for label, xt in (("arbitrary", xt_random), ("optimal", xt_opt)):
        tied = E.tied_model_from_mdlm(sp, md, xt)
        P = {k: E.reverse_matrix(sp, sched, tied, k) for k in range(1, sched.N + 1)}
        p0 = E.sampler_distributions(sp, sched, P)[0]
        p0_md = md.sample_dist(xt)
        for x in sp.xs:
            px, px_md = p0[sp.clean(x)], p0_md[md.index[x]]
            R.close(f"{label}: p_theta(x) == MDLM p(x) x={x}", px, px_md)
            L_ds = E.cond_nelbo_formula(sp, sched, tied, x, x)  # d = x a.s. at rho = 0
            L_bf = E.nelbo_bruteforce(sp, sched, P, sc.paths[x][x])
            L_md = md.nelbo(xt, x)
            R.close(f"{label}: draft-state NELBO == MDLM NELBO x={x}", L_ds, L_md)
            R.close(f"{label}: brute-force NELBO == MDLM NELBO x={x}", L_bf, L_md)
            R.leq(f"{label}: MDLM NLL <= MDLM NELBO x={x}", -math.log(px_md), L_md)
    # --- the optimal draft-state heads at rho = 0 are the MDLM ones ----------
    opt, _, reach_g, reach_h = sc._optimal
    for k in range(1, sched.N + 1):
        for zi, z in enumerate(sp.states):
            ci = md.index[E.collapse_state(sp, z)]
            for i in range(sp.L):
                if reach_g[k, zi, i]:
                    R.close(f"g* == MDLM optimum (status-blind) k={k} z={z} i={i}",
                            opt.g[k, zi, i], xt_opt[k, ci, i])
                if reach_h[k, zi, i]:
                    copy = np.zeros(sp.V)
                    copy[sp.value(z[i])] = 1.0
                    R.close(f"h* == copy k={k} z={z} i={i}", opt.h[k, zi, i], copy)
    b = sc.bounds("optimal")
    for x in sp.xs:
        R.close(f"optimal draft-state B == optimal MDLM NELBO x={x}", b.B[x], md.nelbo(xt_opt, x))
        R.close(f"optimal draft-state NLL == optimal MDLM NLL x={x}", b.nll[x],
                -math.log(md.sample_dist(xt_opt)[md.index[x]]))
    return R


def _expected_loss(sc, model) -> float:
    """E_x E_u L(theta; x, u) of Eq. 11."""
    sp, dm = sc.space, sc.dm
    tot = 0.0
    for x, px in sc.p_data.items():
        for A in range(1 << sp.L):
            if dm.p_A[A] == 0:
                continue
            for d in sp.xs:
                w = px * dm.p_A[A] * dm.r_d(d, x, A)
                if w > 0:
                    tot += w * E.cond_nelbo_formula(sp, sc.sched, model, x, d)
    return tot


def check_optimal_heads(sc) -> Report:
    """Section 4.4 / App. A item 5: closed form of g*, and optimality of (g*, h*) for Eq. 11."""
    R = Report()
    sp, sched, dm = sc.space, sc.sched, sc.dm
    opt, g_formula, reach_g, reach_h = sc._optimal
    R.true("some reachable proposal entries", reach_g.any())
    R.true("some reachable review entries", reach_h.any())
    if g_formula is not None:
        R.close("g* == (1-rho) q(x_i|z_k) + rho E[pi-tilde|z_k]", opt.g[reach_g], g_formula[reach_g])
    else:
        R.note("single-pass: outline's g* formula not applicable (pi-tilde undefined off A); only optimality checked")
    loss_opt = _expected_loss(sc, opt)
    loss_arb = _expected_loss(sc, sc.arbitrary)
    R.leq("loss(optimal) <= loss(arbitrary)", loss_opt, loss_arb)
    R.close("Eq. 11 == E_x E_u L", loss_opt, sc.bounds("optimal").avg(sc.bounds("optimal").EuL))
    # Any perturbation of the heads on reachable entries must not decrease Eq. 11.
    rng = np.random.default_rng(4242)
    for t in range(3):
        other = E.ReverseModel.random(sp, sched.N, rng)
        for lam in (1e-3, 0.1):
            mixed = E.ReverseModel((1 - lam) * opt.g + lam * other.g, (1 - lam) * opt.h + lam * other.h)
            R.leq(f"loss(optimal) <= loss(perturbed) trial={t} lam={lam}", loss_opt, _expected_loss(sc, mixed))
    # Bound averaged over data cannot beat the data entropy.
    b = sc.bounds("optimal")
    R.leq("H(p_data) <= E_x NLL(optimal)", E.entropy(list(sc.p_data.values())), b.avg(b.nll))
    return R


def check_L1_tightness(sc) -> Report:
    """Extra (not claimed in the outline): at L = 1 the marginal forward chain is Markov,
    so with optimal heads p_theta = p_data and B_marg is tight; the uncorrected
    average over-estimates the NLL by exactly H(d|x)."""
    R = Report()
    sp = sc.space
    b = sc.bounds("optimal")
    for x in sp.xs:
        nll_data = -math.log(sc.p_data[x])
        R.close(f"p_theta*(x) == p_data(x) x={x}", b.nll[x], nll_data)
        R.close(f"B_marg == NLL x={x}", b.B_marg[x], b.nll[x])
        R.close(f"E_u L - NLL == H(d|x) x={x}", b.EuL[x] - b.nll[x], sc.info[x].H_d)
        R.close(f"B - NLL == I(A;d|x) x={x}", b.B[x] - b.nll[x], sc.info[x].I_A_d)
    return R


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #


@dataclass
class Check:
    id: str
    ref: str  # where in the outline
    fn: object
    applies: object = lambda sc: True


CHECKS = [
    Check("forward_normalization", "Eq. 6", check_forward_normalization),
    Check("stage_marginals", "Eq. 7", check_stage_marginals),
    Check("all_mask_endpoint", "Sec. 4.2 (schedule), App. A.1", check_all_mask_endpoint),
    Check("reverse_probabilities", "Eq. 8, App. A.2", check_reverse_probabilities),
    Check("reverse_normalization", "Eq. 9", check_reverse_normalization),
    Check("sampler_all_final", "Sec. 4.4, App. A.2", check_sampler),
    Check("draft_kernel", "Eq. 3, Eq. 4", check_draft_kernel),
    Check("draft_entropy", "Eq. 5", check_draft_entropy),
    Check("nelbo_geq_nll", "Eq. 2, Eq. 10, Eq. 11", check_conditional_nelbo),
    Check("corrected_bound_B", "Eq. 12, Eq. 13", check_corrected_bound),
    Check("gap_identities", "Eq. 14", check_gap_identities),
    Check("zero_gap", "Eq. 14 bullets (uniform / fixed partition)", check_zero_gap,
          lambda sc: sc.mode == "uniform" or not sc.random_partition),
    Check("single_pass_gap", "text after Eq. 14 (single-pass)", check_single_pass_gap,
          lambda sc: sc.mode == "single_pass" and sc.random_partition),
    Check("rho0_base_model", "text after Eq. 14 (rho = 0), App. A.7", check_rho0,
          lambda sc: sc.rho == 0.0),
    Check("optimal_heads", "Sec. 4.4 last paragraph, App. A.5", check_optimal_heads),
    Check("L1_tightness", "extra, not in outline", check_L1_tightness, lambda sc: sc.L == 1),
]


def applicable(scenarios=None):
    scenarios = build_scenarios() if scenarios is None else scenarios
    return [(sc, ch) for sc in scenarios for ch in CHECKS if ch.applies(sc)]
