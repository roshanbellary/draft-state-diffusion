"""Exact-enumeration primitives for draft-state diffusion (milestone M1 / hypothesis H5).

Everything here is exact tabular arithmetic in float64: no sampling, no Monte Carlo.
Equation numbers refer to ``brainstorming/sources/outline.tex``.

Conventions
-----------
* Vocabulary values are ``0..V-1``.  Per-position states are integers
  ``(v, F) -> v``, ``(v, D) -> V + v``, ``M -> 2V``, so ``|S| = 2V + 1`` (Eq. 1).
* A sequence state is a tuple of per-position states; its flat index is the
  position in ``itertools.product(range(S), repeat=L)`` (C order, so ``np.kron``
  of per-position matrices matches).
* A partition ``A`` is a bitmask: bit ``i`` set means position ``i`` is in ``A``.
* Schedules, reverse probabilities and heads are indexed by step ``k = 1..N``;
  index 0 of those arrays is unused.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def entropy(p) -> float:
    """Shannon entropy in nats of a probability vector/array (0 log 0 = 0)."""
    p = np.asarray(p, dtype=np.float64).ravel()
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum())


def binary_entropy(r: float) -> float:
    """h(rho) of Eq. 5."""
    return entropy([r, 1.0 - r])


def popcount(a: int) -> int:
    return bin(a).count("1")


# --------------------------------------------------------------------------- #
# state space (Eq. 1)
# --------------------------------------------------------------------------- #


class Space:
    def __init__(self, V: int, L: int):
        self.V, self.L = V, L
        self.S = 2 * V + 1
        self.M = 2 * V
        self.states = list(itertools.product(range(self.S), repeat=L))
        self.index = {s: i for i, s in enumerate(self.states)}
        self.n = len(self.states)
        self.xs = list(itertools.product(range(V), repeat=L))
        self.all_mask = self.index[(self.M,) * L]

    def F(self, v: int) -> int:
        return v

    def D(self, v: int) -> int:
        return self.V + v

    def stage(self, s: int) -> str:
        return "F" if s < self.V else ("D" if s < 2 * self.V else "M")

    def value(self, s: int):
        return None if s == self.M else s % self.V

    def clean(self, x) -> int:
        """Flat index of z_0 = ((x_1,F),...,(x_L,F))."""
        return self.index[tuple(self.F(v) for v in x)]

    def compose(self, stages, x, d) -> tuple:
        """State with the given per-position stages, values x (final) / d (draft)."""
        return tuple(
            self.F(x[i]) if st == "F" else (self.D(d[i]) if st == "D" else self.M)
            for i, st in enumerate(stages)
        )


# --------------------------------------------------------------------------- #
# schedule, stage marginals (Eq. 7) and reverse stage probabilities (Eq. 8)
# --------------------------------------------------------------------------- #


class Schedule:
    """Forward transition probabilities a_k, b_k for k = 1..N (Eq. 6)."""

    def __init__(self, a, b):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        assert a.shape == b.shape and a.ndim == 1
        self.N = len(a) - 1
        self.a, self.b = a, b
        # Eq. 7 recursions, verbatim.
        alpha = np.zeros(self.N + 1)
        beta = np.zeros(self.N + 1)
        m = np.zeros(self.N + 1)
        alpha[0], beta[0], m[0] = 1.0, 0.0, 0.0
        for k in range(1, self.N + 1):
            alpha[k] = (1 - a[k]) * alpha[k - 1]
            beta[k] = (1 - b[k]) * beta[k - 1] + a[k] * alpha[k - 1]
            m[k] = m[k - 1] + b[k] * beta[k - 1]
        self.alpha, self.beta, self.m = alpha, beta, m

    @classmethod
    def default(cls, N: int) -> "Schedule":
        """Outline Section 4.2: interior a_k = b_k = 2/N, then a_{N-1} = 1, b_N = 1.

        INTERPRETATION: a_N is not specified by the outline (it is irrelevant
        because alpha_{N-1} = 0); we set a_N = 1.  b_{N-1} is taken to be an
        "interior" value 2/N.
        """
        assert N >= 2
        a = np.full(N + 1, 2.0 / N)
        b = np.full(N + 1, 2.0 / N)
        a[0] = b[0] = np.nan
        a[N - 1] = 1.0
        a[N] = 1.0
        b[N] = 1.0
        return cls(a, b)

    @classmethod
    def random(cls, N: int, rng, lo=0.15, hi=0.9) -> "Schedule":
        """Arbitrary interior schedule with the same boundary constraints."""
        assert N >= 2
        a = rng.uniform(lo, hi, N + 1)
        b = rng.uniform(lo, hi, N + 1)
        a[0] = b[0] = np.nan
        a[N - 1] = 1.0
        b[N] = 1.0
        return cls(a, b)

    def stage_prob(self, k: int) -> dict:
        return {"F": self.alpha[k], "D": self.beta[k], "M": self.m[k]}

    def r_MD(self, k: int, fill: float = 0.0) -> float:
        """Eq. 8.  ``fill`` is used where the denominator m_k is zero.

        INTERPRETATION: the outline only says the ratio "is only evaluated on a
        state with positive denominator"; any fill value must give identical
        results, which the checks verify with fill in {0, 1}.
        """
        den = self.m[k]
        return fill if den == 0.0 else self.b[k] * self.beta[k - 1] / den

    def r_DF(self, k: int, fill: float = 0.0) -> float:
        den = self.beta[k]
        return fill if den == 0.0 else self.a[k] * self.alpha[k - 1] / den


# --------------------------------------------------------------------------- #
# frozen "teacher" and draft kernels (Eq. 3, 4, 5)
# --------------------------------------------------------------------------- #


class TabularTeacher:
    """Arbitrary frozen teacher pi_{phi,i}(. | visible context).

    The prediction for position i is a function of the *visible* values only
    (positions not masked in the pass), so it never observes x_i.
    """

    def __init__(self, V: int, L: int, rng, concentration: float = 0.6):
        self.V, self.L = V, L
        self.table = {}
        for i in range(L):
            options = [[None] if j == i else [None] + list(range(V)) for j in range(L)]
            for ctx in itertools.product(*options):
                self.table[(i, ctx)] = rng.dirichlet(np.full(V, concentration))

    def __call__(self, i: int, x, masked: int) -> np.ndarray:
        assert (masked >> i) & 1, "teacher must not observe x_i"
        ctx = tuple(None if (masked >> j) & 1 else x[j] for j in range(self.L))
        return self.table[(i, ctx)]


class ExactConditionalTeacher:
    """Idealised teacher: the true data conditional p(x_i | visible values)."""

    def __init__(self, V: int, L: int, p_data: dict):
        self.V, self.L, self.p_data = V, L, p_data

    def __call__(self, i: int, x, masked: int) -> np.ndarray:
        assert (masked >> i) & 1, "teacher must not observe x_i"
        out = np.zeros(self.V)
        for y, py in self.p_data.items():
            if all((masked >> j) & 1 or y[j] == x[j] for j in range(self.L)):
                out[y[i]] += py
        return out / out.sum()


class DraftModel:
    """Draft kernel K_{phi,i}(v | x, A) and auxiliary law r_phi(u | x).

    mode
      'complementary' : two passes (A masked, complement masked); every position
                        is corrupted with probability rho (Eq. 3).
      'single_pass'   : predictions only for i in A; only those positions are
                        corrupted, with probability rho; d_i = x_i elsewhere.
      'uniform'       : pi-tilde uniform on V \\ {x_i} (uniform-draft control).
    p_A
      probability vector over the 2^L bitmasks.  Default: uniform, i.e. each
      position joins A independently w.p. 1/2 (the 2^{-L} of Eq. 4).  A point
      mass gives the "fixed deterministic partition" case.
    """

    def __init__(self, V, L, rho, mode="complementary", teacher=None, eps=1e-3, p_A=None):
        assert mode in ("complementary", "single_pass", "uniform")
        assert mode == "uniform" or teacher is not None
        self.V, self.L, self.rho, self.mode = V, L, rho, mode
        self.teacher, self.eps = teacher, eps
        self.full = (1 << L) - 1
        if p_A is None:
            p_A = np.full(1 << L, 2.0 ** (-L))
        self.p_A = np.asarray(p_A, dtype=np.float64)
        assert self.p_A.shape == (1 << L,)

    def eligible(self, i: int, A: int) -> bool:
        return self.mode != "single_pass" or bool((A >> i) & 1)

    def masked_set(self, i: int, A: int) -> int:
        """Mask set of the teacher pass in which position i is masked."""
        return A if (A >> i) & 1 else self.full ^ A

    def pi_tilde_denominator(self, i, x, A) -> float:
        pi = self.teacher(i, x, self.masked_set(i, A))
        return float(sum(pi[w] + self.eps for w in range(self.V) if w != x[i]))

    def pi_tilde(self, i, x, A):
        """pi-tilde of Eq. 3 (None for an ineligible single-pass position)."""
        if not self.eligible(i, A):
            return None
        out = np.zeros(self.V)
        if self.mode == "uniform":
            out[:] = 1.0 / (self.V - 1)
            out[x[i]] = 0.0
            return out
        pi = self.teacher(i, x, self.masked_set(i, A))
        for v in range(self.V):
            if v != x[i]:
                out[v] = pi[v] + self.eps
        return out / out.sum()

    def K(self, i, x, A) -> np.ndarray:
        """Eq. 3."""
        point = np.zeros(self.V)
        point[x[i]] = 1.0
        pt = self.pi_tilde(i, x, A)
        if pt is None:
            return point
        return (1.0 - self.rho) * point + self.rho * pt

    def r_d(self, d, x, A) -> float:
        """r_phi(d | x, A) = prod_i K_i(d_i | x, A)  (Eq. 4 without the A factor)."""
        p = 1.0
        for i in range(self.L):
            p *= self.K(i, x, A)[d[i]]
        return float(p)

    def closed_form_entropy(self, x, A) -> float:
        """H_phi(x, A) of Eq. 5.

        INTERPRETATION: for 'single_pass' the outline gives no formula; we sum
        the Eq. 5 summand over the eligible positions i in A only.
        """
        tot = 0.0
        for i in range(self.L):
            pt = self.pi_tilde(i, x, A)
            if pt is None:
                continue
            tot += binary_entropy(self.rho) + self.rho * entropy(pt)
        return tot


class DraftInfo:
    """Exact information quantities of (A, d) given x, by enumeration."""

    def __init__(self, space: Space, dm: DraftModel, x):
        self.x = x
        nA = 1 << space.L
        self.joint = np.zeros((nA, len(space.xs)))  # p(A, d | x)
        for A in range(nA):
            for j, d in enumerate(space.xs):
                self.joint[A, j] = dm.p_A[A] * dm.r_d(d, x, A)
        self.pA = self.joint.sum(1)
        self.pd = self.joint.sum(0)
        # c = corruption-indicator vector, encoded as an integer
        self.c_of_d = np.array(
            [sum((d[i] != x[i]) << i for i in range(space.L)) for d in space.xs]
        )
        self.joint_c = np.zeros((nA, nA))
        for j, c in enumerate(self.c_of_d):
            self.joint_c[:, c] += self.joint[:, j]

    def H_d_given_A(self, A: int) -> float:
        return entropy(self.joint[A] / self.pA[A])

    @property
    def H_d(self) -> float:
        return entropy(self.pd)

    @property
    def H_d_given_A_avg(self) -> float:
        return sum(self.pA[A] * self.H_d_given_A(A) for A in range(len(self.pA)) if self.pA[A] > 0)

    @staticmethod
    def _mi(joint) -> float:
        """Mutual information of a 2-D joint table, as a KL divergence."""
        pa = joint.sum(1, keepdims=True)
        pb = joint.sum(0, keepdims=True)
        prod = pa * pb
        nz = joint > 0
        return float((joint[nz] * np.log(joint[nz] / prod[nz])).sum())

    @property
    def I_A_d(self) -> float:
        return self._mi(self.joint)

    @property
    def I_A_c(self) -> float:
        return self._mi(self.joint_c)

    @property
    def I_A_d_given_c(self) -> float:
        tot = 0.0
        for c in range(self.joint_c.shape[1]):
            sub = self.joint[:, self.c_of_d == c]
            pc = sub.sum()
            if pc > 0:
                tot += pc * self._mi(sub / pc)
        return tot


# --------------------------------------------------------------------------- #
# forward process (Eq. 6)
# --------------------------------------------------------------------------- #


def fwd_options(space: Space, sched: Schedule, k: int, s: int, xi: int, di: int):
    """One-position forward transition out of state s at step k, given (x_i, d_i).

    INTERPRETATION: Eq. 6 only defines transitions out of (x_i, F) and (d_i, D);
    all other (unreachable) states are left fixed so the kernel is a full
    stochastic matrix.
    """
    if s == space.F(xi):
        return [(space.D(di), sched.a[k]), (s, 1.0 - sched.a[k])]
    if s == space.D(di):
        return [(space.M, sched.b[k]), (s, 1.0 - sched.b[k])]
    return [(s, 1.0)]


def fwd_position_matrix(space, sched, k, xi, di) -> np.ndarray:
    T = np.zeros((space.S, space.S))
    for s in range(space.S):
        for s2, p in fwd_options(space, sched, k, s, xi, di):
            T[s, s2] += p
    return T


def fwd_matrix(space, sched, k, x, d) -> np.ndarray:
    """q(z_k | z_{k-1}, x, u): rows z_{k-1}, columns z_k."""
    T = np.ones((1, 1))
    for i in range(space.L):
        T = np.kron(T, fwd_position_matrix(space, sched, k, x[i], d[i]))
    return T


def marginal_states(space, sched, k, x, d):
    """Support of q(z_k | x, u) according to Eq. 7: yields (state tuple, prob)."""
    sp = sched.stage_prob(k)
    for stages in itertools.product("FDM", repeat=space.L):
        p = 1.0
        for st in stages:
            p *= sp[st]
        if p > 0.0:
            yield space.compose(stages, x, d), p


def enumerate_paths(space, sched, x, d) -> dict:
    """All forward trajectories (z_0, ..., z_N) with q(z_{1:N} | x, u) > 0.

    Built by expanding the one-step transitions of Eq. 6 directly; it does not
    use the marginals of Eq. 7 or the endpoint property.
    """
    frontier = {(tuple(space.F(v) for v in x),): 1.0}
    for k in range(1, sched.N + 1):
        new = {}
        for path, p in frontier.items():
            z = path[-1]
            opts = [fwd_options(space, sched, k, z[i], x[i], d[i]) for i in range(space.L)]
            for combo in itertools.product(*opts):
                q = p
                for _, pi in combo:
                    q *= pi
                if q > 0.0:
                    key = path + (tuple(s for s, _ in combo),)
                    new[key] = new.get(key, 0.0) + q
        frontier = new
    return {tuple(space.index[z] for z in path): p for path, p in frontier.items()}


# --------------------------------------------------------------------------- #
# reverse model (Eq. 9), exact likelihood, NELBOs (Eq. 10)
# --------------------------------------------------------------------------- #


class ReverseModel:
    """Tabular heads g[k, z, i, v] (proposal) and h[k, z, i, v] (review)."""

    def __init__(self, g: np.ndarray, h: np.ndarray, name: str = "model"):
        self.g, self.h, self.name = g, h, name

    @classmethod
    def random(cls, space: Space, N: int, rng, name="arbitrary") -> "ReverseModel":
        shape = (N + 1, space.n, space.L)
        g = rng.dirichlet(np.ones(space.V), size=shape)
        h = rng.dirichlet(np.ones(space.V), size=shape)
        return cls(g, h, name)


def reverse_position_probs(space, sched, model, k, zi, i, fill=0.0) -> np.ndarray:
    """p_theta(z_{k-1,i} = . | z_k) for one position (Eq. 9)."""
    s = space.states[zi][i]
    out = np.zeros(space.S)
    st = space.stage(s)
    if st == "M":
        r = sched.r_MD(k, fill)
        out[space.V : 2 * space.V] = r * model.g[k, zi, i]
        out[space.M] += 1.0 - r
    elif st == "D":
        r = sched.r_DF(k, fill)
        out[: space.V] = r * model.h[k, zi, i]
        out[s] += 1.0 - r
    else:
        out[s] = 1.0
    return out


def reverse_matrix(space, sched, model, k, fill=0.0) -> np.ndarray:
    """p_theta(z_{k-1} | z_k): rows z_k, columns z_{k-1}; factorised over positions."""
    P = np.zeros((space.n, space.n))
    for zi in range(space.n):
        row = np.ones(1)
        for i in range(space.L):
            row = np.multiply.outer(row, reverse_position_probs(space, sched, model, k, zi, i, fill)).ravel()
        P[zi] = row
    return P


def sampler_distributions(space, sched, P: dict) -> list:
    """Exact law of the reverse sampler: list dist[k] over z_k, k = N..0."""
    dist = [None] * (sched.N + 1)
    v = np.zeros(space.n)
    v[space.all_mask] = 1.0
    dist[sched.N] = v
    for k in range(sched.N, 0, -1):
        v = v @ P[k]
        dist[k - 1] = v
    return dist


def cond_nelbo_formula(space, sched, model, x, d) -> float:
    """L(theta; x, u) exactly as written in Eq. 10 (uses Eq. 7 marginals and Eq. 8)."""
    tot = 0.0
    for k in range(1, sched.N + 1):
        r_md, r_df = sched.r_MD(k), sched.r_DF(k)
        for z, qz in marginal_states(space, sched, k, x, d):
            zi = space.index[z]
            for i in range(space.L):
                st = space.stage(z[i])
                if st == "M" and r_md > 0:
                    tot += qz * r_md * -math.log(model.g[k, zi, i, d[i]]) if model.g[k, zi, i, d[i]] > 0 else math.inf
                elif st == "D" and r_df > 0:
                    tot += qz * r_df * -math.log(model.h[k, zi, i, x[i]]) if model.h[k, zi, i, x[i]] > 0 else math.inf
    return tot


def path_logp(space, sched, P: dict, path) -> float:
    """log p_theta(z_0, z_1, ..., z_N) with prior p(z_N) = 1[z_N = M^L]."""
    if path[-1] != space.all_mask:
        return -math.inf
    lp = 0.0
    for k in range(sched.N, 0, -1):
        p = P[k][path[k], path[k - 1]]
        if p <= 0.0:
            return -math.inf
        lp += math.log(p)
    return lp


def nelbo_bruteforce(space, sched, P: dict, qpaths: dict) -> float:
    """NELBO from the definition: E_q[ log q(z_{1:N}|.) - log p_theta(z_{0:N}) ]."""
    tot = 0.0
    for path, q in qpaths.items():
        if q <= 0.0:
            continue
        lp = path_logp(space, sched, P, path)
        if lp == -math.inf:
            return math.inf
        tot += q * (math.log(q) - lp)
    return tot


def mix_paths(components) -> dict:
    """Mixture of path distributions: components = iterable of (weight, dict)."""
    out = {}
    for w, paths in components:
        if w <= 0.0:
            continue
        for path, q in paths.items():
            out[path] = out.get(path, 0.0) + w * q
    return out


# --------------------------------------------------------------------------- #
# optimal heads (Section 4.4, Appendix A item 5)
# --------------------------------------------------------------------------- #


def optimal_heads(space, sched, dm: DraftModel, p_data: dict):
    """Exact minimisers of Eq. 11 over tabular heads, plus diagnostics.

    g*_i(v | z_k) = q(d_i = v | z_k)   on states with z_{k,i} = M
    h*_i(v | z_k) = q(x_i = v | z_k)   on states with z_{k,i} draft
    computed from the joint q(x, A, d, z_k).  Also returns the outline's
    closed form (1-rho) q(x_i = . | z_k) + rho E[pi-tilde_i | z_k] for g*
    (None for single-pass, where pi-tilde is undefined off A) and boolean
    masks of the (k, z, i) entries that are actually reachable.
    """
    N = sched.N
    shape = (N + 1, space.n, space.L, space.V)
    Wg, Wh, PX, PT = (np.zeros(shape) for _ in range(4))
    for x, px in p_data.items():
        for A in range(1 << space.L):
            pA = dm.p_A[A]
            if pA == 0.0:
                continue
            pts = [dm.pi_tilde(i, x, A) for i in range(space.L)]
            for d in space.xs:
                w = px * pA * dm.r_d(d, x, A)
                if w == 0.0:
                    continue
                for k in range(1, N + 1):
                    for z, qz in marginal_states(space, sched, k, x, d):
                        zi = space.index[z]
                        for i in range(space.L):
                            st = space.stage(z[i])
                            if st == "M":
                                Wg[k, zi, i, d[i]] += w * qz
                                PX[k, zi, i, x[i]] += w * qz
                                if pts[i] is not None:
                                    PT[k, zi, i] += w * qz * pts[i]
                            elif st == "D":
                                Wh[k, zi, i, x[i]] += w * qz
    reach_g = Wg.sum(-1) > 0
    reach_h = Wh.sum(-1) > 0
    uniform = np.full(space.V, 1.0 / space.V)

    def normalise(W, reach):
        out = np.empty_like(W)
        out[reach] = W[reach] / W[reach].sum(-1, keepdims=True)
        out[~reach] = uniform
        return out

    g = normalise(Wg, reach_g)
    h = normalise(Wh, reach_h)
    g_formula = None
    if dm.mode != "single_pass":
        tot = PX.sum(-1, keepdims=True)
        g_formula = np.empty_like(g)
        g_formula[reach_g] = ((1 - dm.rho) * PX[reach_g] + dm.rho * PT[reach_g]) / tot[reach_g]
        g_formula[~reach_g] = uniform
    return ReverseModel(g, h, "optimal"), g_formula, reach_g, reach_h


# --------------------------------------------------------------------------- #
# base absorbing-mask model (MDLM-like), for the rho = 0 comparison
# --------------------------------------------------------------------------- #


class MaskedDiffusion:
    """Discrete-time absorbing-state masked diffusion on (V u {M})^L.

    Forward marginal: each position is masked independently w.p. mbar[k].
    Reverse: a masked position is revealed w.p. s_k = (mbar_k - mbar_{k-1}) / mbar_k
    with value drawn from x_theta[k, z, i, .]; revealed tokens never change.
    """

    def __init__(self, V: int, L: int, mbar):
        self.V, self.L = V, L
        self.mbar = np.asarray(mbar, dtype=np.float64)
        self.N = len(self.mbar) - 1
        self.Mtok = V
        self.states = list(itertools.product(range(V + 1), repeat=L))
        self.index = {s: i for i, s in enumerate(self.states)}
        self.n = len(self.states)

    def s(self, k: int) -> float:
        return 0.0 if self.mbar[k] == 0.0 else (self.mbar[k] - self.mbar[k - 1]) / self.mbar[k]

    def reverse_matrix(self, xtheta, k) -> np.ndarray:
        P = np.zeros((self.n, self.n))
        for zi, z in enumerate(self.states):
            row = np.ones(1)
            for i in range(self.L):
                p = np.zeros(self.V + 1)
                if z[i] == self.Mtok:
                    p[: self.V] = self.s(k) * xtheta[k, zi, i]
                    p[self.Mtok] = 1.0 - self.s(k)
                else:
                    p[z[i]] = 1.0
                row = np.multiply.outer(row, p).ravel()
            P[zi] = row
        return P

    def sample_dist(self, xtheta) -> np.ndarray:
        v = np.zeros(self.n)
        v[self.index[(self.Mtok,) * self.L]] = 1.0
        for k in range(self.N, 0, -1):
            v = v @ self.reverse_matrix(xtheta, k)
        return v

    def nelbo(self, xtheta, x) -> float:
        tot = 0.0
        for k in range(1, self.N + 1):
            sk = self.s(k)
            if sk == 0.0:
                continue
            for mask in itertools.product([False, True], repeat=self.L):
                q = 1.0
                for mk in mask:
                    q *= self.mbar[k] if mk else 1.0 - self.mbar[k]
                if q == 0.0:
                    continue
                zi = self.index[tuple(self.Mtok if mk else x[i] for i, mk in enumerate(mask))]
                for i, mk in enumerate(mask):
                    if mk:
                        tot += q * sk * -math.log(xtheta[k, zi, i, x[i]])
        return tot

    def optimal_xtheta(self, p_data: dict) -> np.ndarray:
        """x*_i(v | z) = p_data(x_i = v | visible values of z); same for every k."""
        out = np.full((self.N + 1, self.n, self.L, self.V), 1.0 / self.V)
        for zi, z in enumerate(self.states):
            w = np.zeros((self.L, self.V))
            for y, py in p_data.items():
                if all(z[j] == self.Mtok or z[j] == y[j] for j in range(self.L)):
                    for i in range(self.L):
                        w[i, y[i]] += py
            if w.sum() > 0:
                out[:, zi] = w / w.sum(-1, keepdims=True)
        return out


def collapse_state(space: Space, z) -> tuple:
    """Forget the F/D status: (v,F),(v,D) -> v ; M -> V (the MDLM mask token)."""
    return tuple(space.V if s == space.M else space.value(s) for s in z)


def tied_model_from_mdlm(space: Space, md: MaskedDiffusion, xtheta) -> ReverseModel:
    """Status-blind proposal g = x_theta(collapse(z)) and copy review h."""
    N = md.N
    g = np.zeros((N + 1, space.n, space.L, space.V))
    h = np.full((N + 1, space.n, space.L, space.V), 1.0 / space.V)
    for zi, z in enumerate(space.states):
        ci = md.index[collapse_state(space, z)]
        g[:, zi] = xtheta[:, ci]
        for i in range(space.L):
            if space.stage(z[i]) == "D":
                h[:, zi, i] = 0.0
                h[:, zi, i, space.value(z[i])] = 1.0
    return ReverseModel(g, h, "mdlm-tied")
