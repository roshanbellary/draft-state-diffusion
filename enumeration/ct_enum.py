"""Exact enumeration of the continuous-time draft-state process.

This is the process implemented in ``dsd/dsd/draft_state.py`` and
``dsd/dsd/teacher_draft.py``; the finite-step process of the outline is in
``dsd_enum.py``. State space, draft kernels and information quantities are
reused from there.

Process
-------
Forward, per position, independently given (x, u): final -> draft at hazard
2/(1-t), draft -> mask at hazard 1/(1-t), so the stage marginals are

    alpha(t) = (1-t)^2    beta(t) = 2t(1-t)    m(t) = t^2.

Reverse (generative) model: masks become drafts at rate 2/t with a value from
the proposal head g_i(. | z), drafts become final at rate 1/t with a value
from the review head h_i(. | z). The heads do not depend on t (the network
has no time conditioning).

Jump chain
----------
With tau = -log t the reverse rates are the constants 2 (per mask) and 1 (per
draft), so the reverse process is a time-homogeneous Markov jump process and
everything about it follows from its embedded jump chain: in a state with
n_M masks and n_D drafts the next event is at a given mask with probability
2/(2 n_M + n_D) and at a given draft with probability 1/(2 n_M + n_D). Every
quantity below is an exact finite sum over that chain. No sampling.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

import dsd_enum as E

# --------------------------------------------------------------------------- #
# schedule identities
# --------------------------------------------------------------------------- #


def alpha(t):
    return (1 - t) ** 2


def beta(t):
    return 2 * t * (1 - t)


def mask_prob(t):
    return t ** 2


def stage_prob(st: str, t):
    return alpha(t) if st == "F" else (beta(t) if st == "D" else mask_prob(t))


def forward_hazards(t):
    """(F -> D, D -> M) hazards of the forward process at time t < 1."""
    return 2.0 / (1 - t), 1.0 / (1 - t)


def reverse_rates(t):
    """(M -> D, D -> F) rates of the exact reverse process, by Bayes from the
    forward hazards and the stage marginals."""
    l1, l2 = forward_hazards(t)
    return l2 * beta(t) / mask_prob(t), l1 * alpha(t) / beta(t)


# --------------------------------------------------------------------------- #
# reverse model: time-independent tabular heads
# --------------------------------------------------------------------------- #


class CTModel:
    """g[z, i, v]: proposal at masked position i of state z; h[z, i, v]: review
    at draft position i. Entries for other stages are never read."""

    def __init__(self, g: np.ndarray, h: np.ndarray, name: str = "model"):
        self.g, self.h, self.name = g, h, name

    @classmethod
    def random(cls, space: E.Space, rng, name="arbitrary") -> "CTModel":
        shape = (space.n, space.L)
        return cls(rng.dirichlet(np.ones(space.V), size=shape), rng.dirichlet(np.ones(space.V), size=shape), name)


def stages_of(space: E.Space, z) -> tuple:
    return tuple(space.stage(s) for s in z)


def events(space: E.Space, z):
    """[(position, probability, kind)] of the next reverse event from z."""
    st = stages_of(space, z)
    w = [2.0 if s == "M" else (1.0 if s == "D" else 0.0) for s in st]
    tot = sum(w)
    return [(i, w[i] / tot, st[i]) for i in range(space.L) if w[i] > 0]


def progress(space: E.Space, z) -> int:
    return sum({"M": 0, "D": 1, "F": 2}[space.stage(s)] for s in z)


def with_state(z, i, s) -> tuple:
    return z[:i] + (s,) + z[i + 1:]


# --------------------------------------------------------------------------- #
# exact likelihood of the generative model
# --------------------------------------------------------------------------- #


def sample_distribution(space: E.Space, model: CTModel) -> dict:
    """Exact law of the continuous-time sampler from all masks: {x: p_theta(x)},
    by dynamic programming over the jump chain."""
    mass = np.zeros(space.n)
    mass[space.all_mask] = 1.0
    order = sorted(range(space.n), key=lambda zi: progress(space, space.states[zi]))
    for zi in order:
        m = mass[zi]
        z = space.states[zi]
        if m == 0.0 or progress(space, z) == 2 * space.L:
            continue
        for i, p, kind in events(space, z):
            head = model.g[zi, i] if kind == "M" else model.h[zi, i]
            for v in range(space.V):
                nz = with_state(z, i, space.D(v) if kind == "M" else space.F(v))
                mass[space.index[nz]] += m * p * head[v]
        mass[zi] = 0.0
    return {x: float(mass[space.clean(x)]) for x in space.xs}


def event_orders(L: int):
    """All orders of the 2L events in which each position's proposal precedes
    its review: tuples of (position, kind)."""
    items = [(i, k) for i in range(L) for k in ("M", "D")]
    for perm in itertools.permutations(items):
        seen = set()
        ok = True
        for i, k in perm:
            if k == "D" and (i, "M") not in seen:
                ok = False
                break
            seen.add((i, k))
        if ok:
            yield perm


def order_probability(space: E.Space, order) -> float:
    st = ["M"] * space.L
    p = 1.0
    for i, kind in order:
        w = [2.0 if s == "M" else (1.0 if s == "D" else 0.0) for s in st]
        p *= w[i] / sum(w)
        st[i] = "D" if kind == "M" else "F"
    return p


def path_neglog_heads(space: E.Space, model: CTModel, order, x, d) -> float:
    """-sum of log head probabilities along the path (order, drafts d, finals x)."""
    z = (space.M,) * space.L
    tot = 0.0
    for i, kind in order:
        zi = space.index[z]
        if kind == "M":
            p = model.g[zi, i, d[i]]
            z = with_state(z, i, space.D(d[i]))
        else:
            p = model.h[zi, i, x[i]]
            z = with_state(z, i, space.F(x[i]))
        tot += -math.log(p) if p > 0 else math.inf
    return tot


def sample_distribution_bruteforce(space: E.Space, model: CTModel) -> dict:
    """p_theta(x) as the sum over every event order and every draft vector."""
    out = {x: 0.0 for x in space.xs}
    for order in event_orders(space.L):
        po = order_probability(space, order)
        for x in space.xs:
            for d in space.xs:
                out[x] += po * math.exp(-path_neglog_heads(space, model, order, x, d))
    return out


# --------------------------------------------------------------------------- #
# conditional NELBO L(theta; x, d)
# --------------------------------------------------------------------------- #


def _costs(space, model, x, d, sv):
    """Per-position cross-entropy at stage vector sv: (-log g(d_i) at masks,
    -log h(x_i) at drafts, 0 at finals)."""
    zi = space.index[space.compose(sv, x, d)]
    out = []
    for i, st in enumerate(sv):
        if st == "M":
            p = model.g[zi, i, d[i]]
        elif st == "D":
            p = model.h[zi, i, x[i]]
        else:
            out.append(0.0)
            continue
        out.append(-math.log(p) if p > 0 else math.inf)
    return out


def cond_nelbo_integral(space, model, x, d, nodes: int = 24) -> float:
    """The loss as the code computes it:

        int_0^1 E_{z_t} sum_i [1[M] (2/t) CE_g + 1[D] (1/t) CE_h] dt

    by Gauss-Legendre quadrature (the integrand is a polynomial in t of
    degree < 2L, so the rule is exact)."""
    xs, ws = np.polynomial.legendre.leggauss(nodes)
    ts, ws = 0.5 * (xs + 1), 0.5 * ws
    tot = 0.0
    for sv in itertools.product("FDM", repeat=space.L):
        c = _costs(space, model, x, d, sv)
        for i, st in enumerate(sv):
            if st == "F" or c[i] == 0.0:
                continue
            # 1[stage_i] * rate_i(t) is polynomial: t^2 * 2/t = 2t, 2t(1-t) * 1/t = 2(1-t)
            own = 2 * ts if st == "M" else 2 * (1 - ts)
            others = np.ones_like(ts)
            for j, sj in enumerate(sv):
                if j != i:
                    others = others * stage_prob(sj, ts)
            w = float((ws * own * others).sum())
            if w > 0:
                tot += w * c[i]
    return tot


def cond_nelbo_jump(space, model, x, d) -> float:
    """The same quantity from the jump chain of the posterior reverse process
    (stage dynamics as the model's, values fixed to d and x): the expected
    sum of cross-entropies over the 2L events."""
    visit = {("M",) * space.L: 1.0}
    tot = 0.0
    rank = {"M": 0, "D": 1, "F": 2}
    for sv in sorted(itertools.product("FDM", repeat=space.L), key=lambda s: sum(rank[a] for a in s)):
        m = visit.get(sv, 0.0)
        if m == 0.0 or all(a == "F" for a in sv):
            continue
        c = _costs(space, model, x, d, sv)
        w = [2.0 if a == "M" else (1.0 if a == "D" else 0.0) for a in sv]
        for i in range(space.L):
            if w[i] == 0:
                continue
            p = w[i] / sum(w)
            tot += m * p * c[i]
            nsv = sv[:i] + ("D" if sv[i] == "M" else "F",) + sv[i + 1:]
            visit[nsv] = visit.get(nsv, 0.0) + m * p
    return tot


def cond_nelbo_paths(space, model, x, d) -> float:
    """The NELBO from its definition, E_q[log q(path | x, d) - log p_theta(path)],
    enumerating event orders. The order probabilities are the same under q and
    p_theta (exact reverse rates), so only the head terms remain."""
    return sum(order_probability(space, o) * path_neglog_heads(space, model, o, x, d)
               for o in event_orders(space.L))


# --------------------------------------------------------------------------- #
# bounds
# --------------------------------------------------------------------------- #


class Bounds:
    """Per-x: exact NLL, E_u L, B (Eq. 13), B_marg and the entropies."""

    def __init__(self, space: E.Space, dm: E.DraftModel, model: CTModel, p_data: dict):
        self.space, self.dm, self.model, self.p_data = space, dm, model, p_data
        px = sample_distribution(space, model)
        self.p_theta = px
        self.nll, self.EL, self.B, self.B_marg = {}, {}, {}, {}
        self.H_d, self.H_d_A, self.I_A_d = {}, {}, {}
        nA = 1 << space.L
        for x in space.xs:
            self.nll[x] = -math.log(px[x]) if px[x] > 0 else math.inf
            Ld = {d: cond_nelbo_jump(space, model, x, d) for d in space.xs}
            info = E.DraftInfo(space, dm, x)
            el, b = 0.0, 0.0
            for A in range(nA):
                if dm.p_A[A] == 0:
                    continue
                e_l = 0.0
                for d in space.xs:
                    r = dm.r_d(d, x, A)
                    if r > 0:
                        e_l += r * Ld[d]
                el += dm.p_A[A] * e_l
                b += dm.p_A[A] * (e_l - dm.closed_form_entropy(x, A))
            self.EL[x], self.B[x] = el, b
            # fully marginal bound from its definition: paths are (d, order)
            qd = info.pd
            bm = 0.0
            for j, d in enumerate(space.xs):
                if qd[j] > 0:
                    bm += qd[j] * (math.log(qd[j]) + Ld[d])
            self.B_marg[x] = bm
            self.H_d[x], self.H_d_A[x], self.I_A_d[x] = info.H_d, info.H_d_given_A_avg, info.I_A_d

    def avg(self, per_x: dict) -> float:
        return float(sum(self.p_data[x] * per_x[x] for x in self.space.xs if self.p_data.get(x, 0) > 0))


def mixture_nelbo_bruteforce(space, dm, model, x, A) -> float:
    """NELBO of the mixture q(path | x, A) = r(d | x, A) q(order), from its
    definition by enumerating (d, order)."""
    tot = 0.0
    orders = [(o, order_probability(space, o)) for o in event_orders(space.L)]
    for d in space.xs:
        r = dm.r_d(d, x, A)
        if r == 0:
            continue
        for o, po in orders:
            tot += r * po * (math.log(r) + path_neglog_heads(space, model, o, x, d))
    return tot


# --------------------------------------------------------------------------- #
# optimal heads
# --------------------------------------------------------------------------- #


def optimal_heads(space: E.Space, dm: E.DraftModel, p_data: dict):
    """Minimisers of E_x E_u L over time-independent tabular heads:

        g*_i(v | z) = q(d_i = v | values visible in z)
        h*_i(v | z) = q(x_i = v | values visible in z)

    The stage pattern is independent of (x, u), so the posterior given z_t is
    the posterior given the visible values and does not depend on t. Also
    returns the outline's closed form for g* and reachability masks."""
    shape = (space.n, space.L, space.V)
    Wg, Wh, PX, PT = (np.zeros(shape) for _ in range(4))
    for x, px in p_data.items():
        for A in range(1 << space.L):
            pA = dm.p_A[A]
            if pA == 0:
                continue
            pts = [dm.pi_tilde(i, x, A) for i in range(space.L)]
            for d in space.xs:
                w = px * pA * dm.r_d(d, x, A)
                if w == 0:
                    continue
                for sv in itertools.product("FDM", repeat=space.L):
                    zi = space.index[space.compose(sv, x, d)]
                    for i, st in enumerate(sv):
                        if st == "M":
                            Wg[zi, i, d[i]] += w
                            PX[zi, i, x[i]] += w
                            if pts[i] is not None:
                                PT[zi, i] += w * pts[i]
                        elif st == "D":
                            Wh[zi, i, x[i]] += w
    reach_g, reach_h = Wg.sum(-1) > 0, Wh.sum(-1) > 0
    uniform = np.full(space.V, 1.0 / space.V)

    def normalise(W, reach):
        out = np.empty_like(W)
        out[reach] = W[reach] / W[reach].sum(-1, keepdims=True)
        out[~reach] = uniform
        return out

    g, h = normalise(Wg, reach_g), normalise(Wh, reach_h)
    g_formula = np.empty_like(g)
    tot = PX.sum(-1, keepdims=True)
    g_formula[reach_g] = ((1 - dm.rho) * PX[reach_g] + dm.rho * PT[reach_g]) / tot[reach_g]
    g_formula[~reach_g] = uniform
    return CTModel(g, h, "optimal"), g_formula, reach_g, reach_h


def expected_loss(space, dm, model, p_data) -> float:
    tot = 0.0
    for x, px in p_data.items():
        for A in range(1 << space.L):
            if dm.p_A[A] == 0:
                continue
            for d in space.xs:
                r = dm.r_d(d, x, A)
                if r > 0:
                    tot += px * dm.p_A[A] * r * cond_nelbo_jump(space, model, x, d)
    return tot


# --------------------------------------------------------------------------- #
# masked diffusion (the rho = 0 limit and the MDLM control)
# --------------------------------------------------------------------------- #


def any_order_nll(space: E.Space, denoiser, x) -> float:
    """Continuous-time masked-diffusion NELBO of x for a time-independent
    denoiser: the average over uniformly random reveal orders of the summed
    cross-entropies. ``denoiser(i, visible)`` returns p(x_i = . | visible),
    visible a tuple with None at masked positions. Independent of the mask
    schedule."""
    L = space.L
    tot = 0.0
    for perm in itertools.permutations(range(L)):
        vis = [None] * L
        for i in perm:
            tot += -math.log(denoiser(i, tuple(vis))[x[i]])
            vis[i] = x[i]
    return tot / math.factorial(L)


def status_blind_model(space: E.Space, denoiser) -> CTModel:
    """Draft-state model that ignores status: proposal = denoiser on the
    visible values (drafts read as if final), review = copy the draft."""
    g = np.zeros((space.n, space.L, space.V))
    h = np.zeros_like(g)
    for zi, z in enumerate(space.states):
        vis = tuple(space.value(s) for s in z)
        for i, s in enumerate(z):
            st = space.stage(s)
            if st == "M":
                g[zi, i] = denoiser(i, vis)
            elif st == "D":
                h[zi, i, space.value(s)] = 1.0
    return CTModel(g, h, "status-blind")
