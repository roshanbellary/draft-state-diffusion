"""Exact enumeration of the copy-draft process (branch ``copy-draft-noise``).

Per token, states F(v) (final), D(v) (draft showing v), M (mask); index
F(v) = v, D(v) = V + v, M = 2V. Forward process in continuous time t in [0, 1]:

    F(x) --2/(1-t)--> D(x)              copy: the draft starts as x itself
    D(v) --g/V------> D(v')  (v' != v)  re-noise to a uniform value (rate g in total, self included)
    D(v) --1/(1-t)--> M

Stage marginals are those of ``dsd/dsd/draft_state.py``: alpha = (1-t)^2,
beta = 2t(1-t), m = t^2. Solving d beta_c/dt = 2(1-t) - beta_c/(1-t) - g beta_c
for the still-clean draft mass gives

    beta_c(t) = 2 (1-t) (1 - e^{-g t}) / g,   c(t) = beta_c / beta = (1 - e^{-g t}) / (g t)

so q_t(D(v) | x) = beta_c 1[v = x] + (beta - beta_c) / V. g = 0 is a pure copy.

The bound is the continuous-time ELBO (KL between path measures) of a reverse
process whose rates are the true conditional reverse rates averaged over a
per-token denoiser p(x_i | z_t):

    -log p(x) <= int_0^1 E_{z_t ~ q(.|x)} sum_i sum_{y != z_i}
                  [ R^(z->y) - R~_x(z->y) + R~_x log(R~_x / R^) ] dt

(z_1 is all-mask with probability one and z_0 = x, so there are no end terms
and no credit). This module computes everything generically from generator
matrices (``*_generic``) and in the closed form used by the torch code
(``token_loss_closed``); ``copy_checks.py`` compares them and checks the bound
against the exact likelihood of the reverse chain.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.linalg import expm


# ---------------------------------------------------------------- schedule
def alpha(t):
    return (1 - t) ** 2


def beta(t):
    return 2 * t * (1 - t)


def mask_prob(t):
    return t ** 2


def clean_frac(t, g):
    """c(t) = P(draft still shows x | in D at t)."""
    if g == 0:
        return 1.0
    gt = g * t
    return 1.0 if gt < 1e-12 else -math.expm1(-gt) / gt


def beta_clean(t, g):
    return beta(t) * clean_frac(t, g)


def marginal(t, x, V, g):
    """q_t(state | x) over the 2V+1 token states (closed form)."""
    q = np.zeros(2 * V + 1)
    q[x] = alpha(t)
    bc, b = beta_clean(t, g), beta(t)
    q[V:2 * V] = (b - bc) / V
    q[V + x] += bc
    q[2 * V] = mask_prob(t)
    return q


def generator(t, V, g):
    """Forward rate matrix Q[i, j] (i -> j), rows sum to zero."""
    S = 2 * V + 1
    Q = np.zeros((S, S))
    for v in range(V):
        Q[v, V + v] = 2 / (1 - t)
        for w in range(V):
            if w != v:
                Q[V + v, V + w] = g / V
        Q[V + v, 2 * V] = 1 / (1 - t)
    Q[np.arange(S), np.arange(S)] = -Q.sum(1)
    return Q


def marginal_ode(t, x, V, g, steps=4000):
    """q_t(. | x) by integrating the forward chain (check of ``marginal``)."""
    q = np.zeros(2 * V + 1)
    q[x] = 1.0
    grid = np.linspace(0, t, steps + 1)
    for a, b in zip(grid[:-1], grid[1:]):
        q = q @ expm(generator(0.5 * (a + b), V, g) * (b - a))
    return q


# ---------------------------------------------------------- reverse rates
def true_reverse_rates(t, x, V, g):
    """R~_x[z, y] = q_t(y|x) Q_t[y, z] / q_t(z|x) (zero where q_t(z|x) = 0)."""
    q = marginal(t, x, V, g)
    Q = generator(t, V, g)
    R = np.zeros_like(Q)
    for z in range(2 * V + 1):
        if q[z] <= 0:
            continue
        for y in range(2 * V + 1):
            if y != z:
                R[z, y] = q[y] * Q[y, z] / q[z]
    return R


def model_reverse_rates(t, p, V, g):
    """R^[z, y] = sum_x p[z, x] R~_x[z, y]; ``p`` (S, V) is a denoiser per state."""
    S = 2 * V + 1
    Rs = [true_reverse_rates(t, x, V, g) for x in range(V)]
    R = np.zeros((S, S))
    for z in range(S):
        for x in range(V):
            R[z] += p[z, x] * Rs[x][z]
    return R


def token_loss_generic(t, z, x, p_z, V, g):
    """sum_y [R^ - R~ + R~ log(R~/R^)] for one token in state z with data x."""
    Rt = true_reverse_rates(t, x, V, g)[z]
    Rh = np.zeros(2 * V + 1)
    for xx in range(V):
        Rh += p_z[xx] * true_reverse_rates(t, xx, V, g)[z]
    out = 0.0
    for y in range(2 * V + 1):
        if y == z:
            continue
        out += Rh[y] - Rt[y]
        if Rt[y] > 0:
            out += Rt[y] * math.log(Rt[y] / Rh[y])
    return out


def token_loss_closed(t, z, x, p_z, V, g):
    """Closed form of ``token_loss_generic`` (the formulas in draft_state.py)."""
    if z < V:  # final: no reverse moves
        return 0.0
    c = clean_frac(t, g)
    if z == 2 * V:  # mask -> D(v) at total rate 2/t, value ~ c p + (1-c)/V
        u = (1 - c) / V
        w = c * p_z + u
        neg_ent = (c + u) * math.log(c + u) + ((V - 1) * u * math.log(u) if u > 0 else 0.0)
        cross = c * math.log(w[x]) + (u * np.log(w).sum() if u > 0 else 0.0)
        return 2 / t * (neg_ent - cross)
    v = z - V
    b, bc = beta(t), beta_clean(t, g)
    A, B = bc + (b - bc) / V, (b - bc) / V
    rho = 2 * (1 - t) / A
    pv = p_z[v]
    out = pv * rho - (rho * (1 + math.log(pv)) if v == x else 0.0)
    if g > 0:
        r, k, kinv = g / V, A / B, B / A
        K = (V - 1) * (1 - kinv) + (k - 1)
        s = pv * kinv + (1 - pv) + p_z * (k - 1)
        others = np.ones(V, bool)
        others[v] = False
        if v == x:
            out += r * ((1 - pv) * K + kinv * np.log(kinv / s[others]).sum())
        else:
            others[x] = False
            out += r * (-pv * K + k * math.log(k / s[x]) - np.log(s[others]).sum())
    return out


# ------------------------------------------------------- L-token sequences
class Seq:
    """All sequences of length L over V values and all noisy states."""

    def __init__(self, V, L):
        self.V, self.L, self.S = V, L, 2 * V + 1
        self.xs = list(itertools.product(range(V), repeat=L))
        self.zs = list(itertools.product(range(self.S), repeat=L))
        self.zidx = {z: i for i, z in enumerate(self.zs)}


def seq_marginal(sp: Seq, t, x, g):
    qs = [marginal(t, xi, sp.V, g) for xi in x]
    return np.array([math.prod(qs[i][z[i]] for i in range(sp.L)) for z in sp.zs])


def posterior_heads(sp: Seq, p_data, t, g):
    """Optimal factorized denoiser: p(x_i | z) under q_t, shape (n_z, L, V)."""
    joint = np.stack([p_data[j] * seq_marginal(sp, t, x, g) for j, x in enumerate(sp.xs)])  # (n_x, n_z)
    tot = joint.sum(0)
    heads = np.full((len(sp.zs), sp.L, sp.V), 1.0 / sp.V)
    for zi in range(len(sp.zs)):
        if tot[zi] <= 0:
            continue
        for i in range(sp.L):
            pm = np.zeros(sp.V)
            for j, x in enumerate(sp.xs):
                pm[x[i]] += joint[j, zi]
            heads[zi, i] = pm / tot[zi]
    return heads


def nelbo(sp: Seq, x, heads_fn, g, n_quad=200, closed=True):
    """int_0^1 E_{z_t | x} sum_i token loss dt by Gauss-Legendre on t."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    ts, ws = 0.5 * (nodes + 1), 0.5 * weights
    f = token_loss_closed if closed else token_loss_generic
    total = 0.0
    for t, w in zip(ts, ws):
        q = seq_marginal(sp, t, x, g)
        heads = heads_fn(t)
        acc = 0.0
        for zi, z in enumerate(sp.zs):
            if q[zi] < 1e-300:
                continue
            acc += q[zi] * sum(f(t, z[i], x[i], heads[zi, i], sp.V, g) for i in range(sp.L))
        total += w * acc
    return total


def model_likelihood(sp: Seq, heads_fn, g, n_steps=3000, t_min=1e-7):
    """p^(x): run the factorized reverse chain from all-mask at t=1 to t_min
    (geometric grid), then read off the final states (remaining drafts are
    finalized at their shown value; their mass is O(t_min))."""
    S, L, nz = sp.S, sp.L, len(sp.zs)
    p = np.zeros(nz)
    p[sp.zidx[(2 * sp.V,) * L]] = 1.0
    grid = np.concatenate([[1.0], np.geomspace(1.0 - 1e-9, t_min, n_steps)])
    grid[1] = min(grid[1], 1.0)
    for t_hi, t_lo in zip(grid[:-1], grid[1:]):
        tm = 0.5 * (t_hi + t_lo)
        heads = heads_fn(tm)
        Rx = np.stack([true_reverse_rates(tm, x, sp.V, g) for x in range(sp.V)])  # (V, S, S)
        G = np.zeros((nz, nz))
        for zi, z in enumerate(sp.zs):
            for i in range(L):
                if z[i] < sp.V:
                    continue
                R = heads[zi, i] @ Rx[:, z[i], :]
                for y, r in enumerate(R):
                    if y != z[i] and r > 0:
                        zz = list(z)
                        zz[i] = y
                        G[zi, sp.zidx[tuple(zz)]] += r
        G[np.arange(nz), np.arange(nz)] = -G.sum(1)
        p = p @ expm(G * (t_hi - t_lo))
    px = np.zeros(len(sp.xs))
    for zi, z in enumerate(sp.zs):
        if 2 * sp.V in z:
            continue  # masks left: counted as lost mass
        xv = tuple(zv if zv < sp.V else zv - sp.V for zv in z)
        px[sp.xs.index(xv)] += p[zi]
    return px
