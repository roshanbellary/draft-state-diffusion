#!/usr/bin/env python
"""Exact checks of the copy-draft process (``copy_enum.py``).

    python3 copy_checks.py          # table of checks; exit status 1 on any failure
    python3 copy_checks.py --fast   # skip the L=2 likelihood ODEs

1. closed-form marginals == integrated forward chain
2. closed-form token loss (used by the torch code) == generic rate-KL formula
3. token losses are non-negative
4. L=1 with the optimal denoiser: E_x NELBO == H(data) and p^ == p_data
5. NELBO(x) >= -log p^(x) for arbitrary denoisers, L=1 and L=2, and with the
   optimal factorized denoiser at L=2 (p^ from the exact reverse-chain ODE)
6. g = 0 with a copying draft head reduces to MDLM: NELBO(x) == -log p_M(x)
7. the torch implementation in dsd/dsd/draft_state.py matches (2), if torch imports
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import copy_enum as C

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))


def rand_simplex(rng, *shape):
    return rng.dirichlet(np.ones(shape[-1]), size=shape[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    gs = [0.0, 0.7, 3.0]

    # 1. marginals
    V = 3
    for g in gs:
        err = max(np.abs(C.marginal(t, 1, V, g) - C.marginal_ode(t, 1, V, g)).max()
                  for t in (0.2, 0.5, 0.9))
        check(f"marginal closed == ODE (g={g})", err < 1e-6, f"max err {err:.1e}")

    # 2-3. token loss closed form vs generic, and non-negativity
    for g in gs:
        err, mn = 0.0, np.inf
        for t in (0.03, 0.3, 0.7, 0.97):
            for z in range(V, 2 * V + 1):
                for x in range(V):
                    if C.marginal(t, x, V, g)[z] <= 0:
                        continue
                    p = rand_simplex(rng, V)
                    a = C.token_loss_closed(t, z, x, p, V, g)
                    b = C.token_loss_generic(t, z, x, p, V, g)
                    err = max(err, abs(a - b) / max(1.0, abs(b)))
                    mn = min(mn, a)
        check(f"token loss closed == generic (g={g})", err < 1e-9, f"max rel err {err:.1e}")
        check(f"token loss >= 0 (g={g})", mn > -1e-12, f"min {mn:.3e}")

    # 4. L=1 optimal denoiser: exact
    sp1 = C.Seq(3, 1)
    p1 = np.array([0.5, 0.3, 0.2])
    H = -(p1 * np.log(p1)).sum()
    for g in gs:
        heads = lambda t, g=g: C.posterior_heads(sp1, p1, t, g)
        nel = sum(p1[j] * C.nelbo(sp1, x, heads, g) for j, x in enumerate(sp1.xs))
        check(f"L1 optimal: E NELBO == H (g={g})", abs(nel - H) < 2e-3, f"{nel:.5f} vs {H:.5f}")
        px = C.model_likelihood(sp1, heads, g, n_steps=1500)
        err = np.abs(px - p1).max()
        check(f"L1 optimal: p^ == p_data (g={g})", err < 2e-3, f"max err {err:.1e}, mass {px.sum():.5f}")

    # 5. bound for arbitrary denoisers (L=1) and L=2
    for g in gs:
        tab = rand_simplex(rng, len(sp1.zs), 1, 3)
        heads = lambda t, tab=tab: tab
        px = C.model_likelihood(sp1, heads, g, n_steps=1500)
        gaps = [C.nelbo(sp1, x, heads, g) + math.log(px[j]) for j, x in enumerate(sp1.xs)]
        check(f"L1 arbitrary: NELBO >= -log p^ (g={g})", min(gaps) > -2e-3,
              f"min gap {min(gaps):.4f}, mass {px.sum():.5f}")
    if not args.fast:
        sp2 = C.Seq(2, 2)
        p2 = np.array([0.4, 0.1, 0.15, 0.35])
        for g in (0.0, 1.5):
            for kind in ("optimal", "arbitrary"):
                if kind == "optimal":
                    heads = lambda t, g=g: C.posterior_heads(sp2, p2, t, g)
                else:
                    tab = rand_simplex(rng, len(sp2.zs), 2, 2)
                    heads = lambda t, tab=tab: tab
                px = C.model_likelihood(sp2, heads, g, n_steps=1200)
                nel = np.array([C.nelbo(sp2, x, heads, g, n_quad=120) for x in sp2.xs])
                gaps = nel + np.log(px)
                check(f"L2 {kind}: NELBO >= -log p^ (g={g})", gaps.min() > -2e-3,
                      f"min gap {gaps.min():.4f}, E NELBO {p2 @ nel:.4f}, "
                      f"E -log p^ {-(p2 @ np.log(px)):.4f}, H {-(p2 @ np.log(p2)):.4f}, mass {px.sum():.5f}")

    # 6. g = 0 with a copying draft head is MDLM
    q = np.array([0.6, 0.25, 0.15])
    tab = np.zeros((len(sp1.zs), 1, 3))
    for zi, z in enumerate(sp1.zs):
        tab[zi, 0] = q if z[0] == 6 else np.eye(3)[z[0] % 3]
    worst = max(abs(C.nelbo(sp1, x, lambda t: tab, 0.0) + math.log(q[x[0]])) for x in sp1.xs)
    check("g=0, copying head: NELBO == -log p_M(x) (MDLM)", worst < 1e-6, f"max err {worst:.1e}")

    # 7. torch implementation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dsd"))
    try:
        import torch
        from dsd.draft_state import copy_token_loss
    except ImportError as e:
        check("torch copy_token_loss importable", False, str(e))
    else:
        for Vt in (3, 27):
            for g in (0.0, 0.5, 2.0):
                rows, ref = [], []
                for _ in range(300):
                    t = float(rng.uniform(0.002, 0.998))
                    x = int(rng.integers(Vt))
                    stage = int(rng.integers(2))  # 0 draft, 1 mask
                    v = x if (stage == 0 and rng.random() < 0.5) else int(rng.integers(Vt))
                    if stage == 0 and g == 0 and v != x:
                        v = x  # unreachable at g = 0
                    p = rng.dirichlet(np.ones(Vt) * 0.5)
                    p = np.clip(p, 1e-12, None); p /= p.sum()
                    z = (2 * Vt) if stage == 1 else Vt + v
                    rows.append((t, x, stage, v, np.log(p)))
                    ref.append(C.token_loss_closed(t, z, x, p, Vt, g))
                t_ = torch.tensor([r[0] for r in rows], dtype=torch.float64)
                x_ = torch.tensor([r[1] for r in rows])
                is_mask = torch.tensor([r[2] == 1 for r in rows])
                v_ = torch.tensor([r[3] for r in rows])
                lp = torch.tensor(np.stack([r[4] for r in rows]), dtype=torch.float32)
                got = copy_token_loss(lp, x_, v_, is_mask, t_, g).numpy()
                ref = np.array(ref)
                err = (np.abs(got - ref) / np.maximum(1.0, np.abs(ref))).max()
                check(f"torch copy_token_loss == closed form (V={Vt}, g={g})", err < 1e-4,
                      f"max rel err {err:.1e}")

    w = max(len(n) for n, _, _ in RESULTS)
    for n, ok, d in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {n:<{w}}  {d}")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail} passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
