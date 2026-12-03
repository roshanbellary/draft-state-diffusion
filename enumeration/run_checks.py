#!/usr/bin/env python
"""Run every exact-enumeration check and print a pass/fail table.

    python run_checks.py            # all scenarios
    python run_checks.py -v         # also print per-x bound values
    python run_checks.py -k L2-comp # only scenarios whose name contains the string

Exit status is 1 if any check fails.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import checks as C


def summary_rows(sc):
    rows = []
    for name in sc.model_names:
        b = sc.bounds(name)
        Hd = sum(p * sc.info[x].H_d for x, p in sc.p_data.items())
        I = sum(p * sc.info[x].I_A_d for x, p in sc.p_data.items())
        rows.append((name, b.avg(b.nll), b.avg(b.B_marg), b.avg(b.B), b.avg(b.EuL), Hd, I))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", default="", help="substring filter on scenario names")
    ap.add_argument("-v", action="store_true", help="print per-x bounds for each scenario")
    args = ap.parse_args(argv)
    np.seterr(all="raise", under="ignore")

    scenarios = [sc for sc in C.build_scenarios() if args.k in sc.name]
    results = {}
    t0 = time.time()
    n_fail = 0
    for sc in scenarios:
        print(f"\n== {sc.name}  (L={sc.L}, N={sc.N}, rho={sc.rho}, mode={sc.mode}"
              f"{', fixed A' if not sc.random_partition else ''})")
        for ch in C.CHECKS:
            if not ch.applies(sc):
                continue
            rep = ch.fn(sc)
            results[(sc.name, ch.id)] = rep
            status = "PASS" if rep.passed else "FAIL"
            n_fail += not rep.passed
            print(f"  [{status}] {ch.id:<24} {rep.n:>6} assertions  max rel err {rep.max_err:8.1e}   ({ch.ref})")
            for f in rep.failures[:8]:
                print(f"         FAILED: {f}")
            if len(rep.failures) > 8:
                print(f"         ... and {len(rep.failures) - 8} more failures")
            for note in rep.notes:
                print(f"         note: {note}")
        print("  data-averaged values in nats (E_x):")
        print(f"    {'model':<10} {'NLL':>9} {'B_marg':>9} {'B':>9} {'E_u L':>9} {'H(d|x)':>9} {'I(A;d|x)':>9}")
        for row in summary_rows(sc):
            print(f"    {row[0]:<10} " + " ".join(f"{v:9.5f}" for v in row[1:]))
        if args.v:
            for name in sc.model_names:
                b = sc.bounds(name)
                for x in sc.space.xs:
                    print(f"    {name:<10} x={x}  NLL={b.nll[x]:.6f}  B_marg={b.B_marg[x]:.6f}  "
                          f"B={b.B[x]:.6f}  E_uL={b.EuL[x]:.6f}")

    # ---- aggregate table: one row per check ---------------------------------
    print("\n" + "=" * 78)
    print(f"{'check':<24} {'outline reference':<42} {'scenarios':>9}")
    print("-" * 78)
    for ch in C.CHECKS:
        reps = [r for (s, c), r in results.items() if c == ch.id]
        if not reps:
            print(f"{ch.id:<24} {ch.ref:<42} {'not run':>9}")
            continue
        ok = sum(r.passed for r in reps)
        flag = "PASS" if ok == len(reps) else "FAIL"
        print(f"{ch.id:<24} {ch.ref:<42} {ok:>3}/{len(reps):<3} {flag}")
    total = sum(r.n for r in results.values())
    print("-" * 78)
    print(f"{len(results)} scenario-checks, {total} assertions, {n_fail} failed, "
          f"{time.time() - t0:.1f}s  (EQ_TOL={C.EQ_TOL:g}, INEQ_SLACK={C.INEQ_SLACK:g})")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
