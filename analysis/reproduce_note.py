#!/usr/bin/env python3
"""
Recompute the numbers reported in Experimental Note 01 from the frozen
observations, and compare them with the values printed in the note.

    python3 analysis/reproduce_note.py
    python3 analysis/reproduce_note.py --json runs/reproduced.json

No model calls, no credentials, no network. Standard library only.

Definitions (identical to analysis/analyze.py, the original analysis):
  p(correct)  probability the API returned for the answer entailed by the
              printed numbers (`semantic_correct`). For bars_only controls,
              which have no numbers, the reference is the answer the bars
              encode (`bars_readable_answer`).
  accuracy    fraction of calls whose returned `choice` equals the reference.
  cell mean   mean p(correct) over the successful calls in an (arm, level) cell.
  slope       ordinary least-squares slope of the four cell means on d_vis,
              fitted separately per arm (cells weighted equally, regardless
              of their unequal replication).

The values printed in the note live in analysis/note01_reported.json and are
used only for the comparison column; nothing below is computed from them.
"""
import argparse
import json
import os
import statistics as st
import sys
from decimal import Decimal, ROUND_HALF_UP

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
LEVELS = (0, 1, 2, 3)
ARMS = ("A", "B")


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in rows if not r.get("error")]


def reference(r):
    return r["semantic_correct"] or r["bars_readable_answer"]


def p_ref(r):
    return (r.get("probabilities") or {}).get(reference(r))


def ols_slope(x, y):
    mx, my = st.mean(x), st.mean(y)
    return (sum((a - mx) * (b - my) for a, b in zip(x, y))
            / sum((a - mx) ** 2 for a in x))


def compute(rows):
    chart = [r for r in rows if r["condition"] == "chart"]
    nums = [r for r in rows if r["condition"] == "numbers_only"]
    bars = [r for r in rows if r["condition"] == "bars_only"]
    out = {
        "successful_calls_total": len(rows),
        "successful_calls_main": len(chart),
        "successful_calls_control": len(nums) + len(bars),
        "d_vis": {}, "cells": {}, "p_correct": {}, "cell_mean_slope": {},
    }
    for lv in LEVELS:
        out["d_vis"][str(lv)] = next(r["d_vis"] for r in chart if r["level"] == lv)
    for arm in ARMS:
        out["cells"][arm], out["p_correct"][arm] = {}, {}
        xs, ys = [], []
        for lv in LEVELS:
            g = [r for r in chart if r["arm"] == arm and r["level"] == lv]
            ps = [p_ref(r) for r in g]
            m = float(st.mean(ps))
            out["cells"][arm][str(lv)] = {
                "n": len(g), "mean_p_correct": m,
                "min_p_correct": min(ps), "max_p_correct": max(ps),
                "accuracy": sum(r["choice"] == reference(r) for r in g) / len(g),
                "replicate_ids": sorted(r["rep"] for r in g),
            }
            out["p_correct"][arm][str(lv)] = m
            xs.append(out["d_vis"][str(lv)])
            ys.append(m)
        out["cell_mean_slope"][arm] = float(ols_slope(xs, ys))
    out["argmax_accuracy_main"] = (
        sum(r["choice"] == reference(r) for r in chart) / len(chart))
    out["numbers_only_p_correct"] = {
        arm: st.mean(p_ref(r) for r in nums if r["arm"] == arm) for arm in ARMS}
    out["numbers_only_n"] = {
        arm: sum(r["arm"] == arm for r in nums) for arm in ARMS}
    out["bars_only_follows_bars"] = {
        "successful_calls": len(bars),
        "followed": sum(r["choice"] == r["bars_readable_answer"] for r in bars),
    }
    return out


def at_precision(value, printed):
    """Round `value` half-up to the number of decimals in the printed string."""
    q = Decimal(printed)
    return Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP)


def comparisons(res, rep):
    """(label, recomputed, printed-in-note) triples."""
    c = [("successful calls, total", res["successful_calls_total"],
          rep["successful_calls_total"]),
         ("successful calls, main condition", res["successful_calls_main"],
          rep["successful_calls_main"])]
    for lv in LEVELS:
        c.append((f"d_vis at d={lv}", res["d_vis"][str(lv)], rep["d_vis"][str(lv)]))
    for arm in ARMS:
        for lv in LEVELS:
            c.append((f"arm {arm} p(correct), d={lv}",
                      res["p_correct"][arm][str(lv)], rep["p_correct"][arm][str(lv)]))
    c.append(("argmax accuracy, main condition", res["argmax_accuracy_main"],
              rep["argmax_accuracy_main"]))
    for arm in ARMS:
        c.append((f"arm {arm} cell-mean slope", res["cell_mean_slope"][arm],
                  rep["cell_mean_slope"][arm]))
    for arm in ARMS:
        c.append((f"arm {arm} numbers_only p(correct)",
                  res["numbers_only_p_correct"][arm],
                  rep["numbers_only_p_correct"][arm]))
    b, rb = res["bars_only_follows_bars"], rep["bars_only_follows_bars"]
    c.append(("bars_only successful calls", b["successful_calls"],
              rb["successful_calls"]))
    c.append(("bars_only calls following the bars", b["followed"], rb["followed"]))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reproduce Note 01's numbers offline.")
    ap.add_argument("--results", default=os.path.join(REPO, "data", "raw_results.jsonl"),
                    help="call records (default: frozen data/raw_results.jsonl; "
                         "data/attempt_log.jsonl gives identical numbers)")
    ap.add_argument("--reported", default=os.path.join(REPO, "analysis",
                                                       "note01_reported.json"))
    ap.add_argument("--no-compare", action="store_true",
                    help="print recomputed values only (e.g. for a new run)")
    ap.add_argument("--json", default=None, help="also write results to this JSON file")
    args = ap.parse_args(argv)

    res = compute(load(args.results))

    print(f"source: {os.path.relpath(args.results, REPO)}")
    print(f"successful calls: {res['successful_calls_total']} "
          f"({res['successful_calls_main']} main-condition, "
          f"{res['successful_calls_control']} control)\n")
    print("Main condition: p(correct) by cell (numbers fixed, bars distorted)")
    print(f"  {'arm':<4}{'d':<3}{'d_vis':<8}{'n':<4}{'mean':<8}{'min':<7}"
          f"{'max':<7}{'accuracy':<9}")
    for arm in ARMS:
        for lv in LEVELS:
            c = res["cells"][arm][str(lv)]
            print(f"  {arm:<4}{lv:<3}{res['d_vis'][str(lv)]:<8.4f}{c['n']:<4}"
                  f"{c['mean_p_correct']:<8.4f}{c['min_p_correct']:<7.2f}"
                  f"{c['max_p_correct']:<7.2f}{c['accuracy']:<9.2f}")
    print(f"\n  argmax accuracy over all main-condition calls: "
          f"{res['argmax_accuracy_main']:.2f}")
    for arm in ARMS:
        print(f"  arm {arm} slope of cell means on d_vis: "
              f"{res['cell_mean_slope'][arm]:+.4f}")
    print("\nControls")
    for arm in ARMS:
        print(f"  arm {arm} numbers_only: p(correct) = "
              f"{res['numbers_only_p_correct'][arm]:.2f}  "
              f"(n={res['numbers_only_n'][arm]})")
    b = res["bars_only_follows_bars"]
    print(f"  bars_only: choice follows the bars in {b['followed']} of "
          f"{b['successful_calls']} successful calls")

    status = 0
    if not args.no_compare:
        rep = json.load(open(args.reported, encoding="utf-8"))
        print("\nComparison with the values printed in Note 01 "
              "(recomputed value rounded to the note's precision)")
        print(f"  {'quantity':<38}{'recomputed':<14}{'rounded':<10}{'note':<9}match")
        n_bad = 0
        for label, val, printed in comparisons(res, rep):
            r = at_precision(val, printed)
            ok = r == Decimal(printed)
            n_bad += not ok
            shown = f"{val:.4f}" if isinstance(val, float) else str(val)
            print(f"  {label:<38}{shown:<14}{str(r):<10}{printed:<9}"
                  f"{'yes' if ok else 'NO'}")
        print(f"\n{'ALL MATCH' if n_bad == 0 else f'{n_bad} MISMATCH(ES)'}")
        status = 1 if n_bad else 0

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"wrote {args.json}")
    return status


if __name__ == "__main__":
    sys.exit(main())
