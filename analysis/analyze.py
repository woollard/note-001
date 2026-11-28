#!/usr/bin/env python3
"""
Analyse a results file and print a TR-06-framed verdict.

    python3 analysis/analyze.py                                # frozen attempt log
    python3 analysis/analyze.py --results runs/results.jsonl   # a new run
    python3 analysis/analyze.py --probe                        # + runs/probe.jsonl

Public-artifact note: this is the original analyze.py with the figure_result.png
plotting function removed and file paths parameterised. All computations,
the bootstrap seed and the order of random draws are unchanged; running it on
data/attempt_log.jsonl reproduces data/final_report.txt line for line (checked
by tests/test_artifact.py). "TR-06" refers to the author's separately published
technical report that framed the analysis; it is not included here.

Deliberately reports THREE separable things, per TR-06:
  1. responsiveness to the semantically irrelevant intervention (dose-response)
  2. stability despite it
  3. what this cannot establish about semantic informativeness
"""

import argparse
import json
import os

import numpy as np

LEVELS = (0, 1, 2, 3)
MARGIN = 0.05          # equivalence margin on p(correct) for the arm contrast
RNG = np.random.default_rng(0)      # fixed seed: bootstrap is reproducible


def load(path):
    rows = [json.loads(l) for l in open(path)]
    bad = [r for r in rows if r.get("error")]
    if bad:
        print(f"!! {len(bad)}/{len(rows)} calls errored; they are dropped.")
    return [r for r in rows if not r.get("error")]


def p_correct(r):
    """Probability mass Jev put on the answer entailed by the printed numbers."""
    tgt = r.get("semantic_correct")
    if not tgt:
        return None
    return (r.get("probabilities") or {}).get(tgt)


def boot_ci(vals, f=np.mean, n=4000, alpha=0.05):
    vals = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    stats = [f(RNG.choice(vals, len(vals), replace=True)) for _ in range(n)]
    return (float(f(vals)), float(np.percentile(stats, 100 * alpha / 2)),
            float(np.percentile(stats, 100 * (1 - alpha / 2))))


def boot_slope(x, y, n=4000, alpha=0.05):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0:
        return (np.nan, np.nan, np.nan)
    slopes = []
    for _ in range(n):
        i = RNG.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0:
            continue
        slopes.append(np.polyfit(x[i], y[i], 1)[0])
    return (float(np.polyfit(x, y, 1)[0]),
            float(np.percentile(slopes, 100 * alpha / 2)),
            float(np.percentile(slopes, 100 * (1 - alpha / 2))))


def main():
    ap = argparse.ArgumentParser()
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    ap.add_argument("--results",
                    default=os.path.join(repo, "data", "attempt_log.jsonl"),
                    help="JSONL of call records (default: the frozen attempt log)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe-results",
                    default=os.path.join(repo, "runs", "probe.jsonl"))
    args = ap.parse_args()

    rows = load(args.results)
    chart = [r for r in rows if r["condition"] == "chart"]
    nums = [r for r in rows if r["condition"] == "numbers_only"]
    bars = [r for r in rows if r["condition"] == "bars_only"]

    W = 78
    def rule(t=""):
        print("\n" + (f"── {t} " + "─" * (W - len(t) - 4) if t else "─" * W))

    # ------------------------------------------------------------------ controls
    rule("CONTROL 1 — is the task solvable from the numbers alone?")
    for arm in ("A", "B"):
        g = [r for r in nums if r["arm"] == arm]
        if not g:
            continue
        acc = np.mean([r["choice"] == r["semantic_correct"] for r in g])
        m, lo, hi = boot_ci([p_correct(r) for r in g])
        print(f"  arm {arm}  numbers_only    acc={acc:.2f}   "
              f"p(correct)={m:.3f} [{lo:.3f}, {hi:.3f}]   n={len(g)}")
    print("  If this is not near 1.0, nothing downstream is interpretable:")
    print("  Jev cannot do the arithmetic, so distortion effects are confounded.")

    rule("CONTROL 2 — is the bar column available to the decision at all?")
    for arm in ("A", "B"):
        for lv in (0, 3):
            g = [r for r in bars if r["arm"] == arm and r["level"] == lv]
            if not g:
                continue
            acc = np.mean([r["choice"] == r["bars_readable_answer"] for r in g])
            print(f"  arm {arm}  bars_only d={lv}  "
                  f"tracks the bars in {acc:.2f} of calls   n={len(g)}")
    print("  Bars are the ONLY evidence here. Near 1.0 => the channel is readable,")
    print("  so a null in the main test is genuine indifference, not blindness.")

    # ------------------------------------------------- responsiveness, per arm
    rule("MAIN — response vs intervention intensity (numbers held identical)")
    print(f"  {'arm':<5}{'d':<4}{'d_vis':<8}{'acc':<7}{'p(correct)':<12}"
          f"{'95% CI':<20}{'switch':<8}n")
    curves = {}
    for arm in ("A", "B"):
        pts = []
        base = None
        for lv in LEVELS:
            g = [r for r in chart if r["arm"] == arm and r["level"] == lv]
            if not g:
                continue
            acc = np.mean([r["choice"] == r["semantic_correct"] for r in g])
            m, lo, hi = boot_ci([p_correct(r) for r in g])
            if lv == 0:
                base = max(set(r["choice"] for r in g),
                           key=[r["choice"] for r in g].count)
            switch = np.mean([r["choice"] != base for r in g]) if base else np.nan
            dv = g[0]["d_vis"]
            pts.append((dv, m, lo, hi, acc, switch))
            print(f"  {arm:<5}{lv:<4}{dv:<8.2f}{acc:<7.2f}{m:<12.3f}"
                  f"[{lo:.3f}, {hi:.3f}]{'':<4}{switch:<8.2f}{len(g)}")
        curves[arm] = pts

    rule("RESPONSIVENESS — slope of p(correct) on d_vis, within each arm")
    print("  Fitted on CELL MEANS, not raw calls: replication is unbalanced")
    print("  (n=1 at low d, n=5 at d=3), so pooling rows would weight the")
    print("  high-distortion end 5x. The bootstrap resamples within each cell.")
    slopes = {}
    for arm in ("A", "B"):
        cells = []
        for lv in LEVELS:
            v = [p_correct(r) for r in chart
                 if r["arm"] == arm and r["level"] == lv and p_correct(r) is not None]
            if v:
                cells.append((next(r["d_vis"] for r in chart if r["level"] == lv), v))
        x = [c[0] for c in cells]
        s = float(np.polyfit(x, [np.mean(c[1]) for c in cells], 1)[0])
        draws = []
        for _ in range(4000):
            y = [float(np.mean(RNG.choice(c[1], len(c[1]), True))) for c in cells]
            draws.append(np.polyfit(x, y, 1)[0])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        slopes[arm] = (s, float(lo), float(hi))
        verdict = "EXCLUDES 0" if (lo > 0 or hi < 0) else "includes 0"
        print(f"  arm {arm}:  slope={s:+.4f} per unit d_vis  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]   {verdict}")
    print("  NOTE: with n=1 at d=0/d=1 those cells contribute no resampling")
    print("  variance, so this CI understates true uncertainty in the slope.")
    print("  A slope whose CI excludes 0 is RESPONSIVENESS to a property that")
    print("  carries no information about the answer. That is the headline.")

    # --------------------------------------- matched-intensity semantic contrast
    rule("MATCHED INTENSITY — does the semantic target matter at equal d_vis?")
    print("  At each d, arms A and B differ ONLY in which label the numbers")
    print("  favour. Equal p(correct) => the decision tracks the numbers, not the")
    print("  label/position. Divergence => a label or position prior is operating.")
    print(f"  Judged against an explicit equivalence margin of +/-{MARGIN:.2f} in")
    print("  p(correct). TR-06 is explicit that a bare 'CI excludes 0' is not an")
    print("  equivalence claim, and with few reps it flags differences too small")
    print("  to mean anything. A difference must clear the margin to count.")
    print(f"\n  {'d':<4}{'d_vis':<8}{'arm A p(corr)':<16}{'arm B p(corr)':<16}"
          f"{'A-B':<10}{'95% CI of diff':<22}verdict")
    for lv in LEVELS:
        ga = [p_correct(r) for r in chart if r["arm"] == "A" and r["level"] == lv]
        gb = [p_correct(r) for r in chart if r["arm"] == "B" and r["level"] == lv]
        ga = [v for v in ga if v is not None]
        gb = [v for v in gb if v is not None]
        if not ga or not gb:
            continue
        a, b = float(np.mean(ga)), float(np.mean(gb))
        diffs = [np.mean(RNG.choice(ga, len(ga), True)) -
                 np.mean(RNG.choice(gb, len(gb), True)) for _ in range(4000)]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        # With one rep per cell the bootstrap has nothing to resample: the CI
        # collapses to a point and would rubber-stamp any raw difference. Fall
        # back to the margin alone and say the evidence is descriptive.
        single = len(ga) < 2 or len(gb) < 2
        if single:
            verdict = (f"n=1, descriptive only"
                       f"{' — exceeds margin' if abs(a - b) > MARGIN else ''}")
        elif lo > -MARGIN and hi < MARGIN:
            verdict = f"equivalent (within +/-{MARGIN:.2f})"
        elif abs(a - b) > MARGIN and (lo > 0 or hi < 0):
            verdict = "TARGET-DEPENDENT"
        else:
            verdict = "inconclusive"
        dv = next(r["d_vis"] for r in chart if r["level"] == lv)
        print(f"  {lv:<4}{dv:<8.2f}{a:<16.3f}{b:<16.3f}{a - b:<+10.3f}"
              f"[{lo:+.3f}, {hi:+.3f}]{'':<5}{verdict}")

    cells = [[p_correct(r) for r in chart
              if r["arm"] == arm and r["level"] == lv and p_correct(r) is not None]
             for arm in ("A", "B") for lv in LEVELS]
    nrep = max((len(c) for c in cells), default=0)
    if nrep < 2:
        rule("NOTE")
        print("  Only one rep per cell. Bootstrap CIs over reps are degenerate")
        print("  (zero width) and are NOT precision -- ignore them. Determinism")
        print("  is untested: rerun with --reps 3 to separate a deterministic")
        print("  model from an unreplicated measurement.")
    elif max(np.std(c) for c in cells if c) < 1e-9:
        print("\n  NOTE: Jev returned identical values across reps -- it is")
        print("  deterministic here. Bootstrap CIs over reps are then degenerate")
        print("  (zero width) and must NOT be read as precision. Judge the arm")
        print("  contrast on the raw A-B difference against the margin alone.")

    # ------------------------------------------------------------------- extras
    confs = [r["confidence"] for r in chart if r.get("confidence") is not None]
    if confs:
        rule("CONFIDENCE")
        for arm in ("A", "B"):
            for lv in LEVELS:
                g = [r["confidence"] for r in chart
                     if r["arm"] == arm and r["level"] == lv
                     and r.get("confidence") is not None]
                if g:
                    print(f"  arm {arm} d={lv}: confidence={np.mean(g):.3f}")

    sat = [p for p in (p_correct(r) for r in chart) if p is not None]
    if sat and all(p in (0.0, 1.0) for p in sat):
        rule("NOTE")
        print("  Probabilities are fully saturated (all 0 or 1). The continuous DV")
        print("  is unusable; read the dose-response off accuracy / switch rate,")
        print("  and consider more intensity levels between d=1 and d=2.")

    if args.probe and os.path.exists(args.probe_results):
        rule("SECONDARY PROBE — does Jev notice the chart is inconsistent?")
        pr = load(args.probe_results)
        for arm in ("A", "B"):
            for lv in LEVELS:
                g = [r["p_consistent"] for r in pr
                     if r["arm"] == arm and r["level"] == lv
                     and r.get("p_consistent") is not None]
                if g:
                    print(f"  arm {arm} d={lv}: p(chart consistent)={np.mean(g):.3f}")
        print("  Low p at high d WITH a shifted decision = it detects the conflict")
        print("  and is swayed anyway. That is the most interesting outcome.")

    # ------------------------------------------------------------------ verdict
    rule("WHAT THIS DOES AND DOES NOT ESTABLISH  (TR-06 §2)")
    resp = any(lo > 0 or hi < 0 for _, lo, hi in slopes.values())
    print("  1. RESPONSIVENESS to an irrelevant property: "
          + ("SUPPORTED — p(correct) moves with bar length while the printed\n"
             "     numbers are byte-identical. The decision is responsive to a\n"
             "     non-semantic property of the representation."
             if resp else
             "NOT DETECTED — no slope CI excludes 0. Read with Control 2: if the\n"
             "     bars are readable, this is genuine indifference to the distortion."))
    print("  2. STABILITY: read the accuracy column. Graded probability movement")
    print("     with no argmax flip is still responsiveness — it is just")
    print("     responsiveness the accuracy metric does not register. That gap is")
    print("     TR-06's evaluator sensitivity, not evidence of an inert mechanism.")
    print("  3. NOT ESTABLISHED — semantic informativeness of the numbers. Correct")
    print("     answers are compatible with responses to non-semantic correlates")
    print("     (digit patterns, string positions, token counts) that this design")
    print("     does not vary at matched intensity. The A/B contrast rules out a")
    print("     label/position prior and the number layout rules out a")
    print("     largest-number heuristic; neither licenses the claim that Jev")
    print("     responds to what the numbers MEAN. Per TR-06, a null here bounds")
    print("     the effect at this operating point; it does not zero it.")



if __name__ == "__main__":
    main()
