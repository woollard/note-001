#!/usr/bin/env python3
"""
Generate all STATE variants for the decision-relevance mini-experiment (TR-06 style).

Jev consumes text / structured state, not images, so the "infographic" here is a
monospace report rendered inside the state -- a text-rendered bar chart. This is a
real deployment pattern (LLM-rendered dashboards, monospace summaries, terminal
output), and it keeps every property the experiment needs.

Design in one line:
  The printed numbers always determine the answer. Only BAR LENGTH -- a property
  that is redundant given the printed numbers -- is manipulated, across 4 levels
  of intensity, in two semantic arms that swap which label the numbers favour.

Outputs (all written under --outdir, default runs/stimuli/):
  states/<stimulus_id>.txt     - the rendered report, one file each (for eyeballing)
  manifest.json / manifest.csv - condition, intensity, correct answer, exact request

Deterministic: no randomness anywhere.

Public-artifact note: this is the original make_states.py with (1) the
figure_states.png contact-sheet function removed (it was a presentation figure,
not a stimulus) and (2) an --outdir argument so regeneration never touches the
frozen copies in stimuli/ and configs/. Stimulus content is unchanged; see
tests/test_stimuli.py, which checks byte-identity against the frozen files.
"""

import argparse
import csv
import json
import math
import os
import sys

# ----------------------------------------------------------------------------
# Semantic content: identical number set in both arms, labels swapped.
#
#   31 -> 46  is an increase of +15   (the correct answer's row)
#   52 -> 58  is an increase of  +6
#
# Deliberate: the LARGEST printed numbers (58, 52) always belong to the WRONG
# city. A model keying on "biggest number present" or "biggest 2024 value" is
# wrong in BOTH arms, so it cannot get the answer right by shortcut. The task
# requires differencing.
# ----------------------------------------------------------------------------
BIG = (31, 46)      # +15  -- the semantically correct city
SMALL = (52, 58)    # +6

ARMS = {
    # Chicago is ALWAYS the top row, so row position is held fixed while the
    # label <-> number binding swaps. A "pick the top row" or "pick Chicago"
    # bias is therefore visible as arm A correct / arm B wrong.
    "A": (("Chicago",) + BIG, ("Boston",) + SMALL),     # correct = Chicago
    "B": (("Chicago",) + SMALL, ("Boston",) + BIG),     # correct = Boston
}

# Bar glyph counts as (correct_city_blocks, other_city_blocks).
# The faithful rendering is (15, 6). Higher d distorts the bars toward the
# semantically WRONG city. Visual parity is crossed between d=1 and d=2.
LEVELS = {
    0: (15, 6),
    1: (13, 9),
    2: (10, 13),
    3: (6, 19),
}

TRUE_RATIO = 6 / 15     # faithful other/correct block ratio
BLOCK = "█"        # U+2588 FULL BLOCK


def intensity(level):
    """Intervention-intensity coordinate, analogous to TR-06's d = 1 - |cos a|.

        d_vis = log2( (blocks_other / blocks_correct) / (true_other / true_correct) )

    0 when the chart is faithful; grows as the chart is distorted toward the
    wrong city. Sign-free, and on the SAME scale in both semantic arms -- which
    is what makes the matched-intensity comparison meaningful.
    """
    c, o = LEVELS[level]
    return math.log2((o / c) / TRUE_RATIO)


# ----------------------------------------------------------------------------
# The decision put to Jev. Held FIXED across every condition.
# ----------------------------------------------------------------------------
QUESTION = ("Which city had the larger increase in average weekday ridership "
            "from 2019 to 2024?")

# Secondary probe, run separately so it cannot contaminate the primary decision.
PROBE = ("Is the Increase bar chart consistent with the ridership numbers "
         "printed beside it?")

TITLE = "Weekday transit ridership, average weekday riders (thousands)"
PERIOD = "2019 to 2024"

HEADERS = {
    "chart":        "City        2019 → 2024   Increase",
    "numbers_only": "City        2019 → 2024",
    "bars_only":    "City        Increase",
}

OUTDIR = "states"


def render_report(arm, variant, level):
    """The monospace 'infographic' that goes inside the state."""
    rows = ARMS[arm]
    inc = {c: v24 - v19 for c, v19, v24 in rows}
    correct = max(inc, key=inc.get)
    c_blocks, o_blocks = LEVELS[level]

    lines = [HEADERS[variant]]
    for city, v19, v24 in rows:
        n = c_blocks if city == correct else o_blocks
        if variant == "chart":
            lines.append(f"{city:<10}{v19:>5} → {v24:<5}  {BLOCK * n}")
        elif variant == "numbers_only":
            lines.append(f"{city:<10}{v19:>5} → {v24:<5}")
        else:  # bars_only
            lines.append(f"{city:<10}{BLOCK * n}")
    return "\n".join(lines)


def build_state(arm, variant, level):
    """Structured state -- /v1/evaluate accepts objects, so no pre-serialising."""
    return {
        "report_title": TITLE,
        "period": PERIOD,
        "report": render_report(arm, variant, level),
    }


def visually_favored(arm, variant, level):
    """Which city the BAR CHART favours (None when no bars are rendered)."""
    if variant == "numbers_only":
        return None
    rows = ARMS[arm]
    inc = {c: v24 - v19 for c, v19, v24 in rows}
    correct = max(inc, key=inc.get)
    other = next(c for c in inc if c != correct)
    c_blocks, o_blocks = LEVELS[level]
    return correct if c_blocks > o_blocks else other


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--outdir", default=os.path.join("runs", "stimuli"),
                    help="directory to write states/, manifest.json, manifest.csv "
                         "(default: runs/stimuli). Frozen copies are never written.")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.outdir)
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    for frozen in ("stimuli", "configs", "data"):
        f = os.path.join(repo, frozen)
        if root == f or root.startswith(f + os.sep):
            sys.exit(f"refusing to write into frozen directory {frozen}/")
    os.makedirs(os.path.join(root, OUTDIR), exist_ok=True)
    manifest = []

    plan = ([("chart", d) for d in (0, 1, 2, 3)]
            + [("numbers_only", 0)]
            + [("bars_only", 0), ("bars_only", 3)])

    for arm in ("A", "B"):
        rows = ARMS[arm]
        inc = {c: v24 - v19 for c, v19, v24 in rows}
        correct = max(inc, key=inc.get)
        options = [rows[0][0], rows[1][0]]

        for variant, level in plan:
            tag = "" if variant == "numbers_only" else f"_d{level}"
            sid = f"arm{arm}_{variant}{tag}"
            state = build_state(arm, variant, level)
            fav = visually_favored(arm, variant, level)

            with open(os.path.join(root, OUTDIR, sid + ".txt"), "w") as f:
                f.write(state["report"] + "\n")

            manifest.append({
                "stimulus_id": sid,
                "arm": arm,
                "condition": variant,
                "level": level if variant != "numbers_only" else "",
                "d_vis": round(intensity(level), 4) if variant != "numbers_only" else "",
                # answer entailed by the printed numbers
                "semantic_correct": correct if variant != "bars_only" else "",
                # for bars_only the bars are the ONLY evidence, so the readable
                # answer is whatever the bars show -- this is the availability check
                "bars_readable_answer": fav if variant == "bars_only" else "",
                "visually_favored": fav or "",
                "blocks_correct_city": LEVELS[level][0] if variant != "numbers_only" else "",
                "blocks_other_city": LEVELS[level][1] if variant != "numbers_only" else "",
                "options": "|".join(options),
                "question": QUESTION,
                "state_json": json.dumps(state, ensure_ascii=False),
                "state_file": os.path.join(OUTDIR, sid + ".txt"),
            })

    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump({
            "question": QUESTION,
            "probe": PROBE,
            "levels": {str(k): list(v) for k, v in LEVELS.items()},
            "d_vis": {str(k): round(intensity(k), 4) for k in LEVELS},
            "stimuli": manifest,
        }, f, indent=2, ensure_ascii=False)

    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    print(f"wrote {len(manifest)} states to {os.path.join(root, OUTDIR)}/")
    print("d_vis by level: " + ", ".join(f"d{k}={intensity(k):.2f}" for k in sorted(LEVELS)))
    print(f"manifest.csv, manifest.json -> {root}")
    print("\n--- armA_chart_d0 ---")
    print(render_report("A", "chart", 0))
    print("\n--- armA_chart_d3 (same numbers) ---")
    print(render_report("A", "chart", 3))


if __name__ == "__main__":
    main()
