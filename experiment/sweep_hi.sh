#!/bin/bash
# Targeted replication of the four high-distortion main-condition cells.
#
# These are the only cells where Jev is not deterministic (armA_chart_d3 gave
# 0.68 then 0.78), so they carry all the variance in the slope and the arm
# contrast. Everything else replicated exactly and does not need more reps.
#
# run_jev.py loops rep-major (for rep: for stimulus), so reps are interleaved
# across the four cells -- coverage stays balanced however early this is cut off.
# --resume appends and skips what already succeeded, so prior data is preserved.
#
#   experiment/sweep_hi.sh
# Public artifact: run from the repository root; output defaults to runs/.
cd "$(dirname "$0")/.."

CELLS="armA_chart_d2,armA_chart_d3,armB_chart_d2,armB_chart_d3"
REPS=${REPS:-12}
PASSES=${PASSES:-300}
OUT=${OUT:-runs/results.jsonl}

count() {
  python3 - "$OUT" <<'PY'
import json, os, sys, collections
p = sys.argv[1]
cells = ["armA_chart_d2", "armA_chart_d3", "armB_chart_d2", "armB_chart_d3"]
c = collections.Counter()
if os.path.exists(p):
    seen = set()
    for l in open(p):
        r = json.loads(l)
        k = (r["stimulus_id"], r["rep"])
        if not r.get("error") and r["stimulus_id"] in cells and k not in seen:
            seen.add(k)
            c[r["stimulus_id"]] += 1
print(" ".join(str(c[x]) for x in cells), min(c[x] for x in cells))
PY
}

for pass in $(seq 1 "$PASSES"); do
  read -r a b cc d lo <<<"$(count)"
  echo "pass $pass | A_d2=$a A_d3=$b B_d2=$cc B_d3=$d | min=$lo"
  if [ "$lo" -ge "$REPS" ]; then echo "COMPLETE: >=$REPS reps in every cell"; exit 0; fi
  python3 experiment/run_jev.py --reps "$REPS" --retries 2 --resume --only "$CELLS" \
          --out "$OUT" >/dev/null 2>&1
  sleep 3
done
echo "stopped after $PASSES passes"
