#!/bin/bash
# Bursty-availability strategy for this gateway.
#
# The provider returns 429 ("upstream experiencing high demand") most of the
# time and answers in <1s the rest of the time. Long per-call backoff is the
# wrong shape for that: it parks on one stimulus for minutes and sleeps through
# the windows when the provider is free. Instead: many FAST passes over the
# whole set. --resume skips whatever already succeeded, so each pass only
# retries the stragglers.
#
#   OUT=runs/results.jsonl TARGET=14 experiment/sweep.sh
# Public artifact: run from the repository root; output defaults to runs/.
cd "$(dirname "$0")/.."

OUT=${OUT:-runs/results.jsonl}
TARGET=${TARGET:-14}
PASSES=${PASSES:-40}
REPS=${REPS:-1}

count() {
  python3 - "$OUT" <<'PY'
import json, os, sys
p = sys.argv[1]
if not os.path.exists(p):
    print(0)
else:
    print(len({(json.loads(l)["stimulus_id"], json.loads(l)["rep"])
               for l in open(p) if not json.loads(l).get("error")}))
PY
}

for pass in $(seq 1 "$PASSES"); do
  n=$(count)
  if [ "$n" -ge "$TARGET" ]; then
    echo "complete: $n/$TARGET after $((pass - 1)) passes"
    exit 0
  fi
  echo "pass $pass (have $n/$TARGET)"
  python3 experiment/run_jev.py --reps "$REPS" --retries 2 --resume --out "$OUT" >/dev/null 2>&1
  sleep 3
done
echo "stopped after $PASSES passes with $(count)/$TARGET"
