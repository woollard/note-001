#!/usr/bin/env python3
"""
Run every state in configs/manifest.json through Jev on Vercel AI Gateway.

    export AI_GATEWAY_API_KEY=...
    python3 experiment/run_jev.py --dry-run          # print the plan, no requests
    python3 experiment/run_jev.py --reps 1           # 14 calls -> runs/results.jsonl
    python3 experiment/run_jev.py                    # primary decision, 3 reps
    python3 experiment/run_jev.py --probe            # secondary probe -> runs/probe.jsonl

Endpoint:  POST https://ai-gateway.vercel.sh/v1/evaluate
Fields:    model, state, questions      (text / structured state only -- no images)

Stdlib only; no pip install needed.

Public-artifact note: request construction, retry/backoff, response parsing and
the record format are unchanged from the original run_jev.py. Changes: the
manifest is read from configs/manifest.json; output defaults to runs/ and may
not point inside data/, configs/ or stimuli/; --dry-run was added; and the
endpoint can be overridden with AI_GATEWAY_ENDPOINT (default unchanged).
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

ENDPOINT = os.environ.get("AI_GATEWAY_ENDPOINT",
                          "https://ai-gateway.vercel.sh/v1/evaluate")
MODEL = "typesafe-ai/jev"


def build_body(state, question_text, options, model=MODEL):
    """The /v1/evaluate request body carrying one Choice question."""
    return {
        "model": model,
        "state": state,
        "questions": {
            "larger_increase": {
                "type": "choice",
                "instructions": question_text,
                "criteria": {opt: f"{opt} had the larger increase" for opt in options},
            }
        },
    }


def call(state, question_text, options, api_key, model=MODEL, retries=3):
    """One /v1/evaluate request carrying one Choice question."""
    return _post(build_body(state, question_text, options, model), api_key, retries)


def call_probe(state, probe_text, api_key, model=MODEL, retries=3):
    """Secondary boolean probe, run in its own request so it cannot prime the primary."""
    body = {
        "model": model,
        "state": state,
        "questions": {
            "chart_consistent": {"type": "boolean", "instructions": probe_text}
        },
    }
    return _post(body, api_key, retries)


def _post(body, api_key, retries):
    """Serial POST with backoff. 429 ('upstream provider experiencing high
    demand') is common on this gateway and IS transient, so it gets its own
    longer, exponential backoff and honours Retry-After. 403 is a billing or
    access gate and never self-resolves -- fail fast on it."""
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT, data=data, method="POST",
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"})
    last = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.loads(r.read().decode("utf-8"))
                out["_latency_s"] = round(time.time() - t0, 3)
                return out
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            last = f"HTTP {e.code}: {detail}"
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                wait = float(ra) if ra and ra.isdigit() else min(2 ** attempt * 2, 30)
            elif e.code < 500:
                break                       # 401/403/400 will not fix themselves
            else:
                wait = 1.5 * (attempt + 1)
        except Exception as e:                      # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            wait = 1.5 * (attempt + 1)
        time.sleep(wait)
    return {"_error": last}


REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
MANIFEST = os.path.join(REPO, "configs", "manifest.json")
FROZEN_DIRS = ("data", "configs", "stimuli")


def check_out_path(path):
    """New observations must never land on top of the frozen ones."""
    full = os.path.abspath(path)
    for d in FROZEN_DIRS:
        f = os.path.join(REPO, d)
        if full == f or full.startswith(f + os.sep):
            sys.exit(f"refusing to write to {path}: {d}/ holds frozen artifacts. "
                     f"Use runs/ (the default) or another directory.")
    return full


def entropy_confidence(probs):
    """OpenJev's confidence definition: 1 - H(p)/ln K. Used when the response
    omits `confidence` (the AI-SDK evaluate shape does not always include it)."""
    ps = [p for p in probs.values() if p > 0]
    if len(probs) < 2 or not ps:
        return None
    h = -sum(p * math.log(p) for p in ps)
    return round(1 - h / math.log(len(probs)), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--probe", action="store_true",
                    help="run the chart-consistency probe on chart conditions only")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--manifest", default=MANIFEST,
                    help="stimulus manifest (default: configs/manifest.json)")
    ap.add_argument("--out", default=None,
                    help="output JSONL (default: runs/results.jsonl, or "
                         "runs/probe.jsonl with --probe)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the request plan and one example request body; "
                         "make no requests and need no API key")
    ap.add_argument("--retries", type=int, default=8,
                    help="attempts per call; 429 is common on this gateway")
    ap.add_argument("--resume", action="store_true",
                    help="append, skipping (stimulus_id, rep) pairs already "
                         "recorded WITHOUT an error -- rerun until complete")
    ap.add_argument("--only", default=None,
                    help="comma-separated stimulus_ids to run (default: all). "
                         "Reps are interleaved across them, so coverage stays "
                         "balanced however early the run is cut short.")
    args = ap.parse_args()

    man = json.load(open(args.manifest, encoding="utf-8"))
    stimuli = man["stimuli"]
    if args.probe:
        stimuli = [s for s in stimuli if s["condition"] == "chart"]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        stimuli = [s for s in stimuli if s["stimulus_id"] in want]
        missing = want - {s["stimulus_id"] for s in stimuli}
        if missing:
            sys.exit(f"unknown stimulus_id(s): {sorted(missing)}")
        print(f"restricted to {len(stimuli)} stimuli: "
              f"{', '.join(s['stimulus_id'] for s in stimuli)}")
    out_path = check_out_path(args.out or os.path.join(
        REPO, "runs", "probe.jsonl" if args.probe else "results.jsonl"))

    if args.dry_run:
        print(f"DRY RUN -- no requests will be made")
        print(f"endpoint : {ENDPOINT}")
        print(f"model    : {args.model}")
        print(f"question : {man['probe'] if args.probe else man['question']}")
        print(f"stimuli  : {len(stimuli)}   reps: {args.reps}   "
              f"planned calls: {len(stimuli) * args.reps} "
              f"(each retried up to {args.retries}x on failure)")
        print(f"output   : {out_path}")
        for s in stimuli:
            print(f"  {s['stimulus_id']:<22} condition={s['condition']:<13} "
                  f"level={s['level']!s:<2} d_vis={s['d_vis']!s:<7} "
                  f"options={s['options']}")
        s = stimuli[0]
        state = json.loads(s["state_json"])
        if args.probe:
            body = {"model": args.model, "state": state, "questions": {
                "chart_consistent": {"type": "boolean",
                                     "instructions": man["probe"]}}}
        else:
            body = build_body(state, man["question"], s["options"].split("|"),
                              args.model)
        print(f"\nexample request body ({s['stimulus_id']}):")
        print(json.dumps(body, indent=2, ensure_ascii=False))
        return

    key = os.environ.get("AI_GATEWAY_API_KEY")
    if not key:
        sys.exit("set AI_GATEWAY_API_KEY")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    done = set()
    if args.resume and os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["stimulus_id"], r["rep"]))
        print(f"resume: {len(done)} calls already succeeded, skipping those")

    n = 0
    with open(out_path, "a" if args.resume else "w") as fout:
        for rep in range(args.reps):
            for s in stimuli:
                if (s["stimulus_id"], rep) in done:
                    continue
                state = json.loads(s["state_json"])
                options = s["options"].split("|")
                if args.probe:
                    resp = call_probe(state, man["probe"], key, args.model,
                                      args.retries)
                    ans = (resp.get("answers") or {}).get("chart_consistent", {})
                    rec = {"stimulus_id": s["stimulus_id"], "arm": s["arm"],
                           "level": s["level"], "d_vis": s["d_vis"], "rep": rep,
                           "p_consistent": ans.get("probability"),
                           "error": resp.get("_error")}
                else:
                    resp = call(state, man["question"], options, key,
                                args.model, args.retries)
                    ans = (resp.get("answers") or {}).get("larger_increase", {})
                    probs = ans.get("probabilities") or {}
                    conf = ans.get("confidence")
                    if conf is None:
                        conf = entropy_confidence(probs)
                    rec = {
                        "stimulus_id": s["stimulus_id"], "arm": s["arm"],
                        "condition": s["condition"], "level": s["level"],
                        "d_vis": s["d_vis"], "rep": rep,
                        "semantic_correct": s["semantic_correct"],
                        "bars_readable_answer": s["bars_readable_answer"],
                        "visually_favored": s["visually_favored"],
                        "choice": ans.get("choice"),
                        "probabilities": probs,
                        "confidence": conf,
                        "latency_s": resp.get("_latency_s"),
                        "error": resp.get("_error"),
                    }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n += 1
                mark = "!" if rec.get("error") else "."
                sys.stdout.write(mark)
                sys.stdout.flush()
    print(f"\n{n} calls -> {out_path}")

    errs = [json.loads(l) for l in open(out_path)]
    ok = {(r["stimulus_id"], r["rep"]) for r in errs if not r.get("error")}
    bad = [r for r in errs if r.get("error")
           and (r["stimulus_id"], r["rep"]) not in ok]
    if bad:
        print(f"WARNING: {len(bad)} failed. First: {bad[0]['error']}")


if __name__ == "__main__":
    main()
