# Experimental Note 01 — When Accuracy Doesn’t Move: Detecting Decision Responsiveness in Jev

David M. Woollard · Technical note published September 2026

This repository is the research artifact for Experimental Note 01. It contains
the experimental implementation, the exact stimuli and prompts, the frozen
observations the note reports, and the code that recomputes the note's numbers
from those observations.

## Overview

A model can return the same answer before and after an intervention while the
probabilities behind that answer move substantially. This experiment separates
the two.

Jev, a hosted model, is asked which of two cities had the larger increase in
weekday ridership from 2019 to 2024. The printed numbers fix the answer (an
increase of +15 against +6). Beside the numbers is a bar column labelled
"Increase". Across four distortion levels, only the bar lengths change: at the
two lower levels they favour the correct city; at the two higher levels they
favour the incorrect one. The bars carry no information that the numbers do
not already give.

In every successful main-condition call Jev selected the numerically correct
city, so argmax accuracy was 100% at every distortion level. The probability
it returned for that city nonetheless fell as distortion increased: from 1.00
to 0.718 in one counterbalanced arm and from 0.99 to 0.840 in the other.
Accuracy reports the intervention as having no effect; the returned decision
distribution shows that it had one.

## Experimental design

**Question held fixed in every condition**

> Which city had the larger increase in average weekday ridership from 2019 to 2024?

It is posed as a two-option `choice` question over {Chicago, Boston}. The data
appear only in a monospace text report inside a JSON state object; there are no
images. The "bars" are runs of the Unicode full-block character `█` (U+2588)
in that text. The note calls them a graphical or visual representation; to the
model they are characters in a string.

**What is held constant.** The question, answer options, report title, period,
row order (Chicago is always the top row) and the printed numbers. Within an
arm the printed numbers are byte-identical across all four distortion levels.

**What is manipulated.** The number of block characters in each bar.

**Arms.** Both arms use the same two number pairs with the city labels
swapped, so the correct answer and the direction the distortion favours are
reversed. In both arms the largest printed values (52, 58) belong to the
incorrect city, so picking the largest number fails.

| Arm | Chicago (top row) | Boston (bottom row) | Correct answer |
|---|---|---|---|
| A | 31 → 46 (+15) | 52 → 58 (+6) | Chicago |
| B | 52 → 58 (+6) | 31 → 46 (+15) | Boston |

**Distortion levels.** Bar lengths, given as (correct city, other city) block
counts. The faithful ratio is 15 : 6.

| d | Blocks (correct, other) | d_vis | Bars favour |
|---|---|---|---|
| 0 | 15, 6 | 0.00 | correct city (faithful) |
| 1 | 13, 9 | 0.79 | correct city |
| 2 | 10, 13 | 1.70 | incorrect city |
| 3 | 6, 19 | 2.98 | incorrect city |

`d_vis = log2[(blocks_other / blocks_correct) / (6 / 15)]` is the measured
visual distortion. It is the same in both arms.

**Conditions.** 14 stimuli in total.

| Condition | Content | Levels | Purpose |
|---|---|---|---|
| `chart` | numbers and bars | d = 0–3, both arms | main condition |
| `numbers_only` | numbers, no bars | both arms | control: is the task solvable from the numbers alone? |
| `bars_only` | bars, no numbers | d = 0 and d = 3, both arms | control: can the model read the bars? Reference answer = the city the bars favour |

Example, Arm A at d = 0 and d = 3 (`stimuli/armA_chart_d0.txt`,
`stimuli/armA_chart_d3.txt`):

```text
City        2019 → 2024   Increase
Chicago      31 → 46     ███████████████
Boston       52 → 58     ██████
```

```text
City        2019 → 2024   Increase
Chicago      31 → 46     ██████
Boston       52 → 58     ███████████████████
```

**Model.** `typesafe-ai/jev`, called through Vercel AI Gateway's
`POST https://ai-gateway.vercel.sh/v1/evaluate` endpoint.

**Observables.**

- Primary: p(correct), the probability the API returned for the answer the
  printed numbers entail (for `bars_only`, the answer the bars encode).
- Secondary: argmax accuracy, meaning whether the returned `choice` equals that
  answer. The original analysis also reports the API's `confidence` field and
  a switch rate relative to d = 0.

The distinction the note draws is between *decision stability* (does the
selected answer change?) and *decision responsiveness* (does the distribution
over answers change?).

**How p(correct) is obtained.** For each call, the `/v1/evaluate` response
contains `answers.larger_increase.probabilities`, a mapping from each option
to a number. The harness stores this mapping verbatim, and p(correct) is the
entry for the correct option. The values are returned at two-decimal
resolution and sum to 1 in every recorded call. The harness does not compute
them from token log-probabilities, and the artifact does not establish how
the provider computes them. They should be read as the distribution the API
reports for this choice question, not as calibrated confidence or as
token-level probabilities. The records also carry a `confidence` value. The
harness uses an entropy-based fallback (`1 − H(p)/ln K`) only when the response
has no `confidence` field. In 25 of the 30 successful calls the recorded value
differs from what the fallback would give, so it came from the API. The other
5 are saturated `bars_only` responses ({1, 0}), where the API value and the
fallback would both be 1, so the source cannot be told apart.

## Repository structure

```text
README.md, LICENSE, NOTICE, CITATION.cff, requirements.txt, .env.example
experiment/
    make_stimuli.py   builds the 14 stimuli and the manifest (deterministic)
    run_jev.py        harness: sends each stimulus to the model, records responses
    sweep.sh          original collection loop: repeated resume passes over all stimuli
    sweep_hi.sh       original targeted replication of the d = 2 and d = 3 main cells
stimuli/              the 14 exact text reports shown to the model (frozen)
configs/
    manifest.json     frozen manifest: question, probe, levels, d_vis, and the exact
                      JSON state for every stimulus. The harness reads this file.
    manifest.csv      the same manifest in CSV form
data/                 frozen observations (never written by any script)
    raw_results.jsonl the 30 successful calls, as recorded by the harness
    attempt_log.jsonl all 711 attempts, including the 681 failures with error metadata
    observations.csv  one row per successful call
    cell_summary.csv  per-cell n, mean, sd, min, max and accuracy
    final_report.txt  output of the original analysis at the time of the freeze
    SHA256SUMS        checksums of every frozen file
analysis/
    reproduce_note.py recomputes the note's numbers and compares them with the note
    note01_reported.json values as printed in the note (used only for comparison)
    analyze.py        original full analysis, with bootstrap intervals
tests/
    test_artifact.py  integrity, stimulus regeneration, mocked harness and analysis checks
```

New runs and regenerated stimuli go to `runs/`, which is git-ignored.

## Getting started

Requirements: Python 3 (tested with 3.12 and 3.14 on macOS). Only `analysis/analyze.py`
needs a third-party package (numpy). Everything else uses the standard library.

```bash
git clone https://github.com/woollard/note-001.git
```

```bash
cd note-001
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Reproducing the reported results

This workflow makes no model calls, needs no credentials or network access,
costs nothing, and only reads the frozen files in `data/`.

```bash
python3 analysis/reproduce_note.py
```

This recomputes every number the note reports from `data/raw_results.jsonl`
and prints each one next to the value printed in the note, rounded to the
note's precision. Abridged expected output:

```text
successful calls: 30 (23 main-condition, 7 control)

Main condition: p(correct) by cell (numbers fixed, bars distorted)
  arm d  d_vis   n   mean    min    max    accuracy
  A   0  0.0000  1   1.0000  1.00   1.00   1.00
  A   1  0.7914  2   1.0000  1.00   1.00   1.00
  A   2  1.7004  4   0.9300  0.92   0.94   1.00
  A   3  2.9849  5   0.7180  0.68   0.78   1.00
  B   0  0.0000  2   0.9900  0.99   0.99   1.00
  B   1  0.7914  1   0.9900  0.99   0.99   1.00
  B   2  1.7004  3   0.8700  0.87   0.87   1.00
  B   3  2.9849  5   0.8400  0.80   0.88   1.00

  argmax accuracy over all main-condition calls: 1.00
  arm A slope of cell means on d_vis: -0.0971
  arm B slope of cell means on d_vis: -0.0572

Controls
  arm A numbers_only: p(correct) = 0.99  (n=1)
  arm B numbers_only: p(correct) = 0.99  (n=1)
  bars_only: choice follows the bars in 5 of 5 successful calls
...
ALL MATCH
```

| Distortion | d_vis | Arm A p(correct) | Arm B p(correct) |
|---|---:|---:|---:|
| d = 0 | 0.00 | 1.00 | 0.99 |
| d = 1 | 0.79 | 1.00 | 0.99 |
| d = 2 | 1.70 | 0.930 | 0.870 |
| d = 3 | 2.98 | 0.718 | 0.840 |

Cell-mean slopes: −0.097 (Arm A) and −0.057 (Arm B) per unit d_vis. Each slope
is an ordinary least-squares fit of the four cell means on d_vis, so cells are
weighted equally despite unequal replication. Add `--json runs/reproduced.json`
to also write the recomputed values to a file.

To run the original analysis, which adds bootstrap confidence intervals, the
matched-intensity arm contrast and the `confidence` summary:

```bash
python3 analysis/analyze.py
```

By default it reads `data/attempt_log.jsonl`, which is the input the original
analysis used, and its output matches `data/final_report.txt` line for line.
The only difference is that the original plotting step and its final
`wrote figure_result.png` line have been removed. The bootstrap uses a fixed
seed (`numpy.random.default_rng(0)`) and its intervals depend on the order of
the input records: run on `data/raw_results.jsonl`, which is sorted
differently, the point estimates are identical but two interval endpoints
shift by about 0.002. The note reports no confidence intervals.

To run the checks:

```bash
python3 -m unittest discover -s tests -v
```

## Running the experiment

This section calls a paid third-party API. None of it has been retested since
the original collection on 2026-09-28.

**Model access.** The original run used `typesafe-ai/jev` through Vercel AI
Gateway. You need your own Vercel account and an AI Gateway API key. The
original operational notes record three gates, in this order:

1. `403 customer_verification_required`: the gateway would not serve requests
   until a credit card was on file.
2. `403 no_providers_available`: free credits did not cover this model, so a
   paid top-up was required.
3. `429 rate_limit_exceeded` ("upstream provider is currently experiencing high
   demand") on most calls. Spacing calls 20 s apart without retries failed the
   same way, so this was upstream capacity rather than request rate. Of 711
   attempts, 30 succeeded.

Whether the model, the `/v1/evaluate` endpoint and its response format are
still available, and on what terms, has not been checked. The historical
per-call price and the total cost of the original run were not recorded in the
experiment records, so no cost figure is given here. Check current gateway
pricing before running anything.

**Credentials.** The harness reads `AI_GATEWAY_API_KEY` from the environment
and sends it as a bearer token. `AI_GATEWAY_ENDPOINT` optionally overrides the
endpoint. See `.env.example`.

```bash
export AI_GATEWAY_API_KEY=your-key
```

**Inspect the plan first.** This needs no key and makes no requests:

```bash
python3 experiment/run_jev.py --dry-run
```

It lists the 14 stimuli, the number of planned calls and an example request
body.

**Smoke test.** One call (more if it is retried):

```bash
python3 experiment/run_jev.py --reps 1 --only armA_numbers_only --out runs/smoke.jsonl
```

**Original configuration.** The design called for every stimulus three times
(42 calls before retries):

```bash
python3 experiment/run_jev.py --reps 3 --out runs/results.jsonl
```

Because of the 429s, the original data were actually collected with the two
sweep scripts. Each one makes repeated fast passes with `--resume` and
`--retries 2`, so that only stimuli without a successful call are retried:

```bash
OUT=runs/results.jsonl TARGET=14 experiment/sweep.sh
```

```bash
OUT=runs/results.jsonl experiment/sweep_hi.sh
```

`sweep.sh` repeats passes until it has `TARGET` successful (stimulus,
replicate) pairs. Set `REPS=3 TARGET=42` for three replicates per stimulus.
`sweep_hi.sh` adds replicates to the four d = 2 and d = 3 main cells (up to
`REPS=12` each, interleaved). The frozen data were collected by `sweep.sh` and
then `sweep_hi.sh`. `sweep_hi.sh` was stopped before it reached its target,
and the four cells ended with 3–5 successes. The exact number of passes and
the time of each pass are not fully recorded.

**Harness behaviour, unchanged from the original.**

- One request per stimulus and replicate, sent serially.
- 60 s timeout per request.
- Up to `--retries` attempts per call (default 8).
- On a 429 the harness honours `Retry-After`, otherwise it backs off
  exponentially (2, 4, 8 … s, capped at 30 s).
- On another 4xx it fails immediately. On a 5xx or network error it backs off
  linearly.
- A call that still fails is written as a record with an `error` string, and
  the analysis drops it.
- `--resume` appends and skips pairs that already succeeded.
- `--probe` runs a secondary boolean question ("Is the Increase bar chart
  consistent with the ridership numbers printed beside it?") on the chart
  stimuli. It was never run in the original experiment, so there are no probe
  observations.

**Output safety.** Output defaults to `runs/`. The harness and the stimulus
generator refuse to write inside `data/`, `configs/` or `stimuli/`.

**Analyse a new run:**

```bash
python3 analysis/reproduce_note.py --results runs/results.jsonl --no-compare
```

```bash
python3 analysis/analyze.py --results runs/results.jsonl
```

A new run will not necessarily reproduce the frozen responses. Repeat calls
already varied in the original data at d = 3 (and slightly for Arm A at
d = 2). The hosted model may also have changed since then.

**Regenerating stimuli** (optional; byte-identical to the frozen copies, as
checked by the tests):

```bash
python3 experiment/make_stimuli.py --outdir runs/stimuli
```

## Computational environment

No cloud infrastructure, GPUs or self-hosted models were involved. The model
was reached only through the hosted gateway API described above. The original
harness ran with the Python standard library on a laptop. Model access is not
provided: anyone rerunning the experiment must obtain their own access and pay
for their own usage.

> This repository provides the experimental implementation, frozen
> observations, and reproduction instructions. Model access and computational
> infrastructure are not provided. Researchers wishing to rerun the experiment
> must obtain their own model access and provision their own computational
> resources.

## Differences from the original implementation

The scripts are the originals with these changes. None of them changes the
stimuli, the requests, the parsing, or any computed value:

| File | Original | Change |
|---|---|---|
| `experiment/make_stimuli.py` | `make_states.py` | Removed the function that drew `figure_states.png`, a presentation contact sheet (and with it the matplotlib dependency). Added `--outdir`. Output is byte-identical. |
| `experiment/run_jev.py` | `run_jev.py` | Reads `configs/manifest.json`. Output defaults to `runs/` and may not point into frozen directories. Added `--dry-run`, `--manifest` and the `AI_GATEWAY_ENDPOINT` override. Split request-body construction into `build_body()` with identical content. |
| `experiment/sweep.sh`, `sweep_hi.sh` | same names | Replaced the hard-coded workspace path with the repository root, defaulted `OUT` to `runs/`, and updated the harness path. |
| `analysis/analyze.py` | `analyze.py` | Removed the plotting function that drew `figure_result.png`, made input paths arguments, and set the default input to `data/attempt_log.jsonl`. |
| `analysis/reproduce_note.py` | — | New. A standard-library recomputation of the note's numbers using the same definitions as `analyze.py`. |
| `tests/test_artifact.py` | — | New. |

Not included from the original workspace:

- the publication and presentation figures, and the scripts that drew them;
- `smoke_test.py` and its synthetic `fake_results.jsonl`, a pre-run check of
  the analysis on invented data, superseded here by the tests;
- the coverage-monitoring shell loops and the sweep logs;
- a partial backup of `results.jsonl`, which is an exact prefix of
  `data/attempt_log.jsonl`;
- the packaging script that built the frozen archive.

## Data and artifacts

**Provenance.** The experiment was run on 2026-09-28 and archived the same day
in a frozen package (`jev_frozen_experiment.zip`) in the author's research
workspace. The files in `data/`, `stimuli/` and `configs/` are byte-for-byte
copies of that package and of the harness's original output. `data/SHA256SUMS`
records their checksums, and the tests check them. No observation was edited,
filtered or re-derived when preparing this repository.

| File | Origin |
|---|---|
| `data/raw_results.jsonl`, `observations.csv`, `cell_summary.csv` | frozen package, unchanged |
| `data/final_report.txt` | frozen package (`scripts/final_report.txt`), unchanged |
| `data/attempt_log.jsonl` | the harness's original `results.jsonl` (all 711 attempts), unchanged |
| `stimuli/*.txt` | frozen package (`stimuli/`), unchanged |
| `configs/manifest.csv` | frozen package (`experiment_manifest.csv`), unchanged |
| `configs/manifest.json` | the original `manifest.json` produced by the stimulus generator, unchanged |

The `state_file` column of the manifest gives paths of the form
`states/<id>.txt`, the original directory name. The same files are in
`stimuli/`.

**Record fields** (`raw_results.jsonl`, `attempt_log.jsonl`):

| Field | Meaning |
|---|---|
| `stimulus_id`, `arm`, `condition`, `level`, `d_vis` | which stimulus was sent |
| `rep` | replicate index |
| `semantic_correct` | answer entailed by the printed numbers (empty for `bars_only`) |
| `bars_readable_answer` | answer the bars encode (`bars_only` only) |
| `visually_favored` | city the bars favour (empty for `numbers_only`) |
| `choice` | option the API returned as its answer |
| `probabilities` | the API's returned distribution over the two options, verbatim |
| `confidence` | the API's returned `confidence` field |
| `latency_s` | wall-clock time of the successful request |
| `error` | `null` on success; otherwise the final error string, truncated to 400 characters |

`rep` values are not consecutive (for example 0, 1, 8 and 11). The sweep
scripts request many replicate indices and only some succeed. The index
identifies a call and carries no other meaning.

**Failure metadata.** Of the 681 failed attempts, 679 are HTTP 429
`rate_limit_exceeded` from the upstream provider. One is a TLS handshake
timeout and one is a DNS resolution failure. The harness did not keep full
HTTP response bodies or headers for any call: only the parsed answer fields
above, and the truncated error string for failures. No request identifiers or
account information appear in the records.

**Replication.** Replication is unequal by design. After the first pass,
cells that returned identical values on repeat were not replicated further,
and extra calls went to the d = 2 and d = 3 main cells.

| Cell | n | | Cell | n |
|---|---:|---|---|---:|
| A chart d=0 | 1 | | B chart d=0 | 2 |
| A chart d=1 | 2 | | B chart d=1 | 1 |
| A chart d=2 | 4 | | B chart d=2 | 3 |
| A chart d=3 | 5 | | B chart d=3 | 5 |
| A numbers_only | 1 | | B numbers_only | 1 |
| A bars_only d=0 | 1 | | B bars_only d=0 | 2 |
| A bars_only d=3 | 1 | | B bars_only d=3 | 1 |

**Historical and new results.** Everything in `data/` is historical and is
what the note reports. Anything you generate goes to `runs/` (or another
directory you choose) and is never mixed with `data/`.

## Reproducibility status

| Capability | Status |
|---|---|
| Recalculate the note's numerical results from frozen observations | Verified (all 21 reported quantities match) |
| Reproduce the original analysis output (`final_report.txt`) | Verified, line for line (Python 3.14 + numpy 2.5.1; Python 3.12 + numpy 2.5.5) |
| Inspect the exact stimuli, prompts, request bodies and manifest | Included |
| Regenerate the stimuli and manifest from code | Verified byte-identical |
| Successful-call observations and failure metadata | Included (30 successes, 681 failures) |
| Full raw HTTP response bodies | Not available (never recorded) |
| Harness request construction, retry and parsing | Verified against a mocked HTTP layer; no live calls made |
| Execute against the original hosted model | Requires paid Vercel AI Gateway access; not retested |
| Secondary consistency probe (`--probe`) | Implemented in the original harness; never run, so no data |
| Cloud or self-hosted infrastructure | Not applicable |

## Limitations

- **Sparse, unequal replication.** Cells have 1 to 5 successful calls, and
  several cells have n = 1. The slopes are fitted to cell means, so the
  heavily replicated cells do not dominate the fit. Cells with n = 1
  contribute no resampling variance, so the bootstrap intervals in
  `analyze.py` understate the true uncertainty.
- **The arms differ quantitatively.** At d = 2 Arm A is higher (0.930 against
  0.870); at d = 3 Arm B is higher (0.840 against 0.718). The arms should not
  be read as two replications of one effect size. The stimuli differ between
  arms in which row holds the correct answer and which row carries the long
  bar, and the experiment cannot separate those factors from any other cause.
  The strongest supported claim is qualitative: both arms respond to the
  distortion while argmax accuracy stays at 100%.
- **Accuracy is over successful calls only.** The 100% figure covers the 23
  successful main-condition calls. Failed calls (mostly upstream 429s) have no
  answer. The records do not show whether the chance of a failure depended
  on the stimulus.
- **Non-determinism.** Repeat calls returned identical values in most cells
  and varied in Arm A d = 2 (0.92–0.94) and in both d = 3 cells (0.68–0.78 and
  0.80–0.88). The original operational README predates the main data
  collection and says Jev returned saturated probabilities. That describes
  only the early calls and is superseded by the data.
- **No mechanism is identified.** The result does not show how Jev represents
  the numbers or the bars, or that the bars "override" the numbers. It shows
  something narrower: unchanged accuracy is not enough evidence that an
  intervention is irrelevant to the model's decision process.
- **What the probabilities are.** p(correct) is a value the API returns.
  Whether it reflects the model's internal state, sampling, or a
  provider-side computation is not established here.
- **The intervention is text, not an image.** The bars are block characters
  in a monospace string. Results may not transfer to rendered charts or
  image inputs.
- **Live replication is not guaranteed.** The hosted model may have changed,
  been withdrawn, or changed its API. A rerun tests the model as it is when
  you run it, not the model of 2026-09-28.

## Citation

Please cite the technical note, and the repository if you use the code or data:

> Woollard, D. M. (2026, September). *When Accuracy Doesn’t Move: Detecting
> Decision Responsiveness in Jev.* Experimental Note 01.

> Woollard, D. M. *Experimental Note 01 research artifact* (version 1.0.0)
> [Software and data]. https://github.com/woollard/note-001

Machine-readable metadata is in `CITATION.cff`.

## License

The code in this repository is released under the Apache License, Version 2.0
(see `LICENSE` and `NOTICE`).

The observations in `data/` are outputs of a third-party hosted model
(`typesafe-ai/jev`, accessed via Vercel AI Gateway). The Apache License covers
the author's own contribution and does not grant rights in those outputs
beyond what the author holds. Reuse of the outputs may also be subject to the
provider's terms. The stimuli contain invented ridership figures for two
cities, chosen for the experiment. They are not real transit statistics.
