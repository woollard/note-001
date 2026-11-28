"""
Lightweight checks for the Note 01 artifact. Standard library unittest; the
analyze.py check additionally needs numpy and is skipped without it.

    python3 -m unittest discover -s tests -v

No test makes a network request: the runner is exercised against a mocked
HTTP layer that returns responses shaped like the recorded ones.
"""
import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, os.path.join(REPO, "experiment"))
sys.path.insert(0, os.path.join(REPO, "analysis"))

import run_jev          # noqa: E402
import reproduce_note   # noqa: E402


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_jsonl(path):
    return [json.loads(l) for l in read_text(path).splitlines()]


class FrozenArtifacts(unittest.TestCase):
    def test_checksums(self):
        """Frozen observations, configs and stimuli are byte-identical to the
        archive they were copied from."""
        for line in read_text(os.path.join(REPO, "data", "SHA256SUMS")).splitlines():
            digest, path = line.split(maxsplit=1)
            path = path.strip()
            with open(os.path.join(REPO, path), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), digest, path)

    def test_raw_results_are_the_successful_attempts(self):
        attempts = read_jsonl(os.path.join(REPO, "data", "attempt_log.jsonl"))
        raw = read_jsonl(os.path.join(REPO, "data", "raw_results.jsonl"))
        ok = [r for r in attempts if not r.get("error")]
        self.assertEqual(len(attempts), 711)
        self.assertEqual(len(ok), 30)
        key = lambda r: (r["stimulus_id"], r["rep"])
        self.assertEqual(sorted(map(key, ok)), sorted(map(key, raw)))
        by_key = {key(r): r for r in ok}
        for r in raw:
            self.assertEqual(r, by_key[key(r)])

    def test_observations_csv_matches_raw_results(self):
        raw = {(r["stimulus_id"], r["rep"]): r for r in
               read_jsonl(os.path.join(REPO, "data", "raw_results.jsonl"))}
        rows = list(csv.DictReader(io.StringIO(
            read_text(os.path.join(REPO, "data", "observations.csv")))))
        self.assertEqual(len(rows), 30)
        for row in rows:
            r = raw[(row["stimulus_id"], int(row["replicate"]))]
            ref = r["semantic_correct"] or r["bars_readable_answer"]
            self.assertEqual(row["correct_answer"], ref)
            self.assertEqual(row["selected_answer"], r["choice"])
            self.assertAlmostEqual(float(row["p_correct"]), r["probabilities"][ref])


class Stimuli(unittest.TestCase):
    def test_regeneration_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,
                            os.path.join(REPO, "experiment", "make_stimuli.py"),
                            "--outdir", tmp], check=True, capture_output=True)
            for name in ("manifest.json", "manifest.csv"):
                with open(os.path.join(tmp, name), "rb") as a, \
                     open(os.path.join(REPO, "configs", name), "rb") as b:
                    self.assertEqual(a.read(), b.read(), name)
            frozen = sorted(os.listdir(os.path.join(REPO, "stimuli")))
            self.assertEqual(sorted(os.listdir(os.path.join(tmp, "states"))), frozen)
            self.assertEqual(len(frozen), 14)
            for name in frozen:
                with open(os.path.join(tmp, "states", name), "rb") as a, \
                     open(os.path.join(REPO, "stimuli", name), "rb") as b:
                    self.assertEqual(a.read(), b.read(), name)

    def test_refuses_frozen_outdir(self):
        p = subprocess.run([sys.executable,
                            os.path.join(REPO, "experiment", "make_stimuli.py"),
                            "--outdir", os.path.join(REPO, "stimuli")],
                           capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)

    def test_numbers_fixed_within_arm(self):
        """Printed values are identical across distortion levels; only bars change."""
        for arm in ("A", "B"):
            texts = [read_text(os.path.join(REPO, "stimuli", f"arm{arm}_chart_d{d}.txt"))
                     for d in range(4)]
            stripped = {t.replace("█", "").rstrip() for t in texts}
            stripped = {"\n".join(l.rstrip() for l in t.splitlines()) for t in stripped}
            self.assertEqual(len(stripped), 1, arm)


class Runner(unittest.TestCase):
    """Exercise run_jev.py with the HTTP layer mocked out."""

    def _response(self, probs, confidence):
        body = json.dumps({"answers": {"larger_increase": {
            "choice": max(probs, key=probs.get), "probabilities": probs,
            "confidence": confidence}}}).encode()
        resp = mock.MagicMock()
        resp.read.return_value = body
        resp.__enter__.return_value = resp
        return resp

    def test_request_body(self):
        man = json.loads(read_text(os.path.join(REPO, "configs", "manifest.json")))
        s = man["stimuli"][0]
        body = run_jev.build_body(json.loads(s["state_json"]), man["question"],
                                  s["options"].split("|"))
        self.assertEqual(body["model"], "typesafe-ai/jev")
        q = body["questions"]["larger_increase"]
        self.assertEqual(q["type"], "choice")
        self.assertEqual(q["criteria"], {"Chicago": "Chicago had the larger increase",
                                         "Boston": "Boston had the larger increase"})
        self.assertEqual(set(body["state"]), {"report_title", "period", "report"})

    def test_end_to_end_with_mock_and_retry(self):
        import urllib.error
        err = urllib.error.HTTPError(run_jev.ENDPOINT, 429, "Too Many Requests",
                                     {}, io.BytesIO(b'{"error":"busy"}'))
        ok = self._response({"Chicago": 0.93, "Boston": 0.07}, 0.86)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "results.jsonl")
            argv = ["run_jev.py", "--reps", "1", "--only", "armA_chart_d2",
                    "--out", out]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"AI_GATEWAY_API_KEY": "test-not-a-key"}), \
                 mock.patch("urllib.request.urlopen", side_effect=[err, ok]) as uo, \
                 mock.patch("time.sleep"), \
                 contextlib.redirect_stdout(io.StringIO()):
                run_jev.main()
            self.assertEqual(uo.call_count, 2)
            req = uo.call_args[0][0]
            self.assertEqual(req.get_header("Authorization"), "Bearer test-not-a-key")
            recs = read_jsonl(out)
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertIsNone(r["error"])
        self.assertEqual(r["choice"], "Chicago")
        self.assertEqual(r["probabilities"], {"Chicago": 0.93, "Boston": 0.07})
        self.assertEqual(r["confidence"], 0.86)
        self.assertEqual(r["semantic_correct"], "Chicago")
        # record has exactly the fields of the frozen records
        frozen = read_jsonl(os.path.join(REPO, "data", "raw_results.jsonl"))[0]
        self.assertEqual(set(r), set(frozen))

    def test_refuses_to_write_into_frozen_dirs(self):
        for d in ("data", "configs", "stimuli"):
            with self.assertRaises(SystemExit):
                run_jev.check_out_path(os.path.join(REPO, d, "results.jsonl"))

    def test_dry_run_needs_no_key_and_makes_no_request(self):
        env = {k: v for k, v in os.environ.items() if k != "AI_GATEWAY_API_KEY"}
        with mock.patch.object(sys, "argv", ["run_jev.py", "--dry-run"]), \
             mock.patch.dict(os.environ, env, clear=True), \
             mock.patch("urllib.request.urlopen") as uo, \
             contextlib.redirect_stdout(io.StringIO()) as buf:
            run_jev.main()
        uo.assert_not_called()
        self.assertIn("planned calls: 42", buf.getvalue())


class Analysis(unittest.TestCase):
    def test_reproduce_note_matches(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            status = reproduce_note.main([])
        self.assertEqual(status, 0, buf.getvalue())
        self.assertIn("ALL MATCH", buf.getvalue())

    def test_analyze_reproduces_frozen_report(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        p = subprocess.run([sys.executable, os.path.join(REPO, "analysis", "analyze.py")],
                           capture_output=True, text=True, check=True)
        frozen = read_text(os.path.join(REPO, "data", "final_report.txt"))
        # The frozen report ends with the original plot step's message; the
        # public analyze.py has no plot step. Everything else must match.
        expected = frozen.replace("\nwrote figure_result.png\n", "")
        self.assertEqual(p.stdout, expected)


if __name__ == "__main__":
    unittest.main()
