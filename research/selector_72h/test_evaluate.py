"""Synthetic in-memory fixtures for the reference CLI."""
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.files = {"manifest": [], "base": [], "new": []}
        for lang in ("ar", "es", "en", "pt"):
            for i in range(3 if lang == "ar" else 2):
                number = len(self.files["manifest"])
                key = dict(request_id=str(number), lang=lang, prompt_sha256=f"{number:064x}",
                           group_id=lang + str(i > 0 if lang != "ar" else i == 2))
                self.files["manifest"].append(key)
                for arm in ("base", "new"):
                    self.files[arm].append(dict(**key, C=400, V=200 if lang == "ar" else 100,
                                                concurrency=8, repeat=0, valid=True, truncated=False,
                                                mode="forced", max_tokens=400, finish_reason="length"))
        self.files["new"][0]["V"] = self.files["new"][1]["V"] = 100
        self.args = dict(manifest="manifest", mode="forced", concurrency=8, repeat=0,
                         seed=72, draws=200)

        def reader(path, *args, **kwargs):
            return io.StringIO("".join(json.dumps(r)+"\n" for r in self.files[str(path)]))
        self.reader = patch.object(Path, "open", reader)
        self.reader.start()
        self.addCleanup(self.reader.stop)

    def score(self):
        return evaluate.evaluate("base", "new", **self.args)

    def test_request_order_and_language_weights(self):
        r = self.score()
        self.assertEqual(r["ar"]["groups"], 2)
        self.assertEqual(r["ar"]["contender"], 3)
        self.assertEqual(r["macro"]["baseline"], 3.5)
        self.assertEqual(r["macro"]["contender"], 3.75)
        self.assertAlmostEqual(r["macro"]["lift_pct"], 100/14)
        self.assertAlmostEqual(r["micro"]["baseline"], 3)
        self.assertAlmostEqual(r["micro"]["contender"], 3.6)
        self.assertEqual(r["macro"]["delta_ci95"], [0, .5])
        self.files["new"].reverse()
        self.files["manifest"].reverse()
        self.assertEqual(r, self.score())

    def test_paired_whole_clusters(self):
        # Opposite changes cancel within a cluster in every paired draw.
        # Independent arm resampling would also break the equality because
        # the second cluster has a different baseline MAL.
        self.files["new"][0]["V"] = 50
        self.files["new"][1]["V"] = 350
        for arm in ("base", "new"):
            self.files[arm][2]["V"] = 100
        for key in ("ar", "macro", "micro"):
            self.assertEqual(self.score()[key]["lift_pct_ci95"], [0, 0])

    def test_natural_independent_eos_and_cap(self):
        self.args["mode"] = "natural"
        for arm in ("base", "new"):
            for r in self.files[arm]:
                r.update(mode="natural", ignore_eos=False)
        self.files["new"][0].update(C=200, finish_reason="eos")
        r = self.score()
        self.assertEqual(r["ar"]["contender_capped"], 2)
        self.assertEqual(r["ar"]["baseline_capped"], 3)
        self.assertEqual(r["ar"]["contender"], 2.5)
        self.files["new"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            self.score()

    def test_bad_rows(self):
        row = self.files["new"][0]
        for field, bad in (("C", 399), ("C", 401), ("V", 0), ("V", True), ("V", 401),
                           ("C", 400.0), ("concurrency", 4), ("repeat", 1), ("mode", "natural"),
                           ("ignore_eos", False), ("valid", False), ("truncated", True),
                           ("finish_reason", "eos"), ("group_id", ""), ("lang", "de"),
                           ("request_id", "unknown"), ("prompt_sha256", "f"*64), ("max_tokens", 401)):
            with self.subTest(field=field, bad=bad), patch.dict(row, {field: bad}):
                with self.assertRaises(ValueError):
                    self.score()
        del row["V"]
        with self.assertRaises(ValueError):
            self.score()

    def test_manifest_rejects_shared_omissions_and_duplicates(self):
        for arm in ("base", "new"):
            self.files[arm].pop()
        with self.assertRaisesRegex(ValueError, "incomplete request set"):
            self.score()
        self.files["manifest"].pop()
        self.assertIsNone(self.score()["macro"]["delta_ci95"])
        for rows in self.files.values():
            rows.append(rows[-1])
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            self.score()

    def test_missing_language_and_cross_language_group(self):
        manifest = self.files["manifest"]
        with patch.dict(manifest[-1], group_id=manifest[0]["group_id"]):
            with self.assertRaisesRegex(ValueError, "cross-language"):
                self.score()
        del manifest[-2:]
        with self.assertRaisesRegex(ValueError, "cover"):
            self.score()

    def test_cli(self):
        argv = ["evaluate.py", "base", "new", "--manifest", "manifest", "--mode", "forced",
                "--concurrency", "8", "--repeat", "0", "--draws", "200"]
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()) as output:
            evaluate.main()
        self.assertEqual(json.loads(output.getvalue()), self.score())


if __name__ == "__main__":
    unittest.main()
