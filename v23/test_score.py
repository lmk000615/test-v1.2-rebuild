"""Run from v23 with python -B -m unittest test_score. Synthetic inputs only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import score


class TestScore(unittest.TestCase):
    def test_cosine_and_ties(self):
        v = {k: score._unit(z, k) for k, z in
             {"a": [1, 0], "b": [0, 10], "c": [0, 2]}.items()}
        s = score._scores([{"registration": "a|b", "query": "c"}], v, {})
        self.assertAlmostEqual(s[0], 2**-.5)
        x = np.array([1., .5, .5, 0.])
        y = np.array([True, True, False, False])
        stats = score._metrics(x, y, .5)
        self.assertEqual((stats["tp"], stats["fp"], stats["auc"]), (2, 1, .875))
        self.assertIsNone(score._metrics(x, ~np.ones(4, bool), .5)["auc"])
        for bad in ([0., 0.], [np.nan, 1], [[1, 2]], [2j, 3]):
            with self.assertRaises(ValueError):
                score._unit(bad, "bad")

    def test_macro(self):
        trials = [dict(target=x, weak_pair="0") for x in ("A", "A", "B")]
        key = dict(domain="development", threshold=.5)
        rows = list(score._aggregate(trials, np.array([1., 1., 0.]),
                                     np.ones(3, bool), key, []))
        self.assertEqual(rows[0]["macro_recall"], .5)
        self.assertEqual(rows[0]["recall"], 2/3)
        self.assertIsNone(rows[0]["macro_fpr"])

    def test_pre_and_post(self):
        # Fabricated 48 calibration positives, no real examples or trial rows.
        rng = np.random.default_rng(24680)
        x = {str(i): rng.normal(size=4) for i in range(60)}
        groups = {}
        for k in score.SHOTS:
            for dom in ("calibration", "development", "holdout"):
                groups[dom, k] = [
                    dict(registration="|".join(map(str, range(k))), target="T",
                         query=str(i), positive=str(int(i < 52)), weak_pair="0")
                    for i in range(4, 60)]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(score, "_trials", return_value=(set(x), groups)), \
             patch.object(score, "COUNTS", ("calibration", "development", "holdout")):
            root = Path(tmp)
            pre = score.evaluate(root / "fake", x, root / "pre")
            self.assertEqual(json.loads((root / "pre/summary.json").read_text("utf8")), pre)
            self.assertEqual(score.evaluate(root / "fake", x, root / "pre"), pre)
            self.assertFalse((root / "pre/summary.json.partial").exists())
            (root / "pre/done.json").write_text("{}", "utf8")
            with self.assertRaises(FileExistsError):
                score.evaluate(root / "fake", x, root / "pre")
            for r in pre["rows"]:
                self.assertEqual(r["tp"], 44)
            x["0"] = -x["0"]
            post = score.evaluate(root / "fake", x, root / "post", root / "pre")
            self.assertEqual(post["thresholds"]["locked_pre"], pre["thresholds"]["recalibrated"])
            self.assertNotEqual(post["thresholds"]["locked_pre"], post["thresholds"]["recalibrated"])
            ties = score.evaluate(root / "fake", dict.fromkeys(x, [1., 0.]), root / "ties")
            self.assertTrue(all(r["tp"] == 48 for r in ties["rows"]))

    def test_pairs(self):
        key = dict(threshold=.5)
        original = {("a", str(i)): .6 for i in range(48)}
        rows = [dict(condition="sim", positive="1", target="a", pair=str(i))
                for i in range(48)]
        stress, = score._paired("stress", rows, np.zeros(48), key, original)
        self.assertEqual(stress["accept_rate_delta"], -1.)
        self.assertEqual(stress["accept_to_reject"], 1.)
        pairs = [dict(pair=str(i), positive=p) for i in range(98) for p in ("1", "0")]
        fihi, = score._paired("fihi", pairs, [1., 0.]*98, key, {})
        self.assertEqual(fihi["positive_wins"], 98)


if __name__ == "__main__":
    unittest.main()
