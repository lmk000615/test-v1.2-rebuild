import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import rebuild
import rebuild_test as v1
import rebuild_test_v2 as v2


class HouseholdV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.src, cls.rows = v2.snapshot()

    def test_snapshot_and_sources(self):
        self.assertEqual(set(self.data), {"test.csv", "pairs.csv", "diagnostic.csv",
                         "README.md", "试听.html", "verification.json", "score_pairs.py",
                         "1shot.jsonl", "3shot.jsonl", "5shot.jsonl"})
        self.assertEqual(len({r["source_sha256"] for r in self.rows}), 142)
        self.assertTrue(all(r["heard_full"] == "1" and r["review_note"] for r in self.rows))
        self.assertEqual(len({x[1] for x in self.src["members"].values()}), 142)
        for name, path, offset, compressed, size in self.src["members"].values():
            arc = self.src["archives"][name]
            self.assertTrue(arc["url"].startswith("https://zenodo.org/api/records/"))
            self.assertLess(offset + compressed, arc["size"])
            self.assertTrue(size > 0 and path.endswith(".wav"))
        snapshot = rebuild.snapshot("full")
        hashes = {r[k] for r in rebuild.records(snapshot, "final_labels")
                  for k in ("pcm_sha256", "raw_sha256", "clip_sha256")}
        hashes.update(r["SHA256"] for r in rebuild.records(snapshot, "opensource_sources"))
        self.assertFalse(hashes & {r[k] for r in self.rows
                                   for k in ("pcm_sha256", "source_sha256", "clip_sha256")})

    def test_upgrade_and_shots(self):
        v2.validate_tasks(self.data, self.rows)
        data, _, old = v1.snapshot()
        clips = {r["clip_sha256"]: None for r in old}
        missing = v1.missing(self.rows, clips)
        self.assertEqual(len(missing), 32)
        self.assertTrue(all(r["version"] == "v2" for r in missing))
        ids = {r["audio_id"]: r["clip_sha256"] for r in self.rows}
        self.assertTrue(all(ids[r["audio_id"]] == r["clip_sha256"] for r in old))
        for k in (1, 3, 5):
            name = f"{k}shot.jsonl"
            for a, b in zip(data[name].splitlines(), self.data[name].splitlines(), strict=True):
                old_task, new_task = json.loads(a), json.loads(b)
                for field in ("target", "enrollment", "positive_queries", "hard_negative_queries"):
                    self.assertEqual(old_task[field], new_task[field])
                self.assertEqual(old_task["other_negative_queries"],
                                 new_task["other_negative_queries"][:50])

    def test_diagnostics_isolated_from_real_trials(self):
        mapping = json.loads(self.data["verification.json"])["sha256"]
        paths = {r["clip_path"]: r["clip_sha256"] for r in self.rows}
        diag = v2.table(self.data["diagnostic.csv"])
        self.assertEqual(len({r["parent_query_id"] for r in diag}), 20)
        for r in diag:
            self.assertEqual(paths[r["parent_path"]], r["parent_sha256"])
            for tag in ("edit", "sham"):
                self.assertNotIn(r[tag+"_path"], paths)
                self.assertTrue(r[tag+"_note"] and r[tag+"_heard_seconds"] == "4")
                paths[r[tag+"_path"]] = r[tag+"_sha256"]
        self.assertEqual(paths, mapping)
        self.assertEqual(len(set(mapping.values())), 232)

    def test_render_and_validate(self):
        parent = rebuild.pack(np.arange(64000, dtype="<i2"))
        x = v2.waveform(parent, "parent")
        # With one fade sample each side, only the cut edges are set to zero.
        sham = x.copy()
        sham[31999:32001] = 0
        edit = np.roll(x, 32000)
        edit[31999:32001] = 0
        a, b = rebuild.pack(sham), rebuild.pack(edit)
        row = dict(parent_query_id="p", parent_sha256=rebuild.sha(parent), cuts="[32000]",
                   fade_each_side="1", order="[1, 0]", fill="[]", plan_id="demo",
                   sham_sha256=rebuild.sha(a), edit_sha256=rebuild.sha(b))
        self.assertEqual(v2.variants(row, parent), (a, b))
        with self.assertRaises(ValueError):
            v2.variants(row, b)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / v2.SUB
            dest.mkdir(parents=True)
            existing = dest / "test.csv"
            existing.write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError, "Refusing to replace"):
                v2.build(root, {"test.csv": b"other", "diagnostic.csv": b"header\n"}, [], {})
            self.assertEqual(existing.read_bytes(), b"preserve")
            self.assertFalse((dest / "diagnostic.csv").exists())


if __name__ == "__main__":
    unittest.main()
