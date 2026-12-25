import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import rebuild
import rebuild_test as ht


class HouseholdTests(unittest.TestCase):
    def test_isolated_frozen_metadata(self):
        data, src, rows = ht.snapshot()
        self.assertEqual(len(rows), 110)
        self.assertEqual({r["role"] for r in rows}, {"enrollment","query","unknown"})
        self.assertEqual(len({r["source_sha256"] for r in rows}), 110)
        self.assertTrue(all(r["heard_full"] == "1" and r["review_note"] for r in rows))
        self.assertTrue(all(Path(k).suffix in (".csv",".json",".jsonl",".md",".html") for k in data))
        self.assertEqual(len(src["archives"]), 3)
        self.assertEqual(len({e[1] for e in src["members"].values()}), 110)
        original = rebuild.snapshot("full")
        self.assertEqual(original["06_splits/test/reserved.csv"], data["reserved.csv"])
        old = rebuild.records(original, "final_labels")
        hashes = {r[k] for r in old for k in ("pcm_sha256","raw_sha256","clip_sha256")}
        hashes.update(r["SHA256"] for r in rebuild.records(original, "opensource_sources"))
        self.assertFalse(hashes & {r[k] for r in rows for k in ("source_sha256","pcm_sha256","clip_sha256")})

    def test_shots(self):
        data, _, rows = ht.snapshot()
        gold = {}
        for k in (5,3,1):
            tasks = [json.loads(s) for s in data[f"{k}shot.jsonl"].splitlines()]
            self.assertEqual(len(tasks), 10)
            for t in tasks:
                target = t["target"]
                base = gold.setdefault(target, t)
                self.assertEqual(t["enrollment"], base["enrollment"][:k])
                parts = ("positive_queries","hard_negative_queries","other_negative_queries")
                self.assertEqual([t[p] for p in parts], [base[p] for p in parts])
                queries = [a for p in parts for a in t[p]]
                self.assertEqual(len(queries), 60)
                self.assertEqual(set(queries), {r["audio_id"] for r in rows if r["role"] != "enrollment"})
                self.assertFalse(set(queries) & set(t["enrollment"]))
        self.assertEqual(len(gold), 10)

    def test_extract_partial_zip(self):
        for codec in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf,"w",compression=codec) as z:
                z.writestr("first", b"prefix")
                z.writestr("audio/item", b"test" * 64)
                item = z.getinfo("audio/item")
            body = buf.getvalue()[item.header_offset:]
            self.assertEqual(ht.extract(body, 0, item.filename, item.compress_size, 256), b"test"*64)
            with self.assertRaises(ValueError):
                ht.extract(body, 0, "different", item.compress_size, 256)

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / ht.SUB
            dest.mkdir(parents=True)
            file = dest / "reserved.csv"
            file.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                ht.build(root, {"test.csv":b"other", "reserved.csv":b"replace"}, [], {})
            self.assertEqual(file.read_bytes(), b"keep")
            self.assertFalse((dest/"test.csv").exists())


if __name__ == "__main__":
    unittest.main()
