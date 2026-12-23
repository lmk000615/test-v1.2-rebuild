import tempfile
import unittest
from rebuild import Path, match, records, sha, snapshot


class SnapshotTests(unittest.TestCase):
    def test_snapshots(self):
        base, full = snapshot("base"), snapshot("full")
        for name, data in base.items():
            if name.startswith(("06_splits/validation/", "06_splits/test/")):
                self.assertEqual(full[name], data)
        old = records(base, "final_labels")
        new = records(full, "final_labels")
        self.assertEqual((len(old), len(new)), (12671, 15896))
        self.assertEqual(old, new[:len(old)])
        self.assertTrue(all(r["split"] in ("train", "excluded") for r in new[len(old):]))
        self.assertFalse(any(n.lower().endswith((".wav", ".txt")) for n in full))

    def test_renamed_files(self):
        row = dict(audio_id="example", pack="80%", raw_sha256=sha(b"wave"), txt_sha256=sha(b"text"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root/"任意目录"
            sub.mkdir()
            (sub/"renamed.WAV").write_bytes(b"wave")
            (root/"other.txt").write_bytes(b"text")
            self.assertFalse(match([root], [row], {})[1])
            (root/"other.txt").write_bytes(b"changed")
            self.assertEqual(match([root], [row], {})[1][0]["file"], "txt")

