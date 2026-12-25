"""Rebuild household10-v2 in 06_splits/test_v2. Reuse v1 without modifying it."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import sys
from uuid import uuid4
import wave
import zipfile

import numpy as np

from rebuild import check, dump_csv, pack, safe, sha, write
import rebuild_test as v1

SUB = Path("06_splits/test_v2")
SNAP = Path(__file__).with_name("household10-v2.zip")
DIGEST = "78e22b945f6538f1d6e702c6a1e1b981862278a301e20007932641dd5a3af317"


def table(buf):
    return list(csv.DictReader(io.StringIO(buf.decode("utf-8-sig"), newline="")))


def snapshot():
    buf = SNAP.read_bytes()
    check(sha(buf) == DIGEST, "household10-v2.zip SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        data = {k: z.read(k) for k in z.namelist()}
    sources = json.loads(data.pop("sources.json"))
    rows = table(data["test.csv"])
    check(len(rows) == len(sources["members"]) == 142, "real recordings")
    check(set(sources["members"]) == {r["audio_id"] for r in rows}, "source IDs")
    check(len(table(data["diagnostic.csv"])) == 45, "diagnostic size")
    return data, sources, rows


def waveform(buf, key):
    with wave.open(io.BytesIO(buf)) as w:
        check(w.getparams()[:4] == (1, 2, 16000, 64000), key)
        samples = np.frombuffer(w.readframes(64000), "<i2")
    check(len(samples) == 64000, key)
    return samples


def variants(r, parent):
    """Render the original order and edited order from the frozen sample indices."""
    check(sha(parent) == r["parent_sha256"], r["parent_query_id"])
    x = waveform(parent, r["parent_query_id"])
    parts = list(np.split(x, json.loads(r["cuts"])))
    n = int(r["fade_each_side"])
    fade = np.sin(np.linspace(0, np.pi / 2, n)) ** 2

    def glue(seq):
        segments = []
        for j, part in enumerate(seq):
            z = part.astype("d")
            if j:
                z[:n] *= fade
            if j + 1 < len(seq):
                z[-n:] *= fade[::-1]
            segments.append(np.rint(z).astype("<i2"))
        return pack(np.concatenate(segments).astype("<i2", copy=False))

    sham = glue(parts)
    fill = json.loads(r["fill"])
    if fill:
        # Mask uses one interval. Count uses two intervals of room tone.
        intervals = [fill] if isinstance(fill[0], int) else fill
        for j, (a, b) in enumerate(intervals, 1):
            check(0 <= a < b <= len(x) and b-a == len(parts[j]), r["edit_key"])
            parts[j] = x[a:b]
    order = json.loads(r["order"])
    check(sorted(order) == list(range(len(parts))), r["plan_id"])
    edit = glue([parts[i] for i in order])
    check(sha(sham) == r["sham_sha256"] and sha(edit) == r["edit_sha256"],
          f"Diagnostic SHA-256 mismatch for {r['plan_id']}, check requirements.txt")
    return sham, edit


def validate_tasks(data, rows):
    check(Counter(r["role"] for r in rows) ==
          {"enrollment": 50, "query": 50, "unknown": 42}, "role totals")
    ids = {r["audio_id"]: r for r in rows}
    gold = table(data["pairs.csv"])
    check(Counter(r["group"] for r in gold) == {
        "positive": 50, "hard": 50, "other_pattern": 400, "kitchen": 100,
        "near": 40, "appliance_extra": 93}, "real pair counts")
    check(len({(r["target"], r["query_id"]) for r in gold}) == 733, "repeated trials")
    targets = {r["sound_id"] for r in rows if r["role"] == "query"}
    check(len(targets) == 10, "target count")
    for r in gold:
        q = ids[r["query_id"]]
        check(q["role"] != "enrollment" and r["clip_path"] == q["clip_path"] and
              (r["label"] == "1") == (q["sound_id"] == r["target"]), r["query_id"])
    for k in (1, 3, 5):
        tasks = [json.loads(s) for s in data[f"{k}shot.jsonl"].splitlines()]
        check(len(tasks) == 10 and {t["target"] for t in tasks} == targets, k)
        for t in tasks:
            tid = t["target"]
            pool = [r["audio_id"] for r in rows if r["role"] == "enrollment" and r["sound_id"] == tid]
            check(t["k"] == k and t["enrollment"] == pool[:k], tid)
            pairs = [p for p in gold if p["target"] == tid]
            check(sum(p["panel_microwave"] == "1" for p in pairs) == 10 and
                  sum(p["group"] == "near" for p in pairs) == 4, tid)
            for part, groups in (
                ("positive_queries", {"positive"}),
                ("hard_negative_queries", {"hard"}),
                ("other_negative_queries", {"other_pattern", "kitchen", "near", "appliance_extra"}),
            ):
                expected = [p["query_id"] for p in pairs if p["group"] in groups]
                check(sorted(t[part]) == sorted(expected), f"{tid} {part}")
    diag = table(data["diagnostic.csv"])
    check(Counter(r["operation"] for r in diag) ==
          {"shuffle": 15, "count": 5, "gap": 5, "mask": 20}, "diagnostic counts")
    for r in diag:
        p = ids[r["parent_query_id"]]
        check(p["sound_id"] == r["target"] and p["role"] == "query" and
              p["clip_path"] == r["parent_path"] and r["main_score"] == "0", r["plan_id"])


def verify(root, data, rows):
    dest = root / SUB
    for name, body in data.items():
        check(safe(dest, name).read_bytes() == body, name)
    expected = json.loads(data["verification.json"])["sha256"]
    actual = {p.relative_to(root).as_posix() for p in dest.rglob("*") if p.suffix.lower() == ".wav"}
    check(len(expected) == 232 and set(expected) == actual, "Extra or missing WAV files")
    pcm = {r["clip_path"]: r["pcm_sha256"] for r in rows}
    for name, digest in expected.items():
        buf = safe(root, name).read_bytes()
        check(sha(buf) == digest, name)
        x = waveform(buf, name)
        if name in pcm:
            check(sha(x.tobytes()) == pcm[name], name)
    validate_tasks(data, rows)
    print("PASS household10-v2 | 232 WAVs | 142 real + 45 edits + 45 controls | "
          "10 targets | 733 real trials per K | 30 tasks")
    print(dest)


def build(root, data, rows, found):
    dest = root / SUB
    files = {safe(dest, name): body for name, body in data.items()}
    for r in rows:
        files[safe(root, r["clip_path"])] = v1.clip(r, found)
    for r in table(data["diagnostic.csv"]):
        parent = files[safe(root, r["parent_path"])]
        sham, edit = variants(r, parent)
        files[safe(root, r["sham_path"])] = sham
        files[safe(root, r["edit_path"])] = edit

    # Preflight every path before creating any output, including partial retries.
    for path, body in files.items():
        check(path.resolve() == path and path.is_relative_to(dest), path)
        if path.exists():
            check(path.is_file() and path.read_bytes() == body, f"Refusing to replace {path}")
    for p in dest.rglob("*"):
        check(p.suffix.lower() != ".wav" or p in files, f"Extra WAV: {p}")
    for path, body in files.items():
        if not path.exists():
            write(path, body)
    verify(root, data, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["scan", "build", "verify"])
    p.add_argument("--out", type=Path, required=True, help="v1.2 root, not the split directory")
    p.add_argument("--roots", type=Path, nargs="+", default=[], help="local source or clip directories")
    p.add_argument("--download", action="store_true", help="fetch only missing public sources from Zenodo")
    p.add_argument("--cache", type=Path, help="reuse a Zenodo download cache outside --out")
    args = p.parse_args()
    root = args.out.resolve()
    check(root.name != "06_splits" and root.parts[-2:] not in (SUB.parts, v1.SUB.parts),
          "Pass the v1.2 root to --out")
    if args.download and args.command != "build":
        p.error("--download is only valid with build")
    data, sources, rows = snapshot()
    if args.command == "verify":
        verify(root, data, rows)
        return 0
    cache = (args.cache or root.with_name(root.name + ".household10-cache")).resolve()
    if args.download:
        check(not cache.is_relative_to(root), "Keep the download cache outside --out")
    inputs = [d for d in (root/v1.SUB, root/SUB, cache) if d.is_dir()] + args.roots
    found = v1.local_sources(inputs, sources, rows)
    print("Matched locally:", len(rows)-len(v1.missing(rows, found)), "of 142", flush=True)
    if args.download:
        v1.download(cache, sources, rows, found)
    absent = v1.missing(rows, found)
    if absent:
        report = root.with_name(root.name + ".test_v2.missing.csv")
        if report.exists():
            report = root.with_name(root.name + f".test_v2.{uuid4().hex[:8]}.missing.csv")
        report.parent.mkdir(parents=True, exist_ok=True)
        dump_csv(report, absent, ["audio_id", "dataset", "source", "source_sha256", "clip_sha256"])
        print("Missing:", len(absent), "see", report, "and retry with --roots or --download")
        return 2
    if args.command == "build":
        build(root, data, rows, found)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, wave.Error) as exc:
        sys.exit(str(exc))
