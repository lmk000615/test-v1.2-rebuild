"""Reproduce household10-v1 under a new or existing v1.2 root. No training data needed."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import urllib.request
import wave
import zipfile
import zlib
from collections import Counter

import numpy as np

from rebuild import check, dump_csv, pack, safe, sha, write

SNAP = Path(__file__).with_name("household10.zip")
DIGEST = "c84367dcc5e8afd6360f704f8b79ae25fda5b9364ff1dc95b7a740f37d518de9"
SUB = Path("06_splits/test")


def snapshot():
    buf = SNAP.read_bytes()
    check(sha(buf) == DIGEST, "household10.zip SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        data = {name: z.read(name) for name in z.namelist()}
    sources = json.loads(data.pop("sources.json"))
    rows = list(csv.DictReader(io.StringIO(data["test.csv"].decode("utf-8-sig"))))
    check(len(rows) == len(sources["members"]) == 110, "test size")
    check(set(sources["members"]) == {r["audio_id"] for r in rows}, "source IDs")
    for name, digest in json.loads(data["verification.json"])["sha256"].items():
        check(sha(data[name]) == digest, name)
    return data, sources, rows


def local_sources(roots, sources, rows):
    # Content matching also accepts renamed files and already verified 4 s clips.
    needed = {r[k] for r in rows for k in ("source_sha256", "clip_sha256")}
    sizes = {m[4] for m in sources["members"].values()} | {128044}
    found = {}
    for root in roots:
        check(root.is_dir(), f"Missing input directory: {root}")
        for folder, _, names in os.walk(root):
            for name in names:
                p = Path(folder) / name
                if p.suffix.lower() != ".wav" or p.is_symlink():
                    continue
                if p.stat().st_size in sizes:
                    buf = p.read_bytes()
                    digest = sha(buf)
                    if digest in needed:
                        found.setdefault(digest, buf)
    return found


def blocks(members):
    # Coalesce adjacent ZIP entries. The small surplus covers each local ZIP header.
    grouped = []
    for name, member, offset, compressed, size in sorted(members, key=lambda m:(m[0], m[2])):
        end = offset + compressed + 1024
        if (grouped and grouped[-1][0] == name and offset <= grouped[-1][2] + 64000
                and end - grouped[-1][1] <= 4_000_000):
            grouped[-1][2] = end
        else:
            grouped.append([name, offset, end, []])
        grouped[-1][3].append((member, offset, compressed, size))
    return grouped


def fetch(archive, start, end):
    size = archive["size"]
    end = min(end, size)
    req = urllib.request.Request(archive["url"], headers={
        "Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity",
        "User-Agent": "household10-rebuild/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as res:
                check(res.status == 206 and res.headers.get("Content-Range") ==
                      f"bytes {start}-{end-1}/{size}", "Zenodo did not return the requested range")
                buf = res.read(end-start+1)
                check(len(buf) == end-start, "Incomplete download")
                return buf
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt+1))


def extract(buf, pos, name, csize, size):
    check(buf[pos:pos+4] == b"PK\x03\x04", "Unexpected ZIP header")
    method, = struct.unpack_from("<H", buf, pos+8)
    n, extra = struct.unpack_from("<HH", buf, pos+26)
    check(buf[pos+30:pos+30+n] == name.encode() and method in (0, 8), name)
    begin = pos + 30 + n + extra
    body = buf[begin:begin+csize]
    check(len(body) == csize, name)
    if method == 8:
        body = zlib.decompress(body, -15)
    check(len(body) == size, name)
    return body


def missing(rows, found):
    return [r for r in rows if r["source_sha256"] not in found and r["clip_sha256"] not in found]


def download(cache, sources, rows, found):
    cache.mkdir(parents=True, exist_ok=True)
    todo = missing(rows, found)
    tasks = blocks(sources["members"][r["audio_id"]] for r in todo)
    hashes = {sources["members"][r["audio_id"]][1]:r["source_sha256"] for r in todo}
    for i, (name, start, end, entries) in enumerate(tasks, 1):
        print(f"Zenodo {i}/{len(tasks)} {name} ({len(entries)} files)", flush=True)
        try:
            buf = fetch(sources["archives"][name], start, end)
            for member, offset, csize, size in entries:
                body = extract(buf, offset-start, member, csize, size)
                digest = sha(body)
                check(digest == hashes[member], f"Source SHA-256 mismatch: {member}")
                write(cache / (digest+".wav"), body)
                found[digest] = body
        except (OSError, ValueError, zlib.error, struct.error) as exc:
            print("Download stopped:", exc, file=sys.stderr)
            break


def clip(row, found):
    digest = row["clip_sha256"]
    if digest in found:
        return found[digest]
    from scipy.signal import resample_poly
    with wave.open(io.BytesIO(found[row["source_sha256"]])) as w:
        check(w.getsampwidth() == 2 and w.getnchannels() == 1, row["source"])
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("f")
        rate = w.getframerate()
    # Resample the whole parent recording before applying the frozen 16 kHz bounds.
    m = math.gcd(rate, 16000)
    y = resample_poly(x, 16000//m, rate//m)
    y = np.clip(np.rint(y), -32768, 32767).astype("<i2")
    buf = pack(y[int(row["clip_start"]):int(row["clip_end"])])
    check(sha(buf) == digest, row["audio_id"]+" resampling mismatch, check requirements.txt")
    return buf


def verify(root, data, rows):
    dest = root / SUB
    for name, body in data.items():
        check(safe(dest, name).read_bytes() == body, name)
    check({p for p in dest.rglob("*") if p.suffix.lower() == ".wav"} ==
          {safe(root, r["clip_path"]) for r in rows}, "Extra or missing test WAVs")
    for r in rows:
        buf = safe(root, r["clip_path"]).read_bytes()
        check(sha(buf) == r["clip_sha256"], r["audio_id"])
        with wave.open(io.BytesIO(buf)) as w:
            check(w.getparams()[:4] == (1, 2, 16000, 64000), r["audio_id"])
            check(sha(w.readframes(64000)) == r["pcm_sha256"], r["audio_id"])
    check(Counter(r["role"] for r in rows) ==
          {"enrollment":50, "query":50, "unknown":10}, "role totals")
    targets = {r["sound_id"] for r in rows if r["role"] == "query"}
    queries = {r["audio_id"] for r in rows if r["role"] != "enrollment"}
    for k in (1, 3, 5):
        tasks = [json.loads(s) for s in data[f"{k}shot.jsonl"].splitlines()]
        check(len(tasks) == len(targets) == 10 and {t["target"] for t in tasks} == targets, k)
        for t in tasks:
            s = t["target"]
            pool = [r["audio_id"] for r in rows if r["sound_id"] == s and r["role"] == "enrollment"]
            pos, hard, other = (t[key+"_queries"] for key in ("positive","hard_negative","other_negative"))
            check(t["k"] == k and t["enrollment"] == pool[:k] and not set(pool) & queries, s)
            check(set(pos) == {r["audio_id"] for r in rows if r["sound_id"] == s and r["role"] == "query"}, s)
            check([len(pos),len(hard),len(other)] == [5,5,50] and set(pos+hard+other) == queries, s)
    print("PASS household10-v1 | 110 WAVs | 10 targets | 50 enrollment + 50 queries + 10 unknown | 30 tasks")
    print(dest)


def build(root, data, rows, found):
    # Prepare all bytes and check existing paths before writing. Keep reserved.csv intact.
    files = {safe(root / SUB, name):body for name, body in data.items()}
    for r in rows:
        path = safe(root, r["clip_path"])
        check(path.is_relative_to(root / SUB), path)
        files[path] = clip(r, found)
    for path, body in files.items():
        check(path.resolve().is_relative_to(root) and not path.is_symlink(), path)
        if path.exists():
            check(path.is_file() and path.read_bytes() == body, f"Refusing to replace {path}")
    for path in (root / SUB).rglob("*"):
        check(path.suffix.lower() != ".wav" or path in files, f"Extra WAV: {path}")
    for path, body in files.items():
        if not path.exists():
            write(path, body)
    verify(root, data, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["scan", "build", "verify"])
    p.add_argument("--out", type=Path, required=True, help="v1.2 root, not 06_splits/test")
    p.add_argument("--roots", type=Path, nargs="+", default=[], help="unpacked source directories")
    p.add_argument("--download", action="store_true", help="fetch missing public files from Zenodo")
    p.add_argument("--cache", type=Path, help="WAV download cache outside the output root")
    args = p.parse_args()
    root = args.out.resolve()
    check(root.parts[-2:] != SUB.parts, "Pass the v1.2 root to --out")
    data, sources, rows = snapshot()
    if args.command == "verify":
        verify(root, data, rows)
        return 0
    if args.download and args.command != "build":
        p.error("--download is only valid with build")
    cache = (args.cache or root.with_name(root.name+".household10-cache")).resolve()
    if args.download:
        check(not cache.is_relative_to(root), "Keep the download cache outside --out")
    inputs = args.roots + ([cache] if cache.is_dir() else [])
    found = local_sources(inputs, sources, rows)
    if args.download:
        download(cache, sources, rows, found)
    absent = missing(rows, found)
    print("Required: 110, missing:", len(absent))
    if absent:
        from uuid import uuid4
        report = root.with_name(root.name+".test.missing.csv")
        if report.exists():
            report = root.with_name(root.name+f".test.{uuid4().hex[:8]}.missing.csv")
        report.parent.mkdir(parents=True, exist_ok=True)
        dump_csv(report, absent, ["audio_id","dataset","source","source_sha256","clip_sha256"])
        print("See", report, "and retry with --roots or --download")
        return 2
    if args.command == "build":
        build(root, data, rows, found)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, wave.Error) as exc:
        sys.exit(str(exc))
