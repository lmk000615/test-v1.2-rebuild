"""Verify or fetch only the public encoder files in models.json. Python 3.12 + Git."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

MODELS = json.loads(Path(__file__).with_name("models.json").read_text("utf-8"))
INDEX = {item["id"]: item for item in MODELS}
if list(INDEX) != list(range(1, 12)) or len(MODELS) != 11:
    raise ValueError("invalid models.json")
# The weight releases and their Python implementations have separate revisions.
REPOS = {
    "fschmid56/PretrainedSED": ("pretrained", "1aa47e482f7e89904cba2338999345025d8b4e36"),
    "theMoro/EfficientSED": ("efficient", "e3449bfd1f4922b81d82410ed842653f462bfca8"),
}


def parse_ids(value):
    try:
        ids = [int(x) for x in value.split(",")]
    except ValueError as e:
        raise argparse.ArgumentTypeError("use comma-separated IDs, e.g. 1,2,3") from e
    if len(set(ids)) != len(ids) or any(i not in INDEX for i in ids):
        raise argparse.ArgumentTypeError("choose distinct model IDs from 1 to 11")
    return ids


def check_file(path, digest, size=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"unexpected byte count for {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}, got {actual}")


def fetch(url, path, digest, size):
    """Resume partial weights and validate before installation. Never replace a bad existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if tmp.is_symlink():
        raise ValueError(f"unsafe partial file {tmp}")
    for attempt in range(4):
        offset = tmp.stat().st_size if size and tmp.exists() else 0
        if size and offset >= size:
            try:
                check_file(tmp, digest, size)
            except ValueError:
                offset = 0
            else:
                tmp.replace(path)
                return
        headers = {"User-Agent": "v23-encoder-assets/1", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("refusing insecure redirect")
                if response.status == 206:
                    expected = f"bytes {offset}-{size-1}/{size}" if size else ""
                    if not offset or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"invalid Content-Range for {path}")
                elif response.status == 200:
                    offset = 0
                else:
                    raise OSError(f"HTTP {response.status}")
                limit = size or (16 << 20)
                with tmp.open("ab" if offset else "wb") as stream:
                    while chunk := response.read(1 << 20):
                        if stream.tell() + len(chunk) > limit:
                            raise ValueError(f"size exceeded for {path}")
                        stream.write(chunk)
            if size and tmp.stat().st_size < size:
                raise OSError(f"incomplete download {path}")
            check_file(tmp, digest, size)
            tmp.replace(path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def ensure_repo(runtime, entry, offline):
    folder, commit = REPOS[entry["repo"]]
    path = runtime / folder
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
               GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], env=env, text=True).strip()
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        runtime.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", entry["source"] + ".git", str(path)],
                       env=env, check=True)
        git("checkout", "--detach", commit)
    if not (path/".git").exists() or git("rev-parse", "HEAD") != commit:
        raise ValueError(f"{path} requires source commit {commit}")
    changes = git("status", "--porcelain", "--untracked-files=all", "--", "*.py")
    if changes or git("diff-index", "--name-only", "HEAD", "--", "*.py"):
        raise ValueError(f"unexpected Python source changes in {path}")
    return path


def ensure(runtime, i, offline=True):
    entry = INDEX[i]
    runtime = Path(runtime).expanduser().resolve()
    if entry["repo"] in REPOS:
        ensure_repo(runtime, entry, offline)
    path = runtime / "models" / str(i)
    files = [(key, sha, None) for key, sha in entry["assets"].items()]
    files.append((entry["file"], entry["sha256"], entry["bytes"]))
    for key, digest, size in files:
        target = path / key
        if target.exists() or offline:
            check_file(target, digest, size)
        else:
            url = entry["url"] if size else entry["url"].rsplit("/", 1)[0] + "/" + key
            fetch(url, target, digest, size)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, required=True,
                   help="directory containing models/, efficient/ and pretrained/")
    p.add_argument("--ids", type=parse_ids, default=list(INDEX),
                   help="comma-separated model IDs (default all 11)")
    p.add_argument("--offline", action="store_true", help="verify only, no download")
    args = p.parse_args()
    failed = []
    for i in args.ids:
        try:
            path = ensure(args.runtime, i, offline=args.offline)
            print(f"OK {i} {INDEX[i]['name']} {path}", flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            print(f"FAIL {i} {e}", file=sys.stderr, flush=True)
            failed.append(i)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
