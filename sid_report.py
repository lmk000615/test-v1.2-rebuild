"""Rebuild only the portable local report and Chinese SID roll-up from the released manifests."""
import argparse
import csv
import json
import os
import base64
import wave
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "10_versions" / "v1.1"
HEADERS = "声音身份 分区 录音数 A+B主清单 A听审支持 B标签传播 C储备 来源风险组数 A+B来源风险组数 直接听过 整段听完 切片总秒数 中心录音 边界录音 设备描述数 设备描述".split()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def raw_previews(root, rows):
    """Embed a small display envelope so local file previews need no network access."""
    import numpy as np
    intervals = defaultdict(list)
    for e in table(root / "04_metadata/events.csv"):
        if e["eligible_interval"] == "1":
            intervals[e["audio_id"]].append([int(e["start_sample"]), int(e["end_sample_exclusive"])])

    def preview(r):
        rel = "01_raw/" + r["raw_path"]
        with wave.open(str(root / rel), "rb") as f:
            count, channels, sr = f.getnframes(), f.getnchannels(), f.getframerate()
            pcm = np.frombuffer(f.readframes(count), "<i2").astype(np.float32)
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)
        # Relative peak display only. The original and clip audio are unchanged.
        peaks = np.maximum.reduceat(np.abs(pcm), np.arange(288)*count//288)
        envelope = np.rint(255*np.sqrt(peaks/max(1.,float(peaks.max())))).astype(np.uint8)
        times = [[a/sr,b/sr] for a,b in sorted(intervals[r["audio_id"]])]
        return r["audio_id"], [rel, count/sr, times, base64.b64encode(envelope).decode("ascii")]
    with ThreadPoolExecutor(6) as pool:
        return dict(pool.map(preview, rows))


def render(root=DEFAULT):
    root = Path(root)
    meta = root / "04_metadata"
    out = root / "08_reports"
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    bank = table(meta / "sound_bank.csv")
    rows = table(meta / "final_labels.csv")
    with_raw = (root / "01_raw" / rows[0]["raw_path"]).is_file()
    previews = raw_previews(root, rows) if with_raw else {}
    notes = defaultdict(list)
    for n in table(meta / "review_results.csv"):
        notes[n["audio_id"]].append([n["start"], n["end"], n["pattern"], n["note"]])
    members = defaultdict(list)
    data = []
    for r in sorted(rows, key=lambda v: (v["grade"], v["cluster_id"], -int(v["center"]), v["audio_id"])):
        key, sid, grade = r["audio_id"], r["sound_id"], r["grade"]
        if sid:
            members[sid].append(r)
        if bool(sid) != (r["split"] != "excluded") or (sid and r["cluster_id"] != sid):
            raise ValueError("Invalid SID assignment " + key)
        if bool(notes[key]) != bool(int(r["direct_review"])):
            raise ValueError("Hearing status mismatch " + key)
        position = ("中心" if int(r["center"]) else "") + ("边界" if int(r["boundary"]) else "")
        reason = {"A": "听审支持", "B": "参考 " + r["anchor_id"], "C": "储备候选", "D": r["decision"]}[grade]
        start, stop, rate = int(r["clip_start"]), int(r["clip_end"]), int(r["sr"])
        data.append([key, r["device_raw"], sid, r["split"], reason, r["mic"], r["distance"],
                     r["source_group_id"], r["center_similarity"], r["clip_path"], position,
                     notes[key], start/rate, grade, r["heard_full"], (stop-start)/rate if r["clip_path"] else 0,
                     r["cluster_id"], *previews.get(key, [])])
    if len(bank) != len(members) or {s["sound_id"] for s in bank} != set(members):
        raise ValueError("SID index mismatch")
    summary = []
    for s in sorted(bank, key=lambda z: z["sound_id"]):
        sid = s["sound_id"]
        group = members[sid]
        count = Counter(m["grade"] for m in group)
        sources = {m["source_group_id"] for m in group}
        supported = {m["source_group_id"] for m in group if m["grade"] in ("A", "B")}
        devices = Counter(m["device_raw"] for m in group)
        fields = dict(size=len(group), reviewed=sum(int(m["direct_review"]) for m in group),
                      A=count["A"], B=count["B"], C=count["C"], source_buckets=len(sources),
                      supported_sources=len(supported))
        if any(int(s[k]) != n for k,n in fields.items()) or {m["split"] for m in group} != {s["split"]}:
            raise ValueError("SID totals mismatch " + sid)
        for flag, col in [("center","medoid"), ("boundary","boundary")]:
            if [m["audio_id"] for m in group if m[flag]=="1"] != [s[col]]:
                raise ValueError("Representative mismatch " + sid)
        seconds = sum((int(m["clip_end"])-int(m["clip_start"]))/int(m["sr"]) for m in group)
        summary.append([sid, "训练" if s["split"]=="train" else "验证", len(group), count["A"]+count["B"],
                        count["A"], count["B"], count["C"], len(sources), len(supported),
                        fields["reviewed"], sum(int(m["heard_full"]) for m in group), round(seconds, 3),
                        s["medoid"], s["boundary"], len(devices), " | ".join(k for k,n in devices.most_common())])
    if len(rows) != sum(stats["grades"].values()) or len(bank) != sum(stats["identities"].values()):
        raise ValueError("Release counts mismatch")
    report = (HERE / "sid_report.html").read_text(encoding="utf-8")
    report = report.replace("__VERSION__", "v1.2" if with_raw else "v1.1")
    def js(value):
        return json.dumps(value, ensure_ascii=False, separators=(",",":")).replace("<",r"\u003c")
    # Embed all data so that file:// needs neither a web server nor fetch access.
    body = report.replace("__SUMMARY__",js(summary)).replace("__HEADERS__",js(HEADERS)).replace("__STATS__",js(stats)).replace("__RECORDINGS__",js(data))
    csv_path = out / "sid_statistics.csv"
    html_path = out / "dataset_statistics.html"
    csv_tmp = csv_path.with_suffix(".csv.part")
    with csv_tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)
        writer.writerows(summary)
    html_tmp = html_path.with_suffix(".html.part")
    html_tmp.write_text(body, encoding="utf-8")
    os.replace(csv_tmp, csv_path)
    os.replace(html_tmp, html_path)
    print(f"{len(rows)} records, {len(bank)} SIDs, {sum(s[2] for s in summary)} assigned, {sum(s[3] for s in summary)} A+B")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT, type=Path)
    render(parser.parse_args().root)
